"""Import & review: pick a watch log, see what the model makes of it, keep it.

Plain-language overview: choose a capture file and say what it is. The
sensor ranges have no default (they must be what the watch was set to), and
nothing is analysed or imported until both are chosen. The model then runs
in the background (ImportWorker), and the review shows a timeline -- one
colored bar per run of windows, with pauses left as gaps -- plus the
segments, the count per class, the mean confidence and, when it fires, the
clipping warning. The caption names the model from its metadata file.

The session start is prefilled with the file's modified time minus the
log's duration (a file is last written when its recording ends) and can be
edited; "Set to now" makes it end now. A hint appears when the start falls
outside the Dashboard's last 7 days, since the Dashboard wouldn't show it.

Import keeps it (ml/capture_import.py): the raw file goes into the captures
folder, a row into its imports.csv (always use=exclude), and a session into
the database. It's all or nothing; errors are one line, the same messages
predict_capture gives. Cancel works until the import starts writing.

Earlier imports are listed below. Clicking one rebuilds its review from the
predictions stored in the database -- the model isn't run again.
"""

from __future__ import annotations

import collections
import datetime
import itertools
import json
import logging
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QDateTime, QObject, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDateTimeEdit,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..data import db, queries
from ..ml import spec
from ..ml.capture_analysis import CaptureError, fmt_time, merge_segments
from ..ml.capture_import import (ORIENTATIONS, WRISTS, CaptureImportError, ImportCancelled,
                                 ImportRequest, import_capture)
from ..ml.inference import CLASSES, METADATA_PATH
from .charts import TimelineChart
from .dashboard import DASHBOARD_RANGE, RANGE_TEXT
from .theme import Theme
from .widgets import Card, heading, muted

logger = logging.getLogger("heartwatch.import")

NOTE_TEXT = ("Sitting and Standing both show as Still. "
             "Running shows as Walking until the sensor is set to ±8 g.")
LABEL_HINT = "Always saved as use=exclude: an imported file never goes into training."
OUTSIDE_HINT = (f"This start is outside the Dashboard's {RANGE_TEXT.lower()}, so the Dashboard "
                "won't show this session. Use \"Set to now\" if that's not what you want.")
WHY_TEXT = "Choose both sensor ranges to analyze the file."
WHY_NO_FILE = "Choose a log file and both sensor ranges to analyze it."
# Gap left before an existing session when "Set to now" moves an import earlier.
PLACEMENT_GAP_MS = 60_000


# ------------------------------------------------------------------ review

@dataclass
class Review:
    """What the review panel shows, from a fresh analysis or from the DB.
    Times are ms from the first reading of the log."""

    title: str
    caption: str
    segments: list[tuple[int, int, str, int]]
    counts: collections.Counter
    classes: list[str]
    n_windows: int
    mean_confidence: float
    clipping: dict | None            # None when it isn't stored (a review from the DB)


def meta_caption(meta_path: str | Path = METADATA_PATH) -> str:
    """"har-cnn-v2-magnitude · Still · Walking", from model_meta.json."""
    try:
        meta = json.loads(Path(meta_path).read_text())
    except (OSError, ValueError):
        return "no model installed (ml/models/model_meta.json not found)"
    version = meta.get("model_version") or "unnamed model"
    classes = meta.get("classes") if isinstance(meta.get("classes"), list) else CLASSES
    return " · ".join([str(version), *map(str, classes)])


def review_from_analysis(analysis, title: str) -> Review:
    return Review(title, " · ".join([str(analysis.model_version), *analysis.classes]),
                  list(analysis.segments), collections.Counter(analysis.counts),
                  list(analysis.classes), len(analysis.rows), analysis.mean_confidence,
                  analysis.clipping)


def review_from_db(session_id: int, db_path=None, meta_path=METADATA_PATH) -> Review | None:
    """An earlier import's review, rebuilt from its stored predictions (window
    END times), without the model."""
    session, preds = db.get_session_predictions(session_id, db_path)
    if session is None or not preds:
        return None
    started = session["started_at"]
    rows = [(ts - spec.WINDOW_MS - started, ts - started, label, conf) for ts, label, conf, _ in preds]
    versions = sorted({p[3] for p in preds})
    classes = sorted({p[1] for p in preds})
    try:
        meta = json.loads(Path(meta_path).read_text())
        if [meta.get("model_version")] == versions and isinstance(meta.get("classes"), list):
            classes = list(meta["classes"])
    except (OSError, ValueError):
        pass
    title = Path(_capture_path(session) or f"session {session_id}").name
    return Review(title, " · ".join([", ".join(versions), *classes]),
                  merge_segments([r[:3] for r in rows]),
                  collections.Counter(label for _, _, label, _ in rows), classes, len(rows),
                  sum(r[3] for r in rows) / len(rows), None)


def _capture_path(session: dict) -> str | None:
    m = db._IMPORT_NOTES_RE.match(session.get("notes") or "")
    return m[1] if m else None


def _pct(n: int, total: int) -> str:
    return f"{100 * n / total:.0f}%" if total else "n/a"


def _local(ms: int) -> datetime.datetime:
    return datetime.datetime.fromtimestamp(ms / 1000)


def place_session(duration_ms: int, now_ms: int, spans) -> tuple[int, list[int]]:
    """Start for an import that should end now ("Set to now") without
    overlapping any existing session: if [now - duration, now) overlaps
    sessions, end 1 minute (PLACEMENT_GAP_MS) before the earliest of them
    starts, and repeat until clear. Never ends after now. spans: (id,
    started_at, ended_at or None for one still recording). Returns (start,
    ids of the sessions it was moved for, in order)."""
    end, moved = now_ms, []
    while True:
        start = end - duration_ms
        hits = [(s, sid) for sid, s, e in spans if s < end and (e if e is not None else now_ms) > start]
        if not hits:
            return start, moved
        first_start, _ = min(hits)
        moved += [sid for _, sid in sorted(hits, reverse=True) if sid not in moved]
        end = first_start - PLACEMENT_GAP_MS


def _sessions_text(ids) -> str:
    ids = [str(i) for i in ids]
    if len(ids) == 1:
        return f"session {ids[0]}"
    return f"sessions {', '.join(ids[:-1])} and {ids[-1]}"


def overlapping(start_ms: int, duration_ms: int, spans, now_ms: int) -> list[int]:
    end = start_ms + duration_ms
    return [sid for sid, s, e in spans if s < end and (e if e is not None else now_ms) > start_ms]


# ------------------------------------------------------------------ worker

class ImportWorker(QObject):
    """Runs analyses and imports off the Qt main thread, one background
    thread per request, and reports back through Qt Signals (the LlmWorker
    pattern: the GUI only ever touches results in slots). Every request gets
    an id; listeners ignore ids they aren't waiting on.

    analyze_fn(path, accel_range_g, gyro_range_dps) -> CaptureAnalysis and
    import_fn(path, request, before_commit) -> ImportResult default to the
    real ones (the model is loaded once, on first use); tests pass stubs."""

    analyzed = Signal(int, object)     # (request id, CaptureAnalysis)
    imported = Signal(int, object)     # (request id, ImportResult)
    failed = Signal(int, str)          # (request id, one-line reason)
    cancelled = Signal(int)            # (request id)
    committing = Signal(int)           # (request id): writing started, too late to cancel

    def __init__(self, writer=None, *, analyze_fn: Callable | None = None,
                 import_fn: Callable | None = None, classifier_factory: Callable | None = None,
                 import_kwargs: dict | None = None, parent: QObject | None = None):
        super().__init__(parent)
        self._writer = writer
        self._analyze_fn = analyze_fn or self._analyze
        self._import_fn = import_fn or self._import
        self._classifier_factory = classifier_factory
        self._import_kwargs = dict(import_kwargs or {})
        self._classifier = None
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        self._cancelled: set[int] = set()

    # -- requests (Qt main thread) -----------------------------------------

    def request_analysis(self, path, accel_range_g, gyro_range_dps) -> int:
        rid = next(self._ids)
        self._start(rid, lambda: self._analyze_fn(path, accel_range_g, gyro_range_dps),
                    self.analyzed)
        return rid

    def request_import(self, path, request) -> int:
        rid = next(self._ids)

        def before_commit():
            if rid in self._cancelled:
                raise ImportCancelled()
            self._emit(self.committing, rid)

        self._start(rid, lambda: self._import_fn(path, request, before_commit), self.imported)
        return rid

    def cancel(self, request_id: int) -> None:
        """Stops a request if it hasn't started writing: an analysis is
        dropped when it finishes, an import stops before its first write."""
        self._cancelled.add(request_id)

    # -- the work (background threads) -------------------------------------

    def _start(self, rid: int, work: Callable, done) -> None:
        threading.Thread(target=self._run, args=(rid, work, done), name=f"HeartWatchImport-{rid}",
                         daemon=True).start()

    def _run(self, rid: int, work: Callable, done) -> None:
        try:
            result = work()
        except ImportCancelled:
            self._emit(self.cancelled, rid)
            return
        except CaptureError as e:
            self._emit(self.failed, rid, str(e))
            return
        except Exception as e:  # noqa: BLE001 - shown as one line, logged in full
            logger.exception("import request %s failed", rid)
            first = str(e).splitlines()[0] if str(e).strip() else type(e).__name__
            self._emit(self.failed, rid, f"unexpected error: {first}")
            return
        if rid in self._cancelled:
            self._emit(self.cancelled, rid)
        else:
            self._emit(done, rid, result)

    @staticmethod
    def _emit(signal, *args) -> None:
        try:
            signal.emit(*args)
        except RuntimeError:        # the view was closed (e.g. theme switch) while we worked
            pass

    def _model(self):
        with self._lock:
            if self._classifier is None:
                factory = self._classifier_factory
                if factory is None:
                    from ..ml.inference import ActivityClassifier
                    factory = ActivityClassifier.load
                try:
                    self._classifier = factory()
                except (OSError, ValueError) as e:
                    raise CaptureError(f"can't load the model: {e}") from None
            return self._classifier

    def _analyze(self, path, accel_range_g, gyro_range_dps):
        from ..ml.capture_analysis import analyze_capture
        return analyze_capture(path, accel_range_g, gyro_range_dps, self._model())

    def _import(self, path, request, before_commit):
        if self._writer is None:
            raise CaptureImportError("the database isn't available, so nothing can be imported")
        return import_capture(path, request, classifier=self._model(), writer=self._writer,
                              before_commit=before_commit, **self._import_kwargs)


# -------------------------------------------------------------------- view

def _range_combo(values, unit: str) -> QComboBox:
    combo = QComboBox()
    combo.addItem(f"Choose ±{unit}…", None)
    for v in values:
        combo.addItem(f"±{v:g} {unit}", v)
    combo.setCurrentIndex(0)
    return combo


def _choice_combo(values, default: str) -> QComboBox:
    combo = QComboBox()
    for v in values:
        combo.addItem(v, v)
    combo.setCurrentIndex(combo.findData(default))
    return combo


class ImportView(QWidget):
    data_changed = Signal()        # an import finished: Dashboard and Sessions should refresh

    def __init__(self, theme: Theme, writer=None, *, db_path=None,
                 meta_path: str | Path = METADATA_PATH, worker: ImportWorker | None = None,
                 now_ms: Callable[[], int] | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.theme = theme
        self._db_path = db_path
        self._meta_path = meta_path
        self._now_ms = now_ms or (lambda: int(datetime.datetime.now().timestamp() * 1000))
        self.worker = worker or ImportWorker(writer)
        if self.worker.parent() is None:
            self.worker.setParent(self)
        self.worker.analyzed.connect(self._on_analyzed)
        self.worker.imported.connect(self._on_imported)
        self.worker.failed.connect(self._on_failed)
        self.worker.cancelled.connect(self._on_cancelled)
        self.worker.committing.connect(self._on_committing)

        self._path: Path | None = None
        self._mtime_ms: int | None = None
        self._analysis = None
        self._start_ms: int | None = None
        self._pending: tuple[str, int] | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(16)
        root.addWidget(self._build_form())
        root.addWidget(self._build_review())
        root.addWidget(self._build_previous())
        self.refresh_previous()
        self._update_controls()

    # -- layout ------------------------------------------------------------

    def _build_form(self) -> Card:
        card = Card()
        card.body().addWidget(heading("Import a capture"))
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignLeft)

        file_row = QHBoxLayout()
        self.file_button = QPushButton("Choose file…")
        self.file_button.setObjectName("GhostButton")
        self.file_button.clicked.connect(self._on_choose_file)
        self.file_label = muted("No file chosen")
        file_row.addWidget(self.file_button)
        file_row.addWidget(self.file_label, 1)
        form.addRow("Log file", file_row)

        self.accel_range = _range_combo(spec.ACCEL_COUNTS_PER_G, "g")
        self.gyro_range = _range_combo(spec.GYRO_COUNTS_PER_DPS, "°/s")
        self.accel_range.currentIndexChanged.connect(self._on_ranges_changed)
        self.gyro_range.currentIndexChanged.connect(self._on_ranges_changed)
        form.addRow("Accelerometer", self.accel_range)
        form.addRow("Gyroscope", self.gyro_range)

        self.wearer = QLineEdit()
        self.wearer.setPlaceholderText("who wore the watch (required)")
        form.addRow("Wearer", self.wearer)
        self.wrist = _choice_combo(WRISTS, "unknown")
        form.addRow("Wrist", self.wrist)
        self.orientation = _choice_combo(ORIENTATIONS, "unknown")
        form.addRow("Orientation", self.orientation)
        self.uploaded_by = QLineEdit()
        form.addRow("Uploaded by", self.uploaded_by)
        self.notes = QLineEdit()
        form.addRow("Notes", self.notes)

        self.label_picker = QComboBox()
        self.label_picker.addItem("unlabeled", None)
        for c in CLASSES:
            self.label_picker.addItem(c, c)
        self.label_hint = muted(LABEL_HINT)
        label_box = QVBoxLayout()
        label_box.addWidget(self.label_picker)
        label_box.addWidget(self.label_hint)
        form.addRow("Label (optional)", label_box)

        self.start_edit = QDateTimeEdit()
        self.start_edit.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        self.start_edit.setCalendarPopup(True)
        # Blank until an analysis gives a duration: the minimum shows as " ".
        self.start_edit.setMinimumDateTime(QDateTime.fromMSecsSinceEpoch(0))
        self.start_edit.setSpecialValueText(" ")
        self.start_edit.setDateTime(self.start_edit.minimumDateTime())
        self.start_edit.dateTimeChanged.connect(self._on_start_edited)
        self.now_button = QPushButton("Set to now")
        self.now_button.setObjectName("GhostButton")
        self.now_button.clicked.connect(self._on_set_to_now)
        start_row = QHBoxLayout()
        start_row.addWidget(self.start_edit)
        start_row.addWidget(self.now_button)
        start_row.addStretch(1)
        self.range_label = muted("")
        self.hint_label = QLabel(OUTSIDE_HINT)
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet(f"color: {self.theme.c('warning')};")
        self.hint_label.hide()
        self.place_label = QLabel("")
        self.place_label.setWordWrap(True)
        self.place_label.setStyleSheet(f"color: {self.theme.c('warning')};")
        self.place_label.hide()
        start_box = QVBoxLayout()
        start_box.addLayout(start_row)
        start_box.addWidget(self.range_label)
        start_box.addWidget(self.place_label)
        start_box.addWidget(self.hint_label)
        form.addRow("Session start", start_box)
        card.body().addLayout(form)

        actions = QHBoxLayout()
        self.import_button = QPushButton("Import")
        self.import_button.setObjectName("AccentButton")
        self.import_button.clicked.connect(self._on_import)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("GhostButton")
        self.cancel_button.clicked.connect(self._on_cancel)
        self.cancel_button.hide()
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)          # indeterminate
        self.busy.setFixedWidth(140)
        self.busy.hide()
        actions.addWidget(self.import_button)
        actions.addWidget(self.cancel_button)
        actions.addWidget(self.busy)
        actions.addStretch(1)
        card.body().addLayout(actions)
        self.why_label = muted(WHY_NO_FILE)
        card.body().addWidget(self.why_label)
        self.status_label = muted("")
        self.error_label = QLabel("")
        self.error_label.setStyleSheet(f"color: {self.theme.c('danger')};")
        card.body().addWidget(self.status_label)
        card.body().addWidget(self.error_label)
        return card

    def _build_review(self) -> Card:
        card = Card()
        self.review_title = heading("Review")
        card.body().addWidget(self.review_title)
        self.caption_label = muted(meta_caption(self._meta_path))
        self.note_label = muted(NOTE_TEXT)
        self.note_label.setWordWrap(True)
        card.body().addWidget(self.caption_label)
        card.body().addWidget(self.note_label)
        self.timeline = TimelineChart(self.theme)
        card.body().addWidget(self.timeline)
        self.clip_label = QLabel("")
        self.clip_label.setWordWrap(True)
        self.clip_label.setStyleSheet(f"color: {self.theme.c('danger')};")
        self.clip_label.hide()
        card.body().addWidget(self.clip_label)
        self.segments_label = QLabel("")
        self.segments_label.setObjectName("Mono")
        self.counts_label = QLabel("")
        self.confidence_label = muted("")
        for w in (self.segments_label, self.counts_label, self.confidence_label):
            card.body().addWidget(w)
        return card

    def _build_previous(self) -> Card:
        card = Card()
        card.body().addWidget(heading("Previous imports"))
        self.previous_list = QListWidget()
        self.previous_list.setMinimumHeight(110)
        self.previous_list.setMaximumHeight(180)
        self.previous_list.itemClicked.connect(self._on_previous_clicked)
        card.body().addWidget(self.previous_list)
        return card

    # -- public --------------------------------------------------------------

    def set_file(self, path) -> None:
        """Use this capture file (the file picker calls it)."""
        self._path = Path(path)
        self.file_label.setText(self._path.name)
        self.file_label.setToolTip(str(self._path))
        try:
            self._mtime_ms = int(self._path.stat().st_mtime * 1000)
        except OSError:
            self._mtime_ms = None
        self._analysis = None
        self.status_label.setText("")
        self.error_label.setText("")
        self._maybe_analyze()
        self._update_controls()

    def start_ms(self) -> int | None:
        return self._start_ms

    def refresh_previous(self) -> None:
        self.previous_list.clear()
        try:
            sessions = db.list_imported_sessions(self._db_path)
        except sqlite3.Error as e:
            logger.warning("can't list imported sessions: %s", e)
            return
        for s in sessions:
            name = Path(s["capture_path"]).name if s["capture_path"] else f"session {s['id']}"
            text = (f"{_local(s['started_at']):%Y-%m-%d %H:%M} · {name} · "
                    f"{s['label'] or 'unlabeled'} · {s['prediction_count']} windows")
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, s["id"])
            self.previous_list.addItem(item)

    def show_session(self, session_id: int) -> None:
        """Review an earlier import again, from the database only."""
        review = review_from_db(session_id, self._db_path, self._meta_path)
        if review is None:
            self.error_label.setText(f"session {session_id} has no stored predictions to review")
            return
        self.error_label.setText("")
        self.show_review(review)

    def show_review(self, review: Review) -> None:
        self.review_title.setText(f"Review · {review.title}")
        self.caption_label.setText(review.caption)
        self.timeline.set_segments(review.segments)
        self.segments_label.setText("\n".join(
            f"{label} {fmt_time(s)}–{fmt_time(e)} ({k} window{'s' if k != 1 else ''})"
            for s, e, label, k in review.segments))
        n = review.n_windows
        names = list(review.classes) + [c for c in review.counts if c not in review.classes]
        self.counts_label.setText(" · ".join(
            f"{c}: {review.counts.get(c, 0)}/{n} ({_pct(review.counts.get(c, 0), n)})" for c in names))
        self.confidence_label.setText(f"Mean confidence: {review.mean_confidence:.3f}")
        clip = review.clipping
        if clip and clip.get("warn"):
            self.clip_label.setText(
                f"Clipping warning: {clip['rows_any']:,}/{clip['rows']:,} rows "
                f"({100 * clip['fraction_rows']:.1f}%) hit the sensor's limits; this range is too "
                "small for what was recorded.")
            self.clip_label.show()
        else:
            self.clip_label.hide()

    # -- slots ---------------------------------------------------------------

    def _on_choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose a watch log", "",
                                              "Logs (*.txt *.log);;All files (*)")
        if path:
            self.set_file(path)

    def _on_ranges_changed(self, *_args) -> None:
        self._analysis = None
        self.error_label.setText("")
        self._maybe_analyze()
        self._update_controls()

    def _ranges(self):
        return self.accel_range.currentData(), self.gyro_range.currentData()

    def _maybe_analyze(self) -> None:
        accel, gyro = self._ranges()
        if self._path is None or accel is None or gyro is None:
            self._pending = None
            self._set_busy(False)
            return
        rid = self.worker.request_analysis(self._path, accel, gyro)
        self._pending = ("analyze", rid)
        self._set_busy(True)

    def _on_analyzed(self, rid: int, analysis) -> None:
        if self._pending != ("analyze", rid):
            return
        self._pending = None
        self._set_busy(False)
        self._analysis = analysis
        self.place_label.hide()
        if self._mtime_ms is not None:
            self._set_start(self._mtime_ms - analysis.duration_ms)
            self._warn_if_overlapping()
        self.show_review(review_from_analysis(analysis, self._path.name))
        self._update_controls()

    def _on_import(self) -> None:
        accel, gyro = self._ranges()
        request = ImportRequest(
            accel_range_g=accel, gyro_range_dps=gyro, wearer=self.wearer.text(),
            wrist=self.wrist.currentData(), orientation=self.orientation.currentData(),
            uploaded_by=self.uploaded_by.text(), notes=self.notes.text(),
            label=self.label_picker.currentData(), started_at_ms=self._start_ms)
        self.error_label.setText("")
        self.status_label.setText("")
        rid = self.worker.request_import(self._path, request)
        self._pending = ("import", rid)
        self._set_busy(True)
        self._update_controls()

    def _on_imported(self, rid: int, result) -> None:
        if self._pending != ("import", rid):
            return
        self._pending = None
        self._set_busy(False)
        self.show_review(review_from_analysis(result.analysis, Path(result.stored_path).name))
        self.status_label.setText(f"Imported as session {result.session_id}: {result.stored_path}")
        self.refresh_previous()
        self._update_controls()
        self.data_changed.emit()

    def _on_failed(self, rid: int, message: str) -> None:
        if self._pending is None or self._pending[1] != rid:
            return
        kind = self._pending[0]
        self._pending = None
        self._set_busy(False)
        if kind == "analyze":
            self._analysis = None
        self.error_label.setText(message)
        self._update_controls()

    def _on_cancelled(self, rid: int) -> None:
        if self._pending is None or self._pending[1] != rid:
            return
        self._pending = None
        self._set_busy(False)
        self.status_label.setText("Cancelled; nothing was imported.")
        self._update_controls()

    def _on_committing(self, rid: int) -> None:
        if self._pending == ("import", rid):
            self.cancel_button.setEnabled(False)          # writing has started

    def _on_cancel(self) -> None:
        if self._pending is not None:
            kind, rid = self._pending
            self.worker.cancel(rid)
            if kind == "analyze":
                self._pending = None
                self._analysis = None
                self._set_busy(False)
                self._update_controls()

    def _on_previous_clicked(self, item: QListWidgetItem) -> None:
        self.show_session(item.data(Qt.UserRole))

    def _on_start_edited(self, value: QDateTime) -> None:
        if self._analysis is None:
            return
        self._start_ms = value.toMSecsSinceEpoch()
        self._update_range()
        self._warn_if_overlapping()

    def _on_set_to_now(self) -> None:
        if self._analysis is None:
            return
        start, moved = place_session(self._analysis.duration_ms, self._now_ms(), self._spans())
        self._set_start(start)
        if moved:
            self.place_label.setText(f"Moved earlier to avoid overlapping {_sessions_text(moved)}")
            self.place_label.show()
        else:
            self.place_label.hide()

    def _spans(self):
        try:
            return db.session_spans(self._db_path)
        except sqlite3.Error as e:
            logger.warning("can't read sessions to check for overlaps: %s", e)
            return []

    def _warn_if_overlapping(self) -> None:
        """A start typed in (or prefilled) that overlaps a session: warn, don't block."""
        hits = overlapping(self._start_ms, self._analysis.duration_ms, self._spans(), self._now_ms())
        if hits:
            self.place_label.setText(f"This time overlaps {_sessions_text(hits)}; Import will "
                                     "still keep it, but both will count on the Dashboard.")
            self.place_label.show()
        else:
            self.place_label.hide()

    # -- helpers -------------------------------------------------------------

    def _set_start(self, ms: int) -> None:
        self.start_edit.blockSignals(True)
        self.start_edit.setDateTime(QDateTime.fromMSecsSinceEpoch(int(ms)))
        self.start_edit.blockSignals(False)
        self._start_ms = int(ms)
        self._update_range()

    def _update_range(self) -> None:
        if self._analysis is None or self._start_ms is None:
            self.range_label.setText("")
            self.hint_label.hide()
            return
        start, end = self._start_ms, self._start_ms + self._analysis.duration_ms
        self.range_label.setText(f"{_local(start):%Y-%m-%d %H:%M:%S} – {_local(end):%Y-%m-%d %H:%M:%S}")
        lo, hi = queries.resolve_range(DASHBOARD_RANGE, self._now_ms())
        self.hint_label.setVisible(not (lo <= start < hi))

    def _set_busy(self, busy: bool) -> None:
        self.busy.setVisible(busy)
        self.cancel_button.setVisible(busy)
        self.cancel_button.setEnabled(busy)

    def _update_controls(self) -> None:
        accel, gyro = self._ranges()
        ready = (self._path is not None and accel is not None and gyro is not None
                 and self._analysis is not None and self._pending is None)
        self.import_button.setEnabled(ready)
        self.now_button.setEnabled(self._analysis is not None)
        self.start_edit.setEnabled(self._analysis is not None)
        needs_choice = self._path is None or accel is None or gyro is None
        self.why_label.setText(WHY_NO_FILE if self._path is None else WHY_TEXT)
        self.why_label.setVisible(needs_choice)
        if self._analysis is None:
            self._start_ms = None
            self.start_edit.blockSignals(True)
            self.start_edit.setDateTime(self.start_edit.minimumDateTime())
            self.start_edit.blockSignals(False)
            self.place_label.hide()
            self._update_range()
