"""Import & review: pick a watch log, see what the model makes of it, keep it.

Watch dumps (handoff 18): a file of the watch's USB dump -- from a capture
on this page or picked by hand -- gets a per-log table instead of the
single start and label: tick the logs to import, check each approximate
start (the last log ends when the capture finished, earlier ones stacked
back to back before it) and label. Too-short logs are listed but can't be
ticked. Import checks every ticked log first and writes nothing if any
would be refused; then each log becomes its own session
(ml/dump_import.py), with a per-log result and timeline.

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
import csv
import logging
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QDateTime, QObject, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDateTimeEdit,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import config
from ..data import db, queries
from ..ml import log_dump, spec
from ..ml.capture_analysis import CaptureError, fmt_time, merge_segments, read_capture
from ..ml.capture_import import (ORIENTATIONS, WRISTS, CaptureImportError, ImportCancelled,
                                 ImportRequest, import_capture)
from ..ml.dump_import import DumpImportError, import_dump, imported_logs
from ..ml.inference import CLASSES, METADATA_PATH
from .charts import TimelineChart
from .dashboard import DASHBOARD_RANGE, RANGE_TEXT
from .theme import DATA_TABLE_PAD_X, Theme
from .widgets import Card, heading, muted

logger = logging.getLogger("heartwatch.import")

NOTE_TEXT = ("Sitting and Standing both show as Still. "
             "Running shows as Walking: the model has no Running class yet. "
             "That needs recordings at ±8 g and a new model.")
LABEL_HINT = "Always saved as use=exclude: an imported file never goes into training."
LABEL_TOOLTIP = ("Optional. The model labels the log itself when you import; "
                 "this is only your own tag.")
OUTSIDE_HINT = (f"This start is outside the Dashboard's {RANGE_TEXT.lower()}, so the Dashboard "
                "won't show this session. Use \"Set to now\" if that's not what you want.")
WHY_TEXT = "Choose both sensor ranges to analyze the file."
WHY_NO_FILE = "Choose a log file and both sensor ranges to analyze it."
# Gap left before an existing session when "Set to now" moves an import earlier.
PLACEMENT_GAP_MS = 60_000

# -- watch dumps (handoff 18) --
TOO_SHORT_TEXT = "too short for an activity reading"
DUMP_COLUMNS = ["Import", "Log", "Duration", "Rows", "HR", "Warnings", "Approximate start",
                "Your label (optional)", "Result"]
(COL_IMPORT, COL_LOG, COL_DURATION, COL_ROWS, COL_HR, COL_WARNINGS, COL_START, COL_LABEL,
 COL_RESULT) = range(len(DUMP_COLUMNS))
# The dump firmware never writes the IMU range registers, so its readings are
# always at the MPU-6500 power-on defaults (log_dump.DUMP_HARDWARE_NOTE). A
# dump starts with these chosen; they stay editable.
DUMP_ACCEL_RANGE_G, DUMP_GYRO_RANGE_DPS = 2, 250
# A dump row's Result before Import has said anything about it.
RESULT_CHOOSE_RANGES = "choose sensor ranges"
RESULT_ANALYZING = "analyzing…"
RESULT_IMPORTING = "importing…"
RESULT_NOT_ANALYZED = "not analyzed"
# A log whose imports.csv row has no session any more (deleted from
# Settings > Developer, which deletes database rows only): the duplicate
# check still refuses it.
RESULT_ORPHAN = ("in imports.csv, but its session was deleted — "
                 "this log can't be imported again yet.")
START_TOOLTIP = "Approximate start: the watch doesn't record the time"
HEADER_PAD_X = 6          # px, theme.py's data-table header padding (left and right)


def rate_caption() -> str:
    """Read from the constant every time, so a new measured rate shows at once."""
    return f"Timing assumes {log_dump.DUMP_RATE_HZ:g} readings per second."


def dump_summary(res) -> str:
    """'3 logs found (2:41, 0:52, 0:09 too short)' for a parsed dump."""
    if not res.logs:
        return "no logs found"
    parts = [fmt_time(log.duration_ms) + (" too short" if log.too_short else "") for log in res.logs]
    return f"{len(res.logs)} log{'s' if len(res.logs) != 1 else ''} found ({', '.join(parts)})"


@dataclass
class DumpRefusal:
    """import_dump's pre-flight refused the Import: nothing was written."""

    message: str
    problems: dict                    # log number -> one-line reason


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
    dump_analyzed = Signal(int, object)  # (request id, {log number: CaptureAnalysis | reason})
    dump_imported = Signal(int, object)  # (request id, [LogOutcome] or DumpRefusal)

    def __init__(self, writer=None, *, analyze_fn: Callable | None = None,
                 import_fn: Callable | None = None, classifier_factory: Callable | None = None,
                 import_kwargs: dict | None = None, dump_analyze_fn: Callable | None = None,
                 dump_import_fn: Callable | None = None, parent: QObject | None = None):
        super().__init__(parent)
        self._writer = writer
        self._analyze_fn = analyze_fn or self._analyze
        self._import_fn = import_fn or self._import
        self._dump_analyze_fn = dump_analyze_fn or self._analyze_dump
        self._dump_import_fn = dump_import_fn or self._import_dump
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

    def request_dump_analysis(self, path, accel_range_g, gyro_range_dps) -> int:
        rid = next(self._ids)
        self._start(rid, lambda: self._dump_analyze_fn(path, accel_range_g, gyro_range_dps),
                    self.dump_analyzed)
        return rid

    def imported_logs(self, dump) -> dict[int, str]:
        """The logs of `dump` already in this worker's imports.csv (see
        dump_import.imported_logs); read on the caller's thread, it's small."""
        kw = self._import_kwargs
        return imported_logs(dump, captures_dir=kw.get("captures_dir"),
                             repo_root=kw.get("repo_root", config.REPO_ROOT))

    def request_dump_import(self, path, requests: dict) -> int:
        """requests: log number -> ImportRequest. Not cancellable: the
        pre-flight check is quick, and each log is then all or nothing."""
        rid = next(self._ids)
        self._start(rid, lambda: self._dump_import_fn(path, requests), self.dump_imported)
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

    def _analyze_dump(self, path, accel_range_g, gyro_range_dps) -> dict:
        """Every log of a dump through the model, in memory. Too-short logs
        and logs that can't be classified get a one-line reason instead."""
        from ..ml.capture_analysis import analyze

        res, _ = read_capture(lambda: log_dump.read_dump(path))
        model = self._model()
        out = {}
        for log in res.logs:
            if log.too_short:
                out[log.number] = TOO_SHORT_TEXT
                continue
            try:
                rec = log_dump.to_recording(log, accel_range_g=accel_range_g,
                                            gyro_range_dps=gyro_range_dps)
                out[log.number] = analyze(rec, model)
            except CaptureError as e:
                out[log.number] = str(e)
        return out

    def _import_dump(self, path, requests):
        if self._writer is None:
            raise CaptureImportError("the database isn't available, so nothing can be imported")
        try:
            return import_dump(path, requests, classifier=self._model(), writer=self._writer,
                               **self._import_kwargs)
        except DumpImportError as e:
            return DumpRefusal(str(e), e.problems)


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
        self.worker.dump_analyzed.connect(self._on_dump_analyzed)
        self.worker.dump_imported.connect(self._on_dump_imported)

        self._path: Path | None = None
        self._mtime_ms: int | None = None
        self._analysis = None
        self._start_ms: int | None = None
        self._pending: tuple[str, int] | None = None
        # Dump mode (a watch dump is loaded): the parsed dump, each log's
        # analysis (or why it has none), its start, and what Import did.
        self._dump = None
        self._dump_analyses: dict[int, object] = {}
        self._dump_starts: dict[int, int] = {}
        # log number -> (imported?, result text) after an Import
        self._dump_result: dict[int, tuple[bool, str]] = {}
        self._dump_unticked: set[int] = set()   # logs the user unticked; kept unticked
        self._dump_importing: set[int] = set()  # logs of the dump Import now running
        # Range combos this view set to the dump defaults (not the user):
        # a single file loaded next goes back to "Choose…" for them.
        self._preset_combos: list[QComboBox] = []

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
        self.wearer.textChanged.connect(self._on_wearer_changed)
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
        self._form, self._label_box = form, label_box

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
        self._start_box = start_box
        card.body().addLayout(form)
        card.body().addWidget(self._build_dump_panel())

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

    def _build_dump_panel(self) -> QWidget:
        """The per-log table a watch dump gets instead of one start and label."""
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        lay.addWidget(heading("Logs in this dump"))
        self.dump_warnings_label = QLabel("")
        self.dump_warnings_label.setWordWrap(True)
        self.dump_warnings_label.setStyleSheet(f"color: {self.theme.c('warning')};")
        self.dump_info_label = muted("")
        self.dump_info_label.setWordWrap(True)
        # A new capture replaced a dump whose logs weren't imported (A6).
        self.dump_replaced_label = QLabel("")
        self.dump_replaced_label.setWordWrap(True)
        self.dump_replaced_label.setStyleSheet(f"color: {self.theme.c('warning')};")
        self.dump_replaced_label.hide()
        # What to do next, in one line (_update_dump_controls).
        self.dump_next_label = QLabel("")
        self.dump_next_label.setWordWrap(True)
        self.dump_next_label.setStyleSheet("font-weight: 600;")
        lay.addWidget(self.dump_replaced_label)
        lay.addWidget(self.dump_warnings_label)
        lay.addWidget(self.dump_info_label)
        lay.addWidget(self.dump_next_label)

        self.dump_table = QTableWidget(0, len(DUMP_COLUMNS))
        self.dump_table.setObjectName("DataTable")          # theme.py's data-table styles
        self.dump_table.setAlternatingRowColors(True)
        self.dump_table.setHorizontalHeaderLabels(DUMP_COLUMNS)
        self.dump_table.horizontalHeaderItem(COL_LABEL).setToolTip(LABEL_TOOLTIP)
        self.dump_table.verticalHeader().setVisible(False)
        self.dump_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.dump_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.dump_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        header = self.dump_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(COL_WARNINGS, QHeaderView.Stretch)
        for col in (COL_START, COL_LABEL):            # sized to their editors: _fit_editor_columns
            header.setSectionResizeMode(col, QHeaderView.Interactive)
        self.dump_table.setMinimumHeight(140)
        self.dump_table.itemChanged.connect(self._on_dump_item_changed)
        self.dump_table.currentCellChanged.connect(self._on_dump_row_selected)
        lay.addWidget(self.dump_table)

        self.dump_label_hint = muted(LABEL_HINT)
        self.dump_label_hint.setWordWrap(True)
        lay.addWidget(self.dump_label_hint)
        self.rate_label = muted(rate_caption())
        lay.addWidget(self.rate_label)
        start_row = QHBoxLayout()
        self.dump_now_button = QPushButton("Set to now")
        self.dump_now_button.setObjectName("GhostButton")
        self.dump_now_button.setToolTip("The last log ends now; earlier logs stay back to back "
                                        "before it, clear of existing sessions.")
        self.dump_now_button.clicked.connect(self._on_dump_set_to_now)
        start_row.addWidget(self.dump_now_button)
        start_row.addWidget(muted("Starts are approximate: the watch doesn't record the time."), 1)
        lay.addLayout(start_row)
        self.dump_place_label = QLabel("")
        self.dump_place_label.setWordWrap(True)
        self.dump_place_label.setStyleSheet(f"color: {self.theme.c('warning')};")
        self.dump_place_label.hide()
        self.dump_hint_label = QLabel(OUTSIDE_HINT)
        self.dump_hint_label.setWordWrap(True)
        self.dump_hint_label.setStyleSheet(f"color: {self.theme.c('warning')};")
        self.dump_hint_label.hide()
        lay.addWidget(self.dump_place_label)
        lay.addWidget(self.dump_hint_label)

        # After an Import: one block per imported log with its timeline.
        self.dump_results = QWidget()
        self.dump_results_layout = QVBoxLayout(self.dump_results)
        self.dump_results_layout.setContentsMargins(0, 0, 0, 0)
        self.dump_results.hide()
        lay.addWidget(self.dump_results)
        self.dump_panel = panel
        panel.hide()
        return panel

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
        """Use this capture file (the file picker and a finished USB capture
        call it). A watch dump gets the per-log table; any other log the
        single start and label, as before."""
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
        self.dump_replaced_label.hide()
        if log_dump.looks_like_dump(self._path):
            self._load_dump()
        else:
            self._clear_dump()
            self._unset_preset_ranges()
        self._maybe_analyze()
        self._update_controls()

    def unimported_dump(self) -> tuple[Path, int] | None:
        """The loaded dump and how many of its logs could still be imported
        (not too short, unreadable or already imported), or None if there
        are none -- what a new capture replacing it would drop from view."""
        if self._dump is None:
            return None
        n = sum(1 for log in self._dump.logs if self._blocked_reason(log) is None
                and not self._dump_result.get(log.number, (False, ""))[0])
        return (self._path, n) if n else None

    def note_replaced_dump(self, path, n: int) -> None:
        """Say that a new capture replaced a dump with `n` logs not imported;
        its file is still in the captures folder. Cleared by the next file."""
        name = Path(path).name
        self.dump_replaced_label.setText(
            f"The previous dump ({n} log{'s' if n != 1 else ''}, not imported) is saved in "
            f"captures/dumps as {name} and can be reopened with Choose file….")
        self.dump_replaced_label.setToolTip(str(path))
        self.dump_replaced_label.show()

    def start_ms(self) -> int | None:
        return self._start_ms

    def importing(self) -> bool:
        """True while an Import is being written (a new file would replace
        the form under it)."""
        return self._pending is not None and self._pending[0] in ("import", "dump-import")

    def dump_path(self) -> Path | None:
        """The watch dump in the form, if one is loaded."""
        return self._path if self._dump is not None else None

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
        self._preset_combos = []            # the user has chosen: keep what they see
        self._analysis = None
        self.error_label.setText("")
        if self._dump is not None:
            self._reset_dump_analyses()
        self._maybe_analyze()
        self._update_controls()

    def _ranges(self):
        return self.accel_range.currentData(), self.gyro_range.currentData()

    def _maybe_analyze(self) -> None:
        accel, gyro = self._ranges()
        if self._path is None or accel is None or gyro is None:
            self._pending = None
            self._set_busy(False)
            if self._dump is not None:
                self._refresh_dump_rows()
            return
        if self._dump is not None:
            if not self._dump.logs:
                self._pending = None
                self._set_busy(False)
                return
            rid = self.worker.request_dump_analysis(self._path, accel, gyro)
            self._pending = ("dump-analyze", rid)
            self._refresh_dump_rows()
        else:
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
        if self._dump is not None:
            self._on_dump_import()
            return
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
        if kind == "dump-analyze":
            self._dump_analyses = {}
        if kind == "dump-import":
            # An unexpected error (not a refusal): every log asked for says so.
            for n in self._dump_importing:
                self._dump_result[n] = (False, f"failed: {message}")
            self._dump_importing = set()
        if kind in ("dump-analyze", "dump-import") and self._dump is not None:
            self._refresh_dump_rows()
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
            if kind in ("analyze", "dump-analyze"):
                self._pending = None
                self._analysis = None
                self._dump_analyses = {}
                self._set_busy(False)
                if self._dump is not None:
                    self._refresh_dump_rows()
                self._update_controls()

    def _on_wearer_changed(self, *_args) -> None:
        if self._dump is not None:          # a dump's Import needs a Wearer (A4)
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
        dump = self._dump is not None
        self._form.setRowVisible(self._label_box, not dump)
        self._form.setRowVisible(self._start_box, not dump)
        self.dump_panel.setVisible(dump)
        if dump:
            self._update_dump_controls()
            return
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

    # -- watch dumps -----------------------------------------------------------

    def _clear_dump(self) -> None:
        self._dump = None
        self._dump_analyses, self._dump_starts, self._dump_result = {}, {}, {}
        self._dump_unticked = set()
        self._dump_importing = set()
        self._clear_dump_results()
        self.dump_table.setRowCount(0)
        self.dump_place_label.hide()
        self.dump_hint_label.hide()

    def _load_dump(self) -> None:
        self._clear_dump()
        try:
            res, _ = read_capture(lambda: log_dump.read_dump(self._path))
        except CaptureError as e:
            self.error_label.setText(f"{self._path.name}: {e}")
            return
        self._dump = res
        self._preselect_dump_ranges()
        self._mark_already_imported()
        anchor = self._mtime_ms if self._mtime_ms is not None else self._now_ms()
        starts = log_dump.default_starts(res.logs, anchor)
        self._dump_starts = {log.number: s for log, s in zip(res.logs, starts)}
        self.rate_label.setText(rate_caption())
        self.dump_warnings_label.setText("\n".join(res.warnings))
        self.dump_warnings_label.setVisible(bool(res.warnings))
        info = [dump_summary(res)]
        if res.ignored_lines:
            info.append(f"{res.ignored_lines} other line{'s' if res.ignored_lines != 1 else ''} "
                        "ignored (not readings)")
        if res.empty_logs:
            info.append(f"{res.empty_logs} empty log{'s' if res.empty_logs != 1 else ''} skipped")
        self.dump_info_label.setText(" · ".join(info))
        self._fill_dump_table()
        self._check_dump_overlaps()
        if not res.logs:
            self.error_label.setText(f"{self._path.name}: no readings in this dump")

    def _preselect_dump_ranges(self) -> None:
        """A1: a range still at "Choose…" gets the watch's (the dump
        firmware's power-on defaults), so the analysis starts at once. A
        range the user chose is left alone. Signals are blocked: set_file
        starts the analysis itself."""
        for combo, value in ((self.accel_range, DUMP_ACCEL_RANGE_G),
                             (self.gyro_range, DUMP_GYRO_RANGE_DPS)):
            if combo.currentData() is None:
                combo.blockSignals(True)
                combo.setCurrentIndex(combo.findData(value))
                combo.blockSignals(False)
                self._preset_combos.append(combo)

    def _unset_preset_ranges(self) -> None:
        """A single (older USB-stream) file has no known ranges: any range
        the dump preset, and the user never touched, goes back to "Choose…"."""
        for combo in self._preset_combos:
            combo.blockSignals(True)
            combo.setCurrentIndex(0)
            combo.blockSignals(False)
        self._preset_combos = []

    def _mark_already_imported(self) -> None:
        """Logs whose file is already in imports.csv load as done: greyed
        out, unticked, "already imported as session K" (K from the session
        notes in the database), or RESULT_ORPHAN when no session has it
        any more. Unticked, they're never checked for overlaps either --
        their own session isn't one."""
        try:
            done = self.worker.imported_logs(self._dump)
        except (OSError, csv.Error, CaptureImportError) as e:
            logger.warning("can't read imports.csv to mark imported logs: %s", e)
            return
        if not done:
            return
        try:
            by_sha = {s["sha256"]: s["id"] for s in db.list_imported_sessions(self._db_path)
                      if s["sha256"]}
        except sqlite3.Error as e:
            logger.warning("can't list imported sessions: %s", e)
            by_sha = {}
        for n, sha in done.items():
            sid = by_sha.get(sha)
            self._dump_result[n] = (True, f"already imported as session {sid}" if sid is not None
                                    else RESULT_ORPHAN)

    def _fill_dump_table(self) -> None:
        t = self.dump_table
        t.blockSignals(True)
        t.setRowCount(len(self._dump.logs))
        for r, log in enumerate(self._dump.logs):
            check = QTableWidgetItem()
            check.setData(Qt.UserRole, log.number)
            check.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            check.setCheckState(Qt.Checked)
            t.setItem(r, COL_IMPORT, check)
            for col, text in ((COL_LOG, str(log.number)), (COL_DURATION, fmt_time(log.duration_ms)),
                              (COL_ROWS, f"{log.rows:,}"), (COL_HR, "yes" if log.has_hr else "no"),
                              (COL_WARNINGS, ""), (COL_RESULT, "")):
                t.setItem(r, col, QTableWidgetItem(text))
            edit = QDateTimeEdit(QDateTime.fromMSecsSinceEpoch(self._dump_starts[log.number]))
            edit.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
            edit.setCalendarPopup(True)
            edit.setToolTip(START_TOOLTIP)
            edit.dateTimeChanged.connect(lambda v, n=log.number: self._on_dump_start_edited(n, v))
            t.setCellWidget(r, COL_START, edit)
            label = QComboBox()
            label.setToolTip(LABEL_TOOLTIP)
            label.addItem("unlabeled", None)
            for c in CLASSES:
                label.addItem(c, c)
            t.setCellWidget(r, COL_LABEL, label)
        t.blockSignals(False)
        self._refresh_dump_rows()
        self._fit_editor_columns()

    def _fit_editor_columns(self) -> None:
        """Widen Approximate start and Label to their editors. Content-based
        sizing doesn't count the cell's padding, which comes off the editor
        and cut its text short ("2026-12-01 16:13:1", "unlabele"). Never
        narrower than the header's own text ("Your label (optional)")."""
        t = self.dump_table
        metrics = t.horizontalHeader().fontMetrics()
        for col in (COL_START, COL_LABEL):
            hints = [t.cellWidget(r, col).sizeHint().width() for r in range(t.rowCount())
                     if t.cellWidget(r, col) is not None]
            if hints:
                header = metrics.horizontalAdvance(DUMP_COLUMNS[col]) + 2 * HEADER_PAD_X + 2
                t.setColumnWidth(col, max(max(hints) + 2 * DATA_TABLE_PAD_X + 2, header))  # + grid line

    def showEvent(self, event) -> None:  # noqa: N802
        # The stylesheet may change the editors' size hints once they are shown.
        super().showEvent(event)
        if self._dump is not None:
            self._fit_editor_columns()

    def _blocked_reason(self, log) -> str | None:
        """Why a log can't be imported now (too short, or the model can't read it)."""
        if log.too_short:
            return TOO_SHORT_TEXT
        a = self._dump_analyses.get(log.number)
        return a if isinstance(a, str) else None

    def _refresh_dump_rows(self) -> None:
        """Warnings, results and the Import checkbox of every row: a row that
        can be imported is ticked unless the user unticked it; one that
        can't (too short, unreadable, already imported) is unticked."""
        t = self.dump_table
        t.blockSignals(True)
        for r, log in enumerate(self._dump.logs):
            reason = self._blocked_reason(log)
            warnings = [reason] if reason else []
            if log.lost_lines:
                warnings.append(log_dump.lost_lines_warning(log.lost_lines))
            if not log.ended:
                warnings.append("no end row: may be incomplete")
            t.item(r, COL_WARNINGS).setText("; ".join(warnings))
            t.item(r, COL_WARNINGS).setToolTip("; ".join(warnings))
            ok, _ = self._dump_result.get(log.number, (False, ""))
            text = self._result_text(log, reason)
            result = t.item(r, COL_RESULT)
            result.setText(text)
            result.setToolTip(text)
            # A log that can't be imported keeps its reason greyed out.
            result.setFlags(Qt.ItemIsSelectable if reason and not ok
                            else Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            importable = reason is None and not ok
            check = t.item(r, COL_IMPORT)
            flags = Qt.ItemIsUserCheckable | Qt.ItemIsSelectable
            check.setFlags(flags | Qt.ItemIsEnabled if importable else flags)
            if not importable:
                check.setCheckState(Qt.Unchecked)
            else:
                check.setCheckState(Qt.Unchecked if log.number in self._dump_unticked
                                    else Qt.Checked)
            # B1: a greyed row says why when hovered (its Result text);
            # cleared again once the row can be imported.
            check.setToolTip("" if importable else text)
            for col, own_tip in ((COL_START, START_TOOLTIP), (COL_LABEL, LABEL_TOOLTIP)):
                editor = t.cellWidget(r, col)
                editor.setEnabled(not ok)
                editor.setToolTip(text if ok else own_tip)
        t.blockSignals(False)

    def _result_text(self, log, reason: str | None) -> str:
        """A2: a row's Result is never blank. What Import did, if it has
        run; otherwise where the log stands (needs ranges, analyzing, what
        the model says, or why it can't be imported)."""
        if log.number in self._dump_result:
            return self._dump_result[log.number][1]
        kind = self._pending[0] if self._pending else None
        if kind == "dump-import" and log.number in self._dump_importing:
            return RESULT_IMPORTING
        if reason:
            return reason
        accel, gyro = self._ranges()
        if accel is None or gyro is None:
            return RESULT_CHOOSE_RANGES
        if kind == "dump-analyze":
            return RESULT_ANALYZING
        a = self._dump_analyses.get(log.number)
        if a is None or not a.counts:
            return RESULT_NOT_ANALYZED
        top, k = collections.Counter(a.counts).most_common(1)[0]
        return f"not imported · model: {top} {k}/{len(a.rows)}"

    def _reset_dump_analyses(self) -> None:
        self._dump_analyses = {}
        self._refresh_dump_rows()

    def checked_logs(self) -> list[int]:
        """Numbers of the logs ticked for Import (and allowed to be)."""
        out = []
        for r in range(self.dump_table.rowCount()):
            item = self.dump_table.item(r, COL_IMPORT)
            if item.checkState() == Qt.Checked and item.flags() & Qt.ItemIsEnabled:
                out.append(item.data(Qt.UserRole))
        return out

    def _log(self, number: int):
        return next(log for log in self._dump.logs if log.number == number)

    def _on_dump_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == COL_IMPORT:
            if item.flags() & Qt.ItemIsEnabled:          # the user's own tick or untick
                n = item.data(Qt.UserRole)
                if item.checkState() == Qt.Checked:
                    self._dump_unticked.discard(n)
                else:
                    self._dump_unticked.add(n)
            self._check_dump_overlaps()
            self._update_controls()

    def _on_dump_row_selected(self, row: int, *_args) -> None:
        if self._dump is None or not (0 <= row < len(self._dump.logs)):
            return
        log = self._dump.logs[row]
        a = self._dump_analyses.get(log.number)
        if a is not None and not isinstance(a, str):
            self.show_review(review_from_analysis(a, f"{self._path.name} · log {log.number}"))

    def _on_dump_start_edited(self, number: int, value: QDateTime) -> None:
        self._dump_starts[number] = value.toMSecsSinceEpoch()
        self._check_dump_overlaps()

    def _set_dump_starts(self, starts: dict[int, int]) -> None:
        self._dump_starts.update(starts)
        for r, log in enumerate(self._dump.logs):
            edit = self.dump_table.cellWidget(r, COL_START)
            edit.blockSignals(True)
            edit.setDateTime(QDateTime.fromMSecsSinceEpoch(int(self._dump_starts[log.number])))
            edit.blockSignals(False)

    def _on_dump_set_to_now(self) -> None:
        """The whole dump, still back to back, ending now -- or earlier, clear
        of existing sessions (place_session on the dump's total span)."""
        if not self._dump or not self._dump.logs:
            return
        total = sum(log.duration_ms for log in self._dump.logs)
        start, moved = place_session(total, self._now_ms(), self._spans())
        starts = log_dump.default_starts(self._dump.logs, start + total)
        self._set_dump_starts({log.number: s for log, s in zip(self._dump.logs, starts)})
        self._check_dump_overlaps()
        if moved:
            self.dump_place_label.setText(f"Moved earlier to avoid overlapping {_sessions_text(moved)}")
            self.dump_place_label.show()

    def _check_dump_overlaps(self) -> None:
        """Warn (don't block) when a ticked log overlaps a session, and when a
        start is outside the Dashboard's range, as for a single file."""
        if self._dump is None:
            return
        spans, now = self._spans(), self._now_ms()
        msgs, outside = [], False
        lo, hi = queries.resolve_range(DASHBOARD_RANGE, now)
        for n in self.checked_logs():
            start, duration = self._dump_starts[n], self._log(n).duration_ms
            hits = overlapping(start, duration, spans, now)
            if hits:
                msgs.append(f"log {n} overlaps {_sessions_text(hits)}")
            outside = outside or not (lo <= start < hi)
        if msgs:
            text = "; ".join(msgs)
            self.dump_place_label.setText(f"{text[0].upper()}{text[1:]}. Import will still keep "
                                          "them, but both will count on the Dashboard.")
        self.dump_place_label.setVisible(bool(msgs))
        self.dump_hint_label.setVisible(outside)

    def _on_dump_analyzed(self, rid: int, analyses) -> None:
        if self._pending != ("dump-analyze", rid):
            return
        self._pending = None
        self._set_busy(False)
        self._dump_analyses = dict(analyses)
        self._refresh_dump_rows()
        for r, log in enumerate(self._dump.logs):
            if not isinstance(self._dump_analyses.get(log.number), (str, type(None))):
                self.dump_table.selectRow(r)
                self._on_dump_row_selected(r)
                break
        self._check_dump_overlaps()
        self._update_controls()

    def _on_dump_import(self) -> None:
        accel, gyro = self._ranges()
        base = dict(accel_range_g=accel, gyro_range_dps=gyro, wearer=self.wearer.text(),
                    wrist=self.wrist.currentData(), orientation=self.orientation.currentData(),
                    uploaded_by=self.uploaded_by.text(), notes=self.notes.text())
        rows = {self.dump_table.item(r, COL_IMPORT).data(Qt.UserRole): r
                for r in range(self.dump_table.rowCount())}
        requests = {n: ImportRequest(**base,
                                     label=self.dump_table.cellWidget(rows[n], COL_LABEL).currentData(),
                                     started_at_ms=self._dump_starts[n])
                    for n in self.checked_logs()}
        self.error_label.setText("")
        self.status_label.setText("")
        for n in requests:
            self._dump_result.pop(n, None)
        self._dump_importing = set(requests)
        rid = self.worker.request_dump_import(self._path, requests)
        self._pending = ("dump-import", rid)
        self._refresh_dump_rows()
        self._set_busy(True)
        self.cancel_button.hide()             # a dump import can't be cancelled
        self._update_controls()

    def _on_dump_imported(self, rid: int, outcome) -> None:
        if self._pending != ("dump-import", rid):
            return
        self._pending = None
        self._dump_importing = set()
        self._set_busy(False)
        if isinstance(outcome, DumpRefusal):
            for n, why in outcome.problems.items():
                self._dump_result[n] = (False, f"would be refused: {why}")
            self.error_label.setText(outcome.message[:1].upper() + outcome.message[1:])
        else:
            ok = [o for o in outcome if o.result is not None]
            bad = [o for o in outcome if o.result is None]
            for o in ok:
                self._dump_result[o.number] = (True, f"imported as session {o.result.session_id}")
                self._add_dump_result(o)
            for o in bad:
                self._dump_result[o.number] = (False, f"failed: {o.error}")
            self.status_label.setText(f"Imported {len(ok)} of {len(outcome)} "
                                      f"log{'s' if len(outcome) != 1 else ''}.")
            if bad:
                self.error_label.setText("; ".join(f"Log {o.number} failed: {o.error}" for o in bad)
                                         + ". It can be imported again.")
            if ok:
                last = ok[-1].result
                self.show_review(review_from_analysis(last.analysis, Path(last.stored_path).name))
                self.refresh_previous()
                self.data_changed.emit()
        self._refresh_dump_rows()
        self._check_dump_overlaps()
        self._update_controls()

    def _add_dump_result(self, outcome) -> None:
        res = outcome.result
        title = muted(f"Log {outcome.number} · session {res.session_id} · "
                      f"{Path(res.stored_path).name}")
        title.setToolTip(res.stored_path)
        chart = TimelineChart(self.theme)
        chart.set_segments(res.analysis.segments)
        self.dump_results_layout.addWidget(title)
        self.dump_results_layout.addWidget(chart)
        self.dump_results.show()

    def _clear_dump_results(self) -> None:
        while self.dump_results_layout.count():
            w = self.dump_results_layout.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.dump_results.hide()

    def _update_dump_controls(self) -> None:
        accel, gyro = self._ranges()
        needs_ranges = accel is None or gyro is None
        self.why_label.hide()                     # the next-step line says it, above the table
        checked = self.checked_logs()
        wearer = bool(self.wearer.text().strip())
        self.import_button.setEnabled(not needs_ranges and bool(self._dump_analyses)
                                      and self._pending is None and bool(checked) and wearer)
        self.dump_now_button.setEnabled(bool(self._dump.logs) and self._pending is None)
        text = self._next_step_text(needs_ranges, checked, wearer)
        self.dump_next_label.setText(text)
        self.dump_next_label.setVisible(bool(text))

    def _next_step_text(self, needs_ranges: bool, checked: list[int], wearer: bool) -> str:
        """A4: one plain line saying what to do next (or why Import is off).
        The pre-flight check in import_dump stays as the backstop."""
        if not self._dump.logs:
            return ""                             # the error line says there are no readings
        if needs_ranges:
            return "Choose both sensor ranges to analyze the logs."
        kind = self._pending[0] if self._pending else None
        if kind == "dump-analyze":
            return "Analyzing the logs…"
        if kind == "dump-import":
            return "Importing…"
        if not self._dump_analyses:
            return "The logs couldn't be analyzed (see the error below). Change a range to try again."
        importable = [r for r in range(self.dump_table.rowCount())
                      if self.dump_table.item(r, COL_IMPORT).flags() & Qt.ItemIsEnabled]
        if not importable:
            if any(ok for ok, _ in self._dump_result.values()):
                return ("Every log that can be imported is in. "
                        "Open them from Previous imports or Sessions.")
            return "None of these logs can be imported; see Warnings."
        if not checked:
            return "Tick at least one log to import."
        n = len(checked)
        ready = f"{n} log{'s' if n != 1 else ''} ready."
        if not wearer:
            return f"{ready} Enter a Wearer to import."
        return f"{ready} Click Import to add {'it as a session' if n == 1 else 'them as sessions'}."
