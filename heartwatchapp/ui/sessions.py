"""Section 3 — Sessions. Filterable history backed by data/queries.py's
list_sessions() (Avg/Peak BPM computed by data/stats.py, like the
Dashboard's); double-clicking a row opens a detail dialog backed by
get_session_timeline(). The dialog has two tabs: "Summary" (the numbers
and the session summary) and "Log report" (ui/log_report_view.py: the
header and the movement, model and heart-rate charts), built the first
time that tab is opened.
"""

from __future__ import annotations

import datetime
import logging

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QScrollArea,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import config
from ..data import db, dump_sessions, log_report, queries, stats
from ..data.dump_sessions import HR_CAP_NOTE
from ..llm.worker import LlmWorker
from .log_report_view import LogReportView
from .theme import Theme
from ..ml import spec
from .widgets import (Card, Divider, PlaceholderState, clear_layout, heading, muted,
                      session_title)

# Filter text -> data/queries.py range name, so "Last 7 days" means the same
# calendar days here as on the Dashboard.
DATE_RANGES = {"Last 7 days": "last_7_days", "Last 30 days": "last_30_days", "All time": "all"}
ACTIVITY_FILTERS = ["All activities", "Sitting", "Walking", "Standing", "Running"]

# How long the session detail dialog waits for an AI summary before giving
# up and showing plain numbers. A cold model load takes ~2.3s on the dev
# M2, so this only fires if something is genuinely wrong.
SUMMARY_TIMEOUT_MS = 10_000
GENERATING_TEXT = "Generating summary…"
# Shown instead of calling the LLM when stats.is_summarizable() is False --
# the session is too short, has too few HR samples, or has no activity
# predictions yet. Worded to be true for all three.
NOT_ENOUGH_DATA_TEXT = "Not enough data for a generated summary yet."

# After a watch-dump session's Avg / Peak BPM in the table; the note under
# the table starts with the same mark.
HR_CAP_MARK = " *"

logger = logging.getLogger("heartwatch.llm")
report_logger = logging.getLogger("heartwatch.report")


def _note(text: str):
    """A muted, word-wrapped note. Always placed inside a Card: muted text
    on a card's surface passes WCAG AA in both themes (tests/test_theme.py's
    contrast helper; see tests/test_demo_polish.py)."""
    label = muted(text)
    label.setWordWrap(True)
    return label


def _format_dt(ts_ms: int | None) -> str:
    if ts_ms is None:
        return "--"
    return datetime.datetime.fromtimestamp(ts_ms / 1000).strftime("%b %d, %H:%M")


def _format_duration(duration_s: float) -> str:
    if duration_s >= 3600:
        return f"{duration_s / 3600:.1f} hr"
    return f"{duration_s / 60:.0f} min"


class SessionsView(QWidget):
    def __init__(
        self,
        theme: Theme,
        llm_worker: LlmWorker | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.theme = theme
        self.llm_worker = llm_worker

        self._root = QVBoxLayout(self)
        self._root.setContentsMargins(0, 0, 0, 0)
        self._root.setSpacing(16)

        # -- filter bar --
        filters = Card(pad=12)
        row = QHBoxLayout()
        row.setSpacing(10)
        self._date_filter = QComboBox()
        self._date_filter.addItems(list(DATE_RANGES.keys()))
        self._date_filter.currentIndexChanged.connect(self.refresh)
        self._type_filter = QComboBox()
        self._type_filter.addItems(ACTIVITY_FILTERS)
        self._type_filter.currentIndexChanged.connect(self.refresh)
        row.addWidget(muted("Filter"))
        row.addWidget(self._date_filter)
        row.addWidget(self._type_filter)
        row.addStretch(1)
        holder = QWidget()
        holder.setLayout(row)
        filters.body().addWidget(holder)
        self._root.addWidget(filters)

        self._content = QVBoxLayout()
        self._root.addLayout(self._content, 1)

        self.refresh()

    def refresh(self) -> None:
        clear_layout(self._content)

        range_name = DATE_RANGES[self._date_filter.currentText()]
        activity = self._type_filter.currentText()
        activity_filter = None if activity == "All activities" else activity

        sessions = queries.list_sessions(
            limit=100, activity_filter=activity_filter, range_name=range_name
        )

        if not sessions:
            empty = Card()
            empty.body().addWidget(
                PlaceholderState(
                    "No sessions recorded yet",
                    "Recorded sessions will appear here once the device streams "
                    "data into SQLite, or after seeding one from "
                    "Settings -> Developer -> Seed demo session.",
                    self.theme,
                )
            )
            self._content.addWidget(empty, 1)
            return

        card = Card()
        table = QTableWidget(len(sessions), 6)
        table.setHorizontalHeaderLabels(
            ["Started", "Duration", "Activity", "Samples", "Avg BPM", "Peak BPM"]
        )
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectRows)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for row_idx, s in enumerate(sessions):
            # A watch-dump session's heart rate is capped (data/dump_sessions.py):
            # mark its numbers, and explain the mark under the table.
            mark = HR_CAP_MARK if s.get("hr_capped") else ""
            avg_bpm = f"{s['avg_bpm']:.0f}{mark}" if s["avg_bpm"] is not None else "--"
            peak_bpm = f"{s['peak_bpm']:.0f}{mark}" if s["peak_bpm"] is not None else "--"
            values = [
                _format_dt(s["started_at"]),
                _format_duration(s["duration_s"]),
                _activity_cell(s),
                str(s["sample_count"]),
                avg_bpm,
                peak_bpm,
            ]
            for col, text in enumerate(values):
                table.setItem(row_idx, col, QTableWidgetItem(text))

        session_ids = [s["id"] for s in sessions]
        table.cellDoubleClicked.connect(
            lambda r, _c, ids=session_ids: self._open_detail(ids[r])
        )
        card.body().addWidget(heading(f"{len(sessions)} session(s) · double-click for detail"))
        card.body().addWidget(table)
        if any(s.get("hr_capped") for s in sessions):
            card.body().addWidget(_note(f"{HR_CAP_MARK.strip()} {HR_CAP_NOTE}"))
        self._content.addWidget(card, 1)

    def _open_detail(self, session_id: int) -> None:
        dlg = SessionDetailDialog(session_id, self.theme, self.llm_worker, self)
        dlg.exec()
        # One dialog per double-click; free it once closed instead of
        # letting closed dialogs pile up as children of this view.
        dlg.deleteLater()


def _activity_cell(s: dict) -> str:
    """The Sessions table's Activity column: the label, "Imported · mostly
    Walking" for an unlabeled import, else "Unlabeled"."""
    title, activity = session_title(s["label"], s.get("device_id"), s.get("mostly"), s.get("name"))
    return title if activity else "Unlabeled"


def _matching_range(scale, table: dict) -> float | None:
    for value, counts in table.items():
        if scale and abs(scale * counts - 1) < 1e-9:
            return value
    return None


def ranges_text(accel_scale, gyro_scale) -> str:
    """"±2 g / ±250 °/s" from a session's stored scales (spec's sensitivity
    tables); scales that match no sensor range are shown as numbers."""
    if accel_scale is None or gyro_scale is None:
        return "unknown"
    g = _matching_range(accel_scale, spec.ACCEL_COUNTS_PER_G)
    d = _matching_range(gyro_scale, spec.GYRO_COUNTS_PER_DPS)
    if g is None or d is None:
        return f"accel x{accel_scale:g}, gyro x{gyro_scale:g}"
    return f"±{g:g} g / ±{d:g} °/s"


class SessionDetailDialog(QDialog):
    def __init__(
        self,
        session_id: int,
        theme: Theme,
        llm_worker: LlmWorker | None = None,
        parent: QWidget | None = None,
        report_kwargs: dict | None = None,
    ):
        """report_kwargs: passed to data/log_report.py's build_report() (a
        test's db_path, captures_dir, repo_root); none means the app's own."""
        super().__init__(parent)
        self.setWindowTitle(f"Session #{session_id}")
        self.resize(900, 760)
        self._session_id = session_id
        self._llm_worker = llm_worker
        self._theme = theme
        self._report_kwargs = dict(report_kwargs or {})
        self._report_built = False

        timeline = db.get_session_timeline(session_id)
        session = timeline["session"] or {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 20, 20, 20)
        lay.setSpacing(10)

        mostly = None
        if session.get("started_at") is not None:
            end = session.get("ended_at") or session["started_at"]
            mostly = stats.mostly_activity(timeline["predictions"], session["started_at"], end)
        name = (dump_sessions.session_name(session.get("notes"), dump_sessions.import_notes())
                if session.get("device_id") == db.IMPORT_DEVICE_ID else None)
        title, _ = session_title(session.get("label"), session.get("device_id"), mostly, name)
        lay.addWidget(heading(f"Session #{session_id} · {title}"))
        if name:
            lay.addWidget(muted(f"Notes: {name}"))
        lay.addWidget(
            muted(
                f"Started {_format_dt(session.get('started_at'))} · "
                f"Device: {session.get('device_id') or 'unknown'} · "
                f"Ranges: {ranges_text(session.get('accel_scale'), session.get('gyro_scale'))}"
            )
        )

        # Summary: the counts and the session summary. The heart-rate chart
        # is in the Log report, with the other charts on the same time axis.
        summary = QWidget()
        s_lay = QVBoxLayout(summary)
        s_lay.setContentsMargins(0, 10, 0, 0)
        s_lay.addWidget(
            muted(
                f"IMU samples: {len(timeline['imu'])} · "
                f"HR samples: {len(timeline['hr'])} · "
                f"Predictions: {len(timeline['predictions'])}"
            )
        )
        s_lay.addWidget(Divider())
        s_lay.addWidget(self._summary_card())
        s_lay.addStretch(1)

        # Log report: filled in the first time the tab is opened.
        self._report_scroll = QScrollArea()
        self._report_scroll.setWidgetResizable(True)
        report_page = QWidget()
        self._report_layout = QVBoxLayout(report_page)
        self._report_layout.setContentsMargins(0, 10, 8, 0)
        self._report_scroll.setWidget(report_page)

        self.tabs = QTabWidget()
        self.tabs.addTab(summary, "Summary")
        self.tabs.addTab(self._report_scroll, "Log report")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        lay.addWidget(self.tabs, 1)

    # -- Log report ----------------------------------------------------------
    def _on_tab_changed(self, index: int) -> None:
        if self.tabs.widget(index) is self._report_scroll and not self._report_built:
            self._build_log_report()

    def _build_log_report(self) -> None:
        """Read the session's report (data/log_report.py, read-only) and
        show it; if it can't be read, say why instead."""
        self._report_built = True
        try:
            report = log_report.build_report(self._session_id, **self._report_kwargs)
        except Exception as exc:  # noqa: BLE001 - shown, never a crash
            report_logger.warning("log report for session %s failed: %s", self._session_id, exc)
            card = Card(pad=16)
            card.body().addWidget(_note(f"The Log report couldn't be built: {exc}"))
            self._report_layout.addWidget(card)
            self._report_layout.addStretch(1)
            return
        self._report_layout.addWidget(LogReportView(
            report, self._theme, title=f"Session #{self._session_id}",
            captures_dir=self._report_kwargs.get("captures_dir")))

    # -- Session summary: plain by default, AI-phrased if asked for ------
    #
    # In order: compute the numbers -> HEARTWATCH_SUMMARY_MODE is "plain"
    # (the default; see config.py)? show the app's own sentences and stop
    # -> too little data? show plain numbers and stop -> otherwise ask the
    # LLM worker (which strips, checks, and logs the reply before sending
    # it back) -> show the reply only if it passed, else plain numbers. The
    # whole reply arrives at once, never piece by piece, so nothing
    # unchecked is ever on screen.
    def _summary_card(self) -> Card:
        card = Card(pad=16)
        card.body().addWidget(heading("Session summary"))
        self._summary_label = muted("")
        self._summary_label.setWordWrap(True)
        card.body().addWidget(self._summary_label)
        # Id of the summary request this dialog is still waiting on, or
        # None. Any reply with a different id (or arriving after the
        # timeout or after the dialog closed) is thrown away.
        self._pending_request_id: int | None = None
        self._summary_timer: QTimer | None = None

        try:
            session_stats = stats.compute_session_stats(self._session_id)
        except ValueError:
            self._summary_label.setText("Not enough data to summarize this session yet.")
            return card

        # The raw numbers are always available; the LLM's prose on top of
        # them is optional. This is what's shown if Ollama can't run, if
        # the reply fails validation, or if it takes too long.
        self._fallback_text = stats.format_stats_plain(session_stats)

        # The classifier-confidence caveat is written by the app, not the
        # model, and shown under whichever summary ends up on screen.
        caveat = stats.confidence_caveat(session_stats)
        if caveat:
            caveat_label = muted(caveat)
            caveat_label.setWordWrap(True)
            card.body().addWidget(caveat_label)
        # Likewise the heart-rate note for a watch-dump session: app-written,
        # under whichever summary (plain or AI) ends up on screen.
        hr_note = stats.hr_cap_note(session_stats)
        if hr_note:
            card.body().addWidget(_note(hr_note))

        if config.summary_mode() == config.SUMMARY_MODE_PLAIN:
            # The plain summary IS the summary here, so there's no
            # generated one to be missing -- no "not enough data" note.
            self._summary_label.setText(self._fallback_text)
            return card

        if not stats.is_summarizable(session_stats):
            # Too little data for the model to say anything real -- don't
            # call it at all.
            self._summary_label.setText(f"{self._fallback_text}\n\n{NOT_ENOUGH_DATA_TEXT}")
            return card

        if self._llm_worker is None:
            self._summary_label.setText(self._fallback_text)
            return card

        self._summary_label.setText(GENERATING_TEXT)
        self._llm_worker.summary_finished.connect(self._on_summary_finished)
        self._llm_worker.summary_failed.connect(self._on_summary_failed)
        self._summary_timer = QTimer(self)
        self._summary_timer.setSingleShot(True)
        self._summary_timer.timeout.connect(self._on_summary_timeout)
        self._summary_timer.start(SUMMARY_TIMEOUT_MS)
        self._pending_request_id = self._llm_worker.request_session_summary(session_stats)
        return card

    def _claim_reply(self, request_id: int) -> bool:
        """True (and stops waiting) if `request_id` is the reply this
        dialog is still waiting for; False for anything stale."""
        if self._pending_request_id is None or request_id != self._pending_request_id:
            return False
        self._pending_request_id = None
        if self._summary_timer is not None:
            self._summary_timer.stop()
        return True

    def _on_summary_finished(self, request_id: int, text: str) -> None:
        if not self._claim_reply(request_id):
            return
        self._summary_label.setText(text)

    def _on_summary_failed(self, request_id: int, reason: str) -> None:
        if not self._claim_reply(request_id):
            return
        self._summary_label.setText(
            f"{self._fallback_text}\n\n(AI summary unavailable: {reason}.)"
        )

    def _on_summary_timeout(self) -> None:
        if self._pending_request_id is None:
            return
        logger.warning(
            "summary timed out: session=%s request=%s after %d ms",
            self._session_id,
            self._pending_request_id,
            SUMMARY_TIMEOUT_MS,
        )
        # Forget the request, so a reply that turns up later is discarded.
        self._pending_request_id = None
        self._summary_label.setText(
            f"{self._fallback_text}\n\n(AI summary unavailable: no reply within "
            f"{SUMMARY_TIMEOUT_MS // 1000} seconds.)"
        )

    def done(self, result: int) -> None:
        # Every way of closing a QDialog (Esc, the close button, accept or
        # reject) goes through done(). Stop waiting and drop our signal
        # connections so a late reply for a closed dialog can never try to
        # update a deleted label.
        self._pending_request_id = None
        # The timer exists only if this dialog actually sent a request (and
        # so connected to the worker's signals) -- nothing to undo otherwise.
        if self._summary_timer is not None:
            self._summary_timer.stop()
            for signal, slot in (
                (self._llm_worker.summary_finished, self._on_summary_finished),
                (self._llm_worker.summary_failed, self._on_summary_failed),
            ):
                try:
                    signal.disconnect(slot)
                except (TypeError, RuntimeError):
                    pass
        super().done(result)
