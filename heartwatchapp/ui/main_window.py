"""HeartWatchApp — the QMainWindow shell.

Layout: sidebar (64px) · [ topbar / QStackedWidget / AI bar ] on the right.

The window owns the live data source and the RecordingController
(recording/controller.py), not the Live Monitor view: toggling the theme
rebuilds every view, and a recording in progress must carry on through
that. The same goes for the serial capture panel (SerialCaptureWidget,
shown on the Import & review page): its reader thread must survive a theme
toggle, so the window creates it once and moves it into each rebuilt page.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .. import config
from ..data.writer import DatabaseWriter
from ..llm.worker import LlmWorker
from ..ml.dump_import import save_raw_dump
from ..ml.log_dump import STILL_LOGGING_TEXT, read_dump
from ..recording.controller import RecordingController
from ..sources.base import DataSource
from ..sources.dummy import DummySource
from .ai_bar import AiBar
from .dashboard import DashboardView
from .import_view import ImportView, ImportWorker, dump_summary
from .live_monitor import LiveMonitorView
from .ml_view import MlView
from .sessions import SessionsView
from .serial_capture_widget import SerialCaptureWidget
from .settings import SettingsView
from .sidebar import Sidebar
from .theme import PAD_CONTENT, Theme
from .topbar import Topbar
from .widgets import Card, heading, muted

logger = logging.getLogger("heartwatch.serial")

SECTION_META = [
    ("Dashboard", "Today's overview"),
    ("Live Monitor", "Streaming from MAX30101 · MPU-9250"),
    ("Sessions", "Past recorded sessions"),
    ("ML / Activity", "Model status and training pipeline"),
    ("Import & review", "Import a saved watch log and review what the model saw"),
    ("Settings", "Pairing, streaming, data export"),
]

# How often the AI pill re-checks Ollama (a `list` call, which never loads
# the model): quickly while it's unavailable, so the pill turns "ready"
# soon after Ollama starts, and rarely once it's up.
HEALTH_PING_UNAVAILABLE_MS = 5_000
HEALTH_PING_READY_MS = 45_000


def now_ms() -> int:
    """When a serial capture finished (epoch ms); patched in tests."""
    return int(time.time() * 1000)


class HeartWatchApp(QMainWindow):
    def __init__(
        self,
        theme: Theme,
        writer: DatabaseWriter | None = None,
        llm_worker: LlmWorker | None = None,
        source: DataSource | None = None,
        clock: Callable[[], int] | None = None,
        import_options: dict | None = None,
    ):
        """`source`: where live readings come from (default: DummySource).
        `clock`: the recording controller's clock in epoch ms (default: the
        real one); tests pass a fake source and clock. `import_options`:
        repo_root / captures_dir / tracked_manifest for saved dumps and
        imports (default: config's); tests point them at scratch folders."""
        super().__init__()
        self.theme = theme
        self.writer = writer
        self.llm_worker = llm_worker
        self.import_options = dict(import_options or {})
        self.saved_dump_path: Path | None = None
        self.setWindowTitle("HeartWatch")
        self.resize(1180, 780)
        self.setMinimumSize(940, 640)

        root = QWidget()
        root.setObjectName("RootWidget")
        from PySide6.QtWidgets import QHBoxLayout

        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        self.sidebar = Sidebar(theme)
        self.sidebar.section_changed.connect(self._go_to_section)
        h.addWidget(self.sidebar)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(0)

        self.topbar = Topbar(theme)
        self._health_timer: QTimer | None = None
        if self.llm_worker is not None:
            self.llm_worker.health_checked.connect(self._on_health_checked)
            # The ping only matters when the AI bar may use the model.
            if config.ask_mode() != config.ASK_MODE_RULES:
                self._health_timer = QTimer(self)
                self._health_timer.setInterval(HEALTH_PING_UNAVAILABLE_MS)
                self._health_timer.timeout.connect(self.llm_worker.check_health)
                self._health_timer.start()
        rv.addWidget(self.topbar)

        self.stack = QStackedWidget()
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(self.stack)
        rv.addWidget(self.scroll, 1)

        self.ai_bar = AiBar(theme, self.llm_worker)
        rv.addWidget(self.ai_bar)

        h.addWidget(right, 1)
        self.setCentralWidget(root)

        self.source = source if source is not None else DummySource()
        self.recording = RecordingController(self.source, writer, clock=clock, parent=self)
        self.recording.recording_finished.connect(self._on_data_changed)
        # The developer panel never offers the session being recorded for
        # deletion, so it re-lists sessions when a recording starts or stops.
        self.recording.state_changed.connect(self._on_recording_state_changed)

        # USB serial capture: owned by the window (see the module docstring).
        self.serial_capture = SerialCaptureWidget(parent=self)
        # The theme's button styles: Capture is the main action (and Accent
        # has a disabled look); Stop and Refresh are secondary.
        self.serial_capture.button.setObjectName("AccentButton")
        for b in (self.serial_capture.stop_button, self.serial_capture.refresh_button):
            b.setObjectName("GhostButton")
        self.serial_capture.capture_finished.connect(self._on_serial_capture_finished)
        self.serial_capture.dump_finished.connect(self._on_serial_dump_finished)
        # The top bar's pill: "Connected · <port>" while the panel has the
        # watch's port open, "Disconnected" otherwise.
        self.serial_capture.port_open_changed.connect(self.topbar.set_connection)
        self.serial_lines: list[str] = []

        self._build_views()
        self._go_to_section(0)
        # The Live Monitor previews straight away; nothing is saved until Start.
        self.recording.start_preview()

    # -- views ---------------------------------------------------------
    def _build_views(self) -> None:
        # Unhook the old Live Monitor from the recording controller before it
        # is torn down; the controller (and any recording) carries on.
        if getattr(self, "live", None) is not None:
            self.live.detach()
        # Take the serial panel out of its old page, which is about to be
        # deleted. (deleteLater alone would spare it, since _import_page moves
        # it into the new page first; this keeps it safe if that ever
        # becomes an immediate delete.)
        self.serial_capture.setParent(self)

        while self.stack.count():
            w = self.stack.widget(0)
            self.stack.removeWidget(w)
            w.deleteLater()

        self.dashboard = DashboardView(self.theme)
        self.live = LiveMonitorView(self.theme, self.recording)
        self.sessions = SessionsView(self.theme, self.llm_worker)
        self.ml = MlView(self.theme)
        # A watch dump loaded in the old form is loaded again in the new one,
        # so a theme switch doesn't drop a capture that isn't imported yet.
        old = getattr(self, "importer", None)
        carry = old.dump_path() if old is not None else None
        self.importer = ImportView(self.theme, self.writer,
                                   worker=ImportWorker(self.writer, import_kwargs=self.import_options))
        self.importer.data_changed.connect(self._on_data_changed)
        if carry is not None and carry.is_file():
            self.importer.set_file(carry)
        self.settings = SettingsView(
            self.theme, self.writer, recording_session_id=lambda: self.recording.session_id
        )
        self.settings.theme_toggled.connect(self._toggle_theme)
        self.settings.data_changed.connect(self._on_data_changed)

        for view in (self.dashboard, self.live, self.sessions, self.ml,
                     self._import_page(), self.settings):
            self.stack.addWidget(self._pad(view))

    def _import_page(self) -> QWidget:
        """Import & review: the serial capture card on top, then the import view."""
        card = Card()
        card.add(heading("Capture from the watch over USB"))
        card.add(muted("Pick the watch's port, then Capture: reads its log dump until it "
                       "goes quiet, or until you press Stop."))
        card.add(self.serial_capture)
        self.serial_capture.show()

        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(16)
        lay.addWidget(card)
        lay.addWidget(self.importer)
        return page

    def _on_serial_capture_finished(self, lines: list) -> None:
        """A serial capture ended with at least one line (finished, or
        stopped: a stopped dump is still the only copy). Save the raw dump
        straight away, then open it in Import & review. If the save fails,
        say so in a dialog; the lines stay on self.serial_lines."""
        saved = self._save_serial_lines(lines)
        if saved is not None:
            self._open_saved_dump(*saved)

    def _on_serial_dump_finished(self, lines: list, end: int) -> None:
        """Keep listening: a dump just ended (it cleared the watch), so save
        it now, the same way, and tell the panel; listening goes on. If the
        save fails the panel keeps the lines and Stop tries again."""
        saved = self._save_serial_lines(lines)
        if saved is None:
            return
        self.serial_capture.mark_saved(end)
        self._open_saved_dump(*saved, listening=True)

    def _save_serial_lines(self, lines: list):
        """Save the lines as a raw dump: (path, parsed dump), or None after
        saying why it couldn't be saved."""
        self.serial_lines = list(lines)
        logger.info("Serial capture finished: %d lines from %s",
                    len(self.serial_lines), self.serial_capture.port)
        status = self.serial_capture.status
        try:
            path = save_raw_dump(self.serial_lines, now_ms(),
                                 captures_dir=self.import_options.get("captures_dir"),
                                 repo_root=self.import_options.get("repo_root", config.REPO_ROOT))
            res, _ = read_dump(path)
        except Exception as e:  # noqa: BLE001 - any failure must be seen, never lost silently
            logger.exception("couldn't save the serial capture")
            reason = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
            status.setText(f"Not saved — {len(self.serial_lines)} lines kept in memory.")
            status.setToolTip("")
            QMessageBox.critical(
                self, "Couldn't save the capture",
                f"The capture couldn't be saved to a file: {reason}\n\n"
                f"Its {len(self.serial_lines)} lines are kept in memory until the next capture "
                "or until the app closes. The watch's memory was cleared by the dump, so don't "
                "close the app before fixing this (e.g. free some disk space) and capturing again.")
            return None
        self.saved_dump_path = path
        return path, res

    def _open_saved_dump(self, path, res, *, listening: bool = False) -> None:
        """Say it's saved and open it in Import & review. The capture panel is
        on that page, so going there never stops listening; but a running
        Import keeps its form, and the status says where to find the file."""
        status = self.serial_capture.status
        text = STILL_LOGGING_TEXT if res.still_logging else f"Saved — {dump_summary(res)} · {path.name}"
        busy = listening and self.importer.importing()
        if busy:
            text += (f" · An import is running: open {path.name} in Import & review "
                     "when it's done")
        if listening:
            text += " · Still listening — press Stop to finish."
        status.setText(text)
        status.setToolTip(str(path))
        if busy:
            return
        self._go_to_section([title for title, _ in SECTION_META].index("Import & review"))
        # Keep listening: the next visitor's dump still loads, but the logs of
        # the one it replaces aren't dropped silently (its file is kept).
        previous = self.importer.unimported_dump()
        self.importer.set_file(path)
        if previous is not None and Path(previous[0]).resolve() != Path(path).resolve():
            self.importer.note_replaced_dump(*previous)

    def _on_health_checked(self, status) -> None:
        self.topbar.set_ai_status(status.ready, status.message, status.daemon_reachable)
        if self._health_timer is not None:
            self._health_timer.setInterval(
                HEALTH_PING_READY_MS if status.ready else HEALTH_PING_UNAVAILABLE_MS
            )

    def _on_data_changed(self) -> None:
        """Seeding or deleting a session from the developer panel, or a
        recording finishing, should be reflected immediately without
        switching sections."""
        if hasattr(self.dashboard, "refresh"):
            self.dashboard.refresh()
        if hasattr(self.sessions, "refresh"):
            self.sessions.refresh()

    def _on_recording_state_changed(self, *_args) -> None:
        self.settings.recording_changed()

    def shutdown(self) -> None:
        """Called once, from app.aboutToQuit, before the writer thread stops:
        a recording in progress is stopped and saved, then the source stops.
        Then the serial panel is closed: a capture in progress is told to
        stop and waited for (a fraction of a second)."""
        self.recording.shutdown()
        self.serial_capture.close()

    def closeEvent(self, event) -> None:
        # Child widgets get no close event of their own; stop a serial
        # capture here too (shutdown() does it again on quit, harmlessly).
        self.serial_capture.close()
        super().closeEvent(event)

    def _pad(self, view: QWidget) -> QWidget:
        wrap = QWidget()
        lay = QVBoxLayout(wrap)
        lay.setContentsMargins(PAD_CONTENT, PAD_CONTENT, PAD_CONTENT, PAD_CONTENT)
        lay.addWidget(view)
        return wrap

    def _go_to_section(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        title, subtitle = SECTION_META[idx]
        self.topbar.set_section(title, subtitle)
        btn = self.sidebar.group.button(idx)
        if btn is not None and not btn.isChecked():
            btn.setChecked(True)
            self.sidebar.restyle()

    # -- theme -------------------------------------------------------
    def _toggle_theme(self) -> None:
        from PySide6.QtWidgets import QApplication

        self.theme.toggle()
        current = self.stack.currentIndex()
        QApplication.instance().setStyleSheet(self.theme.stylesheet())
        self.sidebar.restyle()
        self._build_views()
        self.sidebar.group.button(current).setChecked(True)
        self._go_to_section(current)
