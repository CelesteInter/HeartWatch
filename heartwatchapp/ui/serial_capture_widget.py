"""
Serial capture panel for the HeartWatch host app.

What it does, in plain terms:
  * Pick the watch's port from the dropdown: pyserial's list of serial ports,
    narrowed to USB devices (see is_usb_serial_port), USB modem ports first,
    /dev/cu.usbmodem101 preselected when it's there. "Refresh" re-reads the
    list. With no USB serial ports, Capture is disabled and the status line
    says to plug in the watch.
  * A "Capture serial logs" button starts reading from the watch over USB.
  * While it runs, Capture is disabled, a Stop button appears and the status
    line says it's reading; lines appear in the log box as they arrive.
  * When the watch goes quiet, the status line says it's finished and how many
    lines were captured, and the widget emits `capture_finished(lines)` so the
    rest of the app (e.g. the SQLite import) can use the data.
  * Stop ends the read early: the status says "Stopped — captured N lines.",
    `capture_finished` still fires if any lines came in, and there's no retry
    prompt (the user chose to stop).
  * If nothing was captured, or the port couldn't be opened, the user is asked
    whether to retry.
  * Closing the panel (or the app) sets the same stop signal and then waits
    for the reader, which notices it within about 0.1 s.
  * "Keep listening" (handoff 20), ticked before Capture: the port stays open
    with no quiet timeout until Stop, so the watch's status keeps updating
    while it records. A dump goes out the moment it ends (the watch's
    "TRANSMIT_DATA -> ..." line) through `dump_finished(lines, end)`, and
    listening goes on: a dump clears the watch, so it is saved right away
    (handoff 18's rule). Whoever saved it calls mark_saved(end); Stop then
    sends only the lines after the last save through `capture_finished`
    (nothing, if none came). If the closing line is lost, or the save
    failed, Stop still sends the dump.
  * The watch's status line ("Recording… 0:42 (approximate)", "Idle (not
    recording)", "Dumping…") follows the "State changed:" lines the watch
    prints, through ml/log_dump.py's WatchState. A new capture starts it at
    "Watch state unknown"; the recording timer is the host's clock.

The actual reading is done by `read_until_idle` from sources/serial_log_reader.py, run on a
background QThread so the GUI never freezes.

Usage inside the app:
    from .serial_capture_widget import SerialCaptureWidget
    panel = SerialCaptureWidget()          # or port="..." to preselect another port
    panel.capture_finished.connect(self.handle_serial_lines)   # list[str]
    some_layout.addWidget(panel)
"""

from __future__ import annotations

import logging
import threading
import time

import serial  # pyserial
from serial.tools import list_ports
from PySide6.QtCore import QObject, QThread, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .. import config
from ..ml.log_dump import WatchState
from ..sources.serial_log_reader import read_until_idle

logger = logging.getLogger("heartwatch.serial")

PREFERRED_PORT = "/dev/cu.usbmodem101"
NO_PORTS_TEXT = "No serial devices found — plug in the watch and press refresh."
# How long closing waits for the reader after setting the stop event. The
# read loop checks the event about every 0.1 s, so this is generous.
STOP_WAIT_MS = 2000
# How often a running recording timer is redrawn.
WATCH_TICK_MS = 1000

# Reader threads that were still running after STOP_WAIT_MS when their panel
# closed (shouldn't happen). They're kept referenced here, parentless, so the
# panel being deleted can't destroy a running QThread (which would abort the
# app); each one removes itself when it finishes.
_DETACHED_THREADS: set[QThread] = set()


# macOS lists every serial device twice: /dev/cu.X ("call-out", what we
# open) and /dev/tty.X (the same device, for dial-in). Only the cu one is kept.
MACOS_TTY_TWIN_PREFIX = "/dev/tty."
# The watch's port on macOS; always offered, even if pyserial reports no vid.
MACOS_USBMODEM_PREFIX = "/dev/cu.usbmodem"


def is_usb_serial_port(port) -> bool:
    """True for a port the panel should offer: a USB device (pyserial gives
    it a USB vendor id, `vid`) that isn't a macOS /dev/tty.* twin. This keeps
    /dev/cu.usbmodem* and /dev/cu.usbserial* on macOS, /dev/ttyACM* and
    /dev/ttyUSB* on Linux and COM ports of USB adapters on Windows, and drops
    Bluetooth-Incoming-Port, debug-console and the like (no vid). A
    /dev/cu.usbmodem* port is kept even without a vid, in case pyserial
    can't read one for the watch. `port` is a pyserial ListPortInfo. Change
    this to widen or narrow the list."""
    if port.device.startswith(MACOS_TTY_TWIN_PREFIX):
        return False
    if port.device.startswith(MACOS_USBMODEM_PREFIX):
        return True
    return getattr(port, "vid", None) is not None


def list_serial_ports() -> list[str]:
    """Device paths of the USB serial ports pyserial finds (is_usb_serial_port),
    `usbmodem` ones first, each group sorted by name."""
    devices = {p.device for p in list_ports.comports() if is_usb_serial_port(p)}
    return sorted(devices, key=lambda d: ("usbmodem" not in d, d))


class SerialCaptureWorker(QObject):
    """Runs read_until_idle on a background thread and reports back via signals."""

    line_received = Signal(str)
    opened = Signal()         # the port is open (it closes before finished/failed)
    finished = Signal(list)   # list[str] of captured lines (may be empty)
    failed = Signal(str)      # error message, e.g. the port doesn't exist

    def __init__(self, port: str, baudrate: int, idle_timeout: float | None,
                 first_byte_timeout: float | None,
                 stop_event: threading.Event | None = None):
        super().__init__()
        self.port = port
        self.baudrate = baudrate
        self.idle_timeout = idle_timeout
        self.first_byte_timeout = first_byte_timeout
        self.stop_event = stop_event

    @Slot()
    def run(self) -> None:
        try:
            lines = read_until_idle(
                port=self.port,
                baudrate=self.baudrate,
                idle_timeout=self.idle_timeout,
                first_byte_timeout=self.first_byte_timeout,
                on_line=self.line_received.emit,  # crosses to the GUI thread safely
                stop_event=self.stop_event,
                on_open=self.opened.emit,
            )
        except (serial.SerialException, OSError) as e:
            self.failed.emit(str(e))
            return
        self.finished.emit(lines)


class SerialCaptureWidget(QWidget):
    """Port picker + Capture/Stop buttons + status line + live log view."""

    capture_finished = Signal(list)  # emitted with list[str] when lines were captured
    watch_status_changed = Signal(str)  # the status text, after each "State changed:" line
    dump_finished = Signal(list, int)   # while listening: (lines since the last save, end index)
    # (open, port): True once a capture has opened its port, False when it has
    # closed it again -- however the capture ended (Stop, quiet, an error, the
    # cable pulled, the app closing). The window's connection pill follows it.
    port_open_changed = Signal(bool, str)

    def __init__(
        self,
        port: str = PREFERRED_PORT,
        baudrate: int = 115200,
        idle_timeout: float = 2.0,
        first_byte_timeout: float = 10.0,
        parent: QWidget | None = None,
    ):
        """`port` is the port to preselect when the list has it."""
        super().__init__(parent)
        self.preferred_port = port
        self.port: str | None = None          # the selected port (None = no ports)
        self.baudrate = baudrate
        self.idle_timeout = idle_timeout
        self.first_byte_timeout = first_byte_timeout
        self._thread: QThread | None = None
        self._worker: SerialCaptureWorker | None = None
        self._stop_event: threading.Event | None = None
        self._stopping = False                # Stop pressed, or the panel is closing
        self.last_lines: list[str] = []
        self._listening = False
        self._received: list[str] = []        # every line of this capture, in order
        self._saved_upto = 0                  # lines before this index are saved
        self._open_port: str | None = None    # the port a capture has open, if any

        self.port_combo = QComboBox()
        self.port_combo.setMinimumContentsLength(24)
        self.refresh_button = QPushButton("Refresh")
        self.button = QPushButton("Capture serial logs")
        self.stop_button = QPushButton("Stop")
        self.stop_button.setVisible(False)
        self.status = QLabel("Ready")
        self.status.setWordWrap(True)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText("Serial output will appear here.")
        self.keep_listening = QCheckBox("Keep listening")
        self.keep_listening.setToolTip("Keep the port open until Stop, so the watch's status "
                                       "keeps updating while it records.")
        # Ticked from the start with HEARTWATCH_KEEP_LISTENING=1 (run_demo.sh);
        # listening still only starts when Capture is pressed.
        self.keep_listening.setChecked(config.keep_listening())
        self.watch = WatchState()
        self._clock = time.monotonic
        self.watch_status = QLabel(self.watch.text(0.0))
        self.watch_status.setWordWrap(True)
        self._watch_timer = QTimer(self)
        self._watch_timer.setInterval(WATCH_TICK_MS)
        self._watch_timer.timeout.connect(self._refresh_watch_status)

        ports_row = QHBoxLayout()
        ports_row.addWidget(QLabel("Port"))
        ports_row.addWidget(self.port_combo, 1)
        ports_row.addWidget(self.refresh_button)
        top = QHBoxLayout()
        top.addWidget(self.button)
        top.addWidget(self.stop_button)
        top.addWidget(self.keep_listening)
        top.addWidget(self.status, 1)
        watch_row = QHBoxLayout()
        watch_row.addWidget(QLabel("Watch:"))
        watch_row.addWidget(self.watch_status, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(ports_row)
        layout.addLayout(top)
        layout.addLayout(watch_row)
        layout.addWidget(self.log_view)

        self.button.clicked.connect(self.start_capture)
        self.stop_button.clicked.connect(self.stop_capture)
        self.refresh_button.clicked.connect(self.refresh_ports)
        self.port_combo.currentIndexChanged.connect(self._on_port_changed)

        self.refresh_ports()

    # ---- ports ---------------------------------------------------------------

    @Slot()
    def refresh_ports(self) -> None:
        """Re-read the port list. Keeps the current choice if it's still
        there, else the preferred port, else the first one."""
        current = self.port
        try:
            devices = list_serial_ports()
        except Exception as e:  # noqa: BLE001  (listing ports must never break the panel)
            logger.warning("Couldn't list serial ports: %s", e)
            devices = []

        self.port_combo.blockSignals(True)
        self.port_combo.clear()
        self.port_combo.addItems(devices)
        for choice in (current, self.preferred_port):
            if choice in devices:
                self.port_combo.setCurrentIndex(devices.index(choice))
                break
        self.port_combo.blockSignals(False)
        self.port = self.port_combo.currentText() or None

        if not devices:
            self.status.setText(NO_PORTS_TEXT)
        elif self.status.text() == NO_PORTS_TEXT:
            self.status.setText("Ready")
        self._update_controls()

    @Slot(int)
    def _on_port_changed(self, _index: int) -> None:
        self.port = self.port_combo.currentText() or None
        self._update_controls()

    def _update_controls(self) -> None:
        running = self._thread is not None
        self.button.setEnabled(not running and self.port is not None)
        self.stop_button.setVisible(running)
        self.stop_button.setEnabled(running and not self._stopping)
        self.port_combo.setEnabled(not running)
        self.refresh_button.setEnabled(not running)
        self.keep_listening.setEnabled(not running)

    # ---- running a capture -------------------------------------------------

    @Slot()
    def start_capture(self) -> None:
        if self._thread is not None:  # already running
            return
        if self.port is None:         # no ports to read from
            self.status.setText(NO_PORTS_TEXT)
            return

        self.log_view.clear()
        self._stopping = False
        self._stop_event = threading.Event()
        self.watch.reset()                  # the port was closed: the old state may be stale
        self._show_watch_status()
        listening = self._listening = self.keep_listening.isChecked()
        self._received = []
        self._saved_upto = 0
        if listening:
            self.status.setText(f"Listening on {self.port}… press Stop to finish.")
        else:
            self.status.setText(f"Reading from {self.port}…")

        self._thread = QThread(self)
        self._worker = SerialCaptureWorker(
            self.port, self.baudrate,
            None if listening else self.idle_timeout,
            None if listening else self.first_byte_timeout,
            stop_event=self._stop_event,
        )
        self._worker.moveToThread(self._thread)

        port = self.port
        self._worker.opened.connect(lambda: self._set_open_port(port))
        self._thread.started.connect(self._worker.run)
        self._worker.line_received.connect(self.log_view.appendPlainText)
        self._worker.line_received.connect(self._on_line)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        # Tear the thread down whichever way the worker ends.
        for sig in (self._worker.finished, self._worker.failed):
            sig.connect(self._thread.quit)
        self._thread.finished.connect(self._cleanup)

        self._update_controls()
        self._thread.start()

    @Slot()
    def stop_capture(self) -> None:
        """Ask the running read to end; it returns what it has so far."""
        if self._thread is None or self._stop_event is None:
            return
        self._stopping = True
        self._stop_event.set()
        self.status.setText("Stopping…")
        self._update_controls()

    def _set_open_port(self, port: str | None) -> None:
        """Note which port is open (None: none) and say so if it changed."""
        old, self._open_port = self._open_port, port
        if port is not None and port != old:
            self.port_open_changed.emit(True, port)
        elif port is None and old is not None:
            self.port_open_changed.emit(False, old)

    @Slot()
    def _cleanup(self) -> None:
        # The reader has returned (or raised), so its port is closed.
        self._set_open_port(None)
        if self._worker is not None:
            self._worker.deleteLater()
        if self._thread is not None:
            self._thread.deleteLater()
        self._worker = None
        self._thread = None
        self._stop_event = None
        self._update_controls()

    # ---- the watch's status ------------------------------------------------------

    @Slot(str)
    def _on_line(self, line: str) -> None:
        self._received.append(line)
        if self.watch.feed(line, self._clock()):
            self._show_watch_status()
            self.watch_status_changed.emit(self.watch_status.text())
        if self._listening and self.watch.dump_ended:
            end = len(self._received)
            self.dump_finished.emit(self._received[self._saved_upto:end], end)

    def mark_saved(self, end: int) -> None:
        """The lines before index `end` (from dump_finished) are saved:
        Stop won't send them again."""
        self._saved_upto = max(self._saved_upto, end)

    def _show_watch_status(self) -> None:
        self._refresh_watch_status()
        if self.watch.recording:
            self._watch_timer.start()
        else:
            self._watch_timer.stop()

    @Slot()
    def _refresh_watch_status(self) -> None:
        self.watch_status.setText(self.watch.text(self._clock()))

    # ---- results -------------------------------------------------------------

    @Slot(list)
    def _on_finished(self, lines: list) -> None:
        self.last_lines = lines
        if self._listening and self._saved_upto:
            lines = lines[self._saved_upto:]        # the rest was saved as it ended
            if not lines:
                self.status.setText("Stopped — nothing new since the last save.")
                return
        if self._stopping:
            self.status.setText(f"Stopped — captured {len(lines)} lines.")
            if lines:
                self.capture_finished.emit(lines)
        elif lines:
            self.status.setText(f"Finished — captured {len(lines)} lines.")
            self.capture_finished.emit(lines)
        else:
            self.status.setText("Finished — nothing was captured.")
            self._offer_retry(
                "No data was captured",
                "The watch didn't send anything.\n\n"
                "Check that it's plugged in and powered on, then try again.",
            )

    @Slot(str)
    def _on_failed(self, message: str) -> None:
        self.status.setText("Couldn't open the serial port.")
        if self._stopping:  # stopped or closing: no prompt
            return
        self._offer_retry(
            "Couldn't connect to the watch",
            f"Couldn't open {self.port}.\n\n"
            "Check that the watch is plugged in and no other program "
            f"(like the Arduino Serial Monitor) is using the port.\n\nDetails: {message}",
        )

    def _offer_retry(self, title: str, text: str) -> None:
        choice = QMessageBox.question(
            self,
            title,
            text + "\n\nRetry now?",
            QMessageBox.StandardButton.Retry | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Retry,
        )
        if choice == QMessageBox.StandardButton.Retry:
            # Wait for the current thread to finish tearing down before restarting.
            if self._thread is not None:
                self._thread.finished.connect(self.start_capture)
            else:
                self.start_capture()

    # ---- shutdown --------------------------------------------------------------

    def shutdown(self, wait_ms: int = STOP_WAIT_MS) -> None:
        """Stop a capture in progress and wait for its thread (at most
        `wait_ms`). Safe to call more than once."""
        thread = self._thread
        if thread is None:
            return
        self._stopping = True
        self._set_open_port(None)           # closing: the pill must not stay "Connected"
        if self._stop_event is not None:
            self._stop_event.set()
        thread.quit()  # only takes effect once the worker's run() returns
        if not thread.wait(wait_ms):
            logger.warning("Serial reader still running %d ms after stop; detaching it", wait_ms)
            thread.setParent(None)
            _DETACHED_THREADS.add(thread)
            thread.finished.connect(lambda t=thread: _DETACHED_THREADS.discard(t))

    def closeEvent(self, event) -> None:  # don't leave a reader thread running on exit
        self.shutdown()
        super().closeEvent(event)


if __name__ == "__main__":
    # Standalone demo, from the repo root:
    #   heartwatchapp/.venv/bin/python -m heartwatchapp.ui.serial_capture_widget [port]
    import sys
    from PySide6.QtWidgets import QApplication

    app = QApplication(sys.argv)
    w = SerialCaptureWidget(port=sys.argv[1] if len(sys.argv) > 1 else PREFERRED_PORT)
    w.setWindowTitle("HeartWatch — Serial capture")
    w.resize(640, 400)
    w.show()
    sys.exit(app.exec())
