"""Tests for the USB serial capture panel (ui/serial_capture_widget.py) and
its reader (sources/serial_log_reader.py).

Plain-language overview: everything is driven against fake serial ports --
pseudo-terminals from pty.openpty(), whose "slave" end pyserial opens as if
it were the watch, while the test writes the watch's lines into the
"master" end, either once or nonstop. The port list
(serial.tools.list_ports.comports) and QMessageBox.question are replaced, so
no real device is needed and no dialog ever blocks.

Covered: the reader's stop_event (and that nothing changes without one);
the panel capturing lines, finding nothing (Retry, then Cancel), failing to
open a port, being stopped mid-stream, and being closed mid-stream; the
port dropdown (USB devices only -- by pyserial's vid -- without macOS
tty twins, order, preselection, no ports, refresh); and the main
window (panel at the top of Import & review, survives a theme toggle,
closing the window mid-stream, the handler keeping the lines).

Everything runs offscreen on a temporary database; the real database is
never opened.

    python -m unittest heartwatchapp.tests.test_serial_capture
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import inspect  # noqa: E402
import pty  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import tty  # noqa: E402
import unittest  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest import mock  # noqa: E402

from PySide6.QtCore import QEvent, QPoint  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from ..data import db  # noqa: E402
from ..data.writer import DatabaseWriter  # noqa: E402
from ..sources.serial_log_reader import read_until_idle  # noqa: E402
from ..ui.main_window import SECTION_META, HeartWatchApp  # noqa: E402
from ..ui.serial_capture_widget import NO_PORTS_TEXT, SerialCaptureWidget, is_usb_serial_port  # noqa: E402,E501
from ..ui.theme import Theme  # noqa: E402

LINES = [
    "I (425459) esp: State changed: LOG -> SLEEP",
    "I (426619) esp: log0: ax: 1236, ay: 284, az: -12528, gx: -353, gy: 454, gz: -5924, heartrate: 0",
    "I (426619) esp: log1: ax: 2920, ay: -624, az: -12576, gx: 1434, gy: -1018, gz: -6389, heartrate: 0",
]
RETRY = QMessageBox.StandardButton.Retry
CANCEL = QMessageBox.StandardButton.Cancel
MISSING_PORT = "/dev/heartwatch-test-no-such-port"
# A stop must end the capture within this long (the loop checks every ~0.1 s).
QUICK_S = 1.0


def wait_until(app: QApplication, condition, timeout_s: float = 10.0) -> bool:
    """Run the Qt event loop until condition() is true or time runs out."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    app.processEvents()
    return condition()


ESPRESSIF_VID = 0x303A  # the watch's USB vendor id (any int works here)


def port_info(device: str, vid: int | None = ESPRESSIF_VID) -> SimpleNamespace:
    """A stand-in for pyserial's ListPortInfo: a USB device by default,
    vid=None for a non-USB one (Bluetooth, debug-console, ...)."""
    return SimpleNamespace(device=device, vid=vid)


def comports(*ports):
    """A stand-in for list_ports.comports(). Each item is a port_info() or a
    device path, which means a USB device (it has a vid)."""
    infos = [port_info(p) if isinstance(p, str) else p for p in ports]
    return mock.patch("serial.tools.list_ports.comports", return_value=infos)


# The fake ports the tests open (ptys, a missing path) are listed as USB
# devices, so the real filter lets them through.
fake_ports = comports


class FakePort:
    """A pseudo-terminal: pyserial opens `name`; the test writes to `master`.

    Everything sent arrives, or the test fails: the pty's buffer is small
    (about 1 KB on macOS), so writes go out in pieces, waiting while it's
    full. If a send can't finish (the reader stopped reading for
    WRITE_TIMEOUT_S, or the port broke) before close(), close() raises --
    a test must never pass on part of what it meant to send."""

    WRITE_TIMEOUT_S = 10.0
    PIECE = 512

    def __init__(self) -> None:
        self.master, self.slave = pty.openpty()
        os.set_blocking(self.master, False)  # a full buffer must never block the test
        self.name = os.ttyname(self.slave)
        self._streaming = threading.Event()   # set by close(): stop streaming and sending
        self._stream_thread: threading.Thread | None = None
        self.write_errors: list[str] = []

    def _write(self, data: bytes, timeout: float | None = WRITE_TIMEOUT_S) -> None:
        """Send all of `data` (from a background thread), in pieces. timeout
        None: wait as long as it takes, until close()."""
        view = memoryview(data)
        deadline = None if timeout is None else time.monotonic() + timeout
        while view:
            if self._streaming.is_set():
                return                          # closing: the test is over
            try:
                view = view[os.write(self.master, view[:self.PIECE]):]
                continue
            except BlockingIOError:
                pass
            except OSError as e:
                if not self._streaming.is_set():
                    self.write_errors.append(f"{len(view)} of {len(data)} bytes not sent: {e}")
                return
            if deadline is not None and time.monotonic() > deadline:
                self.write_errors.append(f"{len(view)} of {len(data)} bytes not sent: nobody "
                                         f"read the port for {timeout:g} s")
                return
            time.sleep(0.002)

    def send_later(self, lines: list[str], delay_s: float = 0.4) -> threading.Timer:
        # The reader drops whatever was waiting when it opened the port
        # (reset_input_buffer), so the lines go out after it has opened it.
        data = "".join(line + "\r\n" for line in lines).encode()
        timer = threading.Timer(delay_s, self._write, (data, self.WRITE_TIMEOUT_S))
        timer.start()
        return timer

    def stream_forever(self) -> None:
        """A device that never goes quiet: a line every 2 ms until close()."""
        def run() -> None:
            n = 0
            while not self._streaming.is_set():
                self._write(f"I (1) esp: log{n}: ax: 1, ay: 2, az: 3, gx: 4, gy: 5, gz: 6, "
                            f"heartrate: 0\r\n".encode(), None)
                n += 1
                time.sleep(0.002)

        self._stream_thread = threading.Thread(target=run, daemon=True)
        self._stream_thread.start()

    def close(self) -> None:
        self._streaming.set()
        if self._stream_thread is not None:
            self._stream_thread.join(2)
        for fd in (self.master, self.slave):
            try:
                os.close(fd)
            except OSError:
                pass
        if self.write_errors:
            raise AssertionError("FakePort didn't send everything: " + "; ".join(self.write_errors))


class FakePortTests(unittest.TestCase):
    """The test port itself: what a test sends must arrive whole, or fail."""

    def read_all(self, port: FakePort, want: int, timeout: float = 5.0) -> bytes:
        os.set_blocking(port.slave, False)
        got = b""
        end = time.monotonic() + timeout
        while len(got) < want and time.monotonic() < end:
            try:
                got += os.read(port.slave, 4096)
            except BlockingIOError:
                time.sleep(0.002)
        return got

    def test_a_dump_bigger_than_the_pty_buffer_arrives_whole(self) -> None:
        port = FakePort()
        self.addCleanup(port.close)
        lines = [f"I (1) esp: log{n}: ax: {n}, ay: 2, az: 3, gx: 4, gy: 5, gz: 6, heartrate: 70"
                 for n in range(300)]                                  # about 22 KB
        want = "".join(line + "\r\n" for line in lines).encode()
        tty.setraw(port.slave)                 # as pyserial does: bytes through unchanged
        port.send_later(lines, delay_s=0)
        self.assertEqual(self.read_all(port, len(want)), want)

    def test_a_send_nobody_reads_fails_at_close(self) -> None:
        port = FakePort()
        port.WRITE_TIMEOUT_S = 0.2
        timer = port.send_later(["x" * 100] * 400, delay_s=0)          # 40 KB, never read
        timer.join()
        with self.assertRaisesRegex(AssertionError, "didn't send everything"):
            port.close()


class ReaderStopEventTests(unittest.TestCase):
    def setUp(self) -> None:
        self.port = FakePort()
        self.addCleanup(self.port.close)

    def test_stop_event_already_set_returns_at_once(self) -> None:
        stop = threading.Event()
        stop.set()
        t0 = time.monotonic()
        lines = read_until_idle(self.port.name, first_byte_timeout=10, stop_event=stop)
        self.assertLess(time.monotonic() - t0, QUICK_S)
        self.assertEqual(lines, [])

    def test_stop_event_ends_a_nonstop_stream_with_what_was_read(self) -> None:
        self.port.stream_forever()
        stop = threading.Event()
        threading.Timer(0.4, stop.set).start()
        t0 = time.monotonic()
        lines = read_until_idle(self.port.name, idle_timeout=10, first_byte_timeout=10,
                                stop_event=stop)
        self.assertLess(time.monotonic() - t0, 0.4 + QUICK_S)
        self.assertGreater(len(lines), 10)

    def test_without_an_event_the_reader_is_unchanged(self) -> None:
        self.assertIsNone(inspect.signature(read_until_idle).parameters["stop_event"].default)
        # Lines, then silence: ends after idle_timeout with exactly the lines.
        timer = self.port.send_later(LINES, delay_s=0.2)
        self.assertEqual(read_until_idle(self.port.name, idle_timeout=0.3, first_byte_timeout=5),
                         LINES)
        timer.join()
        # Nothing at all: ends after first_byte_timeout with nothing.
        t0 = time.monotonic()
        self.assertEqual(read_until_idle(self.port.name, first_byte_timeout=0.3), [])
        self.assertGreaterEqual(time.monotonic() - t0, 0.3)


class WidgetCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.port = FakePort()
        self.addCleanup(self.port.close)

    def make_widget(self, port: str, first_byte_timeout: float,
                    idle_timeout: float = 0.3) -> SerialCaptureWidget:
        with fake_ports(port):
            w = SerialCaptureWidget(idle_timeout=idle_timeout,
                                    first_byte_timeout=first_byte_timeout)
        self.assertEqual(w.port, port)
        self.addCleanup(w.deleteLater)
        self.addCleanup(w.close)  # stops and waits for a reader still running
        self.emitted: list[list[str]] = []
        w.capture_finished.connect(self.emitted.append)
        return w

    def idle(self, w: SerialCaptureWidget) -> bool:
        return w._thread is None and w.button.isEnabled()


class SerialCaptureWidgetTests(WidgetCase):
    def test_captured_lines_emit_the_signal_and_show_the_count(self) -> None:
        w = self.make_widget(self.port.name, first_byte_timeout=5.0)
        with mock.patch.object(QMessageBox, "question") as question:
            timer = self.port.send_later(LINES)
            w.button.click()
            self.assertFalse(w.button.isEnabled())
            self.assertFalse(w.stop_button.isHidden())
            self.assertEqual(w.status.text(), f"Reading from {self.port.name}…")
            self.assertTrue(wait_until(self.app, lambda: self.emitted and self.idle(w)))
            timer.join()

        self.assertEqual(self.emitted, [LINES])
        self.assertEqual(w.last_lines, LINES)
        self.assertEqual(w.status.text(), f"Finished — captured {len(LINES)} lines.")
        self.assertEqual(w.log_view.toPlainText().splitlines(), LINES)
        self.assertTrue(w.stop_button.isHidden())
        question.assert_not_called()

    def test_nothing_captured_offers_retry_then_cancel(self) -> None:
        w = self.make_widget(self.port.name, first_byte_timeout=0.3)
        with mock.patch.object(QMessageBox, "question", side_effect=[RETRY, CANCEL]) as question:
            w.button.click()
            self.assertTrue(wait_until(self.app, lambda: question.call_count == 2 and self.idle(w)))
            # Nothing else is started after Cancel.
            self.app.processEvents()
            self.assertEqual(question.call_count, 2)

        for call in question.call_args_list:
            self.assertEqual(call.args[1], "No data was captured")
            self.assertTrue(call.args[2].endswith("Retry now?"))
        self.assertEqual(w.status.text(), "Finished — nothing was captured.")
        self.assertEqual(self.emitted, [])
        self.assertEqual(w.last_lines, [])

    def test_missing_port_shows_the_error_prompt(self) -> None:
        w = self.make_widget(MISSING_PORT, first_byte_timeout=0.3)
        with mock.patch.object(QMessageBox, "question", return_value=CANCEL) as question:
            w.button.click()
            self.assertTrue(wait_until(self.app, lambda: question.called and self.idle(w)))

        question.assert_called_once()
        title, text = question.call_args.args[1:3]
        self.assertEqual(title, "Couldn't connect to the watch")
        self.assertIn(f"Couldn't open {MISSING_PORT}.", text)
        self.assertEqual(w.status.text(), "Couldn't open the serial port.")
        self.assertEqual(self.emitted, [])

    def test_stop_button_ends_a_nonstop_stream_quickly(self) -> None:
        w = self.make_widget(self.port.name, first_byte_timeout=10, idle_timeout=10)
        self.port.stream_forever()
        with mock.patch.object(QMessageBox, "question") as question:
            w.button.click()
            self.assertTrue(wait_until(self.app, lambda: w.log_view.blockCount() > 5))
            t0 = time.monotonic()
            w.stop_button.click()
            self.assertTrue(wait_until(self.app, lambda: self.emitted and self.idle(w),
                                       timeout_s=5))
            self.assertLess(time.monotonic() - t0, QUICK_S)

        question.assert_not_called()  # the user chose to stop: no retry prompt
        self.assertEqual(len(self.emitted), 1)
        n = len(self.emitted[0])
        self.assertGreater(n, 5)
        self.assertEqual(w.status.text(), f"Stopped — captured {n} lines.")
        self.assertTrue(w.stop_button.isHidden())

    def test_stopping_with_no_lines_shows_no_prompt(self) -> None:
        w = self.make_widget(self.port.name, first_byte_timeout=10)
        with mock.patch.object(QMessageBox, "question") as question:
            w.button.click()
            w.stop_button.click()
            self.assertTrue(wait_until(self.app, lambda: self.idle(w), timeout_s=5))

        question.assert_not_called()
        self.assertEqual(self.emitted, [])
        self.assertEqual(w.status.text(), "Stopped — captured 0 lines.")

    def test_closing_during_a_nonstop_stream_returns_quickly(self) -> None:
        w = self.make_widget(self.port.name, first_byte_timeout=10, idle_timeout=10)
        self.port.stream_forever()
        with mock.patch.object(QMessageBox, "question") as question:
            w.button.click()
            self.assertTrue(wait_until(self.app, lambda: w.log_view.blockCount() > 5))
            thread = w._thread
            t0 = time.monotonic()
            w.close()
            self.assertLess(time.monotonic() - t0, QUICK_S)
            self.assertFalse(thread.isRunning())
            self.app.processEvents()  # the queued results arrive harmlessly
        question.assert_not_called()


class PortPickerTests(WidgetCase):
    def items(self, w: SerialCaptureWidget) -> list[str]:
        return [w.port_combo.itemText(i) for i in range(w.port_combo.count())]

    def test_is_usb_serial_port(self) -> None:
        for port in (port_info("/dev/cu.usbmodem101"), port_info("/dev/cu.usbserial-0001"),
                     port_info("/dev/ttyACM0"), port_info("/dev/ttyUSB0"), port_info("COM3"),
                     port_info("/dev/ttys014")):
            self.assertTrue(is_usb_serial_port(port), port.device)
        for port in (port_info("/dev/tty.usbmodem101"), port_info("/dev/tty.usbserial-0001"),
                     port_info("/dev/cu.Bluetooth-Incoming-Port", vid=None),
                     port_info("/dev/cu.debug-console", vid=None),
                     port_info("/dev/ttyS0", vid=None), port_info("COM1", vid=None)):
            self.assertFalse(is_usb_serial_port(port), port.device)

    def test_a_usbmodem_port_without_a_vid_is_still_listed(self) -> None:
        self.assertTrue(is_usb_serial_port(port_info("/dev/cu.usbmodem101", vid=None)))
        self.assertFalse(is_usb_serial_port(port_info("/dev/tty.usbmodem101", vid=None)))
        with comports(port_info("/dev/cu.usbmodem101", vid=None),
                      port_info("/dev/tty.usbmodem101", vid=None),
                      port_info("/dev/cu.Bluetooth-Incoming-Port", vid=None)):
            w = SerialCaptureWidget()
        self.addCleanup(w.deleteLater)
        self.assertEqual(self.items(w), ["/dev/cu.usbmodem101"])
        self.assertEqual(w.port, "/dev/cu.usbmodem101")
        self.assertTrue(w.button.isEnabled())

    def test_only_usb_ports_are_listed_usbmodem_first(self) -> None:
        with comports(port_info("/dev/cu.Bluetooth-Incoming-Port", vid=None),
                      port_info("/dev/cu.debug-console", vid=None),
                      port_info("/dev/tty.Bluetooth-Incoming-Port", vid=None),
                      "/dev/cu.usbserial-0001", "/dev/tty.usbserial-0001",
                      "/dev/cu.usbmodem2101", "/dev/tty.usbmodem2101",
                      "/dev/cu.usbmodem101", "/dev/tty.usbmodem101"):
            w = SerialCaptureWidget()
        self.addCleanup(w.deleteLater)
        self.assertEqual(self.items(w), ["/dev/cu.usbmodem101", "/dev/cu.usbmodem2101",
                                         "/dev/cu.usbserial-0001"])
        self.assertEqual(w.port, "/dev/cu.usbmodem101")
        self.assertEqual(w.port_combo.currentText(), "/dev/cu.usbmodem101")
        self.assertTrue(w.button.isEnabled())

    def test_a_windows_com_port_with_a_vid_is_listed(self) -> None:
        with comports("COM3", port_info("COM1", vid=None)):
            w = SerialCaptureWidget()
        self.addCleanup(w.deleteLater)
        self.assertEqual(self.items(w), ["COM3"])
        self.assertEqual(w.port, "COM3")
        self.assertTrue(w.button.isEnabled())

    def test_without_101_the_first_usbmodem_port_is_selected(self) -> None:
        with comports(port_info("/dev/cu.Bluetooth-Incoming-Port", vid=None),
                      "/dev/cu.usbserial-0001", "/dev/cu.usbmodem2101"):
            w = SerialCaptureWidget()
        self.addCleanup(w.deleteLater)
        self.assertEqual(w.port, "/dev/cu.usbmodem2101")

    def test_only_non_usb_ports_means_the_no_devices_state(self) -> None:
        with comports(port_info("/dev/cu.Bluetooth-Incoming-Port", vid=None),
                      port_info("/dev/cu.debug-console", vid=None),
                      port_info("/dev/tty.Bluetooth-Incoming-Port", vid=None),
                      "/dev/tty.usbmodem101"):
            w = SerialCaptureWidget()
        self.addCleanup(w.deleteLater)
        self.assertEqual(self.items(w), [])
        self.assertIsNone(w.port)
        self.assertFalse(w.button.isEnabled())
        self.assertEqual(w.status.text(), NO_PORTS_TEXT)
        w.button.click()  # disabled: nothing starts
        self.assertIsNone(w._thread)

    def test_no_ports_disables_capture_until_refresh_finds_one(self) -> None:
        with comports():
            w = SerialCaptureWidget()
        self.addCleanup(w.deleteLater)
        self.assertEqual(w.port_combo.count(), 0)
        self.assertIsNone(w.port)
        self.assertFalse(w.button.isEnabled())
        self.assertEqual(w.status.text(), NO_PORTS_TEXT)

        with fake_ports(self.port.name):
            w.refresh_button.click()
        self.assertEqual(w.port, self.port.name)
        self.assertTrue(w.button.isEnabled())
        self.assertEqual(w.status.text(), "Ready")

    def test_refresh_keeps_the_chosen_port(self) -> None:
        with comports("/dev/cu.usbmodem101", "/dev/cu.usbmodem2101"):
            w = SerialCaptureWidget()
            w.port_combo.setCurrentText("/dev/cu.usbmodem2101")
            w.refresh_button.click()
        self.addCleanup(w.deleteLater)
        self.assertEqual(w.port, "/dev/cu.usbmodem2101")


class MainWindowSerialPanelTests(unittest.TestCase):
    """The window on a temporary database (db.DB_PATH patched)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = mock.patch.object(db, "DB_PATH", Path(tmp.name) / "serial.db")
        patcher.start()
        self.addCleanup(patcher.stop)
        db.init_db()
        self.writer = DatabaseWriter()
        self.writer.start()
        self.addCleanup(self.writer.stop)
        self.port = FakePort()
        self.addCleanup(self.port.close)
        # A capture now saves its raw dump (handoff 18): into a scratch repo,
        # never the real HeartWatch/test/captures.
        self.repo = Path(tmp.name) / "repo"
        self.repo.mkdir()
        with fake_ports(self.port.name):
            self.window = HeartWatchApp(
                Theme(mode="dark"), self.writer,
                import_options=dict(repo_root=self.repo, captures_dir=self.repo / "captures",
                                    tracked_manifest=Path(tmp.name) / "captures.csv"))

        def close_window() -> None:
            self.window.shutdown()
            self.window.deleteLater()
            self.app.processEvents()

        self.addCleanup(close_window)

    def import_page_index(self) -> int:
        return [title for title, _ in SECTION_META].index("Import & review")

    def assert_panel_on_import_page(self) -> None:
        page = self.window.stack.widget(self.import_page_index())
        self.assertTrue(page.isAncestorOf(self.window.serial_capture))
        self.assertTrue(page.isAncestorOf(self.window.importer))

    def test_panel_is_at_the_top_of_the_import_page_and_visible(self) -> None:
        self.assert_panel_on_import_page()
        self.window.show()
        self.window._go_to_section(self.import_page_index())
        self.app.processEvents()
        panel = self.window.serial_capture
        self.assertTrue(panel.isVisible())
        self.assertEqual(panel.button.text(), "Capture serial logs")
        self.assertEqual(panel.port, self.port.name)
        page = self.window.stack.widget(self.import_page_index())
        self.assertLess(panel.mapTo(page, QPoint(0, 0)).y(),
                        self.window.importer.mapTo(page, QPoint(0, 0)).y())

    def test_panel_survives_a_theme_toggle(self) -> None:
        panel = self.window.serial_capture
        self.window._toggle_theme()
        # Delete the old pages now (processEvents alone doesn't run deleteLater
        # outside an event loop).
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertIs(self.window.serial_capture, panel)
        self.assertEqual(panel.button.text(), "Capture serial logs")  # still alive
        self.assert_panel_on_import_page()

    def test_closing_the_window_during_a_nonstop_stream_returns_quickly(self) -> None:
        panel = self.window.serial_capture
        panel.idle_timeout = panel.first_byte_timeout = 10
        self.port.stream_forever()
        with mock.patch.object(QMessageBox, "question") as question:
            panel.button.click()
            self.assertTrue(wait_until(self.app, lambda: panel.log_view.blockCount() > 5))
            thread = panel._thread
            t0 = time.monotonic()
            self.window.close()
            self.window.shutdown()  # what app.aboutToQuit runs next
            self.assertLess(time.monotonic() - t0, QUICK_S + self.recording_stop_allowance())
            self.assertFalse(thread.isRunning())
            self.app.processEvents()
        question.assert_not_called()

    def recording_stop_allowance(self) -> float:
        return 1.0  # shutdown() also stops the Live Monitor preview

    def test_capture_finished_keeps_the_lines_on_the_window(self) -> None:
        with self.assertLogs("heartwatch.serial", "INFO") as logs:
            self.window.serial_capture.capture_finished.emit(list(LINES))
        self.assertEqual(self.window.serial_lines, LINES)
        self.assertIn(f"{len(LINES)} lines", logs.output[0])


if __name__ == "__main__":
    unittest.main()
