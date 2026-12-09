"""Tests for handoff 21: the top bar's connection pill follows the watch's port.

Plain-language overview: the pill at the top right used to say
"Disconnected" all the time (nothing ever updated it). Now the capture
panel says when its port opens and closes (`port_open_changed(open,
port)`), and the window shows "Connected · <port>" while the port is open
-- listening, capturing or dumping -- and "Disconnected" as soon as it
closes: on Stop, when a capture ends, on an error, or when the cable is
pulled. A port that never opens never shows "Connected". The same with or
without run_demo.sh's settings.

The window on a scratch database and repo (test_serial_capture's setup),
reading a pseudo-terminal (FakePort).

    python -m unittest heartwatchapp.tests.test_connection_pill
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import unittest  # noqa: E402
from unittest import mock  # noqa: E402

import serial  # noqa: E402
from PySide6.QtWidgets import QMessageBox  # noqa: E402

from . import test_serial_capture as sc  # noqa: E402
from .test_demo_launch import print_env  # noqa: E402

DISCONNECTED = "Disconnected"
LINES = [f"I (1) esp: log{n}: ax: 1, ay: 2, az: 3, gx: 4, gy: 5, gz: 6, heartrate: 0"
         for n in range(20)]


class PillCase(unittest.TestCase):
    env: dict[str, str] = {}
    setUpClass = sc.MainWindowSerialPanelTests.__dict__["setUpClass"]

    def setUp(self):
        clean = {k: v for k, v in os.environ.items() if not k.startswith("HEARTWATCH_")}
        patcher = mock.patch.dict(os.environ, {**clean, **self.env}, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        sc.MainWindowSerialPanelTests.setUp(self)
        self.panel = self.window.serial_capture
        self.panel.idle_timeout = self.panel.first_byte_timeout = 0.3
        self.question = mock.patch.object(QMessageBox, "question",
                                          return_value=QMessageBox.StandardButton.Cancel).start()
        mock.patch.object(QMessageBox, "critical").start()
        self.addCleanup(mock.patch.stopall)
        self.seen: list[tuple[bool, str]] = []
        self.panel.port_open_changed.connect(lambda is_open, port: self.seen.append((is_open, port)))

    def pill(self) -> str:
        return self.window.topbar.conn_pill.text()

    def connected(self) -> str:
        return f"Connected · {self.port.name}"

    def wait(self, condition, timeout_s=10):
        self.assertTrue(sc.wait_until(self.app, condition, timeout_s),
                        f"pill: {self.pill()!r}, status: {self.panel.status.text()!r}")

    def listen(self):
        """Keep listening, and wait until every line has arrived."""
        self.panel.keep_listening.setChecked(True)
        self.port.send_later(LINES, 0.4)
        self.panel.button.click()
        self.wait(lambda: self.pill() == self.connected())
        self.wait(lambda: len(self.panel._received) >= len(LINES))

    def assert_closed(self):
        self.wait(lambda: self.panel._thread is None)
        self.assertEqual(self.pill(), DISCONNECTED)
        self.assertEqual(self.seen[-1], (False, self.port.name))


class ConnectionPillTest(PillCase):
    def test_app_start(self):
        self.assertEqual(self.pill(), DISCONNECTED)

    def test_open_then_stop(self):
        self.listen()
        self.assertEqual(self.seen, [(True, self.port.name)])
        self.panel.stop_capture()
        self.assert_closed()
        self.assertEqual(self.seen, [(True, self.port.name), (False, self.port.name)])

    def test_a_capture_that_ends_on_its_own(self):
        self.panel.keep_listening.setChecked(False)        # (run_demo.sh ticks it)
        self.port.send_later(LINES, 0.4)
        self.panel.button.click()                          # not listening: ends when quiet
        self.wait(lambda: self.pill() == self.connected())
        self.assert_closed()

    def test_the_cable_pulled_mid_capture(self):
        self.listen()
        os.close(self.port.master)                         # the other end goes away
        self.port.master = os.open(os.devnull, os.O_RDWR)  # so FakePort.close() closes ours, not a reused fd
        self.assert_closed()

    def test_a_port_error_mid_capture(self):
        with mock.patch.object(serial.Serial, "read", side_effect=OSError("I/O error")):
            self.panel.button.click()
            self.assert_closed()
        self.assertEqual(self.seen, [(True, self.port.name), (False, self.port.name)])
        self.question.assert_called_once()                 # the error is still reported

    def test_a_port_that_never_opens_never_shows_connected(self):
        self.panel.port = "/dev/does-not-exist"
        self.panel.start_capture()
        self.wait(lambda: self.panel._thread is None)
        self.assertEqual(self.pill(), DISCONNECTED)
        self.assertEqual(self.seen, [])

    def test_closing_the_app_while_listening(self):
        self.listen()
        self.panel.shutdown()
        self.wait(lambda: self.pill() == DISCONNECTED)


class ConnectionPillDemoTest(ConnectionPillTest):
    """The same, with run_demo.sh's settings."""

    env = print_env()


if __name__ == "__main__":
    unittest.main()
