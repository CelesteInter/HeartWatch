"""Tests for handoff 20, Phase B: the live watch status and "Keep listening".

Plain-language overview: the watch prints "State changed: OLD -> NEW"
whenever a button changes what it's doing. The capture panel turns the
latest one into a status line -- "Recording… 0:42 (approximate)", "Idle
(not recording)", "Dumping…", or "Watch state unknown: press a button to
see it" before any state line. ml/log_dump.py's WatchState does the
turning (pure, the clock passed in); the panel shows it.

"Keep listening" holds the port open with no quiet timeout until Stop, so
the status keeps updating while the watch records. A dump is saved the
moment it ends (its TRANSMIT_DATA -> ... line), through the same save as a
normal capture, and listening goes on; Stop saves only what came after
the last save. If the closing line is lost, Stop saves the dump.

The replayed state lines are copied from the saved dumps in
HeartWatch/test/captures/dumps/ (that folder isn't in git, so the lines
are written out here, with the file each came from).

    python -m unittest heartwatchapp.tests.test_watch_status
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import threading  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402
from unittest import mock  # noqa: E402

from PySide6.QtWidgets import QMessageBox  # noqa: E402

from ..ml import log_dump  # noqa: E402
from ..sources.serial_log_reader import read_until_idle  # noqa: E402
from . import test_serial_capture as sc  # noqa: E402

UNKNOWN = "Watch state unknown: press a button to see it"
IDLE = "Idle (not recording)"
DUMPING = "Dumping…"


def recording(text: str) -> str:
    return f"Recording… {text} (approximate)"


# 20261201-172409_dump_b192d21f.txt (Test B): wake, dump, back to sleep.
TEST_B = ["I (96478) esp: State changed: SLEEP -> DISPLAY",
          "I (97068) esp: State changed: DISPLAY -> TRANSMIT_DATA",
          "I (149148) esp: State changed: TRANSMIT_DATA -> SLEEP"]
# 20261201-171404_dump_3381d502.txt: the display toggled while recording.
BOUNCE = ["I (846968) esp: State changed: LOG_AND_DISPLAY -> LOG",
          "I (847178) esp: State changed: LOG -> LOG_AND_DISPLAY"]
# 20261202-191947_dump_a10cdcee.txt: start a log, stop it.
LOG_THEN_SLEEP = ["I (95448) esp: State changed: SLEEP -> LOG",
                  "I (97408) esp: State changed: LOG -> SLEEP"]
# 20261201-172109_dump_6714388f.txt: stop a log, start a new one.
SLEEP_THEN_LOG = ["I (1270268) esp: State changed: LOG -> SLEEP",
                  "I (1271678) esp: State changed: SLEEP -> LOG"]
READING = "I (97068) esp: log0: ax: 960, ay: -40, az: -12484, gx: 5452, gy: -2157, gz: -1440, heartrate: 0"


def replay(lines, times):
    """The status text after each line, fed at host times `times`."""
    w = log_dump.WatchState()
    out = []
    for line, t in zip(lines, times):
        w.feed(line, t)
        out.append(w.text(t))
    return out


# ------------------------------------------------------------------ pure

class WatchStatusTextTest(unittest.TestCase):
    def test_each_kind_of_state(self):
        text = log_dump.watch_status_text
        self.assertEqual(text(None), UNKNOWN)
        self.assertEqual(text("LOG", 42), recording("0:42"))
        self.assertEqual(text("LOG_AND_DISPLAY", 61.9), recording("1:01"))
        self.assertEqual(text("LOG", 3725), recording("1:02:05"))
        self.assertEqual(text("DISPLAY"), IDLE)
        self.assertEqual(text("SLEEP"), IDLE)
        self.assertEqual(text("TRANSMIT_DATA"), DUMPING)
        self.assertEqual(text("CALIBRATE"), "CALIBRATE")       # anything else: the raw name


class WatchStateTest(unittest.TestCase):
    def test_unknown_until_a_state_line(self):
        w = log_dump.WatchState()
        self.assertEqual(w.text(0), UNKNOWN)
        self.assertFalse(w.feed(READING, 1))
        self.assertFalse(w.feed("ESP-ROM:esp32s3-20210327", 1))
        self.assertEqual(w.text(1), UNKNOWN)

    def test_test_b_wake_dump_sleep(self):
        self.assertEqual(replay(TEST_B, [0, 0.6, 52.7]), [IDLE, DUMPING, IDLE])

    def test_dump_lines_between_state_lines_change_nothing(self):
        w = log_dump.WatchState()
        w.feed(TEST_B[1], 0)
        for _ in range(100):
            self.assertFalse(w.feed(READING, 1))
        self.assertEqual(w.text(1), DUMPING)

    def test_the_display_bouncing_while_recording_keeps_the_timer(self):
        w = log_dump.WatchState()
        w.feed(BOUNCE[0], 100.0)                    # LOG_AND_DISPLAY -> LOG: recording
        self.assertEqual(w.text(100.0), recording("0:00"))
        w.feed(BOUNCE[1], 100.2)                    # LOG -> LOG_AND_DISPLAY: still recording
        self.assertEqual(w.text(142.5), recording("0:42"))

    def test_a_bounced_press_to_log_twice_keeps_the_timer(self):
        w = log_dump.WatchState()
        w.feed("I (1) esp: State changed: DISPLAY -> LOG", 10.0)
        w.feed("I (2) esp: State changed: DISPLAY -> LOG", 10.3)
        self.assertEqual(w.text(20.0), recording("0:10"))

    def test_start_then_stop(self):
        self.assertEqual(replay(LOG_THEN_SLEEP, [5.0, 7.0]), [recording("0:00"), IDLE])

    def test_a_new_recording_starts_a_new_timer(self):
        w = log_dump.WatchState()
        w.feed("I (1) esp: State changed: SLEEP -> LOG", 0.0)
        w.feed(SLEEP_THEN_LOG[0], 300.0)            # LOG -> SLEEP
        w.feed(SLEEP_THEN_LOG[1], 301.4)            # SLEEP -> LOG: a new log
        self.assertEqual(w.text(311.4), recording("0:10"))

    def test_ansi_colours_are_ignored(self):
        w = log_dump.WatchState()
        self.assertTrue(w.feed("\x1b[0;32mI (96478) esp: State changed: SLEEP -> DISPLAY\x1b[0m", 0))
        self.assertEqual(w.text(0), IDLE)

    def test_reset(self):
        w = log_dump.WatchState()
        w.feed(LOG_THEN_SLEEP[0], 0)
        w.reset()
        self.assertEqual(w.text(5), UNKNOWN)

    def test_dump_ended_marks_the_line_that_closes_a_dump(self):
        w = log_dump.WatchState()
        w.feed(TEST_B[1], 0)                        # DISPLAY -> TRANSMIT_DATA
        self.assertFalse(w.dump_ended)
        w.feed(READING, 1)
        self.assertFalse(w.dump_ended)
        w.feed(TEST_B[2], 2)                        # TRANSMIT_DATA -> SLEEP
        self.assertTrue(w.dump_ended)
        w.feed(TEST_B[0], 3)                        # SLEEP -> DISPLAY
        self.assertFalse(w.dump_ended)

    def test_dump_ended_reads_the_lines_own_old_state(self):
        # Listening started mid-dump: the closing line alone is enough.
        w = log_dump.WatchState()
        w.feed("I (5) esp: State changed: TRANSMIT_DATA -> DISPLAY", 0)
        self.assertTrue(w.dump_ended)

    def test_uses_state_change(self):
        # One parser: WatchState reads lines through state_change().
        with mock.patch.object(log_dump, "state_change", return_value=("X", "SLEEP")) as change:
            w = log_dump.WatchState()
            w.feed("anything", 0)
        change.assert_called_once_with("anything")
        self.assertEqual(w.text(0), IDLE)


# --------------------------------------------------------------- reader

class ReaderNoTimeoutTest(unittest.TestCase):
    def setUp(self):
        self.port = sc.FakePort()
        self.addCleanup(self.port.close)

    def test_no_timeouts_reads_until_stopped(self):
        stop = threading.Event()
        self.port.send_later(TEST_B[:2], 0.3)
        threading.Timer(1.5, stop.set).start()             # well past any quiet timeout
        t0 = time.monotonic()
        lines = read_until_idle(self.port.name, idle_timeout=None, first_byte_timeout=None,
                                stop_event=stop)
        self.assertGreaterEqual(time.monotonic() - t0, 1.4)
        self.assertEqual(lines, TEST_B[:2])

    def test_no_first_byte_timeout_waits_through_silence(self):
        stop = threading.Event()
        threading.Timer(0.8, stop.set).start()
        t0 = time.monotonic()
        self.assertEqual(read_until_idle(self.port.name, idle_timeout=None, first_byte_timeout=None,
                                         stop_event=stop), [])
        self.assertGreaterEqual(time.monotonic() - t0, 0.7)


# --------------------------------------------------------------- widget

class WatchStatusWidgetTest(sc.WidgetCase):
    def test_starts_unknown(self):
        w = self.make_widget(self.port.name, first_byte_timeout=5.0)
        self.assertEqual(w.watch_status.text(), UNKNOWN)

    def test_status_follows_the_state_lines_in_order(self):
        w = self.make_widget(self.port.name, first_byte_timeout=5.0)
        seen = []
        w.watch_status_changed.connect(seen.append)
        with mock.patch.object(QMessageBox, "question"):
            self.port.send_later([TEST_B[0], TEST_B[1], READING, READING, TEST_B[2]])
            w.button.click()
            self.assertTrue(sc.wait_until(self.app, lambda: self.emitted and self.idle(w)))
        self.assertEqual(seen, [IDLE, DUMPING, IDLE])
        self.assertEqual(w.watch_status.text(), IDLE)

    def test_recording_timer_ticks_on_the_host_clock(self):
        w = self.make_widget(self.port.name, first_byte_timeout=5.0)
        now = [1000.0]
        w._clock = lambda: now[0]
        w._on_line(LOG_THEN_SLEEP[0])
        self.assertEqual(w.watch_status.text(), recording("0:00"))
        self.assertTrue(w._watch_timer.isActive())
        now[0] = 1042.0
        w._refresh_watch_status()
        self.assertEqual(w.watch_status.text(), recording("0:42"))
        w._on_line(LOG_THEN_SLEEP[1])
        self.assertEqual(w.watch_status.text(), IDLE)
        self.assertFalse(w._watch_timer.isActive())

    def test_a_new_capture_forgets_the_old_state(self):
        w = self.make_widget(self.port.name, first_byte_timeout=0.3)
        w._on_line(TEST_B[0])
        with mock.patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel):
            w.button.click()
            self.assertEqual(w.watch_status.text(), UNKNOWN)
            self.assertTrue(sc.wait_until(self.app, lambda: self.idle(w)))


class KeepListeningWidgetTest(sc.WidgetCase):
    def test_off_by_default_and_locked_while_reading(self):
        w = self.make_widget(self.port.name, first_byte_timeout=5.0, idle_timeout=10)
        self.assertFalse(w.keep_listening.isChecked())
        self.port.stream_forever()
        w.button.click()
        self.assertFalse(w.keep_listening.isEnabled())
        w.stop_capture()
        self.assertTrue(sc.wait_until(self.app, lambda: self.idle(w)))
        self.assertTrue(w.keep_listening.isEnabled())

    def test_listening_ignores_the_quiet_timeout_and_stop_keeps_what_arrived(self):
        w = self.make_widget(self.port.name, first_byte_timeout=0.3, idle_timeout=0.3)
        w.keep_listening.setChecked(True)
        with mock.patch.object(QMessageBox, "question") as question:
            self.port.send_later(LOG_THEN_SLEEP[:1], 0.4)
            w.button.click()
            self.assertEqual(w.status.text(), f"Listening on {self.port.name}… press Stop to finish.")
            self.assertTrue(sc.wait_until(self.app, lambda: w.watch_status.text().startswith("Recording…")))
            # Several quiet timeouts go by: still listening, nothing emitted.
            sc.wait_until(self.app, lambda: False, timeout_s=1.2)
            self.assertIsNotNone(w._thread)
            self.assertEqual(self.emitted, [])
            self.port.send_later(LOG_THEN_SLEEP[1:], 0.0)
            self.assertTrue(sc.wait_until(self.app, lambda: w.watch_status.text() == IDLE))
            t0 = time.monotonic()
            w.stop_capture()
            self.assertTrue(sc.wait_until(self.app, lambda: self.idle(w)))
            self.assertLess(time.monotonic() - t0, sc.QUICK_S)
        self.assertEqual(self.emitted, [LOG_THEN_SLEEP])      # once, everything that arrived
        self.assertEqual(w.status.text(), f"Stopped — captured {len(LOG_THEN_SLEEP)} lines.")
        question.assert_not_called()

    def test_a_dump_ending_while_listening_is_handed_over_at_once(self):
        w = self.make_widget(self.port.name, first_byte_timeout=0.3, idle_timeout=0.3)
        w.keep_listening.setChecked(True)
        handed = []
        w.dump_finished.connect(lambda lines, end: (handed.append((lines, end)), w.mark_saved(end)))
        lines = TEST_B[:2] + [READING] + TEST_B[2:] + LOG_THEN_SLEEP
        with mock.patch.object(QMessageBox, "question"):
            self.port.send_later(lines, 0.4)
            w.button.click()
            self.assertTrue(sc.wait_until(self.app, lambda: w.log_view.blockCount() >= len(lines)))
            self.assertIsNotNone(w._thread)
            w.stop_capture()
            self.assertTrue(sc.wait_until(self.app, lambda: self.idle(w)))
        self.assertEqual(handed, [(lines[:4], 4)])
        self.assertEqual(self.emitted, [LOG_THEN_SLEEP])        # only what came after

    def test_nothing_new_after_the_last_save_emits_nothing(self):
        w = self.make_widget(self.port.name, first_byte_timeout=0.3, idle_timeout=0.3)
        w.keep_listening.setChecked(True)
        w.dump_finished.connect(lambda lines, end: w.mark_saved(end))
        lines = TEST_B[:2] + [READING] + TEST_B[2:]
        with mock.patch.object(QMessageBox, "question"):
            self.port.send_later(lines, 0.4)
            w.button.click()
            self.assertTrue(sc.wait_until(self.app, lambda: w.log_view.blockCount() >= len(lines)))
            w.stop_capture()
            self.assertTrue(sc.wait_until(self.app, lambda: self.idle(w)))
        self.assertEqual(self.emitted, [])
        self.assertEqual(w.status.text(), "Stopped — nothing new since the last save.")

    def test_unsaved_hand_over_is_kept_for_stop(self):
        # mark_saved() never called (the save failed): Stop gets everything.
        w = self.make_widget(self.port.name, first_byte_timeout=0.3, idle_timeout=0.3)
        w.keep_listening.setChecked(True)
        lines = TEST_B[:2] + [READING] + TEST_B[2:]
        with mock.patch.object(QMessageBox, "question"):
            self.port.send_later(lines, 0.4)
            w.button.click()
            self.assertTrue(sc.wait_until(self.app, lambda: w.log_view.blockCount() >= len(lines)))
            w.stop_capture()
            self.assertTrue(sc.wait_until(self.app, lambda: self.idle(w)))
        self.assertEqual(self.emitted, [lines])

    def test_no_hand_over_when_not_listening(self):
        w = self.make_widget(self.port.name, first_byte_timeout=5.0, idle_timeout=0.3)
        handed = []
        w.dump_finished.connect(lambda *a: handed.append(a))
        lines = TEST_B[:2] + [READING] + TEST_B[2:]
        with mock.patch.object(QMessageBox, "question"):
            self.port.send_later(lines)
            w.button.click()
            self.assertTrue(sc.wait_until(self.app, lambda: self.emitted and self.idle(w)))
        self.assertEqual(handed, [])
        self.assertEqual(self.emitted, [lines])                 # exactly as before

    def test_unticked_the_capture_still_ends_on_its_own(self):
        w = self.make_widget(self.port.name, first_byte_timeout=5.0, idle_timeout=0.3)
        with mock.patch.object(QMessageBox, "question") as question:
            self.port.send_later(TEST_B)
            w.button.click()
            self.assertEqual(w.status.text(), f"Reading from {self.port.name}…")
            self.assertTrue(sc.wait_until(self.app, lambda: self.emitted and self.idle(w)))
        self.assertEqual(self.emitted, [TEST_B])
        self.assertEqual(w.status.text(), f"Finished — captured {len(TEST_B)} lines.")
        question.assert_not_called()


def dump(value: int = 960, rows: int = 1200) -> list[str]:
    """A whole dump as the watch prints it: wake, TRANSMIT_DATA, one log
    (rows readings, then its end row), back to SLEEP."""
    lines = [f"I (97068) esp: log{n}: ax: {value}, ay: -40, az: -12484, gx: 1, gy: 2, gz: 3, "
             "heartrate: 0" for n in range(rows)]
    lines.append(f"I (97070) esp: log{rows}: ax: 0, ay: 0, az: 0, gx: 0, gy: 0, gz: 0, heartrate: 0")
    return TEST_B[:2] + lines + TEST_B[2:]


class KeepListeningWindowTest(unittest.TestCase):
    """The whole window (test_serial_capture's setup: a scratch database and
    a scratch repo). Handoff 18's rule holds while listening: a dump is
    saved the moment it ends (TRANSMIT_DATA -> anything else), because it
    cleared the watch; Stop saves only what came after the last save."""

    setUpClass = sc.MainWindowSerialPanelTests.__dict__["setUpClass"]
    setUp = sc.MainWindowSerialPanelTests.setUp

    def dumps(self):
        folder = self.repo / "captures" / "dumps"
        return sorted(folder.iterdir(), key=lambda p: p.stat().st_mtime_ns) if folder.is_dir() else []

    def listen(self, lines, until, timeout_s=20):
        """Keep listening, send `lines`, wait for until(); still listening."""
        self.panel = self.window.serial_capture
        self.panel.idle_timeout = self.panel.first_byte_timeout = 0.3
        self.panel.keep_listening.setChecked(True)
        self.question = mock.patch.object(QMessageBox, "question").start()
        self.critical = mock.patch.object(QMessageBox, "critical").start()
        self.addCleanup(mock.patch.stopall)
        self.port.send_later(lines, 0.4)
        self.panel.button.click()
        self.assertTrue(sc.wait_until(self.app, until, timeout_s), self.panel.status.text())
        sc.wait_until(self.app, lambda: False, timeout_s=0.8)       # > 2 quiet timeouts
        self.assertIsNotNone(self.panel._thread, "listening must keep running")

    def stop(self):
        self.panel.stop_capture()
        self.assertTrue(sc.wait_until(self.app, lambda: self.panel._thread is None))
        sc.wait_until(self.app, lambda: False, timeout_s=0.3)

    def import_page(self):
        return [title for title, _ in sc.SECTION_META].index("Import & review")

    def test_a_dump_is_saved_the_moment_it_ends_and_listening_goes_on(self):
        lines = dump()
        self.listen(lines, lambda: len(self.dumps()) == 1)
        (saved,) = self.dumps()
        self.assertEqual(saved.read_text().splitlines(), lines)
        status = self.panel.status.text()
        self.assertTrue(status.startswith("Saved — 1 log found"), status)
        self.assertIn(saved.name, status)
        self.assertTrue(status.endswith("Still listening — press Stop to finish."), status)
        # Opened in Import & review, and that didn't stop listening.
        self.assertEqual(self.window.stack.currentIndex(), self.import_page())
        self.assertEqual(self.window.importer.dump_path().resolve(), saved.resolve())
        self.assertIsNotNone(self.panel._thread)
        self.stop()
        self.assertEqual(self.dumps(), [saved])                   # never saved twice
        self.assertEqual(self.panel.status.text(), "Stopped — nothing new since the last save.")
        self.critical.assert_not_called()
        self.question.assert_not_called()

    def test_stop_saves_only_what_came_after_the_last_save(self):
        lines = dump() + LOG_THEN_SLEEP
        self.listen(lines, lambda: len(self.dumps()) == 1 and self.panel.watch_status.text() == IDLE
                    and self.panel.log_view.blockCount() >= len(lines))
        self.stop()
        first, second = self.dumps()
        self.assertEqual(first.read_text().splitlines(), dump())
        self.assertEqual(second.read_text().splitlines(), LOG_THEN_SLEEP)

    def test_two_dumps_give_two_files(self):
        one, two = dump(960), dump(961, rows=1500)
        self.listen(one + two, lambda: len(self.dumps()) == 2)
        first, second = self.dumps()
        self.assertEqual(first.read_text().splitlines(), one)
        self.assertEqual(second.read_text().splitlines(), two)
        self.stop()
        self.assertEqual(len(self.dumps()), 2)

    def test_a_lost_closing_line_falls_back_to_stop(self):
        lines = dump()[:-1]                                       # no TRANSMIT_DATA -> SLEEP
        self.listen(lines, lambda: self.panel.log_view.blockCount() >= len(lines))
        self.assertEqual(self.dumps(), [])
        self.stop()
        (saved,) = self.dumps()
        self.assertEqual(saved.read_text().splitlines(), lines)

    def test_stop_saves_what_arrived(self):
        self.listen(LOG_THEN_SLEEP, lambda: self.panel.watch_status.text() == IDLE)
        self.assertEqual(self.dumps(), [])
        self.stop()
        (saved,) = self.dumps()
        self.assertEqual(saved.read_text().splitlines(), LOG_THEN_SLEEP)

    def test_a_failed_auto_save_is_saved_at_stop(self):
        from ..ui import main_window

        real = main_window.save_raw_dump
        calls = []

        def fail_once(*a, **kw):
            calls.append(1)
            if len(calls) == 1:
                raise OSError(28, "No space left on device")
            return real(*a, **kw)

        mock.patch.object(main_window, "save_raw_dump", side_effect=fail_once).start()
        lines = dump()
        self.listen(lines, lambda: len(calls) == 1)
        self.critical.assert_called_once()
        self.assertEqual(self.dumps(), [])
        self.stop()
        (saved,) = self.dumps()
        self.assertEqual(saved.read_text().splitlines(), lines)   # nothing lost

    def test_a_running_import_is_not_replaced(self):
        mock.patch.object(self.window.importer, "importing", return_value=True).start()
        self.listen(dump(), lambda: len(self.dumps()) == 1)
        (saved,) = self.dumps()
        self.assertIsNone(self.window.importer.dump_path())
        status = self.panel.status.text()
        self.assertTrue(status.startswith("Saved — 1 log found"), status)
        self.assertIn("An import is running", status)
        self.assertIn(saved.name, status)
        self.stop()


if __name__ == "__main__":
    unittest.main()
