"""Tests for handoff 18, Phase A: the watch's log dump -> SQLite.

Plain-language overview: a dump is the burst of readings the watch prints
over USB. ml/log_dump.py splits it into logs at the all-zero end rows and
turns each log into the same Recording the old capture reader makes;
ml/dump_import.py saves the raw dump and imports chosen logs, each as its
own session, through capture_import.import_capture(format="esp-dump-v0").

Fixtures are built here, in temp folders; the real database, the real
ml/captures.csv, ml/models/ and heartwatchapp/capture.txt are never used
(the parity test only READS Bobby's tracked capture). New modules are
imported inside the tests, so on the old code each test fails on its own.

    python -m unittest heartwatchapp.tests.test_log_dump
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import os
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from ..ml import inference
from .test_capture_import import REPO_ROOT, ImportBase, moving, run_cli
from .test_ml_v1 import TempDirTest, manifest_row, plus, write_capture, write_manifest
from .test_ml_v2 import V2StubClassifier

END = [0, 0, 0, 0, 0, 0]
RANGES = {"accel_range_g": 2, "gyro_range_dps": 250}
HAVE_MODEL = inference.MODEL_PATH.is_file() and inference.METADATA_PATH.is_file()

# The task watchdog's output, in the shape main firmware prints it mid-dump
# (synthetic addresses).
WATCHDOG = [
    "E (431619) task_wdt: Task watchdog got triggered. The following tasks/users did not "
    "reset the watchdog in time:",
    "E (431619) task_wdt:  - IDLE0 (CPU 0)",
    "E (431619) task_wdt: Tasks currently running:",
    "E (431619) task_wdt: CPU 0: main",
    "E (431619) task_wdt: CPU 1: IDLE1",
    "E (431619) task_wdt: Print CPU 0 (current core) backtrace",
    "",
    "",
    "Backtrace: 0x4200B4B2:0x3FC95400 0x4200B8C4:0x3FC95420 0x403782C5:0x3FC95450",
    "",
]
BOOT = ["ESP-ROM:esp32s3-20210327", "I (312) esp: PSRAM detected: 8388608 bytes",
        "I (842) mpu: MPU initialized: WHO_AM_I=0x70", ""]


def row_line(n: int, c, hr: int = 64) -> str:
    return (f"I ({400_000 + 10 * n}) esp: log{n}: ax: {c[0]}, ay: {c[1]}, az: {c[2]}, "
            f"gx: {c[3]}, gy: {c[4]}, gz: {c[5]}, heartrate: {hr}")


def dump_lines(logs, start: int = 0, end_last: bool = True) -> list[str]:
    """Main-firmware style: one index counting through every log, each log
    followed by its end row (which takes an index of its own). logs:
    [(rows, hr)], hr one number or one value per row."""
    lines, n = [], start
    for k, (rows, hr) in enumerate(logs):
        for i, c in enumerate(rows):
            lines.append(row_line(n, c, hr[i] if isinstance(hr, list) else hr))
            n += 1
        if end_last or k < len(logs) - 1:
            lines.append(row_line(n, END, 0))
            n += 1
    return lines


# Rate-independent fixtures: sized in seconds at whatever DUMP_RATE_HZ is,
# so the tests hold at the measured rate and at any later one.

def dump_rate() -> float:
    from ..ml import log_dump

    return log_dump.DUMP_RATE_HZ


def rows_for(seconds: float) -> int:
    """Readings for a log that lasts just under `seconds` at DUMP_RATE_HZ
    (its duration then shows as seconds - 1, e.g. 30 -> "0:29")."""
    return math.ceil(seconds * dump_rate())


def t_ms(n: int) -> int:
    """Reading n's time, ms from the log's first reading, at DUMP_RATE_HZ."""
    return int(np.rint(n * 1000 / dump_rate()))


def hr_by_time(n: int, zero_ms, bpm) -> list[int]:
    """Per-reading heart rate for n readings: 0 inside any (from, to) ms
    span of `zero_ms`, otherwise bpm(t_ms) (a number or a function)."""
    out = []
    for i in range(n):
        t = t_ms(i)
        out.append(0 if any(a <= t < b for a, b in zero_ms) else bpm(t) if callable(bpm) else bpm)
    return out


def parse(lines, rate_hz=None):
    from ..ml import log_dump

    return log_dump.parse_dump(lines, log_dump.DUMP_RATE_HZ if rate_hz is None else rate_hz)


# ------------------------------------------------------------- splitting

class SplitTest(TempDirTest):
    def test_main_style_dump_splits_at_each_end_row(self):
        res = parse(BOOT + dump_lines([(moving(200), 70), (moving(160, 1), 72)]))
        self.assertEqual([log.rows for log in res.logs], [200, 160])
        # One index through the dump; each end row has its own (log200, log361).
        self.assertEqual([(log.first_index, log.last_index) for log in res.logs], [(0, 199), (201, 360)])
        self.assertTrue(all(log.ended for log in res.logs))
        self.assertEqual(res.warnings, [])
        self.assertEqual((res.lost_lines, res.empty_logs), (0, 0))
        self.assertEqual(res.ignored_lines, 3)                     # boot text
        self.assertEqual(res.readings, 362)
        # Each log's time starts at 0, from its own first number.
        second = res.logs[1]
        self.assertEqual(second.ts_ms[0], 0)
        self.assertEqual(second.duration_ms, t_ms(159))
        self.assertEqual(second.counts[0].tolist(), moving(160, 1)[0])

    def test_final_integration_style_dump_is_one_log(self):
        res = parse(dump_lines([(moving(300), 66)]))
        self.assertEqual(len(res.logs), 1)
        self.assertEqual((res.logs[0].first_index, res.logs[0].rows), (0, 300))
        self.assertTrue(res.logs[0].ended)
        self.assertEqual(res.warnings, [])

    def test_two_end_rows_in_a_row_is_an_empty_log_skipped_and_counted(self):
        lines = dump_lines([(moving(160), 70)]) + [row_line(161, END, 0)] + \
            dump_lines([(moving(160, 1), 70)], start=162)
        res = parse(lines)
        self.assertEqual(len(res.logs), 2)
        self.assertEqual(res.empty_logs, 1)
        self.assertEqual([log.number for log in res.logs], [1, 2])
        self.assertEqual(res.warnings, [])

    def test_missing_last_end_row_warns(self):
        res = parse(dump_lines([(moving(160), 70), (moving(160, 1), 70)], end_last=False))
        self.assertEqual(len(res.logs), 2)
        self.assertFalse(res.logs[1].ended)
        self.assertEqual(res.warnings, ["The last log may be incomplete"])

    def test_dump_not_starting_at_log0_warns(self):
        res = parse(dump_lines([(moving(160), 70)], start=5))
        self.assertEqual(res.warnings, ["The start of the dump may have been missed"])

    def test_index_gap_like_the_real_one_stays_a_time_gap(self):
        # The real dump lost log595 where the watchdog output cut in.
        lines = dump_lines([(moving(700), 64)])
        k = lines.index(row_line(595, moving(700)[595], 64))
        lines = lines[:k] + WATCHDOG + lines[k + 1:]
        res = parse(lines)
        log, = res.logs
        self.assertEqual((log.rows, log.span, log.lost_lines), (699, 700, 1))
        self.assertEqual(res.lost_lines, 1)
        self.assertEqual(res.warnings, ["1 line was lost over USB"])
        i = int(np.searchsorted(log.index, 596))
        self.assertEqual(log.ts_ms[i] - log.ts_ms[i - 1], t_ms(596) - t_ms(594))  # the gap stays
        self.assertEqual(log.duration_ms, t_ms(699))

    def test_watchdog_and_other_lines_are_ignored_and_counted(self):
        lines = dump_lines([(moving(160), 70)])
        lines = BOOT + lines[:50] + WATCHDOG + lines[50:] + ["I (433019) esp: State changed: "
                                                             "TRANSMIT_DATA -> SLEEP"]
        res = parse(lines)
        self.assertEqual(res.logs[0].rows, 160)
        self.assertEqual(res.lost_lines, 0)
        self.assertEqual(res.ignored_lines, 3 + 7 + 1)
        self.assertEqual(res.blank_lines, 1 + 3)
        self.assertEqual(res.warnings, [])

    def test_several_lost_lines_are_counted(self):
        lines = dump_lines([(moving(300), 70)])
        del lines[100:104]
        res = parse(lines)
        self.assertEqual(res.warnings, ["4 lines were lost over USB"])

    def test_ansi_colour_codes_are_stripped(self):
        lines = [f"\x1b[0;32m{line}\x1b[0m" for line in dump_lines([(moving(160), 70)])]
        res = parse(lines)
        self.assertEqual(res.logs[0].rows, 160)
        self.assertNotIn("\x1b", res.logs[0].text())

    def test_cr_no_final_newline_and_bad_bytes(self):
        from ..ml import log_dump

        raw = b"\xff\xfe boot noise\r\n" + "\r\n".join(dump_lines([(moving(160), 70)])).encode()
        path = self.dir / "dump.txt"
        path.write_bytes(raw)                                       # no final newline
        res, sha = log_dump.read_dump(path)
        self.assertEqual(sha, hashlib.sha256(raw).hexdigest())
        self.assertEqual(res.logs[0].rows, 160)
        self.assertTrue(res.logs[0].ended)                          # the last line, no newline
        self.assertEqual(res.ignored_lines, 1)
        self.assertFalse(any("\r" in line for line in res.logs[0].lines))

    def test_raw_chunks_with_newlines_inside_are_split(self):
        res = parse(["\n".join(dump_lines([(moving(160), 70)])) + "\r\n"])
        self.assertEqual(res.logs[0].rows, 160)

    def test_hr_zero_at_start_and_mid_log_is_a_normal_row(self):
        hr = [0] * 46 + [64] * 100 + [0] * 20 + [66] * 34
        res = parse(dump_lines([(moving(200), hr)]))
        log, = res.logs                                             # no split on HR 0
        self.assertEqual(log.rows, 200)
        self.assertEqual(log.hr.tolist(), hr)
        self.assertTrue(log.has_hr)

    def test_only_all_seven_zero_is_an_end_row(self):
        lines = dump_lines([(moving(160), 70)])
        lines[10] = row_line(10, END, 61)                           # zero motion but a heart rate
        res = parse(lines)
        self.assertEqual(len(res.logs), 1)
        no_hr = parse(dump_lines([(moving(160), 0)]))
        self.assertEqual(len(no_hr.logs), 1)
        self.assertFalse(no_hr.logs[0].has_hr)

    def test_logs_under_15_seconds_are_too_short(self):
        from ..ml import log_dump

        need = log_dump.min_log_rows(log_dump.DUMP_RATE_HZ)
        self.assertEqual(need, math.ceil(15 * log_dump.DUMP_RATE_HZ))
        res = parse(dump_lines([(moving(need - 1), 70), (moving(need), 70)]))
        self.assertEqual([log.too_short for log in res.logs], [True, False])

    def test_numbers_starting_again_split_and_warn(self):
        lines = dump_lines([(moving(160), 70)], end_last=False) + dump_lines([(moving(160, 1), 70)])
        res = parse(lines)
        self.assertEqual(len(res.logs), 2)
        self.assertFalse(res.logs[0].ended)
        self.assertEqual(len(res.warnings), 1)
        self.assertIn("more than one dump", res.warnings[0])

    def test_empty_input(self):
        res = parse([])
        self.assertEqual((res.logs, res.warnings, res.readings), ([], [], 0))

    def test_rate_is_never_assumed(self):
        """The same dump at two rates: every time scales by the ratio."""
        lines = dump_lines([(moving(400), 70), (moving(200, 1), 70)])
        lines.pop(50)                                                # one lost line
        at10, at60 = parse(lines, 10), parse(lines, 60)
        for a, b in zip(at10.logs, at60.logs):
            self.assertEqual(a.rows, b.rows)
            np.testing.assert_allclose(b.ts_ms, a.ts_ms / 6, atol=1)
            self.assertAlmostEqual(b.duration_ms, a.duration_ms / 6, delta=1)
        self.assertEqual([log.duration_ms for log in at10.logs], [39_900, 19_900])
        self.assertEqual([log.duration_ms for log in at60.logs], [6650, 3317])
        # 15 s is 150 readings at 10 Hz but 900 at 60 Hz.
        self.assertEqual([log.too_short for log in at10.logs], [False, False])
        self.assertEqual([log.too_short for log in at60.logs], [True, True])

    def test_rate_must_be_positive(self):
        for bad in (0, -10, float("nan")):
            with self.assertRaises(ValueError):
                parse([], bad)

    def test_default_starts_stack_back_to_back_ending_at_finish(self):
        from ..ml import log_dump

        res = parse(dump_lines([(moving(300), 70), (moving(200, 1), 70), (moving(50, 2), 70)]))
        finish = 1_796_000_000_000
        starts = log_dump.default_starts(res.logs, finish)
        ends = [s + log.duration_ms for s, log in zip(starts, res.logs)]
        self.assertEqual(ends[-1], finish)
        self.assertEqual(ends[:-1], starts[1:])

    def test_log_text_is_its_lines_and_its_end_row(self):
        lines = dump_lines([(moving(160), 70), (moving(160, 1), 70)])
        res = parse(BOOT + lines)
        self.assertEqual(res.logs[0].text(), "\n".join(lines[:161]) + "\n")
        self.assertEqual(res.logs[1].text(), "\n".join(lines[161:]) + "\n")


class StateLineTest(unittest.TestCase):
    """The watch prints "State changed: X -> Y" live; the newest state tells
    whether it's still logging when a capture holds no readings."""

    def test_last_state_is_the_new_state_of_the_last_state_line(self):
        lines = ["I (96478) esp: State changed: SLEEP -> DISPLAY",
                 "\x1b[0;32mI (97068) esp: State changed: DISPLAY -> LOG\x1b[0m", "", "noise"]
        self.assertEqual(parse(lines).last_state, "LOG")
        self.assertEqual(parse(lines + ["I (99000) esp: State changed: LOG -> LOG_AND_DISPLAY\r"])
                         .last_state, "LOG_AND_DISPLAY")

    def test_no_state_line_is_none(self):
        self.assertIsNone(parse(BOOT).last_state)
        self.assertIsNone(parse([]).last_state)

    def test_state_lines_are_not_readings_and_dont_change_the_split(self):
        lines = ["I (1) esp: State changed: DISPLAY -> TRANSMIT_DATA"] + \
            dump_lines([(moving(160), 70)]) + ["I (2) esp: State changed: TRANSMIT_DATA -> SLEEP"]
        res = parse(lines)
        self.assertEqual((len(res.logs), res.logs[0].rows, res.ignored_lines), (1, 160, 2))
        self.assertEqual(res.last_state, "SLEEP")

    def test_still_logging_states(self):
        from ..ml import log_dump

        self.assertEqual(log_dump.STILL_LOGGING_STATES, {"LOG", "LOG_AND_DISPLAY"})


# -------------------------------------------------------- as a Recording

class RecordingTest(TempDirTest):
    def test_a_log_becomes_the_legacy_reader_shape(self):
        from ..ml import log_dump
        from ..ml.capture_analysis import analyze

        n = rows_for(30)
        res = parse(dump_lines([(moving(n), 70)]))
        rec = log_dump.to_recording(res.logs[0], **RANGES)
        self.assertEqual(rec.ts_ms.dtype, np.int64)
        np.testing.assert_array_equal(rec.ts_ms, [t_ms(i) for i in range(n)])
        self.assertEqual(rec.imu[0, 0], moving(n)[0][0] / 16384)
        self.assertEqual(rec.imu[0, 3], moving(n)[0][3] / 131)
        self.assertIsNone(rec.breaks)
        self.assertEqual((rec.meta["accel_scale"], rec.meta["gyro_scale"]), (1 / 16384, 1 / 131))
        self.assertEqual((rec.meta["eol_rows"], rec.meta["format"]), (1, "esp-dump-v0"))
        self.assertIn("clipping", rec.meta)
        a = analyze(rec, V2StubClassifier())
        self.assertEqual(len(a.rows), 4)                            # 30 s - 2 x 5 s trim = 4 windows
        self.assertEqual(a.duration_ms, t_ms(n - 1))

    def test_ranges_are_required_and_checked(self):
        from ..ml import log_dump

        log = parse(dump_lines([(moving(160), 70)])).logs[0]
        with self.assertRaises(TypeError):
            log_dump.to_recording(log)                              # no default range
        with self.assertRaises(ValueError):
            log_dump.to_recording(log, accel_range_g=3, gyro_range_dps=250)
        rec = log_dump.to_recording(log, accel_range_g=4, gyro_range_dps=500)
        self.assertEqual(rec.imu[0, 0], moving(160)[0][0] / 8192)

    def test_read_log_file_wants_exactly_one_log(self):
        from ..ml import log_dump

        one = self.dir / "one.txt"
        one.write_text("\n".join(dump_lines([(moving(160), 70)])) + "\n")
        rec = log_dump.read_log_file(one, **RANGES)
        self.assertEqual(rec.meta["sha256"], hashlib.sha256(one.read_bytes()).hexdigest())
        two = self.dir / "two.txt"
        two.write_text("\n".join(dump_lines([(moving(160), 70), (moving(160), 70)])) + "\n")
        with self.assertRaisesRegex(ValueError, "2 logs"):
            log_dump.read_log_file(two, **RANGES)
        none = self.dir / "none.txt"
        none.write_text("\n".join(BOOT))
        with self.assertRaisesRegex(ValueError, "no reading"):
            log_dump.read_log_file(none, **RANGES)

    def test_looks_like_dump(self):
        from ..ml import log_dump

        dump = self.dir / "d.txt"
        dump.write_text("\n".join(BOOT + dump_lines([(moving(10), 70)])))
        legacy = write_capture(self.dir / "l.txt", plus(10))
        self.assertTrue(log_dump.looks_like_dump(dump))
        self.assertFalse(log_dump.looks_like_dump(legacy))
        self.assertFalse(log_dump.looks_like_dump(self.dir / "missing.txt"))


# ------------------------------------------------------------- parity

@unittest.skipUnless(HAVE_MODEL, "no exported model in ml/models/")
class ParityTest(TempDirTest):
    """A continuous minute of Bobby's capture, read the old way (what
    predict_capture runs: capture_analysis.analyze_capture) and as a dump
    of the same 10 Hz readings: the model's input windows, its window
    labels and its probabilities must match. Walking and sitting, so both
    v2 classes are covered (the model is near-certain on both, so the
    windows and probabilities are compared, not just the labels)."""

    def segment_file(self, name: str) -> Path:
        """The first minute of the file's longest stretch between end rows."""
        from ..ml import recording

        ts, counts, _, _ = recording.read_legacy_counts(REPO_ROOT / "HeartWatch" / "test" / name)
        eol = np.flatnonzero(np.all(counts == 0, axis=1))
        edges = [-1, *eol.tolist(), len(ts)]
        a, b = max(zip(edges, edges[1:]), key=lambda e: e[1] - e[0])
        ts, counts = ts[a + 1:b], counts[a + 1:b]
        seg = ts < ts[0] + 60_000
        path = self.dir / f"segment_{name}"
        path.write_text("\n".join(
            f"I ({t}) mpu: AX: {c[0]}, AY: {c[1]}, AZ: {c[2]}, GX: {c[3]}, GY: {c[4]}, GZ: {c[5]}"
            for t, c in zip(ts[seg].tolist(), counts[seg].tolist())) + "\n")
        return path

    def check(self, name: str, expected: str):
        from ..ml import log_dump, preprocess, recording
        from ..ml.capture_analysis import analyze, analyze_capture

        legacy = self.segment_file(name)
        clf = inference.ActivityClassifier.load()
        old = analyze_capture(legacy, 2, 250, clf)

        # The same readings, 10 Hz (what the analysis bins them to), as dump rows.
        binned = preprocess.resample(recording.from_legacy_capture(legacy, None, **RANGES))
        scales = np.array([1 / 16384] * 3 + [1 / 131] * 3)
        rows = [row_line(k, np.rint(v / scales).astype(int).tolist(), 0)
                for k, (v, gap) in enumerate(zip(binned.imu, binned.gap)) if not gap]
        rows.append(row_line(len(binned.imu), END, 0))
        res = log_dump.parse_dump(rows, 10)
        new = analyze(log_dump.to_recording(res.logs[0], **RANGES), clf)

        self.assertGreaterEqual(len(old.rows), 8)
        self.assertEqual({r[2] for r in old.rows}, {expected})
        np.testing.assert_allclose(new.windows.X, old.windows.X, atol=1e-3)
        self.assertEqual([r[:3] for r in new.rows], [r[:3] for r in old.rows])
        np.testing.assert_allclose(clf.predict_proba(new.windows.X),
                                   clf.predict_proba(old.windows.X), atol=1e-3)
        self.assertEqual(new.model_version, "har-cnn-v2-magnitude")

    def test_walking_matches_predict_capture(self):
        self.check("BobbyWalking.txt", "Walking")

    def test_sitting_matches_predict_capture(self):
        self.check("BobbySitting.txt", "Still")


# ---------------------------------------------------------- raw dump save

class SaveRawDumpTest(TempDirTest):
    def setUp(self):
        super().setUp()
        self.root = self.dir / "repo"
        self.root.mkdir()
        self.captures = self.root / "HeartWatch" / "test" / "captures"
        self.lines = BOOT + dump_lines([(moving(20), 70)])
        self.finished = 1_796_000_123_000

    def save(self, lines=None, **kw):
        from ..ml import dump_import

        kw.setdefault("captures_dir", self.captures)
        return dump_import.save_raw_dump(self.lines if lines is None else lines, self.finished,
                                         repo_root=self.root, **kw)

    def test_saves_the_lines_under_dumps_with_its_name_and_time(self):
        path = self.save()
        data = ("\n".join(self.lines) + "\n").encode()
        sha = hashlib.sha256(data).hexdigest()
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(self.finished / 1000))
        self.assertEqual(path, self.captures.resolve() / "dumps" / f"{stamp}_dump_{sha[:8]}.txt")
        self.assertEqual(path.read_bytes(), data)
        self.assertEqual(int(path.stat().st_mtime * 1000), self.finished)
        self.assertEqual(sorted(p.name for p in path.parent.iterdir()), [path.name])  # no temp left

    def test_never_overwrites(self):
        first = self.save()
        self.assertEqual(self.save(), first)                       # same bytes: the same file
        first.write_text("something else")                         # the name taken by other bytes
        with self.assertRaises(FileExistsError):
            self.save()
        self.assertEqual(first.read_text(), "something else")
        self.assertEqual(len(list(first.parent.iterdir())), 1)

    def test_follows_the_captures_dir_setting(self):
        with mock.patch.dict(os.environ, {"HEARTWATCH_CAPTURES_DIR": "elsewhere/caps"}):
            path = self.save(captures_dir=None)
        self.assertEqual(path.parent, self.root.resolve() / "elsewhere" / "caps" / "dumps")

    def test_nothing_to_save(self):
        with self.assertRaises(ValueError):
            self.save(lines=[])

    def test_replacement_characters_are_kept(self):
        path = self.save(lines=["boot � noise"] + self.lines)
        self.assertIn("�", path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- import

class DumpImportBase(ImportBase):
    finished = 1_796_000_000_000

    def save_dump(self, logs, **kw):
        from ..ml import dump_import

        self.lines = BOOT + dump_lines(logs, **kw)
        return dump_import.save_raw_dump(self.lines, self.finished, captures_dir=self.captures,
                                         repo_root=self.root)

    def requests(self, dump_path, numbers, **changes):
        from ..ml import log_dump

        res, _ = log_dump.read_dump(dump_path)
        starts = log_dump.default_starts(res.logs, self.finished)
        return {n: self.request(started_at_ms=starts[n - 1], **changes) for n in numbers}

    def import_dump(self, path, requests, classifier=None):
        from ..ml import dump_import

        return dump_import.import_dump(path, requests,
                                       classifier=classifier or V2StubClassifier(["Still", "Walking"]),
                                       writer=self.writer, repo_root=self.root,
                                       captures_dir=self.captures, tracked_manifest=self.tracked)

    def imports_rows(self):
        return list(csv.DictReader(io.StringIO((self.captures / "imports.csv").read_text())))


class DumpImportTest(DumpImportBase):
    @staticmethod
    def hr1() -> list[int]:
        """Log 1 (30 s): HR 0 for the first 4.6 s and from 19.6 s to 22.6 s
        (at the start and mid-log), 64 bpm before that gap, 66 after it."""
        return hr_by_time(rows_for(30), [(0, 4600), (19_600, 22_600)],
                          lambda t: 64 if t < 19_600 else 66)

    def two_log_dump(self):
        return self.save_dump([(moving(rows_for(30)), self.hr1()), (moving(rows_for(20), 1), 71),
                               (moving(rows_for(4), 2), 0)])

    def check_two_sessions(self, path, outcomes, model_version):
        from ..ml import log_dump

        self.assertEqual([o.number for o in outcomes], [1, 2])
        self.assertTrue(all(o.error is None for o in outcomes))
        res, _ = log_dump.read_dump(path)
        sessions = self.sql("SELECT id, started_at, ended_at FROM sessions ORDER BY started_at")
        self.assertEqual(len(sessions), 2)
        starts = log_dump.default_starts(res.logs, self.finished)
        for (sid, started, ended), o, log in zip(sessions, outcomes, res.logs):
            self.assertEqual(sid, o.result.session_id)
            self.assertEqual((started, ended), (starts[log.number - 1],
                                                starts[log.number - 1] + log.duration_ms))
            imu = self.sql("SELECT ts, ax FROM imu_samples WHERE session_id = ? ORDER BY ts", sid)
            self.assertEqual(len(imu), log.rows)                     # the end row isn't stored
            self.assertEqual([t for t, _ in imu], (started + log.ts_ms).tolist())
            self.assertEqual(imu[0][1], int(log.counts[0][0]))
            hr = self.sql("SELECT ts, bpm FROM hr_samples WHERE session_id = ? ORDER BY ts", sid)
            self.assertNotIn(0, [b for _, b in hr])                   # never stored as 0 bpm
            preds = self.sql("SELECT DISTINCT model_version FROM predictions WHERE session_id = ?", sid)
            self.assertEqual(preds, [(model_version,)])
            # The stored file is the log on its own, byte for byte.
            self.assertEqual((self.root / o.result.stored_path).read_text(), log.text())
        # Log 1's HR: 0 s-4.6 s and 19.6 s-22.6 s have none. Seconds with
        # only zeros (0-3, 20, 21) get no HR row.
        hr1 = self.sql("SELECT ts FROM hr_samples WHERE session_id = ? ORDER BY ts", sessions[0][0])
        secs = [(t - sessions[0][1]) // 1000 for t, in hr1]
        self.assertEqual(secs, [s for s in range(30) if s not in (0, 1, 2, 3, 20, 21)])
        self.assertEqual(outcomes[0].result.hr_zero_dropped, self.hr1().count(0))
        rows = self.imports_rows()
        self.assertEqual([r["format"] for r in rows], ["esp-dump-v0"] * 2)
        self.assertEqual([r["use"] for r in rows], ["exclude"] * 2)

    def test_a_two_log_dump_becomes_two_sessions(self):
        path = self.two_log_dump()
        outcomes = self.import_dump(path, self.requests(path, [1, 2]))
        self.check_two_sessions(path, outcomes, "stub-v2")
        self.assertTrue(path.is_file())                              # the raw dump is kept

    @unittest.skipUnless(HAVE_MODEL, "no exported model in ml/models/")
    def test_with_the_real_model(self):
        path = self.two_log_dump()
        outcomes = self.import_dump(path, self.requests(path, [1, 2]),
                                    classifier=inference.ActivityClassifier.load())
        self.check_two_sessions(path, outcomes, "har-cnn-v2-magnitude")

    def test_reimporting_a_log_is_refused_as_a_duplicate(self):
        from ..ml import dump_import

        path = self.two_log_dump()
        self.import_dump(path, self.requests(path, [1]))
        before = self.snapshot()
        with self.assertRaises(dump_import.DumpImportError) as cm:
            self.import_dump(path, self.requests(path, [1, 2]))
        msg = str(cm.exception)
        self.assertIn("log 1: already imported", msg)
        self.assertNotIn("\n", msg)
        self.assertEqual(self.snapshot(), before)                    # log 2 wasn't imported either
        self.assertEqual(len(self.import_dump(path, self.requests(path, [2]))), 1)

    def test_one_refused_log_refuses_the_whole_import(self):
        from ..ml import dump_import

        path = self.two_log_dump()
        before = self.snapshot()
        with self.assertRaises(dump_import.DumpImportError) as cm:
            self.import_dump(path, self.requests(path, [1, 2, 3]))   # log 3 is 4 s long
        self.assertIn("nothing was imported: log 3: too short", str(cm.exception))
        self.assertEqual(self.snapshot(), before)

    def test_form_values_are_checked_before_anything_is_written(self):
        from ..ml import dump_import

        path = self.two_log_dump()
        before = self.snapshot()
        with self.assertRaisesRegex(dump_import.DumpImportError, "wearer"):
            self.import_dump(path, self.requests(path, [1, 2], wearer=" "))
        with self.assertRaisesRegex(dump_import.DumpImportError, "has no log 7"):
            self.import_dump(path, self.requests(path, [1]) | {7: self.request()})
        with self.assertRaisesRegex(dump_import.DumpImportError, "no logs"):
            self.import_dump(path, {})
        self.assertEqual(self.snapshot(), before)

    def test_a_failure_after_the_checks_is_reported_for_that_log_only(self):
        from ..ml import capture_import as ci

        path = self.two_log_dump()
        real = ci._write_session
        calls = []

        def second_fails(writer, **session):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("disk full")
            return real(writer, **session)

        with mock.patch.object(ci, "_write_session", second_fails):
            outcomes = self.import_dump(path, self.requests(path, [1, 2]))
        self.assertIsNotNone(outcomes[0].result)
        self.assertIsNone(outcomes[1].result)
        self.assertIn("disk full", outcomes[1].error)
        self.assertEqual(self.sql("SELECT COUNT(*) FROM sessions"), [(1,)])
        self.assertEqual(len(self.imports_rows()), 1)                 # log 2 left nothing behind
        retry = self.import_dump(path, self.requests(path, [2]))     # retrying is safe
        self.assertIsNone(retry[0].error)

    def test_a_lost_line_stays_a_gap_in_the_session(self):
        n = rows_for(30)
        path = self.save_dump([(moving(n), 70)])
        lines = path.read_text().splitlines()
        k = lines.index(row_line(120, moving(n)[120], 70))
        gappy = self.captures / "dumps" / "gappy.txt"
        gappy.write_text("\n".join(lines[:k] + WATCHDOG + lines[k + 1:]) + "\n")
        self.import_dump(gappy, self.requests(gappy, [1]))
        ts = [t for t, in self.sql("SELECT ts FROM imu_samples ORDER BY ts")]
        # Reading 120 is missing; every other reading keeps its own time.
        self.assertEqual([t - ts[0] for t in ts], [t_ms(i) for i in range(n) if i != 120])

    def test_check_capture_writes_nothing(self):
        from ..ml import capture_import as ci

        before = self.snapshot()
        a = ci.check_capture(self.source, self.request(), classifier=V2StubClassifier(),
                             repo_root=self.root, captures_dir=self.captures,
                             tracked_manifest=self.tracked)
        self.assertEqual(len(a.rows), 8)
        self.assertEqual(self.snapshot(), before)
        with self.assertRaisesRegex(ci.CaptureImportError, "format"):
            ci.check_capture(self.source, self.request(), classifier=V2StubClassifier(),
                             repo_root=self.root, captures_dir=self.captures,
                             tracked_manifest=self.tracked, format="csv")


# ---------------------------------------- a dump row in imports.csv

class DumpManifestRowTest(DumpImportBase):
    """An esp-dump-v0 row in imports.csv must not break anything that
    reads that manifest: the next legacy import's duplicate check, and
    predict_capture --manifest. (Both failed before manifest.FORMATS knew
    the format.)"""

    def write_dump_row(self):
        log = self.captures / "20261201-120000_Bobby_0123abcd.txt"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("\n".join(dump_lines([(moving(rows_for(30)), 70)])) + "\n")
        rel = log.relative_to(self.root).as_posix()
        row = {**manifest_row(rel, "unlabeled", use="exclude"),
               "sha256": hashlib.sha256(log.read_bytes()).hexdigest(), "format": "esp-dump-v0"}
        return write_manifest(self.captures / "imports.csv", [row], header=list(row)), rel

    def test_next_legacy_import_still_checks_duplicates(self):
        self.write_dump_row()
        res = self.do_import()                                      # a legacy capture
        self.assertEqual([r["format"] for r in self.imports_rows()], ["esp-dump-v0", "esp-idf-legacy"])
        self.assertTrue((self.root / res.stored_path).is_file())

    def test_predict_capture_reads_a_dump_row(self):
        imports, rel = self.write_dump_row()
        code, text = run_cli(["--manifest", str(imports), "--repo-root", str(self.root)],
                             V2StubClassifier())
        self.assertEqual(code, 0, text)
        self.assertIn(f"== {rel}  (label: none)", text)
        self.assertIn("windows: 4", text)

    def test_load_recording_dispatches_on_format(self):
        from ..ml import manifest

        imports, rel = self.write_dump_row()
        entry, = manifest.load_manifest(imports, self.root, include_unlabeled=True)
        rec = manifest.load_recording(entry, self.root)
        self.assertEqual(rec.source, "log-dump")
        self.assertEqual(len(rec), rows_for(30))
        self.assertEqual(rec.meta["manifest"]["format"], "esp-dump-v0")


if __name__ == "__main__":
    unittest.main()
