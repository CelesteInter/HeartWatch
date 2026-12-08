"""Tests for handoff 20, Phase A: the data behind a session's Log report.

Plain-language overview: data/log_report.py's build_report(session_id)
gathers what the Log report shows -- a header (duration, readings, lines
lost over USB, the rate assumed, how much of the log has heart rate,
warnings), the plotted series (acceleration and gyro magnitude, heart
rate, the model's windows) and notes. It only reads: the database
(read-only) and the session's own capture file, found through its notes
and the captures folder's imports.csv.

Fixtures are imported the real way (save the dump, import its logs, or
import a legacy capture) into a scratch repo and a scratch database, with
a stub model. Nothing here touches the real data (tests/__init__.py's
guard).

    python -m unittest heartwatchapp.tests.test_log_report
"""

from __future__ import annotations

import csv
import hashlib
import math
import sqlite3
import unittest
from unittest import mock

import numpy as np

from .test_capture_import import ImportBase
from .test_log_dump import BOOT, DumpImportBase, dump_lines, dump_rate, rows_for, t_ms
from .test_ml_v2 import V2StubClassifier

NO_VALUE = "—"

# Log 1 of the two-log fixture: still, a constant reading (1 g straight
# down, 1 deg/s about x), HR 0 for its first second, three lines lost.
STILL_COUNTS = [0, 0, 16384, 131, 0, 0]
STILL_S = 20
LOST = (100, 101, 500)                     # log numbers dropped from log 1
HR_ZERO_MS = 1000
# Log 2: walking, |acc| = 1 + 0.5 sin(2 pi t / 0.8 s), no end row.
WALK_S = 30
WALK_PERIOD_S = 0.8


def still_log():
    n = rows_for(STILL_S)
    hr = [0 if t_ms(i) < HR_ZERO_MS else 64 for i in range(n)]
    return [list(STILL_COUNTS) for _ in range(n)], hr


def walking_log():
    n = rows_for(WALK_S)
    rows = [[0, 0, int(round(16384 * (1 + 0.5 * math.sin(2 * math.pi * (t_ms(i) / 1000) / WALK_PERIOD_S)))),
             0, 0, 0] for i in range(n)]
    return rows, 70


def drop_lines(lines, numbers):
    return [ln for ln in lines if not any(f" log{n}: " in ln for n in numbers)]


def files_state(*folders):
    """(path, size, mtime_ns, sha256) of every file under the folders."""
    out = []
    for folder in folders:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                st = p.stat()
                out.append((str(p), st.st_size, st.st_mtime_ns,
                            hashlib.sha256(p.read_bytes()).hexdigest()))
    return out


def db_contents(path):
    """sha256 of a dump of every table (schema and rows) of the database."""
    conn = sqlite3.connect(path)
    try:
        return hashlib.sha256("\n".join(conn.iterdump()).encode()).hexdigest()
    finally:
        conn.close()


def finite(x):
    x = np.asarray(x, dtype=float)
    return x[~np.isnan(x)]


def stored_paths(captures):
    with (captures / "imports.csv").open(newline="") as f:
        return [row["path"] for row in csv.DictReader(f)]


# ---------------------------------------------------------- downsampling

class PlotSeriesTest(unittest.TestCase):
    def series(self, *a, **kw):
        from ..data import log_report

        return log_report.plot_series(*a, **kw)

    def test_short_series_is_kept_whole(self):
        t = np.arange(1000) / 100.0
        y = np.sin(t)
        x, v = self.series(t, y)
        np.testing.assert_array_equal(x, t)
        np.testing.assert_array_equal(v, y)

    def test_long_series_is_capped_and_keeps_a_spike_and_a_dip(self):
        n = 100_000
        t = np.arange(n) / 100.0
        y = np.zeros(n)
        y[54_321] = 9.0
        y[77_777] = -7.0
        x, v = self.series(t, y)
        self.assertLessEqual(len(finite(v)), 5000)
        self.assertIn(9.0, v)
        self.assertIn(-7.0, v)
        self.assertIn(t[54_321], x)
        self.assertTrue(np.all(np.diff(finite(x)) >= 0), "points must stay in time order")

    def test_custom_cap(self):
        t = np.arange(10_000) / 100.0
        x, v = self.series(t, np.random.default_rng(0).normal(size=10_000), cap=200)
        self.assertLessEqual(len(finite(v)), 200)

    def test_a_gap_over_one_second_breaks_the_line(self):
        t = np.concatenate([np.arange(0, 10, 0.01), np.arange(70, 80, 0.01)])
        x, v = self.series(t, np.ones(len(t)))
        nan_at = np.flatnonzero(np.isnan(v))
        self.assertEqual(len(nan_at), 1)
        i = nan_at[0]
        self.assertLess(x[i - 1], 10)
        self.assertGreaterEqual(x[i + 1], 70)

    def test_a_gap_of_one_second_or_less_does_not(self):
        t = np.array([0.0, 0.5, 1.5, 2.5, 3.0])          # largest gap exactly 1 s
        x, v = self.series(t, np.ones(5))
        self.assertFalse(np.isnan(v).any())

    def test_gaps_are_kept_when_downsampling(self):
        t = np.concatenate([np.arange(0, 400, 0.01), np.arange(1000, 1400, 0.01)])
        x, v = self.series(t, np.ones(len(t)))
        self.assertLessEqual(len(finite(v)), 5000)
        self.assertEqual(int(np.isnan(v).sum()), 1)

    def test_empty(self):
        x, v = self.series(np.array([]), np.array([]))
        self.assertEqual(len(x), 0)
        self.assertEqual(len(v), 0)


# ------------------------------------------------------ dump sessions

class DumpReportTest(DumpImportBase):
    """A two-log dump (still with 3 lost lines; walking with no end row),
    each log imported as its own session."""

    def setUp(self):
        super().setUp()
        from ..ml import dump_import

        lines = drop_lines(BOOT + dump_lines([still_log(), walking_log()], end_last=False), LOST)
        self.dump_path = dump_import.save_raw_dump(lines, self.finished,
                                                   captures_dir=self.captures, repo_root=self.root)
        outcomes = self.import_dump(self.dump_path, self.requests(self.dump_path, [1, 2]),
                                    classifier=V2StubClassifier(["Still"]))
        self.still_id, self.walk_id = (o.result.session_id for o in outcomes)

    def build(self, session_id):
        from ..data import log_report

        return log_report.build_report(session_id, db_path=self.db_path, captures_dir=self.captures,
                                       repo_root=self.root)

    def test_kind(self):
        self.assertEqual(self.build(self.still_id).kind, "dump")

    def test_header_counts(self):
        r = self.build(self.still_id)
        n = rows_for(STILL_S)
        self.assertEqual(r.readings, n - len(LOST))
        self.assertEqual(r.log_numbers, n)
        self.assertEqual(r.lost_lines, len(LOST))
        self.assertEqual(r.field("readings"), f"{n - len(LOST):,}")
        self.assertEqual(r.field("lost"), "3")
        self.assertEqual(r.readings_line(), f"{n - len(LOST):,} readings · 3 lost over USB")

    def test_duration(self):
        r = self.build(self.still_id)
        self.assertAlmostEqual(r.duration_s, t_ms(rows_for(STILL_S) - 1) / 1000, places=3)

    def test_rate_is_worked_out_from_the_session(self):
        r = self.build(self.still_id)
        self.assertAlmostEqual(r.rate_hz, dump_rate(), delta=0.01)
        self.assertEqual(r.field("rate"), f"{r.rate_hz:.2f} Hz")
        self.assertFalse(any("rate" in w.lower() for w in r.warnings), r.warnings)

    def test_hr_percent_of_readings(self):
        r = self.build(self.still_id)
        kept = [i for i in range(rows_for(STILL_S)) if i not in LOST]
        pct = 100 * sum(1 for i in kept if t_ms(i) >= HR_ZERO_MS) / len(kept)
        self.assertAlmostEqual(r.hr_percent, pct, places=6)
        self.assertEqual(r.field("hr"), f"Heart rate in {pct:.1f}% of readings")

    def test_warnings_come_from_the_log_itself(self):
        self.assertEqual(self.build(self.still_id).warnings, ["3 lines were lost over USB"])
        # Log 2 starts at a log number other than 0: no false "start missed";
        # it has no end row, so it may be incomplete.
        self.assertEqual(self.build(self.walk_id).warnings, ["The last log may be incomplete"])

    def test_no_warnings_reads_none(self):
        r = self.build(self.still_id)
        r.warnings = []
        self.assertEqual(r.field("warnings"), "None")

    def test_hr_cap_note(self):
        from ..data.dump_sessions import HR_CAP_NOTE

        self.assertIn(HR_CAP_NOTE, self.build(self.still_id).notes)

    def test_still_part_has_a_constant_magnitude(self):
        r = self.build(self.still_id)
        acc = finite(r.acc[1])
        self.assertTrue(np.allclose(acc, 1.0), (acc.min(), acc.max()))
        self.assertTrue(np.allclose(finite(r.gyro[1]), 1.0))

    def test_walking_part_has_the_known_period(self):
        r = self.build(self.walk_id)
        t, acc = r.acc
        self.assertFalse(np.isnan(acc).any())               # 30 s, under the cap: every reading
        self.assertEqual(len(acc), rows_for(WALK_S))
        self.assertAlmostEqual(float(acc.max()), 1.5, places=3)
        self.assertAlmostEqual(float(acc.min()), 0.5, places=3)
        # Dominant period from the FFT on an even grid.
        grid = np.arange(t[0], t[-1], 0.01)
        y = np.interp(grid, t, acc) - acc.mean()
        freqs = np.fft.rfftfreq(len(grid), 0.01)
        peak = freqs[np.argmax(np.abs(np.fft.rfft(y))[1:]) + 1]
        self.assertAlmostEqual(1 / peak, WALK_PERIOD_S, delta=0.02)

    def test_series_times_are_seconds_from_the_start(self):
        r = self.build(self.still_id)
        self.assertEqual(float(r.acc[0][0]), 0.0)
        self.assertAlmostEqual(float(finite(r.acc[0])[-1]), r.duration_s, places=3)

    def test_lost_lines_do_not_break_the_line(self):
        self.assertFalse(np.isnan(self.build(self.still_id).acc[1]).any())

    def test_heart_rate_series(self):
        bpm = finite(self.build(self.still_id).hr[1])
        self.assertTrue(len(bpm) > 0)
        self.assertTrue(np.all(bpm == 64))

    def test_windows(self):
        from ..ml import spec

        r = self.build(self.still_id)
        # ml/preprocess.py: 100 ms bins, TRIM_S of bins off each end, whole windows.
        bins = t_ms(rows_for(STILL_S) - 1) // spec.BIN_MS + 1
        trim = spec.TRIM_S * spec.RATE_HZ
        self.assertEqual(len(r.window_labels), (bins - 2 * trim) // spec.WINDOW_SAMPLES)
        self.assertEqual(set(r.window_labels), {"Still"})
        self.assertTrue(np.allclose(r.window_confidence, 0.875))
        np.testing.assert_allclose(np.asarray(r.window_end_s) - np.asarray(r.window_start_s),
                                   spec.WINDOW_MS / 1000)
        self.assertGreaterEqual(float(r.window_start_s[0]), spec.TRIM_S - 0.01)

    def test_rate_mismatch_is_a_warning(self):
        from ..ml import dump_import, log_dump

        lines = BOOT + dump_lines([still_log()]) + ["I (1) esp: another capture"]
        with mock.patch.object(log_dump, "DUMP_RATE_HZ", 100.0):
            path = dump_import.save_raw_dump(lines, self.finished + 1_000,
                                             captures_dir=self.captures, repo_root=self.root)
            reqs = {1: self.request(started_at_ms=self.finished - 10 * 3_600_000)}
            out = self.import_dump(path, reqs, classifier=V2StubClassifier(["Still"]))
        r = self.build(out[0].result.session_id)
        self.assertAlmostEqual(r.rate_hz, 100.0, delta=0.01)
        self.assertTrue(any("100.00 Hz" in w and f"{dump_rate():g} Hz" in w for w in r.warnings),
                        r.warnings)

    def test_missing_file_gives_dashes(self):
        for rel in stored_paths(self.captures):
            (self.root / rel).unlink()
        r = self.build(self.still_id)
        for key in ("lost", "rate", "hr", "warnings"):
            self.assertEqual(r.field(key), NO_VALUE, key)
        self.assertEqual(r.readings, rows_for(STILL_S) - len(LOST))   # from the database
        self.assertTrue(any("not found" in n for n in r.notes), r.notes)

    def test_changed_file_gives_dashes(self):
        p = self.root / stored_paths(self.captures)[0]
        p.write_bytes(p.read_bytes() + b"\n")
        r = self.build(self.still_id)
        self.assertEqual(r.field("lost"), NO_VALUE)
        self.assertTrue(any("changed" in n for n in r.notes), r.notes)

    def assert_builder_writes_nothing(self):
        """The database's contents and every file in the scratch repo (the
        capture files, the raw dump, imports.csv) are unchanged; the only
        new files allowed are SQLite's -wal / -shm side files."""
        side = {self.db_path.name + "-wal", self.db_path.name + "-shm"}
        names = {p.name for p in self.db_path.parent.iterdir()}
        db_before, repo_before = db_contents(self.db_path), files_state(self.root)
        for sid in (self.still_id, self.walk_id):
            self.build(sid)
        self.assertEqual(db_contents(self.db_path), db_before, "the database's contents changed")
        self.assertEqual(files_state(self.root), repo_before, "a capture file changed")
        self.assertLessEqual({p.name for p in self.db_path.parent.iterdir()} - names, side)

    def test_builder_writes_nothing(self):
        self.writer.stop()                                  # nothing else may write meanwhile
        self.assert_builder_writes_nothing()

    def test_builder_writes_nothing_while_the_app_has_the_database_open(self):
        self.assert_builder_writes_nothing()                # the writer is open, and idle

    def test_unknown_session(self):
        with self.assertRaises(LookupError):
            self.build(9999)


# ----------------------------------------------------- legacy sessions

class LegacyReportTest(ImportBase):
    """ImportBase's source: 30 s moving (HR 72, 0, 74 repeating), an EOL
    row, a 60 s pause, 30 s moving (HR 80)."""

    def setUp(self):
        super().setUp()
        self.sid = self.do_import(classifier=V2StubClassifier(["Walking"])).session_id

    def build(self, session_id):
        from ..data import log_report

        return log_report.build_report(session_id, db_path=self.db_path, captures_dir=self.captures,
                                       repo_root=self.root)

    def test_kind_and_dashes(self):
        r = self.build(self.sid)
        self.assertEqual(r.kind, "legacy")
        self.assertIsNone(r.lost_lines)
        self.assertEqual(r.field("lost"), NO_VALUE)
        self.assertEqual(r.field("rate"), NO_VALUE)
        self.assertEqual(r.field("warnings"), NO_VALUE)
        self.assertEqual(r.readings_line(), f"{r.readings:,} readings · lost over USB: {NO_VALUE}")

    def test_readings_from_the_database(self):
        self.assertEqual(self.build(self.sid).readings, 600)    # the EOL row is not a reading

    def test_hr_percent_of_heart_rate_lines(self):
        r = self.build(self.sid)
        # 601 HR lines (the EOL row has one, 0): 200 + 300 non-zero.
        self.assertAlmostEqual(r.hr_percent, 100 * 500 / 601, places=6)
        self.assertEqual(r.field("hr"), f"Heart rate in {100 * 500 / 601:.1f}% of heart-rate lines")

    def test_no_hr_cap_note(self):
        from ..data.dump_sessions import HR_CAP_NOTE

        self.assertNotIn(HR_CAP_NOTE, self.build(self.sid).notes)

    def test_the_pause_is_a_gap_not_a_bridged_line(self):
        r = self.build(self.sid)
        for name in ("acc", "gyro", "hr"):
            x, v = getattr(r, name)
            nan_at = np.flatnonzero(np.isnan(v))
            self.assertEqual(len(nan_at), 1, name)
            i = nan_at[0]
            self.assertGreater(x[i + 1] - x[i - 1], 50, name)

    def test_windows(self):
        r = self.build(self.sid)
        self.assertTrue(len(r.window_labels) > 0)
        self.assertEqual(set(r.window_labels), {"Walking"})


# ------------------------------------------------ sessions with no file

class NoFileReportTest(ImportBase):
    def make_session(self, imu=(), hr=(), end=None):
        from ..data import db

        conn = sqlite3.connect(self.db_path)
        try:
            sid = db.start_session(conn, "AA:BB", None, 1 / 16384, 1 / 131, 1_000_000)
            db.insert_imu_batch(conn, sid, list(imu))
            db.insert_hr_batch(conn, sid, list(hr))
            if end is not None:
                db.end_session(conn, sid, end)
            conn.commit()
        finally:
            conn.close()
        return sid

    def build(self, sid):
        from ..data import log_report

        return log_report.build_report(sid, db_path=self.db_path, captures_dir=self.captures,
                                       repo_root=self.root)

    def test_a_live_session_gives_dashes_and_doesnt_crash(self):
        sid = self.make_session(imu=[(1_000_000 + 10 * i, 0, 0, 16384, 0, 0, 0) for i in range(500)],
                                hr=[(1_000_000 + 1000 * i, 70, None) for i in range(5)], end=1_004_990)
        r = self.build(sid)
        self.assertEqual(r.kind, "other")
        self.assertEqual(r.readings, 500)
        self.assertAlmostEqual(r.duration_s, 4.99)
        for key in ("lost", "rate", "hr", "warnings"):
            self.assertEqual(r.field(key), NO_VALUE, key)
        self.assertEqual(len(r.window_labels), 0)
        self.assertTrue(np.allclose(finite(r.acc[1]), 1.0))

    def test_placeholder_scales_show_no_movement(self):
        from ..data import db, log_report

        conn = sqlite3.connect(self.db_path)
        try:
            sid = db.start_session(conn, "demo", None, 1.0, 1.0, 1_000_000)
            db.insert_imu_batch(conn, sid, [(1_000_000 + 10 * i, 0, 0, 1000, 0, 0, 0) for i in range(50)])
            db.end_session(conn, sid, 1_000_490)
            conn.commit()
        finally:
            conn.close()
        r = self.build(sid)
        self.assertEqual(len(r.acc[0]), 0)
        self.assertIn(log_report.PLACEHOLDER_NOTE, r.notes)
        self.assertEqual(r.readings, 50)

    def test_an_empty_open_session(self):
        r = self.build(self.make_session())
        self.assertEqual(r.readings, 0)
        self.assertEqual(r.field("duration"), NO_VALUE)       # still open: no end
        self.assertEqual(len(r.acc[0]), 0)


if __name__ == "__main__":
    unittest.main()
