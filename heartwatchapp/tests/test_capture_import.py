"""Tests for handoff 15, Phase A1: importing a capture file end to end
(ml/capture_analysis.py, ml/capture_import.py, the manifest's `unlabeled`,
`sha256` and `format` additions, the IMPORT_SESSION writer job, config's
captures folder and manifest path).

Plain-language overview: an import reads a watch log, runs the model on
it, then keeps it -- the raw file in the captures folder, a row in
<captures>/imports.csv, and a database session with the samples, heart
rate and predictions. It is all or nothing: if any step fails, the earlier
ones are undone. These tests use temp folders, temp manifests and a
scratch database only; the real database, the real ml/captures.csv and
ml/models/ are never written.

New modules are imported inside the tests, so on the old code each test
fails on its own. The predict_capture golden test is the exception: it
pins the CLI's output from before the refactor, so it passes on both.

    python -m unittest heartwatchapp.tests.test_capture_import
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
import sqlite3
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from ..ml import spec
from .test_ml_v1 import EOL, TempDirTest, imu_line, manifest_row, plus, write_capture, write_manifest
from .test_ml_v2 import V2StubClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_FILES = ["Standing.txt", "Walking.txt", "Running.txt", "BobbyStand.txt",
              "BobbyWalking.txt", "BobbySitting.txt"]


def write_log(path: Path, segments, step_ms: int = 100) -> Path:
    """A capture in Bobby's layout. segments: [(t_start_ms, rows, bpms)],
    one HR line + one IMU line per row; bpms is one value per row (a list)
    or one number for all. Segments may be separated by any time gap."""
    lines = []
    for t_start, rows, bpms in segments:
        for i, c in enumerate(rows):
            t = t_start + i * step_ms
            bpm = bpms[i] if isinstance(bpms, list) else bpms
            lines += [f"E ({t}) heartrate: (stable) Heart rate:  {bpm} BPM", imu_line(t, c), "",
                      f"I ({t}) esp: ", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def moving(n, seed=0):
    """n rows of wrist motion (ax and gx swinging)."""
    rng = np.random.default_rng(seed)
    return [[int(rng.normal(0, 3000)), 0, 14000, int(rng.normal(0, 4000)), 0, 0] for _ in range(n)]


# ------------------------------------------------------------ golden CLI

# Captured from predict_capture on the code BEFORE this change (commit c349fe9).
GOLDEN_SINGLE = (
    'model: stub-v2  input transform: magnitude  classes: Still, Walking\n'
    '== <DIR>/golden/w.txt  (label: Walking → Walking)\n'
    'windows: 8 (dropped next to gaps: 0)\n'
    'per window (start–end, class, confidence):\n'
    '  0:05–0:10  Still  0.875\n'
    '  0:10–0:15  Still  0.875\n'
    '  0:15–0:20  Walking  0.875\n'
    '  0:20–0:25  Still  0.875\n'
    '  1:35–1:40  Walking  0.875\n'
    '  1:40–1:45  Walking  0.875\n'
    '  1:45–1:50  Still  0.875\n'
    '  1:50–1:55  Still  0.875\n'
    'segments:\n'
    '  Still 0:05–0:15 (2 windows)\n'
    '  Walking 0:15–0:20 (1 window)\n'
    '  Still 0:20–0:25 (1 window)\n'
    '  Walking 1:35–1:45 (2 windows)\n'
    '  Still 1:45–1:55 (2 windows)\n'
    'counts:\n'
    '  Still: 5/8 (62%)\n'
    '  Walking: 3/8 (38%)\n'
    'mean top probability: 0.875\n'
    'EOL rows: 1 (segments: 2)\n'
    'clipping (raw readings within 10 counts of the limits): ax 150, ay 0, az 0, gx 0, gy 0, gz 0; rows with any clipped axis 150/600 (25.00%) WARNING\n'
    '\n'
)
GOLDEN_MANIFEST = (
    'model: stub-v2  input transform: magnitude  classes: Still, Walking\n'
    '== t/Stand.txt  (label: Standing → Still)\n'
    'windows: 4 (dropped next to gaps: 0)\n'
    'per window (start–end, class, confidence):\n'
    '  0:05–0:10  Still  0.875\n'
    '  0:10–0:15  Still  0.875\n'
    '  0:15–0:20  Walking  0.875\n'
    '  0:20–0:25  Still  0.875\n'
    'segments:\n'
    '  Still 0:05–0:15 (2 windows)\n'
    '  Walking 0:15–0:20 (1 window)\n'
    '  Still 0:20–0:25 (1 window)\n'
    'counts:\n'
    '  Still: 3/4 (75%)\n'
    '  Walking: 1/4 (25%)\n'
    'mean top probability: 0.875\n'
    'EOL rows: 0 (segments: 1)\n'
    'clipping (raw readings within 10 counts of the limits): ax 0, ay 0, az 0, gx 0, gy 0, gz 0; rows with any clipped axis 0/300 (0.00%)\n'
    '\n'
    '== t/Walk.txt  (label: Walking → Walking)\n'
    'error: t/Walk.txt: too short for one 5 s window after trimming 5 s at each end (20 samples of 50 needed)\n'
    '\n'
    '== t/Run.txt  (label: Running (not a model class))\n'
    'windows: 4 (dropped next to gaps: 0)\n'
    'per window (start–end, class, confidence):\n'
    '  0:05–0:10  Still  0.875\n'
    '  0:10–0:15  Still  0.875\n'
    '  0:15–0:20  Walking  0.875\n'
    '  0:20–0:25  Still  0.875\n'
    'segments:\n'
    '  Still 0:05–0:15 (2 windows)\n'
    '  Walking 0:15–0:20 (1 window)\n'
    '  Still 0:20–0:25 (1 window)\n'
    'counts:\n'
    '  Still: 3/4 (75%)\n'
    '  Walking: 1/4 (25%)\n'
    'mean top probability: 0.875\n'
    'EOL rows: 0 (segments: 1)\n'
    'clipping (raw readings within 10 counts of the limits): ax 0, ay 0, az 0, gx 0, gy 0, gz 0; rows with any clipped axis 0/300 (0.00%)\n'
    '\n'
    "summary (most common predicted class vs the manifest label through the model's label_map):\n"
    '  ✓ t/Stand.txt: Standing → Still; predicted Still 3/4 (75%); 3/4 windows are Still\n'
    '  ! t/Walk.txt: error: too short for one 5 s window after trimming 5 s at each end (20 samples of 50 needed)\n'
    '  - t/Run.txt: Running: not a model class; predicted Still 3/4 (75%)\n'
)


def golden_fixtures(d: Path):
    """One file with clipping, an EOL row and a pause; a manifest with a
    good row, a too-short row and an excluded Running row."""
    single = write_log(d / "golden" / "w.txt", [
        (100_000, plus(150) + [[32767, 0, 14000, 0, 0, 0]] * 150, 65),
        (130_000, [EOL], 0),
        (190_000, plus(300), 70)])
    root = d / "repo"
    write_capture(root / "t" / "Stand.txt", plus(300))
    write_capture(root / "t" / "Walk.txt", plus(120))           # too short
    write_capture(root / "t" / "Run.txt", plus(300))
    mpath = write_manifest(d / "captures.csv", [
        manifest_row("t/Stand.txt", "Standing"), manifest_row("t/Walk.txt", "Walking"),
        manifest_row("t/Run.txt", "Running", use="exclude")])
    return single, root, mpath


def run_cli(argv, classifier) -> tuple[int, str]:
    from ..ml.tools import predict_capture

    out = io.StringIO()
    code = predict_capture.main(argv, classifier=classifier, out=out)
    return code, out.getvalue()


def golden_outputs(d: Path):
    single, root, mpath = golden_fixtures(d)
    stub = V2StubClassifier(["Still", "Still", "Walking", "Still", "Walking", "Walking"])
    first = run_cli([str(single), "--accel-range-g", "2", "--gyro-range-dps", "250",
                     "--label", "Walking"], stub)
    second = run_cli(["--manifest", str(mpath), "--repo-root", str(root)], stub)
    return [(code, text.replace(str(d), "<DIR>")) for code, text in (first, second)]


class PredictCaptureGoldenTest(TempDirTest):
    """The CLI prints exactly what it printed before the shared core was
    pulled out of it. (Exempt from fail-first: it pins existing output.)"""

    def test_single_file_output_is_unchanged(self):
        (code, text), _ = golden_outputs(self.dir)
        self.assertEqual(code, 0)
        self.assertEqual(text, GOLDEN_SINGLE)

    def test_manifest_output_is_unchanged(self):
        _, (code, text) = golden_outputs(self.dir)
        self.assertEqual(code, 1)
        self.assertEqual(text, GOLDEN_MANIFEST)


# ------------------------------------------------------------- fixtures

class ImportBase(TempDirTest):
    """A fake repo (with HeartWatch/test/), a temp tracked manifest, a
    scratch database with a running writer, and a source log outside the
    repo: 30 s moving, an EOL row, a 60 s pause, 30 s moving."""

    def setUp(self):
        super().setUp()
        from ..data import db
        from ..data.writer import DatabaseWriter

        self.root = self.dir / "repo"
        self.captures = self.root / "HeartWatch" / "test" / "captures"
        write_capture(self.root / "HeartWatch" / "test" / "Stand.txt", plus(300))
        (self.root / "heartwatchapp" / "ml").mkdir(parents=True)
        self.tracked = write_manifest(self.root / "heartwatchapp" / "ml" / "captures.csv",
                                      [manifest_row("HeartWatch/test/Stand.txt", "Standing")])
        self.tracked_bytes = self.tracked.read_bytes()
        self.db_path = self.dir / "scratch.db"
        db.init_db(self.db_path)
        self.writer = DatabaseWriter(self.db_path)
        self.writer.start()
        self.addCleanup(self.writer.stop)
        self.source = write_log(self.dir / "in" / "watch log.txt", [
            (500_000, moving(300), [72, 0, 74] * 100),
            (530_000, [EOL], 0),
            (590_000, moving(300, 1), 80)])
        self.mtime_s = 1_796_000_000
        os.utime(self.source, (self.mtime_s, self.mtime_s))

    def request(self, **changes):
        from ..ml import capture_import as ci

        values = dict(accel_range_g=2, gyro_range_dps=250, wearer="Bobby", wrist="left",
                      orientation="top-of-wrist", uploaded_by="Dylan", notes="desk test")
        values.update(changes)
        return ci.ImportRequest(**values)

    def do_import(self, source=None, classifier=None, **changes):
        from ..ml import capture_import as ci

        return ci.import_capture(source or self.source, self.request(**changes),
                                 classifier=classifier or V2StubClassifier(["Still", "Walking"]),
                                 writer=self.writer, repo_root=self.root,
                                 captures_dir=self.captures, tracked_manifest=self.tracked)

    def sql(self, query, *args):
        conn = sqlite3.connect(self.db_path)
        try:
            return conn.execute(query, args).fetchall()
        finally:
            conn.close()

    def snapshot(self):
        """Every file under the fake repo (path -> bytes) and the DB's row counts."""
        files = {str(p.relative_to(self.root)): p.read_bytes()
                 for p in sorted(self.root.rglob("*")) if p.is_file()}
        counts = {t: self.sql(f"SELECT COUNT(*) FROM {t}")[0][0]
                  for t in ("sessions", "imu_samples", "hr_samples", "predictions")}
        return files, counts


# ---------------------------------------------------------- happy path

class ImportHappyPathTest(ImportBase):
    def test_import_keeps_the_file_the_row_and_the_session(self):
        from ..ml import manifest, recording

        res = self.do_import()
        raw = self.source.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()

        # The raw file, byte for byte, as <YYYYMMDD-HHMMSS>_<wearer>_<sha8>.txt
        stored = self.root / res.stored_path
        self.assertEqual(stored.parent, self.captures)
        self.assertRegex(stored.name, rf"^\d{{8}}-\d{{6}}_Bobby_{sha[:8]}\.txt$")
        self.assertEqual(stored.read_bytes(), raw)
        self.assertEqual(res.sha256, sha)

        # One imports.csv row; the tracked manifest is untouched.
        self.assertEqual(self.tracked.read_bytes(), self.tracked_bytes)
        imports = self.captures / "imports.csv"
        rows = list(csv.DictReader(io.StringIO(imports.read_text())))
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["path"], res.stored_path)
        self.assertEqual((row["label"], row["use"]), ("unlabeled", "exclude"))
        self.assertEqual((row["wearer"], row["wrist"], row["orientation"], row["uploaded_by"]),
                         ("Bobby", "left", "top-of-wrist", "Dylan"))
        self.assertEqual((row["accel_range_g"], row["gyro_range_dps"]), ("2", "250"))
        self.assertEqual((row["sha256"], row["format"]), (sha, "esp-idf-legacy"))
        self.assertEqual(row["notes"], "desk test")
        entries = manifest.load_manifest(imports, self.root, include_unlabeled=True)
        self.assertEqual([e.path for e in entries], [res.stored_path])

        # The session: capture-import, real scales from the ranges, notes.
        (sid, device, label, a_scale, g_scale, started, ended, notes), = self.sql(
            "SELECT id, device_id, label, accel_scale, gyro_scale, started_at, ended_at, notes "
            "FROM sessions")
        self.assertEqual(sid, res.session_id)
        self.assertEqual((device, label), ("capture-import", None))
        self.assertEqual((a_scale, g_scale), (1 / 16384, 1 / 131))
        self.assertEqual(notes, f"capture {res.stored_path} sha256:{sha}")

        rec = recording.from_legacy_capture(stored, None, accel_range_g=2, gyro_range_dps=250)
        t0 = int(rec.ts_ms[0])
        self.assertEqual(ended - started, int(rec.ts_ms[-1]) - t0)
        imu = self.sql("SELECT ts, ax, ay, az, gx, gy, gz FROM imu_samples ORDER BY ts, rowid")
        self.assertEqual(len(imu), len(rec))                       # the EOL row isn't stored
        arr = np.array(imu, dtype=np.int64)
        np.testing.assert_array_equal(arr[:, 0], started + (rec.ts_ms - t0))
        self.assertEqual(arr[0, 1:].tolist(), moving(300)[0])      # raw counts, not x1000
        back = recording.from_db_session(self.db_path, sid)         # round trip, bit for bit
        np.testing.assert_array_equal(back.imu, rec.imu)

        # Predictions: the model's own labels and version, window END times.
        preds = self.sql("SELECT ts, predicted, confidence, model_version FROM predictions "
                         "ORDER BY ts")
        self.assertEqual(len(preds), 8)
        self.assertEqual({p[3] for p in preds}, {"stub-v2"})
        self.assertEqual([p[1] for p in preds], ["Still", "Walking"] * 4)
        self.assertEqual([p[0] for p in preds], [started + end for _, end, _, _ in res.analysis.rows])

        # Heart rate: N > 0 kept with the same time mapping; 0 BPM dropped and
        # counted; at most one sample a second (Phase C: the median of that
        # second's readings), at the start of each second of the log.
        hr = self.sql("SELECT ts, bpm FROM hr_samples ORDER BY ts")
        self.assertEqual(res.hr_zero_dropped, 100 + 1)              # every 3rd row + the EOL line
        self.assertEqual(len(hr), 30 + 30)                          # one per second, both segments
        self.assertEqual([t for t, _ in hr], [started + 1000 * k for k in [*range(30), *range(90, 120)]])
        self.assertLessEqual({b for _, b in hr[:30]}, {72, 73, 74})
        self.assertEqual({b for _, b in hr[30:]}, {80})
        self.assertEqual(res.hr_combined, (600 - 100) - 60)
        self.assertEqual((res.imu_rows, res.hr_rows, res.prediction_rows), (len(rec), len(hr), 8))

    def test_session_start_defaults_to_mtime_minus_duration_and_can_be_set(self):
        res = self.do_import()
        self.assertEqual(res.started_at, self.mtime_s * 1000 - (res.ended_at - res.started_at))

        other = write_log(self.dir / "in" / "b.txt", [(0, moving(300, 5), 60)])
        res2 = self.do_import(source=other, started_at_ms=1_700_000_000_000)
        self.assertEqual(res2.started_at, 1_700_000_000_000)
        self.assertEqual(self.sql("SELECT MIN(ts) FROM imu_samples WHERE session_id = ?",
                                  res2.session_id)[0][0], 1_700_000_000_000)

    def test_a_labeled_import_keeps_its_label_and_is_still_excluded(self):
        res = self.do_import(label="Standing")
        row, = csv.DictReader(io.StringIO((self.captures / "imports.csv").read_text()))
        self.assertEqual((row["label"], row["use"]), ("Standing", "exclude"))
        self.assertEqual(self.sql("SELECT label FROM sessions WHERE id = ?", res.session_id),
                         [("Standing",)])

    def test_still_is_never_remapped(self):
        res = self.do_import(label="Standing", classifier=V2StubClassifier(["Still"]))
        self.assertEqual(dict(res.analysis.counts), {"Still": 8})
        self.assertEqual(self.sql("SELECT DISTINCT predicted FROM predictions"), [("Still",)])
        self.assertEqual([s[2] for s in res.analysis.segments], ["Still", "Still"])

    def test_imported_sessions_are_listed(self):
        from ..data import db

        res = self.do_import()
        listed = db.list_imported_sessions(self.db_path)
        self.assertEqual(len(listed), 1)
        s = listed[0]
        self.assertEqual((s["id"], s["capture_path"], s["sha256"]),
                         (res.session_id, res.stored_path, res.sha256))
        self.assertEqual((s["sample_count"], s["prediction_count"]), (res.imu_rows, 8))


# ------------------------------------------------------------ EOL gaps

class EolGapTest(ImportBase):
    def test_eol_pause_gives_separate_segments_and_no_prediction_spans_it(self):
        res = self.do_import(classifier=V2StubClassifier(["Walking"]))
        segs = res.analysis.segments
        self.assertEqual([(s[2], s[3]) for s in segs], [("Walking", 4), ("Walking", 4)])
        self.assertLess(segs[0][1], segs[1][0])                      # a real gap between them
        ts = [t for t, in self.sql("SELECT ts FROM imu_samples ORDER BY ts")]
        _, gap_start, gap_end = max(zip(np.diff(ts), ts, ts[1:]))
        self.assertGreater(gap_end - gap_start, 50_000)
        for end, in self.sql("SELECT ts FROM predictions"):
            start = end - spec.WINDOW_MS
            self.assertFalse(start < gap_end and end > gap_start,
                             f"window {start}-{end} spans the pause {gap_start}-{gap_end}")


# ------------------------------------------------------------ rollback

class ImportRollbackTest(ImportBase):
    """A failure at each step (iii copy, iv manifest check, v DB write,
    vi manifest replace) leaves nothing behind -- including an earlier,
    successful import, which must stay exactly as it was."""

    def setUp(self):
        super().setUp()
        self.do_import(source=write_log(self.dir / "in" / "first.txt", [(0, moving(300, 9), 65)]))
        self.before = self.snapshot()

    def assert_nothing_left(self, cm):
        from ..ml import capture_import as ci

        self.assertIsInstance(cm.exception, ci.CaptureImportError)
        self.assertNotIn("\n", str(cm.exception))
        self.assertEqual(self.snapshot(), self.before)

    def failing_import(self, target, error):
        from ..ml import capture_import as ci

        with mock.patch.object(ci, target, side_effect=error), self.assertRaises(Exception) as cm:
            self.do_import()
        return cm

    def test_copy_fails(self):
        from ..ml import capture_import as ci

        def half_copy(src, tmp):   # leaves a partial temp file behind, then fails
            Path(tmp).write_bytes(b"partial")
            raise OSError("disk full")

        with mock.patch.object(ci, "_copy_file", side_effect=half_copy), \
                self.assertRaises(Exception) as cm:
            self.do_import()
        self.assertIn("disk full", str(cm.exception))
        self.assert_nothing_left(cm)

    def test_manifest_check_fails(self):
        from ..ml.manifest import ManifestError

        cm = self.failing_import("_check_manifest", ManifestError("row 3: something wrong"))
        self.assertIn("something wrong", str(cm.exception))
        self.assert_nothing_left(cm)

    def test_database_write_fails(self):
        cm = self.failing_import("_write_session", RuntimeError("database is locked"))
        self.assertIn("database is locked", str(cm.exception))
        self.assert_nothing_left(cm)

    def test_database_write_is_one_transaction(self):
        from ..data import db

        # The LAST insert of the job fails: the session, samples and HR rows
        # written before it in the same transaction must vanish too.
        with mock.patch.object(db, "_insert_prediction_rows",
                               side_effect=sqlite3.IntegrityError("NOT NULL constraint failed")), \
                self.assertRaises(Exception) as cm:
            self.do_import()
        self.assertIn("NOT NULL", str(cm.exception))
        self.assert_nothing_left(cm)

    def test_manifest_replace_fails(self):
        cm = self.failing_import("_replace_file", OSError("read-only file system"))
        self.assertIn("read-only", str(cm.exception))
        self.assert_nothing_left(cm)


# ----------------------------------------------- duplicates and bad files

class ImportRefusalTest(ImportBase):
    def assert_refused(self, phrase, source=None, **changes):
        from ..ml import capture_import as ci

        before = self.snapshot()
        with self.assertRaises(ci.CaptureError) as cm:
            self.do_import(source=source, **changes)
        msg = str(cm.exception)
        self.assertNotIn("\n", msg)
        self.assertIn(phrase, msg)
        self.assertEqual(self.snapshot(), before)
        return msg

    def test_importing_the_same_file_twice_is_refused(self):
        res = self.do_import()
        copy = self.dir / "elsewhere" / "renamed.txt"
        copy.parent.mkdir()
        copy.write_bytes(self.source.read_bytes())
        msg = self.assert_refused("already imported", source=copy)
        self.assertIn(res.stored_path, msg)

    def test_a_file_already_in_the_tracked_manifest_is_refused(self):
        msg = self.assert_refused("already imported",
                                  source=self.root / "HeartWatch" / "test" / "Stand.txt")
        self.assertIn("HeartWatch/test/Stand.txt", msg)

    def test_empty_file(self):
        empty = self.dir / "in" / "empty.txt"
        empty.write_text("")
        self.assert_refused("no motion readings", source=empty)

    def test_not_utf8(self):
        binary = self.dir / "in" / "bin.txt"
        binary.write_bytes(b"\xff\xfe\x00garbage")
        self.assert_refused("not a text log", source=binary)

    def test_too_short(self):
        self.assert_refused("too short", source=write_capture(self.dir / "in" / "s.txt", plus(120)))

    def test_missing_file(self):
        self.assert_refused("file not found", source=self.dir / "in" / "nope.txt")

    def test_bad_form_values(self):
        self.assert_refused("wearer", wearer="  ")
        self.assert_refused("wrist", wrist="both")
        self.assert_refused("orientation", orientation="sideways")
        self.assert_refused("accel range", accel_range_g=3)
        self.assert_refused("label", label="Still")      # a model class, not a manifest label

    def test_captures_folder_outside_the_repo_is_refused(self):
        from ..ml import capture_import as ci

        before = self.snapshot()
        outside = self.dir / "not-the-repo" / "captures"
        with self.assertRaises(ci.CaptureImportError) as cm:
            ci.import_capture(self.source, self.request(), classifier=V2StubClassifier(),
                              writer=self.writer, repo_root=self.root, captures_dir=outside,
                              tracked_manifest=self.tracked)
        self.assertIn("outside the repo", str(cm.exception))
        self.assertFalse(outside.exists())
        self.assertEqual(self.snapshot(), before)


class CapturesDirConfigTest(TempDirTest):
    def test_default_override_and_refusal(self):
        from .. import config

        root = self.dir / "repo"
        root.mkdir()
        self.assertEqual(config.captures_dir({}, repo_root=root),
                         (root / "HeartWatch" / "test" / "captures").resolve())
        self.assertEqual(config.captures_dir({"HEARTWATCH_CAPTURES_DIR": "data/caps"}, repo_root=root),
                         (root / "data" / "caps").resolve())
        self.assertEqual(config.captures_dir({"HEARTWATCH_CAPTURES_DIR": str(root / "x")},
                                             repo_root=root), (root / "x").resolve())
        for bad in (str(self.dir / "elsewhere"), "../outside"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "outside the repo"):
                config.captures_dir({"HEARTWATCH_CAPTURES_DIR": bad}, repo_root=root)

    def test_manifest_path(self):
        from .. import config

        self.assertEqual(config.manifest_path({}),
                         REPO_ROOT / "heartwatchapp" / "ml" / "captures.csv")
        self.assertEqual(config.manifest_path({"HEARTWATCH_MANIFEST_PATH": str(self.dir / "m.csv")}),
                         (self.dir / "m.csv").resolve())


# ------------------------------------------------------------ manifest

class ManifestAdditionsTest(TempDirTest):
    def setUp(self):
        super().setUp()
        self.root = self.dir / "repo"
        write_capture(self.root / "t" / "A.txt", plus(300))
        write_capture(self.root / "t" / "B.txt", plus(300), t0=200_000)
        write_capture(self.root / "t" / "C.txt", plus(300), t0=300_000)

    def sha(self, name):
        return hashlib.sha256((self.root / "t" / name).read_bytes()).hexdigest()

    def manifest(self, rows):
        return write_manifest(self.dir / "m.csv", rows, header=list(rows[0].keys()))

    def row(self, name, label="Standing", use="train", **extra):
        return {**manifest_row(f"t/{name}", label, use=use), **extra}

    def test_unlabeled_rows_pass_only_with_exclude_and_are_left_out_by_default(self):
        from ..ml import manifest

        path = self.manifest([self.row("A.txt"), self.row("B.txt", "unlabeled", "exclude")])
        self.assertEqual([e.path for e in manifest.load_manifest(path, self.root)], ["t/A.txt"])
        both = manifest.load_manifest(path, self.root, include_unlabeled=True)
        self.assertEqual([(e.path, e.label) for e in both],
                         [("t/A.txt", "Standing"), ("t/B.txt", "unlabeled")])
        self.assertIsNone(manifest.load_recording(both[1], self.root).label)

        bad = self.manifest([self.row("A.txt", "unlabeled", "train")])
        with self.assertRaisesRegex(manifest.ManifestError, "unlabeled.*exclude"):
            manifest.load_manifest(bad, self.root, include_unlabeled=True)

    def test_unlabeled_rows_never_reach_training(self):
        from ..ml import manifest
        from ..ml.training import folds
        from ..ml.training import train_v2_magnitude as v2

        path = self.manifest([self.row("A.txt"), self.row("B.txt", "Walking"),
                              self.row("C.txt", "unlabeled", "exclude")])
        loaded = folds.load_file_windows(manifest.load_manifest(path, self.root), self.root)
        self.assertEqual([f.path for f in loaded], ["t/A.txt", "t/B.txt"])
        out = v2.run(path, repo_root=self.root, models_dir=self.dir / "models",
                     runs_dir=self.dir / "runs", folds_only=True)
        self.assertEqual({f["path"] for f in out["files"]}, {"t/A.txt", "t/B.txt"})
        self.assertFalse((self.dir / "models").exists())

    def test_sha256_is_verified_and_must_be_unique(self):
        from ..ml import manifest

        ok = self.manifest([self.row("A.txt", sha256=self.sha("A.txt"), format="esp-idf-legacy"),
                            self.row("B.txt", sha256="", format="")])
        a, b = manifest.load_manifest(ok, self.root)
        self.assertEqual((a.sha256, a.format, b.sha256, b.format),
                         (self.sha("A.txt"), "esp-idf-legacy", "", ""))

        wrong = self.manifest([self.row("A.txt", sha256=self.sha("B.txt"))])
        with self.assertRaisesRegex(manifest.ManifestError, "sha256"):
            manifest.load_manifest(wrong, self.root)

        (self.root / "t" / "C.txt").write_bytes((self.root / "t" / "A.txt").read_bytes())
        dup = self.manifest([self.row("A.txt", sha256=self.sha("A.txt")),
                             self.row("C.txt", sha256=self.sha("C.txt"))])
        with self.assertRaisesRegex(manifest.ManifestError, "duplicate sha256"):
            manifest.load_manifest(dup, self.root)

        fmt = self.manifest([self.row("A.txt", format="csv-v9")])
        with self.assertRaisesRegex(manifest.ManifestError, "format"):
            manifest.load_manifest(fmt, self.root)

    def test_predict_capture_runs_an_imports_manifest_with_unlabeled_rows(self):
        path = self.manifest([self.row("A.txt", "unlabeled", "exclude", sha256=self.sha("A.txt"),
                                       format="esp-idf-legacy")])
        code, text = run_cli(["--manifest", str(path), "--repo-root", str(self.root)],
                             V2StubClassifier())
        self.assertEqual(code, 0, text)
        self.assertIn("== t/A.txt  (label: none)", text)
        self.assertIn("? t/A.txt: no label; predicted Still", text)


class RealManifestTest(unittest.TestCase):
    """The tracked ml/captures.csv (read only): sha256 and format filled
    in, and training still loads exactly the same 6 rows."""

    def test_real_manifest_has_sha256_and_format_and_the_same_rows(self):
        from ..ml import manifest

        entries = manifest.load_manifest()
        self.assertEqual([Path(e.path).name for e in entries], REAL_FILES)
        self.assertEqual([(e.label, e.use) for e in entries],
                         [("Standing", "train"), ("Walking", "train"), ("Running", "exclude"),
                          ("Standing", "train"), ("Walking", "train"), ("Sitting", "train")])
        for e in entries:
            with self.subTest(e.path):
                self.assertEqual(e.sha256,
                                 hashlib.sha256((REPO_ROOT / e.path).read_bytes()).hexdigest())
                self.assertEqual(e.format, "esp-idf-legacy")
        self.assertEqual(manifest.load_manifest(include_unlabeled=True), entries)

    def test_only_two_columns_were_added(self):
        from ..ml import manifest

        with (REPO_ROOT / "heartwatchapp" / "ml" / "captures.csv").open(newline="") as f:
            header = next(csv.reader(f))
        self.assertEqual(header, [*manifest.COLUMNS, "sha256", "format"])


if __name__ == "__main__":
    unittest.main()
