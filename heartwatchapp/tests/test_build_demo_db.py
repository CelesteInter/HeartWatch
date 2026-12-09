"""Tests for handoff 21, Phase A: tools/build_demo_db.py and its reset.

Plain-language overview: the demo has its own folder, HeartWatch/demo/,
with its own database (demo.db), captures folder (captures/, with its
imports.csv) and a marker file (.heartwatch-demo). build_demo_db imports
the preloaded recordings (tools/demo_sessions.py, one line each) through
the app's own import code, named by their import Notes, at times just
before the build. --reset wipes the demo folder (only one with the
marker) and builds again. It refuses anything that points at the real
data: the real database, ml/captures.csv, the real captures folder.

Every test runs on a temp copy of the repo's layout: a fake "real"
database, manifest and captures folder that must come out unchanged. One
test copies the three real recordings into such a layout and runs the
real model on them; the real files are only read.

    python -m unittest heartwatchapp.tests.test_build_demo_db
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import contextlib  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import shutil  # noqa: E402
import sqlite3  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402
from pathlib import Path  # noqa: E402
from unittest import mock  # noqa: E402

from .. import config  # noqa: E402
from ..data import db, dump_sessions, queries  # noqa: E402
from ..tools import build_demo_db as bd  # noqa: E402
from ..tools.demo_sessions import PRELOADED, DemoSession  # noqa: E402
from ..tools.demo_sessions import __file__ as PRELOADED_FILE  # noqa: E402
from ..ui.widgets import session_title  # noqa: E402
from .test_capture_import import EOL, moving, write_log  # noqa: E402
from .test_log_dump import BOOT, dump_lines  # noqa: E402
from .test_log_report import still_log, walking_log  # noqa: E402
from .test_ml_v1 import manifest_row, write_manifest  # noqa: E402
from .test_ml_v2 import V2StubClassifier  # noqa: E402

MIN = 60_000
DUMP = "HeartWatch/test/captures/dumps/20261201-000000_dump_test.txt"
SIT = "HeartWatch/test/Sit.txt"
WALK = "HeartWatch/test/Walk.txt"
SESSIONS = [DemoSession(DUMP, "Dump: sitting (real watch)", "Sitting", "Dylan"),
            DemoSession(SIT, "Sit (training recording)", "Sitting", "Bobby"),
            DemoSession(WALK, "Walk (training recording)", "Walking", "Bobby")]
TITLES = ["Dump: sitting (real watch) · mostly Still", "Sit (training recording) · mostly Still",
          "Walk (training recording) · mostly Walking"]


class MotionStub(V2StubClassifier):
    """Walking where a window's signal changes, Still where it's flat."""

    def predict(self, X):
        import numpy as np

        return [("Walking" if float(np.std(np.asarray(x), axis=0).max()) > 1e-3 else "Still", 0.875)
                for x in X]


FLAT = [[0, 0, 16384, 0, 0, 0]] * 300            # a still wrist, for the "Sit" recording


def tree(folder: Path) -> dict[str, tuple]:
    """Every file under `folder`: relative path -> (size, mtime, sha256)."""
    out = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            st = p.stat()
            out[p.relative_to(folder).as_posix()] = (st.st_size, st.st_mtime_ns,
                                                     hashlib.sha256(p.read_bytes()).hexdigest())
    return out


class LayoutCase(unittest.TestCase):
    """A temp repo laid out like the real one, with a fake real database,
    tracked manifest (listing the two legacy files, as the real one lists
    the Bobby files) and captures folder (holding the dump)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "repo"
        (self.root / "heartwatchapp" / "data").mkdir(parents=True)
        (self.root / "heartwatchapp" / "ml").mkdir(parents=True)
        dump = self.root / DUMP
        dump.parent.mkdir(parents=True)
        dump.write_text("\n".join(BOOT + dump_lines([still_log()])) + "\n")
        write_log(self.root / SIT, [(500_000, FLAT, 70), (530_000, [EOL], 0)])
        write_log(self.root / WALK, [(700_000, moving(400, 2), 90)])
        self.real = bd.RealPaths(db=self.root / "heartwatchapp" / "data" / "heartwatch.db",
                                 manifest=self.root / "heartwatchapp" / "ml" / "captures.csv",
                                 captures=self.root / "HeartWatch" / "test" / "captures")
        db.init_db(self.real.db)
        write_manifest(self.real.manifest, [manifest_row(SIT, "Sitting"), manifest_row(WALK, "Walking")])
        self.demo = self.root / "HeartWatch" / "demo"
        self.now = int(time.time() * 1000)
        self.real_before = self.real_state()

    def tearDown(self):
        self.assertEqual(self.real_state(), self.real_before, "the real data changed")

    def real_state(self):
        files = [self.real.db, self.real.manifest] + [self.root / s.source for s in SESSIONS]
        return ({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.exists()},
                tree(self.real.captures))

    def run_tool(self, *argv, environ=None, sessions=SESSIONS, classifier=None):
        out = io.StringIO()
        code = bd.main(list(argv) or ["--demo-dir", str(self.demo)], environ=environ or {},
                       repo_root=self.root, real=self.real, sessions=sessions,
                       classifier=classifier or MotionStub(), now_ms=self.now,
                       out=out)
        return code, out.getvalue()

    def build(self, *extra, **kw):
        return self.run_tool("--demo-dir", str(self.demo), *extra, **kw)

    def sessions(self):
        with contextlib.closing(sqlite3.connect(self.demo / "demo.db")) as conn:
            return conn.execute("SELECT id, started_at, ended_at, label, device_id, notes "
                                "FROM sessions ORDER BY started_at").fetchall()

    def titles(self):
        with mock.patch.object(dump_sessions, "_captures_dir", return_value=self.demo / "captures"):
            rows = queries.list_sessions(path=self.demo / "demo.db", now_ms=self.now)
        return sorted(session_title(s["label"], s["device_id"], s["mostly"], s["name"])[0] for s in rows)


# ----------------------------------------------------------- building

class BuildTest(LayoutCase):
    def test_a_fresh_build(self):
        code, out = self.build()
        self.assertEqual(code, 0, out)
        self.assertEqual(len(self.sessions()), 3)
        self.assertEqual(self.titles(), TITLES)
        self.assertEqual([r[3] for r in self.sessions()], ["Sitting", "Sitting", "Walking"])
        for s in SESSIONS:
            self.assertIn(s.name, out)

    def test_the_layout(self):
        self.build()
        self.assertTrue((self.demo / ".heartwatch-demo").is_file())
        self.assertTrue((self.demo / "demo.db").is_file())
        with (self.demo / "captures" / "imports.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["notes"] for r in rows], [s.name for s in SESSIONS])
        self.assertEqual({r["use"] for r in rows}, {"exclude"})
        self.assertTrue(all(r["path"].startswith("HeartWatch/demo/captures/") for r in rows))
        self.assertFalse((self.demo / "no_training_manifest.csv").exists())   # never created

    def test_session_times(self):
        self.build()
        rows = self.sessions()
        week_start, _ = queries.resolve_range("last_7_days", self.now)
        for _, start, end, *_ in rows:
            self.assertLess(end, self.now)
            self.assertGreaterEqual(start, week_start)
        self.assertAlmostEqual(rows[-1][2], self.now - 10 * MIN, delta=1000)
        for (_, _, end, *_), (_, start, *_) in zip(rows, rows[1:]):
            self.assertAlmostEqual(start - end, 30 * MIN, delta=1000)   # no overlaps
        # In list order: the last line is the newest session.
        self.assertEqual([r[5].split(" ")[1].split("_")[1] for r in rows],
                         ["Dylan", "Bobby", "Bobby"])

    def test_on_the_dashboard(self):
        self.build()
        with mock.patch.object(dump_sessions, "_captures_dir", return_value=self.demo / "captures"):
            recent = queries.list_recent_sessions(10, path=self.demo / "demo.db")
        self.assertEqual(sorted(session_title(s["label"], s["device_id"], s["mostly"], s["name"])[0]
                                for s in recent), TITLES)

    def test_rerun_adds_nothing(self):
        self.build()
        before = tree(self.demo)
        code, out = self.build()
        self.assertEqual(code, 0, out)
        self.assertEqual(len(self.sessions()), 3)
        self.assertEqual(sorted(tree(self.demo)), sorted(before))
        self.assertEqual(out.count("already there:"), 3, out)

    def test_a_missing_source(self):
        gone = "HeartWatch/test/Gone.txt"
        code, out = self.build(sessions=[SESSIONS[0], DemoSession(gone, "Gone", None), SESSIONS[2]])
        self.assertEqual(code, 1)
        self.assertIn(gone, out)
        self.assertIn("missing", out)
        self.assertEqual(len(self.sessions()), 2)

    def test_a_dump_must_hold_exactly_one_log(self):
        two = self.root / "HeartWatch" / "test" / "two.txt"
        two.write_text("\n".join(BOOT + dump_lines([still_log(), walking_log()])) + "\n")
        self.addCleanup(two.unlink)
        code, out = self.build(sessions=[DemoSession("HeartWatch/test/two.txt", "Two", None)])
        self.assertEqual(code, 1)
        self.assertIn("2 logs", out)

    def test_the_real_list(self):
        # Training recordings first; real-watch recordings last, so they're the
        # newest sessions (the top of the Sessions list).
        self.assertEqual([(s.source, s.name) for s in PRELOADED], [
            ("HeartWatch/test/BobbySitting.txt", "BobbySitting (training recording)"),
            ("HeartWatch/test/BobbyWalking.txt", "BobbyWalking (training recording)"),
            ("HeartWatch/test/captures/dumps/20261201-172409_dump_b192d21f.txt",
             "Test B: sitting (real watch)")])
        self.assertEqual([s.activity for s in PRELOADED], ["Sitting", "Walking", "Sitting"])
        text = Path(PRELOADED_FILE).read_text()
        self.assertIn("real-watch", text.lower())
        for s in PRELOADED:                          # one line per session
            self.assertEqual(sum(s.source in line and s.name in line for line in text.splitlines()), 1)

    def test_default_paths(self):
        layout = bd.DemoLayout.at(config.REPO_ROOT / "HeartWatch" / "demo")
        self.assertEqual(bd.DEFAULT_DEMO_DIR, config.REPO_ROOT / "HeartWatch" / "demo")
        self.assertEqual(layout.db, bd.DEFAULT_DEMO_DIR / "demo.db")
        self.assertEqual(layout.captures, bd.DEFAULT_DEMO_DIR / "captures")
        self.assertEqual(layout.manifest, bd.DEFAULT_DEMO_DIR / "no_training_manifest.csv")
        self.assertEqual(layout.marker, bd.DEFAULT_DEMO_DIR / ".heartwatch-demo")
        real = bd.RealPaths.default()
        self.assertEqual(real.db, db.DEFAULT_DB_PATH)
        self.assertEqual(real.manifest, config.DEFAULT_MANIFEST_PATH)
        self.assertEqual(real.captures, config.REPO_ROOT / config.DEFAULT_CAPTURES_DIR)

    def test_gitignore_and_docs(self):
        ignored = (config.REPO_ROOT / ".gitignore").read_text().splitlines()
        self.assertIn("HeartWatch/demo/", ignored)
        notes = (config.REPO_ROOT / "heartwatchapp" / "docs" / "demo_notes.md").read_text()
        self.assertIn("build_demo_db", notes)
        self.assertIn("scripts/demo_db.py", notes)


# ------------------------------------------------------------- reset

class ResetTest(LayoutCase):
    def add_visitor(self):
        """What the app does for a visitor: an import with Notes "Visitor 1"."""
        from ..data.writer import DatabaseWriter
        from ..ml.capture_import import ImportRequest, import_capture

        src = write_log(self.root.parent / "visitor.txt", [(100_000, moving(300, 5), 75)])
        writer = DatabaseWriter(self.demo / "demo.db")
        writer.start()
        try:
            import_capture(src, ImportRequest(2, 250, "Visitor", "unknown", "unknown",
                                              notes="Visitor 1", started_at_ms=self.now - 5 * MIN),
                           classifier=V2StubClassifier(["Walking"]), writer=writer,
                           repo_root=self.root, captures_dir=self.demo / "captures",
                           tracked_manifest=self.demo / "no_training_manifest.csv")
        finally:
            writer.stop()

    def test_reset_removes_a_visitor(self):
        self.build()
        self.add_visitor()
        self.assertEqual(len(self.sessions()), 4)
        code, out = self.build("--reset")
        self.assertEqual(code, 0, out)
        self.assertEqual(len(self.sessions()), 3)
        self.assertEqual(self.titles(), TITLES)
        self.assertNotIn("Visitor", (self.demo / "captures" / "imports.csv").read_text())
        self.assertEqual(len(list((self.demo / "captures").glob("*Visitor*"))), 0)
        self.assertTrue((self.demo / ".heartwatch-demo").is_file())

    def test_reset_wipes_everything_else_in_the_folder(self):
        self.build()
        (self.demo / "stray.txt").write_text("x")
        (self.demo / "captures" / "dumps").mkdir()
        (self.demo / "captures" / "dumps" / "visitor_dump.txt").write_text("x")
        self.build("--reset")
        self.assertFalse((self.demo / "stray.txt").exists())
        self.assertFalse((self.demo / "captures" / "dumps").exists())

    def test_reset_without_the_marker_is_refused(self):
        self.demo.mkdir(parents=True)
        (self.demo / "keep.txt").write_text("someone's file")
        before = tree(self.root)
        code, out = self.build("--reset")
        self.assertEqual(code, 2)
        self.assertIn(".heartwatch-demo", out)
        self.assertEqual(tree(self.root), before)

    def test_build_in_a_folder_that_isnt_a_demo_folder_is_refused(self):
        self.demo.mkdir(parents=True)
        (self.demo / "keep.txt").write_text("someone's file")
        before = tree(self.root)
        code, out = self.build()
        self.assertEqual(code, 2)
        self.assertEqual(tree(self.root), before)


# ----------------------------------------------------- refusing real data

class RefusalTest(LayoutCase):
    def assert_refused(self, *argv, environ=None, want=""):
        before = tree(self.root)
        code, out = self.run_tool(*argv, environ=environ)
        self.assertEqual(code, 2, out)
        self.assertIn("refus", out.lower())
        self.assertIn(want, out)
        self.assertEqual(tree(self.root), before, "something was written")
        self.assertFalse(self.demo.exists())

    def demo_args(self, *extra):
        return ("--demo-dir", str(self.demo), *extra)

    def test_the_real_database_by_flag(self):
        self.assert_refused(*self.demo_args("--db", str(self.real.db)), want="real database")

    def test_the_real_database_by_environment(self):
        self.assert_refused(*self.demo_args(), environ={config.DB_PATH_ENV_VAR: str(self.real.db)},
                            want="real database")

    def test_the_real_database_by_another_spelling(self):
        roundabout = self.real.db.parent / ".." / "data" / self.real.db.name
        self.assert_refused(*self.demo_args("--db", str(roundabout)), want="real database")

    def test_the_real_captures_folder(self):
        self.assert_refused(*self.demo_args("--captures-dir", str(self.real.captures)),
                            want="real captures folder")

    def test_a_folder_inside_the_real_captures_folder(self):
        self.assert_refused(*self.demo_args(),
                            environ={config.CAPTURES_DIR_ENV_VAR: "HeartWatch/test/captures/demo"},
                            want="real captures folder")

    def test_the_training_manifest(self):
        self.assert_refused(*self.demo_args("--manifest", str(self.real.manifest)),
                            want="ml/captures.csv")
        self.assert_refused(*self.demo_args(),
                            environ={config.MANIFEST_PATH_ENV_VAR: str(self.real.manifest)},
                            want="ml/captures.csv")

    def test_a_demo_folder_holding_real_data(self):
        for folder in (self.real.captures, self.root / "HeartWatch", self.root):
            with self.subTest(folder=folder):
                before = tree(self.root)
                code, out = self.run_tool("--demo-dir", str(folder), "--reset")
                self.assertEqual(code, 2, out)
                self.assertEqual(tree(self.root), before)

    def test_paths_outside_the_demo_folder(self):
        self.assert_refused(*self.demo_args("--db", str(self.root / "elsewhere.db")),
                            want="inside the demo folder")


# ---------------------------------------- the real recordings, real model

SOURCES_PRESENT = all((config.REPO_ROOT / s.source).is_file() for s in PRELOADED)


@unittest.skipUnless(SOURCES_PRESENT, "the real recordings aren't in this checkout")
class RealRecordingsTest(LayoutCase):
    """The three real recordings, copied into the temp layout (the real
    files are only read), through the real v2 model."""

    def test_the_preloaded_sessions(self):
        from ..ml.inference import ActivityClassifier

        for s in PRELOADED:
            dest = self.root / s.source
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(config.REPO_ROOT / s.source, dest)
        self.real_before = self.real_state()
        code, out = self.build(sessions=PRELOADED, classifier=ActivityClassifier.load())
        self.assertEqual(code, 0, out)
        self.assertEqual(self.titles(), sorted([
            "Test B: sitting (real watch) · mostly Still",
            "BobbySitting (training recording) · mostly Still",
            "BobbyWalking (training recording) · mostly Walking"]))
        with contextlib.closing(sqlite3.connect(self.demo / "demo.db")) as conn:
            rows = conn.execute("SELECT s.started_at, p.predicted, p.confidence FROM sessions s "
                                "JOIN predictions p ON p.session_id = s.id "
                                "ORDER BY s.started_at").fetchall()
        per = {}
        for start, label, conf in rows:
            per.setdefault(start, []).append((label, conf))
        sitting, walking, test_b = per.values()
        self.assertEqual([lab for lab, _ in test_b], ["Still"] * 10)
        self.assertGreaterEqual(min(c for _, c in test_b), 0.999)
        self.assertEqual([lab for lab, _ in sitting], ["Still"] * 24)
        self.assertEqual([lab for lab, _ in walking], ["Walking"] * 65)


if __name__ == "__main__":
    unittest.main()
