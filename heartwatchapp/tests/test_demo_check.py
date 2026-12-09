"""Tests for handoff 21, Phase B: tools/demo_check.py, the pre-flight check.

Plain-language overview: demo_check prints a list of OK / FAIL / INFO
lines in plain words and exits 0 only if every required item is OK:
the watch's port, the model, the demo database and its preloaded
sessions (inside the Dashboard's last 7 days), a writable demo captures
folder, demo settings that point only at the demo folder, the reports
folder, plain summaries and Keep listening. Ollama is
INFO only: never a failure. `--from-run-demo` takes the settings from
run_demo.sh itself.

A temp demo folder built by build_demo_db (test_build_demo_db's layout),
with stand-ins for the port list, the model and Ollama.

    python -m unittest heartwatchapp.tests.test_demo_check
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import io  # noqa: E402
import unittest  # noqa: E402

from .. import config  # noqa: E402
from ..tools import demo_check as dc  # noqa: E402
from .test_build_demo_db import SESSIONS, LayoutCase  # noqa: E402
from .test_demo_launch import print_env  # noqa: E402
from .test_ml_v2 import V2StubClassifier  # noqa: E402

DAY = 86_400_000
PORT = "/dev/cu.usbmodem101"


class CheckCase(LayoutCase):
    def setUp(self):
        super().setUp()
        code, out = self.build()
        self.assertEqual(code, 0, out)
        self.home = self.root.parent / "home"
        (self.home / "Documents" / "HeartWatch reports").mkdir(parents=True)
        self.env = {
            "HEARTWATCH_DB_PATH": str(self.demo / "demo.db"),
            "HEARTWATCH_CAPTURES_DIR": str(self.demo / "captures"),
            "HEARTWATCH_MANIFEST_PATH": str(self.demo / "no_training_manifest.csv"),
            "HEARTWATCH_SUMMARY_MODE": "plain",
            "HEARTWATCH_KEEP_LISTENING": "1",
        }

    def check(self, *argv, env=None, ports=(PORT,), model=None, ollama=(True, "running"),
              now_ms=None):
        out = io.StringIO()

        def model_fn():
            if isinstance(model, Exception):
                raise model
            return model or V2StubClassifier()

        code = dc.main(["--demo-dir", str(self.demo), *argv], environ=self.env if env is None else env,
                       repo_root=self.root, real=self.real, sessions=SESSIONS,
                       ports_fn=lambda: list(ports), model_fn=model_fn,
                       ollama_fn=lambda: ollama, now_ms=self.now if now_ms is None else now_ms,
                       home=self.home, out=out)
        return code, out.getvalue()

    def lines(self, out, status):
        return [line for line in out.splitlines() if line.lstrip().startswith(f"[{status}")]

    def assert_only_failure(self, out, name):
        fails = self.lines(out, "FAIL")
        self.assertEqual(len(fails), 1, out)
        self.assertIn(name, fails[0])


class AllGreenTest(CheckCase):
    def test_everything_ready(self):
        code, out = self.check()
        self.assertEqual(code, 0, out)
        self.assertEqual(self.lines(out, "FAIL"), [], out)
        for name in ("Watch port", "Model", "Demo database", "Captures folder", "Demo settings",
                     "Reports folder", "Summaries", "Keep listening", "Dashboard window"):
            self.assertTrue(any(name in line for line in self.lines(out, " OK ")), (name, out))
        self.assertIn(PORT, out)
        self.assertIn("3 of 3", out)
        self.assertIn("Ready for the demo", out)
        self.assertNotIn("Demo title", out)
        self.assertNotIn("HEARTWATCH_DEMO", out)

    def test_it_writes_nothing_but_its_own_test_file(self):
        before = {k: v for k, v in self.tree_demo().items() if not k.startswith("demo.db-")}
        self.check()
        after = {k: v for k, v in self.tree_demo().items() if not k.startswith("demo.db-")}
        self.assertEqual(after, before)

    def tree_demo(self):
        from .test_build_demo_db import tree
        return tree(self.demo)


class FailureTest(CheckCase):
    def test_watch_unplugged_is_the_only_failure(self):
        code, out = self.check(ports=())
        self.assertNotEqual(code, 0)
        self.assert_only_failure(out, "Watch port")
        self.assertIn("NOT ready", out)

    def test_ollama_stopped_is_info_only(self):
        code, out = self.check(ollama=(False, "Ollama isn't running"))
        self.assertEqual(code, 0, out)
        info = self.lines(out, "INFO")
        self.assertTrue(any("Ollama" in line for line in info), out)

    def test_the_model_doesnt_load(self):
        code, out = self.check(model=OSError("no model file"))
        self.assertNotEqual(code, 0)
        self.assert_only_failure(out, "Model")

    def test_no_demo_database(self):
        (self.demo / "demo.db").unlink()
        code, out = self.check()
        self.assertNotEqual(code, 0)
        self.assertIn("build_demo_db", out)

    def test_a_missing_preloaded_session(self):
        from ..tools.demo_sessions import DemoSession

        out = io.StringIO()
        code = dc.main(["--demo-dir", str(self.demo)], environ=self.env, repo_root=self.root,
                       real=self.real, sessions=[*SESSIONS, DemoSession("x.txt", "Not built", None)],
                       ports_fn=lambda: [PORT], model_fn=V2StubClassifier,
                       ollama_fn=lambda: (True, ""), now_ms=self.now, home=self.home, out=out)
        self.assertNotEqual(code, 0)
        self.assertIn("Not built", out.getvalue())

    def test_settings_pointing_at_the_real_database(self):
        code, out = self.check(env={**self.env, "HEARTWATCH_DB_PATH": str(self.real.db)})
        self.assertNotEqual(code, 0)
        self.assertTrue(any("Demo settings" in line for line in self.lines(out, "FAIL")), out)

    def test_the_real_captures_folder_is_never_written_to(self):
        from unittest import mock

        with mock.patch.object(dc.tempfile, "NamedTemporaryFile") as probe:
            code, out = self.check(env={**self.env, "HEARTWATCH_CAPTURES_DIR": str(self.real.captures)})
        self.assertNotEqual(code, 0)
        probe.assert_not_called()
        self.assertIn("not tested: fix the demo settings first", out)

    def test_the_training_manifest(self):
        code, out = self.check(env={**self.env, "HEARTWATCH_MANIFEST_PATH": str(self.real.manifest)})
        self.assertNotEqual(code, 0)
        self.assertIn("ml/captures.csv", out)

    def test_settings_not_set(self):
        for name in ("HEARTWATCH_DB_PATH", "HEARTWATCH_KEEP_LISTENING",
                     "HEARTWATCH_CAPTURES_DIR", "HEARTWATCH_MANIFEST_PATH"):
            with self.subTest(name=name):
                env = dict(self.env)
                del env[name]
                code, out = self.check(env=env)
                self.assertNotEqual(code, 0, out)
                self.assertIn(name, out)

    def test_summaries_not_plain(self):
        code, out = self.check(env={**self.env, "HEARTWATCH_SUMMARY_MODE": "llm"})
        self.assertNotEqual(code, 0)
        self.assert_only_failure(out, "Summaries")

    def test_sessions_outside_the_7_day_window(self):
        code, out = self.check(now_ms=self.now + 8 * DAY)
        self.assertNotEqual(code, 0)
        self.assert_only_failure(out, "Dashboard window")
        self.assertIn("rebuild with --reset", out)

    def test_the_window_line_says_how_long_they_stay(self):
        _, out = self.check()
        self.assertIn("until the end of", out)

    def test_a_missing_reports_folder_is_created(self):
        (self.home / "Documents" / "HeartWatch reports").rmdir()
        code, out = self.check()
        self.assertEqual(code, 0, out)
        self.assertTrue((self.home / "Documents" / "HeartWatch reports").is_dir())
        self.assertIn("created", out)


class FromRunDemoTest(unittest.TestCase):
    def test_it_reads_the_scripts_own_settings(self):
        self.assertEqual(dc.run_demo_env(), print_env())

    def test_the_reports_folder_is_the_apps(self):
        from pathlib import Path

        from ..ui.log_report_view import default_reports_dir

        self.assertEqual(dc.reports_dir(Path.home()), default_reports_dir())

    def test_the_default_demo_folder(self):
        self.assertEqual(dc.DEFAULT_DEMO_DIR, config.REPO_ROOT / "HeartWatch" / "demo")


if __name__ == "__main__":
    unittest.main()
