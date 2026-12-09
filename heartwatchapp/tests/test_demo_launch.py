"""Tests for handoff 21, Phase B: run_demo.sh and the demo settings.

Plain-language overview: heartwatchapp/run_demo.sh starts the app on the
demo's own data (HeartWatch/demo/), with plain summaries, "Keep listening"
ticked (HEARTWATCH_KEEP_LISTENING=1). The window title stays "HeartWatch"
in every mode. `run_demo.sh --print-env` prints exactly what it sets,
so these tests (and tools/demo_check.py) read the script's own values.
Without those variables the app is exactly as before.

The launch itself is tested on a copy of the script in a temp folder with
a stand-in for Python, so no app starts and nothing real is touched.

    python -m unittest heartwatchapp.tests.test_demo_launch
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import shutil  # noqa: E402
import stat  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from pathlib import Path  # noqa: E402
from unittest import mock  # noqa: E402

from .. import config  # noqa: E402
from ..data import db  # noqa: E402
from ..ml import capture_import, dump_import  # noqa: E402
from . import test_serial_capture as sc  # noqa: E402

SCRIPT = config.REPO_ROOT / "heartwatchapp" / "run_demo.sh"
DEMO = config.REPO_ROOT / "HeartWatch" / "demo"
DEMO_VARS = ("HEARTWATCH_DB_PATH", "HEARTWATCH_CAPTURES_DIR", "HEARTWATCH_MANIFEST_PATH",
             "HEARTWATCH_SUMMARY_MODE", "HEARTWATCH_KEEP_LISTENING")


def clean_env() -> dict[str, str]:
    """The current environment without any HEARTWATCH_ variable."""
    return {k: v for k, v in os.environ.items() if not k.startswith("HEARTWATCH_")}


def print_env(script: Path = SCRIPT, cwd: str | Path | None = None) -> dict[str, str]:
    out = subprocess.run(["bash", str(script), "--print-env"], cwd=cwd, env=clean_env(),
                         capture_output=True, text=True, check=True).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


# ------------------------------------------------------------ settings

class FlagsTest(unittest.TestCase):
    def test_keep_listening(self):
        for value in ("1", "true", "YES", " on "):
            self.assertTrue(config.keep_listening({"HEARTWATCH_KEEP_LISTENING": value}), value)
        for value in (None, "", "0", "false", "no", "off"):
            env = {} if value is None else {"HEARTWATCH_KEEP_LISTENING": value}
            self.assertFalse(config.keep_listening(env), value)
        with self.assertLogs("heartwatch.llm", "WARNING"):
            self.assertFalse(config.keep_listening({"HEARTWATCH_KEEP_LISTENING": "maybe"}))

    def test_there_is_no_demo_title_setting(self):
        self.assertFalse(hasattr(config, "demo_mode"))
        self.assertFalse(hasattr(config, "DEMO_ENV_VAR"))
        self.assertNotIn("HEARTWATCH_DEMO=", SCRIPT.read_text())


# --------------------------------------------------------- the script

class RunDemoEnvTest(unittest.TestCase):
    def test_what_it_sets(self):
        env = print_env()
        self.assertEqual(set(env), set(DEMO_VARS))
        self.assertEqual(env["HEARTWATCH_DB_PATH"], str(DEMO / "demo.db"))
        self.assertEqual(env["HEARTWATCH_CAPTURES_DIR"], str(DEMO / "captures"))
        self.assertEqual(env["HEARTWATCH_MANIFEST_PATH"], str(DEMO / "no_training_manifest.csv"))
        self.assertEqual(env["HEARTWATCH_SUMMARY_MODE"], "plain")
        self.assertEqual(env["HEARTWATCH_KEEP_LISTENING"], "1")

    def test_the_same_from_any_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(print_env(cwd=tmp), print_env())

    def test_every_write_target_is_inside_the_demo_folder(self):
        env = print_env()
        targets = {
            "database": db.resolve_db_path(env),
            "captures folder": config.captures_dir(env),
            "training manifest (only read)": config.manifest_path(env),
        }
        with mock.patch.dict(os.environ, env):
            folder = config.captures_dir()
            targets["imports.csv"] = folder / capture_import.IMPORTS_MANIFEST
            targets["raw dumps"] = dump_import.dumps_dir()
        for what, path in targets.items():
            with self.subTest(what=what):
                path = Path(path).resolve()
                self.assertTrue(DEMO.resolve() in path.parents, f"{what}: {path}")
        self.assertNotEqual(config.manifest_path(env), config.DEFAULT_MANIFEST_PATH)
        self.assertNotEqual(db.resolve_db_path(env), db.DEFAULT_DB_PATH)


class LaunchCase(unittest.TestCase):
    """A copy of run_demo.sh in a temp repo, with a fake Python that writes
    down how it was started instead of starting the app."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        app = self.root / "heartwatchapp"
        (app / ".venv" / "bin").mkdir(parents=True)
        self.script = app / "run_demo.sh"
        shutil.copyfile(SCRIPT, self.script)
        self.record = self.root / "launched.txt"
        python = app / ".venv" / "bin" / "python"
        python.write_text("#!/bin/bash\n"
                          f'{{ echo "args: $*"; echo "cwd: $PWD"; env | grep ^HEARTWATCH_ | sort; }}'
                          f' >> "{self.record}"\n')
        python.chmod(python.stat().st_mode | stat.S_IXUSR)
        # A stand-in caffeinate, first on PATH: notes how it was called, then
        # runs the command it was given (as the real one does).
        self.bin = self.root / "bin"
        self.bin.mkdir()
        caffeinate = self.bin / "caffeinate"
        caffeinate.write_text("#!/bin/bash\n"
                              f'echo "caffeinate: $1" >> "{self.record}"\nshift\nexec "$@"\n')
        caffeinate.chmod(caffeinate.stat().st_mode | stat.S_IXUSR)
        self.demo = self.root / "HeartWatch" / "demo"
        self.elsewhere = self.root / "elsewhere"
        self.elsewhere.mkdir()

    def run_script(self, *args, env=None):
        env = {**clean_env(), **(env or {})}
        env["PATH"] = f"{self.bin}:{env.get('PATH', '')}"
        return subprocess.run(["bash", str(self.script), *args], cwd=self.elsewhere, env=env,
                              capture_output=True, text=True, timeout=30)

    def print_env_with(self, extra):
        res = self.run_script("--print-env", env=extra)
        self.assertEqual(res.returncode, 0, res.stderr)
        return dict(line.split("=", 1) for line in res.stdout.splitlines() if "=" in line)


class RunDemoLaunchTest(LaunchCase):

    def test_no_demo_database_says_how_to_build_it(self):
        res = self.run_script()
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Run: python -m heartwatchapp.tools.build_demo_db", res.stdout + res.stderr)
        self.assertFalse(self.record.exists(), "the app must not start")

    def test_it_starts_the_app_with_the_demo_settings(self):
        self.demo.mkdir(parents=True)
        (self.demo / "demo.db").write_bytes(b"")
        res = self.run_script()
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn(f"DEMO MODE: data goes to {self.demo}", res.stdout)
        launched = self.record.read_text()
        self.assertIn("args: -m heartwatchapp.main", launched)
        self.assertIn(f"cwd: {self.root}", launched)
        self.assertIn(f"HEARTWATCH_DB_PATH={self.demo / 'demo.db'}", launched)
        self.assertIn("HEARTWATCH_KEEP_LISTENING=1", launched)
        self.assertNotIn("HEARTWATCH_DEMO=", launched)
        self.assertTrue(launched.startswith("caffeinate: -di\n"), launched)   # kept awake

    def test_print_env_starts_nothing(self):
        res = self.run_script("--print-env")
        self.assertEqual(res.returncode, 0)
        self.assertFalse(self.record.exists())

    def test_check_runs_on_the_demo_folder(self):
        res = self.run_script("--check")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn(f"args: -m heartwatchapp.tools.demo_check --demo-dir {self.demo}",
                      self.record.read_text())

    def test_an_unknown_option_is_refused(self):
        res = self.run_script("--trail")
        self.assertEqual(res.returncode, 2)
        self.assertIn("Unknown option: --trail", res.stderr)
        self.assertFalse(self.record.exists())

    def test_the_demo_folder_can_be_set(self):
        other = self.root / "HeartWatch" / "demo_other"
        env = self.print_env_with({"HEARTWATCH_DEMO_DIR": "HeartWatch/demo_other"})
        self.assertEqual(env["HEARTWATCH_DB_PATH"], str(other / "demo.db"))
        self.assertEqual(env["HEARTWATCH_CAPTURES_DIR"], str(other / "captures"))
        self.assertNotIn("HEARTWATCH_DEMO_DIR", env)          # only the five demo settings
        with tempfile.TemporaryDirectory() as outside:          # not under the temp repo
            res = self.run_script("--print-env", env={"HEARTWATCH_DEMO_DIR": outside})
        self.assertEqual(res.returncode, 2)
        self.assertIn("outside the repo", res.stderr)
        res = self.run_script("--print-env", env={"HEARTWATCH_DEMO_DIR": "HeartWatch/../../x"})
        self.assertEqual(res.returncode, 2)
        self.assertIn("can't contain . or .. parts", res.stderr)


class RunDemoTrialTest(LaunchCase):
    """run_demo.sh --trial (import follow-ups B4): a throwaway copy of the
    demo folder in HeartWatch/demo_trial/, made afresh every time; the app
    runs on the copy and the demo folder itself is never written."""

    def setUp(self):
        super().setUp()
        self.trial = self.root / "HeartWatch" / "demo_trial"

    def build_demo(self):
        (self.demo / "captures").mkdir(parents=True)
        (self.demo / ".heartwatch-demo").write_text("marker\n")
        (self.demo / "demo.db").write_bytes(b"demo database")
        (self.demo / "captures" / "imports.csv").write_text("path,sha256\n")
        (self.demo / "captures" / "20261208-010138_unknown_0563d699.txt").write_text("rows\n")

    def snapshot(self, folder):
        return {str(p.relative_to(folder)): (p.read_bytes() if p.is_file() else None,
                                             p.stat().st_mtime_ns)
                for p in sorted(folder.rglob("*"))}

    def test_without_a_built_demo_it_refuses_and_copies_nothing(self):
        self.demo.mkdir(parents=True)
        (self.demo / "demo.db").write_bytes(b"no marker")
        res = self.run_script("--trial")
        self.assertEqual(res.returncode, 1)
        self.assertIn(".heartwatch-demo is missing", res.stdout)
        self.assertIn("build_demo_db --reset", res.stdout)
        self.assertFalse(self.trial.exists())
        self.assertFalse(self.record.exists(), "the app must not start")

    def test_it_runs_the_app_on_a_fresh_copy(self):
        self.build_demo()
        before = self.snapshot(self.demo)
        res = self.run_script("--trial")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("TRIAL MODE: a throwaway copy", res.stdout)
        self.assertIn("the real demo isn't touched", res.stdout)
        self.assertIn("Log report still reads", res.stdout)
        self.assertNotIn("DEMO MODE", res.stdout)
        self.assertEqual({k: v[0] for k, v in self.snapshot(self.trial).items()},
                         {k: v[0] for k, v in before.items()})
        launched = self.record.read_text()
        self.assertIn("args: -m heartwatchapp.main", launched)
        for name, path in (("DB_PATH", "demo.db"), ("CAPTURES_DIR", "captures"),
                           ("MANIFEST_PATH", "no_training_manifest.csv")):
            self.assertIn(f"HEARTWATCH_{name}={self.trial / path}\n", launched)
        self.assertIn("HEARTWATCH_SUMMARY_MODE=plain", launched)
        self.assertIn("HEARTWATCH_KEEP_LISTENING=1", launched)
        self.assertNotIn(str(self.demo) + "/", launched)

        # What a test run leaves in the copy is gone the next time.
        (self.trial / "demo.db").write_bytes(b"a visitor's import")
        (self.trial / "captures" / "20261208-131336_Test_5f0b20a5.txt").write_text("test\n")
        res = self.run_script("--trial")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual((self.trial / "demo.db").read_bytes(), b"demo database")
        self.assertFalse((self.trial / "captures" / "20261208-131336_Test_5f0b20a5.txt").exists())
        self.assertEqual(self.snapshot(self.demo), before)            # the demo itself: untouched

    def test_print_env_points_at_the_copy_and_copies_nothing(self):
        self.build_demo()
        self.assertEqual(self.print_env_with({})["HEARTWATCH_DB_PATH"], str(self.demo / "demo.db"))
        res = self.run_script("--trial", "--print-env")
        self.assertEqual(res.returncode, 0, res.stderr)
        env = dict(line.split("=", 1) for line in res.stdout.splitlines() if "=" in line)
        self.assertEqual(set(env), set(DEMO_VARS))
        self.assertEqual(env["HEARTWATCH_DB_PATH"], str(self.trial / "demo.db"))
        self.assertEqual(env["HEARTWATCH_CAPTURES_DIR"], str(self.trial / "captures"))
        self.assertFalse(self.trial.exists())
        self.assertFalse(self.record.exists())

    def test_check_runs_on_a_fresh_copy(self):
        self.build_demo()
        res = self.run_script("--trial", "--check")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertTrue((self.trial / "demo.db").is_file())
        launched = self.record.read_text()
        self.assertIn(f"args: -m heartwatchapp.tools.demo_check --demo-dir {self.trial}", launched)
        self.assertIn(f"HEARTWATCH_DB_PATH={self.trial / 'demo.db'}", launched)

    def test_a_trial_folder_that_is_a_link_is_never_deleted_through(self):
        self.build_demo()
        target = self.elsewhere / "keep"
        target.mkdir()
        (target / "file.txt").write_text("keep me")
        self.trial.symlink_to(target)
        res = self.run_script("--trial")
        self.assertEqual(res.returncode, 2)
        self.assertIn("is a link", res.stderr)
        self.assertEqual((target / "file.txt").read_text(), "keep me")
        self.assertFalse(self.record.exists())

    def test_the_trial_folder_cant_be_the_demo_folder(self):
        self.build_demo()
        res = self.run_script("--trial", env={"HEARTWATCH_DEMO_DIR": "HeartWatch/demo_trial"})
        self.assertEqual(res.returncode, 2)
        self.assertIn("trial folder itself", res.stderr)
        self.assertFalse(self.record.exists())

    def test_the_trial_folder_is_ignored_by_git(self):
        ignored = (config.REPO_ROOT / ".gitignore").read_text().splitlines()
        self.assertIn("HeartWatch/demo/", ignored)
        self.assertIn("HeartWatch/demo_trial/", ignored)


# --------------------------------------------------------- the window

class WindowCase(unittest.TestCase):
    """The main window (test_serial_capture's scratch setup) built with
    `env` in place of the HEARTWATCH_ variables."""

    env: dict[str, str] = {}
    setUpClass = sc.MainWindowSerialPanelTests.__dict__["setUpClass"]

    def setUp(self):
        patcher = mock.patch.dict(os.environ, self.env)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in DEMO_VARS[3:]:
            if name not in self.env:
                os.environ.pop(name, None)
        sc.MainWindowSerialPanelTests.setUp(self)


class DemoWindowTest(WindowCase):
    # HEARTWATCH_DEMO=1 as an old shell might still export: it changes nothing.
    env = {"HEARTWATCH_KEEP_LISTENING": "1", "HEARTWATCH_SUMMARY_MODE": "plain", "HEARTWATCH_DEMO": "1"}

    def test_the_title_is_always_heartwatch(self):
        self.assertEqual(self.window.windowTitle(), "HeartWatch")

    def test_keep_listening_starts_ticked_but_nothing_starts(self):
        panel = self.window.serial_capture
        self.assertTrue(panel.keep_listening.isChecked())
        self.assertTrue(panel.keep_listening.isEnabled())
        self.assertIsNone(panel._thread)

    def test_opens_on_the_dashboard(self):
        self.assertEqual(self.window.stack.currentIndex(), 0)
        self.assertEqual(self.window.topbar.title.text(), "Dashboard")


class NormalWindowTest(WindowCase):
    def test_exactly_as_before(self):
        self.assertEqual(self.window.windowTitle(), "HeartWatch")
        self.assertFalse(self.window.serial_capture.keep_listening.isChecked())
        self.assertEqual(self.window.stack.currentIndex(), 0)


if __name__ == "__main__":
    unittest.main()
