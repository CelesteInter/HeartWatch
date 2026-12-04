"""Tests for tools/compare_summaries.py (handoff 19, Phase B).

Plain-language overview: the comparison script puts the plain summary, the
AI summary, the checker's verdict and the facts the AI was given side by
side for chosen sessions, so the team can pick a summary mode. These tests
check that it refuses the real database, that every chosen session gets
both summaries, that it never writes to the database it reads, and that a
missing Ollama still gives a useful report. No live model: the AI is a
stand-in function. Every database here is a temporary fixture.

    python -m unittest heartwatchapp.tests.test_compare_summaries
"""

from __future__ import annotations

import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

from .. import config
from ..data import stats
from ..scripts import demo_db
from ..tools import compare_summaries as cs
from .test_active_time import ActiveTimeDb, windows

MINUTE_MS = 60_000


def fake_llm(replies: dict[str, str] | None = None, default: str = "AI SAYS HELLO."):
    """A stand-in for the model: returns replies[k] when the facts contain
    k, else `default`. Records every prompt it was sent."""
    calls: list[list[dict]] = []

    def llm(messages: list[dict]) -> str:
        calls.append(messages)
        user = messages[-1]["content"]
        for key, reply in (replies or {}).items():
            if key in user:
                return reply
        return default

    llm.calls = calls
    return llm


class CompareCase(unittest.TestCase):
    def setUp(self) -> None:
        self.db = ActiveTimeDb(self)
        # Oldest first: an all-Still session, a walk, and one with no
        # predictions (too little data for the AI).
        self.still = self.db.add(windows(("Still", 24)), ago_ms=30 * MINUTE_MS)
        self.walk = self.db.add(windows(("Walking", 65)), ago_ms=20 * MINUTE_MS)
        self.empty = self.db.add([], ago_ms=10 * MINUTE_MS)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "compare.md"

    def run_main(self, *args: str, llm=None) -> tuple[int, str]:
        err = io.StringIO()
        with redirect_stderr(err):
            code = cs.main(["--db", str(self.db.path), "--out", str(self.out), *args],
                           llm=llm if llm is not None else fake_llm())
        return code, err.getvalue()

    def report(self) -> str:
        return self.out.read_text()

    def section(self, session_id: int) -> str:
        """The report's part for one session."""
        text = self.report()
        start = text.index(f"## Session #{session_id} ")
        nxt = text.find("\n## Session #", start + 1)
        return text[start:] if nxt == -1 else text[start:nxt]


class RefusesTheRealDatabaseTests(CompareCase):
    def test_refuses_the_real_database_path(self) -> None:
        err = io.StringIO()
        with redirect_stderr(err):
            code = cs.main(["--db", str(demo_db.REAL_DB_PATH), "--latest", "1",
                            "--out", str(self.out)], llm=fake_llm())
        self.assertEqual(code, 2)
        self.assertIn("real database", err.getvalue())
        self.assertFalse(self.out.exists())

    def test_refuses_whatever_the_app_is_pointed_at(self) -> None:
        # HEARTWATCH_DB_PATH is "the real database" for the running app.
        with mock.patch.dict(os.environ, {config.DB_PATH_ENV_VAR: str(self.db.path)}):
            code, err = self.run_main("--latest", "1")
        self.assertEqual(code, 2)
        self.assertIn("real database", err)
        self.assertFalse(self.out.exists())

    def test_db_is_required(self) -> None:
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cs.main(["--latest", "1"], llm=fake_llm())

    def test_a_missing_db_file_is_an_error(self) -> None:
        err = io.StringIO()
        with redirect_stderr(err):
            code = cs.main(["--db", str(self.out.with_name("nope.db")), "--latest", "1",
                            "--out", str(self.out)], llm=fake_llm())
        self.assertEqual(code, 2)
        self.assertFalse(self.out.exists())


class ReportContentTests(CompareCase):
    def test_both_summaries_for_each_session(self) -> None:
        llm = fake_llm({"Still": "STILL REPLY.", "Walking": "WALK REPLY."})
        code, _ = self.run_main("--sessions", str(self.still), str(self.walk), llm=llm)
        self.assertEqual(code, 0)
        for session_id, reply in ((self.still, "STILL REPLY."), (self.walk, "WALK REPLY.")):
            with self.subTest(session=session_id):
                part = self.section(session_id)
                plain = stats.format_stats_plain(
                    stats.compute_session_stats(session_id, self.db.path))
                self.assertIn(plain, part)
                self.assertIn(reply, part)
                self.assertIn("| Plain summary | AI summary |", part)
                self.assertIn("**Checker:**", part)

    def test_the_facts_passed_in_are_the_apps_prompt(self) -> None:
        self.run_main("--sessions", str(self.still))
        part = self.section(self.still)
        self.assertIn("Facts passed to the AI", part)
        self.assertIn("Total session length: 2 minutes", part)
        self.assertIn("Time Still (not moving): 2 minutes", part)

    def test_checker_result_is_reported(self) -> None:
        # "12" isn't in the facts, so check C rejects it; the app would
        # then show the plain summary.
        llm = fake_llm({"Still": "You were still for 12 hours."})
        self.run_main("--sessions", str(self.still), llm=llm)
        part = self.section(self.still)
        self.assertIn("rejected", part)
        self.assertIn("C (number not in the input)", part)
        self.assertIn("the plain summary", part)

    def test_a_passing_reply_is_what_llm_mode_would_show(self) -> None:
        llm = fake_llm({"Still": "You were still for 2 minutes."})
        self.run_main("--sessions", str(self.still), llm=llm)
        part = self.section(self.still)
        self.assertIn("passed", part)
        self.assertIn("the AI summary", part)

    def test_latest_n_takes_the_newest_finished_sessions(self) -> None:
        self.run_main("--latest", "2")
        text = self.report()
        self.assertIn(f"## Session #{self.empty} ", text)
        self.assertIn(f"## Session #{self.walk} ", text)
        self.assertNotIn(f"## Session #{self.still} ", text)

    def test_too_little_data_skips_the_model(self) -> None:
        llm = fake_llm()
        self.run_main("--sessions", str(self.empty), llm=llm)
        self.assertEqual(llm.calls, [])
        part = self.section(self.empty)
        self.assertIn("not enough data", part)
        self.assertIn(stats.format_stats_plain(
            stats.compute_session_stats(self.empty, self.db.path)), part)

    def test_ollama_unavailable_still_writes_the_plain_side(self) -> None:
        def down(messages):
            raise cs.AiUnavailableError("Ollama isn't reachable")

        code, _ = self.run_main("--sessions", str(self.still), str(self.walk), llm=down)
        self.assertEqual(code, 0)
        for session_id in (self.still, self.walk):
            part = self.section(session_id)
            self.assertIn("AI summary unavailable: Ollama isn't reachable", part)
            self.assertIn(stats.format_stats_plain(
                stats.compute_session_stats(session_id, self.db.path)), part)

    def test_the_summary_mode_setting_does_not_change_the_report(self) -> None:
        reports = []
        for mode in ("plain", "llm"):
            with mock.patch.dict(os.environ, {config.SUMMARY_MODE_ENV_VAR: mode}):
                self.run_main("--sessions", str(self.still))
            body = self.report()
            reports.append(body[body.index("## Session #"):])
        self.assertEqual(reports[0], reports[1])

    def test_unknown_session_id_is_an_error(self) -> None:
        code, err = self.run_main("--sessions", "999")
        self.assertEqual(code, 2)
        self.assertIn("999", err)
        self.assertFalse(self.out.exists())


class ReadOnlyTests(CompareCase):
    def test_the_database_files_are_not_touched(self) -> None:
        def state() -> dict:
            out = {}
            for f in demo_db.db_files(self.db.path):
                out[f.name] = (f.read_bytes(), f.stat().st_mtime_ns) if f.exists() else None
            return out

        before = state()
        code, _ = self.run_main("--latest", "3")
        self.assertEqual(code, 0)
        self.assertEqual(state(), before)


class DefaultsTests(unittest.TestCase):
    def test_default_out_is_under_tmp(self) -> None:
        path = cs.default_out_path()
        self.assertEqual(path.parent, Path("/tmp"))
        self.assertTrue(path.name.endswith(".md"))

    def test_sessions_and_latest_are_exclusive_and_one_is_needed(self) -> None:
        for args in (["--db", "x.db"], ["--db", "x.db", "--latest", "1", "--sessions", "1"]):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                cs.main(args, llm=fake_llm())


if __name__ == "__main__":
    unittest.main()
