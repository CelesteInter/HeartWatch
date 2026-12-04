"""Tests for handoff 19, Phase C: honest heart rate on dump sessions, the
Ask bar's heart-rate caption.

Plain-language overview:

- Sessions imported from a watch dump (format esp-dump-v0 in the captures
  folder's imports.csv, matched by the session's sha256) carry heart rate
  that the current firmware caps at 75 bpm. Wherever their heart rate is
  shown -- session detail, the Sessions table, the Dashboard, the Ask bar --
  one fixed note says so, and the plain summary and the AI's facts say it
  too. Legacy captures get no note.
- (The checker's Still gap is tested in test_validate.py, and the Ask
  bar's "all of it still" wording in test_ask_answers.py.)

No live model, no real database, no real captures folder: every session is
a fixture in a temporary database, and imports.csv is a temporary file.

    python -m unittest heartwatchapp.tests.test_demo_polish
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import contextlib  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from contextlib import redirect_stderr  # noqa: E402
from pathlib import Path  # noqa: E402
from unittest import mock  # noqa: E402

from PySide6.QtWidgets import QApplication, QLabel, QTableWidget, QWidget  # noqa: E402

from .. import config  # noqa: E402
from ..ask import pipeline  # noqa: E402
from ..data import db, dump_sessions, stats  # noqa: E402
from ..llm import prompts, validate  # noqa: E402
from ..tools import compare_summaries as cs  # noqa: E402
from ..ui import dashboard, sessions  # noqa: E402
from ..ui.theme import Theme  # noqa: E402
from ..ui.widgets import Card  # noqa: E402
from .test_active_time import ActiveTimeDb, windows  # noqa: E402
from .test_theme import contrast  # noqa: E402

MINUTE_MS = 60_000
DAY_MS = 86_400_000
DUMP_SHA = "d" * 64
LEGACY_SHA = "a" * 64
NOTE = "Heart rate from the watch is capped at 75 bpm by the current firmware, so it may read low during activity."


# --- dump sessions: fixtures ----------------------------------------------------

class DumpDb(ActiveTimeDb):
    def add_import(self, labels: list[str], sha: str, *, ago_ms: int = 10 * MINUTE_MS,
                   bpm: int = 70) -> int:
        """An imported session (device capture-import, notes with its
        sha256), like ml/capture_import.py writes."""
        sid = self.add(labels, ago_ms=ago_ms)
        with contextlib.closing(db._connect(self.path)) as conn, conn:
            conn.execute("UPDATE sessions SET device_id = ?, notes = ? WHERE id = ?",
                         (db.IMPORT_DEVICE_ID,
                          f"capture HeartWatch/test/captures/x_{sha[:8]}.txt sha256:{sha}", sid))
            conn.execute("UPDATE hr_samples SET bpm = ? WHERE session_id = ?", (bpm, sid))
        return sid


class DumpCase(unittest.TestCase):
    """A fixture DB, and a temporary captures folder whose imports.csv
    lists DUMP_SHA as esp-dump-v0 and LEGACY_SHA as esp-idf-legacy."""

    def setUp(self) -> None:
        self.db = DumpDb(self)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.captures = Path(tmp.name) / "captures"
        self.captures.mkdir()
        self.write_imports([(DUMP_SHA, "esp-dump-v0"), (LEGACY_SHA, "esp-idf-legacy")])
        patcher = mock.patch.object(dump_sessions, "_captures_dir", return_value=self.captures)
        patcher.start()
        self.addCleanup(patcher.stop)
        db_patch = mock.patch.object(db, "DB_PATH", self.db.path)
        db_patch.start()
        self.addCleanup(db_patch.stop)

    def write_imports(self, rows: list[tuple[str, str]]) -> None:
        with (self.captures / "imports.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "label", "sha256", "format"])
            for sha, fmt in rows:
                w.writerow([f"HeartWatch/test/captures/x_{sha[:8]}.txt", "", sha, fmt])


class DumpDetectionTests(DumpCase):
    def test_note_text_is_the_handoffs(self) -> None:
        self.assertEqual(dump_sessions.HR_CAP_NOTE, NOTE)
        self.assertEqual(dump_sessions.HR_CAP_BPM, 75)

    def test_matched_by_sha256_and_format(self) -> None:
        dump = self.db.add_import(windows(("Still", 12)), DUMP_SHA)
        legacy = self.db.add_import(windows(("Still", 12)), LEGACY_SHA)
        unknown = self.db.add_import(windows(("Still", 12)), "e" * 64)
        live = self.db.add(windows(("Walking", 12)))
        self.assertEqual(dump_sessions.dump_session_ids(path=self.db.path), {dump})
        for sid, expected in ((dump, True), (legacy, False), (unknown, False), (live, False)):
            with self.subTest(session=sid):
                self.assertIs(dump_sessions.is_dump_session(sid, self.db.path), expected)

    def test_no_imports_csv_means_no_dump_sessions(self) -> None:
        (self.captures / "imports.csv").unlink()
        dump = self.db.add_import(windows(("Still", 12)), DUMP_SHA)
        self.assertFalse(dump_sessions.is_dump_session(dump, self.db.path))


# --- summaries and the AI's facts --------------------------------------------------

class SummaryCapTests(DumpCase):
    def stats_for(self, sha: str) -> dict:
        sid = self.db.add_import(windows(("Still", 24)), sha, bpm=66)
        return stats.compute_session_stats(sid, self.db.path)

    def test_dump_session_stats_say_capped(self) -> None:
        self.assertIs(self.stats_for(DUMP_SHA)["hr_capped"], True)
        self.assertIs(self.stats_for(LEGACY_SHA)["hr_capped"], False)

    def test_plain_summary_adds_the_cap_clause_for_dumps_only(self) -> None:
        clause = "the watch caps heart rate at 75 bpm, so it may read low during activity"
        self.assertIn(clause, stats.format_stats_plain(self.stats_for(DUMP_SHA)))
        self.assertNotIn("75", stats.format_stats_plain(self.stats_for(LEGACY_SHA)))

    def test_ai_facts_say_capped_for_dumps_only(self) -> None:
        line = ("Heart rate cap: the watch caps heart rate at 75 bpm, so it may read low "
                "during activity")
        dump_lines = prompts.render_session_summary_prompt(self.stats_for(DUMP_SHA)).splitlines()
        self.assertIn(line, dump_lines)
        self.assertNotRegex(dump_lines[-1], r"\d")   # the instruction line: no digits
        self.assertNotIn("cap", prompts.render_session_summary_prompt(
            self.stats_for(LEGACY_SHA)).lower())

    def test_the_checker_accepts_a_summary_that_repeats_the_cap(self) -> None:
        text = ("The session lasted 2 minutes. Average heart rate was 66 bpm and the peak was "
                "66 bpm; the watch caps heart rate at 75 bpm, so it may read low during activity.")
        self.assertTrue(validate.validate_summary(text, self.stats_for(DUMP_SHA)).passed)

    def test_compare_summaries_shows_the_note_for_a_dump(self) -> None:
        dump = self.db.add_import(windows(("Still", 24)), DUMP_SHA, bpm=66)
        legacy = self.db.add_import(windows(("Still", 24)), LEGACY_SHA, bpm=66)
        out = self.captures.parent / "cmp.md"
        with redirect_stderr(io.StringIO()):
            code = cs.main(["--db", str(self.db.path), "--sessions", str(dump), str(legacy),
                            "--out", str(out)], llm=lambda messages: "AI.")
        self.assertEqual(code, 0)
        text = out.read_text()
        dump_part = text[text.index(f"## Session #{dump} "):text.index(f"## Session #{legacy} ")]
        self.assertIn(NOTE, dump_part)
        self.assertNotIn(NOTE, text[text.index(f"## Session #{legacy} "):])


# --- the UI ----------------------------------------------------------------------

def _in_a_card(widget: QWidget) -> bool:
    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, Card):
            return True
        parent = parent.parentWidget()
    return False


class UiNoteTests(DumpCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def notes(self, widget: QWidget) -> list[QLabel]:
        return [lbl for lbl in widget.findChildren(QLabel) if NOTE in lbl.text()]

    def assert_one_readable_note(self, widget: QWidget) -> None:
        notes = self.notes(widget)
        self.assertEqual(len(notes), 1, [n.text() for n in notes])
        self.assertEqual(notes[0].objectName(), "Muted")
        self.assertTrue(_in_a_card(notes[0]), "the note must sit on a card's surface")

    # session detail
    def detail(self, sid: int, mode: str = "plain") -> sessions.SessionDetailDialog:
        with mock.patch.dict(os.environ, {config.SUMMARY_MODE_ENV_VAR: mode}):
            dialog = sessions.SessionDetailDialog(sid, Theme("dark"), None)
        self.addCleanup(dialog.deleteLater)
        return dialog

    def test_session_detail_shows_the_note_for_a_dump_in_both_modes(self) -> None:
        dump = self.db.add_import(windows(("Still", 24)), DUMP_SHA)
        for mode in ("plain", "llm"):
            with self.subTest(mode=mode):
                self.assert_one_readable_note(self.detail(dump, mode))

    def test_session_detail_has_no_note_for_a_legacy_capture(self) -> None:
        legacy = self.db.add_import(windows(("Still", 24)), LEGACY_SHA)
        self.assertEqual(self.notes(self.detail(legacy)), [])

    # Sessions table
    def table_view(self) -> sessions.SessionsView:
        view = sessions.SessionsView(Theme("dark"))
        self.addCleanup(view.deleteLater)
        return view

    def test_sessions_table_marks_dump_rows_and_shows_the_note(self) -> None:
        self.db.add_import(windows(("Still", 24)), LEGACY_SHA, ago_ms=30 * MINUTE_MS, bpm=66)
        self.db.add_import(windows(("Still", 24)), DUMP_SHA, ago_ms=10 * MINUTE_MS, bpm=66)
        view = self.table_view()
        table = view.findChild(QTableWidget)
        # Newest first: the dump, then the legacy capture.
        self.assertEqual([table.item(0, 4).text(), table.item(0, 5).text()], ["66 *", "66 *"])
        self.assertEqual([table.item(1, 4).text(), table.item(1, 5).text()], ["66", "66"])
        notes = self.notes(view)
        self.assertEqual([n.text() for n in notes], [f"* {NOTE}"])
        self.assertTrue(_in_a_card(notes[0]))

    def test_sessions_table_without_dumps_has_no_note(self) -> None:
        self.db.add_import(windows(("Still", 24)), LEGACY_SHA)
        self.assertEqual(self.notes(self.table_view()), [])

    # Dashboard
    def dashboard(self) -> dashboard.DashboardView:
        view = dashboard.DashboardView(Theme("dark"), db_path=self.db.path)
        self.addCleanup(view.deleteLater)
        return view

    def test_dashboard_shows_the_note_when_a_dump_is_in_the_7_days(self) -> None:
        self.db.add_import(windows(("Still", 24)), LEGACY_SHA, ago_ms=30 * MINUTE_MS)
        self.db.add_import(windows(("Still", 24)), DUMP_SHA, ago_ms=10 * MINUTE_MS)
        self.assert_one_readable_note(self.dashboard())

    def test_dashboard_without_a_dump_in_range_has_no_note(self) -> None:
        self.db.add_import(windows(("Still", 24)), LEGACY_SHA, ago_ms=10 * MINUTE_MS)
        self.db.add_import(windows(("Still", 24)), DUMP_SHA, ago_ms=10 * DAY_MS)
        self.assertEqual(self.notes(self.dashboard()), [])

    # both themes
    def test_the_note_is_readable_in_both_themes(self) -> None:
        for mode in ("light", "dark"):
            with self.subTest(theme=mode):
                theme = Theme(mode)
                # Muted text on a card (where every note sits): WCAG AA.
                self.assertGreaterEqual(contrast(theme.c("text_muted"), theme.c("surface_1")), 4.5)


# --- the Ask bar --------------------------------------------------------------------

class AskBarCapTests(DumpCase):
    def ask(self, question: str) -> pipeline.Answer:
        return pipeline.answer_question(question, conn_or_path=self.db.path, mode="rules")

    def test_hr_answer_from_a_dump_carries_the_note(self) -> None:
        self.db.add_import(windows(("Still", 24)), DUMP_SHA, bpm=66)
        answer = self.ask("peak heart rate in my last session")
        self.assertIn("66 bpm", answer.text)
        self.assertEqual(answer.caption, NOTE)

    def test_hr_answer_from_a_legacy_capture_has_no_note(self) -> None:
        self.db.add_import(windows(("Still", 24)), LEGACY_SHA, bpm=66)
        self.assertIsNone(self.ask("peak heart rate in my last session").caption)

    def test_session_summary_of_a_dump_has_the_cap_clause(self) -> None:
        self.db.add_import(windows(("Still", 24)), DUMP_SHA, bpm=66)
        answer = self.ask("summarize my last session")
        self.assertIn("the watch caps heart rate at 75 bpm", answer.text)


if __name__ == "__main__":
    unittest.main()
