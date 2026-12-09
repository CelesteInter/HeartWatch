"""Tests for handoff 21: an imported session's title from its import Notes.

Plain-language overview: the import form's Notes field is saved in the
captures folder's imports.csv, on the row for the imported file (matched
to the session by the file's sha256). A session whose row has notes is
titled "<notes> · mostly <activity>" in the Sessions list, on the
Dashboard and in the session window (which also shows the full notes);
long notes are cut to NAME_MAX_CHARS with "…". A session without notes,
or whose row can't be found, keeps the title it had. The notes are only
ever a title: never the session's activity label, never in the summary.

Scratch database and scratch captures folder only.

    python -m unittest heartwatchapp.tests.test_session_titles
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import csv  # noqa: E402
import unittest  # noqa: E402
from unittest import mock  # noqa: E402

from PySide6.QtWidgets import QApplication, QLabel, QTableWidget  # noqa: E402

from ..data import db, dump_sessions, queries, stats  # noqa: E402
from ..ui.theme import Theme  # noqa: E402
from ..ui.widgets import IMPORT_DEVICE_ID, NAME_MAX_CHARS, session_title  # noqa: E402
from .test_capture_import import ImportBase  # noqa: E402
from .test_ml_v2 import V2StubClassifier  # noqa: E402

TEST_B = "Test B: sitting (real watch)"
LONG = "A very long note somebody typed into the import form about this recording"


# ------------------------------------------------------------- pure rule

class SessionTitleRuleTest(unittest.TestCase):
    def test_notes_and_mostly(self):
        self.assertEqual(session_title(None, IMPORT_DEVICE_ID, "Still", TEST_B),
                         (f"{TEST_B} · mostly Still", "Still"))

    def test_notes_win_over_a_label_and_the_colour_is_what_the_model_saw(self):
        self.assertEqual(session_title("Sitting", IMPORT_DEVICE_ID, "Still", TEST_B),
                         (f"{TEST_B} · mostly Still", "Still"))

    def test_long_notes_are_cut_with_an_ellipsis(self):
        title, _ = session_title(None, IMPORT_DEVICE_ID, "Walking", LONG)
        name = title.split(" · mostly ")[0]
        self.assertEqual(len(name), NAME_MAX_CHARS)
        self.assertTrue(name.endswith("…"))
        self.assertTrue(LONG.startswith(name[:-1].rstrip()))
        self.assertEqual(NAME_MAX_CHARS, 40)

    def test_without_notes_nothing_changes(self):
        for name in (None, "", "   "):
            with self.subTest(name=name):
                self.assertEqual(session_title(None, IMPORT_DEVICE_ID, "Still", name),
                                 ("Imported · mostly Still (sitting or standing)", "Still"))
                self.assertEqual(session_title("Standing", IMPORT_DEVICE_ID, "Still", name),
                                 ("Standing", "Standing"))
        self.assertEqual(session_title(None, IMPORT_DEVICE_ID, "Walking"),
                         ("Imported · mostly Walking", "Walking"))

    def test_no_model_windows_keeps_the_old_title(self):
        self.assertEqual(session_title(None, IMPORT_DEVICE_ID, None, TEST_B),
                         ("Unlabeled session", None))

    def test_only_imported_sessions(self):
        self.assertEqual(session_title(None, "watch", "Still", TEST_B), ("Unlabeled session", None))


# -------------------------------------------------- imports.csv lookups

class ImportNotesTest(ImportBase):
    def test_notes_by_sha(self):
        named = self.do_import(notes=TEST_B)
        self.assertEqual(dump_sessions.import_notes(self.captures), {named.sha256: TEST_B})

    def test_rows_without_notes_are_left_out(self):
        self.do_import(notes="")
        self.assertEqual(dump_sessions.import_notes(self.captures), {})

    def test_no_imports_csv(self):
        self.assertEqual(dump_sessions.import_notes(self.dir / "nowhere"), {})

    def test_an_unreadable_imports_csv(self):
        self.captures.mkdir(parents=True)
        (self.captures / "imports.csv").write_bytes(b"\xff\xfe\x00 not csv")
        self.assertEqual(dump_sessions.import_notes(self.captures), {})


# ------------------------------------------- the lists and the windows

class TitlesInTheAppTest(ImportBase):
    """Three real-style imports into a scratch database: one with notes and
    an activity label, one with long notes, one with no notes."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        super().setUp()
        clf = V2StubClassifier(["Still"])
        self.named = self.do_import(classifier=clf, notes=TEST_B, label="Sitting").session_id
        other = self.write_copy("other.txt", 1)
        self.long = self.do_import(source=other, classifier=clf, notes=LONG).session_id
        plain = self.write_copy("plain.txt", 2)
        self.plain = self.do_import(source=plain, classifier=clf, notes="").session_id
        for target, value in ((dump_sessions, self.captures), (db, self.db_path)):
            name = "_captures_dir" if target is dump_sessions else "DB_PATH"
            kw = {"return_value": value} if target is dump_sessions else {"new": value}
            p = mock.patch.object(target, name, **kw)
            p.start()
            self.addCleanup(p.stop)
        self.theme = Theme("dark")

    def write_copy(self, name, extra):
        """The source with `extra` blank lines added: other bytes, same data."""
        path = self.dir / "in" / name
        path.write_bytes(self.source.read_bytes() + b"\n" * extra)
        return path

    def want(self):
        cut = LONG[:NAME_MAX_CHARS - 1].rstrip() + "…"
        return {self.named: f"{TEST_B} · mostly Still", self.long: f"{cut} · mostly Still",
                self.plain: "Imported · mostly Still (sitting or standing)"}

    def test_the_queries_give_each_session_its_notes(self):
        for rows in (queries.list_sessions(path=self.db_path),
                     queries.list_recent_sessions(10, path=self.db_path)):
            by_id = {s["id"]: s for s in rows}
            self.assertEqual(by_id[self.named]["name"], TEST_B)
            self.assertEqual(by_id[self.long]["name"], LONG)
            self.assertIsNone(by_id[self.plain]["name"])
            self.assertEqual(by_id[self.named]["label"], "Sitting")    # the label stays the activity
            for sid, want in self.want().items():
                s = by_id[sid]
                self.assertEqual(session_title(s["label"], s["device_id"], s["mostly"], s["name"])[0],
                                 want)

    def test_sessions_list(self):
        from ..ui.sessions import SessionsView

        view = SessionsView(self.theme, None)
        self.addCleanup(view.deleteLater)
        view._date_filter.setCurrentText("All time")
        view.refresh()
        table = view.findChildren(QTableWidget)[-1]
        col = [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())].index("Activity")
        self.assertEqual({table.item(r, col).text() for r in range(table.rowCount())},
                         set(self.want().values()))

    def test_dashboard(self):
        from ..ui.dashboard import DashboardView, SessionRow

        with mock.patch("heartwatchapp.ui.dashboard.RECENT_SESSIONS", 10):
            view = DashboardView(self.theme, db_path=self.db_path)
        self.addCleanup(view.deleteLater)
        titles = {r.findChildren(QLabel)[1].text() for r in view.findChildren(SessionRow)}
        self.assertEqual(titles, set(self.want().values()))

    def test_session_window_shows_the_title_and_the_full_notes(self):
        from ..ui.sessions import SessionDetailDialog

        for sid, title in self.want().items():
            with self.subTest(sid=sid):
                dlg = SessionDetailDialog(sid, self.theme, None)
                self.addCleanup(dlg.deleteLater)
                texts = [w.text() for w in dlg.findChildren(QLabel)]
                self.assertIn(f"Session #{sid} · {title}", texts)
                full = {self.named: TEST_B, self.long: LONG}.get(sid)
                if full:
                    self.assertIn(f"Notes: {full}", texts)
                else:
                    self.assertFalse(any(t.startswith("Notes: ") for t in texts))

    def test_the_plain_summary_never_has_the_notes(self):
        for sid in (self.named, self.long):
            text = stats.format_stats_plain(stats.compute_session_stats(sid, self.db_path))
            self.assertNotIn(TEST_B, text)
            self.assertNotIn(LONG[:20], text)

    def test_an_import_whose_row_is_gone_keeps_the_old_title(self):
        (self.captures / "imports.csv").unlink()
        by_id = {s["id"]: s for s in queries.list_sessions(path=self.db_path)}
        s = by_id[self.named]
        self.assertIsNone(s["name"])
        self.assertEqual(session_title(s["label"], s["device_id"], s["mostly"], s["name"]),
                         ("Sitting", "Sitting"))

    def test_nothing_is_written(self):
        before = (self.captures / "imports.csv").read_bytes()
        queries.list_sessions(path=self.db_path)
        queries.list_recent_sessions(10, path=self.db_path)
        self.assertEqual((self.captures / "imports.csv").read_bytes(), before)
        with (self.captures / "imports.csv").open(newline="") as f:
            self.assertEqual(sorted(r["label"] for r in csv.DictReader(f)),
                             ["Sitting", "unlabeled", "unlabeled"])


if __name__ == "__main__":
    unittest.main()
