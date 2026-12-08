"""Tests for handoff 15, Phase C: fixes found in the dry run and the visual
check.

Plain-language overview:
1. The plain summary only says "for the whole session" when the activity
   readings really cover it (no-reading time <= 30 s or <= 10%); otherwise
   it says how long there was no reading. The AI path gets the same fact.
2. "Set to now" never makes an import overlap an existing session: it moves
   the session earlier (1 minute before the session it would overlap, again
   and again until it's clear), never into the future, and says so. A
   start typed in by hand that overlaps only gets a warning.
3. An imported session with no label is shown as "Imported · mostly
   <activity>" in its activity's color (Dashboard, Sessions, detail window).
4. Import form: range placeholders name their unit, a line says why Import
   is off, the start is blank before analysis, the file shows by name.
5. Session detail: the heart-rate line breaks at gaps; scales show as ranges.
6. Heart rate is imported at most once per second (the median of that
   second's non-zero readings).
7. The ML view's pipeline text matches the installed model.

Each test fails on the code before this change.

    python -m unittest heartwatchapp.tests.test_import_fixes
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import contextlib  # noqa: E402
import json  # noqa: E402
import unittest  # noqa: E402
from unittest import mock  # noqa: E402

from PySide6.QtWidgets import QApplication, QLabel, QTableWidget  # noqa: E402

from ..data import db, stats  # noqa: E402
from ..llm import prompts, validate  # noqa: E402
from .test_capture_import import ImportBase, moving, write_log  # noqa: E402
from .test_import_view import NOW_MS, ViewCase, choose, wait_for  # noqa: E402
from .test_ml_v1 import TempDirTest  # noqa: E402
from .test_validate import RICH_STATS  # noqa: E402

MIN = 60_000

# BobbyWalking-like: 15 min 29 s session, 5 min 25 s of Walking readings.
GAP_STATS = {**RICH_STATS, "duration_s": 929.1, "avg_hr": 65.0, "max_hr": 66,
             "activity_seconds": {"Walking": 325.0}, "peak_hr_activity": "Walking"}
# Standing.txt-like: 110 s session, 100 s of Still readings (the 5 s trims), ~91%.
TRIM_STATS = {**RICH_STATS, "duration_s": 110.0, "activity_seconds": {"Still": 100.0},
              "peak_hr_activity": "Still"}


# ------------------------------------------------------------ 1. summary

class WholeSessionWordingTest(unittest.TestCase):
    def test_a_long_gap_is_reported(self):
        text = stats.format_stats_plain(GAP_STATS)
        self.assertNotIn("whole session", text)
        self.assertIn("Activity: Walking for 5 minutes 25 seconds; no activity reading for the "
                      "other 10 minutes 4 seconds.", text)

    def test_trim_sized_gaps_still_count_as_the_whole_session(self):
        self.assertIn("Activity: Still for the whole session.", stats.format_stats_plain(TRIM_STATS))
        # Each rule on its own: <= 10% (50 s of 1000 s), <= 30 s (6 s of 50 s, 12%).
        ten_pct = {**TRIM_STATS, "duration_s": 1000.0, "activity_seconds": {"Still": 950.0}}
        self.assertIn("whole session", stats.format_stats_plain(ten_pct))
        thirty_s = {**TRIM_STATS, "duration_s": 50.0, "activity_seconds": {"Still": 44.0}}
        self.assertIn("whole session", stats.format_stats_plain(thirty_s))
        neither = {**TRIM_STATS, "duration_s": 300.0, "activity_seconds": {"Still": 260.0}}
        self.assertNotIn("whole session", stats.format_stats_plain(neither))

    def test_the_ai_path_gets_the_same_fact_and_passes_the_checker(self):
        prompt = prompts.render_session_summary_prompt(GAP_STATS)
        self.assertIn("Time with no activity reading: 10 minutes 4 seconds", prompt)
        self.assertNotIn("no activity reading", prompts.render_session_summary_prompt(TRIM_STATS))
        text = ("The session lasted 15 minutes 29 seconds. You were walking for 5 minutes 25 "
                "seconds. There was no activity reading for 10 minutes 4 seconds.")
        result = validate.validate_summary(text, GAP_STATS)
        self.assertTrue(result.passed, result)


# ------------------------------------------------------------ 2. overlap

class PlacementTest(unittest.TestCase):
    def place(self, duration, spans, now=NOW_MS):
        from ..ui.import_view import place_session
        return place_session(duration, now, spans)

    def test_no_overlap_ends_now(self):
        self.assertEqual(self.place(5 * MIN, [(1, NOW_MS - 60 * MIN, NOW_MS - 30 * MIN)]),
                         (NOW_MS - 5 * MIN, []))

    def test_one_overlap_moves_to_a_minute_before_it(self):
        start, moved = self.place(5 * MIN, [(3, NOW_MS - 2 * MIN, NOW_MS - MIN)])
        self.assertEqual((start, moved), (NOW_MS - 2 * MIN - MIN - 5 * MIN, [3]))

    def test_a_chain_of_overlaps(self):
        spans = [(3, NOW_MS - 2 * MIN, NOW_MS - MIN),          # hit first
                 (2, NOW_MS - 10 * MIN, NOW_MS - 4 * MIN),     # then this
                 (1, NOW_MS - 30 * MIN, NOW_MS - 20 * MIN)]    # clear of the result
        start, moved = self.place(5 * MIN, spans)
        self.assertEqual(moved, [3, 2])
        end = start + 5 * MIN
        self.assertEqual(end, NOW_MS - 10 * MIN - MIN)
        for _, s, e in spans:
            self.assertFalse(s < end and e > start)

    def test_never_in_the_future(self):
        for spans in ([], [(1, NOW_MS + MIN, NOW_MS + 5 * MIN)], [(2, NOW_MS - MIN, None)]):
            with self.subTest(spans=spans):
                start, _ = self.place(3 * MIN, spans)
                self.assertLessEqual(start + 3 * MIN, NOW_MS)


class PlacementInViewTest(ViewCase):
    def add_session(self, start, end):
        with contextlib.closing(db._connect(self.db_path)) as conn, conn:
            sid = db.start_session(conn, "watch", None, 1 / 16384, 1 / 131, start)
            db.end_session(conn, sid, end)
        return sid

    def analyzed(self):
        v = self.view()
        v.set_file(self.log)
        choose(v.accel_range, 2)
        choose(v.gyro_range, 250)
        self.assertTrue(wait_for(self.app, v.import_button.isEnabled))
        return v

    def test_set_to_now_moves_earlier_and_says_why(self):
        sid = self.add_session(NOW_MS - 3 * MIN, NOW_MS - MIN)
        v = self.analyzed()
        v.now_button.click()
        self.assertEqual(v.start_ms() + self.duration, NOW_MS - 3 * MIN - MIN)
        self.assertEqual(v.place_label.text(), f"Moved earlier to avoid overlapping session {sid}")
        self.assertFalse(v.place_label.isHidden())

    def test_set_to_now_without_overlap_says_nothing(self):
        v = self.analyzed()
        v.now_button.click()
        self.assertEqual(v.start_ms(), NOW_MS - self.duration)
        self.assertTrue(v.place_label.isHidden())

    def test_a_manual_overlapping_start_warns_but_does_not_block(self):
        v = self.analyzed()
        sid = self.add_session(v.start_ms() - MIN, v.start_ms() + MIN)
        v._on_start_edited(v.start_edit.dateTime())     # what editing the field triggers
        self.assertIn(f"overlaps session {sid}", v.place_label.text())
        self.assertFalse(v.place_label.isHidden())
        self.assertTrue(v.import_button.isEnabled())


# ------------------------------------------------- 3. imported session titles

class ImportedTitleTest(TempDirTest):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        super().setUp()
        from ..ui.theme import Theme

        self.theme = Theme(mode="dark")
        self.db_path = self.dir / "t.db"
        db.init_db(self.db_path)
        start = NOW_MS - 30 * MIN
        with contextlib.closing(db._connect(self.db_path)) as conn, conn:
            def imp(offset, preds, label=None):
                s = start + offset
                return db.import_session(
                    conn, label=label, accel_scale=1 / 16384, gyro_scale=1 / 131, started_at=s,
                    ended_at=s + 60_000, notes="capture x.txt sha256:" + "0" * 64, imu_rows=[],
                    hr_rows=[(s + 1000, 70, None)],
                    pred_rows=[(s + 5000 * (i + 1), p, 0.9, "v2") for i, p in enumerate(preds)])
            self.walk = imp(0, ["Walking", "Walking", "Still"])
            self.still = imp(2 * MIN, ["Still", "Still", "Walking"])
            self.empty = imp(4 * MIN, [])
            self.labeled = imp(6 * MIN, ["Still"], label="Standing")
            other = db.start_session(conn, "watch", None, 1.0, 1.0, start + 8 * MIN)
            db.insert_prediction(conn, other, start + 8 * MIN + 5000, "Walking", 0.9, "v2")
            db.end_session(conn, other, start + 9 * MIN)
            self.other = other

    def expected(self):
        return {self.walk: ("Imported · mostly Walking", "Walking"),
                self.still: ("Imported · mostly Still (sitting or standing)", "Still"),
                self.empty: ("Unlabeled session", None),
                self.labeled: ("Standing", "Standing"),
                self.other: ("Unlabeled session", None)}

    def test_session_title_rule(self):
        from ..data import queries
        from ..ui.widgets import session_title

        rows = {s["id"]: s for s in queries.list_sessions(path=self.db_path)}
        for sid, want in self.expected().items():
            with self.subTest(sid=sid):
                s = rows[sid]
                self.assertEqual(session_title(s["label"], s["device_id"], s["mostly"]), want)

    def test_dashboard_recent_sessions(self):
        from ..ui.dashboard import DashboardView, SessionRow

        with mock.patch("heartwatchapp.ui.dashboard.RECENT_SESSIONS", 10):
            view = DashboardView(self.theme, db_path=self.db_path)
        rows = view.findChildren(SessionRow)
        titles = {r.findChildren(QLabel)[1].text() for r in rows}
        self.assertIn("Imported · mostly Walking", titles)
        self.assertIn("Imported · mostly Still (sitting or standing)", titles)
        self.assertIn("Unlabeled session", titles)            # empty import and the watch session
        walk_row = next(r for r in rows if r.findChildren(QLabel)[1].text() == "Imported · mostly Walking")
        self.assertIn(self.theme.activity_color("Walking"), walk_row.icon.styleSheet())
        self.assertEqual(walk_row.icon.text(), "W")

    def test_sessions_view_and_detail_window(self):
        from ..ui.sessions import SessionDetailDialog, SessionsView

        with mock.patch.object(db, "DB_PATH", self.db_path):
            view = SessionsView(self.theme, None)
            view._date_filter.setCurrentText("All time")
            view.refresh()
            table = view.findChildren(QTableWidget)[-1]
            col = [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())].index("Activity")
            shown = {table.item(r, col).text() for r in range(table.rowCount())}
            self.assertEqual(shown, {"Imported · mostly Walking",
                                     "Imported · mostly Still (sitting or standing)",
                                     "Unlabeled", "Standing"})
            for sid, (title, _) in self.expected().items():
                with self.subTest(sid=sid):
                    dlg = SessionDetailDialog(sid, self.theme, None)
                    texts = [w.text() for w in dlg.findChildren(QLabel)]
                    self.assertIn(f"Session #{sid} · {title}", texts)
                    dlg.deleteLater()


# ------------------------------------------------------- 4. the import form

class ImportFormPolishTest(ViewCase):
    def test_placeholders_reason_line_blank_start_and_file_name(self):
        v = self.view()
        self.assertEqual(v.accel_range.itemText(0), "Choose ±g…")
        self.assertEqual(v.gyro_range.itemText(0), "Choose ±°/s…")
        self.assertEqual(v.start_edit.text().strip(), "")              # no 2000-01-01 placeholder
        self.assertFalse(v.start_edit.isEnabled())
        v.set_file(self.log)
        self.assertEqual(v.file_label.text(), "walk.txt")
        self.assertEqual(v.file_label.toolTip(), str(self.log))
        self.assertEqual(v.why_label.text(), "Choose both sensor ranges to analyze the file.")
        self.assertFalse(v.why_label.isHidden())
        self.assertEqual(v.start_edit.text().strip(), "")
        choose(v.accel_range, 2)
        choose(v.gyro_range, 250)
        self.assertTrue(wait_for(self.app, v.import_button.isEnabled))
        self.assertTrue(v.why_label.isHidden())
        self.assertNotEqual(v.start_edit.text().strip(), "")


# ---------------------------------------------------- 5. session detail

class SessionDetailTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_scales_show_as_ranges(self):
        from ..ui.sessions import ranges_text

        self.assertEqual(ranges_text(1 / 16384, 1 / 131), "±2 g / ±250 °/s")
        self.assertEqual(ranges_text(1 / 4096, 1 / 32.8), "±8 g / ±1000 °/s")
        self.assertEqual(ranges_text(1.0, 1.0), "accel x1, gyro x1")

    def test_the_heart_rate_line_breaks_at_gaps(self):
        # The heart-rate chart moved into the Log report (handoff 20).
        import numpy as np

        from ..data import log_report
        from ..ui.log_report_view import LogReportView
        from ..ui.theme import Theme

        def hr_line(series):
            """(breaks, points) of the Log report's heart-rate line."""
            t = np.array([ts for ts, _ in series]) / 1000.0
            rep = log_report.LogReport(session_id=1, kind="other", started_at=0,
                                       duration_s=float(t[-1]), readings=0)
            rep.hr = log_report.plot_series(t, [bpm for _, bpm in series], gap_s=log_report.HR_GAP_S)
            view = LogReportView(rep, Theme(mode="dark"))
            (ax,) = view.charts["hr"].axes
            y = np.asarray(ax.lines[0].get_ydata(), dtype=float)
            view.deleteLater()
            return int(np.isnan(y).sum()), int((~np.isnan(y)).sum())

        series = [(t, 65) for t in range(0, 10_000, 1000)] + \
                 [(t, 70) for t in range(600_000, 610_000, 1000)]
        self.assertEqual(hr_line(series), (1, 20))                  # two runs of 10
        self.assertEqual(hr_line([(t, 65) for t in range(0, 20_000, 1500)]), (0, 14))


# --------------------------------------------------- 6. heart rate at 1 Hz

class HeartRateOncePerSecondTest(ImportBase):
    def test_one_median_per_second_zero_dropped(self):
        # 10 readings a second for 30 s. In each second: one 0 (dropped), then
        # 60 61 90 62 63 64 65 66 67 -> sorted, the middle of 9 is 64.
        pattern = [0, 60, 61, 90, 62, 63, 64, 65, 66, 67]
        src = write_log(self.dir / "in" / "hr.txt", [(0, moving(300, 3), pattern * 30)])
        res = self.do_import(source=src, started_at_ms=1_700_000_000_000)
        hr = self.sql("SELECT ts, bpm FROM hr_samples WHERE session_id = ? ORDER BY ts", res.session_id)
        self.assertEqual(len(hr), 30)
        self.assertEqual([t for t, _ in hr], [1_700_000_000_000 + 1000 * k for k in range(30)])
        self.assertEqual({b for _, b in hr}, {64})
        self.assertEqual(res.hr_zero_dropped, 30)
        self.assertEqual(res.hr_combined, 9 * 30 - 30)
        self.assertEqual(res.hr_rows, 30)

    def test_a_long_import_still_has_enough_heart_rate_for_a_summary(self):
        src = write_log(self.dir / "in" / "long.txt", [(0, moving(700, 4), 72)])   # 70 s
        res = self.do_import(source=src, started_at_ms=1_700_000_000_000)
        s = stats.compute_session_stats(res.session_id, self.db_path)
        self.assertEqual(s["hr_sample_count"], 70)
        self.assertGreaterEqual(s["hr_sample_count"], stats.MIN_HR_SAMPLES)
        self.assertTrue(stats.is_summarizable(s))


# --------------------------------------------------------- 7. ML view text

class MlViewPipelineTextTest(TempDirTest):
    def test_pipeline_text_follows_the_installed_model(self):
        from ..ui.ml_view import pipeline_text

        meta = self.dir / "m.json"
        meta.write_text(json.dumps({"model_version": "har-cnn-v2-magnitude", "input_transform": "magnitude",
                                    "input_channels": 2, "classes": ["Still", "Walking"]}))
        text = pipeline_text(meta)
        self.assertIn("magnitude", text)
        self.assertIn("Still / Walking", text)
        self.assertIn("Import & review", text)
        self.assertNotIn("ax, ay, az, gx, gy, gz", text)


if __name__ == "__main__":
    unittest.main()
