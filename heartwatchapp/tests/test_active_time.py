"""Tests for "Active time" (handoff 19, Phase A): movement time only.

Plain-language overview: "Active time" used to be every recorded second,
so a session where someone sat still the whole time showed as active. The
rule now: active time is the time credited to a movement label -- Walking
or Running. Still, Sitting, Standing and any unknown label are not active.
A session (or a range of sessions) with no activity predictions at all has
no active time to show, so the Dashboard shows "—", never a made-up 0.

Every session here is a built fixture with 5 s prediction windows (the
app's "end" convention: the first prediction at start + 5 s). The real
database is never opened.

    python -m unittest heartwatchapp.tests.test_active_time
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import contextlib  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402
from pathlib import Path  # noqa: E402

from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

from ..ask import pipeline  # noqa: E402
from ..data import db, queries, stats  # noqa: E402
from ..ui import dashboard  # noqa: E402
from ..ui.theme import Theme  # noqa: E402
from ..ui.widgets import MetricCard  # noqa: E402

WINDOW_MS = 5_000
MINUTE_MS = 60_000
DAY_MS = 86_400_000


def windows(*runs: tuple[str, int]) -> list[str]:
    """windows(("Walking", 3), ("Still", 2)) -> five labels, in order."""
    return [label for label, n in runs for _ in range(n)]


class ActiveTimeDb:
    """A temporary database; add() writes one finished session with one
    prediction per 5 s window and one HR sample per second."""

    def __init__(self, test: unittest.TestCase):
        tmp = tempfile.TemporaryDirectory()
        test.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "active.db"
        db.init_db(self.path)
        self.now = int(time.time() * 1000)

    def add(self, labels: list[str], *, ago_ms: int = 10 * MINUTE_MS,
            model_version: str = "test-model") -> int:
        """A session that started `ago_ms` before now and lasts exactly its
        windows (or 60 s if it has none)."""
        start = self.now - ago_ms
        length = len(labels) * WINDOW_MS or MINUTE_MS
        with contextlib.closing(db._connect(self.path)) as conn, conn:
            sid = db.start_session(conn, "fixture", None, 1.0, 1.0, started_at=start)
            db.insert_hr_batch(conn, sid, [(start + k * 1000, 70, None)
                                           for k in range(length // 1000)])
            for k, label in enumerate(labels, start=1):
                db.insert_prediction(conn, sid, start + k * WINDOW_MS, label, 0.9, model_version)
            db.end_session(conn, sid, start + length)
        return sid


# --- the rule, on one session's {label: seconds} ---------------------------

class ActiveSecondsRuleTests(unittest.TestCase):
    def test_only_walking_and_running_count(self) -> None:
        self.assertEqual(stats.MOVEMENT_LABELS, ("Walking", "Running"))

    def test_all_still_is_zero(self) -> None:
        # 12 of 12 windows Still: 60 s of time, none of it movement.
        self.assertEqual(stats.active_seconds({"Still": 60.0}), 0.0)

    def test_walking_plus_still_counts_only_walking(self) -> None:
        # N = 7 Walking windows of 5 s, M = 4 Still -> 7 x 5 = 35 s.
        self.assertEqual(stats.active_seconds({"Walking": 35.0, "Still": 20.0}), 35.0)

    def test_running_counts_sitting_standing_unknown_do_not(self) -> None:
        seconds = {"Sitting": 10.0, "Running": 15.0, "Standing": 20.0, "Hopping": 25.0,
                   "Walking": 5.0}
        self.assertEqual(stats.active_seconds(seconds), 20.0)

    def test_no_predictions_has_no_active_time(self) -> None:
        # Nothing to judge from: None, not a stand-in 0.
        self.assertIsNone(stats.active_seconds({}))


# --- queries.active_time(): one session and a range ---------------------------

class ActiveTimeQueryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.db = ActiveTimeDb(self)

    def active(self, **kwargs) -> queries.MetricResult:
        return queries.active_time(path=self.db.path, **kwargs)

    def test_twelve_still_windows_is_zero_minutes(self) -> None:
        sid = self.db.add(windows(("Still", 12)))
        result = self.active(session_id=sid)
        self.assertEqual((result.value, result.unit, result.empty), (0.0, "seconds", False))

    def test_walking_and_still_windows(self) -> None:
        # N = 9 Walking windows and M = 6 Still windows, interleaved.
        sid = self.db.add(windows(("Walking", 4), ("Still", 6), ("Walking", 5)))
        self.assertEqual(self.active(session_id=sid).value, 9 * 5.0)

    def test_session_with_no_predictions_is_empty(self) -> None:
        sid = self.db.add([])
        result = self.active(session_id=sid)
        self.assertTrue(result.empty)
        self.assertIsNone(result.value)

    def test_seven_day_total_is_movement_time_only(self) -> None:
        # In range: 12 Still (0 s), 10 Walking + 2 Still (50 s), 3 Running +
        # 4 Sitting + 2 Standing (15 s), and one with no predictions (adds
        # nothing). Out of range (10 days ago): 20 Walking -- not counted.
        self.db.add(windows(("Still", 12)), ago_ms=30 * MINUTE_MS)
        self.db.add(windows(("Walking", 10), ("Still", 2)), ago_ms=25 * MINUTE_MS)
        self.db.add(windows(("Running", 3), ("Sitting", 4), ("Standing", 2)),
                    ago_ms=20 * MINUTE_MS)
        self.db.add([], ago_ms=15 * MINUTE_MS)
        self.db.add(windows(("Walking", 20)), ago_ms=10 * DAY_MS)
        result = self.active(range_name="last_7_days")
        self.assertEqual(result.value, 50.0 + 15.0)
        # The three sessions with predictions fed it; the empty one didn't.
        self.assertEqual(result.n_sessions, 3)

    def test_range_where_no_session_has_predictions_is_empty(self) -> None:
        self.db.add([])
        self.assertTrue(self.active(range_name="last_7_days").empty)

    def test_total_time_is_unchanged(self) -> None:
        # "Total recorded time" (the Ask bar's total_time) still counts every
        # recorded second, Still included: 12 x 5 = 60 s.
        self.db.add(windows(("Still", 12)))
        result = queries.run(queries.MetricRequest("total_time", None, "last_7_days"),
                             path=self.db.path)
        self.assertEqual(result.value, 60.0)

    def test_active_time_stays_out_of_the_ask_metrics(self) -> None:
        self.assertNotIn("active_time", queries.METRIC_UNITS)


# --- what the Dashboard shows --------------------------------------------------

class DashboardActiveTimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])
        cls.theme = Theme(mode="dark")

    def setUp(self) -> None:
        self.db = ActiveTimeDb(self)

    def active_card(self) -> str:
        view = dashboard.DashboardView(self.theme, db_path=self.db.path)
        self.addCleanup(view.deleteLater)
        for card in view.findChildren(MetricCard):
            title = next(lbl.text() for lbl in card.findChildren(QLabel)
                         if lbl.objectName() == "CardLabel")
            if title == "Active time":
                return card.value_label.text()
        self.fail("no Active time card")

    def test_all_still_session_shows_zero_minutes(self) -> None:
        self.db.add(windows(("Still", 12)))
        self.assertEqual(self.active_card(), "0")

    def test_walking_minutes_only(self) -> None:
        # 36 Walking windows (3 min) + 24 Still (2 min) -> "3".
        self.db.add(windows(("Walking", 36), ("Still", 24)))
        self.assertEqual(self.active_card(), "3")

    def test_no_predictions_shows_a_dash(self) -> None:
        self.db.add([])
        self.assertEqual(self.active_card(), dashboard.EMPTY_VALUE)

    def test_only_simulated_sessions_show_a_dash(self) -> None:
        # Handoff 19: the dummy classifier's random Walking/Running isn't
        # real movement, so a range of only simulated sessions has none.
        self.db.add(windows(("Walking", 36)), model_version=DUMMY)
        self.assertEqual(self.active_card(), dashboard.EMPTY_VALUE)


# --- simulated sessions (dummy source, Seed demo session) are left out -----------

DUMMY = "demo-dummy"   # data/seed.py's DUMMY_MODEL_VERSION


class SimulatedSessionsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.db = ActiveTimeDb(self)

    def active(self, **kwargs) -> queries.MetricResult:
        return queries.active_time(path=self.db.path, **kwargs)

    def test_the_dummy_version_is_the_apps(self) -> None:
        from ..data import seed
        self.assertEqual(seed.DUMMY_MODEL_VERSION, DUMMY)

    def test_simulated_walking_is_left_out_of_a_range(self) -> None:
        self.db.add(windows(("Walking", 12)), model_version=DUMMY, ago_ms=20 * MINUTE_MS)
        self.db.add(windows(("Running", 2), ("Still", 6)), ago_ms=10 * MINUTE_MS)
        result = self.active(range_name="last_7_days")
        self.assertEqual((result.value, result.n_sessions, result.simulated), (10.0, 1, False))

    def test_a_range_of_only_simulated_sessions_is_empty(self) -> None:
        self.db.add(windows(("Walking", 12)), model_version=DUMMY)
        self.db.add(windows(("Running", 12)), model_version=DUMMY, ago_ms=20 * MINUTE_MS)
        result = self.active(range_name="last_7_days")
        self.assertTrue(result.empty)
        self.assertIsNone(result.value)

    def test_one_simulated_session_has_no_active_time(self) -> None:
        sid = self.db.add(windows(("Walking", 12)), model_version=DUMMY)
        self.assertTrue(self.active(session_id=sid).empty)


# --- no predictions: summaries and the Ask bar don't crash ----------------------

class NoPredictionsElsewhereTests(unittest.TestCase):
    def test_plain_summary_and_ask_bar_handle_a_session_with_no_predictions(self) -> None:
        active_db = ActiveTimeDb(self)
        sid = active_db.add([])
        plain = stats.format_stats_plain(stats.compute_session_stats(sid, active_db.path))
        self.assertIn("The session lasted 1 minute.", plain)
        for question in ("summarize my last session", "total recorded time today"):
            with self.subTest(question=question):
                answer = pipeline.answer_question(question, conn_or_path=active_db.path)
                self.assertTrue(answer.text)


if __name__ == "__main__":
    unittest.main()
