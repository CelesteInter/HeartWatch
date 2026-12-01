"""Tests for handoff 15, Phase A2: the v2 model's "Still" class outside the
import view -- its color, the summary checker, and the Ask bar.

Plain-language overview: the v2 model labels Sitting and Standing as one
class, Still. Imported sessions store that label as it is (never remapped),
so the rest of the app has to understand it: the UI gives it its own color
instead of the grey used for "unknown"; the AI-summary checker must not
mistake the everyday word "still" ("your heart rate was still steady") for
a claim about the Still activity, but must keep catching a wrong number of
Still minutes; and the Ask bar answers "how long was I still" from Still
predictions. A stand/sit question over sessions that only have Still gets
one line explaining why.

Each test fails on the code before this change, except the one marked as a
regression guard (it passes before and after).

    python -m unittest heartwatchapp.tests.test_still_support
"""

from __future__ import annotations

import os
import unittest

from ..ask import pipeline, vocab
from ..data.queries import MetricRequest
from ..llm import validate
from .test_ask_pipeline import NOW_DT
from .test_queries import FixtureDb, oct_midnight
from .test_validate import RICH_STATS

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# A session with 2 minutes Still and 3 minutes 10 seconds Walking.
STILL_STATS = {**RICH_STATS, "activity_seconds": {"Walking": 190.0, "Still": 120.0},
               "peak_hr_activity": "Walking"}


class StillColorTest(unittest.TestCase):
    def test_still_has_its_own_color_and_display_name(self):
        from ..ui.theme import ACTIVITY_DISPLAY_NAMES, Theme

        for mode in ("light", "dark"):
            with self.subTest(mode=mode):
                theme = Theme(mode=mode)
                still = theme.activity_color("Still")
                self.assertNotEqual(still, theme.c("text_muted"))        # not "unknown" grey
                self.assertNotIn(still, [theme.activity_color(a) for a in
                                         ("Sitting", "Walking", "Standing", "Running")])
        self.assertEqual(ACTIVITY_DISPLAY_NAMES["Still"], "Still (sitting or standing)")


class StillValidatorTest(unittest.TestCase):
    def test_the_adverb_still_is_not_a_still_claim(self):
        # 3 minutes 10 seconds is Walking's time. If "still" here counted as
        # naming Still, the sentence would pair Walking's numbers with Still.
        for text in ("Your heart rate was still steady after 3 minutes 10 seconds.",
                     "Still, your heart rate stayed level for 3 minutes 10 seconds."):
            with self.subTest(text=text):
                self.assertIsNone(validate._check_label_pairing(text, STILL_STATS))

    def test_a_wrong_number_of_still_minutes_is_still_rejected(self):
        # Regression guard: rejected before and after the change.
        for text in ("You were still for 9 minutes.", "Time Still: 3 minutes 10 seconds."):
            with self.subTest(text=text):
                problem = validate._check_label_pairing(text, STILL_STATS)
                self.assertIsNotNone(problem)
                self.assertIn("Still", problem)
        self.assertIsNone(validate._check_label_pairing("You were still for 2 minutes.",
                                                        STILL_STATS))


class StillAskTest(unittest.TestCase):
    """One finished session today, 15 s, all Still: windows ending at 5,
    10 and 15 s."""

    def setUp(self):
        self.fixture = FixtureDb(self)
        start = oct_midnight(8) + 3_600_000
        self.fixture.add(start, start + 15_000, hr=[(0, 70), (5000, 72)],
                         predictions=[(5000, "Still"), (10000, "Still"), (15000, "Still")],
                         model_version="har-cnn-v2-magnitude")

    def ask(self, question):
        return pipeline.answer_question(question, conn_or_path=self.fixture.path, now=NOW_DT,
                                        mode="rules")

    def test_metric_request_accepts_still(self):
        MetricRequest("time_in_activity", "Still", "today").validate()
        with self.assertRaises(ValueError):
            MetricRequest("time_in_activity", "Lying", "today").validate()

    def test_how_long_was_i_still(self):
        answer = self.ask("how long was I still today")
        self.assertEqual(answer.request, MetricRequest("time_in_activity", "Still", "today"))
        self.assertEqual(answer.text, "You were still for 15 seconds today, in one session.")

    def test_synonyms(self):
        self.assertEqual(set(vocab.ACTIVITY_SYNONYMS["Still"]), {"still", "stationary", "not moving"})
        self.assertNotIn("resting", [w for ws in vocab.ACTIVITY_SYNONYMS.values() for w in ws])
        for q in ("how long was I stationary today", "how long was I not moving today"):
            with self.subTest(q=q):
                self.assertEqual(self.ask(q).request.activity, "Still")

    def test_resting_heart_rate_is_not_still(self):
        answer = self.ask("average resting heart rate today")
        self.assertIsNone(answer.request.activity if answer.request else None)

    def test_stand_question_over_still_only_sessions_explains_why(self):
        answer = self.ask("how long did I stand today")
        self.assertIn("You didn't spend any time standing today.", answer.text)
        self.assertIn(pipeline.STILL_NOTE, answer.text)
        walk = self.ask("how long did I walk today")
        self.assertNotIn(pipeline.STILL_NOTE, walk.text)


if __name__ == "__main__":
    unittest.main()
