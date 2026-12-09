"""Tests for handoff 21, Phase A0: two Log report fixes.

Plain-language overview:

1. The movement chart's scales. A still recording used to fill the whole
   chart with normal sensor noise (Test B: 0.70-0.81 g), which looks like
   shaking. Now the "Moving (g)" scale always shows at least 1.0 g and the
   "Turning (°/s)" scale at least 50 °/s, centred on the data; wider data
   is scaled as before. Turning is a size (never negative), so its scale
   never goes below 0.
2. A note for long pauses. A pause of more than 60 s in the movement data
   adds one line under the movement chart: "No readings from M:SS to M:SS
   (the recording was paused)." The chart itself doesn't change.

Both rules are pure functions (fixtures, no database), then checked on
screen and in the saved PNG, which must agree. One test builds a report
from a scratch import to check the pauses are found from the raw times.
Nothing here touches the real database or captures.

    python -m unittest heartwatchapp.tests.test_log_report_axes
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import unittest  # noqa: E402

import numpy as np  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from ..data import log_report  # noqa: E402
from ..data.dump_sessions import HR_CAP_NOTE  # noqa: E402
from ..ui import log_report_view as lrv  # noqa: E402
from .test_capture_import import ImportBase  # noqa: E402
from .test_log_report_view import ViewCase, make_report  # noqa: E402
from .test_ml_v2 import V2StubClassifier  # noqa: E402

PAUSED = "No readings from {} to {} (the recording was paused)."


def report_with(acc=None, gyro=None, gaps=()) -> log_report.LogReport:
    """make_report() with other movement data and/or pauses."""
    rep = make_report()
    t = np.arange(6000) / 100.0
    if acc is not None:
        rep.acc = log_report.plot_series(t, np.resize(np.asarray(acc, dtype=float), len(t)))
    if gyro is not None:
        rep.gyro = log_report.plot_series(t, np.resize(np.asarray(gyro, dtype=float), len(t)))
    rep.gaps = list(gaps)
    return rep


def autoscaled(y) -> tuple[float, float]:
    """The scale matplotlib picks for `y` on its own (what the chart did before)."""
    ax = Figure().add_subplot(111)
    ax.plot(np.arange(len(y)), y)
    return ax.get_ylim()


# ------------------------------------------------------------ pure: scales

class AxisLimitsTest(unittest.TestCase):
    def test_still_data_gets_the_minimum_span_centred_on_it(self):
        lo, hi = lrv.axis_limits([0.70, 0.75, 0.81], (0.69, 0.82), 1.0)
        self.assertAlmostEqual(hi - lo, 1.0)
        self.assertAlmostEqual((lo + hi) / 2, 0.755)

    def test_constant_data(self):
        lo, hi = lrv.axis_limits([0.76] * 5, (0.71, 0.81), 1.0)
        self.assertAlmostEqual(lo, 0.26)
        self.assertAlmostEqual(hi, 1.26)

    def test_wider_data_keeps_the_autoscale(self):
        self.assertEqual(lrv.axis_limits([0.1, 2.8], (-0.04, 2.97), 1.0), (-0.04, 2.97))

    def test_nans_are_ignored(self):
        lo, hi = lrv.axis_limits([0.70, np.nan, 0.80], (0.69, 0.81), 1.0)
        self.assertAlmostEqual((lo + hi) / 2, 0.75)
        self.assertAlmostEqual(hi - lo, 1.0)

    def test_no_data_keeps_the_autoscale(self):
        self.assertEqual(lrv.axis_limits([], (0.0, 1.0), 1.0), (0.0, 1.0))
        self.assertEqual(lrv.axis_limits([np.nan, np.nan], (0.0, 1.0), 1.0), (0.0, 1.0))

    def test_a_floor_moves_a_centred_range_up(self):
        self.assertEqual(lrv.axis_limits([2.0, 6.0], (1.8, 6.2), 50.0, floor=0.0), (0.0, 50.0))

    def test_a_floor_clips_an_autoscaled_bottom(self):
        # Test B's turning data: wider than 50 °/s, autoscaled bottom below 0.
        self.assertEqual(lrv.axis_limits([0.08, 79.45], (-3.89, 83.42), 50.0, floor=0.0),
                         (0.0, 83.42))

    def test_a_floor_leaves_a_range_above_it_alone(self):
        self.assertEqual(lrv.axis_limits([100.0, 120.0], (99.0, 121.0), 50.0, floor=0.0),
                         (85.0, 135.0))


# ------------------------------------------------------------ pure: pauses

class LongGapsTest(unittest.TestCase):
    def test_a_pause_over_60_s(self):
        t = np.concatenate([np.arange(0, 10.01, 0.01), np.arange(593, 600, 0.01)])
        gaps = log_report.long_gaps(t)
        self.assertEqual(len(gaps), 1)
        self.assertAlmostEqual(gaps[0][0], 10.0)
        self.assertAlmostEqual(gaps[0][1], 593.0)

    def test_60_s_or_less_gets_no_note(self):
        for pause in (1.5, 30.0, 60.0):
            with self.subTest(pause=pause):
                self.assertEqual(log_report.long_gaps([0.0, 1.0, 1.0 + pause, 2.0 + pause]), [])

    def test_two_pauses_two_gaps(self):
        self.assertEqual(log_report.long_gaps([0.0, 5.0, 100.0, 105.0, 300.0]),
                         [(5.0, 100.0), (105.0, 300.0)])

    def test_empty_and_single(self):
        self.assertEqual(log_report.long_gaps([]), [])
        self.assertEqual(log_report.long_gaps([3.0]), [])

    def test_the_note_text(self):
        self.assertEqual(log_report.gap_note(10.2, 592.6), PAUSED.format("0:10", "9:53"))

    def test_the_note_rounds_to_the_nearest_second(self):
        self.assertEqual(log_report.gap_note(29.9, 90.0), PAUSED.format("0:30", "1:30"))

    def test_the_note_past_an_hour_keeps_counting_minutes(self):
        self.assertEqual(log_report.gap_note(65.0, 3725.0), PAUSED.format("1:05", "62:05"))

    def test_report_gap_notes(self):
        rep = report_with(gaps=[(5.0, 100.0), (105.0, 300.0)])
        self.assertEqual(rep.gap_notes(), [PAUSED.format("0:05", "1:40"),
                                           PAUSED.format("1:45", "5:00")])
        self.assertEqual(make_report().gap_notes(), [])


# ------------------------------------------------- the chart and the PNG

class MovementScalesTest(ViewCase):
    def limits(self, rep):
        """(movement, turning) y-limits: on screen, then in the PNG."""
        ax, twin = self.view(rep).charts["movement"].axes
        fig = lrv.report_figure(rep, "Session #7")
        return (ax.get_ylim(), twin.get_ylim()), (fig.axes[0].get_ylim(), fig.axes[1].get_ylim())

    def test_a_still_session_shows_at_least_1_g_around_its_data(self):
        rep = report_with(acc=np.linspace(0.70, 0.81, 50))
        (move, _), _ = self.limits(rep)
        self.assertGreaterEqual(move[1] - move[0], 1.0 - 1e-9)
        self.assertLessEqual(move[0], 0.70)
        self.assertGreaterEqual(move[1], 0.81)

    def test_turning_shows_at_least_50_and_never_below_0(self):
        for gyro in (np.linspace(0.1, 6.0, 50), np.linspace(0.08, 79.45, 50)):
            with self.subTest(top=gyro[-1]):
                (_, turn), _ = self.limits(report_with(gyro=gyro))
                self.assertGreaterEqual(turn[1] - turn[0], 50.0 - 1e-9)
                self.assertGreaterEqual(turn[0], 0.0)
                self.assertGreaterEqual(turn[1], gyro[-1])

    def test_wider_movement_is_scaled_as_before(self):
        acc = np.linspace(0.1, 2.8, 50)
        (move, _), _ = self.limits(report_with(acc=acc))
        self.assertEqual(move, autoscaled(acc))

    def test_the_png_uses_the_same_scales(self):
        for rep in (make_report(), report_with(acc=np.linspace(0.1, 2.8, 50)),
                    report_with(gyro=np.linspace(0.08, 79.45, 50))):
            screen, png = self.limits(rep)
            np.testing.assert_allclose(screen, png)


class GapCaptionTest(ViewCase):
    GAPS = [(29.99, 630.0)]                      # make_report(gap=True)'s 600 s pause
    LINE = PAUSED.format("0:30", "10:30")

    def gap_report(self, gaps=GAPS):
        rep = make_report(gap=True)
        rep.gaps = list(gaps)
        return rep

    def test_one_line_per_pause_under_the_movement_chart(self):
        v = self.view(self.gap_report())
        self.assertEqual(v.captions["movement"].text().split("\n"), [lrv.CAPTIONS["movement"], self.LINE])
        self.assertEqual(lrv.movement_caption(self.gap_report()),
                         lrv.CAPTIONS["movement"] + "\n" + self.LINE)

    def test_no_pause_no_line(self):
        self.assertEqual(self.view(make_report()).captions["movement"].text(), lrv.CAPTIONS["movement"])
        self.assertEqual(self.view(make_report(gap=True)).captions["movement"].text(),
                         lrv.CAPTIONS["movement"])           # no long gaps recorded

    def test_the_chart_itself_is_unchanged(self):
        with_note, without = self.view(self.gap_report()), self.view(make_report(gap=True))
        for a, b in zip(with_note.charts["movement"].axes, without.charts["movement"].axes):
            self.assertEqual(a.get_xlim(), b.get_xlim())
            for la, lb in zip(a.get_lines(), b.get_lines()):
                np.testing.assert_array_equal(la.get_xydata(), lb.get_xydata())

    def test_the_png_has_the_same_line(self):
        texts = [t.get_text() for t in lrv.report_figure(self.gap_report(), "Session #7").texts]
        self.assertEqual(texts.count(self.LINE), 1)
        self.assertNotIn(self.LINE, [t.get_text() for t in
                                     lrv.report_figure(make_report(gap=True), "Session #7").texts])

    def test_each_pause_line_adds_its_own_height_to_the_page(self):
        plain = lrv.report_figure(make_report(gap=True), "x").get_size_inches()
        for n in (1, 3):
            with self.subTest(pauses=n):
                rep = self.gap_report([(29.99, 630.0), (700.0, 800.0), (900.0, 1000.0)][:n])
                w, h = lrv.report_figure(rep, "x").get_size_inches()
                self.assertEqual(w, plain[0])
                self.assertAlmostEqual(h - plain[1], n * lrv.GAP_LINE_IN)

    def test_nothing_overlaps_in_the_png(self):
        gaps = [(29.99, 630.0), (700.0, 800.0), (900.0, 1000.0)]
        for n in (0, 1, 3):
            with self.subTest(pauses=n):
                assert_no_overlaps(self, lrv.report_figure(self.gap_report(gaps[:n]), "Session #7"))


class HeartRateScaleTest(ViewCase):
    """A0 follow-up: the heart-rate scale shows at least 20 bpm, centred on
    the data, never below 0, whole-number ticks; screen and PNG agree."""

    def report(self, bpm):
        rep = make_report()
        t = np.arange(len(bpm), dtype=float)
        rep.hr = log_report.plot_series(t, np.asarray(bpm, dtype=float), gap_s=log_report.HR_GAP_S)
        return rep

    def limits(self, rep):
        (ax,) = self.view(rep).charts["hr"].axes
        png = lrv.report_figure(rep, "Session #7").axes[4]
        return ax, png

    def test_test_b_like_heart_rate_gets_20_bpm_with_whole_ticks(self):
        bpm = [63, 64, 65, 66, 65, 64] * 10                # Test B: 63-66 bpm
        ax, png = self.limits(self.report(bpm))
        lo, hi = ax.get_ylim()
        self.assertGreaterEqual(hi - lo, 20.0 - 1e-9)
        self.assertLessEqual(lo, 63)
        self.assertGreaterEqual(hi, 66)
        ticks = [t for t in ax.get_yticks() if lo <= t <= hi]
        self.assertGreater(len(ticks), 1)
        self.assertTrue(all(float(t).is_integer() for t in ticks), ticks)
        np.testing.assert_allclose(png.get_ylim(), (lo, hi))
        np.testing.assert_allclose(png.get_yticks(), ax.get_yticks())

    def test_wide_heart_rate_is_scaled_as_before(self):
        bpm = np.linspace(50, 120, 60)
        ax, png = self.limits(self.report(bpm))
        self.assertEqual(ax.get_ylim(), autoscaled(bpm))
        np.testing.assert_allclose(png.get_ylim(), ax.get_ylim())

    def test_never_below_0(self):
        ax, _ = self.limits(self.report([2, 3, 4] * 10))
        self.assertEqual(ax.get_ylim(), (0.0, 20.0))

    def test_pure_rule(self):
        self.assertEqual(lrv.axis_limits([63, 66], (62.85, 66.15), lrv.HR_MIN_SPAN_BPM, floor=0.0),
                         (54.5, 74.5))


class PngSpacingTest(unittest.TestCase):
    """A0 follow-up: no large blank band between the header and the movement
    chart; the space there matches the space between the other charts."""

    def spaces(self, rep):
        """(header -> movement, movement caption -> model, model caption -> hr), inches."""
        fig = lrv.report_figure(rep, "Session #7")
        FigureCanvasAgg(fig)
        r = fig.canvas.get_renderer()
        dpi = fig.dpi
        ax = [a.get_tightbbox(r) for a in fig.axes]
        move_top = max(ax[0].y1, ax[1].y1)
        model_top = max(ax[2].y1, ax[3].y1)
        texts = [(t.get_text(), t.get_window_extent(r)) for t in fig.texts if t.get_text().strip()]
        above = [b.y0 for _, b in texts if b.y0 > move_top]
        caption = [b.y0 for s, b in texts if model_top < b.y0 < move_top]
        hr_caption = [b.y0 for s, b in texts if ax[4].y1 < b.y0 < min(ax[2].y0, ax[3].y0)]
        return ((min(above) - move_top) / dpi, (min(caption) - model_top) / dpi,
                (min(hr_caption) - ax[4].y1) / dpi)

    def test_the_header_is_as_close_as_the_other_charts(self):
        rep = make_report()
        rep.notes = ["A note above the charts.", "Another note.", HR_CAP_NOTE]
        for r in (make_report(), make_report(kind="legacy"), rep):
            with self.subTest(notes=len(r.notes)):
                header, move_model, model_hr = self.spaces(r)
                self.assertGreater(header, 0.2)
                self.assertLessEqual(header, max(move_model, model_hr) + 0.05)

    def test_notes_push_the_charts_down_instead_of_overlapping(self):
        rep = make_report()
        rep.notes = [f"Note {i}: something worth knowing about this session." for i in range(6)]
        assert_no_overlaps(self, lrv.report_figure(rep, "Session #7"))


def assert_no_overlaps(case: unittest.TestCase, fig: Figure) -> None:
    """No text overlaps another text or a chart, and no two charts overlap.
    A chart is its axes with their tick labels and legend: movement (the
    axes and its twin), the model strip with its confidence axes, heart rate."""
    FigureCanvasAgg(fig)
    r = fig.canvas.get_renderer()
    texts = [(t.get_text()[:40], t.get_window_extent(r)) for t in fig.texts if t.get_text().strip()]
    ax = [a.get_tightbbox(r) for a in fig.axes]
    union = type(ax[0]).union
    charts = [("movement", union([ax[0], ax[1]])), ("model", union([ax[2], ax[3]])), ("hr", ax[4])]
    boxes = texts + charts
    for i, (name_a, a) in enumerate(boxes):
        for name_b, b in boxes[i + 1:]:
            case.assertFalse(a.overlaps(b), f"{name_a!r} overlaps {name_b!r}")


# -------------------------------------------- pauses found by build_report

class BuildReportGapsTest(ImportBase):
    """ImportBase's source: readings 0-29.9 s, then nothing until 90.0 s
    (a 60.1 s pause) -- just over the 60 s rule."""

    def test_the_pause_is_found_from_the_raw_times(self):
        sid = self.do_import(classifier=V2StubClassifier(["Walking"])).session_id
        rep = log_report.build_report(sid, db_path=self.db_path, captures_dir=self.captures,
                                      repo_root=self.root)
        self.assertEqual(len(rep.gaps), 1)
        np.testing.assert_allclose(rep.gaps[0], (29.9, 90.0))
        self.assertEqual(rep.gap_notes(), [PAUSED.format("0:30", "1:30")])


if __name__ == "__main__":
    unittest.main()
