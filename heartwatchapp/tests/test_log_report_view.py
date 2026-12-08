"""Tests for handoff 20, Phase B: the Log report in the session detail dialog.

Plain-language overview: the dialog has two tabs, "Summary" and "Log
report". The Log report (ui/log_report_view.py) shows data/log_report.py's
header, then three charts on one time axis -- movement (acceleration and
gyro magnitude), the model's Still/Walking strip with its confidence
under it, and heart rate (with the 75 bpm note on watch-dump sessions) --
each with a plain caption. "Save report" writes one PNG of the header and
charts, always in light colours, never inside the captures folder.

Synthetic reports for the drawing; real imports (stub model, scratch repo,
scratch database) for the dialog. PNGs go to temp folders only.

    python -m unittest heartwatchapp.tests.test_log_report_view
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import datetime  # noqa: E402
import re  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from pathlib import Path  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QScrollArea  # noqa: E402

from ..data import db, log_report  # noqa: E402
from ..data.dump_sessions import HR_CAP_NOTE  # noqa: E402
from ..ui import log_report_view as lrv  # noqa: E402
from ..ui.theme import Theme  # noqa: E402
from ..ui.widgets import Card  # noqa: E402
from .test_capture_import import ImportBase  # noqa: E402
from .test_log_dump import BOOT, DumpImportBase, dump_lines  # noqa: E402
from .test_log_report import LOST, drop_lines, still_log, walking_log  # noqa: E402
from .test_ml_v2 import V2StubClassifier  # noqa: E402

G_VALUE = re.compile(r"\d(?:\.\d+)?\s*g\b")       # "1 g", "0.76 g": never in a caption
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def make_report(kind="dump", windows=("Still",) * 10, gap=False) -> log_report.LogReport:
    """A report like Test B's (6,000 readings over 59.99 s), or a legacy one
    with "—"s. gap: a 600 s pause after 30 s."""
    t = np.arange(6000) / 100.0
    if gap:
        t = np.concatenate([t[:3000], t[3000:] + 600])
    hr_t = np.arange(0, int(t[-1]) + 1, 1.0)
    if gap:
        hr_t = hr_t[(hr_t < 30) | (hr_t >= 630)]
    rep = log_report.LogReport(session_id=7, kind=kind, started_at=1_700_000_000_000,
                               duration_s=float(t[-1]), readings=len(t))
    if kind == "dump":
        rep.log_numbers, rep.lost_lines, rep.rate_hz = len(t) + 3, 3, 100.2000667
        rep.hr_percent, rep.hr_basis = 98.9, "readings"
        rep.warnings = ["3 lines were lost over USB"]
        rep.notes = [HR_CAP_NOTE]
    rep.acc = log_report.plot_series(t, 0.76 + 0.004 * np.sin(t))
    rep.gyro = log_report.plot_series(t, 3.9 + np.cos(t))
    rep.hr = log_report.plot_series(hr_t, 64 + 0 * hr_t)
    rep.window_end_s = 10.0 + 5.0 * np.arange(len(windows))
    rep.window_start_s = rep.window_end_s - 5.0
    rep.window_labels = list(windows)
    rep.window_confidence = np.linspace(0.6, 0.95, len(windows))
    return rep


def label_texts(widget) -> list[str]:
    return [lbl.text() for lbl in widget.findChildren(QLabel)]


def in_a_card(widget) -> bool:
    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, Card):
            return True
        parent = parent.parentWidget()
    return False


class ViewCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.captures = self.dir / "repo" / "captures"
        self.captures.mkdir(parents=True)

    def view(self, report=None, theme="dark") -> lrv.LogReportView:
        v = lrv.LogReportView(report or make_report(), Theme(theme), title="Session #7",
                              captures_dir=self.captures)
        self.addCleanup(v.deleteLater)
        return v


# ------------------------------------------------------------------ view

class LogReportViewTest(ViewCase):
    def test_header(self):
        texts = label_texts(self.view())
        for want in ("59.99 s", "6,000 readings · 3 lost over USB", "100.20 Hz",
                     "Heart rate in 98.9% of readings", "3 lines were lost over USB"):
            self.assertIn(want, texts)

    def test_header_rows_match_the_report(self):
        rep = make_report()
        self.assertEqual(lrv.header_rows(rep), [
            ("Duration", rep.field("duration")), ("Readings", rep.readings_line()),
            ("Rate assumed", rep.field("rate")), ("Heart rate", rep.field("hr")),
            ("Warnings", rep.field("warnings"))])

    def test_three_charts_on_one_time_axis(self):
        v = self.view()
        self.assertEqual(list(v.charts), ["movement", "model", "hr"])
        limits = {tuple(np.round(ax.get_xlim(), 6)) for chart in v.charts.values() for ax in chart.axes}
        self.assertEqual(len(limits), 1, limits)
        lo, hi = limits.pop()
        self.assertEqual(lo, 0)
        self.assertGreaterEqual(hi, make_report().duration_s)

    def test_movement_draws_acc_and_gyro(self):
        ax, twin = self.view().charts["movement"].axes
        np.testing.assert_allclose(ax.lines[0].get_ydata(), make_report().acc[1])
        np.testing.assert_allclose(twin.lines[0].get_ydata(), make_report().gyro[1])

    def test_acceleration_is_drawn_over_the_gyro(self):
        # Seen in the walking screenshot: the gyro line hid the walking wave.
        ax, twin = self.view().charts["movement"].axes
        self.assertGreater(ax.get_zorder(), twin.get_zorder())
        self.assertFalse(ax.patch.get_visible())            # the gyro still shows through
        self.assertLess(twin.lines[0].get_alpha(), 1.0)

    def test_time_ticks_fall_on_round_steps(self):
        # 15:29 min used to get ticks at 3:20, 6:40, ...
        rep = make_report()
        rep.duration_s = 929.1
        v = self.view(rep)
        for chart in v.charts.values():
            ticks = [t for t in chart.axes[-1].get_xticks() if 0 <= t <= 929.1]
            steps = set(np.round(np.diff(ticks), 6))
            self.assertEqual(len(steps), 1, ticks)
            self.assertIn(steps.pop(), lrv.TICK_STEPS_S)
            self.assertLessEqual(len(ticks), 9)

    def test_save_button_uses_the_apps_button_style(self):
        self.assertEqual(self.view().save_button.objectName(), "GhostButton")

    def test_model_strip_in_theme_colours_with_confidence_under_it(self):
        for mode in ("dark", "light"):
            with self.subTest(mode=mode):
                rep = make_report(windows=("Still",) * 6 + ("Walking",) * 4)
                strip, conf = self.view(rep, mode).charts["model"].axes
                colours = {to_hex(c.get_facecolor()[0]) for c in strip.collections}
                theme = Theme(mode)
                self.assertEqual(colours, {theme.activity_color("Still"), theme.activity_color("Walking")})
                self.assertIn(theme.c("still"), colours)          # Still is violet
                ys = np.round(np.concatenate([ln.get_ydata() for ln in conf.lines]), 6)
                for c in rep.window_confidence:
                    self.assertIn(round(float(c), 6), ys)
                self.assertEqual(tuple(conf.get_ylim()), (0.0, 1.0))

    def test_captions_are_plain_and_name_no_g_value(self):
        v = self.view()
        self.assertEqual(list(v.captions), ["movement", "model", "hr"])
        for name, label in v.captions.items():
            with self.subTest(name=name):
                self.assertTrue(label.wordWrap())
                self.assertIsNone(G_VALUE.search(label.text()), label.text())
                self.assertTrue(in_a_card(label))
        self.assertIn("flat line", v.captions["movement"].text())
        self.assertIn("steady wave", v.captions["movement"].text())

    def test_hr_note_once_on_a_dump_session(self):
        v = self.view()
        notes = [lbl for lbl in v.findChildren(QLabel) if HR_CAP_NOTE in lbl.text()]
        self.assertEqual(len(notes), 1)
        self.assertIs(notes[0], v.hr_note)
        self.assertEqual(notes[0].objectName(), "Muted")
        self.assertTrue(in_a_card(notes[0]))

    def test_no_hr_note_on_a_legacy_session(self):
        v = self.view(make_report("legacy"))
        self.assertIsNone(v.hr_note)
        self.assertFalse(any(HR_CAP_NOTE in t for t in label_texts(v)))

    def test_dashes_dont_crash(self):
        texts = label_texts(self.view(make_report("legacy")))
        self.assertIn("6,000 readings · lost over USB: —", texts)
        self.assertGreaterEqual(texts.count("—"), 3)          # rate, heart rate, warnings

    def test_an_empty_session_draws_empty_charts(self):
        rep = log_report.LogReport(session_id=3, kind="other", started_at=0, duration_s=None,
                                   readings=0)
        v = self.view(rep)
        self.assertEqual(list(v.charts), ["movement", "model", "hr"])
        shown = [t.get_text() for chart in v.charts.values() for ax in chart.axes for t in ax.texts]
        for want in ("No movement data", "No model windows", "No heart-rate data"):
            self.assertIn(want, shown)

    def test_heart_rate_line_breaks_at_a_pause(self):
        (ax,) = self.view(make_report(gap=True)).charts["hr"].axes
        y = np.concatenate([ln.get_ydata() for ln in ax.lines])
        self.assertEqual(int(np.isnan(y).sum()), 1)

    def test_readable_in_both_themes(self):
        for mode in ("dark", "light"):
            with self.subTest(mode=mode):
                theme = Theme(mode)
                v = self.view(theme=mode)
                for name, chart in v.charts.items():
                    for ax in chart.axes:
                        for tick in ax.get_xticklabels() + ax.get_yticklabels():
                            self.assertEqual(to_hex(tick.get_color()), theme.c("text_muted"), name)
                    self.assertEqual(chart.fig.patch.get_alpha(), 0.0)   # the card shows through
                for lbl in [*v.captions.values(), v.hr_note]:
                    self.assertEqual(lbl.objectName(), "Muted")
                    self.assertTrue(in_a_card(lbl))


# ------------------------------------------------------------ save report

class SaveReportTest(ViewCase):
    def save(self, v, chosen):
        """Click Save report with the dialog answering `chosen` (None = Cancel);
        returns the path the dialog was opened with."""
        reports = self.dir / "reports"
        with mock.patch.object(lrv, "default_reports_dir", return_value=reports), \
                mock.patch.object(lrv.QFileDialog, "getSaveFileName",
                                  return_value=(str(chosen) if chosen else "", "")) as dialog:
            v.save_button.click()
        return Path(dialog.call_args.args[2])

    def files(self):
        return sorted(p for p in self.dir.rglob("*") if p.is_file())

    def test_saves_a_png(self):
        v = self.view()
        out = self.dir / "out" / "report.png"
        out.parent.mkdir()
        offered = self.save(v, out)
        data = out.read_bytes()
        self.assertTrue(data.startswith(PNG_MAGIC))
        self.assertGreater(len(data), 10_000)
        self.assertEqual(v.save_status.text(), f"Saved {out}")
        self.assertEqual(offered.parent, self.dir / "reports")
        self.assertTrue(offered.parent.is_dir())
        self.assertRegex(offered.name, r"^session-7-log-report-\d{8}-\d{4}\.png$")

    def test_adds_the_png_extension(self):
        self.save(self.view(), self.dir / "report")
        self.assertTrue((self.dir / "report.png").read_bytes().startswith(PNG_MAGIC))

    def test_cancel_writes_nothing(self):
        v = self.view()
        before = self.files()
        self.save(v, None)
        self.assertEqual(self.files(), before)
        self.assertEqual(v.save_status.text(), "")

    def test_refuses_the_captures_folder(self):
        v = self.view()
        (self.captures / "sub").mkdir()
        for target in (self.captures / "r.png", self.captures / "sub" / "r.png"):
            with self.subTest(target=target):
                self.save(v, target)
                self.assertFalse(target.exists())
                self.assertIn("captures folder", v.save_status.text())

    def test_the_default_name(self):
        when = datetime.datetime(2026, 12, 4, 15, 7)
        with mock.patch.object(lrv, "default_reports_dir", return_value=self.dir / "r"):
            self.assertEqual(lrv.default_report_path(12, when),
                             self.dir / "r" / "session-12-log-report-20261204-1507.png")

    def test_the_default_folder(self):
        with mock.patch.object(Path, "home", return_value=self.dir):
            self.assertEqual(lrv.default_reports_dir(), self.dir / "Documents" / "HeartWatch reports")

    def test_the_png_is_always_light_and_has_the_header(self):
        rep = make_report()
        fig = lrv.report_figure(rep, "Session #7")
        light = Theme("light")
        self.assertEqual(to_hex(fig.get_facecolor()), "#ffffff")
        texts = [t.get_text() for t in fig.texts]
        for want in ("Session #7 · Log report", rep.readings_line(), "100.20 Hz",
                     "Heart rate in 98.9% of readings", HR_CAP_NOTE, *lrv.CAPTIONS.values()):
            self.assertTrue(any(want in t for t in texts), want)
        self.assertTrue(all(to_hex(t.get_color()) in (light.c("text"), light.c("text_muted"))
                            for t in fig.texts))
        strip_colours = {to_hex(c.get_facecolor()[0]) for ax in fig.axes for c in ax.collections
                         if len(c.get_facecolor())}
        self.assertIn(light.c("still"), strip_colours)

    def test_save_report_png_refuses_inside_captures(self):
        with self.assertRaises(ValueError):
            lrv.save_report_png(make_report(), self.captures / "x.png", title="t",
                                captures_dir=self.captures)
        self.assertFalse((self.captures / "x.png").exists())


# ------------------------------------------------------------ the dialog

class DialogCase(DumpImportBase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        super().setUp()
        from ..ml import dump_import

        lines = drop_lines(BOOT + dump_lines([still_log(), walking_log()], end_last=False), LOST)
        path = dump_import.save_raw_dump(lines, self.finished, captures_dir=self.captures,
                                         repo_root=self.root)
        out = self.import_dump(path, self.requests(path, [1, 2]), classifier=V2StubClassifier(["Still"]))
        self.sid = out[0].result.session_id
        patcher = mock.patch.object(db, "DB_PATH", self.db_path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def dialog(self, theme="dark"):
        from ..ui.sessions import SessionDetailDialog

        d = SessionDetailDialog(self.sid, Theme(theme), None,
                                report_kwargs=dict(db_path=self.db_path, captures_dir=self.captures,
                                                   repo_root=self.root))
        self.addCleanup(d.deleteLater)
        return d


class SessionDialogTest(DialogCase):
    def test_two_tabs_and_size(self):
        d = self.dialog()
        self.assertEqual([d.tabs.tabText(i) for i in range(d.tabs.count())], ["Summary", "Log report"])
        self.assertGreaterEqual(d.width(), 900)
        self.assertGreaterEqual(d.height(), 760)

    def test_the_log_report_is_built_when_its_tab_opens(self):
        d = self.dialog()
        self.assertEqual(d.findChildren(lrv.LogReportView), [])
        d.tabs.setCurrentIndex(1)
        (view,) = d.findChildren(lrv.LogReportView)
        scroll = view.parentWidget()
        while scroll is not None and not isinstance(scroll, QScrollArea):
            scroll = scroll.parentWidget()
        self.assertIsNotNone(scroll, "the Log report must scroll")
        d.tabs.setCurrentIndex(0)
        d.tabs.setCurrentIndex(1)
        self.assertEqual(len(d.findChildren(lrv.LogReportView)), 1)   # built once

    def test_one_heart_rate_chart_in_the_dialog(self):
        from ..ui.charts import _CanvasHost

        d = self.dialog()
        self.assertEqual(d.tabs.widget(0).findChildren(_CanvasHost), [])   # none in Summary
        d.tabs.setCurrentIndex(1)
        (view,) = d.findChildren(lrv.LogReportView)
        self.assertEqual(len(d.findChildren(_CanvasHost)), 3)
        self.assertIn("hr", view.charts)

    def test_the_dump_sessions_log_report(self):
        d = self.dialog()
        d.tabs.setCurrentIndex(1)
        texts = label_texts(d)
        n = len(still_log()[0])
        self.assertIn(f"{n - len(LOST):,} readings · 3 lost over USB", texts)
        self.assertIn("3 lines were lost over USB", texts)
        self.assertEqual(sum(HR_CAP_NOTE in t for t in label_texts(d.tabs.widget(1))), 1)

    def test_a_report_that_cant_be_built_shows_why(self):
        d = self.dialog()
        with mock.patch.object(log_report, "build_report", side_effect=LookupError("no session 5")):
            d.tabs.setCurrentIndex(1)
        self.assertEqual(d.findChildren(lrv.LogReportView), [])
        self.assertTrue(any("no session 5" in t for t in label_texts(d.tabs.widget(1))))


class LegacyDialogTest(ImportBase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_a_legacy_sessions_log_report(self):
        from ..ui.sessions import SessionDetailDialog

        sid = self.do_import(classifier=V2StubClassifier(["Still"])).session_id
        with mock.patch.object(db, "DB_PATH", self.db_path):
            d = SessionDetailDialog(sid, Theme("light"), None,
                                    report_kwargs=dict(db_path=self.db_path, captures_dir=self.captures,
                                                       repo_root=self.root))
            self.addCleanup(d.deleteLater)
            d.tabs.setCurrentIndex(1)
        texts = label_texts(d.tabs.widget(1))
        self.assertIn("600 readings · lost over USB: —", texts)
        self.assertFalse(any(HR_CAP_NOTE in t for t in texts))


if __name__ == "__main__":
    unittest.main()
