"""The Log report: what one session's logged data is doing (handoff 20).

Plain-language overview: shown in the session detail dialog's "Log
report" tab. At the top, data/log_report.py's header in plain words
(duration, readings and lines lost over USB, the rate assumed, how much
of the log has a heart rate, warnings) and any notes. Then three charts
on one time axis (m:ss from the session's start), each with a short
caption under it:

1. Movement: how hard the watch is moving (acceleration magnitude, solid)
   and how fast it is turning (gyro magnitude, dashed, its own scale on
   the right). The accelerometer isn't calibrated, so no caption names a
   g value -- only the shape matters: flat = still, a steady wave =
   walking. So that normal sensor noise on a still watch doesn't fill the
   chart and look like shaking (handoff 21), the movement scale always
   shows at least MOVEMENT_MIN_SPAN_G and the turning scale at least
   TURNING_MIN_SPAN_DPS, centred on the data (wider data is scaled as
   before); turning is a size, so its scale never goes below 0. A pause
   of more than a minute adds one "No readings from ..." line under it.
2. The model: the Still/Walking strip (ui/charts.py's draw_timeline, the
   same drawing as Import & review's timeline, activity colours from the
   theme) and, under it, how sure the model was about each window (0-1).
3. Heart rate, one value a second, with the 75 bpm note on watch-dump
   sessions.

"Save report" writes one PNG of the header and the charts (report_figure),
always in the light theme's colours so it reads well outside the app. It
offers ~/Documents/HeartWatch reports/session-<id>-log-report-
<YYYYMMDD-HHMM>.png and refuses any path inside the captures folder.
"""

from __future__ import annotations

import datetime
import logging
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator
from PySide6.QtWidgets import (QFileDialog, QGridLayout, QHBoxLayout, QLabel, QPushButton,
                               QVBoxLayout, QWidget)

from .. import config
from ..data import log_report
from ..data.dump_sessions import HR_CAP_NOTE
from ..ml import spec
from ..ml.capture_analysis import merge_segments
from .charts import _CanvasHost, _mmss, draw_timeline
from .theme import Theme
from .widgets import Card, heading, muted

logger = logging.getLogger("heartwatch.report")

# One plain caption under each chart. Never a g value: the accelerometer
# isn't calibrated, so the level of a still watch's line varies.
CAPTIONS = {
    "movement": ("How hard the watch is moving (solid line, left scale) and how fast it is "
                 "turning (dashed line, right scale). A flat line means still; a steady wave "
                 "means walking."),
    "model": ("What the model decided for each 5-second window (the coloured strip), and how "
              "sure it was (the line under it: higher is surer). Empty space means no window "
              "there, e.g. the first and last 5 seconds."),
    "hr": "Heart rate, about one reading a second. A break in the line is a time with no reading.",
}
EMPTY_TEXT = {"movement": "No movement data", "model": "No model windows",
              "hr": "No heart-rate data"}

# The movement chart's scales never show less than this (see axis_limits).
MOVEMENT_MIN_SPAN_G = 1.0
TURNING_MIN_SPAN_DPS = 50.0
# ... nor the heart-rate scale (whole-number ticks only).
HR_MIN_SPAN_BPM = 20.0

# Time ticks fall on one of these steps (seconds), at most MAX_TICKS of them.
TICK_STEPS_S = (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200)
MAX_TICKS = 8
# Same left/right margins for every chart, so their time axes line up.
MARGINS = dict(left=0.08, right=0.92)
SAVE_DPI = 150
PAGE_IN = (8.5, 11.0)     # the page the PNG's positions are designed on (inches)
HEADER_TOP, HEADER_STEP = 0.93, 0.021   # first header row, and each row/note after it
MOVEMENT_TOP = 0.77      # the movement chart's top, on the designed page
HEADER_TO_CHART_IN = 0.54   # last header/note line to the movement chart's top (inches)
GAP_LINE_IN = 0.17        # each pause line adds this much height (inches)
GAP_FIRST_IN = 0.08       # the first pause line's top, below the movement caption's baseline
REFUSED_TEXT = ("Not saved: a report can't go inside the captures folder ({folder}). "
                "Choose another folder.")


def header_rows(report: log_report.LogReport) -> list[tuple[str, str]]:
    """(label, value) shown at the top of the report and of its PNG."""
    return [("Duration", report.field("duration")),
            ("Readings", report.readings_line()),
            ("Rate assumed", report.field("rate")),
            ("Heart rate", report.field("hr")),
            ("Warnings", report.field("warnings"))]


def movement_caption(report: log_report.LogReport) -> str:
    """The movement chart's caption, then one line per long pause."""
    return "\n".join([CAPTIONS["movement"], *report.gap_notes()])


def axis_limits(y, autoscaled: tuple[float, float], min_span: float,
                floor: float | None = None) -> tuple[float, float]:
    """A chart scale that shows at least `min_span`: if the data in `y`
    (NaNs ignored) spans less, `min_span` centred on the data's middle;
    otherwise `autoscaled` (the scale matplotlib picked). With `floor`, the
    bottom never goes below it: a centred scale moves up, an autoscaled
    bottom is cut there. No data: `autoscaled`, unchanged."""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    lo, hi = float(autoscaled[0]), float(autoscaled[1])
    if not len(y):
        return lo, hi
    d_lo, d_hi = float(y.min()), float(y.max())
    if d_hi - d_lo < min_span:
        mid = (d_lo + d_hi) / 2
        lo, hi = mid - min_span / 2, mid + min_span / 2
        if floor is not None and lo < floor:
            lo, hi = floor, floor + min_span
    elif floor is not None and lo < floor:
        lo = floor
    return lo, hi


# ------------------------------------------------------------- drawing

def x_limits(report: log_report.LogReport) -> tuple[float, float]:
    """One time range for every chart: from 0 to the end of the session
    (or of its last point, if later)."""
    ends = [report.duration_s or 0.0]
    for x in (report.acc[0], report.gyro[0], report.hr[0], report.window_end_s):
        x = np.asarray(x, dtype=float)
        if len(x) and np.isfinite(x).any():
            ends.append(float(np.nanmax(x)))
    hi = max(ends)
    return 0.0, hi if hi > 0 else 1.0


def _style(ax, theme: Theme) -> None:
    muted_c, border = theme.c("text_muted"), theme.c("border")
    ax.set_facecolor("none")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(border)
    ax.tick_params(colors=muted_c, labelsize=8)
    ax.grid(True, color=border, linewidth=0.5, alpha=0.5)
    ax.xaxis.set_major_formatter(FuncFormatter(_mmss))


def _empty(ax, theme: Theme, text: str) -> None:
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center",
            color=theme.c("text_muted"), fontsize=9)


def _ylabel(ax, theme: Theme, text: str) -> None:
    ax.set_ylabel(text, color=theme.c("text_muted"), fontsize=8)


def draw_movement(ax, report: log_report.LogReport, theme: Theme):
    """Acceleration magnitude on `ax`, gyro magnitude on a twin axis
    (returned)."""
    _style(ax, theme)
    twin = ax.twinx()
    twin.set_facecolor("none")
    for spine in ("top", "left"):
        twin.spines[spine].set_visible(False)
    twin.spines["right"].set_color(theme.c("border"))
    twin.tick_params(colors=theme.c("text_muted"), labelsize=8)
    (tx, ty), (gx, gy) = report.acc, report.gyro
    if len(tx):
        ax.plot(tx, ty, color=theme.c("accent"), linewidth=0.8)
        _ylabel(ax, theme, "Moving (g)")
        ax.set_ylim(*axis_limits(ty, ax.get_ylim(), MOVEMENT_MIN_SPAN_G))
    if len(gx):
        twin.plot(gx, gy, color=theme.c("warning"), linewidth=0.8, linestyle="--", alpha=0.6)
        _ylabel(twin, theme, "Turning (°/s)")
        twin.set_ylim(*axis_limits(gy, twin.get_ylim(), TURNING_MIN_SPAN_DPS, floor=0.0))
    if not len(tx) and not len(gx):
        _empty(ax, theme, EMPTY_TEXT["movement"])
        twin.set_yticks([])
    # Acceleration (what the caption asks people to look at) over the
    # gyro; its background off so the gyro still shows through.
    ax.set_zorder(twin.get_zorder() + 1)
    ax.patch.set_visible(False)
    return twin


def draw_model(strip, conf, report: log_report.LogReport, theme: Theme) -> None:
    """The Still/Walking strip on `strip`, each window's confidence on `conf`."""
    def to_ms(s) -> int:
        return int(round(float(s) * 1000))

    segments = merge_segments([(to_ms(a), to_ms(b), label) for a, b, label in
                               zip(report.window_start_s, report.window_end_s, report.window_labels)])
    bars = draw_timeline(strip, theme, segments)
    strip.tick_params(labelbottom=False)
    _style(conf, theme)
    conf.set_ylim(0.0, 1.0)
    conf.set_yticks([0, 0.5, 1])
    _ylabel(conf, theme, "How sure")
    if bars:
        strip.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=len(bars), frameon=False,
                     fontsize=8, labelcolor=theme.c("text_muted"), borderaxespad=0.2)
        mids = (np.asarray(report.window_start_s) + np.asarray(report.window_end_s)) / 2
        window_s = spec.WINDOW_MS / 1000
        x, y = log_report.plot_series(mids, report.window_confidence, gap_s=1.5 * window_s)
        conf.plot(x, y, color=theme.c("text"), linewidth=1.0, marker="o", markersize=2.5)
    else:
        _empty(conf, theme, EMPTY_TEXT["model"])


def draw_hr(ax, report: log_report.LogReport, theme: Theme) -> None:
    _style(ax, theme)
    x, y = report.hr
    if len(x):
        ax.plot(x, y, color=theme.c("danger"), linewidth=1.4)
        _ylabel(ax, theme, "bpm")
        ax.set_ylim(*axis_limits(y, ax.get_ylim(), HR_MIN_SPAN_BPM, floor=0.0))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    else:
        _empty(ax, theme, EMPTY_TEXT["hr"])


def tick_step(span_s: float) -> float:
    """The smallest TICK_STEPS_S step that gives at most MAX_TICKS ticks."""
    for step in TICK_STEPS_S:
        if span_s / step <= MAX_TICKS:
            return step
    return TICK_STEPS_S[-1]


def _set_x(axes, report) -> None:
    lo, hi = x_limits(report)
    step = tick_step(hi - lo)
    for ax in axes:
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(MultipleLocator(step))


# ---------------------------------------------------------------- PNG

def default_reports_dir() -> Path:
    return Path.home() / "Documents" / "HeartWatch reports"


def default_report_path(session_id: int, now: datetime.datetime | None = None) -> Path:
    now = now or datetime.datetime.now()
    return default_reports_dir() / f"session-{session_id}-log-report-{now:%Y%m%d-%H%M}.png"


def inside_captures(path: str | Path, captures_dir: str | Path | None = None) -> bool:
    """True if `path` is the captures folder or anywhere inside it.
    `captures_dir` defaults to config.captures_dir()."""
    try:
        folder = Path(captures_dir) if captures_dir is not None else config.captures_dir()
    except ValueError:                      # misconfigured: nothing can be inside it
        return False
    folder = folder.expanduser().resolve()
    path = Path(path).expanduser().resolve()
    return path == folder or folder in path.parents


def report_figure(report: log_report.LogReport, title: str) -> Figure:
    """The whole report as one figure: title, header, notes, the three
    charts and their captions, in the light theme's colours on white."""
    theme = Theme("light")
    text_c, muted_c = theme.c("text"), theme.c("text_muted")
    # Positions are designed as fractions of a PAGE_IN page, then placed in
    # three parts, top to bottom: the title, header rows and notes keep
    # their distance from the top; the movement chart starts
    # HEADER_TO_CHART_IN under the last of those lines (so more notes push
    # it down instead of overlapping it), with its caption and one line per
    # long pause under it; everything from the model chart down keeps its
    # distance from the bottom. The page is as tall as those parts need.
    gap_lines = report.gap_notes()
    notes = [note for note in report.notes if note != HR_CAP_NOTE]
    page_w, page_h = PAGE_IN
    n_lines = len(header_rows(report)) + len(notes)
    last_line_in = (1.0 - (HEADER_TOP - (n_lines - 1) * HEADER_STEP)) * page_h
    band = len(gap_lines) * GAP_LINE_IN
    height = last_line_in + HEADER_TO_CHART_IN + MOVEMENT_TOP * page_h + band
    scale = page_h / height

    def top(f: float) -> float:          # the title, header rows and notes
        return 1.0 - (1.0 - f) * scale

    def mid(f: float) -> float:          # the movement chart and its caption
        return (f * page_h + band) / height

    def bottom(f: float) -> float:       # the model and heart-rate charts
        return f * scale

    fig = Figure(figsize=(page_w, height), dpi=100)
    fig.patch.set_facecolor("#ffffff")
    fig.text(0.07, top(0.962), f"{title} · Log report", fontsize=14, fontweight="bold",
             color=text_c)
    y = HEADER_TOP
    for label, value in header_rows(report):
        fig.text(0.07, top(y), label, fontsize=9, color=muted_c)
        fig.text(0.27, top(y), value, fontsize=9, color=text_c, wrap=True)
        y -= HEADER_STEP
    for note in notes:
        fig.text(0.07, top(y), note, fontsize=8.5, color=muted_c, wrap=True)
        y -= HEADER_STEP

    left, width = 0.09, 0.80
    ax_move = fig.add_axes((left, mid(0.62), width, 0.15 * scale))
    twin = draw_movement(ax_move, report, theme)
    fig.text(0.07, mid(0.57), CAPTIONS["movement"], fontsize=8.5, color=muted_c, wrap=True)
    for i, line in enumerate(gap_lines):          # under the caption, one per pause
        fig.text(0.07, mid(0.57) - (GAP_FIRST_IN + i * GAP_LINE_IN) / height, line,
                 fontsize=8.5, color=muted_c, va="top", wrap=True)
    strip = fig.add_axes((left, bottom(0.475), width, 0.03 * scale))
    conf = fig.add_axes((left, bottom(0.36), width, 0.11 * scale), sharex=strip)
    draw_model(strip, conf, report, theme)
    fig.text(0.07, bottom(0.31), CAPTIONS["model"], fontsize=8.5, color=muted_c, wrap=True)
    ax_hr = fig.add_axes((left, bottom(0.10), width, 0.16 * scale))
    draw_hr(ax_hr, report, theme)
    fig.text(0.07, bottom(0.05), CAPTIONS["hr"], fontsize=8.5, color=muted_c, wrap=True)
    if HR_CAP_NOTE in report.notes:
        fig.text(0.07, bottom(0.025), HR_CAP_NOTE, fontsize=8.5, color=muted_c, wrap=True)
    _set_x([ax_move, twin, strip, conf, ax_hr], report)
    return fig


def save_report_png(report: log_report.LogReport, path: str | Path, *, title: str,
                    captures_dir: str | Path | None = None) -> Path:
    """Write report_figure() to `path` (".png" added if missing) and return
    the path. ValueError, with nothing written, for a path inside the
    captures folder."""
    path = Path(path).expanduser()
    if path.suffix.lower() != ".png":
        path = path.with_name(path.name + ".png")
    if inside_captures(path, captures_dir):
        folder = captures_dir if captures_dir is not None else config.captures_dir()
        raise ValueError(REFUSED_TEXT.format(folder=folder))
    fig = report_figure(report, title)
    fig.savefig(path, dpi=SAVE_DPI, facecolor=fig.get_facecolor())
    return path


# -------------------------------------------------------------- widget

class ReportChart(_CanvasHost):
    """One of the report's charts: a figure and its axes, mounted."""

    def __init__(self, fig: Figure, axes, min_height: int, parent: QWidget | None = None):
        super().__init__(parent)
        self.fig = fig
        self.axes = list(axes)
        self.setMinimumHeight(min_height)
        self.canvas = self._mount(fig)


def _note(text: str) -> QLabel:
    label = muted(text)
    label.setWordWrap(True)
    return label


class LogReportView(QWidget):
    """Header, then the three charts with their captions. Only reads
    `report`; Save report writes a PNG where the person chooses."""

    def __init__(self, report: log_report.LogReport, theme: Theme, *, title: str | None = None,
                 captures_dir: str | Path | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.report = report
        self.theme = theme
        self.title = title or f"Session #{report.session_id}"
        self.captures_dir = captures_dir
        self.header_values: dict[str, QLabel] = {}
        self.charts: dict[str, ReportChart] = {}
        self.captions: dict[str, QLabel] = {}
        self.hr_note: QLabel | None = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        lay.addWidget(self._header_card())
        for name, chart in (("movement", self._movement_chart()), ("model", self._model_chart()),
                            ("hr", self._hr_chart())):
            card = Card(pad=12)
            card.body().addWidget(chart)
            caption = _note(movement_caption(report) if name == "movement" else CAPTIONS[name])
            card.body().addWidget(caption)
            if name == "hr" and HR_CAP_NOTE in report.notes:
                self.hr_note = _note(HR_CAP_NOTE)
                card.body().addWidget(self.hr_note)
            self.charts[name] = chart
            self.captions[name] = caption
            lay.addWidget(card)
        lay.addStretch(1)

    def _header_card(self) -> Card:
        card = Card(pad=16)
        card.body().addWidget(heading("Log report"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        for row, (label, value) in enumerate(header_rows(self.report)):
            grid.addWidget(muted(label), row, 0)
            value_label = QLabel(value)
            value_label.setWordWrap(True)
            grid.addWidget(value_label, row, 1)
            self.header_values[label] = value_label
        grid.setColumnStretch(1, 1)
        card.body().addLayout(grid)
        for note in self.report.notes:
            if note != HR_CAP_NOTE:                  # that one sits under the heart-rate chart
                card.body().addWidget(_note(note))
        self.save_button = QPushButton("Save report")
        self.save_button.setObjectName("GhostButton")       # like Export training data
        self.save_button.clicked.connect(self._on_save_clicked)
        self.save_status = _note("")
        row = QHBoxLayout()
        row.addWidget(self.save_button)
        row.addWidget(self.save_status, 1)
        card.body().addLayout(row)
        return card

    def _figure(self, height: float) -> Figure:
        fig = Figure(figsize=(8, height), dpi=100)
        fig.patch.set_alpha(0.0)
        return fig

    def _movement_chart(self) -> ReportChart:
        fig = self._figure(2.4)
        ax = fig.add_subplot(111)
        twin = draw_movement(ax, self.report, self.theme)
        _set_x([ax, twin], self.report)
        fig.subplots_adjust(top=0.95, bottom=0.14, **MARGINS)
        return ReportChart(fig, [ax, twin], 220)

    def _model_chart(self) -> ReportChart:
        fig = self._figure(2.0)
        strip, conf = fig.subplots(2, 1, sharex=True, gridspec_kw=dict(height_ratios=[1, 3]))
        draw_model(strip, conf, self.report, self.theme)
        _set_x([strip, conf], self.report)
        fig.subplots_adjust(top=0.85, bottom=0.16, hspace=0.15, **MARGINS)
        return ReportChart(fig, [strip, conf], 190)

    def _hr_chart(self) -> ReportChart:
        fig = self._figure(2.2)
        ax = fig.add_subplot(111)
        draw_hr(ax, self.report, self.theme)
        _set_x([ax], self.report)
        fig.subplots_adjust(top=0.95, bottom=0.15, **MARGINS)
        return ReportChart(fig, [ax], 200)

    # -- Save report --------------------------------------------------------
    def _on_save_clicked(self) -> None:
        default = default_report_path(self.report.session_id)
        try:
            default.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:                  # the dialog still opens; it just starts elsewhere
            logger.warning("can't create %s: %s", default.parent, exc)
        chosen, _ = QFileDialog.getSaveFileName(self, "Save report", str(default),
                                                "PNG images (*.png)")
        if not chosen:
            return
        try:
            saved = save_report_png(self.report, chosen, title=self.title,
                                    captures_dir=self.captures_dir)
        except ValueError as exc:
            self.save_status.setText(str(exc))
            return
        except OSError as exc:
            self.save_status.setText(f"Not saved: {exc}")
            return
        self.save_status.setText(f"Saved {saved}")
