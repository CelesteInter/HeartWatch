"""Matplotlib widgets embedded via FigureCanvasQTAgg.

- DonutChart: static day-distribution donut for the Dashboard.
- LiveHRChart: scrolling 60s BPM line for the Live Monitor, advanced on a QTimer
  (stands in for FuncAnimation; real BLE data replaces the dummy source later).
- TimelineChart: one capture's classified windows as a horizontal bar
  (broken_barh), colored by label; pauses stay as empty gaps.
"""

from __future__ import annotations

import collections

import matplotlib

matplotlib.use("QtAgg")

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PySide6.QtWidgets import QVBoxLayout, QWidget  # noqa: E402

from matplotlib.ticker import FuncFormatter  # noqa: E402

from .theme import Theme, display_name  # noqa: E402


class _CanvasHost(QWidget):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)

    def _mount(self, fig: Figure) -> FigureCanvasQTAgg:
        canvas = FigureCanvasQTAgg(fig)
        canvas.setStyleSheet("background: transparent;")
        self._layout.addWidget(canvas)
        return canvas


class DonutChart(_CanvasHost):
    def __init__(self, theme: Theme, parent: QWidget | None = None):
        super().__init__(parent)
        self.theme = theme
        self.setFixedSize(140, 140)
        self.fig = Figure(figsize=(1.4, 1.4), dpi=100)
        self.fig.patch.set_alpha(0.0)
        self.ax = self.fig.add_subplot(111)
        self.canvas = self._mount(self.fig)

    def set_data(self, pairs: list[tuple[str, float]]) -> None:
        self.ax.clear()
        labels = [p[0] for p in pairs]
        values = [p[1] for p in pairs]
        colors = [self.theme.activity_color(lbl) for lbl in labels]
        self.ax.pie(
            values,
            colors=colors,
            startangle=90,
            counterclock=False,
            wedgeprops=dict(width=0.4, edgecolor="none"),
        )
        self.ax.set_aspect("equal")
        self.fig.tight_layout(pad=0.1)
        self.canvas.draw_idle()


class LiveHRChart(_CanvasHost):
    WINDOW_SECONDS = 60

    def __init__(self, theme: Theme, parent: QWidget | None = None):
        super().__init__(parent)
        self.theme = theme
        self.fig = Figure(figsize=(5, 2.6), dpi=100)
        self.fig.patch.set_alpha(0.0)
        self.ax = self.fig.add_subplot(111)
        self.canvas = self._mount(self.fig)

        self._samples: collections.deque[float] = collections.deque(
            maxlen=self.WINDOW_SECONDS
        )
        self._style_axes()

    def _style_axes(self) -> None:
        muted = self.theme.c("text_muted")
        border = self.theme.c("border")
        self.ax.set_facecolor("none")
        for spine in ("top", "right"):
            self.ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            self.ax.spines[spine].set_color(border)
        self.ax.tick_params(colors=muted, labelsize=8)
        self.ax.set_xlim(0, self.WINDOW_SECONDS)
        self.ax.set_xticks([0, 30, 60])
        self.ax.set_xticklabels(["0s", "30s", "60s"])
        self.ax.grid(True, color=border, linewidth=0.5, alpha=0.5)

    def push(self, bpm: float) -> None:
        self._samples.append(bpm)
        self.redraw()

    def redraw(self) -> None:
        self.ax.clear()
        self._style_axes()
        if not self._samples:
            self.canvas.draw_idle()
            return
        n = len(self._samples)
        xs = list(range(self.WINDOW_SECONDS - n, self.WINDOW_SECONDS))
        ys = list(self._samples)
        danger = self.theme.c("danger")
        self.ax.plot(xs, ys, color=danger, linewidth=1.8)
        self.ax.fill_between(xs, ys, min(ys) - 3, color=danger, alpha=0.12)
        lo, hi = min(ys), max(ys)
        pad = max(4.0, (hi - lo) * 0.25)
        self.ax.set_ylim(lo - pad, hi + pad)
        self.fig.tight_layout(pad=0.4)
        self.canvas.draw_idle()

    def restyle(self, theme: Theme) -> None:
        self.theme = theme
        self.redraw()


def _mmss(seconds: float, _pos=None) -> str:
    s = int(seconds)
    return f"{s // 60}:{s % 60:02d}"


class TimelineChart(_CanvasHost):
    """One capture's timeline: segments (start_ms, end_ms, label, n) drawn
    with broken_barh on one row, each in its activity color. Nothing is
    drawn where there are no windows, so an end-of-log pause is a gap.
    `bars` is {label: [(start_s, width_s), ...]}, as drawn."""

    def __init__(self, theme: Theme, parent: QWidget | None = None):
        super().__init__(parent)
        self.theme = theme
        self.setMinimumHeight(120)
        self.fig = Figure(figsize=(6, 1.2), dpi=100)
        self.fig.patch.set_alpha(0.0)
        self.ax = self.fig.add_subplot(111)
        self.canvas = self._mount(self.fig)
        self.bars: dict[str, list[tuple[float, float]]] = {}
        self.set_segments([])

    def set_segments(self, segments) -> None:
        self.bars = draw_timeline(self.ax, self.theme, segments)
        if self.bars:
            # From the start of the log, so time with no windows (the trimmed
            # start, a pause) shows as empty space too.
            last = max(s + w for r in self.bars.values() for s, w in r)
            self.ax.set_xlim(0, last + max(1.0, last * 0.01))
            self.ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=len(self.bars),
                           frameon=False, fontsize=8, labelcolor=self.theme.c("text_muted"))
        else:
            self.ax.set_xticks([])          # nothing analysed yet: no meaningless 0:00 ticks
            self.ax.spines["bottom"].set_visible(False)
        self.fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.45)
        self.canvas.draw_idle()


def draw_timeline(ax, theme: Theme, segments) -> dict[str, list[tuple[float, float]]]:
    """The Still/Walking strip on `ax`: segments (start_ms, end_ms, label, n)
    as one row of bars in each label's activity colour, time as m:ss.
    Clears `ax` first; leaves the x limits and legend to the caller.
    Returns {label: [(start_s, width_s), ...]}, as drawn. TimelineChart and
    the Log report (ui/log_report_view.py) both draw with this."""
    ax.clear()
    muted, border = theme.c("text_muted"), theme.c("border")
    ax.set_facecolor("none")
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(border)
    ax.tick_params(colors=muted, labelsize=8)
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(FuncFormatter(_mmss))
    bars: dict[str, list[tuple[float, float]]] = {}
    for start, end, label, _n in segments:
        bars.setdefault(label, []).append((start / 1000, (end - start) / 1000))
    for label, ranges in bars.items():
        ax.broken_barh(ranges, (0, 1), facecolors=theme.activity_color(label),
                       label=display_name(label))
    ax.set_ylim(0, 1)
    return bars
