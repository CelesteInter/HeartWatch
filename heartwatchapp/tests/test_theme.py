"""Tests for the theme's text inputs and lists (ui/theme.py).

Plain-language overview: the stylesheet sets one text color for everything
(`*`), but text boxes and lists used to keep Qt's white background, so the
dark theme's light text was nearly invisible on them (the serial log, the
Wearer field, the Previous imports list). For each theme and each kind of
text or list widget the app uses, these tests apply the stylesheet and
check what the widget will actually paint with -- its palette after
polishing: the theme's text color on the theme's surface_2, muted
placeholder text, and readable contrast (WCAG ratio) between them. Then,
by rendering offscreen: scrollbars are slim with a muted handle on a clear
track (no default light handle in the dark theme), and combo boxes, the
date field and text boxes draw the accent-colored border when focused.

    python -m unittest heartwatchapp.tests.test_theme
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import unittest  # noqa: E402

from PySide6.QtGui import QColor, QPalette  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QComboBox,
    QDateTimeEdit,
    QLineEdit,
    QListView,
    QListWidget,
    QPlainTextEdit,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..ui.theme import SCROLLBAR_SIZE, Theme  # noqa: E402

WIDGET_TYPES = (QLineEdit, QPlainTextEdit, QTextEdit, QListWidget, QListView, QDateTimeEdit,
                QSpinBox)


def contrast(a: str, b: str) -> float:
    """WCAG 2 contrast ratio between two colors."""
    def luminance(hex_color: str) -> float:
        c = QColor(hex_color)
        channels = []
        for v in (c.redF(), c.greenF(), c.blueF()):
            channels.append(v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4)
        r, g, b_ = channels
        return 0.2126 * r + 0.7152 * g + 0.0722 * b_

    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


class TextWidgetThemeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def styled_widgets(self, theme: Theme) -> list[QWidget]:
        """One of each widget type under a container carrying the stylesheet
        (not the app's, so other tests' styling is left alone)."""
        root = QWidget()
        self.addCleanup(root.deleteLater)
        root.setStyleSheet(theme.stylesheet())
        lay = QVBoxLayout(root)
        widgets = [cls() for cls in WIDGET_TYPES]
        for w in widgets:
            lay.addWidget(w)
            w.ensurePolished()
        return widgets

    def test_each_theme_gives_text_widgets_its_text_and_surface_colors(self) -> None:
        for mode in ("dark", "light"):
            theme = Theme(mode)
            for w in self.styled_widgets(theme):
                with self.subTest(mode=mode, widget=type(w).__name__):
                    pal = w.palette()
                    self.assertEqual(pal.color(QPalette.ColorRole.Text).name(), theme.c("text"))
                    self.assertEqual(pal.color(QPalette.ColorRole.Base).name(),
                                     theme.c("surface_2"))
                    self.assertEqual(pal.color(QPalette.ColorRole.PlaceholderText).name(),
                                     theme.c("text_muted"))

    def test_the_colors_are_readable_in_each_theme(self) -> None:
        for mode in ("dark", "light"):
            theme = Theme(mode)
            with self.subTest(mode=mode):
                # Body text: WCAG AA (4.5); placeholder hints: at least 3.
                self.assertGreaterEqual(contrast(theme.c("text"), theme.c("surface_2")), 4.5)
                self.assertGreaterEqual(contrast(theme.c("text_muted"), theme.c("surface_2")), 3.0)

    def test_the_ask_bar_input_keeps_its_own_background(self) -> None:
        theme = Theme("dark")
        root = QWidget()
        self.addCleanup(root.deleteLater)
        root.setStyleSheet(theme.stylesheet())
        ai_input = QLineEdit(root)
        ai_input.setObjectName("AiInput")
        ai_input.ensurePolished()
        self.assertEqual(ai_input.palette().color(QPalette.ColorRole.Base).name(), theme.c("bg"))


class RenderedThemeTests(unittest.TestCase):
    """Draws real widgets offscreen and reads their pixels."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def shown(self, theme: Theme, *widgets: QWidget) -> QWidget:
        root = QWidget()
        self.addCleanup(root.deleteLater)
        self.addCleanup(root.close)
        root.setStyleSheet(theme.stylesheet())
        lay = QVBoxLayout(root)
        for w in widgets:
            lay.addWidget(w)
        root.show()
        root.activateWindow()
        self.app.processEvents()
        return root

    def test_scrollbars_are_slim_with_a_muted_handle_in_each_theme(self) -> None:
        for mode in ("dark", "light"):
            theme = Theme(mode)
            log = QPlainTextEdit("\n".join(f"line {i}" for i in range(200)))
            log.setFixedSize(300, 120)
            self.shown(theme, log)
            bar = log.verticalScrollBar()
            with self.subTest(mode=mode):
                self.assertTrue(bar.isVisible())
                self.assertEqual(bar.width(), SCROLLBAR_SIZE)
                img = bar.grab().toImage()
                painted = [img.pixelColor(x, y) for x in range(img.width())
                           for y in range(img.height())]
                painted = [c for c in painted if c.alpha() > 0]  # the track is clear
                self.assertTrue(painted, "no handle drawn")
                handle = QColor(max(set(c.name() for c in painted),
                                    key=[c.name() for c in painted].count))
                muted = QColor(theme.c("text_muted"))
                for got, want in ((handle.red(), muted.red()), (handle.green(), muted.green()),
                                  (handle.blue(), muted.blue())):
                    self.assertLessEqual(abs(got - want), 3)
                if mode == "dark":  # no light default handle or track
                    self.assertFalse([c for c in painted if c.lightness() > 200 and c.alpha() > 128])

    def test_focus_draws_the_accent_border_in_each_theme(self) -> None:
        for mode in ("dark", "light"):
            theme = Theme(mode)
            combo = QComboBox()
            combo.addItems(["/dev/cu.usbmodem101", "/dev/cu.usbmodem2101"])
            date = QDateTimeEdit()
            line = QLineEdit()
            elsewhere = QLineEdit()  # takes the focus between checks
            self.shown(theme, elsewhere, combo, date, line)
            for w in (combo, date, line):
                with self.subTest(mode=mode, widget=type(w).__name__):
                    def top_edge() -> str:
                        img = w.grab().toImage()
                        return img.pixelColor(img.width() // 2, 0).name()

                    elsewhere.setFocus()
                    self.app.processEvents()
                    self.assertFalse(w.hasFocus())
                    self.assertEqual(top_edge(), theme.c("border"))
                    w.setFocus()
                    self.app.processEvents()
                    self.assertTrue(w.hasFocus())
                    self.assertEqual(top_edge(), theme.c("accent"))


if __name__ == "__main__":
    unittest.main()
