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

Data tables (the dump table in Import & review, objectName "DataTable")
get a solid surface with striped rows, a header, a grid, filled checkboxes
and muted text for rows that can't be imported (the too-short log) --
checked in both themes from the polished palette and from rendered pixels,
with the same contrast bars: 4.5 for text, 3 for disabled text and for the
checkbox outlines.

    python -m unittest heartwatchapp.tests.test_theme
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import unittest  # noqa: E402

from PySide6.QtCore import Qt  # noqa: E402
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
    QTableWidget,
    QTableWidgetItem,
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


BLOCK = "\u2588" * 6          # solid glyphs: their pixels are the text color


def data_table(theme: Theme, rows: int = 3) -> QTableWidget:
    """A table set up like the dump table: row 0 ticked, row 1 unticked,
    the last row disabled (too short)."""
    t = QTableWidget(rows, 2)
    t.setObjectName("DataTable")
    t.setAlternatingRowColors(True)
    t.setHorizontalHeaderLabels(["Import", BLOCK])
    for r in range(rows):
        check = QTableWidgetItem()
        enabled = r < rows - 1
        flags = Qt.ItemIsUserCheckable | Qt.ItemIsSelectable
        check.setFlags(flags | Qt.ItemIsEnabled if enabled else flags)
        check.setCheckState(Qt.Checked if r == 0 else Qt.Unchecked)
        t.setItem(r, 0, check)
        text = QTableWidgetItem(BLOCK)
        if not enabled:
            text.setFlags(Qt.ItemIsSelectable)
        t.setItem(r, 1, text)
    t.resize(320, 160)
    return t


def most_common(img, rect, exclude=()) -> str:
    names = [img.pixelColor(x, y).name() for x in range(rect.left() + 1, rect.right())
             for y in range(rect.top() + 1, rect.bottom())]
    names = [n for n in names if n not in exclude]
    return max(set(names), key=names.count) if names else ""


class DataTableThemeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def polished(self, theme: Theme) -> QTableWidget:
        root = QWidget()
        self.addCleanup(root.deleteLater)
        root.setStyleSheet(theme.stylesheet())
        table = data_table(theme)
        QVBoxLayout(root).addWidget(table)
        table.ensurePolished()
        return table

    def test_each_theme_gives_data_tables_its_surface_stripe_and_selection_colors(self) -> None:
        for mode in ("dark", "light"):
            theme = Theme(mode)
            pal = self.polished(theme).palette()
            with self.subTest(mode=mode):
                self.assertEqual(pal.color(QPalette.ColorRole.Base).name(), theme.c("surface_1"))
                self.assertEqual(pal.color(QPalette.ColorRole.AlternateBase).name(),
                                 theme.c("surface_2"))
                self.assertEqual(pal.color(QPalette.ColorRole.Text).name(), theme.c("text"))
                self.assertEqual(pal.color(QPalette.ColorRole.Highlight).name(),
                                 theme.c("accent_soft"))
                self.assertEqual(pal.color(QPalette.ColorRole.HighlightedText).name(),
                                 theme.c("text"))

    def test_the_data_table_colors_are_readable_in_each_theme(self) -> None:
        for mode in ("dark", "light"):
            theme = Theme(mode)
            pal = self.polished(theme).palette()
            base = pal.color(QPalette.ColorRole.Base)
            alt = pal.color(QPalette.ColorRole.AlternateBase)
            with self.subTest(mode=mode):
                # A painted surface, not the window showing through.
                self.assertEqual(base.alpha(), 255)
                self.assertEqual(alt.alpha(), 255)
                self.assertNotEqual(base.name(), alt.name(), "rows aren't striped")
                text = pal.color(QPalette.ColorRole.Text).name()
                for surface in (base.name(), alt.name()):
                    self.assertGreaterEqual(contrast(text, surface), 4.5)
                self.assertGreaterEqual(contrast(pal.color(QPalette.ColorRole.HighlightedText).name(),
                                                 pal.color(QPalette.ColorRole.Highlight).name()), 4.5)


class RenderedDataTableTests(unittest.TestCase):
    """The data table drawn offscreen: what each part is really painted with."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    shown = RenderedThemeTests.shown              # the helper only, not its tests

    def test_rows_header_and_disabled_row_are_drawn_readably_in_each_theme(self) -> None:
        for mode in ("dark", "light"):
            theme = Theme(mode)
            table = data_table(theme)
            self.shown(theme, table)
            table.clearSelection()
            table.setCurrentItem(None)
            self.app.processEvents()
            img = table.viewport().grab().toImage()
            col = 1
            rect = lambda r: table.visualRect(table.model().index(r, col))  # noqa: E731
            with self.subTest(mode=mode, part="rows"):
                row0_bg = img.pixelColor(rect(0).right() - 2, rect(0).center().y()).name()
                row1_bg = img.pixelColor(rect(1).right() - 2, rect(1).center().y()).name()
                self.assertEqual(row0_bg, theme.c("surface_1"))
                self.assertEqual(row1_bg, theme.c("surface_2"))
                row0_text = most_common(img, rect(0), exclude={row0_bg})
                self.assertGreaterEqual(contrast(row0_text, row0_bg), 4.5, row0_text)
            with self.subTest(mode=mode, part="disabled row"):
                r = table.rowCount() - 1
                bg = img.pixelColor(rect(r).right() - 2, rect(r).center().y()).name()
                text = most_common(img, rect(r), exclude={bg})
                self.assertEqual(text, theme.c("text_muted"))
                self.assertGreaterEqual(contrast(text, bg), 3.0)
            with self.subTest(mode=mode, part="header"):
                header = table.horizontalHeader()
                himg = header.grab().toImage()
                x0 = header.sectionViewportPosition(col)
                hrect = header.rect().adjusted(x0, 0, 0, -2)
                hrect.setWidth(header.sectionSize(col))
                hbg = himg.pixelColor(hrect.right() - 2, 3).name()
                self.assertEqual(hbg, theme.c("bg"))
                htext = most_common(himg, hrect, exclude={hbg})
                self.assertGreaterEqual(contrast(htext, hbg), 4.5, htext)
            with self.subTest(mode=mode, part="checkboxes"):
                c0 = table.visualRect(table.model().index(0, 0))
                ticked = most_common(img, c0, exclude={theme.c("surface_1")})
                self.assertEqual(ticked, theme.c("accent"))
                self.assertGreaterEqual(contrast(ticked, theme.c("surface_1")), 3.0)
                # The unticked box's outline (not its fill) stands out from its row.
                c1 = table.visualRect(table.model().index(1, 0))
                outline = most_common(img, c1, exclude={theme.c("surface_2"), theme.c("surface_1")})
                self.assertGreaterEqual(contrast(outline, theme.c("surface_2")), 3.0, outline)


if __name__ == "__main__":
    unittest.main()
