"""Layout tests for the "Ask about your data" answer card (ui/ai_bar.py),
built offscreen.

Plain-language overview: a long answer fills the card's width instead of
being squeezed into a narrow column (an empty suggestion row used to cap
the text column at its longest word); the card shrinks back after a long
answer is followed by a short one; the × button and Esc in the input both
clear and hide the card. Skipped if Qt can't create a display.

    python -m unittest heartwatchapp.tests.test_ai_bar_layout
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import unittest  # noqa: E402

try:
    from PySide6.QtCore import Qt  # noqa: E402
    from PySide6.QtTest import QTest  # noqa: E402
    from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget  # noqa: E402

    from ..ask import answers  # noqa: E402
    from ..ask.parse_result import Option  # noqa: E402
    from ..ui.ai_bar import AiBar  # noqa: E402
    from ..ui.theme import Theme  # noqa: E402
    _IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - only without Qt
    _IMPORT_ERROR = exc

SHORT = "Your heart rate averaged 65 bpm this week, in one session."


class AnswerCardLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if _IMPORT_ERROR is not None:
            raise unittest.SkipTest(f"Qt not available: {_IMPORT_ERROR}")
        try:
            cls.app = QApplication.instance() or QApplication([])
        except Exception as exc:  # pragma: no cover
            raise unittest.SkipTest(f"no display: {exc}")
        cls.theme = Theme(mode="dark")

    def build(self, width: int) -> AiBar:
        host = QWidget()
        host.setStyleSheet(self.theme.stylesheet())
        lay = QVBoxLayout(host)
        lay.addStretch(1)
        bar = AiBar(self.theme)
        lay.addWidget(bar)
        host.resize(width, 900)
        host.show()
        self.addCleanup(host.close)
        self.settle()
        return bar

    def settle(self) -> None:
        for _ in range(5):
            self.app.processEvents()

    def show(self, bar: AiBar, text: str, *args) -> None:
        bar.show_result(text, *args)
        self.settle()

    def test_long_answer_fills_the_card_width(self) -> None:
        bar = self.build(1400)
        self.show(bar, answers.MEDICAL_REPLY)
        inner = bar.result.contentsRect().width()
        self.assertGreaterEqual(bar.result_text.width(), 0.8 * inner)

    def test_long_answer_with_understood_line_fills_the_card_width(self) -> None:
        bar = self.build(1400)
        self.show(bar, answers.MEDICAL_REPLY, "Session summary · latest session")
        self.assertGreaterEqual(bar.result_text.width(), 0.8 * bar.result.contentsRect().width())

    def test_card_shrinks_after_a_long_answer_then_a_short_one(self) -> None:
        # Narrow enough that the long reply wraps onto several lines.
        bar = self.build(500)
        self.show(bar, answers.MEDICAL_REPLY)
        tall = bar.result.height()
        self.show(bar, SHORT)
        self.assertLess(bar.result.height(), tall)

    def test_suggestions_sit_inside_the_card_and_hide_when_gone(self) -> None:
        bar = self.build(1400)
        options = (Option("one", "one"), Option("two", "two"))
        self.show(bar, answers.NOT_UNDERSTOOD_REPLY, None, None, options)
        button = bar.suggestion_buttons[0]
        bottom = button.mapTo(bar.result, button.rect().bottomLeft()).y()
        self.assertLess(bottom, bar.result.height())
        self.show(bar, SHORT)
        self.assertTrue(bar.suggestion_box.isHidden())

    def test_clear_button_hides_the_card(self) -> None:
        bar = self.build(1400)
        self.show(bar, answers.MEDICAL_REPLY)
        self.assertFalse(bar.result.isHidden())
        self.assertEqual(bar.dismiss_button.toolTip(), "Clear answer")
        bar.dismiss_button.click()
        self.settle()
        self.assertTrue(bar.result.isHidden())
        self.assertEqual(bar.result_text.text(), "")

    def test_escape_in_the_input_clears_answer_and_input(self) -> None:
        bar = self.build(1400)
        self.show(bar, answers.MEDICAL_REPLY)
        bar.input.setText("half-typed question")
        bar.input.setFocus()
        QTest.keyClick(bar.input, Qt.Key_Escape)
        self.settle()
        self.assertTrue(bar.result.isHidden())
        self.assertEqual(bar.input.text(), "")


if __name__ == "__main__":
    unittest.main()
