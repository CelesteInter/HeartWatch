"""Central design tokens + stylesheet builder for the HeartWatch host app.

Per the design handoff: color encodes meaning, not decoration. No gradients or
drop shadows (except a subtle focus ring). Two font weights only: 400 and 500.
No hardcoded hex values live in the widget modules -- everything routes through
the token dicts below so light/dark stay in sync.
"""

from __future__ import annotations

# --- Semantic color tokens -------------------------------------------------

LIGHT = {
    "bg": "#f4f5f7",          # window background
    "surface_1": "#ffffff",   # cards, AI bar
    "surface_2": "#eceef1",   # inset tracks, hover
    "text": "#1c1e21",
    "text_muted": "#6b7280",
    "border": "#e3e5e9",
    "accent": "#2f6fed",      # blue  -> heart rate accent / sitting
    "success": "#1f9d57",     # green -> normal activity / walking / peak HR
    "warning": "#d9902b",     # amber -> gyroscope / standing / moderate
    "danger": "#e0484d",      # red   -> heart rate line / running / danger
    "still": "#7c5cc4",       # violet -> the v2 model's Still (sitting or standing)
    "accent_soft": "#e6efff",
    "success_soft": "#e2f4ea",
    "warning_soft": "#f7ecd9",
    "danger_soft": "#f8e5e6",
}

DARK = {
    "bg": "#141619",
    "surface_1": "#1e2125",
    "surface_2": "#262a2f",
    "text": "#e7e8ea",
    "text_muted": "#9aa0a6",
    "border": "#2f333a",
    "accent": "#4f8bff",
    "success": "#37c082",
    "warning": "#efab4c",
    "danger": "#ff5c60",
    "still": "#a48bf0",
    "accent_soft": "#1c2b47",
    "success_soft": "#173a2c",
    "warning_soft": "#3a2e1a",
    "danger_soft": "#3d1f22",
}

FONT_FAMILY = (
    '"SF Pro Text", "Inter", "Segoe UI", "Helvetica Neue", Arial, sans-serif'
)

# How an activity label is shown where a longer name helps. The v2 model's
# Still covers both Sitting and Standing; the stored label stays "Still".
ACTIVITY_DISPLAY_NAMES = {"Still": "Still (sitting or standing)"}


def display_name(activity: str) -> str:
    return ACTIVITY_DISPLAY_NAMES.get(activity, activity)


RADIUS_CARD = 12
RADIUS_CONTROL = 8
PAD_CONTENT = 20
SCROLLBAR_SIZE = 10      # px, track thickness
SCROLLBAR_HANDLE_MIN = 24  # px, shortest handle
DATA_TABLE_PAD_X = 6      # px, a data-table cell's left/right padding (comes off a cell's editor)


def rgba(hex_color: str, alpha: float) -> str:
    """A token color at partial opacity, as QSS rgba(): lets a token be
    toned down without adding a new color."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {round(alpha * 255)})"


class Theme:
    """Holds the active token set and hands out colors + a global stylesheet."""

    def __init__(self, mode: str = "dark"):
        self.mode = mode
        self.tokens = DARK if mode == "dark" else LIGHT

    def toggle(self) -> None:
        self.mode = "light" if self.mode == "dark" else "dark"
        self.tokens = DARK if self.mode == "dark" else LIGHT

    def c(self, name: str) -> str:
        """Return a token hex string. Widget code calls this, never a literal."""
        return self.tokens[name]

    # -- activity palette (shared by dashboard + live monitor) --------------
    def activity_color(self, activity: str) -> str:
        return {
            "Sitting": self.c("accent"),
            "Walking": self.c("success"),
            "Standing": self.c("warning"),
            "Running": self.c("danger"),
            "Still": self.c("still"),   # the v2 model's class; never remapped
        }.get(activity, self.c("text_muted"))

    # -- data tables --------------------------------------------------------
    def table_colors(self) -> dict[str, str]:
        """The colors of a data table (a QTableWidget named "DataTable", such
        as the dump table in Import & review), all existing tokens. The
        stylesheet uses these; test_theme checks their contrast."""
        t = self.tokens
        return {
            "base": t["surface_1"],
            "alternate": t["surface_2"],          # every other row
            "text": t["text"],
            "header_bg": t["bg"],
            "header_text": t["text"],             # text_muted on bg is below 4.5 in light
            "grid": t["border"],
            "selection_bg": t["accent_soft"],
            "selection_text": t["text"],
            "disabled_text": t["text_muted"],     # a row that can't be imported
            "check_border": t["text_muted"],      # an unticked box
            "checked": t["accent"],               # a ticked box, filled
        }

    # -- global QSS -------------------------------------------------------
    def stylesheet(self) -> str:
        t = self.tokens
        dt = self.table_colors()
        return f"""
        * {{
            font-family: {FONT_FAMILY};
            font-weight: 400;
            color: {t['text']};
        }}
        QMainWindow, QWidget#RootWidget {{
            background: {t['bg']};
        }}
        QScrollArea {{ border: none; background: transparent; }}
        QScrollArea > QWidget > QWidget {{ background: transparent; }}

        /* --- Sidebar --- */
        QWidget#Sidebar {{
            background: {t['surface_1']};
            border-right: 1px solid {t['border']};
        }}
        QToolButton#NavButton {{
            border: none;
            border-radius: {RADIUS_CONTROL}px;
            padding: 8px;
            color: {t['text_muted']};
            background: transparent;
        }}
        QToolButton#NavButton:hover {{
            background: {t['surface_2']};
        }}
        QToolButton#NavButton:checked {{
            background: {t['accent_soft']};
            color: {t['accent']};
        }}

        /* --- Topbar --- */
        QWidget#Topbar {{
            background: {t['bg']};
            border-bottom: 1px solid {t['border']};
        }}
        QLabel#TopbarTitle {{ font-size: 16px; font-weight: 500; }}
        QLabel#TopbarSubtitle {{ font-size: 12px; color: {t['text_muted']}; }}
        QLabel#ConnPill {{
            font-size: 11px;
            color: {t['text_muted']};
            background: {t['surface_2']};
            border-radius: {RADIUS_CONTROL}px;
            padding: 4px 10px;
        }}

        /* --- Cards --- */
        QFrame#Card {{
            background: {t['surface_1']};
            border-radius: {RADIUS_CARD}px;
        }}
        QLabel#CardLabel {{ font-size: 11px; color: {t['text_muted']}; }}
        QLabel#CardValue {{ font-size: 26px; font-weight: 500; }}
        QLabel#CardUnit  {{ font-size: 12px; font-weight: 500; }}
        QLabel#SectionHeading {{ font-size: 13px; font-weight: 500; }}
        QLabel#Muted {{ color: {t['text_muted']}; font-size: 12px; }}
        QLabel#Mono {{
            font-family: "SF Mono", "JetBrains Mono", "Menlo", monospace;
            font-size: 12px;
        }}

        /* --- AI bar --- */
        QWidget#AiBar {{
            background: {t['surface_1']};
            border-top: 1px solid {t['border']};
        }}
        QLineEdit#AiInput {{
            background: {t['bg']};
            border: 1px solid {t['border']};
            border-radius: {RADIUS_CONTROL}px;
            padding: 8px 12px;
            font-size: 13px;
        }}
        QLineEdit#AiInput:focus {{ border: 1px solid {t['accent']}; }}
        QPushButton#AccentButton {{
            background: {t['accent']};
            color: #ffffff;
            border: none;
            border-radius: {RADIUS_CONTROL}px;
            padding: 8px 18px;
            font-weight: 500;
        }}
        QPushButton#AccentButton:hover {{ background: {t['accent']}; }}
        QPushButton#AccentButton:disabled {{
            background: {t['surface_2']};
            color: {t['text_muted']};
        }}
        QFrame#AiResult {{
            background: {t['bg']};
            border: 1px solid {t['border']};
            border-radius: {RADIUS_CONTROL}px;
        }}
        QPushButton#AiDismiss {{
            background: transparent;
            color: {t['text_muted']};
            border: none;
            border-radius: 12px;
            padding: 0px;
            font-size: 18px;
        }}
        QPushButton#AiDismiss:hover {{
            background: {t['surface_2']};
            color: {t['text']};
        }}
        QPushButton#AiDismiss:pressed {{ background: {t['border']}; }}

        /* --- generic controls in stub views --- */
        QRadioButton, QCheckBox {{ font-size: 13px; }}
        QPushButton#GhostButton {{
            background: {t['surface_2']};
            border: none;
            border-radius: {RADIUS_CONTROL}px;
            padding: 8px 14px;
        }}
        QFrame#Divider {{ background: {t['border']}; max-height: 1px; min-height: 1px; }}

        /* --- Sessions table + detail dialog --- */
        QTableWidget {{
            background: transparent;
            border: none;
            gridline-color: {t['border']};
            selection-background-color: {t['accent_soft']};
            selection-color: {t['accent']};
        }}
        QTableWidget::item {{ padding: 6px 4px; }}
        QHeaderView::section {{
            background: {t['surface_2']};
            color: {t['text_muted']};
            border: none;
            padding: 6px 4px;
            font-size: 11px;
        }}
        /* --- Data tables (objectName "DataTable"; the dump table): a solid
           surface with striped rows, so they read in both themes. --- */
        QTableWidget#DataTable {{
            background: {dt['base']};
            alternate-background-color: {dt['alternate']};
            color: {dt['text']};
            gridline-color: {dt['grid']};
            border: 1px solid {dt['grid']};
            border-radius: {RADIUS_CONTROL}px;
            selection-background-color: {dt['selection_bg']};
            selection-color: {dt['selection_text']};
        }}
        QTableWidget#DataTable::item {{ padding: 4px {DATA_TABLE_PAD_X}px; }}
        QTableWidget#DataTable::item:selected {{
            background: {dt['selection_bg']};
            color: {dt['selection_text']};
        }}
        QTableWidget#DataTable::item:disabled {{ color: {dt['disabled_text']}; }}
        QTableWidget#DataTable QHeaderView::section {{
            background: {dt['header_bg']};
            color: {dt['header_text']};
            font-size: 11px;
            font-weight: 500;
            border: none;
            border-bottom: 1px solid {dt['grid']};
            padding: 6px;
        }}
        QTableWidget#DataTable QTableCornerButton::section {{
            background: {dt['header_bg']};
            border: none;
        }}
        QTableWidget#DataTable::indicator {{
            width: 14px;
            height: 14px;
            border: 1px solid {dt['check_border']};
            border-radius: 3px;
            background: {dt['base']};
        }}
        QTableWidget#DataTable::indicator:checked {{
            background: {dt['checked']};
            border: 1px solid {dt['checked']};
        }}
        QTableWidget#DataTable::indicator:disabled {{
            border: 1px dashed {dt['check_border']};
            background: {dt['alternate']};
        }}
        QDialog {{ background: {t['bg']}; }}
        QComboBox {{
            background: {t['surface_2']};
            border: 1px solid {t['border']};
            border-radius: {RADIUS_CONTROL}px;
            padding: 4px 8px;
        }}
        QComboBox:focus {{ border: 1px solid {t['accent']}; }}
        QComboBox:disabled {{ color: {t['text_muted']}; }}
        QComboBox QAbstractItemView {{
            background: {t['surface_1']};
            color: {t['text']};
            border: 1px solid {t['border']};
            selection-background-color: {t['accent_soft']};
            selection-color: {t['text']};
            border-radius: 0;
            padding: 0;
        }}

        /* --- Text inputs and lists: without a background of their own they
           keep Qt's white base, which hides the dark theme's light text.
           (QLineEdit#AiInput above keeps its own look.) --- */
        QLineEdit, QPlainTextEdit, QTextEdit, QAbstractSpinBox, QListView {{
            background: {t['surface_2']};
            color: {t['text']};
            border: 1px solid {t['border']};
            border-radius: {RADIUS_CONTROL}px;
            selection-background-color: {t['accent_soft']};
            selection-color: {t['text']};
            placeholder-text-color: {t['text_muted']};
        }}
        QLineEdit, QAbstractSpinBox {{ padding: 4px 8px; }}
        QPlainTextEdit, QTextEdit, QListView {{ padding: 4px; }}
        QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus,
        QAbstractSpinBox:focus, QListView:focus {{
            border: 1px solid {t['accent']};
        }}
        QLineEdit:disabled, QPlainTextEdit:disabled, QTextEdit:disabled,
        QAbstractSpinBox:disabled, QListView:disabled {{
            color: {t['text_muted']};
        }}

        /* --- Scrollbars: slim, no arrows, a muted handle on a clear track,
           the same in every scrolling widget (page, lists, the serial log). --- */
        QScrollBar:vertical {{
            background: transparent;
            width: {SCROLLBAR_SIZE}px;
            margin: 0;
            border: none;
        }}
        QScrollBar:horizontal {{
            background: transparent;
            height: {SCROLLBAR_SIZE}px;
            margin: 0;
            border: none;
        }}
        QScrollBar::handle {{
            background: {rgba(t['text_muted'], 0.45)};
            border-radius: {SCROLLBAR_SIZE // 2 - 2}px;
            margin: 2px;
        }}
        QScrollBar::handle:vertical {{ min-height: {SCROLLBAR_HANDLE_MIN}px; }}
        QScrollBar::handle:horizontal {{ min-width: {SCROLLBAR_HANDLE_MIN}px; }}
        QScrollBar::handle:hover, QScrollBar::handle:pressed {{
            background: {rgba(t['text_muted'], 0.75)};
        }}
        QScrollBar::add-line, QScrollBar::sub-line {{
            width: 0; height: 0; border: none; background: none;
        }}
        QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
        QAbstractScrollArea::corner {{ background: transparent; }}
        """
