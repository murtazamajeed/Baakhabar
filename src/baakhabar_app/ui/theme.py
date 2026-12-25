"""Colour palettes and the Qt stylesheet for dark and light themes."""

CURRENT = "dark"   # set by the main window

PALETTES = {
    "dark": {
        "bg": "#0e1320", "sidebar": "#0a0f1a", "panel": "#141b2b",
        "card": "#1a2235", "card_alt": "#202a40", "border": "#273149",
        "text": "#e7ecf6", "muted": "#8c97ad", "accent": "#4f8cff",
        "accent_hover": "#3a75e6", "accent_soft": "#1f3460",
        "success": "#2fbf86", "warning": "#f0b44c", "danger": "#ef5f5f",
        "plot_bg": "#111827", "wave": "#5b9bff", "wave_played": "#9cc2ff",
        "grid": "#2a3550",
    },
    "light": {
        "bg": "#f3f6fb", "sidebar": "#0f2445", "panel": "#ffffff",
        "card": "#ffffff", "card_alt": "#f5f8fd", "border": "#dde4ef",
        "text": "#16233a", "muted": "#66758c", "accent": "#2f6fe4",
        "accent_hover": "#245bc0", "accent_soft": "#dce8ff",
        "success": "#1e9e6a", "warning": "#c98a14", "danger": "#d64545",
        "plot_bg": "#f7f9fd", "wave": "#2f6fe4", "wave_played": "#0d3d99",
        "grid": "#dfe6f1",
    },
}

CATEGORY_COLORS = [
    "#4f8cff", "#2fbf86", "#f0b44c", "#ef5f5f", "#a77bf3", "#36c2d6",
    "#f2849e", "#8fd14f", "#ff9f43", "#5f7cff",
]


def color_for(category):
    return CATEGORY_COLORS[sum(map(ord, str(category))) % len(CATEGORY_COLORS)]


def stylesheet(name):
    p = PALETTES.get(name, PALETTES["dark"])
    return f"""
* {{ font-family: "Segoe UI", "Inter", sans-serif; font-size: 11pt;
     color: {p['text']}; }}
QMainWindow, QWidget#Root {{ background: {p['bg']}; }}
QWidget#Page {{ background: {p['bg']}; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent;
     border: none; }}

/* sidebar */
QFrame#Sidebar {{ background: {p['sidebar']}; border: none; }}
QLabel#Brand {{ color: white; font-size: 15pt; font-weight: 700; }}
QLabel#BrandSub {{ color: #8fa3c7; font-size: 8.5pt; }}
QListWidget#Nav {{ background: transparent; border: none; outline: none; }}
QListWidget#Nav::item {{ color: #b8c4dc; padding: 13px 16px; margin: 2px 8px;
     border-radius: 8px; }}
QListWidget#Nav::item:hover {{ background: rgba(255,255,255,0.06); }}
QListWidget#Nav::item:selected {{ background: {p['accent']}; color: white; }}
QLabel#SidebarFoot {{ color: #6f7fa0; font-size: 8pt; }}

/* header */
QFrame#Header {{ background: {p['panel']}; border-bottom: 1px solid {p['border']}; }}
QLabel#PageTitle {{ font-size: 16pt; font-weight: 700; }}
QLabel#PageSub {{ color: {p['muted']}; }}
QLabel#Pill {{ padding: 5px 12px; border-radius: 11px; font-weight: 600;
     background: {p['card_alt']}; color: {p['muted']}; }}
QLabel#Pill[state="ok"] {{ background: rgba(47,191,134,0.15); color: {p['success']}; }}
QLabel#Pill[state="busy"] {{ background: rgba(240,180,76,0.15); color: {p['warning']}; }}
QLabel#Pill[state="error"] {{ background: rgba(239,95,95,0.15); color: {p['danger']}; }}

/* cards */
QFrame#Card {{ background: {p['card']}; border: 1px solid {p['border']};
     border-radius: 14px; }}
QLabel#CardTitle {{ color: {p['muted']}; font-size: 8.5pt; font-weight: 700;
     letter-spacing: 1px; }}
QLabel#StatValue {{ font-size: 22pt; font-weight: 700; }}
QLabel#StatSub {{ color: {p['muted']}; font-size: 8.5pt; }}
QLabel#Muted {{ color: {p['muted']}; }}
QLabel#Big {{ font-size: 26pt; font-weight: 700; color: {p['accent']}; }}
QLabel#Good {{ color: {p['success']}; font-weight: 600; }}
QLabel#Warn {{ color: {p['warning']}; font-weight: 600; }}
QFrame#DropZone {{ background: {p['card_alt']}; border: 2px dashed {p['border']};
     border-radius: 14px; }}
QFrame#DropZone[hover="true"] {{ border-color: {p['accent']};
     background: {p['accent_soft']}; }}

/* buttons */
QPushButton {{ background: {p['card_alt']}; border: 1px solid {p['border']};
     border-radius: 9px; padding: 8px 16px; font-weight: 600; }}
QPushButton:hover {{ border-color: {p['accent']}; }}
QPushButton:disabled {{ color: {p['muted']}; background: {p['card']}; }}
QPushButton#Primary {{ background: {p['accent']}; color: white; border: none; }}
QPushButton#Primary:hover {{ background: {p['accent_hover']}; }}
QPushButton#Primary:disabled {{ background: {p['accent_soft']}; color: {p['muted']}; }}
QPushButton#Link {{ background: transparent; border: none;
     color: {p['accent']}; padding: 6px 10px; }}
QPushButton#Link:hover {{ text-decoration: underline; }}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ background: transparent; color: {p['muted']};
     padding: 8px 18px; font-weight: 600; border: none;
     border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {p['text']};
     border-bottom: 2px solid {p['accent']}; }}
QPushButton#Danger {{ background: {p['danger']}; color: white; border: none; }}

QCheckBox {{ spacing: 6px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px;
     border: 1px solid {p['border']}; background: {p['card_alt']}; }}
QCheckBox::indicator:checked {{ background: {p['accent']};
     border-color: {p['accent']}; }}
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{ background: {p['card_alt']};
     border: 1px solid {p['border']}; border-radius: 8px; padding: 6px 10px; }}
QComboBox QAbstractItemView {{ background: {p['card']};
     selection-background-color: {p['accent']}; }}
QProgressBar {{ background: {p['card_alt']}; border: none; border-radius: 6px;
     height: 10px; text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {p['accent']}; border-radius: 6px; }}
QTableWidget, QListWidget {{ background: {p['card']}; border: none;
     gridline-color: {p['border']}; alternate-background-color: {p['card_alt']}; }}
QHeaderView::section {{ background: {p['card_alt']}; color: {p['muted']};
     border: none; padding: 6px; font-weight: 700; }}
QToolTip {{ background: {p['card_alt']}; color: {p['text']};
     border: 1px solid {p['border']}; padding: 6px; }}
QLabel#Toast {{ background: {p['card_alt']}; border: 1px solid {p['accent']};
     border-radius: 10px; padding: 12px 18px; font-weight: 600; }}
QScrollBar:vertical {{ background: transparent; width: 10px; }}
QScrollBar::handle:vertical {{ background: {p['border']}; border-radius: 5px;
     min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
"""
