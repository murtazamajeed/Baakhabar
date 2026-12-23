"""Main window: sidebar navigation, header, pages, toasts, model loading."""

import sys

import pyqtgraph as pg
from PySide6.QtCore import QThreadPool, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QMainWindow,
                               QPushButton, QSplashScreen, QStackedWidget,
                               QVBoxLayout, QWidget)

from .. import APP_NAME, APP_VERSION, config, stats
from ..categories import EXTRA_NAMES
from soundsense_extra import TAUGHT, UNKNOWN  # noqa: E402
from soundsense_panns import model_name  # noqa: E402
from ..config import Settings, pretty
from ..engine import Engine
from ..history import History
from . import theme
from .page_about import AboutPage
from .page_analyze import AnalyzePage
from .page_categories import CategoriesPage
from .page_dashboard import DashboardPage
from .page_history import HistoryPage
from .page_live import LivePage
from .page_settings import SettingsPage
from .page_stats import StatsPage
from .widgets import FilterState, Task, label

NAV = [  # (name, icon)
    ("Dashboard", "▣"), ("Analyze File", "♫"),
    ("Live Monitor", "◉"), ("History", "⏲"),
    ("Model Stats", "≡"), ("Categories", "▦"),
    ("Settings", "⚙"), ("About", "ⓘ"),
]


class PlaceholderPage(QWidget):
    def __init__(self, title, text):
        super().__init__()
        self.setObjectName("Page")
        self.title, self.subtitle = title, "Coming in the next update"
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignCenter)
        big = label(title, "Big")
        big.setAlignment(Qt.AlignCenter)
        t = label(text, "Muted", wrap=True)
        t.setAlignment(Qt.AlignCenter)
        t.setMaximumWidth(560)
        lay.addWidget(big)
        lay.addWidget(t)


class MainWindow(QMainWindow):
    engineFinished = Signal(bool)

    def __init__(self):
        super().__init__()
        self.settings = Settings()
        theme.CURRENT = self.settings.get("theme")
        self.history = History()
        self.engine = Engine()
        self.filters = FilterState(self.settings)
        from soundsense_panns import BACKGROUND_GROUPS
        self.groups = BACKGROUND_GROUPS
        self.headline = stats.headline()
        self.per_class = stats.per_class()
        self._mic_name = None

        self.setWindowTitle(f"{APP_NAME}  •  Environmental Sound "
                            f"Recognition")
        self.setWindowIcon(QIcon(app_pixmap(64)))
        self.resize(1360, 860)
        self.setMinimumSize(1100, 700)
        self._build()
        self.load_engine()

    # --------------------------------------------------------------- UI
    def _build(self):
        root = QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        side = QFrame()
        side.setObjectName("Sidebar")
        side.setFixedWidth(232)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 22, 0, 16)
        logo = QLabel()
        logo.setPixmap(app_pixmap(44))
        brand_row = QHBoxLayout()
        brand_row.setContentsMargins(20, 0, 16, 0)
        brand_row.addWidget(logo)
        bt = QVBoxLayout()
        bt.setSpacing(0)
        bt.addWidget(label("SoundSense AI", "Brand"))
        bt.addWidget(label("Sound recognition", "BrandSub"))
        brand_row.addLayout(bt)
        brand_row.addStretch(1)
        sl.addLayout(brand_row)
        sl.addSpacing(22)
        self.nav = QListWidget()
        self.nav.setObjectName("Nav")
        for name, icon in NAV:
            item = QListWidgetItem(f"  {icon}    {name}")
            self.nav.addItem(item)
        self.nav.currentRowChanged.connect(self._nav_changed)
        sl.addWidget(self.nav, 1)
        foot = label(f"v{APP_VERSION}  •  {self.settings.get('user_name')}",
                     "SidebarFoot")
        foot.setContentsMargins(22, 0, 0, 0)
        sl.addWidget(foot)
        h.addWidget(side)

        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(0)
        header = QFrame()
        header.setObjectName("Header")
        header.setFixedHeight(76)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(26, 10, 26, 10)
        tv = QVBoxLayout()
        tv.setSpacing(0)
        self.page_title = label("", "PageTitle")
        self.page_sub = label("", "PageSub")
        tv.addWidget(self.page_title)
        tv.addWidget(self.page_sub)
        hl.addLayout(tv)
        hl.addStretch(1)
        self.theme_btn = QPushButton()
        self.theme_btn.setToolTip("Switch between light and dark mode")
        self.theme_btn.setCursor(Qt.PointingHandCursor)
        self.theme_btn.clicked.connect(self.toggle_theme)
        self._update_theme_button()
        hl.addWidget(self.theme_btn)
        hl.addSpacing(12)
        self.pill = label("⏳  Loading model", "Pill")
        self.pill.setProperty("state", "busy")
        hl.addWidget(self.pill)
        right.addWidget(header)

        self.stack = QStackedWidget()
        self.pages = {}
        self.dashboard = DashboardPage(self)
        self.analyze_page = AnalyzePage(self)
        built = {"Dashboard": self.dashboard,
                 "Analyze File": self.analyze_page,
                 "Live Monitor": LivePage(self),
                 "History": HistoryPage(self),
                 "Model Stats": StatsPage(self),
                 "Categories": CategoriesPage(self),
                 "Settings": SettingsPage(self),
                 "About": AboutPage(self)}
        texts = {
            "Live Monitor": "Live waveform, spectrogram, intensity meter, "
                            "live detection with photos, alerts and "
                            "session recording.",
            "History": "Search, reopen, delete and export every analysis.",
            "Model Stats": "Model comparison, confusion matrix and accuracy "
                           "of every category.",
            "Categories": "Gallery of all 50 categories with photos and "
                          "accuracy.",
            "Settings": "Theme, microphone, live settings, thresholds, "
                        "alerts and your details.",
            "About": "Project information, credits and licences.",
        }
        for name, _ in NAV:
            page = built.get(name) or PlaceholderPage(name, texts[name])
            self.pages[name] = page
            self.stack.addWidget(page)
        right.addWidget(self.stack, 1)
        h.addLayout(right, 1)

        self.toast_lbl = QLabel(root)
        self.toast_lbl.setObjectName("Toast")
        self.toast_lbl.hide()
        self.toast_timer = QTimer(self)
        self.toast_timer.setSingleShot(True)
        self.toast_timer.timeout.connect(self.toast_lbl.hide)

        self.nav.setCurrentRow(0)

    def _nav_changed(self, row):
        name = NAV[row][0]
        page = self.pages[name]
        self.stack.setCurrentWidget(page)
        self.page_title.setText(page.title)
        self.page_sub.setText(page.subtitle)

    # ------------------------------------------------------------ theme
    def _update_theme_button(self):
        self.theme_btn.setText("☀  Light mode" if theme.CURRENT == "dark"
                               else "☾  Dark mode")

    def toggle_theme(self):
        self.set_theme("light" if theme.CURRENT == "dark" else "dark")

    def set_theme(self, name):
        if name not in theme.PALETTES:
            return
        theme.CURRENT = name
        self.settings.set("theme", name)
        QApplication.instance().setStyleSheet(theme.stylesheet(name))
        for w in self.findChildren(QWidget):
            if hasattr(w, "apply_theme"):
                w.apply_theme()
            w.update()
        self._update_theme_button()
        self.toast(f"{name.title()} mode")

    def go(self, name):
        names = [n for n, _ in NAV]
        if name in names:
            self.nav.setCurrentRow(names.index(name))

    # ----------------------------------------------------------- engine
    def load_engine(self):
        task = Task(self.engine.load)
        # Bound methods (not lambdas) so the slots run in the GUI thread.
        task.signals.finished.connect(self._engine_ok)
        task.signals.failed.connect(self._engine_failed)
        QThreadPool.globalInstance().start(task)

    def _engine_ok(self, _result):
        self._engine_done(True)

    def _engine_failed(self, _msg):
        self._engine_done(False)

    def _engine_done(self, ok):
        if ok:
            self._set_pill(f"●  Model ready  ({self.engine.load_seconds:.1f} s)",
                           "ok")
        else:
            self._set_pill("✖  Model failed to load", "error")
            self.toast(f"Model error: {self.engine.error}", 9000)
        if self.analyze_page.analyze_btn.isEnabled():
            self.analyze_page.analyze_btn.setText("Analyze Audio")
        if self.stack.currentWidget() is self.dashboard:
            self.dashboard.refresh()
        self.engineFinished.emit(ok)

    def _set_pill(self, text, state):
        self.pill.setText(text)
        self.pill.setProperty("state", state)
        self.pill.style().unpolish(self.pill)
        self.pill.style().polish(self.pill)

    # ---------------------------------------------------------- helpers
    def threshold(self):
        return float(self.settings.get("confidence_threshold"))

    def classes(self):
        return list(dict.fromkeys(
            list(self.engine.classes or sorted(self.per_class)) + EXTRA_NAMES
            + list(self.engine.custom.counts())))

    def reliability_text(self, category):
        if category.startswith(TAUGHT):
            return "A sound you taught, matched by similarity."
        if category == UNKNOWN:
            return ""
        c = self.per_class.get(category)
        if not c:
            return "Extra sound from the model: accuracy not measured yet."
        return (f"When the model says \"{pretty(category)}\", it was right "
                f"{c['precision']:.0%} of the time in testing "
                f"({c['times_predicted']} predictions).")

    def headline_text(self):
        h = self.headline
        if not h.get("esc_accuracy"):
            return ""
        return (f"Tested accuracy: ESC-50 {h['esc_accuracy']:.1%}, "
                f"FSD50K {h['fsd_accuracy']:.1%}.")

    def microphone_name(self):
        if self._mic_name is None:
            try:
                import sounddevice as sd
                dev = self.settings.get("mic_device")
                info = sd.query_devices(dev, kind="input")
                self._mic_name = f"✔ {info['name']}"
            except Exception as exc:
                self._mic_name = f"✖ not available ({exc.__class__.__name__})"
        return self._mic_name

    def open_in_analyzer(self, path):
        self.go("Analyze File")
        self.analyze_page.open_file(path)

    def flash_window(self):
        QApplication.alert(self, 3000)

    def history_changed(self):
        if self.stack.currentWidget() is self.dashboard:
            self.dashboard.refresh()

    def toast(self, text, ms=3500):
        self.toast_lbl.setText(text)
        self.toast_lbl.adjustSize()
        root = self.centralWidget()
        self.toast_lbl.move(root.width() - self.toast_lbl.width() - 28,
                            root.height() - self.toast_lbl.height() - 28)
        self.toast_lbl.raise_()
        self.toast_lbl.show()
        self.toast_timer.start(ms)

    def closeEvent(self, e):
        for page in self.pages.values():
            if hasattr(page, "shutdown"):
                page.shutdown()
        self.settings.save()
        super().closeEvent(e)


# ------------------------------------------------------------- startup
def app_pixmap(size):
    """Simple generated logo: rounded square with sound bars."""
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor("#4f8cff"))
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(0, 0, size, size, size * 0.24, size * 0.24)
    p.setBrush(QColor("white"))
    heights = [0.30, 0.55, 0.80, 0.55, 0.30]
    bw = size / 11
    for i, hgt in enumerate(heights):
        x = size * 0.18 + i * bw * 1.6
        bh = size * hgt * 0.75
        p.drawRoundedRect(int(x), int((size - bh) / 2), int(bw), int(bh),
                          bw / 2, bw / 2)
    p.end()
    return pm


def splash_pixmap():
    pm = QPixmap(560, 320)
    pm.fill(QColor("#0e1320"))
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.drawPixmap(40, 50, app_pixmap(84))
    p.setPen(QColor("white"))
    f = QFont("Segoe UI", 26)
    f.setBold(True)
    p.setFont(f)
    p.drawText(144, 92, APP_NAME)
    p.setPen(QColor("#8c97ad"))
    p.setFont(QFont("Segoe UI", 11))
    p.drawText(146, 122, "Environmental Sound Recognition")
    p.drawText(40, 200, f"{model_name()}  •  50 categories  •  live detection")
    p.end()
    return pm


def run():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    pg.setConfigOptions(antialias=True, imageAxisOrder="row-major")
    settings = Settings()
    theme.CURRENT = settings.get("theme")
    app.setStyleSheet(theme.stylesheet(theme.CURRENT))

    splash = QSplashScreen(splash_pixmap())
    splash.show()
    splash.showMessage("Starting...",
                       Qt.AlignBottom | Qt.AlignHCenter, QColor("#8c97ad"))
    app.processEvents()

    win = MainWindow()
    # Open the window straight away; the model keeps loading in the
    # background (header shows "Loading model" until it is ready).
    win.showMaximized()
    splash.finish(win)
    return app.exec()
