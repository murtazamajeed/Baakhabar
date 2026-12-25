"""Settings page: General, Alerts, Sounds and About."""

import os
import subprocess
import sys

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox,
                               QFormLayout, QGridLayout, QHBoxLayout,
                               QLineEdit, QListWidget, QMessageBox,
                               QPushButton, QScrollArea, QSpinBox, QTabWidget,
                               QVBoxLayout, QWidget)

from .. import APP_NAME, APP_VERSION, config
from ..config import pretty
from ..live import list_input_devices
from .widgets import card, label
from baakhabar_panns import model_name


class SettingsPage(QWidget):
    title = "Settings"

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.s = app.settings
        self.setObjectName("Page")
        self._build()

    def _tab(self, tabs, name):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        body.setObjectName("Page")
        scroll.setWidget(body)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(4, 16, 4, 8)
        lay.setSpacing(16)
        tabs.addTab(scroll, name)
        return lay

    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(28, 16, 28, 20)
        tabs = QTabWidget()
        outer.addWidget(tabs)

        # ---- general
        lay = self._tab(tabs, "General")
        c, cl = card()
        f = QFormLayout()
        f.setHorizontalSpacing(24)
        f.setVerticalSpacing(14)
        cl.addLayout(f)
        self.theme_box = QComboBox()
        self.theme_box.addItem("Dark", "dark")
        self.theme_box.addItem("Light", "light")
        self.theme_box.setCurrentIndex(
            max(0, self.theme_box.findData(self.s.get("theme"))))
        self.theme_box.currentIndexChanged.connect(
            lambda _: self.app.set_theme(self.theme_box.currentData()))
        f.addRow("Look", self.theme_box)
        self.mic = QComboBox()
        self._load_mics()
        self.mic.currentIndexChanged.connect(self._mic_changed)
        f.addRow("Microphone", self.mic)
        self.thr = self._dspin(0.1, 0.95, 0.05, "confidence_threshold", "",
                               decimals=2)
        f.addRow("Say 'Not sure' below", self.thr)
        self.wind = QCheckBox("Reduce wind noise")
        self.wind.setChecked(self.app.filters.wind())
        self.wind.toggled.connect(self.app.filters.set_wind)
        f.addRow("", self.wind)
        active = set(self.app.filters.groups())
        for name, cats in self.app.groups.items():
            cb = QCheckBox(f"Ignore {name.lower()}")
            cb.setToolTip("Hides: " + ", ".join(pretty(x) for x in cats))
            cb.setChecked(name in active)
            cb.toggled.connect(
                lambda on, n=name: self.app.filters.set_group(n, on))
            f.addRow("", cb)
        lay.addWidget(c)
        row = QHBoxLayout()
        for text, fn in (("Open data folder", self._open_data),
                         ("Reset settings", self._reset)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addStretch(1)

        # ---- alerts
        lay = self._tab(tabs, "Alerts")
        c, cl = card()
        for attr, key, text in (
                ("alerts_on", "alerts_enabled", "Alerts on"),
                ("alert_sound", "alert_sound", "Beep"),
                ("alert_flash", "alert_flash",
                 "Flash the whole screen (for deaf or hard of hearing)")):
            setattr(self, attr, self._check(key, text))
            cl.addWidget(getattr(self, attr))
        cl.addWidget(label("Alert me for:", "Muted"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        chosen = set(self.s.get("alert_categories") or [])
        self.alert_boxes = {}
        for i, name in enumerate(sorted(self.app.classes())):
            cb = QCheckBox(pretty(name))
            cb.setChecked(name in chosen)
            cb.toggled.connect(self._alerts_changed)
            self.alert_boxes[name] = cb
            grid.addWidget(cb, i // 2, i % 2)
        cl.addLayout(grid)
        lay.addWidget(c)
        lay.addStretch(1)

        # ---- sounds
        lay = self._tab(tabs, "Sounds")
        t_card, tl = card("Sounds you taught")
        self.taught = QVBoxLayout()
        tl.addLayout(self.taught)
        lay.addWidget(t_card)
        a_card, al = card("All sounds")
        search = QLineEdit()
        search.setPlaceholderText("Search a sound...")
        al.addWidget(search)
        self.sound_list = QListWidget()
        self.sound_list.setMinimumHeight(260)
        self.sound_list.addItems(sorted(pretty(x) for x in self.app.classes()))
        search.textChanged.connect(self._filter_sounds)
        al.addWidget(self.sound_list)
        lay.addWidget(a_card)

        # ---- about
        lay = self._tab(tabs, "About")
        c, cl = card()
        cl.addWidget(label(f"{APP_NAME}  v{APP_VERSION}", "Big"))
        who = self.s.get("user_name")
        for text in (
                "Tells you which everyday sound it hears, from the "
                "microphone or an audio file.",
                f"Developed by {who}" if who else "",
                f"Model: {model_name()} (pretrained on AudioSet) with "
                "Logistic Regression.",
                self.app.headline_text(),
                "Data: ESC-50 (K. J. Piczak, CC BY-NC 3.0), FSD50K "
                "(E. Fonseca et al., Creative Commons), PANNs (Q. Kong et "
                "al.). Photo credits: assets/category_images/credits.csv",
                "Limits: it can be wrong, it follows the loudest sound, and "
                "it does not catch every unfamiliar sound."):
            if text:
                cl.addWidget(label(text, None, wrap=True))
        lay.addWidget(c)
        lay.addStretch(1)

    def _filter_sounds(self, text):
        text = text.strip().lower()
        for i in range(self.sound_list.count()):
            item = self.sound_list.item(i)
            item.setHidden(text not in item.text().lower())

    # ---------------------------------------------------------- helpers
    def _dspin(self, lo, hi, step, key, suffix, decimals=1):
        w = QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setSingleStep(step)
        w.setDecimals(decimals)
        w.setSuffix(suffix)
        w.setValue(float(self.s.get(key)))
        w.valueChanged.connect(lambda v, k=key: self.s.set(k, float(v)))
        return w

    def _ispin(self, lo, hi, key, suffix):
        w = QSpinBox()
        w.setRange(lo, hi)
        w.setSuffix(suffix)
        w.setValue(int(self.s.get(key)))
        w.valueChanged.connect(lambda v, k=key: self.s.set(k, int(v)))
        return w

    def _check(self, key, text):
        w = QCheckBox(text)
        w.setChecked(bool(self.s.get(key)))
        w.toggled.connect(lambda v, k=key: self.s.set(k, bool(v)))
        return w

    def _load_mics(self):
        self.mic.blockSignals(True)
        self.mic.clear()
        self.mic.addItem("System default microphone", None)
        for idx, name, sr in list_input_devices():
            self.mic.addItem(f"{name}  ({sr} Hz)", idx)
        pos = self.mic.findData(self.s.get("mic_device"))
        self.mic.setCurrentIndex(pos if pos >= 0 else 0)
        self.mic.blockSignals(False)

    def _mic_changed(self, _i):
        self.s.set("mic_device", self.mic.currentData())

    def showEvent(self, e):
        self._load_taught()
        super().showEvent(e)

    def _load_taught(self):
        while self.taught.count():
            w = self.taught.takeAt(0).widget()
            if w:
                w.deleteLater()
        counts = self.app.engine.custom.counts()
        if not counts:
            self.taught.addWidget(label(
                "None yet. Use 'Teach this sound' on Listen or File.",
                "Muted", wrap=True))
        for key, n in counts.items():
            b = QPushButton(f"Forget {pretty(key)}  ({n} example(s))")
            b.clicked.connect(lambda _=False, k=key: self._forget(k))
            self.taught.addWidget(b)

    def _forget(self, key):
        if QMessageBox.question(self, "Forget sound",
                                f"Forget {pretty(key)}?") != QMessageBox.Yes:
            return
        self.app.engine.custom.delete(key)
        self.s.set("alert_categories", [
            c for c in self.s.get("alert_categories") or [] if c != key])
        self._load_taught()

    def _alerts_changed(self, *_):
        # Sounds taught after this page was built have no box: keep them.
        other = set(self.s.get("alert_categories") or []) - set(
            self.alert_boxes)
        self.s.set("alert_categories",
                   sorted(other | {c for c, cb in self.alert_boxes.items()
                                   if cb.isChecked()}))

    def _open_data(self):
        config.APP_DATA.mkdir(parents=True, exist_ok=True)
        path = str(config.APP_DATA)
        if os.name == "nt":
            os.startfile(path)  # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])

    def _reset(self):
        if QMessageBox.question(self, "Reset settings",
                                "Restore all settings to their defaults?") \
                != QMessageBox.Yes:
            return
        self.s.reset()
        self.app.set_theme(self.s.get("theme"))
        self.app.toast("Settings reset - reopen the app to see all of them")
