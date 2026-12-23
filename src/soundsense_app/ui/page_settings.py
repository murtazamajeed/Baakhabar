"""Settings page (all values saved immediately to app_data/settings.json)."""

import os
import subprocess
import sys

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox,
                               QFormLayout, QGridLayout, QHBoxLayout,
                               QLineEdit, QMessageBox, QPushButton,
                               QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from .. import config
from ..config import pretty
from ..live import list_input_devices
from .widgets import card, label


class SettingsPage(QWidget):
    title = "Settings"
    subtitle = "Microphone, detection, alerts and your details"

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.s = app.settings
        self.setObjectName("Page")
        self._build()

    def _section(self, lay, title):
        c, cl = card(title)
        form = QFormLayout()
        form.setHorizontalSpacing(24)
        form.setVerticalSpacing(10)
        cl.addLayout(form)
        lay.addWidget(c)
        return form, cl

    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        body = QWidget()
        body.setObjectName("Page")
        scroll.setWidget(body)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(26, 22, 26, 26)
        lay.setSpacing(16)

        # microphone + live
        f, _ = self._section(lay, "Microphone & live detection")
        self.mic = QComboBox()
        self._load_mics()
        self.mic.currentIndexChanged.connect(self._mic_changed)
        f.addRow("Microphone", self.mic)
        self.window = self._dspin(1, 10, 0.5, "live_window", " s")
        f.addRow("Audio per prediction", self.window)
        self.hop = self._dspin(0.5, 5, 0.5, "live_hop", " s")
        f.addRow("Prediction every", self.hop)
        self.smooth = self._ispin(1, 10, "live_smooth", " window(s)")
        f.addRow("Smoothing", self.smooth)
        f.addRow("", label("Live changes apply the next time you press "
                           "Start Listening.", "Muted"))

        # recognition
        f, _ = self._section(lay, "Recognition")
        self.thr = self._dspin(0.1, 0.95, 0.05, "confidence_threshold", "",
                               decimals=2)
        f.addRow("Confidence threshold", self.thr)
        f.addRow("", label("Below this the result is marked low confidence "
                           "and shows '?' instead of a photo.", "Muted"))
        self.seg = self._dspin(1, 30, 1, "timeline_window", " s")
        f.addRow("Timeline segment length", self.seg)
        self.hp = self._ispin(50, 400, "wind_highpass_hz", " Hz")
        f.addRow("Wind filter cut-off", self.hp)

        # alerts
        f, cl = self._section(lay, "Alerts (Live Monitor)")
        self.alerts_on = self._check("alerts_enabled", "Enable alerts")
        f.addRow("", self.alerts_on)
        self.alert_sound = self._check("alert_sound", "Play a beep")
        f.addRow("", self.alert_sound)
        self.alert_flash = self._check(
            "alert_flash", "Flash the whole screen (for deaf or hard of "
            "hearing users)")
        f.addRow("", self.alert_flash)
        self.alert_conf = self._dspin(0.3, 0.99, 0.05, "alert_min_confidence",
                                      "", decimals=2)
        f.addRow("Minimum confidence", self.alert_conf)
        self.cool = self._ispin(0, 300, "alert_cooldown_s", " s")
        f.addRow("Repeat the same alert after", self.cool)
        cl.addWidget(label("Alert me for:", "Muted"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        chosen = set(self.s.get("alert_categories") or [])
        self.alert_boxes = {}
        for i, c in enumerate(sorted(self.app.classes())):
            cb = QCheckBox(pretty(c))
            cb.setChecked(c in chosen)
            cb.toggled.connect(self._alerts_changed)
            self.alert_boxes[c] = cb
            grid.addWidget(cb, i // 5, i % 5)
        cl.addLayout(grid)

        # taught sounds
        t_card, tl = card("Sounds you taught")
        self.taught = QVBoxLayout()
        tl.addLayout(self.taught)
        lay.addWidget(t_card)

        # profile
        f, _ = self._section(lay, "Project details (shown in About)")
        for key, name in (("user_name", "Your name"),
                          ("institution", "University / institution"),
                          ("supervisor", "Supervisor")):
            e = QLineEdit(self.s.get(key) or "")
            e.editingFinished.connect(
                lambda k=key, w=e: self.s.set(k, w.text().strip()))
            f.addRow(name, e)

        # data
        d_card, dl = card("Data")
        row = QHBoxLayout()
        for text, fn, obj in (("Open data folder", self._open_data, None),
                              ("Reset all settings", self._reset, None),
                              ("Clear history", self._clear_history,
                               "Danger")):
            b = QPushButton(text)
            if obj:
                b.setObjectName(obj)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        dl.addLayout(row)
        dl.addWidget(label(f"Settings, history, recordings and exports are "
                           f"stored in {config.APP_DATA}", "Muted",
                           wrap=True))
        lay.addWidget(d_card)
        lay.addStretch(1)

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
        self.app._mic_name = None
        live = self.app.pages.get("Live Monitor")
        if hasattr(live, "load_devices"):
            live.load_devices()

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
                "None yet. Use 'Teach this sound' on Analyze File or Live "
                "Monitor.", "Muted", wrap=True))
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
        self.app.toast("Settings reset - reopen the app to refresh all pages")

    def _clear_history(self):
        if QMessageBox.question(self, "Clear history",
                                "Delete ALL saved analyses?") \
                != QMessageBox.Yes:
            return
        self.app.history.clear()
        self.app.history_changed()
        self.app.toast("History cleared")
