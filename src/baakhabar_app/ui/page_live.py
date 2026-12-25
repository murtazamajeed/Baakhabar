"""Listen page: one button, what is heard now, and the event log."""

import csv
import math
import time
from collections import Counter

import numpy as np
from PySide6.QtCore import QObject, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QFileDialog,
                               QHBoxLayout, QHeaderView, QMessageBox,
                               QPushButton, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from .. import config
from ..alerts import AlertManager
from ..config import pretty
from baakhabar_extra import TAUGHT, UNKNOWN
from baakhabar_panns import PANNS_SR
from .dialogs import FlashAlert, save_file, teach_sound, wrong_answer
from ..engine import filter_ranking
from ..live import LiveSession
from . import theme
from .widgets import PhotoView, card, label

pal = lambda: theme.PALETTES[theme.CURRENT]  # noqa: E731
DB_FLOOR = -60.0


class LevelMeter(QWidget):
    """Horizontal dBFS meter with peak hold."""

    def __init__(self):
        super().__init__()
        self.db = None
        self.peak = None
        self.peak_t = 0
        self.setFixedHeight(8)

    def set_db(self, db):
        self.db = db
        now = time.time()
        if db is not None and (self.peak is None or db > self.peak
                               or now - self.peak_t > 1.5):
            self.peak, self.peak_t = db, now
        if db is None:
            self.peak = None
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = pal()
        w, h = self.width(), self.height()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(c["card_alt"]))
        p.drawRoundedRect(QRectF(0, 0, w, h), 7, 7)
        if self.db is None:
            return
        frac = float(np.clip((self.db - DB_FLOOR) / -DB_FLOOR, 0, 1))
        col = (c["success"] if self.db < -20 else
               c["warning"] if self.db < -6 else c["danger"])
        p.setBrush(QColor(col))
        p.drawRoundedRect(QRectF(0, 0, max(6, w * frac), h), 7, 7)
        if self.peak is not None:
            px = w * float(np.clip((self.peak - DB_FLOOR) / -DB_FLOOR, 0, 1))
            p.setBrush(QColor(c["text"]))
            p.drawRect(QRectF(px - 1.5, 2, 3, h - 4))


class Bridge(QObject):
    """Carries data from the audio thread to the GUI thread (queued)."""
    audio = Signal(object)
    result = Signal(object)
    error = Signal(str)
    stopped = Signal()


class LivePage(QWidget):
    title = "Listen"

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.setObjectName("Page")
        self.session = None
        self.alerts = AlertManager(app.settings)
        self.counts = Counter()
        self.last_logged = None
        self.last_sound = None      # (audio, what the app said)
        self.flash = None
        self.bridge = Bridge()
        self.bridge.audio.connect(self._on_audio)
        self.bridge.result.connect(self._on_result)
        self.bridge.error.connect(self._on_error)
        self.bridge.stopped.connect(self._on_stopped)
        self._build()

    # ---------------------------------------------------------------- UI
    def _build(self):
        outer = QHBoxLayout(self)
        outer.setContentsMargins(28, 24, 28, 24)
        outer.addStretch(1)
        column = QWidget()
        column.setObjectName("Page")
        column.setMaximumWidth(720)
        lay = QVBoxLayout(column)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(16)
        outer.addWidget(column, 8)
        outer.addStretch(1)

        self.banner = label("", None, wrap=True)
        self.banner.setVisible(False)
        self.banner.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.banner)

        now, nl = card(margins=(28, 28, 28, 24), spacing=12)
        self.photo = PhotoView(QSize(220, 160))
        self.photo.setVisible(False)
        nl.addWidget(self.photo, 0, Qt.AlignHCenter)
        self.now_name = label("Ready when you are", "Big", wrap=True)
        self.now_detail = label("Start listening, open a file, or drag one here.",
                                "Muted", wrap=True)
        for w in (self.now_name, self.now_detail):
            w.setAlignment(Qt.AlignCenter)
            nl.addWidget(w)
        self.meter = LevelMeter()
        nl.addWidget(self.meter)
        self.start_btn = QPushButton("Start listening")
        self.start_btn.setObjectName("Primary")
        self.start_btn.setMinimumHeight(54)
        self.start_btn.clicked.connect(self.toggle)
        fix = QHBoxLayout()
        fix.addStretch(1)
        self.teach_btn = QPushButton("Teach this sound")
        self.teach_btn.clicked.connect(self.teach)
        self.wrong_btn = QPushButton("Wrong answer?")
        self.wrong_btn.clicked.connect(self.report_wrong)
        for b in (self.teach_btn, self.wrong_btn):
            b.setObjectName("Link")
            b.setVisible(False)
            fix.addWidget(b)
        fix.addStretch(1)
        nl.addLayout(fix)
        lay.addWidget(now)

        log_card, ll = card("Event log")
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Time", "Sound", "Confidence",
                                              "Alert"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.Stretch)
        self.table.setMinimumHeight(170)
        ll.addWidget(self.table)
        brow = QHBoxLayout()
        self.summary = label("", "Muted", wrap=True)
        brow.addWidget(self.summary, 1)
        for text, fn in (("Export log", self.export_log),
                         ("Clear log", self.clear_log)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            brow.addWidget(b)
        ll.addLayout(brow)
        lay.addWidget(log_card, 1)

    # ------------------------------------------------------------ control
    def toggle(self):
        if self.session and self.session.is_running():
            self.stop()
            return
        if not self.app.engine.ready:
            QMessageBox.information(self, "Model loading",
                                    "The model is still loading. Please wait "
                                    "a few seconds and try again.")
            return
        s = self.app.settings
        self.session = LiveSession(
            self.app.engine, device=s.get("mic_device"),
            window=float(s.get("live_window")), hop=float(s.get("live_hop")),
            smooth=int(s.get("live_smooth")),
            highpass_hz=self.app.filters.highpass_hz())
        self.app.filters.changed.connect(self._filters_changed)
        self.alerts.reset()
        self.last_logged = None
        self.start_btn.setText("Stop")
        self.start_btn.setObjectName("Danger")
        self._repolish(self.start_btn)
        self.now_name.setText("Listening...")
        self.now_detail.setText("")
        b = self.bridge
        # Called from the audio thread; emitting a signal of a GUI-thread
        # QObject queues the slot to the GUI thread.
        self.session.start(lambda chunk, sr: b.audio.emit((chunk, sr)),
                           b.result.emit, b.error.emit, b.stopped.emit)

    def stop(self):
        if self.session and self.session.is_running():
            self.start_btn.setEnabled(False)
            self.session.stop()

    def teach(self):
        if self.last_sound:       # taken now; listening goes on meanwhile
            teach_sound(self, self.app, self.last_sound[0])

    def report_wrong(self):
        if self.last_sound:
            audio, heard = self.last_sound
            wrong_answer(self, self.app, audio, PANNS_SR, heard)

    def _filters_changed(self):
        if self.session:
            self.session.highpass_hz = self.app.filters.highpass_hz()

    @staticmethod
    def _repolish(w):
        w.style().unpolish(w)
        w.style().polish(w)

    # ------------------------------------------------- data from thread
    def _on_audio(self, payload):
        chunk, _sr = payload
        rms = float(np.sqrt(np.mean(chunk ** 2))) if chunk.size else 0.0
        self.meter.set_db(20 * math.log10(rms) if rms > 1e-7 else DB_FLOOR)

    def _on_result(self, r):
        if r["status"] == "buffering":
            self.now_name.setText("Listening...")
            return
        if r["status"] == "quiet":
            self.alerts.quiet()
            self._show_none("Quiet", "No sound right now.")
            return
        fired = self.alerts.new_alerts(
            r["ranking"], self.app.threshold(),
            base=set(self.app.engine.classes or ()))
        for name, p in fired:
            self._log(r["time"], name, p, True)
            self._raise_alert(name, p)
        kept, _ignored, bg_only = filter_ranking(r["ranking"],
                                                 self.app.filters.groups())
        if r.get("audio") is not None:
            self.last_sound = (r["audio"],
                               kept[0][0] if kept else "background")
            self.teach_btn.setVisible(True)
            self.wrong_btn.setVisible(True)
        if bg_only or not kept:
            self._show_none("Background noise", "")
            return
        if kept[0][0] == UNKNOWN:
            guess, gp = kept[1]
            self.now_name.setText("Unknown sound")
            self.now_detail.setText(
                f"Closest guess: {pretty(guess)} ({gp:.0%})")
            self.photo.show_unknown()
            self.photo.setVisible(False)
            if self.last_logged != UNKNOWN:
                self._log(r["time"], UNKNOWN, 0.0, False)
                self.last_logged = UNKNOWN
            return
        cat, conf = kept[0]
        low = conf < self.app.threshold()
        self.now_name.setText(pretty(cat))
        if cat.startswith(TAUGHT):
            self.now_detail.setText("Matches a sound you taught")
        else:
            self.now_detail.setText(
                f"{'Not sure' if low else 'Sure'}  •  {conf:.0%}")
        self._show_photo(None if low else cat)
        if not low and cat != self.last_logged:
            if cat not in [name for name, _ in fired]:
                self._log(r["time"], cat, conf, False)
            self.last_logged = cat

    def _show_photo(self, category):
        """Show a photo only if there is one (no empty box with text)."""
        has = bool(category) and config.category_image_path(category) is not None
        if has:
            self.photo.show_category(category)
        self.photo.setVisible(has)

    def _show_none(self, title, detail):
        self.now_name.setText(title)
        self.now_detail.setText(detail)
        self._show_photo(None)
        self.last_logged = None

    def _log(self, ts, cat, conf, alert):
        self.counts[cat] += 1
        self.table.insertRow(0)
        vals = [ts, pretty(cat), "-" if cat == UNKNOWN else f"{conf:.0%}",
                "ALERT" if alert else ""]
        for j, v in enumerate(vals):
            item = QTableWidgetItem(v)
            if alert:
                item.setForeground(QColor(pal()["danger"]))
            self.table.setItem(0, j, item)
        if self.table.rowCount() > 500:
            self.table.removeRow(self.table.rowCount() - 1)
        self.summary.setText("This session: " + ", ".join(
            f"{pretty(c)} x{n}" for c, n in self.counts.most_common(4)))
        self.app.history.add("live", cat, None if cat == UNKNOWN else conf,
                             [] if cat == UNKNOWN else [(cat, conf)],
                             note="alert" if alert else None)
        self.app.history_changed()

    def _raise_alert(self, cat, conf):
        c = pal()
        self.banner.setText(f"⚠  ALERT: {pretty(cat)} detected "
                            f"({conf:.0%})  •  {time.strftime('%H:%M:%S')}")
        self.banner.setStyleSheet(
            f"background: {c['danger']}; color: white; font-size: 13pt; "
            f"font-weight: 700; border-radius: 12px; padding: 12px;")
        self.banner.setVisible(True)
        self.app.toast(f"⚠ Alert: {pretty(cat)}", 6000)
        if self.app.settings.get("alert_sound"):
            try:
                import winsound
                winsound.Beep(1200, 250)
                winsound.Beep(1600, 250)
            except Exception:
                QApplication.beep()
        self.app.flash_window()
        if self.app.settings.get("alert_flash"):
            self.flash = self.flash or FlashAlert(self)
            self.flash.show_alert(cat)

    def _on_error(self, msg):
        QMessageBox.critical(self, "Microphone error",
                             f"{msg}\n\nCheck that a microphone is connected "
                             "and allowed in Windows privacy settings.")

    def _on_stopped(self):
        try:
            self.app.filters.changed.disconnect(self._filters_changed)
        except (RuntimeError, TypeError):
            pass
        self.start_btn.setEnabled(True)
        self.start_btn.setText("Start listening")
        self.start_btn.setObjectName("Primary")
        self._repolish(self.start_btn)
        self._show_none("Ready when you are", "Stopped.")
        self.meter.set_db(None)
        self.banner.setVisible(False)

    def export_log(self):
        if self.table.rowCount() == 0:
            self.app.toast("The log is empty")
            return
        config.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        default = config.EXPORTS_DIR / time.strftime("live_log_%Y%m%d_%H%M.csv")
        path, _ = QFileDialog.getSaveFileName(self, "Export event log",
                                              str(default), "*.csv")
        if not path:
            return

        def write():
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["time", "sound", "confidence", "alert"])
                for i in range(self.table.rowCount() - 1, -1, -1):
                    w.writerow([self.table.item(i, j).text()
                                for j in range(4)])

        if save_file(self, write):
            self.app.toast("Log exported")

    def clear_log(self):
        """Empties this list only; History keeps everything."""
        self.table.setRowCount(0)
        self.counts.clear()
        self.summary.setText("")
        self.banner.setVisible(False)

    def shutdown(self):
        if self.session and self.session.is_running():
            self.session.stop()
