"""Live Monitor: microphone waveform, spectrogram, meter, detection,
alerts, event log and session recording."""

import csv
import math
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox,
                               QFileDialog, QHBoxLayout, QHeaderView,
                               QMessageBox, QPushButton, QScrollArea,
                               QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

from .. import config
from ..alerts import AlertManager
from ..config import pretty
from baakhabar_extra import TAUGHT, UNKNOWN
from baakhabar_panns import PANNS_SR
from .dialogs import FlashAlert, save_file, teach_sound, wrong_answer
from ..engine import filter_ranking
from ..live import LiveSession, list_input_devices
from ..spectrogram import LiveMel
from . import theme
from .widgets import (ConfidenceGauge, FilterPanel, PhotoView, TopBars,
                      _plot_widget, _spectrogram_lut, card, label)

pal = lambda: theme.PALETTES[theme.CURRENT]  # noqa: E731
DB_FLOOR = -60.0
WAVE_SECONDS = 4


class LevelMeter(QWidget):
    """Horizontal dBFS meter with peak hold."""

    def __init__(self):
        super().__init__()
        self.db = None
        self.peak = None
        self.peak_t = 0
        self.setMinimumHeight(22)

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
    title = "Live Monitor"
    subtitle = "Listen through the microphone and identify sounds in real time"

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.setObjectName("Page")
        self.session = None
        self.mel = None
        self.env = deque(maxlen=WAVE_SECONDS * 10 * 40)
        self.alerts = AlertManager(app.settings)
        self.counts = Counter()
        self.last_logged = None
        self.last_sound = None      # (audio, what the app said)
        self.flash = None
        self.started_at = None
        self.bridge = Bridge()
        self.bridge.audio.connect(self._on_audio)
        self.bridge.result.connect(self._on_result)
        self.bridge.error.connect(self._on_error)
        self.bridge.stopped.connect(self._on_stopped)
        self._build()

    # ---------------------------------------------------------------- UI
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

        # controls
        ctl_card, cl = card("Microphone")
        row = QHBoxLayout()
        row.setSpacing(12)
        self.mic = QComboBox()
        self.mic.setMinimumWidth(320)
        self.mic.currentIndexChanged.connect(self._mic_changed)
        self.refresh_btn = QPushButton("↻")
        self.refresh_btn.setToolTip("Refresh microphone list")
        self.refresh_btn.setFixedWidth(44)
        self.refresh_btn.clicked.connect(self.load_devices)
        self.start_btn = QPushButton("◉  Start Listening")
        self.start_btn.setObjectName("Primary")
        self.start_btn.setMinimumHeight(44)
        self.start_btn.setMinimumWidth(200)
        self.start_btn.clicked.connect(self.toggle)
        self.rec_btn = QPushButton("●  Record")
        self.rec_btn.setToolTip("Save the microphone audio as a WAV file")
        self.rec_btn.setEnabled(False)
        self.rec_btn.clicked.connect(self.toggle_record)
        row.addWidget(label("Input", "Muted"))
        row.addWidget(self.mic, 2)
        row.addWidget(self.refresh_btn)
        row.addStretch(1)
        row.addWidget(self.rec_btn)
        row.addWidget(self.start_btn)
        cl.addLayout(row)
        self.status = label("Press Start Listening to begin.", "Muted")
        cl.addWidget(self.status)
        fix = QHBoxLayout()
        self.teach_btn = QPushButton("Teach the last sound")
        self.teach_btn.clicked.connect(self.teach)
        self.wrong_btn = QPushButton("Wrong answer?")
        self.wrong_btn.clicked.connect(self.report_wrong)
        for b in (self.teach_btn, self.wrong_btn):
            b.setEnabled(False)
            fix.addWidget(b)
        fix.addStretch(1)
        cl.addLayout(fix)
        lay.addWidget(ctl_card)

        # alert banner
        self.banner = label("", None, wrap=True)
        self.banner.setVisible(False)
        self.banner.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.banner)

        # visuals
        vis_card, vl = card("Microphone input")
        self.wave = _plot_widget()
        self.wave.setFixedHeight(100)
        self.wave.hideAxis("left")
        self.wave.hideAxis("bottom")
        self.wave.setYRange(-0.6, 0.6, padding=0)
        self.wave.setXRange(0, 1, padding=0)
        self.wave_curve_hi = pg.PlotDataItem(pen=pg.mkPen(pal()["wave"]))
        self.wave_curve_lo = pg.PlotDataItem(pen=pg.mkPen(pal()["wave"]))
        self.wave_fill = pg.FillBetweenItem(self.wave_curve_hi,
                                            self.wave_curve_lo,
                                            brush=pg.mkBrush(pal()["wave"]))
        for it in (self.wave_curve_hi, self.wave_curve_lo, self.wave_fill):
            self.wave.addItem(it)
        vl.addWidget(self.wave)
        self.spec = _plot_widget()
        self.spec.setFixedHeight(150)
        self.spec.hideAxis("bottom")
        self.spec.getAxis("left").setWidth(42)
        self.spec_img = pg.ImageItem()
        self.spec_img.setLookupTable(_spectrogram_lut())
        self.spec.addItem(self.spec_img)
        vl.addWidget(self.spec)
        mrow = QHBoxLayout()
        mrow.addWidget(label("Intensity", "Muted"))
        self.meter = LevelMeter()
        mrow.addWidget(self.meter, 1)
        self.db_lbl = label("-- dB", None)
        self.db_lbl.setMinimumWidth(150)
        mrow.addWidget(self.db_lbl)
        vl.addLayout(mrow)
        lay.addWidget(vis_card)

        lay.addWidget(FilterPanel(self.app.filters, self.app.groups,
                                  "(applied live)"))

        # detection
        det = QHBoxLayout()
        det.setSpacing(16)
        now_card, nl = card("Hearing now")
        top = QHBoxLayout()
        top.setSpacing(18)
        self.photo = PhotoView()
        top.addWidget(self.photo)
        tx = QVBoxLayout()
        self.now_name = label("Not listening", "Big")
        self.now_detail = label("", "Muted", wrap=True)
        self.now_reliab = label("", "Good", wrap=True)
        for w in (self.now_name, self.now_detail, self.now_reliab):
            tx.addWidget(w)
        tx.addStretch(1)
        top.addLayout(tx, 1)
        self.gauge = ConfidenceGauge(threshold=self.app.threshold())
        top.addWidget(self.gauge)
        nl.addLayout(top)
        det.addWidget(now_card, 3)
        bars_card, bl = card("Top 5 right now")
        self.bars = TopBars(rows=5)
        bl.addWidget(self.bars)
        bl.addStretch(1)
        det.addWidget(bars_card, 2)
        lay.addLayout(det)

        # log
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
        self.table.setMinimumHeight(220)
        ll.addWidget(self.table)
        brow = QHBoxLayout()
        self.summary = label("", "Muted", wrap=True)
        brow.addWidget(self.summary, 1)
        for text, fn in (("Export log (CSV)", self.export_log),
                         ("Clear log", self.clear_log)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            brow.addWidget(b)
        ll.addLayout(brow)
        lay.addWidget(log_card)
        lay.addStretch(1)

        self.load_devices()

    # ----------------------------------------------------------- devices
    def load_devices(self):
        current = self.app.settings.get("mic_device")
        self.mic.blockSignals(True)
        self.mic.clear()
        self.mic.addItem("System default microphone", None)
        for idx, name, sr in list_input_devices():
            self.mic.addItem(f"{name}  ({sr} Hz)", idx)
        pos = self.mic.findData(current)
        self.mic.setCurrentIndex(pos if pos >= 0 else 0)
        self.mic.blockSignals(False)

    def _mic_changed(self, _i):
        self.app.settings.set("mic_device", self.mic.currentData())
        self.app._mic_name = None
        if self.session and self.session.is_running():
            self.status.setText("Microphone changed - press Stop and Start "
                                "again to use it.")

    # ------------------------------------------------------------ control
    def toggle(self):
        if self.session and self.session.is_running():
            self.status.setText("Stopping...")
            self.start_btn.setEnabled(False)
            if self.session.recording:
                self.toggle_record()
            self.session.stop()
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
        self.mel = None
        self.env.clear()
        self.alerts.reset()
        self.last_logged = None
        self.started_at = time.time()
        self.gauge.threshold = self.app.threshold()
        self.start_btn.setText("■  Stop Listening")
        self.start_btn.setObjectName("Danger")
        self._repolish(self.start_btn)
        self.rec_btn.setEnabled(True)
        self.mic.setEnabled(False)
        self.now_name.setText("Starting...")
        self.status.setText("Opening microphone...")
        b = self.bridge
        # Called from the audio thread; emitting a signal of a GUI-thread
        # QObject queues the slot to the GUI thread.
        self.session.start(lambda chunk, sr: b.audio.emit((chunk, sr)),
                           b.result.emit, b.error.emit, b.stopped.emit)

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

    def toggle_record(self):
        if not self.session:
            return
        if not self.session.recording:
            self.session.start_recording()
            self.rec_btn.setText("■  Stop & Save")
            self.app.toast("Recording started")
            return
        path = config.RECORDINGS_DIR / time.strftime(
            "live_%Y%m%d_%H%M%S.wav")
        saved = None
        self.rec_btn.setText("●  Record")
        try:
            saved = self.session.stop_recording(path)
        except OSError as exc:
            QMessageBox.warning(self, "Could not save the recording", str(exc))
        if saved:
            self.app.toast(f"Recording saved: {saved.name}")
            self.status.setText(f"Recording saved to {saved}")

    @staticmethod
    def _repolish(w):
        w.style().unpolish(w)
        w.style().polish(w)

    # ------------------------------------------------- data from thread
    def _on_audio(self, payload):
        chunk, sr = payload if isinstance(payload, tuple) else (payload, None)
        if sr and (self.mel is None or self.mel.sr != sr):
            self.mel = LiveMel(sr)
        rms = float(np.sqrt(np.mean(chunk ** 2))) if chunk.size else 0.0
        db = 20 * math.log10(rms) if rms > 1e-7 else DB_FLOOR
        self.meter.set_db(db)
        word = ("silent" if db < -50 else "quiet" if db < -35 else
                "medium" if db < -20 else "loud" if db < -6 else "very loud")
        self.db_lbl.setText(f"{db:6.1f} dB  {word}")
        parts = np.array_split(chunk, 40)
        self.env.extend((float(p.min()), float(p.max())) for p in parts
                        if p.size)
        pts = np.array(self.env)
        if len(pts):
            n = self.env.maxlen
            x = np.linspace(1 - len(pts) / n, 1, len(pts))
            self.wave_curve_hi.setData(x, pts[:, 1])
            self.wave_curve_lo.setData(x, pts[:, 0])
        if self.mel is not None:
            img = self.mel.push(chunk)
            self.spec_img.setImage(img, levels=(-90, -10), autoLevels=False)
            self.spec_img.setRect(QRectF(0, 0, 1, img.shape[0]))
            self.spec.setXRange(0, 1, padding=0)
            self.spec.setYRange(0, img.shape[0], padding=0)

    def _on_result(self, r):
        if r["status"] == "buffering":
            self.now_name.setText("Listening...")
            self.now_detail.setText(f"Collecting audio {r['filled']:.1f} s")
            self.status.setText(
                f"Listening on microphone ({self.session.sr_in} Hz)"
                + ("  •  REC" if self.session.recording else ""))
            return
        elapsed = time.time() - (self.started_at or time.time())
        self.status.setText(
            f"Listening  •  {int(elapsed // 60)}:{int(elapsed % 60):02d}"
            + (f"  •  wind filter {r['highpass']:g} Hz"
               if r.get("highpass") else "")
            + ("  •  ● REC" if self.session
               and self.session.recording else ""))
        if r["status"] == "quiet":
            self.alerts.quiet()
            self._show_none("(quiet)", "No significant sound.")
            return
        fired = self.alerts.new_alerts(r["ranking"], self.app.threshold())
        for name, p in fired:
            self._log(r["time"], name, p, True)
            self._raise_alert(name, p)
        groups = self.app.filters.groups()
        kept, ignored_p, bg_only = filter_ranking(r["ranking"], groups)
        if r.get("audio") is not None:
            self.last_sound = (r["audio"],
                               kept[0][0] if kept else "background")
            self.teach_btn.setEnabled(True)
            self.wrong_btn.setEnabled(True)
        if bg_only or not kept:
            self._show_none("Only background",
                            f"Ignored ({', '.join(groups)}): {ignored_p:.0%}")
            self.bars.set_items(kept[:5])
            return
        if kept[0][0] == UNKNOWN:
            guess, gp = kept[1]
            self.now_name.setText("Unknown sound")
            self.now_detail.setText(
                "Unknown to this application  •  closest guess: "
                f"{pretty(guess)} ({gp:.0%})")
            self.now_reliab.setText("")
            self.photo.show_unknown()
            self.gauge.set_value(None)
            self.bars.set_items(kept[1:6])
            if self.last_logged != UNKNOWN:
                self._log(r["time"], UNKNOWN, 0.0, False)
                self.last_logged = UNKNOWN
            return
        cat, conf = kept[0]
        thr = self.app.threshold()
        low = conf < thr
        self.now_name.setText(pretty(cat) + ("  ?" if low else ""))
        self.now_detail.setText(
            ("Low confidence" if low else "Confident")
            + f"  •  {r['seconds']:.2f} s per prediction"
            + (f"  •  ignored {ignored_p:.0%}" if groups and
               ignored_p >= 0.01 else ""))
        self.now_reliab.setText(self.app.reliability_text(cat))
        if low:
            self.photo.show_unknown()
        elif getattr(self.photo, "_mode", None) != ("category", cat):
            self.photo.show_category(cat)
        taught = cat.startswith(TAUGHT)
        if taught:
            self.now_detail.setText("Matches a sound you taught.")
        self.gauge.set_value(None if taught else conf)
        self.bars.set_items(kept[:5])
        if not low and cat != self.last_logged:
            if cat not in [name for name, _ in fired]:
                self._log(r["time"], cat, conf, False)
            self.last_logged = cat

    def _show_none(self, title, detail):
        self.now_name.setText(title)
        self.now_detail.setText(detail)
        self.now_reliab.setText("")
        self.photo.clear_photo()
        self.gauge.set_value(None)
        self.bars.set_items([])
        self.last_logged = None

    def _log(self, ts, cat, conf, alert):
        self.counts[cat] += 1
        self.table.insertRow(0)
        vals = [ts, pretty(cat), "-" if cat == UNKNOWN else f"{conf:.0%}",
                "⚠ ALERT" if alert else ""]
        for j, v in enumerate(vals):
            item = QTableWidgetItem(v)
            if alert:
                item.setForeground(QColor(pal()["danger"]))
            self.table.setItem(0, j, item)
        if self.table.rowCount() > 500:
            self.table.removeRow(self.table.rowCount() - 1)
        conf = None if cat == UNKNOWN else conf
        self.app.history.add("live", cat, conf,
                             [] if cat == UNKNOWN else [(cat, conf)],
                             note="alert" if alert else None)
        self.summary.setText("This session: " + ", ".join(
            f"{pretty(c)} ×{n}" for c, n in self.counts.most_common(6)))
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
        self.start_btn.setText("◉  Start Listening")
        self.start_btn.setObjectName("Primary")
        self._repolish(self.start_btn)
        self.rec_btn.setEnabled(False)
        self.rec_btn.setText("●  Record")
        self.mic.setEnabled(True)
        self._show_none("Not listening", "")
        self.meter.set_db(None)
        self.db_lbl.setText("-- dB")
        self.status.setText("Stopped.")
        self.banner.setVisible(False)

    # -------------------------------------------------------------- log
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
                    w.writerow([self.table.item(i, j).text() if
                                self.table.item(i, j) else ""
                                for j in range(4)])

        if save_file(self, write):
            self.app.toast("Log exported")

    def clear_log(self):
        self.table.setRowCount(0)
        self.counts.clear()
        self.summary.setText("")
        self.banner.setVisible(False)

    def apply_theme(self):
        for w in (self.wave, self.spec):
            w.setBackground(pal()["plot_bg"])
        for it in (self.wave_curve_hi, self.wave_curve_lo):
            it.setPen(pg.mkPen(pal()["wave"]))
        self.wave_fill.setBrush(pg.mkBrush(pal()["wave"]))

    def shutdown(self):
        if self.session and self.session.is_running():
            if self.session.recording:
                self.toggle_record()
            self.session.stop()
