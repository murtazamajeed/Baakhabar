"""Reusable widgets: cards, gauges, bar lists, waveform, spectrogram ..."""

import time
import traceback

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import (QObject, QPointF, QRectF, QRunnable, QSize, Qt,
                            QTimer, Signal)
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QCheckBox, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QSizePolicy, QToolTip, QVBoxLayout,
                               QWidget)

from .. import config
from ..config import pretty
from . import theme

pal = lambda: theme.PALETTES[theme.CURRENT]  # noqa: E731


# ------------------------------------------------------------ threading
class TaskSignals(QObject):
    finished = Signal(object)
    failed = Signal(str)
    progress = Signal(int, int)


class Task(QRunnable):
    """Run fn(*args, **kwargs) in the thread pool. If fn accepts a
    `progress` keyword it receives a callback(done, total)."""

    _recent = []      # keep Python references until signals are delivered

    def __init__(self, fn, *args, with_progress=False, **kwargs):
        super().__init__()
        self.setAutoDelete(False)
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.with_progress = with_progress
        self.signals = TaskSignals()
        Task._recent.append(self)
        del Task._recent[:-64]

    def run(self):
        try:
            if self.with_progress:
                self.kwargs["progress"] = \
                    lambda a, b: self.signals.progress.emit(int(a), int(b))
            result = self.fn(*self.args, **self.kwargs)
        except Exception as exc:  # report to GUI thread
            traceback.print_exc()
            self.signals.failed.emit(str(exc) or exc.__class__.__name__)
        else:
            self.signals.finished.emit(result)


# --------------------------------------------------------------- basics
def card(title=None, margins=(18, 14, 18, 16), spacing=10):
    frame = QFrame()
    frame.setObjectName("Card")
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    if title:
        t = QLabel(title.upper())
        t.setObjectName("CardTitle")
        lay.addWidget(t)
    return frame, lay


def label(text="", obj=None, wrap=False):
    w = QLabel(text)
    if obj:
        w.setObjectName(obj)
    w.setWordWrap(wrap)
    return w


class StatCard(QFrame):
    def __init__(self, title, value="--", sub="", accent=None,
                 accent_role=None):
        super().__init__()
        self.setObjectName("Card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 14)
        lay.setSpacing(2)
        t = label(title.upper(), "CardTitle")
        self.value = label(value, "StatValue")
        self.accent_role = accent_role
        if accent_role:
            accent = pal()[accent_role]
        if accent:
            self.value.setStyleSheet(f"color: {accent};")
        self.sub = label(sub, "StatSub", wrap=True)
        lay.addWidget(t)
        lay.addWidget(self.value)
        lay.addWidget(self.sub)

    def apply_theme(self):
        if self.accent_role:
            self.value.setStyleSheet(f"color: {pal()[self.accent_role]};")

    def set(self, value, sub=None):
        self.value.setText(value)
        if sub is not None:
            self.sub.setText(sub)


# --------------------------------------------------------------- gauges
class ConfidenceGauge(QWidget):
    """Circular gauge 0..1 with the percentage in the middle."""

    def __init__(self, size=150, threshold=0.5):
        super().__init__()
        self.value = None
        self.caption = "confidence"
        self.threshold = threshold
        self.setFixedSize(size, size)

    def set_value(self, value, caption="confidence"):
        self.value = value
        self.caption = caption
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = pal()
        side = min(self.width(), self.height()) - 16
        rect = QRectF((self.width() - side) / 2, (self.height() - side) / 2,
                      side, side)
        pen = QPen(QColor(c["card_alt"]), 12)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        p.drawArc(rect, 225 * 16, -270 * 16)
        if self.value is not None:
            v = float(np.clip(self.value, 0, 1))
            color = (c["success"] if v >= 0.75 else
                     c["accent"] if v >= self.threshold else c["warning"])
            pen.setColor(QColor(color))
            p.setPen(pen)
            p.drawArc(rect, 225 * 16, int(-270 * 16 * v))
            p.setPen(QColor(c["text"]))
            f = QFont(self.font())
            f.setPointSizeF(side / 6.5)
            f.setBold(True)
            p.setFont(f)
            p.drawText(rect, Qt.AlignCenter, f"{v:.0%}")
        p.setPen(QColor(c["muted"]))
        f = QFont(self.font())
        f.setPointSizeF(8)
        p.setFont(f)
        p.drawText(QRectF(rect.left(), rect.center().y() + side * 0.18,
                          rect.width(), 20), Qt.AlignHCenter, self.caption)


class TopBars(QWidget):
    """Horizontal probability bars: [(category, probability), ...]."""

    def __init__(self, rows=5, row_height=30, label_width=150):
        super().__init__()
        self.items = []
        self.rows = rows
        self.row_h = row_height
        self.label_w = label_width
        self.setMinimumHeight(rows * row_height + 4)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_items(self, items):
        self.items = list(items)[: self.rows]
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = pal()
        w = self.width()
        bar_x = self.label_w
        bar_w = max(40, w - self.label_w - 64)
        for i in range(self.rows):
            y = i * self.row_h + 4
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(c["card_alt"]))
            p.drawRoundedRect(QRectF(bar_x, y + 6, bar_w, self.row_h - 14),
                              6, 6)
            if i >= len(self.items):
                continue
            name, prob = self.items[i]
            color = QColor(c["accent"] if i == 0 else theme.color_for(name))
            if i:
                color.setAlpha(170)
            p.setBrush(color)
            p.drawRoundedRect(QRectF(bar_x, y + 6,
                                     max(4, bar_w * float(prob)),
                                     self.row_h - 14), 6, 6)
            p.setPen(QColor(c["text"]))
            f = QFont(self.font())
            f.setBold(i == 0)
            p.setFont(f)
            p.drawText(QRectF(0, y, self.label_w - 10, self.row_h - 2),
                       Qt.AlignVCenter | Qt.AlignLeft, pretty(name))
            p.setPen(QColor(c["muted"] if i else c["text"]))
            p.drawText(QRectF(bar_x + bar_w + 8, y, 56, self.row_h - 2),
                       Qt.AlignVCenter | Qt.AlignLeft, f"{prob:.1%}")


class TimelineBar(QWidget):
    """Coloured segments; click a segment to seek, hover for details."""

    seekRequested = Signal(float)

    def __init__(self):
        super().__init__()
        self.segments = []   # dicts: start, end, label, conf, kind
        self.duration = 0.0
        self.setMinimumHeight(64)
        self.setMouseTracking(True)

    def set_segments(self, segments, duration):
        self.segments = segments
        self.duration = max(duration, 1e-6)
        self.update()

    def _x(self, t):
        return 8 + (self.width() - 16) * t / self.duration

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = pal()
        h = 34
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(c["card_alt"]))
        p.drawRoundedRect(QRectF(8, 4, self.width() - 16, h), 8, 8)
        for s in self.segments:
            x0, x1 = self._x(s["start"]), self._x(s["end"])
            if s["kind"] == "quiet":
                col = QColor(c["border"])
            elif s["kind"] == "background":
                col = QColor(c["muted"])
                col.setAlpha(120)
            else:
                col = QColor(theme.color_for(s["label"]))
                if s["kind"] == "low":
                    col.setAlpha(110)
            p.setBrush(col)
            p.drawRoundedRect(QRectF(x0 + 1, 4, max(2, x1 - x0 - 2), h), 6, 6)
            if x1 - x0 > 70 and s["kind"] not in ("quiet",):
                p.setPen(QColor("white"))
                p.drawText(QRectF(x0 + 4, 4, x1 - x0 - 8, h),
                           Qt.AlignCenter, pretty(s["label"]))
                p.setPen(Qt.NoPen)
        p.setPen(QColor(c["muted"]))
        f = QFont(self.font())
        f.setPointSizeF(8)
        p.setFont(f)
        steps = max(1, int(self.duration // 8) or 1)
        t = 0.0
        while t <= self.duration + 1e-6:
            p.drawText(QPointF(self._x(t) - 6, h + 22), f"{t:.0f}s")
            t += steps

    def _segment_at(self, x):
        for s in self.segments:
            if self._x(s["start"]) <= x <= self._x(s["end"]):
                return s
        return None

    def mouseMoveEvent(self, e):
        s = self._segment_at(e.position().x())
        if s:
            txt = (f"{s['start']:.1f}-{s['end']:.1f} s: "
                   + ("quiet" if s["kind"] == "quiet" else
                      "background only" if s["kind"] == "background" else
                      f"{pretty(s['label'])} {s['conf']:.0%}"))
            QToolTip.showText(e.globalPosition().toPoint(), txt, self)

    def mousePressEvent(self, e):
        s = self._segment_at(e.position().x())
        if s:
            self.seekRequested.emit(float(s["start"]))


# ---------------------------------------------------------------- photo
class PhotoView(QLabel):
    def __init__(self, size=QSize(190, 142)):
        super().__init__()
        self.box = size
        self.setFixedSize(size)
        self.setAlignment(Qt.AlignCenter)
        self.clear_photo()

    def _style(self, extra=""):
        c = pal()
        self.setStyleSheet(f"background: {c['card_alt']}; border-radius: 12px;"
                           f" color: {c['muted']}; {extra}")

    def clear_photo(self, text=""):
        self._mode = ("clear", text)
        self.setPixmap(QPixmap())
        self.setText(text)
        self._style("font-size: 11pt;")

    def show_unknown(self):
        self._mode = ("unknown", None)
        self.setPixmap(QPixmap())
        self.setText("?")
        self._style(f"font-size: 46pt; font-weight: 700; "
                    f"color: {pal()['warning']};")

    def apply_theme(self):
        kind, arg = getattr(self, "_mode", ("clear", ""))
        if kind == "category":
            self.show_category(arg)
        elif kind == "unknown":
            self.show_unknown()
        else:
            self.clear_photo(arg)

    def show_category(self, category):
        self._mode = ("category", category)
        path = config.category_image_path(category)
        if path is None:
            self.clear_photo(pretty(category))
            return
        pm = QPixmap(str(path))
        if pm.isNull():
            self.clear_photo(pretty(category))
            return
        self.setText("")
        self._style()
        self.setPixmap(pm.scaled(self.box, Qt.KeepAspectRatio,
                                 Qt.SmoothTransformation))


# -------------------------------------------------------------- filters
class FilterState(QObject):
    """Shared ignore-groups + wind filter (persisted in settings)."""

    changed = Signal()

    def __init__(self, settings):
        super().__init__()
        self.settings = settings

    def groups(self):
        return list(self.settings.get("ignore_groups") or [])

    def wind(self):
        return bool(self.settings.get("wind_filter"))

    def highpass_hz(self):
        return self.settings.get("wind_highpass_hz") if self.wind() else None

    def set_group(self, name, on):
        g = set(self.groups())
        g.add(name) if on else g.discard(name)
        self.settings.set("ignore_groups", sorted(g))
        self.changed.emit()

    def set_wind(self, on):
        self.settings.set("wind_filter", bool(on))
        self.changed.emit()


class FilterPanel(QFrame):
    def __init__(self, state, groups, note=""):
        super().__init__()
        self.setObjectName("Card")
        self.state = state
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 12, 18, 12)
        lay.setSpacing(8)
        lay.addWidget(label("BACKGROUND FILTERS", "CardTitle"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.addWidget(label("Ignore:", "Muted"), 0, 0)
        self.boxes = {}
        for i, (name, cats) in enumerate(groups.items()):
            cb = QCheckBox(name)
            cb.setToolTip("Hides: " + ", ".join(pretty(c) for c in cats))
            cb.toggled.connect(lambda on, n=name: self.state.set_group(n, on))
            self.boxes[name] = cb
            grid.addWidget(cb, 0, i + 1)
        self.wind = QCheckBox(f"Reduce wind rumble "
                              f"(cut below {state.settings.get('wind_highpass_hz')} Hz)")
        self.wind.setToolTip("High-pass filter before analysis. May weaken "
                             "low sounds such as thunder or engines.")
        self.wind.toggled.connect(self.state.set_wind)
        grid.addWidget(self.wind, 1, 1, 1, 4)
        if note:
            grid.addWidget(label(note, "Muted"), 1, 5, 1, 3)
        grid.setColumnStretch(len(groups) + 1, 1)
        lay.addLayout(grid)
        state.changed.connect(self.refresh)
        self.refresh()

    def refresh(self):
        active = set(self.state.groups())
        for name, cb in self.boxes.items():
            cb.blockSignals(True)
            cb.setChecked(name in active)
            cb.blockSignals(False)
        self.wind.blockSignals(True)
        self.wind.setChecked(self.state.wind())
        self.wind.blockSignals(False)


# ------------------------------------------------------------ drop zone
class DropZone(QFrame):
    fileDropped = Signal(str)
    browseClicked = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("DropZone")
        self.setAcceptDrops(True)
        self.setMinimumHeight(150)
        self.setCursor(Qt.PointingHandCursor)
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignCenter)
        icon = label("♫", None)
        self.icon = icon
        icon.setStyleSheet(f"font-size: 34pt; color: {pal()['accent']};")
        icon.setAlignment(Qt.AlignCenter)
        t = label("Drop an audio file here", None)
        t.setStyleSheet("font-size: 12pt; font-weight: 600;")
        t.setAlignment(Qt.AlignCenter)
        s = label("or click to browse  •  WAV, MP3, FLAC, OGG", "Muted")
        s.setAlignment(Qt.AlignCenter)
        for w in (icon, t, s):
            lay.addWidget(w)

    def apply_theme(self):
        self.icon.setStyleSheet(f"font-size: 34pt; color: {pal()['accent']};")

    def _hover(self, on):
        self.setProperty("hover", "true" if on else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, _):
        self.browseClicked.emit()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self._hover(True)

    def dragLeaveEvent(self, _):
        self._hover(False)

    def dropEvent(self, e):
        self._hover(False)
        urls = e.mimeData().urls()
        if urls:
            self.fileDropped.emit(urls[0].toLocalFile())


# ----------------------------------------------------- waveform / spec
def _plot_widget():
    w = pg.PlotWidget(background=pal()["plot_bg"])
    w.setMouseEnabled(x=False, y=False)
    w.setMenuEnabled(False)
    w.hideButtons()
    w.getPlotItem().setContentsMargins(4, 4, 4, 4)
    return w


class WaveformView(QWidget):
    seekRequested = Signal(float)

    def __init__(self, height=110):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.plot = _plot_widget()
        self.plot.setFixedHeight(height)
        self.plot.hideAxis("left")
        self.plot.hideAxis("bottom")
        lay.addWidget(self.plot)
        self.duration = 0.0
        c = pal()
        self.played = pg.LinearRegionItem(values=(0, 0), movable=False,
                                          brush=pg.mkBrush(79, 140, 255, 45))
        self.played.lines[0].setPen(pg.mkPen(None))
        self.played.lines[1].setPen(pg.mkPen(None))
        self.head = pg.InfiniteLine(pos=0, angle=90, movable=False,
                                    pen=pg.mkPen(c["danger"], width=2))
        self.plot.scene().sigMouseClicked.connect(self._clicked)
        self.items = []

    def apply_theme(self):
        self.plot.setBackground(pal()["plot_bg"])
        self.head.setPen(pg.mkPen(pal()["danger"], width=2))
        if getattr(self, "_data", None) is not None:
            pos = self.head.value()
            self.set_audio(*self._data)
            self.set_position(pos)

    def set_audio(self, mins, maxs, duration):
        self._data = (mins, maxs, duration)
        for it in self.items:
            self.plot.removeItem(it)
        self.duration = duration
        x = np.linspace(0, duration, len(maxs))
        peak = max(float(np.max(np.abs([mins.min(), maxs.max()]))), 1e-6)
        top = pg.PlotDataItem(x, maxs / peak, pen=pg.mkPen(pal()["wave"]))
        bot = pg.PlotDataItem(x, mins / peak, pen=pg.mkPen(pal()["wave"]))
        fill = pg.FillBetweenItem(top, bot, brush=pg.mkBrush(pal()["wave"]))
        self.items = [top, bot, fill, self.played, self.head]
        for it in self.items:
            self.plot.addItem(it)
        self.plot.setXRange(0, duration, padding=0)
        self.plot.setYRange(-1.05, 1.05, padding=0)
        self.set_position(0)

    def clear(self):
        self._data = None
        for it in self.items:
            self.plot.removeItem(it)
        self.items = []

    def set_position(self, t):
        self.head.setPos(t)
        self.played.setRegion((0, t))

    def _clicked(self, ev):
        if ev.button() != Qt.LeftButton or self.duration <= 0:
            return
        pt = self.plot.getPlotItem().vb.mapSceneToView(ev.scenePos())
        self.seekRequested.emit(float(np.clip(pt.x(), 0, self.duration)))


def _spectrogram_lut():
    for name in ("inferno", "magma", "CET-L3"):
        try:
            return pg.colormap.get(name).getLookupTable(0.0, 1.0, 256)
        except Exception:
            continue
    # fallback: black -> purple -> orange -> yellow
    stops = np.array([[0, 0, 4], [87, 16, 110], [188, 55, 84],
                      [249, 142, 9], [252, 255, 164]], dtype=float)
    x = np.linspace(0, len(stops) - 1, 256)
    lut = np.stack([np.interp(x, np.arange(len(stops)), stops[:, k])
                    for k in range(3)], axis=1)
    return lut.astype(np.ubyte)


class SpectrogramView(QWidget):
    def __init__(self, height=170):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.plot = _plot_widget()
        self.plot.setFixedHeight(height)
        self.plot.getAxis("left").setWidth(42)
        self.plot.setLabel("bottom", "time (s)")
        lay.addWidget(self.plot)
        self.img = pg.ImageItem()
        self.img.setLookupTable(_spectrogram_lut())
        self.plot.addItem(self.img)
        self.head = pg.InfiniteLine(pos=0, angle=90, movable=False,
                                    pen=pg.mkPen("#ffffff", width=1))
        self.plot.addItem(self.head)

    def set_spectrogram(self, s_db, duration, fmax):
        from ..spectrogram import _mel
        n_mels = s_db.shape[0]
        self.img.setImage(s_db, levels=(-80, 0), autoLevels=False)
        self.img.setRect(QRectF(0, 0, duration, n_mels))
        top = _mel(fmax)
        ticks = [(n_mels * _mel(f) / top, (f"{f // 1000}k" if f >= 1000
                                           else str(f)))
                 for f in (100, 500, 1000, 2000, 4000, 8000, 16000)
                 if f <= fmax]
        self.plot.getAxis("left").setTicks([ticks])
        self.plot.setXRange(0, duration, padding=0)
        self.plot.setYRange(0, n_mels, padding=0)
        self.set_position(0)

    def set_position(self, t):
        self.head.setPos(t)

    def apply_theme(self):
        self.plot.setBackground(pal()["plot_bg"])


# --------------------------------------------------------------- player
class AudioPlayer(QObject):
    """sounddevice playback with position updates (play/pause/seek)."""

    positionChanged = Signal(float)
    stateChanged = Signal(str)          # playing | paused | stopped

    def __init__(self):
        super().__init__()
        self.audio = None
        self.sr = None
        self.state = "stopped"
        self.offset = 0.0
        self._t0 = None
        self.timer = QTimer(self)
        self.timer.setInterval(40)
        self.timer.timeout.connect(self._tick)

    @property
    def duration(self):
        return 0.0 if self.audio is None else len(self.audio) / self.sr

    def load(self, audio, sr):
        self.stop()
        self.audio, self.sr = audio, sr
        self.offset = 0.0
        self.positionChanged.emit(0.0)

    def position(self):
        if self.state == "playing" and self._t0 is not None:
            return min(self.duration, self.offset + time.time() - self._t0)
        return self.offset

    def play(self, start=None):
        if self.audio is None:
            return
        import sounddevice as sd
        if start is not None:
            self.offset = float(np.clip(start, 0, self.duration))
        if self.offset >= self.duration - 0.05:
            self.offset = 0.0
        sd.stop()
        sd.play(self.audio[int(self.offset * self.sr):], self.sr)
        self._t0 = time.time()
        self.state = "playing"
        self.timer.start()
        self.stateChanged.emit(self.state)

    def pause(self):
        if self.state != "playing":
            return
        self.offset = self.position()
        self._halt("paused")

    def stop(self):
        self.offset = 0.0
        self._halt("stopped")
        self.positionChanged.emit(0.0)

    def toggle(self):
        self.pause() if self.state == "playing" else self.play()

    def seek(self, t):
        if self.state == "playing":
            self.play(t)
        else:
            self.offset = float(np.clip(t, 0, self.duration))
            self.positionChanged.emit(self.offset)

    def _halt(self, new_state):
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass
        self.timer.stop()
        self._t0 = None
        if self.state != new_state:
            self.state = new_state
            self.stateChanged.emit(new_state)

    def _tick(self):
        pos = self.position()
        self.positionChanged.emit(pos)
        if pos >= self.duration - 1e-3:
            self.stop()
