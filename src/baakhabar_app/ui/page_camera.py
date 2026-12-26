"""Camera page: live picture with a box and name for each object."""

from collections import Counter

from PySide6.QtCore import QPointF, QRectF, Qt, QThreadPool
from PySide6.QtGui import (QColor, QFont, QFontMetricsF, QPainter,
                           QPainterPath, QPen)
from PySide6.QtWidgets import (QHBoxLayout, QPushButton, QSizePolicy,
                               QVBoxLayout, QWidget)

from ..config import pretty
from ..vision import model_file
from ..vision.camera import NO_CAMERA, Camera
from ..vision.detector import UNKNOWN, Detector, DetectorError
from ..vision.worker import DetectionWorker
from . import theme
from .widgets import Task, card, label

pal = lambda: theme.PALETTES[theme.CURRENT]  # noqa: E731
PRIVACY = ("Camera processing happens locally on your computer. Camera images "
           "and video are not saved or uploaded.")


def caption(d):
    return ("Unknown object" if d.name == UNKNOWN
            else f"{pretty(d.name)}  {d.score:.0%}")


def summary(detections):
    if not detections:
        return "No object recognised in the picture."
    n = Counter("Unknown object" if d.name == UNKNOWN else pretty(d.name)
                for d in detections)
    return "In view: " + ", ".join(
        name if k == 1 else f"{name} x{k}" for name, k in n.most_common())


class Preview(QWidget):
    """Draws the picture as large as fits, and the boxes on top of it."""

    def __init__(self):
        super().__init__()
        self.image = None
        self.detections = []
        self.text = ""
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def show_image(self, image):
        self.image = image
        self.update()

    def show_detections(self, detections):
        self.detections = detections
        self.update()

    def clear(self, text=""):
        self.image, self.detections, self.text = None, [], text
        self.update()

    def picture_rect(self):
        size = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
        return QRectF((self.width() - size.width()) / 2,
                      (self.height() - size.height()) / 2,
                      size.width(), size.height())

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        c = pal()
        shape = QPainterPath()
        shape.addRoundedRect(QRectF(self.rect()), 12, 12)
        p.setClipPath(shape)
        p.fillRect(self.rect(), QColor(c["card_alt"]))
        if self.image is None:
            p.setPen(QColor(c["muted"]))
            p.drawText(self.rect().adjusted(24, 24, -24, -24),
                       Qt.AlignCenter | Qt.TextWordWrap, self.text)
            return
        r = self.picture_rect()
        p.drawImage(r, self.image)
        p.setClipRect(r, Qt.IntersectClip)
        f = QFont(self.font())
        f.setPointSizeF(11)
        f.setBold(True)
        p.setFont(f)
        fm = QFontMetricsF(f)
        for d in reversed(self.detections):       # best score on top
            unknown = d.name == UNKNOWN
            color = QColor("#f0b44c" if unknown else "#4f8cff")
            left, top, right, bottom = d.box
            box = QRectF(QPointF(r.x() + left * r.width(),
                                 r.y() + top * r.height()),
                         QPointF(r.x() + right * r.width(),
                                 r.y() + bottom * r.height()))
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(color, 3, Qt.DashLine if unknown else Qt.SolidLine))
            p.drawRect(box)
            text = caption(d)
            w, h = fm.horizontalAdvance(text) + 14, fm.height() + 6
            x = max(r.left(), min(box.left(), r.right() - w))
            y = box.top() - h if box.top() - h >= r.top() else box.top()
            tag = QRectF(x, y, w, h)
            p.fillRect(tag, color)
            p.setPen(QColor("#0e1320"))
            p.drawText(tag, Qt.AlignCenter, text)


class CameraPage(QWidget):
    title = "Camera"

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.setObjectName("Page")
        self.detector = None
        self.worker = None
        self.busy = False            # downloading or opening the model
        self.wanted = False          # the user pressed Start and not Stop
        self._old_workers = []
        self.camera = Camera(self)
        self.camera.frame.connect(self._on_frame)
        self.camera.failed.connect(self._on_camera_failed)
        self._build()
        self._idle("Press Start camera to see and name objects.")

    def _build(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 24)
        lay.setSpacing(16)
        box, bl = card(margins=(18, 18, 18, 16), spacing=12)
        self.preview = Preview()
        bl.addWidget(self.preview, 1)
        self.status = label("", None, wrap=True)
        self.status.setAlignment(Qt.AlignCenter)
        bl.addWidget(self.status)
        row = QHBoxLayout()
        row.addStretch(1)
        self.start_btn = QPushButton("Start camera")
        self.start_btn.setMinimumHeight(48)
        self.start_btn.setMinimumWidth(240)
        self.start_btn.clicked.connect(self.toggle)
        row.addWidget(self.start_btn)
        row.addStretch(1)
        bl.addLayout(row)
        lay.addWidget(box, 1)
        privacy = label(PRIVACY, "Muted", wrap=True)
        privacy.setAlignment(Qt.AlignCenter)
        lay.addWidget(privacy)

    # ------------------------------------------------------------ states
    def _button(self, text, kind="Primary", enabled=True):
        self.start_btn.setText(text)
        self.start_btn.setEnabled(enabled)
        self.start_btn.setObjectName(kind)
        self.start_btn.style().unpolish(self.start_btn)
        self.start_btn.style().polish(self.start_btn)

    def _idle(self, text, button="Start camera"):
        self.preview.clear(text)
        self.status.setText("")
        self._button(button)

    # ----------------------------------------------------------- control
    def toggle(self):
        if self.wanted:
            self.stop()
        else:
            self.start()

    def start(self):
        if self.wanted or self.busy:
            return
        try:
            found = self.camera.available()
        except ImportError as exc:       # Qt's camera part is not usable
            print(f"Camera support is not available: {exc}")
            self._idle("Camera support is not available on this computer.")
            return
        if not found:
            self._idle(NO_CAMERA)
            return
        if self.detector is not None:
            self._start_camera()
            return
        self.wanted = True
        self._run(self._open_model, self._model_opened, "Loading the object "
                  "detection model...")

    def stop(self):
        self.wanted = False
        self._release()
        self._idle("Camera stopped.")
        if self.busy:
            self._button("Start camera", enabled=False)

    def _release(self):
        self.camera.stop()
        if self.worker is not None:
            w, self.worker = self.worker, None
            w.result.disconnect(self._on_result)
            w.failed.disconnect(self._on_worker_failed)
            self._old_workers.append(w)     # keep until the thread has ended
            w.request_stop()
        self._old_workers = [w for w in self._old_workers if w.isRunning()]

    # ------------------------------------------------------------- model
    def _run(self, fn, done, text, with_progress=False):
        self.busy = True
        self.preview.clear(text)
        self.status.setText("")
        self._button("Please wait...", enabled=False)
        task = Task(fn, with_progress=with_progress)
        task.signals.finished.connect(done)
        task.signals.failed.connect(self._model_failed)
        task.signals.progress.connect(self._on_progress)
        QThreadPool.globalInstance().start(task)

    @staticmethod
    def _open_model():
        """A Detector, None if the file must be downloaded, or a message."""
        if not model_file.is_ready():
            return None
        try:
            return Detector()
        except DetectorError as exc:
            return str(exc)

    @staticmethod
    def _download(progress=None):
        try:
            model_file.download(progress)
        except model_file.ModelFileError as exc:
            return str(exc)
        return True

    def _model_opened(self, result):
        self.busy = False
        if isinstance(result, Detector):
            self.detector = result
            if self.wanted:
                self._start_camera()
            else:
                self._idle("Camera stopped.")
            return
        self.wanted = False
        if result is None:
            self._ask_download()
        else:
            self._idle(result)

    def _ask_download(self):
        self._idle("The camera needs an object detection model. It is "
                   f"downloaded once ({model_file.SIZE_MB} MB) from this "
                   "project's GitHub page. After that the camera works "
                   "without internet.", "Download model")
        self.start_btn.clicked.disconnect(self.toggle)
        self.start_btn.clicked.connect(self._download_clicked)

    def _download_clicked(self):
        self.start_btn.clicked.disconnect(self._download_clicked)
        self.start_btn.clicked.connect(self.toggle)
        self._run(self._download, self._downloaded, "Downloading the model...",
                  with_progress=True)

    def _on_progress(self, done, total):
        if total and self.busy:
            self.preview.clear(f"Downloading the model... {done / total:.0%}")

    def _downloaded(self, result):
        self.busy = False
        if result is not True:
            self._idle(result)
        elif self.isVisible():
            self.start()
        else:
            self._idle("The model is ready. Press Start camera.")

    def _model_failed(self, _msg):        # details are in the console
        self.busy = self.wanted = False
        self._idle("The object detection model could not be started.")

    # ------------------------------------------------------------ camera
    def _start_camera(self):
        self.wanted = True
        self.preview.clear("Starting the camera...")
        self._button("Stop camera", "Danger")
        self.worker = DetectionWorker(self.detector)
        self.worker.result.connect(self._on_result)
        self.worker.failed.connect(self._on_worker_failed)
        self.worker.start(DetectionWorker.LowPriority)
        self.camera.start()

    def _on_frame(self, image):
        if self.worker is not None:
            self.preview.show_image(image)
            self.worker.submit(image)

    def _on_result(self, detections, _seconds):
        if self.sender() is not None and self.sender() is not self.worker:
            return                 # a late answer from before Stop
        if self.worker is None or not self.camera.is_running():
            return
        self.preview.show_detections(detections)
        self.status.setText(summary(detections))

    def _on_camera_failed(self, message):
        self.wanted = False
        self._release()
        self._idle(message)

    def _on_worker_failed(self):
        self._on_camera_failed("Object detection stopped because of an error. "
                               "Press Start camera to try again.")

    # --------------------------------------------------------- lifecycle
    def hideEvent(self, e):
        # Leaving the page stops the camera; minimising the window does not.
        if not e.spontaneous() and self.wanted:
            self.stop()
        super().hideEvent(e)

    def shutdown(self):
        self.wanted = False
        self._release()
        for w in self._old_workers:
            w.wait(3000)
        self._old_workers = []
