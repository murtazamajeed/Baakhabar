"""Runs the detector outside the GUI thread, on the newest frame only."""

import threading
import time
import traceback

import numpy as np
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QImage

from .steady import Steady

MIN_INTERVAL = 0.1       # at most 10 detections per second


def to_rgb(image, size):
    """QImage to the uint8 array the detector takes. The picture is stretched
    to a square, as in the model's own preparation; boxes are fractions of the
    picture, so they still fit the original."""
    img = image.scaled(size, size, Qt.IgnoreAspectRatio,
                       Qt.SmoothTransformation)
    img = img.convertToFormat(QImage.Format_RGB888)
    raw = np.frombuffer(img.constBits(), np.uint8, img.sizeInBytes())
    rows = raw.reshape(img.height(), img.bytesPerLine())
    return rows[:, :size * 3].reshape(size, size, 3).copy()


class DetectionWorker(QThread):
    result = Signal(object, float)     # [Detection], seconds
    failed = Signal()

    def __init__(self, detector, interval=MIN_INTERVAL, parent=None):
        super().__init__(parent)
        self.detector = detector
        self.interval = interval
        self.steady = Steady()         # starts empty with every camera start
        self._cond = threading.Condition()
        self._frame = None
        self._stopping = False

    def submit(self, image):
        """Give a frame. One that is still waiting is replaced, so old frames
        never pile up."""
        with self._cond:
            if not self._stopping:
                self._frame = image
                self._cond.notify()

    def request_stop(self):
        """Returns at once; the thread ends after the current frame."""
        with self._cond:
            self._stopping = True
            self._frame = None
            self._cond.notify()

    def run(self):
        while True:
            with self._cond:
                while self._frame is None and not self._stopping:
                    self._cond.wait()
                if self._stopping:
                    return
                frame, self._frame = self._frame, None
            t0 = time.monotonic()
            try:
                found = self.steady.update(self.detector.detect(
                    to_rgb(frame, self.detector.size)))
            except Exception:
                traceback.print_exc()      # text only, never the picture
                self.failed.emit()
                return
            frame = None
            took = time.monotonic() - t0
            with self._cond:
                if self._stopping:
                    return
            self.result.emit(found, took)
            with self._cond:
                if not self._stopping:
                    self._cond.wait_for(lambda: self._stopping,
                                        max(0.0, self.interval - took))
