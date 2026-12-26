"""The computer's camera through Qt Multimedia. Nothing is recorded."""

import time

from PySide6.QtCore import QObject, QTimer, Signal

PREVIEW_INTERVAL = 1 / 15      # pictures per second shown and offered
NO_PICTURE_MS = 6000

NO_CAMERA = "No camera was found on this computer."
NO_PICTURE = ("The camera gives no picture. Close other programs that use it, "
              "and check that Windows privacy settings allow camera access.")
GONE = "The camera was disconnected."


def pick_format(formats):
    """Closest to 640 x 480 at 15 or more pictures per second: enough for the
    model, and light for the CPU."""
    def cost(f):
        size = f.resolution()
        return (f.maxFrameRate() < 15,
                size.width() < 640,
                abs(size.width() * size.height() - 640 * 480))
    return min(formats, key=cost, default=None)


class Camera(QObject):
    frame = Signal(object)       # QImage
    failed = Signal(str)         # message for the user; already stopped

    def __init__(self, parent=None):
        super().__init__(parent)
        self._camera = self._session = self._sink = self._devices = None
        self._device_id = None
        self._last = 0.0
        self._watch = QTimer(self)
        self._watch.setInterval(NO_PICTURE_MS)
        self._watch.timeout.connect(lambda: self._fail(NO_PICTURE))

    @staticmethod
    def available():
        from PySide6.QtMultimedia import QMediaDevices
        return not QMediaDevices.defaultVideoInput().isNull()

    def is_running(self):
        return self._camera is not None

    def start(self):
        if self._camera is not None:
            return
        from PySide6.QtMultimedia import (QCamera, QMediaCaptureSession,
                                          QMediaDevices, QVideoSink)
        device = QMediaDevices.defaultVideoInput()
        if device.isNull():
            self.failed.emit(NO_CAMERA)
            return
        self._device_id = bytes(device.id())
        self._devices = QMediaDevices(self)
        self._devices.videoInputsChanged.connect(self._devices_changed)
        self._camera = QCamera(device, self)
        fmt = pick_format(device.videoFormats())
        if fmt is not None:
            self._camera.setCameraFormat(fmt)
        self._camera.errorOccurred.connect(self._error)
        self._sink = QVideoSink(self)
        self._sink.videoFrameChanged.connect(self._video_frame)
        self._session = QMediaCaptureSession(self)
        self._session.setCamera(self._camera)
        self._session.setVideoSink(self._sink)
        self._last = 0.0
        self._watch.start()
        self._camera.start()

    def stop(self):
        """Release the camera and forget the last picture."""
        self._watch.stop()
        cam, self._camera = self._camera, None
        if cam is None:
            return
        self._sink.videoFrameChanged.disconnect(self._video_frame)
        cam.errorOccurred.disconnect(self._error)
        self._devices.videoInputsChanged.disconnect(self._devices_changed)
        cam.stop()
        self._session.setCamera(None)
        self._session.setVideoSink(None)
        for obj in (cam, self._sink, self._session, self._devices):
            obj.deleteLater()
        self._sink = self._session = self._devices = None

    def _fail(self, message):
        if self._camera is not None:
            self.stop()
            self.failed.emit(message)

    def _error(self, _code, text):
        print(f"Camera error: {text}")
        self._fail(NO_PICTURE)

    def _devices_changed(self):
        from PySide6.QtMultimedia import QMediaDevices
        if self._device_id not in [bytes(d.id())
                                   for d in QMediaDevices.videoInputs()]:
            self._fail(GONE)

    def _video_frame(self, video_frame):
        if self._camera is None:
            return
        now = time.monotonic()
        if now - self._last < PREVIEW_INTERVAL:
            return
        image = video_frame.toImage()
        if image.isNull():
            return
        self._last = now
        self._watch.start()          # a picture came: wait again from now
        self.frame.emit(image)
