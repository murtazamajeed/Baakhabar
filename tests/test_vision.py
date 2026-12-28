"""Tests for the camera feature. No camera, internet or model file needed.

    python -m unittest discover tests
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
from PySide6.QtCore import QObject, QSize, Signal  # noqa: E402
from PySide6.QtGui import QColor, QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from baakhabar_app.ui import page_camera, theme  # noqa: E402
from baakhabar_app.vision import camera, detector, model_file  # noqa: E402
from baakhabar_app.vision.detector import (UNKNOWN, Detection,  # noqa: E402
                                           Detector, DetectorError, select)
from baakhabar_app.vision.steady import Steady  # noqa: E402
from baakhabar_app.vision.worker import DetectionWorker, to_rgb  # noqa: E402

app = QApplication.instance() or QApplication([])
NAMES = ["person", "cup", "dog"]


def pump(until, seconds=3.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if until():
            return True
        time.sleep(0.005)
    return False


def picture(w=640, h=480, color="red"):
    img = QImage(w, h, QImage.Format_RGB32)
    img.fill(QColor(color))
    return img


class SelectTest(unittest.TestCase):
    def pick(self, *rows):
        lab, box, sc = zip(*rows)
        return select(np.array([lab]), np.array([box], float),
                      np.array([sc]), NAMES)

    def test_names_unknown_and_nothing(self):
        out = self.pick((1, (0, 0, .2, .2), .9), (2, (.5, .5, .7, .7), .4),
                        (0, (.8, .8, .9, .9), .2))
        self.assertEqual([d.name for d in out], ["cup", UNKNOWN])

    def test_same_object_twice(self):
        out = self.pick((1, (0, 0, .5, .5), .9), (2, (0, 0, .5, .49), .8),
                        (0, (0, 0, .5, .3), .4))
        self.assertEqual([d.name for d in out], ["cup"])

    def test_same_name_overlap(self):
        a, b = (0, 0, .5, .5), (0, 0, .5, .3)       # overlap 0.6
        self.assertEqual(len(self.pick((1, a, .9), (1, b, .8))), 1)
        self.assertEqual(len(self.pick((1, a, .9), (2, b, .8))), 2)

    def test_bad_values(self):
        nan = float("nan")
        out = self.pick((1, (nan, 0, 1, 1), .9), (1, (.5, .5, .5, .9), .9),
                        (9, (0, 0, .3, .3), .9), (1, (-1, 0, .1, 2), .8),
                        (1, (.6, 0, 1, 1), nan))
        self.assertEqual([d.name for d in out], [UNKNOWN, "cup"])
        self.assertEqual(out[1].box, (0, 0, .1, 1))

    def test_kind_of_bird_beats_bird(self):
        names = ["bird", "duck", "swan", "cup"]
        a, b = (0, 0, .5, .5), (0, 0, .5, .48)
        c = (0, 0, .5, .32)                         # overlap 0.64

        def out(*rows):
            lab, box, sc = zip(*rows)
            return [(d.name, round(d.score, 2)) for d in select(
                np.array(lab), np.array(box, float), np.array(sc), names)]
        self.assertEqual(out((0, a, .8), (1, b, .6), (2, b, .55)),
                         [("duck", .6)])
        self.assertEqual(out((0, a, .8), (1, b, .45)), [("bird", .8)])
        self.assertEqual(out((0, a, .8), (3, b, .7)), [("bird", .8)])
        self.assertEqual(out((0, a, .8), (1, (.6, .6, .9, .9), .7)),
                         [("bird", .8), ("duck", .7)])
        self.assertEqual(out((0, a, .8), (1, c, .6)), [("duck", .6)])

    def test_empty_and_mismatch(self):
        self.assertEqual(select(np.zeros((1, 0)), np.zeros((1, 0, 4)),
                                np.zeros((1, 0)), NAMES), [])
        with self.assertRaises(ValueError):
            select(np.zeros(2), np.zeros((1, 4)), np.zeros(2), NAMES)


class SteadyTest(unittest.TestCase):
    BOX = (.2, .2, .6, .6)

    def run_names(self, seq, step=.1):
        s, out = Steady(), []
        for k, item in enumerate(seq):
            found = [] if item is None else [Detection(*item, self.BOX)]
            out.append([d.name for d in s.update(found, k * step)])
        return out

    def test_name_is_shown_at_once(self):
        self.assertEqual(self.run_names([("cup", .55)]), [["cup"]])

    def test_one_wrong_picture_does_not_change_the_name(self):
        out = self.run_names([("cup", .6)] * 4 + [("vase", .7)]
                             + [(UNKNOWN, .4)] + [("cup", .6)] * 2)
        self.assertEqual(out, [["cup"]] * 8)

    def test_a_really_new_name_wins_soon(self):
        out = self.run_names([("cup", .6)] * 10 + [("vase", .7)] * 6)
        self.assertEqual(out[9], ["cup"])
        self.assertEqual(out[13], ["vase"])       # within 4 pictures
        self.assertEqual(out[15], ["vase"])

    def test_unknown_waits_and_a_name_replaces_it(self):
        u = (UNKNOWN, .4)
        self.assertEqual(self.run_names([u, u, u, u, ("cup", .55)]),
                         [[], [], [UNKNOWN], [UNKNOWN], ["cup"]])

    def test_short_gap_is_bridged_and_a_long_one_is_not(self):
        c = ("cup", .6)
        out = self.run_names([c, c, None, None, c] + [None] * 5)
        self.assertEqual(out[:5], [["cup"]] * 5)
        self.assertEqual(out[-1], [])

    def test_moving_object_has_one_box(self):
        s = Steady()
        for k in range(8):
            x = .1 * k
            out = s.update([Detection("cup", .7, (x, .3, x + .2, .5))],
                           k * .1)
            self.assertEqual(len(out), 1)
            self.assertAlmostEqual(out[0].box[0], x)

    def test_two_objects_stay_two(self):
        s = Steady()
        a, b = (0, 0, .3, .3), (.5, .5, .9, .9)
        for k in range(4):
            out = s.update([Detection("cup", .7, a),
                            Detection("cup", .6, b)], k * .1)
        self.assertEqual([d.box for d in out], [a, b])


class FakeSession:
    def __init__(self, names=NAMES):
        self.meta = {"names": json.dumps(names)} if names else {}

    def get_inputs(self):
        return [types.SimpleNamespace(shape=[1, 3, 512, 512])]

    def get_modelmeta(self):
        return types.SimpleNamespace(custom_metadata_map=self.meta)

    def run(self, _out, feed):
        self.feed = feed
        return (np.array([[1]]), np.array([[[.1, .2, .3, .4]]]),
                np.array([[.8]]))


class DetectorTest(unittest.TestCase):
    def test_input_and_output(self):
        s = FakeSession()
        rgb = np.zeros((512, 512, 3), np.uint8)
        rgb[..., 0] = 255
        out = Detector(session=s).detect(rgb)
        x = s.feed["images"]
        self.assertEqual((x.shape, x.dtype), ((1, 3, 512, 512), np.float32))
        self.assertEqual((x[0, 0].min(), x[0, 1].max()), (1, 0))
        self.assertEqual(out, [Detection("cup", .8, (.1, .2, .3, .4))])
        with self.assertRaises(ValueError):
            Detector(session=s).detect(rgb[:10])

    def test_no_names(self):
        with self.assertRaises(DetectorError):
            Detector(session=FakeSession(None))

    def test_damaged_file(self):
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime is not installed")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.onnx"
            p.write_bytes(b"not a model")
            with self.assertRaises(DetectorError):
                Detector(p)

    def test_picture_conversion(self):
        rgb = to_rgb(picture(333, 77, "#010203"), 512)
        self.assertEqual(rgb.shape, (512, 512, 3))
        self.assertEqual(rgb[5, 7].tolist(), [1, 2, 3])


class ModelFileTest(unittest.TestCase):
    def test_download(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "src", Path(d) / "m" / "x.onnx"
            src.write_bytes(b"model")
            good = hashlib.sha256(b"model").hexdigest()
            for bad in ({"expected": "0"}, {"url": src.as_uri() + "x"}):
                args = {"path": dst, "url": src.as_uri(), "expected": good}
                with self.assertRaises(model_file.ModelFileError):
                    model_file.download(**{**args, **bad})
                self.assertEqual(list(dst.parent.iterdir()), [])
            seen = []
            model_file.download(lambda *a: seen.append(a), dst, src.as_uri(),
                                good)
            self.assertEqual(seen[-1][0], 5)
            self.assertTrue(model_file.is_ready(dst, good))
            self.assertFalse(model_file.is_ready(dst, "0"))


class SlowDetector:
    size = 64

    def __init__(self, delay=0.05, error=False):
        self.delay, self.error, self.seen = delay, error, []

    def detect(self, rgb):
        self.seen.append(int(rgb[0, 0, 0]))
        time.sleep(self.delay)
        if self.error:
            raise RuntimeError("test error (expected in this test)")
        return [Detection("cup", .8, (.1, .2, .3, .4))]


class WorkerTest(unittest.TestCase):
    def test_newest_frame_only_and_quick_stop(self):
        d = SlowDetector(0.2)
        w = DetectionWorker(d, interval=0)
        got = []
        w.result.connect(lambda r, s: got.append(r))
        w.start()
        w.submit(picture(color="#010000"))
        self.assertTrue(pump(lambda: d.seen))
        for i in range(2, 10):
            w.submit(picture(color=QColor(i, 0, 0).name()))
        self.assertTrue(pump(lambda: len(got) == 2))
        self.assertEqual(d.seen, [1, 9])
        t = time.monotonic()
        w.request_stop()
        self.assertLess(time.monotonic() - t, 0.05)
        self.assertTrue(w.wait(2000))

    def test_rate_limit(self):
        d = SlowDetector(0)
        w = DetectionWorker(d, interval=0.2)
        w.start()
        pump(lambda: w.submit(picture()), 0.9)
        w.request_stop()
        w.wait(2000)
        self.assertLessEqual(len(d.seen), 5)


class FakeDevice:
    def __init__(self, name=b"cam", null=False):
        self.name, self.null = name, null

    def isNull(self):
        return self.null

    def id(self):
        return self.name

    def videoFormats(self):
        return []


class FakeDevices(QObject):
    videoInputsChanged = Signal()
    devices = [FakeDevice()]
    last = None

    def __init__(self, parent=None):
        super().__init__(parent)
        FakeDevices.last = self

    @staticmethod
    def defaultVideoInput():
        return (FakeDevices.devices or [FakeDevice(null=True)])[0]

    @staticmethod
    def videoInputs():
        return FakeDevices.devices


class FakeQCamera(QObject):
    errorOccurred = Signal(int, str)
    active = 0
    last = None

    def __init__(self, _device, parent=None):
        super().__init__(parent)
        FakeQCamera.last = self

    def start(self):
        FakeQCamera.active += 1

    def stop(self):
        FakeQCamera.active -= 1


class FakeSink(QObject):
    videoFrameChanged = Signal(object)
    last = None

    def __init__(self, parent=None):
        super().__init__(parent)
        FakeSink.last = self


class FakeCapture(QObject):
    def setCamera(self, _c):
        pass

    def setVideoSink(self, _s):
        pass


FAKE_QT = types.SimpleNamespace(
    QCamera=FakeQCamera, QMediaCaptureSession=FakeCapture,
    QMediaDevices=FakeDevices, QVideoSink=FakeSink)


class PageTest(unittest.TestCase):
    """The page and camera code with a simulated Qt camera."""

    def setUp(self):
        FakeDevices.devices = [FakeDevice()]
        FakeQCamera.active = 0
        p = mock.patch.dict(sys.modules, {"PySide6.QtMultimedia": FAKE_QT})
        p.start()
        self.addCleanup(p.stop)
        self.page = page_camera.CameraPage(None)
        self.page.detector = SlowDetector(0.01)
        self.page.resize(800, 600)
        self.page.show()
        self.addCleanup(self.page.shutdown)

    def send(self, img=None):
        self.page.camera._last = 0
        FakeSink.last.videoFrameChanged.emit(
            types.SimpleNamespace(toImage=lambda: img or picture()))

    def test_start_detect_stop(self):
        p = self.page
        for _ in range(5):
            p.toggle()
            self.assertEqual(FakeQCamera.active, 1)
            self.assertEqual(p.start_btn.text(), "Stop camera")
            self.send()
            self.assertTrue(pump(lambda: p.preview.detections))
            self.assertEqual(p.status.text(), "In view: Cup")
            p.toggle()
            self.assertEqual(FakeQCamera.active, 0)
            self.assertIsNone(p.preview.image)
            self.assertEqual(p.preview.detections, [])
            self.assertEqual(p.start_btn.text(), "Start camera")
        self.assertTrue(pump(lambda: not any(
            w.isRunning() for w in p._old_workers)))

    def test_late_answer_after_stop(self):
        p = self.page
        p.detector = SlowDetector(0.2)
        p.toggle()
        self.send()
        pump(lambda: p.detector.seen)
        p.toggle()
        pump(lambda: False, 0.4)
        self.assertEqual(p.preview.detections, [])

    def test_no_camera(self):
        FakeDevices.devices = []
        self.page.toggle()
        self.assertEqual(self.page.preview.text, camera.NO_CAMERA)
        self.assertFalse(self.page.wanted)

    def test_disconnected_error_and_no_picture(self):
        def unplug():
            FakeDevices.devices = []
            FakeDevices.last.videoInputsChanged.emit()
        for cause, message in (
                (lambda: FakeQCamera.last.errorOccurred.emit(1, "x"),
                 camera.NO_PICTURE),
                (lambda: self.page.camera._watch.timeout.emit(),
                 camera.NO_PICTURE),
                (unplug, camera.GONE)):
            self.page.toggle()
            with mock.patch("builtins.print"):
                cause()
            self.assertEqual(self.page.preview.text, message)
            self.assertEqual(FakeQCamera.active, 0)
            self.assertEqual(self.page.start_btn.text(), "Start camera")

    def test_detector_error(self):
        self.page.detector = SlowDetector(0, error=True)
        self.page.toggle()
        with mock.patch("traceback.print_exc"):
            self.send()
            self.assertTrue(pump(lambda: not self.page.wanted))
        self.assertEqual(FakeQCamera.active, 0)

    def test_leaving_and_closing(self):
        self.page.toggle()
        self.page.hide()
        self.assertEqual(FakeQCamera.active, 0)
        self.page.show()
        self.page.toggle()
        self.send()
        self.page.shutdown()
        self.assertEqual(FakeQCamera.active, 0)
        self.assertIsNone(self.page.worker)

    def test_model_missing_then_downloaded(self):
        p = self.page
        p.detector = None
        ready = []
        with mock.patch.object(model_file, "is_ready", lambda: bool(ready)), \
                mock.patch.object(model_file, "download",
                                  lambda progress: ready.append(1)), \
                mock.patch.object(page_camera, "Detector", SlowDetector):
            p.toggle()
            self.assertTrue(pump(lambda: p.start_btn.text()
                                 == "Download model"))
            self.assertEqual((ready, FakeQCamera.active), ([], 0))
            p.start_btn.click()
            self.assertTrue(pump(lambda: FakeQCamera.active == 1))
            p.start_btn.click()
            self.assertEqual(FakeQCamera.active, 0)

    def test_download_problem(self):
        p = self.page
        p.detector = None
        err = model_file.ModelFileError("no internet")
        with mock.patch.object(model_file, "is_ready", lambda: False), \
                mock.patch.object(model_file, "download", side_effect=err):
            p.toggle()
            pump(lambda: p.start_btn.text() == "Download model")
            p.start_btn.click()
            self.assertTrue(pump(lambda: p.preview.text == "no internet"))
            self.assertEqual(p.start_btn.text(), "Start camera")

    def test_boxes_follow_the_picture(self):
        v = self.page.preview
        for size in (QSize(900, 300), QSize(330, 900)):
            v.resize(size)
            v.show_image(picture(640, 480))
            r = v.picture_rect()
            self.assertAlmostEqual(r.width() / r.height(), 4 / 3, delta=.02)
            self.assertLessEqual(r.width(), size.width())
            self.assertLessEqual(r.height(), size.height())
        for name in theme.PALETTES:
            theme.CURRENT = name
            v.show_detections([Detection("cup", .8, (0, 0, 1, 1)),
                               Detection(UNKNOWN, .4, (.9, .9, 1, 1))])
            self.assertFalse(v.grab().isNull())
        theme.CURRENT = "dark"


class SeparationTest(unittest.TestCase):
    def test_sound_does_not_load_vision(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1]);"
                "import baakhabar_app.engine, baakhabar_app.live,"
                "baakhabar_app.alerts;"
                "sys.exit(any('vision' in m or m == 'onnxruntime'"
                " for m in sys.modules))")
        self.assertEqual(
            subprocess.run([sys.executable, "-c", code, str(SRC)]).returncode,
            0)

    def test_format_choice(self):
        def f(w, h, fps):
            return types.SimpleNamespace(resolution=lambda: QSize(w, h),
                                         maxFrameRate=lambda: fps)
        a, b, c = f(1920, 1080, 30), f(640, 480, 30), f(640, 480, 5)
        self.assertIs(camera.pick_format([a, c, b]), b)
        self.assertIsNone(camera.pick_format([]))

    def test_unknown_limit_is_below_name_limit(self):
        self.assertLess(detector.UNKNOWN_FROM, detector.NAME_FROM)


if __name__ == "__main__":
    unittest.main()
