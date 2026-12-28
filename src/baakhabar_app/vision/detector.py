"""Finds and names objects in one image (ONNX Runtime, CPU only)."""

import json
import os
from dataclasses import dataclass

import numpy as np

from .model_file import MODEL_PATH

NAME_FROM = 0.50        # at least this score: show the name
UNKNOWN_FROM = 0.35     # between the two: something is there, name unsure
UNKNOWN = "unknown_object"
MAX_OBJECTS = 20
BIRDS = {"chicken", "duck", "goose", "swan", "eagle", "owl", "parrot",
         "sparrow", "penguin"}


class DetectorError(Exception):
    """A message that can be shown to the user."""


@dataclass(frozen=True)
class Detection:
    name: str
    score: float
    box: tuple          # left, top, right, bottom; 0-1 of the image


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1])
                    + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def select(labels, boxes, scores, names):
    """Raw model output (boxes 0-1) to a clean list, best score first."""
    labels, scores = np.ravel(labels), np.ravel(scores)
    boxes = np.reshape(boxes, (-1, 4))
    if not len(labels) == len(scores) == len(boxes):
        raise ValueError("labels, boxes and scores do not match")
    kept = []
    for i in np.argsort(-scores):
        score = float(scores[i])
        if not score >= UNKNOWN_FROM or len(kept) >= MAX_OBJECTS:
            break
        if not np.isfinite(boxes[i]).all():
            continue
        box = tuple(float(v) for v in np.clip(boxes[i], 0, 1))
        if box[2] - box[0] <= 0 or box[3] - box[1] <= 0:
            continue
        known = score >= NAME_FROM and 0 <= labels[i] < len(names)
        name = names[int(labels[i])] if known else UNKNOWN
        # The model can answer twice for one object. An unsure box that partly
        # repeats a box already kept is not a new, unknown object.
        if any(_iou(box, k.box) > (0.4 if not known else
                                   0.5 if k.name == name else 0.7)
               for k in kept):
            continue
        kept.append(Detection(name, score, box))
    out = []
    for k in kept:
        if k.name == "bird":
            k = _kind_of_bird(k, labels, boxes, scores, names)
        if k.name not in BIRDS or not any(
                o.name == k.name and _iou(o.box, k.box) > 0.5 for o in out):
            out.append(k)
    return out


def _kind_of_bird(bird, labels, boxes, scores, names):
    """The model often gives "bird" and "duck" for one bird. Show the kind when
    its own score is high enough for a name, even if "bird" scores more."""
    best = bird
    for i in np.flatnonzero(scores >= NAME_FROM):
        if not 0 <= labels[i] < len(names) or not np.isfinite(boxes[i]).all():
            continue
        name, box = names[int(labels[i])], tuple(
            float(v) for v in np.clip(boxes[i], 0, 1))
        if name in BIRDS and _iou(box, bird.box) > 0.6 and (
                best is bird or scores[i] > best.score):
            best = Detection(name, float(scores[i]), bird.box)
    return best


def threads():
    """Half of the CPU cores at most, so that sound keeps the others."""
    return max(1, min(4, (os.cpu_count() or 2) // 2))


class Detector:
    def __init__(self, path=MODEL_PATH, session=None):
        if session is None:
            session = self._open(path)
        self.session = session
        self.size = int(session.get_inputs()[0].shape[2])   # square picture
        try:
            meta = session.get_modelmeta().custom_metadata_map
            self.names = list(json.loads(meta["names"]))
        except (KeyError, ValueError, TypeError) as exc:
            raise DetectorError("The model file has no list of object "
                                "names.") from exc

    @staticmethod
    def _open(path):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise DetectorError(
                "The camera needs one more package. Run:\n"
                "pip install -r requirements.txt\n"
                f"({exc})") from exc
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads()
        opts.inter_op_num_threads = 1
        # Without this, idle threads keep the CPU busy between frames.
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        try:
            return ort.InferenceSession(str(path), opts,
                                        providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise DetectorError("The object detection model could not be "
                                "opened.") from exc

    def detect(self, rgb):
        """rgb: uint8 array, self.size x self.size x 3."""
        if rgb.shape != (self.size, self.size, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"unexpected image {rgb.shape} {rgb.dtype}")
        x = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        labels, boxes, scores = self.session.run(
            ["labels", "boxes", "scores"],
            {"images": x, "orig_target_sizes": np.array([[1, 1]], np.int64)})
        return select(labels, boxes, scores, self.names)
