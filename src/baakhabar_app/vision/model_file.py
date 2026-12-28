"""The object detection model file: where it is, and its one-time download."""

import hashlib
import urllib.request
from pathlib import Path

from ..config import APP_DATA

# D-FINE Nano (Apache-2.0), trained further by this project and exported by
# src/export_vision_model.py. See docs/vision/model.md.
FILE_NAME = "baakhabar_objects_3.onnx"
URL = ("https://github.com/murtazamajeed/Baakhabar/releases/download/"
       "vision-model-4/" + FILE_NAME)
SHA256 = "6492bfbe43f423a5d79d92cb8a120decfbb63e9b8071f8f9fa0fd1f3fd1d1c7a"
SIZE_MB = 15
MODEL_PATH = APP_DATA / "models" / FILE_NAME


class ModelFileError(Exception):
    """A message that can be shown to the user."""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_ready(path=MODEL_PATH, expected=None):
    """True if the file is there and undamaged."""
    path = Path(path)
    return path.is_file() and sha256(path) == (expected or SHA256)


def download(progress=None, path=MODEL_PATH, url=URL, expected=None):
    """Download, check, then put in place. An interrupted or damaged download
    never becomes the model file. progress(done_bytes, total_bytes)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    try:
        with urllib.request.urlopen(url, timeout=30) as r, \
                open(part, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while block := r.read(1 << 16):
                f.write(block)
                done += len(block)
                if progress:
                    progress(done, total)
        if sha256(part) != (expected or SHA256):
            raise ModelFileError("The download was damaged. Please try again.")
        part.replace(path)
    except OSError as exc:         # includes no internet and timeouts
        raise ModelFileError("The model could not be downloaded. Check the "
                             "internet connection and try again.") from exc
    finally:
        part.unlink(missing_ok=True)
    return path
