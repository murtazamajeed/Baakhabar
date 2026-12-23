"""Download the MN40 weights (274 MB) into ~/panns_data and check them."""

import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baakhabar_panns import LABELS_CSV, MN40_CHECKPOINT  # noqa: E402

URL = ("https://github.com/fschmid56/EfficientAT/releases/download/v0.0.1/"
       "mn40_as_ext_mAP_487.pt")
LABELS_URL = ("https://storage.googleapis.com/us_audioset/youtube_corpus/"
              "v1/csv/class_labels_indices.csv")
SHA256 = "ef631a07d8de8c706e66a9425925af50e0e00d634ff39c08f82d5bc1b6fe431a"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    # panns_inference needs this label list and cannot fetch it on Windows
    if not LABELS_CSV.is_file():
        LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
        part = LABELS_CSV.with_suffix(".part")
        urllib.request.urlretrieve(LABELS_URL, part)
        part.replace(LABELS_CSV)
        print(f"Installed: {LABELS_CSV}")
    if MN40_CHECKPOINT.is_file() and sha256(MN40_CHECKPOINT) == SHA256:
        print(f"Already installed: {MN40_CHECKPOINT}")
        return
    MN40_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    part = MN40_CHECKPOINT.with_suffix(".part")
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, part)
    if sha256(part) != SHA256:
        part.unlink()
        sys.exit("Download is damaged (checksum differs). Please run again.")
    part.replace(MN40_CHECKPOINT)
    print(f"Installed: {MN40_CHECKPOINT}")


if __name__ == "__main__":
    main()
