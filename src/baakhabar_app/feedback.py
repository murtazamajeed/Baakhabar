"""Corrections from the "Wrong answer" button, saved for later training."""

import csv
import time

from .config import APP_DATA
from .live import save_wav

DIR = APP_DATA / "corrections"


def save_correction(audio, sr, heard, correct, folder=DIR):
    """Save the clip and append a row to corrections.csv. Returns the WAV."""
    folder.mkdir(parents=True, exist_ok=True)
    stem = time.strftime("%Y%m%d_%H%M%S")
    path = folder / f"{stem}.wav"
    n = 2
    while path.exists():
        path = folder / f"{stem}_{n}.wav"
        n += 1
    save_wav(path, audio, sr)
    log = folder / "corrections.csv"
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "file", "app_said", "correct_answer"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), path.name, heard,
                    correct])
    return path
