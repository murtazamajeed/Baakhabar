"""
Baakhabar - predict the sound category of an audio file (PANNs model).

    python src/predict_audio_panns.py "path\\to\\audio.wav"
    python src/predict_audio_panns.py "long_recording.wav" --timeline

Prints the top categories with model probabilities for the whole file.
For files longer than 10 s (or with --timeline) it also prints a
timeline: what the model hears in each 5-second window.

The GUI (src/app.py) runs this script and reads the
"Predicted category:" line, so keep that line's format unchanged.

Probabilities: on grouped CV and held-out data the top-1 probability was
well calibrated (expected calibration error about 0.03-0.05), but they
are still estimates for these 50 categories only. A sound outside the
50 categories will still be mapped to one of them.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baakhabar_panns import (  # noqa: E402
    PANNS_SR, PannsEmbedder, highpass, load_audio_file,
    load_classifier,
)
from baakhabar_extra import UNKNOWN  # noqa: E402

SUPPORTED_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}
LOW_CONFIDENCE = 0.50
WINDOW_SECONDS = 5.0
TIMELINE_AFTER_SECONDS = 10.0
SILENCE_RMS = 1e-3


def label(prob):
    return "" if prob >= LOW_CONFIDENCE else "  (low confidence)"


def main():
    parser = argparse.ArgumentParser(description="Baakhabar (PANNs)")
    parser.add_argument("audio_path")
    parser.add_argument("--model", default=None)
    parser.add_argument("--top", type=int, default=3,
                        help="How many categories to list (1-50).")
    parser.add_argument("--highpass", type=float, default=0,
                        help="Remove low-frequency rumble below this many "
                             "Hz before analysis (e.g. 150 for wind). "
                             "0 = off.")
    parser.add_argument("--timeline", action="store_true",
                        help="Always print the 5-second window timeline.")
    args = parser.parse_args()

    try:
        path = Path(args.audio_path).resolve()
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{path.suffix}'. "
                f"Use one of: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
        k = min(max(args.top, 1), 50)

        print("\n========== BAAKHABAR (PANNs) ==========")
        model = load_classifier(args.model)
        embedder = PannsEmbedder()

        audio = load_audio_file(path)
        duration = audio.size / PANNS_SR
        if np.sqrt(np.mean(audio ** 2)) < SILENCE_RMS:
            raise ValueError("Audio is silent or almost silent.")
        if args.highpass > 0:
            audio = highpass(audio, PANNS_SR, args.highpass)

        ranking = embedder.rank(model, audio)

        print("\n========== AUDIO INFORMATION ==========")
        print("File:", path.name)
        print("Duration:", f"{duration:.2f} seconds")
        if args.highpass > 0:
            print("Wind/rumble filter:", f"high-pass {args.highpass:g} Hz")

        print("\n========== PREDICTION RESULT ==========")
        if ranking[0][0] == UNKNOWN:
            ranking = ranking[1:][:k]
            print("Predicted category: UNKNOWN to this application")
            print("Closest guess:", ranking[0][0], f"{ranking[0][1]:.1%}")
        else:
            ranking = ranking[:k]
            print("Predicted category:", ranking[0][0])
            print("Probability:",
                  f"{ranking[0][1]:.1%}{label(ranking[0][1])}")
        print("\nTop candidates:")
        for i, (name, p) in enumerate(ranking, start=1):
            print(f"  {i}. {name:20s} {p:6.1%}")

        if args.timeline or duration > TIMELINE_AFTER_SECONDS:
            win = int(WINDOW_SECONDS * PANNS_SR)
            print(f"\n========== TIMELINE ({WINDOW_SECONDS:.0f} s windows) "
                  "==========")
            for start in range(0, audio.size, win):
                chunk = audio[start:start + win]
                if chunk.size < PANNS_SR:          # skip tail under 1 s
                    break
                t0, t1 = start / PANNS_SR, (start + chunk.size) / PANNS_SR
                if np.sqrt(np.mean(chunk ** 2)) < SILENCE_RMS:
                    print(f"  {t0:6.1f}-{t1:6.1f} s  (quiet)")
                    continue
                name, p = embedder.rank(model, chunk)[0]
                if name == UNKNOWN:
                    print(f"  {t0:6.1f}-{t1:6.1f} s  unknown sound")
                    continue
                print(f"  {t0:6.1f}-{t1:6.1f} s  {name:20s} {p:6.1%}"
                      f"{label(p)}")

        print("\nPREDICTION COMPLETED SUCCESSFULLY!")
        return 0

    except Exception as error:
        print("\nPREDICTION FAILED!")
        print("Reason:", error)
        return 1


if __name__ == "__main__":
    sys.exit(main())
