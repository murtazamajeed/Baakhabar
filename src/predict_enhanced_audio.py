"""
SoundSense AI - command-line prediction for one audio file.

Uses the final model (models/final/soundsense_final_svm.joblib) and the
canonical feature extractor (src/soundsense_features.py).

Usage (PowerShell, from the project folder):
    python src/predict_enhanced_audio.py "path\\to\\audio.wav"
    python src/predict_enhanced_audio.py "audio.wav" --top 5
    python src/predict_enhanced_audio.py "audio.wav" --model "models\\experiments\\fsd_augmented_v1\\augmented_svm.joblib"

The GUI (src/app.py) runs this script and reads the
"Predicted category:" line, so keep that line's format unchanged.

Note: the "top" list is a RANKING by SVM decision score. These scores
are not calibrated probabilities, so no percentage confidence is shown.
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from soundsense_features import (  # noqa: E402
    FEATURE_NAMES, N_SEGMENTS, SAMPLE_RATE, extract_features, load_audio,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "final" / "soundsense_final_svm.joblib"
SUPPORTED_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}
EXPECTED_CLASSES = 50


def load_model(model_path):
    model_path = Path(model_path)
    if not model_path.is_file():
        hint = ""
        if model_path == DEFAULT_MODEL:
            hint = "\nTrain it first:  python src/train_final_svm.py"
        raise FileNotFoundError(f"Model not found: {model_path}{hint}")

    model = joblib.load(model_path)

    names = getattr(model, "feature_names_in_", None)
    if names is None or list(names) != FEATURE_NAMES:
        raise ValueError("Model feature names/order do not match the extractor.")

    classes = getattr(model, "classes_", None)
    if classes is None or len(classes) != EXPECTED_CLASSES:
        raise ValueError("Model must contain exactly 50 categories.")

    return model, [str(c) for c in classes]


def rank_categories(model, classes, features, top_k):
    X = pd.DataFrame([features], columns=FEATURE_NAMES)
    prediction = str(model.predict(X)[0])

    ranking = [prediction]
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X))[0]
        if scores.shape[0] == len(classes):
            order = np.argsort(scores)[::-1]
            ranking = [classes[i] for i in order]
            # SVC.predict uses one-vs-one voting; keep it as rank 1.
            ranking.remove(prediction)
            ranking.insert(0, prediction)
    return prediction, ranking[:top_k]


def main():
    parser = argparse.ArgumentParser(
        description="SoundSense AI - 50 category audio prediction")
    parser.add_argument("audio_path", help="Path to a WAV/FLAC/OGG/MP3 file.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL),
                        help="Path to a trained .joblib pipeline.")
    parser.add_argument("--top", type=int, default=3,
                        help="How many ranked categories to show (1-10).")
    args = parser.parse_args()

    try:
        audio_path = Path(args.audio_path).resolve()
        if audio_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{audio_path.suffix}'. "
                f"Use one of: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
        top_k = min(max(args.top, 1), 10)

        print("\n========== SOUNDSENSE AI ==========")
        model, classes = load_model(args.model)
        print("Model:", Path(args.model).name)

        audio = load_audio(audio_path)
        features = extract_features(audio)
        prediction, ranking = rank_categories(model, classes, features, top_k)

        print("\n========== AUDIO INFORMATION ==========")
        print("File:", audio_path.name)
        print("Duration:", f"{audio.size / SAMPLE_RATE:.2f} seconds")
        print("Sample rate:", SAMPLE_RATE)
        print("Audio segments:", N_SEGMENTS)
        print("Features extracted:", len(FEATURE_NAMES))

        print("\n========== PREDICTION RESULT ==========")
        print("Predicted category:", prediction)
        if len(ranking) > 1:
            print("\nTop candidates (ranked by SVM score, not probability):")
            for i, name in enumerate(ranking, start=1):
                print(f"  {i}. {name}")

        print("\nPREDICTION COMPLETED SUCCESSFULLY!")
        return 0

    except Exception as error:
        print("\nPREDICTION FAILED!")
        print("Reason:", error)
        return 1


if __name__ == "__main__":
    sys.exit(main())
