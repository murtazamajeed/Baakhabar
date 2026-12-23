"""
SoundSense AI - Train the selected final SVM model.

Model selection was done ONLY with the saved group-aware 3-fold CV
(outputs/fsd_augmented_v1/grouped_model_comparison/). The held-out sets
(ESC-50 fold 5 and FSD50K validation) are NOT used here.

Selected configuration: StandardScaler + SVC(RBF, C=30, gamma="auto",
class_weight="balanced").

Why this one: in grouped CV it beats the original C=1 SVM clearly
(Macro F1 0.467 vs 0.424, better on every fold). The domain-balanced and
class-domain-balanced variants are within 0.1 percentage point of it,
which is far smaller than the fold-to-fold variation (~0.8 points), so
the simplest of the tied models is chosen.

Output (new files, nothing existing is overwritten unless --force):
    models/final/soundsense_final_svm.joblib
    models/final/soundsense_final_svm_metadata.json

Usage (PowerShell, from the project folder):
    python src/train_final_svm.py
"""

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from soundsense_features import FEATURE_NAMES, EXTRACTION_CONFIG  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "experiments" / "fsd_augmented_v1"
TRAIN_PATH = DATA_DIR / "combined_train.csv"
CV_SUMMARY = (
    ROOT / "outputs" / "fsd_augmented_v1" / "grouped_model_comparison"
    / "grouped_svm_model_comparison.csv"
)

MODEL_DIR = ROOT / "models" / "final"
MODEL_PATH = MODEL_DIR / "soundsense_final_svm.joblib"
META_PATH = MODEL_DIR / "soundsense_final_svm_metadata.json"

SVM_PARAMS = {
    "kernel": "rbf",
    "C": 30.0,
    "gamma": "auto",
    "class_weight": "balanced",
    "decision_function_shape": "ovr",
}


def build_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(**SVM_PARAMS)),
    ])


def load_training_data():
    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(f"Training CSV not found: {TRAIN_PATH}")

    df = pd.read_csv(TRAIN_PATH)

    missing = [c for c in FEATURE_NAMES if c not in df.columns]
    if missing:
        raise ValueError(f"Training CSV is missing features: {missing[:5]}")

    X = df[FEATURE_NAMES]
    y = df["category"].astype(str)

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Training features contain NaN or infinite values.")
    if y.nunique() != 50:
        raise ValueError(f"Expected 50 categories, found {y.nunique()}.")
    if "fold" in df.columns and (
        (df["source_dataset"] == "ESC50") & (df["fold"] == 5)
    ).any():
        raise ValueError("ESC-50 fold 5 (test set) found in training data.")

    return df, X, y


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument(
        "--force", action="store_true",
        help="Overwrite an existing final model file.",
    )
    args = parser.parse_args()

    if MODEL_PATH.exists() and not args.force:
        print(f"Final model already exists: {MODEL_PATH}")
        print("Use --force to retrain and replace it.")
        return

    df, X, y = load_training_data()
    print("Training records:", len(df))
    print(df["source_dataset"].value_counts().to_string())
    print("Features:", X.shape[1], "| Categories:", y.nunique())
    print("SVM parameters:", SVM_PARAMS)

    model = build_model()
    model.fit(X, y)

    if list(model.feature_names_in_) != FEATURE_NAMES:
        raise RuntimeError("Feature order changed during training.")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    cv_evidence = None
    if CV_SUMMARY.is_file():
        cv_evidence = pd.read_csv(CV_SUMMARY).to_dict(orient="records")

    metadata = {
        "model_name": "SoundSense final SVM (tuned, C=30, gamma=auto)",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pipeline": "StandardScaler -> SVC",
        "svm_params": SVM_PARAMS,
        "training_csv": str(TRAIN_PATH.relative_to(ROOT)),
        "training_records": int(len(df)),
        "training_records_by_domain": {
            k: int(v) for k, v in df["source_dataset"].value_counts().items()
        },
        "selection_protocol": (
            "Group-aware 3-fold CV (StratifiedGroupKFold, saved fold "
            "assignments). Held-out ESC-50 fold 5 and FSD50K validation "
            "were not used for selection."
        ),
        "grouped_cv_evidence": cv_evidence,
        "feature_extraction": EXTRACTION_CONFIG,
        "feature_names": FEATURE_NAMES,
        "classes": [str(c) for c in model.classes_],
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nSaved model:   ", MODEL_PATH)
    print("Saved metadata:", META_PATH)
    print("\nTRAINING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
