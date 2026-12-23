"""
SoundSense AI - train the final PANNs-embedding classifier.

Selected via grouped CV only (src/compare_panns_models.py, primary
protocol = uploader-level folds):
    StandardScaler + LogisticRegression(C=0.03, class_weight="balanced")
    on 2048-D PANNs CNN14 embeddings.

C=0.03 and C=0.1 are tied (macro F1 0.8388 vs 0.8384); the comparison
script's rule (best uploader-fold macro F1) picked C=0.03.

Output: models/final/soundsense_panns_lr.joblib (+ _metadata.json)
Usage:  python src/train_final_panns.py [--force]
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
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from soundsense_panns import (  # noqa: E402
    EMBED_DIM, FINAL_MODEL, MIN_SECONDS, PANNS_SR, load_embeddings,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = (ROOT / "data" / "processed" / "experiments" / "fsd_augmented_v1"
              / "combined_train.csv")
CV_REPORT = ROOT / "outputs" / "panns_v1" / "cv_model_comparison.csv"
META_PATH = FINAL_MODEL.with_name("soundsense_panns_lr_metadata.json")
LR_PARAMS = {"C": 0.03, "max_iter": 3000, "class_weight": "balanced"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true",
                        help="Replace an existing final model file.")
    args = parser.parse_args()
    if FINAL_MODEL.exists() and not args.force:
        print(f"Model already exists: {FINAL_MODEL}\nUse --force to retrain.")
        return

    train = pd.read_csv(TRAIN_PATH, usecols=["source_dataset", "filename",
                                             "fold", "category"])
    if ((train.source_dataset == "ESC50") & (train.fold == 5)).any():
        raise ValueError("ESC-50 fold 5 (test set) found in training data.")
    X = load_embeddings("train", expected_filenames=train["filename"])
    y = train["category"].astype(str).to_numpy()
    print("Training clips:", len(y), "| embedding dim:", X.shape[1],
          "| categories:", len(set(y)))

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(**LR_PARAMS)),
    ]).fit(X, y)

    FINAL_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, FINAL_MODEL)

    cv = (pd.read_csv(CV_REPORT).to_dict(orient="records")
          if CV_REPORT.is_file() else None)
    META_PATH.write_text(json.dumps({
        "model_name": "SoundSense PANNs CNN14 + Logistic Regression",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pipeline": "PANNs CNN14 embedding (2048-D) -> StandardScaler -> "
                    "LogisticRegression",
        "lr_params": LR_PARAMS,
        "audio": {"sample_rate": PANNS_SR, "mono": True,
                  "min_seconds_repeat_pad": MIN_SECONDS,
                  "panns_checkpoint": "Cnn14_mAP=0.431.pth"},
        "embedding_dim": EMBED_DIM,
        "training_clips": int(len(y)),
        "selection_protocol": "Grouped 3-fold CV, uploader-level folds "
                              "primary; held-out sets not used.",
        "grouped_cv_evidence": cv,
        "classes": [str(c) for c in model.classes_],
        "versions": {"python": platform.python_version(),
                     "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit_learn": sklearn.__version__},
    }, indent=2), encoding="utf-8")

    print("Saved model:", FINAL_MODEL)
    print("\nTRAINING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
