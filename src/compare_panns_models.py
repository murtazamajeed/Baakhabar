"""
SoundSense AI - grouped CV comparison: 93-feature SVM vs PANNs embeddings.

Fold protocols (both reported, uploader folds are PRIMARY):
    clip_folds     : outputs/fsd_augmented_v1/grouped_cv_fold_assignments.csv
    uploader_folds : outputs/fsd_augmented_v1/uploader_grouped_cv_folds.csv

Held-out sets (ESC-50 fold 5, FSD50K validation) are NOT used here.

Outputs: outputs/panns_v1/
    cv_model_comparison.csv, cv_fold_metrics.csv, cv_comparison_report.txt
    oof_predictions_<model>_<protocol>.csv (selected model only)

Usage:  python src/compare_panns_models.py
"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from soundsense_features import FEATURE_NAMES  # noqa: E402
from soundsense_panns import load_embeddings  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = (ROOT / "data" / "processed" / "experiments" / "fsd_augmented_v1"
              / "combined_train.csv")
FOLDS = {
    "uploader_folds": ROOT / "outputs" / "fsd_augmented_v1"
                      / "uploader_grouped_cv_folds.csv",
    "clip_folds": ROOT / "outputs" / "fsd_augmented_v1"
                  / "grouped_cv_fold_assignments.csv",
}
OUT_DIR = ROOT / "outputs" / "panns_v1"


def lr(C):
    return lambda: make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))


MODELS = {
    # name: (feature set, factory)
    "baseline_93feat_svm_C30": ("features93", lambda: make_pipeline(
        StandardScaler(),
        SVC(C=30, gamma="auto", class_weight="balanced"))),
    "panns_lr_C0.03": ("panns", lr(0.03)),
    "panns_lr_C0.1": ("panns", lr(0.1)),
    "panns_lr_C1": ("panns", lr(1.0)),
    "panns_svm_C10": ("panns", lambda: make_pipeline(
        StandardScaler(),
        SVC(C=10, gamma="scale", class_weight="balanced"))),
}


def expected_calibration_error(conf, correct, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return ece


def load_folds(path, n):
    f = pd.read_csv(path).sort_values("row_index")
    if len(f) != n or not (f["row_index"].to_numpy() == np.arange(n)).all():
        raise ValueError(f"Fold file does not match training rows: {path}")
    return f["fold"].to_numpy()


def main():
    train = pd.read_csv(TRAIN_PATH)
    y = train["category"].astype(str).to_numpy()
    domain = train["source_dataset"].to_numpy()
    labels = sorted(set(y))

    X = {
        "features93": train[FEATURE_NAMES].to_numpy(),
        "panns": load_embeddings("train", expected_filenames=train["filename"]),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary, fold_rows, oof = [], [], {}

    for protocol, path in FOLDS.items():
        folds = load_folds(path, len(y))
        for name, (feat, make) in MODELS.items():
            start = time.time()
            pred = np.empty(len(y), dtype=object)
            conf = np.full(len(y), np.nan)
            for k in np.unique(folds):
                tr, te = folds != k, folds == k
                model = make().fit(X[feat][tr], y[tr])
                pred[te] = model.predict(X[feat][te])
                if hasattr(model, "predict_proba"):
                    conf[te] = model.predict_proba(X[feat][te]).max(axis=1)
                fold_rows.append({
                    "protocol": protocol, "model": name, "fold": int(k),
                    "accuracy": accuracy_score(y[te], pred[te]),
                    "macro_f1": f1_score(y[te], pred[te], labels=labels,
                                         average="macro", zero_division=0),
                })
            correct = pred == y
            fm = pd.DataFrame(fold_rows)
            fm = fm[(fm.protocol == protocol) & (fm.model == name)]
            row = {
                "protocol": protocol, "model": name,
                "accuracy": accuracy_score(y, pred),
                "macro_f1_all50": f1_score(y, pred, labels=labels,
                                           average="macro", zero_division=0),
                "macro_f1_fold_std": fm["macro_f1"].std(),
                "balanced_accuracy": balanced_accuracy_score(y, pred),
            }
            for d in ("ESC50", "FSD50K_CORE_PP"):
                m = domain == d
                row[f"{d}_accuracy"] = accuracy_score(y[m], pred[m])
                row[f"{d}_macro_f1_supported"] = f1_score(
                    y[m], pred[m], labels=sorted(set(y[m])),
                    average="macro", zero_division=0)
            row["ece_top1"] = (expected_calibration_error(conf, correct)
                               if np.isfinite(conf).all() else np.nan)
            summary.append(row)
            oof[(name, protocol)] = (pred, conf)
            print(f"[{protocol}] {name:26s} acc {row['accuracy']:.4f}  "
                  f"macroF1 {row['macro_f1_all50']:.4f}  "
                  f"({time.time() - start:.0f}s)", flush=True)

    summary = pd.DataFrame(summary)
    summary.to_csv(OUT_DIR / "cv_model_comparison.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(OUT_DIR / "cv_fold_metrics.csv", index=False)

    primary = summary[summary.protocol == "uploader_folds"]
    best = primary.sort_values("macro_f1_all50", ascending=False).iloc[0]
    best_name = best["model"]

    for protocol in FOLDS:
        pred, conf = oof[(best_name, protocol)]
        pd.DataFrame({
            "row_index": np.arange(len(y)), "domain": domain,
            "filename": train["filename"], "true": y, "predicted": pred,
            "confidence": conf,
        }).to_csv(OUT_DIR / f"oof_predictions_{best_name}_{protocol}.csv",
                  index=False)

    pd.set_option("display.width", 220)
    cols = ["protocol", "model", "accuracy", "macro_f1_all50",
            "macro_f1_fold_std", "balanced_accuracy",
            "ESC50_macro_f1_supported", "FSD50K_CORE_PP_macro_f1_supported",
            "ece_top1"]
    report = [
        "SOUNDSENSE AI - GROUPED CV: 93-FEATURE SVM vs PANNs EMBEDDINGS",
        "=" * 70,
        "Primary protocol: uploader_folds (FSD50K grouped by uploader).",
        "Held-out ESC-50 fold 5 / FSD50K validation NOT used.",
        "ece_top1: expected calibration error of the top-1 probability",
        "          (lower is better; NaN = model gives no probabilities).",
        "",
        summary[cols].round(4).to_string(index=False),
        "",
        f"Selected (best macro F1 on uploader_folds): {best_name}",
    ]
    (OUT_DIR / "cv_comparison_report.txt").write_text("\n".join(report),
                                                      encoding="utf-8")
    print("\n" + "\n".join(report))


if __name__ == "__main__":
    main()
