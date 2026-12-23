"""
Baakhabar - one-time held-out evaluation of the final PANNs model.

Sets: ESC-50 fold 5 test (400) and FSD50K CORE_PP validation (393).
Neither was used to select or train the model.

Reference for comparison: the previous final model (93-feature SVM,
C=30, gamma=auto), retrained here on the same training data.

Outputs: outputs/panns_v1/heldout/
Usage:   python src/evaluate_final_panns.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_final_svm import esc_source_id, metrics  # noqa: E402
from compare_panns_models import expected_calibration_error  # noqa: E402
from baakhabar_features import FEATURE_NAMES  # noqa: E402
from baakhabar_panns import (  # noqa: E402
    FINAL_MODEL, load_classifier, load_embeddings)

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "experiments" / "fsd_augmented_v1"
TRAIN_PATH = DATA_DIR / "combined_train.csv"
EVAL_SETS = {
    "ESC50_fold5_test": ("esc50_test", DATA_DIR / "esc50_fold5_test.csv"),
    "FSD50K_validation": ("fsd50k_val", DATA_DIR / "fsd50k_validation.csv"),
}
OUT_DIR = ROOT / "outputs" / "panns_v1" / "heldout"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # always the CNN14 model: these embeddings are CNN14's
    final = load_classifier(FINAL_MODEL)
    labels = [str(c) for c in final.classes_]

    train = pd.read_csv(TRAIN_PATH)
    print("Training reference 93-feature SVM (previous final model)...")
    ref = make_pipeline(
        StandardScaler(), SVC(C=30, gamma="auto", class_weight="balanced"),
    ).fit(train[FEATURE_NAMES], train["category"])
    esc_train_ids = set(train.loc[train.source_dataset == "ESC50",
                                  "filename"].map(esc_source_id))

    rows = []
    for set_name, (split, csv_path) in EVAL_SETS.items():
        df = pd.read_csv(csv_path)
        y = df["category"].astype(str).to_numpy()
        emb = load_embeddings(split, expected_filenames=df["filename"])

        proba = final.predict_proba(emb)
        order = np.argsort(proba, axis=1)[:, ::-1]
        classes = np.asarray(labels)
        pred = classes[order[:, 0]]
        top3 = np.array([y[i] in classes[order[i, :3]] for i in range(len(y))])
        conf = proba.max(axis=1)
        ref_pred = ref.predict(df[FEATURE_NAMES]).astype(str)

        variants = {set_name: np.ones(len(df), bool)}
        if set_name.startswith("ESC50"):
            overlap = df["filename"].map(esc_source_id).isin(esc_train_ids)
            variants[f"{set_name}_no_source_overlap"] = ~overlap.to_numpy()

        for variant, m in variants.items():
            rows.append({"eval_set": variant, "model": "panns_lr_final",
                         **metrics(y[m], pred[m], labels),
                         "top3_accuracy": top3[m].mean(),
                         "ece_top1": expected_calibration_error(
                             conf[m], pred[m] == y[m])})
            rows.append({"eval_set": variant,
                         "model": "reference_93feat_svm_C30",
                         **metrics(y[m], ref_pred[m], labels),
                         "top3_accuracy": np.nan, "ece_top1": np.nan})

        pd.DataFrame({
            "filename": df["filename"], "true": y, "predicted": pred,
            "probability": conf.round(4),
            "top2": classes[order[:, 1]], "top3": classes[order[:, 2]],
            "correct": pred == y,
        }).to_csv(OUT_DIR / f"{set_name}_predictions.csv", index=False)
        pd.DataFrame(classification_report(
            y, pred, labels=sorted(set(y)), output_dict=True, zero_division=0,
        )).T.to_csv(OUT_DIR / f"{set_name}_class_report.csv")
        cm_labels = sorted(set(y) | set(pred))
        pd.DataFrame(confusion_matrix(y, pred, labels=cm_labels),
                     index=[f"true_{l}" for l in cm_labels],
                     columns=[f"pred_{l}" for l in cm_labels],
                     ).to_csv(OUT_DIR / f"{set_name}_confusion_matrix.csv")
        (pd.DataFrame({"true": y, "predicted": pred})
         .query("true != predicted").value_counts().rename("count")
         .reset_index().head(15)
         .to_csv(OUT_DIR / f"{set_name}_top_confusions.csv", index=False))

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / "heldout_metrics.csv", index=False)
    pd.set_option("display.width", 230)
    cols = ["eval_set", "model", "records", "accuracy", "balanced_accuracy",
            "macro_f1_supported_classes", "macro_f1_all50", "weighted_f1",
            "top3_accuracy", "ece_top1"]
    text = [
        "BAAKHABAR - HELD-OUT EVALUATION: PANNs MODEL",
        "=" * 70,
        "Final model: models/final/baakhabar_panns_lr.joblib",
        "Selected with grouped CV only; these sets not used for selection.",
        "macro_f1_supported_classes: over classes present in that set.",
        "macro_f1_all50: over all 50 classes (absent classes count as 0).",
        "",
        summary[cols].round(4).to_string(index=False),
    ]
    (OUT_DIR / "heldout_report.txt").write_text("\n".join(text),
                                                encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
