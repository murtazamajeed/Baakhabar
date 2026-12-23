"""
SoundSense AI - one-time held-out evaluation of the final SVM.

Evaluates models/final/soundsense_final_svm.joblib on:
    - ESC-50 fold 5 test           (400 recordings, all 50 classes)
    - FSD50K CORE_PP validation    (393 recordings, subset of classes)

These sets were NOT used to choose the model. NOTE: earlier experiments
(evaluate_tuned_svm.py) already looked at these sets when comparing the
original and tuned SVMs, so they are not perfectly "untouched". Report
that honestly.

For context, the original C=1 SVM configuration is re-trained on the
same training data and evaluated alongside as a REFERENCE only.

Extra check: two ESC-50 Freesound source IDs appear both in training
(folds 1-4) and in fold 5. ESC-50 metrics are also reported with those
test clips removed.

Outputs: outputs/final_model/
Usage:   python src/evaluate_final_svm.py
"""

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from soundsense_features import FEATURE_NAMES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "experiments" / "fsd_augmented_v1"
TRAIN_PATH = DATA_DIR / "combined_train.csv"
EVAL_SETS = {
    "ESC50_fold5_test": DATA_DIR / "esc50_fold5_test.csv",
    "FSD50K_validation": DATA_DIR / "fsd50k_validation.csv",
}
MODEL_PATH = ROOT / "models" / "final" / "soundsense_final_svm.joblib"
OUT_DIR = ROOT / "outputs" / "final_model"

# FSD50K validation covers only some classes; predictions of other classes
# are expected and are counted as errors, so this warning is noise.
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")


def esc_source_id(filename):
    # ESC-50 filename format: {fold}-{freesound_id}-{take}-{target}.wav
    return str(filename).split("-")[1]


def metrics(y_true, y_pred, all_labels):
    supported = sorted(set(y_true))
    return {
        "records": int(len(y_true)),
        "supported_classes": len(supported),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1_supported_classes": f1_score(
            y_true, y_pred, labels=supported, average="macro", zero_division=0),
        "macro_f1_all50": f1_score(
            y_true, y_pred, labels=all_labels, average="macro", zero_division=0),
        "weighted_f1": f1_score(
            y_true, y_pred, average="weighted", zero_division=0),
        "macro_precision_supported": precision_score(
            y_true, y_pred, labels=supported, average="macro", zero_division=0),
        "macro_recall_supported": recall_score(
            y_true, y_pred, labels=supported, average="macro", zero_division=0),
        "predictions_outside_supported": float(
            np.mean(~np.isin(y_pred, supported))),
    }


def reference_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=1.0, gamma="scale",
                    class_weight="balanced")),
    ])


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Final model not found: {MODEL_PATH}\n"
            "Run first:  python src/train_final_svm.py"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(TRAIN_PATH)
    final = joblib.load(MODEL_PATH)
    labels = [str(c) for c in final.classes_]

    print("Training reference model (original C=1 configuration)...")
    ref = reference_model().fit(train[FEATURE_NAMES], train["category"])
    models = {"final_svm_C30": final, "reference_original_svm_C1": ref}

    esc_train_ids = set(
        train.loc[train["source_dataset"] == "ESC50", "filename"]
        .map(esc_source_id)
    )

    rows = []
    for set_name, path in EVAL_SETS.items():
        df = pd.read_csv(path)
        X, y = df[FEATURE_NAMES], df["category"].astype(str).to_numpy()

        variants = {set_name: np.ones(len(df), dtype=bool)}
        if set_name.startswith("ESC50"):
            overlap = df["filename"].map(esc_source_id).isin(esc_train_ids)
            variants[f"{set_name}_no_source_overlap"] = ~overlap.to_numpy()
            print(f"{set_name}: {int(overlap.sum())} clips share a "
                  "Freesound source with training.")

        for model_name, model in models.items():
            pred = model.predict(X).astype(str)

            for variant, mask in variants.items():
                m = metrics(y[mask], pred[mask], labels)
                rows.append({"eval_set": variant, "model": model_name, **m})

            if model_name != "final_svm_C30":
                continue

            pd.DataFrame({
                "filename": df["filename"], "true": y, "predicted": pred,
                "correct": y == pred,
            }).to_csv(OUT_DIR / f"{set_name}_predictions.csv", index=False)

            rep = classification_report(
                y, pred, labels=sorted(set(y)), output_dict=True,
                zero_division=0)
            pd.DataFrame(rep).T.to_csv(OUT_DIR / f"{set_name}_class_report.csv")

            cm_labels = sorted(set(y) | set(pred))
            pd.DataFrame(
                confusion_matrix(y, pred, labels=cm_labels),
                index=[f"true_{l}" for l in cm_labels],
                columns=[f"pred_{l}" for l in cm_labels],
            ).to_csv(OUT_DIR / f"{set_name}_confusion_matrix.csv")

            pairs = (
                pd.DataFrame({"true": y, "predicted": pred})
                .query("true != predicted")
                .value_counts().rename("count").reset_index().head(15)
            )
            pairs.to_csv(OUT_DIR / f"{set_name}_top_confusions.csv",
                         index=False)

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / "final_evaluation_metrics.csv", index=False)

    pd.set_option("display.width", 200)
    show = summary[[
        "eval_set", "model", "records", "accuracy", "balanced_accuracy",
        "macro_f1_supported_classes", "macro_f1_all50", "weighted_f1",
    ]].round(4)

    text = [
        "SOUNDSENSE AI - FINAL HELD-OUT EVALUATION",
        "=" * 65,
        f"Final model: {MODEL_PATH.relative_to(ROOT)}",
        "Model selection used grouped CV only, not these sets.",
        "Caveat: these sets were viewed once before in evaluate_tuned_svm.py.",
        "Reference model = original C=1 config, retrained here for context.",
        "macro_f1_supported_classes: averaged over classes present in that set.",
        "macro_f1_all50: averaged over all 50 classes (absent classes = 0).",
        "",
        show.to_string(index=False),
    ]
    (OUT_DIR / "final_evaluation_report.txt").write_text(
        "\n".join(text), encoding="utf-8")
    print("\n".join(text))
    print(f"\nReports saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()
