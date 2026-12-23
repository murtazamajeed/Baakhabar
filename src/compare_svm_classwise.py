from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    precision_recall_fscore_support
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/fsd_augmented_v1"
MODELS = ROOT / "models/experiments/fsd_augmented_v1"

MODEL_CLASSES = {
    "Original": MODELS / "augmented_svm.joblib",
    "Tuned": MODELS / "augmented_svm_tuned_candidate.joblib",
}

DATASETS = {
    "ESC50": "ESC50_Fold5_Test",
    "FSD50K": "FSD50K_Validation",
}

print("=" * 65)
print("SOUNDSENSE AI - FINAL CLASS-WISE COMPARISON")
print("=" * 65)

models = {
    name: joblib.load(path)
    for name, path in MODEL_CLASSES.items()
}

common_classes = sorted(models["Original"].classes_)

if not np.array_equal(
    models["Original"].classes_,
    models["Tuned"].classes_
):
    raise ValueError("Original and tuned model classes differ.")

all_metrics = []
all_classes = []

for dataset, filename in DATASETS.items():

    print(f"\n========== {dataset} ==========")

    actual_labels = None
    predictions = {}

    for model_name in ("Original", "Tuned"):

        file = OUT / f"{filename}_{MODEL_CLASSES[model_name].stem.replace('augmented_svm', 'Original_Augmented_SVM') if model_name == 'Original' else filename + '_Tuned_SVM_C30_GammaAuto'}_predictions.csv"

        # Use explicit prediction filenames.
        if model_name == "Original":
            file = OUT / f"{filename}_Original_Augmented_SVM_predictions.csv"
        else:
            file = OUT / f"{filename}_Tuned_SVM_C30_GammaAuto_predictions.csv"

        if not file.exists():
            raise FileNotFoundError(file)

        df = pd.read_csv(file)

        y_true = df["actual_category"].astype(str).str.strip().to_numpy()
        y_pred = df["predicted_category"].astype(str).str.strip().to_numpy()

        if actual_labels is None:
            actual_labels = sorted(set(y_true))

        predictions[model_name] = (y_true, y_pred)

        # Macro F1 over actual evaluation categories only.
        actual_f1 = f1_score(
            y_true, y_pred,
            labels=actual_labels,
            average="macro",
            zero_division=0
        )

        # Also show the union and complete 50-class definitions.
        union_f1 = f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        )

        all50_f1 = f1_score(
            y_true, y_pred,
            labels=common_classes,
            average="macro",
            zero_division=0
        )

        accuracy = accuracy_score(y_true, y_pred)
        balanced = balanced_accuracy_score(y_true, y_pred)

        all_metrics.append({
            "dataset": dataset,
            "model": model_name,
            "samples": len(y_true),
            "accuracy": accuracy,
            "macro_f1_actual_classes": actual_f1,
            "macro_f1_union": union_f1,
            "macro_f1_all_50": all50_f1,
            "balanced_accuracy": balanced,
        })

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=actual_labels,
                zero_division=0
            )
        )

        for i, category in enumerate(actual_labels):
            all_classes.append({
                "dataset": dataset,
                "category": category,
                "model": model_name,
                "precision": precision[i],
                "recall": recall[i],
                "f1_score": f1[i],
                "support": support[i],
            })

        print(f"\n{model_name}:")
        print("Accuracy:", round(accuracy, 4))
        print("Macro F1 - actual classes:", round(actual_f1, 4))
        print("Macro F1 - union:", round(union_f1, 4))
        print("Macro F1 - all 50:", round(all50_f1, 4))
        print("Balanced accuracy:", round(balanced, 4))

    # Compare per-class F1.
    class_df = pd.DataFrame([
        row for row in all_classes
        if row["dataset"] == dataset
    ])

    original = (
        class_df[class_df["model"] == "Original"]
        .set_index("category")
    )

    tuned = (
        class_df[class_df["model"] == "Tuned"]
        .set_index("category")
    )

    comparison = pd.DataFrame({
        "dataset": dataset,
        "category": original.index,
        "support": original["support"],
        "original_f1": original["f1_score"],
        "tuned_f1": tuned["f1_score"],
        "f1_change": tuned["f1_score"] - original["f1_score"],
    }).reset_index(drop=True)

    comparison.to_csv(
        OUT / f"{dataset}_classwise_f1_comparison.csv",
        index=False
    )

    print("\nTOP 5 IMPROVED CLASSES:")
    print(
        comparison.sort_values("f1_change", ascending=False)
        .head(5).to_string(index=False)
    )

    print("\nTOP 5 DECLINED CLASSES:")
    print(
        comparison.sort_values("f1_change")
        .head(5).to_string(index=False)
    )

# Save final reports.
pd.DataFrame(all_metrics).to_csv(
    OUT / "final_consistent_model_metrics.csv",
    index=False
)

pd.DataFrame(all_classes).to_csv(
    OUT / "final_consistent_class_reports.csv",
    index=False
)

print("\n========== FINAL AUDIT COMPLETED ==========")
print("Metrics:", OUT / "final_consistent_model_metrics.csv")
print("Class reports:", OUT / "final_consistent_class_reports.csv")
print("Dataset-wise class comparisons saved.")
print("\nOriginal models and tuned candidate remain unchanged.")
