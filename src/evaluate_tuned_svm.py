from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report
)

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models" / "experiments" / "fsd_augmented_v1"
DATA_DIR = ROOT / "data" / "processed" / "experiments" / "fsd_augmented_v1"
OUT_DIR = ROOT / "outputs" / "fsd_augmented_v1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "Original_Augmented_SVM": MODEL_DIR / "augmented_svm.joblib",
    "Tuned_SVM_C30_GammaAuto": MODEL_DIR / "augmented_svm_tuned_candidate.joblib",
}

DATASETS = {
    "ESC50_Fold5_Test": DATA_DIR / "esc50_fold5_test.csv",
    "FSD50K_Validation": DATA_DIR / "fsd50k_validation.csv",
}

def get_label_column(df):
    for name in ["category", "actual_category", "label", "target"]:
        if name in df.columns:
            return name
    raise ValueError(f"Label column not found. Columns: {list(df.columns)}")

print("=" * 65)
print("SOUNDSENSE AI - ORIGINAL VS TUNED SVM EVALUATION")
print("=" * 65)

models = {}
for name, path in MODELS.items():
    if not path.exists():
        raise FileNotFoundError(f"Model missing: {path}")
    print(f"\nLoading {name}...")
    models[name] = joblib.load(path)

reference_model = models["Tuned_SVM_C30_GammaAuto"]

if hasattr(reference_model, "feature_names_in_"):
    feature_columns = list(reference_model.feature_names_in_)
else:
    train_path = DATA_DIR / "combined_train.csv"
    train_df = pd.read_csv(train_path)
    feature_columns = [
        c for c in train_df.columns if c.startswith("segment_")
    ]

if len(feature_columns) != 93:
    raise ValueError(f"Expected 93 features, found {len(feature_columns)}")

class_labels = [str(x) for x in reference_model.classes_]

if len(class_labels) != 50:
    raise ValueError(f"Expected 50 model classes, found {len(class_labels)}")

metrics_rows = []
class_rows = []
error_rows = []
report_lines = []

for dataset_name, csv_path in DATASETS.items():
    if not csv_path.exists():
        raise FileNotFoundError(f"Evaluation dataset missing: {csv_path}")

    print(f"\n{'-' * 65}")
    print(f"Dataset: {dataset_name}")
    print("-" * 65)

    df = pd.read_csv(csv_path)
    label_col = get_label_column(df)

    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(f"{dataset_name}: missing features: {missing[:10]}")

    X = df[feature_columns].replace([np.inf, -np.inf], np.nan)
    if X.isna().any().any():
        raise ValueError(f"{dataset_name}: missing or infinite feature values")

    y_true = df[label_col].astype(str).str.strip()

    for model_name, model in models.items():
        print(f"\nEvaluating: {model_name}")
        predictions = model.predict(X)
        y_pred = pd.Series(predictions).astype(str).str.strip()

        accuracy = accuracy_score(y_true, y_pred)
        macro_present = f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )
        macro_all_50 = f1_score(
            y_true, y_pred,
            labels=class_labels,
            average="macro",
            zero_division=0
        )
        balanced_acc = balanced_accuracy_score(y_true, y_pred)

        metrics_rows.append({
            "dataset": dataset_name,
            "model": model_name,
            "samples": len(y_true),
            "accuracy": accuracy,
            "macro_f1_present_labels": macro_present,
            "macro_f1_all_50_classes": macro_all_50,
            "balanced_accuracy": balanced_acc,
        })

        print(f"Samples: {len(y_true)}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro F1 (present labels): {macro_present:.4f}")
        print(f"Macro F1 (all 50 classes): {macro_all_50:.4f}")
        print(f"Balanced Accuracy: {balanced_acc:.4f}")

        pred_df = pd.DataFrame({
            "actual_category": y_true,
            "predicted_category": y_pred,
            "correct": y_true.to_numpy() == y_pred.to_numpy()
        })
        pred_path = OUT_DIR / f"{dataset_name}_{model_name}_predictions.csv"
        pred_df.to_csv(pred_path, index=False)

        class_report = classification_report(
            y_true,
            y_pred,
            labels=class_labels,
            target_names=class_labels,
            output_dict=True,
            zero_division=0
        )

        for category in class_labels:
            values = class_report[category]
            class_rows.append({
                "dataset": dataset_name,
                "model": model_name,
                "category": category,
                "precision": values["precision"],
                "recall": values["recall"],
                "f1_score": values["f1-score"],
                "support": values["support"],
            })

        if model_name == "Tuned_SVM_C30_GammaAuto":
            wrong = pred_df[~pred_df["correct"]]
            pairs = (
                wrong.groupby(["actual_category", "predicted_category"])
                .size()
                .reset_index(name="count")
                .sort_values("count", ascending=False)
                .head(15)
            )
            for _, row in pairs.iterrows():
                error_rows.append({
                    "dataset": dataset_name,
                    "actual_category": row["actual_category"],
                    "predicted_category": row["predicted_category"],
                    "count": int(row["count"])
                })

        report_lines.append(
            f"{dataset_name} | {model_name} | "
            f"Accuracy={accuracy:.4f} | "
            f"MacroF1-present={macro_present:.4f} | "
            f"MacroF1-all50={macro_all_50:.4f} | "
            f"BalancedAcc={balanced_acc:.4f}"
        )

metrics_df = pd.DataFrame(metrics_rows)
metrics_path = OUT_DIR / "original_vs_tuned_svm_metrics.csv"
metrics_df.to_csv(metrics_path, index=False)

class_path = OUT_DIR / "original_vs_tuned_svm_class_report.csv"
pd.DataFrame(class_rows).to_csv(class_path, index=False)

errors_path = OUT_DIR / "tuned_svm_top_error_pairs.csv"
pd.DataFrame(error_rows).to_csv(errors_path, index=False)

report_path = OUT_DIR / "original_vs_tuned_svm_evaluation_report.txt"
report_path.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("FINAL COMPARISON")
print("=" * 65)
print(metrics_df.to_string(index=False))

print("\nSaved files:")
print(metrics_path)
print(class_path)
print(errors_path)
print(report_path)

print("\nEvaluation completed. No model was overwritten or retrained.")
