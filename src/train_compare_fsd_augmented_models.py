
import csv
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = (
    ROOT / "data" / "processed"
    / "experiments" / "fsd_augmented_v1"
)

MODEL_DIR = (
    ROOT / "models" / "experiments"
    / "fsd_augmented_v1"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "fsd_augmented_v1"
)

TRAIN_FILE = DATA_DIR / "combined_train.csv"
ESC_TEST_FILE = DATA_DIR / "esc50_fold5_test.csv"
FSD_VAL_FILE = DATA_DIR / "fsd50k_validation.csv"

EXPECTED_FEATURES = 93
EXPECTED_ESC_TRAIN = 1600
EXPECTED_COMBINED_TRAIN = 5475
EXPECTED_ESC_TEST = 400
EXPECTED_FSD_VAL = 393

RANDOM_STATE = 42


# ============================================================
# 2. METADATA COLUMNS
# ============================================================

METADATA_COLUMNS = {
    "source_dataset",
    "source_id",
    "filename",
    "fold",
    "target",
    "category",
}


# ============================================================
# 3. CREATE DIRECTORIES
# ============================================================

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 4. LOAD AND VALIDATE DATASETS
# ============================================================

def load_dataset(path, expected_rows, name):

    if not path.exists():
        raise FileNotFoundError(path)

    print(f"\nLoading {name}...")

    df = pd.read_csv(path)

    if len(df) != expected_rows:
        raise ValueError(
            f"{name}: expected {expected_rows} records, "
            f"found {len(df)}"
        )

    if df["category"].isna().any():
        raise ValueError(
            f"{name}: missing category labels detected"
        )

    if df["source_id"].isna().any():
        raise ValueError(
            f"{name}: missing source IDs detected"
        )

    print(f"{name}: {len(df)} records loaded")

    return df


train_df = load_dataset(
    TRAIN_FILE,
    EXPECTED_COMBINED_TRAIN,
    "COMBINED TRAINING"
)

esc_test_df = load_dataset(
    ESC_TEST_FILE,
    EXPECTED_ESC_TEST,
    "ESC-50 TEST"
)

fsd_val_df = load_dataset(
    FSD_VAL_FILE,
    EXPECTED_FSD_VAL,
    "FSD50K VALIDATION"
)


# ============================================================
# 5. IDENTIFY FEATURES
# ============================================================

feature_columns = [
    column
    for column in train_df.columns
    if column not in METADATA_COLUMNS
]

if len(feature_columns) != EXPECTED_FEATURES:
    raise ValueError(
        f"Expected 93 features, found {len(feature_columns)}"
    )

for name, df in [
    ("ESC TEST", esc_test_df),
    ("FSD VALIDATION", fsd_val_df),
]:

    current_features = [
        column
        for column in df.columns
        if column not in METADATA_COLUMNS
    ]

    if current_features != feature_columns:
        raise ValueError(
            f"{name}: feature schema mismatch"
        )


# ============================================================
# 6. NUMERICAL VALIDATION
# ============================================================

print("\n========== NUMERICAL VALIDATION ==========")

def prepare_features(df, name):

    X = df[feature_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if X.isna().any().any():
        raise ValueError(
            f"{name}: missing/non-numeric features"
        )

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(
            f"{name}: NaN or infinite features"
        )

    return X


X_combined = prepare_features(
    train_df,
    "Combined training"
)

X_esc_test = prepare_features(
    esc_test_df,
    "ESC test"
)

X_fsd_val = prepare_features(
    fsd_val_df,
    "FSD validation"
)

y_combined = train_df["category"].astype(str)
y_esc_test = esc_test_df["category"].astype(str)
y_fsd_val = fsd_val_df["category"].astype(str)


# ============================================================
# 7. CREATE ESC-ONLY CONTROL DATASET
# ============================================================

print("\n========== TRAINING DATA PREPARATION ==========")

esc_only_mask = (
    train_df["source_dataset"] == "ESC50"
)

X_esc_train = X_combined.loc[esc_only_mask].copy()
y_esc_train = y_combined.loc[esc_only_mask].copy()

if len(X_esc_train) != EXPECTED_ESC_TRAIN:
    raise ValueError(
        f"Expected 1600 ESC training records, "
        f"found {len(X_esc_train)}"
    )

if len(X_combined) != EXPECTED_COMBINED_TRAIN:
    raise ValueError("Combined training count mismatch")

if len(set(y_combined)) != 50:
    raise ValueError("Expected 50 training categories")

if set(y_combined) != set(y_esc_test):
    raise ValueError(
        "Training and ESC test categories do not match"
    )

if not set(y_fsd_val).issubset(set(y_combined)):
    raise ValueError(
        "FSD validation contains unknown training categories"
    )

class_names = sorted(set(y_combined))

print("ESC-only training:", len(X_esc_train))
print("Combined training:", len(X_combined))
print("ESC test:", len(X_esc_test))
print("FSD validation:", len(X_fsd_val))
print("Categories:", len(class_names))
print("Features:", len(feature_columns))


# ============================================================
# 8. DEFINE MODELS
# ============================================================

def create_random_forest():

    return RandomForestClassifier(
        n_estimators=400,
        max_features="sqrt",
        class_weight="balanced_subsample",
        min_samples_leaf=1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def create_svm():

    return Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "svm",
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced",
                decision_function_shape="ovr",
                cache_size=512,
            )
        )
    ])


MODEL_FACTORIES = {
    "random_forest": create_random_forest,
    "svm": create_svm,
}


# ============================================================
# 9. EVALUATION FUNCTION
# ============================================================

all_metrics = []


def evaluate_model(
    model,
    experiment_name,
    training_source,
    training_count,
    evaluation_name,
    evaluation_df,
    X_eval,
    y_eval,
):

    print(
        f"\nEvaluating {experiment_name} "
        f"on {evaluation_name}..."
    )

    predictions = model.predict(X_eval)

    # Only average macro F1 over classes actually
    # represented in this evaluation dataset.
    supported_classes = sorted(set(y_eval))

    accuracy = accuracy_score(
        y_eval,
        predictions
    )

    macro_f1 = f1_score(
        y_eval,
        predictions,
        labels=supported_classes,
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y_eval,
        predictions,
        labels=supported_classes,
        average="weighted",
        zero_division=0,
    )

    balanced_accuracy = balanced_accuracy_score(
        y_eval,
        predictions
    )

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print(
        f"Balanced Accuracy: "
        f"{balanced_accuracy * 100:.2f}%"
    )

    # Save metrics.
    metrics = {
        "experiment": experiment_name,
        "training_source": training_source,
        "training_records": training_count,
        "evaluation_set": evaluation_name,
        "evaluation_records": len(y_eval),
        "evaluation_classes": len(supported_classes),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "balanced_accuracy": balanced_accuracy,
    }

    all_metrics.append(metrics)

    # Save predictions.
    prediction_df = pd.DataFrame({
        "source_dataset": evaluation_df["source_dataset"],
        "source_id": evaluation_df["source_id"],
        "actual_category": y_eval,
        "predicted_category": predictions,
        "correct": (
            np.asarray(y_eval) == predictions
        ),
    })

    prediction_path = (
        OUTPUT_DIR
        / f"{experiment_name}_{evaluation_name}_predictions.csv"
    )

    prediction_df.to_csv(
        prediction_path,
        index=False
    )

    # Save per-class classification report.
    report = classification_report(
        y_eval,
        predictions,
        labels=supported_classes,
        output_dict=True,
        zero_division=0,
    )

    class_rows = []

    for category in supported_classes:

        values = report[category]

        class_rows.append({
            "experiment": experiment_name,
            "evaluation_set": evaluation_name,
            "category": category,
            "precision": values["precision"],
            "recall": values["recall"],
            "f1_score": values["f1-score"],
            "support": values["support"],
        })

    class_report_path = (
        OUTPUT_DIR
        / f"{experiment_name}_{evaluation_name}_class_report.csv"
    )

    pd.DataFrame(class_rows).to_csv(
        class_report_path,
        index=False
    )

    # Save confusion matrix across all 50 classes.
    matrix = confusion_matrix(
        y_eval,
        predictions,
        labels=class_names,
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names,
    )

    matrix_path = (
        OUTPUT_DIR
        / f"{experiment_name}_{evaluation_name}_confusion_matrix.csv"
    )

    matrix_df.to_csv(matrix_path)

    print("Saved predictions:", prediction_path)
    print("Saved class report:", class_report_path)
    print("Saved confusion matrix:", matrix_path)

    return metrics


# ============================================================
# 10. TRAIN FOUR CONTROLLED MODELS
# ============================================================

experiments = {
    "esc_only": {
        "X": X_esc_train,
        "y": y_esc_train,
        "source": "ESC50",
        "count": len(X_esc_train),
    },

    "augmented": {
        "X": X_combined,
        "y": y_combined,
        "source": "ESC50 + FSD50K",
        "count": len(X_combined),
    },
}

for experiment_name, dataset in experiments.items():

    print("\n" + "=" * 65)
    print(f"EXPERIMENT: {experiment_name.upper()}")
    print("=" * 65)

    for model_name, factory in MODEL_FACTORIES.items():

        full_name = (
            f"{experiment_name}_{model_name}"
        )

        print("\n" + "-" * 55)
        print("Training:", full_name)
        print("Training records:", dataset["count"])

        model = factory()

        model.fit(
            dataset["X"],
            dataset["y"]
        )

        print("Training completed.")

        # Save fitted model.
        model_path = (
            MODEL_DIR / f"{full_name}.joblib"
        )

        joblib.dump(
            model,
            model_path
        )

        print("Saved model:", model_path)

        # Evaluation 1: ESC-50 fold 5.
        evaluate_model(
            model=model,
            experiment_name=full_name,
            training_source=dataset["source"],
            training_count=dataset["count"],
            evaluation_name="esc50_fold5",
            evaluation_df=esc_test_df,
            X_eval=X_esc_test,
            y_eval=y_esc_test,
        )

        # Evaluation 2: FSD50K validation.
        evaluate_model(
            model=model,
            experiment_name=full_name,
            training_source=dataset["source"],
            training_count=dataset["count"],
            evaluation_name="fsd50k_validation",
            evaluation_df=fsd_val_df,
            X_eval=X_fsd_val,
            y_eval=y_fsd_val,
        )


# ============================================================
# 11. SAVE COMPARISON RESULTS
# ============================================================

print("\n========== FINAL MODEL COMPARISON ==========")

metrics_df = pd.DataFrame(all_metrics)

metrics_path = (
    OUTPUT_DIR / "model_comparison_metrics.csv"
)

metrics_df.to_csv(
    metrics_path,
    index=False
)

for _, row in metrics_df.iterrows():

    print(
        f"\n{row['experiment']:<24} "
        f"{row['evaluation_set']}"
    )

    print(
        f"Accuracy: {row['accuracy'] * 100:.2f}%"
    )

    print(
        f"Macro F1: {row['macro_f1']:.4f}"
    )

    print(
        f"Weighted F1: {row['weighted_f1']:.4f}"
    )


# ============================================================
# 12. SAVE FINAL REPORT
# ============================================================

report_path = (
    OUTPUT_DIR / "training_experiment_report.txt"
)

report_lines = [
    "SOUNDSENSE AI - CONTROLLED TRAINING EXPERIMENT",
    "=" * 65,
    "",
    "ESC-only and augmented models trained separately.",
    "ESC-50 fold 5 was not included in these fits.",
    "FSD50K validation was not included in training.",
    "",
    "Models:",
    "1. ESC-only Random Forest",
    "2. Augmented Random Forest",
    "3. ESC-only SVM",
    "4. Augmented SVM",
    "",
    "Evaluation:",
    "ESC-50 fold 5: 400 recordings, 50 classes.",
    "FSD50K validation: 393 recordings, 29 supported classes.",
    "",
    "Macro F1 is calculated over categories represented",
    "in the respective evaluation set.",
    "",
    metrics_df.to_string(index=False),
    "",
    "Scaler fitted only on training data inside the SVM pipeline.",
    "Test and validation sets were never used for fitting.",
    "",
    "Training experiment completed successfully.",
]

report_path.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)

print("\n========== TRAINING EXPERIMENT COMPLETED ==========")

print("Models saved:", MODEL_DIR)
print("Metrics saved:", metrics_path)
print("Report saved:", report_path)

print("\nSUCCESS: All four controlled experiments completed!")
