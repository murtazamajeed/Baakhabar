
import csv
from pathlib import Path

import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "splits_temporal_all50"
    / "train_temporal_features_all50.csv"
)

TEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "splits_temporal_all50"
    / "test_temporal_features_all50.csv"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "random_forest_temporal_all50_baseline.joblib"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "random_forest_temporal_all50_baseline_report.txt"
)

CONFUSION_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "random_forest_temporal_all50_confusion_matrix.csv"
)

METADATA_COLUMNS = {"filename", "fold", "target", "category"}
EXPECTED_FEATURES = 78


# --------------------------------------------------
# 2. LOAD CSV DATA
# --------------------------------------------------

def load_dataset(file_path):

    with open(file_path, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        feature_columns = [
            column
            for column in reader.fieldnames
            if column not in METADATA_COLUMNS
        ]

        rows = list(reader)

    filenames = [row["filename"] for row in rows]
    folds = np.array([int(row["fold"]) for row in rows])
    targets = np.array([int(row["target"]) for row in rows])
    categories = [row["category"] for row in rows]

    features = np.array(
        [
            [float(row[column]) for column in feature_columns]
            for row in rows
        ],
        dtype=float,
    )

    return (
        filenames,
        folds,
        targets,
        categories,
        features,
        feature_columns,
    )


# --------------------------------------------------
# 3. LOAD TRAINING AND TESTING DATA
# --------------------------------------------------

(
    train_files,
    train_folds,
    y_train,
    train_categories,
    X_train,
    train_feature_columns,
) = load_dataset(TRAIN_PATH)

(
    test_files,
    test_folds,
    y_test,
    test_categories,
    X_test,
    test_feature_columns,
) = load_dataset(TEST_PATH)


# --------------------------------------------------
# 4. DATA VALIDATION
# --------------------------------------------------

if len(train_feature_columns) != EXPECTED_FEATURES:
    raise ValueError("Training dataset must contain 78 features.")

if train_feature_columns != test_feature_columns:
    raise ValueError("Training and testing feature columns do not match.")

if X_train.shape != (1600, EXPECTED_FEATURES):
    raise ValueError(f"Unexpected training shape: {X_train.shape}")

if X_test.shape != (400, EXPECTED_FEATURES):
    raise ValueError(f"Unexpected testing shape: {X_test.shape}")

if set(train_folds) != {1, 2, 3, 4}:
    raise ValueError("Training data must contain folds 1-4.")

if set(test_folds) != {5}:
    raise ValueError("Testing data must contain fold 5.")

if set(train_files).intersection(test_files):
    raise ValueError("Data leakage: overlapping recordings found.")

if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
    raise ValueError("Invalid numerical feature values found.")

category_mapping = {}

for target, category in zip(
    list(y_train) + list(y_test),
    train_categories + test_categories,
):
    if target in category_mapping and category_mapping[target] != category:
        raise ValueError("Inconsistent target/category mapping.")

    category_mapping[target] = category

labels = sorted(category_mapping.keys())
class_names = [category_mapping[label] for label in labels]

if len(labels) != 50:
    raise ValueError("Expected exactly 50 sound categories.")

if set(y_train) != set(y_test):
    raise ValueError("Training and testing categories do not match.")


# --------------------------------------------------
# 5. DATASET INFORMATION
# --------------------------------------------------

print("========== TEMPORAL RANDOM FOREST TRAINING ==========")

print(f"Training recordings: {len(X_train)}")
print(f"Testing recordings: {len(X_test)}")
print(f"Sound categories: {len(labels)}")
print(f"Features per recording: {X_train.shape[1]}")
print("Temporal segments: 3")

print("\nTraining temporal Random Forest model...")


# --------------------------------------------------
# 6. TRAIN RANDOM FOREST
# --------------------------------------------------

model = RandomForestClassifier(
    n_estimators=300,
    max_features="sqrt",
    random_state=42,
    n_jobs=1,
)

model.fit(X_train, y_train)

print("Model training completed!")


# --------------------------------------------------
# 7. MAKE PREDICTIONS
# --------------------------------------------------

y_pred = model.predict(X_test)


# --------------------------------------------------
# 8. EVALUATE MODEL
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0,
)

weighted_f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0,
)

correct = int(np.sum(y_test == y_pred))
incorrect = int(np.sum(y_test != y_pred))

report = classification_report(
    y_test,
    y_pred,
    labels=labels,
    target_names=class_names,
    zero_division=0,
)

print("\n========== TEMPORAL RANDOM FOREST RESULTS ==========")

print(f"Accuracy: {accuracy * 100:.2f} %")
print(f"Correct predictions: {correct} / {len(y_test)}")
print(f"Incorrect predictions: {incorrect} / {len(y_test)}")
print(f"Macro F1-score: {macro_f1:.4f}")
print(f"Weighted F1-score: {weighted_f1:.4f}")

print("\nClassification Report:")
print(report)


# --------------------------------------------------
# 9. SAVE MODEL
# --------------------------------------------------

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)

print(f"\nSaved model: {MODEL_PATH}")


# --------------------------------------------------
# 10. SAVE REPORT
# --------------------------------------------------

report_text = f"""
TEMPORAL RANDOM FOREST MODEL RESULTS

Training recordings: {len(X_train)}
Testing recordings: {len(X_test)}
Sound categories: {len(labels)}
Features per recording: {X_train.shape[1]}

Accuracy: {accuracy * 100:.2f} %
Correct predictions: {correct}
Incorrect predictions: {incorrect}

Macro F1-score: {macro_f1:.4f}
Weighted F1-score: {weighted_f1:.4f}

Classification Report:

{report}
"""

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.write_text(report_text, encoding="utf-8")

print(f"Saved report: {REPORT_PATH}")


# --------------------------------------------------
# 11. SAVE CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels,
)

with open(CONFUSION_PATH, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow(["true_category"] + class_names)

    for index, category in enumerate(class_names):
        writer.writerow([category] + cm[index].tolist())

print(f"Saved confusion matrix: {CONFUSION_PATH}")

print("\nTEMPORAL RANDOM FOREST TRAINING COMPLETED!")
