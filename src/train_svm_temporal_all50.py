
import csv
from pathlib import Path

import numpy as np
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = (
    ROOT / "data" / "processed" /
    "splits_temporal_all50" /
    "train_temporal_features_all50.csv"
)

TEST_PATH = (
    ROOT / "data" / "processed" /
    "splits_temporal_all50" /
    "test_temporal_features_all50.csv"
)

MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_dataset(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    with open(
        file_path,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        columns = reader.fieldnames

        metadata_columns = {
            "filename",
            "fold",
            "target",
            "category"
        }

        feature_columns = [
            column for column in columns
            if column not in metadata_columns
        ]

        records = list(reader)

    X = np.array(
        [
            [float(row[column]) for column in feature_columns]
            for row in records
        ],
        dtype=np.float64
    )

    y = np.array(
        [row["category"] for row in records]
    )

    return X, y, records, feature_columns


X_train, y_train, train_records, train_columns = (
    load_dataset(TRAIN_PATH)
)

X_test, y_test, test_records, test_columns = (
    load_dataset(TEST_PATH)
)


# ==========================================
# 3. VALIDATE DATA
# ==========================================

if X_train.shape != (1600, 78):
    raise ValueError(
        f"Incorrect training shape: {X_train.shape}"
    )

if X_test.shape != (400, 78):
    raise ValueError(
        f"Incorrect testing shape: {X_test.shape}"
    )

if train_columns != test_columns:
    raise ValueError("Training and testing columns differ.")

if len(set(y_train)) != 50:
    raise ValueError("Expected 50 training categories.")

if set(y_train) != set(y_test):
    raise ValueError("Training and testing categories differ.")

if not np.isfinite(X_train).all():
    raise ValueError("Invalid training features.")

if not np.isfinite(X_test).all():
    raise ValueError("Invalid testing features.")

train_files = {
    row["filename"] for row in train_records
}

test_files = {
    row["filename"] for row in test_records
}

if train_files.intersection(test_files):
    raise ValueError("Training/testing overlap detected.")

if any(int(row["fold"]) not in (1, 2, 3, 4)
       for row in train_records):
    raise ValueError("Unexpected training fold.")

if any(int(row["fold"]) != 5
       for row in test_records):
    raise ValueError("Testing data must contain fold 5.")

classes = sorted(set(y_train))


# ==========================================
# 4. CREATE SVM PIPELINE
# ==========================================

model = Pipeline([
    ("scaler", StandardScaler()),

    ("classifier", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale"
    ))
])


# ==========================================
# 5. TRAIN MODEL
# ==========================================

print("========== TEMPORAL SVM TRAINING ==========")

print("Training recordings:", len(X_train))
print("Testing recordings:", len(X_test))
print("Sound categories:", len(classes))
print("Features per recording:", X_train.shape[1])
print("Temporal segments: 3")

print("\nTraining temporal SVM model...")

model.fit(X_train, y_train)

print("Model training completed!")


# ==========================================
# 6. PREDICT TESTING DATA
# ==========================================

predictions = model.predict(X_test)


# ==========================================
# 7. EVALUATE MODEL
# ==========================================

accuracy = accuracy_score(y_test, predictions)

macro_f1 = f1_score(
    y_test,
    predictions,
    labels=classes,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    predictions,
    labels=classes,
    average="weighted",
    zero_division=0
)

report = classification_report(
    y_test,
    predictions,
    labels=classes,
    target_names=classes,
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=classes
)


# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

correct = int(np.sum(y_test == predictions))
incorrect = len(y_test) - correct

print("\n========== TEMPORAL SVM RESULTS ==========")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("Correct predictions:", correct, "/", len(y_test))

print("Incorrect predictions:", incorrect, "/", len(y_test))

print("Macro F1-score:", round(macro_f1, 4))

print("Weighted F1-score:", round(weighted_f1, 4))

print("\nClassification Report:")
print(report)


# ==========================================
# 9. SAVE TRAINED MODEL
# ==========================================

model_path = (
    MODEL_DIR / "svm_temporal_all50_baseline.joblib"
)

joblib.dump(model, model_path)


# ==========================================
# 10. SAVE EVALUATION REPORT
# ==========================================

report_path = (
    OUTPUT_DIR / "svm_temporal_all50_baseline_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("TEMPORAL SVM BASELINE RESULTS\n")
    file.write("=============================\n\n")

    file.write("Algorithm: Support Vector Machine\n")
    file.write("Kernel: RBF\n")
    file.write("Sampling rate: 22050 Hz\n")
    file.write("Temporal segments: 3\n")
    file.write("Features per recording: 78\n")

    file.write(f"Training recordings: {len(X_train)}\n")
    file.write(f"Testing recordings: {len(X_test)}\n")
    file.write(f"Categories: {len(classes)}\n")

    file.write(f"\nAccuracy: {accuracy * 100:.2f}%\n")
    file.write(f"Macro F1-score: {macro_f1:.4f}\n")
    file.write(f"Weighted F1-score: {weighted_f1:.4f}\n\n")

    file.write("Classification Report:\n")
    file.write(report)

    file.write("\nConfusion Matrix:\n")
    file.write(str(matrix))


# ==========================================
# 11. SAVE CONFUSION MATRIX
# ==========================================

matrix_path = (
    OUTPUT_DIR / "svm_temporal_all50_confusion_matrix.csv"
)

with open(
    matrix_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow(["Actual / Predicted"] + classes)

    for category, values in zip(classes, matrix):
        writer.writerow([category] + values.tolist())


# ==========================================
# 12. COMPLETION
# ==========================================

print("\nSaved model:", model_path)
print("Saved report:", report_path)
print("Saved confusion matrix:", matrix_path)

print("\nTEMPORAL SVM TRAINING COMPLETED!")
