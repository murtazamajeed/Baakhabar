
import csv
from pathlib import Path

import joblib
import numpy as np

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
    "splits_enhanced_all50" /
    "train_enhanced_features_all50.csv"
)

TEST_PATH = (
    ROOT / "data" / "processed" /
    "splits_enhanced_all50" /
    "test_enhanced_features_all50.csv"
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
        raise FileNotFoundError(file_path)

    with open(
        file_path,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("CSV has no column headers.")

        metadata_columns = {
            "filename",
            "fold",
            "target",
            "category"
        }

        feature_columns = [
            column for column in reader.fieldnames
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

    filenames = [
        row["filename"] for row in records
    ]

    folds = [
        int(row["fold"]) for row in records
    ]

    return X, y, filenames, folds, feature_columns


X_train, y_train, train_files, train_folds, train_columns = (
    load_dataset(TRAIN_PATH)
)

X_test, y_test, test_files, test_folds, test_columns = (
    load_dataset(TEST_PATH)
)


# ==========================================
# 3. VALIDATE DATA
# ==========================================

if X_train.shape != (1600, 93):
    raise ValueError(
        f"Incorrect training shape: {X_train.shape}"
    )

if X_test.shape != (400, 93):
    raise ValueError(
        f"Incorrect testing shape: {X_test.shape}"
    )

if train_columns != test_columns:
    raise ValueError("Training and testing features differ.")

if len(set(y_train)) != 50:
    raise ValueError("Expected 50 training categories.")

if set(y_train) != set(y_test):
    raise ValueError("Training and testing categories differ.")

if not np.isfinite(X_train).all():
    raise ValueError("Invalid training feature values.")

if not np.isfinite(X_test).all():
    raise ValueError("Invalid testing feature values.")

if set(train_folds) != {1, 2, 3, 4}:
    raise ValueError("Unexpected training folds.")

if set(test_folds) != {5}:
    raise ValueError("Testing must contain fold 5.")

if set(train_files).intersection(test_files):
    raise ValueError("Training and testing overlap detected.")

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

print("========== ENHANCED SVM TRAINING ==========")

print("Training recordings:", len(X_train))
print("Testing recordings:", len(X_test))
print("Sound categories:", len(classes))
print("Features per recording:", X_train.shape[1])
print("Temporal segments:", 3)
print("Additional features per recording:", 15)

print("\nTraining enhanced SVM model...")

model.fit(X_train, y_train)

print("Model training completed!")


# ==========================================
# 6. MAKE PREDICTIONS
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

correct = int(np.sum(y_test == predictions))
incorrect = len(y_test) - correct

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

print("\n========== ENHANCED SVM RESULTS ==========")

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
    MODEL_DIR / "svm_enhanced_all50_baseline.joblib"
)

joblib.dump(model, model_path)


# ==========================================
# 10. SAVE EVALUATION REPORT
# ==========================================

report_path = (
    OUTPUT_DIR / "svm_enhanced_all50_baseline_report.txt"
)

with open(report_path, "w", encoding="utf-8") as file:

    file.write("ENHANCED TEMPORAL SVM RESULTS\n")
    file.write("=============================\n\n")

    file.write("Algorithm: Support Vector Machine\n")
    file.write("Kernel: RBF\n")
    file.write("Temporal segments: 3\n")
    file.write("Features per recording: 93\n")
    file.write("Additional features: 15\n\n")

    file.write(f"Training recordings: {len(X_train)}\n")
    file.write(f"Testing recordings: {len(X_test)}\n")
    file.write(f"Categories: {len(classes)}\n")

    file.write(f"Accuracy: {accuracy * 100:.2f}%\n")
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
    OUTPUT_DIR / "svm_enhanced_all50_confusion_matrix.csv"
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
# 12. SAVE INDIVIDUAL PREDICTIONS
# ==========================================

prediction_path = (
    OUTPUT_DIR / "svm_enhanced_all50_predictions.csv"
)

with open(
    prediction_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "filename",
        "actual_category",
        "predicted_category",
        "correct"
    ])

    for filename, actual, predicted in zip(
        test_files, y_test, predictions
    ):

        writer.writerow([
            filename,
            actual,
            predicted,
            actual == predicted
        ])


# ==========================================
# 13. COMPLETION
# ==========================================

print("\nSaved model:", model_path)
print("Saved report:", report_path)
print("Saved confusion matrix:", matrix_path)
print("Saved predictions:", prediction_path)

print("\nENHANCED SVM TRAINING COMPLETED!")
