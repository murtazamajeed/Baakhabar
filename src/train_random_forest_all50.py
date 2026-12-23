
from pathlib import Path
import csv

import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

TRAIN_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "splits_all50"
    / "train_features_all50.csv"
)

TEST_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "splits_all50"
    / "test_features_all50.csv"
)

MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


# ==========================================
# LOAD FEATURE DATA
# ==========================================

def load_dataset(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )

    metadata_columns = {
        "filename",
        "fold",
        "target",
        "category"
    }

    features = []
    labels = []
    filenames = []

    with file_path.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError(
                f"CSV file has no column headers: {file_path}"
            )

        feature_columns = [
            column
            for column in reader.fieldnames
            if column not in metadata_columns
        ]

        if len(feature_columns) != 26:
            raise ValueError(
                f"Expected 26 features, found {len(feature_columns)}"
            )

        for row in reader:

            feature_values = [
                float(row[column])
                for column in feature_columns
            ]

            features.append(feature_values)
            labels.append(row["category"])
            filenames.append(row["filename"])

    X = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels)

    if not np.isfinite(X).all():
        raise ValueError(
            f"Invalid numerical values found in {file_path}"
        )

    return X, y, filenames, feature_columns


# ==========================================
# MAIN TRAINING PROCESS
# ==========================================

def main():

    print("========== ALL 50 RANDOM FOREST TRAINING ==========")

    X_train, y_train, train_files, feature_columns = (
        load_dataset(TRAIN_FILE)
    )

    X_test, y_test, test_files, _ = (
        load_dataset(TEST_FILE)
    )

    categories = sorted(set(y_train))

    print(f"Training recordings: {len(X_train)}")
    print(f"Testing recordings: {len(X_test)}")
    print(f"Features per recording: {X_train.shape[1]}")
    print(f"Sound categories: {len(categories)}")

    # Dataset validation
    if len(X_train) != 1600 or len(X_test) != 400:
        raise ValueError("Unexpected training or testing size.")

    if X_train.shape[1] != 26 or X_test.shape[1] != 26:
        raise ValueError("Unexpected number of features.")

    if len(categories) != 50:
        raise ValueError("Expected exactly 50 categories.")

    if set(y_train) != set(y_test):
        raise ValueError(
            "Training and testing categories do not match."
        )

    if set(train_files).intersection(set(test_files)):
        raise ValueError(
            "Data leakage detected: files appear in both splits."
        )

    print("\nDataset validation completed!")

    # ======================================
    # RANDOM FOREST MODEL
    # ======================================

    model = RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        random_state=42,
        n_jobs=1
    )

    print("\nTraining Random Forest model...")

    model.fit(X_train, y_train)

    print("Model training completed!")

    # ======================================
    # PREDICTIONS
    # ======================================

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    correct = int(np.sum(y_test == y_pred))
    incorrect = len(y_test) - correct

    # ======================================
    # RESULTS
    # ======================================

    print("\n========== ALL 50 RANDOM FOREST RESULTS ==========")

    print(f"Accuracy: {accuracy * 100:.2f} %")
    print(f"Correct predictions: {correct} / {len(y_test)}")
    print(f"Incorrect predictions: {incorrect} / {len(y_test)}")
    print(f"Macro F1-score: {macro_f1:.4f}")
    print(f"Weighted F1-score: {weighted_f1:.4f}")

    report = classification_report(
        y_test,
        y_pred,
        labels=categories,
        target_names=categories,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    # ======================================
    # SAVE MODEL
    # ======================================

    model_path = MODEL_DIR / "random_forest_all50_baseline.joblib"

    joblib.dump(model, model_path)

    # ======================================
    # SAVE REPORT
    # ======================================

    report_path = OUTPUT_DIR / "random_forest_all50_baseline_report.txt"

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        file.write("ALL 50 RANDOM FOREST BASELINE RESULTS\n")
        file.write("=====================================\n\n")

        file.write(f"Training recordings: {len(X_train)}\n")
        file.write(f"Testing recordings: {len(X_test)}\n")
        file.write(f"Features: {X_train.shape[1]}\n")
        file.write(f"Categories: {len(categories)}\n")
        file.write("Model: Random Forest\n")
        file.write("Trees: 300\n")
        file.write("Max features: sqrt\n\n")

        file.write(f"Accuracy: {accuracy * 100:.2f}%\n")
        file.write(f"Macro F1-score: {macro_f1:.4f}\n")
        file.write(f"Weighted F1-score: {weighted_f1:.4f}\n\n")

        file.write(report)

    # ======================================
    # SAVE CONFUSION MATRIX
    # ======================================

    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=categories
    )

    matrix_path = OUTPUT_DIR / "random_forest_all50_confusion_matrix.csv"

    with matrix_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)
        writer.writerow(["Actual / Predicted"] + categories)

        for category, row in zip(categories, matrix):
            writer.writerow([category] + row.tolist())

    print(f"\nSaved model: {model_path}")
    print(f"Saved report: {report_path}")
    print(f"Saved confusion matrix: {matrix_path}")

    print("\nALL 50 RANDOM FOREST TRAINING COMPLETED!")


if __name__ == "__main__":
    main()
