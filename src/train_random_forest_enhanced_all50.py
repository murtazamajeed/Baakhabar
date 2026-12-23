
from pathlib import Path
import csv
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# Project paths
ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = ROOT / "data/processed/splits_enhanced_all50/train_enhanced_features_all50.csv"
TEST_FILE = ROOT / "data/processed/splits_enhanced_all50/test_enhanced_features_all50.csv"

MODEL_FILE = ROOT / "models/random_forest_enhanced_all50_baseline.joblib"
REPORT_FILE = ROOT / "outputs/random_forest_enhanced_all50_baseline_report.txt"
CONFUSION_FILE = ROOT / "outputs/random_forest_enhanced_all50_confusion_matrix.csv"
PREDICTIONS_FILE = ROOT / "outputs/random_forest_enhanced_all50_predictions.csv"

METADATA_COLUMNS = ["filename", "fold", "target", "category"]


def load_dataset(file_path):
    with open(file_path, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        feature_columns = [
            column for column in reader.fieldnames
            if column not in METADATA_COLUMNS
        ]

    X = [
        [float(row[column]) for column in feature_columns]
        for row in rows
    ]

    y = [row["category"] for row in rows]

    return rows, X, y, feature_columns


def main():
    print("========== ENHANCED RANDOM FOREST TRAINING ==========")

    train_rows, X_train, y_train, feature_columns = load_dataset(TRAIN_FILE)
    test_rows, X_test, y_test, test_feature_columns = load_dataset(TEST_FILE)

    if feature_columns != test_feature_columns:
        raise ValueError("Training and testing feature columns do not match.")

    if len(feature_columns) != 93:
        raise ValueError(
            f"Expected 93 features, found {len(feature_columns)}."
        )

    print(f"Training recordings: {len(X_train)}")
    print(f"Testing recordings: {len(X_test)}")
    print(f"Sound categories: {len(set(y_train))}")
    print(f"Features per recording: {len(feature_columns)}")
    print("Temporal segments: 3")
    print("Additional features per recording: 15")

    # Create Random Forest model
    model = RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        random_state=42,
        n_jobs=1
    )

    print("\nTraining enhanced Random Forest model...")
    model.fit(X_train, y_train)
    print("Model training completed!")

    # Predict test recordings
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test, predictions, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(
        y_test, predictions, average="weighted", zero_division=0
    )

    correct = sum(
        actual == predicted
        for actual, predicted in zip(y_test, predictions)
    )

    report = classification_report(
        y_test,
        predictions,
        zero_division=0
    )

    labels = sorted(set(y_train) | set(y_test))
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    print("\n========== ENHANCED RANDOM FOREST RESULTS ==========")
    print(f"Accuracy: {accuracy * 100:.2f} %")
    print(f"Correct predictions: {correct} / {len(y_test)}")
    print(f"Incorrect predictions: {len(y_test) - correct} / {len(y_test)}")
    print(f"Macro F1-score: {macro_f1:.4f}")
    print(f"Weighted F1-score: {weighted_f1:.4f}")

    print("\nClassification Report:")
    print(report)

    # Save trained model
    joblib.dump(model, MODEL_FILE)

    # Save report
    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        file.write("ENHANCED RANDOM FOREST RESULTS\n\n")
        file.write(f"Training recordings: {len(X_train)}\n")
        file.write(f"Testing recordings: {len(X_test)}\n")
        file.write(f"Features per recording: {len(feature_columns)}\n")
        file.write(f"Accuracy: {accuracy * 100:.2f}%\n")
        file.write(f"Macro F1-score: {macro_f1:.4f}\n")
        file.write(f"Weighted F1-score: {weighted_f1:.4f}\n\n")
        file.write(report)

    # Save confusion matrix
    with open(CONFUSION_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Actual / Predicted"] + labels)

        for label, row in zip(labels, matrix):
            writer.writerow([label] + row.tolist())

    # Save individual predictions
    with open(PREDICTIONS_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "filename",
            "actual_category",
            "predicted_category",
            "correct"
        ])

        for row, actual, predicted in zip(
            test_rows, y_test, predictions
        ):
            writer.writerow([
                row["filename"],
                actual,
                predicted,
                actual == predicted
            ])

    print(f"\nSaved model: {MODEL_FILE}")
    print(f"Saved report: {REPORT_FILE}")
    print(f"Saved confusion matrix: {CONFUSION_FILE}")
    print(f"Saved predictions: {PREDICTIONS_FILE}")

    print("\nENHANCED RANDOM FOREST TRAINING COMPLETED!")


if __name__ == "__main__":
    main()
