
import csv
from pathlib import Path

import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# 1. Project paths
project_root = Path(__file__).resolve().parents[1]

train_path = (
    project_root / "data" / "processed" /
    "splits" / "train_features.csv"
)

test_path = (
    project_root / "data" / "processed" /
    "splits" / "test_features.csv"
)

model_folder = project_root / "models"
output_folder = project_root / "outputs"

model_folder.mkdir(exist_ok=True)
output_folder.mkdir(exist_ok=True)


# 2. Load dataset
def load_dataset(file_path):

    with open(file_path, newline="", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        feature_columns = [
            column for column in reader.fieldnames
            if column not in ("filename", "category", "fold")
        ]

        records = list(reader)

    features = np.array([
        [float(row[column]) for column in feature_columns]
        for row in records
    ], dtype=np.float64)

    labels = np.array([
        row["category"] for row in records
    ])

    return features, labels, feature_columns


X_train, y_train, train_columns = load_dataset(train_path)
X_test, y_test, test_columns = load_dataset(test_path)


# 3. Validate data
if X_train.shape != (256, 26):
    raise ValueError("Incorrect training dataset shape.")

if X_test.shape != (64, 26):
    raise ValueError("Incorrect testing dataset shape.")

if train_columns != test_columns:
    raise ValueError("Training and testing features differ.")

if not np.isfinite(X_train).all():
    raise ValueError("Invalid training values.")

if not np.isfinite(X_test).all():
    raise ValueError("Invalid testing values.")

classes = sorted(set(y_train))


# 4. Create Random Forest model
model = RandomForestClassifier(
    n_estimators=300,
    max_features="sqrt",
    random_state=42,
    n_jobs=1
)


# 5. Train model
print("========== RANDOM FOREST TRAINING ==========")

print("Training recordings:", len(X_train))
print("Testing recordings:", len(X_test))
print("Features per recording:", X_train.shape[1])
print("Sound categories:", len(classes))
print("Decision trees:", 300)

print("\nTraining Random Forest...")

model.fit(X_train, y_train)

print("Model training completed!")


# 6. Predict testing recordings
predictions = model.predict(X_test)


# 7. Evaluate model
accuracy = accuracy_score(y_test, predictions)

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


# 8. Display results
print("\n========== MODEL RESULTS ==========")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(report)

print("Confusion Matrix:")
print("Classes:", classes)
print(matrix)


# 9. Save trained model
model_path = model_folder / "random_forest_baseline.joblib"

joblib.dump(model, model_path)


# 10. Save evaluation report
report_path = (
    output_folder / "random_forest_baseline_report.txt"
)

with open(report_path, "w", encoding="utf-8") as file:

    file.write("RANDOM FOREST BASELINE RESULTS\n\n")

    file.write(f"Training recordings: {len(X_train)}\n")
    file.write(f"Testing recordings: {len(X_test)}\n")
    file.write(f"Features: {X_train.shape[1]}\n")
    file.write(f"Decision trees: 300\n")
    file.write(f"Accuracy: {accuracy * 100:.2f}%\n\n")

    file.write("Classification Report:\n")
    file.write(report)

    file.write("\nConfusion Matrix:\n")
    file.write(str(matrix))


print("\nSaved model:", model_path)
print("Saved report:", report_path)

print("\nRANDOM FOREST TRAINING COMPLETED!")
