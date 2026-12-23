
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


# 2. Load dataset from CSV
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


# 3. Validate input data
if train_columns != test_columns:
    raise ValueError("Training and testing features do not match.")

if X_train.shape != (256, 26):
    raise ValueError(f"Unexpected training shape: {X_train.shape}")

if X_test.shape != (64, 26):
    raise ValueError(f"Unexpected testing shape: {X_test.shape}")

if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
    raise ValueError("Invalid numerical features detected.")

classes = sorted(set(y_train))

if set(y_test) != set(classes):
    raise ValueError("Training and testing categories do not match.")


print("========== SVM TRAINING ==========")
print("Training recordings:", len(X_train))
print("Testing recordings:", len(X_test))
print("Features per recording:", X_train.shape[1])
print("Sound categories:", len(classes))


# 4. Create Machine Learning pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale"
    ))
])


# 5. Train the model
print("\nTraining SVM model...")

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
model_path = model_folder / "svm_baseline.joblib"

joblib.dump(model, model_path)


# 10. Save evaluation report
report_path = output_folder / "svm_baseline_report.txt"

with open(report_path, "w", encoding="utf-8") as file:

    file.write("SVM BASELINE MODEL RESULTS\n\n")
    file.write(f"Training recordings: {len(X_train)}\n")
    file.write(f"Testing recordings: {len(X_test)}\n")
    file.write(f"Features: {X_train.shape[1]}\n")
    file.write(f"Accuracy: {accuracy * 100:.2f}%\n\n")

    file.write("Classification Report:\n")
    file.write(report)

    file.write("\nConfusion Matrix:\n")
    file.write(str(matrix))

print("\nSaved model:", model_path)
print("Saved report:", report_path)

print("\nSVM BASELINE COMPLETED!")
