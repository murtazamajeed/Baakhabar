
from pathlib import Path
import csv
import joblib
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# Project paths
ROOT = Path(__file__).resolve().parents[1]

FEATURES_PATH = ROOT / "data" / "processed" / "mfcc_features.csv"
MODEL_PATH = ROOT / "models" / "soundsense_svm_final.joblib"
REPORT_PATH = ROOT / "outputs" / "final_model_training_report.txt"


print("========== FINAL SVM MODEL TRAINING ==========")

# Load the complete feature dataset
with open(FEATURES_PATH, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    rows = list(reader)
    columns = reader.fieldnames

if not rows or not columns:
    raise ValueError("Feature dataset is empty or invalid.")

# Identify the 26 audio feature columns
metadata_columns = {"filename", "category", "fold"}
feature_columns = [
    column for column in columns
    if column not in metadata_columns
]

if len(feature_columns) != 26:
    raise ValueError(
        f"Expected 26 feature columns, found {len(feature_columns)}."
    )

# Prepare features and labels
X = np.array(
    [
        [float(row[column]) for column in feature_columns]
        for row in rows
    ],
    dtype=np.float64
)

y = np.array([row["category"] for row in rows])

if not np.isfinite(X).all():
    raise ValueError("Dataset contains invalid numerical values.")

categories = sorted(set(y))

print(f"Total recordings: {len(rows)}")
print(f"Features per recording: {X.shape[1]}")
print(f"Sound categories: {len(categories)}")

# Create the final SVM pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale"
    ))
])

# Train using all available recordings
print("\nTraining final SVM model...")
model.fit(X, y)

# Save the trained model
joblib.dump(model, MODEL_PATH)

# Create a training report
report = [
    "SOUNDSENSE AI - FINAL SVM MODEL",
    "================================",
    f"Training recordings: {len(rows)}",
    f"Features per recording: {X.shape[1]}",
    f"Sound categories: {len(categories)}",
    "",
    "Categories:"
]

report.extend(f"- {category}" for category in categories)

report.extend([
    "",
    "Algorithm: Support Vector Machine (SVM)",
    "Kernel: RBF",
    "Feature scaling: StandardScaler",
    "Training data: Complete feature dataset",
    "",
    f"Saved model: {MODEL_PATH.name}",
    "",
    "Performance reference:",
    "Five-fold cross-validation mean accuracy: 71.56%",
    "",
    "Note: Training accuracy is not reported as a measure",
    "of generalization performance."
])

REPORT_PATH.write_text("\n".join(report), encoding="utf-8")

print("\nFinal model training completed!")
print(f"Model saved: {MODEL_PATH}")
print(f"Report saved: {REPORT_PATH}")
print("\n========== SUCCESS ==========")
