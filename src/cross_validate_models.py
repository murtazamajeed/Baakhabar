
import csv
from pathlib import Path

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


# ==========================================
# 1. LOAD THE COMPLETE FEATURE DATASET
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "mfcc_features.csv"
OUTPUT_DIR = ROOT / "outputs"
REPORT_FILE = OUTPUT_DIR / "cross_validation_report.txt"

features = []
categories = []
fold_numbers = []

with open(DATA_FILE, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    metadata_columns = {"filename", "category", "fold"}
    feature_columns = [
        column for column in reader.fieldnames
        if column not in metadata_columns
    ]

    for row in reader:
        features.append([
            float(row[column]) for column in feature_columns
        ])
        categories.append(row["category"])
        fold_numbers.append(int(row["fold"]))


X = np.array(features, dtype=np.float64)
y = np.array(categories)
folds = np.array(fold_numbers)

classes = sorted(set(y))

print("========== CROSS-VALIDATION DATA ==========")
print("Total recordings:", len(X))
print("Features per recording:", X.shape[1])
print("Sound categories:", len(classes))
print("Available folds:", sorted(set(folds)))


# ==========================================
# 2. VALIDATE THE DATASET
# ==========================================

if len(X) != 320:
    raise ValueError("Expected 320 recordings.")

if X.shape[1] != 26:
    raise ValueError("Expected 26 features per recording.")

if sorted(set(folds)) != [1, 2, 3, 4, 5]:
    raise ValueError("Expected five original folds.")

for fold in range(1, 6):
    count = np.sum(folds == fold)

    if count != 64:
        raise ValueError(f"Fold {fold} does not contain 64 recordings.")


# ==========================================
# 3. PREPARE PREDICTION STORAGE
# ==========================================

svm_predictions = np.full(len(y), "", dtype=object)
rf_predictions = np.full(len(y), "", dtype=object)

svm_accuracies = []
rf_accuracies = []

svm_f1_scores = []
rf_f1_scores = []


# ==========================================
# 4. RUN FIVE-FOLD VALIDATION
# ==========================================

print("\n========== FIVE-FOLD VALIDATION ==========")

for current_fold in range(1, 6):

    train_mask = folds != current_fold
    test_mask = folds == current_fold

    X_train = X[train_mask]
    X_test = X[test_mask]

    y_train = y[train_mask]
    y_test = y[test_mask]

    print(f"\n---------- FOLD {current_fold} ----------")
    print("Training recordings:", len(X_train))
    print("Testing recordings:", len(X_test))

    # Support Vector Machine
    svm_model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale"
        ))
    ])

    svm_model.fit(X_train, y_train)
    svm_pred = svm_model.predict(X_test)

    svm_predictions[test_mask] = svm_pred

    svm_accuracy = accuracy_score(y_test, svm_pred)
    svm_f1 = f1_score(
        y_test,
        svm_pred,
        labels=classes,
        average="macro",
        zero_division=0
    )

    svm_accuracies.append(svm_accuracy)
    svm_f1_scores.append(svm_f1)

    # Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        random_state=42,
        n_jobs=1
    )

    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)

    rf_predictions[test_mask] = rf_pred

    rf_accuracy = accuracy_score(y_test, rf_pred)
    rf_f1 = f1_score(
        y_test,
        rf_pred,
        labels=classes,
        average="macro",
        zero_division=0
    )

    rf_accuracies.append(rf_accuracy)
    rf_f1_scores.append(rf_f1)

    print(f"SVM Accuracy: {svm_accuracy * 100:.2f}%")
    print(f"SVM Macro F1: {svm_f1:.3f}")

    print(f"Random Forest Accuracy: {rf_accuracy * 100:.2f}%")
    print(f"Random Forest Macro F1: {rf_f1:.3f}")


# ==========================================
# 5. CALCULATE FINAL RESULTS
# ==========================================

svm_mean_accuracy = np.mean(svm_accuracies)
rf_mean_accuracy = np.mean(rf_accuracies)

svm_mean_f1 = np.mean(svm_f1_scores)
rf_mean_f1 = np.mean(rf_f1_scores)

svm_overall_accuracy = accuracy_score(y, svm_predictions)
rf_overall_accuracy = accuracy_score(y, rf_predictions)

svm_overall_f1 = f1_score(
    y, svm_predictions,
    labels=classes,
    average="macro",
    zero_division=0
)

rf_overall_f1 = f1_score(
    y, rf_predictions,
    labels=classes,
    average="macro",
    zero_division=0
)


# ==========================================
# 6. DISPLAY FINAL COMPARISON
# ==========================================

report = []

report.append("========== FINAL MODEL COMPARISON ==========")

report.append(
    f"\nSVM Mean Accuracy: {svm_mean_accuracy * 100:.2f}%"
)
report.append(
    f"Random Forest Mean Accuracy: {rf_mean_accuracy * 100:.2f}%"
)

report.append(
    f"\nSVM Mean Macro F1: {svm_mean_f1:.3f}"
)
report.append(
    f"Random Forest Mean Macro F1: {rf_mean_f1:.3f}"
)

report.append(
    f"\nSVM Overall Accuracy: {svm_overall_accuracy * 100:.2f}%"
)
report.append(
    f"Random Forest Overall Accuracy: {rf_overall_accuracy * 100:.2f}%"
)

report.append(
    f"\nSVM Overall Macro F1: {svm_overall_f1:.3f}"
)
report.append(
    f"Random Forest Overall Macro F1: {rf_overall_f1:.3f}"
)

report.append("\n========== SVM CLASSIFICATION REPORT ==========")
report.append(
    classification_report(
        y, svm_predictions,
        labels=classes,
        zero_division=0
    )
)

report.append("\n========== RANDOM FOREST CLASSIFICATION REPORT ==========")
report.append(
    classification_report(
        y, rf_predictions,
        labels=classes,
        zero_division=0
    )
)

report.append("\nSVM CONFUSION MATRIX:")
report.append(str(confusion_matrix(y, svm_predictions, labels=classes)))

report.append("\nRANDOM FOREST CONFUSION MATRIX:")
report.append(str(confusion_matrix(y, rf_predictions, labels=classes)))

final_report = "\n".join(report)

print("\n" + final_report)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(REPORT_FILE, "w", encoding="utf-8") as file:
    file.write(final_report)

print("\nReport saved:", REPORT_FILE)
print("\nFIVE-FOLD VALIDATION COMPLETED!")
