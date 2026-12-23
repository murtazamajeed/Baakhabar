
import csv
from pathlib import Path

import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

FEATURE_FILE = (
    ROOT / "data" / "processed" /
    "temporal_features_all50.csv"
)

OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = (
    OUTPUT_DIR / "cross_validation_temporal_all50_report.txt"
)

PREDICTION_FILE = (
    OUTPUT_DIR / "cross_validation_temporal_all50_predictions.csv"
)

EXPECTED_FEATURES = 78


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

    folds = np.array(
        [int(row["fold"]) for row in records]
    )

    filenames = [
        row["filename"] for row in records
    ]

    return X, y, folds, filenames, feature_columns


X, y, folds, filenames, feature_columns = (
    load_dataset(FEATURE_FILE)
)

classes = sorted(set(y))


# ==========================================
# 3. VALIDATE DATASET
# ==========================================

print("========== TEMPORAL CROSS-VALIDATION ==========")

print("Total recordings:", len(X))
print("Temporal segments:", 3)
print("Features per recording:", X.shape[1])
print("Sound categories:", len(classes))
print("Available folds:", sorted(set(folds)))

if len(X) != 2000:
    raise ValueError("Expected 2000 recordings.")

if X.shape[1] != EXPECTED_FEATURES:
    raise ValueError("Expected 78 temporal features.")

if len(classes) != 50:
    raise ValueError("Expected 50 categories.")

if len(set(filenames)) != 2000:
    raise ValueError("Duplicate recordings detected.")

if not np.isfinite(X).all():
    raise ValueError("Invalid numerical values detected.")

if sorted(set(folds)) != [1, 2, 3, 4, 5]:
    raise ValueError("Expected five folds.")

# Verify class and fold distribution
for category in classes:

    if np.sum(y == category) != 40:
        raise ValueError(
            f"Incorrect total recordings for {category}"
        )

    for fold in range(1, 6):

        count = np.sum(
            (y == category) & (folds == fold)
        )

        if count != 8:
            raise ValueError(
                f"Incorrect fold distribution: {category}, fold {fold}"
            )

print("\nDataset validation completed!")


# ==========================================
# 4. PREPARE PREDICTION STORAGE
# ==========================================

svm_predictions = np.full(len(y), "", dtype=object)

rf_predictions = np.full(len(y), "", dtype=object)

svm_accuracies = []
rf_accuracies = []

svm_f1_scores = []
rf_f1_scores = []


# ==========================================
# 5. FIVE-FOLD CROSS-VALIDATION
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

    # --------------------------------------
    # SUPPORT VECTOR MACHINE
    # --------------------------------------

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

    svm_accuracy = accuracy_score(
        y_test,
        svm_pred
    )

    svm_f1 = f1_score(
        y_test,
        svm_pred,
        labels=classes,
        average="macro",
        zero_division=0
    )

    svm_accuracies.append(svm_accuracy)
    svm_f1_scores.append(svm_f1)

    # --------------------------------------
    # RANDOM FOREST
    # --------------------------------------

    rf_model = RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        random_state=42,
        n_jobs=1
    )

    rf_model.fit(X_train, y_train)

    rf_pred = rf_model.predict(X_test)

    rf_predictions[test_mask] = rf_pred

    rf_accuracy = accuracy_score(
        y_test,
        rf_pred
    )

    rf_f1 = f1_score(
        y_test,
        rf_pred,
        labels=classes,
        average="macro",
        zero_division=0
    )

    rf_accuracies.append(rf_accuracy)
    rf_f1_scores.append(rf_f1)

    # --------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------

    print(f"SVM Accuracy: {svm_accuracy * 100:.2f}%")
    print(f"SVM Macro F1: {svm_f1:.4f}")

    print(
        f"Random Forest Accuracy: {rf_accuracy * 100:.2f}%"
    )

    print(f"Random Forest Macro F1: {rf_f1:.4f}")


# ==========================================
# 6. CALCULATE MEAN AND VARIATION
# ==========================================

svm_mean_accuracy = np.mean(svm_accuracies)
rf_mean_accuracy = np.mean(rf_accuracies)

svm_std_accuracy = np.std(svm_accuracies)
rf_std_accuracy = np.std(rf_accuracies)

svm_mean_f1 = np.mean(svm_f1_scores)
rf_mean_f1 = np.mean(rf_f1_scores)

svm_std_f1 = np.std(svm_f1_scores)
rf_std_f1 = np.std(rf_f1_scores)


# ==========================================
# 7. OVERALL OUT-OF-FOLD RESULTS
# ==========================================

svm_overall_accuracy = accuracy_score(
    y,
    svm_predictions
)

rf_overall_accuracy = accuracy_score(
    y,
    rf_predictions
)

svm_overall_f1 = f1_score(
    y,
    svm_predictions,
    labels=classes,
    average="macro",
    zero_division=0
)

rf_overall_f1 = f1_score(
    y,
    rf_predictions,
    labels=classes,
    average="macro",
    zero_division=0
)


# ==========================================
# 8. CREATE FINAL REPORT
# ==========================================

report = []

report.append("========== TEMPORAL MODEL COMPARISON ==========")

report.append("\nFOLD RESULTS")

for index in range(5):

    report.append(f"\nFold {index + 1}")

    report.append(
        f"SVM Accuracy: {svm_accuracies[index] * 100:.2f}%"
    )

    report.append(
        f"Random Forest Accuracy: {rf_accuracies[index] * 100:.2f}%"
    )

    report.append(
        f"SVM Macro F1: {svm_f1_scores[index]:.4f}"
    )

    report.append(
        f"Random Forest Macro F1: {rf_f1_scores[index]:.4f}"
    )


report.append("\nAVERAGE CROSS-VALIDATION RESULTS")

report.append(
    f"SVM Mean Accuracy: {svm_mean_accuracy * 100:.2f}%"
)

report.append(
    f"Random Forest Mean Accuracy: {rf_mean_accuracy * 100:.2f}%"
)

report.append(
    f"SVM Accuracy Standard Deviation: {svm_std_accuracy * 100:.2f}%"
)

report.append(
    f"Random Forest Accuracy Standard Deviation: {rf_std_accuracy * 100:.2f}%"
)

report.append(
    f"SVM Mean Macro F1: {svm_mean_f1:.4f}"
)

report.append(
    f"Random Forest Mean Macro F1: {rf_mean_f1:.4f}"
)

report.append(
    f"SVM Macro F1 Standard Deviation: {svm_std_f1:.4f}"
)

report.append(
    f"Random Forest Macro F1 Standard Deviation: {rf_std_f1:.4f}"
)


report.append("\nOVERALL OUT-OF-FOLD RESULTS")

report.append(
    f"SVM Overall Accuracy: {svm_overall_accuracy * 100:.2f}%"
)

report.append(
    f"Random Forest Overall Accuracy: {rf_overall_accuracy * 100:.2f}%"
)

report.append(
    f"SVM Overall Macro F1: {svm_overall_f1:.4f}"
)

report.append(
    f"Random Forest Overall Macro F1: {rf_overall_f1:.4f}"
)


report.append("\nSVM CLASSIFICATION REPORT")

report.append(
    classification_report(
        y,
        svm_predictions,
        labels=classes,
        zero_division=0
    )
)


report.append("\nRANDOM FOREST CLASSIFICATION REPORT")

report.append(
    classification_report(
        y,
        rf_predictions,
        labels=classes,
        zero_division=0
    )
)

final_report = "\n".join(report)


# ==========================================
# 9. SAVE REPORT
# ==========================================

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as file:

    file.write(final_report)


# ==========================================
# 10. SAVE PREDICTIONS
# ==========================================

with open(
    PREDICTION_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "filename",
        "fold",
        "actual_category",
        "svm_prediction",
        "random_forest_prediction"
    ])

    for index in range(len(y)):

        writer.writerow([
            filenames[index],
            int(folds[index]),
            y[index],
            svm_predictions[index],
            rf_predictions[index]
        ])


# ==========================================
# 11. SAVE CONFUSION MATRICES
# ==========================================

for name, predictions in [
    ("svm", svm_predictions),
    ("random_forest", rf_predictions)
]:

    matrix = confusion_matrix(
        y,
        predictions,
        labels=classes
    )

    matrix_path = (
        OUTPUT_DIR /
        f"{name}_temporal_all50_cv_confusion_matrix.csv"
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
# 12. DISPLAY FINAL RESULTS
# ==========================================

print("\n" + final_report)

print("\n========== SAVED FILES ==========")

print("Report:", REPORT_FILE)
print("Predictions:", PREDICTION_FILE)

print("\nFIVE-FOLD TEMPORAL VALIDATION COMPLETED!")
