"""Manual five-fold evaluation for the enhanced all-50 feature dataset."""

import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
FEATURE_FILE = (
    ROOT
    / "data"
    / "processed"
    / "enhanced_temporal_features_all50.csv"
)
OUTPUT_DIR = ROOT / "outputs"
METADATA_COLUMNS = {"filename", "fold", "target", "category"}
EXPECTED_RECORDINGS = 2000
EXPECTED_CATEGORIES = 50
EXPECTED_RECORDINGS_PER_CATEGORY = 40
EXPECTED_FOLDS = [1, 2, 3, 4, 5]
EXPECTED_RECORDINGS_PER_FOLD = 400
EXPECTED_FEATURES = 93


def load_and_validate_dataset(
    file_path: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str]]:
    """Load the CSV, enforce the dataset contract, and return model inputs."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    try:
        with file_path.open("r", newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            columns = reader.fieldnames
            if not columns:
                raise ValueError("Dataset is empty or has no header row.")
            if len(columns) != len(set(columns)):
                raise ValueError("Dataset contains duplicate column names.")

            missing_metadata = METADATA_COLUMNS.difference(columns)
            if missing_metadata:
                raise ValueError(
                    "Dataset is missing required metadata columns: "
                    + ", ".join(sorted(missing_metadata))
                )

            feature_columns = [
                column for column in columns if column not in METADATA_COLUMNS
            ]
            if len(feature_columns) != EXPECTED_FEATURES:
                raise ValueError(
                    f"Expected exactly {EXPECTED_FEATURES} feature columns; "
                    f"found {len(feature_columns)}."
                )
            records = list(reader)
    except csv.Error as error:
        raise ValueError(f"Could not parse dataset CSV: {error}") from error

    if len(records) != EXPECTED_RECORDINGS:
        raise ValueError(
            f"Expected exactly {EXPECTED_RECORDINGS} recordings; "
            f"found {len(records)}."
        )

    filenames: List[str] = []
    categories: List[str] = []
    folds_list: List[int] = []
    feature_rows: List[List[float]] = []

    for row_number, row in enumerate(records, start=2):
        if None in row:
            raise ValueError(
                f"CSV row {row_number} contains more values than the header."
            )
        for column in columns:
            if row.get(column) is None:
                raise ValueError(
                    f"CSV row {row_number} is missing a value for {column!r}."
                )

        filename = row["filename"].strip()
        category = row["category"].strip()
        if not filename:
            raise ValueError(f"CSV row {row_number} has an empty filename.")
        if not category:
            raise ValueError(f"CSV row {row_number} has an empty category.")

        try:
            fold = int(row["fold"])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"CSV row {row_number} has an invalid fold value: "
                f"{row['fold']!r}."
            ) from error

        values: List[float] = []
        for column in feature_columns:
            raw_value = row[column].strip()
            if not raw_value:
                raise ValueError(
                    f"Missing feature value for {column!r} at CSV row "
                    f"{row_number}."
                )
            try:
                values.append(float(raw_value))
            except ValueError as error:
                raise ValueError(
                    f"Non-numeric feature value for {column!r} at CSV row "
                    f"{row_number}: {raw_value!r}."
                ) from error

        filenames.append(filename)
        categories.append(category)
        folds_list.append(fold)
        feature_rows.append(values)

    duplicate_filenames = len(filenames) - len(set(filenames))
    if duplicate_filenames:
        raise ValueError(
            f"Dataset contains {duplicate_filenames} duplicate filenames."
        )

    X = np.asarray(feature_rows, dtype=np.float64)
    y = np.asarray(categories, dtype=str)
    folds = np.asarray(folds_list, dtype=np.int64)

    if not np.isfinite(X).all():
        raise ValueError(
            "Feature data contains missing or non-finite numeric values."
        )

    classes, class_counts = np.unique(y, return_counts=True)
    if len(classes) != EXPECTED_CATEGORIES:
        raise ValueError(
            f"Expected exactly {EXPECTED_CATEGORIES} categories; "
            f"found {len(classes)}."
        )
    incorrect_category_counts = {
        str(category): int(count)
        for category, count in zip(classes, class_counts)
        if count != EXPECTED_RECORDINGS_PER_CATEGORY
    }
    if incorrect_category_counts:
        raise ValueError(
            "Expected exactly "
            f"{EXPECTED_RECORDINGS_PER_CATEGORY} recordings per category; "
            f"found incorrect counts: {incorrect_category_counts}."
        )

    unique_folds, fold_counts = np.unique(folds, return_counts=True)
    if unique_folds.tolist() != EXPECTED_FOLDS:
        raise ValueError(
            f"Expected exactly folds {EXPECTED_FOLDS}; "
            f"found {unique_folds.tolist()}."
        )
    incorrect_fold_counts = {
        int(fold): int(count)
        for fold, count in zip(unique_folds, fold_counts)
        if count != EXPECTED_RECORDINGS_PER_FOLD
    }
    if incorrect_fold_counts:
        raise ValueError(
            f"Expected exactly {EXPECTED_RECORDINGS_PER_FOLD} recordings "
            f"per fold; found incorrect counts: {incorrect_fold_counts}."
        )

    return X, y, folds, filenames, classes.tolist()


def save_confusion_matrix(
    output_path: Path, y_true: np.ndarray, y_pred: np.ndarray, classes: List[str]
) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=classes)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Actual / Predicted"] + classes)
        for category, values in zip(classes, matrix):
            writer.writerow([category] + values.tolist())


def main() -> None:
    print("========== ENHANCED ALL-50 CROSS-VALIDATION ==========")
    print(f"Loading dataset: {FEATURE_FILE}")

    X, y, folds, filenames, classes = load_and_validate_dataset(FEATURE_FILE)

    print("Dataset validation completed.")
    print(f"Recordings: {len(X)}")
    print(f"Numeric features: {X.shape[1]}")
    print(f"Categories: {len(classes)}")
    print(f"Folds: {sorted(np.unique(folds).tolist())}")

    svm_predictions = np.full(len(y), "", dtype=object)
    rf_predictions = np.full(len(y), "", dtype=object)
    svm_accuracies: List[float] = []
    rf_accuracies: List[float] = []
    svm_f1_scores: List[float] = []
    rf_f1_scores: List[float] = []
    fold_metric_rows: List[Dict[str, object]] = []

    print("\n========== MANUAL FIVE-FOLD VALIDATION ==========")
    for current_fold in EXPECTED_FOLDS:
        train_mask = folds != current_fold
        test_mask = folds == current_fold
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]

        print(f"\n---------- FOLD {current_fold} ----------")
        print(f"Training recordings: {len(X_train)}")
        print(f"Testing recordings: {len(X_test)}")

        svm_model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", SVC(kernel="rbf", C=1.0, gamma="scale")),
            ]
        )
        svm_model.fit(X_train, y_train)
        svm_fold_predictions = svm_model.predict(X_test)
        svm_predictions[test_mask] = svm_fold_predictions

        svm_accuracy = accuracy_score(y_test, svm_fold_predictions)
        svm_f1 = f1_score(
            y_test,
            svm_fold_predictions,
            labels=classes,
            average="macro",
            zero_division=0,
        )
        svm_accuracies.append(float(svm_accuracy))
        svm_f1_scores.append(float(svm_f1))
        print(f"SVM accuracy: {svm_accuracy:.4f}")
        print(f"SVM Macro F1-score: {svm_f1:.4f}")

        rf_model = RandomForestClassifier(
            n_estimators=300,
            max_features="sqrt",
            random_state=42,
            n_jobs=1,
        )
        rf_model.fit(X_train, y_train)
        rf_fold_predictions = rf_model.predict(X_test)
        rf_predictions[test_mask] = rf_fold_predictions

        rf_accuracy = accuracy_score(y_test, rf_fold_predictions)
        rf_f1 = f1_score(
            y_test,
            rf_fold_predictions,
            labels=classes,
            average="macro",
            zero_division=0,
        )
        rf_accuracies.append(float(rf_accuracy))
        rf_f1_scores.append(float(rf_f1))
        print(f"Random Forest accuracy: {rf_accuracy:.4f}")
        print(f"Random Forest Macro F1-score: {rf_f1:.4f}")

        fold_metric_rows.append(
            {
                "fold": current_fold,
                "training_recordings": len(X_train),
                "testing_recordings": len(X_test),
                "svm_accuracy": svm_accuracy,
                "svm_macro_f1": svm_f1,
                "random_forest_accuracy": rf_accuracy,
                "random_forest_macro_f1": rf_f1,
            }
        )

    svm_mean_accuracy = float(np.mean(svm_accuracies))
    svm_std_accuracy = float(np.std(svm_accuracies))
    svm_mean_f1 = float(np.mean(svm_f1_scores))
    svm_std_f1 = float(np.std(svm_f1_scores))
    rf_mean_accuracy = float(np.mean(rf_accuracies))
    rf_std_accuracy = float(np.std(rf_accuracies))
    rf_mean_f1 = float(np.mean(rf_f1_scores))
    rf_std_f1 = float(np.std(rf_f1_scores))

    svm_overall_accuracy = accuracy_score(y, svm_predictions)
    svm_overall_f1 = f1_score(
        y,
        svm_predictions,
        labels=classes,
        average="macro",
        zero_division=0,
    )
    rf_overall_accuracy = accuracy_score(y, rf_predictions)
    rf_overall_f1 = f1_score(
        y,
        rf_predictions,
        labels=classes,
        average="macro",
        zero_division=0,
    )

    report_lines = [
        "========== ENHANCED ALL-50 MODEL COMPARISON ==========",
        "",
        "FOLD RESULTS",
    ]
    for metrics in fold_metric_rows:
        report_lines.extend(
            [
                "",
                f"Fold {metrics['fold']} "
                f"(train={metrics['training_recordings']}, "
                f"test={metrics['testing_recordings']})",
                f"SVM Accuracy: {metrics['svm_accuracy']:.6f}",
                f"SVM Macro F1-score: {metrics['svm_macro_f1']:.6f}",
                "Random Forest Accuracy: "
                f"{metrics['random_forest_accuracy']:.6f}",
                "Random Forest Macro F1-score: "
                f"{metrics['random_forest_macro_f1']:.6f}",
            ]
        )

    report_lines.extend(
        [
            "",
            "MEAN AND STANDARD DEVIATION ACROSS FOLDS",
            f"SVM Mean Accuracy: {svm_mean_accuracy:.6f}",
            f"SVM Accuracy Standard Deviation: {svm_std_accuracy:.6f}",
            f"SVM Mean Macro F1-score: {svm_mean_f1:.6f}",
            f"SVM Macro F1 Standard Deviation: {svm_std_f1:.6f}",
            f"Random Forest Mean Accuracy: {rf_mean_accuracy:.6f}",
            f"Random Forest Accuracy Standard Deviation: {rf_std_accuracy:.6f}",
            f"Random Forest Mean Macro F1-score: {rf_mean_f1:.6f}",
            f"Random Forest Macro F1 Standard Deviation: {rf_std_f1:.6f}",
            "",
            "OVERALL OUT-OF-FOLD METRICS",
            f"SVM Overall Accuracy: {svm_overall_accuracy:.6f}",
            f"SVM Overall Macro F1-score: {svm_overall_f1:.6f}",
            f"Random Forest Overall Accuracy: {rf_overall_accuracy:.6f}",
            f"Random Forest Overall Macro F1-score: {rf_overall_f1:.6f}",
            "",
            "SVM CLASSIFICATION REPORT",
            classification_report(
                y, svm_predictions, labels=classes, zero_division=0
            ),
            "RANDOM FOREST CLASSIFICATION REPORT",
            classification_report(
                y, rf_predictions, labels=classes, zero_division=0
            ),
        ]
    )
    final_report = "\n".join(report_lines)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT_DIR / "cross_validation_enhanced_all50_report.txt"
    predictions_path = (
        OUTPUT_DIR / "cross_validation_enhanced_all50_predictions.csv"
    )
    fold_metrics_path = (
        OUTPUT_DIR / "cross_validation_enhanced_all50_fold_metrics.csv"
    )
    svm_confusion_path = (
        OUTPUT_DIR / "svm_enhanced_all50_cv_confusion_matrix.csv"
    )
    rf_confusion_path = (
        OUTPUT_DIR / "random_forest_enhanced_all50_cv_confusion_matrix.csv"
    )

    report_path.write_text(final_report, encoding="utf-8")

    with predictions_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "filename",
                "fold",
                "actual_category",
                "svm_prediction",
                "random_forest_prediction",
            ]
        )
        for index in range(len(y)):
            writer.writerow(
                [
                    filenames[index],
                    int(folds[index]),
                    y[index],
                    svm_predictions[index],
                    rf_predictions[index],
                ]
            )

    with fold_metrics_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        fieldnames = list(fold_metric_rows[0].keys())
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(fold_metric_rows)

    save_confusion_matrix(svm_confusion_path, y, svm_predictions, classes)
    save_confusion_matrix(rf_confusion_path, y, rf_predictions, classes)

    print("\n========== FINAL MEAN +/- STANDARD DEVIATION ==========")
    print(
        f"SVM accuracy: {svm_mean_accuracy:.4f} +/- "
        f"{svm_std_accuracy:.4f}"
    )
    print(f"SVM Macro F1-score: {svm_mean_f1:.4f} +/- {svm_std_f1:.4f}")
    print(
        f"Random Forest accuracy: {rf_mean_accuracy:.4f} +/- "
        f"{rf_std_accuracy:.4f}"
    )
    print(
        "Random Forest Macro F1-score: "
        f"{rf_mean_f1:.4f} +/- {rf_std_f1:.4f}"
    )
    print("\n========== SAVED OUTPUT FILES ==========")
    for output_path in (
        report_path,
        predictions_path,
        fold_metrics_path,
        svm_confusion_path,
        rf_confusion_path,
    ):
        print(output_path)
    print("\nFive-fold validation completed.")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, OSError, ValueError, csv.Error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error