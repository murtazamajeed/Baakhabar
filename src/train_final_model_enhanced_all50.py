"""Train the final enhanced all-50 Random Forest model on all recordings."""

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = (
    ROOT
    / "data"
    / "processed"
    / "enhanced_temporal_features_all50.csv"
)
MODEL_PATH = (
    ROOT / "models" / "soundsense_random_forest_enhanced_all50_final.joblib"
)
METADATA_PATH = (
    ROOT
    / "models"
    / "soundsense_random_forest_enhanced_all50_final_metadata.json"
)
REPORT_PATH = ROOT / "outputs" / "final_model_enhanced_all50_report.txt"
CV_REPORT_PATH = ROOT / "outputs" / "cross_validation_enhanced_all50_report.txt"

METADATA_COLUMNS = {"filename", "fold", "target", "category"}
EXPECTED_RECORDINGS = 2000
EXPECTED_CATEGORIES = 50
EXPECTED_RECORDINGS_PER_CATEGORY = 40
EXPECTED_FOLDS = [1, 2, 3, 4, 5]
EXPECTED_RECORDINGS_PER_FOLD = 400
EXPECTED_FEATURES = 93

CV_METRIC_PREFIXES = (
    "Random Forest Mean Accuracy:",
    "Random Forest Accuracy Standard Deviation:",
    "Random Forest Mean Macro F1-score:",
    "Random Forest Macro F1 Standard Deviation:",
    "Random Forest Overall Accuracy:",
    "Random Forest Overall Macro F1-score:",
)


def load_and_validate_dataset(
    file_path: Path,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """Load features and target labels, validating the complete dataset."""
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
                    f"Expected exactly {EXPECTED_FEATURES} numeric feature "
                    f"columns; found {len(feature_columns)}."
                )
            rows = list(reader)
    except csv.Error as error:
        raise ValueError(f"Could not parse dataset CSV: {error}") from error

    if len(rows) != EXPECTED_RECORDINGS:
        raise ValueError(
            f"Expected exactly {EXPECTED_RECORDINGS} recordings; "
            f"found {len(rows)}."
        )

    filenames: List[str] = []
    categories: List[str] = []
    targets: List[str] = []
    folds: List[int] = []
    feature_rows: List[List[float]] = []

    for row_number, row in enumerate(rows, start=2):
        if None in row:
            raise ValueError(
                f"CSV row {row_number} contains more values than the header."
            )
        for column in columns:
            raw_value = row.get(column)
            if raw_value is None or not raw_value.strip():
                raise ValueError(
                    f"Missing value for {column!r} at CSV row {row_number}."
                )

        filename = row["filename"].strip()
        category = row["category"].strip()
        target = row["target"].strip()

        try:
            fold = int(row["fold"])
        except ValueError as error:
            raise ValueError(
                f"Invalid fold value at CSV row {row_number}: "
                f"{row['fold']!r}."
            ) from error

        values: List[float] = []
        for column in feature_columns:
            raw_value = row[column].strip()
            try:
                value = float(raw_value)
            except ValueError as error:
                raise ValueError(
                    f"Non-numeric feature {column!r} at CSV row "
                    f"{row_number}: {raw_value!r}."
                ) from error
            if not np.isfinite(value):
                raise ValueError(
                    f"Non-finite feature {column!r} at CSV row {row_number}."
                )
            values.append(value)

        filenames.append(filename)
        categories.append(category)
        targets.append(target)
        folds.append(fold)
        feature_rows.append(values)

    if len(filenames) != len(set(filenames)):
        raise ValueError("Dataset contains duplicate filenames.")

    X = np.asarray(feature_rows, dtype=np.float64)
    y = np.asarray(targets, dtype=str)
    if X.shape != (EXPECTED_RECORDINGS, EXPECTED_FEATURES):
        raise ValueError(
            "Unexpected feature matrix shape: "
            f"{X.shape}; expected "
            f"({EXPECTED_RECORDINGS}, {EXPECTED_FEATURES})."
        )
    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains missing or non-finite values.")

    unique_categories, category_counts = np.unique(
        np.asarray(categories, dtype=str), return_counts=True
    )
    if len(unique_categories) != EXPECTED_CATEGORIES:
        raise ValueError(
            f"Expected exactly {EXPECTED_CATEGORIES} categories; "
            f"found {len(unique_categories)}."
        )
    incorrect_category_counts = {
        str(category): int(count)
        for category, count in zip(unique_categories, category_counts)
        if count != EXPECTED_RECORDINGS_PER_CATEGORY
    }
    if incorrect_category_counts:
        raise ValueError(
            f"Expected exactly {EXPECTED_RECORDINGS_PER_CATEGORY} "
            "recordings per category; found incorrect counts: "
            f"{incorrect_category_counts}."
        )

    unique_targets = set(targets)
    if len(unique_targets) != EXPECTED_CATEGORIES:
        raise ValueError(
            "Expected the target column to contain exactly "
            f"{EXPECTED_CATEGORIES} unique labels; found {len(unique_targets)}."
        )
    target_to_categories: Dict[str, set] = {}
    category_to_targets: Dict[str, set] = {}
    for target, category in zip(targets, categories):
        target_to_categories.setdefault(target, set()).add(category)
        category_to_targets.setdefault(category, set()).add(target)
    if any(len(values) != 1 for values in target_to_categories.values()) or any(
        len(values) != 1 for values in category_to_targets.values()
    ):
        raise ValueError(
            "The target and category columns do not have a one-to-one mapping."
        )

    fold_array = np.asarray(folds, dtype=np.int64)
    unique_folds, fold_counts = np.unique(fold_array, return_counts=True)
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

    return X, y, feature_columns, unique_categories.tolist()


def load_cross_validation_metrics(report_path: Path) -> List[str]:
    """Read the Random Forest performance summary from the CV report."""
    if not report_path.is_file():
        raise FileNotFoundError(
            "The completed cross-validation report is required for "
            f"performance reporting: {report_path}"
        )

    report_lines = report_path.read_text(encoding="utf-8").splitlines()
    metrics = [
        line.strip()
        for line in report_lines
        if line.strip().startswith(CV_METRIC_PREFIXES)
    ]
    found_prefixes = {line.split(":", 1)[0] + ":" for line in metrics}
    missing_metrics = [
        prefix for prefix in CV_METRIC_PREFIXES if prefix not in found_prefixes
    ]
    if missing_metrics:
        raise ValueError(
            "Cross-validation report is missing required Random Forest "
            "metrics: "
            + ", ".join(missing_metrics)
        )
    return metrics


def main() -> None:
    print("========== FINAL ENHANCED ALL-50 RANDOM FOREST ==========")
    print(f"Loading dataset: {DATASET_PATH}")
    X, y, feature_columns, categories = load_and_validate_dataset(DATASET_PATH)
    print("Dataset validation passed.")
    print(f"Recordings: {X.shape[0]}")
    print(f"Categories: {len(categories)}")
    print(f"Numeric features: {X.shape[1]}")

    cv_metrics = load_cross_validation_metrics(CV_REPORT_PATH)
    print(f"Using cross-validation performance results from: {CV_REPORT_PATH}")

    model_parameters = {
        "n_estimators": 300,
        "max_features": "sqrt",
        "random_state": 42,
        "n_jobs": 1,
    }
    model = RandomForestClassifier(**model_parameters)

    print("\nTraining the final model on all 2,000 recordings...")
    model.fit(X, y)
    print("Model training completed.")

    metadata = {
        "model_name": "SoundSense AI Enhanced All-50 Final Random Forest",
        "algorithm": "RandomForestClassifier",
        "number_of_recordings_used": int(X.shape[0]),
        "number_of_categories": len(categories),
        "number_of_features": len(feature_columns),
        "feature_columns": feature_columns,
        "random_forest_parameters": model_parameters,
        "training_dataset_filename": DATASET_PATH.name,
    }

    report_lines = [
        "SOUNDSENSE AI - FINAL ENHANCED ALL-50 RANDOM FOREST",
        "=" * 58,
        "Dataset validation: passed",
        f"Training recordings: {X.shape[0]}",
        f"Categories: {len(categories)}",
        f"Features per recording: {len(feature_columns)}",
        f"Training dataset: {DATASET_PATH.name}",
        "",
        "Algorithm: RandomForestClassifier",
        "Random Forest parameters:",
        json.dumps(model_parameters, indent=2),
        "",
        "Performance reference: completed five-fold cross-validation",
        f"Cross-validation report: {CV_REPORT_PATH.name}",
        *cv_metrics,
        "",
        "Training-set accuracy is not reported as independent "
        "model performance.",
        f"Saved model: {MODEL_PATH}",
        f"Saved metadata: {METADATA_PATH}",
    ]

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    REPORT_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("\n========== SAVED FILES ==========")
    print(f"Model: {MODEL_PATH}")
    print(f"Metadata: {METADATA_PATH}")
    print(f"Training report: {REPORT_PATH}")
    print("\nFinal enhanced all-50 model training completed successfully.")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, OSError, ValueError, csv.Error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
