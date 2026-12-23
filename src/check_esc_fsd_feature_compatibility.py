
import csv
import math
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed"
OUTPUT = ROOT / "outputs" / "feature_compatibility_report.txt"

FILES = {
    "ESC50": {
        "path": DATA / "enhanced_temporal_features_all50.csv",
        "metadata": {"filename", "fold", "target", "category"},
        "id": "filename",
        "expected_rows": 2000,
    },
    "FSD50K_TRAIN": {
        "path": DATA / "fsd50k_core_pp_train_features_93.csv",
        "metadata": {
            "clip_id", "fname", "category", "split", "audio_path",
            "source_dataset", "license_group", "original_labels",
            "rating_status", "quality_tier", "matching_labels",
            "matched_mids"
        },
        "id": "clip_id",
        "expected_rows": 3875,
    },
    "FSD50K_VALIDATION": {
        "path": DATA / "fsd50k_core_pp_val_features_93.csv",
        "metadata": {
            "clip_id", "fname", "category", "split", "audio_path",
            "source_dataset", "license_group", "original_labels",
            "rating_status", "quality_tier", "matching_labels",
            "matched_mids"
        },
        "id": "clip_id",
        "expected_rows": 393,
    },
}


def inspect_file(name, config):

    path = config["path"]

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)
        headers = reader.fieldnames or []
        rows = list(reader)

    feature_columns = [
        column for column in headers
        if column not in config["metadata"]
    ]

    ids = [row[config["id"]] for row in rows]
    categories = Counter(row["category"] for row in rows)

    duplicates = len(ids) - len(set(ids))

    missing_values = 0
    non_numeric = 0
    invalid_values = 0

    for row in rows:
        for column in feature_columns:

            value = row.get(column)

            if value is None or value.strip() == "":
                missing_values += 1
                continue

            try:
                number = float(value)
            except (ValueError, TypeError):
                non_numeric += 1
                continue

            if not math.isfinite(number):
                invalid_values += 1

    result = {
        "headers": headers,
        "features": feature_columns,
        "rows": len(rows),
        "categories": set(categories),
        "category_counts": categories,
        "duplicates": duplicates,
        "missing": missing_values,
        "non_numeric": non_numeric,
        "invalid": invalid_values,
        "rows_data": rows,
    }

    print(f"\n========== {name} ==========")
    print("Recordings:", len(rows))
    print("Feature columns:", len(feature_columns))
    print("Categories:", len(categories))
    print("Duplicate IDs:", duplicates)
    print("Missing values:", missing_values)
    print("Non-numeric values:", non_numeric)
    print("Invalid numerical values:", invalid_values)

    return result


def main():

    print("========== FEATURE COMPATIBILITY AUDIT ==========")

    results = {}

    errors = []

    for name, config in FILES.items():

        result = inspect_file(name, config)
        results[name] = result

        if result["rows"] != config["expected_rows"]:
            errors.append(
                f"{name}: incorrect row count"
            )

        if len(result["features"]) != 93:
            errors.append(
                f"{name}: expected 93 features"
            )

        if result["duplicates"]:
            errors.append(
                f"{name}: duplicate IDs found"
            )

        if result["missing"]:
            errors.append(
                f"{name}: missing feature values"
            )

        if result["non_numeric"] or result["invalid"]:
            errors.append(
                f"{name}: invalid feature values"
            )

    # Compare exact feature names and ordering.
    esc_features = results["ESC50"]["features"]

    print("\n========== FEATURE SCHEMA COMPARISON ==========")

    for name in ["FSD50K_TRAIN", "FSD50K_VALIDATION"]:

        fsd_features = results[name]["features"]

        identical = fsd_features == esc_features

        print(f"{name} schema identical to ESC-50:", identical)

        if not identical:

            missing = set(esc_features) - set(fsd_features)
            extra = set(fsd_features) - set(esc_features)

            print("Missing feature columns:", sorted(missing))
            print("Extra feature columns:", sorted(extra))

            errors.append(
                f"{name}: feature schema mismatch"
            )

    # Compare category coverage.
    esc_categories = results["ESC50"]["categories"]
    fsd_train_categories = results["FSD50K_TRAIN"]["categories"]
    fsd_val_categories = results["FSD50K_VALIDATION"]["categories"]

    unknown_categories = (
        fsd_train_categories - esc_categories
    )

    missing_validation = sorted(
        fsd_train_categories - fsd_val_categories
    )

    print("\n========== CATEGORY COMPATIBILITY ==========")
    print("ESC-50 categories:", len(esc_categories))
    print("FSD50K training categories:", len(fsd_train_categories))
    print("FSD50K validation categories:", len(fsd_val_categories))
    print("Shared FSD50K categories:", len(fsd_train_categories & esc_categories))

    print("Unknown FSD50K categories:", sorted(unknown_categories))
    print("FSD50K categories without validation examples:", missing_validation)

    if unknown_categories:
        errors.append("Unknown FSD50K category names found")

    # ESC-50 fold verification.
    esc_rows = results["ESC50"]["rows_data"]

    fold_counts = Counter(
        int(row["fold"]) for row in esc_rows
    )

    esc_train_count = sum(
        count for fold, count in fold_counts.items()
        if fold != 5
    )

    esc_test_count = fold_counts.get(5, 0)

    print("\n========== ESC-50 SPLIT CHECK ==========")
    print("Fold distribution:", dict(sorted(fold_counts.items())))
    print("Training folds 1-4:", esc_train_count)
    print("Independent test fold 5:", esc_test_count)

    if esc_train_count != 1600 or esc_test_count != 400:
        errors.append("ESC-50 fold distribution mismatch")

    # Combined experiment counts.
    combined_train = (
        esc_train_count +
        results["FSD50K_TRAIN"]["rows"]
    )

    print("\n========== EXPERIMENT DATASET SIZE ==========")
    print("ESC-50 training:", esc_train_count)
    print("FSD50K training:", results["FSD50K_TRAIN"]["rows"])
    print("Combined training:", combined_train)
    print("ESC-50 independent test:", esc_test_count)
    print("FSD50K separate validation:", results["FSD50K_VALIDATION"]["rows"])

    # Final report.
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    report = [
        "SOUNDSENSE AI FEATURE COMPATIBILITY REPORT",
        "==========================================",
        f"ESC-50 training: {esc_train_count}",
        f"FSD50K training: {results['FSD50K_TRAIN']['rows']}",
        f"Combined training: {combined_train}",
        f"ESC-50 test: {esc_test_count}",
        f"FSD50K validation: {results['FSD50K_VALIDATION']['rows']}",
        f"ESC-50 categories: {len(esc_categories)}",
        f"FSD50K training categories: {len(fsd_train_categories)}",
        f"FSD50K validation categories: {len(fsd_val_categories)}",
        f"FSD50K categories without validation: {missing_validation}",
        "",
        "ERRORS:",
        *(errors if errors else ["None"]),
        "",
        f"FINAL STATUS: {'FAIL' if errors else 'PASS'}",
    ]

    OUTPUT.write_text("\n".join(report), encoding="utf-8")

    print("\n========== FINAL RESULT ==========")

    if errors:
        print("COMPATIBILITY CHECK FAILED")
        for error in errors:
            print("ERROR:", error)
    else:
        print("SUCCESS: All feature schemas are compatible.")

    print("Report:", OUTPUT)


if __name__ == "__main__":
    main()
