import csv
import math
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

FILES = {
    "train": {
        "features": ROOT / "data" / "processed" / "fsd50k_core_pp_train_features_93.csv",
        "manifest": ROOT / "data" / "processed" / "fsd50k_core_pp_train.csv",
        "expected_rows": 3875,
    },
    "validation": {
        "features": ROOT / "data" / "processed" / "fsd50k_core_pp_val_features_93.csv",
        "manifest": ROOT / "data" / "processed" / "fsd50k_core_pp_val.csv",
        "expected_rows": 393,
    },
}

REPORT_PATH = ROOT / "outputs" / "fsd50k_core_feature_audit.txt"

METADATA_COLUMNS = {
    "clip_id",
    "fname",
    "category",
    "split",
    "audio_path",
    "source_dataset",
    "license_group",
    "original_labels",
    "rating_status",
    "quality_tier",
    "matching_labels",
    "matched_mids",
    "rating_details",
}


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError(f"Missing CSV header: {path}")

        rows = list(reader)
        return reader.fieldnames, rows


def audit_split(split_name, config):
    feature_path = config["features"]
    manifest_path = config["manifest"]

    print(f"\n========== {split_name.upper()} AUDIT ==========")

    if not feature_path.exists():
        raise FileNotFoundError(feature_path)

    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    feature_headers, feature_rows = read_csv(feature_path)
    manifest_headers, manifest_rows = read_csv(manifest_path)

    feature_columns = [
        col for col in feature_headers
        if col not in METADATA_COLUMNS
    ]

    errors = []
    warnings = []

    # Row count
    if len(feature_rows) != config["expected_rows"]:
        errors.append(
            f"Expected {config['expected_rows']} rows, "
            f"found {len(feature_rows)}"
        )

    if len(feature_rows) != len(manifest_rows):
        errors.append(
            f"Feature/manifest row mismatch: "
            f"{len(feature_rows)} vs {len(manifest_rows)}"
        )

    # Feature count
    if len(feature_columns) != 93:
        errors.append(
            f"Expected 93 feature columns, found {len(feature_columns)}"
        )

    # Duplicate IDs
    feature_ids = [row.get("clip_id", "") for row in feature_rows]
    manifest_ids = [row.get("clip_id", "") for row in manifest_rows]

    if len(feature_ids) != len(set(feature_ids)):
        errors.append("Duplicate clip IDs found in feature file")

    if len(manifest_ids) != len(set(manifest_ids)):
        errors.append("Duplicate clip IDs found in manifest")

    # Compare feature IDs against manifest
    if set(feature_ids) != set(manifest_ids):
        errors.append("Feature IDs do not exactly match manifest IDs")

    # Compare categories
    manifest_categories = {
        row.get("clip_id"): row.get("category")
        for row in manifest_rows
    }

    feature_categories = {
        row.get("clip_id"): row.get("category")
        for row in feature_rows
    }

    for clip_id, category in feature_categories.items():
        if manifest_categories.get(clip_id) != category:
            errors.append(
                f"Category mismatch for clip {clip_id}"
            )
            break

    # Numeric and finite value checks
    missing_values = 0
    non_numeric_values = 0
    invalid_values = 0

    for row_number, row in enumerate(feature_rows, start=2):
        for column in feature_columns:
            value = row.get(column)

            if value is None or value.strip() == "":
                missing_values += 1
                continue

            try:
                number = float(value)
            except (ValueError, TypeError):
                non_numeric_values += 1
                continue

            if not math.isfinite(number):
                invalid_values += 1

    if missing_values:
        errors.append(f"Missing feature values: {missing_values}")

    if non_numeric_values:
        errors.append(f"Non-numeric feature values: {non_numeric_values}")

    if invalid_values:
        errors.append(f"NaN or infinite feature values: {invalid_values}")

    # Category distribution
    feature_distribution = Counter(
        row.get("category", "") for row in feature_rows
    )

    manifest_distribution = Counter(
        row.get("category", "") for row in manifest_rows
    )

    if feature_distribution != manifest_distribution:
        errors.append("Category distribution differs from manifest")

    print(f"Feature rows: {len(feature_rows)}")
    print(f"Manifest rows: {len(manifest_rows)}")
    print(f"Feature columns: {len(feature_columns)}")
    print(f"Categories: {len(feature_distribution)}")
    print(f"Missing values: {missing_values}")
    print(f"Non-numeric values: {non_numeric_values}")
    print(f"NaN / infinite values: {invalid_values}")

    print("\nCategory distribution:")
    for category, count in sorted(feature_distribution.items()):
        print(f"{category:25s} {count}")

    if errors:
        print("\nRESULT: FAILED")
        for error in errors:
            print(f"ERROR: {error}")
    else:
        print("\nRESULT: PASSED")

    return {
        "split": split_name,
        "rows": len(feature_rows),
        "features": len(feature_columns),
        "categories": len(feature_distribution),
        "errors": errors,
        "warnings": warnings,
        "distribution": feature_distribution,
    }


def main():
    print("========== FSD50K CORE FEATURE AUDIT ==========")

    results = []

    for split_name, config in FILES.items():
        results.append(audit_split(split_name, config))

    all_errors = [
        error
        for result in results
        for error in result["errors"]
    ]

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        file.write("FSD50K CORE FEATURE AUDIT\n")
        file.write("=========================\n\n")

        for result in results:
            file.write(f"{result['split'].upper()}\n")
            file.write(f"Rows: {result['rows']}\n")
            file.write(f"Features: {result['features']}\n")
            file.write(f"Categories: {result['categories']}\n")

            for category, count in sorted(
                result["distribution"].items()
            ):
                file.write(f"{category}: {count}\n")

            file.write("\nErrors:\n")

            if result["errors"]:
                for error in result["errors"]:
                    file.write(f"- {error}\n")
            else:
                file.write("None\n")

            file.write("\n")

        file.write("FINAL RESULT: ")
        file.write("FAILED\n" if all_errors else "PASSED\n")

    print("\n========== FINAL AUDIT RESULT ==========")

    if all_errors:
        print("AUDIT FAILED")
        print("Please review the errors above.")
    else:
        print("SUCCESS: Both feature files passed the audit.")

    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()