
import csv
from collections import Counter, defaultdict
from pathlib import Path


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

SOURCE_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "enhanced_temporal_features_all50.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "splits_enhanced_all50"
)

TRAIN_FILE = OUTPUT_DIR / "train_enhanced_features_all50.csv"
TEST_FILE = OUTPUT_DIR / "test_enhanced_features_all50.csv"

TRAIN_FOLDS = {1, 2, 3, 4}
TEST_FOLD = 5

EXPECTED_RECORDINGS = 2000
EXPECTED_CATEGORIES = 50
EXPECTED_FEATURES = 93


# --------------------------------------------------
# LOAD AND CHECK SOURCE DATA
# --------------------------------------------------

def main():
    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            f"Enhanced feature dataset not found: {SOURCE_FILE}"
        )

    with SOURCE_FILE.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)

        fieldnames = reader.fieldnames
        if not fieldnames:
            raise ValueError("The source CSV has no column headers.")

        required_columns = {
            "filename", "fold", "target", "category"
        }

        missing_columns = required_columns - set(fieldnames)

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {sorted(missing_columns)}"
            )

        feature_columns = [
            column for column in fieldnames
            if column not in required_columns
        ]

        if len(feature_columns) != EXPECTED_FEATURES:
            raise ValueError(
                f"Expected {EXPECTED_FEATURES} features, "
                f"but found {len(feature_columns)}."
            )

        rows = list(reader)

    if len(rows) != EXPECTED_RECORDINGS:
        raise ValueError(
            f"Expected {EXPECTED_RECORDINGS} recordings, "
            f"but found {len(rows)}."
        )

    # --------------------------------------------------
    # VALIDATE RECORDINGS AND SPLIT BY OFFICIAL FOLDS
    # --------------------------------------------------

    filenames = set()
    category_targets = defaultdict(set)

    train_rows = []
    test_rows = []

    for row in rows:
        filename = row["filename"].strip()
        category = row["category"].strip()
        target = row["target"].strip()

        if not filename or not category or not target:
            raise ValueError("A row contains missing metadata.")

        if filename in filenames:
            raise ValueError(f"Duplicate recording: {filename}")

        filenames.add(filename)

        try:
            fold = int(row["fold"])
        except (ValueError, TypeError):
            raise ValueError(
                f"Invalid fold value for {filename}: {row['fold']}"
            )

        if fold not in {1, 2, 3, 4, 5}:
            raise ValueError(
                f"Unexpected fold {fold} in recording {filename}"
            )

        category_targets[category].add(target)

        if fold in TRAIN_FOLDS:
            train_rows.append(row)
        elif fold == TEST_FOLD:
            test_rows.append(row)

    if len(category_targets) != EXPECTED_CATEGORIES:
        raise ValueError(
            f"Expected {EXPECTED_CATEGORIES} categories, "
            f"but found {len(category_targets)}."
        )

    for category, targets in category_targets.items():
        if len(targets) != 1:
            raise ValueError(
                f"Category '{category}' has inconsistent target labels."
            )

    # --------------------------------------------------
    # CHECK TRAINING AND TESTING DISTRIBUTION
    # --------------------------------------------------

    train_categories = Counter(
        row["category"] for row in train_rows
    )
    test_categories = Counter(
        row["category"] for row in test_rows
    )

    train_folds = Counter(
        int(row["fold"]) for row in train_rows
    )
    test_folds = Counter(
        int(row["fold"]) for row in test_rows
    )

    train_filenames = {
        row["filename"] for row in train_rows
    }

    test_filenames = {
        row["filename"] for row in test_rows
    }

    if len(train_rows) != 1600 or len(test_rows) != 400:
        raise ValueError(
            "Unexpected split size. "
            f"Training: {len(train_rows)}, Testing: {len(test_rows)}"
        )

    if train_filenames.intersection(test_filenames):
        raise ValueError("Training and testing recordings overlap.")

    if set(train_folds) != TRAIN_FOLDS:
        raise ValueError("Training folds are incorrect.")

    if test_folds != {TEST_FOLD: 400}:
        raise ValueError("Testing must contain exactly 400 fold-5 recordings.")

    for category in category_targets:
        if train_categories[category] != 32:
            raise ValueError(
                f"Training distribution incorrect for {category}."
            )

        if test_categories[category] != 8:
            raise ValueError(
                f"Testing distribution incorrect for {category}."
            )

    # --------------------------------------------------
    # SAVE DATASETS
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with TRAIN_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(train_rows)

    with TEST_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(test_rows)

    # --------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------

    print("========== ENHANCED DATASET SPLITTING ==========")

    print(f"Total recordings: {len(rows)}")
    print(f"Total categories: {len(category_targets)}")
    print(f"Features per recording: {len(feature_columns)}")

    print("\n========== TRAINING DATASET ==========")
    print(f"Recordings: {len(train_rows)}")
    print(f"Folds: {sorted(train_folds.keys())}")
    print(f"Categories: {len(train_categories)}")
    print(f"Recordings per category: {min(train_categories.values())}–"
          f"{max(train_categories.values())}")

    print("\n========== TESTING DATASET ==========")
    print(f"Recordings: {len(test_rows)}")
    print(f"Fold: {TEST_FOLD}")
    print(f"Categories: {len(test_categories)}")
    print(f"Recordings per category: {min(test_categories.values())}–"
          f"{max(test_categories.values())}")

    print("\n========== DATA LEAKAGE CHECK ==========")
    print(f"Duplicate recordings: {len(filenames) != len(rows)}")
    print(f"Training/testing overlap: "
          f"{len(train_filenames.intersection(test_filenames))}")

    print("\n========== OUTPUT FILES ==========")
    print(f"Training: {TRAIN_FILE}")
    print(f"Testing: {TEST_FILE}")

    print("\nSUCCESS: Enhanced datasets prepared and validated!")


if __name__ == "__main__":
    main()
