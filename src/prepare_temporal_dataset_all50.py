import csv
from pathlib import Path
from collections import Counter

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

SOURCE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "temporal_features_all50.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "splits_temporal_all50"
)

TRAIN_FILE = OUTPUT_DIR / "train_temporal_features_all50.csv"
TEST_FILE = OUTPUT_DIR / "test_temporal_features_all50.csv"

# Dataset configuration
EXPECTED_RECORDINGS = 2000
EXPECTED_CATEGORIES = 50
EXPECTED_FEATURES = 78

TRAIN_FOLDS = {1, 2, 3, 4}
TEST_FOLD = 5

METADATA_COLUMNS = ["filename", "fold", "target", "category"]


def main():
    print("========== TEMPORAL DATASET PREPARATION ==========")

    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {SOURCE_FILE}"
        )

    # Read the complete temporal feature dataset
    with open(SOURCE_FILE, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        fieldnames = reader.fieldnames
        rows = list(reader)

    if not fieldnames:
        raise ValueError("CSV file has no column headers.")

    if len(fieldnames) - len(METADATA_COLUMNS) != EXPECTED_FEATURES:
        raise ValueError("Unexpected number of feature columns.")

    if len(rows) != EXPECTED_RECORDINGS:
        raise ValueError("Unexpected total number of recordings.")

    # Separate records using official ESC-50 folds
    train_rows = []
    test_rows = []

    for row in rows:
        fold = int(row["fold"])

        if fold in TRAIN_FOLDS:
            train_rows.append(row)

        elif fold == TEST_FOLD:
            test_rows.append(row)

        else:
            raise ValueError(f"Unexpected fold number: {fold}")

    # Basic split checks
    if len(train_rows) != 1600:
        raise ValueError("Training dataset does not contain 1600 recordings.")

    if len(test_rows) != 400:
        raise ValueError("Testing dataset does not contain 400 recordings.")

    train_categories = Counter(row["category"] for row in train_rows)
    test_categories = Counter(row["category"] for row in test_rows)

    all_categories = set(row["category"] for row in rows)

    if len(all_categories) != EXPECTED_CATEGORIES:
        raise ValueError("Unexpected number of sound categories.")

    # Verify balanced category distribution
    for category in all_categories:
        if train_categories[category] != 32:
            raise ValueError(
                f"Training count incorrect for category: {category}"
            )

        if test_categories[category] != 8:
            raise ValueError(
                f"Testing count incorrect for category: {category}"
            )

    # Verify that the same recording is not in both datasets
    train_files = {row["filename"] for row in train_rows}
    test_files = {row["filename"] for row in test_rows}

    overlap = train_files.intersection(test_files)

    if overlap:
        raise ValueError("Data leakage detected between train and test!")

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save training dataset
    with open(TRAIN_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(train_rows)

    # Save testing dataset
    with open(TEST_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(test_rows)

    print("\n========== SPLIT SUMMARY ==========")
    print(f"Total recordings: {len(rows)}")
    print(f"Total categories: {len(all_categories)}")
    print(f"Features per recording: {EXPECTED_FEATURES}")
    print(f"Total columns: {len(fieldnames)}")

    print("\nTraining dataset:")
    print(f"Folds: {sorted(TRAIN_FOLDS)}")
    print(f"Recordings: {len(train_rows)}")
    print("Recordings per category: 32")

    print("\nTesting dataset:")
    print(f"Fold: {TEST_FOLD}")
    print(f"Recordings: {len(test_rows)}")
    print("Recordings per category: 8")

    print(f"\nOverlapping recordings: {len(overlap)}")

    print("\nSaved files:")
    print(TRAIN_FILE)
    print(TEST_FILE)

    print("\n========================================")
    print("SUCCESS: Temporal dataset split completed!")
    print("========================================")


if __name__ == "__main__":
    main()