
import csv
import math
from pathlib import Path
from collections import Counter, defaultdict

# Project paths
project_root = Path(__file__).resolve().parents[1]

features_path = (
    project_root / "data" / "processed" /
    "mfcc_features.csv"
)

# Expected sound categories
selected_categories = {
    "dog",
    "cat",
    "cow",
    "frog",
    "hen",
    "rooster",
    "crow",
    "chirping_birds"
}

# Expected feature columns
feature_columns = (
    [f"mfcc_{i}_mean" for i in range(1, 14)]
    + [f"mfcc_{i}_std" for i in range(1, 14)]
)

# Read generated feature dataset
with open(features_path, newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    expected_columns = (
        ["filename", "category", "fold"] +
        feature_columns
    )

    if reader.fieldnames != expected_columns:
        raise ValueError("Unexpected dataset columns!")

    records = list(reader)

# Validation checks
total_records = len(records)

category_counts = Counter()
fold_counts = defaultdict(Counter)
filenames = []
invalid_values = 0
missing_values = 0

for row in records:

    filename = row["filename"]
    category = row["category"]
    fold = row["fold"]

    filenames.append(filename)
    category_counts[category] += 1
    fold_counts[category][fold] += 1

    for column in feature_columns:
        value = row[column]

        if value.strip() == "":
            missing_values += 1
            continue

        try:
            number = float(value)

            if not math.isfinite(number):
                invalid_values += 1

        except ValueError:
            invalid_values += 1

# Duplicate filename check
duplicate_files = len(filenames) - len(set(filenames))

# Display results
print("========== DATASET VALIDATION ==========")

print("Total recordings:", total_records)
print("Total columns:", len(expected_columns))
print("Feature columns:", len(feature_columns))
print("Unique recordings:", len(set(filenames)))

print("\nCategory counts:")
for category in sorted(selected_categories):
    print(category, ":", category_counts[category])

print("\nFold counts:")
for fold in range(1, 6):
    count = sum(
        fold_counts[category][str(fold)]
        for category in selected_categories
    )
    print(f"Fold {fold}: {count}")

print("\nData quality checks:")
print("Missing feature values:", missing_values)
print("Invalid numerical values:", invalid_values)
print("Duplicate recordings:", duplicate_files)

# Final validation
valid = (
    total_records == 320
    and len(expected_columns) == 29
    and set(category_counts) == selected_categories
    and all(category_counts[c] == 40 for c in selected_categories)
    and all(
        fold_counts[c][str(fold)] == 8
        for c in selected_categories
        for fold in range(1, 6)
    )
    and missing_values == 0
    and invalid_values == 0
    and duplicate_files == 0
)

print("\n========================================")

if valid:
    print("SUCCESS: Feature dataset passed all checks!")
else:
    print("WARNING: Some validation checks failed.")

print("========================================")
