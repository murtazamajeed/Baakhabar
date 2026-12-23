
import csv
import math
from pathlib import Path
from collections import Counter

# Project paths
ROOT = Path(__file__).resolve().parents[1]

FEATURE_FILE = (
    ROOT / "data" / "processed" /
    "mfcc_features_all50.csv"
)

# Read feature dataset
with open(FEATURE_FILE, newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    columns = reader.fieldnames
    records = list(reader)

# Identify feature columns
metadata_columns = {
    "filename", "fold", "target", "category"
}

feature_columns = [
    column for column in columns
    if column not in metadata_columns
]

# Count categories, folds and filenames
category_counts = Counter()
fold_counts = Counter()
category_fold_counts = Counter()
filenames = []

missing_values = 0
invalid_values = 0

# Validate every recording
for row in records:

    category = row["category"]
    fold = int(row["fold"])

    category_counts[category] += 1
    fold_counts[fold] += 1
    category_fold_counts[(category, fold)] += 1

    filenames.append(row["filename"])

    for column in feature_columns:

        value = row[column]

        if not value.strip():
            missing_values += 1
            continue

        try:
            number = float(value)

            if not math.isfinite(number):
                invalid_values += 1

        except ValueError:
            invalid_values += 1


# Duplicate recording check
duplicate_files = len(filenames) - len(set(filenames))


# Display results
print("========== ALL 50 FEATURES VALIDATION ==========")

print("Total recordings:", len(records))
print("Total categories:", len(category_counts))
print("Unique recordings:", len(set(filenames)))
print("Feature columns:", len(feature_columns))
print("Total columns:", len(columns))

print("\n========== DATA QUALITY ==========")

print("Missing values:", missing_values)
print("Invalid numerical values:", invalid_values)
print("Duplicate recordings:", duplicate_files)

print("\n========== CATEGORY COUNTS ==========")

for category in sorted(category_counts):
    print(category, ":", category_counts[category])

print("\n========== FOLD COUNTS ==========")

for fold in range(1, 6):
    print(f"Fold {fold}: {fold_counts[fold]}")

# Validate every category in every fold
distribution_valid = all(
    category_counts[category] == 40
    and all(
        category_fold_counts[(category, fold)] == 8
        for fold in range(1, 6)
    )
    for category in category_counts
)


# Final validation conditions
valid = (
    len(records) == 2000
    and len(category_counts) == 50
    and len(columns) == 30
    and len(feature_columns) == 26
    and len(set(filenames)) == 2000
    and all(count == 40 for count in category_counts.values())
    and all(fold_counts[fold] == 400 for fold in range(1, 6))
    and missing_values == 0
    and invalid_values == 0
    and duplicate_files == 0
    and distribution_valid
)

print("\n========================================")

if valid:
    print("SUCCESS: All 50 feature datasets passed validation!")
else:
    print("WARNING: Validation failed. Check the results.")

print("========================================")
