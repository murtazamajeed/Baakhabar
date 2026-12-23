
import csv
import math
from pathlib import Path
from collections import Counter, defaultdict

# Project paths
ROOT = Path(__file__).resolve().parents[1]

FEATURE_FILE = (
    ROOT / "data" / "processed" /
    "enhanced_temporal_features_all50.csv"
)

# Expected metadata
metadata_columns = [
    "filename",
    "fold",
    "target",
    "category"
]

# Generate expected feature columns
feature_columns = []

for segment in range(1, 4):

    # 13 MFCC means and 13 standard deviations
    for coefficient in range(1, 14):

        feature_columns.append(
            f"segment_{segment}_mfcc_{coefficient}_mean"
        )

        feature_columns.append(
            f"segment_{segment}_mfcc_{coefficient}_std"
        )

    # Five additional features
    feature_columns.extend([
        f"segment_{segment}_spectral_centroid",
        f"segment_{segment}_spectral_bandwidth",
        f"segment_{segment}_spectral_rolloff",
        f"segment_{segment}_zero_crossing_rate",
        f"segment_{segment}_rms_energy"
    ])

expected_columns = metadata_columns + feature_columns

# Read dataset
if not FEATURE_FILE.exists():
    raise FileNotFoundError(FEATURE_FILE)

with open(
    FEATURE_FILE,
    "r",
    newline="",
    encoding="utf-8"
) as file:

    reader = csv.DictReader(file)

    actual_columns = reader.fieldnames
    records = list(reader)

# Validation counters
category_counts = Counter()
fold_counts = Counter()
category_fold_counts = defaultdict(Counter)

filenames = []
category_targets = defaultdict(set)

missing_values = 0
invalid_values = 0
invalid_metadata = 0

# Validate each recording
for row in records:

    filename = row["filename"]
    category = row["category"]

    filenames.append(filename)

    try:
        fold = int(row["fold"])
        target = int(row["target"])

        if fold not in range(1, 6):
            invalid_metadata += 1

        if target not in range(50):
            invalid_metadata += 1

        category_targets[category].add(target)

        category_counts[category] += 1
        fold_counts[fold] += 1
        category_fold_counts[category][fold] += 1

    except (ValueError, TypeError):
        invalid_metadata += 1

    # Validate all numerical features
    for column in feature_columns:

        value = row[column]

        if not value or not value.strip():
            missing_values += 1
            continue

        try:
            number = float(value)

            if not math.isfinite(number):
                invalid_values += 1

        except ValueError:
            invalid_values += 1

# Check duplicate recordings
duplicate_files = (
    len(filenames) - len(set(filenames))
)

# Check class and fold distribution
distribution_valid = all(
    category_counts[category] == 40
    and all(
        category_fold_counts[category][fold] == 8
        for fold in range(1, 6)
    )
    for category in category_counts
)

# Check unique target-to-category mapping
targets_valid = (
    len(category_targets) == 50
    and all(
        len(targets) == 1
        for targets in category_targets.values()
    )
    and len({
        next(iter(targets))
        for targets in category_targets.values()
        if targets
    }) == 50
)

# Check column structure
columns_valid = actual_columns == expected_columns

# Display validation results
print("========== ENHANCED TEMPORAL VALIDATION ==========")

print("Total recordings:", len(records))
print("Total categories:", len(category_counts))
print("Unique recordings:", len(set(filenames)))
print("Temporal segments:", 3)
print("MFCC features:", 78)
print("Additional features:", 15)
print("Total features per recording:", len(feature_columns))
print("Total columns:", len(actual_columns))

print("\n========== DATA QUALITY ==========")

print("Missing values:", missing_values)
print("Invalid numerical values:", invalid_values)
print("Invalid metadata values:", invalid_metadata)
print("Duplicate recordings:", duplicate_files)
print("Column structure correct:", columns_valid)

print("\n========== CATEGORY DISTRIBUTION ==========")

for category in sorted(category_counts):
    print(category, ":", category_counts[category])

print("\n========== FOLD DISTRIBUTION ==========")

for fold in range(1, 6):
    print(f"Fold {fold}: {fold_counts[fold]} recordings")

print("\n========================================")

valid = (
    len(records) == 2000
    and len(category_counts) == 50
    and len(set(filenames)) == 2000
    and len(feature_columns) == 93
    and columns_valid
    and all(count == 40 for count in category_counts.values())
    and all(fold_counts[fold] == 400 for fold in range(1, 6))
    and distribution_valid
    and targets_valid
    and missing_values == 0
    and invalid_values == 0
    and invalid_metadata == 0
    and duplicate_files == 0
)

if valid:
    print("SUCCESS: Enhanced feature dataset passed all checks!")
else:
    print("WARNING: Enhanced feature validation failed.")

print("========================================")
