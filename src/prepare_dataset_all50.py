
from pathlib import Path
import csv
from collections import Counter

print("========== PREPARING ALL 50 DATASET ==========")

# Input and output paths
source_file = Path("data/processed/mfcc_features_all50.csv")
output_dir = Path("data/processed/splits_all50")

train_file = output_dir / "train_features_all50.csv"
test_file = output_dir / "test_features_all50.csv"

TEST_FOLD = "5"

# Check whether the input file exists
if not source_file.exists():
    raise FileNotFoundError(f"Dataset not found: {source_file}")

# Read the complete feature dataset
with source_file.open("r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    fieldnames = reader.fieldnames
    rows = list(reader)

if not fieldnames:
    raise ValueError("Dataset has no column headers.")

# Required metadata columns
required_columns = {"filename", "fold", "target", "category"}

if not required_columns.issubset(fieldnames):
    raise ValueError("Dataset is missing required columns.")

# Separate training and testing recordings
train_rows = [
    row for row in rows
    if row["fold"] != TEST_FOLD
]

test_rows = [
    row for row in rows
    if row["fold"] == TEST_FOLD
]

# Count categories in both datasets
train_counts = Counter(row["category"] for row in train_rows)
test_counts = Counter(row["category"] for row in test_rows)

# Check that the split is correct
if len(rows) != 2000:
    raise ValueError("Expected 2000 total recordings.")

if len(train_rows) != 1600 or len(test_rows) != 400:
    raise ValueError("Training/testing split is incorrect.")

if len(train_counts) != 50 or len(test_counts) != 50:
    raise ValueError("Some categories are missing.")

if any(count != 32 for count in train_counts.values()):
    raise ValueError("Each category must have 32 training recordings.")

if any(count != 8 for count in test_counts.values()):
    raise ValueError("Each category must have 8 testing recordings.")

# Check that training and testing files do not overlap
train_filenames = {row["filename"] for row in train_rows}
test_filenames = {row["filename"] for row in test_rows}

if train_filenames.intersection(test_filenames):
    raise ValueError("Data leakage detected: overlapping recordings.")

# Create output directory
output_dir.mkdir(parents=True, exist_ok=True)

# Save training dataset
with train_file.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(train_rows)

# Save testing dataset
with test_file.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(test_rows)

# Display results
print("\n========== SPLIT RESULTS ==========")
print(f"Total recordings: {len(rows)}")
print(f"Training recordings: {len(train_rows)}")
print(f"Testing recordings: {len(test_rows)}")
print(f"Total categories: {len(train_counts)}")
print(f"Features per recording: {len(fieldnames) - 4}")

print("\n========== CATEGORY DISTRIBUTION ==========")
for category in sorted(train_counts):
    print(
        f"{category}: "
        f"Train = {train_counts[category]}, "
        f"Test = {test_counts[category]}"
    )

print("\n========== SAVED FILES ==========")
print(f"Training: {train_file}")
print(f"Testing: {test_file}")

print("\nSUCCESS: Training and testing datasets prepared!")
