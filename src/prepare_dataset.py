
import csv
from pathlib import Path
from collections import Counter

# Project paths
project_root = Path(__file__).resolve().parents[1]

features_path = (
    project_root / "data" / "processed" /
    "mfcc_features.csv"
)

split_folder = (
    project_root / "data" / "processed" / "splits"
)

split_folder.mkdir(parents=True, exist_ok=True)

# Read the extracted feature dataset
with open(features_path, newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    columns = reader.fieldnames
    records = list(reader)

# Divide data using original ESC-50 folds
train_records = []
test_records = []

for record in records:

    fold = int(record["fold"])

    if fold in [1, 2, 3, 4]:
        train_records.append(record)

    elif fold == 5:
        test_records.append(record)

    else:
        raise ValueError(f"Unexpected fold: {fold}")


# Validate total recordings
if len(records) != 320:
    raise ValueError("Expected 320 recordings.")

if len(train_records) != 256:
    raise ValueError("Expected 256 training recordings.")

if len(test_records) != 64:
    raise ValueError("Expected 64 testing recordings.")


# Check category distribution
train_counts = Counter(
    row["category"] for row in train_records
)

test_counts = Counter(
    row["category"] for row in test_records
)

categories = sorted(set(train_counts) | set(test_counts))

for category in categories:

    if train_counts[category] != 32:
        raise ValueError(
            f"Incorrect training count for {category}"
        )

    if test_counts[category] != 8:
        raise ValueError(
            f"Incorrect testing count for {category}"
        )


# Check that filenames do not overlap
train_files = {
    row["filename"] for row in train_records
}

test_files = {
    row["filename"] for row in test_records
}

if train_files.intersection(test_files):
    raise ValueError("Training and testing files overlap!")


# Save separate CSV files
def save_dataset(file_path, dataset):

    with open(file_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)

        writer.writeheader()
        writer.writerows(dataset)


save_dataset(
    split_folder / "train_features.csv",
    train_records
)

save_dataset(
    split_folder / "test_features.csv",
    test_records
)


# Display results
print("========== DATASET SPLIT ==========")

print("Total recordings:", len(records))
print("Training recordings:", len(train_records))
print("Testing recordings:", len(test_records))

print("\nTraining category counts:")
for category in categories:
    print(category, ":", train_counts[category])

print("\nTesting category counts:")
for category in categories:
    print(category, ":", test_counts[category])

print("\nTraining and testing files do not overlap.")

print("\nSaved files:")
print("Training:", split_folder / "train_features.csv")
print("Testing:", split_folder / "test_features.csv")

print("\nSUCCESS: Dataset preparation completed!")
