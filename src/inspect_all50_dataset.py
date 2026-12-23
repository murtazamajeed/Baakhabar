
import csv
from collections import Counter, defaultdict
from pathlib import Path

# Dataset location
ROOT = Path(__file__).resolve().parents[1]

METADATA = (
    ROOT / "data" / "raw" /
    "ESC-50-master" / "meta" / "esc50.csv"
)

# Read complete metadata
with open(METADATA, newline="", encoding="utf-8") as file:
    records = list(csv.DictReader(file))

# Count categories and folds
category_counts = Counter()
fold_distribution = defaultdict(Counter)
fold_totals = Counter()

for row in records:
    category = row["category"]
    fold = int(row["fold"])

    category_counts[category] += 1
    fold_distribution[category][fold] += 1
    fold_totals[fold] += 1

# Display dataset information
print("========== COMPLETE ESC-50 DATASET ==========")

print("Total recordings:", len(records))
print("Total categories:", len(category_counts))
print("Unique audio files:", len(set(
    row["filename"] for row in records
)))

print("\n========== CATEGORY COUNTS ==========")

for category in sorted(category_counts):
    print(category, ":", category_counts[category])

print("\n========== FOLD DISTRIBUTION ==========")

print("Category          F1  F2  F3  F4  F5")

for category in sorted(category_counts):
    counts = fold_distribution[category]

    print(
        f"{category:<18}",
        *(f"{counts[fold]:<4}" for fold in range(1, 6))
    )

print("\n========== TOTAL PER FOLD ==========")

for fold in range(1, 6):
    print(f"Fold {fold}: {fold_totals[fold]} recordings")

# Validate complete dataset
valid = (
    len(records) == 2000
    and len(category_counts) == 50
    and len(set(row["filename"] for row in records)) == 2000
    and all(count == 40 for count in category_counts.values())
    and all(fold_totals[fold] == 400 for fold in range(1, 6))
    and all(
        fold_distribution[category][fold] == 8
        for category in category_counts
        for fold in range(1, 6)
    )
)

print("\n========================================")

if valid:
    print("SUCCESS: All 50 categories verified!")
else:
    print("WARNING: Dataset verification needs investigation.")

print("========================================")
