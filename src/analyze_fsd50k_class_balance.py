import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

file = ROOT / "data" / "processed" / "fsd50k_cc0_by_category_summary.csv"

if not file.exists():
    raise FileNotFoundError(f"Summary file not found: {file}")

# Read the CSV using Python's built-in CSV module.
with open(file, "r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)

    required = {"category", "train_count", "validation_count", "total"}
    available = set(reader.fieldnames or [])
    missing_columns = required - available

    if missing_columns:
        raise ValueError(
            f"Missing CSV columns: {sorted(missing_columns)}\n"
            f"Available columns: {sorted(available)}"
        )

    rows = list(reader)

# Convert counts into integers.
for row in rows:
    for column in ("train_count", "validation_count", "total"):
        row[column] = int(row[column])

active = [row for row in rows if row["total"] > 0]
missing = [row for row in rows if row["total"] == 0]

print("========== FSD50K CLASS DISTRIBUTION ==========")
print("\nTotal categories:", len(rows))
print("Categories represented:", len(active))
print("Categories without recordings:", len(missing))

print("\n========== RECORDINGS PER CATEGORY ==========")
for row in sorted(rows, key=lambda x: x["total"], reverse=True):
    print(
        f'{row["category"]:<22} '
        f'Train: {row["train_count"]:>4}  '
        f'Validation: {row["validation_count"]:>4}  '
        f'Total: {row["total"]:>4}'
    )

print("\n========== DATASET SUMMARY ==========")
print("Training recordings:", sum(r["train_count"] for r in rows))
print("Validation recordings:", sum(r["validation_count"] for r in rows))
print("Total recordings:", sum(r["total"] for r in rows))

print("\n========== CLASS IMBALANCE ==========")
if active:
    largest = max(active, key=lambda x: x["total"])
    smallest = min(active, key=lambda x: x["total"])

    print("Largest category:", largest["category"], largest["total"])
    print("Smallest represented category:", smallest["category"], smallest["total"])

    print(
        "Largest-to-smallest ratio:",
        round(largest["total"] / smallest["total"], 2)
    )

print("\n========== ZERO-RECORDING CATEGORIES ==========")
for row in missing:
    print(row["category"])

print("\nCATEGORY ANALYSIS COMPLETED!")
