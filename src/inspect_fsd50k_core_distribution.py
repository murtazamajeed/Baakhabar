
import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(parents=True, exist_ok=True)

CATEGORIES = [
    "dog", "rooster", "pig", "cow", "frog", "cat", "hen",
    "insects", "sheep", "crow", "rain", "sea_waves",
    "crackling_fire", "crickets", "chirping_birds",
    "water_drops", "wind", "pouring_water", "toilet_flush",
    "thunderstorm", "crying_baby", "sneezing", "clapping",
    "breathing", "coughing", "footsteps", "laughing",
    "brushing_teeth", "snoring", "drinking_sipping",
    "door_wood_knock", "mouse_click", "keyboard_typing",
    "door_wood_creaks", "can_opening", "washing_machine",
    "vacuum_cleaner", "clock_alarm", "clock_tick",
    "glass_breaking", "helicopter", "chainsaw", "siren",
    "car_horn", "engine", "train", "church_bells",
    "airplane", "fireworks", "hand_saw"
]


def count_categories(filename):
    path = PROCESSED / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing manifest: {path}")

    counts = Counter()

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames or "category" not in reader.fieldnames:
            raise ValueError(f"'category' column missing in {filename}")

        for row in reader:
            category = row["category"].strip()
            counts[category] += 1

    return counts


print("=" * 65)
print("SOUNDSENSE AI - FSD50K CORE CLASS DISTRIBUTION AUDIT")
print("=" * 65)

core_train = count_categories("fsd50k_core_pp_train.csv")
core_val = count_categories("fsd50k_core_pp_val.csv")
review_train = count_categories("fsd50k_review_train.csv")
review_val = count_categories("fsd50k_review_val.csv")

rows = []

for category in CATEGORIES:
    train_count = core_train[category]
    val_count = core_val[category]
    review_train_count = review_train[category]
    review_val_count = review_val[category]

    rows.append({
        "category": category,
        "core_train": train_count,
        "core_validation": val_count,
        "core_total": train_count + val_count,
        "review_train": review_train_count,
        "review_validation": review_val_count,
        "review_total": review_train_count + review_val_count,
    })

report_path = PROCESSED / "fsd50k_core_class_distribution.csv"

with report_path.open("w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nCATEGORY DISTRIBUTION")
print("-" * 65)
print(
    f"{'CATEGORY':<22}"
    f"{'CORE TRAIN':>12}"
    f"{'CORE VAL':>10}"
    f"{'CORE TOTAL':>12}"
    f"{'REVIEW':>9}"
)
print("-" * 65)

for row in rows:
    print(
        f"{row['category']:<22}"
        f"{row['core_train']:>12}"
        f"{row['core_validation']:>10}"
        f"{row['core_total']:>12}"
        f"{row['review_total']:>9}"
    )

total_train = sum(core_train.values())
total_val = sum(core_val.values())
total_review = sum(review_train.values()) + sum(review_val.values())

missing_core = [r["category"] for r in rows if r["core_total"] == 0]
small_core = [
    r["category"] for r in rows
    if 0 < r["core_total"] < 20
]
weak_validation = [
    r["category"] for r in rows
    if 0 < r["core_validation"] < 5
]

print("\nTOTALS")
print("-" * 65)
print(f"Core training recordings      : {total_train}")
print(f"Core validation recordings    : {total_val}")
print(f"Review recordings              : {total_review}")
print(f"Categories audited             : {len(CATEGORIES)}")
print(f"Categories with CORE_PP data   : {len(CATEGORIES) - len(missing_core)}")

print("\nCATEGORIES WITHOUT CORE_PP DATA")
print(missing_core if missing_core else "None")

print("\nCATEGORIES WITH FEWER THAN 20 CORE_PP RECORDINGS")
print(small_core if small_core else "None")

print("\nCATEGORIES WITH FEWER THAN 5 CORE VALIDATION RECORDINGS")
print(weak_validation if weak_validation else "None")

print("\nCSV REPORT SAVED:")
print(report_path)

print("\nDISTRIBUTION AUDIT COMPLETED!")
