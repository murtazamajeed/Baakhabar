import csv
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]

COLLECTION_FILE = (
    ROOT / "data" / "raw" / "FSD50K"
    / "FSD50K.metadata" / "collection"
    / "collection_dev.csv"
)

DEV_FILE = (
    ROOT / "data" / "raw" / "FSD50K"
    / "FSD50K.ground_truth" / "dev.csv"
)

# Only mappings that are reasonably specific.
# We will review the remaining labels separately.
DIRECT_MAPPING = {
    "Toothbrush": "brushing_teeth",
    "Electric_toothbrush": "brushing_teeth",
    "Chainsaw": "chainsaw",
    "Alarm_clock": "clock_alarm",
    "Moo": "cow",
    "Cricket": "crickets",
    "Baby_cry_and_infant_cry": "crying_baby",
    "Helicopter": "helicopter",
    "Crowing_and_cock-a-doodle-doo": "rooster",
    "Pig": "pig",
    "Sheep": "sheep",
    "Snoring": "snoring",
    "Vacuum_cleaner": "vacuum_cleaner",
}

# These are worth inspecting, but are NOT automatically mapped.
REVIEW_LABELS = {
    "Clock",
    "Tick",
    "Tick-tock",
    "Sawing",
    "Chicken_and_rooster",
    "Fire",
    "Door",
    "Knock",
    "Alarm",
    "Crying_and_sobbing",
    "Cattle_and_bovinae",
    "Bleat",
}

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

print("=" * 65)
print("FSD50K COLLECTION MATCH AUDIT")
print("=" * 65)

dev_rows = read_csv(DEV_FILE)
collection_rows = read_csv(COLLECTION_FILE)

# Build recording ID -> official split mapping.
split_by_id = {}

for row in dev_rows:
    fname = row["fname"].strip()
    split_by_id[fname] = row["split"].strip().lower()

# Combine all raw collection labels belonging to each recording.
labels_by_id = defaultdict(set)

for row in collection_rows:
    fname = row["fname"].strip()
    labels = row["labels"].strip()

    for label in labels.split(","):
        label = label.strip()
        if label:
            labels_by_id[fname].add(label)

raw_label_counts = defaultdict(lambda: {"train": 0, "val": 0})
candidate_counts = defaultdict(lambda: {"train": 0, "val": 0})
candidate_ids = defaultdict(list)

ambiguous_count = 0
missing_split_count = 0

for fname, labels in labels_by_id.items():

    split = split_by_id.get(fname)

    if split not in ("train", "val"):
        missing_split_count += 1
        continue

    # Count individual original labels.
    for label in labels:
        raw_label_counts[label][split] += 1

    # Find target classes represented by the original labels.
    matched_targets = {
        DIRECT_MAPPING[label]
        for label in labels
        if label in DIRECT_MAPPING
    }

    # Keep only recordings that map to exactly one target class.
    if len(matched_targets) == 1:
        target = next(iter(matched_targets))
        candidate_counts[target][split] += 1
        candidate_ids[target].append(fname)

    elif len(matched_targets) > 1:
        ambiguous_count += 1

print("\n========== DATASET JOIN CHECK ==========")
print(f"Development CSV recordings: {len(dev_rows)}")
print(f"Collection CSV rows: {len(collection_rows)}")
print(f"Unique collection recordings: {len(labels_by_id)}")
print(f"Recordings without a valid train/val split: {missing_split_count}")
print(f"Recordings mapping to multiple target classes: {ambiguous_count}")

print("\n========== CONFIDENT MAPPING CANDIDATES ==========")
print(f"{'TARGET CATEGORY':<22} {'TRAIN':>8} {'VAL':>8} {'TOTAL':>8}")
print("-" * 50)

for target in sorted(candidate_counts):
    train = candidate_counts[target]["train"]
    val = candidate_counts[target]["val"]
    print(f"{target:<22} {train:>8} {val:>8} {train + val:>8}")

print("\n========== REVIEW-ONLY LABEL COUNTS ==========")
print(f"{'RAW LABEL':<38} {'TRAIN':>8} {'VAL':>8}")
print("-" * 58)

for label in sorted(REVIEW_LABELS):
    counts = raw_label_counts[label]
    total = counts["train"] + counts["val"]

    if total:
        print(
            f"{label:<38} "
            f"{counts['train']:>8} "
            f"{counts['val']:>8}"
        )

print("\n========== OTHER MISSING TARGET CHECK ==========")

for target in [
    "can_opening",
    "crackling_fire",
    "door_wood_creaks",
    "door_wood_knock",
    "drinking_sipping",
    "hand_saw",
    "hen",
    "mouse_click",
    "washing_machine",
    "clock_tick",
]:
    if target in candidate_counts:
        print(f"{target}: mapped candidates found")
    else:
        print(f"{target}: no confident mapping yet")

print("\n========== AUDIT COMPLETED ==========")
