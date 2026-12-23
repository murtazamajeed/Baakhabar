
import csv
from pathlib import Path
from collections import Counter, defaultdict
import re


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

FSD_ROOT = ROOT / "data" / "raw" / "FSD50K"

GROUND_TRUTH = FSD_ROOT / "FSD50K.ground_truth"

DEV_FILE = GROUND_TRUTH / "dev.csv"
EVAL_FILE = GROUND_TRUTH / "eval.csv"

ESC_FILE = (
    ROOT / "data" / "raw" /
    "ESC-50-master" / "meta" / "esc50.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed"

TRAIN_OUTPUT = (
    OUTPUT_DIR / "fsd50k_clean_dev_train_candidates.csv"
)

VAL_OUTPUT = (
    OUTPUT_DIR / "fsd50k_clean_dev_val_candidates.csv"
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR / "fsd50k_mapping_summary.csv"
)


# ==========================================
# 2. CONSERVATIVE LABEL MAPPING
# ==========================================

LABEL_MAPPING = {

    "Dog": "dog",
    "Bark": "dog",

    "Cat": "cat",
    "Meow": "cat",

    "Crow": "crow",

    "Bird_vocalization_and_bird_call_and_bird_song":
        "chirping_birds",

    "Chirp_and_tweet": "chirping_birds",

    "Frog": "frog",

    "Cricket": "crickets",
    "Insect": "insects",

    "Breathing": "breathing",
    "Cough": "coughing",
    "Sneeze": "sneezing",

    "Clapping": "clapping",
    "Applause": "clapping",

    "Laughter": "laughing",
    "Giggle": "laughing",
    "Chuckle_and_chortle": "laughing",

    "Walk_and_footsteps": "footsteps",

    "Computer_keyboard": "keyboard_typing",
    "Typing": "keyboard_typing",

    "Fireworks": "fireworks",
    "Rain": "rain",

    "Waves_and_surf": "sea_waves",
    "Ocean": "sea_waves",

    "Siren": "siren",
    "Thunderstorm": "thunderstorm",
    "Train": "train",

    "Vehicle_horn_and_car_horn_and_honking":
        "car_horn",

    "Fixed-wing_aircraft_and_airplane": "airplane",

    "Engine": "engine",
    "Toilet_flush": "toilet_flush",
    "Shatter": "glass_breaking",
    "Pour": "pouring_water",
    "Drip": "water_drops",
    "Wind": "wind",
    "Church_bell": "church_bells",
}


# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def load_csv(path):

    if not path.exists():
        raise FileNotFoundError(path)

    with open(
        path,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        return list(reader)


def normalize_labels(value):

    return {
        label.strip()
        for label in value.split(",")
        if label.strip()
    }


def extract_esc50_ids(rows):

    ids = set()

    for row in rows:

        filename = row["filename"]

        match = re.match(
            r"^\d+-(\d+)-[A-Za-z]-\d+\.wav$",
            filename
        )

        if not match:
            raise ValueError(
                f"Unable to identify source ID: {filename}"
            )

        ids.add(match.group(1))

    return ids


def inspect_clip(row, esc_ids):

    clip_id = row["fname"].strip()

    labels = normalize_labels(row["labels"])

    # Exclude all source IDs present in ESC-50.
    if clip_id in esc_ids:

        return {
            "status": "overlap",
            "category": "",
            "labels": labels
        }

    # Map only explicitly approved labels.
    categories = {
        LABEL_MAPPING[label]
        for label in labels
        if label in LABEL_MAPPING
    }

    # No matching category.
    if len(categories) == 0:

        return {
            "status": "unmatched",
            "category": "",
            "labels": labels
        }

    # Multiple different target categories.
    if len(categories) > 1:

        return {
            "status": "ambiguous",
            "category": "",
            "labels": labels
        }

    # Exactly one target category.
    return {
        "status": "matched",
        "category": next(iter(categories)),
        "labels": labels
    }


# ==========================================
# 4. MAIN ANALYSIS
# ==========================================

def main():

    print("========== FSD50K CATEGORY MAPPING ==========")

    dev_rows = load_csv(DEV_FILE)
    eval_rows = load_csv(EVAL_FILE)
    esc_rows = load_csv(ESC_FILE)

    # Check the official development split.
    dev_split_counts = Counter(
        row["split"].strip().lower()
        for row in dev_rows
    )

    if set(dev_split_counts) != {"train", "val"}:
        raise ValueError(
            f"Unexpected development splits: {dev_split_counts}"
        )

    # Get all ESC-50 source IDs.
    esc_ids = extract_esc50_ids(esc_rows)

    print("\n========== SOURCE DATA ==========")

    print("FSD50K development recordings:", len(dev_rows))
    print("FSD50K training recordings:", dev_split_counts["train"])
    print("FSD50K validation recordings:", dev_split_counts["val"])
    print("FSD50K evaluation recordings:", len(eval_rows))
    print("ESC-50 recordings:", len(esc_rows))
    print("Unique ESC-50 source IDs:", len(esc_ids))

    # Prepare counters.
    counts = defaultdict(Counter)

    train_candidates = []
    val_candidates = []

    # ======================================
    # 5. PROCESS DEVELOPMENT DATA
    # ======================================

    for row in dev_rows:

        split = row["split"].strip().lower()

        result = inspect_clip(row, esc_ids)

        counts[result["status"]][split] += 1

        if result["status"] != "matched":
            continue

        candidate = {
            "fname": row["fname"],
            "category": result["category"],
            "original_labels": row["labels"],
            "split": split,
            "freesound_id": row["fname"]
        }

        if split == "train":
            train_candidates.append(candidate)

        elif split == "val":
            val_candidates.append(candidate)

    # ======================================
    # 6. PROCESS FSD50K EVALUATION DATA
    # ======================================

    for row in eval_rows:

        result = inspect_clip(row, esc_ids)

        counts[result["status"]]["eval"] += 1

    # ======================================
    # 7. CATEGORY COUNTS
    # ======================================

    esc_categories = sorted({
        row["category"]
        for row in esc_rows
    })

    print("\n========== CLEAN CATEGORY COUNTS ==========")

    summary_rows = []

    for category in esc_categories:

        train_count = sum(
            item["category"] == category
            for item in train_candidates
        )

        val_count = sum(
            item["category"] == category
            for item in val_candidates
        )

        summary_rows.append({
            "esc50_category": category,
            "dev_train_candidates": train_count,
            "dev_validation_candidates": val_count
        })

        print(
            f"{category:<25} "
            f"Train: {train_count:<6} "
            f"Validation: {val_count}"
        )

    # ======================================
    # 8. FILTER SUMMARY
    # ======================================

    print("\n========== FILTERING RESULTS ==========")

    print("Overlapping development clips:",
          sum(counts["overlap"].values()))

    print("Ambiguous development clips:",
          sum(counts["ambiguous"].values()))

    print("Unmatched development clips:",
          sum(counts["unmatched"].values()))

    print("Clean development training candidates:",
          len(train_candidates))

    print("Clean development validation candidates:",
          len(val_candidates))

    print("FSD50K evaluation candidates:",
          counts["matched"]["eval"])

    # ======================================
    # 9. SAVE REPORTS
    # ======================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    def save_candidates(path, candidates):

        with open(
            path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            fieldnames = [
                "fname",
                "category",
                "original_labels",
                "split",
                "freesound_id"
            ]

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(candidates)

    save_candidates(
        TRAIN_OUTPUT,
        train_candidates
    )

    save_candidates(
        VAL_OUTPUT,
        val_candidates
    )

    with open(
        SUMMARY_OUTPUT,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "esc50_category",
                "dev_train_candidates",
                "dev_validation_candidates"
            ]
        )

        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n========== SAVED FILES ==========")

    print("Training candidates:", TRAIN_OUTPUT)
    print("Validation candidates:", VAL_OUTPUT)
    print("Category summary:", SUMMARY_OUTPUT)

    print("\nFSD50K CATEGORY MAPPING COMPLETED!")


if __name__ == "__main__":
    main()
