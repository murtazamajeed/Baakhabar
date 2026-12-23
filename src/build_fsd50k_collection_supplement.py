
import csv
import json
import re
from pathlib import Path
from collections import defaultdict, Counter


ROOT = Path(__file__).resolve().parents[1]

FSD = ROOT / "data" / "raw" / "FSD50K"

COLLECTION_FILE = (
    FSD / "FSD50K.metadata" /
    "collection" / "collection_dev.csv"
)

DEV_FILE = (
    FSD / "FSD50K.ground_truth" / "dev.csv"
)

METADATA_FILE = (
    FSD / "FSD50K.metadata" /
    "dev_clips_info_FSD50K.json"
)

ESC_FILE = (
    ROOT / "data" / "raw" /
    "ESC-50-master" / "meta" / "esc50.csv"
)

PROCESSED = ROOT / "data" / "processed"

OLD_TRAIN = PROCESSED / "fsd50k_cc0_by_dev_train_candidates.csv"
OLD_VAL = PROCESSED / "fsd50k_cc0_by_dev_val_candidates.csv"

OUTPUT_TRAIN = PROCESSED / "fsd50k_collection_extra_train.csv"
OUTPUT_VAL = PROCESSED / "fsd50k_collection_extra_val.csv"
OUTPUT_SUMMARY = PROCESSED / "fsd50k_collection_extra_summary.csv"


# Original collection label -> ESC-50 target category
MAPPING = {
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

ALLOWED_LICENSES = {
    "http://creativecommons.org/publicdomain/zero/1.0/": "CC0",
    "http://creativecommons.org/licenses/by/3.0/": "CC-BY-3.0",
}


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file))


def find_field(record, keyword):
    for key, value in record.items():
        if keyword.lower() in key.lower():
            return value
    return ""


def main():

    print("========== FSD50K COLLECTION SUPPLEMENT ==========")

    # Check all required files
    for path in [
        COLLECTION_FILE,
        DEV_FILE,
        METADATA_FILE,
        ESC_FILE,
        OLD_TRAIN,
        OLD_VAL,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    collection = read_csv(COLLECTION_FILE)
    dev_rows = read_csv(DEV_FILE)
    esc_rows = read_csv(ESC_FILE)
    old_train = read_csv(OLD_TRAIN)
    old_val = read_csv(OLD_VAL)

    with METADATA_FILE.open("r", encoding="utf-8") as file:
        clip_metadata = json.load(file)

    if "clips" in clip_metadata and isinstance(
        clip_metadata["clips"], dict
    ):
        clip_metadata = clip_metadata["clips"]

    # 1. Original official split mapping
    split_by_id = {}

    for row in dev_rows:
        split_by_id[row["fname"].strip()] = row["split"].strip().lower()

    # 2. Existing candidate IDs
    existing_ids = {
        str(row["fname"]).strip()
        for row in old_train + old_val
    }

    # 3. ESC-50 Freesound IDs
    esc_ids = set()

    for row in esc_rows:
        match = re.match(
            r"^\d+-(\d+)-[A-Za-z]-\d+\.wav$",
            row["filename"],
            re.IGNORECASE
        )

        if not match:
            raise ValueError(
                f"Cannot extract ESC-50 source ID: {row['filename']}"
            )

        esc_ids.add(match.group(1))

    # 4. Group original collection labels by clip
    labels_by_id = defaultdict(set)

    for row in collection:

        clip_id = row["fname"].strip()

        for label in row["labels"].split(","):
            label = label.strip()

            if label:
                labels_by_id[clip_id].add(label)

    train_candidates = []
    val_candidates = []

    rejected = Counter()
    category_counts = defaultdict(Counter)

    print("\nUnique collection recordings:", len(labels_by_id))

    # 5. Check each recording
    for clip_id, labels in labels_by_id.items():

        split = split_by_id.get(clip_id)

        if split not in {"train", "val"}:
            rejected["missing_split"] += 1
            continue

        if clip_id in esc_ids:
            rejected["esc50_overlap"] += 1
            continue

        if clip_id in existing_ids:
            rejected["already_selected"] += 1
            continue

        # Map matching labels to target classes
        matched_targets = {
            MAPPING[label]
            for label in labels
            if label in MAPPING
        }

        if len(matched_targets) == 0:
            rejected["unmatched"] += 1
            continue

        if len(matched_targets) > 1:
            rejected["ambiguous"] += 1
            continue

        category = next(iter(matched_targets))

        # Check individual recording metadata
        metadata = clip_metadata.get(clip_id)

        if not isinstance(metadata, dict):
            rejected["missing_metadata"] += 1
            continue

        license_url = str(
            find_field(metadata, "license")
        ).strip().lower()

        if license_url not in ALLOWED_LICENSES:
            rejected["license_restricted"] += 1
            continue

        candidate = {
            "fname": clip_id,
            "category": category,
            "original_labels": ",".join(sorted(labels)),
            "split": split,
            "license": license_url,
            "license_group": ALLOWED_LICENSES[license_url],
            "title": metadata.get("title", ""),
            "uploader": metadata.get("uploader", ""),
        }

        if split == "train":
            train_candidates.append(candidate)
        else:
            val_candidates.append(candidate)

        category_counts[category][split] += 1

    # 6. Final overlap check
    train_ids = {row["fname"] for row in train_candidates}
    val_ids = {row["fname"] for row in val_candidates}

    if train_ids.intersection(val_ids):
        raise ValueError("Training/validation overlap detected!")

    if train_ids.intersection(existing_ids):
        raise ValueError("Duplicate with previous training candidates!")

    if val_ids.intersection(existing_ids):
        raise ValueError("Duplicate with previous candidates!")

    if train_ids.intersection(esc_ids) or val_ids.intersection(esc_ids):
        raise ValueError("ESC-50 source overlap detected!")

    # 7. Save manifests
    PROCESSED.mkdir(parents=True, exist_ok=True)

    columns = [
        "fname",
        "category",
        "original_labels",
        "split",
        "license",
        "license_group",
        "title",
        "uploader",
    ]

    def save_manifest(path, rows):
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    save_manifest(OUTPUT_TRAIN, train_candidates)
    save_manifest(OUTPUT_VAL, val_candidates)

    # 8. Category summary
    summary = []

    print("\n========== NEW CATEGORY COUNTS ==========")

    for category in sorted(MAPPING.values()):

        train_count = category_counts[category]["train"]
        val_count = category_counts[category]["val"]

        summary.append({
            "category": category,
            "train_count": train_count,
            "validation_count": val_count,
            "total": train_count + val_count,
        })

        print(
            f"{category:<22} "
            f"Train: {train_count:<5} "
            f"Validation: {val_count:<5} "
            f"Total: {train_count + val_count}"
        )

    with OUTPUT_SUMMARY.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "category",
                "train_count",
                "validation_count",
                "total",
            ],
        )
        writer.writeheader()
        writer.writerows(summary)

    # 9. Final report
    print("\n========== FINAL SUPPLEMENT RESULTS ==========")

    print("New training recordings:", len(train_candidates))
    print("New validation recordings:", len(val_candidates))
    print(
        "Total new recordings:",
        len(train_candidates) + len(val_candidates)
    )

    print("\nRejected candidates:")

    for reason, count in rejected.most_common():
        print(f"{reason}: {count}")

    print("\nSaved files:")
    print(OUTPUT_TRAIN)
    print(OUTPUT_VAL)
    print(OUTPUT_SUMMARY)

    print("\nSUCCESS: Collection supplement manifests generated!")


if __name__ == "__main__":
    main()
