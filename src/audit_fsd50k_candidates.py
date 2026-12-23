
import csv
import json
from pathlib import Path
from collections import Counter


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

FSD_ROOT = ROOT / "data" / "raw" / "FSD50K"

TRAIN_FILE = (
    ROOT / "data" / "processed" /
    "fsd50k_clean_dev_train_candidates.csv"
)

VAL_FILE = (
    ROOT / "data" / "processed" /
    "fsd50k_clean_dev_val_candidates.csv"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed" /
    "fsd50k_candidate_license_audit.csv"
)


# ==========================================
# 2. FIND METADATA FILE
# ==========================================

def find_metadata_file():

    matches = list(
        FSD_ROOT.rglob("dev_clips_info_FSD50K.json")
    )

    if not matches:
        raise FileNotFoundError(
            "dev_clips_info_FSD50K.json was not found."
        )

    if len(matches) > 1:
        raise ValueError(
            f"Multiple metadata files found: {matches}"
        )

    return matches[0]


# ==========================================
# 3. LOAD CANDIDATES
# ==========================================

def load_candidates(file_path):

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    with open(
        file_path,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        required = {
            "fname",
            "category",
            "original_labels",
            "split",
            "freesound_id"
        }

        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f"Missing required columns in {file_path.name}"
            )

        return list(reader)


# ==========================================
# 4. LOAD CLIP METADATA
# ==========================================

def load_metadata(file_path):

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    if not isinstance(metadata, dict):
        raise ValueError(
            "Unexpected FSD50K metadata structure."
        )

    # Some versions may wrap entries inside a clips object.
    if "clips" in metadata and isinstance(metadata["clips"], dict):
        metadata = metadata["clips"]

    return metadata


def find_field(record, keyword):

    for key, value in record.items():

        if keyword.lower() in key.lower():
            return value

    return ""


# ==========================================
# 5. MAIN AUDIT
# ==========================================

def main():

    print("========== FSD50K CANDIDATE AUDIT ==========")

    metadata_path = find_metadata_file()

    train_rows = load_candidates(TRAIN_FILE)
    val_rows = load_candidates(VAL_FILE)

    metadata = load_metadata(metadata_path)

    print("\nMetadata file:", metadata_path)
    print("Metadata entries:", len(metadata))

    print("\n========== SPLIT INTEGRITY ==========")

    train_ids = [row["fname"] for row in train_rows]
    val_ids = [row["fname"] for row in val_rows]

    train_set = set(train_ids)
    val_set = set(val_ids)

    overlap = train_set.intersection(val_set)

    train_duplicates = len(train_ids) - len(train_set)
    val_duplicates = len(val_ids) - len(val_set)

    print("Training candidates:", len(train_rows))
    print("Validation candidates:", len(val_rows))

    print("Training duplicate IDs:", train_duplicates)
    print("Validation duplicate IDs:", val_duplicates)
    print("Training/validation overlap:", len(overlap))

    # ======================================
    # 6. LICENSE AUDIT
    # ======================================

    print("\n========== LICENSE AUDIT ==========")

    license_counts = Counter()
    category_license_counts = {}

    enriched_rows = []
    missing_metadata = 0
    missing_license = 0

    all_candidates = train_rows + val_rows

    for row in all_candidates:

        clip_id = str(row["fname"]).strip()

        clip_info = metadata.get(clip_id)

        if clip_info is None:
            clip_info = metadata.get(str(int(clip_id))) \
                if clip_id.isdigit() else None

        if not isinstance(clip_info, dict):

            missing_metadata += 1

            clip_info = {}

        license_value = find_field(
            clip_info,
            "license"
        )

        title = clip_info.get("title", "")
        uploader = clip_info.get("uploader", "")

        if not license_value:
            missing_license += 1
            license_value = "MISSING"

        license_value = str(license_value).strip()

        license_counts[license_value] += 1

        category = row["category"]

        category_license_counts.setdefault(
            category,
            Counter()
        )[license_value] += 1

        enriched_rows.append({
            "fname": clip_id,
            "category": category,
            "split": row["split"],
            "original_labels": row["original_labels"],
            "license": license_value,
            "title": title,
            "uploader": uploader
        })

    print("Candidates with missing metadata:", missing_metadata)
    print("Candidates with missing license:", missing_license)

    print("\nLicense distribution:")

    for license_name, count in license_counts.most_common():

        print(f"{license_name}: {count}")

    # ======================================
    # 7. SAVE ENRICHED MANIFEST
    # ======================================

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        columns = [
            "fname",
            "category",
            "split",
            "original_labels",
            "license",
            "title",
            "uploader"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(enriched_rows)

    # ======================================
    # 8. FINAL REPORT
    # ======================================

    print("\n========== FINAL AUDIT ==========")

    print("Total candidates:", len(all_candidates))

    print("Training/validation overlap:", len(overlap))

    print("Missing metadata:", missing_metadata)

    print("Missing licenses:", missing_license)

    print("\nSaved license report:")
    print(OUTPUT_FILE)

    if (
        train_duplicates == 0
        and val_duplicates == 0
        and len(overlap) == 0
        and missing_metadata == 0
        and missing_license == 0
    ):

        print("\nSUCCESS: Candidate integrity and license metadata verified!")

    else:

        print("\nWARNING: Review the audit results before downloading audio.")

    print("\nFSD50K CANDIDATE AUDIT COMPLETED!")


if __name__ == "__main__":
    main()
