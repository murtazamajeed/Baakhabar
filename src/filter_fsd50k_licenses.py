
import csv
from pathlib import Path
from collections import Counter, defaultdict


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data" / "processed" /
    "fsd50k_candidate_license_audit.csv"
)

ESC_METADATA = (
    ROOT / "data" / "raw" /
    "ESC-50-master" / "meta" / "esc50.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed"


TRAIN_OUTPUT = (
    OUTPUT_DIR /
    "fsd50k_cc0_by_dev_train_candidates.csv"
)

VAL_OUTPUT = (
    OUTPUT_DIR /
    "fsd50k_cc0_by_dev_val_candidates.csv"
)

EXCLUDED_OUTPUT = (
    OUTPUT_DIR /
    "fsd50k_excluded_license_candidates.csv"
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR /
    "fsd50k_cc0_by_category_summary.csv"
)


# ==========================================
# 2. ALLOWED LICENSES
# ==========================================

ALLOWED_LICENSES = {
    "http://creativecommons.org/publicdomain/zero/1.0/": "CC0",
    "http://creativecommons.org/licenses/by/3.0/": "CC-BY-3.0",
}


# ==========================================
# 3. LOAD CSV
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

        return list(reader), reader.fieldnames


# ==========================================
# 4. MAIN FILTERING
# ==========================================

def main():

    print("========== FSD50K LICENSE FILTERING ==========")

    rows, fields = load_csv(INPUT_FILE)

    required = {
        "fname",
        "category",
        "split",
        "license",
        "uploader",
        "title"
    }

    if not required.issubset(fields or []):
        raise ValueError(
            f"Missing columns: {required - set(fields or [])}"
        )

    train_rows = []
    val_rows = []
    excluded_rows = []

    license_counts = Counter()
    category_counts = defaultdict(Counter)

    seen_ids = set()

    # ======================================
    # FILTER RECORDINGS
    # ======================================

    for row in rows:

        clip_id = row["fname"].strip()
        category = row["category"].strip()
        split = row["split"].strip().lower()

        license_url = row["license"].strip().lower()

        if not clip_id or not category:
            raise ValueError("Missing recording ID or category.")

        if clip_id in seen_ids:
            raise ValueError(
                f"Duplicate recording ID detected: {clip_id}"
            )

        seen_ids.add(clip_id)

        license_counts[license_url] += 1

        if split not in {"train", "val"}:
            raise ValueError(
                f"Unexpected development split: {split}"
            )

        if license_url not in ALLOWED_LICENSES:

            excluded = dict(row)
            excluded["exclusion_reason"] = "License not selected"

            excluded_rows.append(excluded)
            continue

        selected = dict(row)

        selected["license_group"] = (
            ALLOWED_LICENSES[license_url]
        )

        if split == "train":

            train_rows.append(selected)
            category_counts[category]["train"] += 1

        else:

            val_rows.append(selected)
            category_counts[category]["val"] += 1

    # ======================================
    # 5. CHECK DATA SEPARATION
    # ======================================

    train_ids = {row["fname"] for row in train_rows}
    val_ids = {row["fname"] for row in val_rows}

    overlap = train_ids.intersection(val_ids)

    if overlap:
        raise ValueError(
            f"Training/validation overlap: {len(overlap)}"
        )

    # ======================================
    # 6. LOAD ESC-50 CATEGORIES
    # ======================================

    esc_rows, _ = load_csv(ESC_METADATA)

    categories = sorted({
        row["category"]
        for row in esc_rows
    })

    if len(categories) != 50:
        raise ValueError("Expected 50 ESC-50 categories.")

    # ======================================
    # 7. SAVE FILTERED MANIFESTS
    # ======================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_fields = list(rows[0].keys()) + ["license_group"]

    def save_rows(path, data, fieldnames):

        with open(
            path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
                extrasaction="ignore"
            )

            writer.writeheader()
            writer.writerows(data)

    save_rows(TRAIN_OUTPUT, train_rows, output_fields)
    save_rows(VAL_OUTPUT, val_rows, output_fields)

    excluded_fields = list(rows[0].keys()) + [
        "exclusion_reason"
    ]

    save_rows(
        EXCLUDED_OUTPUT,
        excluded_rows,
        excluded_fields
    )

    # ======================================
    # 8. GENERATE CATEGORY SUMMARY
    # ======================================

    summary_rows = []

    print("\n========== FILTERED CATEGORY COUNTS ==========")

    for category in categories:

        train_count = category_counts[category]["train"]
        val_count = category_counts[category]["val"]

        summary_rows.append({
            "category": category,
            "train_count": train_count,
            "validation_count": val_count,
            "total": train_count + val_count
        })

        print(
            f"{category:<25} "
            f"Train: {train_count:<6} "
            f"Validation: {val_count:<6}"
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
                "category",
                "train_count",
                "validation_count",
                "total"
            ]
        )

        writer.writeheader()
        writer.writerows(summary_rows)

    # ======================================
    # 9. FINAL SUMMARY
    # ======================================

    print("\n========== FINAL RESULTS ==========")

    print("Original candidates:", len(rows))
    print("Selected training recordings:", len(train_rows))
    print("Selected validation recordings:", len(val_rows))
    print("Excluded recordings:", len(excluded_rows))
    print("Training/validation overlap:", len(overlap))

    print("\nSelected license distribution:")

    selected_license_counts = Counter(
        row["license_group"]
        for row in train_rows + val_rows
    )

    for license_name, count in selected_license_counts.items():
        print(f"{license_name}: {count}")

    print("\n========== SAVED FILES ==========")

    print("Training:", TRAIN_OUTPUT)
    print("Validation:", VAL_OUTPUT)
    print("Excluded:", EXCLUDED_OUTPUT)
    print("Category summary:", SUMMARY_OUTPUT)

    print("\nFSD50K LICENSE FILTERING COMPLETED!")


if __name__ == "__main__":
    main()
