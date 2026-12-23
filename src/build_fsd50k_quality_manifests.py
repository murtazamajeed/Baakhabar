
import csv
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data" / "processed"

MANIFEST = PROCESSED / "soundsense_fsd50k_combined_manifest.csv"

DETAILS = PROCESSED / "fsd50k_label_quality_details.csv"

CORE_TRAIN = PROCESSED / "fsd50k_core_pp_train.csv"
CORE_VAL = PROCESSED / "fsd50k_core_pp_val.csv"

REVIEW_TRAIN = PROCESSED / "fsd50k_review_train.csv"
REVIEW_VAL = PROCESSED / "fsd50k_review_val.csv"

SUMMARY = PROCESSED / "fsd50k_rating_tier_summary.csv"

REPORT = ROOT / "outputs" / "fsd50k_quality_manifest_report.txt"


def read_csv(path):

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:

        return list(csv.DictReader(file))


def write_csv(path, rows, columns):

    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    print("========== FSD50K QUALITY MANIFEST BUILDER ==========")

    manifest_rows = read_csv(MANIFEST)
    detail_rows = read_csv(DETAILS)

    # Ensure unique rating records.
    detail_by_id = {}

    for row in detail_rows:

        clip_id = row["clip_id"].strip()

        if clip_id in detail_by_id:
            raise ValueError(
                f"Duplicate quality audit ID: {clip_id}"
            )

        detail_by_id[clip_id] = row

    # Output groups.
    core_train = []
    core_val = []

    review_train = []
    review_val = []

    tier_counts = Counter()
    category_counts = defaultdict(Counter)

    seen_ids = set()
    missing_audits = 0

    for row in manifest_rows:

        clip_id = row["clip_id"].strip()

        if clip_id in seen_ids:
            raise ValueError(
                f"Duplicate recording in manifest: {clip_id}"
            )

        seen_ids.add(clip_id)

        audit = detail_by_id.get(clip_id)

        if audit is None:
            raise ValueError(
                f"Missing rating audit for recording: {clip_id}"
            )

        status = audit["rating_status"]

        if status == "STRONG_PP":
            tier = "CORE_PP"

        elif status in {"STRONG_PNP", "MIXED_PRESENT"}:
            tier = "PRESENT_REVIEW"

        elif status in {"SINGLE_PP", "SINGLE_PNP"}:
            tier = "SINGLE_RATING_REVIEW"

        elif status in {
            "NO_TARGET_RATING",
            "NO_TARGET_LABEL_MATCH",
            "NO_RATING",
        }:
            tier = "UNRATED_REVIEW"

        else:
            tier = "OTHER_REVIEW"

        output_row = dict(row)

        output_row["rating_status"] = status
        output_row["quality_tier"] = tier
        output_row["matching_labels"] = audit["matching_labels"]
        output_row["matched_mids"] = audit["matched_mids"]
        output_row["rating_details"] = audit["rating_details"]

        split = row["split"]

        if split not in {"train", "validation"}:
            raise ValueError(
                f"Unexpected split: {split}"
            )

        tier_counts[tier] += 1
        category_counts[(row["category"], split)][tier] += 1

        if tier == "CORE_PP":

            if split == "train":
                core_train.append(output_row)
            else:
                core_val.append(output_row)

        else:

            if split == "train":
                review_train.append(output_row)
            else:
                review_val.append(output_row)

        if status in {
            "NO_TARGET_RATING",
            "NO_TARGET_LABEL_MATCH",
            "NO_RATING",
        }:
            missing_audits += 1

    # Integrity checks.
    all_groups = [
        core_train,
        core_val,
        review_train,
        review_val,
    ]

    combined_ids = [
        row["clip_id"]
        for group in all_groups
        for row in group
    ]

    if len(combined_ids) != len(set(combined_ids)):
        raise ValueError(
            "Duplicate IDs across quality groups!"
        )

    if set(combined_ids) != seen_ids:
        raise ValueError(
            "Original recordings were lost during classification."
        )

    if len(core_train) + len(review_train) != sum(
        row["split"] == "train" for row in manifest_rows
    ):
        raise ValueError("Training count mismatch.")

    if len(core_val) + len(review_val) != sum(
        row["split"] == "validation" for row in manifest_rows
    ):
        raise ValueError("Validation count mismatch.")

    # Save manifests.
    columns = list(manifest_rows[0].keys()) + [
        "rating_status",
        "quality_tier",
        "matching_labels",
        "matched_mids",
        "rating_details",
    ]

    write_csv(CORE_TRAIN, core_train, columns)
    write_csv(CORE_VAL, core_val, columns)

    write_csv(REVIEW_TRAIN, review_train, columns)
    write_csv(REVIEW_VAL, review_val, columns)

    # Save category and rating-tier summary.
    summary_rows = []

    for (category, split), counts in sorted(
        category_counts.items()
    ):

        summary_rows.append({
            "category": category,
            "split": split,
            "core_pp": counts["CORE_PP"],
            "present_review": counts["PRESENT_REVIEW"],
            "single_rating_review": counts["SINGLE_RATING_REVIEW"],
            "unrated_review": counts["UNRATED_REVIEW"],
            "other_review": counts["OTHER_REVIEW"],
            "total": sum(counts.values()),
        })

    summary_columns = [
        "category",
        "split",
        "core_pp",
        "present_review",
        "single_rating_review",
        "unrated_review",
        "other_review",
        "total",
    ]

    write_csv(SUMMARY, summary_rows, summary_columns)

    # Final report.
    REPORT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report_lines = [
        "SOUNDSENSE AI - FSD50K QUALITY MANIFEST REPORT",
        "==============================================",
        f"Original recordings: {len(manifest_rows)}",
        f"Core PP training: {len(core_train)}",
        f"Core PP validation: {len(core_val)}",
        f"Core PP total: {len(core_train) + len(core_val)}",
        f"Review training: {len(review_train)}",
        f"Review validation: {len(review_val)}",
        f"Review total: {len(review_train) + len(review_val)}",
        "",
        "QUALITY TIER COUNTS",
    ]

    for tier, count in tier_counts.most_common():
        report_lines.append(f"{tier}: {count}")

    report_lines.extend([
        "",
        f"Missing audit records: {missing_audits}",
        "Duplicate IDs: 0",
        "Lost recordings: 0",
        "Integrity: PASS",
        "",
        "OUTPUT FILES",
        str(CORE_TRAIN),
        str(CORE_VAL),
        str(REVIEW_TRAIN),
        str(REVIEW_VAL),
        str(SUMMARY),
    ])

    REPORT.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    print("\n========== QUALITY TIER SUMMARY ==========")

    for tier, count in tier_counts.most_common():
        print(f"{tier:<25}: {count}")

    print("\n========== FINAL RESULTS ==========")

    print("Core PP training:", len(core_train))
    print("Core PP validation:", len(core_val))

    print("Review training:", len(review_train))
    print("Review validation:", len(review_val))

    print("Original recordings:", len(manifest_rows))
    print("Preserved recordings:", len(combined_ids))

    print("\nIntegrity: PASS")

    print("\nQUALITY MANIFEST CREATION COMPLETED!")


if __name__ == "__main__":
    main()
