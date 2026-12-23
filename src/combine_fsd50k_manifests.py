import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data" / "processed"
AUDIO_ROOT = ROOT / "data" / "raw" / "FSD50K" / "audio_selected"

OUTPUT_TRAIN = PROCESSED / "soundsense_fsd50k_train_manifest.csv"
OUTPUT_VAL = PROCESSED / "soundsense_fsd50k_val_manifest.csv"
OUTPUT_ALL = PROCESSED / "soundsense_fsd50k_combined_manifest.csv"
OUTPUT_SUMMARY = PROCESSED / "soundsense_fsd50k_category_summary.csv"
OUTPUT_REPORT = ROOT / "outputs" / "soundsense_fsd50k_manifest_report.txt"

COLUMNS = [
    "clip_id",
    "fname",
    "category",
    "original_labels",
    "split",
    "license",
    "license_group",
    "title",
    "uploader",
    "source_dataset",
    "source_manifest",
    "audio_path",
]


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def get_filename(row):
    value = (
        row.get("fname")
        or row.get("filename")
        or row.get("file_name")
        or row.get("freesound_id")
        or row.get("id")
    )

    if not value:
        raise ValueError("Could not identify filename in manifest row.")

    filename = Path(str(value).strip()).name

    if not filename.lower().endswith(".wav"):
        filename += ".wav"

    return filename


def find_audio(audio_folder, filename):
    direct_paths = [
        audio_folder / "FSD50K.dev_audio" / filename,
        audio_folder / filename,
    ]

    for path in direct_paths:
        if path.is_file():
            return path

    matches = list(audio_folder.rglob(filename))

    if len(matches) == 1:
        return matches[0]

    return None


def load_group(manifest_name, audio_folder_name, split, source_name):
    manifest_path = PROCESSED / manifest_name
    audio_folder = AUDIO_ROOT / audio_folder_name

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest missing: {manifest_path}")

    if not audio_folder.is_dir():
        raise FileNotFoundError(f"Audio folder missing: {audio_folder}")

    source_rows = read_csv(manifest_path)
    output_rows = []

    for row in source_rows:
        filename = get_filename(row)
        clip_id = Path(filename).stem

        audio_path = find_audio(audio_folder, filename)

        if audio_path is None:
            raise FileNotFoundError(
                f"Audio not found or ambiguous: {filename} "
                f"in {audio_folder}"
            )

        category = (
            row.get("category")
            or row.get("target_category")
            or ""
        ).strip()

        if not category:
            raise ValueError(f"Missing category for {filename}")

        output_rows.append({
            "clip_id": clip_id,
            "fname": filename,
            "category": category,
            "original_labels": row.get("original_labels", ""),
            "split": split,
            "license": row.get("license", ""),
            "license_group": row.get("license_group", ""),
            "title": row.get("title", ""),
            "uploader": row.get("uploader", ""),
            "source_dataset": source_name,
            "source_manifest": manifest_name,
            "audio_path": audio_path.relative_to(ROOT).as_posix(),
        })

    print(f"{manifest_name}: {len(output_rows)} records verified")
    return output_rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    print("========== COMBINING FSD50K MANIFESTS ==========")

    train_rows = []
    train_rows += load_group(
        "fsd50k_cc0_by_dev_train_candidates.csv",
        "dev_train",
        "train",
        "FSD50K main mapping",
    )
    train_rows += load_group(
        "fsd50k_collection_extra_train.csv",
        "collection_extra_train",
        "train",
        "FSD50K Collection Format supplement",
    )

    val_rows = []
    val_rows += load_group(
        "fsd50k_cc0_by_dev_val_candidates.csv",
        "dev_val",
        "validation",
        "FSD50K main mapping",
    )
    val_rows += load_group(
        "fsd50k_collection_extra_val.csv",
        "collection_extra_val",
        "validation",
        "FSD50K Collection Format supplement",
    )

    all_rows = train_rows + val_rows

    train_ids = [r["clip_id"] for r in train_rows]
    val_ids = [r["clip_id"] for r in val_rows]
    all_ids = [r["clip_id"] for r in all_rows]

    duplicate_train = len(train_ids) - len(set(train_ids))
    duplicate_val = len(val_ids) - len(set(val_ids))
    duplicate_all = len(all_ids) - len(set(all_ids))

    overlap = set(train_ids) & set(val_ids)

    print("\n========== FINAL COUNTS ==========")
    print(f"Training recordings:   {len(train_rows)}")
    print(f"Validation recordings: {len(val_rows)}")
    print(f"Total recordings:      {len(all_rows)}")

    print("\n========== INTEGRITY CHECK ==========")
    print(f"Duplicate train IDs: {duplicate_train}")
    print(f"Duplicate validation IDs: {duplicate_val}")
    print(f"Duplicate IDs overall: {duplicate_all}")
    print(f"Train-validation overlap: {len(overlap)}")

    if (
        len(train_rows) != 6383
        or len(val_rows) != 771
        or duplicate_all != 0
        or overlap
    ):
        raise RuntimeError(
            "Manifest integrity check failed. "
            "No final manifests were written."
        )

    # Category counts
    summary_rows = []
    report_lines = []

    for split_name, rows in [
        ("train", train_rows),
        ("validation", val_rows),
    ]:
        counts = Counter(r["category"] for r in rows)

        report_lines.append(f"\n{split_name.upper()} CATEGORY DISTRIBUTION")

        for category, count in sorted(counts.items()):
            print(f"{split_name:12} {category:25} {count}")
            report_lines.append(f"{category}: {count}")

            summary_rows.append({
                "split": split_name,
                "category": category,
                "recordings": count,
            })

    # Write final manifests
    write_csv(OUTPUT_TRAIN, train_rows)
    write_csv(OUTPUT_VAL, val_rows)
    write_csv(OUTPUT_ALL, all_rows)

    with OUTPUT_SUMMARY.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "category", "recordings"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)

    report = [
        "SOUNDSENSE AI - FSD50K MANIFEST REPORT",
        "======================================",
        f"Training: {len(train_rows)}",
        f"Validation: {len(val_rows)}",
        f"Total: {len(all_rows)}",
        f"Duplicate IDs overall: {duplicate_all}",
        f"Train-validation overlap: {len(overlap)}",
        "Integrity result: PASS",
    ] + report_lines

    OUTPUT_REPORT.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n========== FINAL RESULT ==========")
    print("Manifest integrity: PASS")
    print(f"Train manifest: {OUTPUT_TRAIN}")
    print(f"Validation manifest: {OUTPUT_VAL}")
    print(f"Combined manifest: {OUTPUT_ALL}")
    print(f"Category summary: {OUTPUT_SUMMARY}")
    print(f"Report: {OUTPUT_REPORT}")


if __name__ == "__main__":
    main()