import csv
import re
import shutil
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]

AUDIT = ROOT / "outputs/fsd_augmented_v1/misclassified_audio_audit.csv"

OUT = ROOT / "outputs/fsd_augmented_v1/audio_review_samples"

MAX_PAIRS = 10
SAMPLES_PER_PAIR = 2

if not AUDIT.exists():
    raise FileNotFoundError(AUDIT)

OUT.mkdir(parents=True, exist_ok=True)

groups = defaultdict(list)

with AUDIT.open("r", encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):

        if row["audio_status"] != "READABLE":
            continue

        key = (
            row["source_dataset"],
            row["actual_category"],
            row["predicted_category"]
        )

        groups[key].append(row)

manifest = []
summary = []

for dataset in sorted({key[0] for key in groups}):

    dataset_pairs = [
        (key, rows)
        for key, rows in groups.items()
        if key[0] == dataset
    ]

    dataset_pairs.sort(
        key=lambda item: len(item[1]),
        reverse=True
    )

    print(f"\n========== {dataset} ==========")

    for (source, actual, predicted), rows in dataset_pairs[:MAX_PAIRS]:

        safe_pair = re.sub(
            r"[^a-zA-Z0-9_-]",
            "_",
            f"{actual}_TO_{predicted}"
        )

        folder = OUT / source / safe_pair
        folder.mkdir(parents=True, exist_ok=True)

        copied = 0

        for index, row in enumerate(
            rows[:SAMPLES_PER_PAIR],
            start=1
        ):

            audio = Path(row["audio_path"])

            if not audio.is_file():
                print("Missing:", audio)
                continue

            destination = folder / (
                f"{index}_{audio.name}"
            )

            shutil.copy2(audio, destination)

            manifest.append({
                "dataset": source,
                "actual_category": actual,
                "predicted_category": predicted,
                "total_pair_errors": len(rows),
                "sample_number": index,
                "source_id": row["source_id"],
                "review_audio": str(destination),
                "duration": row["duration_seconds"],
            })

            copied += 1

        summary.append({
            "dataset": source,
            "actual": actual,
            "predicted": predicted,
            "total_errors": len(rows),
            "samples_copied": copied,
        })

        print(
            f"{actual} -> {predicted}: "
            f"{len(rows)} errors, {copied} samples copied"
        )

with (OUT / "audio_review_manifest.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(manifest[0].keys()) if manifest else [
            "dataset", "actual_category", "predicted_category",
            "total_pair_errors", "sample_number", "source_id",
            "review_audio", "duration"
        ]
    )

    writer.writeheader()
    writer.writerows(manifest)

with (OUT / "confusion_review_summary.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "dataset", "actual", "predicted",
            "total_errors", "samples_copied"
        ]
    )

    writer.writeheader()
    writer.writerows(summary)

print("\n========== REVIEW PACK COMPLETED ==========")
print("Total review audio files:", len(manifest))
print("Review folder:", OUT)
print("Manifest: audio_review_manifest.csv")
print("Summary: confusion_review_summary.csv")
