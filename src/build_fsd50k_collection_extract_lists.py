import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

jobs = [
    (
        "fsd50k_collection_extra_train.csv",
        "fsd50k_collection_extra_train_extract_list.txt",
        351,
    ),
    (
        "fsd50k_collection_extra_val.csv",
        "fsd50k_collection_extra_val_extract_list.txt",
        33,
    ),
]

all_ids = set()

for csv_name, list_name, expected_count in jobs:
    csv_path = PROCESSED / csv_name
    list_path = PROCESSED / list_name

    if not csv_path.exists():
        raise FileNotFoundError(f"Missing manifest: {csv_path}")

    ids = []

    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames or "fname" not in reader.fieldnames:
            raise ValueError(
                f"'fname' column not found in {csv_name}. "
                f"Columns: {reader.fieldnames}"
            )

        for row in reader:
            clip_id = row["fname"].strip()

            if clip_id.lower().endswith(".wav"):
                clip_id = clip_id[:-4]

            if not clip_id.isdigit():
                raise ValueError(f"Unexpected clip ID: {clip_id}")

            ids.append(clip_id)

    if len(ids) != expected_count:
        raise ValueError(
            f"{csv_name}: expected {expected_count} rows, found {len(ids)}"
        )

    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate IDs found in {csv_name}")

    overlap = all_ids.intersection(ids)
    if overlap:
        raise ValueError(f"Train/validation overlap found: {list(overlap)[:5]}")

    all_ids.update(ids)

    paths = [
        f"FSD50K.dev_audio\\{clip_id}.wav"
        for clip_id in ids
    ]

    list_path.write_text("\n".join(paths) + "\n", encoding="utf-8")

    print(f"{csv_name}: {len(ids)} recordings")
    print(f"Saved: {list_path}")

print("\nSUCCESS: Both extraction lists are ready.")
print(f"Total new recordings: {len(all_ids)}")
