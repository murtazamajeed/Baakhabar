
import csv
from pathlib import Path
from collections import Counter

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]

SPLITS = {
    "train": {
        "manifest": ROOT / "data/processed/fsd50k_collection_extra_train.csv",
        "folder": ROOT / "data/raw/FSD50K/audio_selected/collection_extra_train",
        "expected": 351,
    },
    "val": {
        "manifest": ROOT / "data/processed/fsd50k_collection_extra_val.csv",
        "folder": ROOT / "data/raw/FSD50K/audio_selected/collection_extra_val",
        "expected": 33,
    },
}

def main():

    print("========== COLLECTION AUDIO VALIDATION ==========")

    errors = []
    all_ok = True
    all_split_ids = {}

    for split, config in SPLITS.items():

        print(f"\n========== {split.upper()} ==========")

        manifest = config["manifest"]
        folder = config["folder"]

        with manifest.open(
            "r", encoding="utf-8-sig", newline=""
        ) as file:
            rows = list(csv.DictReader(file))

        expected_ids = [
            row["fname"].strip()
            for row in rows
        ]

        expected_set = set(expected_ids)

        files = list(folder.rglob("*.wav"))

        actual_by_id = {}

        for path in files:
            actual_by_id.setdefault(path.stem, []).append(path)

        actual_ids = set(actual_by_id)

        missing = expected_set - actual_ids
        unexpected = actual_ids - expected_set

        duplicate_manifest = len(expected_ids) - len(expected_set)

        duplicate_files = {
            fid: paths
            for fid, paths in actual_by_id.items()
            if len(paths) > 1
        }

        print("Manifest recordings:", len(expected_ids))
        print("Actual WAV recordings:", len(files))
        print("Missing recordings:", len(missing))
        print("Unexpected recordings:", len(unexpected))
        print("Duplicate manifest IDs:", duplicate_manifest)
        print("Duplicate audio IDs:", len(duplicate_files))

        rates = Counter()
        channels = Counter()
        categories = Counter()
        decode_failures = 0

        for row in rows:
            categories[row["category"]] += 1

        for index, fid in enumerate(sorted(expected_set & actual_ids), 1):

            path = actual_by_id[fid][0]

            try:
                with sf.SoundFile(str(path)) as audio:

                    if audio.frames <= 0:
                        raise ValueError("Empty recording")

                    if audio.samplerate <= 0 or audio.channels <= 0:
                        raise ValueError("Invalid audio properties")

                    rates[audio.samplerate] += 1
                    channels[audio.channels] += 1

                    for block in audio.blocks(
                        blocksize=65536,
                        dtype="float32",
                        always_2d=True
                    ):
                        if block.size == 0:
                            raise ValueError("Empty audio block")

            except Exception as exc:
                decode_failures += 1
                errors.append((split, fid, str(exc)))

        print("Decode failures:", decode_failures)
        print("Sample rates:", dict(rates))
        print("Channels:", dict(channels))

        print("\nCategory distribution:")
        for category, count in sorted(categories.items()):
            print(f"{category:<22}: {count}")

        split_ok = (
            len(expected_ids) == config["expected"]
            and len(files) == config["expected"]
            and not missing
            and not unexpected
            and duplicate_manifest == 0
            and not duplicate_files
            and decode_failures == 0
            and expected_set == actual_ids
        )

        all_ok = all_ok and split_ok
        all_split_ids[split] = expected_set

        print("RESULT:", "PASS" if split_ok else "FAIL")

    overlap = all_split_ids["train"] & all_split_ids["val"]

    if overlap:
        all_ok = False

    print("\n========== FINAL RESULT ==========")
    print("Train/validation overlap:", len(overlap))
    print("Audio errors:", len(errors))
    print("Overall:", "PASS" if all_ok else "FAIL")

    report = ROOT / "outputs/fsd50k_collection_extra_validation.txt"
    report.parent.mkdir(parents=True, exist_ok=True)

    report.write_text(
        f"Training: 351 expected\n"
        f"Validation: 33 expected\n"
        f"Train/validation overlap: {len(overlap)}\n"
        f"Audio errors: {len(errors)}\n"
        f"Overall: {'PASS' if all_ok else 'FAIL'}\n",
        encoding="utf-8"
    )

    print("Report saved:", report)

    if errors:
        for error in errors[:10]:
            print("ERROR:", error)

if __name__ == "__main__":
    main()
