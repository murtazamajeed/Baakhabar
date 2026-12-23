import csv
from pathlib import Path
from collections import Counter

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]

SPLITS = {
    "train": {
        "manifest": ROOT / "data/processed/fsd50k_cc0_by_dev_train_candidates.csv",
        "audio_dir": ROOT / "data/raw/FSD50K/audio_selected/dev_train/FSD50K.dev_audio",
        "expected": 6032,
    },
    "val": {
        "manifest": ROOT / "data/processed/fsd50k_cc0_by_dev_val_candidates.csv",
        "audio_dir": ROOT / "data/raw/FSD50K/audio_selected/dev_val/FSD50K.dev_audio",
        "expected": 738,
    },
}

OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

report = []
errors = []
all_ok = True

for split, config in SPLITS.items():
    print(f"\n========== VALIDATING {split.upper()} AUDIO ==========")

    manifest_path = config["manifest"]
    audio_dir = config["audio_dir"]

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    if not audio_dir.exists():
        raise FileNotFoundError(f"Audio folder not found: {audio_dir}")

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows or "fname" not in rows[0] or "category" not in rows[0]:
        raise ValueError(f"Manifest must contain fname and category: {manifest_path}")

    expected_ids = [str(row["fname"]).strip() for row in rows]
    expected_set = set(expected_ids)

    actual_files = {
        path.stem: path
        for path in audio_dir.glob("*.wav")
        if path.is_file()
    }
    actual_set = set(actual_files)

    missing = sorted(expected_set - actual_set)
    unexpected = sorted(actual_set - expected_set)
    duplicate_ids = len(expected_ids) - len(expected_set)

    print(f"Manifest recordings: {len(expected_ids)}")
    print(f"Unique manifest IDs: {len(expected_set)}")
    print(f"Extracted WAV files: {len(actual_set)}")
    print(f"Missing files: {len(missing)}")
    print(f"Unexpected files: {len(unexpected)}")
    print(f"Duplicate manifest IDs: {duplicate_ids}")

    sample_rates = Counter()
    channel_counts = Counter()
    durations = []
    decode_failures = []

    for index, file_id in enumerate(sorted(expected_set & actual_set), start=1):
        path = actual_files[file_id]

        try:
            with sf.SoundFile(str(path)) as audio:
                if audio.frames <= 0 or audio.samplerate <= 0 or audio.channels <= 0:
                    raise ValueError("Invalid audio properties")

                sample_rates[audio.samplerate] += 1
                channel_counts[audio.channels] += 1
                durations.append(audio.frames / audio.samplerate)

                # Read the complete recording in blocks to test decoding.
                for block in audio.blocks(
                    blocksize=65536,
                    dtype="float32",
                    always_2d=True,
                ):
                    if block.size == 0:
                        raise ValueError("Empty audio block")

        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            decode_failures.append(file_id)
            errors.append({
                "split": split,
                "fname": file_id,
                "error": message,
            })

        if index % 500 == 0:
            print(f"Checked audio files: {index}")

    categories = Counter(
        str(row["category"]).strip()
        for row in rows
    )

    split_ok = (
        len(expected_ids) == config["expected"]
        and duplicate_ids == 0
        and len(missing) == 0
        and len(unexpected) == 0
        and len(decode_failures) == 0
    )

    all_ok = all_ok and split_ok

    report.extend([
        f"\n[{split.upper()}]",
        f"Manifest recordings: {len(expected_ids)}",
        f"Extracted recordings: {len(actual_set)}",
        f"Missing files: {len(missing)}",
        f"Unexpected files: {len(unexpected)}",
        f"Duplicate manifest IDs: {duplicate_ids}",
        f"Decode failures: {len(decode_failures)}",
        f"Sample rates: {dict(sample_rates)}",
        f"Channel counts: {dict(channel_counts)}",
        f"Minimum duration: {min(durations):.2f}s" if durations else "Minimum duration: N/A",
        f"Maximum duration: {max(durations):.2f}s" if durations else "Maximum duration: N/A",
        f"Categories represented: {len(categories)}",
        f"Validation status: {'PASS' if split_ok else 'FAIL'}",
    ])

    print(f"Decode failures: {len(decode_failures)}")
    print(f"Sample rates found: {dict(sample_rates)}")
    print(f"Channel counts found: {dict(channel_counts)}")
    print(f"Categories represented: {len(categories)}")
    print(f"RESULT: {'PASS' if split_ok else 'FAIL'}")

    if missing:
        print("First missing IDs:", missing[:10])

    if unexpected:
        print("First unexpected IDs:", unexpected[:10])

report_path = OUTPUT_DIR / "fsd50k_audio_validation_report.txt"
report_path.write_text("\n".join(report), encoding="utf-8")

error_path = OUTPUT_DIR / "fsd50k_audio_validation_errors.csv"
with error_path.open("w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=["split", "fname", "error"])
    writer.writeheader()
    writer.writerows(errors)

print("\n========== FINAL RESULT ==========")
print(f"Overall status: {'PASS' if all_ok else 'FAIL'}")
print(f"Report: {report_path}")
print(f"Audio error list: {error_path}")
