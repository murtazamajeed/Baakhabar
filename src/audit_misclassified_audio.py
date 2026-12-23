
import csv
from pathlib import Path

import soundfile as sf


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"

OUTPUT_DIR = ROOT / "outputs" / "fsd_augmented_v1"

PREDICTION_FILES = {
    "ESC50": OUTPUT_DIR / "augmented_svm_esc50_fold5_predictions.csv",
    "FSD50K": OUTPUT_DIR / "augmented_svm_fsd50k_validation_predictions.csv",
}

OUTPUT_FILE = OUTPUT_DIR / "misclassified_audio_audit.csv"


# ============================================================
# INDEX AVAILABLE AUDIO FILES
# ============================================================

def build_audio_index():
    print("\n========== INDEXING PROJECT AUDIO ==========")

    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Audio root missing: {RAW_DIR}")

    audio_index = {}
    total = 0

    for path in RAW_DIR.rglob("*.wav"):
        total += 1

        audio_index[path.name.lower()] = path
        audio_index[path.stem.lower()] = path

    print("Project WAV files found:", total)
    print("Audio index entries:", len(audio_index))

    return audio_index


def find_audio(source_id, audio_index):
    name = Path(str(source_id).strip()).name

    candidates = [name.lower()]

    if not name.lower().endswith(".wav"):
        candidates.append((name + ".wav").lower())

    candidates.append(Path(name).stem.lower())

    for candidate in candidates:
        if candidate in audio_index:
            return audio_index[candidate]

    return None


# ============================================================
# LOAD MISCLASSIFIED PREDICTIONS
# ============================================================

def load_errors(dataset, prediction_file, audio_index):

    print(f"\n========== {dataset} AUDIO AUDIT ==========")

    if not prediction_file.exists():
        raise FileNotFoundError(
            f"Prediction file missing: {prediction_file}"
        )

    rows = []

    with prediction_file.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        required = {
            "source_id",
            "actual_category",
            "predicted_category",
            "correct",
        }

        if not reader.fieldnames or not required.issubset(
            set(reader.fieldnames)
        ):
            raise ValueError(
                f"Unexpected columns in {prediction_file.name}: "
                f"{reader.fieldnames}"
            )

        predictions = list(reader)

    errors = [
        row for row in predictions
        if str(row["correct"]).strip().lower() == "false"
    ]

    readable = 0
    missing = 0
    decode_errors = 0

    for row in errors:

        source_id = str(row["source_id"]).strip()

        audio_path = find_audio(source_id, audio_index)

        status = "NOT_FOUND"
        duration = ""
        sample_rate = ""
        channels = ""

        if audio_path is not None:

            try:
                info = sf.info(str(audio_path))

                duration = round(info.duration, 3)
                sample_rate = info.samplerate
                channels = info.channels

                status = "READABLE"
                readable += 1

            except Exception as exc:

                status = "READ_ERROR"
                decode_errors += 1

                print(
                    f"Decode issue: {source_id}: {exc}"
                )

        else:
            missing += 1

        rows.append({
            "source_dataset": dataset,
            "source_id": source_id,
            "actual_category": row["actual_category"],
            "predicted_category": row["predicted_category"],
            "audio_path": str(audio_path) if audio_path else "",
            "audio_status": status,
            "duration_seconds": duration,
            "sample_rate": sample_rate,
            "channels": channels,
        })

    print("Total predictions:", len(predictions))
    print("Incorrect predictions:", len(errors))
    print("Readable audio:", readable)
    print("Missing audio:", missing)
    print("Decode failures:", decode_errors)

    return rows


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    audio_index = build_audio_index()

    all_rows = []

    for dataset, prediction_file in PREDICTION_FILES.items():

        rows = load_errors(
            dataset,
            prediction_file,
            audio_index
        )

        all_rows.extend(rows)

    # Save combined audit.

    fields = [
        "source_dataset",
        "source_id",
        "actual_category",
        "predicted_category",
        "audio_path",
        "audio_status",
        "duration_seconds",
        "sample_rate",
        "channels",
    ]

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(all_rows)

    # Final summary.

    print("\n========== FINAL AUDIO AUDIT ==========")

    print("Total misclassified recordings:", len(all_rows))

    for dataset in ("ESC50", "FSD50K"):

        subset = [
            row for row in all_rows
            if row["source_dataset"] == dataset
        ]

        readable = sum(
            row["audio_status"] == "READABLE"
            for row in subset
        )

        missing = sum(
            row["audio_status"] == "NOT_FOUND"
            for row in subset
        )

        failed = sum(
            row["audio_status"] == "READ_ERROR"
            for row in subset
        )

        print(f"\n{dataset}:")
        print("Records:", len(subset))
        print("Readable:", readable)
        print("Missing:", missing)
        print("Decode failures:", failed)

    print("\nSaved audit:")
    print(OUTPUT_FILE)

    print("\nAUDIO AUDIT COMPLETED!")


if __name__ == "__main__":
    main()
