
import csv
from pathlib import Path

import librosa
import numpy as np


# ==================================================
# PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"

TRAIN_MANIFEST = PROCESSED_DIR / "fsd50k_core_pp_train.csv"
VAL_MANIFEST = PROCESSED_DIR / "fsd50k_core_pp_val.csv"

TRAIN_OUTPUT = (
    PROCESSED_DIR / "fsd50k_core_pp_train_features_93.csv"
)

VAL_OUTPUT = (
    PROCESSED_DIR / "fsd50k_core_pp_val_features_93.csv"
)

REPORT_OUTPUT = (
    ROOT / "outputs" / "fsd50k_core_feature_extraction_report.txt"
)


# ==================================================
# AUDIO SETTINGS
# Keep identical to ESC-50 extractor
# ==================================================

SAMPLE_RATE = 22050
N_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512
N_SEGMENTS = 3

EXPECTED_FEATURES = 93

EXPECTED_COUNTS = {
    "train": 3875,
    "validation": 393,
}


# ==================================================
# OUTPUT METADATA
# ==================================================

METADATA_COLUMNS = [
    "clip_id",
    "fname",
    "category",
    "split",
    "audio_path",
    "source_dataset",
    "license_group",
    "original_labels",
    "rating_status",
    "quality_tier",
    "matching_labels",
    "matched_mids",
]


# ==================================================
# GENERATE FEATURE COLUMN NAMES
# ==================================================

def generate_feature_names():

    names = []

    additional_features = [
        "spectral_centroid",
        "spectral_bandwidth",
        "spectral_rolloff",
        "zero_crossing_rate",
        "rms_energy",
    ]

    for segment_number in range(1, N_SEGMENTS + 1):

        prefix = f"segment_{segment_number}"

        for coefficient in range(1, N_MFCC + 1):

            names.append(
                f"{prefix}_mfcc_{coefficient}_mean"
            )

            names.append(
                f"{prefix}_mfcc_{coefficient}_std"
            )

        for feature in additional_features:

            names.append(
                f"{prefix}_{feature}"
            )

    if len(names) != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_FEATURES} features, "
            f"generated {len(names)}"
        )

    return names


# ==================================================
# SEGMENT FEATURE EXTRACTION
# ==================================================

def extract_segment_features(segment, segment_number):

    features = {}

    prefix = f"segment_{segment_number}"

    # 1. MFCC
    mfcc = librosa.feature.mfcc(
        y=segment,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )

    for i in range(N_MFCC):

        coefficient = mfcc[i]

        features[
            f"{prefix}_mfcc_{i + 1}_mean"
        ] = float(np.mean(coefficient))

        features[
            f"{prefix}_mfcc_{i + 1}_std"
        ] = float(np.std(coefficient))

    # 2. Spectral Centroid
    centroid = librosa.feature.spectral_centroid(
        y=segment,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )

    features[
        f"{prefix}_spectral_centroid"
    ] = float(np.mean(centroid))

    # 3. Spectral Bandwidth
    bandwidth = librosa.feature.spectral_bandwidth(
        y=segment,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )

    features[
        f"{prefix}_spectral_bandwidth"
    ] = float(np.mean(bandwidth))

    # 4. Spectral Rolloff
    rolloff = librosa.feature.spectral_rolloff(
        y=segment,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )

    features[
        f"{prefix}_spectral_rolloff"
    ] = float(np.mean(rolloff))

    # 5. Zero-Crossing Rate
    zero_crossing = librosa.feature.zero_crossing_rate(
        y=segment,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH,
    )

    features[
        f"{prefix}_zero_crossing_rate"
    ] = float(np.mean(zero_crossing))

    # 6. RMS Energy
    rms = librosa.feature.rms(
        y=segment,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH,
    )

    features[
        f"{prefix}_rms_energy"
    ] = float(np.mean(rms))

    return features


# ==================================================
# COMPLETE AUDIO FEATURE EXTRACTION
# ==================================================

def extract_audio_features(audio_path):

    audio, _ = librosa.load(
        str(audio_path),
        sr=SAMPLE_RATE,
        mono=True,
    )

    if len(audio) < N_FFT:
        raise ValueError(
            "Audio recording is too short."
        )

    segments = np.array_split(
        audio,
        N_SEGMENTS,
    )

    combined_features = {}

    for segment_number, segment in enumerate(
        segments,
        start=1,
    ):

        if len(segment) == 0:
            raise ValueError(
                f"Empty temporal segment: {segment_number}"
            )

        segment_features = extract_segment_features(
            segment,
            segment_number,
        )

        combined_features.update(segment_features)

    if len(combined_features) != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected 93 features, "
            f"got {len(combined_features)}"
        )

    values = np.asarray(
        list(combined_features.values()),
        dtype=np.float64,
    )

    if not np.all(np.isfinite(values)):
        raise ValueError(
            "Invalid numerical features detected."
        )

    return combined_features


# ==================================================
# PROCESS ONE DATASET SPLIT
# ==================================================

def process_split(
    manifest_path,
    output_path,
    split_name,
    feature_names,
):

    print(
        f"\n========== {split_name.upper()} FEATURE EXTRACTION =========="
    )

    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    with manifest_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("Manifest has no columns.")

        required = {
            "clip_id",
            "category",
            "split",
            "audio_path",
            "quality_tier",
        }

        missing = required - set(reader.fieldnames)

        if missing:
            raise ValueError(
                f"Missing manifest columns: {missing}"
            )

        records = list(reader)

    expected = EXPECTED_COUNTS[split_name]

    if len(records) != expected:
        raise ValueError(
            f"Expected {expected} recordings, "
            f"found {len(records)}"
        )

    ids = [
        row["clip_id"].strip()
        for row in records
    ]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate recording IDs found.")

    categories = {}

    columns = METADATA_COLUMNS + feature_names

    temporary_output = output_path.with_suffix(
        ".csv.tmp"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with temporary_output.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns,
        )

        writer.writeheader()

        for index, record in enumerate(
            records,
            start=1,
        ):

            if record["quality_tier"] != "CORE_PP":
                raise ValueError(
                    f"Non-core recording found: {record['clip_id']}"
                )

            if record["split"] != split_name:
                raise ValueError(
                    f"Incorrect split for {record['clip_id']}"
                )

            audio_path = (
                ROOT / record["audio_path"]
            ).resolve()

            if not audio_path.is_relative_to(ROOT):
                raise ValueError(
                    f"Audio path outside project: {audio_path}"
                )

            if not audio_path.is_file():
                raise FileNotFoundError(audio_path)

            try:

                features = extract_audio_features(
                    audio_path
                )

            except Exception as error:

                raise RuntimeError(
                    f"Extraction failed for "
                    f"{record['clip_id']}: {error}"
                ) from error

            output_row = {
                key: record.get(key, "")
                for key in METADATA_COLUMNS
            }

            output_row.update(features)

            writer.writerow(output_row)

            categories[record["category"]] = (
                categories.get(record["category"], 0) + 1
            )

            if index % 100 == 0 or index == len(records):

                print(
                    f"Processed {index}/{len(records)} "
                    f"recordings"
                )

    temporary_output.replace(output_path)

    print("\nSplit extraction completed.")
    print("Recordings:", len(records))
    print("Features per recording:", len(feature_names))
    print("Categories:", len(categories))
    print("Output:", output_path)

    return {
        "split": split_name,
        "recordings": len(records),
        "categories": len(categories),
        "output": output_path,
    }


# ==================================================
# MAIN
# ==================================================

def main():

    print(
        "========== FSD50K CORE ENHANCED FEATURE EXTRACTION =========="
    )

    print("Sample rate:", SAMPLE_RATE)
    print("MFCC coefficients:", N_MFCC)
    print("Temporal segments:", N_SEGMENTS)
    print("Features per segment:", EXPECTED_FEATURES // N_SEGMENTS)
    print("Features per recording:", EXPECTED_FEATURES)

    feature_names = generate_feature_names()

    results = []

    results.append(
        process_split(
            TRAIN_MANIFEST,
            TRAIN_OUTPUT,
            "train",
            feature_names,
        )
    )

    results.append(
        process_split(
            VAL_MANIFEST,
            VAL_OUTPUT,
            "validation",
            feature_names,
        )
    )

    # Final count validation
    total_recordings = sum(
        result["recordings"]
        for result in results
    )

    print("\n========== FINAL EXTRACTION RESULTS ==========")

    for result in results:
        print(
            f"{result['split']}: "
            f"{result['recordings']} recordings"
        )

    print("Total recordings:", total_recordings)
    print("Features per recording:", EXPECTED_FEATURES)

    report_lines = [
        "SOUNDSENSE AI - FSD50K FEATURE EXTRACTION",
        "=========================================",
        f"Sample rate: {SAMPLE_RATE}",
        f"Temporal segments: {N_SEGMENTS}",
        f"Features per recording: {EXPECTED_FEATURES}",
        f"Training recordings: {results[0]['recordings']}",
        f"Validation recordings: {results[1]['recordings']}",
        f"Total recordings: {total_recordings}",
        "Status: SUCCESS",
        f"Training output: {TRAIN_OUTPUT}",
        f"Validation output: {VAL_OUTPUT}",
    ]

    REPORT_OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_OUTPUT.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print("\nSUCCESS: FSD50K feature extraction completed!")
    print("Report:", REPORT_OUTPUT)


if __name__ == "__main__":
    main()
