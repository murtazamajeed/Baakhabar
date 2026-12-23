
import csv
from pathlib import Path

import librosa
import numpy as np


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_FILE = (
    PROJECT_ROOT / "data" / "raw" / "ESC-50-master" / "meta" / "esc50.csv"
)

AUDIO_DIR = (
    PROJECT_ROOT / "data" / "raw" / "ESC-50-master" / "audio"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "temporal_features_all50.csv"
)

SAMPLE_RATE = 22050
N_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512
NUM_SEGMENTS = 3


# ==========================================
# 2. FEATURE EXTRACTION FUNCTION
# ==========================================

def extract_temporal_features(audio_path):
    """
    Divide a recording into three consecutive segments.

    Extract 13 MFCC means and 13 MFCC standard
    deviations from each segment.

    Total features: 3 x 26 = 78.
    """

    audio, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(audio) < NUM_SEGMENTS * N_FFT:
        raise ValueError(
            "Audio is too short to divide into three segments."
        )

    all_features = []

    for segment_index in range(NUM_SEGMENTS):

        # Calculate the boundaries of this segment.
        start = round(
            segment_index * len(audio) / NUM_SEGMENTS
        )

        end = round(
            (segment_index + 1) * len(audio) / NUM_SEGMENTS
        )

        segment = audio[start:end]

        # Extract MFCC features from this segment.
        mfcc = librosa.feature.mfcc(
            y=segment,
            sr=sr,
            n_mfcc=N_MFCC,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH
        )

        # Calculate mean and standard deviation.
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)

        # Preserve the order of the three segments.
        all_features.extend(mfcc_mean.tolist())
        all_features.extend(mfcc_std.tolist())

    if len(all_features) != 78:
        raise ValueError(
            f"Expected 78 features, got {len(all_features)}."
        )

    if not np.isfinite(all_features).all():
        raise ValueError("Invalid numerical feature detected.")

    return all_features


# ==========================================
# 3. GENERATE FEATURE COLUMN NAMES
# ==========================================

feature_columns = []

for segment_number in range(1, NUM_SEGMENTS + 1):

    for coefficient in range(1, N_MFCC + 1):
        feature_columns.append(
            f"segment_{segment_number}_mfcc_{coefficient:02d}_mean"
        )

    for coefficient in range(1, N_MFCC + 1):
        feature_columns.append(
            f"segment_{segment_number}_mfcc_{coefficient:02d}_std"
        )


# ==========================================
# 4. LOAD DATASET METADATA
# ==========================================

print("========== TEMPORAL FEATURE EXTRACTION ==========")

if not METADATA_FILE.exists():
    raise FileNotFoundError(
        f"Metadata file not found: {METADATA_FILE}"
    )

if not AUDIO_DIR.exists():
    raise FileNotFoundError(
        f"Audio directory not found: {AUDIO_DIR}"
    )

with open(
    METADATA_FILE,
    "r",
    newline="",
    encoding="utf-8"
) as file:

    metadata = list(csv.DictReader(file))

print(f"Total recordings: {len(metadata)}")
print(f"Segments per recording: {NUM_SEGMENTS}")
print(f"Features per segment: 26")
print(f"Total features per recording: {len(feature_columns)}")


# ==========================================
# 5. EXTRACT FEATURES FOR ALL RECORDINGS
# ==========================================

processed_records = []

for index, row in enumerate(metadata, start=1):

    filename = row["filename"]
    audio_path = AUDIO_DIR / filename

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio recording not found: {audio_path}"
        )

    try:
        features = extract_temporal_features(audio_path)

    except Exception as error:
        raise RuntimeError(
            f"Feature extraction failed for {filename}: {error}"
        ) from error

    record = {
        "filename": filename,
        "fold": row["fold"],
        "target": row["target"],
        "category": row["category"]
    }

    for column, value in zip(feature_columns, features):
        record[column] = value

    processed_records.append(record)

    if index % 100 == 0 or index == len(metadata):
        print(
            f"Processed {index}/{len(metadata)} recordings"
        )


# ==========================================
# 6. SAVE FEATURE DATASET
# ==========================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

columns = [
    "filename",
    "fold",
    "target",
    "category"
] + feature_columns

with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=columns
    )

    writer.writeheader()
    writer.writerows(processed_records)


# ==========================================
# 7. FINAL SUMMARY
# ==========================================

print("\n========== EXTRACTION COMPLETED ==========")

print(f"Total recordings: {len(processed_records)}")
print(f"Total categories: {len(set(r['category'] for r in processed_records))}")
print(f"Features per recording: {len(feature_columns)}")
print(f"Total columns: {len(columns)}")

print(f"\nSaved file: {OUTPUT_FILE}")
