
import csv
from pathlib import Path

import librosa
import numpy as np


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

AUDIO_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ESC-50-master"
    / "audio"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ESC-50-master"
    / "meta"
    / "esc50.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "enhanced_temporal_features_all50.csv"
)


# --------------------------------------------------
# AUDIO SETTINGS
# --------------------------------------------------

SAMPLE_RATE = 22050
N_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512
N_SEGMENTS = 3


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def extract_segment_features(segment, segment_number):
    features = {}

    prefix = f"segment_{segment_number}"

    # 1. MFCC features
    mfcc = librosa.feature.mfcc(
        y=segment,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    for i in range(N_MFCC):
        coefficient = mfcc[i]

        features[f"{prefix}_mfcc_{i + 1}_mean"] = float(
            np.mean(coefficient)
        )

        features[f"{prefix}_mfcc_{i + 1}_std"] = float(
            np.std(coefficient)
        )

    # 2. Spectral Centroid
    centroid = librosa.feature.spectral_centroid(
        y=segment,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    features[f"{prefix}_spectral_centroid"] = float(
        np.mean(centroid)
    )

    # 3. Spectral Bandwidth
    bandwidth = librosa.feature.spectral_bandwidth(
        y=segment,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    features[f"{prefix}_spectral_bandwidth"] = float(
        np.mean(bandwidth)
    )

    # 4. Spectral Rolloff
    rolloff = librosa.feature.spectral_rolloff(
        y=segment,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    features[f"{prefix}_spectral_rolloff"] = float(
        np.mean(rolloff)
    )

    # 5. Zero-Crossing Rate
    zero_crossing = librosa.feature.zero_crossing_rate(
        y=segment,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH
    )

    features[f"{prefix}_zero_crossing_rate"] = float(
        np.mean(zero_crossing)
    )

    # 6. RMS Energy
    rms = librosa.feature.rms(
        y=segment,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH
    )

    features[f"{prefix}_rms_energy"] = float(
        np.mean(rms)
    )

    return features


def extract_audio_features(audio_path):
    audio, _ = librosa.load(
        str(audio_path),
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(audio) < N_FFT:
        raise ValueError("Audio recording is too short.")

    segments = np.array_split(audio, N_SEGMENTS)

    combined_features = {}

    for segment_number, segment in enumerate(segments, start=1):

        segment_features = extract_segment_features(
            segment,
            segment_number
        )

        combined_features.update(segment_features)

    return combined_features


# --------------------------------------------------
# MAIN DATASET PROCESSING
# --------------------------------------------------

def main():

    print("========== ENHANCED TEMPORAL FEATURE EXTRACTION ==========")

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_PATH}"
        )

    if not AUDIO_DIR.exists():
        raise FileNotFoundError(
            f"Audio directory not found: {AUDIO_DIR}"
        )

    with open(
        METADATA_PATH,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        metadata = list(csv.DictReader(file))

    if not metadata:
        raise ValueError("Dataset metadata is empty.")

    output_rows = []

    for index, record in enumerate(metadata, start=1):

        filename = record["filename"]
        audio_path = AUDIO_DIR / filename

        if not audio_path.exists():
            raise FileNotFoundError(
                f"Audio recording not found: {audio_path}"
            )

        try:
            audio_features = extract_audio_features(audio_path)

        except Exception as error:
            raise RuntimeError(
                f"Feature extraction failed for {filename}: {error}"
            ) from error

        row = {
            "filename": filename,
            "fold": int(record["fold"]),
            "target": int(record["target"]),
            "category": record["category"]
        }

        row.update(audio_features)

        feature_values = list(audio_features.values())

        if not np.all(np.isfinite(feature_values)):
            raise ValueError(
                f"Invalid numerical features found in {filename}"
            )

        output_rows.append(row)

        if index % 100 == 0 or index == len(metadata):
            print(
                f"Processed {index}/{len(metadata)} recordings"
            )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = list(output_rows[0].keys())

    with open(
        OUTPUT_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(output_rows)

    print("\n========== EXTRACTION COMPLETED ==========")
    print(f"Total recordings: {len(output_rows)}")
    print(f"Audio segments per recording: {N_SEGMENTS}")
    print(f"Features per recording: {len(fieldnames) - 4}")
    print(f"Total columns: {len(fieldnames)}")
    print(f"Output file: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
