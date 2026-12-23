
import csv
from pathlib import Path

import librosa
import numpy as np


# Project paths
ROOT = Path(__file__).resolve().parents[1]

METADATA_FILE = (
    ROOT / "data" / "raw" / "ESC-50-master" / "meta" / "esc50.csv"
)

AUDIO_DIR = ROOT / "data" / "raw" / "ESC-50-master" / "audio"

OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "mfcc_features_all50.csv"
TEMP_FILE = OUTPUT_DIR / "mfcc_features_all50.tmp"


# Feature extraction settings
SAMPLE_RATE = 22050
N_MFCC = 13


def extract_features(audio_path):

    audio, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=N_MFCC
    )

    features = {}

    for i in range(N_MFCC):

        features[f"mfcc_{i + 1}_mean"] = float(
            np.mean(mfcc[i])
        )

        features[f"mfcc_{i + 1}_std"] = float(
            np.std(mfcc[i])
        )

    return features


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        METADATA_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        records = list(csv.DictReader(file))

    feature_columns = []

    for i in range(N_MFCC):
        feature_columns.append(f"mfcc_{i + 1}_mean")
        feature_columns.append(f"mfcc_{i + 1}_std")

    columns = [
        "filename",
        "fold",
        "target",
        "category"
    ] + feature_columns

    print("========== ALL 50 CATEGORIES ==========")
    print(f"Total recordings: {len(records)}")
    print(f"MFCC coefficients: {N_MFCC}")
    print(f"Features per recording: {len(feature_columns)}")
    print("\nExtracting features...\n")

    try:

        with open(
            TEMP_FILE,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=columns
            )

            writer.writeheader()

            for index, record in enumerate(records, start=1):

                audio_path = AUDIO_DIR / record["filename"]

                if not audio_path.is_file():
                    raise FileNotFoundError(
                        f"Audio file not found: {audio_path}"
                    )

                features = extract_features(audio_path)

                output_row = {
                    "filename": record["filename"],
                    "fold": record["fold"],
                    "target": record["target"],
                    "category": record["category"]
                }

                output_row.update(features)

                writer.writerow(output_row)

                if index % 100 == 0 or index == len(records):
                    print(
                        f"Processed {index}/{len(records)} recordings"
                    )

        TEMP_FILE.replace(OUTPUT_FILE)

        print("\n========== EXTRACTION COMPLETED ==========")
        print(f"Total recordings processed: {len(records)}")
        print(f"Features per recording: {len(feature_columns)}")
        print(f"Total categories: 50")
        print(f"Output saved: {OUTPUT_FILE}")

    except Exception:

        if TEMP_FILE.exists():
            TEMP_FILE.unlink()

        raise


if __name__ == "__main__":
    main()
