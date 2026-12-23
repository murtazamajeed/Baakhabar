
import csv
from pathlib import Path

import librosa
import numpy as np


# Project paths
project_root = Path(__file__).resolve().parents[1]

metadata_path = (
    project_root / "data" / "raw" / "ESC-50-master"
    / "meta" / "esc50.csv"
)

audio_folder = (
    project_root / "data" / "raw" / "ESC-50-master" / "audio"
)

output_folder = project_root / "data" / "processed"
output_folder.mkdir(parents=True, exist_ok=True)

output_path = output_folder / "mfcc_features.csv"


# Our eight selected sound categories
selected_categories = {
    "dog",
    "cat",
    "cow",
    "frog",
    "hen",
    "rooster",
    "crow",
    "chirping_birds",
}


# MFCC settings
n_mfcc = 13
n_fft = 2048
hop_length = 512


# Read selected recordings from metadata
with open(metadata_path, newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    records = [
        row for row in reader
        if row["category"] in selected_categories
    ]


# Keep processing order consistent
records.sort(key=lambda row: (row["category"], row["filename"]))

if len(records) != 320:
    raise ValueError(
        f"Expected 320 recordings, but found {len(records)}."
    )


# Create CSV column names
feature_columns = (
    [f"mfcc_{i}_mean" for i in range(1, n_mfcc + 1)]
    + [f"mfcc_{i}_std" for i in range(1, n_mfcc + 1)]
)

header = ["filename", "category", "fold"] + feature_columns


# Extract features and save them
with open(output_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(header)

    for count, record in enumerate(records, start=1):

        audio_path = audio_folder / record["filename"]

        audio, sample_rate = librosa.load(
            audio_path,
            sr=None,
            mono=True
        )

        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sample_rate,
            n_mfcc=n_mfcc,
            n_fft=n_fft,
            hop_length=hop_length
        )

        # Calculate average and variation for each coefficient
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)

        # Combine both into 26 numerical features
        features = np.concatenate((mfcc_mean, mfcc_std))

        writer.writerow([
            record["filename"],
            record["category"],
            record["fold"],
            *[float(value) for value in features]
        ])

        if count % 40 == 0 or count == len(records):
            print(f"Processed {count}/{len(records)} recordings")


print("\nFeature extraction completed!")
print("Total recordings:", len(records))
print("Features per recording:", len(feature_columns))
print("CSV columns:", len(header))
print("Saved dataset:", output_path)
