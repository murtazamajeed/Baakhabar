
import csv
from pathlib import Path

import librosa
import numpy as np
import matplotlib.pyplot as plt

# Locate project and dataset
project_root = Path(__file__).resolve().parents[1]

metadata_path = (
    project_root / "data" / "raw" /
    "ESC-50-master" / "meta" / "esc50.csv"
)

audio_folder = (
    project_root / "data" / "raw" /
    "ESC-50-master" / "audio"
)

# Find one dog recording
with open(metadata_path, newline="", encoding="utf-8") as file:
    records = csv.DictReader(file)
    dog = next(row for row in records if row["category"] == "dog")

audio_path = audio_folder / dog["filename"]

# Load original audio
audio, sample_rate = librosa.load(
    audio_path,
    sr=None,
    mono=True
)

# Extract MFCC features
mfcc = librosa.feature.mfcc(
    y=audio,
    sr=sample_rate,
    n_mfcc=13,
    n_fft=2048,
    hop_length=512
)

# Calculate recording duration
duration = len(audio) / sample_rate

print("Audio file:", dog["filename"])
print("Category:", dog["category"])
print("Sampling rate:", sample_rate)
print("MFCC shape:", mfcc.shape)
print("Number of coefficients:", mfcc.shape[0])
print("Number of audio frames:", mfcc.shape[1])

# Visualize MFCC
plt.figure(figsize=(12, 5))

plt.imshow(
    mfcc,
    aspect="auto",
    origin="lower",
    extent=[0, duration, 0.5, mfcc.shape[0] + 0.5]
)

plt.colorbar(label="MFCC Value")
plt.yticks(range(1, 14))

plt.title("Dog Sound - MFCC Visualization")
plt.xlabel("Time (Seconds)")
plt.ylabel("MFCC Coefficient")

plt.tight_layout()

# Save visualization
output_path = project_root / "outputs" / "dog_mfcc.png"

plt.savefig(output_path, dpi=150)

print("MFCC visualization saved:", output_path)

plt.show()
