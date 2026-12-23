
import csv
from pathlib import Path

import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

# Locate project and dataset folders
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

# Load audio
audio, sample_rate = librosa.load(
    audio_path,
    sr=None,
    mono=True
)

# Calculate Short-Time Fourier Transform
D = librosa.stft(audio)

# Convert amplitude to decibels
D_db = librosa.amplitude_to_db(
    np.abs(D),
    ref=np.max
)

# Display spectrogram
plt.figure(figsize=(12, 5))

librosa.display.specshow(
    D_db,
    sr=sample_rate,
    x_axis="time",
    y_axis="hz"
)

plt.colorbar(format="%+2.0f dB")
plt.title("Dog Sound - Spectrogram")
plt.xlabel("Time (Seconds)")
plt.ylabel("Frequency (Hz)")

plt.tight_layout()

# Save image
output_path = project_root / "outputs" / "dog_spectrogram.png"
plt.savefig(output_path, dpi=150)

print("Spectrogram saved successfully:", output_path)

plt.show()
