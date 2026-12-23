
import csv
from pathlib import Path

import librosa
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

# Load original audio
audio, sample_rate = librosa.load(
    audio_path,
    sr=None,
    mono=True
)

# Create time values for all audio samples
time = np.arange(len(audio)) / sample_rate

# Plot waveform
plt.figure(figsize=(12, 4))
plt.plot(time, audio, linewidth=0.4)

plt.title("Dog Sound - Audio Waveform")
plt.xlabel("Time (Seconds)")
plt.ylabel("Amplitude")
plt.grid(True, alpha=0.3)

plt.tight_layout()

# Save waveform
output_path = project_root / "outputs" / "dog_waveform.png"
plt.savefig(output_path, dpi=150)

print("Waveform saved successfully:", output_path)

plt.show()
