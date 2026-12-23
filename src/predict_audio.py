
import csv
from pathlib import Path

import librosa
import numpy as np
import joblib


# 1. Project paths
project_root = Path(__file__).resolve().parents[1]

test_path = (
    project_root / "data" / "processed" /
    "splits" / "test_features.csv"
)

audio_folder = (
    project_root / "data" / "raw" /
    "ESC-50-master" / "audio"
)

model_path = project_root / "models" / "svm_baseline.joblib"


# 2. Select one unseen test recording
with open(test_path, newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    sample = next(reader)

audio_path = audio_folder / sample["filename"]
actual_category = sample["category"]


# 3. Load original audio
audio, sample_rate = librosa.load(
    audio_path,
    sr=None,
    mono=True
)


# 4. Extract the same MFCC features
mfcc = librosa.feature.mfcc(
    y=audio,
    sr=sample_rate,
    n_mfcc=13,
    n_fft=2048,
    hop_length=512
)

mfcc_mean = np.mean(mfcc, axis=1)
mfcc_std = np.std(mfcc, axis=1)

features = np.concatenate((mfcc_mean, mfcc_std))

if len(features) != 26:
    raise ValueError("Expected 26 audio features.")


# 5. Load our trained SVM model
model = joblib.load(model_path)


# 6. Predict the sound category
prediction = model.predict(
    features.reshape(1, -1)
)[0]


# 7. Display the result
print("========== AUDIO PREDICTION ==========")

print("Audio file:", sample["filename"])
print("Sampling rate:", sample_rate)
print("Audio duration:", len(audio) / sample_rate)

print("\nActual category:", actual_category)
print("Predicted category:", prediction)

if prediction == actual_category:
    print("\nResult: CORRECT PREDICTION")
else:
    print("\nResult: INCORRECT PREDICTION")

print("\nAUDIO PREDICTION COMPLETED!")
