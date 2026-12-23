
import argparse
from pathlib import Path

import librosa
import numpy as np
import joblib


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT / "models" /
    "soundsense_svm_final.joblib"
)


# Audio processing settings
SAMPLE_RATE = 44100
N_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512


def predict_audio(audio_path):

    audio_path = Path(audio_path).resolve()

    if not audio_path.is_file():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    # Load and standardize audio
    audio, sample_rate = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    if audio.size == 0:
        raise ValueError("Audio file is empty.")

    duration = len(audio) / sample_rate

    # Extract MFCC features
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    # Calculate mean and standard deviation
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    features = np.concatenate(
        (mfcc_mean, mfcc_std)
    )

    if features.shape != (26,):
        raise ValueError("Expected 26 audio features.")

    if not np.isfinite(features).all():
        raise ValueError("Invalid audio features detected.")

    # Load final trained model
    model = joblib.load(MODEL_PATH)

    # Predict category
    prediction = model.predict(
        features.reshape(1, -1)
    )[0]

    # Display results
    print("\n========== SOUNDSENSE AI ==========")

    print("Audio file:", audio_path.name)
    print("Sampling rate:", sample_rate)
    print("Duration:", round(duration, 2), "seconds")
    print("Extracted features:", len(features))

    print("\nPredicted category:", prediction)

    print("\nPREDICTION COMPLETED!")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="SoundSense AI audio prediction"
    )

    parser.add_argument(
        "audio_path",
        help="Path to the audio recording"
    )

    args = parser.parse_args()

    predict_audio(args.audio_path)
