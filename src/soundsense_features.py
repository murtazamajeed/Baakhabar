"""
SoundSense AI - canonical 93-feature extractor.

This is the single source of truth for the feature schema used by the
final model. It reproduces exactly the computation already used to build
the training data:
    - src/extract_enhanced_temporal_features_all50.py   (ESC-50)
    - src/extract_fsd50k_core_features.py               (FSD50K)

Do NOT change any value or the feature order here without re-extracting
features and retraining every model that depends on them.
"""

from pathlib import Path

import numpy as np

SAMPLE_RATE = 22050
N_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512
N_SEGMENTS = 3
N_FEATURES = 93

EXTRACTION_CONFIG = {
    "sample_rate": SAMPLE_RATE,
    "mono": True,
    "n_mfcc": N_MFCC,
    "n_fft": N_FFT,
    "hop_length": HOP_LENGTH,
    "n_segments": N_SEGMENTS,
    "segmentation": "numpy.array_split of the whole clip into 3 parts",
    "per_segment": [
        "13 MFCC means", "13 MFCC standard deviations",
        "spectral centroid", "spectral bandwidth", "spectral rolloff",
        "zero crossing rate", "RMS energy",
    ],
}


def build_feature_names():
    """Exact training feature order (31 per segment x 3 segments)."""
    names = []
    for seg in range(1, N_SEGMENTS + 1):
        prefix = f"segment_{seg}"
        for c in range(1, N_MFCC + 1):
            names.append(f"{prefix}_mfcc_{c}_mean")
            names.append(f"{prefix}_mfcc_{c}_std")
        names.extend([
            f"{prefix}_spectral_centroid",
            f"{prefix}_spectral_bandwidth",
            f"{prefix}_spectral_rolloff",
            f"{prefix}_zero_crossing_rate",
            f"{prefix}_rms_energy",
        ])
    return names


FEATURE_NAMES = build_feature_names()
assert len(FEATURE_NAMES) == N_FEATURES


def _segment_features(segment):
    import librosa

    feats = []
    mfcc = librosa.feature.mfcc(
        y=segment, sr=SAMPLE_RATE, n_mfcc=N_MFCC,
        n_fft=N_FFT, hop_length=HOP_LENGTH,
    )
    for i in range(N_MFCC):
        feats.append(float(np.mean(mfcc[i])))
        feats.append(float(np.std(mfcc[i])))

    for fn in (
        librosa.feature.spectral_centroid,
        librosa.feature.spectral_bandwidth,
        librosa.feature.spectral_rolloff,
    ):
        v = fn(y=segment, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH)
        feats.append(float(np.mean(v)))

    zcr = librosa.feature.zero_crossing_rate(
        y=segment, frame_length=N_FFT, hop_length=HOP_LENGTH,
    )
    feats.append(float(np.mean(zcr)))

    rms = librosa.feature.rms(
        y=segment, frame_length=N_FFT, hop_length=HOP_LENGTH,
    )
    feats.append(float(np.mean(rms)))
    return feats


def load_audio(audio_path):
    """Load any librosa-readable file as mono 22,050 Hz float audio."""
    import librosa

    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    audio, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
    return audio


def extract_features(audio):
    """
    Return a (93,) float64 vector in FEATURE_NAMES order.

    Raises ValueError for audio that is too short, silent-only or that
    produces non-finite values.
    """
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError("Audio must be mono (1-D).")

    min_samples = N_FFT * N_SEGMENTS
    if audio.size < min_samples:
        raise ValueError(
            f"Audio is too short: {audio.size / SAMPLE_RATE:.2f} s. "
            f"Need at least {min_samples / SAMPLE_RATE:.2f} s."
        )
    if not np.any(np.abs(audio) > 1e-6):
        raise ValueError("Audio is completely silent.")

    feats = []
    for segment in np.array_split(audio, N_SEGMENTS):
        feats.extend(_segment_features(segment))

    vec = np.asarray(feats, dtype=np.float64)
    if vec.size != N_FEATURES:
        raise ValueError(f"Expected {N_FEATURES} features, got {vec.size}.")
    if not np.all(np.isfinite(vec)):
        raise ValueError("Non-finite feature values were produced.")
    return vec
