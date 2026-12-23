
import csv
import io
from pathlib import Path

import librosa
import numpy as np
import joblib
import streamlit as st


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT / "models" /
    "soundsense_random_forest_enhanced_all50_final.joblib"
)

METADATA_PATH = (
    ROOT / "data" / "raw" /
    "ESC-50-master" / "meta" / "esc50.csv"
)

SAMPLE_RATE = 22050
N_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512

N_SEGMENTS = 3
EXPECTED_FEATURES = 93


# ==========================================
# 2. STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SoundSense AI",
    page_icon="",
    layout="centered"
)

st.title("SoundSense AI")

st.subheader("Environmental Sound Recognition")

st.write(
    "Upload an audio recording to identify its "
    "animal, bird, human or environmental sound category."
)

st.divider()


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    if model.n_features_in_ != EXPECTED_FEATURES:
        raise ValueError(
            f"Model expects {model.n_features_in_} features, "
            f"not {EXPECTED_FEATURES}."
        )

    return model


# ==========================================
# 4. LOAD CATEGORY MAPPING
# ==========================================

@st.cache_data
def load_label_mapping():

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata not found: {METADATA_PATH}"
        )

    mapping = {}

    with open(
        METADATA_PATH,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            target = int(row["target"])
            category = row["category"].strip()

            if target in mapping and mapping[target] != category:
                raise ValueError(
                    f"Inconsistent mapping for target {target}"
                )

            mapping[target] = category

    if len(mapping) != 50:
        raise ValueError("Expected 50 sound categories.")

    return mapping


# ==========================================
# 5. ENHANCED FEATURE EXTRACTION
# ==========================================

def extract_segment_features(segment):

    features = []

    # MFCC features
    mfcc = librosa.feature.mfcc(
        y=segment,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    for i in range(N_MFCC):

        features.append(float(np.mean(mfcc[i])))
        features.append(float(np.std(mfcc[i])))

    # Spectral centroid
    centroid = librosa.feature.spectral_centroid(
        y=segment,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    features.append(float(np.mean(centroid)))

    # Spectral bandwidth
    bandwidth = librosa.feature.spectral_bandwidth(
        y=segment,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    features.append(float(np.mean(bandwidth)))

    # Spectral rolloff
    rolloff = librosa.feature.spectral_rolloff(
        y=segment,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    features.append(float(np.mean(rolloff)))

    # Zero-crossing rate
    zero_crossing = librosa.feature.zero_crossing_rate(
        y=segment,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH
    )

    features.append(float(np.mean(zero_crossing)))

    # RMS energy
    rms = librosa.feature.rms(
        y=segment,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH
    )

    features.append(float(np.mean(rms)))

    return features


def extract_audio_features(audio_bytes):

    audio, sample_rate = librosa.load(
        io.BytesIO(audio_bytes),
        sr=SAMPLE_RATE,
        mono=True
    )

    if audio.size < N_SEGMENTS * N_FFT:
        raise ValueError(
            "Recording is too short. Please upload a longer recording."
        )

    duration = len(audio) / sample_rate

    segments = np.array_split(audio, N_SEGMENTS)

    all_features = []

    for segment in segments:

        segment_features = extract_segment_features(segment)

        if len(segment_features) != 31:
            raise ValueError(
                "Incorrect segment feature count."
            )

        all_features.extend(segment_features)

    features = np.asarray(
        all_features,
        dtype=np.float64
    )

    if features.shape != (EXPECTED_FEATURES,):
        raise ValueError(
            f"Expected 93 features, found {len(features)}."
        )

    if not np.isfinite(features).all():
        raise ValueError("Invalid audio features detected.")

    return features, duration, sample_rate


# ==========================================
# 6. AUDIO UPLOAD SECTION
# ==========================================

st.header("Upload Audio")

uploaded_file = st.file_uploader(
    "Choose an audio recording",
    type=["wav"],
    max_upload_size=25
)


# ==========================================
# 7. AUDIO ANALYSIS
# ==========================================

if uploaded_file is not None:

    st.success("Audio uploaded successfully!")

    st.write("File:", uploaded_file.name)

    audio_bytes = uploaded_file.getvalue()

    # Audio player
    st.audio(
        audio_bytes,
        format="audio/wav"
    )

    # Identify button
    if st.button(
        "Identify Sound",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner("Analyzing audio..."):

                # Extract 93 features
                features, duration, sample_rate = (
                    extract_audio_features(audio_bytes)
                )

                # Load model and category mapping
                model = load_model()
                label_mapping = load_label_mapping()

                # Predict numeric category
                prediction_id = int(
                    model.predict(
                        features.reshape(1, -1)
                    )[0]
                )

                # Convert numeric ID into category name
                if prediction_id not in label_mapping:
                    raise ValueError(
                        f"Unknown category ID: {prediction_id}"
                    )

                prediction = label_mapping[prediction_id]

            # Display prediction
            st.divider()

            st.header("Identification Result")

            st.success(
                f"Predicted Sound: {prediction.replace('_', ' ').title()}"
            )

            st.write("Audio duration:", round(duration, 2), "seconds")
            st.write("Sampling rate:", sample_rate, "Hertz")
            st.write("Extracted features:", len(features))
            st.write("Supported categories:", 50)

        except Exception as error:

            st.error(
                f"Audio processing failed: {error}"
            )

            st.exception(error)


# ==========================================
# 8. PROJECT INFORMATION
# ==========================================

st.divider()

st.subheader("About SoundSense AI")

st.write(
    "SoundSense AI uses Machine Learning to classify "
    "environmental audio into 50 supported sound categories."
)

st.caption(
    "The current model always selects one of its 50 known categories. "
    "Unfamiliar sounds may therefore receive an incorrect category."
)

st.caption(
    "SoundSense AI | Enhanced Random Forest | 93 Audio Features"
)
