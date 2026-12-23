"""
SoundSense AI - shared PANNs CNN14 helpers.

Audio preparation here is identical to src/extract_panns_embeddings.py
(the script that produced the training embeddings):
    mono, 32,000 Hz, clips shorter than 1 s repeated up to 1 s,
    CNN14 2048-D embedding of the whole clip.
"""

import os
from pathlib import Path

import numpy as np

import soundsense_extra
from soundsense_extra import extra_scores, merge

ROOT = Path(__file__).resolve().parents[1]
EMB_DIR = ROOT / "data" / "processed" / "embeddings"

PANNS_DIR = Path.home() / "panns_data"
CHECKPOINT = PANNS_DIR / "Cnn14_mAP=0.431.pth"
LABELS_CSV = PANNS_DIR / "class_labels_indices.csv"

PANNS_SR = 32000
MIN_SECONDS = 1.0
EMBED_DIM = 2048

FINAL_MODEL = ROOT / "models" / "final" / "soundsense_panns_lr.joblib"

# The app uses the MN40 model when its weights are installed (more accurate
# and faster, see README) and CNN14 otherwise. SOUNDSENSE_MODEL=cnn14 forces
# the old one.
MN40_CHECKPOINT = PANNS_DIR / "mn40_as_ext_mAP_487.pt"
MN40_DIR = ROOT / "data" / "processed" / "mn40"
MN40_CLASSIFIER = MN40_DIR / "classifier.npz"


def backend():
    """"mn40" or "cnn14"."""
    forced = os.environ.get("SOUNDSENSE_MODEL", "").lower()
    if forced in ("mn40", "cnn14"):
        return forced
    ready = (MN40_CHECKPOINT.is_file()
             and MN40_CHECKPOINT.stat().st_size > 2.7e8
             and MN40_CLASSIFIER.is_file())
    return "mn40" if ready else "cnn14"


def model_name():
    return "MN40 (EfficientAT)" if backend() == "mn40" else "PANNs CNN14"


def default_classifier_path():
    return MN40_CLASSIFIER if backend() == "mn40" else FINAL_MODEL


class _LinearClassifier:
    """Logistic regression stored as plain arrays (no scikit-learn needed)."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as d:
            self.classes_ = d["classes"]
            self.mean, self.scale = d["mean"], d["scale"]
            self.coef, self.intercept = d["coef"], d["intercept"]
        self.n_features_in_ = self.coef.shape[1]

    def predict_proba(self, x):
        z = (x - self.mean) / self.scale @ self.coef.T + self.intercept
        z = np.exp(z - z.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)


def load_embeddings(split, expected_filenames=None):
    """Load float32 embeddings for 'train', 'esc50_test' or 'fsd50k_val'."""
    path = EMB_DIR / f"panns_cnn14_{split}.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run: python src/extract_panns_embeddings.py")
    data = np.load(path, allow_pickle=True)   # own generated file
    emb = data["embeddings"].astype(np.float32)
    if expected_filenames is not None:
        names = np.asarray(data["filenames"]).astype(str)
        if not np.array_equal(names, np.asarray(expected_filenames, str)):
            raise ValueError(f"Row order in {path.name} does not match CSV.")
    if emb.shape[1] != EMBED_DIM or not np.isfinite(emb).all():
        raise ValueError(f"Invalid embeddings in {path.name}")
    return emb


def prepare_audio(audio):
    """Mono float32 at 32 kHz -> padded (by repetition) to at least 1 s."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise ValueError("Empty audio.")
    min_len = int(MIN_SECONDS * PANNS_SR)
    if audio.size < min_len:
        audio = np.tile(audio, int(np.ceil(min_len / audio.size)))[:min_len]
    return audio


def load_audio_file(path):
    import librosa

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    audio, _ = librosa.load(str(path), sr=PANNS_SR, mono=True)
    return audio


class PannsEmbedder:
    """Lazy wrapper around panns_inference.AudioTagging (CPU)."""

    def __init__(self):
        import torch
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        self._torch = torch
        self.backend = backend()
        if self.backend == "mn40":
            if not MN40_CHECKPOINT.is_file():
                raise FileNotFoundError(
                    f"MN40 weights missing: {MN40_CHECKPOINT}\n"
                    "Run: python src/download_mn40.py")
            from soundsense_mn40 import Mn40
            self.mn40 = Mn40(MN40_CHECKPOINT)
            with np.load(MN40_CLASSIFIER, allow_pickle=False) as d:
                ref = d["reference"].astype(np.float32)
        else:
            if (not CHECKPOINT.is_file()
                    or CHECKPOINT.stat().st_size < 3e8):
                raise FileNotFoundError(
                    f"PANNs checkpoint missing: {CHECKPOINT}")
            from panns_inference import AudioTagging
            ref = load_embeddings("train").astype(np.float32)
            self.tagger = AudioTagging(checkpoint_path=str(CHECKPOINT),
                                       device="cpu")
        if not LABELS_CSV.is_file():
            raise FileNotFoundError(f"PANNs label file missing: {LABELS_CSV}")
        self._reference = ref / np.linalg.norm(ref, axis=1, keepdims=True)
        soundsense_extra.use_profile(self.backend)

    def _infer(self, audio_32k):
        """(embedding, 527 AudioSet scores)."""
        audio = prepare_audio(audio_32k)
        if self.backend == "mn40":
            return self.mn40.infer(audio)
        with self._torch.no_grad():
            clip, emb = self.tagger.inference(audio[None, :])
        return (np.asarray(emb, dtype=np.float32).reshape(-1),
                np.asarray(clip, dtype=np.float32).reshape(-1))

    def embed(self, audio_32k):
        return self._infer(audio_32k)[0]

    def scores(self, model, audio_32k):
        """(50-category probabilities, {extra sound: CNN14 score},
        similarity to the nearest training clips)."""
        from panns_inference import labels

        emb, clip = self._infer(audio_32k)
        self.last_embedding = emb
        proba = model.predict_proba(emb.reshape(1, -1))[0]
        sim = self._reference @ (emb / max(np.linalg.norm(emb), 1e-9))
        nearest = float(np.sort(sim)[-5:].mean())
        return proba, extra_scores(clip, labels), nearest

    def rank(self, model, audio_32k):
        """[(category, score), ...]: confident extra sounds, then the 50."""
        proba, extra, near = self.scores(model, audio_32k)
        order = np.argsort(proba)[::-1]
        return merge([(str(model.classes_[i]), float(proba[i]))
                      for i in order], extra, near)


def load_classifier(path=None):
    path = Path(path or default_classifier_path())
    if path.suffix == ".npz":
        return _LinearClassifier(path)
    import joblib

    if not path.is_file():
        raise FileNotFoundError(
            f"Model not found: {path}\nRun: python src/train_final_panns.py")
    model = joblib.load(path)
    if getattr(model, "n_features_in_", None) != EMBED_DIM:
        raise ValueError("Classifier does not expect 2048-D PANNs embeddings.")
    if len(model.classes_) != 50:
        raise ValueError("Classifier must have exactly 50 categories.")
    return model


def top_k(model, embedding, k=3):
    """Return [(category, probability), ...] sorted high to low."""
    proba = model.predict_proba(embedding.reshape(1, -1))[0]
    order = np.argsort(proba)[::-1][:k]
    return [(str(model.classes_[i]), float(proba[i])) for i in order]


# ---------------------------------------------------------------- filters
# Groups of background sounds the user can choose to ignore in the GUI.
BACKGROUND_GROUPS = {
    "Wind": ["wind"],
    "Traffic": ["engine", "car_horn", "siren", "car", "truck", "bus",
                "motorcycle", "car_passing_by",
                "traffic_noise_roadway_noise", "police_car_siren",
                "ambulance_siren", "fire_engine_fire_truck_siren",
                "emergency_vehicle"],
    "Rain": ["rain", "water_drops"],
    "Aircraft": ["airplane", "helicopter"],
    "Insects/Night": ["crickets", "insects"],
    "Home machines": ["washing_machine", "vacuum_cleaner"],
}
WIND_HIGHPASS_HZ = 150
BACKGROUND_ONLY_BELOW = 0.15   # best remaining probability below this =
                               # "only background noise"


def highpass(audio, sr, cutoff_hz=WIND_HIGHPASS_HZ):
    """4th-order Butterworth high-pass (removes low wind rumble)."""
    from scipy.signal import butter, sosfiltfilt

    audio = np.asarray(audio, dtype=np.float32)
    if audio.size < 64:
        return audio
    sos = butter(4, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, audio).astype(np.float32)


def apply_ignore(ranking, ignored):
    """
    ranking: [(category, probability), ...] covering all categories.
    ignored: set of categories to hide.
    Returns (kept_ranking, ignored_probability, background_only).
    Probabilities are NOT renormalised: what is shown is what the model
    actually assigned to each remaining category.
    """
    kept = [(c, p) for c, p in ranking if c not in ignored]
    ignored_p = float(sum(p for c, p in ranking if c in ignored))
    best = max((p for _, p in kept), default=0.0)
    background_only = bool(ignored) and best < BACKGROUND_ONLY_BELOW \
        and ignored_p >= 0.5
    return kept, ignored_p, background_only
