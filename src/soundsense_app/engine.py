"""
Inference engine used by the GUI: loads the PANNs embedder and the final
classifier once and serves file analysis and raw-audio ranking.
"""

import threading
import time
from pathlib import Path

import numpy as np

from . import config  # noqa: F401  (puts src/ on sys.path)
from soundsense_panns import (  # noqa: E402
    BACKGROUND_GROUPS, PANNS_SR, PannsEmbedder, apply_ignore,
    highpass, load_audio_file, load_classifier,
)
from soundsense_extra import merge  # noqa: E402
from .custom import CustomSounds

SILENCE_RMS = 1e-3
SUPPORTED_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3")


def file_info(path):
    """Basic facts about an audio file (never raises)."""
    path = Path(path)
    info = {"name": path.name, "path": str(path), "size_bytes": None,
            "sample_rate": None, "channels": None, "duration": None,
            "format": path.suffix.lower().lstrip(".").upper()}
    try:
        info["size_bytes"] = path.stat().st_size
    except OSError:
        pass
    try:
        import soundfile as sf
        i = sf.info(str(path))
        info.update(sample_rate=i.samplerate, channels=i.channels,
                    duration=i.frames / float(i.samplerate))
    except Exception:
        pass
    return info


def ignored_categories(groups):
    return {c for g in groups for c in BACKGROUND_GROUPS.get(g, [])}


def filter_ranking(ranking, groups):
    """apply_ignore() with group names instead of category names."""
    return apply_ignore(ranking, ignored_categories(groups))


class Engine:
    """Thread-safe wrapper: call load() once (in a worker thread)."""

    def __init__(self, model_path=None):
        self.model_path = model_path
        self.model = None
        self.embedder = None
        self.classes = []
        self.error = None
        self.load_seconds = None
        self._lock = threading.Lock()
        self.custom = CustomSounds()

    @property
    def ready(self):
        return self.model is not None and self.embedder is not None

    def load(self):
        t0 = time.time()
        try:
            self.model = load_classifier(self.model_path)
            self.embedder = PannsEmbedder()
            self.classes = [str(c) for c in self.model.classes_]
            self.error = None
        except Exception as exc:
            self.model = self.embedder = None
            self.error = str(exc)
            raise
        finally:
            self.load_seconds = time.time() - t0

    # ------------------------------------------------------------------
    def rank_audio(self, audio_32k, highpass_hz=None):
        """(category, score) pairs: confident extra sounds, then the 50."""
        return merge(*self.scores(audio_32k, highpass_hz))

    def scores(self, audio_32k, highpass_hz=None):
        """(50-category ranking, {extra sound: model score}, similarity)."""
        if not self.ready:
            raise RuntimeError("Model is not loaded yet.")
        audio = np.asarray(audio_32k, dtype=np.float32)
        if highpass_hz:
            audio = highpass(audio, PANNS_SR, highpass_hz)
        with self._lock:
            proba, extra, near = self.embedder.scores(self.model, audio)
            extra = {**extra,
                     **self.custom.match(self.embedder.last_embedding)}
        order = np.argsort(proba)[::-1]
        return [(self.classes[i], float(proba[i])) for i in order], extra, near

    def examples(self, audio_32k, highpass_hz=None, seconds=5.0):
        """One embedding per non-silent piece, for teaching a sound."""
        audio = np.asarray(audio_32k, dtype=np.float32)
        if highpass_hz:
            audio = highpass(audio, PANNS_SR, highpass_hz)
        step = int(seconds * PANNS_SR)
        out = []
        for start in range(0, audio.size, step):
            chunk = audio[start:start + step]
            if chunk.size < PANNS_SR and out:
                break
            if np.sqrt(np.mean(chunk ** 2)) >= SILENCE_RMS:
                with self._lock:
                    out.append(self.embedder.embed(chunk))
        if not out:
            raise ValueError("The recording is silent or almost silent.")
        return np.stack(out)

    def analyze_file(self, path, highpass_hz=None, segment_seconds=5.0,
                     progress=None, with_timeline=True):
        """
        Whole-file ranking plus a timeline of fixed-length segments.
        Returns a dict that the GUI, history and exports all use.
        """
        path = Path(path)
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type '{path.suffix}'. "
                             f"Use: {', '.join(SUPPORTED_EXTENSIONS)}")
        t0 = time.time()
        audio = load_audio_file(path)
        duration = audio.size / PANNS_SR
        if audio.size == 0 or np.sqrt(np.mean(audio ** 2)) < SILENCE_RMS:
            raise ValueError("Audio is silent or almost silent.")

        ranking = self.rank_audio(audio, highpass_hz)

        seg_len = int(segment_seconds * PANNS_SR)
        starts = list(range(0, audio.size, seg_len)) if with_timeline else []
        timeline = []
        for k, start in enumerate(starts):
            chunk = audio[start:start + seg_len]
            if chunk.size < PANNS_SR and timeline:     # merge tiny tail
                timeline[-1]["end"] = audio.size / PANNS_SR
                break
            seg = {"start": start / PANNS_SR,
                   "end": (start + chunk.size) / PANNS_SR}
            if np.sqrt(np.mean(chunk ** 2)) < SILENCE_RMS:
                seg.update(status="quiet", ranking=[])
            else:
                seg.update(status="sound",
                           ranking=self.rank_audio(chunk, highpass_hz)[:10])
            timeline.append(seg)
            if progress:
                progress(k + 1, len(starts))

        return {
            "path": str(path), "name": path.name,
            "duration": duration, "ranking": ranking, "timeline": timeline,
            "highpass_hz": highpass_hz or None,
            "segment_seconds": segment_seconds,
            "seconds": time.time() - t0,
            "analyzed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
