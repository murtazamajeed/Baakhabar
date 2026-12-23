"""Sounds the user taught the app: a few example embeddings per name."""

import threading
import zipfile
from pathlib import Path

import numpy as np

from .config import APP_DATA
from baakhabar_extra import TAUGHT, slug
from baakhabar_panns import backend

PATH = APP_DATA / "taught_sounds.npz"
# Cosine similarity an input needs to one example. Measured on ESC-50 test
# embeddings: with 3 examples, 74% of other clips of the sound matched and
# 0.6% of unrelated clips matched wrongly (per taught sound).
MATCH_MIN = 0.85
# MN40: 84% matched and 0.5% wrong matches with 3 examples.
if backend() == "mn40":
    PATH = APP_DATA / "taught_sounds_mn40.npz"
    MATCH_MIN = 0.65


def _unit(x):
    x = np.atleast_2d(np.asarray(x, dtype=np.float32))
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


class CustomSounds:
    def __init__(self, path=PATH):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._names = []                      # one per example
        self._emb = None
        try:
            with np.load(self.path, allow_pickle=False) as d:
                self._names = [str(n) for n in d["names"]]
                self._emb = d["embeddings"].astype(np.float32)
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            # damaged file: keep a copy and start with no taught sounds
            self._names, self._emb = [], None
            try:
                self.path.replace(self.path.with_suffix(".damaged"))
            except OSError:
                pass

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name("taught_sounds.tmp.npz")
        np.savez(tmp, names=np.array(self._names, dtype=str),
                 embeddings=self._emb)
        tmp.replace(self.path)

    def add(self, name, embeddings):
        """Store examples under `name`. Returns the internal name."""
        key = slug(name)
        if not key:
            raise ValueError("Please type a name with letters or numbers.")
        if not key.startswith(TAUGHT):
            key = TAUGHT + key
        new = _unit(embeddings)
        with self._lock:
            self._emb = new if self._emb is None else np.concatenate(
                [self._emb, new])
            self._names += [key] * len(new)
            self._save()
        return key

    def delete(self, key):
        with self._lock:
            keep = [i for i, n in enumerate(self._names) if n != key]
            self._emb = self._emb[keep]
            self._names = [self._names[i] for i in keep]
            self._save()

    def counts(self):
        """{name: number of examples}."""
        with self._lock:
            return {n: self._names.count(n) for n in sorted(set(self._names))}

    def match(self, embedding):
        """{name: similarity} for taught sounds close enough to report."""
        with self._lock:
            if not self._names:
                return {}
            sim = self._emb @ _unit(embedding)[0]
            best = {}
            for n, s in zip(self._names, sim):
                best[n] = max(float(s), best.get(n, -1.0))
        return {n: s for n, s in best.items() if s >= MATCH_MIN}
