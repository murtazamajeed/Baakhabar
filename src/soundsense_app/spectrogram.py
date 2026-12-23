"""Mel spectrogram and waveform envelope in pure NumPy (for display)."""

import numpy as np


def _mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_inv(m):
    return 700.0 * (10 ** (m / 2595.0) - 1.0)


def mel_filterbank(sr, n_fft, n_mels=96, fmin=20.0, fmax=None):
    fmax = fmax or sr / 2
    bins = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mel_pts = np.linspace(_mel(fmin), _mel(fmax), n_mels + 2)
    hz = _mel_inv(mel_pts)
    fb = np.zeros((n_mels, bins.size), dtype=np.float32)
    for i in range(n_mels):
        lo, mid, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (bins - lo) / max(mid - lo, 1e-9)
        down = (hi - bins) / max(hi - mid, 1e-9)
        fb[i] = np.clip(np.minimum(up, down), 0, None)
    return fb


def mel_spectrogram_db(audio, sr, n_fft=1024, hop=None, n_mels=96,
                       max_frames=1500, top_db=80.0):
    """
    Returns (S_db [n_mels, frames], fmax). Values in dB relative to the
    loudest bin, clipped to [-top_db, 0]. Long files use a larger hop so
    the image never exceeds max_frames columns.
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size < n_fft:
        audio = np.pad(audio, (0, n_fft - audio.size))
    if hop is None:
        hop = max(256, int(np.ceil((audio.size - n_fft) / max_frames)))
    n_frames = 1 + (audio.size - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = audio[idx] * np.hanning(n_fft).astype(np.float32)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    fmax = min(sr / 2, 16000.0)
    mel = mel_filterbank(sr, n_fft, n_mels, fmax=fmax) @ power.T
    db = 10 * np.log10(np.maximum(mel, 1e-10))
    db -= db.max()
    return np.clip(db, -top_db, 0).astype(np.float32), fmax


def envelope(audio, columns=1200):
    """(mins, maxs) of the waveform in `columns` equal chunks."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return np.zeros(1), np.zeros(1)
    columns = int(max(1, min(columns, audio.size)))
    usable = audio[: audio.size // columns * columns].reshape(columns, -1)
    return usable.min(axis=1), usable.max(axis=1)


class LiveMel:
    """Absolute-level mel columns for a scrolling live spectrogram."""

    def __init__(self, sr, n_fft=1024, hop=512, n_mels=64, columns=200):
        self.sr, self.n_fft, self.hop = sr, n_fft, hop
        self.fmax = min(sr / 2, 16000.0)
        self.fb = mel_filterbank(sr, n_fft, n_mels, fmax=self.fmax)
        self.window = np.hanning(n_fft).astype(np.float32)
        self.image = np.full((n_mels, columns), -100.0, dtype=np.float32)
        self._tail = np.zeros(0, dtype=np.float32)

    def push(self, chunk):
        """Add audio; returns the updated image (n_mels x columns) in dBFS."""
        audio = np.concatenate([self._tail, np.asarray(chunk, np.float32)])
        n = 0 if audio.size < self.n_fft else \
            1 + (audio.size - self.n_fft) // self.hop
        if n:
            idx = (np.arange(self.n_fft)[None, :]
                   + self.hop * np.arange(n)[:, None])
            spec = np.abs(np.fft.rfft(audio[idx] * self.window, axis=1)) ** 2
            spec /= (self.window.sum() ** 2) / 4      # full-scale sine ~ 0 dB
            db = 10 * np.log10(np.maximum(self.fb @ spec.T, 1e-10))
            db = np.clip(db, -100, 0)
            k = min(n, self.image.shape[1])
            self.image = np.roll(self.image, -k, axis=1)
            self.image[:, -k:] = db[:, -k:]
            audio = audio[n * self.hop:]
        self._tail = audio[-self.n_fft:]
        return self.image
