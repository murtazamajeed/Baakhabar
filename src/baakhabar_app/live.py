"""
Live microphone session using the shared Engine (model loaded once).
Runs in a background thread; reports through callbacks.
"""

import queue
import threading
import time
import wave
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

from . import config  # noqa: F401
from baakhabar_panns import PANNS_SR  # noqa: E402
from baakhabar_extra import merge  # noqa: E402

SILENCE_RMS = 0.003


def list_input_devices():
    """[(index, name, default_samplerate)] of microphones."""
    try:
        import sounddevice as sd
        out = []
        for i, d in enumerate(sd.query_devices()):
            if d.get("max_input_channels", 0) > 0:
                out.append((i, d["name"], int(d["default_samplerate"])))
        return out
    except Exception:
        return []


def save_wav(path, audio, sr):
    """Write mono float audio as 16-bit WAV (standard library only)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())
    return path


class LiveSession:
    """
    on_audio(chunk, sr)  : every ~0.1 s of raw microphone audio
    on_result(dict)      : every `hop` seconds, keys:
        status (buffering|quiet|sound), time, rms, filled, ranking,
        seconds, highpass
    on_error(str), on_stopped()
    """

    def __init__(self, engine, device=None, window=4.0, hop=1.0, smooth=2,
                 highpass_hz=None):
        self.engine = engine
        self.device = device
        self.window = float(min(max(window, 1.0), 10.0))
        self.hop = float(min(max(hop, 0.5), 5.0))
        self.smooth = int(min(max(smooth, 1), 10))
        self.highpass_hz = highpass_hz          # may be changed while running
        self.sr_in = None
        self._stop = threading.Event()
        self._thread = None
        self._rec_lock = threading.Lock()
        self._rec = None                        # list of chunks while recording

    # -------------------------------------------------------- recording
    @property
    def recording(self):
        return self._rec is not None

    def start_recording(self):
        with self._rec_lock:
            self._rec = []

    def stop_recording(self, path):
        with self._rec_lock:
            chunks, self._rec = self._rec, None
        if not chunks:
            return None
        return save_wav(path, np.concatenate(chunks), self.sr_in or PANNS_SR)

    # ---------------------------------------------------------- control
    def start(self, on_audio, on_result, on_error, on_stopped):
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, args=(on_audio, on_result, on_error,
                                    on_stopped), daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()

    def is_running(self):
        return self._thread is not None and self._thread.is_alive()

    def _pick_samplerate(self, sd):
        try:
            sd.check_input_settings(device=self.device, samplerate=PANNS_SR,
                                    channels=1, dtype="float32")
            return PANNS_SR
        except Exception:
            info = sd.query_devices(self.device, kind="input")
            return int(info["default_samplerate"])

    def _run(self, on_audio, on_result, on_error, on_stopped):
        try:
            import sounddevice as sd
            self.sr_in = self._pick_samplerate(sd)
            resample = None
            if self.sr_in != PANNS_SR:
                import librosa
                sr_in = self.sr_in
                resample = lambda x: librosa.resample(  # noqa: E731
                    x, orig_sr=sr_in, target_sr=PANNS_SR)
            win_len = int(self.window * self.sr_in)
            hop_len = int(self.hop * self.sr_in)
            buf = np.zeros(win_len, dtype=np.float32)
            filled = 0
            q = queue.Queue()
            recent = deque(maxlen=self.smooth)

            def cb(indata, frames, t, status):
                q.put(indata[:, 0].copy())

            with sd.InputStream(device=self.device, channels=1,
                                samplerate=self.sr_in, dtype="float32",
                                blocksize=int(0.1 * self.sr_in), callback=cb):
                pending, plen = [], 0
                while not self._stop.is_set():
                    try:
                        chunk = q.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    on_audio(chunk, self.sr_in)
                    with self._rec_lock:
                        if self._rec is not None:
                            self._rec.append(chunk)
                    pending.append(chunk)
                    plen += chunk.size
                    if plen < hop_len:
                        continue
                    new = np.concatenate(pending)[-win_len:]
                    pending, plen = [], 0
                    buf = np.roll(buf, -new.size)
                    buf[-new.size:] = new
                    filled = min(win_len, filled + new.size)
                    r = {"time": datetime.now().strftime("%H:%M:%S"),
                         "rms": float(np.sqrt(np.mean(buf ** 2))),
                         "filled": filled / self.sr_in, "ranking": [],
                         "seconds": 0.0, "highpass": self.highpass_hz}
                    if filled < win_len:
                        r["status"] = "buffering"
                    elif r["rms"] < SILENCE_RMS:
                        recent.clear()
                        r["status"] = "quiet"
                    else:
                        t0 = time.time()
                        audio = resample(buf) if resample else buf
                        recent.append(self.engine.scores(audio,
                                                         self.highpass_hz))
                        fifty = [dict(f) for f, _, _ in recent]
                        avg = {c: float(np.mean([d[c] for d in fifty]))
                               for c in fifty[-1]}
                        # A taught sound is only listed in windows where it
                        # matched: do not count the others as zero.
                        extra = {n: float(np.mean([e[n] for _, e, _ in recent
                                                   if n in e]))
                                 for n in recent[-1][1]}
                        r["ranking"] = merge(
                            sorted(avg.items(), key=lambda kv: -kv[1]), extra,
                            float(np.mean([n for _, _, n in recent])))
                        r["status"] = "sound"
                        r["audio"] = np.array(audio, dtype=np.float32)
                        r["seconds"] = time.time() - t0
                    on_result(r)
        except Exception as exc:
            on_error(str(exc) or exc.__class__.__name__)
        finally:
            on_stopped()
