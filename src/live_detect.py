"""
Baakhabar - live sound detection from the microphone (PANNs model).

Every --hop seconds the last --window seconds of microphone audio are
classified into one of the 50 categories and printed with probabilities.
Probabilities of the last --smooth windows are averaged so the display
does not flicker.

Requires:  pip install sounddevice

    python src/live_detect.py                  # default microphone
    python src/live_detect.py --list-devices   # show input devices
    python src/live_detect.py --device 2 --window 4 --hop 1
    python src/live_detect.py --log outputs\\live_log.csv

Stop with Ctrl+C. The GUI (src/app.py, "Live Mic" tab) uses the same
LiveDetector class.

Limits: the model was trained on single-sound clips. When several sounds
happen at once it reports the most dominant one; sounds outside the 50
categories are still mapped to the closest category (watch for low
probability).
"""

import argparse
import csv
import queue
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baakhabar_panns import (  # noqa: E402
    PANNS_SR, PannsEmbedder, highpass, load_classifier,
)
from baakhabar_extra import merge  # noqa: E402

SILENCE_RMS = 0.003       # below this the window is reported as quiet
LOW_CONFIDENCE = 0.50


class LiveDetector:
    """Microphone -> rolling window -> PANNs embedding -> 50-class probs."""

    def __init__(self, device=None, window=4.0, hop=1.0, smooth=2, top=3,
                 model_path=None):
        import sounddevice as sd

        self.sd = sd
        if device is not None and str(device).isdigit():
            device = int(device)
        self.device = device
        self.window = min(max(float(window), 1.0), 10.0)
        self.hop = min(max(float(hop), 0.5), 5.0)
        self.smooth = min(max(int(smooth), 1), 10)
        self.top = min(max(int(top), 1), 5)

        self.model = load_classifier(model_path)
        self.embedder = PannsEmbedder()
        self.classes = [str(c) for c in self.model.classes_]
        # Set to e.g. 150 (Hz) at any time to remove wind rumble before
        # analysis; None = off. Read on every prediction.
        self.highpass_hz = None

        self.sr_in = self._pick_samplerate()
        self._resample = None
        if self.sr_in != PANNS_SR:
            import librosa
            self._resample = lambda x: librosa.resample(
                x, orig_sr=self.sr_in, target_sr=PANNS_SR)

    def _pick_samplerate(self):
        try:
            self.sd.check_input_settings(device=self.device,
                                         samplerate=PANNS_SR, channels=1,
                                         dtype="float32")
            return PANNS_SR
        except Exception:
            info = self.sd.query_devices(self.device, kind="input")
            return int(info["default_samplerate"])

    def run(self, on_result, stop_event, on_audio=None):
        """
        Block until stop_event is set. If given, on_audio(chunk) is called
        with every raw microphone chunk (~0.1 s, float32, mic sample rate)
        for level meters / waveforms. Calls on_result(dict) with:
            status : "buffering" | "quiet" | "sound"
            time, rms, seconds (inference time),
            filled (seconds buffered), top [(category, probability), ...]
            ranking : all 50 (category, probability), high to low
            highpass : cutoff used (Hz) or None
        """
        win_len = int(self.window * self.sr_in)
        hop_len = int(self.hop * self.sr_in)
        buffer = np.zeros(win_len, dtype=np.float32)
        filled = 0
        audio_q = queue.Queue()
        recent = deque(maxlen=self.smooth)

        def callback(indata, frames, time_info, status):
            audio_q.put(indata[:, 0].copy())

        with self.sd.InputStream(device=self.device, channels=1,
                                 samplerate=self.sr_in, dtype="float32",
                                 blocksize=int(0.1 * self.sr_in),
                                 callback=callback):
            pending, pending_len = [], 0
            while not stop_event.is_set():
                try:
                    chunk = audio_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if on_audio is not None:
                    on_audio(chunk)
                pending.append(chunk)
                pending_len += chunk.size
                if pending_len < hop_len:
                    continue

                new = np.concatenate(pending)[-win_len:]
                pending, pending_len = [], 0
                buffer = np.roll(buffer, -new.size)
                buffer[-new.size:] = new
                filled = min(win_len, filled + new.size)

                result = {"time": datetime.now().strftime("%H:%M:%S"),
                          "filled": filled / self.sr_in, "top": [],
                          "ranking": [], "highpass": self.highpass_hz,
                          "rms": float(np.sqrt(np.mean(buffer ** 2))),
                          "seconds": 0.0}
                if filled < win_len:
                    result["status"] = "buffering"
                elif result["rms"] < SILENCE_RMS:
                    recent.clear()
                    result["status"] = "quiet"
                else:
                    t0 = time.time()
                    audio = self._resample(buffer) if self._resample else buffer
                    cutoff = self.highpass_hz
                    if cutoff:
                        audio = highpass(audio, PANNS_SR, cutoff)
                    recent.append(self.embedder.scores(self.model, audio))
                    proba = np.mean([p for p, _, _ in recent], axis=0)
                    extra = {n: float(np.mean([e[n] for _, e, _ in recent]))
                             for n in recent[-1][1]}
                    order = np.argsort(proba)[::-1]
                    result["ranking"] = merge(
                        [(self.classes[i], float(proba[i])) for i in order],
                        extra, float(np.mean([s for _, _, s in recent])))
                    result["top"] = result["ranking"][:self.top]
                    result["status"] = "sound"
                    result["seconds"] = time.time() - t0
                on_result(result)


def main():
    parser = argparse.ArgumentParser(description="Baakhabar live detector")
    parser.add_argument("--device", default=None,
                        help="Input device index or name (default: system).")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--window", type=float, default=4.0,
                        help="Seconds of audio per prediction (1-10).")
    parser.add_argument("--hop", type=float, default=1.0,
                        help="Seconds between predictions (0.5-5).")
    parser.add_argument("--smooth", type=int, default=2,
                        help="Average probabilities over N windows (1-10).")
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--log", default=None,
                        help="Optional CSV file to save every prediction.")
    parser.add_argument("--model", default=None)
    parser.add_argument("--highpass", type=float, default=0,
                        help="Remove rumble below this many Hz (e.g. 150 "
                             "for wind). 0 = off.")
    args = parser.parse_args()

    try:
        import sounddevice as sd
    except ImportError:
        print("sounddevice is not installed. Run:  pip install sounddevice")
        return 1
    except OSError as error:
        print("The audio system could not be loaded:", error)
        return 1

    if args.list_devices:
        print(sd.query_devices())
        return 0

    print("Loading model...")
    try:
        detector = LiveDetector(args.device, args.window, args.hop,
                                args.smooth, max(args.top, 1), args.model)
    except Exception as error:
        print("Could not start:", error)
        return 1
    if args.highpass > 0:
        detector.highpass_hz = args.highpass

    log_file = writer = None
    if args.log:
        log_path = Path(args.log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(log_path, "a", newline="", encoding="utf-8")
        writer = csv.writer(log_file)
        if log_path.stat().st_size == 0:
            writer.writerow(["time", "rms", "top1", "p1", "top2", "p2",
                             "top3", "p3"])

    def show(r):
        if r["status"] == "buffering":
            print(f"  buffering... {r['filled']:.1f}/{detector.window:g} s",
                  end="\r")
            return
        if r["status"] == "quiet":
            print(f"[{r['time']}] (quiet){' ' * 50}")
            row = [r["time"], f"{r['rms']:.5f}", "quiet"]
        else:
            name, p = r["top"][0]
            flag = "" if p >= LOW_CONFIDENCE else " ?"
            rest = "  ".join(f"{n} {q:.0%}" for n, q in r["top"][1:])
            print(f"[{r['time']}] {name.upper():18s} {p:5.0%}{flag:2s} | "
                  f"{rest}   ({r['seconds']:.2f}s)")
            row = [r["time"], f"{r['rms']:.5f}"] + [
                v for n, q in r["top"] for v in (n, f"{q:.4f}")]
        if writer:
            writer.writerow(row)
            log_file.flush()

    print(f"\nListening (mic {detector.sr_in} Hz, window "
          f"{detector.window:g} s, hop {detector.hop:g} s). "
          "Press Ctrl+C to stop.\n")
    stop = threading.Event()
    try:
        detector.run(show, stop)
    except KeyboardInterrupt:
        print("\nStopped.")
    except Exception as error:
        print("\nMicrophone error:", error)
        return 1
    finally:
        stop.set()
        if log_file:
            log_file.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
