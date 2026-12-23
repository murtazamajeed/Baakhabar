"""
Baakhabar - desktop GUI.

Tab 1 "Audio File": choose a file; it is analysed by
    src/predict_audio_panns.py (run as a subprocess).
Tab 2 "Live Mic": live detection from the microphone using
    LiveDetector from src/live_detect.py (runs in a background thread).

    python src/app.py
"""

import os
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from collections import deque
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

ROOT = Path(__file__).resolve().parent.parent
PREDICT_SCRIPT = ROOT / "src" / "predict_audio_panns.py"
sys.path.insert(0, str(ROOT / "src"))
from baakhabar_panns import (  # noqa: E402
    BACKGROUND_GROUPS, WIND_HIGHPASS_HZ, apply_ignore,
)
from baakhabar_panns import backend, model_name  # noqa: E402
from baakhabar_extra import UNKNOWN  # noqa: E402

BG = "#f3f6fa"
CARD = "white"
BLUE = "#174ea6"
MUTED = "#617086"
LOW_CONFIDENCE = 0.50
LIVE_WAVE_SECONDS = 4          # seconds of mic audio shown in the waveform
ENV_POINTS = 20                # min/max points per ~0.1 s mic chunk
DB_FLOOR = -60.0               # level meter range: DB_FLOOR .. 0 dBFS
IMG_DIR = ROOT / "assets" / "category_images"
IMG_BOX = (150, 110)           # max photo size shown next to a result
ACCURACY_JSON = (
    ROOT / "data" / "processed" / "mn40" / "summary.json"
    if backend() == "mn40"
    else ROOT / "outputs" / "panns_v1" / "gui_accuracy_summary.json")


def load_accuracy():
    """Held-out accuracy + per-category reliability (may be missing)."""
    try:
        import json
        return json.loads(ACCURACY_JSON.read_text(encoding="utf-8"))
    except Exception:
        return None


ACCURACY = load_accuracy()


class CategoryImages:
    """Loads assets/category_images/<category>.jpg|png (cached)."""

    def __init__(self):
        self.cache = {}

    def get(self, category):
        if category in self.cache:
            return self.cache[category]
        photo = None
        for ext in (".jpg", ".png", ".jpeg"):
            path = IMG_DIR / f"{category}{ext}"
            if path.is_file():
                try:
                    from PIL import Image, ImageTk
                    img = Image.open(path).convert("RGB")
                    img.thumbnail(IMG_BOX)
                    photo = ImageTk.PhotoImage(img)
                except Exception:
                    photo = None
                break
        self.cache[category] = photo
        return photo


def overall_accuracy_text():
    if not ACCURACY:
        return "Accuracy summary not found"
    o = ACCURACY["overall_heldout"]
    return ("Tested accuracy: "
            + "  |  ".join(f"{k} {v['accuracy']:.1%}" for k, v in o.items()))


def class_reliability_text(category):
    """'When the model says X it is right N% of the time.'"""
    if not ACCURACY:
        return ""
    if category == "unknown_sound":
        return "This sound is unknown to this application."
    if category not in ACCURACY["per_class"]:
        return "Extra sound from the model: accuracy not measured yet."
    c = ACCURACY["per_class"][category]
    return (f"When the model says \"{pretty(category)}\", it was right "
            f"{c['precision']:.0%} of the time in testing "
            f"({c['times_predicted']} predictions).")


def pretty(name):
    return name.replace("_", " ").title()


class BaakhabarApp:
    def __init__(self, root):
        self.root = root
        self.root.title("BAAKHABAR | Audio Recognition")
        self.root.geometry("860x940")
        if os.name == "nt":
            try:
                self.root.state("zoomed")   # open maximised on Windows
            except tk.TclError:
                pass
        self.root.minsize(700, 700)
        self.root.configure(bg=BG)

        self.selected_file = None
        self.live_thread = None
        self.live_stop = threading.Event()
        self.live_queue = queue.Queue()
        self.last_logged = None
        self.history_entries = []   # aligned with self.file_history rows
        self.wave_audio = None
        self.wave_sr = None
        self.play_start = None
        self.load_token = 0
        self.images = CategoryImages()
        self.filter_vars = {g: tk.BooleanVar(value=False)
                            for g in BACKGROUND_GROUPS}
        self.wind_filter = tk.BooleanVar(value=False)
        self.last_ranking = None       # full ranking of the shown file
        self.live_detector = None
        self.live_img_cat = None
        self.live_env = deque(maxlen=LIVE_WAVE_SECONDS * 10 * ENV_POINTS)
        self.live_level_db = None

        self.setup_styles()
        self.build_header_footer()
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True, padx=25, pady=(15, 10))
        file_tab = tk.Frame(notebook, bg=BG)
        live_tab = tk.Frame(notebook, bg=BG)
        notebook.add(file_tab, text="   Audio File   ")
        notebook.add(live_tab, text="   Live Mic   ")
        self.build_file_tab(file_tab)
        self.build_live_tab(live_tab)

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(100, self.poll_live_queue)

    # ------------------------------------------------------------ layout
    def setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Predict.TButton", font=("Segoe UI", 11, "bold"),
                        padding=12, background=BLUE, foreground="white")
        style.map("Predict.TButton",
                  background=[("active", "#123d83"), ("disabled", "#9aaac0")])
        style.configure("Stop.TButton", font=("Segoe UI", 11, "bold"),
                        padding=12, background="#b3261e", foreground="white")
        style.map("Stop.TButton", background=[("active", "#8c1d18")])
        style.configure("Browse.TButton", font=("Segoe UI", 10), padding=9)
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", font=("Segoe UI", 10, "bold"),
                        padding=(14, 7))

    def card(self, parent, title):
        frame = tk.Frame(parent, bg=CARD, highlightbackground="#dce3ed",
                         highlightthickness=1)
        tk.Label(frame, text=title, bg=CARD, fg="#66758b",
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=18,
                                                    pady=(14, 5))
        return frame

    def build_header_footer(self):
        header = tk.Frame(self.root, bg="#163b69", height=100)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="BAAKHABAR", bg="#163b69", fg="white",
                 font=("Segoe UI", 22, "bold")).pack(anchor="w", padx=35,
                                                     pady=(18, 2))
        tk.Label(header, text="Environmental Sound Classification System",
                 bg="#163b69", fg="#d9e7f8",
                 font=("Segoe UI", 11)).pack(anchor="w", padx=37)

        footer = tk.Frame(self.root, bg="#e8edf4")
        footer.pack(fill="x", side="bottom")
        tk.Label(footer,
                 text=overall_accuracy_text() + f"   •   {model_name()} + "
                      "Logistic Regression  |  50 Categories",
                 bg="#e8edf4", fg="#52647b",
                 font=("Segoe UI", 9)).pack(pady=9)

    def build_filter_card(self, parent, note):
        """Ignore-group checkboxes + wind filter. Both tabs share the same
        variables, so ticking a box in one tab ticks it in the other."""
        box = self.card(parent, "BACKGROUND FILTERS")
        row = tk.Frame(box, bg=CARD)
        row.pack(fill="x", padx=14)
        tk.Label(row, text="Ignore:", bg=CARD, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(side="left", padx=(4, 6))
        for group, cats in BACKGROUND_GROUPS.items():
            tk.Checkbutton(row, text=group, variable=self.filter_vars[group],
                           command=self.on_filter_change, bg=CARD,
                           activebackground=CARD, font=("Segoe UI", 9)
                           ).pack(side="left")
        row2 = tk.Frame(box, bg=CARD)
        row2.pack(fill="x", padx=14, pady=(2, 10))
        tk.Checkbutton(row2, text=f"Reduce wind rumble (cut below "
                                  f"{WIND_HIGHPASS_HZ} Hz)",
                       variable=self.wind_filter,
                       command=self.on_wind_filter_change, bg=CARD,
                       activebackground=CARD, font=("Segoe UI", 9)
                       ).pack(side="left")
        tk.Label(row2, text=note, bg=CARD, fg=MUTED,
                 font=("Segoe UI", 8)).pack(side="left", padx=8)
        return box

    def ignored_categories(self):
        return {c for g, cats in BACKGROUND_GROUPS.items()
                if self.filter_vars[g].get() for c in cats}

    def ignored_groups_text(self):
        return ", ".join(g for g in BACKGROUND_GROUPS
                         if self.filter_vars[g].get())

    def on_filter_change(self):
        # File tab: re-filter the last result instantly (no re-analysis).
        if self.last_ranking:
            self.show_result(self.last_ranking)
        # Live tab: applied automatically to the next update.

    def on_wind_filter_change(self):
        on = self.wind_filter.get()
        if self.live_detector is not None:
            self.live_detector.highpass_hz = WIND_HIGHPASS_HZ if on else None
        if self.last_ranking:
            self.status_label.config(
                text="Wind filter changed - press Analyze Audio again to "
                     "apply it to this file.")

    def build_file_tab(self, tab):
        main = tk.Frame(tab, bg=BG)
        main.pack(fill="both", expand=True, padx=15, pady=15)

        file_card = self.card(main, "SELECTED AUDIO")
        file_card.pack(fill="x", pady=(0, 14))
        self.file_label = tk.Label(file_card, text="No audio file selected",
                                   bg=CARD, fg="#263b57",
                                   font=("Segoe UI", 10), anchor="w",
                                   wraplength=620)
        self.file_label.pack(fill="x", padx=18, pady=(0, 6))

        self.wave = tk.Canvas(file_card, height=70, bg="#f7f9fc",
                              highlightthickness=0)
        self.wave.pack(fill="x", padx=18, pady=(0, 8))
        self.wave.bind("<Configure>", lambda e: self.draw_waveform())
        self.wave.bind("<Button-1>", self.seek_click)

        row = tk.Frame(file_card, bg=CARD)
        row.pack(fill="x", padx=18, pady=(0, 12))
        ttk.Button(row, text="Browse Audio File", style="Browse.TButton",
                   command=self.browse_file).pack(side="left")
        self.play_button = ttk.Button(row, text="\u25B6  Play",
                                      style="Browse.TButton",
                                      command=self.toggle_play,
                                      state="disabled")
        # Play and Analyze appear only after a file is selected.
        self.time_label = tk.Label(row, text="", bg=CARD, fg=MUTED,
                                   font=("Segoe UI", 10))
        self.controls_shown = False

        self.predict_button = ttk.Button(main, text="Analyze Audio",
                                         style="Predict.TButton",
                                         command=self.start_prediction)
        self.file_card = file_card
        self.build_filter_card(
            main, "(file: applies on next Analyze)").pack(fill="x",
                                                         pady=(14, 0))

        result_card = self.card(main, "PREDICTION RESULT")
        result_card.pack(fill="x", pady=(14, 0))
        self.result_card = result_card
        top_row = tk.Frame(result_card, bg=CARD)
        top_row.pack(fill="x", padx=18)
        self.result_img = tk.Label(top_row, bg=CARD)
        self.result_img.pack(side="left", padx=(0, 14))
        texts = tk.Frame(top_row, bg=CARD)
        texts.pack(side="left", fill="x", expand=True)
        self.result_label = tk.Label(texts, text="Waiting for audio...",
                                     bg=CARD, fg=BLUE,
                                     font=("Segoe UI", 23, "bold"))
        self.result_label.pack(anchor="w")
        self.prob_label = tk.Label(texts, text="", bg=CARD,
                                   fg="#263b57", font=("Segoe UI", 11),
                                   justify="left")
        self.prob_label.pack(anchor="w", pady=(2, 4))
        self.acc_label = tk.Label(result_card, text="", bg=CARD,
                                  fg="#1e6b3a", font=("Segoe UI", 10, "bold"),
                                  justify="left", wraplength=640)
        self.acc_label.pack(anchor="w", padx=18, pady=(0, 4))
        self.status_label = tk.Label(result_card,
                                     text="Upload an audio file to begin.",
                                     bg=CARD, fg=MUTED, font=("Segoe UI", 10))
        self.status_label.pack(anchor="w", padx=18, pady=(0, 14))

        hist_card = self.card(main, "RECENT FILES")
        hist_card.pack(fill="both", expand=True, pady=(14, 0))
        tk.Label(hist_card, text="Double-click a row to open that file "
                                 "again.",
                 bg=CARD, fg=MUTED, font=("Segoe UI", 9)).pack(
            anchor="w", padx=18, pady=(0, 4))
        self.file_history = tk.Listbox(hist_card, height=5, bd=0,
                                       highlightthickness=0,
                                       font=("Consolas", 10), fg="#263b57")
        self.file_history.pack(fill="both", expand=True, padx=18,
                               pady=(0, 14))
        self.file_history.bind("<Double-Button-1>", self.open_history_item)

    def add_file_history(self, audio_path, text, category=None, tops=None):
        name = Path(audio_path).name
        if len(name) > 28:
            name = name[:25] + "..."
        stamp = datetime.now().strftime("%H:%M:%S")
        self.file_history.insert(0, f"{stamp}  {name:28s}  {text}")
        self.file_history.delete(50, tk.END)
        self.history_entries.insert(0, {"path": Path(audio_path),
                                        "category": category,
                                        "tops": tops or []})
        del self.history_entries[50:]

    def open_history_item(self, event=None):
        sel = self.file_history.curselection()
        if not sel or sel[0] >= len(self.history_entries):
            return
        entry = self.history_entries[sel[0]]
        if not entry["path"].is_file():
            messagebox.showerror("File Not Found",
                                 f"This file no longer exists:\n"
                                 f"{entry['path']}")
            return
        self.select_file(entry["path"])
        if entry["category"] is not None and entry["tops"]:
            self.show_result(entry["tops"])
            self.status_label.config(text="Opened from history "
                                          "(saved result).")

    # ------------------------------------------------ waveform + playback
    def load_preview(self, path):
        self.stop_playback()
        self.wave_audio = None
        self.load_token += 1
        token = self.load_token
        self.play_button.config(state="disabled")
        self.time_label.config(text="Loading preview...")
        self.draw_waveform()

        def work():
            try:
                import librosa
                audio, sr = librosa.load(str(path), sr=None, mono=True)
                self.root.after(0, self.preview_ready, token, audio, sr, None)
            except Exception as exc:
                self.root.after(0, self.preview_ready, token, None, None,
                                str(exc))

        threading.Thread(target=work, daemon=True).start()

    def preview_ready(self, token, audio, sr, error):
        if token != self.load_token:
            return  # a newer file was selected meanwhile
        if error or audio is None or len(audio) == 0:
            self.time_label.config(text="Preview not available")
            return
        self.wave_audio, self.wave_sr = audio, sr
        self.play_button.config(state="normal")
        self.time_label.config(text=f"0:00 / {self.fmt(len(audio) / sr)}")
        self.draw_waveform()

    @staticmethod
    def fmt(seconds):
        seconds = max(0, int(seconds))
        return f"{seconds // 60}:{seconds % 60:02d}"

    def draw_waveform(self, progress=None):
        c = self.wave
        c.delete("all")
        w = max(c.winfo_width(), 200)
        h = int(c.cget("height"))
        mid = h / 2
        if self.wave_audio is None:
            c.create_line(0, mid, w, mid, fill="#cfd8e3")
            return
        import numpy as np
        audio = self.wave_audio
        cols = min(w, len(audio))
        chunks = np.array_split(audio[: len(audio) // cols * cols], cols)
        peak = max(float(np.max(np.abs(audio))), 1e-6)
        played = None if progress is None else int(progress * cols)
        for x, ch in enumerate(chunks):
            lo, hi = float(ch.min()) / peak, float(ch.max()) / peak
            color = "#174ea6" if played is not None and x <= played \
                else "#8fb0e3"
            c.create_line(x * w / cols, mid - hi * (mid - 3),
                          x * w / cols, mid - lo * (mid - 3) + 1, fill=color)
        if played is not None:
            c.create_line(played * w / cols, 0, played * w / cols, h,
                          fill="#b3261e", width=2)

    def toggle_play(self, offset=0.0):
        if self.play_start is not None:
            self.stop_playback()
            return
        if self.wave_audio is None:
            return
        try:
            import sounddevice as sd
        except ImportError:
            messagebox.showerror("Playback", "Install sounddevice:\n"
                                             "pip install sounddevice")
            return
        start = int(offset * self.wave_sr)
        sd.play(self.wave_audio[start:], self.wave_sr)
        self.play_start = time.time() - offset
        self.play_button.config(text="\u25A0  Stop")
        self.root.after(100, self.update_playback)

    def seek_click(self, event):
        if self.wave_audio is None:
            return
        frac = min(max(event.x / max(self.wave.winfo_width(), 1), 0.0), 1.0)
        self.stop_playback()
        self.toggle_play(offset=frac * len(self.wave_audio) / self.wave_sr)

    def update_playback(self):
        if self.play_start is None or self.wave_audio is None:
            return
        duration = len(self.wave_audio) / self.wave_sr
        elapsed = time.time() - self.play_start
        if elapsed >= duration:
            self.stop_playback()
            return
        self.time_label.config(
            text=f"{self.fmt(elapsed)} / {self.fmt(duration)}")
        self.draw_waveform(progress=elapsed / duration)
        self.root.after(100, self.update_playback)

    def stop_playback(self):
        if self.play_start is not None:
            try:
                import sounddevice as sd
                sd.stop()
            except Exception:
                pass
        self.play_start = None
        if hasattr(self, "play_button"):
            self.play_button.config(text="\u25B6  Play")
        if self.wave_audio is not None:
            self.time_label.config(
                text=f"0:00 / "
                     f"{self.fmt(len(self.wave_audio) / self.wave_sr)}")
            self.draw_waveform()

    def build_live_tab(self, tab):
        main = tk.Frame(tab, bg=BG)
        main.pack(fill="both", expand=True, padx=15, pady=15)

        tk.Label(main, text="Listen through the microphone and identify "
                            "sounds every second.",
                 bg=BG, fg=MUTED, font=("Segoe UI", 10)).pack(anchor="w",
                                                              pady=(0, 10))
        self.live_button = ttk.Button(main, text="Start Listening",
                                      style="Predict.TButton",
                                      command=self.toggle_live)
        self.live_button.pack(fill="x", pady=(0, 14))
        self.build_filter_card(main, "(applied live)").pack(fill="x",
                                                            pady=(0, 14))

        mic_card = self.card(main, "MICROPHONE INPUT")
        mic_card.pack(fill="x", pady=(0, 14))
        self.live_wave = tk.Canvas(mic_card, height=70, bg="#f7f9fc",
                                   highlightthickness=0)
        self.live_wave.pack(fill="x", padx=18, pady=(0, 6))
        self.live_wave.bind("<Configure>", lambda e: self.draw_live_wave())
        meter_row = tk.Frame(mic_card, bg=CARD)
        meter_row.pack(fill="x", padx=18, pady=(0, 12))
        tk.Label(meter_row, text="Intensity", bg=CARD, fg=MUTED,
                 font=("Segoe UI", 10)).pack(side="left")
        self.level_bar = tk.Canvas(meter_row, height=14, bg="#e6ebf2",
                                   highlightthickness=0)
        self.level_bar.pack(side="left", fill="x", expand=True, padx=10)
        self.level_label = tk.Label(meter_row, text="-- dB", width=16,
                                    anchor="w", bg=CARD, fg="#263b57",
                                    font=("Consolas", 10))
        self.level_label.pack(side="left")

        now_card = self.card(main, "HEARING NOW")
        now_card.pack(fill="x", pady=(0, 14))
        live_row = tk.Frame(now_card, bg=CARD)
        live_row.pack(fill="x", padx=18)
        self.live_img = tk.Label(live_row, bg=CARD)
        self.live_img.pack(side="left", padx=(0, 14))
        live_texts = tk.Frame(live_row, bg=CARD)
        live_texts.pack(side="left", fill="x", expand=True)
        self.live_label = tk.Label(live_texts, text="Not listening", bg=CARD,
                                   fg=BLUE, font=("Segoe UI", 26, "bold"))
        self.live_label.pack(anchor="w")
        self.live_top = tk.Label(live_texts, text="", bg=CARD, fg="#263b57",
                                 font=("Segoe UI", 11), justify="left")
        self.live_top.pack(anchor="w", pady=(2, 4))
        self.live_acc = tk.Label(now_card, text="", bg=CARD, fg="#1e6b3a",
                                 font=("Segoe UI", 10, "bold"),
                                 justify="left", wraplength=640)
        self.live_acc.pack(anchor="w", padx=18, pady=(0, 4))
        self.live_status = tk.Label(now_card,
                                    text="Press Start Listening to begin.",
                                    bg=CARD, fg=MUTED, font=("Segoe UI", 10))
        self.live_status.pack(anchor="w", padx=18, pady=(0, 14))

        hist_card = self.card(main, "RECENT DETECTIONS")
        hist_card.pack(fill="both", expand=True)
        self.history = tk.Listbox(hist_card, height=4, bd=0,
                                  highlightthickness=0,
                                  font=("Consolas", 10), fg="#263b57")
        self.history.pack(fill="both", expand=True, padx=18, pady=(0, 14))

    # --------------------------------------------------------- file tab
    def browse_file(self):
        file_path = filedialog.askopenfilename(
            title="Select an audio file",
            filetypes=[("Audio files", "*.wav *.mp3 *.flac *.ogg"),
                       ("WAV files", "*.wav"), ("All files", "*.*")])
        if file_path:
            self.select_file(Path(file_path))

    def show_file_controls(self):
        if self.controls_shown:
            return
        self.play_button.pack(side="left", padx=(10, 0))
        self.time_label.pack(side="left", padx=(12, 0))
        self.predict_button.pack(fill="x", pady=(14, 0),
                                 before=self.result_card)
        self.controls_shown = True

    def select_file(self, path):
        """Show the file with Play and Analyze; analysis waits for the
        Analyze button."""
        self.selected_file = Path(path)
        self.file_label.config(text=str(self.selected_file))
        self.show_file_controls()
        self.predict_button.config(state="normal")
        self.result_label.config(text="Ready to analyze")
        self.prob_label.config(text="")
        self.acc_label.config(text="")
        self.set_image(self.result_img, None)
        self.status_label.config(text="Press Play to listen, or Analyze "
                                      "Audio to identify the sound.")
        self.load_preview(self.selected_file)

    def start_prediction(self):
        if not self.selected_file:
            messagebox.showwarning("No Audio Selected",
                                   "Please select an audio file first.")
            return
        if not PREDICT_SCRIPT.exists():
            messagebox.showerror("Missing Predictor",
                                 f"Prediction script not found:\n"
                                 f"{PREDICT_SCRIPT}")
            return
        self.predict_button.config(state="disabled")
        self.result_label.config(text="Analyzing...")
        self.prob_label.config(text="")
        self.acc_label.config(text="")
        self.set_image(self.result_img, None)
        self.status_label.config(text="Loading model and analysing audio "
                                      "(10-20 s the first time)...")
        self.last_ranking = None
        hp = WIND_HIGHPASS_HZ if self.wind_filter.get() else 0
        threading.Thread(target=self.run_prediction,
                         args=(self.selected_file, hp), daemon=True).start()

    def run_prediction(self, audio_path, highpass_hz=0):
        try:
            cmd = [sys.executable, str(PREDICT_SCRIPT), str(audio_path),
                   "--top", "50"]
            if highpass_hz:
                cmd += ["--highpass", str(highpass_hz)]
            result = subprocess.run(
                cmd,
                cwd=str(ROOT), capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=180, check=False,
                creationflags=(subprocess.CREATE_NO_WINDOW
                               if os.name == "nt" else 0))
            out = result.stdout
            if result.returncode != 0:
                reason = re.search(r"Reason:\s*(.+)", out)
                raise RuntimeError(reason.group(1) if reason else
                                   (result.stderr or out)[-2000:]
                                   or "Prediction failed.")
            match = re.search(r"Predicted category:\s*(.+)", out)
            if not match:
                raise RuntimeError("Prediction output could not be "
                                   "identified.\n" + out[-1500:])
            ranking = [(n, float(p) / 100) for n, p in re.findall(
                r"^\s+\d+\.\s+(\S+)\s+([\d.]+)%", out, re.M)]
            if not ranking:
                ranking = [(match.group(1).strip(), 1.0)]
            if match.group(1).startswith("UNKNOWN"):
                ranking.insert(0, (UNKNOWN, 0.0))
            self.root.after(0, self.show_success, ranking, audio_path)
        except subprocess.TimeoutExpired:
            self.root.after(0, self.show_error,
                            "Prediction timed out. Try a shorter file.",
                            audio_path)
        except Exception as exc:
            self.root.after(0, self.show_error, str(exc), audio_path)

    def set_image(self, label, category):
        """Show the category photo, or nothing if category is None."""
        photo = self.images.get(category) if category else None
        if photo is not None:
            label.config(image=photo, text="", width=0, height=0)
            label.image = photo          # keep a reference
        elif category == "?":
            label.config(image="", text="?", fg="#8a6d00",
                         font=("Segoe UI", 40, "bold"))
            label.image = None
        else:
            label.config(image="", text="")
            label.image = None

    def show_result(self, ranking):
        """Show a file result; ranking = all (category, probability)."""
        self.last_ranking = ranking
        kept, ignored_p, bg_only = apply_ignore(ranking,
                                                self.ignored_categories())
        ign_note = (f"\nIgnored background ({self.ignored_groups_text()}): "
                    f"{ignored_p:.0%}" if ignored_p >= 0.01 else "")
        if bg_only or not kept:
            self.result_label.config(text="Only background noise")
            self.prob_label.config(text="No other sound was found." + ign_note)
            self.set_image(self.result_img, None)
            self.acc_label.config(text="")
            return None
        category, conf = kept[0]
        if category == UNKNOWN:
            guess, p = kept[1]
            self.result_label.config(text="Unknown sound")
            self.prob_label.config(
                text=f"Closest guess: {pretty(guess)} ({p:.0%})" + ign_note)
            self.set_image(self.result_img, "?")
            self.acc_label.config(text="")
            return category, conf
        self.result_label.config(text=pretty(category))
        self.prob_label.config(text="\n".join(
            f"{i}. {pretty(n)}  {p:.1%}" for i, (n, p) in
            enumerate(kept[:3], 1)) + ign_note)
        self.set_image(self.result_img,
                       category if conf >= LOW_CONFIDENCE else "?")
        self.acc_label.config(
            text=f"Confidence for this file: {conf:.1%}\n"
                 + class_reliability_text(category))
        return category, conf

    def show_success(self, ranking, audio_path=None):
        shown = self.show_result(ranking)
        self.status_label.config(text="Prediction completed.")
        self.predict_button.config(state="normal")
        if audio_path is not None:
            text = (f"{pretty(shown[0]):22s} {shown[1]:.1%}" if shown
                    else "Only background noise")
            self.add_file_history(audio_path, text,
                                  shown[0] if shown else "background",
                                  ranking)

    def show_error(self, error, audio_path=None):
        self.result_label.config(text="Prediction Failed")
        self.status_label.config(text="An error occurred during analysis.")
        self.predict_button.config(state="normal")
        if audio_path is not None:
            self.add_file_history(audio_path, "FAILED")
        messagebox.showerror("Prediction Error", error)

    # --------------------------------------------------------- live tab
    def toggle_live(self):
        if self.live_thread and self.live_thread.is_alive():
            self.live_stop.set()
            self.live_button.config(state="disabled")
            self.live_status.config(text="Stopping...")
            return
        self.live_stop = threading.Event()
        self.last_logged = None
        self.live_button.config(text="Stop Listening", style="Stop.TButton")
        self.live_label.config(text="Starting...")
        self.live_top.config(text="")
        self.live_status.config(text="Loading model (about 10 s)...")
        hp = WIND_HIGHPASS_HZ if self.wind_filter.get() else None
        self.live_thread = threading.Thread(target=self.live_worker,
                                            args=(self.live_stop, hp),
                                            daemon=True)
        self.live_thread.start()

    def live_worker(self, stop_event, highpass_hz=None):
        try:
            from live_detect import LiveDetector
            detector = LiveDetector()
            detector.highpass_hz = highpass_hz
            self.live_detector = detector
            self.live_queue.put(("ready", detector.sr_in))
            import numpy as np

            def on_audio(chunk):
                # Send only a small summary to the GUI thread.
                rms = float(np.sqrt(np.mean(chunk ** 2))) if chunk.size else 0
                parts = np.array_split(chunk, ENV_POINTS)
                env = [(float(c.min()), float(c.max())) for c in parts
                       if c.size]
                self.live_queue.put(("level", (rms, env)))

            detector.run(lambda r: self.live_queue.put(("result", r)),
                         stop_event, on_audio=on_audio)
        except ImportError as exc:
            self.live_queue.put(("error", f"{exc}\n\nInstall with:\n"
                                          "pip install sounddevice"))
        except Exception as exc:
            self.live_queue.put(("error", str(exc)))
        finally:
            self.live_detector = None
            self.live_queue.put(("stopped", None))

    def poll_live_queue(self):
        got_level = False
        try:
            while True:
                kind, data = self.live_queue.get_nowait()
                if kind == "level":
                    rms, env = data
                    self.live_env.extend(env)
                    self.live_level_db = (20 * __import__("math").log10(rms)
                                          if rms > 1e-7 else DB_FLOOR)
                    got_level = True
                elif kind == "ready":
                    self.live_status.config(
                        text=f"Listening (microphone {data} Hz)...")
                elif kind == "result":
                    self.show_live(data)
                elif kind == "error":
                    messagebox.showerror("Live Mic Error", data)
                elif kind == "stopped":
                    self.live_button.config(text="Start Listening",
                                            style="Predict.TButton",
                                            state="normal")
                    self.live_label.config(text="Not listening", fg=BLUE)
                    self.set_image(self.live_img, None)
                    self.live_img_cat = None
                    self.live_top.config(text="")
                    self.live_acc.config(text="")
                    self.live_status.config(text="Stopped.")
                    self.live_env.clear()
                    self.live_level_db = None
                    got_level = True
        except queue.Empty:
            pass
        if got_level:
            self.draw_live_wave()
            self.draw_level()
        self.root.after(100, self.poll_live_queue)

    def draw_live_wave(self):
        c = self.live_wave
        c.delete("all")
        w = max(c.winfo_width(), 200)
        h = int(c.cget("height"))
        mid = h / 2
        c.create_line(0, mid, w, mid, fill="#cfd8e3")
        if not self.live_env:
            return
        slots = self.live_env.maxlen
        pts = list(self.live_env)
        # Fixed scale (full scale = 0.5) so loud and quiet sounds look
        # different; clip anything louder.
        scale = (mid - 3) / 0.5
        step = w / slots
        x0 = w - len(pts) * step          # newest audio on the right
        for i in range(0, len(pts), 2):   # every 2nd point is enough
            lo, hi = pts[i]
            x = x0 + i * step
            y1 = mid - min(hi * scale, mid - 2)
            y2 = mid - max(lo * scale, -(mid - 2)) + 1
            c.create_line(x, y1, x, y2, fill="#174ea6")

    def draw_level(self):
        bar = self.level_bar
        bar.delete("all")
        db = self.live_level_db
        if db is None:
            self.level_label.config(text="-- dB")
            return
        w = max(bar.winfo_width(), 100)
        h = int(bar.cget("height"))
        frac = min(max((db - DB_FLOOR) / -DB_FLOOR, 0.0), 1.0)
        color = ("#2e7d32" if db < -20 else "#f9a825" if db < -6
                 else "#c62828")
        bar.create_rectangle(0, 0, frac * w, h, fill=color, width=0)
        word = ("silent" if db < -50 else "quiet" if db < -35 else
                "medium" if db < -20 else "loud" if db < -6 else "very loud")
        self.level_label.config(text=f"{db:5.1f} dB {word}")

    def show_live(self, r):
        if r["status"] == "buffering":
            self.live_label.config(text="Listening...")
            self.live_status.config(
                text=f"Collecting audio {r['filled']:.1f} s...")
            return
        if r["status"] == "quiet":
            self.live_label.config(text="(quiet)", fg=MUTED)
            self.set_image(self.live_img, None)
            self.live_img_cat = None
            self.live_top.config(text="")
            self.live_acc.config(text="")
            self.live_status.config(text=f"{r['time']}  No significant sound.")
            return

        ranking = r.get("ranking") or r["top"]
        kept, ignored_p, bg_only = apply_ignore(ranking,
                                                self.ignored_categories())
        if bg_only or not kept:
            self.live_label.config(text="Only background", fg=MUTED)
            if self.live_img_cat is not None:
                self.set_image(self.live_img, None)
                self.live_img_cat = None
            self.live_top.config(
                text=f"Ignored ({self.ignored_groups_text()}): "
                     f"{ignored_p:.0%}")
            self.live_acc.config(text="")
            self.live_status.config(text=f"{r['time']}  Only ignored "
                                         "background sounds.")
            return
        top = kept[:3]
        name, p = top[0]
        low = p < LOW_CONFIDENCE
        shown = "?" if low else name
        if shown != self.live_img_cat:      # avoid flicker
            self.set_image(self.live_img, shown)
            self.live_img_cat = shown
        self.live_label.config(text=pretty(name) + ("  ?" if low else ""),
                               fg="#8a6d00" if low else BLUE)
        self.live_top.config(text="\n".join(
            f"{i}. {pretty(n)}  {q:.0%}" for i, (n, q) in
            enumerate(top, 1)) + (
            f"\nIgnored ({self.ignored_groups_text()}): {ignored_p:.0%}"
            if ignored_p >= 0.01 else ""))
        self.live_acc.config(text=f"Confidence now: {p:.0%}\n"
                                  + class_reliability_text(name))
        self.live_status.config(
            text=f"{r['time']}  " + ("Low confidence" if low else
                                     "Confident") +
                 f"  ({r['seconds']:.2f} s)" +
                 ("  |  wind filter ON" if r.get("highpass") else ""))
        if not low and name != self.last_logged:
            self.history.insert(0, f"{r['time']}  {pretty(name):22s} {p:.0%}")
            self.history.delete(50, tk.END)
            self.last_logged = name

    def on_close(self):
        self.stop_playback()
        self.live_stop.set()
        self.root.after(300, self.root.destroy)


if __name__ == "__main__":
    window = tk.Tk()
    app = BaakhabarApp(window)
    window.mainloop()
