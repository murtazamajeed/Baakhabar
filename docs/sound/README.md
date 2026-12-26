# Sound recognition documentation

Environmental sound classification from an audio file or live from the
microphone. This is the working part of Baakhabar.

| File | Content |
|---|---|
| [architecture.md](architecture.md) | How a sound becomes an answer: models, extra sounds, unknown sounds, teaching, alerts, filters, desktop app |
| [data.md](data.md) | ESC-50 and FSD50K: what was used and where the lists are |
| [training.md](training.md) | Commands to reproduce, evaluation protocol, scripts |
| [results.md](results.md) | Every measured figure and how it was measured |
| [limitations.md](limitations.md) | Known weaknesses and what is not tested |
| [licences.md](licences.md) | Datasets, models and photos |

Installing and starting the app: [root README](../../README.md).

## Two models, in order of time

1. **CNN14 (earlier, now the fallback).** The original project text calls it
   the "final model":

   > **Final model:** pretrained PANNs CNN14 embeddings (2048-D) +
   > StandardScaler + Logistic Regression (C=0.03, balanced), trained on
   > ESC-50 folds 1-4 plus a quality-controlled FSD50K subset (5,475 clips).
   > **Baseline:** 93 hand-crafted features + RBF SVM.
   >
   > Research prototype: says "unknown" for many sounds it was not trained on,
   > single dominant sound per window.

2. **MN40 (the default now, when its weights are installed).** It was added
   later. See [architecture.md](architecture.md).

## Commands

"PANNs setup" mentioned below is in the
[root README](../../README.md#panns-setup).

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt      # torch: see the CPU install line inside

# REQUIRED once: the trained model is not stored in git. First do the
# "PANNs setup" below, then train (about a minute, no raw audio needed):
python src/train_final_panns.py

# File prediction (whole-file answer + 5 s timeline for long files)
python src/predict_audio_panns.py "data\raw\ESC-50-master\audio\1-100032-A-0.wav"

# Live microphone detection (Ctrl+C to stop)
pip install sounddevice
python src/live_detect.py
python src/live_detect.py --list-devices
python src/live_detect.py --device 2 --window 4 --hop 1 --log outputs\live_log.csv

# Professional desktop app (PySide6) - main GUI
pip install PySide6 pyqtgraph
python src/baakhabar_gui.py

# Older simple GUI (Tkinter): "Audio File" tab + "Live Mic" tab
python src/download_category_images.py   # once: one photo per category
python src/app.py
```
