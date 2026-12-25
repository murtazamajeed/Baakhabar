# Baakhabar: project context

Notes for whoever works on the project next. Updated after each work session.
This repository is public, so keep personal details out of this file.

## What it is
Environmental sound recognition from audio files and a live microphone.
Main app: `python src/baakhabar_gui.py` (PySide6). Also a CLI
(`src/predict_audio_panns.py`, `src/live_detect.py`) and an older Tkinter app
(`src/app.py`).

## Models
- **MN40** (EfficientAT), used when its weights are installed
  (`src/download_mn40.py`). Classifier: `data/processed/mn40/`.
- **PANNs CNN14** otherwise, or with `BAAKHABAR_MODEL=cnn14`. Train once with
  `src/train_final_panns.py`.

Setup, results and limits are in `README.md`.

## Features
Extra sounds beyond the 50 ESC-50 categories, "unknown sound", alerts with a
full-screen flash, teaching a new sound, "Wrong answer" clips saved in
`app_data/corrections/`, daily sound report, history and exports.

## Tested / not tested
Tested on Linux, offscreen, with a fake microphone (both models).
Not tested by the developer assistant: Windows, a real microphone, and the
Tkinter app's unknown-sound display.

## Open work
1. **Alerts with MN40:** extra sounds (police, ambulance and others) show from a
   score of 0.2, but alerts need 0.6, so a sound can be shown without an
   alert. Measure false alerts on test recordings before changing the limits.
2. Weak sounds reported in real use: single-rotor helicopter, washing machine,
   rain confused with train. Wrongly heard clips are needed.
3. Choose a license. ESC-50 is for non-commercial use.
4. Later, once sound is solid: camera access and naming the objects seen.

## Pending: supervisor's suggestions (not started)
- Try a model from Hugging Face.
- Use a lighter-weight model (compare accuracy, size and speed).
- Train on a Kaggle GPU.

## Log
- 2026-12-23: project published as Baakhabar (renamed from SoundSense AI).
  Code review and fixes in pull request #1.
- 2026-12-25: set up on Windows laptop with CNN14.
- 2026-12-25: MN40 weights downloaded on the laptop; app screens simplified
  to Listen, File, History, Categories, Settings; event log on Listen and model
  results under About (branch `feat/simple-ui`).
- 2026-12-26: confusion matrix removed; microphone and file joined on the
  Listen screen; dark/light button at the top.
