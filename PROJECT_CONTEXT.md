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
1. Weak sounds reported in real use: single-rotor helicopter, washing machine,
   rain confused with train. Wrongly heard clips are needed.
2. Choose a license. ESC-50 is for non-commercial use.
3. **Next (owner's decision, 2026-12-26):** start the camera feature: camera
   access and naming the objects seen. Nothing built yet; plan first.
4. The accuracy figures in `data/processed/mn40/summary.json` predate the
   current classifier (saved test data: ESC-50 95.25%, FSD50K 89.31%).
5. Not built, offered for the current GUI: warning when microphone data stops;
   show the alert before the (blocking) beep.

## Supervisor's suggestions
- **Lighter model: compared, not switched.** Same recipe for each (logistic
  regression on 2,479 clean ESC-50 and FSD50K clips, no noisy copies), so the
  figures differ from the app's. Speed is for a 5 s clip on 2 server CPU cores.

  | Model | Parameters | ESC-50 test (400) | FSD50K (393) | Time |
  |---|---|---|---|---|
  | mn10_as | 4.9 M | 91.5% | 80.7% | 33 ms |
  | mn20_as | 17.9 M | 94.8% | 87.0% | 39 ms |
  | mn40_as_ext | 68.4 M | 95.5% | 89.8% | 90 ms |

  Not measured: noisy or microphone audio, the extra sounds.
- Hugging Face model: not started (the site was blocked where this was done).
- Kaggle GPU training: not started (needs the owner's Kaggle account).

## Log
- 2026-12-23: project published as Baakhabar (renamed from SoundSense AI).
  Code review and fixes in pull request #1.
- 2026-12-25: set up on Windows laptop with CNN14.
- 2026-12-25: MN40 weights downloaded on the laptop; app screens simplified
  to Listen, File, History, Categories, Settings; event log on Listen and model
  results under About (branch `feat/simple-ui`).
- 2026-12-26: confusion matrix removed; microphone and file joined on the
  Listen screen; dark/light button at the top.
- 2026-12-26: MN40 extra sounds now alert from 0.2 (was 0.6), the score at
  which they are shown.
- 2026-12-26: a full GUI redesign was tried as pictures and dropped. The GUI
  stays as of pull request #6; pull request #7 (plan only) is not to be merged.
