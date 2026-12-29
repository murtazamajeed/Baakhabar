# Baakhabar: project context

Notes for whoever works on the project next. Updated after each work session.
This repository is public, so keep personal details out of this file.

## What it is
One desktop app with two independent systems: sound recognition (working) and
camera object detection (first version). Main app: `python src/baakhabar_gui.py`
(PySide6). Also a CLI (`src/predict_audio_panns.py`, `src/live_detect.py`) and
an older Tkinter app (`src/app.py`).

Details: [sound](docs/sound/README.md), [vision](docs/vision/README.md).

## Sound: status
Working.
- **MN40** (EfficientAT), used when its weights are installed
  (`src/download_mn40.py`). Classifier: `data/processed/mn40/`.
- **PANNs CNN14** otherwise, or with `BAAKHABAR_MODEL=cnn14`. Train once with
  `src/train_final_panns.py`.
- Extra sounds beyond the 50 ESC-50 categories, "unknown sound", alerts with a
  full-screen flash, teaching a new sound, "Wrong answer" clips saved in
  `app_data/corrections/`, daily sound report, history and exports.
- Tested on Linux, offscreen, with a fake microphone (both models). Not tested
  by the developer assistant: Windows, a real microphone, and the Tkinter app's
  unknown-sound display.

## Vision: status
Working: Camera page, D-FINE Nano through ONNX Runtime, trained further by this
project: 145 objects, including key, wallet, birds, animals and home items. Code:
`src/baakhabar_app/vision/` and `ui/page_camera.py`. Training scripts:
`training/vision/`. Tests: `python -m unittest discover tests`.
- The original model ran on a Windows laptop with its camera, but was slow to
  react and called a key "scissors" and a wallet "mobile phone".
- In the test, 71% of photos of the 62 newest objects were named right; some objects
  are weak ([results](docs/vision/results.md)). Not yet tried on the laptop.
- The last few pictures vote on each name (`vision/steady.py`), so names jump less.
- The app downloads the model from the GitHub release `vision-model-5`. Until that
  release is published, copy `baakhabar_objects_4.onnx` to `app_data/models/`.

## Decisions
- One app and one window; separate code and documentation for each system.
  Sound code must not depend on vision code.
- The current GUI stays; a Camera page is added to it.
- The camera model will be trained by this project (owner's decision,
  2026-12-26), with separate training, validation and test images. Pretrained
  models may be used.
- Unfamiliar objects are to be shown as "Unknown object" where possible.
- No vision figure is published before it is measured.

## Open work
1. Weak sounds reported in real use: single-rotor helicopter, washing machine,
   rain confused with train. Wrongly heard clips are needed.
2. Choose a license. ESC-50 is for non-commercial use.
3. Camera: try the current model on the laptop; publish the release. Still weak:
   window, door, tree, stairs, key.
4. The accuracy figures in `data/processed/mn40/summary.json` predate the
   current classifier (saved test data: ESC-50 95.25%, FSD50K 89.31%).
5. Sound work is on hold (owner, 2026-12-28). Not built, offered for the current GUI: warning when microphone data stops;
   show the alert before the (blocking) beep.

## Issues across both systems
- The sound model tells PyTorch to use all CPU cores
  (`src/baakhabar_panns.py`). The camera model is limited to half of them.
  Together, each sound answer took longer but still came every second in the test
  ([results](docs/vision/results.md)). Not measured on the laptop.

## Supervisor's suggestions
- Lighter model: compared, not switched. Figures:
  [results.md](docs/sound/results.md#lighter-models).
- Hugging Face model: not started (the site was blocked where this was done).
- Kaggle GPU training: not started (needs the owner's Kaggle account).

## Working rules
1. Do not guess. If something is not in the repository, say so and ask.
2. Show a plan and get approval before changing code.
3. Work on a branch, open a pull request, and ask before merging.
4. Keep the interface simple; never show the same thing in two places.
5. Explain in simple Roman Urdu.
6. Update this file after each work session, without personal details.
7. Report honestly what was tested and what was not.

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
- 2026-12-26: documentation split into `docs/sound/` and `docs/vision/` (branch
  `docs/separate-sound-vision-documentation`). No code changed.
- 2026-12-26: first camera version (branch `feat/camera-object-detection`).
- 2026-12-27: camera checks the picture up to 10 times per second instead of 5
  (branch `feat/faster-camera`).
- 2026-12-27: camera model trained for keys, wallets and glasses (branch
  `feat/trained-camera-model`).
- 2026-12-28: camera model trained for 62 more objects (branch
  `feat/more-camera-objects`).
- 2026-12-28: weak camera objects trained again, steadier names (branch
  `feat/steadier-camera`).
- 2026-12-29: camera model trained again (round 6); the kind of bird is shown instead
  of only "bird" (branch `feat/camera-round-6`).
