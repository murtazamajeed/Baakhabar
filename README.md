# SoundSense AI

Environmental sound classification into 50 ESC-50 categories, from an
audio file or live from the microphone.

**Final model:** pretrained PANNs CNN14 embeddings (2048-D) +
StandardScaler + Logistic Regression (C=0.03, balanced), trained on
ESC-50 folds 1-4 plus a quality-controlled FSD50K subset (5,475 clips).
**Baseline:** 93 hand-crafted features + RBF SVM.

Research prototype: closed-set (always answers one of the 50 classes),
single dominant sound per window.

## The app's model: MN40 (recommended)

The app uses MobileNetV3 `mn40_as_ext` from
[EfficientAT](https://github.com/fschmid56/EfficientAT) (MIT) with a logistic
regression classifier when its weights are installed. No training step and no
new libraries are needed:

```powershell
pip install -r requirements.txt
# the label file from "PANNs setup" below is still needed
python src/download_mn40.py          # 274 MB, once
python src/soundsense_gui.py
```

Without those weights the app uses CNN14 as described below.
`$env:SOUNDSENSE_MODEL="cnn14"` forces CNN14.

| Test | CNN14 (before) | MN40 |
|---|---|---|
| ESC-50 fold 5, clean (400) | 87.5% | 96.0% |
| Same, simulated room echo + white noise 10 dB below | 73.8% | 91.2% |
| Same, real crowd/traffic noise 10 dB below | 74.8% | 83.2% |
| FSD50K validation (393) | 89.3% | 88.8% |

With MN40 the classifier also knows a 51st sound, **mechanical fan**
(9 of 14 test clips found, 11 of 14 through a simulated phone speaker; before,
none). It was also retrained with "phone speaker" copies and more rain clips.

The table was measured before the fan and phone-speaker additions; after them:
95.2%, 91.2%, 81.5% and 89.3%.

These are the classifier alone. Training used ESC-50 folds 1-4 with two noisy
copies, 882 FSD50K eval clips and 879 of the FSD50K clips the CNN14 model was
trained on (6,561 in total). A few settings were compared on the test sets, so
expect slightly lower numbers on new sounds. Microphone audio is not measured.
The classifier is stored in `data/processed/mn40/`.

## Quick start (Windows PowerShell)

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
python src/soundsense_gui.py

# Older simple GUI (Tkinter): "Audio File" tab + "Live Mic" tab
python src/download_category_images.py   # once: one photo per category
python src/app.py
```

PANNs setup (once). `panns_inference` downloads with `wget`, which Windows
lacks, so fetch the two files manually:

```powershell
New-Item -ItemType Directory -Force "$HOME\panns_data" | Out-Null
curl.exe -L -o "$HOME\panns_data\class_labels_indices.csv" http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv
curl.exe -L -o "$HOME\panns_data\Cnn14_mAP=0.431.pth" "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
```

## Reproducing the results

```powershell
python src/extract_panns_embeddings.py     # audio -> data/processed/embeddings/*.npz (resumable, ~40 min CPU)
python src/build_uploader_group_folds.py   # stricter CV folds
python src/compare_panns_models.py         # grouped CV, all models -> outputs/panns_v1/
python src/train_final_panns.py            # -> models/final/soundsense_panns_lr.joblib
python src/evaluate_final_panns.py         # held-out -> outputs/panns_v1/heldout/

# Baseline (93 features + SVM)
python src/train_final_svm.py
python src/evaluate_final_svm.py
```

## Evaluation protocol

- Model selection uses group-aware 3-fold CV on the 5,475 training clips
  only. Two fold sets are reported:
  - `uploader_folds` (**primary**, stricter): ESC-50 grouped by Freesound
    source ID, FSD50K grouped by Freesound **uploader** (993 uploaders).
  - `clip_folds` (earlier): FSD50K grouped by clip ID only.
- Held-out sets, evaluated once at the end: ESC-50 fold 5 (400 clips,
  50 classes) and FSD50K CORE_PP validation (393 clips, 29 classes).
- Macro F1 is always labelled: over all 50 classes, or over the classes
  present in that set ("supported").

## Results

Grouped CV (`outputs/panns_v1/cv_comparison_report.txt`):

| Model | Folds | Accuracy | Macro F1 (50) | ESC-50 macro F1 | FSD50K macro F1 |
|---|---|---|---|---|---|
| 93-feature SVM (C=30) | uploader | 47.63% | 39.42% | 43.79% | 33.80% |
| **PANNs + LR (C=0.03) - final** | uploader | 86.03% | 83.88% | 90.57% | 78.17% |
| PANNs + LR (C=0.1) | uploader | 85.94% | 83.84% | 90.49% | 77.61% |
| PANNs + LR (C=1) | uploader | 85.50% | 83.46% | 90.24% | 77.28% |
| PANNs + SVM (C=10) | uploader | 81.41% | 81.30% | 86.06% | 73.31% |
| 93-feature SVM (C=30) | clip | 58.54% | 46.70% | 43.80% | 49.41% |
| PANNs + LR (C=0.03) | clip | 89.32% | 86.91% | 91.17% | 83.09% |

Uploader-level grouping lowers every model's score (the 93-feature SVM
from 46.7% to 39.4% macro F1), which shows that clip-level grouping was
optimistic for FSD50K. C=0.03 and C=0.1 are effectively tied.

Held-out evaluation (`outputs/panns_v1/heldout/heldout_report.txt`):

| Set | Model | Accuracy | Balanced acc. | Macro F1 (supported) | Top-3 acc. | ECE |
|---|---|---|---|---|---|---|
| ESC-50 fold 5 (400) | **PANNs + LR** | **87.75%** | 87.75% | 87.51% | 95.75% | 0.031 |
| ESC-50 fold 5 (400) | 93-feature SVM | 44.75% | 44.75% | 43.28% | 65.5% | - |
| FSD50K val (393) | **PANNs + LR** | **89.31%** | 87.58% | 85.80% | 96.44% | 0.050 |
| FSD50K val (393) | 93-feature SVM | 51.65% | 39.26% | 38.85% | - | - |

ECE = expected calibration error of the top-1 probability. A value of
0.03-0.05 means the displayed probabilities are reasonably trustworthy
on this kind of data.

Honest notes:
- CNN14 was pretrained on AudioSet (YouTube audio), not on ESC-50 or
  FSD50K, so the held-out clips were never seen by the embedding network.
- The held-out sets were already viewed once during the earlier SVM work
  (`evaluate_tuned_svm.py`); the PANNs model was not tuned on them.
- 3 ESC-50 test clips share a Freesound source with training; removing
  them changes ESC-50 accuracy by less than 0.1 point.
- FSD50K contains at least 2 pairs of identical audio under different
  clip IDs (train rows 3822/3823, 4671/4672); uploader folds keep each
  pair in one fold.
- Several FSD50K validation classes have only 1-4 clips; per-class FSD50K
  scores are not reliable.

## Known limitations

- Closed-set: a sound outside the 50 categories is still mapped to the
  closest one (usually with lower probability).
- Single-label: with overlapping sounds the dominant one is reported.
- The live detector has a simple silence gate (RMS < 0.003) and averages
  the last 2 windows; it has not been evaluated on real-room recordings.
- CPU inference: about 0.25-0.5 s per 5 s of audio.

## Canonical scripts

| Purpose | Script |
|---|---|
| PANNs helpers (audio prep, embedder, classifier) | `src/soundsense_panns.py` |
| Embedding extraction | `src/extract_panns_embeddings.py` |
| Uploader-level folds | `src/build_uploader_group_folds.py` |
| Grouped CV comparison | `src/compare_panns_models.py` |
| Train / evaluate final model | `src/train_final_panns.py`, `src/evaluate_final_panns.py` |
| File prediction | `src/predict_audio_panns.py` |
| Live microphone | `src/live_detect.py` |
| GUI | `src/app.py` (file tab calls `predict_audio_panns.py`; live tab uses `LiveDetector`) |
| Baseline 93 features | `src/soundsense_features.py`, `src/train_final_svm.py`, `src/evaluate_final_svm.py`, `src/predict_enhanced_audio.py` |
| Data preparation and audits | `src/build_fsd50k_quality_manifests.py`, `src/build_fsd_augmented_experiment_dataset.py`, `src/audit_group_leakage.py`, `src/compare_grouped_svm_models.py` |

## Legacy scripts (kept for history, not part of the final pipeline)

- Early ESC-10 / baseline: `prepare_dataset.py`, `extract_features.py`,
  `train_random_forest.py`, `train_svm.py`, `train_final_model.py`,
  `predict_audio.py`, `predict_new_audio.py`, `cross_validate_models.py`,
  `validate_features.py`
- ESC-50-only variants: `*_all50.py`, `*_temporal_all50.py`,
  `*_enhanced_all50.py` (training/CV), `app_enhanced.py` (old Random
  Forest GUI)
- Superseded SVM experiments: `tune_augmented_svm.py` (random-split CV),
  `evaluate_tuned_svm.py`, `experiment_*_balanced_svm.py`,
  `repair_grouped_cv_reports.py`
- Manual listening review (paused by decision): `build_audio_review_pack.py`,
  `build_targeted_audio_review.py`, `prepare_audio_human_review.py`,
  `run_human_audio_review.py`

## Desktop application (src/soundsense_gui.py)

PySide6 + pyqtgraph, dark/light theme (button in the header), data stored in `app_data/`
(settings.json, history.db, recordings/, exports/).

| Page | What it does |
|---|---|
| Dashboard | Tested accuracy, system status (model, microphone, photos, history), quick actions, recent activity |
| Analyze File | Drag & drop, file info, waveform + mel spectrogram, play/pause/seek, filters, result with photo, confidence gauge, top-5, timeline, CSV/PDF export |
| Live Monitor | Microphone selection, live waveform, scrolling spectrogram, dB meter, live detection with photo/gauge/top-5, alerts (banner, beep, taskbar flash), event log + CSV, WAV session recording |
| History | Search, source and date filters, open in analyzer, delete, clear, CSV export |
| Model Stats | Headline metrics, grouped-CV comparison chart, held-out comparison, interactive confusion matrix, sortable per-category table, method summary |
| Categories | Gallery of the 50 categories with photos, reliability, search, group filter and details |
| Settings | Microphone, live window/hop/smoothing, confidence threshold, timeline length, wind cut-off, alerts, project details, data folder, reset |
| About | Project, people, model, datasets and citations, versions, photo credits, limitations |

## Background filters (GUI)

Both tabs have a "Background filters" panel (shared between the tabs):

- **Ignore** groups: Wind (wind), Traffic (engine, car_horn, siren),
  Rain (rain, water_drops), Aircraft (airplane, helicopter),
  Insects/Night (crickets, insects), Home machines (washing_machine,
  vacuum_cleaner). Ignored categories are hidden from the result; the
  remaining categories keep their original (not renormalised)
  probabilities. If the best remaining category is below 15% and the
  ignored ones add up to at least 50%, the result is "Only background
  noise".
- **Reduce wind rumble**: 4th-order high-pass filter at 150 Hz before
  analysis (`--highpass 150` in `predict_audio_panns.py` and
  `live_detect.py`). Off by default: the model was not trained on filtered
  audio and low sounds (thunder, engines) may be recognised less well.
  This option has not been evaluated on recordings with real wind.

## Extra sounds (beyond the 50)

The thresholds in the next sections are the CNN14 ones. With MN40 they are
set in `PROFILES` in `src/soundsense_extra.py`, and teaching matches at 0.65
similarity (3 examples: 84% matched, 0.5% wrong matches).

CNN14 also scores 527 AudioSet labels (from YouTube audio). Labels that do
not duplicate the 50 categories and are not vague are reported when their
score is at least 0.5 (`src/soundsense_extra.py`), including human voice,
vehicles, music and alarms. Their accuracy has **not** been measured in
this project, and their scores are not probabilities that add up to 100%.
All accuracy figures elsewhere in this README refer to the 50 categories only.

An extra sound replaces the 50-category answer only when that answer is unsure
(probability below 0.9, or similarity to the training clips below 0.84).
Otherwise it is listed second. When "music" is heard together with an
instrument scoring at least 0.2, the instrument is named first.

Measured with the real CNN14 weights (CPU, clean recordings):

| Test | Before this rule | After |
|---|---|---|
| Correct headline, 400 ESC-50 fold-5 clips | 69.8% | 83.0% |
| Accepted headline, 452 FSD50K eval clips of extra sounds | 52.4% | 46.5% |

The classifier alone scores 87.5% on the same ESC-50 clips. The FSD50K check
covers 19 labels and counts close answers as accepted (for example any
instrument for a music clip), so it is a rough guide. Specific names are often
missed: piano, drums, screaming and singing are weak.

## Unknown sounds

If CNN14 reports no extra sound and the audio is not close to the training
clips of the 50 categories, the app says it is unknown to this application
(`UNKNOWN_BELOW` in `src/soundsense_extra.py`). Measured by hiding 10 of the
50 categories at a time: about half of unseen sounds are caught, and roughly
4-8% of held-out known clips are wrongly called unknown. Microphone audio may differ.

## Teach a sound, corrections, alerts and report (desktop app)

- **Teach this sound** (Analyze File, or "Teach the last sound" on Live
  Monitor): give a recording a name. A later sound matches when its CNN14
  embedding has cosine similarity of at least 0.85 to an example. Measured on
  ESC-50 test clips: with 3 examples, 74% of other clips of the same sound
  matched and 0.6% of unrelated clips matched wrongly; with 1 example, 49%
  and 0.3%. Sounds vary, so some match much worse. Forget them in Settings.
- **Wrong answer?** saves the clip and the right name in
  `app_data/corrections/`. Nothing is retrained automatically.
- **Screen flash alert** (Settings, off by default) shows the sound's name full
  screen, changing colour slowly.
- **Daily report** (History) lists what was logged on a day. "Times heard"
  counts log entries, not every second a sound lasted.

## Category photos

`src/download_category_images.py` downloads one freely licensed photo per
category from Wikimedia Commons into `assets/category_images/` and writes
author/licence/source for every photo to
`assets/category_images/credits.csv`. To use your own photo, save it as
`assets/category_images/<category>.jpg` (or `.png`); the script never
overwrites existing files unless `--force` is given. The GUI shows a photo
only when the model's confidence is at least 50%; otherwise it shows "?".

## Data and licences

Raw audio is not stored in this repository. ESC-50 is CC BY-NC 3.0;
FSD50K clips carry individual Creative Commons licences (see
`data/processed/fsd50k_candidate_license_audit.csv`). The PANNs CNN14
checkpoint is published by its authors on Zenodo. Check all licences
before any redistribution or commercial use.
