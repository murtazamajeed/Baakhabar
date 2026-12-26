# Sound system architecture

## Path of a sound

1. Audio is read as mono and converted to 32 kHz (`src/baakhabar_panns.py`).
   An optional high-pass filter can be applied first (see below).
2. A pretrained network (MN40 or CNN14) turns it into an embedding.
3. A logistic regression classifier names one of the trained sounds.
4. The network's own AudioSet scores add extra sounds. Rules in
   `src/baakhabar_extra.py` decide which answer comes first, or "unknown".
5. Live mode (`src/baakhabar_app/live.py`) uses a 4 s window every 1 s,
   averages the last 2 windows, and treats very quiet audio as "quiet".

The model loads once and is shared by the live and file views
(`src/baakhabar_app/engine.py`). It sets PyTorch to use all CPU cores.

## The app's model: MN40

The app uses MobileNetV3 `mn40_as_ext` from
[EfficientAT](https://github.com/fschmid56/EfficientAT) (MIT) with a logistic
regression classifier when its weights are installed.

The classifier is stored in `data/processed/mn40/`.

Without those weights the app uses CNN14.
`$env:BAAKHABAR_MODEL="cnn14"` forces CNN14.

Figures for both: [results.md](results.md).

## Extra sounds (beyond the 50)

The thresholds in the next sections are the CNN14 ones. With MN40 they are
set in `PROFILES` in `src/baakhabar_extra.py`, and teaching matches at 0.65
similarity (3 examples: 84% matched, 0.5% wrong matches).

CNN14 also scores 527 AudioSet labels (from YouTube audio). Labels that do
not duplicate the 50 categories and are not vague are reported when their
score is at least 0.5 (`src/baakhabar_extra.py`), including human voice,
vehicles, music and alarms. Their accuracy has **not** been measured in
this project, and their scores are not probabilities that add up to 100%.
All other accuracy figures refer to the 50 categories only.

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
(`UNKNOWN_BELOW` in `src/baakhabar_extra.py`). Measured by hiding 10 of the
50 categories at a time: about half of unseen sounds are caught, and roughly
4-8% of held-out known clips are wrongly called unknown. Microphone audio may differ.

## Teach a sound, corrections, alerts and report (desktop app)

- **Teach this sound** (Listen): give a recording a name. A later sound matches when its CNN14
  embedding has cosine similarity of at least 0.85 to an example. Measured on
  ESC-50 test clips: with 3 examples, 74% of other clips of the same sound
  matched and 0.6% of unrelated clips matched wrongly; with 1 example, 49%
  and 0.3%. Sounds vary, so some match much worse. Forget them in Settings.
- **Wrong answer?** saves the clip and the right name in
  `app_data/corrections/`. Nothing is retrained automatically.
- **Alert limit for extra sounds (MN40):** they alert from a score of 0.2,
  where they are also shown (was 0.6). Replayed on 1,227 recorded clips: clips
  with an alert-type sound raising an alert went from 236 to 260 of 325, and
  false alerts from 9 to 12 of 902. The same clips were used to choose the
  limit, and microphone audio was not tested.
- **Screen flash alert** (Settings, off by default) shows the sound's name full
  screen, changing colour slowly.
- **Daily report** (History) lists what was logged on a day. "Times heard"
  counts log entries, not every second a sound lasted.

## Background filters (GUI)

Set them in Settings, General.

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

## Desktop application (src/baakhabar_gui.py)

PySide6 + pyqtgraph, dark or light (button at the top), data stored in `app_data/`
(settings.json, history.db, exports/).

| Page | What it does |
|---|---|
| Listen | Start the microphone or open (or drag in) a recording; answer, alerts, event log, PDF report for files |
| History | Search, open a file again, delete, export, daily report |
| Categories | The sounds with photos and tested accuracy, search and group filter |
| Settings | Tabs: General, Alerts, Taught, About (includes model results) |

## Category photos

`src/download_category_images.py` downloads one freely licensed photo per
category from Wikimedia Commons into `assets/category_images/` and writes
author/licence/source for every photo to
`assets/category_images/credits.csv`. To use your own photo, save it as
`assets/category_images/<category>.jpg` (or `.png`); the script never
overwrites existing files unless `--force` is given. The GUI shows a photo
only when the model's confidence is at least 50%; otherwise it shows "?".

> Documentation note: the last sentence above describes earlier behaviour. The
> current screens show no photo when the answer is unsure or there is no photo.
