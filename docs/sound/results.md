# Sound results

Figures are copied unchanged from the earlier project documentation. Nothing
was measured again when these files were reorganised.

## MN40 and CNN14 (current app)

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

> Documentation notes
> - The app's About and Categories screens read
>   `data/processed/mn40/summary.json`. That file holds the figures from
>   before the fan and phone-speaker additions (96.0% and 88.8%).
> - CNN14 on ESC-50 fold 5 appears as 87.5% here and as 87.75% in the held-out
>   table below. Both are kept as they were reported.

## CNN14: grouped cross-validation and held-out tests (earlier work)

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

Other reports: [baseline SVM, held-out](../../outputs/final_model/final_evaluation_report.txt),
[group leakage audit](../../outputs/fsd_augmented_v1/group_leakage_audit_report.txt),
[grouped SVM comparison](../../outputs/fsd_augmented_v1/grouped_model_comparison/grouped_svm_comparison_summary.txt),
[grouped SVM summary](../../outputs/fsd_augmented_v1/grouped_svm_evaluation/grouped_cv_summary.txt).

## Lighter models

**Lighter model: compared, not switched.** Same recipe for each (logistic
regression on 2,479 clean ESC-50 and FSD50K clips, no noisy copies), so the
figures differ from the app's. Speed is for a 5 s clip on 2 server CPU cores.

| Model | Parameters | ESC-50 test (400) | FSD50K (393) | Time |
|---|---|---|---|---|
| mn10_as | 4.9 M | 91.5% | 80.7% | 33 ms |
| mn20_as | 17.9 M | 94.8% | 87.0% | 39 ms |
| mn40_as_ext | 68.4 M | 95.5% | 89.8% | 90 ms |

Not measured: noisy or microphone audio, the extra sounds.

## Measured elsewhere

Extra sounds, unknown sounds, teaching and the alert limit have their figures
next to their explanations in [architecture.md](architecture.md).
