# Training and evaluation of the sound system

The commands below are for the CNN14 classifier and the older baseline. How
the MN40 classifier was trained is described in [results.md](results.md). The
repository has no single documented command that rebuilds it.

## Reproducing the results

```powershell
python src/extract_panns_embeddings.py     # audio -> data/processed/embeddings/*.npz (resumable, ~40 min CPU)
python src/build_uploader_group_folds.py   # stricter CV folds
python src/compare_panns_models.py         # grouped CV, all models -> outputs/panns_v1/
python src/train_final_panns.py            # -> models/final/baakhabar_panns_lr.joblib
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

## Canonical scripts

| Purpose | Script |
|---|---|
| PANNs helpers (audio prep, embedder, classifier) | `src/baakhabar_panns.py` |
| Embedding extraction | `src/extract_panns_embeddings.py` |
| Uploader-level folds | `src/build_uploader_group_folds.py` |
| Grouped CV comparison | `src/compare_panns_models.py` |
| Train / evaluate final model | `src/train_final_panns.py`, `src/evaluate_final_panns.py` |
| File prediction | `src/predict_audio_panns.py` |
| Live microphone | `src/live_detect.py` |
| GUI | `src/app.py` (file tab calls `predict_audio_panns.py`; live tab uses `LiveDetector`) |
| Baseline 93 features | `src/baakhabar_features.py`, `src/train_final_svm.py`, `src/evaluate_final_svm.py`, `src/predict_enhanced_audio.py` |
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
