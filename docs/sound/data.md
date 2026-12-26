# Sound data

Raw audio is not stored in this repository.

| Dataset | Used for |
|---|---|
| ESC-50 (2,000 clips, 50 classes) | Folds 1-4 for training, fold 5 (400 clips) only for testing |
| FSD50K, quality-checked subset mapped to the same classes | Training, and a validation set of 393 clips (29 classes) |

- CNN14 classifier: ESC-50 folds 1-4 plus the FSD50K subset, 5,475 clips.
- MN40 classifier: see "MN40 and CNN14" in [results.md](results.md) for its
  exact mix of clips.

## Where the lists and checks are

- Clip lists, licence audit and label-quality checks: `data/processed/*.csv`
- Reports: [quality manifest](../../outputs/fsd50k_quality_manifest_report.txt),
  [FSD50K manifest](../../outputs/baakhabar_fsd50k_manifest_report.txt),
  [audio validation](../../outputs/fsd50k_audio_validation_report.txt),
  [extra-clip validation](../../outputs/fsd50k_collection_extra_validation.txt),
  [experiment dataset](../../outputs/fsd_augmented_experiment_dataset_report.txt),
  [feature audit](../../outputs/fsd50k_core_feature_audit.txt),
  [feature extraction](../../outputs/fsd50k_core_feature_extraction_report.txt),
  [feature compatibility](../../outputs/feature_compatibility_report.txt)

Licences: [licences.md](licences.md).
