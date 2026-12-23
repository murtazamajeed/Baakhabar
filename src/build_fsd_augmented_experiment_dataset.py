
import csv
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ESC_FEATURES = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "enhanced_temporal_features_all50.csv"
)

FSD_TRAIN_FEATURES = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "fsd50k_core_pp_train_features_93.csv"
)

FSD_VAL_FEATURES = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "fsd50k_core_pp_val_features_93.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "experiments"
    / "fsd_augmented_v1"
)

REPORT_DIR = PROJECT_ROOT / "outputs"

COMBINED_TRAIN_OUT = OUTPUT_DIR / "combined_train.csv"
ESC_TEST_OUT = OUTPUT_DIR / "esc50_fold5_test.csv"
FSD_VAL_OUT = OUTPUT_DIR / "fsd50k_validation.csv"
CATEGORY_SUMMARY_OUT = OUTPUT_DIR / "category_summary.csv"

REPORT_OUT = (
    REPORT_DIR
    / "fsd_augmented_experiment_dataset_report.txt"
)


# ============================================================
# EXPECTED DATASET SIZES
# ============================================================

EXPECTED_ESC_TOTAL = 2000
EXPECTED_ESC_TRAIN = 1600
EXPECTED_ESC_TEST = 400

EXPECTED_FSD_TRAIN = 3875
EXPECTED_FSD_VAL = 393

EXPECTED_COMBINED_TRAIN = 5475
EXPECTED_FEATURE_COUNT = 93

EXPECTED_ESC_FOLDS = {
    1: 400,
    2: 400,
    3: 400,
    4: 400,
    5: 400,
}


# ============================================================
# METADATA COLUMN DEFINITIONS
# ============================================================

METADATA_COLUMNS = {
    "filename",
    "fold",
    "target",
    "category",
    "clip_id",
    "fname",
    "split",
    "audio_path",
    "quality_tier",
    "source",
    "source_dataset",
    "source_id",
    "esc10",
    "src_file",
    "take",
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def check_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )


def clean_text(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def get_identifier(row, index):
    """
    Find a stable recording identifier from available metadata.
    """

    for column in ["filename", "fname", "clip_id"]:
        if column in row.index:
            value = clean_text(row[column])

            if value:
                return value

    return f"record_{index}"


def validate_numeric_features(df, feature_columns, dataset_name):
    values = df[feature_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if values.isnull().any().any():
        raise ValueError(
            f"{dataset_name} contains missing or non-numeric "
            "feature values."
        )

    array = values.to_numpy(dtype=float)

    if not np.isfinite(array).all():
        raise ValueError(
            f"{dataset_name} contains NaN or infinite values."
        )

    return values


def save_csv(df, path):
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        path,
        index=False,
        quoting=csv.QUOTE_MINIMAL
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("SOUNDSENSE AI - FSD AUGMENTED EXPERIMENT DATASET")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. CHECK INPUT FILES
    # --------------------------------------------------------

    print("\n[1] Checking input files...")

    check_file(ESC_FEATURES)
    check_file(FSD_TRAIN_FEATURES)
    check_file(FSD_VAL_FEATURES)

    print("All input files found.")

    # --------------------------------------------------------
    # 2. LOAD DATASETS
    # --------------------------------------------------------

    print("\n[2] Loading feature datasets...")

    esc = pd.read_csv(ESC_FEATURES)
    fsd_train = pd.read_csv(FSD_TRAIN_FEATURES)
    fsd_val = pd.read_csv(FSD_VAL_FEATURES)

    print(f"ESC-50 records: {len(esc)}")
    print(f"FSD50K training records: {len(fsd_train)}")
    print(f"FSD50K validation records: {len(fsd_val)}")

    # --------------------------------------------------------
    # 3. CHECK REQUIRED METADATA
    # --------------------------------------------------------

    print("\n[3] Checking metadata columns...")

    required_esc = {
        "filename",
        "fold",
        "target",
        "category",
    }

    required_fsd = {
        "category",
    }

    missing_esc = required_esc - set(esc.columns)
    missing_train = required_fsd - set(fsd_train.columns)
    missing_val = required_fsd - set(fsd_val.columns)

    if missing_esc:
        raise ValueError(
            f"ESC-50 missing columns: {sorted(missing_esc)}"
        )

    if missing_train:
        raise ValueError(
            f"FSD training missing columns: {sorted(missing_train)}"
        )

    if missing_val:
        raise ValueError(
            f"FSD validation missing columns: {sorted(missing_val)}"
        )

    # --------------------------------------------------------
    # 4. IDENTIFY THE 93 FEATURE COLUMNS
    # --------------------------------------------------------

    print("\n[4] Identifying feature columns...")

    feature_columns = [
        column
        for column in esc.columns
        if column not in METADATA_COLUMNS
    ]

    if len(feature_columns) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} ESC features, "
            f"found {len(feature_columns)}."
        )

    if feature_columns != [
        column
        for column in fsd_train.columns
        if column in feature_columns
    ]:
        raise ValueError(
            "FSD training feature schema does not match ESC-50."
        )

    if feature_columns != [
        column
        for column in fsd_val.columns
        if column in feature_columns
    ]:
        raise ValueError(
            "FSD validation feature schema does not match ESC-50."
        )

    print("Feature schema: PASS")
    print(f"Identical ordered features: {len(feature_columns)}")

    # --------------------------------------------------------
    # 5. VALIDATE NUMERIC FEATURE VALUES
    # --------------------------------------------------------

    print("\n[5] Validating numerical features...")

    esc[feature_columns] = validate_numeric_features(
        esc,
        feature_columns,
        "ESC-50"
    )

    fsd_train[feature_columns] = validate_numeric_features(
        fsd_train,
        feature_columns,
        "FSD50K training"
    )

    fsd_val[feature_columns] = validate_numeric_features(
        fsd_val,
        feature_columns,
        "FSD50K validation"
    )

    print("All feature values are numeric and finite.")

    # --------------------------------------------------------
    # 6. NORMALIZE CATEGORY LABELS
    # --------------------------------------------------------

    print("\n[6] Checking category labels...")

    for df in [esc, fsd_train, fsd_val]:
        df["category"] = df["category"].apply(clean_text)

        if (df["category"] == "").any():
            raise ValueError(
                "Empty category label found."
            )

    esc_categories = set(esc["category"])
    fsd_train_categories = set(fsd_train["category"])
    fsd_val_categories = set(fsd_val["category"])

    if not fsd_train_categories.issubset(esc_categories):
        unknown = sorted(
            fsd_train_categories - esc_categories
        )

        raise ValueError(
            f"FSD training contains unknown categories: {unknown}"
        )

    if not fsd_val_categories.issubset(esc_categories):
        unknown = sorted(
            fsd_val_categories - esc_categories
        )

        raise ValueError(
            f"FSD validation contains unknown categories: {unknown}"
        )

    print("Category compatibility: PASS")
    print(f"ESC-50 categories: {len(esc_categories)}")
    print(f"FSD50K training categories: {len(fsd_train_categories)}")
    print(f"FSD50K validation categories: {len(fsd_val_categories)}")

    # --------------------------------------------------------
    # 7. BUILD ESC NUMERIC TARGET-TO-CATEGORY MAPPING
    # --------------------------------------------------------

    print("\n[7] Validating ESC-50 target mapping...")

    target_to_category = {}

    for _, row in esc.iterrows():

        target = int(row["target"])
        category = clean_text(row["category"])

        if target in target_to_category:

            if target_to_category[target] != category:
                raise ValueError(
                    f"Conflicting category for ESC target {target}: "
                    f"{target_to_category[target]} vs {category}"
                )

        target_to_category[target] = category

    if len(target_to_category) != 50:
        raise ValueError(
            f"Expected 50 ESC target mappings, "
            f"found {len(target_to_category)}."
        )

    print("ESC-50 numeric target mapping: PASS")

    # --------------------------------------------------------
    # 8. VALIDATE ESC-50 FOLD COUNTS
    # --------------------------------------------------------

    print("\n[8] Validating ESC-50 folds...")

    esc["fold"] = pd.to_numeric(
        esc["fold"],
        errors="raise"
    ).astype(int)

    esc["target"] = pd.to_numeric(
        esc["target"],
        errors="raise"
    ).astype(int)

    fold_counts = esc["fold"].value_counts().to_dict()

    for fold, expected_count in EXPECTED_ESC_FOLDS.items():

        actual_count = fold_counts.get(fold, 0)

        print(
            f"Fold {fold}: {actual_count} records"
        )

        if actual_count != expected_count:
            raise ValueError(
                f"ESC fold {fold} expected {expected_count}, "
                f"found {actual_count}."
            )

    if len(esc) != EXPECTED_ESC_TOTAL:
        raise ValueError(
            f"Expected {EXPECTED_ESC_TOTAL} ESC records, "
            f"found {len(esc)}."
        )

    print("ESC-50 fold validation: PASS")

    # --------------------------------------------------------
    # 9. VERIFY ESC TARGET/CATEGORY CONSISTENCY
    # --------------------------------------------------------

    print("\n[9] Checking ESC target/category consistency...")

    for _, row in esc.iterrows():

        target = int(row["target"])
        category = clean_text(row["category"])

        if target_to_category.get(target) != category:
            raise ValueError(
                f"ESC target mapping mismatch for "
                f"{row['filename']}"
            )

    print("ESC target/category consistency: PASS")

    # --------------------------------------------------------
    # 10. SEPARATE ESC TRAINING AND TEST DATA
    # --------------------------------------------------------

    print("\n[10] Separating ESC-50 folds...")

    esc_train = esc[esc["fold"].isin([1, 2, 3, 4])].copy()

    esc_test = esc[esc["fold"] == 5].copy()

    if len(esc_train) != EXPECTED_ESC_TRAIN:
        raise ValueError(
            f"Expected {EXPECTED_ESC_TRAIN} ESC training records, "
            f"found {len(esc_train)}."
        )

    if len(esc_test) != EXPECTED_ESC_TEST:
        raise ValueError(
            f"Expected {EXPECTED_ESC_TEST} ESC test records, "
            f"found {len(esc_test)}."
        )

    print(f"ESC training records: {len(esc_train)}")
    print(f"ESC fold 5 test records: {len(esc_test)}")

    # --------------------------------------------------------
    # 11. CHECK FSD50K RECORD COUNTS
    # --------------------------------------------------------

    print("\n[11] Checking FSD50K record counts...")

    if len(fsd_train) != EXPECTED_FSD_TRAIN:
        raise ValueError(
            f"Expected {EXPECTED_FSD_TRAIN} FSD training records, "
            f"found {len(fsd_train)}."
        )

    if len(fsd_val) != EXPECTED_FSD_VAL:
        raise ValueError(
            f"Expected {EXPECTED_FSD_VAL} FSD validation records, "
            f"found {len(fsd_val)}."
        )

    print("FSD50K record counts: PASS")

    # --------------------------------------------------------
    # 12. CHECK DUPLICATE IDENTIFIERS
    # --------------------------------------------------------

    print("\n[12] Checking duplicate identifiers...")

    esc_ids = [
        clean_text(value)
        for value in esc["filename"]
    ]

    if len(esc_ids) != len(set(esc_ids)):
        raise ValueError(
            "Duplicate ESC-50 filenames found."
        )

    def get_fsd_ids(df):
        ids = []

        for index, row in df.iterrows():
            ids.append(get_identifier(row, index))

        return ids

    fsd_train_ids = get_fsd_ids(fsd_train)
    fsd_val_ids = get_fsd_ids(fsd_val)

    if len(fsd_train_ids) != len(set(fsd_train_ids)):
        raise ValueError(
            "Duplicate FSD training identifiers found."
        )

    if len(fsd_val_ids) != len(set(fsd_val_ids)):
        raise ValueError(
            "Duplicate FSD validation identifiers found."
        )

    if set(fsd_train_ids).intersection(set(fsd_val_ids)):
        raise ValueError(
            "FSD training and validation identifiers overlap."
        )

    print("Duplicate identifier checks: PASS")

    # --------------------------------------------------------
    # 13. BUILD STANDARDIZED DATASETS
    # --------------------------------------------------------

    print("\n[13] Building standardized experiment datasets...")

    # ESC training data

    esc_train_output = esc_train[
        ["filename", "fold", "target", "category"]
        + feature_columns
    ].copy()

    esc_train_output.insert(
        0,
        "source_dataset",
        "ESC50"
    )

    esc_train_output.insert(
        1,
        "source_id",
        esc_train_output["filename"].astype(str)
    )

    # FSD training data

    fsd_train_output = fsd_train[
        ["category"] + feature_columns
    ].copy()

    fsd_train_output.insert(
        0,
        "source_dataset",
        "FSD50K_CORE_PP"
    )

    fsd_train_output.insert(
        1,
        "source_id",
        fsd_train_ids
    )

    fsd_train_output.insert(
        2,
        "filename",
        fsd_train_ids
    )

    fsd_train_output.insert(
        3,
        "fold",
        np.nan
    )

    fsd_train_output.insert(
        4,
        "target",
        np.nan
    )

    # Combine training data

    combined_train = pd.concat(
        [
            esc_train_output,
            fsd_train_output
        ],
        ignore_index=True
    )

    # ESC independent fold 5 test data

    esc_test_output = esc_test[
        ["filename", "fold", "target", "category"]
        + feature_columns
    ].copy()

    esc_test_output.insert(
        0,
        "source_dataset",
        "ESC50"
    )

    esc_test_output.insert(
        1,
        "source_id",
        esc_test_output["filename"].astype(str)
    )

    # FSD independent validation data

    fsd_val_output = fsd_val[
        ["category"] + feature_columns
    ].copy()

    fsd_val_output.insert(
        0,
        "source_dataset",
        "FSD50K_CORE_PP"
    )

    fsd_val_output.insert(
        1,
        "source_id",
        fsd_val_ids
    )

    fsd_val_output.insert(
        2,
        "filename",
        fsd_val_ids
    )

    fsd_val_output.insert(
        3,
        "fold",
        np.nan
    )

    fsd_val_output.insert(
        4,
        "target",
        np.nan
    )

    # Standardize column order

    output_columns = (
        [
            "source_dataset",
            "source_id",
            "filename",
            "fold",
            "target",
            "category",
        ]
        + feature_columns
    )

    combined_train = combined_train[output_columns]
    esc_test_output = esc_test_output[output_columns]
    fsd_val_output = fsd_val_output[output_columns]

    # --------------------------------------------------------
    # 14. VALIDATE FINAL DATASET SIZES
    # --------------------------------------------------------

    print("\n[14] Validating final dataset sizes...")

    print(f"ESC training: {len(esc_train_output)}")
    print(f"FSD training: {len(fsd_train_output)}")
    print(f"Combined training: {len(combined_train)}")
    print(f"ESC fold 5 test: {len(esc_test_output)}")
    print(f"FSD validation: {len(fsd_val_output)}")

    if len(combined_train) != EXPECTED_COMBINED_TRAIN:
        raise ValueError(
            f"Expected {EXPECTED_COMBINED_TRAIN} combined training "
            f"records, found {len(combined_train)}."
        )

    if len(esc_test_output) != EXPECTED_ESC_TEST:
        raise ValueError(
            "ESC fold 5 test size is incorrect."
        )

    if len(fsd_val_output) != EXPECTED_FSD_VAL:
        raise ValueError(
            "FSD validation size is incorrect."
        )

    # --------------------------------------------------------
    # 15. VERIFY NO SOURCE DATASET LEAKAGE
    # --------------------------------------------------------

    print("\n[15] Checking dataset separation...")

    esc_train_sources = set(
        esc_train_output["source_id"]
    )

    esc_test_sources = set(
        esc_test_output["source_id"]
    )

    fsd_train_sources = set(
        fsd_train_output["source_id"]
    )

    fsd_val_sources = set(
        fsd_val_output["source_id"]
    )

    if esc_train_sources.intersection(esc_test_sources):
        raise ValueError(
            "ESC training and test data overlap."
        )

    if fsd_train_sources.intersection(fsd_val_sources):
        raise ValueError(
            "FSD training and validation data overlap."
        )

    if set(combined_train["source_id"]).intersection(
        set(esc_test_output["source_id"])
    ):
        raise ValueError(
            "Combined training and ESC test identifiers overlap."
        )

    print("Dataset separation: PASS")

    # --------------------------------------------------------
    # 16. CREATE CATEGORY SUMMARY
    # --------------------------------------------------------

    print("\n[16] Creating category summary...")

    all_categories = sorted(esc_categories)

    summary_rows = []

    for category in all_categories:

        summary_rows.append({
            "category": category,

            "esc50_train": int(
                (
                    esc_train_output["category"]
                    == category
                ).sum()
            ),

            "fsd50k_train": int(
                (
                    fsd_train_output["category"]
                    == category
                ).sum()
            ),

            "combined_train": int(
                (
                    combined_train["category"]
                    == category
                ).sum()
            ),

            "esc50_fold5_test": int(
                (
                    esc_test_output["category"]
                    == category
                ).sum()
            ),

            "fsd50k_validation": int(
                (
                    fsd_val_output["category"]
                    == category
                ).sum()
            ),
        })

    category_summary = pd.DataFrame(summary_rows)

    # --------------------------------------------------------
    # 17. SAVE OUTPUT FILES
    # --------------------------------------------------------

    print("\n[17] Saving experiment datasets...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    save_csv(
        combined_train,
        COMBINED_TRAIN_OUT
    )

    save_csv(
        esc_test_output,
        ESC_TEST_OUT
    )

    save_csv(
        fsd_val_output,
        FSD_VAL_OUT
    )

    save_csv(
        category_summary,
        CATEGORY_SUMMARY_OUT
    )

    print("Saved:")
    print(COMBINED_TRAIN_OUT)
    print(ESC_TEST_OUT)
    print(FSD_VAL_OUT)
    print(CATEGORY_SUMMARY_OUT)

    # --------------------------------------------------------
    # 18. GENERATE REPORT
    # --------------------------------------------------------

    print("\n[18] Generating experiment report...")

    report_lines = []

    report_lines.append(
        "SOUNDSENSE AI - FSD AUGMENTED EXPERIMENT DATASET REPORT"
    )

    report_lines.append("=" * 65)

    report_lines.append("")
    report_lines.append("SOURCE DATASETS")
    report_lines.append("-" * 65)

    report_lines.append(
        f"ESC-50 total records: {len(esc)}"
    )

    report_lines.append(
        f"ESC-50 training folds 1-4: {len(esc_train_output)}"
    )

    report_lines.append(
        f"ESC-50 independent fold 5 test: {len(esc_test_output)}"
    )

    report_lines.append(
        f"FSD50K CORE_PP training: {len(fsd_train_output)}"
    )

    report_lines.append(
        f"FSD50K CORE_PP validation: {len(fsd_val_output)}"
    )

    report_lines.append("")
    report_lines.append("FINAL EXPERIMENT DATASETS")
    report_lines.append("-" * 65)

    report_lines.append(
        f"Combined training records: {len(combined_train)}"
    )

    report_lines.append(
        f"ESC-50 fold 5 test records: {len(esc_test_output)}"
    )

    report_lines.append(
        f"FSD50K validation records: {len(fsd_val_output)}"
    )

    report_lines.append(
        f"Feature count: {len(feature_columns)}"
    )

    report_lines.append(
        f"Total ESC-50 categories: {len(esc_categories)}"
    )

    report_lines.append(
        f"FSD50K training categories: {len(fsd_train_categories)}"
    )

    report_lines.append(
        f"FSD50K validation categories: {len(fsd_val_categories)}"
    )

    report_lines.append("")
    report_lines.append("VALIDATION RESULTS")
    report_lines.append("-" * 65)

    report_lines.append("Feature schema: PASS")
    report_lines.append("Numeric feature validation: PASS")
    report_lines.append("Category compatibility: PASS")
    report_lines.append("ESC target mapping: PASS")
    report_lines.append("ESC fold counts: PASS")
    report_lines.append("Duplicate identifier checks: PASS")
    report_lines.append("Train/test separation: PASS")
    report_lines.append("FSD train/validation separation: PASS")
    report_lines.append("Final record counts: PASS")

    report_lines.append("")
    report_lines.append("CATEGORY DISTRIBUTION")
    report_lines.append("-" * 65)

    report_lines.append(
        category_summary.to_string(index=False)
    )

    report_lines.append("")
    report_lines.append("OUTPUT FILES")
    report_lines.append("-" * 65)

    report_lines.append(str(COMBINED_TRAIN_OUT))
    report_lines.append(str(ESC_TEST_OUT))
    report_lines.append(str(FSD_VAL_OUT))
    report_lines.append(str(CATEGORY_SUMMARY_OUT))

    report_lines.append("")
    report_lines.append(
        "Original ESC-50 and FSD50K source feature files were not modified."
    )

    report_text = "\n".join(report_lines)

    REPORT_OUT.write_text(
        report_text,
        encoding="utf-8"
    )

    print(f"Report saved: {REPORT_OUT}")

    # --------------------------------------------------------
    # 19. FINAL RESULT
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("EXPERIMENT DATASET BUILD: SUCCESS")
    print("=" * 65)

    print("Combined training records:", len(combined_train))
    print("ESC fold 5 test records:", len(esc_test_output))
    print("FSD validation records:", len(fsd_val_output))
    print("Feature columns:", len(feature_columns))

    print("\nAll validation checks passed.")
    print("Original source datasets remain unchanged.")


if __name__ == "__main__":
    main()
