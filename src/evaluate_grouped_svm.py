from pathlib import Path
import re
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
)
from sklearn.model_selection import StratifiedGroupKFold


# ============================================================
# SOUNDSENSE AI - GROUP-AWARE SVM CROSS-VALIDATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "processed" / "experiments"
    / "fsd_augmented_v1" / "combined_train.csv"
)

MODEL_PATH = (
    ROOT / "models" / "experiments"
    / "fsd_augmented_v1" / "augmented_svm_tuned_candidate.joblib"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "fsd_augmented_v1"
    / "grouped_svm_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_SPLITS = 3
RANDOM_STATE = 42

print("=" * 70)
print("SOUNDSENSE AI - GROUP-AWARE SVM EVALUATION")
print("=" * 70)


# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

print("\n[1] LOADING DATASET")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

required_columns = [
    "source_dataset",
    "source_id",
    "filename",
    "category",
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

print("Records:", len(df))
print("Categories:", df["category"].nunique())
print("Domains:", df["source_dataset"].value_counts().to_dict())


# ------------------------------------------------------------
# 2. LOAD THE REFERENCE TUNED SVM
# ------------------------------------------------------------

print("\n[2] LOADING TUNED REFERENCE SVM")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

reference_model = joblib.load(MODEL_PATH)

if not hasattr(reference_model, "predict"):
    raise TypeError("Loaded model does not provide predict().")

feature_names = getattr(
    reference_model,
    "feature_names_in_",
    None
)

if feature_names is None:
    raise ValueError(
        "Reference model has no feature_names_in_. "
        "Please inspect the saved model before continuing."
    )

feature_names = list(feature_names)

if len(feature_names) != 93:
    raise ValueError(
        f"Expected exactly 93 model features, got {len(feature_names)}"
    )

missing_features = [
    col for col in feature_names
    if col not in df.columns
]

if missing_features:
    raise ValueError(
        f"Model features missing from dataset: {missing_features}"
    )

print("Model:", type(reference_model).__name__)
print("Exact model features:", len(feature_names))

if hasattr(reference_model, "get_params"):
    params = reference_model.get_params()
    print("SVM kernel:", params.get("svm__kernel", "not available"))
    print("SVM C:", params.get("svm__C", "not available"))
    print("SVM gamma:", params.get("svm__gamma", "not available"))


# ------------------------------------------------------------
# 3. PREPARE LABELS AND FEATURES
# ------------------------------------------------------------

print("\n[3] PREPARING FEATURES")

X = df[feature_names].copy()
y = df["category"].astype(str).copy()

if X.shape[1] != 93:
    raise ValueError("Feature count mismatch.")

if X.isna().any().any():
    raise ValueError("NaN values found in features.")

if not np.isfinite(X.to_numpy(dtype=float)).all():
    raise ValueError("Infinite or non-finite feature values found.")

domains = (
    df["source_dataset"]
    .astype(str)
    .str.strip()
    .str.upper()
    .replace({"FSD50K_CORE_PP": "FSD50K"})
)

if not set(domains.unique()).issubset({"ESC50", "FSD50K"}):
    raise ValueError(
        f"Unexpected source domains: {sorted(domains.unique())}"
    )

print("Feature matrix:", X.shape)
print("Target categories:", y.nunique())


# ------------------------------------------------------------
# 4. BUILD SOURCE GROUP IDENTIFIERS
# ------------------------------------------------------------

print("\n[4] BUILDING SOURCE GROUPS")

groups = []

esc_pattern = re.compile(
    r"^\d+-(\d+)-[A-Za-z]+-\d+\.wav$",
    re.IGNORECASE
)

for _, row in df.iterrows():

    domain = str(row["source_dataset"]).upper()

    if domain == "ESC50":

        filename = Path(str(row["filename"])).name
        match = esc_pattern.match(filename)

        if not match:
            raise ValueError(
                f"Cannot extract ESC-50 source ID from: {filename}"
            )

        source_group = f"ESC50_{match.group(1)}"

    else:
        source_id = row["source_id"]

        if pd.isna(source_id) or str(source_id).strip() == "":
            source_id = Path(str(row["filename"])).stem

        source_group = f"FSD50K_{str(source_id).strip()}"

    groups.append(source_group)

groups = np.asarray(groups)

if len(groups) != len(df):
    raise ValueError("Group count does not match dataset records.")

group_count = len(np.unique(groups))

print("Total unique source groups:", group_count)
print("Repeated source groups:", len(groups) - group_count)


# ------------------------------------------------------------
# 5. AUDIT MIXED-CATEGORY SOURCE GROUPS
# ------------------------------------------------------------

print("\n[5] CHECKING MIXED-CATEGORY GROUPS")

group_category_counts = (
    pd.DataFrame({
        "source_group": groups,
        "category": y.to_numpy(),
    })
    .groupby("source_group")["category"]
    .nunique()
)

mixed_groups = group_category_counts[
    group_category_counts > 1
].index.tolist()

mixed_rows = df.loc[
    np.isin(groups, mixed_groups),
    ["source_dataset", "source_id", "filename", "category"]
].copy()

mixed_rows.insert(
    0,
    "source_group",
    groups[np.isin(groups, mixed_groups)]
)

mixed_path = OUTPUT_DIR / "mixed_category_source_groups.csv"
mixed_rows.to_csv(mixed_path, index=False)

print("Groups containing multiple categories:", len(mixed_groups))
print("Saved:", mixed_path)

if mixed_groups:
    print(
        "WARNING: Mixed-category groups detected. "
        "They will remain grouped and will not be silently removed."
    )


# ------------------------------------------------------------
# 6. CREATE DOMAIN-CATEGORY STRATIFICATION LABELS
# ------------------------------------------------------------

print("\n[6] PREPARING STRATIFIED GROUP SPLIT")

stratification_labels = (
    domains + "__" + y
).to_numpy()

strata_group_counts = (
    pd.DataFrame({
        "stratum": stratification_labels,
        "group": groups,
    })
    .drop_duplicates()
    .groupby("stratum")["group"]
    .nunique()
)

minimum_groups = int(strata_group_counts.min())

print("Domain-category combinations:", len(strata_group_counts))
print("Minimum distinct groups in a combination:", minimum_groups)

if minimum_groups < N_SPLITS:
    raise ValueError(
        "Not enough distinct groups for every domain-category "
        "combination across 3 folds."
    )


# ------------------------------------------------------------
# 7. GROUP-AWARE CROSS-VALIDATION
# ------------------------------------------------------------

print("\n[7] RUNNING GROUP-AWARE CROSS-VALIDATION")

cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

all_predictions = []
fold_metrics = []
fold_assignments = []

all_categories = sorted(y.unique())

domain_category_labels = {
    domain: sorted(y[domains == domain].unique())
    for domain in sorted(domains.unique())
}

for fold_number, (train_idx, valid_idx) in enumerate(
    cv.split(X, stratification_labels, groups),
    start=1
):

    print("\n" + "-" * 60)
    print(f"FOLD {fold_number}")
    print("-" * 60)

    train_groups = set(groups[train_idx])
    valid_groups = set(groups[valid_idx])

    overlap = train_groups.intersection(valid_groups)

    if overlap:
        raise RuntimeError(
            f"Group leakage found in fold {fold_number}: {len(overlap)}"
        )

    X_train = X.iloc[train_idx]
    X_valid = X.iloc[valid_idx]

    y_train = y.iloc[train_idx]
    y_valid = y.iloc[valid_idx]

    # Fresh unfitted clone for each fold.
    model = clone(reference_model)

    model.fit(X_train, y_train)

    predictions = model.predict(X_valid)

    predictions = np.asarray(predictions).astype(str)

    # Overall fold metrics.
    fold_accuracy = accuracy_score(y_valid, predictions)

    fold_macro_f1 = f1_score(
        y_valid,
        predictions,
        labels=all_categories,
        average="macro",
        zero_division=0,
    )

    fold_balanced_accuracy = balanced_accuracy_score(
        y_valid,
        predictions,
    )

    print("Training recordings:", len(train_idx))
    print("Validation recordings:", len(valid_idx))
    print("Training groups:", len(train_groups))
    print("Validation groups:", len(valid_groups))
    print("Group overlap:", len(overlap))
    print(f"Accuracy: {fold_accuracy:.4f}")
    print(f"Macro F1 (all categories): {fold_macro_f1:.4f}")
    print(f"Balanced accuracy: {fold_balanced_accuracy:.4f}")

    fold_metrics.append({
        "fold": fold_number,
        "train_records": len(train_idx),
        "validation_records": len(valid_idx),
        "train_groups": len(train_groups),
        "validation_groups": len(valid_groups),
        "group_overlap": len(overlap),
        "accuracy": fold_accuracy,
        "macro_f1_all_categories": fold_macro_f1,
        "balanced_accuracy": fold_balanced_accuracy,
    })

    # Keep out-of-fold predictions.
    fold_prediction_df = df.iloc[valid_idx][
        ["source_dataset", "source_id", "filename", "category"]
    ].copy()

    fold_prediction_df["fold"] = fold_number
    fold_prediction_df["source_group"] = groups[valid_idx]
    fold_prediction_df["actual_category"] = y_valid.to_numpy()
    fold_prediction_df["predicted_category"] = predictions
    fold_prediction_df["correct"] = (
        fold_prediction_df["actual_category"]
        == fold_prediction_df["predicted_category"]
    )

    all_predictions.append(fold_prediction_df)

    # Save fold assignment records.
    fold_assignments.append(
        pd.DataFrame({
            "row_index": valid_idx,
            "fold": fold_number,
            "source_group": groups[valid_idx],
        })
    )

    # Domain-specific metrics.
    for domain in sorted(domains.unique()):

        domain_mask = domains.iloc[valid_idx].to_numpy() == domain

        if not domain_mask.any():
            continue

        domain_true = y_valid.to_numpy()[domain_mask]
        domain_pred = predictions[domain_mask]

        domain_labels = domain_category_labels[domain]

        domain_accuracy = accuracy_score(
            domain_true,
            domain_pred,
        )

        domain_f1 = f1_score(
            domain_true,
            domain_pred,
            labels=domain_labels,
            average="macro",
            zero_division=0,
        )

        print(
            f"{domain} | "
            f"records={domain_mask.sum()} | "
            f"accuracy={domain_accuracy:.4f} | "
            f"macro_f1={domain_f1:.4f}"
        )

        fold_metrics[-1][f"{domain.lower()}_accuracy"] = domain_accuracy
        fold_metrics[-1][f"{domain.lower()}_macro_f1"] = domain_f1


# ------------------------------------------------------------
# 8. SAVE RESULTS
# ------------------------------------------------------------

print("\n[8] SAVING RESULTS")

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True,
)

metrics_df = pd.DataFrame(fold_metrics)

assignments_df = pd.concat(
    fold_assignments,
    ignore_index=True,
)

metrics_path = OUTPUT_DIR / "grouped_cv_fold_metrics.csv"
predictions_path = OUTPUT_DIR / "grouped_cv_predictions.csv"
assignments_path = OUTPUT_DIR / "grouped_cv_assignments.csv"
class_report_path = OUTPUT_DIR / "grouped_cv_classification_report.csv"
summary_path = OUTPUT_DIR / "grouped_cv_summary.txt"

metrics_df.to_csv(metrics_path, index=False)
predictions_df.to_csv(predictions_path, index=False)
assignments_df.to_csv(assignments_path, index=False)

# Classification report for every category and source domain.
report_rows = []

for domain in sorted(domains.unique()):

    domain_predictions = predictions_df[
        predictions_df["source_dataset"].str.upper() == domain
    ]

    labels = domain_category_labels[domain]

    report = classification_report(
        domain_predictions["actual_category"],
        domain_predictions["predicted_category"],
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    for category, values in report.items():

        if category in ("accuracy", "macro avg", "weighted avg"):
            continue

        if isinstance(values, dict):
            report_rows.append({
                "domain": domain,
                "category": category,
                "precision": values["precision"],
                "recall": values["recall"],
                "f1_score": values["f1-score"],
                "support": values["support"],
            })

pd.DataFrame(report_rows).to_csv(
    class_report_path,
    index=False,
)

# Pooled out-of-fold metrics.
pooled_accuracy = accuracy_score(
    predictions_df["actual_category"],
    predictions_df["predicted_category"],
)

pooled_macro_f1 = f1_score(
    predictions_df["actual_category"],
    predictions_df["predicted_category"],
    labels=all_categories,
    average="macro",
    zero_division=0,
)

pooled_balanced_accuracy = balanced_accuracy_score(
    predictions_df["actual_category"],
    predictions_df["predicted_category"],
)

summary_lines = [
    "SOUNDSENSE AI - GROUP-AWARE SVM EVALUATION",
    "=" * 55,
    f"Total records: {len(df)}",
    f"Unique source groups: {group_count}",
    f"Categories: {len(all_categories)}",
    f"Folds: {N_SPLITS}",
    f"Random state: {RANDOM_STATE}",
    f"Mixed-category source groups: {len(mixed_groups)}",
    "",
    "POOLED OUT-OF-FOLD METRICS",
    "-" * 55,
    f"Accuracy: {pooled_accuracy:.4f}",
    f"Macro F1 (all categories): {pooled_macro_f1:.4f}",
    f"Balanced accuracy: {pooled_balanced_accuracy:.4f}",
    "",
    "FOLD METRICS",
    "-" * 55,
    metrics_df.to_string(index=False),
    "",
    "DOMAIN SUMMARY",
    "-" * 55,
]

for domain in sorted(domains.unique()):

    domain_predictions = predictions_df[
        predictions_df["source_dataset"].str.upper() == domain
    ]

    labels = domain_category_labels[domain]

    domain_accuracy = accuracy_score(
        domain_predictions["actual_category"],
        domain_predictions["predicted_category"],
    )

    domain_f1 = f1_score(
        domain_predictions["actual_category"],
        domain_predictions["predicted_category"],
        labels=labels,
        average="macro",
        zero_division=0,
    )

    summary_lines.extend([
        f"{domain}:",
        f"  Records: {len(domain_predictions)}",
        f"  Accuracy: {domain_accuracy:.4f}",
        f"  Macro F1 (categories in domain): {domain_f1:.4f}",
        "",
    ])

summary_lines.extend([
    "NOTE:",
    "This is group-aware cross-validation on combined training data.",
    "It is not a new independent test set.",
    "The saved reference model was not overwritten.",
])

summary_path.write_text(
    "\n".join(summary_lines),
    encoding="utf-8",
)

print("Saved:", metrics_path)
print("Saved:", predictions_path)
print("Saved:", assignments_path)
print("Saved:", class_report_path)
print("Saved:", summary_path)

print("\n" + "=" * 70)
print("GROUP-AWARE SVM EVALUATION COMPLETE")
print("=" * 70)

print(f"Pooled accuracy: {pooled_accuracy:.4f}")
print(f"Pooled macro F1: {pooled_macro_f1:.4f}")
print(f"Balanced accuracy: {pooled_balanced_accuracy:.4f}")

print("\nNo saved model was overwritten.")
print("No training dataset was modified.")

