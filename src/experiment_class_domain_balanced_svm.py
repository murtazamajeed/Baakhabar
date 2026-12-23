from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score


# ============================================================
# SOUNDSENSE AI
# CLASS-DOMAIN BALANCED SVM EXPERIMENT
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "processed" / "experiments"
    / "fsd_augmented_v1" / "combined_train.csv"
)

REFERENCE_MODEL_PATH = (
    ROOT / "models" / "experiments" / "fsd_augmented_v1"
    / "augmented_svm_tuned_candidate.joblib"
)

OUTPUT_DIR = ROOT / "outputs" / "fsd_augmented_v1"
MODEL_DIR = ROOT / "models" / "experiments" / "fsd_augmented_v1"

CANDIDATE_PATH = MODEL_DIR / "class_domain_balanced_svm_candidate.joblib"

FOLD_METRICS_PATH = OUTPUT_DIR / "class_domain_balanced_svm_cv_fold_metrics.csv"
DOMAIN_METRICS_PATH = OUTPUT_DIR / "class_domain_balanced_svm_cv_domain_metrics.csv"
SUMMARY_PATH = OUTPUT_DIR / "class_domain_balanced_svm_cv_summary.csv"
DOMAIN_SUMMARY_PATH = OUTPUT_DIR / "class_domain_balanced_svm_cv_domain_summary.csv"
DISTRIBUTION_PATH = OUTPUT_DIR / "class_domain_balanced_svm_training_distribution.csv"
REPORT_PATH = OUTPUT_DIR / "class_domain_balanced_svm_cv_report.txt"

N_SPLITS = 3
RANDOM_STATE = 42

BASELINE_NAME = "Tuned_SVM_Baseline"
BALANCED_NAME = "Class_Domain_Balanced_SVM"

DOMAINS = ["ESC50", "FSD50K"]


def normalize_domain(value):
    value = str(value).strip().upper()

    if "ESC50" in value:
        return "ESC50"

    if "FSD50K" in value:
        return "FSD50K"

    raise ValueError(f"Unknown source_dataset value: {value}")


def load_reference_model():
    print("\n[1] LOADING TUNED REFERENCE MODEL")

    if not REFERENCE_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Tuned reference model not found:\n{REFERENCE_MODEL_PATH}"
        )

    model = joblib.load(REFERENCE_MODEL_PATH)

    if not hasattr(model, "feature_names_in_"):
        raise ValueError(
            "Reference model does not contain feature_names_in_."
        )

    if "svm" not in model.named_steps:
        raise ValueError(
            f"Expected Pipeline step 'svm'. Found: {list(model.named_steps)}"
        )

    feature_names = list(model.feature_names_in_)
    classes = list(model.named_steps["svm"].classes_)

    print(f"Model: {type(model).__name__}")
    print(f"Pipeline: {list(model.named_steps)}")
    print(f"Kernel: {model.named_steps['svm'].kernel}")
    print(f"C: {model.named_steps['svm'].C}")
    print(f"Gamma: {model.named_steps['svm'].gamma}")
    print(f"Class weight: {model.named_steps['svm'].class_weight}")
    print(f"Features: {len(feature_names)}")
    print(f"Classes: {len(classes)}")

    return model, feature_names, classes


def load_training_data(feature_names, expected_classes):
    print("\n[2] LOADING COMBINED TRAINING DATA")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training CSV not found:\n{DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    required_columns = {
        "category",
        "source_dataset",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    missing_features = [
        name for name in feature_names if name not in df.columns
    ]

    if missing_features:
        raise ValueError(
            "Feature schema mismatch. Missing features:\n"
            + "\n".join(missing_features[:20])
        )

    df = df.copy()
    df["category"] = df["category"].astype(str)
    df["domain"] = df["source_dataset"].apply(normalize_domain)

    X = df[feature_names].apply(pd.to_numeric, errors="coerce")
    y = df["category"].astype(str)

    if X.isna().any().any():
        raise ValueError("Feature data contains missing or non-numeric values.")

    if not np.isfinite(X.to_numpy(dtype=np.float64)).all():
        raise ValueError("Feature data contains infinite values.")

    actual_classes = set(y.unique())
    expected_classes = set(map(str, expected_classes))

    if actual_classes != expected_classes:
        raise ValueError(
            "Training labels do not match the reference model classes.\n"
            f"Missing: {sorted(expected_classes - actual_classes)}\n"
            f"Extra: {sorted(actual_classes - expected_classes)}"
        )

    print(f"Training records: {len(df)}")
    print(f"Feature count: {X.shape[1]}")
    print(f"Category count: {y.nunique()}")

    print("\nDomain distribution:")
    print(df["domain"].value_counts())

    print("\nFEATURE SCHEMA: PASS")

    return df, X, y


def build_class_domain_weights(training_df):
    """
    Give each class equal total weight.

    If a class occurs in both domains:
        ESC50 receives half of that class's weight.
        FSD50K receives half of that class's weight.

    If a class occurs in only one domain:
        That available domain receives the full class weight.

    The final weights are normalized to mean 1.0.
    """

    counts = (
        training_df
        .groupby(["category", "domain"])
        .size()
        .to_dict()
    )

    domains_per_class = (
        training_df
        .groupby("category")["domain"]
        .nunique()
        .to_dict()
    )

    weights = np.empty(len(training_df), dtype=np.float64)

    for position, (category, domain) in enumerate(
        zip(training_df["category"], training_df["domain"])
    ):
        cell_count = counts[(category, domain)]
        number_of_domains = domains_per_class[category]

        weights[position] = (
            1.0 / (number_of_domains * cell_count)
        )

    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Invalid sample weights generated.")

    weights = weights / weights.mean()

    return weights


def evaluate_domain_metrics(
    y_true,
    y_pred,
    domains,
    classes,
    model_name,
    fold_number
):
    rows = []

    for domain in DOMAINS:
        mask = domains.to_numpy() == domain

        if not np.any(mask):
            continue

        domain_true = y_true.iloc[np.where(mask)[0]]
        domain_pred = y_pred[mask]

        domain_labels = np.unique(domain_true)

        domain_accuracy = accuracy_score(
            domain_true,
            domain_pred
        )

        domain_f1 = f1_score(
            domain_true,
            domain_pred,
            labels=domain_labels,
            average="macro",
            zero_division=0
        )

        rows.append({
            "fold": fold_number,
            "model": model_name,
            "domain": domain,
            "samples": int(mask.sum()),
            "accuracy": float(domain_accuracy),
            "macro_f1": float(domain_f1),
            "classes_present": len(domain_labels)
        })

    return rows


def evaluate_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    val_domains,
    classes,
    model_name,
    fold_number,
    sample_weights=None
):
    if sample_weights is None:
        model.fit(X_train, y_train)
    else:
        model.fit(
            X_train,
            y_train,
            svm__sample_weight=sample_weights
        )

    predictions = model.predict(X_val)

    overall_accuracy = accuracy_score(y_val, predictions)

    overall_macro_f1 = f1_score(
        y_val,
        predictions,
        labels=classes,
        average="macro",
        zero_division=0
    )

    domain_rows = evaluate_domain_metrics(
        y_true=y_val,
        y_pred=predictions,
        domains=val_domains,
        classes=classes,
        model_name=model_name,
        fold_number=fold_number
    )

    domain_f1_values = [
        row["macro_f1"] for row in domain_rows
    ]

    equal_domain_f1 = float(np.mean(domain_f1_values))

    result = {
        "fold": fold_number,
        "model": model_name,
        "accuracy": float(overall_accuracy),
        "macro_f1_all_50": float(overall_macro_f1),
        "equal_domain_f1": equal_domain_f1
    }

    for row in domain_rows:
        result[f"{row['domain'].lower()}_macro_f1"] = row["macro_f1"]

    print(f"\nModel: {model_name}")
    print(f"Overall accuracy: {overall_accuracy:.4f}")
    print(f"Overall Macro F1: {overall_macro_f1:.4f}")

    for row in domain_rows:
        print(
            f"{row['domain']} Macro F1: "
            f"{row['macro_f1']:.4f}"
        )

    print(f"Equal-domain Macro F1: {equal_domain_f1:.4f}")

    return result, domain_rows


def main():
    warnings.filterwarnings("ignore")

    print("=" * 65)
    print("SOUNDSENSE AI - CLASS-DOMAIN BALANCED SVM EXPERIMENT")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    reference_model, feature_names, classes = load_reference_model()

    df, X, y = load_training_data(
        feature_names,
        classes
    )

    print("\n[3] PREPARING CLASS-DOMAIN STRATIFIED CROSS-VALIDATION")

    strata = (
        df["category"].astype(str)
        + "||"
        + df["domain"].astype(str)
    )

    stratum_counts = strata.value_counts()

    if stratum_counts.min() < N_SPLITS:
        insufficient = stratum_counts[
            stratum_counts < N_SPLITS
        ]

        raise ValueError(
            "Some class-domain groups have fewer than "
            f"{N_SPLITS} samples:\n{insufficient}"
        )

    print("Stratification check: PASS")
    print(f"Number of folds: {N_SPLITS}")

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    fold_records = []
    domain_records = []

    print("\n[4] STARTING MODEL COMPARISON")

    for fold_number, (train_indices, val_indices) in enumerate(
        splitter.split(X, strata),
        start=1
    ):
        print("\n" + "=" * 10 + f" FOLD {fold_number}/{N_SPLITS} " + "=" * 10)

        X_train = X.iloc[train_indices]
        y_train = y.iloc[train_indices]

        X_val = X.iloc[val_indices]
        y_val = y.iloc[val_indices]

        train_df = df.iloc[train_indices].copy()
        val_domains = df.iloc[val_indices]["domain"].reset_index(drop=True)

        print(f"Training samples: {len(train_indices)}")
        print(f"Validation samples: {len(val_indices)}")

        print("\nTraining source distribution:")
        print(train_df["domain"].value_counts())

        # Baseline: existing tuned SVM with its original class weights.
        baseline_model = clone(reference_model)

        baseline_result, baseline_domains = evaluate_model(
            model=baseline_model,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            val_domains=val_domains,
            classes=classes,
            model_name=BASELINE_NAME,
            fold_number=fold_number
        )

        fold_records.append(baseline_result)
        domain_records.extend(baseline_domains)

        # New model: class-domain weighting replaces class_weight.
        balanced_model = clone(reference_model)
        balanced_model.set_params(svm__class_weight=None)

        sample_weights = build_class_domain_weights(train_df)

        print(
            "\nClass-domain sample weights: "
            f"minimum={sample_weights.min():.5f}, "
            f"maximum={sample_weights.max():.5f}, "
            f"mean={sample_weights.mean():.5f}"
        )

        balanced_result, balanced_domains = evaluate_model(
            model=balanced_model,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            val_domains=val_domains,
            classes=classes,
            model_name=BALANCED_NAME,
            fold_number=fold_number,
            sample_weights=sample_weights
        )

        fold_records.append(balanced_result)
        domain_records.extend(balanced_domains)

        print(f"\nFold {fold_number} completed.")

    print("\n[5] TRAINING FULL-DATA CANDIDATE")

    full_weights = build_class_domain_weights(df)

    final_candidate = clone(reference_model)
    final_candidate.set_params(svm__class_weight=None)

    final_candidate.fit(
        X,
        y,
        svm__sample_weight=full_weights
    )

    joblib.dump(final_candidate, CANDIDATE_PATH)

    print(f"Candidate saved:\n{CANDIDATE_PATH}")

    print("\n[6] GENERATING REPORTS")

    fold_metrics = pd.DataFrame(fold_records)
    domain_metrics = pd.DataFrame(domain_records)

    fold_metrics.to_csv(
        FOLD_METRICS_PATH,
        index=False
    )

    domain_metrics.to_csv(
        DOMAIN_METRICS_PATH,
        index=False
    )

    summary = (
        fold_metrics
        .groupby("model")
        .agg(
            mean_accuracy=("accuracy", "mean"),
            std_accuracy=("accuracy", "std"),
            mean_macro_f1_all_50=("macro_f1_all_50", "mean"),
            std_macro_f1_all_50=("macro_f1_all_50", "std"),
            mean_equal_domain_f1=("equal_domain_f1", "mean"),
            std_equal_domain_f1=("equal_domain_f1", "std")
        )
        .reset_index()
    )

    domain_summary = (
        domain_metrics
        .groupby(["model", "domain"])
        .agg(
            mean_accuracy=("accuracy", "mean"),
            mean_macro_f1=("macro_f1", "mean"),
            mean_samples=("samples", "mean")
        )
        .reset_index()
    )

    summary.to_csv(SUMMARY_PATH, index=False)
    domain_summary.to_csv(DOMAIN_SUMMARY_PATH, index=False)

    distribution = (
        df.groupby(["category", "domain"])
        .size()
        .rename("samples")
        .reset_index()
    )

    distribution["class_total"] = (
        distribution.groupby("category")["samples"].transform("sum")
    )

    distribution["domain_share_within_class"] = (
        distribution["samples"] / distribution["class_total"]
    )

    distribution.to_csv(
        DISTRIBUTION_PATH,
        index=False
    )

    report_lines = []

    report_lines.append("=" * 65)
    report_lines.append(
        "SOUNDSENSE AI - CLASS-DOMAIN BALANCED SVM REPORT"
    )
    report_lines.append("=" * 65)

    report_lines.append(f"Training samples: {len(df)}")
    report_lines.append(f"Features: {len(feature_names)}")
    report_lines.append(f"Classes: {len(classes)}")
    report_lines.append(f"Cross-validation folds: {N_SPLITS}")
    report_lines.append("")

    report_lines.append("CLASS-DOMAIN WEIGHTING METHOD")
    report_lines.append(
        "Each class receives equal total sample-weight mass."
    )
    report_lines.append(
        "Within each class, each represented domain receives "
        "an equal share."
    )
    report_lines.append(
        "SVM class_weight is set to None for this candidate, "
        "so class balancing is not applied twice."
    )
    report_lines.append("")

    report_lines.append("CROSS-VALIDATION SUMMARY")
    report_lines.append(summary.to_string(index=False))
    report_lines.append("")

    report_lines.append("DOMAIN-SPECIFIC SUMMARY")
    report_lines.append(domain_summary.to_string(index=False))
    report_lines.append("")

    report_lines.append("INTERPRETATION")
    report_lines.append(
        "Compare the new candidate against the tuned baseline "
        "across all folds and both domains."
    )
    report_lines.append(
        "Do not select a model from a tiny difference in one metric "
        "alone."
    )
    report_lines.append(
        "The cross-validation results use the combined training data; "
        "the held-out evaluation datasets are not used in this script."
    )
    report_lines.append("")

    report_text = "\n".join(report_lines)

    REPORT_PATH.write_text(
        report_text,
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("FINAL CROSS-VALIDATION COMPARISON")
    print("=" * 65)
    print(summary.to_string(index=False))

    print("\n" + "=" * 65)
    print("DOMAIN-SPECIFIC SUMMARY")
    print("=" * 65)
    print(domain_summary.to_string(index=False))

    print("\nSaved reports:")
    print(FOLD_METRICS_PATH)
    print(DOMAIN_METRICS_PATH)
    print(SUMMARY_PATH)
    print(DOMAIN_SUMMARY_PATH)
    print(DISTRIBUTION_PATH)
    print(REPORT_PATH)

    print("\nOriginal models were NOT overwritten.")

    print("\n" + "=" * 65)
    print("CLASS-DOMAIN BALANCED EXPERIMENT COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
