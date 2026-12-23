import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score


# ================================================================
# SOUNDSENSE AI
# DOMAIN-BALANCED SVM EXPERIMENT
#
# Original tuned SVM vs Domain-weighted tuned SVM
#
# Training only:
#   ESC50: 1600
#   FSD50K CORE_PP: 3875
#   Combined: 5475
#
# Acoustic features: 93
# Categories: 50
# CV: 3-fold
#
# Existing models and datasets remain unchanged.
# ================================================================


ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = (
    ROOT
    / "data"
    / "processed"
    / "experiments"
    / "fsd_augmented_v1"
    / "combined_train.csv"
)

REFERENCE_MODEL_PATH = (
    ROOT
    / "models"
    / "experiments"
    / "fsd_augmented_v1"
    / "augmented_svm_tuned_candidate.joblib"
)

MODEL_DIR = (
    ROOT
    / "models"
    / "experiments"
    / "fsd_augmented_v1"
)

OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "fsd_augmented_v1"
)

EXPECTED_FEATURES = 93
EXPECTED_CLASSES = 50

N_SPLITS = 3
RANDOM_STATE = 42


# ================================================================
# VALIDATION FUNCTIONS
# ================================================================

def check_file(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )


def normalize_domain(value):

    value = str(value).strip().upper()
    value = value.replace("_", "").replace("-", "")

    if "ESC50" in value:
        return "ESC50"

    if "FSD50K" in value:
        return "FSD50K"

    raise ValueError(
        f"Unknown dataset source: {value}"
    )


# ================================================================
# LOAD REFERENCE TUNED MODEL
# ================================================================

def load_reference_model():

    print("\n[1] LOADING TUNED REFERENCE MODEL")

    check_file(REFERENCE_MODEL_PATH)

    model = joblib.load(REFERENCE_MODEL_PATH)

    if not isinstance(model, Pipeline):
        raise TypeError(
            "Reference model must be a Scikit-learn Pipeline."
        )

    if "scaler" not in model.named_steps:
        raise ValueError(
            "StandardScaler step missing."
        )

    if "svm" not in model.named_steps:
        raise ValueError(
            "Expected pipeline step named 'svm'."
        )

    if not hasattr(model, "feature_names_in_"):
        raise ValueError(
            "Reference model feature names unavailable."
        )

    feature_names = list(model.feature_names_in_)

    if len(feature_names) != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected 93 model features, "
            f"found {len(feature_names)}."
        )

    if not all(
        str(name).startswith("segment_")
        for name in feature_names
    ):
        raise ValueError(
            "Unexpected metadata column found in model features."
        )

    reference_svm = model.named_steps["svm"]

    params = {
        "kernel": reference_svm.kernel,
        "C": reference_svm.C,
        "gamma": reference_svm.gamma,
        "class_weight": reference_svm.class_weight,
        "decision_function_shape": reference_svm.decision_function_shape,
        "cache_size": reference_svm.cache_size,
        "tol": reference_svm.tol,
        "shrinking": reference_svm.shrinking,
        "random_state": reference_svm.random_state,
        "max_iter": reference_svm.max_iter,
    }

    classes = [str(c) for c in model.classes_]

    if len(classes) != EXPECTED_CLASSES:
        raise ValueError(
            f"Expected 50 classes, found {len(classes)}."
        )

    print("Model:", type(model).__name__)
    print("Pipeline:", list(model.named_steps.keys()))
    print("Kernel:", params["kernel"])
    print("C:", params["C"])
    print("Gamma:", params["gamma"])
    print("Features:", len(feature_names))
    print("Classes:", len(classes))

    return feature_names, classes, params


# ================================================================
# LOAD COMBINED TRAINING DATA
# ================================================================

def load_training_data(feature_names, classes):

    print("\n[2] LOADING COMBINED TRAINING DATA")

    check_file(TRAIN_FILE)

    df = pd.read_csv(TRAIN_FILE)

    if df.empty:
        raise ValueError("Training dataset is empty.")

    required_columns = {
        "category",
        "source_dataset",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing metadata columns: {missing}"
        )

    # CRITICAL:
    # Select only the exact 93 features used by the trained model.
    # fold and target are metadata, not acoustic features.

    missing_features = [
        column
        for column in feature_names
        if column not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing acoustic features: {missing_features}"
        )

    X = df.loc[:, feature_names].apply(
        pd.to_numeric,
        errors="raise"
    ).astype(np.float64)

    if X.shape[1] != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected 93 features, found {X.shape[1]}."
        )

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(
            "NaN or infinite values found in features."
        )

    y = (
        df["category"]
        .astype(str)
        .str.strip()
    )

    domains = df["source_dataset"].apply(
        normalize_domain
    )

    if y.isna().any() or (y == "").any():
        raise ValueError("Missing category labels found.")

    data_classes = set(y.unique())
    model_classes = set(classes)

    if data_classes != model_classes:
        raise ValueError(
            "Training classes do not match reference model.\n"
            f"Data-only: {sorted(data_classes - model_classes)}\n"
            f"Model-only: {sorted(model_classes - data_classes)}"
        )

    if set(domains.unique()) != {"ESC50", "FSD50K"}:
        raise ValueError(
            f"Unexpected training domains: {domains.unique()}"
        )

    print("Training records:", len(df))
    print("Feature count:", len(feature_names))
    print("Category count:", y.nunique())

    print("\nDomain distribution:")
    print(domains.value_counts().to_string())

    print("\nFEATURE SCHEMA: PASS")

    return X, y, domains


# ================================================================
# CREATE IDENTICAL SVM MODEL
# ================================================================

def create_model(params):

    return Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "svm",
            SVC(**params)
        )
    ])


# ================================================================
# DOMAIN SAMPLE WEIGHTS
# ================================================================

def calculate_domain_weights(domains):

    counts = domains.value_counts()

    number_of_domains = len(counts)
    total_samples = len(domains)

    weights = domains.map(
        lambda domain:
            total_samples /
            (number_of_domains * counts[domain])
    ).to_numpy(dtype=np.float64)

    if not np.isfinite(weights).all():
        raise ValueError("Invalid sample weights.")

    if (weights <= 0).any():
        raise ValueError("Sample weights must be positive.")

    return weights


# ================================================================
# METRIC FUNCTIONS
# ================================================================

def calculate_macro_f1(y_true, y_pred, labels):

    return f1_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0
    )


def evaluate_domain(y_true, y_pred, validation_domains,
                    domain_name, domain_classes):

    mask = (
        validation_domains.to_numpy() == domain_name
    )

    true_values = y_true.iloc[
        np.flatnonzero(mask)
    ]

    predicted_values = y_pred[mask]

    accuracy = accuracy_score(
        true_values,
        predicted_values
    )

    macro_f1 = calculate_macro_f1(
        true_values,
        predicted_values,
        domain_classes
    )

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "samples": int(mask.sum()),
        "classes": len(domain_classes)
    }


# ================================================================
# CROSS-VALIDATION EXPERIMENT
# ================================================================

def run_experiment(X, y, domains, classes, params):

    print("\n[3] PREPARING STRATIFIED CROSS-VALIDATION")

    # Keep each domain-category combination in every fold.
    strata = (
        domains.astype(str)
        + "__"
        + y.astype(str)
    )

    stratum_counts = strata.value_counts()

    insufficient = (
        stratum_counts[stratum_counts < N_SPLITS]
    )

    if not insufficient.empty:

        raise ValueError(
            "Some domain-category groups have fewer than "
            f"{N_SPLITS} recordings:\n"
            f"{insufficient.to_string()}"
        )

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    splits = list(
        splitter.split(X, strata)
    )

    # Category lists for each domain are fixed using training data.
    domain_classes = {
        domain: sorted(
            y[domains == domain].unique().tolist()
        )
        for domain in ["ESC50", "FSD50K"]
    }

    print("Stratification check: PASS")
    print("Number of folds:", N_SPLITS)

    fold_results = []
    domain_results = []

    print("\n[4] STARTING MODEL COMPARISON")

    for fold_number, (train_indices, val_indices) in enumerate(
        splits,
        start=1
    ):

        print(
            f"\n========== FOLD {fold_number}/{N_SPLITS} =========="
        )

        X_train = X.iloc[train_indices]
        X_val = X.iloc[val_indices]

        y_train = y.iloc[train_indices]
        y_val = y.iloc[val_indices]

        domain_train = domains.iloc[train_indices]
        domain_val = domains.iloc[val_indices]

        print("Training samples:", len(X_train))
        print("Validation samples:", len(X_val))

        print("\nTraining source distribution:")
        print(
            domain_train.value_counts().to_string()
        )

        # Model A: Original tuned SVM, no domain sample weights.
        baseline = create_model(params)

        baseline.fit(
            X_train,
            y_train
        )

        baseline_predictions = baseline.predict(
            X_val
        )

        # Model B: Same SVM, equal total sample weight per domain.
        weights = calculate_domain_weights(
            domain_train
        )

        balanced = create_model(params)

        balanced.fit(
            X_train,
            y_train,
            svm__sample_weight=weights
        )

        balanced_predictions = balanced.predict(
            X_val
        )

        model_predictions = {
            "Tuned_SVM_Baseline": baseline_predictions,
            "Domain_Balanced_SVM": balanced_predictions
        }

        for model_name, predictions in model_predictions.items():

            predictions = pd.Series(
                predictions,
                index=y_val.index
            ).astype(str)

            esc_results = evaluate_domain(
                y_val,
                predictions,
                domain_val,
                "ESC50",
                domain_classes["ESC50"]
            )

            fsd_results = evaluate_domain(
                y_val,
                predictions,
                domain_val,
                "FSD50K",
                domain_classes["FSD50K"]
            )

            # Give each dataset equal importance.
            equal_domain_f1 = (
                esc_results["macro_f1"]
                + fsd_results["macro_f1"]
            ) / 2

            overall_f1 = calculate_macro_f1(
                y_val,
                predictions,
                classes
            )

            overall_accuracy = accuracy_score(
                y_val,
                predictions
            )

            fold_results.append({
                "fold": fold_number,
                "model": model_name,
                "accuracy": overall_accuracy,
                "macro_f1_all_50": overall_f1,
                "equal_domain_macro_f1": equal_domain_f1,
                "esc50_macro_f1": esc_results["macro_f1"],
                "fsd50k_macro_f1": fsd_results["macro_f1"],
            })

            domain_results.append({
                "fold": fold_number,
                "model": model_name,
                "domain": "ESC50",
                "samples": esc_results["samples"],
                "classes": esc_results["classes"],
                "accuracy": esc_results["accuracy"],
                "macro_f1": esc_results["macro_f1"],
            })

            domain_results.append({
                "fold": fold_number,
                "model": model_name,
                "domain": "FSD50K",
                "samples": fsd_results["samples"],
                "classes": fsd_results["classes"],
                "accuracy": fsd_results["accuracy"],
                "macro_f1": fsd_results["macro_f1"],
            })

            print(f"\nModel: {model_name}")
            print("Overall accuracy:",
                  round(overall_accuracy, 4))
            print("Overall Macro F1:",
                  round(overall_f1, 4))
            print("ESC50 Macro F1:",
                  round(esc_results["macro_f1"], 4))
            print("FSD50K Macro F1:",
                  round(fsd_results["macro_f1"], 4))
            print("Equal-domain Macro F1:",
                  round(equal_domain_f1, 4))

        print(f"\nFold {fold_number} completed.")

    return fold_results, domain_results, domain_classes


# ================================================================
# SAVE FULL-DATA DOMAIN-BALANCED CANDIDATE
# ================================================================

def train_full_candidate(X, y, domains, params):

    print("\n[5] TRAINING FULL-DATA CANDIDATE")

    sample_weights = calculate_domain_weights(
        domains
    )

    model = create_model(params)

    model.fit(
        X,
        y,
        svm__sample_weight=sample_weights
    )

    candidate_path = (
        MODEL_DIR
        / "domain_balanced_svm_candidate.joblib"
    )

    joblib.dump(
        model,
        candidate_path,
        compress=3
    )

    print("Candidate saved:")
    print(candidate_path)

    return candidate_path


# ================================================================
# SAVE RESULTS AND REPORT
# ================================================================

def save_results(
    fold_results,
    domain_results,
    domain_classes,
    candidate_path
):

    print("\n[6] GENERATING REPORTS")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    folds = pd.DataFrame(fold_results)
    domain_df = pd.DataFrame(domain_results)

    fold_path = (
        OUTPUT_DIR
        / "domain_balanced_svm_cv_fold_metrics.csv"
    )

    domain_path = (
        OUTPUT_DIR
        / "domain_balanced_svm_cv_domain_metrics.csv"
    )

    folds.to_csv(
        fold_path,
        index=False
    )

    domain_df.to_csv(
        domain_path,
        index=False
    )

    summary = (
        folds.groupby("model")
        .agg(
            mean_accuracy=("accuracy", "mean"),
            std_accuracy=("accuracy", "std"),
            mean_macro_f1_all_50=("macro_f1_all_50", "mean"),
            mean_equal_domain_f1=("equal_domain_macro_f1", "mean"),
            mean_esc50_macro_f1=("esc50_macro_f1", "mean"),
            mean_fsd50k_macro_f1=("fsd50k_macro_f1", "mean"),
        )
        .reset_index()
    )

    domain_summary = (
        domain_df.groupby(["model", "domain"])
        .agg(
            mean_accuracy=("accuracy", "mean"),
            mean_macro_f1=("macro_f1", "mean"),
            mean_samples=("samples", "mean"),
        )
        .reset_index()
    )

    summary_path = (
        OUTPUT_DIR
        / "domain_balanced_svm_cv_summary.csv"
    )

    domain_summary_path = (
        OUTPUT_DIR
        / "domain_balanced_svm_cv_domain_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    domain_summary.to_csv(
        domain_summary_path,
        index=False
    )

    report_path = (
        OUTPUT_DIR
        / "domain_balanced_svm_cv_report.txt"
    )

    report = []

    report.append(
        "SOUNDSENSE AI - DOMAIN-BALANCED SVM EXPERIMENT"
    )

    report.append("=" * 65)

    report.append(
        "\nTraining data: Combined ESC50 + FSD50K CORE_PP"
    )

    report.append(
        "Acoustic features: 93"
    )

    report.append(
        "Categories: 50"
    )

    report.append(
        "Validation: 3-fold stratified cross-validation"
    )

    report.append(
        "\nSVM: RBF kernel"
    )

    report.append(
        "C: 30"
    )

    report.append(
        "Gamma: auto"
    )

    report.append(
        "Class weight: balanced"
    )

    report.append(
        "Domain weighting: Equal source-domain sample-weight mass"
    )

    report.append(
        "\nIMPORTANT:"
    )

    report.append(
        "fold and target metadata columns were excluded."
    )

    report.append(
        "Exact 93 feature names were taken from the saved tuned model."
    )

    report.append(
        "ESC-50 fold 5 and FSD50K validation were not used in this CV."
    )

    report.append(
        "\nOVERALL SUMMARY:"
    )

    report.append(
        summary.to_string(index=False)
    )

    report.append(
        "\nDOMAIN SUMMARY:"
    )

    report.append(
        domain_summary.to_string(index=False)
    )

    report.append(
        "\nDOMAIN CLASS SUPPORT:"
    )

    for domain_name, categories in domain_classes.items():

        report.append(
            f"{domain_name}: {len(categories)} classes"
        )

    report.append(
        "\nCandidate model saved separately:"
    )

    report.append(
        str(candidate_path)
    )

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("FINAL CROSS-VALIDATION COMPARISON")
    print("=" * 65)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n" + "=" * 65)
    print("DOMAIN-SPECIFIC SUMMARY")
    print("=" * 65)

    print(
        domain_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nSaved reports:")
    print(fold_path)
    print(domain_path)
    print(summary_path)
    print(domain_summary_path)
    print(report_path)

    print("\nOriginal models were NOT overwritten.")


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 65)
    print("SOUNDSENSE AI - DOMAIN-BALANCED SVM EXPERIMENT")
    print("=" * 65)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    feature_names, classes, params = load_reference_model()

    X, y, domains = load_training_data(
        feature_names,
        classes
    )

    fold_results, domain_results, domain_classes = run_experiment(
        X,
        y,
        domains,
        classes,
        params
    )

    candidate_path = train_full_candidate(
        X,
        y,
        domains,
        params
    )

    save_results(
        fold_results,
        domain_results,
        domain_classes,
        candidate_path
    )

    print("\n" + "=" * 65)
    print("DOMAIN-BALANCED EXPERIMENT COMPLETED")
    print("=" * 65)


if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print("\nEXPERIMENT FAILED!")
        print(f"{type(error).__name__}: {error}")

        raise
