from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data/processed/experiments/fsd_augmented_v1/combined_train.csv"
ASSIGN_PATH = ROOT / "outputs/fsd_augmented_v1/grouped_svm_evaluation/grouped_cv_assignments.csv"

ORIGINAL_MODEL_PATH = ROOT / "models/experiments/fsd_augmented_v1/augmented_svm.joblib"
TUNED_MODEL_PATH = ROOT / "models/experiments/fsd_augmented_v1/augmented_svm_tuned_candidate.joblib"

OUTPUT_DIR = ROOT / "outputs/fsd_augmented_v1/grouped_model_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def normalize_domain(value):
    value = str(value).strip().upper()

    if value.startswith("ESC50"):
        return "ESC50"

    if value.startswith("FSD50K"):
        return "FSD50K"

    raise ValueError(f"Unknown source domain: {value}")


def find_column(df, candidates, description):
    for name in candidates:
        if name in df.columns:
            return name

    raise ValueError(
        f"Could not find {description}. "
        f"Available columns: {list(df.columns)}"
    )


def make_domain_weights(train_df):
    counts = train_df["domain"].value_counts()
    n = len(train_df)
    number_of_domains = len(counts)

    weights = train_df["domain"].map(
        lambda domain: n / (number_of_domains * counts[domain])
    ).to_numpy(dtype=float)

    return weights / weights.mean()


def make_class_domain_weights(train_df):
    n = len(train_df)
    number_of_classes = train_df["category"].nunique()

    group_counts = (
        train_df.groupby(["category", "domain"])
        .size()
        .to_dict()
    )

    domains_per_class = (
        train_df.groupby("category")["domain"]
        .nunique()
        .to_dict()
    )

    weights = []

    for row in train_df.itertuples():
        category = row.category
        domain = row.domain

        count_in_class_domain = group_counts[(category, domain)]
        number_of_domains_for_class = domains_per_class[category]

        weight = n / (
            number_of_classes
            * number_of_domains_for_class
            * count_in_class_domain
        )

        weights.append(weight)

    weights = np.asarray(weights, dtype=float)
    return weights / weights.mean()


def get_svc_step(model):
    if not hasattr(model, "steps"):
        raise TypeError("Expected a scikit-learn Pipeline model.")

    step_name = model.steps[-1][0]
    final_estimator = model.named_steps[step_name]

    if not hasattr(final_estimator, "class_weight"):
        raise TypeError(
            f"Final pipeline step '{step_name}' does not appear to be an SVC."
        )

    return step_name, final_estimator


def main():
    print("=" * 65)
    print("SOUNDSENSE AI - GROUP-AWARE SVM MODEL COMPARISON")
    print("=" * 65)

    for path in [
        TRAIN_PATH,
        ASSIGN_PATH,
        ORIGINAL_MODEL_PATH,
        TUNED_MODEL_PATH
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    print("\n[1] LOADING DATA")

    df = pd.read_csv(TRAIN_PATH).reset_index(drop=True)
    assignments = pd.read_csv(ASSIGN_PATH)

    row_col = find_column(
        assignments,
        ["row_index", "record_index", "index"],
        "record index column"
    )

    fold_col = find_column(
        assignments,
        ["cv_fold", "fold_id", "validation_fold", "group_fold", "fold"],
        "group CV fold column"
    )

    assignments = assignments[[row_col, fold_col]].copy()
    assignments.columns = ["row_index", "fold_id"]

    assignments["row_index"] = pd.to_numeric(
        assignments["row_index"], errors="raise"
    ).astype(int)

    if assignments["row_index"].duplicated().any():
        raise ValueError("Duplicate row_index values in fold assignments.")

    if len(df) != len(assignments):
        raise ValueError(
            f"Training/assignment size mismatch: {len(df)} vs {len(assignments)}"
        )

    expected_indices = set(range(len(df)))
    assigned_indices = set(assignments["row_index"])

    if expected_indices != assigned_indices:
        raise ValueError("Fold assignments do not cover the training CSV rows.")

    df["row_index"] = np.arange(len(df))
    df = df.merge(
        assignments,
        on="row_index",
        how="left",
        validate="one_to_one"
    )

    df["domain"] = df["source_dataset"].apply(normalize_domain)
    df["category"] = df["category"].astype(str).str.strip()

    feature_cols = [
        col for col in df.columns
        if col.startswith("segment_")
    ]

    if len(feature_cols) != 93:
        raise ValueError(
            f"Expected exactly 93 acoustic features, found {len(feature_cols)}"
        )

    if df[feature_cols].isna().any().any():
        raise ValueError("Missing values found in acoustic features.")

    if not np.isfinite(df[feature_cols].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values found in acoustic features.")

    print(f"Records: {len(df)}")
    print(f"Acoustic features: {len(feature_cols)}")
    print(f"Categories: {df['category'].nunique()}")
    print(f"Domains: {df['domain'].value_counts().to_dict()}")
    print(f"Group CV folds: {sorted(df['fold_id'].unique())}")

    print("\n[2] VERIFYING GROUP SEPARATION")

    if "source_id" not in df.columns:
        raise ValueError("source_id column is required for group verification.")

    group_ids = (
        df["domain"].astype(str)
        + "::"
        + df["source_id"].astype(str)
    )

    group_fold_counts = (
        pd.DataFrame({
            "group_id": group_ids,
            "fold_id": df["fold_id"]
        })
        .groupby("group_id")["fold_id"]
        .nunique()
    )

    cross_fold_groups = int((group_fold_counts > 1).sum())

    print(f"Unique source groups: {group_ids.nunique()}")
    print(f"Cross-fold source groups: {cross_fold_groups}")

    if cross_fold_groups != 0:
        raise ValueError("Group leakage detected. Comparison stopped.")

    print("Group separation: PASS")

    print("\n[3] LOADING MODEL CONFIGURATIONS")

    original_model = joblib.load(ORIGINAL_MODEL_PATH)
    tuned_model = joblib.load(TUNED_MODEL_PATH)

    original_svc_step, original_svc = get_svc_step(original_model)
    tuned_svc_step, tuned_svc = get_svc_step(tuned_model)

    model_specs = [
        ("original_svm", original_model, "normal"),
        ("tuned_svm", tuned_model, "normal"),
        ("tuned_domain_balanced", tuned_model, "domain"),
        ("tuned_class_domain_balanced", tuned_model, "class_domain"),
    ]

    print("Original SVM:", {
        "C": original_svc.get_params().get("C"),
        "gamma": original_svc.get_params().get("gamma"),
        "class_weight": original_svc.get_params().get("class_weight")
    })

    print("Tuned SVM:", {
        "C": tuned_svc.get_params().get("C"),
        "gamma": tuned_svc.get_params().get("gamma"),
        "class_weight": tuned_svc.get_params().get("class_weight")
    })

    all_classes = sorted(df["category"].unique())

    domain_classes = {
        domain: sorted(
            df.loc[df["domain"] == domain, "category"].unique()
        )
        for domain in sorted(df["domain"].unique())
    }

    pooled_predictions = []
    fold_metrics = []

    folds = sorted(df["fold_id"].unique())

    print("\n[4] RUNNING IDENTICAL GROUP-AWARE FOLDS")

    for model_name, template, weighting in model_specs:

        print(f"\n--- MODEL: {model_name} ---")

        svc_step, _ = get_svc_step(template)

        for fold in folds:

            train_df = df[df["fold_id"] != fold].copy()
            val_df = df[df["fold_id"] == fold].copy()

            X_train = train_df[feature_cols]
            y_train = train_df["category"]

            X_val = val_df[feature_cols]
            y_val = val_df["category"]

            fitted_model = clone(template)

            fit_kwargs = {}

            if weighting == "domain":
                sample_weights = make_domain_weights(train_df)
                fit_kwargs[f"{svc_step}__sample_weight"] = sample_weights

            elif weighting == "class_domain":
                fitted_model.set_params(
                    **{f"{svc_step}__class_weight": None}
                )

                sample_weights = make_class_domain_weights(train_df)
                fit_kwargs[f"{svc_step}__sample_weight"] = sample_weights

            fitted_model.fit(
                X_train,
                y_train,
                **fit_kwargs
            )

            predictions = fitted_model.predict(X_val)

            fold_accuracy = accuracy_score(y_val, predictions)

            fold_macro_f1 = f1_score(
                y_val,
                predictions,
                labels=all_classes,
                average="macro",
                zero_division=0
            )

            fold_balanced_accuracy = balanced_accuracy_score(
                y_val,
                predictions
            )

            fold_metrics.append({
                "model": model_name,
                "fold": fold,
                "records": len(val_df),
                "accuracy": fold_accuracy,
                "macro_f1_all50": fold_macro_f1,
                "balanced_accuracy": fold_balanced_accuracy
            })

            for row_index, domain, actual, predicted in zip(
                val_df["row_index"],
                val_df["domain"],
                y_val,
                predictions
            ):
                pooled_predictions.append({
                    "model": model_name,
                    "row_index": int(row_index),
                    "fold": fold,
                    "domain": domain,
                    "actual_category": actual,
                    "predicted_category": predicted
                })

            print(
                f"Fold {fold}: "
                f"records={len(val_df)}, "
                f"accuracy={fold_accuracy:.4f}, "
                f"macro_f1={fold_macro_f1:.4f}, "
                f"balanced_acc={fold_balanced_accuracy:.4f}"
            )

    print("\n[5] CALCULATING POOLED OUT-OF-FOLD METRICS")

    predictions_df = pd.DataFrame(pooled_predictions)
    fold_metrics_df = pd.DataFrame(fold_metrics)

    comparison_rows = []
    domain_rows = []

    for model_name, _, _ in model_specs:

        model_predictions = predictions_df[
            predictions_df["model"] == model_name
        ].copy()

        y_true = model_predictions["actual_category"]
        y_pred = model_predictions["predicted_category"]

        overall_accuracy = accuracy_score(y_true, y_pred)

        overall_macro_f1 = f1_score(
            y_true,
            y_pred,
            labels=all_classes,
            average="macro",
            zero_division=0
        )

        overall_balanced_accuracy = balanced_accuracy_score(
            y_true,
            y_pred
        )

        domain_f1_scores = []

        for domain in sorted(domain_classes):

            domain_predictions = model_predictions[
                model_predictions["domain"] == domain
            ]

            domain_true = domain_predictions["actual_category"]
            domain_pred = domain_predictions["predicted_category"]

            supported_labels = domain_classes[domain]

            domain_accuracy = accuracy_score(
                domain_true,
                domain_pred
            )

            domain_macro_f1 = f1_score(
                domain_true,
                domain_pred,
                labels=supported_labels,
                average="macro",
                zero_division=0
            )

            domain_all50_f1 = f1_score(
                domain_true,
                domain_pred,
                labels=all_classes,
                average="macro",
                zero_division=0
            )

            domain_balanced_accuracy = balanced_accuracy_score(
                domain_true,
                domain_pred
            )

            outside_domain_rate = float(
                (~domain_pred.isin(supported_labels)).mean()
            )

            domain_f1_scores.append(domain_macro_f1)

            domain_rows.append({
                "model": model_name,
                "domain": domain,
                "records": len(domain_predictions),
                "supported_categories": len(supported_labels),
                "accuracy": domain_accuracy,
                "macro_f1_supported_classes": domain_macro_f1,
                "macro_f1_all50": domain_all50_f1,
                "balanced_accuracy": domain_balanced_accuracy,
                "outside_domain_prediction_rate": outside_domain_rate
            })

        equal_domain_macro_f1 = float(np.mean(domain_f1_scores))

        comparison_rows.append({
            "model": model_name,
            "records": len(model_predictions),
            "accuracy": overall_accuracy,
            "macro_f1_all50": overall_macro_f1,
            "balanced_accuracy": overall_balanced_accuracy,
            "equal_domain_macro_f1": equal_domain_macro_f1
        })

        print(
            f"{model_name}: "
            f"accuracy={overall_accuracy:.4f}, "
            f"macro_f1={overall_macro_f1:.4f}, "
            f"equal_domain_f1={equal_domain_macro_f1:.4f}"
        )

    comparison_df = pd.DataFrame(comparison_rows)
    domain_df = pd.DataFrame(domain_rows)

    comparison_df = comparison_df.sort_values(
        ["equal_domain_macro_f1", "macro_f1_all50"],
        ascending=False
    ).reset_index(drop=True)

    print("\n[6] SAVING REPORTS")

    comparison_path = OUTPUT_DIR / "grouped_svm_model_comparison.csv"
    domain_path = OUTPUT_DIR / "grouped_svm_domain_comparison.csv"
    fold_path = OUTPUT_DIR / "grouped_svm_fold_metrics.csv"
    predictions_path = OUTPUT_DIR / "grouped_svm_oof_predictions.csv"
    summary_path = OUTPUT_DIR / "grouped_svm_comparison_summary.txt"

    comparison_df.to_csv(comparison_path, index=False)
    domain_df.to_csv(domain_path, index=False)
    fold_metrics_df.to_csv(fold_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)

    lines = [
        "SOUNDSENSE AI - GROUP-AWARE SVM MODEL COMPARISON",
        "=" * 65,
        "",
        "Protocol:",
        "Same saved group-aware folds for every model.",
        "Source-group overlap: 0",
        "No ESC50 fold-5 or FSD50K validation data used.",
        "No existing model overwritten.",
        "",
        "Overall comparison:",
        comparison_df.to_string(index=False),
        "",
        "Domain comparison:",
        domain_df.to_string(index=False),
        "",
        "Fold metrics:",
        fold_metrics_df.to_string(index=False),
        ""
    ]

    summary_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("FINAL MODEL RANKING")
    print("=" * 65)
    print(comparison_df.to_string(index=False))

    print("\nSaved files:")
    for path in [
        comparison_path,
        domain_path,
        fold_path,
        predictions_path,
        summary_path
    ]:
        print(path)

    print("\nCOMPARISON COMPLETED")
    print("No existing model or candidate artifact was overwritten.")


if __name__ == "__main__":
    main()
