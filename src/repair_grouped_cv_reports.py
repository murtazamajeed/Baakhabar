from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report
)


ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "outputs" / "fsd_augmented_v1" / "grouped_svm_evaluation"

PREDICTIONS = OUT / "grouped_cv_predictions.csv"
ASSIGNMENTS = OUT / "grouped_cv_assignments.csv"

CLASS_REPORT = OUT / "grouped_cv_classification_report.csv"
DOMAIN_REPORT = OUT / "grouped_cv_domain_report.csv"
SUMMARY = OUT / "grouped_cv_summary.txt"


def normalize_domain(value):
    value = str(value).strip().upper()

    if value.startswith("ESC50"):
        return "ESC50"

    if value.startswith("FSD50K"):
        return "FSD50K"

    raise ValueError(f"Unknown source dataset: {value}")


def main():

    print("=" * 65)
    print("SOUNDSENSE AI - GROUPED CV REPORT RECOVERY")
    print("=" * 65)

    if not PREDICTIONS.exists():
        raise FileNotFoundError(PREDICTIONS)

    if not ASSIGNMENTS.exists():
        raise FileNotFoundError(ASSIGNMENTS)

    # --------------------------------------------------------
    # 1. LOAD ALREADY SAVED PREDICTIONS
    # --------------------------------------------------------

    print("\n[1] LOADING SAVED PREDICTIONS")

    df = pd.read_csv(PREDICTIONS)
    assignments = pd.read_csv(ASSIGNMENTS)

    required = {
        "source_dataset",
        "actual_category",
        "predicted_category",
        "fold"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing prediction columns: {missing}")

    print("Prediction records:", len(df))
    print("Assignment records:", len(assignments))

    if df.empty:
        raise ValueError("Prediction file is empty.")

    # --------------------------------------------------------
    # 2. VERIFY GROUP SEPARATION
    # --------------------------------------------------------

    print("\n[2] VERIFYING GROUP SEPARATION")

    if not {"row_index", "fold", "source_group"}.issubset(
        assignments.columns
    ):
        raise ValueError("Group assignment columns are missing.")

    if assignments["row_index"].duplicated().any():
        raise ValueError("Duplicate row assignments found.")

    if len(assignments) != len(df):
        raise ValueError(
            "Prediction and assignment record counts differ."
        )

    groups_per_fold = (
        assignments.groupby("source_group")["fold"].nunique()
    )

    overlapping_groups = groups_per_fold[
        groups_per_fold > 1
    ]

    if len(overlapping_groups):
        raise ValueError(
            f"Group leakage found: {len(overlapping_groups)} groups."
        )

    print("Unique assigned recordings:", assignments["row_index"].nunique())
    print("Source groups:", assignments["source_group"].nunique())
    print("Cross-fold group overlap:", len(overlapping_groups))
    print("Group separation: PASS")

    # --------------------------------------------------------
    # 3. NORMALIZE SOURCE NAMES
    # --------------------------------------------------------

    print("\n[3] NORMALIZING DATASET NAMES")

    df["domain"] = df["source_dataset"].apply(normalize_domain)

    print(df["domain"].value_counts().to_string())

    # --------------------------------------------------------
    # 4. OVERALL POOLED METRICS
    # --------------------------------------------------------

    print("\n[4] POOLED OUT-OF-FOLD METRICS")

    y_true = df["actual_category"].astype(str).to_numpy()
    y_pred = df["predicted_category"].astype(str).to_numpy()

    all_labels = sorted(set(y_true))

    pooled_accuracy = accuracy_score(y_true, y_pred)

    pooled_f1 = f1_score(
        y_true,
        y_pred,
        labels=all_labels,
        average="macro",
        zero_division=0
    )

    pooled_balanced = balanced_accuracy_score(
        y_true,
        y_pred
    )

    print("Records:", len(df))
    print("Categories:", len(all_labels))
    print(f"Accuracy: {pooled_accuracy:.4f}")
    print(f"Macro F1: {pooled_f1:.4f}")
    print(f"Balanced accuracy: {pooled_balanced:.4f}")

    # --------------------------------------------------------
    # 5. DOMAIN-WISE REPORTS
    # --------------------------------------------------------

    print("\n[5] GENERATING DOMAIN-WISE REPORTS")

    class_rows = []
    domain_rows = []

    for domain in ["ESC50", "FSD50K"]:

        subset = df.loc[df["domain"] == domain].copy()

        if subset.empty:
            raise ValueError(
                f"No prediction records found for {domain}."
            )

        actual = subset["actual_category"].astype(str)
        predicted = subset["predicted_category"].astype(str)

        # Only classes genuinely represented in this domain.
        labels = sorted(actual.unique().tolist())

        report = classification_report(
            actual,
            predicted,
            labels=labels,
            output_dict=True,
            zero_division=0
        )

        accuracy = accuracy_score(actual, predicted)

        macro_f1 = f1_score(
            actual,
            predicted,
            labels=labels,
            average="macro",
            zero_division=0
        )

        balanced_accuracy = balanced_accuracy_score(
            actual,
            predicted
        )

        domain_rows.append({
            "domain": domain,
            "records": len(subset),
            "categories": len(labels),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "balanced_accuracy": balanced_accuracy
        })

        for category in labels:

            values = report[category]

            class_rows.append({
                "domain": domain,
                "category": category,
                "precision": values["precision"],
                "recall": values["recall"],
                "f1_score": values["f1-score"],
                "support": values["support"]
            })

        print(f"\n{domain}")
        print("Records:", len(subset))
        print("Categories:", len(labels))
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(f"Balanced accuracy: {balanced_accuracy:.4f}")

    # --------------------------------------------------------
    # 6. SAVE RECOVERED REPORTS
    # --------------------------------------------------------

    pd.DataFrame(class_rows).to_csv(
        CLASS_REPORT,
        index=False
    )

    pd.DataFrame(domain_rows).to_csv(
        DOMAIN_REPORT,
        index=False
    )

    summary_lines = [
        "SOUNDSENSE AI - GROUPED SVM EVALUATION SUMMARY",
        "=" * 65,
        "",
        "Pooled out-of-fold results:",
        f"Records: {len(df)}",
        f"Categories: {len(all_labels)}",
        f"Accuracy: {pooled_accuracy:.4f}",
        f"Macro F1: {pooled_f1:.4f}",
        f"Balanced accuracy: {pooled_balanced:.4f}",
        "",
        "Domain-wise results:",
        pd.DataFrame(domain_rows).to_string(index=False),
        "",
        "Group separation: PASS",
        "All reports recovered from saved predictions.",
        "No model retraining performed.",
        "No existing model overwritten."
    ]

    SUMMARY.write_text(
        "\n".join(summary_lines),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("REPORT RECOVERY COMPLETED")
    print("=" * 65)

    print("\nSaved files:")
    print(CLASS_REPORT)
    print(DOMAIN_REPORT)
    print(SUMMARY)


if __name__ == "__main__":
    main()
