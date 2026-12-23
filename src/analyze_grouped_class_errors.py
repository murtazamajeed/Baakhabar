from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)


ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / "outputs" / "fsd_augmented_v1"
PREDICTIONS = (
    BASE / "grouped_model_comparison"
    / "grouped_svm_oof_predictions.csv"
)

TRAIN_FILE = (
    ROOT / "data" / "processed" / "experiments"
    / "fsd_augmented_v1" / "combined_train.csv"
)

OUT = BASE / "grouped_class_error_analysis"
OUT.mkdir(parents=True, exist_ok=True)

SELECTED_MODEL = "tuned_domain_balanced"
BASELINE_MODEL = "tuned_svm"


def main():

    print("=" * 70)
    print("SOUNDSENSE AI - GROUP-AWARE CLASS ERROR ANALYSIS")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. LOAD SAVED RESULTS
    # --------------------------------------------------------

    print("\n[1] LOADING SAVED OOF PREDICTIONS")

    if not PREDICTIONS.exists():
        raise FileNotFoundError(PREDICTIONS)

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(TRAIN_FILE)

    predictions = pd.read_csv(PREDICTIONS)
    train = pd.read_csv(TRAIN_FILE)

    required = {
        "model",
        "row_index",
        "fold",
        "domain",
        "actual_category",
        "predicted_category",
    }

    missing = required - set(predictions.columns)

    if missing:
        raise ValueError(f"Missing prediction columns: {missing}")

    print("Prediction rows:", len(predictions))
    print("Training rows:", len(train))
    print("Models:", predictions["model"].unique().tolist())

    # --------------------------------------------------------
    # 2. ATTACH ORIGINAL AUDIO METADATA
    # --------------------------------------------------------

    print("\n[2] ATTACHING AUDIO METADATA")

    metadata_columns = [
        "source_dataset",
        "source_id",
        "filename",
        "audio_path",
        "license_group",
        "original_labels",
    ]

    available = [
        c for c in metadata_columns if c in train.columns
    ]

    metadata = train[available].copy()
    metadata["row_index"] = np.arange(len(train))

    if metadata["row_index"].duplicated().any():
        raise ValueError("Duplicate training row indices.")

    predictions = predictions.merge(
        metadata,
        on="row_index",
        how="left",
        validate="many_to_one",
        suffixes=("", "_original"),
    )

    if predictions[available].isna().all(axis=1).any():
        raise ValueError("Original metadata could not be joined.")

    if predictions["filename"].isna().any():
        raise ValueError("Some original filenames could not be recovered.")

    print("Metadata columns attached:", available)
    print("Metadata join: PASS")

    # --------------------------------------------------------
    # 3. VERIFY GROUPED PREDICTION COVERAGE
    # --------------------------------------------------------

    print("\n[3] VERIFYING PREDICTION COVERAGE")

    unique_row_counts = predictions.groupby("model")["row_index"].nunique()

    if not (unique_row_counts == len(train)).all():
        raise ValueError(
            "Each model must have exactly one OOF prediction per training row."
        )

    coverage = predictions.groupby("model").size()

    if not (coverage == len(train)).all():
        raise ValueError("Missing or duplicate model predictions.")

    print(coverage.to_string())
    print("OOF prediction coverage: PASS")

    # --------------------------------------------------------
    # 4. NORMALIZE DOMAIN NAMES
    # --------------------------------------------------------

    def normalize_domain(value):

        value = str(value).strip().upper()

        if value.startswith("ESC50"):
            return "ESC50"

        if value.startswith("FSD50K"):
            return "FSD50K"

        raise ValueError(f"Unknown domain: {value}")

    predictions["domain"] = predictions["domain"].apply(
        normalize_domain
    )

    predictions["actual_category"] = (
        predictions["actual_category"].astype(str).str.strip()
    )

    predictions["predicted_category"] = (
        predictions["predicted_category"].astype(str).str.strip()
    )

    # All 50 categories from training metadata.
    all_classes = sorted(
        train["category"].astype(str).str.strip().unique()
    )

    if len(all_classes) != 50:
        raise ValueError(
            f"Expected 50 classes, found {len(all_classes)}"
        )

    models = predictions["model"].unique().tolist()

    # --------------------------------------------------------
    # 5. CLASS-WISE METRICS
    # --------------------------------------------------------

    print("\n[4] CALCULATING CLASS-WISE METRICS")

    class_rows = []
    domain_rows = []
    confusion_rows = []
    error_rows = []

    for model_name in models:

        model_data = predictions[
            predictions["model"] == model_name
        ]

        print(f"\nMODEL: {model_name}")

        for domain in ["ESC50", "FSD50K"]:

            subset = model_data[
                model_data["domain"] == domain
            ].copy()

            if subset.empty:
                continue

            y_true = subset["actual_category"]
            y_pred = subset["predicted_category"]

            present_classes = sorted(y_true.unique())

            precision, recall, f1, support = (
                precision_recall_fscore_support(
                    y_true,
                    y_pred,
                    labels=all_classes,
                    zero_division=0,
                )
            )

            for i, category in enumerate(all_classes):

                n = int(support[i])

                if n == 0:
                    status = "NOT_IN_DOMAIN"
                elif n < 10:
                    status = "LOW_SUPPORT"
                elif f1[i] < 0.25:
                    status = "CRITICAL_WEAK"
                elif f1[i] < 0.40:
                    status = "WEAK"
                else:
                    status = "WORKING"

                class_rows.append({
                    "model": model_name,
                    "domain": domain,
                    "category": category,
                    "support": n,
                    "precision": precision[i],
                    "recall": recall[i],
                    "f1_score": f1[i],
                    "status": status,
                })

            macro_present = f1_score(
                y_true,
                y_pred,
                labels=present_classes,
                average="macro",
                zero_division=0,
            )

            macro_all50 = f1_score(
                y_true,
                y_pred,
                labels=all_classes,
                average="macro",
                zero_division=0,
            )

            acc = accuracy_score(y_true, y_pred)

            balanced_acc = balanced_accuracy_score(
                y_true,
                y_pred
            )

            outside_rate = (
                ~y_pred.isin(present_classes)
            ).mean()

            domain_rows.append({
                "model": model_name,
                "domain": domain,
                "records": len(subset),
                "categories_present": len(present_classes),
                "accuracy": acc,
                "macro_f1_present": macro_present,
                "macro_f1_all50": macro_all50,
                "balanced_accuracy": balanced_acc,
                "outside_domain_prediction_rate": outside_rate,
            })

            # ------------------------------------------------
            # 6. CONFUSION PAIRS
            # ------------------------------------------------

            incorrect = subset[
                subset["actual_category"]
                != subset["predicted_category"]
            ]

            pairs = (
                incorrect
                .groupby([
                    "actual_category",
                    "predicted_category"
                ])
                .size()
                .reset_index(name="count")
                .sort_values("count", ascending=False)
            )

            for _, row in pairs.iterrows():

                confusion_rows.append({
                    "model": model_name,
                    "domain": domain,
                    "actual_category": row["actual_category"],
                    "predicted_category": row["predicted_category"],
                    "count": int(row["count"]),
                })

            # ------------------------------------------------
            # 7. SAVE ERROR RECORDS WITH AUDIO INFORMATION
            # ------------------------------------------------

            for _, row in incorrect.iterrows():

                error_rows.append({
                    "model": model_name,
                    "domain": domain,
                    "fold": row["fold"],
                    "filename": row.get("filename", ""),
                    "source_id": row.get("source_id", ""),
                    "audio_path": row.get("audio_path", ""),
                    "actual_category": row["actual_category"],
                    "predicted_category": row["predicted_category"],
                    "original_labels": row.get("original_labels", ""),
                    "row_index": row["row_index"],
                })

            print(f"\n{domain}:")
            print("Records:", len(subset))
            print("Correct:", int((y_true == y_pred).sum()))
            print("Incorrect:", len(incorrect))
            print(f"Accuracy: {acc:.4f}")
            print(f"Macro F1 (present): {macro_present:.4f}")
            print(f"Macro F1 (all 50): {macro_all50:.4f}")
            print(f"Balanced accuracy: {balanced_acc:.4f}")

    # --------------------------------------------------------
    # 8. SAVE ALL REPORTS
    # --------------------------------------------------------

    print("\n[5] SAVING REPORTS")

    class_df = pd.DataFrame(class_rows)
    domain_df = pd.DataFrame(domain_rows)
    confusion_df = pd.DataFrame(confusion_rows)
    errors_df = pd.DataFrame(error_rows)

    class_path = OUT / "grouped_classwise_report.csv"
    domain_path = OUT / "grouped_domain_summary.csv"
    confusion_path = OUT / "grouped_top_confusion_pairs.csv"
    errors_path = OUT / "grouped_misclassified_audio_manifest.csv"

    class_df.to_csv(class_path, index=False)
    domain_df.to_csv(domain_path, index=False)
    confusion_df.to_csv(confusion_path, index=False)
    errors_df.to_csv(errors_path, index=False)

    # --------------------------------------------------------
    # 9. COMPARE TUNED DOMAIN MODEL AGAINST BASELINE
    # --------------------------------------------------------

    print("\n[6] SELECTED MODEL COMPARISON")

    selected = class_df[
        class_df["model"].isin([
            SELECTED_MODEL,
            BASELINE_MODEL
        ])
    ]

    comparison = selected.pivot_table(
        index=["domain", "category", "support"],
        columns="model",
        values="f1_score"
    ).reset_index()

    if (
        SELECTED_MODEL in comparison.columns
        and BASELINE_MODEL in comparison.columns
    ):

        comparison["f1_change"] = (
            comparison[SELECTED_MODEL]
            - comparison[BASELINE_MODEL]
        )

        comparison["direction"] = np.where(
            comparison["f1_change"] > 0.000001,
            "IMPROVED",
            np.where(
                comparison["f1_change"] < -0.000001,
                "DECLINED",
                "UNCHANGED"
            )
        )

        comparison_path = (
            OUT / "grouped_baseline_vs_domain_class_comparison.csv"
        )

        comparison.to_csv(comparison_path, index=False)

        print("\nTop improved classes:")
        print(
            comparison[comparison["support"] > 0]
            .sort_values("f1_change", ascending=False)
            .head(10)
            .to_string(index=False)
        )

        print("\nTop declined classes:")
        print(
            comparison[comparison["support"] > 0]
            .sort_values("f1_change")
            .head(10)
            .to_string(index=False)
        )

    # --------------------------------------------------------
    # 10. PRINT MOST COMMON CONFUSIONS
    # --------------------------------------------------------

    print("\n[7] TOP CONFUSION PAIRS")

    for model_name in [
        SELECTED_MODEL,
        BASELINE_MODEL
    ]:

        for domain in ["ESC50", "FSD50K"]:

            pairs = confusion_df[
                (confusion_df["model"] == model_name)
                & (confusion_df["domain"] == domain)
            ].sort_values("count", ascending=False).head(10)

            print(f"\n{model_name} | {domain}")
            print(
                pairs[
                    ["actual_category", "predicted_category", "count"]
                ].to_string(index=False)
            )

    # --------------------------------------------------------
    # 11. FINAL RESULT
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("CLASS-WISE ERROR ANALYSIS COMPLETED")
    print("=" * 70)

    print("\nSaved files:")

    for file in [
        class_path,
        domain_path,
        confusion_path,
        errors_path,
    ]:
        print(file)

    print("\nOriginal models and training data remain unchanged.")


if __name__ == "__main__":
    main()
