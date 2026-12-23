import re
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed" / "experiments"
    / "fsd_augmented_v1" / "combined_train.csv"
)

OUT_DIR = ROOT / "outputs" / "fsd_augmented_v1"

N_SPLITS = 3
RANDOM_STATE = 42


def normalize_domain(value):
    value = str(value).strip().upper().replace("_", "").replace("-", "")

    if "ESC50" in value:
        return "ESC50"

    if "FSD50K" in value:
        return "FSD50K"

    raise ValueError(f"Unknown dataset source: {value}")


def basename(value):
    value = str(value).strip().replace("\\", "/")
    return value.rsplit("/", 1)[-1]


def identify_group(row, domain, columns, index):
    """
    ESC50: group all A/B/C variants sharing the original Freesound ID.
    FSD50K: use the unique recording/clip ID.
    """

    if domain == "ESC50":
        # First try the original numeric Freesound ID.
        for col in ["fs_id", "freesound_id"]:
            if col in columns:
                value = str(row[col]).strip()
                if value.isdigit():
                    return f"ESC50_FS_{value}"

        # Then inspect filename-like columns.
        candidates = [
            "source_id", "fname", "filename",
            "file_name", "audio_filename", "audio_path", "path"
        ]

        pattern = re.compile(
            r"^\d+-(\d+)-[A-Za-z]+-\d+\.wav$",
            re.IGNORECASE
        )

        for col in candidates:
            if col not in columns:
                continue

            value = row[col]

            if pd.isna(value):
                continue

            name = basename(value)
            match = pattern.fullmatch(name)

            if match:
                return f"ESC50_FS_{match.group(1)}"

        raise ValueError(
            "Could not extract ESC-50 Freesound ID for row "
            f"{index}. Available columns: {columns}"
        )

    # FSD50K recordings have their own recording IDs.
    candidates = [
        "clip_id", "fname", "filename",
        "file_name", "source_id", "audio_filename",
        "audio_path", "path"
    ]

    for col in candidates:
        if col not in columns:
            continue

        value = row[col]

        if pd.isna(value):
            continue

        name = basename(value)
        stem = Path(name).stem

        if stem and stem.lower() not in {"nan", "none"}:
            return f"FSD50K_CLIP_{stem}"

    raise ValueError(
        f"Could not identify FSD50K recording ID for row {index}."
    )


def main():

    print("=" * 65)
    print("SOUNDSENSE AI - GROUP LEAKAGE AUDIT")
    print("=" * 65)

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_FILE)

    if not {"category", "source_dataset"}.issubset(df.columns):
        raise ValueError(
            "category or source_dataset column missing."
        )

    df["category"] = df["category"].astype(str).str.strip()
    df["domain"] = df["source_dataset"].apply(normalize_domain)

    print("\n[1] DATASET INFORMATION")
    print("Records:", len(df))
    print("Categories:", df["category"].nunique())
    print("Metadata columns:", list(df.columns[:12]))

    print("\n[2] IDENTIFYING ORIGINAL AUDIO GROUPS")

    groups = []

    for index, row in df.iterrows():
        groups.append(
            identify_group(
                row,
                row["domain"],
                df.columns,
                index
            )
        )

    df["group_id"] = groups

    print("Total unique groups:", df["group_id"].nunique())

    print("\n[3] SOURCE-GROUP DISTRIBUTION")

    for domain in ["ESC50", "FSD50K"]:
        subset = df[df["domain"] == domain]
        counts = subset.groupby("group_id").size()

        print(f"\n{domain}:")
        print("Recordings:", len(subset))
        print("Unique groups:", len(counts))
        print("Groups with multiple recordings:", int((counts > 1).sum()))
        print("Largest group size:", int(counts.max()))

    print("\n[4] REPEATED GROUP AUDIT")

    group_audit = (
        df.groupby(["domain", "group_id"])
        .agg(
            recordings=("category", "size"),
            category_count=("category", "nunique"),
            categories=("category", lambda x: "|".join(sorted(set(x))))
        )
        .reset_index()
    )

    repeated = group_audit[
        group_audit["recordings"] > 1
    ]

    print("Repeated groups:", len(repeated))
    print("Groups containing multiple categories:",
          int((group_audit["category_count"] > 1).sum()))

    repeated.to_csv(
        OUT_DIR / "repeated_audio_source_groups.csv",
        index=False
    )

    print("\n[5] CHECKING STRATIFIED GROUP SPLIT FEASIBILITY")

    # Preserve both source and class proportions.
    strata = df["domain"] + "__" + df["category"]

    groups_per_stratum = (
        pd.DataFrame({
            "stratum": strata,
            "group": df["group_id"]
        })
        .groupby("stratum")["group"]
        .nunique()
    )

    insufficient = groups_per_stratum[
        groups_per_stratum < N_SPLITS
    ]

    print("Domain-category combinations:", len(groups_per_stratum))
    print("Minimum distinct groups:", int(groups_per_stratum.min()))
    print("Groups available for 3 folds:", len(insufficient) == 0)

    if not insufficient.empty:
        print("\nInsufficient group combinations:")
        print(insufficient.to_string())

        raise ValueError(
            "Some domain-category combinations have fewer than "
            "3 independent groups. Do not use ordinary random "
            "stratified CV for this grouped audit."
        )

    print("\n[6] GENERATING GROUP-AWARE FOLDS")

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    assignments = []

    for fold_number, (train_idx, val_idx) in enumerate(
        splitter.split(
            np.zeros(len(df)),
            strata,
            groups=df["group_id"]
        ),
        start=1
    ):

        train_groups = set(df.iloc[train_idx]["group_id"])
        val_groups = set(df.iloc[val_idx]["group_id"])

        overlap = train_groups.intersection(val_groups)

        if overlap:
            raise RuntimeError(
                f"Group leakage detected in fold {fold_number}: "
                f"{len(overlap)} overlapping groups."
            )

        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]

        print(f"\nFOLD {fold_number}")
        print("Training recordings:", len(train_idx))
        print("Validation recordings:", len(val_idx))
        print("Train groups:", len(train_groups))
        print("Validation groups:", len(val_groups))
        print("Group overlap:", len(overlap))

        print("\nValidation source distribution:")
        print(val_df["domain"].value_counts().to_string())

        fold_column = np.zeros(len(df), dtype=int)
        fold_column[val_idx] = fold_number

        for idx in val_idx:
            assignments.append({
                "row_index": int(idx),
                "fold": fold_number,
                "domain": df.iloc[idx]["domain"],
                "category": df.iloc[idx]["category"],
                "group_id": df.iloc[idx]["group_id"]
            })

        if np.any(fold_column[val_idx] != fold_number):
            raise RuntimeError("Invalid fold assignment.")

    assignment_df = pd.DataFrame(assignments)

    if len(assignment_df) != len(df):
        raise RuntimeError(
            "Not every training recording received a validation fold."
        )

    if assignment_df["row_index"].nunique() != len(df):
        raise RuntimeError(
            "Duplicate or missing fold assignments detected."
        )

    assignment_path = (
        OUT_DIR / "grouped_cv_fold_assignments.csv"
    )

    assignment_df.to_csv(
        assignment_path,
        index=False
    )

    # Final report
    report = [
        "SOUNDSENSE AI - GROUP LEAKAGE AUDIT",
        "=" * 65,
        f"Training records: {len(df)}",
        f"Unique source groups: {df['group_id'].nunique()}",
        f"Repeated source groups: {len(repeated)}",
        f"Groups with multiple categories: "
        f"{int((group_audit['category_count'] > 1).sum())}",
        f"CV folds: {N_SPLITS}",
        f"Insufficient strata: {len(insufficient)}",
        "",
        "Group strategy:",
        "ESC50 recordings with the same Freesound ID stay together.",
        "FSD50K recordings are grouped by clip ID.",
        "StratifiedGroupKFold maintains non-overlapping groups.",
        "",
        "No model training or model replacement was performed.",
        "",
        f"Fold assignments: {assignment_path}",
        "",
        "Audit result: PASS"
    ]

    report_path = (
        OUT_DIR / "group_leakage_audit_report.txt"
    )

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("GROUP LEAKAGE AUDIT: PASS")
    print("=" * 65)
    print("Saved:", assignment_path)
    print("Saved:", report_path)
    print("Saved:", OUT_DIR / "repeated_audio_source_groups.csv")

    print("\nNo model was overwritten.")
    print("No training data was modified.")


if __name__ == "__main__":
    main()
