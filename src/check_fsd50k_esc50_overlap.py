
from pathlib import Path
import re
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parents[1]

FSD_ROOT = ROOT / "data" / "raw" / "FSD50K"
GROUND_TRUTH = FSD_ROOT / "FSD50K.ground_truth"

DEV_CSV = GROUND_TRUTH / "dev.csv"
EVAL_CSV = GROUND_TRUTH / "eval.csv"

ESC50_CSV = (
    ROOT / "data" / "raw" / "ESC-50-master" / "meta" / "esc50.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "fsd50k_esc50_overlap.csv"


def require_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def normalize_id(series):
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r"\.wav$", "", regex=True)
    )


def main():
    print("========== FSD50K / ESC-50 OVERLAP CHECK ==========\n")

    for path in [DEV_CSV, EVAL_CSV, ESC50_CSV]:
        require_file(path)

    print("Loading FSD50K metadata...")

    dev = pd.read_csv(DEV_CSV, dtype=str, keep_default_na=False)
    evaluation = pd.read_csv(EVAL_CSV, dtype=str, keep_default_na=False)

    required_fsd_columns = {"fname", "labels", "split"}
    if not required_fsd_columns.issubset(dev.columns):
        raise ValueError(
            f"dev.csv must contain: {required_fsd_columns}"
        )

    if not {"fname", "labels"}.issubset(evaluation.columns):
        raise ValueError("eval.csv must contain fname and labels")

    # Correct development train/validation recording counts
    dev["split"] = dev["split"].str.strip().str.lower()

    print("\n========== DEVELOPMENT SPLIT COUNTS ==========")
    print("Development recordings:", len(dev))
    print("Unique development IDs:", dev["fname"].nunique())

    split_counts = dev["split"].value_counts(dropna=False)

    for split_name, count in split_counts.items():
        print(f"{split_name} recordings: {count}")

    print("\n========== DUPLICATE ID CHECK ==========")
    print("Duplicate dev IDs:", dev["fname"].duplicated().sum())
    print("Duplicate eval IDs:", evaluation["fname"].duplicated().sum())

    print("\nLoading ESC-50 metadata...")

    esc = pd.read_csv(ESC50_CSV, dtype=str, keep_default_na=False)

    if not {"filename", "category"}.issubset(esc.columns):
        raise ValueError(
            "ESC-50 CSV must contain filename and category columns"
        )

    # ESC-50 filenames look like: 1-100032-A-0.wav
    esc["freesound_id"] = esc["filename"].str.extract(
        r"-(\d+)-[A-Za-z]-\d+\.wav$",
        flags=re.IGNORECASE
    )

    if esc["freesound_id"].isna().any():
        bad_rows = esc[esc["freesound_id"].isna()]
        raise ValueError(
            "Could not extract Freesound IDs from some ESC-50 filenames:\n"
            + bad_rows["filename"].head(10).to_string(index=False)
        )

    esc["freesound_id"] = normalize_id(esc["freesound_id"])

    print("ESC-50 recordings:", len(esc))
    print("Unique ESC-50 Freesound IDs:", esc["freesound_id"].nunique())

    # Combine FSD50K development and evaluation records
    dev_records = dev[["fname", "labels", "split"]].copy()
    dev_records["dataset_part"] = "development"

    eval_records = evaluation[["fname", "labels"]].copy()
    eval_records["split"] = "evaluation"
    eval_records["dataset_part"] = "evaluation"

    fsd = pd.concat(
        [dev_records, eval_records],
        ignore_index=True
    )

    fsd["freesound_id"] = normalize_id(fsd["fname"])

    esc_ids = set(esc["freesound_id"])
    overlap_ids = set(fsd["freesound_id"]) & esc_ids

    overlap = fsd[
        fsd["freesound_id"].isin(overlap_ids)
    ].merge(
        esc[["freesound_id", "filename", "category"]],
        on="freesound_id",
        how="left"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    overlap.to_csv(OUTPUT_FILE, index=False)

    print("\n========== CROSS-DATASET OVERLAP ==========")
    print("Total FSD50K recordings:", len(fsd))
    print("Total ESC-50 recordings:", len(esc))
    print("Matching Freesound IDs:", len(overlap_ids))

    if overlap_ids:
        print("\nOverlapping recordings:")
        print(
            overlap[
                [
                    "freesound_id",
                    "dataset_part",
                    "split",
                    "category",
                    "filename",
                    "labels"
                ]
            ].to_string(index=False)
        )
    else:
        print("No matching Freesound IDs were found.")

    print("\nOverlap report saved to:")
    print(OUTPUT_FILE)

    print("\nOVERLAP CHECK COMPLETED!")


if __name__ == "__main__":
    main()
