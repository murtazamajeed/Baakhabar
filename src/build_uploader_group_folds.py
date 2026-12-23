"""
SoundSense AI - stricter group-aware CV folds (uploader level).

The earlier folds (grouped_cv_fold_assignments.csv) group ESC-50 clips by
Freesound source ID but FSD50K clips only by clip ID. Clips uploaded by
the same Freesound user are often recorded with the same equipment or in
the same session, and FSD50K even contains identical audio under two IDs.
That lets near-duplicates sit in both training and validation folds.

These folds group:
    ESC-50 : by Freesound source ID   (as before)
    FSD50K : by Freesound uploader    (new, stricter)

Output: outputs/fsd_augmented_v1/uploader_grouped_cv_folds.csv
Usage:  python src/build_uploader_group_folds.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = (ROOT / "data" / "processed" / "experiments" / "fsd_augmented_v1"
              / "combined_train.csv")
FSD_MANIFESTS = [
    ROOT / "data" / "processed" / "fsd50k_core_pp_train.csv",
    ROOT / "data" / "processed" / "fsd50k_core_pp_val.csv",
]
OUT_PATH = (ROOT / "outputs" / "fsd_augmented_v1"
            / "uploader_grouped_cv_folds.csv")
N_FOLDS = 3
SEED = 42


def build_groups(train):
    m = pd.concat([pd.read_csv(p, usecols=["fname", "uploader"])
                   for p in FSD_MANIFESTS]).drop_duplicates("fname")
    uploader = dict(zip(m["fname"].astype(str), m["uploader"].astype(str)))

    is_esc = train["source_dataset"].eq("ESC50")
    esc_group = "ESC_" + train["filename"].str.split("-").str[1]
    fsd_up = train["filename"].map(uploader)
    if fsd_up[~is_esc].isna().any():
        missing = train.loc[~is_esc & fsd_up.isna(), "filename"].head().tolist()
        raise ValueError(f"FSD50K clips without uploader: {missing}")
    return np.where(is_esc, esc_group, "FSDUP_" + fsd_up.astype(str))


def main():
    train = pd.read_csv(TRAIN_PATH,
                        usecols=["source_dataset", "filename", "category"])
    groups = build_groups(train)
    y = train["category"].to_numpy()

    folds = np.zeros(len(train), dtype=int)
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True,
                                    random_state=SEED)
    for k, (_, test_idx) in enumerate(splitter.split(y, y, groups), start=1):
        folds[test_idx] = k

    out = pd.DataFrame({
        "row_index": np.arange(len(train)),
        "fold": folds,
        "domain": train["source_dataset"],
        "category": train["category"],
        "group_id": groups,
    })

    overlap = (out.groupby("group_id")["fold"].nunique() > 1).sum()
    if overlap:
        raise RuntimeError(f"{overlap} groups span more than one fold.")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_PATH, index=False)

    print("Records:", len(out))
    print("Groups:", out["group_id"].nunique(),
          "| FSD50K uploaders:", out.loc[out.domain != "ESC50",
                                         "group_id"].nunique())
    print("Records per fold:", out["fold"].value_counts().sort_index().tolist())
    print("Cross-fold group overlap: 0")
    print("Saved:", OUT_PATH)


if __name__ == "__main__":
    main()
