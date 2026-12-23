import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/processed/experiments/fsd_augmented_v1/combined_train.csv"
CV = ROOT / "outputs/fsd_augmented_v1/augmented_svm_tuning_cv_results.csv"
OUT = ROOT / "outputs/fsd_augmented_v1"

print("=" * 65)
print("SOUNDSENSE AI - DOMAIN BALANCE AND TUNING AUDIT")
print("=" * 65)

df = pd.read_csv(DATA)

print("\n========== TRAINING SOURCE DISTRIBUTION ==========")

if "source_dataset" not in df.columns:
    raise ValueError("source_dataset column missing")

print(df["source_dataset"].value_counts().to_string())

print("\n========== CATEGORY DISTRIBUTION BY SOURCE ==========")

table = pd.crosstab(
    df["category"],
    df["source_dataset"]
)

print(table.to_string())

table.to_csv(OUT / "training_domain_category_distribution.csv")

print("\n========== CURRENT TOP SVM CANDIDATES ==========")

results = pd.read_csv(CV)

print("Available columns:", list(results.columns))

score = "mean_test_macro_f1"
rank = "rank_test_macro_f1"

if score not in results.columns:
    raise ValueError(f"Missing score column: {score}")

columns = [
    c for c in [
        rank,
        "mean_test_macro_f1",
        "std_test_macro_f1",
        "mean_test_accuracy",
        "std_test_accuracy",
        "mean_test_balanced_accuracy",
        "params",
    ]
    if c in results.columns
]

top = results.sort_values(score, ascending=False)[columns].head(12)

print(top.to_string(index=False))

top.to_csv(
    OUT / "svm_top_candidate_leaderboard.csv",
    index=False
)

print("\nAUDIT COMPLETED")
print("Saved domain distribution and tuning leaderboard.")
