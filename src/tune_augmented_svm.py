from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.model_selection import (
    StratifiedKFold,
    RandomizedSearchCV,
    cross_validate,
)


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data/processed/experiments/"
    / "fsd_augmented_v1/combined_train.csv"
)

MODEL_DIR = ROOT / "models/experiments/fsd_augmented_v1"
OUTPUT_DIR = ROOT / "outputs/fsd_augmented_v1"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
CV_FOLDS = 3
SEARCH_ITERATIONS = 12


def main():

    print("=" * 65)
    print("SOUNDSENSE AI - AUGMENTED SVM OPTIMIZATION")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. LOAD TRAINING DATA ONLY
    # --------------------------------------------------------

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    print("\n[1] Loading combined training dataset...")

    df = pd.read_csv(DATA_FILE)

    feature_columns = [
        column for column in df.columns
        if column.startswith("segment_")
    ]

    if len(feature_columns) != 93:
        raise ValueError(
            f"Expected 93 features, found {len(feature_columns)}"
        )

    if "category" not in df.columns:
        raise ValueError("Category column missing.")

    X = df[feature_columns].astype(np.float64)
    y = df["category"].astype(str)

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Invalid numerical features found.")

    if y.nunique() != 50:
        raise ValueError(
            f"Expected 50 categories, found {y.nunique()}"
        )

    counts = y.value_counts()

    if counts.min() < CV_FOLDS:
        raise ValueError(
            "Insufficient samples for stratified cross-validation."
        )

    print("Training recordings:", len(df))
    print("Feature columns:", len(feature_columns))
    print("Categories:", y.nunique())
    print("Smallest class:", counts.min())

    # --------------------------------------------------------
    # 2. BASELINE MODEL
    # --------------------------------------------------------

    print("\n[2] Preparing existing SVM baseline...")

    baseline = Pipeline([
        ("scaler", StandardScaler()),
        (
            "svm",
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced",
                decision_function_shape="ovr",
                cache_size=512,
            )
        )
    ])

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "accuracy": "accuracy",
        "macro_f1": "f1_macro",
        "balanced_accuracy": "balanced_accuracy",
    }

    # --------------------------------------------------------
    # 3. BASELINE CROSS-VALIDATION
    # --------------------------------------------------------

    print("\n[3] Evaluating existing SVM with 3-fold CV...")

    baseline_results = cross_validate(
        baseline,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
    )

    baseline_f1 = baseline_results["test_macro_f1"].mean()
    baseline_std = baseline_results["test_macro_f1"].std()

    print("Baseline CV Macro F1:", round(baseline_f1, 4))
    print("Baseline CV Accuracy:",
          round(baseline_results["test_accuracy"].mean(), 4))

    # --------------------------------------------------------
    # 4. HYPERPARAMETER SEARCH
    # --------------------------------------------------------

    print("\n[4] Preparing SVM hyperparameter search...")

    param_distributions = [
        {
            "svm__kernel": ["rbf"],
            "svm__C": [0.1, 0.3, 1, 3, 10, 30, 100],
            "svm__gamma": [
                "scale", "auto",
                0.0001, 0.001, 0.01, 0.1
            ],
        },
        {
            "svm__kernel": ["linear"],
            "svm__C": [0.1, 0.3, 1, 3, 10, 30, 100],
        },
    ]

    search = RandomizedSearchCV(
        estimator=baseline,
        param_distributions=param_distributions,
        n_iter=SEARCH_ITERATIONS,
        scoring=scoring,
        refit="macro_f1",
        cv=cv,
        n_jobs=1,
        random_state=RANDOM_STATE,
        verbose=2,
        error_score="raise",
        return_train_score=False,
        pre_dispatch=1,
    )

    print("\n[5] Starting cross-validated optimization...")

    search.fit(X, y)

    # --------------------------------------------------------
    # 5. SAVE RESULTS
    # --------------------------------------------------------

    results = pd.DataFrame(search.cv_results_)

    results.to_csv(
        OUTPUT_DIR / "augmented_svm_tuning_cv_results.csv",
        index=False,
    )

    best_model = search.best_estimator_

    model_path = (
        MODEL_DIR / "augmented_svm_tuned_candidate.joblib"
    )

    joblib.dump(best_model, model_path, compress=0)

    # --------------------------------------------------------
    # 6. FINAL INTERNAL COMPARISON
    # --------------------------------------------------------

    report = [
        "SOUNDSENSE AI - SVM OPTIMIZATION REPORT",
        "=" * 60,
        "",
        "Training data only: combined_train.csv",
        f"Training recordings: {len(df)}",
        f"Features: {len(feature_columns)}",
        f"Categories: {y.nunique()}",
        f"Cross-validation folds: {CV_FOLDS}",
        "",
        "BASELINE SVM",
        f"Macro F1 mean: {baseline_f1:.4f}",
        f"Macro F1 std: {baseline_std:.4f}",
        f"Accuracy mean: {baseline_results['test_accuracy'].mean():.4f}",
        "",
        "OPTIMIZED SVM",
        f"Best CV Macro F1: {search.best_score_:.4f}",
        f"Best parameters: {search.best_params_}",
        "",
        f"Candidate model: {model_path}",
        "",
        "ESC-50 fold 5 and FSD50K validation were not used",
        "during hyperparameter search.",
        "",
        "Existing baseline models remain unchanged.",
    ]

    report_path = (
        OUTPUT_DIR / "augmented_svm_tuning_report.txt"
    )

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("OPTIMIZATION COMPLETED")
    print("=" * 65)

    print("\nBaseline CV Macro F1:", round(baseline_f1, 4))
    print("Optimized CV Macro F1:", round(search.best_score_, 4))

    difference = search.best_score_ - baseline_f1

    print("CV Macro F1 difference:", round(difference, 4))
    print("Best parameters:", search.best_params_)

    print("\nSaved candidate:")
    print(model_path)

    print("\nSaved CV results:")
    print(OUTPUT_DIR / "augmented_svm_tuning_cv_results.csv")

    print("\nSaved report:")
    print(report_path)

    print("\nAll original models and evaluation datasets remain unchanged.")


if __name__ == "__main__":
    main()
