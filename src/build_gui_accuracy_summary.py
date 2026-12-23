"""
SoundSense AI - accuracy summary shown in the GUI.

Overall accuracy: held-out results of the final PANNs model
    (outputs/panns_v1/heldout/heldout_metrics.csv).
Per-category reliability: out-of-fold predictions of the same model
configuration on the uploader-level grouped CV folds
    (outputs/panns_v1/oof_predictions_panns_lr_C0.03_uploader_folds.csv).
    precision = when the model says X, how often X is correct
    recall    = of the real X sounds, how many the model found

Output: outputs/panns_v1/gui_accuracy_summary.json
Usage:  python src/build_gui_accuracy_summary.py
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "panns_v1"
HELDOUT = OUT_DIR / "heldout" / "heldout_metrics.csv"
OOF = OUT_DIR / "oof_predictions_panns_lr_C0.03_uploader_folds.csv"
OUT_PATH = OUT_DIR / "gui_accuracy_summary.json"


def main():
    held = pd.read_csv(HELDOUT)
    held = held[held["model"] == "panns_lr_final"].set_index("eval_set")
    overall = {
        name: {"accuracy": float(held.loc[key, "accuracy"]),
               "top3_accuracy": float(held.loc[key, "top3_accuracy"]),
               "clips": int(held.loc[key, "records"])}
        for name, key in [("ESC-50 test", "ESC50_fold5_test"),
                          ("FSD50K validation", "FSD50K_validation")]
    }

    oof = pd.read_csv(OOF)
    labels = sorted(oof["true"].unique())
    p, r, _, support = precision_recall_fscore_support(
        oof["true"], oof["predicted"], labels=labels, zero_division=0)
    predicted_counts = oof["predicted"].value_counts()
    per_class = {
        lab: {"precision": float(p[i]), "recall": float(r[i]),
              "support": int(support[i]),
              "times_predicted": int(predicted_counts.get(lab, 0))}
        for i, lab in enumerate(labels)
    }

    OUT_PATH.write_text(json.dumps({
        "overall_heldout": overall,
        "per_class_source": "uploader-level grouped 3-fold CV, "
                            "out-of-fold predictions (5,475 clips)",
        "per_class": per_class,
    }, indent=2), encoding="utf-8")

    print("Saved:", OUT_PATH)
    for k, v in overall.items():
        print(f"  {k}: accuracy {v['accuracy']:.1%}, "
              f"top-3 {v['top3_accuracy']:.1%} ({v['clips']} clips)")
    worst = sorted(per_class.items(), key=lambda kv: kv[1]["precision"])[:5]
    print("  Least reliable categories (precision):",
          ", ".join(f"{k} {v['precision']:.0%}" for k, v in worst))


if __name__ == "__main__":
    main()
