"""Read evaluation outputs for the Dashboard / Model Stats pages."""

import json

import pandas as pd

from .config import OUTPUTS
from soundsense_panns import MN40_DIR, backend

PANNS = OUTPUTS / "panns_v1"
GUI_SUMMARY = PANNS / "gui_accuracy_summary.json"
HELDOUT = PANNS / "heldout" / "heldout_metrics.csv"
CV = PANNS / "cv_model_comparison.csv"
ESC_CM = PANNS / "heldout" / "ESC50_fold5_test_confusion_matrix.csv"
ESC_REPORT = PANNS / "heldout" / "ESC50_fold5_test_class_report.csv"


def _safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def gui_summary():
    path = MN40_DIR / "summary.json" if backend() == "mn40" else GUI_SUMMARY
    return _safe(lambda: json.loads(path.read_text(encoding="utf-8")), {})


def heldout():
    """{eval_set: {model: metrics}} for the main held-out sets."""
    df = _safe(lambda: pd.read_csv(HELDOUT))
    if df is None:
        return {}
    df = df[~df["eval_set"].str.contains("no_source_overlap")]
    out = {}
    for _, r in df.iterrows():
        out.setdefault(r["eval_set"], {})[r["model"]] = r.to_dict()
    return out


def headline():
    """Numbers shown on the dashboard cards."""
    h = heldout()
    esc = h.get("ESC50_fold5_test", {})
    fsd = h.get("FSD50K_validation", {})
    f = esc.get("panns_lr_final", {})
    g = fsd.get("panns_lr_final", {})
    b = esc.get("reference_93feat_svm_C30", {})
    ece = f.get("ece_top1")
    if backend() == "mn40":
        mine = gui_summary().get("overall_heldout", {})
        f, g = mine.get("ESC-50 test", {}), mine.get("FSD50K validation", {})
        ece = None
    return {
        "esc_accuracy": f.get("accuracy"),
        "fsd_accuracy": g.get("accuracy"),
        "esc_top3": f.get("top3_accuracy"),
        "fsd_top3": g.get("top3_accuracy"),
        "baseline_esc_accuracy": b.get("accuracy"),
        "baseline_fsd_accuracy": fsd.get("reference_93feat_svm_C30",
                                         {}).get("accuracy"),
        "esc_macro_f1": f.get("macro_f1_supported_classes"),
        "ece": ece,
    }


def cv_table():
    return _safe(lambda: pd.read_csv(CV), pd.DataFrame())


def confusion_matrix():
    """(labels, matrix) of ESC-50 fold-5 test, or (None, None)."""
    path = (MN40_DIR / "esc50_confusion_matrix.csv" if backend() == "mn40"
            else ESC_CM)
    df = _safe(lambda: pd.read_csv(path, index_col=0))
    if df is None:
        return None, None
    labels = [c.replace("pred_", "") for c in df.columns]
    rows = [r.replace("true_", "") for r in df.index]
    df.index, df.columns = rows, labels
    df = df.reindex(index=labels, columns=labels, fill_value=0)
    return labels, df.to_numpy()


def per_class():
    """{category: {precision, recall, support, times_predicted}}"""
    return gui_summary().get("per_class", {})


def esc_class_report():
    path = (MN40_DIR / "esc50_class_report.csv" if backend() == "mn40"
            else ESC_REPORT)
    df = _safe(lambda: pd.read_csv(path, index_col=0))
    if df is None:
        return {}
    df = df.drop(index=[i for i in ("accuracy", "macro avg", "weighted avg")
                        if i in df.index])
    return df.to_dict(orient="index")
