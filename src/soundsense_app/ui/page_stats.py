"""Model Stats: evaluation results for presentations."""

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView,
                               QScrollArea, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from .. import stats
from ..categories import group_of
from ..config import pretty
from . import theme
from .widgets import StatCard, TopBars, _plot_widget, card, label
from soundsense_panns import backend

pal = lambda: theme.PALETTES[theme.CURRENT]  # noqa: E731

MODEL_NAMES = {
    "baseline_93feat_svm_C30": "93 features + SVM",
    "panns_lr_C0.03": "PANNs + LR (C=0.03)\nFINAL",
    "panns_lr_C0.1": "PANNs + LR (C=0.1)",
    "panns_lr_C1": "PANNs + LR (C=1)",
    "panns_svm_C10": "PANNs + SVM",
}


class NumItem(QTableWidgetItem):
    """Table item that sorts by a numeric value but shows text."""

    def __init__(self, text, value):
        super().__init__(text)
        self.value = value
        self.setTextAlignment(Qt.AlignCenter)

    def __lt__(self, other):
        if isinstance(other, NumItem):
            return self.value < other.value
        return super().__lt__(other)


class StatsPage(QWidget):
    title = "Model Stats"
    subtitle = "How the model was evaluated and how well it performs"

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.setObjectName("Page")
        self._built = False

    def showEvent(self, e):
        if not self._built:          # build lazily (reads several files)
            self._build()
            self._built = True
        super().showEvent(e)

    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        body = QWidget()
        body.setObjectName("Page")
        scroll.setWidget(body)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(26, 22, 26, 26)
        lay.setSpacing(16)
        h = self.app.headline

        row = QHBoxLayout()
        row.setSpacing(16)
        fmt = lambda v: "--" if v is None else f"{v:.1%}"  # noqa: E731
        for t, v, sub, role in (
                ("ESC-50 test accuracy", fmt(h.get("esc_accuracy")),
                 f"baseline {fmt(h.get('baseline_esc_accuracy'))}", "accent"),
                ("FSD50K accuracy", fmt(h.get("fsd_accuracy")),
                 f"baseline {fmt(h.get('baseline_fsd_accuracy'))}", "success"),
                ("Macro F1 (ESC-50)", fmt(h.get("esc_macro_f1")),
                 "average over 50 categories", "warning"),
                ("Calibration error", "--" if h.get("ece") is None
                 else f"{h['ece']:.3f}", "lower = probabilities more trustworthy",
                 None)):
            row.addWidget(StatCard(t, v, sub, accent_role=role))
        lay.addLayout(row)

        charts = QHBoxLayout()
        charts.setSpacing(16)
        cv_card, cl = card("Grouped cross-validation (macro F1, stricter "
                           "uploader folds)")
        self.cv_plot = _plot_widget()
        self.cv_plot.setFixedHeight(260)
        self._draw_cv()
        cl.addWidget(self.cv_plot)
        cl.addWidget(label("Each model trained and tested on the same 3 "
                           "folds. Clips from the same Freesound uploader are "
                           "kept in one fold, so the score is not inflated "
                           "by near-duplicates.", "Muted", wrap=True))
        charts.addWidget(cv_card, 3)
        ho_card, hl = card("Unseen test sets")
        bars = TopBars(rows=4, label_width=170)
        bars.set_items([
            ("Final - ESC-50", h.get("esc_accuracy") or 0),
            ("Baseline - ESC-50", h.get("baseline_esc_accuracy") or 0),
            ("Final - FSD50K", h.get("fsd_accuracy") or 0),
            ("Baseline - FSD50K", h.get("baseline_fsd_accuracy") or 0)])
        hl.addWidget(bars)
        hl.addWidget(label("Accuracy on clips never used for training or "
                           "model selection.", "Muted", wrap=True))
        hl.addStretch(1)
        charts.addWidget(ho_card, 2)
        lay.addLayout(charts)

        cm_card, ml = card("Confusion matrix - ESC-50 test (hover a cell)")
        self.cm_plot = _plot_widget()
        self.cm_plot.setFixedHeight(460)
        self.cm_plot.hideAxis("bottom")
        self.cm_plot.hideAxis("left")
        self.cm_plot.setAspectLocked(True)
        self.cm_img = pg.ImageItem()
        self.cm_plot.addItem(self.cm_img)
        self.cm_info = label("Rows = true sound, columns = predicted sound. "
                             "A bright diagonal means correct answers.",
                             "Muted", wrap=True)
        self.labels, self.cm = stats.confusion_matrix()
        if self.cm is not None:
            norm = self.cm / np.maximum(self.cm.sum(axis=1, keepdims=True), 1)
            # flip vertically so row 0 is drawn at the top
            self.cm_img.setImage(norm[::-1], levels=(0, 1))
            lut = pg.ColorMap([0, 1], [pg.mkColor(pal()["card_alt"]),
                                       pg.mkColor(pal()["accent"])])
            self.cm_img.setLookupTable(lut.getLookupTable(0, 1, 256))
            n = len(self.labels)
            self.cm_img.setRect(QRectF(0, 0, n, n))
            self.cm_plot.scene().sigMouseMoved.connect(self._cm_hover)
        ml.addWidget(self.cm_plot)
        ml.addWidget(self.cm_info)
        lay.addWidget(cm_card)

        tab_card, tl = card("Accuracy of every category (click a header to "
                            "sort)")
        per = stats.per_class()
        esc = stats.esc_class_report()
        cats = sorted(per)
        cols = ["Category", "Group", "Precision", "Recall",
                "ESC-50 test F1", "Clips tested"]
        table = QTableWidget(len(cats), len(cols))
        table.setHorizontalHeaderLabels(cols)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for i, c in enumerate(cats):
            pc = per[c]
            f1 = esc.get(c, {}).get("f1-score")
            table.setItem(i, 0, QTableWidgetItem(pretty(c)))
            table.setItem(i, 1, QTableWidgetItem(group_of(c)))
            table.setItem(i, 2, NumItem(f"{pc['precision']:.0%}",
                                        pc["precision"]))
            table.setItem(i, 3, NumItem(f"{pc['recall']:.0%}", pc["recall"]))
            table.setItem(i, 4, NumItem("-" if f1 is None else f"{f1:.0%}",
                                        -1 if f1 is None else f1))
            table.setItem(i, 5, NumItem(str(pc["support"]), pc["support"]))
        table.setSortingEnabled(True)
        table.sortItems(2, Qt.DescendingOrder)
        table.setMinimumHeight(420)
        tl.addWidget(table)
        tl.addWidget(label("Precision = when the model says this sound, how "
                           "often it is right.  Recall = of the real "
                           "examples, how many it finds.  "
                           + ("From the 793 test clips, so only a few per "
                              "sound." if backend() == "mn40" else
                              "Both from grouped cross-validation on 5,475 "
                              "clips."), "Muted",
                           wrap=True))
        lay.addWidget(tab_card)

        m_card, mm = card("Method")
        if backend() == "mn40":
            mm.addWidget(label(
                "• Model in use: MN40 (EfficientAT, pretrained on AudioSet) "
                "embeddings + Logistic Regression (C=0.003).\n"
                "• Training: ESC-50 folds 1-4 with noisy copies, plus FSD50K "
                "recordings.\n"
                "• Testing: ESC-50 fold 5 (400 clips) and FSD50K validation "
                "(393 clips), not used for training. Several MN40 settings "
                "were compared on them.\n"
                "• The model comparison chart shows the earlier CNN14 "
                "experiments.", None, wrap=True))
        else:
            mm.addWidget(label(
                "• Data: ESC-50 (2,000 clips, 50 classes) + a quality-"
                "controlled FSD50K subset (4,268 clips) mapped to the same 50 "
                "classes.\n"
                "• Features: 2048-D embeddings from PANNs CNN14, a network "
                "pretrained on AudioSet (YouTube audio, not part of ESC-50 or "
                "FSD50K).\n"
                "• Classifier: StandardScaler + Logistic Regression "
                "(C=0.03, balanced classes), selected by grouped 3-fold "
                "cross-validation only.\n"
                "• Testing: ESC-50 fold 5 (400 clips) and FSD50K validation "
                "(393 clips), never used for training or selection.\n"
                "• Baseline: 93 hand-crafted features (MFCC, spectral) + "
                "RBF SVM.", None, wrap=True))
        lay.addWidget(m_card)
        lay.addStretch(1)

    def _draw_cv(self):
        df = stats.cv_table()
        if df.empty:
            return
        d = df[df["protocol"] == "uploader_folds"].reset_index(drop=True)
        x = np.arange(len(d))
        vals = d["macro_f1_all50"].to_numpy()
        brushes = [pal()["accent"] if m == "panns_lr_C0.03" else
                   pal()["muted"] if m.startswith("baseline") else
                   pal()["success"] for m in d["model"]]
        self.cv_plot.addItem(pg.BarGraphItem(x=x, height=vals, width=0.6,
                                             brushes=brushes))
        for xi, v in zip(x, vals):
            t = pg.TextItem(f"{v:.1%}", color=pal()["text"], anchor=(0.5, 1))
            t.setPos(xi, v + 0.01)
            self.cv_plot.addItem(t)
        ax = self.cv_plot.getAxis("bottom")
        ax.setTicks([[(i, MODEL_NAMES.get(m, m))
                      for i, m in enumerate(d["model"])]])
        self.cv_plot.setYRange(0, 1, padding=0.02)
        self.cv_plot.setXRange(-0.6, len(d) - 0.4, padding=0)

    def _cm_hover(self, pos):
        if self.cm is None:
            return
        pt = self.cm_plot.getPlotItem().vb.mapSceneToView(pos)
        n = len(self.labels)
        col, row = int(pt.x()), n - 1 - int(pt.y())
        if 0 <= col < n and 0 <= row < n and pt.x() >= 0 and pt.y() >= 0:
            total = self.cm[row].sum()
            v = self.cm[row, col]
            self.cm_info.setText(
                f"True: {pretty(self.labels[row])}   →   predicted: "
                f"{pretty(self.labels[col])}   =   {v} of {total} clips"
                + ("  (correct)" if row == col else ""))
