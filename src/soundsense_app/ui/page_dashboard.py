"""Dashboard: headline accuracy, system status, quick actions, activity."""

import time

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QGridLayout, QHBoxLayout, QHeaderView,
                               QPushButton, QScrollArea, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from .. import config
from ..config import pretty
from . import theme
from soundsense_panns import model_name
from .widgets import StatCard, card, label


def pct(v):
    return "--" if v is None else f"{v:.1%}"


class DashboardPage(QWidget):
    title = "Dashboard"
    subtitle = "Overview of the model, the system and recent activity"

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.setObjectName("Page")
        self._build()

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
        c = theme.PALETTES[theme.CURRENT]
        stats = QHBoxLayout()
        stats.setSpacing(16)
        self.cards = [
            StatCard("ESC-50 test accuracy", pct(h.get("esc_accuracy")),
                     "400 unseen clips, 50 categories",
                     accent_role="accent"),
            StatCard("FSD50K accuracy", pct(h.get("fsd_accuracy")),
                     "393 unseen real-world clips",
                     accent_role="success"),
            StatCard("Top-3 accuracy", pct(h.get("esc_top3")),
                     "correct answer within the top 3",
                     accent_role="warning"),
            StatCard("Sound categories", "50+",
                     "50 tested, plus extra sounds"),
        ]
        for w in self.cards:
            stats.addWidget(w)
        lay.addLayout(stats)

        row = QHBoxLayout()
        row.setSpacing(16)
        st_card, sl = card("System status")
        grid = QGridLayout()
        grid.setVerticalSpacing(10)
        grid.setHorizontalSpacing(16)
        self.status = {}
        for i, key in enumerate(["Model", "Microphone", "Category photos",
                                 "History"]):
            grid.addWidget(label(key, "Muted"), i, 0)
            v = label("checking...")
            self.status[key] = v
            grid.addWidget(v, i, 1)
        grid.setColumnStretch(1, 1)
        sl.addLayout(grid)
        sl.addStretch(1)
        row.addWidget(st_card, 3)

        qa_card, ql = card("Quick actions")
        for text, page, primary in (("\u266B  Analyze an audio file",
                                     "Analyze File", True),
                                    ("\u25C9  Start live monitor",
                                     "Live Monitor", False),
                                    ("\u25A6  Browse 50 categories",
                                     "Categories", False),
                                    ("\u2261  Model results & comparison",
                                     "Model Stats", False)):
            b = QPushButton(text)
            if primary:
                b.setObjectName("Primary")
            b.setMinimumHeight(40)
            b.clicked.connect(lambda _=False, p=page: self.app.go(p))
            ql.addWidget(b)
        ql.addStretch(1)
        row.addWidget(qa_card, 2)

        lay.addLayout(row)

        act_card, al = card("Recent activity")
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Time", "Source", "Sound",
                                              "Confidence", "File"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(
            4, QHeaderView.Stretch)
        self.table.setMinimumHeight(260)
        al.addWidget(self.table)
        self.activity_note = label("", "Muted")
        al.addWidget(self.activity_note)
        lay.addWidget(act_card)
        lay.addStretch(1)

    def refresh(self):
        eng = self.app.engine
        self.status["Model"].setText(
            f"\u2714 Ready ({model_name()} + LR)" if eng.ready else
            f"\u2716 {eng.error}" if eng.error else "\u23F3 Loading...")
        self.status["Model"].setObjectName(
            "Good" if eng.ready else "Warn")
        self.status["Microphone"].setText(self.app.microphone_name())
        n = sum(1 for c in self.app.per_class
                if config.category_image_path(c))
        self.status["Category photos"].setText(
            f"{n} / 50" + ("" if n == 50 else
                           "  (run download_category_images.py)"))
        today = time.strftime("%Y-%m-%d")
        hist = self.app.history
        self.status["History"].setText(
            f"{hist.count()} analyses saved  \u2022  "
            f"{hist.count(since=today)} today")
        for w in self.status.values():
            w.style().unpolish(w)
            w.style().polish(w)

        rows = hist.list(limit=10)
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            vals = [r["ts"][11:] if r["ts"].startswith(today) else r["ts"],
                    r["source"].title(), pretty(r["category"] or "-"),
                    "-" if r["confidence"] is None
                    else f"{r['confidence']:.0%}",
                    (r["path"] or "").split("\\")[-1].split("/")[-1]]
            for j, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if j == 3:
                    item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(i, j, item)
        top = hist.top_categories(3, since=today)
        self.activity_note.setText(
            "Most heard today: " + ", ".join(f"{pretty(c)} ({n})"
                                             for c, n in top)
            if top else "No activity today yet.")

    def showEvent(self, e):
        self.refresh()
        super().showEvent(e)
