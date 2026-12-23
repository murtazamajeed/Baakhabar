"""History: search, filter, reopen, delete and export saved analyses."""

import time
from datetime import datetime, timedelta
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog,
                               QHBoxLayout, QHeaderView, QLineEdit,
                               QMessageBox, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from .. import config
from ..config import pretty
from .dialogs import ReportDialog, save_file
from .widgets import card, label

COLS = ["Time", "Source", "Sound", "Confidence", "Top 3", "File", "Note"]


class HistoryPage(QWidget):
    title = "History"
    subtitle = "Every analysis from audio files and live monitoring"

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.setObjectName("Page")
        self.rows = []
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(26, 22, 26, 26)
        lay.setSpacing(16)
        bar_card, bl = card()
        row = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search sound, file name or note...")
        self.search.textChanged.connect(self.refresh)
        self.source = QComboBox()
        for text, val in (("All sources", None), ("Files", "file"),
                          ("Live", "live")):
            self.source.addItem(text, val)
        self.source.currentIndexChanged.connect(self.refresh)
        self.period = QComboBox()
        for text, days in (("All time", None), ("Today", 0),
                           ("Last 7 days", 7), ("Last 30 days", 30)):
            self.period.addItem(text, days)
        self.period.currentIndexChanged.connect(self.refresh)
        row.addWidget(self.search, 3)
        row.addWidget(self.source, 1)
        row.addWidget(self.period, 1)
        bl.addLayout(row)
        lay.addWidget(bar_card)

        t_card, tl = card()
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(
            5, QHeaderView.Stretch)
        self.table.cellDoubleClicked.connect(lambda r, c: self.open_selected())
        tl.addWidget(self.table)
        brow = QHBoxLayout()
        self.count_lbl = label("", "Muted")
        brow.addWidget(self.count_lbl, 1)
        for text, fn, name in (("Daily report", self.report, None),
                               ("Open in Analyzer", self.open_selected, None),
                               ("Delete selected", self.delete_selected, None),
                               ("Export CSV", self.export_csv, None),
                               ("Clear all", self.clear_all, "Danger")):
            b = QPushButton(text)
            if name:
                b.setObjectName(name)
            b.clicked.connect(fn)
            brow.addWidget(b)
        tl.addLayout(brow)
        lay.addWidget(t_card, 1)

    def refresh(self, *_):
        days = self.period.currentData()
        since = None
        if days is not None:
            since = (datetime.now() - timedelta(days=days)).strftime(
                "%Y-%m-%d 00:00:00")
        self.rows = self.app.history.list(search=self.search.text().strip(),
                                          source=self.source.currentData(),
                                          since=since, limit=2000)
        self.table.setRowCount(len(self.rows))
        for i, r in enumerate(self.rows):
            vals = [r["ts"], r["source"].title(),
                    pretty(r["category"] or "-"),
                    "-" if r["confidence"] is None
                    else f"{r['confidence']:.1%}",
                    ", ".join(f"{pretty(c)} {p:.0%}" for c, p in r["top"][:3]),
                    Path(r["path"]).name if r["path"] else "",
                    r["note"] or ""]
            for j, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if j == 3:
                    item.setTextAlignment(Qt.AlignCenter)
                if j == 5 and r["path"]:
                    item.setToolTip(r["path"])
                self.table.setItem(i, j, item)
        total = self.app.history.count()
        self.count_lbl.setText(f"Showing {len(self.rows)} of {total} "
                               f"saved analyses")

    def report(self):
        ReportDialog(self.app, self).exec()

    def _selected(self):
        idx = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self.rows[i] for i in idx if i < len(self.rows)]

    def open_selected(self):
        sel = self._selected()
        if not sel:
            return
        r = sel[0]
        if not r["path"]:
            QMessageBox.information(self, "No file",
                                    "Live detections have no file to open.")
            return
        if not Path(r["path"]).is_file():
            QMessageBox.warning(self, "File not found",
                                f"This file no longer exists:\n{r['path']}")
            return
        self.app.open_in_analyzer(r["path"])

    def delete_selected(self):
        sel = self._selected()
        if not sel:
            return
        if QMessageBox.question(self, "Delete",
                                f"Delete {len(sel)} selected record(s)?") \
                != QMessageBox.Yes:
            return
        self.app.history.delete([r["id"] for r in sel])
        self.refresh()
        self.app.history_changed()

    def clear_all(self):
        if QMessageBox.question(self, "Clear history",
                                "Delete ALL saved analyses? This cannot be "
                                "undone.") != QMessageBox.Yes:
            return
        self.app.history.clear()
        self.refresh()
        self.app.history_changed()

    def export_csv(self):
        config.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        default = config.EXPORTS_DIR / time.strftime("history_%Y%m%d_%H%M.csv")
        path, _ = QFileDialog.getSaveFileName(self, "Export history",
                                              str(default), "*.csv")
        if path and save_file(self, lambda: self.app.history.export_csv(
                path, self.rows)):
            self.app.toast(f"Exported {len(self.rows)} record(s)")

    def showEvent(self, e):
        self.refresh()
        super().showEvent(e)
