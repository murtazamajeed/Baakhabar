"""Teach a sound, wrong answer, flashing alert and daily report windows."""

import csv

from PySide6.QtCore import QDate, Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QDateEdit, QDialog,
                               QFileDialog, QHBoxLayout, QHeaderView,
                               QInputDialog, QLabel, QMessageBox, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)

from .. import config
from ..config import pretty
from ..feedback import save_correction
from ..report import daily_report


def save_file(parent, write):
    """Run write(); tell the user if the file cannot be written."""
    try:
        write()
    except OSError as exc:
        QMessageBox.warning(
            parent, "Could not save",
            f"{exc}\n\nIf the file is open in another program, close it "
            "and try again.")
        return False
    return True


def teach_sound(parent, app, audio, highpass_hz=None):
    """Ask for a name and store `audio` (32 kHz mono) as examples of it."""
    known = [pretty(n) for n in app.engine.custom.counts()]
    name, ok = QInputDialog.getItem(
        parent, "Teach this sound",
        "Name of this sound (3 to 5 recordings work best):",
        known or [""], 0, True)
    if not ok or not name.strip():
        return None
    try:
        examples = app.engine.examples(audio, highpass_hz)
        key = app.engine.custom.add(name, examples)
    except Exception as exc:
        QMessageBox.warning(parent, "Could not teach this sound", str(exc))
        return None
    chosen = set(app.settings.get("alert_categories") or [])
    if key not in chosen and QMessageBox.question(
            parent, "Alerts", f"Alert you when {pretty(key)} is heard?") \
            == QMessageBox.Yes:
        app.settings.set("alert_categories", sorted(chosen | {key}))
    total = app.engine.custom.counts()[key]
    app.toast(f"Learned {pretty(key)} ({total} example(s))")
    return key


def wrong_answer(parent, app, audio, sr, heard):
    """Ask for the right name and keep the clip."""
    names = sorted(pretty(c) for c in app.classes())
    name, ok = QInputDialog.getItem(
        parent, "Wrong answer",
        f"The app said: {pretty(heard)}\nWhat was it really?",
        [""] + names, 0, True)
    if not ok or not name.strip():
        return None
    try:
        path = save_correction(audio, sr, heard, name.strip())
    except Exception as exc:
        QMessageBox.warning(parent, "Could not save", str(exc))
        return None
    app.toast(f"Saved for improving the app: {path.name}")
    return path


class FlashAlert(QDialog):
    """Full-screen alert for people who cannot hear the beep. It changes
    colour slowly (under one flash per second) to be safe for the eyes."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Sound alert")
        lay = QVBoxLayout(self)
        self.text = QLabel()
        self.text.setAlignment(Qt.AlignCenter)
        self.text.setWordWrap(True)
        lay.addWidget(self.text)
        self.on = False
        self.flash = QTimer(self)
        self.flash.timeout.connect(self._toggle)
        self.closer = QTimer(self)
        self.closer.setSingleShot(True)
        self.closer.timeout.connect(self.close)

    def show_alert(self, sound):
        self.text.setText(f"⚠\n{pretty(sound).upper()}\n\n"
                          "Click or press any key to close")
        self.on = False
        self._toggle()
        self.flash.start(700)
        self.closer.start(15000)
        self.showFullScreen()
        self.raise_()

    def _toggle(self):
        self.on = not self.on
        bg, fg = ("#d32f2f", "white") if self.on else ("white", "#b71c1c")
        self.setStyleSheet(f"QDialog {{ background: {bg}; }} QLabel {{ color: "
                           f"{fg}; background: {bg}; font-size: 48pt; "
                           "font-weight: 800; }")

    def mousePressEvent(self, _e):
        self.close()

    def keyPressEvent(self, _e):
        self.close()

    def closeEvent(self, e):
        self.flash.stop()
        self.closer.stop()
        super().closeEvent(e)


class ReportDialog(QDialog):
    COLS = ["Sound", "Times heard", "First", "Last", "Alerts"]

    def __init__(self, app, parent=None):
        super().__init__(parent)
        self.app = app
        self.table_data = []
        self.setWindowTitle("Daily sound report")
        self.resize(640, 460)
        lay = QVBoxLayout(self)
        self.date = QDateEdit(QDate.currentDate())
        self.date.setCalendarPopup(True)
        self.date.setDisplayFormat("yyyy-MM-dd")
        self.date.dateChanged.connect(self.refresh)
        lay.addWidget(self.date)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        lay.addWidget(self.summary)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.Stretch)
        lay.addWidget(self.table)
        row = QHBoxLayout()
        row.addStretch(1)
        for text, fn in (("Export CSV", self.export), ("Close", self.close)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row)
        self.refresh()

    def refresh(self, *_):
        day = self.date.date().toString("yyyy-MM-dd")
        rows = self.app.history.list(since=f"{day} 00:00:00", limit=100000)
        self.table_data, busiest = daily_report(rows, day)
        total = sum(s["times"] for s in self.table_data)
        self.summary.setText(
            f"{total} detection(s) of {len(self.table_data)} sound(s). "
            f"Busiest hour: {busiest}." if total else
            "Nothing was recorded on this day.")
        self.table.setRowCount(len(self.table_data))
        for i, s in enumerate(self.table_data):
            vals = [pretty(s["sound"]), s["times"], s["first"], s["last"],
                    s["alerts"]]
            for j, v in enumerate(vals):
                self.table.setItem(i, j, QTableWidgetItem(str(v)))

    def export(self):
        day = self.date.date().toString("yyyy-MM-dd")
        config.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self, "Export report",
            str(config.EXPORTS_DIR / f"report_{day}.csv"), "*.csv")
        if not path:
            return
        def write():
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(self.COLS)
                for s in self.table_data:
                    w.writerow([pretty(s["sound"]), s["times"], s["first"],
                                s["last"], s["alerts"]])

        if save_file(self, write):
            self.app.toast("Report exported")
