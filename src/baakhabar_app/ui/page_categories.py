"""Categories: gallery of the 50 sounds with photos and accuracy."""

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (QComboBox, QFrame, QGridLayout, QHBoxLayout,
                               QLineEdit, QScrollArea, QVBoxLayout, QWidget)

from .. import stats
from ..categories import CATEGORY_GROUPS, group_of
from ..config import pretty
from .widgets import PhotoView, card, label


class Tile(QFrame):
    clicked = Signal(str)

    def __init__(self, category, precision):
        super().__init__()
        self.category = category
        self.setObjectName("Card")
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(168, 204)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(4)
        self.photo = PhotoView(QSize(148, 104))
        self.photo.show_category(category)
        lay.addWidget(self.photo)
        lay.addWidget(label(pretty(category), None))
        acc = None if precision is None else f"{precision:.0%} reliable"
        lay.addWidget(label(group_of(category), "Muted"))
        lay.addWidget(label(acc if precision is not None else "Not tested",
                            "Muted"))

    def mousePressEvent(self, _):
        self.clicked.emit(self.category)


class CategoriesPage(QWidget):
    title = "Categories"
    subtitle = "50 tested sounds and the main extra sounds"

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.setObjectName("Page")
        self.tiles = []
        self._built = False

    def showEvent(self, e):
        if not self._built:
            self._build()
            self._built = True
        super().showEvent(e)

    def _build(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(26, 22, 26, 26)
        lay.setSpacing(14)
        bar = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search a sound...")
        self.search.textChanged.connect(self._filter)
        self.group = QComboBox()
        self.group.addItem("All groups", None)
        for g in CATEGORY_GROUPS:
            self.group.addItem(g, g)
        self.group.currentIndexChanged.connect(self._filter)
        bar.addWidget(self.search, 3)
        bar.addWidget(self.group, 1)
        lay.addLayout(bar)

        body = QHBoxLayout()
        body.setSpacing(16)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        holder = QWidget()
        holder.setObjectName("Page")
        self.grid = QGridLayout(holder)
        self.grid.setSpacing(14)
        self.grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        scroll.setWidget(holder)
        body.addWidget(scroll, 3)

        self.detail, dl = card("Details")
        self.detail.setFixedWidth(270)
        self.d_photo = PhotoView(QSize(234, 168))
        dl.addWidget(self.d_photo)
        self.d_name = label("Select a category", "Big", wrap=True)
        self.d_group = label("", "Muted")
        self.d_stats = label("", None, wrap=True)
        self.d_hist = label("", "Muted", wrap=True)
        for w in (self.d_name, self.d_group, self.d_stats, self.d_hist):
            dl.addWidget(w)
        dl.addStretch(1)
        body.addWidget(self.detail)
        lay.addLayout(body, 1)

        per = stats.per_class()
        cats = sorted(self.app.classes())
        for c in cats:
            t = Tile(c, per.get(c, {}).get("precision"))
            t.clicked.connect(self.show_detail)
            self.tiles.append(t)
        self._filter()

    def _filter(self, *_):
        text = self.search.text().strip().lower().replace(" ", "_")
        grp = self.group.currentData()
        for t in self.tiles:
            self.grid.removeWidget(t)
            t.setVisible(False)
        visible = [t for t in self.tiles
                   if (not text or text in t.category)
                   and (grp is None or group_of(t.category) == grp)]
        cols = max(1, (self.width() - 340) // 182)
        for i, t in enumerate(visible):
            self.grid.addWidget(t, i // cols, i % cols)
            t.setVisible(True)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._built:
            self._filter()

    def show_detail(self, category):
        per = stats.per_class().get(category, {})
        esc = stats.esc_class_report().get(category, {})
        self.d_photo.show_category(category)
        self.d_name.setText(pretty(category))
        self.d_group.setText(group_of(category))
        lines = []
        if per:
            lines.append(f"Precision: {per['precision']:.0%}  (when the model "
                         f"says {pretty(category)}, it is right)")
            lines.append(f"Recall: {per['recall']:.0%}  (real examples found)")
            lines.append(f"Training clips tested: {per['support']}")
        if esc:
            lines.append(f"ESC-50 test F1: {esc.get('f1-score', 0):.0%}")
        self.d_stats.setText("\n".join(lines))
        n = self.app.history.count(category=category)
        self.d_hist.setText(f"Detected {n} time(s) in your history.")
