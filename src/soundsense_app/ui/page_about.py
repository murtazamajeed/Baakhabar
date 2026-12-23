"""About page: project, people, model, data and credits."""

import csv
import html
import platform

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, \
    QWidget

from .. import APP_NAME, APP_VERSION, config
from .widgets import card, label
from soundsense_panns import model_name


def _versions():
    out = {"Python": platform.python_version()}
    for mod in ("PySide6", "pyqtgraph", "numpy", "sklearn", "torch",
                "librosa"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception:
            out[mod] = "not installed"
    return out


class AboutPage(QWidget):
    title = "About"
    subtitle = "Project information and credits"

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.setObjectName("Page")
        self._built = False

    def showEvent(self, e):
        if self._built:
            self._update_people()
        else:
            self._build()
            self._built = True
        super().showEvent(e)

    def _rich(self, text):
        w = QLabel(text)
        w.setWordWrap(True)
        w.setTextFormat(Qt.RichText)
        w.setOpenExternalLinks(True)
        return w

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

        hero, hl = card()
        hl.addWidget(label(f"{APP_NAME}  v{APP_VERSION}", "Big"))
        hl.addWidget(label("Environmental sound recognition with pretrained "
                           "audio embeddings: identifies 50 everyday sounds "
                           "from audio files or live from the microphone.",
                           None, wrap=True))
        self.people = label("", "Muted", wrap=True)
        hl.addWidget(self.people)
        lay.addWidget(hero)
        self._update_people()

        row = QHBoxLayout()
        row.setSpacing(16)
        h = self.app.headline
        m_card, ml = card("Model")
        acc = (f"{h['esc_accuracy']:.1%} on ESC-50 test, "
               f"{h['fsd_accuracy']:.1%} on FSD50K validation"
               if h.get("esc_accuracy") else "see Model Stats")
        ml.addWidget(self._rich(
            f"<b>{model_name()}</b> audio embeddings (pretrained on "
            "AudioSet) + <b>Logistic Regression</b> classifier.<br>"
            f"Accuracy: {acc}.<br>"
            "Baseline for comparison: 93 hand-crafted features + SVM."))
        row.addWidget(m_card)
        d_card, dl = card("Data")
        dl.addWidget(self._rich(
            "<b>ESC-50</b> - K. J. Piczak, <i>ESC: Dataset for Environmental "
            "Sound Classification</i>, ACM Multimedia 2015 (CC BY-NC 3.0).<br>"
            "<b>FSD50K</b> - E. Fonseca et al., IEEE/ACM TASLP 2022 "
            "(clip-level Creative Commons licences).<br>"
            "<b>PANNs</b> - Q. Kong et al., <i>PANNs: Large-Scale Pretrained "
            "Audio Neural Networks</i>, IEEE/ACM TASLP 2020."))
        row.addWidget(d_card)
        lay.addLayout(row)

        row2 = QHBoxLayout()
        row2.setSpacing(16)
        t_card, tl = card("Technology")
        v = _versions()
        tl.addWidget(self._rich("<br>".join(
            f"<b>{html.escape(k)}</b>: {html.escape(str(val))}"
            for k, val in v.items())))
        row2.addWidget(t_card)
        c_card, cl = card("Photo credits")
        credits = config.IMG_DIR / "credits.csv"
        n = 0
        lines = []
        if credits.is_file():
            with open(credits, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    n += 1
                    if len(lines) < 12:
                        lines.append(
                            f"{html.escape(r['category'])}: "
                            f"{html.escape(r['author'][:40] or 'unknown')} "
                            f"({html.escape(r['license'])})")
        cl.addWidget(self._rich(
            (f"{n} category photos from Wikimedia Commons. Full list with "
             f"authors and licences: <i>assets/category_images/credits.csv"
             f"</i><br><br>" + "<br>".join(lines) +
             ("<br>..." if n > len(lines) else ""))
            if n else "No photos downloaded yet. Run "
                      "<i>python src/download_category_images.py</i>."))
        row2.addWidget(c_card)
        lay.addLayout(row2)

        lim, ll = card("Known limitations")
        ll.addWidget(label(
            "• Closed set: any sound is mapped to one of the 50 "
            "categories.\n"
            "• One dominant sound per window; overlapping sounds are not "
            "separated.\n"
            "• The wind filter and live detection have not been formally "
            "evaluated on real-room recordings.", None, wrap=True))
        lay.addWidget(lim)
        lay.addStretch(1)

    def _update_people(self):
        s = self.app.settings
        parts = [f"Developed by {s.get('user_name') or '-'}"]
        if s.get("institution"):
            parts.append(s.get("institution"))
        if s.get("supervisor"):
            parts.append(f"Supervisor: {s.get('supervisor')}")
        self.people.setText("  •  ".join(parts))
