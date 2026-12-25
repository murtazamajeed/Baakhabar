"""Listen page: the microphone and audio files in one place."""

from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QHBoxLayout, QPushButton, QStackedWidget,
                               QVBoxLayout, QWidget)


class HomePage(QWidget):
    title = "Listen"

    def __init__(self, app, live, files):
        super().__init__()
        self.app = app
        self.live = live
        self.files = files
        self.setObjectName("Page")
        self.setAcceptDrops(True)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        bar = QHBoxLayout()
        bar.setContentsMargins(28, 24, 28, 0)
        bar.setSpacing(12)
        self.open_btn = QPushButton("Open audio file")
        self.open_btn.setMinimumHeight(54)
        self.open_btn.clicked.connect(files.browse)
        bar.addStretch(1)
        bar.addWidget(live.start_btn, 4)
        bar.addWidget(self.open_btn, 4)
        bar.addStretch(1)
        lay.addLayout(bar)

        self.views = QStackedWidget()
        self.views.addWidget(live)
        self.views.addWidget(files)
        lay.addWidget(self.views, 1)
        live.start_btn.clicked.connect(self.show_live)
        QShortcut(QKeySequence("Ctrl+O"), self, activated=files.browse)

    def show_live(self):
        self.files.player.stop()
        self.views.setCurrentWidget(self.live)

    def show_file(self):
        self.live.stop()          # or the microphone would hear the playback
        self.views.setCurrentWidget(self.files)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        urls = e.mimeData().urls()
        if urls:
            self.files.open_file(urls[0].toLocalFile())

    def shutdown(self):
        self.live.shutdown()
        self.files.shutdown()
