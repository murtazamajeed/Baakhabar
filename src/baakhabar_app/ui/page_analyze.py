"""File page: open a recording, play it and identify the sound."""

import html
from pathlib import Path

from PySide6.QtCore import QSize, QThreadPool, QUrl, Qt
from PySide6.QtGui import QKeySequence, QPageSize, QPdfWriter, QShortcut, \
    QTextDocument
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout,
                               QMessageBox, QProgressBar, QPushButton,
                               QScrollArea, QVBoxLayout, QWidget)

from .. import config
from ..config import pretty
from baakhabar_extra import TAUGHT, UNKNOWN
from baakhabar_panns import PANNS_SR, load_audio_file, model_name
from .dialogs import save_file, teach_sound, wrong_answer
from ..engine import file_info, filter_ranking
from ..spectrogram import envelope
from .widgets import (AudioPlayer, DropZone, PhotoView, Task, TimelineBar,
                      WaveformView, card, label)

AUDIO_FILTER = "Audio files (*.wav *.mp3 *.flac *.ogg);;All files (*.*)"


def fmt_time(t):
    t = max(0.0, float(t))
    return f"{int(t // 60)}:{t % 60:04.1f}"


def load_for_display(path):
    """Runs in a worker: audio at native rate (mono), envelope, mel image."""
    import librosa
    audio, sr = librosa.load(str(path), sr=None, mono=True)
    if audio.size == 0:
        raise ValueError("The file contains no audio.")
    mins, maxs = envelope(audio, 1600)
    info = file_info(path)
    info["duration"] = audio.size / sr
    info["sample_rate"] = info["sample_rate"] or sr
    return {"path": Path(path), "audio": audio, "sr": sr,
            "mins": mins, "maxs": maxs, "info": info}


class AnalyzePage(QWidget):
    title = "File"

    def __init__(self, app):
        super().__init__()
        self.app = app                       # MainWindow (engine, settings…)
        self.setObjectName("Page")
        self.path = None
        self.display = None
        self.result = None
        self.player = AudioPlayer()
        self.player.positionChanged.connect(self._on_position)
        self.player.stateChanged.connect(self._on_play_state)
        self._build()
        app.filters.changed.connect(self._on_filters_changed)
        QShortcut(QKeySequence("Space"), self, activated=self._space)
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self.browse)

    # ---------------------------------------------------------------- UI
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
        lay.setContentsMargins(28, 24, 28, 24)
        lay.setSpacing(16)

        self.drop = DropZone()
        self.drop.fileDropped.connect(self.open_file)
        self.drop.browseClicked.connect(self.browse)
        lay.addWidget(self.drop)

        # the chosen file: name, waveform, play
        self.audio_card, al = card()
        top = QHBoxLayout()
        self.play_btn = QPushButton("▶  Play")
        self.play_btn.clicked.connect(self.player.toggle)
        self.file_lbl = label("", None, wrap=True)
        self.time_lbl = label("", "Muted")
        top.addWidget(self.play_btn)
        top.addWidget(self.file_lbl, 1)
        top.addWidget(self.time_lbl)
        al.addLayout(top)
        self.wave = WaveformView(height=80)
        self.wave.seekRequested.connect(self.player.seek)
        al.addWidget(self.wave)
        lay.addWidget(self.audio_card)

        # the answer
        self.result_area, rl = card(margins=(28, 24, 28, 20), spacing=10)
        self.photo = PhotoView(QSize(220, 160))
        rl.addWidget(self.photo, 0, Qt.AlignHCenter)
        self.res_name = label("", "Big", wrap=True)
        self.res_detail = label("", "Muted", wrap=True)
        self.res_other = label("", "Muted", wrap=True)
        for w in (self.res_name, self.res_detail, self.res_other):
            w.setAlignment(Qt.AlignCenter)
            rl.addWidget(w)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        rl.addWidget(self.progress)
        self.analyze_btn = QPushButton("Analyze")
        self.analyze_btn.setObjectName("Primary")
        self.analyze_btn.setMinimumHeight(44)
        self.analyze_btn.clicked.connect(self.analyze)
        rl.addWidget(self.analyze_btn)
        fix = QHBoxLayout()
        fix.addStretch(1)
        self.save_btn = QPushButton("Save report (PDF)")
        self.save_btn.clicked.connect(self.export_pdf)
        self.teach_btn = QPushButton("Teach this sound")
        self.teach_btn.clicked.connect(self.teach)
        self.wrong_btn = QPushButton("Wrong answer?")
        self.wrong_btn.clicked.connect(self.report_wrong)
        for b in (self.save_btn, self.teach_btn, self.wrong_btn):
            b.setObjectName("Link")
            fix.addWidget(b)
        fix.addStretch(1)
        rl.addLayout(fix)
        lay.addWidget(self.result_area)

        self.tl_card, tl = card("What is heard when")
        self.timeline = TimelineBar()
        self.timeline.seekRequested.connect(self._timeline_seek)
        tl.addWidget(self.timeline)
        lay.addWidget(self.tl_card)
        lay.addStretch(1)
        for w in (self.audio_card, self.result_area, self.tl_card):
            w.setVisible(False)

    def engine_ready(self, ok):
        """The model finished loading: analyse a file that was waiting."""
        if ok and self.display and self.path and not self.result:
            self.analyze()

    def _show_actions(self, on):
        for b in (self.save_btn, self.teach_btn, self.wrong_btn):
            b.setVisible(on)

    # ------------------------------------------------------------- load
    def browse(self):
        start = str(self.path.parent) if self.path else str(config.ROOT)
        path, _ = QFileDialog.getOpenFileName(self, "Select audio file",
                                              start, AUDIO_FILTER)
        if path:
            self.open_file(path)

    def open_file(self, path, saved_result=None):
        path = Path(path)
        if not path.is_file():
            QMessageBox.warning(self, "File not found", str(path))
            return
        self.player.stop()
        self.path = path
        self._pending_saved = saved_result
        self.result = None
        self.display = None
        self.drop.compact()
        self.audio_card.setVisible(True)
        self.result_area.setVisible(True)
        self.play_btn.setEnabled(False)
        self.file_lbl.setText(path.name)
        self.time_lbl.setText("")
        self._clear_result("Opening the file...")
        task = Task(load_for_display, path)
        # Bound methods (not lambdas) so Qt runs them in the GUI thread.
        task.signals.finished.connect(self._display_ready)
        task.signals.failed.connect(self._display_failed)
        QThreadPool.globalInstance().start(task)

    def _display_ready(self, d):
        if d["path"] != self.path:
            return                      # another file was chosen meanwhile
        saved_result = self._pending_saved
        self.display = d
        info = d["info"]
        self.wave.set_audio(d["mins"], d["maxs"], info["duration"])
        self.player.load(d["audio"], d["sr"])
        self.play_btn.setEnabled(True)
        self.time_lbl.setText(fmt_time(info["duration"]))
        if saved_result:
            self.result = saved_result
            self.render_result()
        elif self.app.engine.ready:
            self.analyze()
        else:
            self._clear_result("Waiting for the model to load...")

    def _display_failed(self, msg):
        self._clear_result("Could not read this file.")
        QMessageBox.critical(self, "Cannot open file", msg)

    # ---------------------------------------------------------- player
    def _space(self):
        if self.play_btn.isEnabled() and self.isVisible():
            self.player.toggle()

    def _on_position(self, t):
        self.wave.set_position(t)
        self.time_lbl.setText(f"{fmt_time(t)} / "
                              f"{fmt_time(self.player.duration)}")

    def _on_play_state(self, state):
        self.play_btn.setText("❚❚  Pause" if state == "playing"
                              else "▶  Play")

    def _timeline_seek(self, t):
        self.player.seek(t)
        if self.player.state != "playing":
            self.player.play(t)

    # --------------------------------------------------------- analyse
    def analyze(self):
        if not self.path:
            return
        if not self.app.engine.ready:
            QMessageBox.information(self, "Model loading",
                                    "The model is still loading. Please try "
                                    "again in a few seconds.")
            return
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self._clear_result("Analyzing...")
        self.res_name.setText("...")
        task = Task(self.app.engine.analyze_file, self.path,
                    highpass_hz=self.app.filters.highpass_hz(),
                    segment_seconds=float(self.app.settings.get(
                        "timeline_window")),
                    with_progress=True)
        task.signals.progress.connect(self._on_progress)
        task.signals.finished.connect(self._analysis_done)
        task.signals.failed.connect(self._analysis_failed)
        QThreadPool.globalInstance().start(task)

    def _on_progress(self, done, total):
        self.progress.setMaximum(total)
        self.progress.setValue(done)

    def _analysis_done(self, result):
        if Path(result["path"]) != self.path:
            return
        self.result = result
        self.progress.setVisible(False)
        shown = self.render_result()
        cat, conf = shown if shown else ("background", None)
        self.app.history.add(
            "file", cat, conf, result["ranking"][:5], path=result["path"],
            duration=result["duration"],
            filters={"ignore": self.app.filters.groups(),
                     "highpass_hz": result["highpass_hz"]})
        self.app.toast(f"{pretty(cat)}" + (f"  {conf:.0%}" if conf else "")
                       + f"  •  {result['seconds']:.1f} s")
        self.app.history_changed()

    def _analysis_failed(self, msg):
        self.progress.setVisible(False)
        self._clear_result("Analysis failed.")
        self.analyze_btn.setVisible(True)
        QMessageBox.critical(self, "Analysis failed", msg)

    # ---------------------------------------------------------- render
    def _clear_result(self, message):
        self.res_name.setText("")
        self.res_detail.setText(message)
        self.res_other.setText("")
        self.photo.setVisible(False)
        self.analyze_btn.setVisible(False)
        self.tl_card.setVisible(False)
        self._show_actions(False)

    def _load_current(self):
        """The open file's audio, or None if it can no longer be read."""
        try:
            return load_audio_file(self.path)
        except Exception as exc:
            QMessageBox.warning(self, "Cannot read this file", str(exc))
            return None

    def teach(self):
        audio = self._load_current()
        if audio is None:
            return
        hp = self.app.filters.highpass_hz()
        if teach_sound(self, self.app, audio, hp):
            self.analyze()

    def report_wrong(self):
        groups = self.app.filters.groups()
        kept = filter_ranking(self.result["ranking"], groups)[0]
        audio = self._load_current()
        if audio is not None:
            wrong_answer(self, self.app, audio, PANNS_SR,
                         kept[0][0] if kept else "background")

    def _on_filters_changed(self):
        if self.result:
            self.render_result()

    def render_result(self):
        """Draw self.result with the current filters. Returns
        (category, confidence) or None for background only."""
        r = self.result
        groups = self.app.filters.groups()
        kept, _ignored, bg_only = filter_ranking(r["ranking"], groups)
        thr = self.app.threshold()
        self.analyze_btn.setVisible(False)
        self._show_actions(True)
        photo = None

        def others(rows):
            return ", ".join(f"{pretty(c)} {p:.0%}" for c, p in rows
                             if p >= 0.05 and c != UNKNOWN)

        other = ""
        if bg_only or not kept:
            self.res_name.setText("Only background noise")
            self.res_detail.setText("")
            shown = None
        elif kept[0][0] == UNKNOWN:
            guess, gp = kept[1]
            self.res_name.setText("Unknown sound")
            self.res_detail.setText(f"Closest guess: {pretty(guess)} ({gp:.0%})")
            shown = (UNKNOWN, None)
        else:
            cat, conf = kept[0]
            low = conf < thr
            self.res_name.setText(pretty(cat))
            self.res_detail.setText(
                "Matches a sound you taught" if cat.startswith(TAUGHT)
                else f"{'Not sure' if low else 'Sure'}  •  {conf:.0%}")
            other = others(kept[1:3])
            photo = None if low else cat
            shown = (cat, conf)
        self.res_other.setText(f"Also possible: {other}" if other else "")
        has = bool(photo) and config.category_image_path(photo) is not None
        if has:
            self.photo.show_category(photo)
        self.photo.setVisible(has)

        segs = []
        for s in r["timeline"]:
            seg = {"start": s["start"], "end": s["end"], "label": "",
                   "conf": 0.0}
            if s["status"] == "quiet":
                seg["kind"] = "quiet"
            else:
                k, _, bg = filter_ranking(s["ranking"], groups)
                if bg or not k:
                    seg["kind"] = "background"
                elif k[0][0] == UNKNOWN:
                    seg.update(label=UNKNOWN, kind="low")
                else:
                    seg.update(label=k[0][0], conf=k[0][1],
                               kind="low" if k[0][1] < thr else "sound")
            segs.append(seg)
        self.timeline.set_segments(segs, r["duration"])
        self.tl_card.setVisible(len(segs) > 1)
        return shown

    # ---------------------------------------------------------- export
    def _export_path(self, ext, title):
        config.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        default = config.EXPORTS_DIR / f"{Path(self.result['name']).stem}" \
                                       f"_baakhabar.{ext}"
        path, _ = QFileDialog.getSaveFileName(self, title, str(default),
                                              f"*.{ext}")
        return path

    def export_pdf(self):
        if not self.result:
            return
        path = self._export_path("pdf", "Export PDF report")
        if not path:
            return
        r = self.result
        groups = self.app.filters.groups()
        kept, ignored_p, bg_only = filter_ranking(r["ranking"], groups)
        main = ("Only background noise" if bg_only or not kept
                else "Unknown to this application" if kept[0][0] == UNKNOWN
                else f"{pretty(kept[0][0])} ({kept[0][1]:.1%})")
        img = ""
        if kept and not bg_only:
            p = config.category_image_path(kept[0][0])
            if p:
                img = (f'<img src="{QUrl.fromLocalFile(str(p)).toString()}" '
                       f'width="220">')
        rows = "".join(f"<tr><td>{i}</td><td>{pretty(c)}</td>"
                       f"<td align='right'>{p:.1%}</td></tr>"
                       for i, (c, p) in enumerate(
                           [k for k in kept if k[0] != UNKNOWN][:10], 1))
        def heard(s):
            if s["status"] == "quiet":
                return "quiet"
            k, _, bg = filter_ranking(s["ranking"], groups)
            if bg or not k:
                return "background only"
            if k[0][0] == UNKNOWN:
                return "unknown sound"
            return f"{pretty(k[0][0])} ({k[0][1]:.0%})"

        segs = "".join(
            f"<tr><td>{s['start']:.1f}-{s['end']:.1f} s</td>"
            f"<td>{heard(s)}</td></tr>" for s in r["timeline"])
        acc = self.app.headline_text()
        doc = QTextDocument()
        doc.setHtml(f"""
<h1 style="color:#2f6fe4">Baakhabar - Analysis Report</h1>
<p><b>File:</b> {html.escape(r['name'])}<br>
<b>Analysed:</b> {r['analyzed_at']}<br>
<b>Duration:</b> {r['duration']:.2f} s<br>
<b>Ignored background:</b> {html.escape(', '.join(groups) or 'none')}
{f'({ignored_p:.0%})' if groups else ''}<br>
<b>Wind filter:</b> {f"{r['highpass_hz']:g} Hz" if r.get('highpass_hz') else 'off'}</p>
<h2>Result: {html.escape(main)}</h2>
{img}
<p>{html.escape(self.app.reliability_text(kept[0][0])) if kept and not bg_only else ''}</p>
<h3>Top candidates</h3>
<table border="1" cellspacing="0" cellpadding="4">
<tr><th>#</th><th>Category</th><th>Probability</th></tr>{rows}</table>
<h3>Timeline</h3>
<table border="1" cellspacing="0" cellpadding="4">
<tr><th>Time</th><th>Sound</th></tr>{segs}</table>
<p style="color:#66758c"><br>Model: {model_name()} embeddings + Logistic
Regression, 50 ESC-50 categories. {html.escape(acc)}</p>
""")
        # QPdfWriter fails silently, so check the file can be written first
        if not save_file(self, lambda: open(path, "ab").close()):
            return
        writer = QPdfWriter(path)
        writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
        writer.setResolution(110)
        doc.print_(writer)
        self.app.toast("PDF report saved")

    def shutdown(self):
        self.player.stop()
