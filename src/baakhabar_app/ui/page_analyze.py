"""Analyze File page: load, view, play, analyse, filter and export."""

import csv
import html
from pathlib import Path

from PySide6.QtCore import QThreadPool, QUrl, Qt
from PySide6.QtGui import QKeySequence, QPageSize, QPdfWriter, QShortcut, \
    QTextDocument
from PySide6.QtWidgets import (QFileDialog, QGridLayout, QHBoxLayout,
                               QMessageBox, QProgressBar, QPushButton,
                               QScrollArea, QVBoxLayout, QWidget)

from .. import config
from ..config import pretty
from baakhabar_extra import TAUGHT, UNKNOWN
from baakhabar_panns import PANNS_SR, load_audio_file, model_name
from .dialogs import teach_sound, wrong_answer, save_file
from ..engine import file_info, filter_ranking
from ..spectrogram import envelope, mel_spectrogram_db
from .widgets import (AudioPlayer, ConfidenceGauge, DropZone, FilterPanel,
                      PhotoView, SpectrogramView, Task, TimelineBar, TopBars,
                      WaveformView, card, label)

AUDIO_FILTER = "Audio files (*.wav *.mp3 *.flac *.ogg);;All files (*.*)"


def fmt_time(t):
    t = max(0.0, float(t))
    return f"{int(t // 60)}:{t % 60:04.1f}"


def fmt_size(n):
    if n is None:
        return "-"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def load_for_display(path):
    """Runs in a worker: audio at native rate (mono), envelope, mel image."""
    import librosa
    audio, sr = librosa.load(str(path), sr=None, mono=True)
    if audio.size == 0:
        raise ValueError("The file contains no audio.")
    mins, maxs = envelope(audio, 1600)
    s_db, fmax = mel_spectrogram_db(audio, sr)
    info = file_info(path)
    info["duration"] = audio.size / sr
    info["sample_rate"] = info["sample_rate"] or sr
    return {"path": Path(path), "audio": audio, "sr": sr,
            "mins": mins, "maxs": maxs,
            "spec": s_db, "fmax": fmax, "info": info}


class AnalyzePage(QWidget):
    title = "Analyze File"
    subtitle = "Upload a recording, listen to it and identify the sound"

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
        lay.setContentsMargins(26, 22, 26, 26)
        lay.setSpacing(16)

        # row 1: drop zone + file info
        row1 = QHBoxLayout()
        row1.setSpacing(16)
        self.drop = DropZone()
        self.drop.fileDropped.connect(self.open_file)
        self.drop.browseClicked.connect(self.browse)
        row1.addWidget(self.drop, 2)
        info_card, il = card("File information")
        grid = QGridLayout()
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(8)
        self.info = {}
        for i, (key, name) in enumerate([
                ("name", "File"), ("format", "Format"),
                ("duration", "Duration"), ("sample_rate", "Sample rate"),
                ("channels", "Channels"), ("size", "Size")]):
            grid.addWidget(label(name, "Muted"), i // 2, (i % 2) * 2)
            v = label("-")
            v.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.info[key] = v
            grid.addWidget(v, i // 2, (i % 2) * 2 + 1)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        il.addLayout(grid)
        il.addStretch(1)
        row1.addWidget(info_card, 3)
        lay.addLayout(row1)

        # row 2: audio view + player
        audio_card, al = card("Audio")
        self.wave = WaveformView()
        self.wave.seekRequested.connect(self.player.seek)
        self.spec = SpectrogramView()
        al.addWidget(self.wave)
        al.addWidget(self.spec)
        ctl = QHBoxLayout()
        self.play_btn = QPushButton("▶  Play")
        self.play_btn.clicked.connect(self.player.toggle)
        self.stop_btn = QPushButton("■  Stop")
        self.stop_btn.clicked.connect(self.player.stop)
        self.time_lbl = label("0:00.0 / 0:00.0", "Muted")
        for w in (self.play_btn, self.stop_btn):
            w.setEnabled(False)
            ctl.addWidget(w)
        ctl.addSpacing(10)
        ctl.addWidget(self.time_lbl)
        ctl.addStretch(1)
        ctl.addWidget(label("Click the waveform or timeline to jump  •  "
                            "Space = play/pause", "Muted"))
        al.addLayout(ctl)
        lay.addWidget(audio_card)

        # row 3: filters + analyse/export
        lay.addWidget(FilterPanel(self.app.filters, self.app.groups,
                                  "(wind filter: press Analyze again)"))
        act = QHBoxLayout()
        self.analyze_btn = QPushButton("Analyze Audio")
        self.analyze_btn.setObjectName("Primary")
        self.analyze_btn.setMinimumHeight(46)
        self.analyze_btn.setEnabled(False)
        self.analyze_btn.clicked.connect(self.analyze)
        act.addWidget(self.analyze_btn, 3)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        act.addWidget(self.progress, 2)
        self.export_btns = []
        for text, fn in (("Export CSV", self.export_csv),
                         ("Export PDF", self.export_pdf)):
            b = QPushButton(text)
            b.setEnabled(False)
            b.clicked.connect(fn)
            self.export_btns.append(b)
            act.addWidget(b, 1)
        lay.addLayout(act)

        fix = QHBoxLayout()
        self.teach_btn = QPushButton("Teach this sound")
        self.teach_btn.clicked.connect(self.teach)
        self.wrong_btn = QPushButton("Wrong answer?")
        self.wrong_btn.clicked.connect(self.report_wrong)
        for b in (self.teach_btn, self.wrong_btn):
            b.setEnabled(False)
            fix.addWidget(b)
        fix.addStretch(1)
        lay.addLayout(fix)

        # row 4: result + top-5
        self.result_area = QWidget()
        ra = QHBoxLayout(self.result_area)
        ra.setContentsMargins(0, 0, 0, 0)
        ra.setSpacing(16)
        res_card, rl = card("Prediction result")
        top = QHBoxLayout()
        top.setSpacing(18)
        self.photo = PhotoView()
        top.addWidget(self.photo)
        texts = QVBoxLayout()
        self.res_name = label("Waiting for audio", "Big")
        self.res_detail = label("Upload a file and press Analyze Audio.",
                                "Muted", wrap=True)
        self.res_reliab = label("", "Good", wrap=True)
        self.res_ignored = label("", "Muted", wrap=True)
        for w in (self.res_name, self.res_detail, self.res_reliab,
                  self.res_ignored):
            texts.addWidget(w)
        texts.addStretch(1)
        top.addLayout(texts, 1)
        self.gauge = ConfidenceGauge(threshold=self.app.threshold())
        top.addWidget(self.gauge)
        rl.addLayout(top)
        ra.addWidget(res_card, 3)
        bars_card, bl = card("Top 5 candidates")
        self.bars = TopBars(rows=5)
        bl.addWidget(self.bars)
        bl.addStretch(1)
        ra.addWidget(bars_card, 2)
        lay.addWidget(self.result_area)

        # row 5: timeline
        tl_card, tl = card("Timeline (what is heard when)")
        self.timeline = TimelineBar()
        self.timeline.seekRequested.connect(self._timeline_seek)
        tl.addWidget(self.timeline)
        self.tl_note = label("", "Muted", wrap=True)
        tl.addWidget(self.tl_note)
        lay.addWidget(tl_card)
        lay.addStretch(1)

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
        self._clear_result("Loading audio preview...")
        self.analyze_btn.setEnabled(False)
        for b in (self.play_btn, self.stop_btn, *self.export_btns):
            b.setEnabled(False)
        self.info["name"].setText(path.name)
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
        self.info["format"].setText(info["format"] or "-")
        self.info["duration"].setText(f"{info['duration']:.2f} s")
        self.info["sample_rate"].setText(f"{info['sample_rate']} Hz")
        self.info["channels"].setText(
            {1: "Mono", 2: "Stereo"}.get(info["channels"],
                                         str(info["channels"] or "-")))
        self.info["size"].setText(fmt_size(info["size_bytes"]))
        self.wave.set_audio(d["mins"], d["maxs"], info["duration"])
        self.spec.set_spectrogram(d["spec"], info["duration"], d["fmax"])
        self.player.load(d["audio"], d["sr"])
        self.play_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.analyze_btn.setEnabled(True)
        self.analyze_btn.setText("Analyze Audio" if self.app.engine.ready
                                 else "Analyze Audio (model loading...)")
        if saved_result:
            self.result = saved_result
            self.render_result()
        else:
            self._clear_result("Ready. Press Play to listen or Analyze "
                               "Audio to identify the sound.")

    def _display_failed(self, msg):
        self._clear_result("Could not read this file.")
        QMessageBox.critical(self, "Cannot open file", msg)

    # ---------------------------------------------------------- player
    def _space(self):
        if self.play_btn.isEnabled() and self.isVisible():
            self.player.toggle()

    def _on_position(self, t):
        self.wave.set_position(t)
        self.spec.set_position(t)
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
        self.analyze_btn.setEnabled(False)
        self.analyze_btn.setText("Analyzing...")
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self._clear_result("Analyzing...")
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
        self.analyze_btn.setEnabled(True)
        self.analyze_btn.setText("Analyze Again")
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
        self.analyze_btn.setEnabled(True)
        self.analyze_btn.setText("Analyze Audio")
        self._clear_result("Analysis failed.")
        QMessageBox.critical(self, "Analysis failed", msg)

    # ---------------------------------------------------------- render
    def _clear_result(self, message):
        self.res_name.setText("Waiting for audio" if self.path is None
                              else "—")
        self.res_detail.setText(message)
        self.res_reliab.setText("")
        self.res_ignored.setText("")
        self.photo.clear_photo()
        self.gauge.set_value(None)
        self.bars.set_items([])
        self.timeline.set_segments([], 1)
        self.tl_note.setText("")
        for b in (*self.export_btns, self.teach_btn, self.wrong_btn):
            b.setEnabled(False)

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
        kept, ignored_p, bg_only = filter_ranking(r["ranking"], groups)
        thr = self.app.threshold()
        ign_txt = (f"Ignored background ({', '.join(groups)}): "
                   f"{ignored_p:.0%}" if groups and ignored_p >= 0.01 else "")
        hp_txt = (f"  •  wind filter {r['highpass_hz']:g} Hz"
                  if r.get("highpass_hz") else "")
        self.res_ignored.setText(ign_txt)
        for b in (*self.export_btns, self.teach_btn, self.wrong_btn):
            b.setEnabled(True)

        if bg_only or not kept:
            self.res_name.setText("Only background noise")
            self.res_detail.setText("No other sound was found." + hp_txt)
            self.res_reliab.setText("")
            self.photo.clear_photo("background")
            self.gauge.set_value(None)
            self.bars.set_items(kept[:5])
            shown = None
        elif kept[0][0] == UNKNOWN:
            guess, gp = kept[1]
            self.res_name.setText("Unknown sound")
            self.res_detail.setText(
                "This sound is unknown to this application."
                + f"  Closest guess: {pretty(guess)} ({gp:.0%})." + hp_txt)
            self.res_reliab.setText("")
            self.photo.show_unknown()
            self.gauge.set_value(None)
            self.bars.set_items(kept[1:6])
            shown = (UNKNOWN, None)
        else:
            cat, conf = kept[0]
            low = conf < thr
            self.res_name.setText(pretty(cat) + ("  ?" if low else ""))
            self.res_detail.setText(
                ("Low confidence - the sound may be something else."
                 if low else "Identified with good confidence.")
                + f"  •  analysed in {r['seconds']:.1f} s" + hp_txt)
            self.res_reliab.setText(self.app.reliability_text(cat))
            self.photo.show_unknown() if low else self.photo.show_category(cat)
            taught = cat.startswith(TAUGHT)
            if taught:
                self.res_detail.setText("Matches a sound you taught." + hp_txt)
            self.gauge.set_value(None if taught else conf)
            self.bars.set_items(kept[:5])
            shown = (cat, conf)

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
        names = []
        for s in segs:
            if s["kind"] == "sound" and s["label"] not in names:
                names.append(s["label"])
        self.tl_note.setText(
            f"{len(segs)} segment(s) of {r['segment_seconds']:g} s. "
            + ("Sounds found: " + ", ".join(pretty(n) for n in names)
               if names else "No confident sound in individual segments.")
            + "  Faded = low confidence, grey = quiet/background.")
        return shown

    # ---------------------------------------------------------- export
    def _export_path(self, ext, title):
        config.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        default = config.EXPORTS_DIR / f"{Path(self.result['name']).stem}" \
                                       f"_baakhabar.{ext}"
        path, _ = QFileDialog.getSaveFileName(self, title, str(default),
                                              f"*.{ext}")
        return path

    def export_csv(self):
        if not self.result:
            return
        path = self._export_path("csv", "Export result as CSV")
        if not path:
            return
        r = self.result

        def write():
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["file", r["path"]])
                w.writerow(["analyzed_at", r["analyzed_at"]])
                w.writerow(["duration_s", f"{r['duration']:.2f}"])
                w.writerow(["ignored_groups", ";".join(self.app.filters.groups())])
                w.writerow(["wind_filter_hz", r.get("highpass_hz") or ""])
                w.writerow([])
                w.writerow(["rank", "category", "probability"])
                for i, (c, p) in enumerate(r["ranking"], 1):
                    w.writerow([i, c, f"{p:.6f}"])
                w.writerow([])
                w.writerow(["segment_start_s", "segment_end_s", "status",
                            "top1", "p1", "top2", "p2", "top3", "p3"])
                for s in r["timeline"]:
                    flat = [v for c, p in s["ranking"][:3] for v in (c, f"{p:.4f}")]
                    w.writerow([f"{s['start']:.2f}", f"{s['end']:.2f}",
                                s["status"], *flat])

        if save_file(self, write):
            self.app.toast("CSV saved")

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
