"""Standalone or embedded PySide6 TaoMate-RefVSR tool for FrameVision."""
from pathlib import Path
import importlib.util
import json
import os
import subprocess
import sys
from PySide6.QtCore import QProcess, QProcessEnvironment, QUrl, Qt
from PySide6.QtGui import QDesktopServices, QTextCursor
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QFormLayout, QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox, QLabel,
    QPushButton, QListWidget, QFileDialog, QMessageBox, QPlainTextEdit, QTabWidget,
    QScrollArea, QAbstractSpinBox, QProgressBar, QDialog, QDialogButtonBox, QAbstractItemView)
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fv_taomate_runtime", ROOT/"runtime/fv_tela/taomate.py")
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)
_refs_spec = importlib.util.spec_from_file_location("fv_taomate_refs", ROOT/"runtime/fv_tela/taomate_refs.py")
ref_tools = importlib.util.module_from_spec(_refs_spec)
_refs_spec.loader.exec_module(ref_tools)
SETTINGS = ROOT/"presets/setsave/taomate_settings.json"

class NoWheelCombo(QComboBox):
    def wheelEvent(self, e):
        e.ignore()
class NoWheelSpin(QSpinBox):
    def wheelEvent(self, e):
        e.ignore()
class NoWheelDouble(QDoubleSpinBox):
    def wheelEvent(self, e):
        e.ignore()

class TaoMateWindow(QMainWindow):
    def __init__(self, parent=None, embedded=False):
        super().__init__(parent)
        self._embedded = bool(embedded)
        if self._embedded:
            self.setWindowFlags(Qt.WindowType.Widget)
            self.setProperty("_fv_skip_restore", True)
            self.setProperty("_fv_skip_snapshot", True)
        self.setWindowTitle("FrameVision — TaoMate-RefVSR")
        self.proc = None
        self.jobs = []
        self.current = None
        self.cancelled = False
        self.logfile = None
        self.last_output = ""
        try:
            self.saved = json.loads(SETTINGS.read_text(encoding="utf-8"))
            if not isinstance(self.saved, dict):
                self.saved = {}
        except (OSError, ValueError):
            self.saved = {}
        root = QWidget(); self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        if self._embedded:
            layout.setContentsMargins(4,4,4,4)
        header = QLabel("TaoMate-RefVSR  •  Reference-guided video upscaling")
        header.setStyleSheet("font-size: 20px; font-weight: 600;")
        layout.addWidget(header)
        self.tabs = QTabWidget(); layout.addWidget(self.tabs, 1)
        main = QWidget(); main_layout = QVBoxLayout(main)
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        scroll.setWidget(main); self.tabs.addTab(scroll, "Upscale")
        intro = QLabel("Restore details using an existing video and optional high-resolution reference images. "
                       "Use a short 480p clip first; memory requirements grow with duration.")
        intro.setWordWrap(True); main_layout.addWidget(intro)
        form = QFormLayout(); main_layout.addLayout(form)
        self.input = QLineEdit(self.saved.get("input", "")); self.input.setReadOnly(True)
        self.inputs = [p for p in self.saved.get("inputs", [self.input.text()]) if p and Path(p).is_file()]
        if len(self.inputs)>1: self.input.setText(f"{len(self.inputs)} videos selected — {Path(self.inputs[0]).name}, …")
        form.addRow("Source video(s)", self.path_row(self.input, "Browse…", self.pick_videos))
        self.output = QLineEdit(self.saved.get("output", str(t.OUTPUT)))
        form.addRow("Output folder", self.path_row(self.output, "Browse…", self.pick_output))
        self.checkpoint = NoWheelCombo(); self.checkpoint.setEditable(True)
        self.checkpoint.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.checkpoint.setMinimumContentsLength(16)
        try:
            self.checkpoint.addItems([str(p) for p in t.checkpoints()])
        except Exception:
            pass
        if self.saved.get("checkpoint"):
            self.checkpoint.setCurrentText(self.saved["checkpoint"])
        form.addRow("H3 video checkpoint", self.path_row(self.checkpoint, "Browse…", self.pick_checkpoint))
        # A new settings key deliberately migrates old hard-coded INT8 selections to Auto.
        self.quant = self.combo(["auto", *t.QUANTS], "quant_mode", "auto")
        form.addRow("DiT precision", self.quant)
        self.quant.setToolTip("Auto uses the same checkpoint classification as GrizzlyMax. Select a precision manually for renamed/custom checkpoints.")
        self.checkpoint_hint = QLabel()
        self.checkpoint_hint.setWordWrap(True)
        form.addRow(self.checkpoint_hint)
        self.checkpoint.currentTextChanged.connect(self.update_checkpoint_hint)
        self.quant.currentTextChanged.connect(self.update_checkpoint_hint)
        self.update_checkpoint_hint()
        self.references = QListWidget()
        saved_refs = self.saved.get("references", []) or []
        saved_mods = self.saved.get("refmods", []) or []
        self.references.addItems([str(p) for p in (saved_refs + saved_mods) if Path(p).is_file()][:4])
        self.references.setMinimumHeight(120)
        self.references.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        main_layout.addWidget(QLabel("References (optional, up to 4)"))
        main_layout.addWidget(self.references)
        row = QHBoxLayout(); main_layout.addLayout(row)
        self.button(row, "Add images…", self.pick_refs)
        self.button(row, "Add RefPacks…", self.pick_refpacks).setToolTip(
            "Extract stored visual pixels from native FrameVision RefPacks or bundle JSONs. Choose the images to use. Original packs are unchanged.")
        self.button(row, "Add RefMods…", self.pick_refmods).setToolTip(
            "Experimental: pass saved visual H3 RefMods directly to Tela using --refmod. No voice RefMods or mixing with reference images.")
        row = QHBoxLayout(); main_layout.addLayout(row)
        self.button(row, "Remove selected", self.remove_refs)
        self.button(row, "Move up", lambda: self.move_ref(-1))
        self.button(row, "Move down", lambda: self.move_ref(1))
        self.button(row, "Clear", self.references.clear)
        row.addStretch()
        note = QLabel("RefPacks use their saved image pixels. RefMods use pre-encoded latents (experimental). Choose images/RefPacks OR RefMods.")
        note.setWordWrap(True); main_layout.addWidget(note)
        main_layout.addWidget(QLabel("Prompt"))
        self.prompt = QPlainTextEdit(self.saved.get("prompt", "Restore fine details while preserving the original subjects, motion, composition and lighting."))
        self.prompt.setMaximumHeight(110); main_layout.addWidget(self.prompt)
        advanced = QWidget(); af = QFormLayout(advanced)
        self.size = NoWheelCombo(); self.size.setEditable(True)
        self.size.addItems(["2x", "1920x1080", "2048x1152", "1152x2048", "1080x1920"])
        self.size.setCurrentText(self.saved.get("size", "2x")); af.addRow("Output resolution", self.size)
        self.size.setToolTip("2x doubles both dimensions. Custom dimensions must preserve the input aspect ratio.")
        self.steps = NoWheelSpin(); self.steps.setRange(1,2); self.steps.setValue(int(self.saved.get("steps",2))); af.addRow("Steps", self.steps)
        self.denoise = NoWheelDouble(); self.denoise.setRange(.01,1); self.denoise.setSingleStep(.05); self.denoise.setValue(float(self.saved.get("denoise",.5))); af.addRow("Denoise strength",self.denoise)
        self.denoise.setToolTip("0.5 is the official default. Higher values allow stronger changes to details.")
        self.budget = self.combo(["auto","6gb","8gb","12gb","16gb","20gb","24gb"],"budget","12gb"); af.addRow("VRAM budget",self.budget)
        self.budget.setToolTip("12 GB is a tested configuration in the developer benchmark; smaller budgets are experimental.")
        self.text_quant = self.combo(["auto","int8","int4"],"text_quant","auto"); af.addRow("Text encoder",self.text_quant)
        self.seed = NoWheelSpin(); self.seed.setRange(-1,2147483647); self.seed.setValue(int(self.saved.get("seed",-1))); self.seed.setSpecialValueText("Random"); af.addRow("Seed",self.seed)
        self.spark = QCheckBox("Enable Spark acceleration"); self.spark.setChecked(self.saved.get("spark",True)); af.addRow(self.spark)
        advscroll=QScrollArea(); advscroll.setWidgetResizable(True); advscroll.setWidget(advanced); advscroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.tabs.addTab(advscroll,"Advanced")
        main_layout.addStretch(1)

        preview = QWidget(); pl=QVBoxLayout(preview)
        self.player = None
        try:
            from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
            from PySide6.QtMultimediaWidgets import QVideoWidget
            self.player=QMediaPlayer(self); self.audio=QAudioOutput(self); self.player.setAudioOutput(self.audio)
            video=QVideoWidget(); self.player.setVideoOutput(video); pl.addWidget(video,1)
            pvrow=QHBoxLayout(); pl.addLayout(pvrow)
            self.button(pvrow,"Play", self.player.play); self.button(pvrow,"Pause",self.player.pause); self.button(pvrow,"Stop",self.player.stop)
        except ImportError:
            pl.addWidget(QLabel("Qt Multimedia unavailable. Use Open video to preview externally."))
        pr=QHBoxLayout(); pl.addLayout(pr)
        self.button(pr,"Preview input",lambda:self.preview(self.inputs[0] if self.inputs else ""))
        self.button(pr,"Preview result",lambda:self.preview(self.last_output))
        self.button(pr,"Open result externally",lambda:self.open_file(self.last_output))
        self.tabs.addTab(preview,"Preview")
        self.log=QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(4000); self.tabs.addTab(self.log,"Log")
        self.status=QLabel("Ready — Tela v0.5.24+ required"); layout.addWidget(self.status)
        self.progress=QProgressBar(); self.progress.setRange(0,1); self.progress.setValue(0); layout.addWidget(self.progress)
        controls=QHBoxLayout(); layout.addLayout(controls)
        self.validate_btn=self.button(controls,"Validate",self.validate)
        self.run_btn=self.button(controls,"Upscale",self.run)
        self.queue_btn=self.button(controls,"Add to queue",self.queue)
        self.queue_btn.setToolTip("Generic command queue; worker compatibility must be verified with a short clip.")
        self.stop_btn=self.button(controls,"Cancel",self.cancel); self.stop_btn.setEnabled(False)
        self.button(controls,"Output folder",self.open_output)
        self.button(controls,"Save settings",self.save_settings)

    def combo(self, values, key, default):
        c=NoWheelCombo(); c.addItems(values); c.setCurrentText(self.saved.get(key,default)); return c
    def button(self, row, text, slot):
        b=QPushButton(text); b.clicked.connect(slot); row.addWidget(b); return b
    def path_row(self, field, title, slot):
        w=QWidget(); l=QHBoxLayout(w); l.setContentsMargins(0,0,0,0); l.addWidget(field,1); self.button(l,title,slot); return w
    def pick_videos(self):
        files,_=QFileDialog.getOpenFileNames(self,"Choose video(s)",self.saved.get("input_dir",""),"Videos (*.mp4 *.mov *.mkv *.avi *.webm *.m4v)")
        if files:
            self.inputs=files; self.input.setText(files[0] if len(files)==1 else f"{len(files)} videos selected — {Path(files[0]).name}, …")
            self.saved["input_dir"]=str(Path(files[0]).parent)
    def _ref_paths(self):
        return [self.references.item(i).text() for i in range(self.references.count())]

    def _reference_slots(self, mods=False):
        paths = self._ref_paths()
        if any((Path(p).suffix.lower() == ".safetensors") != mods for p in paths):
            self.error("Clear the current references before switching between images/RefPacks and RefMods.")
            return 0
        remaining = 4 - len(paths)
        if remaining <= 0:
            self.error("Four reference slots are already in use. Remove a reference first.")
        return max(0, remaining)

    def pick_refs(self):
        slots = self._reference_slots()
        if not slots: return
        files,_=QFileDialog.getOpenFileNames(self,"Choose reference images",self.saved.get("refs_dir",""),"Images (*.png *.jpg *.jpeg *.webp *.bmp *.tiff *.tif)")
        current=set(self._ref_paths())
        new = [p for p in dict.fromkeys(files) if p not in current]
        if len(new)>slots:
            self.error(f"Choose at most {slots} more reference image(s)."); return
        self.references.addItems(new)
        if files: self.saved["refs_dir"]=str(Path(files[0]).parent)

    def pick_refpacks(self):
        slots = self._reference_slots()
        if not slots: return
        files,_ = QFileDialog.getOpenFileNames(self, "Choose native RefPacks or bundles",
                    self.saved.get("refpacks_dir", str(ref_tools.PACK_LIBRARY)),
                    "Native RefPacks (*.safetensors *.json)")
        if not files: return
        self.saved["refpacks_dir"] = str(Path(files[0]).parent)
        try:
            entries, skipped = ref_tools.pack_entries(files)
            if not entries:
                raise ValueError("No still-image references found. TaoMate requires visual image packs; motion and audio packs are not used.")
            dlg = QDialog(self); dlg.setWindowTitle("Choose RefPack images"); dlg.resize(650, 400)
            layout = QVBoxLayout(dlg)
            info = QLabel(f"Select up to {slots} image(s). The selected images will be extracted from the original RefPack without modifying it.")
            info.setWordWrap(True); layout.addWidget(info)
            if skipped:
                note = QLabel("Skipped non-image entries: " + ", ".join(skipped)); note.setWordWrap(True); layout.addWidget(note)
            choices = QListWidget()
            choices.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
            choices.addItems([entry["label"] for entry in entries])
            layout.addWidget(choices, 1)
            for i in range(min(slots, len(entries))):
                choices.item(i).setSelected(True)
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
            def accept():
                if not 1 <= len(choices.selectedItems()) <= slots:
                    QMessageBox.warning(dlg, "RefPack images", f"Select between one and {slots} images.")
                    return
                dlg.accept()
            buttons.accepted.connect(accept); buttons.rejected.connect(dlg.reject); layout.addWidget(buttons)
            if dlg.exec() != QDialog.DialogCode.Accepted: return
            selected = [entries[i] for i in range(len(entries)) if choices.item(i).isSelected()]
            paths = [str(ref_tools.extract_image(entry)) for entry in selected]
            current = set(self._ref_paths())
            self.references.addItems([p for p in dict.fromkeys(paths) if p not in current])
            self.status.setText("RefPack images loaded — ready to validate or upscale.")
        except Exception as exc:
            self.error(exc)

    def pick_refmods(self):
        slots = self._reference_slots(mods=True)
        if not slots: return
        files,_ = QFileDialog.getOpenFileNames(self, "Choose experimental visual H3 RefMods",
                    self.saved.get("refmods_dir", str(ref_tools.MOD_LIBRARY)),
                    "H3 RefMods (*.safetensors)")
        if not files: return
        self.saved["refmods_dir"] = str(Path(files[0]).parent)
        try:
            current = set(self._ref_paths())
            paths = [str(ref_tools.visual_refmod(p)) for p in dict.fromkeys(files)]
            paths = [p for p in paths if p not in current]
            if len(paths) > slots:
                raise ValueError(f"Choose at most {slots} more RefMod(s).")
            self.references.addItems(paths)
            self.status.setText("Experimental RefMods loaded — Tela compatibility is checked at render time.")
        except Exception as exc:
            self.error(exc)

    def remove_refs(self):
        for item in self.references.selectedItems(): self.references.takeItem(self.references.row(item))

    def move_ref(self, direction):
        row = self.references.currentRow()
        new = row + direction
        if row >= 0 and 0 <= new < self.references.count():
            item = self.references.takeItem(row)
            self.references.insertItem(new, item); self.references.setCurrentRow(new)

    def pick_output(self):
        p=QFileDialog.getExistingDirectory(self,"Output folder",self.output.text())
        if p: self.output.setText(p)
    def update_checkpoint_hint(self, *_):
        name = self.checkpoint.currentText().strip()
        if not name:
            self.checkpoint_hint.setText("Select a MiniMax H3 video checkpoint.")
            return
        try:
            precision = t.resolve_quant(Path(name), self.quant.currentText())
            self.checkpoint_hint.setText(f"DiT: {precision} • Actual TaoMate compatibility is checked by Tela at render time.")
        except Exception as exc:
            self.checkpoint_hint.setText(str(exc))
    def pick_checkpoint(self):
        p,_=QFileDialog.getOpenFileName(self,"Select MiniMax H3 video checkpoint",str(Path(self.checkpoint.currentText()).parent),"Safetensors (*.safetensors)")
        if p: self.checkpoint.setCurrentText(p)
    def settings(self):
        return {**self.saved,"input":self.inputs[0] if len(self.inputs)==1 else "",
                "inputs":self.inputs, "output":self.output.text().strip(),"checkpoint":self.checkpoint.currentText().strip(),
                "quant":self.quant.currentText(), "quant_mode":self.quant.currentText(),
                "references":[p for p in self._ref_paths() if Path(p).suffix.lower() != ".safetensors"],
                "refmods":[p for p in self._ref_paths() if Path(p).suffix.lower() == ".safetensors"],
                "prompt":self.prompt.toPlainText(),"size":self.size.currentText().strip(),
                "steps":self.steps.value(),"denoise":self.denoise.value(),"seed":self.seed.value(),
                "budget":self.budget.currentText(),"text_quant":self.text_quant.currentText(),"spark":self.spark.isChecked()}
    def save_settings(self):
        try:
            SETTINGS.parent.mkdir(parents=True,exist_ok=True)
            tmp=SETTINGS.with_suffix(".tmp"); tmp.write_text(json.dumps(self.settings(),indent=2),encoding="utf-8"); os.replace(tmp,SETTINGS)
            self.status.setText("Settings saved.")
        except OSError as exc: self.error(exc)
    def error(self, exc):
        QMessageBox.warning(self,"TaoMate-RefVSR",str(exc))
    def planned(self):
        if not self.inputs: raise ValueError("Select one or more videos.")
        s=self.settings()
        if not s["output"]: raise ValueError("Select an output folder.")
        return [t.build(p,s) for p in dict.fromkeys(self.inputs)]
    def validate(self):
        try:
            jobs=self.planned()
            j=jobs[0]
            self.status.setText(f"Validated {len(jobs)} video(s) — first output {j['width']} × {j['height']}, DiT {j['dit_quant']}. No inference run.")
            self.write_log("\nValidated command: " + subprocess.list2cmdline(j["cmd"]) + "\n")
        except Exception as exc: self.error(exc)
    def queue(self):
        try:
            jobs=self.planned()
            if len(jobs)>1 and QMessageBox.question(self,"Batch references","Apply the same references and prompt to all selected videos?")!=QMessageBox.StandardButton.Yes: return
            try: from helpers import queue_adapter as qa
            except ImportError: import queue_adapter as qa
            enqueue=getattr(qa,"enqueue_external",None)
            if not callable(enqueue): raise RuntimeError("Generic FrameVision queue adapter unavailable. Use Upscale for a direct run.")
            self.save_settings()
            added=0
            for j in jobs:
                try:
                    if not enqueue(j):
                        raise RuntimeError("FrameVision did not accept the TaoMate job.")
                    added+=1
                except Exception as exc:
                    raise RuntimeError(f"Queued {added}/{len(jobs)} jobs before error: {exc}") from exc
            self.status.setText(f"Submitted {added} TaoMate job(s) to FrameVision queue.")
        except Exception as exc: self.error(exc)
    def set_busy(self, busy):
        for b in (self.run_btn,self.queue_btn,self.validate_btn): b.setEnabled(not busy)
        self.stop_btn.setEnabled(busy)
    def run(self):
        if self.proc: return
        try:
            jobs=self.planned()
            if len(jobs)>1 and QMessageBox.question(self,"Batch references","Apply the same references and prompt to all selected videos?")!=QMessageBox.StandardButton.Yes: return
            if self.player: self.player.stop()
            self.save_settings(); self.jobs=jobs; self.cancelled=False; self.set_busy(True)
            self.progress.setRange(0,len(jobs)); self.progress.setValue(0)
            self.tabs.setCurrentWidget(self.log); self.next_job()
        except Exception as exc: self.set_busy(False); self.error(exc)
    def next_job(self):
        if self.cancelled or not self.jobs:
            self.set_busy(False)
            self.status.setText("Cancelled." if self.cancelled else "Finished. Use Preview result to review.")
            return
        self.current=self.jobs.pop(0)
        j=self.current
        logs=ROOT/"logs"; logs.mkdir(parents=True,exist_ok=True); self.logfile=logs/(Path(j["output"]).stem+".log")
        self.write_log("\nRUN: "+subprocess.list2cmdline(j["cmd"])+"\n")
        p=QProcess(self); self.proc=p; p.setWorkingDirectory(j["cwd"])
        env=QProcessEnvironment.systemEnvironment()
        for k,v in j["env"].items(): env.insert(k,str(v))
        p.setProcessEnvironment(env); p.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        p.readyReadStandardOutput.connect(self.drain); p.finished.connect(self.finished)
        p.errorOccurred.connect(self.process_error)
        self.status.setText("Upscaling: "+Path(j["input"]).name)
        p.start(j["cmd"][0],j["cmd"][1:])
    def write_log(self, msg):
        self.log.moveCursor(QTextCursor.MoveOperation.End); self.log.insertPlainText(msg); self.log.ensureCursorVisible()
        if self.logfile:
            try:
                with self.logfile.open("a",encoding="utf-8") as f: f.write(msg)
            except OSError: pass
    def drain(self):
        if self.proc: self.write_log(bytes(self.proc.readAllStandardOutput()).decode("utf-8","replace"))
    def process_error(self, error):
        if error==QProcess.ProcessError.FailedToStart and self.proc:
            self.write_log(self.proc.errorString()+"\n"); self.proc.deleteLater(); self.proc=None
            self.jobs=[]; self.set_busy(False); self.status.setText("Could not start Tela — see Log.")
    def finished(self, code, status):
        self.drain()
        if self.proc: self.proc.deleteLater()
        self.proc=None
        self.write_log(f"\nExit code {code}\n")
        out=Path(self.current["output"])
        if self.cancelled:
            self.jobs=[]; self.next_job(); return
        if code!=0 or status!=QProcess.ExitStatus.NormalExit or not out.is_file() or out.stat().st_size==0:
            self.jobs=[]; self.set_busy(False); self.status.setText("Render failed — see Log. Batch stopped."); return
        self.last_output=str(out); self.progress.setValue(self.progress.value()+1)
        try: self.next_job()
        except Exception as exc:
            self.jobs=[]; self.set_busy(False); self.error(exc)
    def cancel(self):
        self.cancelled=True; self.jobs=[]
        if self.proc: self.proc.kill()
    def preview(self,path):
        if not path or not Path(path).is_file(): self.error("Video not available yet."); return
        if not self.player: self.open_file(path); return
        self.player.setSource(QUrl.fromLocalFile(path)); self.tabs.setCurrentIndex(2); self.player.play()
    def open_file(self,path):
        if path and Path(path).is_file(): QDesktopServices.openUrl(QUrl.fromLocalFile(path))
        else: self.error("Video not available yet.")
    def open_output(self):
        p=Path(self.output.text())
        try: p.mkdir(parents=True,exist_ok=True); QDesktopServices.openUrl(QUrl.fromLocalFile(str(p.resolve())))
        except OSError as exc:self.error(exc)
    def hideEvent(self, event):
        # The host caches the tool when other Video tools are selected.
        # Stop hidden playback, but let any active batch continue.
        if self._embedded and getattr(self, "player", None):
            self.player.stop()
        super().hideEvent(event)

    def closeEvent(self,event):
        if self.proc:
            if not self._embedded:
                self.error("Cancel or finish the active render before closing."); event.ignore(); return
            # The embedded tool is closed by the host during application shutdown.
            # Do not display a modal dialog or start another item during shutdown.
            process = self.proc
            self.cancel()
            if process.state() != QProcess.ProcessState.NotRunning:
                process.waitForFinished(2000)
        if self.player: self.player.stop()
        self.save_settings(); super().closeEvent(event)

def main():
    app=QApplication(sys.argv); w=TaoMateWindow(); w.showMaximized(); return app.exec()
if __name__=="__main__":
    raise SystemExit(main())
