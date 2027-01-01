# -*- coding: utf-8 -*-
"""FrameVision MiniCPM-o 5.5 local GGUF assistant (standard llama.cpp).
Retains the embeddable widget/factory used by the former AWQ helper.
"""
from __future__ import annotations
import base64, json, os, re, socket, sys, time
from pathlib import Path
from PySide6 import QtCore, QtGui, QtWidgets, QtNetwork
try:
    from PySide6 import QtMultimedia
except ImportError:
    QtMultimedia=None
try:
    from PySide6 import QtTextToSpeech
except ImportError:
    QtTextToSpeech=None

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"runtime"))
from fv_minicpm_cpp import *

class NoWheelCombo(QtWidgets.QComboBox):
    def wheelEvent(self,e): e.ignore()
class NoWheelSpin(QtWidgets.QSpinBox):
    def wheelEvent(self,e): e.ignore()
class NoWheelDouble(QtWidgets.QDoubleSpinBox):
    def wheelEvent(self,e): e.ignore()

def combo(items):
    w=NoWheelCombo()
    for title,value in items:w.addItem(title,value)
    return w

def select(w,value):
    i=w.findData(value)
    if i>=0:w.setCurrentIndex(i)

def spin(value,low,high,step=1):
    w=NoWheelSpin();w.setRange(low,high);w.setSingleStep(step);w.setValue(value);return w

def device_key(dev):return bytes(dev.id()).hex()
def open_folder(path):
    path.mkdir(parents=True,exist_ok=True)
    QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))

class SettingsDialog(QtWidgets.QDialog):
    def __init__(self,parent,cfg):
        super().__init__(parent);self.setWindowTitle("MiniCPM-o · llama.cpp settings");self.resize(570,520)
        outer=QtWidgets.QVBoxLayout(self)
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True)
        host=QtWidgets.QWidget();scroll.setWidget(host);outer.addWidget(scroll)
        form=QtWidgets.QFormLayout(host)
        self.gpu=spin(cfg["gpu_layers"],-1,999)
        self.gpu.setSpecialValueText("Auto fit")
        self.ctx=spin(cfg["context"],1024,32768,1024)
        self.proj=QtWidgets.QCheckBox("Offload vision projector to GPU");self.proj.setChecked(cfg["projector_gpu"])
        self.camera=combo([("System default","")]+[(x.description(),device_key(x)) for x in (QtMultimedia.QMediaDevices.videoInputs() if QtMultimedia else [])])
        select(self.camera,cfg["camera"])
        self.screen=combo([("Primary screen","")]+[(s.name(),s.name()) for s in QtGui.QGuiApplication.screens()])
        select(self.screen,cfg["screen"])
        self.interval=NoWheelDouble();self.interval.setRange(.5,30);self.interval.setSingleStep(.5);self.interval.setSuffix(" s");self.interval.setValue(cfg["interval"])
        self.res=spin(cfg["image_size"],256,1024,128)
        self.cool=spin(cfg["cooldown"],0,120);self.cool.setSuffix(" s")
        self.system=QtWidgets.QPlainTextEdit(str(cfg["system"]));self.system.setMinimumHeight(100)
        form.addRow("GPU layers (-1 = auto)",self.gpu);form.addRow("Context tokens",self.ctx);form.addRow(self.proj)
        form.addRow("Camera",self.camera);form.addRow("Screen",self.screen)
        form.addRow("Monitoring interval",self.interval);form.addRow("Frame longest edge",self.res)
        form.addRow("Alert cooldown",self.cool);form.addRow("Assistant instructions",self.system)
        hint=QtWidgets.QLabel("Q4 may need CPU offloading on 24 GB GPUs. Reduce GPU layers or disable projector offloading if loading fails.")
        hint.setWordWrap(True);form.addRow(hint)
        buttons=QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Save|QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept);buttons.rejected.connect(self.reject);outer.addWidget(buttons)
    def values(self):
        return dict(gpu_layers=self.gpu.value(),context=self.ctx.value(),projector_gpu=self.proj.isChecked(),
                    camera=self.camera.currentData(),screen=self.screen.currentData(),interval=self.interval.value(),
                    image_size=self.res.value(),cooldown=self.cool.value(),system=self.system.toPlainText().strip())

class MiniCPMWidget(QtWidgets.QWidget):
    """Same public entry point as the previous helper; no other FrameVision files needed."""
    speechRequested=QtCore.Signal(str) # optional hook for the existing FrameVision TTS integration
    def __init__(self,parent=None,fv_root=None):
        super().__init__(parent)
        self.p=paths(fv_root or ROOT);self.cfg=load_settings(self.p)
        self.proc=None;self.installer=None;self.ready=False;self.port=None
        self.health_reply=None;self.reply=None;self.reply_kind="";self.history=[]
        self.camera=None;self.capture=None;self.vsink=None;self.frame=QtGui.QImage()
        self.source=None;self.watch=False;self.event_active=False;self.last_alert=0.;self.last_poll=0.
        self.tts=None;self.install_log_path=None;self.started=0.;self.logpath=None;self._closing=False
        self.install_committing=False;self.install_line_tail=""
        self.net=QtNetwork.QNetworkAccessManager(self)
        # Force localhost requests to stay local even when a system proxy is configured.
        self.net.setProxy(QtNetwork.QNetworkProxy(QtNetwork.QNetworkProxy.ProxyType.NoProxy))
        self.health=QtCore.QTimer(self);self.health.setInterval(500);self.health.timeout.connect(self.poll_health)
        self.tick=QtCore.QTimer(self);self.tick.setInterval(200);self.tick.timeout.connect(self.on_tick)
        self._ui();self.refresh()
        app=QtWidgets.QApplication.instance()
        if app:app.aboutToQuit.connect(self.shutdown)

    def _ui(self):
        outer=QtWidgets.QVBoxLayout(self);outer.setContentsMargins(8,8,8,8)
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        host=QtWidgets.QWidget();scroll.setWidget(host);outer.addWidget(scroll,1)
        lay=QtWidgets.QVBoxLayout(host)
        row=QtWidgets.QHBoxLayout()
        self.quant=combo([(f"{q} · {size}",q) for q,(_,size) in QUANTS.items()]);select(self.quant,self.cfg["quant"])
        self.install_btn=QtWidgets.QPushButton("Download / verify");self.install_btn.clicked.connect(self.install)
        self.model_btn=QtWidgets.QPushButton("Load model");self.model_btn.clicked.connect(self.toggle_model)
        self.settings_btn=QtWidgets.QPushButton("Settings…");self.settings_btn.clicked.connect(self.settings)
        self.logs_btn=QtWidgets.QPushButton("Logs");self.logs_btn.clicked.connect(lambda:open_folder(self.p["logs"]))
        self.models_btn=QtWidgets.QPushButton("Models");self.models_btn.clicked.connect(lambda:open_folder(self.p["models"]))
        for w in (self.quant,self.install_btn,self.model_btn,self.settings_btn,self.logs_btn,self.models_btn):row.addWidget(w)
        lay.addLayout(row)
        self.status=QtWidgets.QLabel();self.status.setWordWrap(True);lay.addWidget(self.status)
        sources=QtWidgets.QHBoxLayout()
        self.mode_combo=combo(([("Camera","camera")] if QtMultimedia else [])+[("Screen","screen")])
        self.source_btn=QtWidgets.QPushButton("Start viewing");self.source_btn.clicked.connect(self.toggle_source)
        self.watch_btn=QtWidgets.QPushButton("Start monitoring");self.watch_btn.clicked.connect(self.toggle_watch)
        self.voice=QtWidgets.QCheckBox("Speak replies (system voice)");self.voice.setChecked(bool(self.cfg["voice"]) and QtTextToSpeech is not None)
        self.voice.setEnabled(QtTextToSpeech is not None);self.voice.toggled.connect(self.voice_changed)
        if QtTextToSpeech is None:self.voice.setToolTip("Qt text-to-speech is not available in this FrameVision build.")
        sources.addWidget(self.mode_combo);sources.addWidget(self.source_btn);sources.addWidget(self.watch_btn);sources.addWidget(self.voice);sources.addStretch()
        lay.addLayout(sources)
        self.rule=QtWidgets.QLineEdit(str(self.cfg["watch_rule"]));self.rule.setPlaceholderText("Watch condition: e.g. tell me when I hold up exactly two fingers")
        self.rule.editingFinished.connect(self.save_rule);lay.addWidget(self.rule)
        split=QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        preview_box=QtWidgets.QWidget();v=QtWidgets.QVBoxLayout(preview_box);v.setContentsMargins(0,0,0,0)
        self.preview=QtWidgets.QLabel("Camera and screen sharing are off");self.preview.setMinimumSize(220,180)
        self.preview.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter);self.preview.setWordWrap(True)
        self.preview.setStyleSheet("QLabel {background: #171b20; color: #b6bec7; border-radius: 6px;}")
        v.addWidget(self.preview,1);split.addWidget(preview_box)
        right=QtWidgets.QWidget();r=QtWidgets.QVBoxLayout(right);r.setContentsMargins(0,0,0,0)
        self.transcript=QtWidgets.QPlainTextEdit();self.transcript.setReadOnly(True);self.transcript.setMinimumHeight(240)
        self.transcript.setMaximumBlockCount(1200);r.addWidget(self.transcript,1)
        compose=QtWidgets.QHBoxLayout()
        self.text=QtWidgets.QLineEdit();self.text.setPlaceholderText("Ask a question (image included while viewing)…")
        self.text.returnPressed.connect(self.send_text);self.send_btn=QtWidgets.QPushButton("Send");self.send_btn.clicked.connect(self.send_text)
        compose.addWidget(self.text,1);compose.addWidget(self.send_btn);r.addLayout(compose)
        row=QtWidgets.QHBoxLayout()
        self.clear_btn=QtWidgets.QPushButton("Clear chat");self.clear_btn.clicked.connect(self.clear_chat)
        save=QtWidgets.QPushButton("Save transcript");save.clicked.connect(self.save_transcript)
        row.addWidget(self.clear_btn);row.addWidget(save);row.addStretch();r.addLayout(row)
        split.addWidget(right);split.setStretchFactor(0,1);split.setStretchFactor(1,2);split.setSizes([320,600]);lay.addWidget(split,1)
        self.install_log=QtWidgets.QPlainTextEdit();self.install_log.setReadOnly(True);self.install_log.setMaximumBlockCount(500);self.install_log.setMaximumHeight(180);self.install_log.hide();lay.addWidget(self.install_log)
        self.quant.currentIndexChanged.connect(self.quant_changed)

    def set_status(self,s):self.status.setText(s)
    def append(self,s):
        self.transcript.appendPlainText(s);self.transcript.ensureCursorVisible()
    def save_cfg(self):
        try:atomic_json(self.p["settings"],self.cfg)
        except OSError as e:self.set_status("Settings could not be saved: "+str(e))
    def quant_changed(self):
        self.cfg["quant"]=self.quant.currentData();self.save_cfg();self.refresh()
    def save_rule(self):self.cfg["watch_rule"]=self.rule.text().strip();self.save_cfg()
    def voice_changed(self,on):
        self.cfg["voice"]=on;self.save_cfg()
        if not on and self.tts:self.tts.stop()
    def refresh(self):
        running=self.proc is not None;installing=self.installer is not None
        self.quant.setEnabled(not running and not installing)
        self.install_btn.setEnabled(not running and not self.install_committing)
        self.install_btn.setText("Updating shared runtime…" if self.install_committing else ("Cancel download" if installing else "Download / verify"))
        verified=models_ready(self.p,self.cfg["quant"]) and stored_server(self.p) is not None
        self.model_btn.setEnabled(not installing and (running or verified))
        self.model_btn.setText("Unload model" if running else "Load model")
        self.settings_btn.setEnabled(not running and not installing)
        self.mode_combo.setEnabled(not self.source)
        self.source_btn.setEnabled(self.ready);self.source_btn.setText("Stop viewing" if self.source else "Start viewing")
        self.watch_btn.setEnabled(self.ready and self.source is not None);self.watch_btn.setText("Stop monitoring" if self.watch else "Start monitoring")
        self.rule.setEnabled(not self.watch)
        self.text.setEnabled(self.ready);self.send_btn.setEnabled(self.ready and (self.reply is None or self.reply_kind=="watch"))
        self.clear_btn.setEnabled(self.reply is None)
        if not running and not installing:
            self.set_status(self.cfg["quant"]+" · verified, ready to load" if verified else "Select a quant and click Download / verify. A matching vision projector is shared by both.")

    def settings(self):
        d=SettingsDialog(self,self.cfg)
        if d.exec()==QtWidgets.QDialog.DialogCode.Accepted:
            self.cfg.update(d.values());self.save_cfg();self.refresh()

    def install(self):
        if self.installer:
            if self.install_committing:return
            if QtWidgets.QMessageBox.question(self,"Cancel download?","Partial model downloads can resume later. Cancel?")==QtWidgets.QMessageBox.StandardButton.Yes:
                self.installer.kill()
            return
        quant=self.cfg["quant"];size=QUANTS[quant][1]
        box=QtWidgets.QMessageBox(self)
        box.setWindowTitle("Download MiniCPM GGUF")
        box.setIcon(QtWidgets.QMessageBox.Icon.Question)
        box.setText(f"Download / verify {quant} ({size}) plus the shared F16 projector?")
        box.setInformativeText("A missing CUDA llama.cpp is installed in presets/bin/llama. An existing compatible build is reused. "
            "An incompatible existing build is upgraded only with your permission below, after a backup in presets/setsave. "
            "This affects other FrameVision LLM tools. Unload all LLMs before continuing.")
        allow=QtWidgets.QCheckBox("Allow in-place upgrade of an incompatible shared llama.cpp")
        box.setCheckBox(allow)
        box.setStandardButtons(QtWidgets.QMessageBox.StandardButton.Yes|QtWidgets.QMessageBox.StandardButton.No)
        box.setDefaultButton(QtWidgets.QMessageBox.StandardButton.No)
        if box.exec()!=QtWidgets.QMessageBox.StandardButton.Yes:return
        upgrade=allow.isChecked()
        self.install_committing=False;self.install_line_tail=""
        self.p["logs"].mkdir(parents=True,exist_ok=True)
        self.install_log_path=self.p["logs"]/("minicpm_cpp_install_"+time.strftime("%Y%m%d_%H%M%S")+".log")
        self.install_log.clear();self.install_log.show()
        p=QtCore.QProcess(self);self.installer=p
        p.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        p.readyReadStandardOutput.connect(lambda:self.append_install(p))
        p.finished.connect(lambda rc,st:self.install_finished(p,rc))
        p.errorOccurred.connect(lambda err:self.install_error(p,err))
        exe=Path(sys.executable)
        if exe.name.lower()=="pythonw.exe" and exe.with_name("python.exe").is_file():exe=exe.with_name("python.exe")
        p.setProgram(str(exe));p.setArguments(["-u",str(self.p["root"]/"presets"/"extra_env"/"minicpm_installer.py"),
            "--root",str(self.p["root"]),"--quant",quant,"--accept-download"]+(["--update-existing"] if upgrade else []))
        p.setWorkingDirectory(str(self.p["root"]));p.start();self.refresh();self.set_status("Downloading / verifying "+quant+"…")
    def append_install(self,p):
        if self.installer is not p:return
        s=bytes(p.readAllStandardOutput()).decode("utf-8","replace")
        lines=(self.install_line_tail+s).split("\n")
        self.install_line_tail=lines.pop()
        for line in lines:
            if line.strip()=="LLAMA COMMIT START":
                self.install_committing=True;self.refresh();self.set_status("Updating shared llama.cpp. Do not close FrameVision.")
            elif line.strip()=="LLAMA COMMIT END":
                self.install_committing=False;self.refresh();self.set_status("Continuing installation…")
        self.install_log.moveCursor(QtGui.QTextCursor.MoveOperation.End);self.install_log.insertPlainText(s);self.install_log.ensureCursorVisible()
        try:
            with self.install_log_path.open("a",encoding="utf-8") as f:f.write(s)
        except OSError:pass
    def install_error(self,p,err):
        if self.installer is p and err==QtCore.QProcess.ProcessError.FailedToStart:
            self.installer=None;self.install_committing=False;self.refresh();self.set_status("Installer could not start: "+p.errorString());p.deleteLater()
    def install_finished(self,p,rc):
        if self.installer is not p:return
        self.append_install(p);self.installer=None;self.install_committing=False;p.deleteLater();self.refresh()
        self.set_status("Download verified. Load the selected model." if rc==0 else "Install stopped or failed. Check the log below.")

    def toggle_model(self):
        if self.proc:self.unload()
        else:self.load_model()
    def load_model(self):
        exe=stored_server(self.p)
        if not exe or not models_ready(self.p,self.cfg["quant"]):self.set_status("Download / verify first.");return
        self.p["logs"].mkdir(parents=True,exist_ok=True)
        with socket.socket() as sock:sock.bind(("127.0.0.1",0));self.port=sock.getsockname()[1]
        self.logpath=self.p["logs"]/("minicpm_cpp_backend_"+time.strftime("%Y%m%d_%H%M%S")+".log")
        p=QtCore.QProcess(self);self.proc=p;self.ready=False;self.history.clear()
        p.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        p.setStandardOutputFile(str(self.logpath),QtCore.QIODevice.OpenModeFlag.Append)
        pe=QtCore.QProcessEnvironment.systemEnvironment()
        # Clear inherited llama flags from other model tabs.
        for key in list(pe.keys()):
            if key.startswith("LLAMA_ARG_"):pe.remove(key)
        pe.insert("PATH",str(exe.parent)+os.pathsep+pe.value("PATH"))
        p.setProcessEnvironment(pe);p.setProgram(str(exe));p.setArguments(engine_args(self.p,self.cfg,self.port))
        p.setWorkingDirectory(str(exe.parent))
        p.finished.connect(lambda rc,st:self.backend_finished(p,rc))
        p.errorOccurred.connect(lambda err:self.backend_error(p,err))
        self.started=time.monotonic();p.start();self.health.start();self.refresh();self.set_status("Loading "+self.cfg["quant"]+" with llama.cpp…")
    def backend_error(self,p,err):
        if self.proc is p and err==QtCore.QProcess.ProcessError.FailedToStart:self.backend_finished(p,-1)
    def backend_finished(self,p,rc):
        if self.proc is not p:return
        self.ready=False;self.health.stop();self.cancel_health();self.stop_source();self.cancel_reply()
        self.proc=None;p.deleteLater();self.refresh();self.set_status(f"llama.cpp stopped (exit {rc}). See Logs.")
    def req(self,path,timeout):
        req=QtNetwork.QNetworkRequest(QtCore.QUrl(f"http://127.0.0.1:{self.port}{path}"));req.setTransferTimeout(timeout)
        return req
    def cancel_health(self):
        r=self.health_reply;self.health_reply=None
        if r:r.abort()
    def poll_health(self):
        if not self.proc:return
        if time.monotonic()-self.started>600:
            self.health.stop();self.set_status("Model load timed out. Unload and inspect Logs.");return
        if self.health_reply:return
        owner=self.proc;r=self.net.get(self.req("/health",2000));self.health_reply=r
        def done():
            active=self.health_reply is r
            if active:self.health_reply=None
            good=r.attribute(QtNetwork.QNetworkRequest.Attribute.HttpStatusCodeAttribute)==200
            r.deleteLater()
            if active and good and owner is self.proc and self.health.isActive():
                self.health.stop();self.ready=True;self.refresh();self.set_status("Model ready. Ask a question or start camera/screen viewing.")
        r.finished.connect(done)

    def toggle_source(self):
        if self.source:self.stop_source();self.set_status("Viewing stopped.");return
        if not self.ready:return
        source=self.mode_combo.currentData()
        if QtWidgets.QMessageBox.question(self,"Enable local viewing?",
            "Share the selected "+source+" with the locally running MiniCPM model? Images remain on this PC and are not saved.")!=QtWidgets.QMessageBox.StandardButton.Yes:return
        self.source=source
        try:
            if source=="camera":
                if QtMultimedia is None:raise RuntimeError("Qt Multimedia is unavailable.")
                devices=QtMultimedia.QMediaDevices.videoInputs();key=self.cfg["camera"]
                dev=next((x for x in devices if device_key(x)==key),None) if key else QtMultimedia.QMediaDevices.defaultVideoInput()
                if dev is None or dev.isNull():raise RuntimeError("Selected camera not found. Check Settings.")
                self.camera=QtMultimedia.QCamera(dev,self);self.capture=QtMultimedia.QMediaCaptureSession(self)
                self.vsink=QtMultimedia.QVideoSink(self);self.capture.setCamera(self.camera);self.capture.setVideoSink(self.vsink)
                self.vsink.videoFrameChanged.connect(self.camera_frame);self.camera.start()
            self.tick.start();self.refresh();self.set_status("Viewing "+source+". Ask about it or start monitoring.")
        except Exception as e:self.stop_source();self.set_status(str(e))
    def camera_frame(self,frame):
        if self.source=="camera":
            im=frame.toImage()
            if not im.isNull():self.frame=im
    def capture_frame(self):
        if self.source=="screen":
            key=self.cfg["screen"];screens=QtGui.QGuiApplication.screens()
            sc=next((x for x in screens if x.name()==key),None) if key else QtGui.QGuiApplication.primaryScreen()
            return sc.grabWindow(0).toImage() if sc else QtGui.QImage()
        return self.frame if self.source=="camera" else QtGui.QImage()
    def frame64(self,img):
        if img.isNull():return None
        n=self.cfg["image_size"]
        img=img.scaled(n,n,QtCore.Qt.AspectRatioMode.KeepAspectRatio,QtCore.Qt.TransformationMode.SmoothTransformation)
        ba=QtCore.QByteArray();buf=QtCore.QBuffer(ba);buf.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
        ok=img.save(buf,"JPEG",85);buf.close()
        return base64.b64encode(bytes(ba)).decode("ascii") if ok else None
    def on_tick(self):
        if not self.source:return
        img=self.capture_frame()
        if not img.isNull():
            self.preview.setPixmap(QtGui.QPixmap.fromImage(img).scaled(self.preview.size(),QtCore.Qt.AspectRatioMode.KeepAspectRatio,QtCore.Qt.TransformationMode.SmoothTransformation))
        if self.watch and self.ready and not self.reply and time.monotonic()-self.last_poll>=self.cfg["interval"] and not img.isNull():
            frame=self.frame64(img)
            if frame:
                self.last_poll=time.monotonic()
                self.ask(watch_prompt(self.cfg["watch_rule"]),frame,True)
    def toggle_watch(self):
        if self.watch:
            self.watch=False
            if self.reply_kind=="watch":self.cancel_reply()
            self.refresh();self.set_status("Monitoring paused.");return
        if not self.source:return
        self.save_rule()
        if not self.cfg["watch_rule"]:self.set_status("Enter a watch condition first.");return
        self.event_active=False;self.last_alert=0;self.last_poll=0;self.watch=True;self.refresh();self.set_status("Monitoring · awaiting your condition.")
    def send_text(self):self.submit_transcript(self.text.text())
    def submit_transcript(self,text):
        """Can also be called by FrameVision's ASR bridge when one is connected."""
        text=str(text).strip()
        if not text or not self.ready:return False
        if self.reply:
            if self.reply_kind=="watch":self.cancel_reply()
            else:self.set_status("Current request is still running. Please wait.");return False
        frame=self.frame64(self.capture_frame()) if self.source else None
        if self.source and not frame:self.set_status("Waiting for a camera / screen frame.");return False
        self.text.clear();self.append("You: "+text)
        self.ask(text,frame,False);return True
    def ask(self,text,frame,watch):
        data=payload(self.cfg["system"],text,frame,self.history,watch)
        # The model card's chat template uses an empty think block.
        data["chat_template_kwargs"]={"enable_thinking":False}
        req=self.req("/v1/chat/completions",120000)
        req.setHeader(QtNetwork.QNetworkRequest.KnownHeaders.ContentTypeHeader,"application/json")
        r=self.net.post(req,QtCore.QByteArray(json.dumps(data,ensure_ascii=False).encode("utf-8")))
        self.reply=r;self.reply_kind="watch" if watch else "chat";self.refresh()
        if not watch:self.set_status("Thinking…")
        def done():
            active=self.reply is r
            raw=bytes(r.readAll());error=r.error();code=r.attribute(QtNetwork.QNetworkRequest.Attribute.HttpStatusCodeAttribute)
            r.deleteLater()
            if not active:return
            self.reply=None;self.reply_kind="";self.refresh()
            if not self.ready or (watch and not self.watch):return
            try:
                result=json.loads(raw)
                if error!=QtNetwork.QNetworkReply.NetworkError.NoError or code!=200:
                    raise RuntimeError(str(result.get("error",result))[:500])
                msg=result["choices"][0]["message"]
                answer=str(msg.get("content") or "").strip()
                answer=re.sub(r"<think>.*?</think>","",answer,flags=re.S).strip()
                if not answer:raise RuntimeError("Model produced no answer. Check context and backend log.")
                if watch:
                    if answer.upper().strip(" .")=="NO_EVENT":self.event_active=False
                    elif answer.upper().startswith("EVENT:"):
                        if not self.event_active and time.monotonic()-self.last_alert>=self.cfg["cooldown"]:
                            self.event_active=True;self.last_alert=time.monotonic()
                            alert=answer.split(":",1)[1].strip()
                            if alert:self.append("Watch: "+alert);self.speak(alert)
                    self.set_status("Monitoring · waiting for your condition")
                else:
                    self.history.append((text[:1500],answer[:1500]));self.history=self.history[-3:]
                    self.append("Assistant: "+answer);self.speak(answer);self.set_status("Ready")
            except Exception as e:
                if watch:self.watch=False;self.refresh()
                self.set_status("Request failed: "+str(e)[:500])
        r.finished.connect(done)
    def speak(self,text):
        # Exposed for an external FrameVision Nano/Kokoro TTS bridge. No bridge loaded in this patch.
        self.speechRequested.emit(text)
        if not self.voice.isChecked() or QtTextToSpeech is None:return
        try:
            if self.tts is None:self.tts=QtTextToSpeech.QTextToSpeech(self)
            self.tts.say(text)
        except Exception as e:self.set_status("System voice unavailable: "+str(e))
    def cancel_reply(self):
        r=self.reply;self.reply=None;self.reply_kind=""
        if r:r.abort()
    def stop_source(self):
        self.watch=False;self.source=None;self.tick.stop()
        # Stop any request containing camera/screen data; do not display a late result.
        self.cancel_reply()
        if self.camera:self.camera.stop();self.camera.deleteLater()
        if self.capture:self.capture.deleteLater()
        if self.vsink:self.vsink.deleteLater()
        self.camera=self.capture=self.vsink=None;self.frame=QtGui.QImage()
        self.preview.clear();self.preview.setText("Camera and screen sharing are off");self.refresh()
    def clear_chat(self):
        self.history.clear();self.transcript.clear()
    def save_transcript(self):
        self.p["output"].mkdir(parents=True,exist_ok=True)
        f=self.p["output"]/("minicpm_transcript_"+time.strftime("%Y%m%d_%H%M%S")+".txt")
        try:f.write_text(self.transcript.toPlainText(),encoding="utf-8");self.set_status("Saved "+f.name)
        except OSError as e:self.set_status(str(e))
    def unload(self):
        self.ready=False;self.health.stop();self.cancel_health();self.stop_source();self.cancel_reply()
        if self.tts:self.tts.stop()
        if self.proc:
            self.proc.kill();self.set_status("Unloading model…")
    def shutdown(self):
        if self._closing:return
        self._closing=True;self.ready=False;self.health.stop();self.cancel_health();self.stop_source();self.cancel_reply()
        if self.tts:self.tts.stop()
        # Do not interrupt a shared-runtime commit while it is copying DLLs.
        if self.installer and self.install_committing:
            deadline=time.monotonic()+120
            while self.installer and self.install_committing and time.monotonic()<deadline:
                p=self.installer
                if p.state()==QtCore.QProcess.ProcessState.NotRunning:break
                p.waitForReadyRead(500)
                if self.installer is p:self.append_install(p)
        for p in (self.installer,self.proc):
            if p and p.state()!=QtCore.QProcess.ProcessState.NotRunning:
                p.kill();p.waitForFinished(3000)
    def closeEvent(self,event):
        if self.install_committing:
            event.ignore();self.set_status("Wait for the shared llama.cpp update to finish.");return
        self.shutdown();super().closeEvent(event)

def create_minicpm_tab(parent=None,fv_root=None):return MiniCPMWidget(parent,fv_root)
MiniCPMTab=MiniCPMWidget
if __name__=="__main__":
    app=QtWidgets.QApplication(sys.argv);w=MiniCPMWidget();w.setWindowTitle("FrameVision · MiniCPM-o 5.5 GGUF");w.resize(1100,680);w.show();sys.exit(app.exec())
