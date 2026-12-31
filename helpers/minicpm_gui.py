# -*- coding: utf-8 -*-
"""Standalone / embeddable FrameVision Live Assistant for MiniCPM-o 5.5."""
from __future__ import annotations
import base64, json, os, socket, subprocess, sys, time, wave
from pathlib import Path
from PySide6 import QtCore, QtGui, QtWidgets, QtNetwork, QtMultimedia, QtWebSockets

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"runtime"))
from fv_minicpm.common import *

class NoWheelCombo(QtWidgets.QComboBox):
    def wheelEvent(self,event): event.ignore()

class NoWheelSpin(QtWidgets.QSpinBox):
    def wheelEvent(self,event): event.ignore()

def combo(items):
    w=NoWheelCombo()
    for title,value in items: w.addItem(title,value)
    return w

def select(w,value):
    i=w.findData(value)
    if i>=0: w.setCurrentIndex(i)

def spin(value,low,high,step=1):
    w=NoWheelSpin();w.setRange(low,high);w.setSingleStep(step);w.setValue(int(value));return w

def device_key(dev):
    return bytes(dev.id()).hex()

def device_combo(devices,selected):
    w=combo([("System default","")]+[(x.description(),device_key(x)) for x in devices])
    select(w,selected);return w

def find_device(devices,key,default):
    return next((d for d in devices if device_key(d)==key),default)

def open_folder(path):
    path.mkdir(parents=True,exist_ok=True)
    QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))

class SettingsDialog(QtWidgets.QDialog):
    def __init__(self,parent,cfg):
        super().__init__(parent)
        self.setWindowTitle("MiniCPM-o settings"); self.resize(680,620)
        root=QtWidgets.QVBoxLayout(self)
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        host=QtWidgets.QWidget();scroll.setWidget(host);root.addWidget(scroll)
        lay=QtWidgets.QVBoxLayout(host)
        box=QtWidgets.QGroupBox("Voice & video");f=QtWidgets.QFormLayout(box)
        self.mic=device_combo(QtMultimedia.QMediaDevices.audioInputs(),cfg["mic"])
        self.speaker=device_combo(QtMultimedia.QMediaDevices.audioOutputs(),cfg["speaker"])
        self.camera=device_combo(QtMultimedia.QMediaDevices.videoInputs(),cfg["camera"])
        self.screen=combo([("Primary screen","")]+[(s.name(),s.name()) for s in QtGui.QGuiApplication.screens()]);select(self.screen,cfg["screen"])
        self.voice=QtWidgets.QCheckBox("Generate spoken replies");self.voice.setChecked(cfg["voice"])
        self.save=QtWidgets.QCheckBox("Save assistant speech as WAV");self.save.setChecked(cfg["save_audio"])
        f.addRow("Microphone",self.mic);f.addRow("Speakers",self.speaker);f.addRow("Camera",self.camera);f.addRow("Screen",self.screen)
        f.addRow(self.voice);f.addRow(self.save);lay.addWidget(box)
        box=QtWidgets.QGroupBox("Assistant instructions");b=QtWidgets.QVBoxLayout(box)
        self.system=QtWidgets.QPlainTextEdit(str(cfg["system"]));self.system.setMinimumHeight(100);b.addWidget(self.system)
        lay.addWidget(box);lay.addStretch()
        buttons=QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Save|QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept);buttons.rejected.connect(self.reject);root.addWidget(buttons)
    def values(self):
        return dict(mic=self.mic.currentData(),speaker=self.speaker.currentData(),
            camera=self.camera.currentData(),screen=self.screen.currentData(),voice=self.voice.isChecked(),
            save_audio=self.save.isChecked(),system=self.system.toPlainText().strip())

class AudioIO(QtCore.QObject):
    """Qt microphone and speaker. No external capture or audio Python packages."""
    def __init__(self,parent=None):
        super().__init__(parent);self.source=None;self.sink=None;self.in_io=None;self.out_io=None
        self.raw=bytearray();self.play=bytearray();self.fmt=None;self.outfmt=None
    def start_input(self,key):
        d=find_device(QtMultimedia.QMediaDevices.audioInputs(),key,QtMultimedia.QMediaDevices.defaultAudioInput())
        if d.isNull(): raise RuntimeError("No microphone found; use mute to start without one.")
        fmt=QtMultimedia.QAudioFormat();fmt.setSampleRate(16000);fmt.setChannelCount(1)
        fmt.setSampleFormat(QtMultimedia.QAudioFormat.SampleFormat.Int16)
        if not d.isFormatSupported(fmt): fmt=d.preferredFormat()
        if fmt.sampleFormat().name not in ("Int16","Int32","UInt8","Float"): raise RuntimeError("Unsupported microphone format")
        self.fmt=fmt;self.source=QtMultimedia.QAudioSource(d,fmt,self)
        self.source.setBufferSize(fmt.bytesForDuration(2_000_000))
        self.in_io=self.source.start()
        if self.in_io is None: raise RuntimeError("Microphone could not be opened")
        self.in_io.readyRead.connect(self.read)
    def read(self):
        if self.in_io is None:return
        self.raw.extend(bytes(self.in_io.readAll()))
        n=self.fmt.bytesForDuration(3_000_000)
        frame=self.fmt.bytesPerFrame()
        if len(self.raw)>n:
            drop=((len(self.raw)-n)//frame)*frame
            del self.raw[:drop]
    def take(self,muted):
        if muted or not self.fmt:
            self.raw.clear();return bytes(32000)
        n=self.fmt.bytesForDuration(1_000_000)
        self.read()
        # If hardware clock is behind, preserve alignment and pad short units.
        take=min(n,len(self.raw));take-=take%self.fmt.bytesPerFrame()
        data=bytes(self.raw[:take]);del self.raw[:take]
        return input_pcm(data,self.fmt.sampleFormat().name,self.fmt.sampleRate(),self.fmt.channelCount())
    def start_output(self,key):
        d=find_device(QtMultimedia.QMediaDevices.audioOutputs(),key,QtMultimedia.QMediaDevices.defaultAudioOutput())
        if d.isNull(): raise RuntimeError("No audio output device")
        fmt=QtMultimedia.QAudioFormat();fmt.setSampleRate(24000);fmt.setChannelCount(1);fmt.setSampleFormat(QtMultimedia.QAudioFormat.SampleFormat.Int16)
        if not d.isFormatSupported(fmt): fmt=d.preferredFormat()
        if fmt.sampleFormat().name not in ("Int16","Int32","UInt8","Float"): raise RuntimeError("Unsupported speaker format")
        self.outfmt=fmt;self.sink=QtMultimedia.QAudioSink(d,fmt,self)
        self.sink.setBufferSize(fmt.bytesForDuration(600_000))
        self.out_io=self.sink.start()
        if self.out_io is None: raise RuntimeError("Speaker could not be opened")
    def add_audio(self,values,rate):
        if not self.outfmt:return
        fmt=self.outfmt
        self.play.extend(encode_pcm(resample(values,rate,fmt.sampleRate()),fmt.sampleFormat().name,fmt.channelCount()))
        # Never let an overloaded audio device accumulate unlimited data.
        limit=fmt.bytesForDuration(8_000_000)
        if len(self.play)>limit:
            drop=(len(self.play)-limit)//fmt.bytesPerFrame()*fmt.bytesPerFrame()
            del self.play[:drop]
        self.flush()
    def flush(self):
        if self.sink and self.out_io and self.play:
            n=min(len(self.play),self.sink.bytesFree())
            n-=n%self.outfmt.bytesPerFrame()
            if n>0:
                sent=self.out_io.write(bytes(self.play[:n]))
                if sent>0: del self.play[:sent]
    def stop_output(self):
        if self.sink:
            self.sink.stop();self.sink.deleteLater()
        self.sink=self.out_io=self.outfmt=None;self.play.clear()
    def stop_input(self):
        if self.source:
            self.source.stop();self.source.deleteLater()
        self.source=self.in_io=self.fmt=None;self.raw.clear()
    def stop(self):
        self.stop_input();self.stop_output()

class MiniCPMWidget(QtWidgets.QWidget):
    """Create MiniCPMWidget(parent) only when the assistant tab is opened."""
    def __init__(self,parent=None,fv_root=None):
        super().__init__(parent)
        self.p=paths(fv_root or ROOT);self.cfg=load_settings(self.p)
        self.proc=None;self.installer=None;self.ws=None;self.ready=False;self.session=False
        self.connecting=False;self.pending={};self.unit=0;self.queued_text="";self.mode="audio"
        self.camera=None;self.capture=None;self.vsink=None;self.frame=QtGui.QImage()
        self.wav=None;self.logpath=None;self.port=None;self.start_time=0.;self.poll_busy=False
        self.audio=AudioIO(self)
        self.net=QtNetwork.QNetworkAccessManager(self)
        self.health=QtCore.QTimer(self);self.health.setInterval(500);self.health.timeout.connect(self.poll_health)
        self.tick=QtCore.QTimer(self);self.tick.setInterval(1000);self.tick.timeout.connect(self.send_unit)
        self.play_timer=QtCore.QTimer(self);self.play_timer.setInterval(25);self.play_timer.timeout.connect(self.audio.flush)
        self.timeout=QtCore.QTimer(self);self.timeout.setSingleShot(True);self.timeout.timeout.connect(self.session_timeout)
        self._ui();self.refresh()
        app=QtWidgets.QApplication.instance()
        if app: app.aboutToQuit.connect(self.shutdown)
    def _ui(self):
        outer=QtWidgets.QVBoxLayout(self);outer.setContentsMargins(8,8,8,8)
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True);scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        host=QtWidgets.QWidget();scroll.setWidget(host);outer.addWidget(scroll,1)
        lay=QtWidgets.QVBoxLayout(host);lay.setSpacing(9)
        top=QtWidgets.QHBoxLayout()
        self.install_btn=QtWidgets.QPushButton("Install / repair");self.install_btn.clicked.connect(self.install)
        self.model_btn=QtWidgets.QPushButton("Load model");self.model_btn.clicked.connect(self.toggle_model)
        self.settings_btn=QtWidgets.QPushButton("Settings…");self.settings_btn.clicked.connect(self.settings)
        self.logs_btn=QtWidgets.QPushButton("Logs");self.logs_btn.clicked.connect(lambda:open_folder(self.p["logs"]))
        top.addWidget(self.install_btn);top.addWidget(self.model_btn);top.addStretch();top.addWidget(self.settings_btn);top.addWidget(self.logs_btn);lay.addLayout(top)
        controls=QtWidgets.QHBoxLayout()
        self.mode_combo=combo([("Voice only","audio"),("Voice + camera","camera"),("Voice + screen","screen")])
        self.call_btn=QtWidgets.QPushButton("Start conversation");self.call_btn.clicked.connect(self.toggle_call)
        self.mute=QtWidgets.QCheckBox("Mute mic"); self.mute.toggled.connect(self.mute_mic)
        self.silent=QtWidgets.QCheckBox("Mute playback"); self.silent.toggled.connect(self.mute_playback)
        controls.addWidget(self.mode_combo,1);controls.addWidget(self.call_btn);controls.addWidget(self.mute);controls.addWidget(self.silent);lay.addLayout(controls)
        self.status=QtWidgets.QLabel();self.status.setWordWrap(True);lay.addWidget(self.status)
        split=QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        preview_box=QtWidgets.QWidget();v=QtWidgets.QVBoxLayout(preview_box);v.setContentsMargins(0,0,0,0)
        self.preview=QtWidgets.QLabel("Camera and screen sharing are off")
        self.preview.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter);self.preview.setMinimumSize(220,180);self.preview.setWordWrap(True)
        self.preview.setStyleSheet("QLabel { background: #171b20; color: #b6bec7; border-radius: 6px; }")
        v.addWidget(self.preview,1)
        self.level=QtWidgets.QProgressBar();self.level.setRange(0,100);self.level.setFormat("Microphone %p%");self.level.setValue(0);v.addWidget(self.level)
        split.addWidget(preview_box)
        right=QtWidgets.QWidget();r=QtWidgets.QVBoxLayout(right);r.setContentsMargins(0,0,0,0)
        self.transcript=QtWidgets.QPlainTextEdit();self.transcript.setReadOnly(True);self.transcript.setPlaceholderText("Assistant captions will appear here.");self.transcript.setMinimumHeight(260)
        r.addWidget(self.transcript,1)
        compose=QtWidgets.QHBoxLayout();self.text=QtWidgets.QLineEdit();self.text.setPlaceholderText("Text cue (experimental)…");self.text.returnPressed.connect(self.send_text)
        self.send_btn=QtWidgets.QPushButton("Send");self.send_btn.clicked.connect(self.send_text);compose.addWidget(self.text,1);compose.addWidget(self.send_btn);r.addLayout(compose)
        row=QtWidgets.QHBoxLayout()
        self.clear_btn=QtWidgets.QPushButton("Clear captions");self.clear_btn.clicked.connect(self.transcript.clear)
        self.save_btn=QtWidgets.QPushButton("Save transcript");self.save_btn.clicked.connect(self.save_transcript)
        row.addWidget(self.clear_btn);row.addWidget(self.save_btn);row.addStretch();r.addLayout(row)
        split.addWidget(right);split.setStretchFactor(0,1);split.setStretchFactor(1,2);split.setSizes([320,600]);lay.addWidget(split,1)
        self.install_log=QtWidgets.QPlainTextEdit();self.install_log.setReadOnly(True);self.install_log.setMaximumBlockCount(400);self.install_log.setMaximumHeight(180);self.install_log.hide();lay.addWidget(self.install_log)
        self.mode_combo.currentIndexChanged.connect(self.mode_changed)
    def set_status(self,s):
        self.status.setText(s)
    def append(self,text):
        c=self.transcript.textCursor();c.movePosition(QtGui.QTextCursor.MoveOperation.End);c.insertText(text);self.transcript.setTextCursor(c);self.transcript.ensureCursorVisible()
    def refresh(self):
        running=self.proc is not None; installing=self.installer is not None
        self.model_btn.setText("Unload model" if running else "Load model")
        self.model_btn.setEnabled(not installing)
        self.install_btn.setText("Cancel install" if installing else "Install / repair")
        self.install_btn.setEnabled(not running)
        self.settings_btn.setEnabled(not running and not installing)
        self.call_btn.setText("End conversation" if self.session or self.connecting else "Start conversation")
        self.call_btn.setEnabled(self.ready or self.connecting or self.session)
        self.mode_combo.setEnabled(not self.session and not self.connecting)
        self.send_btn.setEnabled(self.session);self.text.setEnabled(self.session)
        if not running and not installing:
            installed=ready(self.p)
            self.model_btn.setEnabled(installed)
            self.set_status("AWQ INT4 ready to load" if installed else "Run Install / repair to set up and test AWQ INT4.")
    def mode_changed(self):
        if not self.session:self.preview.setText("Camera and screen sharing are off")
    def settings(self):
        d=SettingsDialog(self,self.cfg)
        if d.exec()==QtWidgets.QDialog.DialogCode.Accepted:
            self.cfg=d.values()
            try: atomic_json(self.p["settings"],self.cfg)
            except OSError as e: self.set_status("Settings save failed: "+str(e));return
            self.refresh()
    def install(self):
        if self.installer:
            if QtWidgets.QMessageBox.question(self,"Cancel installation?","Cancel installation? Partial model downloads can resume later.")==QtWidgets.QMessageBox.StandardButton.Yes:
                self.kill_process(self.installer,tree=True)
            return
        if QtWidgets.QMessageBox.question(self,"Install MiniCPM-o",
             "Install the official AWQ checkpoint and Python wheels, then run a local audio test? "
             "This downloads tens of GB and runs model code from OpenBMB. Transformers may unpack the weights during inference. "
             "24 GB may be insufficient. Close other GPU workloads before proceeding.")!=QtWidgets.QMessageBox.StandardButton.Yes:return
        self.install_log.clear();self.install_log.show()
        p=QtCore.QProcess(self);self.installer=p
        p.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        p.readyReadStandardOutput.connect(lambda:self.append_install(p))
        p.finished.connect(lambda rc,st:self.install_finished(p,rc))
        p.errorOccurred.connect(lambda err:self.install_failed(p,err))
        exe=Path(sys.executable)
        if exe.name.lower()=="pythonw.exe" and exe.with_name("python.exe").is_file():exe=exe.with_name("python.exe")
        p.setProgram(str(exe))
        p.setArguments(["-u",str(self.p["root"]/"presets"/"extra_env"/"minicpm_installer.py"),"--root",str(self.p["root"]),"--accept-download"])
        p.setWorkingDirectory(str(self.p["root"]));p.start();self.refresh();self.set_status("Installing MiniCPM-o…")
    def append_install(self,p):
        if self.installer is p:
            x=bytes(p.readAllStandardOutput()).decode("utf-8","replace")
            self.install_log.moveCursor(QtGui.QTextCursor.MoveOperation.End);self.install_log.insertPlainText(x);self.install_log.ensureCursorVisible()
    def install_failed(self,p,err):
        if self.installer is p and err==QtCore.QProcess.ProcessError.FailedToStart:
            self.installer=None;self.refresh();self.set_status("Installer could not start: "+p.errorString());p.deleteLater()
    def install_finished(self,p,rc):
        if self.installer is not p:return
        self.append_install(p);self.installer=None;p.deleteLater();self.refresh()
        if rc!=0:self.set_status("Installation stopped or failed. See the install log above or Logs.")
        else:self.set_status("Installation complete. Load the model to begin.")
    def toggle_model(self):
        if self.proc:self.unload()
        else:self.load_model()
    def load_model(self):
        exe=env_python(self.p)
        if not ready(self.p):
            self.set_status("Run Install / repair first.");return
        for key in ("logs","output"):self.p[key].mkdir(parents=True,exist_ok=True)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0));self.port=sock.getsockname()[1]
        self.logpath=self.p["logs"]/("minicpm_backend_"+time.strftime("%Y%m%d_%H%M%S")+".log")
        p=QtCore.QProcess(self);self.proc=p;self.ready=False
        p.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        p.setStandardOutputFile(str(self.logpath),QtCore.QIODevice.OpenModeFlag.Append)
        pe=QtCore.QProcessEnvironment()
        for k,v in dict(engine_env(self.p),HF_HUB_OFFLINE="1").items():pe.insert(k,v)
        p.setProcessEnvironment(pe);p.setProgram(str(exe));p.setArguments(engine_args(self.p,self.cfg,self.port))
        p.setWorkingDirectory(str(self.p["output"]))
        p.finished.connect(lambda rc,st:self.backend_finished(p,rc))
        p.errorOccurred.connect(lambda err:self.backend_error(p,err))
        self.start_time=time.monotonic();p.start();self.health.start();self.refresh();self.set_status("Starting local Omni server…")
    def backend_error(self,p,err):
        if self.proc is p and err==QtCore.QProcess.ProcessError.FailedToStart:
            self.backend_finished(p,-1)
    def backend_finished(self,p,rc):
        if self.proc is not p:return
        self.health.stop();self.end_call();self.proc=None;self.ready=False;p.deleteLater();self.refresh()
        self.set_status(f"Omni server stopped (exit {rc}). See Logs.")
    def poll_health(self):
        if not self.proc:return
        if time.monotonic()-self.start_time>600:
            self.health.stop();self.set_status("Server did not become ready. See Logs, or unload and check available VRAM.");return
        if self.poll_busy:return
        self.poll_busy=True
        req=QtNetwork.QNetworkRequest(QtCore.QUrl(f"http://127.0.0.1:{self.port}/health"));req.setTransferTimeout(1500)
        reply=self.net.get(req);owner=self.proc
        def done():
            self.poll_busy=False
            ok=reply.attribute(QtNetwork.QNetworkRequest.Attribute.HttpStatusCodeAttribute)==200
            try: state=json.loads(bytes(reply.readAll())) if ok else {}
            except ValueError: state={}
            ok=ok and state.get("loaded") is True and not state.get("load_error")
            if state.get("load_error") and self.proc is owner:
                self.health.stop();self.set_status("Model load failed: "+str(state["load_error"])[:300])
            reply.deleteLater()
            if ok and self.proc is owner and self.health.isActive():
                self.health.stop();self.ready=True;self.refresh();self.set_status("AWQ model loaded. Start a conversation.")
        reply.finished.connect(done)
    def toggle_call(self):
        if self.session or self.connecting:self.end_call();return
        if not self.ready:return
        self.mode=self.mode_combo.currentData()
        if self.mode=="screen":
            if QtWidgets.QMessageBox.question(self,"Share screen?","MiniCPM will receive one image of your selected screen per second. Processing stays on this PC. Start sharing?")!=QtWidgets.QMessageBox.StandardButton.Yes:return
        elif self.mode=="camera":
            if QtWidgets.QMessageBox.question(self,"Enable camera?","MiniCPM will receive camera frames locally during this conversation. Enable it?")!=QtWidgets.QMessageBox.StandardButton.Yes:return
        self.connecting=True;self.session=False;self.unit=0;self.pending.clear();self.queued_text=""
        ws=QtWebSockets.QWebSocket();ws.setParent(self);self.ws=ws
        ws.textMessageReceived.connect(lambda msg:self.on_message(ws,msg))
        ws.disconnected.connect(lambda:self.on_disconnect(ws))
        signal=getattr(ws,"errorOccurred",None)
        if signal is not None:signal.connect(lambda *_:self.on_socket_error(ws))
        options=QtWebSockets.QWebSocketHandshakeOptions()
        options.setSubprotocols(["map.realtime"])
        self.timeout.start(300000);ws.open(QtCore.QUrl(endpoint(self.port,"audio" if self.mode=="audio" else "omni")),options)
        self.refresh();self.set_status("Initializing full-duplex model… this can take a few minutes.")
    def send(self,data):
        if self.ws and self.ws.state()==QtNetwork.QAbstractSocket.SocketState.ConnectedState:
            self.ws.sendTextMessage(json.dumps(data,ensure_ascii=False,separators=(",",":")))
    def on_message(self,ws,raw):
        if self.ws is not ws:return
        try:
            e=json.loads(raw);typ=e.get("type")
            if typ=="session.queue_done":self.send(init_message(self.cfg));return
            if typ=="session.created":
                self.timeout.stop();self.connecting=False;self.session=True
                self.start_media();self.refresh();self.set_status("Connected · listening");self.append("\n— Conversation started —\n")
            elif typ=="response.output.delta":
                key=str(e.get("input_id",""))
                if key:self.pending.pop(key,None)
                elif self.pending:self.pending.pop(next(iter(self.pending)),None)
                kind=e.get("kind")
                if kind=="text":
                    self.append(str(e.get("text","")));self.set_status("Assistant responding")
                    self._unit_text_seen={key}
                elif kind=="audio":
                    samples_,rate=decode_audio(e)
                    if self.wav:self.wav.writeframes(encode_pcm(resample(samples_,rate,24000),"Int16"))
                    if not self.silent.isChecked():self.audio.add_audio(samples_,rate)
                elif kind=="listen":
                    self.set_status("Connected · listening")
                    # The matching response.done acknowledges this unit.
            elif typ in ("response.done","response.unit.committed"):
                key=str(e.get("input_id",""))
                if key:self.pending.pop(key,None)
                elif self.pending:self.pending.pop(next(iter(self.pending)),None)
                if e.get("text") and not self.transcript.toPlainText().endswith(str(e["text"])):
                    # Do not duplicate normal streaming text; only use final text when no deltas.
                    if key not in self._unit_text_seen and "" not in self._unit_text_seen:self.append(str(e["text"]))
                self._unit_text_seen.discard(key);self._unit_text_seen.discard("")
            elif typ in ("error","session.closed"):
                reason=e.get("error",e.get("reason",typ))
                self.end_call();self.set_status("Session ended: "+str(reason)[:400])
        except Exception as ex:
            self.end_call();self.set_status("Session error: "+str(ex))
    def on_disconnect(self,ws):
        if self.ws is ws:
            self.end_call();self.set_status("Conversation disconnected. See backend log.")
    def on_socket_error(self,ws):
        if self.ws is ws:
            msg=ws.errorString();self.end_call();self.set_status("Connection error: "+msg)
    def session_timeout(self):
        self.end_call();self.set_status("Model initialization timed out. Check Logs; check available VRAM.")
    def start_media(self):
        self._unit_text_seen=set()
        if not self.mute.isChecked(): self.audio.start_input(self.cfg["mic"])
        if self.cfg["voice"] and not self.silent.isChecked():self.audio.start_output(self.cfg["speaker"])
        if self.mode=="camera":
            dev=find_device(QtMultimedia.QMediaDevices.videoInputs(),self.cfg["camera"],QtMultimedia.QMediaDevices.defaultVideoInput())
            if dev.isNull():raise RuntimeError("No camera found")
            self.camera=QtMultimedia.QCamera(dev,self);self.capture=QtMultimedia.QMediaCaptureSession(self)
            self.vsink=QtMultimedia.QVideoSink(self);self.capture.setCamera(self.camera);self.capture.setVideoSink(self.vsink)
            self.vsink.videoFrameChanged.connect(self.camera_frame);self.camera.start()
        if self.cfg["save_audio"] and self.cfg["voice"]:
            out=self.p["output"]/("minicpm_speech_"+time.strftime("%Y%m%d_%H%M%S")+".wav")
            self.wav=wave.open(str(out),"wb");self.wav.setnchannels(1);self.wav.setsampwidth(2);self.wav.setframerate(24000)
        self.play_timer.start();self.tick.start()
    def camera_frame(self,frame):
        if not self.session or self.mode!="camera":return
        im=frame.toImage()
        if not im.isNull():self.frame=im
    def frame64(self):
        img=self.frame
        if self.mode=="screen":
            sc=next((x for x in QtGui.QGuiApplication.screens() if x.name()==self.cfg["screen"]),QtGui.QGuiApplication.primaryScreen())
            if sc:img=sc.grabWindow(0).toImage()
        if self.mode=="audio":return None
        if img.isNull():
            # Never silently substitute some other camera or screen.
            return None
        img=img.scaled(768,768,QtCore.Qt.AspectRatioMode.KeepAspectRatio,QtCore.Qt.TransformationMode.SmoothTransformation)
        pix=QtGui.QPixmap.fromImage(img)
        self.preview.setPixmap(pix.scaled(self.preview.size(),QtCore.Qt.AspectRatioMode.KeepAspectRatio,QtCore.Qt.TransformationMode.SmoothTransformation))
        ba=QtCore.QByteArray();buf=QtCore.QBuffer(ba);buf.open(QtCore.QIODevice.OpenModeFlag.WriteOnly);img.save(buf,"PNG");buf.close()
        return base64.b64encode(bytes(ba)).decode("ascii")
    def send_unit(self):
        if not self.session:return
        try:
            if self.pending and time.monotonic()-min(self.pending.values())>30:
                self.end_call();self.set_status("Backend stopped acknowledging audio units. See Logs.");return
            if len(self.pending)>=2:
                self.set_status("Backend slower than real time · catching up");return
            frame=self.frame64()
            if self.mode!="audio" and not frame:
                self.set_status("Waiting for camera/screen frame…");return
            pcm=self.audio.take(self.mute.isChecked())
            a=samples(pcm,"Int16"); self.level.setValue(min(100,int(100*max((abs(x) for x in a),default=0))))
            msg=unit_message(self.unit,pcm,frame,self.queued_text);self.queued_text=""
            self.pending[msg["input"]["input_id"]]=time.monotonic();self.unit+=1;self.send(msg)
        except Exception as ex:self.end_call();self.set_status("Input error: "+str(ex))
    def send_text(self):
        t=self.text.text().strip()
        if self.session and t:
            self.queued_text=(self.queued_text+" "+t).strip()[:4096]
            self.append("\nYou: "+t+"\n");self.text.clear()
    def mute_mic(self,checked):
        if not self.session:return
        try:
            if checked:self.audio.stop_input()
            elif not self.audio.source:self.audio.start_input(self.cfg["mic"])
        except Exception as e:
            self.mute.blockSignals(True);self.mute.setChecked(True);self.mute.blockSignals(False);self.set_status(str(e))
    def mute_playback(self,checked):
        if not self.session or not self.cfg["voice"]:return
        try:
            if checked:self.audio.stop_output()
            elif not self.audio.sink:self.audio.start_output(self.cfg["speaker"])
        except Exception as e:self.set_status(str(e))
    def end_call(self):
        self.timeout.stop();self.tick.stop();self.play_timer.stop();self.session=False;self.connecting=False
        self.pending.clear();self.queued_text="";self.unit=0;self.audio.stop()
        if self.camera:self.camera.stop();self.camera.deleteLater()
        if self.capture:self.capture.deleteLater()
        if self.vsink:self.vsink.deleteLater()
        self.camera=self.capture=self.vsink=None;self.frame=QtGui.QImage()
        if self.wav:self.wav.close();self.wav=None
        if self.ws:
            ws=self.ws;self.ws=None
            if ws.state()==QtNetwork.QAbstractSocket.SocketState.ConnectedState:
                ws.sendTextMessage('{"type":"session.close"}');ws.close()
            else:ws.abort()
            ws.deleteLater()
        self.preview.clear();self.preview.setText("Camera and screen sharing are off");self.level.setValue(0);self.refresh()
        if self.ready:self.set_status("Conversation ended. Server remains loaded.")
    def save_transcript(self):
        self.p["output"].mkdir(parents=True,exist_ok=True)
        name=self.p["output"]/("minicpm_transcript_"+time.strftime("%Y%m%d_%H%M%S")+".txt")
        try:name.write_text(self.transcript.toPlainText(),encoding="utf-8");self.set_status("Saved "+name.name)
        except OSError as e:self.set_status(str(e))
    def kill_process(self,p,tree=False):
        if p.state()==QtCore.QProcess.ProcessState.NotRunning:return
        if tree and os.name=="nt" and p.processId():
            subprocess.Popen(["taskkill","/PID",str(p.processId()),"/T","/F"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        else:
            p.terminate()
            QtCore.QTimer.singleShot(1500,lambda:self.force_kill(p))
    def force_kill(self,p):
        try:
            if p.state()!=QtCore.QProcess.ProcessState.NotRunning:p.kill()
        except RuntimeError:pass
    def unload(self):
        self.end_call();self.health.stop();self.ready=False;self.refresh()
        if self.proc:self.kill_process(self.proc);self.set_status("Unloading model…")
    def shutdown(self):
        self.end_call();self.health.stop()
        for proc in (self.installer,self.proc):
            if proc:
                self.kill_process(proc,tree=(proc is self.installer))
                try:
                    if not proc.waitForFinished(2000):proc.kill();proc.waitForFinished(1000)
                except RuntimeError:pass
    def closeEvent(self,event):
        self.shutdown();super().closeEvent(event)

# A simple factory for a future Chat Apps container.
def create_minicpm_tab(parent=None,fv_root=None):
    return MiniCPMWidget(parent,fv_root)

MiniCPMTab=MiniCPMWidget

if __name__=="__main__":
    app=QtWidgets.QApplication(sys.argv);w=MiniCPMWidget();w.setWindowTitle("FrameVision · MiniCPM-o 5.5 AWQ INT4");w.resize(1100,680);w.show();sys.exit(app.exec())
