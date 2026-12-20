"""FrameVision standalone Magnitude CLI tester. No worker or chat integration."""
from __future__ import annotations
import os, sys, json, shutil, socket, time, threading, queue, subprocess, http.client
from pathlib import Path
from datetime import datetime
from PySide6 import QtCore as C, QtWidgets as W, QtGui as G

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = ROOT / "presets" / "setsave" / "magnitude_test.json"
LOGS = ROOT / "logs"
STORE = ROOT / "models" / "magnitude"
CONFIG = Path.home() / ".magnitude" / "config.json"
API = "/inference/v1"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)

def read_json(path, fallback):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else fallback
    except (OSError, ValueError):
        return fallback

def find_cli():
    candidates = []
    if os.name == "nt":
        candidates.append(Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Programs" / "Magnitude CLI" / "magnitude.exe")
        current = Path.home() / ".magnitude" / "cli" / "current"
        try:
            version = current.read_text().strip()
            if version and "/" not in version and "\\" not in version and version not in (".", ".."):
                candidates.append(current.parent / version / "magnitude.exe")
        except OSError:
            pass
    found = shutil.which("magnitude")
    if found: candidates.append(Path(found))
    return next((str(p) for p in candidates if p.is_file()), "")

def port_open(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=.15):
            return True
    except OSError:
        return False

def json_get(port, path, timeout=4):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        if resp.status != 200: raise RuntimeError(f"HTTP {resp.status}: {resp.read(4096).decode(errors='replace')}")
        return json.loads(resp.read())
    finally:
        conn.close()

def stream_chat(port, payload, events, stop, active):
    """Network I/O runs off the GUI thread; only queue events touch UI."""
    started = time.monotonic()
    first = first_answer = None
    usage = {}
    finish = None
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    active["connection"] = conn
    try:
        conn.request("POST", API + "/chat/completions",
                     body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                     headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        resp = conn.getresponse()
        active["response"] = resp
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {resp.read(8192).decode(errors='replace')}")
        def consume(item, streaming=True):
            nonlocal first, first_answer, usage, finish
            if item.get("error"):
                raise RuntimeError(str(item["error"]))
            if isinstance(item.get("usage"), dict): usage = item["usage"]
            for choice in item.get("choices", []):
                part = choice.get("delta" if streaming else "message", {}) or {}
                reason = part.get("reasoning_content") or part.get("reasoning")
                answer = part.get("content")
                if isinstance(reason, str) and reason:
                    if first is None: first = time.monotonic()
                    events.put(("reason", reason))
                if isinstance(answer, str) and answer:
                    if first is None: first = time.monotonic()
                    if first_answer is None: first_answer = time.monotonic()
                    events.put(("text", answer))
                if choice.get("finish_reason"): finish = choice["finish_reason"]
        if "application/json" in (resp.getheader("Content-Type") or ""):
            consume(json.loads(resp.read()), False)
        else:
            while not stop.is_set():
                raw = resp.readline()
                if not raw: break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"): continue
                value = line[5:].strip()
                if value == "[DONE]": break
                if value:
                    consume(json.loads(value))
        if not stop.is_set() and first is None:
            raise RuntimeError("The server returned no text or reasoning. Check the CLI logs.")
        elapsed = time.monotonic() - started
        events.put(("result", {"elapsed":elapsed, "ttft":None if first is None else first-started,
            "first_answer":None if first_answer is None else first_answer-started, "usage":usage,
            "finish":finish, "cancelled":stop.is_set()}))
    except Exception as exc:
        events.put(("error", "Stopped." if stop.is_set() else str(exc)))
    finally:
        active.clear()
        conn.close()
        events.put(("chat_done", None))

def interrupt_stream(active):
    # Shutdown the TCP socket from a separate thread; no blocking network calls on Qt.
    try:
        conn = active.get("connection")
        sock = getattr(conn, "sock", None)
        if sock is None:
            resp = active.get("response")
            sock = getattr(getattr(getattr(resp,"fp",None),"raw",None),"_sock",None)
        if sock: sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass

class NoWheelSpin(W.QSpinBox):
    def wheelEvent(self, e): e.ignore()
class NoWheelDouble(W.QDoubleSpinBox):
    def wheelEvent(self, e): e.ignore()
class NoWheelCombo(W.QComboBox):
    def wheelEvent(self, e): e.ignore()

class MagnitudeTest(W.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FrameVision — Magnitude CLI test")
        self.resize(1150, 850)
        self.cfg = read_json(SETTINGS, {})
        LOGS.mkdir(parents=True, exist_ok=True)
        self.log_path = LOGS / ("magnitude_test_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".log")
        self.events = queue.Queue()
        self.active = {}
        self.stop_event = threading.Event()
        self.chat_running = False
        self.probe_running = False
        self.command = None
        self.server = None
        self.owned_port = None
        self.ready = False
        self.start_deadline = 0
        self._closed = False
        self._build()
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(100)
        self.log("Ready. Magnitude CLI uses its own native runtime. No FrameVision worker is touched.")
        self.detect()
    def button(self, text, slot, layout):
        btn = W.QPushButton(text)
        btn.clicked.connect(slot)
        layout.addWidget(btn)
        return btn
    def _build(self):
        base = W.QWidget(); self.setCentralWidget(base)
        outer = W.QVBoxLayout(base)
        title = W.QLabel("Magnitude inference tester"); title.setStyleSheet("font-size: 23px; font-weight: 600;")
        outer.addWidget(title)
        self.state = W.QLabel("Not connected"); outer.addWidget(self.state)
        scroll = W.QScrollArea(); scroll.setWidgetResizable(True)
        scroll.setVerticalScrollBarPolicy(C.Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        scroll.setHorizontalScrollBarPolicy(C.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll, 1)
        body = W.QWidget(); scroll.setWidget(body); v = W.QVBoxLayout(body)
        install = W.QGroupBox("1. Runtime"); v.addWidget(install); il = W.QVBoxLayout(install)
        row = W.QHBoxLayout(); il.addLayout(row)
        self.cli = W.QLineEdit(str(self.cfg.get("cli",""))); self.cli.setPlaceholderText("magnitude.exe")
        row.addWidget(self.cli,1); self.button("Browse…",self.browse_cli,row); self.button("Detect",self.detect,row)
        row = W.QHBoxLayout(); il.addLayout(row)
        self.install_btn = self.button("Install CLI / update…", self.install_cli,row)
        self.version_btn = self.button("Check version",lambda: self.run_cli(["--version"]),row)
        self.port = NoWheelSpin(); self.port.setRange(1024,65535); self.port.setValue(int(self.cfg.get("port",10100)))
        row.addWidget(W.QLabel("Local port")); row.addWidget(self.port)
        self.start_btn = self.button("Start / connect",self.start_server,row)
        self.stop_server_btn = self.button("Stop / disconnect",self.disconnect,row)
        note = W.QLabel("Official CLI installer uses your Windows user profile and user PATH. Existing GGUFs stay in their original folders. New Magnitude installs use FrameVision/models/magnitude for downloaded weights. No desktop app or separate Python environment is needed.")
        note.setWordWrap(True); il.addWidget(note)
        model = W.QGroupBox("2. Select an existing GGUF"); v.addWidget(model); ml = W.QVBoxLayout(model)
        row = W.QHBoxLayout(); ml.addLayout(row)
        self.file = W.QLineEdit(str(self.cfg.get("gguf",""))); self.file.setPlaceholderText("Pick a GGUF (first shard for split models) or its folder")
        row.addWidget(self.file,1); self.button("GGUF…",self.browse_file,row); self.button("Folder…",self.browse_folder,row)
        row = W.QHBoxLayout(); ml.addLayout(row)
        self.register_btn = self.button("Register folder + refresh",self.register,row)
        self.refresh_btn = self.button("Refresh model IDs",self.refresh,row)
        self.list_btn = self.button("List / assess models",lambda: self.run_cli(["models","list","--all"]),row)
        self.hardware_btn = self.button("Hardware",lambda: self.run_cli(["hardware"]),row)
        self.web_btn = self.button("Magnitude settings",lambda: G.QDesktopServices.openUrl(C.QUrl(f"http://127.0.0.1:{self.port.value()}")),row)
        row = W.QHBoxLayout(); ml.addLayout(row)
        row.addWidget(W.QLabel("Exact API model ID"))
        self.models = NoWheelCombo(); self.models.setEditable(True); self.models.setInsertPolicy(W.QComboBox.InsertPolicy.NoInsert)
        self.models.setCurrentText(str(self.cfg.get("model",""))); row.addWidget(self.models,1)
        row = W.QHBoxLayout(); ml.addLayout(row)
        self.context = NoWheelCombo(); self.context.addItems(["auto","4k","8k","16k","32k","48k","64k","128k","256k"])
        self.context.setCurrentText(str(self.cfg.get("context","32k"))); row.addWidget(W.QLabel("Context")); row.addWidget(self.context)
        self.context_btn = self.button("Apply context",self.apply_context,row)
        self.drafter = NoWheelCombo(); self.drafter.addItems(["auto","none"]); self.drafter.setCurrentText(str(self.cfg.get("drafter","auto")))
        row.addWidget(W.QLabel("Drafter")); row.addWidget(self.drafter)
        self.draft_btn = self.button("Apply drafter",self.apply_drafter,row)
        self.load_btn = self.button("Load / warm up", lambda: self.model_command("load"),row)
        self.unload_btn = self.button("Unload",lambda: self.model_command("stop"),row)
        test = W.QGroupBox("3. Test output and benchmark"); v.addWidget(test); tl = W.QVBoxLayout(test)
        row = W.QHBoxLayout(); tl.addLayout(row)
        self.max_tokens=NoWheelSpin(); self.max_tokens.setRange(1,65536); self.max_tokens.setValue(int(self.cfg.get("max_tokens",4096)))
        row.addWidget(W.QLabel("Max output tokens")); row.addWidget(self.max_tokens)
        self.temperature=NoWheelDouble(); self.temperature.setRange(0,2); self.temperature.setDecimals(2); self.temperature.setSingleStep(.05); self.temperature.setValue(float(self.cfg.get("temperature",.7)))
        row.addWidget(W.QLabel("Temperature")); row.addWidget(self.temperature)
        self.usage = W.QCheckBox("Request token usage"); self.usage.setChecked(bool(self.cfg.get("usage",True))); self.usage.setToolTip("Ask for standard OpenAI stream usage. If rejected by your Magnitude version, turn this off."); row.addWidget(self.usage)
        self.think=NoWheelCombo(); self.think.addItems(["Model default","Try thinking off","Try thinking on"]); self.think.setToolTip("Experimental reasoning_effort parameter; not every model or Magnitude release implements it."); row.addWidget(self.think)
        self.prompt = W.QPlainTextEdit(str(self.cfg.get("prompt","Tell me a long story about a beautiful princess in a medieval castle. Tell it as the storyteller.")))
        self.prompt.setMinimumHeight(98); tl.addWidget(self.prompt)
        self.stats = W.QLabel("Run a test to measure first-token latency and throughput."); self.stats.setWordWrap(True); tl.addWidget(self.stats)
        self.answer = W.QPlainTextEdit(); self.answer.setReadOnly(True); self.answer.setMinimumHeight(260); tl.addWidget(self.answer)
        self.reason = W.QPlainTextEdit(); self.reason.setReadOnly(True); self.reason.setPlaceholderText("Reasoning, if separately returned by the backend"); self.reason.setMaximumHeight(130); tl.addWidget(self.reason)
        lg = W.QGroupBox("Logs"); v.addWidget(lg); ll = W.QVBoxLayout(lg)
        self.logs = W.QPlainTextEdit(); self.logs.setReadOnly(True); self.logs.setMinimumHeight(150); self.logs.document().setMaximumBlockCount(2000); ll.addWidget(self.logs)
        footer = W.QHBoxLayout(); outer.addLayout(footer)
        self.button("Open logs", lambda: G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(str(LOGS))),footer)
        self.button("Save settings",self.save,footer); footer.addStretch(1)
        self.send_btn = self.button("Run test",self.send,footer)
        self.cancel_btn = self.button("Stop response",self.cancel,footer)
        self.button("Close",self.close,footer)
        self.sync()
    def log(self, text):
        text = str(text).rstrip()
        if not text:return
        self.logs.appendPlainText(text)
        try:
            with self.log_path.open("a",encoding="utf-8") as f: f.write(text+"\n")
        except OSError: pass
    def save(self):
        try:
            save_json(SETTINGS, {"cli":self.cli.text(),"gguf":self.file.text(),"model":self.models.currentText(),"port":self.port.value(),"context":self.context.currentText(),"drafter":self.drafter.currentText(),"max_tokens":self.max_tokens.value(),"temperature":self.temperature.value(),"usage":self.usage.isChecked(),"prompt":self.prompt.toPlainText()})
        except OSError as exc: self.log(f"Settings error: {exc}")
    def detect(self):
        if not Path(self.cli.text()).is_file():
            self.cli.setText(find_cli())
        self.log(f"CLI: {self.cli.text() or 'not installed'}")
        self.sync()
    def browse_cli(self):
        p,_=W.QFileDialog.getOpenFileName(self,"Select Magnitude executable",self.cli.text(),"Executable (*.exe)")
        if p:self.cli.setText(p); self.save()
    def browse_file(self):
        old=Path(self.file.text()) if self.file.text() else ROOT/"models"
        p,_=W.QFileDialog.getOpenFileName(self,"Choose an existing GGUF",str(old.parent if old.is_file() else old),"GGUF files (*.gguf)")
        if p:self.file.setText(p); self.save()
    def browse_folder(self):
        old=Path(self.file.text()) if self.file.text() else ROOT/"models"
        p=W.QFileDialog.getExistingDirectory(self,"Choose model folder",str(old.parent if old.is_file() else old))
        if p:self.file.setText(p); self.save()
    def env(self):
        e=C.QProcessEnvironment.systemEnvironment(); e.insert("MAGNITUDE_PORT",str(self.port.value())); return e
    def prepare_fresh_config(self):
        if CONFIG.exists(): return
        STORE.mkdir(parents=True,exist_ok=True)
        data={"autoDownloadUpdates":False,"network":{"enabled":False}}
        old_models=CONFIG.parent/"models"
        if not old_models.exists() or not any(old_models.iterdir()):
            data["modelsDirectory"]=str(STORE)
        save_json(CONFIG,data)
        self.log(f"Created native settings {CONFIG}; downloads: {data.get('modelsDirectory',str(old_models))}")
    def install_cli(self):
        if os.name!="nt":
            W.QMessageBox.warning(self,"Windows helper","Use Magnitude's documented installer for your OS."); return
        if self.ready or self.server or port_open(self.port.value()):
            W.QMessageBox.warning(self,"Stop server","Stop Magnitude before installing or updating."); return
        if W.QMessageBox.question(self,"Official Magnitude installer","Run the official CLI-only Windows installer from magnitude.dev? It installs into your user profile and adds the launcher to your user PATH. No models are downloaded by this installer.") != W.QMessageBox.StandardButton.Yes:return
        try:self.prepare_fresh_config()
        except Exception as exc:
            W.QMessageBox.warning(self,"Cannot prepare settings",str(exc));return
        # Run the vendor's checksum- and publisher-verifying installer; don't bypass its checks.
        self.run_process("powershell.exe",["-NoProfile","-NonInteractive","-Command","$ErrorActionPreference='Stop'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; & ([scriptblock]::Create((Invoke-RestMethod 'https://magnitude.dev/install.ps1')))"],self.install_finished)
    def install_finished(self,ok):
        if ok:
            self.detect()
            try:self.prepare_fresh_config()
            except Exception as exc:self.log(f"Native settings not changed: {exc}")
            if self.cli.text():self.run_cli(["--version"])
        self.save()
    def run_process(self, program, args, callback=None):
        if self.command or self.chat_running:return
        p=C.QProcess(self); self.command=p
        p.setProcessChannelMode(C.QProcess.ProcessChannelMode.MergedChannels)
        p.setProcessEnvironment(self.env()); p.setWorkingDirectory(str(ROOT))
        self.log("RUN: "+program+" "+subprocess.list2cmdline(args))
        p.readyReadStandardOutput.connect(lambda: self.log(bytes(p.readAllStandardOutput()).decode("utf-8",errors="replace")))
        def finished(code,status):
            if self.command is not p:return
            self.log(bytes(p.readAllStandardOutput()).decode("utf-8",errors="replace"))
            self.log("Exit code: "+str(code)); self.command=None; p.deleteLater(); self.sync()
            if callback:callback(code==0 and status==C.QProcess.ExitStatus.NormalExit)
        def error(err):
            if err==C.QProcess.ProcessError.FailedToStart and self.command is p:
                self.log(p.errorString()); self.command=None; p.deleteLater(); self.sync()
                if callback:callback(False)
        p.finished.connect(finished); p.errorOccurred.connect(error)
        p.start(program,args); self.sync()
    def run_cli(self,args,callback=None):
        cli=self.cli.text().strip()
        if not Path(cli).is_file():
            W.QMessageBox.warning(self,"Missing CLI","Install Magnitude or select magnitude.exe."); return
        self.run_process(cli,args,callback)
    def start_server(self):
        if self.command or self.chat_running or self.server:return
        self.ready=False
        if port_open(self.port.value()):
            self.log("Port already in use; checking for a compatible Magnitude server. It will not be owned/stopped by this helper.")
            self.start_deadline=time.monotonic()+15; self.probe(); self.sync();return
        cli=self.cli.text().strip()
        if not Path(cli).is_file():
            W.QMessageBox.warning(self,"Missing CLI","Install Magnitude first.");return
        try:
            self.prepare_fresh_config()
            native=json.loads(CONFIG.read_text(encoding="utf-8-sig"))
            if native.get("network",{}).get("enabled"):
                raise ValueError("Magnitude network access is enabled. Turn it off in its settings before starting the local test server.")
            if native.get("autoDownloadUpdates",True):
                if W.QMessageBox.question(self,"Disable automatic updates?","Magnitude may automatically update while serving. Disable automatic downloads in its native configuration for this test?") == W.QMessageBox.StandardButton.Yes:
                    native["autoDownloadUpdates"]=False; save_json(CONFIG,native)
        except Exception as exc:
            W.QMessageBox.warning(self,"Cannot start",str(exc));return
        p=C.QProcess(self); self.server=p; self.owned_port=self.port.value()
        p.setProcessChannelMode(C.QProcess.ProcessChannelMode.MergedChannels)
        p.setProcessEnvironment(self.env()); p.setWorkingDirectory(str(ROOT))
        p.readyReadStandardOutput.connect(lambda: self.log(bytes(p.readAllStandardOutput()).decode("utf-8",errors="replace")))
        def ended(*args):
            if self.server is p:
                self.log(bytes(p.readAllStandardOutput()).decode("utf-8",errors="replace"))
                self.log("Owned Magnitude server exited."); self.server=None; self.owned_port=None; self.ready=False; self.start_deadline=0
                p.deleteLater(); self.sync()
        p.finished.connect(ended)
        p.errorOccurred.connect(lambda err: ended() if err==C.QProcess.ProcessError.FailedToStart else None)
        self.start_deadline=time.monotonic()+180
        self.log("Starting "+cli+" serve"); p.start(cli,["serve"]); self.sync()
    def disconnect(self):
        if self.server:self.stop_server()
        else:
            self.cancel();self.ready=False;self.start_deadline=0;self.log("Disconnected; external server left running.");self.sync()
    def stop_server(self):
        if not self.server:return
        self.cancel()
        p=self.server
        pid=p.processId()
        if pid and os.name=="nt":
            # Kill only the process tree that this helper started, not other Magnitude instances.
            try:subprocess.run(["taskkill","/PID",str(pid),"/T","/F"],creationflags=CREATE_NO_WINDOW,timeout=5,capture_output=True)
            except (OSError,subprocess.TimeoutExpired):p.kill()
        else:p.kill()
        if p.state()!=C.QProcess.ProcessState.NotRunning:p.kill()
        self.ready=False; self.start_deadline=0; self.sync()
    def probe(self, explicit=False):
        if self.probe_running:return
        self.probe_running=True; port=self.port.value()
        def work():
            try:
                data=json_get(port, API+"/models")
                if not isinstance(data,dict) or not isinstance(data.get("data"),list):raise ValueError("Unexpected models response")
                self.events.put(("models",(port,[x["id"] for x in data["data"] if isinstance(x,dict) and isinstance(x.get("id"),str)])))
            except Exception as exc:self.events.put(("probe_error",(port,str(exc),explicit)))
        threading.Thread(target=work,daemon=True).start()
    def refresh(self):
        self.probe(True)
    def register(self):
        path=Path(self.file.text().strip())
        if not self.file.text().strip() or not path.exists():
            W.QMessageBox.warning(self,"Select a file","Choose a valid GGUF file or folder first.");return
        if path.is_file() and path.suffix.lower()!=".gguf":
            W.QMessageBox.warning(self,"Select a GGUF","Choose a GGUF file, not a projector or other file type.");return
        folder=(path.parent if path.is_file() else path).resolve()
        self.save()
        self.run_cli(["models","folders","add",str(folder)],lambda ok:self.refresh() if ok else self.log("If the folder was already registered, refresh models manually."))
    def model_id(self):
        m=self.models.currentText().strip()
        if not m: W.QMessageBox.warning(self,"Select model","Refresh model IDs and select the exact ID returned by Magnitude.")
        return m
    def model_command(self,action):
        m=self.model_id()
        if m:self.run_cli(["models",action,m],lambda ok:self.refresh())
    def apply_context(self):
        m=self.model_id()
        if m:self.run_cli(["models","context",m,self.context.currentText()])
    def apply_drafter(self):
        m=self.model_id()
        if m:self.run_cli(["models","drafter",m,self.drafter.currentText()])
    def send(self):
        m=self.model_id()
        prompt=self.prompt.toPlainText().strip()
        if not self.ready or self.chat_running or not m or not prompt:return
        self.save(); self.answer.clear(); self.reason.clear(); self.stats.setText("Waiting for first token (cold load may take longer)…")
        payload={"model":m,"messages":[{"role":"user","content":prompt}],"max_tokens":self.max_tokens.value(),"temperature":self.temperature.value(),"stream":True}
        if self.usage.isChecked():payload["stream_options"]={"include_usage":True}
        if self.think.currentIndex():payload["reasoning_effort"]="none" if self.think.currentIndex()==1 else "high"
        self.stop_event=threading.Event(); self.chat_running=True
        self.log(f"Test model: {m}; max_tokens={payload['max_tokens']}; temperature={payload['temperature']}; reasoning_effort={payload.get('reasoning_effort','default')}")
        threading.Thread(target=stream_chat,args=(self.port.value(),payload,self.events,self.stop_event,self.active),daemon=True).start(); self.sync()
    def cancel(self):
        if self.chat_running:
            self.stop_event.set()
            threading.Thread(target=interrupt_stream,args=(self.active,),daemon=True).start()
            self.stats.setText("Stopping request…")
    def add_text(self,widget,text):
        widget.moveCursor(G.QTextCursor.MoveOperation.End); widget.insertPlainText(text); widget.ensureCursorVisible()
    def tick(self):
        for _ in range(500):
            try:kind,data=self.events.get_nowait()
            except queue.Empty:break
            if kind=="models":
                self.probe_running=False;port,ids=data
                if port!=self.port.value():continue
                was=self.ready;self.ready=True;self.start_deadline=0
                old=self.models.currentText();self.models.clear();self.models.addItems(ids)
                if old in ids:self.models.setCurrentText(old)
                else:
                    name=Path(self.file.text()).stem.lower()
                    matches=[x for x in ids if name and name in x.lower()]
                    if len(matches)==1:self.models.setCurrentText(matches[0])
                    elif len(ids)==1:self.models.setCurrentText(ids[0])
                    else:self.models.setCurrentText("")
                self.log(f"Connected: {len(ids)} model IDs. Select the matching GGUF/quant explicitly.")
                self.sync()
            elif kind=="probe_error":
                self.probe_running=False;port,err,explicit=data
                if port==self.port.value() and explicit:self.log("Refresh failed: "+err)
                if port==self.port.value() and not self.start_deadline:self.ready=False;self.sync()
            elif kind=="text":self.add_text(self.answer,data)
            elif kind=="reason":self.add_text(self.reason,data)
            elif kind=="result":
                t=data["elapsed"]; tt=data["ttft"]; fa=data["first_answer"]; u=data["usage"]
                stats=f"Total: {t:.2f}s"
                if tt is not None:stats+=f" | First token: {tt:.2f}s"
                if fa is not None:stats+=f" | First answer: {fa:.2f}s"
                n=u.get("completion_tokens")
                if isinstance(n,int) and n>=0:
                    stats+=f" | {n} completion tokens | {n/max(t,.001):.1f} tok/s end-to-end"
                else:stats+=" | Token count not supplied by server"
                if data["finish"]:stats+=" | Finish: "+str(data["finish"])
                if data["cancelled"]:stats+=" | Cancelled"
                self.stats.setText(stats);self.log(stats)
            elif kind=="error":self.stats.setText(data); self.log(data)
            elif kind=="chat_done":self.chat_running=False;self.sync()
        # Poll only during initial startup. A manual refresh handles asynchronous model assessment.
        if self.start_deadline:
            if time.monotonic()>self.start_deadline:
                self.start_deadline=0;self.log("Server readiness timed out. Check logs, then Refresh model IDs.");self.sync()
            elif not self.probe_running and int(time.monotonic()*10)%10<2:self.probe()
    def sync(self):
        busy=bool(self.command) or self.chat_running
        self.state.setText("Connected to Magnitude" if self.ready else ("Starting / checking local server…" if self.start_deadline else "Not connected"))
        for b in (self.register_btn,self.list_btn,self.hardware_btn,self.context_btn,self.draft_btn,self.load_btn,self.unload_btn,self.send_btn): b.setEnabled(self.ready and not busy)
        self.refresh_btn.setEnabled(not busy);self.install_btn.setEnabled(not busy and not self.server and not self.ready)
        self.version_btn.setEnabled(not busy); self.start_btn.setEnabled(not busy and not self.server and not self.start_deadline)
        self.stop_server_btn.setEnabled((bool(self.server) or self.ready) and not self.command);self.cancel_btn.setEnabled(self.chat_running)
        self.port.setEnabled(not busy and not self.server and not self.ready and not self.start_deadline)
    def closeEvent(self,event):
        if self.command:
            W.QMessageBox.information(self,"Operation running","Wait for the current CLI operation before closing.");event.ignore();return
        self.save();self.cancel();self.stop_server();self.timer.stop();event.accept()

if __name__=="__main__":
    app=W.QApplication(sys.argv)
    win=MagnitudeTest();win.showMaximized();sys.exit(app.exec())
