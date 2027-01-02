"""Private, standalone GroovaMusic research evaluation UI."""
import sys, os, json, secrets, time, uuid, wave, shutil
from pathlib import Path
from PySide6.QtCore import Qt, QProcess, QTimer, QUrl, QLockFile, QProcessEnvironment
from PySide6.QtGui import QDesktopServices, QTextCursor
from PySide6.QtWidgets import (QApplication,QWidget,QLabel,QLineEdit,QPlainTextEdit,QPushButton,QCheckBox,
    QVBoxLayout,QHBoxLayout,QTabWidget,QMessageBox,QProgressBar,QSpinBox,QFileDialog)

ROOT=Path(__file__).resolve().parents[1]
RT=ROOT/'runtime/fv_groovamusic'
MODEL=ROOT/'models/groovamusic'
OUT=ROOT/'output/audio/groovamusic'
CFG=ROOT/'presets/setsave/groovamusic.json'
LOGS=ROOT/'logs'
TEMP=ROOT/'temp'

def read(p):
    try:
        data=json.loads(p.read_text(encoding='utf-8'))
        return data if isinstance(data,dict) else {}
    except (OSError,ValueError):return {}

def weights():
    info=read(MODEL/'verified.json').get('files',{})
    try:return bool(info) and all((MODEL/k).stat().st_size==v for k,v in info.items())
    except OSError:return False

def open_path(path):
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

def button(title,fn):
    b=QPushButton(title)
    b.clicked.connect(lambda checked=False:fn())
    return b

def row(*widgets):
    layout=QHBoxLayout()
    for w in widgets:
        if w is None:layout.addStretch()
        else:layout.addWidget(w)
    return layout

def message(text):
    label=QLabel(text); label.setWordWrap(True)
    return label

def preview(src,dst):
    # Snapshot complete frames from the growing WAV. Never lock the live file during playback.
    with wave.open(str(src),'rb') as f,wave.open(str(dst),'wb') as g:
        g.setparams(f.getparams())
        if f.getnframes()==0:raise ValueError('Waiting for the first chunk')
        while True:
            data=f.readframes(65536)
            if not data:break
            g.writeframesraw(data)

class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('GroovaMusic  /  Standalone 7')
        self.resize(880,755)
        self.job=None; self.proc=None; self.log=None; self.latest=None; self.cancelled=False
        self.last_preview=TEMP/'preview.wav'
        self.setStyleSheet("""
        QWidget{background:#101820;color:#e5efef;font:10.5pt 'Segoe UI'}
        QLabel#title{font:600 19pt 'Segoe UI';color:#57dac9}
        QTabWidget::pane{border:1px solid #284353}
        QTabBar::tab,QPushButton{background:#172a38;padding:8px 13px;border:1px solid #365364;border-radius:5px}
        QTabBar::tab:selected,QPushButton:hover{background:#1b454c;border-color:#42c7b7}
        QPushButton#main{background:#37cdb6;color:#081d20;font-weight:600}
        QPushButton:disabled,QPushButton#main:disabled{background:#17232b;color:#74858d;border-color:#243642}
        QPlainTextEdit,QSpinBox,QLineEdit{background:#0b131a;border:1px solid #355165;border-radius:5px;padding:7px;selection-background-color:#157669}
        QPlainTextEdit:focus,QLineEdit:focus{border-color:#37cdb6}
        QProgressBar{border:0;background:#233742;max-height:5px} QProgressBar::chunk{background:#37cdb6}
        """)
        root=QVBoxLayout(self);root.setContentsMargins(17,14,17,14);root.setSpacing(10)
        title=QLabel('GroovaMusic');title.setObjectName('title')
        root.addLayout(row(title,None,QLabel('Native CUDA   /   48 kHz stereo')))
        self.tabs=QTabWidget();root.addWidget(self.tabs,1)
        def page(title):
            w=QWidget();layout=QVBoxLayout(w);layout.setSpacing(10);layout.setContentsMargins(15,15,15,15)
            self.tabs.addTab(w,title);return layout
        create=page('Create');setup=page('Setup');logs=page('Log')
        cfg=read(CFG)
        self.stylebox=QPlainTextEdit();self.stylebox.setPlaceholderText('Genre, tempo, instruments, arrangement and vocal character')
        self.stylebox.setPlainText(str(cfg.get('style_prompt','')))
        self.lyrics=QPlainTextEdit();self.lyrics.setPlaceholderText('[verse]\nEnter your own lyrics or leave the box empty for instrumental…\n\n[chorus]')
        self.lyrics.setPlainText(str(cfg.get('lyrics','')))
        create.addWidget(QLabel('Style description'));create.addWidget(self.stylebox,1)
        create.addLayout(row(QLabel('Lyrics'),None,button('Load text…',self.load_text)))
        create.addWidget(self.lyrics,3)
        self.cot=QCheckBox('ABC musical planning');self.cot.setChecked(bool(cfg.get('cot')))
        self.stream=QCheckBox('Streaming decode');self.stream.setChecked(bool(cfg.get('streaming')))
        self.seed=QSpinBox();self.seed.setRange(0,2147483647);self.seed.setSpecialValueText('Random');self.seed.setValue(int(cfg.get('seed',0)))
        self.seed.setMinimumWidth(146)
        create.addLayout(row(self.cot,self.stream,None,QLabel('Seed'),self.seed))
        self.duration=QSpinBox()
        self.duration.setRange(0,400)
        self.duration.setSpecialValueText('Auto')
        self.duration.setSuffix(' s')
        self.duration.setMinimumWidth(118)
        self.duration.setValue(int(cfg.get('duration_seconds',0)))
        self.duration.setToolTip('0 lets the model stop naturally. A fixed length can cut off an ending or cause repetition.')
        self.time_label=QLabel()
        def show_time(seconds):
            self.time_label.setText(f'{seconds//60}:{seconds%60:02d}  •  Fixed length may cut off the ending' if seconds else 'Model chooses when to stop')
        self.duration.valueChanged.connect(show_time)
        show_time(self.duration.value())
        create.addLayout(row(QLabel('Duration'),self.duration,self.time_label,None))
        self.info=message('');create.addWidget(self.info)
        self.listen=button('Play WAV',self.play)
        self.gen=button('Generate',lambda:self.run('generate'));self.gen.setObjectName('main')
        create.addLayout(row(self.listen,button('Stop audio',self.silence),button('Output folder',lambda:open_path(OUT)),None,self.gen))
        self.runtime=message('');self.model=message('')
        setup.addWidget(message('Non-commercial academic research only. Commercial use and production deployment are prohibited.'))
        setup.addLayout(row(button('Read licence',lambda:QDesktopServices.openUrl(QUrl('https://huggingface.co/inclusionAI/GroovaMusic/blob/main/LICENSE.txt'))),
                            button('Official repository',lambda:QDesktopServices.openUrl(QUrl('https://github.com/inclusionAI/GroovaMusic'))),None))
        self.accept=QCheckBox('I accept the research licence for this local evaluation.')
        self.accept.setChecked(cfg.get('accepted') is True);setup.addWidget(self.accept)
        setup.addWidget(self.runtime)
        setup.addWidget(message('Installs the official Producer code, PyTorch 2.9.1 CUDA 12.8, Triton Windows 3.5.1.post21 and a third-party FlashAttention 2.8.3 Windows wheel from mjun0812. The check runs a small CUDA operation.'))
        self.previous=QLineEdit()
        self.previous.setReadOnly(True)
        self.previous.setPlaceholderText('Optional existing models folder • otherwise download')
        self.browse=button('Reuse weights…',self.pick_model)
        self.clear_source=button('Clear',self.previous.clear)
        setup.addLayout(row(self.previous,self.browse,self.clear_source))
        self.install=button('Install / repair GroovaMusic',lambda:self.run('install'))
        self.install.setObjectName('main')
        self.check=button('Check GPU and imports',lambda:self.run('check'))
        setup.addLayout(row(self.install,self.check,None))
        setup.addWidget(self.model)
        self.download=button('Recheck weights only',lambda:self.run('weights'))
        setup.addLayout(row(self.download,button('Model folder',lambda:open_path(MODEL)),None))
        setup.addWidget(message('Use a short local folder path. Allow about 30 GB free for the environment, downloads and cache. Close other GPU models before testing.'))
        setup.addStretch()
        self.console=QPlainTextEdit();self.console.setReadOnly(True);self.console.setMaximumBlockCount(1400)
        logs.addWidget(self.console);logs.addLayout(row(button('Open logs',lambda:open_path(LOGS)),None))
        self.bar=QProgressBar();self.bar.setTextVisible(False);root.addWidget(self.bar)
        self.status=message('');self.cancel=button('Cancel',self.stop)
        root.addLayout(row(self.status,None,self.cancel))
        self.accept.toggled.connect(self.update_buttons)
        self.timer=QTimer(self);self.timer.timeout.connect(self.tick);self.timer.start(600)
        self.update_buttons()
        if not self.gen.isEnabled():self.tabs.setCurrentIndex(1)
        self.status.setText('Ready' if self.gen.isEnabled() else 'Complete Setup to generate.')
        self.info.setText('Streaming allows playback of the decoded portion during generation.')
    def pick_model(self):
        path=QFileDialog.getExistingDirectory(self,'Select the existing models/groovamusic folder')
        if not path:return
        if not (Path(path)/'groova/model.safetensors').is_file():
            QMessageBox.warning(self,'Weights not found','Select the folder containing groova and msvae.')
            return
        self.previous.setText(path)
    def config(self):
        return dict(duration_seconds=self.duration.value(),style_prompt=self.stylebox.toPlainText(),lyrics=self.lyrics.toPlainText(),seed=self.seed.value(),
                    cot=self.cot.isChecked(),streaming=self.stream.isChecked(),accepted=self.accept.isChecked())
    def save(self):
        tmp=CFG.with_suffix('.tmp');tmp.write_text(json.dumps(self.config(),ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(CFG)
    def load_text(self):
        p,_=QFileDialog.getOpenFileName(self,'Load lyrics','','Text files (*.txt *.md)')
        if p:
            try:self.lyrics.setPlainText(Path(p).read_text(encoding='utf-8-sig'))
            except Exception as e:QMessageBox.warning(self,'Cannot load text',str(e))
    def update_buttons(self,*args):
        idle=self.proc is None
        allow=idle and self.accept.isChecked()
        try:ready=(RT/'runtime.ready').read_text().strip()=='native-v4'
        except OSError:ready=False
        self.browse.setEnabled(idle);self.clear_source.setEnabled(idle)
        verified=weights()
        self.install.setEnabled(allow);self.check.setEnabled(allow and (RT/'source/infer.py').exists())
        self.download.setEnabled(allow and ready);self.gen.setEnabled(allow and ready and verified)
        self.accept.setEnabled(idle);self.cancel.setEnabled(not idle and self.job!='install')
        self.runtime.setText('Runtime  •  '+('Installed and checked' if ready else 'Installation required'))
        self.model.setText('Producer weights  •  '+('Verified' if verified else '12.4 GB • import or download'))
        self.bar.setRange(0,1 if idle else 0);self.bar.setValue(0)
        self.tick()
    def tick(self):
        src=self.latest
        if self.job=='generate':
            src=self.pending/'song.wav'
            try:available=src.is_file() and src.stat().st_size>44
            except OSError:available=False
            self.listen.setText('Play decoded audio')
            self.listen.setEnabled(available)
            self.status.setText(f'Generating  •  {int(time.monotonic()-self.started)} s elapsed  •  Seed {self.active_seed}')
        else:
            self.listen.setText('Play WAV');self.listen.setEnabled(bool(src and src.exists()))
    def silence(self):
        import winsound
        winsound.PlaySound(None,0)
    def play(self):
        import winsound
        try:
            self.silence()
            path=self.latest
            if self.job=='generate':
                preview(self.pending/'song.wav',self.last_preview);path=self.last_preview
            winsound.PlaySound(str(path),winsound.SND_FILENAME|winsound.SND_ASYNC|winsound.SND_NODEFAULT)
        except Exception as e: self.info.setText(str(e))
    def run(self,action):
        if self.proc or not self.accept.isChecked():return
        cfg=self.config()
        if action=='generate' and not cfg['style_prompt'].strip():
            self.status.setText('Enter a style description first.');return
        tag=time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]
        python=ROOT/'environments/.groovamusic/Scripts/python.exe'
        if not python.is_file():
            QMessageBox.warning(self,'Missing environment','Run Start GroovaMusic.bat first.')
            return
        args=['-X','utf8','-u',str(RT/'engine.py'),action]
        if action in ('install','weights') and self.previous.text():args.append(self.previous.text())
        try:
            self.save()
            if action=='generate':
                self.silence()
                self.latest=None
                self.active_seed=cfg['seed'] or secrets.randbelow(2147483647)+1
                self.pending=TEMP/tag;self.pending.mkdir()
                self.output=OUT/f'GroovaMusic_{tag}_{self.active_seed}.wav'
                inp=self.pending/'request.json'
                cfg.update(seed=self.active_seed,output=str(self.output))
                inp.write_text(json.dumps(cfg,ensure_ascii=False),encoding='utf-8')
                args.append(str(inp))
                self.info.setText('Generating a new take…')
            else:self.tabs.setCurrentIndex(2)
            self.log=(LOGS/f'groova_{action}_{tag}.log').open('w',encoding='utf-8')
        except OSError as e:QMessageBox.warning(self,'Cannot start',str(e));return
        self.job=action;self.cancelled=False;self.started=time.monotonic()
        self.console.clear()
        self.status.setText({'install':'Installing runtime and weights…','weights':'Downloading and verifying…','check':'Checking CUDA…'}.get(action,'Generating…'))
        p=self.proc=QProcess(self)
        p.setWorkingDirectory(str(ROOT))
        p.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        p.readyReadStandardOutput.connect(self.drain)
        p.finished.connect(self.finished)
        p.errorOccurred.connect(self.error)
        self.update_buttons()
        p.start(str(python),args)
    def drain(self):
        if not self.proc:return
        text=bytes(self.proc.readAllStandardOutput()).decode('utf-8','replace').replace('\r','\n')
        if text:
            if self.job=='install' and 'Step 2/2' in text:
                self.status.setText('Verifying and preparing weights…')
                self.cancel.setEnabled(True)
            self.log.write(text);self.log.flush()
            self.console.moveCursor(QTextCursor.MoveOperation.End);self.console.insertPlainText(text);self.console.ensureCursorVisible()
    def error(self,err):
        if err==QProcess.ProcessError.FailedToStart and self.proc:
            self.log.write(self.proc.errorString());self.finished(-1,None)
    def finished(self,code,how):
        if not self.proc:return
        self.drain()
        self.log.close()
        action=self.job
        self.proc.deleteLater();self.proc=None;self.job=None
        if action=='generate':
            shutil.rmtree(self.pending,ignore_errors=True)
        if action=='generate' and not self.output.is_file():self.info.setText('No new WAV saved.')
        if self.cancelled:self.status.setText('Cancelled')
        elif code or (action=='generate' and not self.output.is_file()):
            self.status.setText('Failed — see Log for details.');self.tabs.setCurrentIndex(2)
        elif action=='generate':
            self.latest=self.output
            repeated='DUPLICATE_AUDIO ' in self.console.toPlainText()
            self.info.setText(('Identical audio to previous WAV  •  ' if repeated else '')+self.output.name)
            self.status.setText(f'Finished in {time.monotonic()-self.started:.1f} s')
        else:
            self.status.setText('Check passed' if action=='check' else 'Finished')
            self.tabs.setCurrentIndex(0 if action in ('install','weights') else 1)
        self.update_buttons()
    def stop(self):
        if not self.proc:return
        if self.job=='install' and not self.cancel.isEnabled():
            # Avoid orphaning an in-progress uv package transaction.
            self.status.setText('Let the current runtime installation finish.');return
        self.cancelled=True
        self.proc.kill()
    def closeEvent(self,event):
        if self.proc:
            event.ignore()
            self.status.setText('Finish or cancel the current task before closing.')
            return
        self.silence()
        try:self.save()
        except OSError as e:print(e)
        event.accept()

def create_widget(parent=None):
    for folder in (LOGS,OUT,TEMP,MODEL,CFG.parent):folder.mkdir(parents=True,exist_ok=True)
    widget=Window()
    if parent is not None:widget.setParent(parent)
    return widget

if __name__=='__main__':
    app=QApplication(sys.argv)
    for folder in (LOGS,OUT,TEMP,MODEL,CFG.parent):folder.mkdir(parents=True,exist_ok=True)
    lock=QLockFile(str(TEMP/'groova.lock'));lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        QMessageBox.warning(None,'GroovaMusic','This test folder already has an open window.')
        sys.exit(1)
    window=create_widget();window.show()
    sys.exit(app.exec())
