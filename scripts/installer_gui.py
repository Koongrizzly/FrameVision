"""FrameVision setup. Run with the isolated interpreter from install_menu.bat."""
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / 'presets' / 'bin'


def check():
    missing = []
    def report(name, value, needed=False):
        print(f'{name:20} {value or "Not found"}')
        if needed and not value:
            missing.append(name)

    def probe(*cmd):
        try:
            p = subprocess.run(cmd, capture_output=True, timeout=12, text=True,
                               errors='replace', creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if p.returncode == 0:
                return p.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass

    print('FVSTEP 1 3 Checking this computer')
    report('Location', ROOT)
    report('Free space', f'{shutil.disk_usage(ROOT).free / 2**30:.1f} GiB on the installation drive')
    report('Setup Python',sys.version.split()[0])
    report('Git',shutil.which('git'), True)
    report('Conda (optional)',shutil.which('conda'))
    report('NVIDIA GPU',probe('nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'), True)
    print('FVSTEP 2 3 Checking FrameVision and its environment')
    report('Application', 'Present' if (ROOT/'framevision_run.py').is_file() else None, True)
    py = ROOT/'.venv/Scripts/python.exe'
    report('App Python',probe(str(py),'-B','-c','import sys; print(sys.version.split()[0])'),True)
    if py.is_file():
        for pkg in ('PySide6','torch','torchvision','torchaudio','psutil','transformers'):
            report(pkg,probe(str(py),'-B','-c',f'from importlib.metadata import version;print(version("{pkg}"))'),True)
    print('FVSTEP 3 3 Checking portable tools')
    for exe in ('aria2c','ffmpeg','ffplay','ffprobe','sd-cli','llama/llama-server'):
        report(exe,'Present' if (BIN/(exe+'.exe')).is_file() else None,True)
    audio = BIN/'audio/audiocpp_cli.exe'
    report('audio.cpp (YuE2)', 'Present' if audio.is_file() else None, True)
    report('JavaScript (Node)',next((p for p in (BIN/'node/node.exe',BIN/'node.exe') if p.is_file()),shutil.which('node')))
    print('Review: '+', '.join(missing) if missing else 'All listed essentials detected.')
    return 0


if __name__ == '__main__' and '--check' in sys.argv:
    sys.exit(check())

from PySide6.QtCore import Qt, QProcess, QProcessEnvironment, QTimer, QLockFile, QVariantAnimation
from PySide6.QtGui import QPainter, QColor, QPixmap, QLinearGradient
from PySide6.QtWidgets import (QApplication, QWidget, QLabel, QPushButton, QVBoxLayout,
                               QHBoxLayout, QProgressBar, QPlainTextEdit, QMessageBox, QFrame)

STYLE = """
QWidget {color:#ebf6f7; font: 10pt "Segoe UI"; }
QMessageBox, QMessageBox QLabel, QMessageBox QDialogButtonBox {
    background-color:#081b25; color:#f4fafb;
}
QMessageBox QPushButton {color:#ffffff;background-color:#143747;border:2px solid #477182;min-width:65px}
QMessageBox QPushButton:hover, QMessageBox QPushButton:focus {border-color:#54e2c6;background-color:#155054}
QFrame#panel {background:rgba(4,17,25,235);border:1px solid #285057;border-radius:18px}
QLabel#brand {color:#62ead5;font:bold 10pt "Segoe UI";letter-spacing:2px}
QLabel#title {font:bold 23pt "Segoe UI"}
QLabel#hint {color:#bdd1d8}
QPushButton {background:#102e3b;border:1px solid #335361;border-radius:9px;padding:10px 15px}
QPushButton:hover {background:#174655;border-color:#56e3cd}
QPushButton:disabled {background:#0e2028;color:#899fa8;border-color:#203942}
QPushButton#primary:enabled {background:#54e2c6;color:#052320;font-weight:bold}
QPushButton#primary:hover {background:#90f4dd}
QProgressBar {background:#203c46;border:0;border-radius:4px}
QProgressBar::chunk {background:#50dfc4;border-radius:4px}
QPlainTextEdit {background:#031017;color:#c4e0e5;font:10pt Consolas;border:1px solid #26424b;padding:6px;border-radius:7px}
"""


class Setup(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('FrameVision  •  Setup')
        self.resize(960,650)
        self.setMinimumSize(700,500)
        self.setWindowIcon(QApplication.windowIcon())
        self.setStyleSheet(STYLE)
        self.pics = [p for p in (ROOT/'presets/startup').glob('*') if p.suffix.lower() in ('.jpg','.jpeg')]
        random.shuffle(self.pics)
        self.pic = self.old = QPixmap()
        self.alpha = 1.
        self.fade = QVariantAnimation(self)
        self.fade.setStartValue(0.)
        self.fade.setEndValue(1.)
        self.fade.setDuration(950)
        self.fade.valueChanged.connect(self.blend)
        self.rotate()
        self.slides = QTimer(self)
        self.slides.timeout.connect(self.rotate)
        self.slides.start(18000)
        self.job = None
        self.clock = QTimer(self)
        self.clock.timeout.connect(self.tick)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(30,26,30,26)
        outer.addStretch(1)
        panel = QFrame(objectName='panel')
        outer.addWidget(panel)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(25,21,25,22)
        layout.setSpacing(12)
        top = QHBoxLayout()
        top.addWidget(QLabel('FRAMEVISION   /   SETUP',objectName='brand'))
        top.addStretch()
        self.elapsed = QLabel('')
        top.addWidget(self.elapsed)
        layout.addLayout(top)
        self.title = QLabel('Set up FrameVision',objectName='title')
        self.title.setWordWrap(True)
        layout.addWidget(self.title)
        self.hint = QLabel('Check this computer, repair an existing installation or install the full NVIDIA version.',objectName='hint')
        self.hint.setWordWrap(True)
        self.hint.setTextFormat(Qt.PlainText)
        layout.addWidget(self.hint)
        self.bar = QProgressBar()
        self.bar.setFixedHeight(8)
        self.bar.setTextVisible(False)
        layout.addWidget(self.bar)
        self.bar.hide()
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(2000)
        self.log.setMinimumHeight(90)
        self.log.setMaximumHeight(220)
        layout.addWidget(self.log)
        self.log.hide()
        choices = QHBoxLayout()
        layout.addLayout(choices)
        self.buttons = []
        for mode, name in [('check','Check system'),('core','Repair'),('cuda','Full install')]:
            button = QPushButton(name)
            if mode=='cuda':
                button.setObjectName('primary')
            button.clicked.connect(lambda _, m=mode:self.begin(m))
            choices.addWidget(button,1)
            self.buttons.append(button)
        self.details = QPushButton('Show log')
        self.details.clicked.connect(lambda:self.showlog(self.log.isHidden()))
        self.launch = QPushButton('Start FrameVision')
        self.launch.clicked.connect(self.open_app)
        self.launch.hide()
        self.details.hide()
        layout.addWidget(self.details)
        layout.addWidget(self.launch)

    def blend(self,x):
        self.alpha=x
        self.update()

    def rotate(self):
        for _ in range(len(self.pics)):
            path=self.pics.pop(0)
            pix=QPixmap(str(path))
            if not pix.isNull():
                self.pics.append(path)
                self.old,self.pic=self.pic,pix
                if not self.old.isNull() and len(self.pics)>1:
                    self.fade.start()
                return

    def paintEvent(self,event):
        p=QPainter(self)
        gradient=QLinearGradient(0,0,self.width(),self.height())
        gradient.setColorAt(0,QColor('#155064'))
        gradient.setColorAt(1,QColor('#050a17'))
        p.fillRect(self.rect(),gradient)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        for pix,opacity in ((self.old,1.),(self.pic,self.alpha)):
            if pix.isNull() or (pix is self.old and self.alpha>=1):
                continue
            p.setOpacity(opacity)
            factor=max(self.width()/pix.width(),self.height()/pix.height())
            w,h=round(pix.width()*factor),round(pix.height()*factor)
            p.drawPixmap((self.width()-w)//2,(self.height()-h)//2,w,h,pix)
        p.end()

    def showlog(self,show):
        self.log.setVisible(show)
        self.details.setText('Hide log' if show else 'Show log')

    def tick(self):
        seconds=int(time.monotonic()-self.started)
        self.elapsed.setText(f'{seconds//60:02}:{seconds%60:02}')

    def begin(self,mode):
        if self.job:
            return
        if mode!='check':
            note=('Repair updates core packages and checks the entire tools and models bundle. It skips the CUDA stack.'
                  if mode=='core' else 'Full install includes the CUDA stack, AI packages, tools and bundled models.')
            note+='\n\nIncludes audio.cpp for music tools (about 1.1 GB if needed). Music models download separately.'
            note+='\n\nClose FrameVision and the worker first. Setup may install Python and Git, download several GB and replace the old default Qwen3-VL describer folder.\n\nContinue?'
            if QMessageBox.question(self,'Confirm setup',note,QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
                return
        self.mode=mode
        self.started=time.monotonic()
        self.tick()
        self.clock.start(1000)
        self.launch.hide()
        self.details.show()
        self.log.clear()
        self.showlog(mode=='check')
        self.title.setText('Preparing…')
        self.hint.setText('Reading local installation details…')
        self.bar.show()
        self.bar.setRange(0,0)
        self.pending=''
        self.warnings=False
        for button in self.buttons:
            button.setEnabled(False)
        proc=self.job=QProcess(self)
        proc.setWorkingDirectory(str(ROOT))
        proc.setProcessChannelMode(QProcess.MergedChannels)
        env=QProcessEnvironment.systemEnvironment()
        env.insert('PYTHONIOENCODING','utf-8')
        proc.setProcessEnvironment(env)
        proc.readyReadStandardOutput.connect(self.read)
        proc.finished.connect(self.done)
        proc.errorOccurred.connect(self.error)
        if mode=='check':
            proc.start(sys.executable,['-u',str(Path(__file__).resolve()),'--check'])
        else:
            proc.start(os.environ.get('COMSPEC','cmd.exe'),['/d','/c','install_menu.bat','--gui-'+mode])

    def error(self,err):
        if err==QProcess.FailedToStart:
            self.log.appendPlainText(self.job.errorString())
            self.done(-1,QProcess.CrashExit)

    def read(self,flush=False):
        data=self.pending+bytes(self.job.readAllStandardOutput()).decode('utf-8','replace')
        lines=data.replace('\r','\n').split('\n')
        self.pending='' if flush else lines.pop()
        for line in lines:
            line=re.sub(r'\x1b\[[0-9;]*m','',line).strip()
            if not line:
                continue
            self.log.appendPlainText(re.sub(r'^FVSTEP (\d+) (\d+) ', r'Step \1/\2  ',line))
            if line.startswith('FVSTEP '):
                _,i,n,stage=line.split(' ',3)
                self.title.setText(stage)
                self.bar.setRange(0,int(n))
                self.bar.setValue(int(i)-1)
                self.hint.setText(f'Step {i} of {n}')
            else:
                if re.search(r'\[(warn(ing)?|fail|error)\]|\berror:|^warning:',line,re.I):
                    self.warnings=True
                self.hint.setText(f'Step {self.bar.value()+1} of {self.bar.maximum()}   ·   {line[:85]}' if self.bar.maximum() else line[:85])

    def done(self,code,status):
        self.read(True)
        self.clock.stop()
        self.job.deleteLater()
        self.job=None
        for b in self.buttons:
            b.setEnabled(True)
        if status==QProcess.NormalExit and code==0 and self.bar.maximum() and self.bar.value()==self.bar.maximum()-1:
            self.bar.setValue(self.bar.maximum())
            if self.mode=='check':
                self.title.setText('Check complete')
                self.hint.setText(self.log.toPlainText().splitlines()[-1])
                self.log.verticalScrollBar().setValue(0)
            else:
                self.title.setText('Finished with warnings' if self.warnings else 'Setup finished')
                self.hint.setText('Review the log for details. Optional downloads may need attention.')
                self.showlog(self.warnings)
                self.launch.show()
        else:
            self.bar.hide()
            self.title.setText('Setup stopped')
            self.hint.setText(f'Exit code {code}. See the output below and logs/install.log.')
            self.showlog(True)

    def open_app(self):
        subprocess.Popen([os.environ.get('COMSPEC','cmd.exe'),'/d','/c','start.bat'],cwd=ROOT)
        self.close()

    def closeEvent(self,event):
        if self.job:
            event.ignore()
            QMessageBox.information(self,'Setup running','Wait for the current operation to finish before closing setup.')


if __name__=='__main__':
    app=QApplication(sys.argv)
    lock=QLockFile(str(ROOT/'logs/installer_gui.lock'))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        QMessageBox.warning(None,'FrameVision','Another setup window is open or the setup lock is unavailable.')
        sys.exit(0)
    win=Setup()
    win.show()
    sys.exit(app.exec())
