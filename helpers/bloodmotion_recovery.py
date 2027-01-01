"""Nonblocking Windows diagnostics with explicit in-app consent."""
from pathlib import Path
import shutil
import os, re
from PySide6 import QtCore as C, QtWidgets as W

ROOT = Path(__file__).resolve().parents[1]

class Recovery(W.QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle('BloodMotion · Model recovery')
        self.resize(620, 430)
        layout = W.QVBoxLayout(self)
        self.title = W.QLabel('Checking the model lock and Magnitude port 10100…')
        self.title.setWordWrap(True)
        layout.addWidget(self.title)
        self.report = W.QPlainTextEdit()
        self.report.setReadOnly(True)
        layout.addWidget(self.report)
        self.stop = W.QPushButton()
        self.stop.setAutoDefault(False)
        self.stop.hide()
        layout.addWidget(self.stop)
        self.stop.clicked.connect(lambda: self.answer(True))
        self.cancel = W.QPushButton('Close')
        self.cancel.setDefault(True)
        layout.addWidget(self.cancel)
        self.cancel.clicked.connect(self.reject)
        self.proc = C.QProcess(self)
        self.proc.setWorkingDirectory(str(ROOT))
        self.proc.setProcessChannelMode(C.QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.read)
        self.proc.finished.connect(self.done_check)
        self.proc.errorOccurred.connect(self.error)
        self.timer = C.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.timeout)
        self.buffer = b''
        self.pending = ''
        self.failed = False

    def start(self):
        shell = (shutil.which('powershell.exe') or shutil.which('pwsh.exe') or ROOT / 'presets/bin/PowerShell/pwsh.exe')
        script = ROOT/'presets/extra_env/Recover_BloodMotion.ps1'
        if not Path(shell).is_file():
            self.title.setText('Installing portable PowerShell for recovery...')
            self.setup_cancelled = False
            self.setup = C.QProcess(self)
            self.setup.setWorkingDirectory(str(script.parent))
            self.setup.setProcessChannelMode(C.QProcess.MergedChannels)
            self.setup.readyReadStandardOutput.connect(self.read_setup)
            self.setup.finished.connect(self.setup_finished)
            self.setup.errorOccurred.connect(lambda _: self.report.appendPlainText(self.setup.errorString()))
            self.setup.start(os.environ.get('ComSpec', 'cmd.exe'), ['/d', '/c', 'resolve_powershell.cmd'])
            return
        self.timer.start(45000)
        self.proc.start(str(shell), ['-NoProfile','-NonInteractive','-ExecutionPolicy','Bypass','-File',str(script),'-Gui'])

    def read_setup(self):
        self.report.insertPlainText(bytes(self.setup.readAllStandardOutput()).decode('utf8', 'replace'))

    def setup_finished(self, code, status):
        self.read_setup()
        if self.setup_cancelled:
            super().reject()
            return
        if code or status != C.QProcess.NormalExit or not (ROOT / 'presets/bin/PowerShell/pwsh.exe').is_file():
            self.title.setText('PowerShell setup failed. Retry recovery.')
            return
        self.title.setText('Checking the model lock and Magnitude port 10100...')
        self.start()

    def read(self):
        self.buffer += bytes(self.proc.readAllStandardOutput())
        while b'\n' in self.buffer:
            raw, self.buffer = self.buffer.split(b'\n',1)
            line = raw.decode('utf8','replace').rstrip('\r')
            match = re.fullmatch(r'FV_CONFIRM (STOP|UNLOAD) ([1-9][0-9]*)',line)
            if not match:
                self.report.appendPlainText(line)
                continue
            action, pid = match.groups()
            self.timer.stop()
            self.pending = 'STOP '+pid if action=='STOP' else 'UNLOAD'
            server = 'Magnitude' if action=='STOP' else 'orphaned BloodMotion server'
            self.title.setText('Stopping this server interrupts every client using it. Leave it running if another job is active.')
            self.stop.setText(f'Stop {server} (PID {pid})')
            self.stop.show()
            self.cancel.setText('Leave running')
            self.cancel.setFocus()

    def answer(self, approved):
        if not self.pending:return
        reply = self.pending if approved else 'NO'
        self.pending = ''
        self.stop.hide()
        self.cancel.setText('Close')
        self.title.setText('Finishing checks…')
        self.timer.start(45000)
        self.proc.write((reply+'\r\n').encode('ascii'))

    def timeout(self):
        self.failed = True
        self.report.appendPlainText('Check timed out. Run Recover again to check the current state.')
        self.proc.kill()

    def error(self, code):
        self.failed = True
        self.report.appendPlainText(self.proc.errorString())
        if code == C.QProcess.FailedToStart:self.done_check(-1)

    def done_check(self, code, *args):
        self.timer.stop()
        self.read()
        if self.buffer:self.report.appendPlainText(self.buffer.decode('utf8','replace'))
        self.stop.hide()
        self.pending = ''
        self.cancel.setText('Close')
        self.title.setText('Check incomplete. See details below.' if code or self.failed else 'Recovery check finished. See the result below.')

    def reject(self):
        if hasattr(self, 'setup') and self.setup.state() != C.QProcess.NotRunning:
            self.setup_cancelled = True
            self.title.setText("Closing when PowerShell setup finishes...")
            return
        if self.pending:
            self.answer(False)
            return
        if self.proc.state()!=C.QProcess.NotRunning:
            self.timer.stop()
            self.proc.kill()
            if not self.proc.waitForFinished(1000):return
        super().reject()
