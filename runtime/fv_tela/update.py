"""Shared, opt-in Tela release checker for FrameVision's three native tools."""
import ctypes
import datetime
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / 'models' / 'tela'
API = 'https://api.github.com/repos/sfumato-ai/tela/releases/latest'
ASSETS = ('tela-windows-x86_64-cu128.zip', 'tela-windows-x86_64.zip')


def version(value):
    m = re.fullmatch(r'v?(\d+)\.(\d+)\.(\d+)', str(value).strip())
    if not m:
        raise ValueError('Unrecognized Tela version: ' + str(value))
    return tuple(map(int, m.groups()))


def installed_version():
    if not list((ENGINE / 'bin').rglob('tela.exe')):
        raise RuntimeError('Tela is not installed. Use Optional Installs first.')
    marker = ENGINE / 'version.txt'
    if not marker.is_file():
        raise RuntimeError('Installed version marker is missing. Run the Tela installer from Optional Installs first.')
    tag = marker.read_text(encoding='utf-8-sig').strip()
    version(tag)
    return tag


def latest_release():
    req = urllib.request.Request(API, headers={'User-Agent': 'FrameVision-Tela-Updater', 'Accept': 'application/vnd.github+json'})
    with urllib.request.urlopen(req, timeout=20) as response:
        data = json.load(response)
    if data.get('draft') or data.get('prerelease'):
        raise RuntimeError('No stable release returned.')
    tag = data['tag_name']; version(tag)
    asset = next((a for name in ASSETS for a in data.get('assets', []) if a.get('name') == name), None)
    if not asset:
        raise RuntimeError('The latest release has no compatible Windows CUDA 12.8 package.')
    return {'tag': tag, 'size': asset.get('size', 0), 'old': installed_version(), 'notes': data.get('body') or ''}


def ensure_idle():
    # Only an executing Tela engine blocks replacement of its binaries.
    if os.name == 'nt':
        result = subprocess.run(['tasklist', '/FI', 'IMAGENAME eq tela.exe', '/FO', 'CSV', '/NH'], capture_output=True, text=True, errors='replace', timeout=10, creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode:
            raise RuntimeError('Could not verify whether Tela is running.')
        if re.search(r'"?tela\.exe"?,', result.stdout, re.I):
            raise RuntimeError('Tela is currently running. Finish or stop the render first.')


def install_release(tag):
    version(tag)
    ensure_idle()
    if version(tag) <= version(installed_version()):
        raise RuntimeError('Requested release is not newer than the installed engine.')
    path = ROOT / 'runtime' / 'fv_tela' / 'backend.py'
    spec = importlib.util.spec_from_file_location('fv_tela_update_backend', path)
    backend = importlib.util.module_from_spec(spec); spec.loader.exec_module(backend)
    # Use the existing installer, pinned to the exact version the user approved.
    # Do not replace backend.py or any model files.
    backend.INSTALL_VERSION = tag
    with backend.installation_lock():
        ensure_idle()
        backend.install(models=False, latest=False)
    if version(installed_version()) != version(tag):
        raise RuntimeError('Installed version did not match the approved release.')


def restart_after_exit(pid):
    # Open a process handle before waiting so PID reuse cannot relaunch the app early.
    if os.name != 'nt':
        raise RuntimeError('Automatic restart is supported on Windows only.')
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    k.OpenProcess.restype = ctypes.c_void_p
    k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    k.WaitForSingleObject.restype = ctypes.c_ulong
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = k.OpenProcess(0x00100000, False, pid)
    if handle:
        try:
            if k.WaitForSingleObject(handle, 60000) != 0:
                return
        finally:
            k.CloseHandle(handle)
    elif ctypes.get_last_error() != 87:  # ERROR_INVALID_PARAMETER: process already exited
        return
    os.startfile(str(ROOT / 'start.bat'))



# FrameVision Tela changelog v1
def _show_tela_changelog(parent, info):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDialog, QVBoxLayout, QLabel, QPlainTextEdit, QDialogButtonBox
    dialog = QDialog(parent)
    dialog.setWindowTitle("Tela changelog — " + str(info["tag"]))
    dialog.setWindowModality(Qt.WindowModality.WindowModal)
    dialog.resize(820, 560)
    layout = QVBoxLayout(dialog)
    label = QLabel("Release notes for " + str(info["tag"]), dialog)
    layout.addWidget(label)
    notes = QPlainTextEdit(dialog)
    notes.setReadOnly(True)
    body = info.get("notes")
    # Render upstream content as plain text, never execute embedded HTML.
    notes.setPlainText(body.strip() if isinstance(body, str) and body.strip()
                       else "No release notes were provided for this release.")
    layout.addWidget(notes, 1)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, parent=dialog)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    dialog.exec()


def _confirm_tela_release(owner, info, title, message):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QMessageBox
    # Reading notes does not approve the download. Return to the confirmation
    # after viewing, with No still the default and Escape still cancelling.
    while True:
        box = QMessageBox(owner)
        box.setWindowTitle(title)
        box.setIcon(QMessageBox.Icon.Question)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(message)
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        box.setDefaultButton(QMessageBox.StandardButton.No)
        box.setEscapeButton(QMessageBox.StandardButton.No)
        changelog = box.addButton("Changelog", QMessageBox.ButtonRole.ActionRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked is changelog:
            _show_tela_changelog(owner, info)
            continue
        if clicked is box.button(QMessageBox.StandardButton.Yes):
            return QMessageBox.StandardButton.Yes
        return QMessageBox.StandardButton.No


def check_for_update(owner):
    from PySide6.QtCore import QProcess, Qt, QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox, QProgressDialog
    app = QApplication.instance()
    if getattr(app, '_fv_tela_update_active', False):
        QMessageBox.information(owner, 'Tela update', 'A Tela update check is already running.'); return
    app._fv_tela_update_active = True
    script = str(Path(__file__).resolve())
    # The current GUI's portable Python is already working; avoid system Python.
    python = sys.executable
    if Path(python).name.lower() == "pythonw.exe" and Path(python).with_name("python.exe").is_file():
        python = str(Path(python).with_name("python.exe"))
    class UpdateProgress(QProgressDialog):
        allow_close = False
        def reject(self):
            if self.allow_close: super().reject()
        def closeEvent(self, event):
            if self.allow_close: super().closeEvent(event)
            else: event.ignore()
        def keyPressEvent(self, event):
            if event.key() == Qt.Key.Key_Escape and not self.allow_close: event.accept()
            else: super().keyPressEvent(event)
    progress = UpdateProgress('Checking the latest stable Tela release…', '', 0, 0, owner)
    progress.setCancelButton(None); progress.setWindowModality(Qt.WindowModality.ApplicationModal)
    progress.setMinimumDuration(0); progress.setAutoClose(False); progress.setAutoReset(False)
    progress.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
    progress.show()
    process = QProcess(progress)
    process.setWorkingDirectory(str(ROOT)); process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
    output = bytearray(); phase = 'check'; log = None; approved = None; done = False

    def drain():
        chunk = bytes(process.readAllStandardOutput()); output.extend(chunk)
        if log:
            try:
                with log.open('ab') as f: f.write(chunk)
            except OSError:
                pass
            lines = chunk.decode('utf-8', 'replace').strip().splitlines()
            if lines: progress.setLabelText('Updating Tela…\n' + lines[-1][:160])

    def finish():
        nonlocal done
        done = True; progress.allow_close = True; progress.close(); app._fv_tela_update_active = False
        progress.deleteLater()

    def failure(message):
        finish(); QMessageBox.warning(owner, 'Tela update', message)

    def local_busy():
        # Also cover standalone/direct jobs and downloads not in the shared queue.
        for w in app.allWidgets():
            for name in ('proc', 'worker', '_tela_install_proc', '_checkpoint_download_proc', '_refmod_creation', '_refpack_creation', 'download_worker', 'dependency_worker'):
                obj = getattr(w, name, None)
                if isinstance(obj, QProcess) and obj.state() != QProcess.ProcessState.NotRunning:
                    return True
                if obj is not None and callable(getattr(obj, 'isRunning', None)) and obj.isRunning():
                    return True
            if any(j.get('state') in ('pending', 'running') for j in (getattr(w, 'queue_jobs', None) or []) if isinstance(j, dict)):
                return True
        return False

    def completed(code, status):
        nonlocal phase, log, approved
        if done: return
        drain()
        text = output.decode('utf-8', 'replace').strip()
        if code != 0 or status != QProcess.ExitStatus.NormalExit:
            failure('Tela update failed.\n\n' + text[-1500:] + (f'\n\nLog: {log}' if log else '')); return
        if phase == 'check':
            try:
                info = json.loads(text); old, new = info['old'], info['tag']
                newer = version(new) > version(old)
            except Exception as exc:
                failure(str(exc)); return
            if not newer:
                finish(); QMessageBox.information(owner, 'Tela update', f'Installed: {old}\nLatest stable: {new}\n\nNo update needed.'); return
            progress.hide()
            yes = _confirm_tela_release(owner, info, 'Tela update available', f'Installed: {old}\nNew version: {new}\nDownload: {info["size"]/1024**2:.0f} MiB\n\nInstall the new engine and restart FrameVision?\nExisting models and settings are preserved. Save any open work first.')
            if yes != QMessageBox.StandardButton.Yes:
                finish(); return
            try:
                ensure_idle()
                if not (ROOT / 'start.bat').is_file(): raise RuntimeError('FrameVision start.bat was not found; automatic restart is unavailable.')
                # Persist the initiating tool before updating; normal close handlers save the rest.
                for name in ('save_last', '_save_settings', '_write_autosave'):
                    fn = getattr(owner, name, None)
                    if callable(fn):
                        if name == '_write_autosave': fn(force=True)
                        else: fn()
                directory = ROOT / 'logs'; directory.mkdir(exist_ok=True)
                log = directory / ('tela_update_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.log')
                log.write_text(f'Approved Tela update {old} -> {new}\n', encoding='utf-8')
            except Exception as exc:
                failure(str(exc)); return
            approved = new; phase = 'install'; output.clear()
            progress.setLabelText('Downloading and validating Tela ' + new + '…'); progress.show()
            process.start(python, ['-u', script, '--install', new]); return
        finish()
        if local_busy() or any(any((ROOT / 'jobs' / state).glob('*.json')) for state in ('pending', 'running')):
            QMessageBox.information(owner, 'Tela updated', f'Tela {approved} installed successfully. Automatic restart deferred because work may be active. Restart FrameVision manually when idle.\n\nLog: {log}'); return
        QMessageBox.information(owner, 'Tela updated', f'Tela {approved} installed successfully. FrameVision will now restart.\n\nLog: {log}')
        # Close normally first, allowing application close handlers to veto a restart.
        def restart():
            old_quit = app.quitOnLastWindowClosed(); app.setQuitOnLastWindowClosed(False)
            app.closeAllWindows()
            if any(w.isVisible() for w in app.topLevelWidgets() if w.isWindow() and not isinstance(w, QProgressDialog)):
                app.setQuitOnLastWindowClosed(old_quit)
                QMessageBox.information(None, 'Tela updated', 'FrameVision did not close. Restart manually when ready.'); return
            try:
                subprocess.Popen([python, script, '--restart', str(os.getpid())], cwd=str(ROOT), creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception as exc:
                QMessageBox.warning(None, 'Restart', f'Could not restart automatically: {exc}\nLaunch start.bat manually.')
            app.quit()
        QTimer.singleShot(0, restart)

    process.readyReadStandardOutput.connect(drain)
    process.finished.connect(completed)
    process.errorOccurred.connect(lambda error: failure('Could not launch the portable Python updater.') if not done and error == QProcess.ProcessError.FailedToStart else None)
    process.start(python, ['-u', script, '--check'])


def add_button(owner, root):
    from PySide6.QtWidgets import QPushButton
    button = QPushButton('Check for updates', owner)
    button.setToolTip('Check the latest stable Tela release. Updates the engine only, then restarts FrameVision with your permission.')
    button.clicked.connect(lambda: check_for_update(owner))
    return button


if __name__ == '__main__':
    try:
        if sys.argv[1] == '--check': print(json.dumps(latest_release()), flush=True)
        elif sys.argv[1] == '--install': install_release(sys.argv[2])
        elif sys.argv[1] == '--restart': restart_after_exit(int(sys.argv[2]))
        else: raise ValueError('Unknown updater operation')
    except Exception as exc:
        print('ERROR:', exc, flush=True); sys.exit(1)
