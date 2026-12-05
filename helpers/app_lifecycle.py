"""Shared, Qt-independent diagnostics and detached restart bootstrap."""
import ctypes
import datetime
import faulthandler
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / 'logs'
_log = None


def checkpoint(message):
    if _log is not None:
        try:
            _log.write(f'{datetime.datetime.now().isoformat(timespec="milliseconds")} {message}\n')
            _log.flush()
        except Exception:
            pass


def init_diagnostics():
    global _log
    if _log is not None:
        faulthandler.enable(file=_log, all_threads=True)
        return
    try:
        LOGS.mkdir(parents=True, exist_ok=True)
        path = LOGS / f'app-startup-{datetime.datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}.log'
        _log = path.open('a', encoding='utf-8', buffering=1)
        faulthandler.enable(file=_log, all_threads=True)
        checkpoint(f'Python initialized; executable={sys.executable}; root={ROOT}')
        previous = sys.excepthook
        def hook(kind, value, tb):
            traceback.print_exception(kind, value, tb, file=_log)
            _log.flush()
            previous(kind, value, tb)
        sys.excepthook = hook
        # Keep recent diagnostics; do not touch unrelated application logs.
        cutoff = time.time() - 14 * 86400
        for item in LOGS.glob('app-startup-*.log'):
            try:
                if item != path and item.stat().st_mtime < cutoff:
                    item.unlink()
            except OSError:
                pass
    except Exception:
        pass


def request_restart(parent):
    from PySide6.QtWidgets import QApplication, QMessageBox
    app = QApplication.instance()
    if app is None or app.property('_fv_restart_pending'):
        return False
    app.setProperty('_fv_restart_pending', True)
    marker = None
    try:
        LOGS.mkdir(parents=True, exist_ok=True)
        token = f'{os.getpid()}-{uuid.uuid4().hex}'
        marker = LOGS / f'restart-{token}.ready'
        log = LOGS / f'restart-{token}.log'
        if getattr(sys, 'frozen', False):
            raise RuntimeError('Frozen executable restart is not supported by this launcher')
        args = list(getattr(sys, 'orig_argv', [sys.executable, *sys.argv])[1:])
        if not args or args[0] == '-c':
            raise RuntimeError('Cannot identify the application entry point')
        # The helper receives no inherited console or launcher log handles.
        flags = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == 'nt' else 0
        with log.open('a', encoding='utf-8') as out:
            subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--wait-restart',
                              str(os.getpid()), str(marker), sys.executable, *args],
                             cwd=os.getcwd(), stdin=subprocess.DEVNULL, stdout=out,
                             stderr=subprocess.STDOUT, close_fds=True, creationflags=flags,
                             start_new_session=(os.name != 'nt'))
        checkpoint('Restart requested; closing main window')
        windows = [w for w in app.topLevelWidgets() if w.isVisible() and w.inherits('QMainWindow')]
        window = next((w for w in windows if type(w).__name__ == 'MainWindow'), None)
        if window is None:
            window = next(iter(windows), None)
        if window is None and parent is not None:
            window = parent.window()
        if window is None or not window.close():
            app.setProperty('_fv_restart_pending', False)
            checkpoint('Restart cancelled by window close')
            return False
        marker.touch()
        checkpoint('Normal close accepted; restart authorized')
        app.quit()
        return True
    except Exception as exc:
        app.setProperty('_fv_restart_pending', False)
        checkpoint(f'Restart failed: {exc!r}')
        QMessageBox.warning(parent, 'Restart failed', str(exc))
        return False


def _wait_restart(pid, marker, command):
    try:
        if os.name == 'nt':
            from ctypes import wintypes
            k = ctypes.WinDLL('kernel32', use_last_error=True)
            k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k.OpenProcess.restype = wintypes.HANDLE
            k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            k.WaitForSingleObject.restype = wintypes.DWORD
            k.CloseHandle.argtypes = [wintypes.HANDLE]
            handle = k.OpenProcess(0x00100000, False, pid)
            if handle:
                try:
                    if k.WaitForSingleObject(handle, 300000) != 0:
                        raise RuntimeError('Previous process did not exit within five minutes')
                finally:
                    k.CloseHandle(handle)
            elif ctypes.get_last_error() != 87:
                raise ctypes.WinError(ctypes.get_last_error())
        else:
            deadline = time.monotonic() + 300
            while True:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError('Previous process did not exit')
                time.sleep(.1)
        if not marker.exists():
            print('Restart not authorized: close cancelled or interrupted', flush=True)
            return
        marker.unlink()
        # Separate output for the replacement; no inherited old launcher log.
        path = LOGS / f'restart-output-{datetime.datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}.log'
        with path.open('a', encoding='utf-8') as out:
            env = dict(os.environ, PYTHONFAULTHANDLER='1', PYTHONUNBUFFERED='1')
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=subprocess.STDOUT, close_fds=True, env=env)
            code = proc.wait()
            out.write(f'\nReplacement exit code: {code}\n')
    except Exception:
        traceback.print_exc()


if __name__ == '__main__' and len(sys.argv) >= 5 and sys.argv[1] == '--wait-restart':
    _wait_restart(int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
