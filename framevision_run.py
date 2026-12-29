# Mirror startup messages to a disposable splash with its own Qt event loop.
import sys as _fv_startup_sys

_fv_splash = None
if __name__ == "__main__" and not getattr(_fv_startup_sys, "frozen", False):
    try:
        import os as _boot_os
        import subprocess as _boot_proc
        _fv_splash = _boot_proc.Popen(
            [_fv_startup_sys.executable, "-m", "helpers.intro_screen"],
            cwd=_boot_os.path.dirname(_boot_os.path.abspath(__file__)),
            stdin=_boot_proc.PIPE, bufsize=0,
            creationflags=getattr(_boot_proc, "CREATE_NO_WINDOW", 0),
        )
    except Exception as exc:
        print("Intro unavailable", exc, file=_fv_startup_sys.stderr)


def _fv_startup_status(message, *, ready=False):
    """Send each short status to both destinations independently."""
    if _fv_splash is not None and _fv_splash.poll() is None:
        try:
            line = ("R" if ready else "S") + message.replace("\n", " ") + "\n"
            _fv_splash.stdin.write(line.encode("utf-8"))
        except (OSError, ValueError):
            pass  # Esc or a disabled intro may have closed the pipe already.
    if _fv_startup_sys.platform == "win32":
        try:
            with open("CONOUT$", "w", encoding="utf-8") as console:
                print(message, file=console, flush=True)
        except OSError:
            pass


_fv_startup_status("Loading FrameVision 2.6.3, please wait")
# --- End CMD startup status ---


# --- FrameVision startup profiler bootstrap ---
try:
    from helpers.startup_profiler import get_startup_profiler
    _FV_STARTUP_PROFILER = get_startup_profiler(root_dir=__file__)
except Exception:
    _FV_STARTUP_PROFILER = None

class _FVNullProfileSection:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

def _fv_profile_section(name):
    try:
        if _FV_STARTUP_PROFILER and getattr(_FV_STARTUP_PROFILER, "enabled", False):
            return _FV_STARTUP_PROFILER.section(name)
    except Exception:
        pass
    return _FVNullProfileSection()

def _fv_profile_mark(name, **data):
    try:
        if _FV_STARTUP_PROFILER and getattr(_FV_STARTUP_PROFILER, "enabled", False):
            _FV_STARTUP_PROFILER.mark(name, **data)
    except Exception:
        pass

def _fv_profile_write(note="", stop_cprofile=True):
    try:
        if _FV_STARTUP_PROFILER and getattr(_FV_STARTUP_PROFILER, "enabled", False):
            _FV_STARTUP_PROFILER.write_report(note=note, stop_cprofile=stop_cprofile)
    except Exception:
        pass

_fv_profile_mark("runner module import started")
# --- end startup profiler bootstrap ---

with _fv_profile_section("bootstrap diagnostics import"):
    try:
        import helpers.diagnostics  # bootstrap Qt message handler ASAP
    except Exception:
        pass

# --- FrameVision: quiet specific Qt warnings ---

def _fv_msg_filter(mode, context, message):
    try:
        msg = str(message)
    except Exception:
        msg = message

    noisy_prefixes = (
        "QPainter::begin: A paint device can only be painted by one painter at a time.",
        "QPainter::translate: Painter not active",
        "QColor::fromHsv: HSV parameters out of range",
    )

    if any(msg.startswith(p) for p in noisy_prefixes):
        return

    # Hide noisy stylesheet warning from Settings content widget only
    if "Could not parse stylesheet" in msg and "FvSettingsContent" in msg:
        return

    # Forward others to stderr (optional)
    try:
        import sys
        sys.stderr.write(msg + "\n")
    except Exception:
        pass

with _fv_profile_section("install Qt message warning filter"):
    try:
        from PySide6 import QtCore as _QtCore
        _QtCore.qInstallMessageHandler(_fv_msg_filter)
    except Exception:
        pass
# --- end quiet block ---

import warnings

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=r"torch\.distributed\.reduce_op is deprecated, please use torch\.distributed\.ReduceOp instead"
)

with _fv_profile_section("configure warning and environment quiet mode"):
    # --- FrameVision: global warnings/verbosity quiet patch ---
    # Keep this block lightweight. Do NOT import torch/transformers/diffusers here;
    # importing AI libraries just to silence them adds seconds to startup.
    try:
        import os as _os, warnings as _warnings, logging as _logging
        # Environment toggles
        _os.environ.setdefault("PYTORCH_ENABLE_FLASH_SDP", "0")  # force non-flash SDPA globally
        _os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        _os.environ.setdefault("BITSANDBYTES_NOWELCOME", "1")
        _os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        _os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        _os.environ.setdefault("DIFFUSERS_VERBOSITY", "error")

        # Warning filters. These are cheap and still apply later when the libraries import.
        _warnings.filterwarnings(
            "ignore",
            message=r".*not compiled with flash attention.*",
            category=UserWarning,
            module=r"transformers\.integrations\.sdpa_attention",
        )
        _warnings.filterwarnings(
            "ignore",
            message=r".*`callback`.*deprecated.*",
            category=FutureWarning,
            module=r"diffusers\..*",
        )
        _warnings.filterwarnings(
            "ignore",
            message=r".*`QColor`.*fromHsv.*",
            category=FutureWarning,
            module=r"diffusers\..*",
        )
        _warnings.filterwarnings(
            "ignore",
            message=r".*`callback_steps`.*deprecated.*",
            category=FutureWarning,
            module=r"diffusers\..*",
        )

        # Quiet common AI/HF loggers without importing those packages.
        for _logger_name in (
            "transformers",
            "diffusers",
            "huggingface_hub",
            "accelerate",
            "safetensors",
        ):
            try:
                _logging.getLogger(_logger_name).setLevel(_logging.ERROR)
            except Exception:
                pass
    except Exception:
        pass
    # --- end warnings quiet patch ---
with _fv_profile_section("import helpers.save_guard"):
    import helpers.save_guard  # force unique filenames on save



with _fv_profile_section("install stderr noise filter"):
    # --- FrameVision: stderr noise filter (FFmpeg/Qt spam) ---
    try:
        import io as _io
        import os as _os
        import sys as _sys
        import threading as _threading

        _FV_NOISY_PREFIXES = (
            "[mp3float @",
            "[mp3 @",
            "QPainter::begin: A paint device can only be painted by one painter at a time.",
            "QPainter::translate: Painter not active",
            "QColor::fromHsv: HSV parameters out of range",
        )

        class _FVStreamPrefixFilter:
            def __init__(self, stream, prefixes):
                self._stream = stream
                self._buf = ""
                self._prefixes = tuple(prefixes)

            def _should_drop(self, line):
                s = line.lstrip()
                return any(s.startswith(p) for p in self._prefixes)

            def write(self, data):
                try:
                    s = data if isinstance(data, str) else str(data)
                    self._buf += s
                    while "\n" in self._buf:
                        line, self._buf = self._buf.split("\n", 1)
                        if self._should_drop(line):
                            continue
                        self._stream.write(line + "\n")
                except Exception:
                    pass

            def flush(self):
                try:
                    if self._buf:
                        line = self._buf
                        self._buf = ""
                        if not self._should_drop(line):
                            self._stream.write(line)
                    if hasattr(self._stream, "flush"):
                        self._stream.flush()
                except Exception:
                    pass

            def __getattr__(self, name):
                return getattr(self._stream, name)

        _orig_stderr = _sys.stderr
        _sys.stderr = _FVStreamPrefixFilter(_orig_stderr, prefixes=_FV_NOISY_PREFIXES)

        # Also filter native writes that bypass Python's sys.stderr by redirecting fd 2 through a pipe.
        try:
            _stderr_fd = 2
            _saved_stderr_fd = _os.dup(_stderr_fd)
            _read_fd, _write_fd = _os.pipe()
            _os.dup2(_write_fd, _stderr_fd)
            _os.close(_write_fd)

            def _fv_stderr_pump():
                buf = b""
                try:
                    while True:
                        chunk = _os.read(_read_fd, 4096)
                        if not chunk:
                            break
                        buf += chunk
                        while b"\n" in buf:
                            raw, buf = buf.split(b"\n", 1)
                            try:
                                line = raw.decode(errors="replace")
                            except Exception:
                                line = str(raw)
                            if any(line.lstrip().startswith(p) for p in _FV_NOISY_PREFIXES):
                                continue
                            _os.write(_saved_stderr_fd, raw + b"\n")
                    if buf:
                        try:
                            line = buf.decode(errors="replace")
                        except Exception:
                            line = str(buf)
                        if not any(line.lstrip().startswith(p) for p in _FV_NOISY_PREFIXES):
                            _os.write(_saved_stderr_fd, buf)
                except Exception:
                    pass

            _thr = _threading.Thread(target=_fv_stderr_pump, name="FVStderrFilter", daemon=True)
            _thr.start()
        except Exception:
            pass
    except Exception:
        pass
    # --- end stderr noise filter ---





with _fv_profile_section("import Python sys"):
    import sys

with _fv_profile_section("import PySide6 Qt classes"):
    from PySide6.QtWidgets import QApplication
    from PySide6 import QtCore
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QShortcut, QKeySequence, QIcon

with _fv_profile_section("import helpers.framevision_app"):
    import helpers.framevision_app as app_mod

_fv_startup_status("Saved settings (if any) restored.")

with _fv_profile_section("import startup helper utilities"):
    from helpers.no_wheel_guard import install_no_wheel_guard
    from helpers.ui_fixups import schedule_all_ui_fixes
    from helpers.intro_screen import run_startup_cleanup, _schedule_startup_installers

def _toggle_fullscreen(win):
    if win.windowState() & Qt.WindowFullScreen:
        win.showMaximized()
    else:
        win.showFullScreen()



def _find_framevision_icon():
    """Return the first usable FrameVision icon from assets/icons."""
    try:
        from pathlib import Path as _Path
        root = _Path(__file__).resolve().parent
        icon_dir = root / "assets" / "icons"
        candidates = (
            "framevision.ico",
            "FrameVision.ico",
            "framevision.png",
            "FrameVision.png",
            "icon.ico",
            "app.ico",
            "logo.ico",
            "logo.png",
        )
        for name in candidates:
            p = icon_dir / name
            if p.exists():
                return p

        if icon_dir.exists():
            for pattern in ("*.ico", "*.png"):
                found = sorted(icon_dir.glob(pattern))
                if found:
                    return found[0]
    except Exception:
        pass
    return None


def _apply_framevision_app_icon(app, win=None):
    """Set the runtime/taskbar/window icon for the main PySide app."""
    try:
        icon_path = _find_framevision_icon()
        if not icon_path:
            return
        icon = QIcon(str(icon_path))
        if not icon.isNull():
            app.setWindowIcon(icon)
            if win is not None:
                win.setWindowIcon(icon)
    except Exception:
        pass


def _set_framevision_windows_app_id():
    """Give the Python-hosted GUI its own Windows taskbar identity."""
    try:
        import os as _os
        if _os.name != "nt":
            return
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "GetGoingFast.FrameVision"
        )
    except Exception:
        pass


def _watch_startup(checkpoint):
    """Sample only the GUI stack during startup. No local values or project data."""
    import threading
    import traceback
    finished = threading.Event()
    ident = threading.get_ident()

    def sample():
        for _ in range(36):
            if finished.wait(5):
                return
            frame = sys._current_frames().get(ident)
            if frame is not None:
                stack = traceback.extract_stack(frame, limit=14)
                del frame
                checkpoint("Startup GUI stack: " + " > ".join(
                    f"{entry.filename.split(chr(92))[-1].split('/')[-1]}:{entry.lineno} {entry.name}"
                    for entry in stack))

    threading.Thread(target=sample, name="Startup diagnostics", daemon=True).start()
    return finished.set


class _StartupWindow(QtCore.QObject):
    """Run deferred session/setup callbacks before mapping the main window."""
    def __init__(self, win, checkpoint, stop_trace):
        super().__init__(win)
        self.win = win
        self.log = checkpoint
        self.stop_trace = stop_trace
        self.settings_done = False
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.tick)
        self.shown = False
        self.painted = False
        self.steady = 0

    def start(self):
        import time
        self.now = time.monotonic
        self.last = self.begin = self.now()
        self.timer.start()

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.Type.Paint and not self.painted:
            self.painted = True
            self.log("First main window paint")
        return False

    def tick(self):
        now = self.now()
        gap = now - self.last
        self.last = now
        if gap > 1:
            self.log(f"Startup event loop paused for {gap:.2f}s")
        if not self.settings_done or QtCore.QThread.currentThread().loopLevel() > 1:
            self.steady = 0
            return
        self.steady = self.steady + 1 if gap < .30 else 0
        if not self.shown:
            # Include the 750 ms lazy-tab restore. Long callbacks restart the check.
            if self.steady < 3 or now - self.begin < .8:
                return
            self.shown = True
            self.steady = 0
            self.log("Deferred setup settled; showing main window")
            _fv_startup_status("Finishing window layout...")
            self.win.installEventFilter(self)
            self.win.show()
            self.win.update()
            self.mapped = self.now()
            self.log("Main window show returned")
            return
        if self.steady < 5:
            return
        if not self.painted and now - self.mapped < 3:
            return
        # A minimized or fully obscured window may receive no paint events.
        self.timer.stop()
        self.win.removeEventFilter(self)
        self.stop_trace()
        self.log(f"Ready; event loop responsive, painted={self.painted}")
        _fv_startup_status("FrameVision ready.", ready=True)


def main():
    _fv_profile_mark("main() entered")

    # Must be set before QApplication/window creation. FrameVision ultimately runs
    # inside python.exe even when start.bat was launched by FrameVision.exe, so
    # Windows otherwise keeps the generic Python taskbar identity/icon.
    _set_framevision_windows_app_id()

    _fv_startup_status("Loading all GUI widgets, this can take a minute...")

    with _fv_profile_section("QApplication creation"):
        app = QApplication(sys.argv)
        app.setApplicationName("FrameVision")
        app.setApplicationDisplayName("FrameVision")
        _apply_framevision_app_icon(app)

    # Apply once before constructing the large widget tree, as in the direct app entry.
    with _fv_profile_section("apply startup theme"):
        try:
            app_mod.apply_theme(app, app_mod.config.get("theme", "Auto"))
        except Exception:
            pass

    from helpers.app_lifecycle import checkpoint
    stop_trace = _watch_startup(checkpoint)
    app.aboutToQuit.connect(stop_trace)
    with _fv_profile_section("MainWindow construction"):
        win = app_mod.MainWindow()
        _apply_framevision_app_icon(app, win)
    checkpoint("MainWindow constructor returned")
    _fv_startup_status("Restoring tabs and open projects...")
    with _fv_profile_section("tab integration"):
        try:
            from helpers.tab_integration import integrate_into_main_window
            integrate_into_main_window(win)
        except Exception as exc:
            checkpoint(f"Tab integration failed: {exc!r}")
    checkpoint("Tab integration finished")

    def build_settings():
        checkpoint("Settings installation started")
        try:
            from helpers.settings_tab import install_settings_tab
            install_settings_tab(win)
        except Exception as exc:
            checkpoint(f"Settings installation failed: {exc!r}")
        finally:
            checkpoint("Settings installation finished")
            startup.settings_done = True

    startup = _StartupWindow(win, checkpoint, stop_trace)
    QTimer.singleShot(0, build_settings)
    try:
        run_startup_cleanup()
    except Exception as exc:
        checkpoint(f"Startup cleanup failed: {exc!r}")
    _schedule_startup_installers()

    # Auto-switch theme when set to 'Auto'
    with _fv_profile_section("setup auto theme timer"):
        try:
            from helpers.framevision_app import apply_theme, config
            def _auto_theme_tick():
                try:
                    if config.get("theme", "Auto") == "Auto":
                        apply_theme(app, "Auto")

                except Exception:
                    pass
            win._auto_theme_timer = QTimer(win)
            win._auto_theme_timer.setInterval(60000)  # 1 min
            win._auto_theme_timer.timeout.connect(_auto_theme_tick)
            win._auto_theme_timer.start()
        except Exception:
            pass


    # Worker heartbeat auto-shutdown intentionally removed.
    # Queue workers should keep running when the main app closes, restarts, or crashes.

    # F11 fullscreen toggle
    with _fv_profile_section("setup F11 fullscreen shortcut"):
        QShortcut(QKeySequence("F11"), win, activated=lambda: _toggle_fullscreen(win))

    # Disable mouse-wheel changes on sliders/spinboxes/combos (so scrolling is safe)
    with _fv_profile_section("install no-wheel guard"):
        try:
            install_no_wheel_guard(win)
        except Exception:
            pass

    with _fv_profile_section("schedule UI fixups"):
        schedule_all_ui_fixes(win)

    _fv_profile_mark("startup setup completed before app.exec")
    _fv_profile_write(note="before app.exec", stop_cprofile=False)

    try:
        QTimer.singleShot(
            0,
            lambda: _fv_profile_write(note="after first Qt event-loop tick", stop_cprofile=True),
        )
    except Exception:
        pass

    startup.start()
    checkpoint("Entering Qt event loop with main window hidden")
    sys.exit(app.exec())

if __name__ == "__main__":
    main()