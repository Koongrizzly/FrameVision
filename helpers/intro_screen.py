# helpers/intro_screen.py — call theme auto-wire at startup
from __future__ import annotations
import os, random, hashlib
from urllib.request import urlopen, Request

from PySide6.QtCore import Qt, QSettings, QTimer, QEventLoop, QRect, QSize, Signal, QVariantAnimation, QEasingCurve
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication, QSplashScreen, QWidget, QDialog, QVBoxLayout, QLabel, QPushButton, QHBoxLayout
# --- Boot overlay animation support ---
try:
    from .overlay_animations import apply_intro_overlay_from_settings, stop_overlay  # type: ignore
except Exception:
    try:
        from helpers.overlay_animations import apply_intro_overlay_from_settings, stop_overlay  # type: ignore
    except Exception:
        apply_intro_overlay_from_settings = None
        stop_overlay = None

if __name__ != "__main__":
    # startup cleanup
    try:
        from .startup_cleanup import run_startup_cleanup, auto_install_cleanup_settings
    except Exception:
        def run_startup_cleanup(): pass
        def auto_install_cleanup_settings(*a, **k): pass

    # sysmon settings installer
    try:
        from .sysmon import auto_install_sysmon_settings
    except Exception:
        def auto_install_sysmon_settings(*a, **k): pass

    # HUD colorizer
    try:
        from .hud_colorizer import auto_install_hud_colorizer
    except Exception:
        def auto_install_hud_colorizer(*a, **k): pass

    # Settings scroll wrapper
    try:
        from .settings_scroll import auto_wrap_settings_scroll
    except Exception:
        def auto_wrap_settings_scroll(*a, **k): pass

    # Scoped spacing (Settings only)
    try:
        from .ui_tweaks import install_settings_spacing
    except Exception:
        def install_settings_spacing(*a, **k): pass

    # Theme auto-apply
    try:
        from .theme_autowire import auto_wire_theme_combo
    except Exception:
        def auto_wire_theme_combo(*a, **k): pass

ORG="FrameVision"; APP="FrameVision"
CACHE_DIR = os.path.join(os.path.expanduser("~"), "FrameVision", "cache", "intro_images")

def _fallback_pixmap() -> QPixmap:
    pm = QPixmap(640, 360); pm.fill(Qt.black); return pm

def _load_pixmap(src: str) -> QPixmap:
    try:
        if src.startswith(("http://","https://")):
            os.makedirs(CACHE_DIR, exist_ok=True)
            h = hashlib.sha1(src.encode("utf-8")).hexdigest()[:16]
            fn = os.path.join(CACHE_DIR, f"{h}_{os.path.basename(src).split('?')[0]}")
            if not os.path.exists(fn):
                req = Request(src, headers={"User-Agent":"Mozilla/5.0"})
                with urlopen(req, timeout=5) as r, open(fn, "wb") as f: f.write(r.read())
            pm = QPixmap(fn)
            if not pm.isNull(): return pm
        pm = QPixmap(src)
        if not pm.isNull(): return pm
    except Exception:
        pass
    return _fallback_pixmap()

def _scaled_for_screen(pm: QPixmap, scale_percent: int, fullscreen: bool, stretch: bool) -> QPixmap:
    try:
        scr = QApplication.primaryScreen()
        geo = (scr.geometry() if fullscreen else scr.availableGeometry()) if scr else QRect(0,0,1280,720)
        if fullscreen:
            from PySide6.QtGui import QPainter
            image = pm.scaled(geo.size(), Qt.KeepAspectRatioByExpanding if stretch else Qt.KeepAspectRatio, Qt.SmoothTransformation)
            canvas = QPixmap(geo.size())
            canvas.fill(Qt.black)
            painter = QPainter(canvas)
            painter.drawPixmap((canvas.width()-image.width())//2, (canvas.height()-image.height())//2, image)
            painter.end()
            return canvas
        target_w = max(600, int(geo.width() * max(10, min(100, scale_percent)) / 100.0))
        return pm.scaled(min(target_w, geo.width()), geo.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
    except Exception:
        return pm

def _nice_dialog_style():
    s = QSettings(ORG, APP); theme = (s.value("theme","") or "").lower()
    if "night" in theme or "dark" in theme:
        return """
            QDialog{ background:#0e0e0e; }
            QLabel#joke{ background:#1e1e1e; color:#e6e6e6; padding:12px; border-radius:12px; font-size:14pt; }
            QPushButton{ padding:8px 14px; }
        """
    return """
        QDialog{ background:#f3f3f3; }
        QLabel#joke{ background:#ffffff; color:#111; padding:12px; border-radius:12px; font-size:14pt; }
        QPushButton{ padding:8px 14px; }
    """

def _show_joke_dialog_modeless(text: str, lifetime_ms:int=2800):
    try:
        dlg = QDialog(None, Qt.WindowStaysOnTopHint)
        dlg.setModal(False)
        dlg.setStyleSheet(_nice_dialog_style())
        dlg.setAttribute(Qt.WA_DeleteOnClose, True)
        lay = QVBoxLayout(dlg); lay.setContentsMargins(18,18,18,18); lay.setSpacing(12)
        lbl = QLabel(text); lbl.setObjectName("joke"); lbl.setWordWrap(True); lay.addWidget(lbl)
        row = QHBoxLayout(); row.addStretch(1); btn = QPushButton("😂  Nice"); row.addWidget(btn); lay.addLayout(row)
        btn.clicked.connect(dlg.close)
        dlg.adjustSize()
        scr = QApplication.primaryScreen(); geo = scr.availableGeometry() if scr else QRect(0,0,1280,720)
        x = geo.center().x() - dlg.width()//2; y = geo.center().y() - dlg.height()//2
        dlg.move(max(geo.left(), x), max(geo.top(), y))
        # Auto-close disabled: wait for user to click the button to dismiss
        dlg.show()
        return dlg
    except Exception:
        return None

def _get_random_joke_text() -> str:
    try:
        from .kv_index import get_random_joke
        res = get_random_joke(None)
        if isinstance(res, tuple): return res[0]
        return res
    except Exception:
        return "I used to be a banker but I lost interest."

class EggSplash(QSplashScreen):
    closed = Signal()

    def __init__(self, pixmap: QPixmap, on_time_ms: int, fullscreen: bool):
        super().__init__(pixmap, Qt.WindowStaysOnTopHint | Qt.SplashScreen | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, False)
        self.setMouseTracking(True)
        self._clicks = 0
        self._reset_timer = QTimer(self); self._reset_timer.setSingleShot(True); self._reset_timer.setInterval(2500)
        self._reset_timer.timeout.connect(lambda: setattr(self, "_clicks", 0))

        self._timer = QTimer(self); self._timer.setSingleShot(True); self._timer.setInterval(max(1200, on_time_ms))
        self._timer.timeout.connect(self.close)

        self._joke_keep = None
        self._closed = False
        self._previous_background = None
        self._background_opacity = 0.0
        self._background_fade = QVariantAnimation(self)
        self._background_fade.setDuration(750)
        self._background_fade.setStartValue(1.0)
        self._background_fade.setEndValue(0.0)
        self._background_fade.setEasingCurve(QEasingCurve.InOutCubic)
        self._background_fade.valueChanged.connect(self._set_background_opacity)
        self._background_fade.finished.connect(self._finish_background_fade)

    def set_background(self, pixmap):
        if self._closed or pixmap.isNull():
            return
        self._background_fade.stop()
        self._previous_background = self.pixmap()
        self._background_opacity = 1.0
        # Paint the previous image over the new base image, not over child
        # widgets: the animated overlay and loading strip remain fully visible.
        self.setPixmap(pixmap)
        if not self._closed:
            self._background_fade.start()

    def _set_background_opacity(self, value):
        self._background_opacity = float(value)
        self.update()

    def _finish_background_fade(self):
        self._previous_background = None
        self._background_opacity = 0.0
        self.update()

    def drawContents(self, painter):
        previous = getattr(self, "_previous_background", None)
        opacity = getattr(self, "_background_opacity", 0.0)
        if previous is not None and not previous.isNull() and opacity > 0.0:
            painter.save()
            try:
                painter.setOpacity(opacity)
                painter.drawPixmap(self.rect(), previous)
            finally:
                painter.restore()
        super().drawContents(painter)

    def closeEvent(self, event):
        if not self._closed:
            self._closed = True
            self._background_fade.stop()
            self._previous_background = None
            self._background_opacity = 0.0
            for timer in self.findChildren(QTimer):
                timer.stop()
            if stop_overlay is not None:
                try:
                    stop_overlay(self)
                except Exception:
                    pass
            super().closeEvent(event)
            self.closed.emit()
        else:
            super().closeEvent(event)

    def mousePressEvent(self, ev):
        if ev.buttons() & Qt.LeftButton:
            self._clicks += 1
            self._reset_timer.start()
            if self._clicks >= 4:
                self._clicks = 0
                text = _get_random_joke_text()
                self._joke_keep = _show_joke_dialog_modeless(text)
                return
        return

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.close(); return
        return

def show_intro_if_enabled(main_window: QWidget | None = None):
    try:
        # Startup maintenance + UI installers
        if __name__ != "__main__":
            run_startup_cleanup()

        s = QSettings(ORG, APP)
        if not s.value("intro_enabled", True, type=bool): return None
        follow = s.value("intro_follow_theme", False, type=bool)
        fullscreen = s.value("intro_fullscreen", True, type=bool)
        scale_percent = int(s.value("intro_scale_percent", 100) or 100)
        stretch = s.value("intro_stretch", True, type=bool)
        duration_ms = int(s.value("intro_duration_ms", 4000) or 4000)
        if duration_ms < 2500: duration_ms = 2500

        try:
            from .intro_data import get_logo_sources
            sources = get_logo_sources() or []
            theme = (s.value("theme","") or "").lower()
            if follow and theme:
                themed = [u for u in sources if theme in os.path.basename(u).lower() or theme in str(u).lower()]
                if themed: sources = themed
        except Exception:
            sources = []

        pm = _fallback_pixmap()
        sources = list(dict.fromkeys(sources))
        current_source = None
        if sources:
            try:
                current_source = random.choice(sources)
                pm = _load_pixmap(current_source) or pm
            except Exception:
                pass
        pm = _scaled_for_screen(pm, scale_percent, fullscreen, stretch)

        sp = EggSplash(pm, on_time_ms=duration_ms, fullscreen=fullscreen)
        scr = QApplication.primaryScreen(); geo = scr.availableGeometry() if scr else QRect(0,0,1280,720)
        sz: QSize = sp.pixmap().size(); x = geo.center().x() - sz.width()//2; y = geo.center().y() - sz.height()//2
        sp.move(max(geo.left(), x), max(geo.top(), y))
        if fullscreen and scr:
            sp.move(scr.geometry().topLeft())
            sp.showFullScreen()
        else:
            sp.show()

        # Rotate only the background, independently of the splash lifetime.
        # EggSplash.closeEvent stops this child timer along with the other timers.
        if len(sources) > 1:
            def rotate_background():
                nonlocal current_source
                if sp._closed or not sp.isVisible():
                    return
                try:
                    next_source = random.choice([src for src in sources if src != current_source])
                    next_pm = _scaled_for_screen(_load_pixmap(next_source), scale_percent, fullscreen, stretch)
                    if next_pm.isNull():
                        return
                    sp.set_background(next_pm)
                    current_source = next_source
                    if fullscreen and scr:
                        sp.move(scr.geometry().topLeft())
                    else:
                        size = next_pm.size()
                        sp.move(max(geo.left(), geo.center().x() - size.width() // 2),
                                max(geo.top(), geo.center().y() - size.height() // 2))
                    sp.update()
                except Exception:
                    pass

            sp._background_timer = QTimer(sp)
            sp._background_timer.setInterval(9000)
            sp._background_timer.timeout.connect(rotate_background)
            sp._background_timer.start()

        # Start overlay on splash according to settings (safe try)
        if apply_intro_overlay_from_settings:
            try:
                theme_name = (s.value('theme','') or 'Auto')
                apply_intro_overlay_from_settings(sp, theme_name, force_topmost=False)
            except Exception:
                pass
        return sp
    except Exception:
        return None

def _schedule_startup_installers():
    # Let the caller finish startup before dispatching these GUI installers.
    for callback in (auto_install_cleanup_settings, auto_install_sysmon_settings,
                     auto_install_hud_colorizer, auto_wrap_settings_scroll,
                     install_settings_spacing, auto_wire_theme_combo):
        QTimer.singleShot(0, callback)


def run_intro_if_enabled(main_window: QWidget | None = None):
    sp = show_intro_if_enabled(main_window)
    if sp is None:
        _schedule_startup_installers()
        return None

    # Reveal the main window only after the splash has closed.
    def _fv_preschedule_main_show():
        try:
            if main_window is not None and not main_window.isVisible():
                main_window.show()
        except Exception:
            pass

    # Start a brief dim animation INSIDE the splash (no transparency), so it's gentle on the eyes.
    def _fv_start_dim(duration_ms: int = 500):
        try:
            if sp is None or not sp.isVisible():
                return
            if not hasattr(sp, "_fv_black_cover") or sp._fv_black_cover is None:
                cover = QWidget(sp)
                cover.setObjectName("_fv_black_cover")
                cover.setAttribute(Qt.WA_TransparentForMouseEvents, True)
                cover.setGeometry(0, 0, sp.width(), sp.height())
                cover.show()
                cover.raise_()
                sp._fv_black_cover = cover
            # Animate to black by increasing alpha over time using a timer
            steps = max(5, int(duration_ms / 16))  # ~60 fps target
            # Reset any prior dimmer
            if hasattr(sp, "_fv_dim_timer") and sp._fv_dim_timer:
                try: sp._fv_dim_timer.stop()
                except Exception: pass
            sp._fv_dim_step = 0
            sp._fv_dim_timer = QTimer(sp)
            def _tick():
                try:
                    sp._fv_dim_step += 1
                    t = min(1.0, sp._fv_dim_step / float(steps))
                    a = max(0, min(255, int(t * 255)))
                    sp._fv_black_cover.setStyleSheet(f"background: rgba(0,0,0,{a});")
                    if sp._fv_dim_step >= steps:
                        sp._fv_dim_timer.stop()
                except Exception:
                    try: sp._fv_dim_timer.stop()
                    except Exception: pass
            sp._fv_dim_timer.timeout.connect(_tick)
            sp._fv_dim_timer.start(max(10, int(duration_ms / max(1, steps))))
        except Exception:
            pass

    try:
        try:
            interval = int(sp._timer.interval())
        except Exception:
            interval = 2000  # reasonable default
        dim_duration = 500  # lengthen the transition a little
        dim_at = max(0, interval - dim_duration)

        dim_timer = QTimer(sp)
        dim_timer.setSingleShot(True)
        dim_timer.timeout.connect(lambda: _fv_start_dim(dim_duration))
        dim_timer.start(dim_at)
        # Do not expose the main window while the splash is still active.

        # Drive the splash lifetime (unchanged)
        loop = QEventLoop()
        sp._timer.timeout.connect(loop.quit)
        sp._timer.start()
        sp.closed.connect(loop.quit)
        loop.exec()
    except Exception:
        pass
    return sp


def _loading_intro():
    import sys
    import threading
    import queue
    import time
    from PySide6.QtCore import QPropertyAnimation
    from PySide6.QtGui import QPainter, QPen, QColor, QKeySequence, QShortcut

    app = QApplication([sys.argv[0]])
    app.setQuitOnLastWindowClosed(False)
    messages = queue.SimpleQueue()

    def read_status():
        # Raw reads avoid a buffered stdin lock at shutdown if Esc is pressed.
        buf = b""
        try:
            while True:
                data = os.read(0, 4096)
                if not data:
                    break
                buf += data
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    messages.put(line.decode("utf-8", "replace").rstrip("\r"))
        except OSError:
            pass
        finally:
            messages.put(None)  # Runner exited, including failed startup.

    threading.Thread(target=read_status, daemon=True).start()
    sp = show_intro_if_enabled()
    if sp is None or sp._closed:
        return
    sp.closed.connect(app.quit)
    sp.setFocusPolicy(Qt.StrongFocus)
    sp.raise_()
    sp.activateWindow()
    sp.setFocus()
    escape = QShortcut(QKeySequence("Esc"), sp)
    escape.setContext(Qt.ApplicationShortcut)
    escape.activated.connect(sp.close)

    # Windows splash windows can remain inactive while MainWindow takes focus.
    key_state = None
    if sys.platform == "win32":
        import ctypes
        key_state = ctypes.windll.user32.GetAsyncKeyState

    class StatusStrip(QWidget):
        message = ""
        ready = False

        def paintEvent(self, event):
            painter = QPainter(self)
            try:
                painter.setRenderHint(QPainter.Antialiasing)
                painter.fillRect(self.rect(), QColor(5, 9, 17, 198))
                y = self.height() // 2
                font = self.font()
                font.setPixelSize(max(13, min(19, self.width() // 80)))
                painter.setFont(font)
                metrics = painter.fontMetrics()
                hint = "Esc  ·  Hide intro" if self.width() >= 720 else "Esc"
                right = metrics.horizontalAdvance(hint) + 22
                painter.setPen(QColor("#c1cbd9"))
                painter.drawText(self.rect().adjusted(0, 0, -20, 0),
                                 Qt.AlignRight | Qt.AlignVCenter, hint)
                painter.setPen(Qt.white)
                area = self.rect().adjusted(56, 0, -right-20, 0)
                painter.drawText(area, Qt.AlignLeft | Qt.AlignVCenter,
                                 metrics.elidedText(self.message, Qt.ElideRight, area.width()))
                painter.setPen(QPen(QColor("#64dcc0" if self.ready else "#6dcaff"),
                                    3, Qt.SolidLine, Qt.RoundCap))
                if self.ready:
                    painter.drawLine(21, y, 27, y+6)
                    painter.drawLine(27, y+6, 39, y-7)
                else:
                    angle = int(time.monotonic()*300) % 360
                    painter.drawArc(20, y-10, 20, 20, -angle*16, 255*16)
            finally:
                painter.end()

    strip = StatusStrip(sp)
    strip.setAttribute(Qt.WA_TransparentForMouseEvents)
    strip.show()
    fade = QPropertyAnimation(sp, b"windowOpacity", sp)
    fade.setDuration(220)
    fade.setStartValue(1.0)
    fade.setEndValue(0.0)
    fade.finished.connect(sp.close)
    earliest = time.monotonic() + sp._timer.interval()/1000
    closing = False

    def tick():
        nonlocal closing
        if key_state and key_state(0x1B) & 0x8000:
            sp.close()
            return
        while not messages.empty():
            line = messages.get()
            if line is None:
                sp.close()
                return
            strip.message = line[1:]
            strip.ready = line.startswith("R")
        height = max(48, min(74, sp.height() // 16))
        strip.setGeometry(0, sp.height()-height, sp.width(), height)
        strip.raise_()
        strip.update()
        if strip.ready and not closing and time.monotonic() >= earliest:
            closing = True
            fade.start()

    clock = QTimer(sp)
    clock.timeout.connect(tick)
    clock.start(33)
    QTimer.singleShot(0, tick)
    app.exec()


if __name__ == "__main__":
    _loading_intro()
