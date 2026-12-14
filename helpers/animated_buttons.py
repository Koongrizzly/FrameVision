from __future__ import annotations

import math
import random
import re
import logging
import time
from pathlib import Path
from typing import Optional, Dict, Any

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt, QSettings, QTimer, QEvent


def _log(message, exc=False):
    try:
        logger = logging.getLogger('FrameVision.animated_buttons')
        if not logger.handlers:
            folder = Path(__file__).resolve().parent.parent / 'logs'
            folder.mkdir(parents=True, exist_ok=True)
            from logging.handlers import RotatingFileHandler
            handler = RotatingFileHandler(folder / 'animated_buttons.log', maxBytes=512000, backupCount=1, encoding='utf-8')
            handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
            logger.propagate = False
        logger.error(message, exc_info=True) if exc else logger.info(message)
    except Exception:
        pass


EFFECTS = (
    ('shift', 'Color shift', 'Full rainbow color cycling, independent of theme accents.'),
    ('boomerang', 'Boomerang', 'A highlight travels left to right and back.'),
    ('scanline', 'Scanline', 'A bright horizontal line sweeps down the button.'),
    ('shimmer', 'Shimmer', 'A diagonal band of light travels across the button.'),
    ('edge_trace', 'Edge trace', 'A moving accent traces the button perimeter.'),
    ('radar_sweep', 'Radar sweep', 'A rotating radar fan sweeps across the button.'),
    ('liquid_fill', 'Liquid fill', 'A smooth accent fill rises from the bottom.'),
    ('energy_pulse', 'Energy pulse', 'An expanding concentric energy ring.'),
    ('holographic', 'Holographic', 'Moving iridescent bands derived from the theme accents.'),
    ('plasma_flow', 'Plasma flow', 'Two flowing ribbons of theme colors rotate across the button.'),
    ('shockwave', 'Shockwave', 'Two expanding, fading concentric waves.'),
    ('crossfire', 'Crossfire', 'Two intersecting diagonal light beams.'),
    ('border_runner', 'Border runner', 'A bright comet travels around the perimeter.'),
    ('random', 'Random (each hover)', 'Choose one of the thirteen effects on every hover.'),
)
MODES = tuple(item[0] for item in EFFECTS)
DEFAULT_MODE = 'boomerang'
DEFAULT_SPEED = 50
DEFAULT_INTENSITY = 65


def normalize_mode(value):
    mode = str(value or '').strip().lower()
    if mode == 'magnetic_lift':
        return 'plasma_flow'
    return mode if mode in MODES else DEFAULT_MODE


def setting_percent(settings, key, default):
    try:
        return max(0, min(100, int(settings.value(key, default))))
    except (TypeError, ValueError, OverflowError):
        return default


def _clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def _blend(a, b, t):
    t = _clamp(t)
    return QtGui.QColor.fromRgbF(
        a.redF() + (b.redF()-a.redF())*t,
        a.greenF() + (b.greenF()-a.greenF())*t,
        a.blueF() + (b.blueF()-a.blueF())*t, 1.0)


def _rgba(c, alpha=255):
    return f'rgba({c.red()},{c.green()},{c.blue()},{int(_clamp(alpha,0,255))})'


def _contrast(a, b):
    def lum(c):
        def lin(v):
            return v / 12.92 if v <= .04045 else ((v+.055)/1.055)**2.4
        return .2126*lin(c.redF()) + .7152*lin(c.greenF()) + .0722*lin(c.blueF())
    x, y = sorted((lum(a), lum(b)))
    return (y+.05)/(x+.05)


def _safe_fill(base, target, amount, fg):
    # Keep one consistent label color across all animation frames and gradient stops.
    # Restrict tint if the theme is already close to the contrast limit.
    threshold = min(4.5, _contrast(base, fg))
    amount = _clamp(amount)
    for _ in range(12):
        c = _blend(base, target, amount)
        if _contrast(c, fg) >= threshold - .001:
            return c
        amount *= .65
    return base


_COLOR_RE = re.compile(r'#[0-9a-fA-F]{8}\b|#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b|rgba?\([^)]*\)|\b[a-zA-Z]+\b')


def _qss_color(value):
    # Accept plain QSS colors; don't mistake gradient coordinates for colors.
    value = value.strip()
    if value.startswith(('rgb(', 'rgba(')):
        try:
            parts = value[value.index('(')+1:value.rindex(')')].split(',')
            rgb = [round(float(v.strip().rstrip('%'))*2.55) if '%' in v else round(float(v)) for v in parts[:3]]
            if len(rgb) == 3 and all(0 <= v <= 255 for v in rgb):
                return QtGui.QColor(*rgb)
        except (ValueError, IndexError):
            return None
    if value.startswith('#') or value.isalpha():
        color = QtGui.QColor(value)
        if color.isValid() and color.alpha() > 0:
            return color
    return None


def _theme_accents(app, btn, palette):
    accent = palette.color(QtGui.QPalette.ColorRole.Highlight)
    second = palette.color(QtGui.QPalette.ColorRole.Link)
    # FrameVision themes can be stylesheet-only, so use actual theme QSS accents
    # rather than trusting the Windows palette's default blue highlight.
    qss = app.styleSheet() or ''
    rules = re.findall(r'([^{}]+)\{([^{}]*)\}', qss)
    def find_color(selectors, properties):
        result = None
        for selector, body in rules:
            if not any(term in selector for term in selectors):
                continue
            for prop in properties:
                m = re.search(r'(?:^|;)\s*' + re.escape(prop) + r'\s*:\s*([^;]+)', body)
                if m:
                    color = _qss_color(m.group(1))
                    if color is not None:
                        result = color
                        break
        return result
    handle = find_color(('QSlider::handle',), ('background-color', 'background'))
    selected = find_color(('QTabBar::tab:selected',), ('border-bottom-color', 'color', 'background-color', 'background'))
    highlight = None
    for m in re.finditer(r'\bselection-background-color\s*:\s*([^;{}]+)', qss):
        c = _qss_color(m.group(1))
        if c is not None:
            highlight = c
    accent = handle or selected or highlight or accent
    second = selected or highlight or second
    if not second.isValid() or (not qss and second == accent):
        second = accent.lighter(130)
    elif handle is not None and selected is None and highlight is None:
        second = accent.lighter(130)
    return accent, second


def _button_base(btn):
    """Sample the actual styled button bevel, excluding its text and icon."""
    palette = btn.palette()
    base = palette.color(QtGui.QPalette.ColorRole.Button)
    fg = palette.color(QtGui.QPalette.ColorRole.ButtonText)
    # Sampling is optional: never let a platform-specific style or enum prevent hover.
    try:
        opt = QtWidgets.QStyleOptionButton()
        opt.initFrom(btn)
        opt.rect = QtCore.QRect(0, 0, max(1, btn.width()), max(1, btn.height()))
        opt.state &= ~QtWidgets.QStyle.StateFlag.State_MouseOver
        opt.state &= ~QtWidgets.QStyle.StateFlag.State_Sunken
        image = QtGui.QImage(opt.rect.size(), QtGui.QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(Qt.GlobalColor.transparent)
        painter = QtGui.QPainter(image)
        try:
            btn.style().drawControl(QtWidgets.QStyle.ControlElement.CE_PushButtonBevel, opt, painter, btn)
        finally:
            painter.end()
        sample = image.pixelColor(image.width()//2, image.height()//2)
        if sample.isValid() and sample.alpha() >= 230:
            base = sample
        fg = opt.palette.color(QtGui.QPalette.ColorRole.ButtonText)
    except Exception:
        _log('Button style sampling failed; using palette', True)
    if _contrast(base, fg) < 4.5:
        fg = max((QtGui.QColor('black'), QtGui.QColor('white')), key=lambda c: _contrast(base, c))
    return base, fg, palette


class _EdgeOverlay(QtWidgets.QWidget):
    """Transparent, mouse-pass-through perimeter tracer. No QSS border changes."""
    def __init__(self, button):
        super().__init__(button)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.phase = 0.0
        self.strength = .65
        self.accent = QtGui.QColor('white')
        self.runner = False
        self.setGeometry(button.rect())
        self.show()
        self.raise_()

    def paintEvent(self, event):
        if self.strength <= 0 or self.width() < 8 or self.height() < 8:
            return
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        path = QtGui.QPainterPath()
        r = QtCore.QRectF(self.rect()).adjusted(2, 2, -2, -2)
        radius = min(8.0, r.height()/3)
        path.addRoundedRect(r, radius, radius)
        length = path.length()
        if length <= 0:
            p.end()
            return
        if self.runner:
            # Longer comet with a bright head, distinct from the short edge trace.
            for i in range(40):
                f = i / 40
                a = (self.phase - .42 + f*.42) % 1
                b = (self.phase - .42 + (i+1)/40*.42) % 1
                if b < a:
                    continue
                color = QtGui.QColor(self.accent)
                color.setAlphaF(_clamp(self.strength * f**2))
                pen = QtGui.QPen(color, 1.0 + 2.4*self.strength*f)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                p.setPen(pen)
                p.drawLine(path.pointAtPercent(path.percentAtLength(length*a)),
                           path.pointAtPercent(path.percentAtLength(length*b)))
            p.end()
            return
        # Short tapered tail follows the actual rounded perimeter.
        for i in range(24):
            f = i / 24
            a = (self.phase - .24 + f*.24) % 1
            b = (self.phase - .24 + (i+1)/24*.24) % 1
            if b < a:
                continue
            color = QtGui.QColor(self.accent)
            color.setAlphaF(_clamp(self.strength * (.12 + .88*f)))
            pen = QtGui.QPen(color, 1.4 + 1.5*self.strength)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawLine(path.pointAtPercent(path.percentAtLength(length*a)),
                       path.pointAtPercent(path.percentAtLength(length*b)))
        p.end()


class _CrossfireOverlay(QtWidgets.QWidget):
    def __init__(self, button):
        super().__init__(button)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.phase = 0.0
        self.strength = .65
        self.accent = QtGui.QColor('white')
        self.second = QtGui.QColor('white')
        self.setGeometry(button.rect())
        self.show()
        self.raise_()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        try:
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            r = QtCore.QRectF(self.rect()).adjusted(2,2,-2,-2)
            path = QtGui.QPainterPath()
            path.addRoundedRect(r, min(8.,r.height()/3), min(8.,r.height()/3))
            painter.setClipPath(path)
            for phase, color, direction in ((self.phase,self.accent,1),(1-self.phase,self.second,-1)):
                x = r.left() + (phase*1.5-.25)*r.width()
                w = max(4.,r.width()*.13)
                grad = QtGui.QLinearGradient(x-w,r.center().y(),x+w,r.center().y()+direction*r.height()*.5)
                clear = QtGui.QColor(color); clear.setAlpha(0)
                light = QtGui.QColor(color); light.setAlphaF(.22*self.strength)
                grad.setColorAt(0,clear); grad.setColorAt(.5,light); grad.setColorAt(1,clear)
                painter.fillPath(path, QtGui.QBrush(grad))
        finally:
            painter.end()


class AnimatedButtonsManager(QtCore.QObject):
    """Existing app-wide API; one shared timer runs only for visible hovered buttons."""
    _APP_PROP = '_fv_animated_buttons_manager'
    _HOVER_MARK = '/* fv_animbtn_hover */'
    _KEYWORDS = ('view results', 'queue', 'restart app', 'analyze', 'clear program cache', 'apply', 'show qsettings in cmd')
    _RANDOM_CHOICES = tuple(mode for mode in MODES if mode != 'random')

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.s = QSettings('FrameVision', 'FrameVision')
        self.enabled = False
        self.mode = DEFAULT_MODE
        self.speed = DEFAULT_SPEED
        self.intensity = DEFAULT_INTENSITY
        self._starting = set()
        self._stopping = set()
        self._active: Dict[QtWidgets.QPushButton, Dict[str, Any]] = {}
        self._timer = QTimer(self)
        self._timer.setInterval(45)
        self._timer.timeout.connect(self._tick)
        self.app.installEventFilter(self)
        self._apply_from_settings_internal()
        _log(f"Manager installed: enabled={self.enabled}, mode={self.mode}, speed={self.speed}, intensity={self.intensity}")

    @staticmethod
    def install(app: Optional[QtWidgets.QApplication] = None):
        try:
            app = app or QtWidgets.QApplication.instance()
            if app is None:
                return None
            mgr = getattr(app, AnimatedButtonsManager._APP_PROP, None)
            if isinstance(mgr, AnimatedButtonsManager):
                return mgr
            mgr = AnimatedButtonsManager(app)
            setattr(app, AnimatedButtonsManager._APP_PROP, mgr)
            return mgr
        except Exception:
            _log("Manager installation failed", True)
            return None

    @staticmethod
    def apply_from_settings(app=None):
        mgr = AnimatedButtonsManager.install(app)
        if mgr is not None:
            mgr._apply_from_settings_internal()

    def _is_target(self, btn):
        return bool(btn.property('fv_animbtn_preview')) or any(k in (btn.text() or '').lower() for k in self._KEYWORDS)

    def _effective_mode_for_hover(self):
        return random.choice(self._RANDOM_CHOICES) if self.mode == 'random' else self.mode

    def _apply_from_settings_internal(self):
        self.s.sync()
        try:
            enabled = self.s.value('animated_buttons_enabled', False, type=bool)
        except Exception:
            enabled = False
        mode = normalize_mode(self.s.value('animated_buttons_mode', DEFAULT_MODE))
        speed = setting_percent(self.s, 'animated_buttons_speed', DEFAULT_SPEED)
        intensity = setting_percent(self.s, 'animated_buttons_intensity', DEFAULT_INTENSITY)
        changed = (enabled, mode, speed, intensity) != (self.enabled, self.mode, self.speed, self.intensity)
        self.enabled, self.mode, self.speed, self.intensity = enabled, mode, speed, intensity
        if changed or not enabled:
            self._stop_all()
        if changed:
            _log(f"Settings: enabled={enabled}, mode={mode}, speed={speed}, intensity={intensity}")
        if mode != self.s.value('animated_buttons_mode', DEFAULT_MODE):
            self.s.setValue('animated_buttons_mode', mode)

    def _ensure_orig_style(self, btn):
        ss = (btn.styleSheet() or '').split(self._HOVER_MARK, 1)[0].rstrip()
        if btn.styleSheet() != ss:
            btn.setStyleSheet(ss)
        return ss

    def _apply_hover_qss(self, btn, st, qss):
        # If the application's theme changed the widget's local style, don't
        # overwrite the replacement with the stylesheet captured at hover start.
        current = btn.styleSheet() or ''
        if current != st['last_style']:
            st['orig_style'] = current.split(self._HOVER_MARK, 1)[0].rstrip()
        base = st['orig_style']
        combined = base + '\n' + self._HOVER_MARK + '\n' + qss
        if current != combined:
            btn.setStyleSheet(combined)
        st['last_style'] = combined

    def _start(self, btn, preview=False):
        if btn in self._active or btn in self._starting or btn in self._stopping:
            return
        if not self.enabled or not btn.isEnabled() or not btn.isVisible() or not self._is_target(btn) or self.intensity <= 0:
            return
        self._starting.add(btn)
        try:
            original = self._ensure_orig_style(btn)
            base, fg, palette = _button_base(btn)
            try:
                accent, second = _theme_accents(self.app, btn, palette)
            except Exception:
                _log('Theme accent extraction failed; using palette', True)
                accent = palette.color(QtGui.QPalette.ColorRole.Highlight)
                second = accent.lighter(130)
            mode = self._effective_mode_for_hover()
            st = dict(phase=0.0, orig_style=original, last_style=original,
                      mode=mode, base=base, fg=fg, accent=accent, second=second,
                      overlay=None, effect=None, theme_style=self.app.styleSheet(),
                      preview_until=time.monotonic()+2.5 if preview else 0.0)
            self._active[btn] = st
            if mode in ('edge_trace', 'border_runner'):
                st['overlay'] = _EdgeOverlay(btn)
                st['overlay'].runner = mode == 'border_runner'
                st['overlay'].accent = accent
                st['overlay'].strength = self.intensity/100
            elif mode == 'crossfire':
                st['overlay'] = _CrossfireOverlay(btn)
                st['overlay'].accent = accent
                st['overlay'].second = second
            self._render(btn, st)
            if not self._timer.isActive():
                self._timer.start()
        except Exception:
            _log('Could not start animation: ' + str(self.mode), True)
            self._stop(btn)
        finally:
            self._starting.discard(btn)

    def preview(self, btn):
        self._apply_from_settings_internal()
        self._stop(btn)
        _log(f'Preview clicked: enabled={self.enabled}, mode={self.mode}, intensity={self.intensity}')
        self._start(btn, preview=True)

    def _restore_btn(self, btn, st):
        try:
            overlay = st.get('overlay')
            if overlay is not None:
                overlay.hide()
                overlay.deleteLater()
            current = btn.styleSheet() or ''
            if self._HOVER_MARK in current:
                btn.setStyleSheet(current.split(self._HOVER_MARK, 1)[0].rstrip())
            if st.get('effect') is not None and btn.graphicsEffect() is st['effect']:
                btn.setGraphicsEffect(None)
        except RuntimeError:
            pass

    def _stop(self, btn):
        st = self._active.pop(btn, None)
        if st is not None:
            self._stopping.add(btn)
            try:
                self._restore_btn(btn, st)
            finally:
                self._stopping.discard(btn)
        if not self._active:
            self._timer.stop()

    def _stop_all(self):
        for btn in list(self._active):
            self._stop(btn)
        self._timer.stop()

    @staticmethod
    def _gradient(axis, stops):
        # QSS requires monotonically ordered, non-duplicate stops.
        merged = {}
        for pos, color in stops:
            merged[round(_clamp(pos), 4)] = color
        return 'qlineargradient(' + axis + ', ' + ', '.join(f'stop:{pos:.4f} {_rgba(color)}' for pos, color in sorted(merged.items())) + ')'

    def _render(self, btn, st):
        mode, p = st['mode'], st['phase']
        base, fg, accent, second = (st[k] for k in ('base', 'fg', 'accent', 'second'))
        strength = self.intensity/100
        tau = math.tau
        def tint(color, amount):
            return _safe_fill(base, color, amount*strength, fg)
        def band(t, w, axis, low, high):
            return self._gradient(axis, [(0, low), (t-w, low), (t, high), (t+w, low), (1, low)])
        xaxis = 'x1:0,y1:0,x2:1,y2:0'
        yaxis = 'x1:0,y1:0,x2:0,y2:1'
        diagonal = 'x1:0,y1:0,x2:1,y2:1'
        if mode in ('edge_trace', 'border_runner', 'crossfire'):
            overlay = st['overlay']
            overlay.setGeometry(btn.rect())
            overlay.phase = p
            overlay.strength = strength
            overlay.update()
            return
        if mode == 'shift':
            # Deliberately retain the original full-spectrum rainbow.
            h1, h2 = p % 1.0, (p+.33) % 1.0
            raw1 = QtGui.QColor.fromHsvF(h1, .9, .92)
            raw2 = QtGui.QColor.fromHsvF(h2, .9, .92)
            grad = self._gradient(xaxis, [(0,tint(raw1,.98)), (1,tint(raw2,.98))])
        elif mode == 'boomerang':
            t = 1-abs(2*p-1)
            grad = band(t, .22, xaxis, tint(accent,.18), tint(accent,.85))
        elif mode == 'scanline':
            grad = band(p, .13, yaxis, tint(accent,.12), tint(second,.95))
        elif mode == 'shimmer':
            grad = band(p, .14, diagonal, tint(accent,.12), tint(second,.95))
        elif mode == 'radar_sweep':
            # Rotating fan, visibly different from the linear scanline.
            low, high = tint(accent,.08), tint(accent,.92)
            angle = int(p*360)
            grad = (f'qconicalgradient(cx:0.5,cy:0.5,angle:{angle}, '
                    f'stop:0 {_rgba(low)}, stop:0.76 {_rgba(low)}, '
                    f'stop:0.96 {_rgba(high)}, stop:1 {_rgba(low)})')
        elif mode == 'liquid_fill':
            level = .5-.5*math.cos(tau*p)
            edge = 1-level
            grad = self._gradient(yaxis, [(0,base),(edge-.035,base),(edge,tint(second,.78)),(edge+.045,tint(accent,.62)),(1,tint(accent,.42))])
        elif mode == 'energy_pulse':
            # Expanding ring with a gentle fade as it reaches the edge.
            radius = .22 + 1.05*p
            ring = tint(accent,.95*(1-.65*p))
            low = tint(second,.1)
            grad = (f'qradialgradient(cx:0.5,cy:0.5,radius:{radius:.3f}, '
                    f'stop:0 {_rgba(low)}, stop:0.70 {_rgba(low)}, '
                    f'stop:0.84 {_rgba(ring)}, stop:1 {_rgba(low)})')
        elif mode == 'holographic':
            # Traveling multiple theme-related iridescent bands.
            colors = (accent, _blend(accent,second,.45), second)
            stops = []
            for i in range(9):
                x = i/8
                wave = .5+.5*math.sin(tau*(x*2.0-p))
                c = colors[(i//2)%3]
                stops.append((x,tint(c,.12+.76*wave)))
            grad = self._gradient(diagonal, stops)
        elif mode == 'plasma_flow':
            low = tint(accent,.08)
            a, b = tint(accent,.95), tint(second,.85)
            grad = (f'qconicalgradient(cx:0.5,cy:0.5,angle:{int(p*360)}, '
                    f'stop:0 {_rgba(low)}, stop:0.14 {_rgba(a)}, '
                    f'stop:0.36 {_rgba(low)}, stop:0.57 {_rgba(low)}, '
                    f'stop:0.74 {_rgba(b)}, stop:0.96 {_rgba(low)}, stop:1 {_rgba(low)})')
        elif mode == 'shockwave':
            low = tint(accent,.04)
            stops = [(0,low),(1,low)]
            for q in (p,(p+.5)%1):
                r = .06+.88*q
                w = .045
                stops.extend([(r-w,low),(r,tint(second,.94*(1-q))), (r+w,low)])
            merged = {round(_clamp(x),4):c for x,c in stops}
            grad = 'qradialgradient(cx:0.5,cy:0.5,radius:0.8, ' + ', '.join(
                f'stop:{x:.4f} {_rgba(c)}' for x,c in sorted(merged.items())) + ')'
        else:
            return
        self._apply_hover_qss(btn, st, f'QPushButton {{ background: {grad}; color: {_rgba(fg)}; }}')

    def _tick(self):
        if not self.enabled:
            self._stop_all()
            return
        for btn, st in list(self._active.items()):
            try:
                if not btn.isVisible() or not btn.isEnabled() or not self._is_target(btn):
                    self._stop(btn)
                    continue
                if st.get('preview_until', 0) and time.monotonic() >= st['preview_until']:
                    self._stop(btn)
                    continue
                if st['theme_style'] != self.app.styleSheet():
                    self._stop(btn)
                    self._start(btn)
                    continue
                # 0..100 maps to 0.45x..2.2x; midpoint is approximately original speed.
                step = .05 * (0.45 + 1.75*(self.speed/100)**1.65)
                if st['mode'] == 'boomerang':
                    step *= .65
                st['phase'] = (st['phase'] + step) % 1.0
                self._render(btn, st)
            except Exception:
                _log("Animation tick failed: " + str(st.get("mode")), True)
                self._stop(btn)
        if not self._active:
            self._timer.stop()

    def eventFilter(self, obj, ev):
        try:
            et = ev.type()
            if isinstance(obj, QtWidgets.QPushButton):
                if et == QEvent.Type.Enter and self.enabled and self._is_target(obj):
                    self._start(obj)
                elif obj in self._active and et in (QEvent.Type.Hide, QEvent.Type.Destroy, QEvent.Type.EnabledChange, QEvent.Type.Close):
                    self._stop(obj)
                elif obj in self._active and et == QEvent.Type.Leave:
                    if obj not in self._starting and not self._active[obj].get('preview_until', 0):
                        self._stop(obj)
            elif obj is self.app and et in (QEvent.Type.ApplicationPaletteChange, QEvent.Type.ApplicationDeactivate):
                self._stop_all()
        except Exception:
            _log("Animation event filter failed", True)
        return False
