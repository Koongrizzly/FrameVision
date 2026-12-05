
from math import sin, cos, pi
from random import random
from PySide6.QtGui import QPainter, QPen, QColor, QBrush, QPainterPath
from PySide6.QtCore import QRectF, QPointF, Qt
from helpers.music import register_visualizer, BaseVisualizer


def _split(bands):
    if not bands:
        return 0.0, 0.0, 0.0
    n = len(bands)
    a = max(1, n // 6)
    b = max(a + 1, n // 2)
    lo = sum(bands[:a]) / a
    mid = sum(bands[a:b]) / max(1, (b - a))
    hi = sum(bands[b:]) / max(1, (n - b))
    return lo, mid, hi


def _env_step(env, target, up=0.5, down=0.2):
    if target > env:
        return (1 - up) * env + up * target
    else:
        return (1 - down) * env + down * target



def _kick(self, bands, rms, t):
    # Detect fresh low-frequency rises, rather than sustained loudness.
    n = len(bands) if bands else 0
    low = sum(bands[:max(1,n//8)]) / max(1,n//8) if n else 0.0
    low = max(0.0, min(1.0, float(low)))
    prev, baseline, pulse, last, hit_at, count = getattr(self, '_fv_kick_state', (low, low, 0.0, t-1/30, -1e9, 0))
    dt = t-last
    if dt < 0 or dt > 0.25:
        prev, baseline, pulse, hit_at, dt = low, low, 0.0, -1e9, 1/30
    dt = max(0.0, dt)
    rise = max(0.0, low-prev)
    threshold = max(0.012, 0.065*baseline)
    hit = rise > threshold and t-hit_at >= 0.105
    pulse *= 0.5 ** (dt/0.055)
    if hit:
        pulse = max(pulse, min(1.0, 0.45 + 0.55*rise/max(threshold*3, 0.035)))
        hit_at, count = t, count+1
    baseline += (low-baseline)*(1-0.5**(dt/0.45))
    self._fv_kick_state = (low, baseline, pulse, t, hit_at, count)
    return pulse, hit, count, dt


@register_visualizer
class CosmicSpiral(BaseVisualizer):
    display_name = "Cosmic Spiral"

    def __init__(self):
        super().__init__()
        self._env_lo = self._env_mid = self._env_hi = 0.0
        self._angle = 0.0

    def paint(self, p: QPainter, r, bands, rms, t):
        w, h = int(r.width()), int(r.height())
        if w <= 0 or h <= 0:
            return
        p.setRenderHint(QPainter.Antialiasing, True)

        lo, mid, hi = _split(bands)
        pulse, _, _, dt = _kick(self, bands, rms, t)
        self._env_lo = _env_step(self._env_lo, lo + 0.4 * rms, 0.55, 0.22)
        self._env_mid = _env_step(self._env_mid, mid, 0.5, 0.2)
        self._env_hi = _env_step(self._env_hi, hi, 0.55, 0.24)

        p.fillRect(r, QColor(3, 5, 12))
        cx, cy = w * 0.5, h * 0.5

        self._angle += (25 + 55 * self._env_mid + 100*pulse) * dt
        p.setPen(Qt.NoPen)

        arms = 5
        max_r = min(w, h) * (0.36 + 0.16*pulse)
        for a in range(arms):
            base = self._angle + a * (360.0 / arms)
            for i in range(80):
                f = i / 80.0
                ang = (base + (260 + 95*pulse) * f) * pi / 180.0
                radius = max_r * (f ** 0.8)
                x = cx + cos(ang) * radius
                y = cy + sin(ang) * radius
                alpha = int(40 + 200 * (1.0 - f))
                hue = int((base + 120 * f + 200 * self._env_hi) % 360)
                col = QColor.fromHsv(hue, 180, 220, alpha)
                size = 2 + 3 * (1.0 - f) + 3 * self._env_lo + 3*pulse
                p.setBrush(col)
                p.drawEllipse(QPointF(x, y), size, size * 0.85)

        core_r = min(w, h) * (0.045 + 0.035 * self._env_lo + 0.075*pulse)
        p.setBrush(QBrush(QColor(255, 255, 255, 200)))
        p.drawEllipse(QPointF(cx, cy), core_r, core_r)
