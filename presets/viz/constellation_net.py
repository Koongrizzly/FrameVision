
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
class ConstellationNet(BaseVisualizer):
    display_name = "Constellation Net"

    def __init__(self):
        super().__init__()
        self._env_lo = self._env_mid = self._env_hi = 0.0
        self.N = 64
        self.phase = [random()*6.28 for _ in range(self.N)]

    def paint(self, p: QPainter, r, bands, rms, t):
        w, h = int(r.width()), int(r.height())
        if w <= 0 or h <= 0:
            return

        lo, mid, hi = _split(bands)
        pulse, _, _, _ = _kick(self, bands, rms, t)
        self._env_lo = _env_step(self._env_lo, lo + 0.4*rms, 0.55, 0.22)
        self._env_mid = _env_step(self._env_mid, mid, 0.55, 0.22)
        self._env_hi = _env_step(self._env_hi, hi, 0.6, 0.24)

        p.fillRect(r, QColor(1, 1, 6))

        cx, cy = w*0.5, h*0.5
        rx = w*0.42*(0.76 + 0.13*self._env_lo + 0.35*pulse)
        ry = h*0.36*(0.76 + 0.13*self._env_mid + 0.35*pulse)

        pts = []
        for i in range(self.N):
            a = 1.3*sin(0.7*t + self.phase[i]) + self.phase[i]
            b = 1.7*cos(0.6*t + self.phase[i]*1.3)
            x = cx + rx * sin(a)
            y = cy + ry * cos(b)
            pts.append((x,y))

        # draw connections
        p.setPen(QPen(QColor(120, 210, 255, int(75+100*pulse)), 1))
        thresh = min(w,h)*(0.10 + 0.12*self._env_hi + 0.09*pulse)
        for i in range(self.N):
            xi, yi = pts[i]
            for j in range(i+1, self.N):
                xj, yj = pts[j]
                dx, dy = xi-xj, yi-yj
                d2 = dx*dx + dy*dy
                if d2 < thresh*thresh:
                    p.drawLine(QPointF(xi, yi), QPointF(xj, yj))

        # draw stars
        p.setPen(Qt.NoPen)
        for i,(x,y) in enumerate(pts):
            a = 140 + int(100*self._env_hi)
            hue = int((210 + 2*i) % 360)
            p.setBrush(QBrush(QColor.fromHsv(hue, 180, 255, a)))
            s = 2.0 + 1.5*self._env_hi + 3*pulse
            p.drawEllipse(QPointF(x,y), s, s)
