from math import exp, sin, cos, pi, sqrt
from random import Random
from PySide6.QtGui import QPainter, QPen, QColor, QBrush, QRadialGradient, QLinearGradient, QPainterPath, QFont
from PySide6.QtCore import QPointF, QRectF
from helpers.music import register_visualizer, BaseVisualizer

_rng = Random(777)
_prev = []
_env = 0.0
_gate = 0.0
def _midhi(bands):
    if not bands: return 0.0
    n = len(bands); cut = max(1, n//6)
    s=c=0.0
    for i in range(cut, n):
        w = 0.35 + 0.65*((i-cut)/max(1, n-cut))
        s += w*bands[i]; c += 1
    return s/max(1,c)

def _flux(bands):
    global _prev
    if not bands:
        _prev = []; return 0.0
    n = len(bands)
    if not _prev or len(_prev)!=n:
        _prev = [0.0]*n
    cut = max(1, n//6); f=c=0.0
    for i in range(cut, n):
        d = bands[i]-_prev[i]
        if d>0: f += d*(0.3+0.7*((i-cut)/max(1,n-cut)))
        c += 1
    _prev = [0.88*_prev[i] + 0.12*bands[i] for i in range(n)]
    return f/max(1,c)

def music_env(bands, rms):
    global _env,_gate
    e=_midhi(bands); f=_flux(bands)
    target = 0.55*e + 1.30*f + 0.20*rms
    target = target/(1+0.7*target)
    if target>_env: _env = 0.70*_env + 0.30*target
    else: _env = 0.92*_env + 0.08*target
    hi,lo = 0.30, 0.18
    g = 1.0 if f>hi else (0.0 if f<lo else _gate)
    _gate = 0.82*_gate + 0.18*g
    return max(0.0,min(1.0,_env)), max(0.0,min(1.0,_gate))

_sdict = {}
def spring_to(key, target, t, k=28.0, c=6.5, lo=0.3, hi=3.0):
    s, v, pt = _sdict.get(key, (1.0, 0.0, None))
    if pt is None:
        _sdict[key] = (s, v, t)
        return 1.0
    dt = max(0.0, min(0.033, t-pt))
    a = -k*(s-target) - c*v
    v += a*dt
    s += v*dt
    if s<lo: s=lo
    if s>hi: s=hi
    _sdict[key] = (s, v, t)
    return s

def clamp(x): return max(0., min(1., x))

def _kick(self, bands, rms, t):
    v=self._motion(bands,rms,t)
    low=max(v[:max(1,len(v)//5)])
    # Continuous motion even when no discrete onset crosses a threshold.
    pulse=clamp(.65*low+.35*max(v))
    prev=getattr(self,'_last_pulse',0.)
    hit=pulse>prev+.08
    self._last_pulse=pulse
    return pulse,hit,0,1/30



@register_visualizer
class BalloonTrio(BaseVisualizer):
    display_name = "Balloon Trio"
    def _motion(self, bands, rms, t):
        b = [max(0., float(x)) for x in bands] if bands is not None else []
        if not b: b = [0.]*32
        old = getattr(self, '_motion_state', None)
        if old is None or len(old[0]) != len(b) or t < old[3] or t-old[3]>1:
            floor, peak, prev = b[:], b[:], b[:]
            dt=1/30
        else:
            floor, peak, prev, last = old
            dt=max(0., min(.15,t-last))
        v=[]
        for i,x in enumerate(b):
            floor[i]=min(x, floor[i]+(x-floor[i])*(1-exp(-dt/2.5)))
            peak[i]=max(x,peak[i]*exp(-dt/2.5))
            # Direct magnitude plus contrast and instantaneous changes, including falls.
            relative=clamp((x-floor[i])/max(.018,peak[i]-floor[i]))
            direct=clamp(x*1.7)
            v.append(clamp(.23*direct+.77*relative+2.5*max(0,x-prev[i])))
        self._motion_state=(floor,peak,b[:],t)
        return v

    def paint(self, p: QPainter, r, bands, rms, t):
        w,h=int(r.width()),int(r.height())
        if w<=0 or h<=0: return
        p.fillRect(r,QBrush(QColor(8,8,16)))
        env, gate = music_env(bands, rms)
        motion=self._motion(bands,rms,t)
        pulse=max(motion[:max(1,len(motion)//5)])
        cx, cy = r.center().x(), r.center().y()
        unit = min(w,h)/420.0
        offs = [-140*unit, 0, 140*unit]
        for i,dx in enumerate(offs):
            x = cx + dx
            y = cy - unit*(40*sin(t*(1.5+0.4*i)+i) + 95*max(motion[i*len(motion)//3:(i+1)*len(motion)//3],default=0.) + 15*env)
            segment=motion[i*len(motion)//3:(i+1)*len(motion)//3]
            v=max(segment,default=0.)
            rad = unit*(13+48*v)
            hue = int((t*45 + i*100) % 360)
            g = QRadialGradient(QPointF(x, y), rad*1.8)
            g.setColorAt(0.0, QColor.fromHsv(hue,220,255,230))
            g.setColorAt(1.0, QColor.fromHsv(hue,220,0,0))
            p.setBrush(QBrush(g))
            p.setPen(QPen(QColor(255,255,255,35), 2))
            p.drawEllipse(QPointF(x,y), rad, rad*1.25)
            p.setPen(QPen(QColor.fromHsv(hue,220,255,220),2))
            p.drawLine(QPointF(x, y+rad*1.2), QPointF(x, y+rad*1.2 + unit*(70 + 30*sin(t+i))))
