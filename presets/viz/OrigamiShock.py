from math import sin, cos, pi, exp, sqrt
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF, QBrush
from helpers.music import BaseVisualizer, register_visualizer


def clamp(x):
    return max(0.0, min(1.0, x))


def color(h, a=255, s=210, v=255):
    return QColor.fromHsv(int(h)%360, int(s), int(v), int(max(0,min(255,a))))


def line(p, x, y, X, Y, hue, a=200, width=1.5):
    pen=QPen(color(hue,a)); pen.setWidthF(width); p.setPen(pen)
    p.drawLine(QPointF(x,y), QPointF(X,Y))


def dot(p,x,y,rad,hue,a=220):
    p.setPen(Qt.NoPen); p.setBrush(color(hue,a)); p.drawEllipse(QPointF(x,y),rad,rad)


def poly(p, pts, hue, a=180, fill=0, width=1.5):
    pen=QPen(color(hue,a)); pen.setWidthF(width); p.setPen(pen)
    p.setBrush(QBrush(color(hue,fill)) if fill else QBrush(Qt.NoBrush))
    p.drawPolygon(QPolygonF([QPointF(x,y) for x,y in pts]))


def ring(p,x,y,rad,hue,a=200,width=1.5):
    pen=QPen(color(hue,a)); pen.setWidthF(width); p.setPen(pen); p.setBrush(Qt.NoBrush)
    p.drawEllipse(QPointF(x,y),rad,rad)


@register_visualizer
class OrigamiShock(BaseVisualizer):
    display_name = 'Origami Shock'

    def __init__(self):
        super().__init__()
        self.last = None
        self.age = 0.0
        self.base = None
        self.prev = None
        self.hit = 0.0
        self.midbase = None
        self.highbase = None
        self.phase = 0.0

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

    def paint(self,p,r,bands,rms,t):
        w,h=float(r.width()),float(r.height())
        if min(w,h)<1: return
        dt=1/30 if self.last is None else max(0.0,min(.15,float(t)-self.last))
        if self.last is not None and (t<self.last or t-self.last>1):
            dt=1/30; self.base=None; self.prev=None; self.midbase=None; self.highbase=None; self.hit=0
        self.last=t; self.age+=dt
        b=[clamp(float(x)) for x in bands] if bands is not None else []
        n=len(b); a=max(1,n//8); j=max(a+1,n//2)
        lo=sum(b[:a])/max(1,len(b[:a])); mid=sum(b[a:j])/max(1,len(b[a:j])); hi=sum(b[j:])/max(1,len(b[j:]))
        if self.base is None:
            self.base=lo; self.prev=lo; self.midbase=mid; self.highbase=hi
        # Immediate onset from relative bass rise; sustained loudness cannot hold the pulse.
        rise=max(0,lo-self.prev); contrast=max(0,lo-self.base)
        impulse=clamp(4.5*rise + 1.8*contrast) if rise>.012 else 0.0
        self.hit=max(impulse,self.hit*exp(-dt/.085))
        self.base+=(lo-self.base)*(1-exp(-dt/.45)); self.prev=lo
        self.midbase+=(mid-self.midbase)*(1-exp(-dt/.45)); self.highbase+=(hi-self.highbase)*(1-exp(-dt/.45))
        m=clamp(mid*.55+max(0,mid-self.midbase)*2.5); q=clamp(hi*.45+max(0,hi-self.highbase)*3)
        motion=self._motion(bands,rms,t)
        def band(i,total):
            pos=max(0.,min(len(motion)-1,i*(len(motion)-1)/max(1,total-1)))
            j=int(pos); return motion[j]+(motion[min(j+1,len(motion)-1)]-motion[j])*(pos-j)
        k=max(self.hit, sum(motion[:max(1,len(motion)//6)])/max(1,len(motion)//6)); t=self.age; self.phase+=dt*(.6+1.6*m+2*k)
        p.save()
        try:
            p.setRenderHint(QPainter.Antialiasing,True)
            p.fillRect(r,QColor(5,8,17))
            p.setClipRect(r)
            p.translate(r.center()); p.scale(min(w,h)/600,min(w,h)/600)
            X=w*300/min(w,h); Y=h*300/min(w,h)
            for row in range(-4,5):
                for col in range(-7,8):
                    v=band((abs(col)*3+abs(row)*5)%32,32); x=col*65+32*(row%2); y=row*65; a=v*pi
                    z=5+32*v; hue=28+170*(.5+.5*sin(row*.4+col*.32+t*.5))
                    pts=[(x-z,y+z),(x+z,y+z),(x+cos(a)*z,y+z*(1-3*v))]
                    poly(p,pts,hue,160+75*k,55+100*k,1.2)
                    poly(p,[pts[0],pts[2],(x,y+z*.55)],hue+40,140,55+70*k,1)
                    if q>.12: dot(p,*pts[2],1.2+3*q,hue+30)
        finally:
            p.restore()
