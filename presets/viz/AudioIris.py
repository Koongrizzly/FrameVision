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
class AudioIris(BaseVisualizer):
    display_name = 'Audio Iris'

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
        k=self.hit; t=self.age; self.phase+=dt*(.6+1.6*m+2*k)
        p.save()
        try:
            p.setRenderHint(QPainter.Antialiasing,True)
            p.fillRect(r,QColor(5,8,17))
            p.setClipRect(r)
            p.translate(r.center()); p.scale(min(w,h)/600,min(w,h)/600)
            X=w*300/min(w,h); Y=h*300/min(w,h)
            for i in range(64):
                a=i*pi/32+self.phase*.12; v=b[int(i*len(b)/64)] if b else 0; hue=170+120*i/64+60*k
                start=52+50*k; end=125+85*v+65*k
                pts=[(cos(a-.035)*start,sin(a-.035)*start),(cos(a+.045)*end,sin(a+.045)*end),(cos(a+.06)*(end+16*q),sin(a+.06)*(end+16*q)),(cos(a+.075)*start,sin(a+.075)*start)]
                poly(p,pts,hue,155+80*k,65+100*k,1)
            ring(p,0,0,42+38*k,195,240,2+5*k)
            dot(p,0,0,9+12*k,190)
        finally:
            p.restore()
