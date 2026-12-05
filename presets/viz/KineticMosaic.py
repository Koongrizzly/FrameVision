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
class KineticMosaic(BaseVisualizer):
    display_name = 'Kinetic Mosaic'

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
            size=50; cols=min(35,int(X/size)+2); rows=min(24,int(Y/size)+2)
            for i in range(-cols,cols+1):
                for j in range(-rows,rows+1):
                    v=band((abs(i)*3+abs(j)*5)%32,32); x=i*size*(.65+.75*v); y=j*size*(.65+.75*v); d=sqrt(i*i+j*j); wave=sin(d*.8-t*2)
                    a=(i+j)*.25+self.phase*.35+v*2.8; rr=3+32*v
                    hue=210+85*sin(i*.27+j*.3+t*.4)+65*k
                    pts=[(x+rr*cos(a+l*pi/2),y+rr*sin(a+l*pi/2)) for l in range(4)]
                    poly(p,pts,hue,100+140*k,28+65*k,1+1.4*q)
        finally:
            p.restore()
