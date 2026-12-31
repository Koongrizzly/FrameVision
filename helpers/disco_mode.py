"""FrameVision sound-reactive GUI accents. No pet or audio packages required."""
import math
import sys
import time
from datetime import date
from PySide6.QtCore import Qt, QObject, QSettings, QTimer, QEvent, QPointF, QRectF
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF, QLinearGradient, QRadialGradient
from PySide6.QtWidgets import (QApplication, QWidget, QHBoxLayout, QLabel, QCheckBox,
                               QPushButton, QComboBox, QSlider)


class OutputMeter:
    """Read the default Windows render endpoint's scalar peak on the Qt GUI thread."""
    def __init__(self):
        import ctypes as c
        from uuid import UUID
        self.c = c
        self.ptr = c.c_void_p()
        self.retry = 0.
        self.guid = lambda value: c.create_string_buffer(UUID(value).bytes_le)
        self.create = c.WinDLL("ole32").CoCreateInstance
        self.create.argtypes = [c.c_void_p, c.c_void_p, c.c_ulong, c.c_void_p, c.POINTER(c.c_void_p)]
        self.create.restype = c.c_long

    def call(self, obj, slot, types=(), *args):
        c = self.c
        table = c.cast(obj, c.POINTER(c.POINTER(c.c_void_p)))[0]
        method = c.WINFUNCTYPE(c.c_long, c.c_void_p, *types)(table[slot])
        if method(obj, *args) < 0:
            raise OSError("Audio endpoint unavailable")

    def close(self):
        if self.ptr:
            self.call(self.ptr, 2)  # IUnknown::Release
            self.ptr = self.c.c_void_p()

    def connect(self):
        c = self.c
        pointer = c.c_void_p
        enum, device = pointer(), pointer()
        cls = self.guid("BCDE0395-E52F-467C-8E3D-C4579291692E")
        iid = self.guid("A95664D2-9614-4F35-A746-DE8DB63617E6")
        meter = self.guid("C02216F6-8C67-4B5B-9D00-D008E73E0064")
        # Use Qt's existing COM apartment. No recording device or audio stream.
        if self.create(cls, None, 1, iid, c.byref(enum)) < 0:
            return
        try:
            self.call(enum, 4, (c.c_int, c.c_int, pointer), 0, 1, c.byref(device))
            self.call(device, 3, (pointer, c.c_ulong, pointer, pointer),
                      meter, 1, None, c.byref(self.ptr))
        finally:
            if device:
                self.call(device, 2)
            self.call(enum, 2)

    def peak(self, now):
        c = self.c
        try:
            if now >= self.retry:
                self.retry = now + 15
                self.close()
                self.connect()
            if self.ptr:
                value = c.c_float()
                self.call(self.ptr, 3, (c.POINTER(c.c_float),), c.byref(value))
                return value.value
        except OSError:
            self.close()
        return 0.


PALETTES = {
    "Disco": ("#ff389b", "#9d70ff", "#27eaff", "#ffe13b"),
    "Techno": ("#00ffc4", "#228aff", "#9aff36", "#35ecff"),
    "Spring": ("#ff89bf", "#ffe5f0", "#9ee984", "#ffcb68"),
    "Summer": ("#ffb326", "#ff7146", "#12e0dc", "#fff18a"),
    "Autumn": ("#ff952e", "#d94c28", "#ffcf57", "#d58545"),
    "Winter": ("#83dbff", "#f7ffff", "#91aaff", "#4fc9ff"),
    "Christmas": ("#ff4458", "#3cef9d", "#ffde67", "#e4faff"),
    "Halloween": ("#ff8b21", "#bb73ff", "#ffb43e", "#a9f549"),
    "New Year": ("#ffd96c", "#faf1ff", "#fa77e2", "#68e9ff"),
}


def seasonal(day):
    m, d = day.month, day.day
    if (m, d) in ((12, 31), (1, 1)):
        return "New Year"
    if m == 12 and 20 <= d <= 26:
        return "Christmas"
    if m == 10 and d >= 25:
        return "Halloween"
    return ("Winter", "Spring", "Summer", "Autumn")[m % 12 // 3]


def line(p, color, width, x, y, u, v):
    p.setPen(QPen(color, width, Qt.SolidLine, Qt.RoundCap))
    p.drawLine(QPointF(x, y), QPointF(u, v))


def motif(p, theme, color, t, i, power):
    p.setPen(Qt.NoPen)
    p.setBrush(color)
    if theme == "Christmas":
        p.drawRoundedRect(QRectF(-2,-6,4,4), 1, 1)
        p.drawEllipse(QRectF(-3,-3,6,8))
        p.setBrush(QColor(255,255,255,184))
        p.drawEllipse(QRectF(-1.6,-2,1.5,3))
    elif theme == "Halloween":
        if i % 2:
            flap = -3 + 3*math.sin(5*t+i)
            p.drawPolygon(QPolygonF([QPointF(x,y) for x,y in
                [(-9,flap),(-2,-1),(-2,-4),(0,-2),(2,-4),(2,-1),(9,flap),
                 (6,3),(4,1),(0,5),(-4,1),(-6,3)]]))
        else:
            p.setBrush(QColor("#ff9224"))
            p.drawEllipse(QRectF(-6,-4,12,9))
            line(p, QColor("#ade25d"), 2, 0,-4,1,-6)
            line(p, QColor("#271729"), 1.6, -3,-1,-2,0)
            line(p, QColor("#271729"), 1.6, 3,-1,2,0)
            line(p, QColor("#271729"), 1.3, -2,2,2,2)
    elif theme == "Spring":
        p.rotate(25*t+i*40)
        for _ in range(5):
            p.drawEllipse(QRectF(-1.9,-5.7,3.8,5))
            p.rotate(72)
        p.setBrush(QColor("#fff59f"))
        p.drawEllipse(QRectF(-1.6,-1.6,3.2,3.2))
    elif theme == "Autumn":
        p.rotate(36 + 30*math.sin(t+i))
        p.drawPolygon(QPolygonF([QPointF(x,y) for x,y in
                                 [(0,-7),(4,-2),(3,2),(0,5),(-3,2),(-4,-2)]]))
        line(p, QColor("#773522"), 1, 0,6,0,-3)
    elif theme in ("Winter", "Summer", "New Year"):
        p.rotate(i*22 + t*12)
        for _ in range(6 if theme == "Winter" else 9):
            if theme == "Winter":
                line(p,color,1.2,0,0,0,-6)
                for side in (-1,1):
                    line(p,color,1,0,-3,side*1.6,-4.5)
                p.rotate(60)
            else:
                r = 3.8 if theme == "Summer" else 1 + 4*power
                line(p,color,1.3,0,-r,0,-r-2)
                p.rotate(40)
        if theme == "Summer":
            p.setPen(Qt.NoPen)
            p.drawEllipse(QRectF(-2.8,-2.8,5.6,5.6))
    elif theme == "Techno":
        for j in range(3):
            h = 2+power*(3+6*abs(math.sin(i+j+t*3)))
            p.drawRoundedRect(QRectF(j*4-5,-h/2,2.7,h),1,1)
    else:
        p.rotate(t*35)
        p.drawPolygon(QPolygonF([QPointF(x,y) for x,y in
                       [(0,-6),(1.6,-1.6),(6,0),(1.6,1.6),(0,6),(-1.6,1.6),(-6,0),(-1.6,-1.6)]]))


class Accent(QWidget):
    """Paint only on small UI targets. Leave mouse events and host styles intact."""
    def __init__(self, host, engine, kind):
        super().__init__(host)
        self.engine, self.kind = engine, kind
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.setFocusPolicy(Qt.NoFocus)
        self.setGeometry(host.rect())
        host.installEventFilter(self)
        self.show()
        self.raise_()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Resize:
            self.setGeometry(obj.rect())
        return False

    def paintEvent(self, event):
        e = self.engine
        if e.level < .012:
            return
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.Antialiasing)
            t, v, w, h = e.phase, e.level, self.width(), self.height()
            colors = e.colors
            p.setOpacity(min(1., (.23 + v*.85) * min(1., v*7) * e.strength))
            if self.kind == "button":
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(colors[(int(t*1.4)+self.engine.buttons.get(self,0))%4], 1+2*v))
                p.drawRoundedRect(QRectF(self.rect()).adjusted(2,2,-2,-2),6,6)
            elif self.kind == "tabs":
                bar = self.parentWidget()
                for i in range(bar.count()):
                    r = bar.tabRect(i)
                    if r.width()<10 or r.right()<0 or r.left()>w:
                        continue
                    a = v*(.6+.4*math.sin(i+t*3))
                    span = (r.width()-9)*(.28+.7*a)/2
                    x = r.center().x()
                    line(p, colors[i%4], 1.4+2*a, x-span,r.bottom()-2,x+span,r.bottom()-2)
            else:
                grad = QLinearGradient(0,0,max(1,w),0)
                for j in range(9):
                    grad.setColorAt(j/8,colors[j%4])
                p.fillRect(QRectF(0,h-1.2-v*2,w,1.2+v*2), grad)
                count = max(1, w//34)
                for i in range(count):
                    x = (i+.5)*w/count
                    wave = .5+.5*math.sin(i*.88+t*3)
                    power = v*(.48+.52*wave)
                    y = 5+1.6*wave
                    if e.theme == "Christmas":
                        y = 5+2.2*math.sin(math.pi*(i%6)/6)
                    c = colors[i%4]
                    if e.theme == "Christmas":
                        line(p,c,1,x,0,x,y)
                    p.save()
                    p.translate(x,y)
                    scale = (.63+.44*power)*min(1.,h/40)
                    p.scale(scale,scale)
                    glow = QRadialGradient(0,0,12)
                    glow.setColorAt(0,c)
                    glow.setColorAt(1,QColor(c.red(),c.green(),c.blue(),0))
                    p.setPen(Qt.NoPen)
                    p.setBrush(glow)
                    p.drawEllipse(QRectF(-12,-12,24,24))
                    motif(p,e.theme,c,t,i,power)
                    p.restore()
        finally:
            p.end()


class Disco(QObject):
    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.s = QSettings("FrameVision","FrameVision")
        self.enabled = self.s.value("disco_enabled",False,type=bool)
        self.preset = self.s.value("disco_preset","Disco",type=str)
        if self.preset not in ("Auto", *PALETTES):
            self.preset = "Disco"
        self.strength = max(.1,min(1.,self.s.value("disco_intensity",70,type=int)/100))
        self.phase = self.level = self.demo_end = 0.
        self.theme = ""
        self.buttons = {}
        self.layers = []
        self.meter = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        main.installEventFilter(self)
        QApplication.instance().aboutToQuit.connect(self.stop)

    def eventFilter(self,obj,event):
        if event.type() in (QEvent.Show, QEvent.WindowStateChange):
            QTimer.singleShot(0,self.sync)
        elif event.type() == QEvent.Hide:
            self.stop()
        return False

    def targets(self):
        main = self.main
        hud = getattr(main,"hud",None)
        if isinstance(hud,QWidget):
            yield hud,"header"
        tabs = getattr(main,"tabs",None)
        if tabs is not None and hasattr(tabs,"tabBar"):
            yield tabs.tabBar(),"tabs"
        video = getattr(main,"video",None)
        for name in ("btn_open","btn_play","btn_stop","btn_info","btn_fs","btn_compare","btn_repeat"):
            b = getattr(video,name,None)
            if isinstance(b,QWidget):
                yield b,"button"
        if tabs and tabs.currentWidget():
            for label in tabs.currentWidget().findChildren(QLabel):
                if label.objectName().endswith("Banner") and label.isVisible():
                    yield label,"header"

    def rebuild(self,*args):
        if not self.timer.isActive():
            return
        self.clear()
        self.layers = [Accent(host,self,kind) for host,kind in self.targets()]
        self.buttons = {layer: i for i,layer in enumerate(self.layers) if layer.kind=="button"}

    def clear(self):
        for layer in self.layers:
            try:
                layer.hide()
                layer.deleteLater()
            except RuntimeError:
                pass
        self.layers.clear()
        self.buttons.clear()

    def stop(self):
        self.timer.stop()
        self.clear()
        if self.meter:
            self.meter.close()
            self.meter = None
        self.level = 0.

    def sync(self):
        if not (self.enabled or self.demo_end > time.monotonic()) or not self.main.isVisible() or self.main.isMinimized():
            self.stop()
            return
        if not self.timer.isActive():
            self.timer.start(40)
            self.rebuild()
        self.tick()

    def tick(self):
        now = time.monotonic()
        demo = now < self.demo_end
        if not demo and not self.enabled:
            self.stop()
            return
        if not demo and self.meter is None and sys.platform == "win32":
            try:
                self.meter = OutputMeter()
            except (OSError,AttributeError):
                self.meter = False
        peak = self.meter.peak(now) if self.meter and not demo else 0.
        if demo:
            peak = .055 + .85*max(0.,math.cos(now*math.tau*2))**5
        target = min(1.,math.sqrt(max(0.,peak-.002))*1.3)
        old = self.level
        self.level += (.51 if target>old else .145)*(target-old)
        self.phase += .018 + .065*self.level
        theme = seasonal(date.today()) if self.preset == "Auto" else self.preset
        if theme != self.theme:
            self.theme = theme
            self.colors = [QColor(c) for c in PALETTES[theme]]
        if max(old,self.level) >= .012:
            for layer in self.layers[:]:
                try:
                    if layer.isVisible():
                        layer.update()
                except RuntimeError:
                    self.layers.remove(layer)


def add_disco_controls(layout, main):
    engine = getattr(main,"_fv_disco",None)
    if engine is None:
        main._fv_disco = engine = Disco(main)
        if hasattr(main,"tabs"):
            main.tabs.currentChanged.connect(engine.rebuild)
    row = QWidget()
    h = QHBoxLayout(row)
    h.setContentsMargins(0,0,0,0)
    toggle = QCheckBox("Disco mode")
    toggle.setToolTip("React to the default Windows audio output. Silence fades the lights. No microphone required.")
    toggle.setChecked(engine.enabled)
    presets = QComboBox()
    presets.addItems(["Auto", *PALETTES])
    presets.setCurrentText(engine.preset)
    presets.setToolTip("Auto follows Northern Hemisphere seasons. Halloween runs Oct 25–31, Christmas Dec 20–26 and New Year Dec 31–Jan 1.")
    strength = QSlider(Qt.Horizontal)
    strength.setRange(10,100)
    strength.setMaximumWidth(145)
    strength.setValue(round(engine.strength*100))
    value = QLabel(f"{strength.value()}%")
    preview = QPushButton("Preview")
    preview.setToolTip("Simulate music for six seconds, even with Disco mode switched off.")
    for w in (toggle,presets,QLabel("Intensity"),strength,value,preview):
        h.addWidget(w)
    h.addStretch()
    layout.addWidget(row)

    def enable(on):
        engine.enabled = on
        engine.s.setValue("disco_enabled",on)
        engine.demo_end = 0.
        engine.sync()

    def select(name):
        engine.preset = name
        engine.s.setValue("disco_preset",name)
        engine.sync()

    def adjust(n):
        engine.strength = n/100
        value.setText(f"{n}%")
        engine.s.setValue("disco_intensity",n)

    def simulate():
        engine.demo_end = time.monotonic()+6
        engine.sync()

    toggle.toggled.connect(enable)
    presets.currentTextChanged.connect(select)
    strength.valueChanged.connect(adjust)
    preview.clicked.connect(simulate)
    QTimer.singleShot(0,engine.sync)
