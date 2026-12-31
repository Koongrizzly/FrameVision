"""FrameVision Flash Pets. Qt playback with an optional Windows output-level meter."""
import sys
import json
import math
import random
import re
import time
from pathlib import Path
from PySide6.QtCore import Qt, QEvent, QPoint, QPointF, QRectF, QTimer, QSettings
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF, QFont
from PySide6.QtWidgets import QApplication, QMainWindow, QMenu, QWidget

SIZES = (40, 50, 60, 75, 85, 100, 125)
DJS = ("DJ Grizzly", "Miso the cat", "Bun Bass")
COLORS = ("#46f3df", "#ff76bb", "#9baaFF", "#ffd45a")
SESSION = Path(__file__).resolve().parents[1] / "presets/setsave/queue_worker_session.json"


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


def show_pet(main):
    pet = getattr(main, "_flash_pet", None)
    if pet is None:
        main._flash_pet = pet = Pet(main)
    pet.requested = True
    pet.place()
    pet.refresh_visibility()
    pet.settings.setValue("flash_pet_visible", True)


class Pet(QWidget):
    def __init__(self, main):
        super().__init__(main, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_QuitOnClose, False)
        self.settings = s = QSettings("FrameVision", "FrameVision")
        self.dj = s.value("flash_pet_dj", 0, type=int) % len(DJS)
        self.tint = s.value("flash_pet_tint", 0, type=int) % len(COLORS)
        self.inside = s.value("flash_pet_inside", True, type=bool)
        self.requested = False
        self.apply_scope()
        self.set_pet_size(s.value("flash_pet_size", 75, type=int), initial=True)
        self.setToolTip("Drag to move • Right-click for Flash Pets")
        self.drag = self.ace = self.previous = None
        self.hot = False
        self.players = []
        self.never_sleep = s.value("flash_pet_no_sleep", False, type=bool)
        self.system_audio = s.value("flash_pet_system_audio", True, type=bool)
        self.meter = None
        self.heard = -100.
        self.source = ""
        self.event = self.mode = "hello"
        self.last = time.monotonic()
        self.until = self.last + 3
        self.phase = self.level = self.hit = 0.
        self.clock = QTimer(self)
        self.clock.timeout.connect(self.tick)
        self.poll = QTimer(self)
        self.poll.timeout.connect(self.observe)

        main.installEventFilter(self)
        QApplication.instance().applicationStateChanged.connect(self.refresh_visibility)

    def apply_scope(self):
        if self.inside:
            flags = Qt.Widget
        else:
            flags = Qt.Tool | Qt.FramelessWindowHint | Qt.WindowDoesNotAcceptFocus
            if self.settings.value("flash_pet_top", True, type=bool):
                flags |= Qt.WindowStaysOnTopHint
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_QuitOnClose, False)
        self.pos_key = "flash_pet_inside_pos" if self.inside else "flash_pet_pos"

    def refresh_visibility(self, state=None):
        if not self.requested:
            return
        if state is None:
            state = QApplication.applicationState()
        if self.inside and (state != Qt.ApplicationActive or self.parentWidget().isMinimized()):
            self.hide()
        else:
            self.show()
            self.raise_()

    def eventFilter(self, obj, event):
        if self.inside and self.requested and obj is self.parentWidget():
            if event.type() in (QEvent.Resize, QEvent.Show):
                self.place()
            if event.type() in (QEvent.WindowStateChange, QEvent.Show):
                self.refresh_visibility()
        return False

    def set_pet_size(self, percent, initial=False):
        self.percent = percent if percent in SIZES else 75
        anchor = self.pos() + QPoint(self.width() // 2, self.height())
        self.setFixedSize(round(220 * self.percent / 100), round(224 * self.percent / 100))
        if not initial:
            self.place(anchor - QPoint(self.width() // 2, self.height()))
            self.settings.setValue("flash_pet_size", self.percent)
            self.settings.setValue(self.pos_key, self.pos())
            self.update()

    def place(self, pos=None):
        if pos is None:
            pos = self.settings.value(self.pos_key)
        if self.inside:
            r = self.parentWidget().rect()
            if not isinstance(pos, QPoint):
                pos = r.bottomRight() - QPoint(self.width()+19, self.height()+35)
            self.move(max(0, min(pos.x(), r.width()-self.width())),
                      max(0, min(pos.y(), r.height()-self.height())))
            return
        sc = QApplication.screenAt(pos + self.rect().center()) if isinstance(pos, QPoint) else None
        r = (sc or QApplication.primaryScreen()).availableGeometry()
        if sc is None:
            pos = r.bottomRight() - QPoint(self.width() + 19, self.height() + 19)
        self.move(max(r.left(), min(pos.x(), r.right() + 1 - self.width())),
                  max(r.top(), min(pos.y(), r.bottom() + 1 - self.height())))

    def showEvent(self, e):
        self.previous = None
        self.last = time.monotonic()
        self.sync_meter()
        self.observe()
        self.poll.start(1500)
        self.clock.start(40)

    def hideEvent(self, e):
        self.drag = None
        self.poll.stop()
        self.clock.stop()
        self.ace = None
        self.players.clear()
        self.sync_meter(stop=True)

    def sync_meter(self, stop=False):
        if self.meter:
            self.meter.close()
            self.meter = None
        self.heard = -100.
        if not stop and self.system_audio and sys.platform == "win32":
            try:
                self.meter = OutputMeter()
            except (OSError, AttributeError):
                pass

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.last = time.monotonic()
            self.drag = e.globalPosition().toPoint() - self.pos()

    def mouseMoveEvent(self, e):
        if self.drag is not None and e.buttons() & Qt.LeftButton:
            self.move(e.globalPosition().toPoint() - self.drag)

    def mouseReleaseEvent(self, e):
        if self.drag is not None:
            self.place(self.pos())
            self.settings.setValue(self.pos_key, self.pos())
            self.drag = None

    def contextMenuEvent(self, e):
        menu = QMenu(self)
        choices = []
        for i, name in enumerate(DJS):
            a = menu.addAction(name)
            a.setCheckable(True)
            a.setChecked(i == self.dj)
            choices.append(a)
        menu.addSeparator()
        sizes = menu.addMenu("Size")
        size_actions = {}
        for percent in SIZES:
            action = sizes.addAction(f"{percent}%" + (" (original)" if percent == 100 else ""))
            action.setCheckable(True)
            action.setChecked(percent == self.percent)
            size_actions[action] = percent
        shuffle = menu.addAction("Shuffle headphone colour")
        scope = menu.addAction("FrameVision only")
        scope.setCheckable(True)
        scope.setChecked(self.inside)
        top = menu.addAction("Always on top")
        top.setVisible(not self.inside)
        top.setCheckable(True)
        top.setChecked(bool(self.windowFlags() & Qt.WindowStaysOnTopHint))
        awake = menu.addAction("Never sleep")
        awake.setCheckable(True)
        awake.setChecked(self.never_sleep)
        system = menu.addAction("React to Windows audio")
        system.setCheckable(True)
        system.setChecked(self.system_audio)
        system.setVisible(sys.platform == "win32")
        menu.addAction("Playback: " + (self.source or "Idle")).setEnabled(False)
        menu.addSeparator()
        info = menu.addAction("Info")
        hide = menu.addAction("Hide pet")
        chosen = menu.exec(e.globalPos())
        if chosen in choices:
            self.dj = choices.index(chosen)
            self.tint = self.dj
            self.settings.setValue("flash_pet_tint", self.tint)
            self.settings.setValue("flash_pet_dj", self.dj)
            self.react("hello")
        elif chosen in size_actions:
            self.set_pet_size(size_actions[chosen])
        elif chosen == shuffle:
            self.tint = (self.tint + random.randrange(1, len(COLORS))) % len(COLORS)
            self.settings.setValue("flash_pet_tint", self.tint)
        elif chosen == scope:
            self.inside = scope.isChecked()
            self.settings.setValue("flash_pet_inside", self.inside)
            self.apply_scope()
            self.place()
            self.refresh_visibility()
        elif chosen == top:
            self.settings.setValue("flash_pet_top", top.isChecked())
            self.setWindowFlag(Qt.WindowStaysOnTopHint, top.isChecked())
            self.place()
            self.show()
        elif chosen == awake:
            self.never_sleep = awake.isChecked()
            self.settings.setValue("flash_pet_no_sleep", self.never_sleep)
            self.last = time.monotonic()
        elif chosen == system:
            self.system_audio = system.isChecked()
            self.settings.setValue("flash_pet_system_audio", self.system_audio)
            self.sync_meter()
        elif chosen == info:
            self.show_info()
        elif chosen == hide:
            self.requested = False
            self.settings.setValue("flash_pet_visible", False)
            self.hide()
        menu.deleteLater()

    def show_info(self):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtWidgets import QMessageBox

        box = QMessageBox(self.parentWidget())
        box.setWindowTitle("About FrameVision Flash Pets")
        box.setText(f"<b>{DJS[self.dj]}</b> &nbsp;·&nbsp; FrameVision Flash Pets")
        box.setInformativeText(
            "Drag your DJ to move it. Right-click to change the DJ, size or colours.\n\n"
            "Credits\n"
            "The ACE Music V1 Flash team inspired these dancing pets with their "
            "desktop companions. FrameVision’s pet artwork, animations and Python "
            "code were created independently using PySide6."
        )
        box.setStandardButtons(QMessageBox.Ok)
        project = box.addButton("ACE Music on GitHub", QMessageBox.ActionRole)
        box.setDefaultButton(QMessageBox.Ok)
        box.exec()
        if box.clickedButton() is project:
            QDesktopServices.openUrl(QUrl("https://github.com/ACE-Music/ACE-Music-V1-Flash"))
        box.deleteLater()

    def react(self, event):
        self.event = event
        self.until = time.monotonic() + 3.2

    def observe(self):
        # The embedded ACE player uses its own stereo float buffer instead of QMediaPlayer.
        main = self.parentWidget()
        windows = [w for w in QApplication.topLevelWidgets() if isinstance(w, QMainWindow)]
        panes = main.findChildren(QMainWindow) + windows
        try:
            from PySide6.QtMultimedia import QMediaPlayer
            self.players = [player for window in windows for player in window.findChildren(QMediaPlayer)]
        except (ImportError, RuntimeError):
            self.players = []
        self.ace = next((w for w in panes
                         if type(w).__name__ in ("AceMusicWindow", "AceMusicFlashContentPane")
                         and getattr(w, "playing", False)), None)
        hud = getattr(getattr(main, "hud", None), "hud", None)
        match = re.search(r"GPU\s*:[^%]*?\s(\d+)%", hud.text() if hud else "")
        self.hot = bool(match and int(match[1]) >= 95)
        try:
            d = json.loads(SESSION.read_text(encoding="utf-8"))
            cur = (d["worker_pid"], d["started_at"], int(d["completed"]), int(d["failed"]))
            old, self.previous = self.previous, cur
            if old and old[:2] == cur[:2]:
                if cur[3] > old[3]:
                    self.react("failed")
                elif cur[2] > old[2]:
                    self.react("done")
        except (OSError, KeyError, ValueError, TypeError):
            pass

    def ace_position(self):
        a = self.ace
        if a is not None and a.playing and a.device is not None:
            pos = a.position()
            end = min(len(a.pcm), int(pos * 48000) * 8)
            if end >= 7680:
                samples = memoryview(a.pcm)[end-7680:end].cast("f")
                power = sum(abs(v) for v in samples[::16]) / 120
                self.hit = min(1., max(0., power - self.level * .85) * 10)
                self.level += .16 * (power - self.level)
            return pos
        return None

    def playback(self, now):
        self.source = ""
        try:
            pos = self.ace_position()
            if pos is not None:
                self.source = "ACE Flash"
                return pos
        except (RuntimeError, AttributeError, TypeError, ValueError):
            self.ace = None
        if self.meter:
            peak = self.meter.peak(now)
            if peak > .002:
                self.heard = now
                self.hit = max(self.hit, min(1., peak * 1.6))
        main = self.parentWidget()
        # Music crossfades replace video.player without necessarily rebinding the queue hook.
        current = getattr(getattr(main, "video", None), "player", None)
        bound = getattr(main, "_bound_video_player", None)
        for player in (current, bound, *self.players):
            if player is None:
                continue
            try:
                state = player.playbackState()
                if getattr(state, "value", state) == 1:
                    self.source = "FrameVision" if player is current or player is bound else "Qt player"
                    return player.position() / 1000.
            except (RuntimeError, AttributeError, TypeError, ValueError):
                continue  # A previous deck may have been destroyed.
        if now - self.heard < 1.2:
            self.source = "Windows audio"
            return now
        return None

    def tick(self):
        now = time.monotonic()
        self.hit *= .75
        pos = self.playback(now)
        if pos is not None:
            self.last = now
        self.mode = (self.event if now < self.until else "dance" if pos is not None
                     else "hot" if self.hot else "sleep" if not self.never_sleep and now-self.last > 180 else "idle")
        self.phase = (pos * 2 if pos is not None else now * (2 if self.mode == "done" else .45)) * math.tau
        interval = 40 if self.mode in ("dance", "done", "hello") else 100
        if self.clock.interval() != interval:
            self.clock.setInterval(interval)
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        try:
            p.scale(self.width() / 220, self.height() / 224)
            self.draw(p)
        finally:
            p.end()

    def draw(self, p):
        p.setRenderHint(QPainter.Antialiasing)
        ink, light, neon = "#17152c", "#fff3da", COLORS[self.tint]
        fur, shade = (("#c47945","#89412f"),("#6976a1","#3b4269"),("#ffe4d7","#df9db0"))[self.dj]
        def style(c, w):
            p.setBrush(QColor(c))
            p.setPen(QPen(QColor(ink), w) if w else Qt.NoPen)
        def oval(x,y,rx,ry,c,w=0):
            style(c,w)
            p.drawEllipse(QPointF(x,y),rx,ry)
        def box(x,y,a,b,r,c,w=0):
            style(c,w)
            p.drawRoundedRect(QRectF(x,y,a,b),r,r)
        def line(x,y,u,v,c,w):
            pen = QPen(QColor(c),w)
            pen.setCapStyle(Qt.RoundCap)
            p.setPen(pen)
            p.drawLine(QPointF(x,y),QPointF(u,v))
        mode, t = self.mode, self.phase
        dance = mode in ("dance","done")
        sleep = mode == "sleep"
        pulse = (.5+.5*math.cos(t))**3
        lift = (10*pulse+10*self.hit) if dance else 2*math.sin(t)
        sway = math.sin(t/2)*(9 if dance else 2)
        oval(110,207,96,10,"#44121932")
        box(56,122,108,76,29,ink,4)
        box(66,128,88,60,23,shade)
        line(95,150,110,162,neon,4)
        line(110,162,125,150,neon,4)
        p.save()
        p.translate(110+sway,105-lift+(11 if sleep else 0))
        p.rotate(sway*.85 + (10 if sleep else 0))
        for side in (-1,1):
            x = side*43
            if self.dj == 1:
                style(fur,4)
                p.drawPolygon(QPolygonF([QPointF(x*1.35,-8),QPointF(x*1.24,-69),QPointF(x*.22,-43)]))
                oval(x,-42,8,11,"#ffadab")
            else:
                y,r = (-40,21) if not self.dj else (-54,33)
                oval(x,y,18,r,fur,4)
                oval(x,y,10,r-8,shade if not self.dj else "#ff9dae")
        oval(0,0,66,54,fur,5)
        oval(0,12,62,41,shade)
        oval(0,5,62,42,fur)
        p.setBrush(Qt.NoBrush)
        for width,c in ((13,ink),(5,neon)):
            p.setPen(QPen(QColor(c),width))
            p.drawArc(QRectF(-67,-56,134,115),0,180*16)
        for side in (-1,1):
            x = side*65
            box(x-12,-19,24,44,10,ink,3)
            box(x-8,-14,16,33,7,neon)
            line(x,-5,x,8,ink,4)
            x = side*25
            if sleep or mode == "done" or time.monotonic()%4.3 < .13:
                line(x-6,1,x,-2 if not sleep else 4,ink,4)
                line(x,-2 if not sleep else 4,x+6,1,ink,4)
            else:
                oval(x,0,6,9,ink)
                oval(x-2,-4,2,2,light)
            if mode == "failed":
                line(x-side*7,-11,x+side*7,-17,ink,4)
            oval(side*39,13,8,4,"#f39385")
        if self.dj == 1:
            for side in (-1, 1):
                for dy in (-4, 4):
                    line(side*29,18,side*52,19+dy,ink,2)
        oval(0,20,24,17,light)
        oval(0,12,10,6,ink)
        oval(-3,10,3,1,"#685775")
        if self.dj == 2:
            box(-5,25,10,9,2,"#ffffff",1)
            line(0,26,0,33,ink,1)
        line(-6,25,0,22 if mode=="failed" else 28,ink,3)
        line(0,22 if mode=="failed" else 28,6,25,ink,3)
        p.restore()
        box(18,166,184,42,14,ink,4)
        box(21,166,178,31,11,"#3d405d")
        for side in (-1,1):
            x = 110+side*53
            oval(x,181,30,12,ink)
            oval(x,181,20,8,neon)
            oval(x,181,14,6,ink)
            oval(x+10*math.cos(t),181+4*math.sin(t),3,2,light)
            y = 164-(pulse*20 if dance and side==1 else lift*.45)
            if mode=="done" or (mode=="hello" and side==1):
                y = 115+9*math.sin(t*4)
                x += side*30
            line(110+side*40,151,x,y,ink,27)
            line(110+side*40,151,x,y,shade,19)
            oval(x,y,17,13,fur,4)
            for dx in (-5,1,7):
                oval(x+dx,y+4,2,3,shade)
        for i in range(7):
            h = 3+(13 if dance else 4)*(.5+.5*math.sin(i+t))
            box(92+i*5.5,190-h,3.5,h,1,neon)
        label = {"hello":DJS[self.dj],"failed":"Job failed","done":"Job done!",
                 "sleep":"z  z  Z","hot":"GPU 95%+"}.get(mode)
        if label:
            box(52,1,116,24,12,ink)
            p.setPen(QColor(neon))
            p.setFont(QFont("Segoe UI",10,QFont.Bold))
            p.drawText(QRectF(52,1,116,24), Qt.AlignCenter,label)
