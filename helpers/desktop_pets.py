"""FrameVision Flash Pets. Qt playback with an optional Windows output-level meter."""
from collections import deque
import sys
import json
import math
import random
import re
import time
from pathlib import Path
from PySide6.QtCore import Qt, QEvent, QPoint, QPointF, QRectF, QTimer, QSettings
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF, QFont, QPainterPath
from PySide6.QtWidgets import QApplication, QMainWindow, QMenu, QWidget

SIZES = (40, 50, 60, 75, 85, 100, 125)
DJS = ("DJ Grizzly", "Miso the cat", "Bun Bass", "DJ Nova", "DJ Woof")
NOVA_HAIR = (
    ("#fa679c", "#b53377", "#ffbfd8"),
    ("#51dfdc", "#20779e", "#c5fffa"),
    ("#ffae50", "#ba5140", "#fff3ab"),
    ("#ac79fa", "#6539ae", "#edccff"),
)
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


LINES = {
    "added": ("Let's go!", "On it!", "Challenge accepted!"),
    "batch": ("That's a lot of work!", "Big batch!", "Here we go!"),
    "start": ("On it, boss!", "Getting started!"),
    "ace": ("Fresh beats!", "New track!", "Spin it!"),
    "done": ("Nailed it!", "Job done!", "Success!"),
    "victory": ("Queue complete!", "All done, boss!"),
    "cancel": ("Never mind...", "Okay, stopping."),
    "failed": ("Job failed...", "Oh no! Job failed."),
    "restart": ("Where was I?", "Back online!"),
    "pause": ("Coffee time!", "Taking a break!"),
    "resume": ("Back to work!", "Already?!", "I JUST made that!", "Seriously?!", "You owe me coffee!")
}


BREAKS = {
    "watch": "What time is it?", "coffee": "Just one sip...",
    "snack": "Snack time!", "wipe": "Whew!", "cool": "More air!",
    "stretch": "Big stretch!", "nap": "Just resting my eyes...",
    "math": "Let me check...", "search": "Where did it go?", "phone": "One quick scroll..."
}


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
        self.gpu = 0
        self.next_break = self.next_line = self.line_end = 0
        self.activity = self.work_line = ""
        self.break_bag = []
        self.break_start = 0
        self.players = []
        self.never_sleep = s.value("flash_pet_no_sleep", False, type=bool)
        self.system_audio = s.value("flash_pet_system_audio", True, type=bool)
        self.meter = None
        self.heard = -100.
        self.source = ""
        self.reactions = deque()
        self.caption = ""
        self.began = self.last_resume = self.cups = 0
        self.queue_timer = QTimer(self)
        self.queue_timer.timeout.connect(self.watch_queue)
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
        self.pending = self.paused = self.queue_stamp = None
        self.watch_queue()
        self.queue_timer.start(200)
        self.poll.start(1500)
        self.clock.start(40)

    def hideEvent(self, e):
        self.drag = None
        self.queue_timer.stop()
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
        shuffle = menu.addAction("Shuffle hair and headphone colours" if self.dj == 3 else "Shuffle headphone colour")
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
            self.tint = self.dj % len(COLORS)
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
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QTextBrowser, QVBoxLayout

        box = QDialog(self.parentWidget())
        box.setWindowTitle("About FrameVision Flash Pets")
        layout = QVBoxLayout(box)
        guide = QTextBrowser(box)
        layout.addWidget(guide)
        guide.setHtml(f"""
            <h2>When does {DJS[self.dj]} move?</h2>
            <p>Drag your DJ to move it. Right-click to change the DJ, size or colours.</p>
            <h3>Queue reactions</h3>
            <table cellspacing="4" cellpadding="2">
            <tr><td><b>Job added</b></td><td>Jumps for joy. A whole batch gets a surprised look.</td></tr>
            <tr><td><b>Job started</b></td><td>Adjusts the headphones.</td></tr>
            <tr><td><b>ACE Flash track saved</b></td><td>Spins a record before the usual cheer.</td></tr>
            <tr><td><b>Job succeeded</b></td><td>Cheers with confetti. If the queue is empty, a victory dance follows.</td></tr>
            <tr><td><b>Job failed</b></td><td>Sheds a tear.</td></tr>
            <tr><td><b>Job cancelled</b></td><td>Shrugs and moves on.</td></tr>
            <tr><td><b>Queue paused</b></td><td>Takes a coffee break.</td></tr>
            <tr><td><b>Queue resumed</b></td><td>Tosses the cup away. Try a few quick coffee breaks!</td></tr>
            <tr><td><b>Worker restarted</b></td><td>Looks around in confusion.</td></tr>
            </table>
            <p>Reactions play one at a time with a short pause between them.
            If music is still playing afterwards, your DJ goes back to dancing.</p>
            <h3>Music and downtime</h3>
            <p><b>Playback</b> &nbsp; Your DJ dances to FrameVision playback, including ACE Music.
            On Windows, enable <i>React to Windows audio</i> to include other apps.</p>
            <p><b>GPU activity</b> &nbsp; The desk meter follows GPU usage reported by FrameVision.
            Your DJ taps along at 10%, starts typing at 40%, speeds up at 70%,
            sweats at 90% and switches on a fan at 100%.</p>
            <p><b>Work breaks</b> &nbsp; Every 30–90 seconds during sustained GPU activity,
            watch for a snack, a stretch or another quick distraction. Queue reactions
            and playback take priority.</p>
            <p><b>Sleep</b> &nbsp; After three quiet minutes your DJ can doze off.
            Choose <i>Never sleep</i> to keep your DJ awake.</p>
            <h3>Credits</h3>
            <p>The ACE Music V1 Flash team inspired these dancing pets with their
            desktop companions. FrameVision’s pet artwork, animations and Python
            code were created independently using PySide6.</p>
        """)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok, box)
        buttons.accepted.connect(box.accept)
        project = buttons.addButton("ACE Music on GitHub", QDialogButtonBox.ActionRole)
        project.clicked.connect(lambda: QDesktopServices.openUrl(
            QUrl("https://github.com/ACE-Music/ACE-Music-V1-Flash")))
        layout.addWidget(buttons)
        screen = self.screen().availableGeometry()
        box.resize(min(610, int(screen.width()*.9)), min(740, int(screen.height()*.85)))
        box.exec()
        box.deleteLater()

    def react(self, event):
        choices = LINES.get(event, ("",))
        if event == "resume":
            now = time.monotonic()
            self.cups = min(self.cups+1, len(choices)-1) if self.last_resume and now-self.last_resume < 20 else 0
            self.last_resume = now
            caption = choices[self.cups]
        else:
            caption = random.choice(choices)
        self.reactions.append((event, caption))

    def watch_queue(self):
        paused = SESSION.with_name("queue_processing_paused.flag").exists()
        if self.paused is not None and paused != self.paused:
            self.react("pause" if paused else "resume")
        self.paused = paused
        folder = SESSION.parents[2] / "jobs" / "pending"
        try:
            stamp = (folder.stat().st_mtime_ns if folder.exists() else None,
                     (SESSION.stat().st_mtime_ns, SESSION.stat().st_size) if SESSION.exists() else None)
            if stamp == self.queue_stamp:
                return
            pending = {p.name for p in folder.glob("*.json") if not p.name.startswith("_")
                       and not p.name.endswith((".meta.json", ".progress.json"))}
        except OSError:
            return
        old = self.pending
        self.pending = pending
        fresh = pending - old if old is not None else set()
        try:
            d = json.loads(SESSION.read_text(encoding="utf-8"))
            worker = (d["worker_pid"], d["started_at"])
            history = d.get("pet_events", [])
            serial = history[-1][0] if history else 0
            counts = tuple(int(d.get(k, 0)) for k in ("completed","failed","cancelled"))
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            if fresh:
                self.react("batch" if len(fresh)>1 else "added")
            return
        self.queue_stamp = stamp
        prev = self.previous
        self.previous = worker, serial, counts
        cursor = prev[1] if prev else (serial if old is None else 0)
        if prev and prev[0] != worker:
            self.react("restart")
            cursor = 0
        unseen = [(name, events) for i,name,events in history if i > cursor]
        # Include jobs taken by the worker between two directory samples.
        fresh.update(name for name,events in unseen if "start" in events and name not in (old or ()))
        if fresh:
            self.react("batch" if len(fresh)>1 else "added")
        for name, events in unseen:
            for event in events:
                self.react(event)
        if "pet_events" not in d and prev and prev[0] == worker:
            for event, total, before in zip(("done","failed","cancel"), counts, prev[2]):
                for _ in range(total-before):
                    self.react(event)

    def advance(self, now, pos):
        if now >= self.until and self.event:
            self.event = self.caption = ""
            self.until = now + .28
        if now >= self.until and self.reactions:
            self.event, self.caption = self.reactions.popleft()
            self.last = self.began = now
            self.until = now + {"start":1.25, "added":1.5, "victory":2.7, "resume":2.35}.get(self.event, 2.1)
        self.mode = (self.event or ("idle" if now < self.until else "dance" if pos is not None
                     else "work" if self.gpu >= 40 else "sleep" if not self.never_sleep and now-self.last > 180 else "idle"))

        if self.gpu < 40:
            self.next_break = self.next_line = self.line_end = 0
            self.activity = ""
            if self.mode == "idle" and self.gpu >= 10 and now >= self.until:
                self.mode = "tap"
        elif self.mode != "work":
            self.activity = ""
            self.line_end = 0
        else:
            self.last = now
            if not self.next_break:
                self.next_break = now + random.uniform(30,90)
                self.next_line = now + random.uniform(10,22)
            if now >= self.next_break:
                if not self.break_bag:
                    self.break_bag = list(BREAKS)
                    random.shuffle(self.break_bag)
                self.activity = self.break_bag.pop()
                self.break_start = now
                self.next_break = now + random.uniform(30,90)
                self.next_line = now + random.uniform(16,28)
                self.line_end = 0
            if now-self.break_start >= 4:
                self.activity = ""
            if now >= self.next_line:
                lines = ["Working hard!", "Still going!", "One step at a time!"]
                if self.gpu >= 90:
                    lines += ["Who needs a heater?", "Is it hot in here?", "I need a bigger fan!"]
                self.work_line = random.choice(lines)
                self.line_end = now+3
                self.next_line = now+random.uniform(22,40)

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
        match = re.search(r"GPU\s*:[^%]*?\b(\d{1,3})(?:[.,]\d+)?\s*%", hud.text() if hud else "")
        self.gpu = min(100, int(match[1])) if match else 0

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
        self.advance(now, pos)
        self.phase = ((now-self.began)*1.5 if self.event else pos*2 if pos is not None else now*.45) * math.tau
        interval = 40 if self.event or self.mode in ("dance","work","tap") else 100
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
        fur, shade = (("#c47945","#89412f"),("#6976a1","#3b4269"),("#ffe4d7","#df9db0"),("#ffdbbf","#693e91"),("#efa452","#a55433"))[self.dj]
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
        age = time.monotonic()-self.began
        dance = mode in ("dance","done","victory","ace","added")
        work = mode == "work"
        act = self.activity if work else ""
        elapsed = time.monotonic()-self.break_start
        progress = min(1,max(0,elapsed/4))
        arc = math.sin(math.pi*progress)
        beat = math.sin(t*(3 if self.gpu < 70 else 6 if self.gpu < 90 else 8))
        sleep = mode == "sleep" or (act=="nap" and progress<.76)
        pulse = (.5+.5*math.cos(t))**3
        lift = (10*pulse+10*self.hit) if dance else 2*math.sin(t)
        sway = math.sin(t/2)*(9 if dance else 2)
        if work:
            sway = 6*math.sin(t*1.6)
            lift = 4*abs(beat)+4*math.sin(t*2)
            if act=="search":
                lift, sway = -77*arc, 17*math.sin(t)
            elif act=="nap":
                lift = -17*arc if sleep else 15*math.sin((progress-.76)*13)
            elif act=="stretch":
                lift = 12*arc
            elif act in ("watch","phone","math"):
                lift, sway = -8*arc, -9*arc
        if mode in ("failed","pause"):
            lift -= 8
        if mode in ("restart","cancel"):
            sway = 12*math.sin(t*.6)
        if mode == "victory":
            sway *= 1.65
        oval(110,207,96,10,"#44121932")
        box(56,122,108,76,29,ink,4)
        box(66,128,88,60,23,shade)
        line(95,150,110,162,neon,4)
        line(110,162,125,150,neon,4)
        p.save()
        if act=="search":
            p.setClipRect(QRectF(0,0,220,166))
        p.translate(110+sway,105-lift+(11 if sleep else 0))
        p.rotate(sway*.85 + (10 if sleep else 0))
        if self.dj == 3:
            hair, shadow, shine = NOVA_HAIR[self.tint]
            def lock(color, width, start, *curves):
                path = QPainterPath(QPointF(*start))
                for curve in curves:
                    path.cubicTo(*curve)
                path.closeSubpath()
                style(color, width)
                p.drawPath(path)

            # Twin tails trail the head as she bounces.
            for side in (-1,1):
                p.save()
                p.scale(side,1)
                p.translate(50,-34)
                p.rotate(side*sway*.7 + (7 if dance else 2)*math.sin(t-.5))
                lock(shadow,4,(0,0),(41,-21,38,43,47,83),(26,83,4,59,0,0))
                lock(hair,0,(3,1),(34,-16,34,41,38,65),(19,56,20,11,3,1))
                oval(4,-1,9,13,neon,3)
                p.restore()
            oval(0,-2,65,57,shadow,4)
            oval(0,6,56,46,fur,4)
            for width,c in ((12,ink),(5,neon)):
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(c),width))
                p.drawArc(QRectF(-65,-60,130,123),0,180*16)
            for side in (-1,1):
                p.save()
                p.scale(side,1)
                box(51,-19,26,47,11,ink,3)
                box(56,-14,17,37,8,neon)
                for j,h in enumerate((5,13,8)):
                    line(60+j*4,5-h/2,60+j*4,5+h/2,ink,2)
                lock(hair,3,(42,-36),(60,-24,54,30,46,41),(46,13,37,-12,42,-36))
                oval(34,22,9,4,"#ff979a")
                if sleep or mode in ("done","victory","pause") or time.monotonic()%4.3 < .13:
                    line(13,10,23,15 if sleep else 4,ink,4)
                    line(23,15 if sleep else 4,33,10,ink,4)
                else:
                    oval(23,8,10,14 if mode in ("batch","resume") else 12,ink)
                    oval(23,12,7,6,neon)
                    oval(23,7,5,8,ink)
                    oval(20,3,3.8,4,"#ffffff")
                    oval(26,12,2,2,light)
                    line(29,0,36,-3,ink,4)
                if mode=="failed":
                    line(14,-10,31,-6,ink,3)
                    oval(30,20+15*(age%1),3,5,"#79ceff")
                p.restore()
            lock(hair,3,(-50,2),(-71,-74,46,-82,51,-6),
                 (30,-8,24,-22,13,-30),(13,-15,2,-7,-13,-5),
                 (-7,-12,-6,-19,-7,-23),(-18,-10,-39,-17,-50,2))
            lock(shine,0,(-43,-27),(-33,-45,-11,-47,0,-45),(-18,-42,-26,-34,-43,-27))
            line(31,-29,41,-21,ink,6)
            line(31,-29,41,-21,neon,3)
            line(28,-23,37,-16,neon,3)
            if mode in ("batch","resume","restart"):
                oval(0,29,5,6,ink)
            else:
                mid = 26 if mode=="failed" else 34
                line(-8,29,0,mid,ink,3)
                line(0,mid,8,29,ink,3)
        else:
            for side in (-1,1):
                x = side*43
                if self.dj == 4:
                    p.save()
                    p.scale(side,1)
                    p.translate(46,-38)
                    p.rotate(-10-(10+8*math.sin(t-.6) if dance else 2*math.sin(t)))
                    ear = QPainterPath(QPointF(-15,3))
                    ear.cubicTo(16,-23,41,20,37,60)
                    ear.cubicTo(34,90,1,79,3,53)
                    ear.cubicTo(5,28,-10,20,-15,3)
                    style("#803f2c",4)
                    p.drawPath(ear)
                    oval(23,51,8,17,shade)
                    p.restore()
                elif self.dj == 1:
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
            if self.dj == 4:
                oval(-26,-3,21,24,shade)
                oval(0,-12,10,31,light)
                oval(0,21,35,23,light)
                for side in (-1,1):
                    oval(side*25,-19,7,3,light)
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
                if self.dj == 4 and not (sleep or mode in ("done","victory","pause") or time.monotonic()%4.3 < .13):
                    oval(x,0,10,12,ink)
                    oval(x-3,-4,4,4,"#ffffff")
                    oval(x+4,4,2,2,light)
                elif sleep or mode in ("done","victory","pause") or time.monotonic()%4.3 < .13:
                    line(x-6,1,x,-2 if not sleep else 4,ink,4)
                    line(x,-2 if not sleep else 4,x+6,1,ink,4)
                else:
                    oval(x,0,9 if mode in ("batch","resume") else 6,12 if mode in ("batch","resume") else 9,ink)
                    oval(x-2,-4,2,2,light)
                if mode == "failed":
                    oval(x+side*5,12+18*(age%1),3,5,"#7ddcff")
                    line(x-side*7,-11,x+side*7,-17,ink,4)
                oval(side*39,13,8,4,"#f39385")
            if self.dj == 1:
                for side in (-1, 1):
                    for dy in (-4, 4):
                        line(side*29,18,side*52,19+dy,ink,2)
            oval(0,20,24,17,light)
            oval(0,12,10,6,ink)
            oval(-3,10,3,1,"#685775")
            if self.dj == 4:
                for side in (-1,1):
                    for dx,dy in ((15,19),(21,22),(14,25)):
                        oval(side*dx,dy,1.5,1.5,shade)
                line(0,16,0,24,ink,3)
                if dance or mode in ("hello","start","resume"):
                    length = 15 + 3*math.sin(t)
                    box(-8,24,16,length,8,"#ff8095",3)
                    line(0,28,0,32,"#b53960",2)
            if self.dj == 2:
                box(-5,25,10,9,2,"#ffffff",1)
                line(0,26,0,33,ink,1)
            line(-6,25,0,22 if mode=="failed" else 28,ink,3)
            line(0,22 if mode=="failed" else 28,6,25,ink,3)
        p.restore()
        if work and self.gpu>=90 and act not in ("search","nap"):
            for i in range(3):
                f = (t*.35+i/3)%1
                dx = 110+sway+(-1 if i==1 else 1)*(70+13*f)
                dy = 53+77*f
                line(dx,dy-6,dx,dy,"#75dafa",4)
                oval(dx,dy,4,6,"#75dafa",1)
        box(18,166,184,42,14,ink,4)
        box(21,166,178,31,11,"#3d405d")
        for side in (-1,1):
            x = 110+side*53
            oval(x,181,30,12,ink)
            oval(x,181,20,8,neon)
            oval(x,181,14,6,ink)
            oval(x+10*math.cos(t),181+4*math.sin(t),3,2,light)
            y = 164-(pulse*20 if dance and side==1 else lift*.45)
            if mode in ("done","victory","batch","cancel","start") or (mode=="hello" and side==1):
                y = 115+9*math.sin(t*4)
                x += side*30
            if mode == "start":
                x,y = 110+side*73, 110+5*math.sin(t)
            if mode == "cancel":
                y = 142 + 7*math.sin(t)
            if mode in ("pause","resume") and side == 1:
                x,y = 169, 147-18*math.sin(min(1,age/2)*math.pi) if mode=="pause" else 147-55*min(1,age*3)
            if mode=="tap":
                y = 157 + 10*side*math.sin(t*3)
            if work:
                x,y = 110+side*36+7*math.sin(t*2), 155+side*13*beat
                if act:
                    x,y = 110+side*50,160+4*math.sin(t)
                if act=="stretch":
                    x,y = 110+side*85,160-103*arc
                elif act=="wipe" and side==1:
                    x,y = 168-64*arc+22*math.sin(t*2)*arc,150-95*arc
                elif act=="watch" and side==-1:
                    x,y = 60+18*arc,155-26*arc
                elif act=="snack":
                    x,y = 110+side*31,169-32*arc
                elif act in ("phone","math"):
                    x,y = 110+side*29,154+side*5*math.sin(t*2)
                elif act=="coffee" and side==1:
                    x,y = 169-33*arc,147-18*arc
                elif act=="cool" and side==1:
                    x,y = 179,145+6*math.sin(t)
                if side==1:
                    rx,ry=x,y
                else:
                    lx,ly=x,y
            line(110+side*40,151,x,y,ink,27)
            line(110+side*40,151,x,y,shade,19)
            oval(x,y,17,13,fur,4)
            for dx in (-5,1,7):
                oval(x+dx,y+4,2,3,shade)
        if work and not act:
            box(46,169,128,26,6,ink,2)
            for row in range(3):
                for col in range(12):
                    lit = col==int((t*4+row*5)%12)
                    box(51+col*10,172+row*7,8,5,1,neon if lit else "#868ba6")
        else:
            for i in range(7):
                h = 3+(13 if dance else 4)*(.5+.5*math.sin(i+t))
                box(92+i*5.5,190-h,3.5,h,1,neon)
        if work or mode=="tap":
            box(36,197,148,15,6,ink)
            box(40,201,91,7,3,"#444964")
            box(40,201,.91*self.gpu,7,3,neon if self.gpu<90 else "#ff9757")
            font=QFont("Segoe UI")
            font.setBold(True)
            font.setPixelSize(12)
            p.setFont(font)
            p.setPen(QColor(light))
            p.drawText(QRectF(132,196,50,16),Qt.AlignCenter,f"{self.gpu}%")
        if act=="cool" or (work and not act and self.gpu==100):
            fx,fy=(rx,ry-31) if act else (187,133)
            line(fx,fy,fx,fy+32,ink,8)
            oval(fx,fy,24,24,"#333751",4)
            for j in range(4):
                angle=t*5+j*math.pi/2
                line(fx,fy,fx+16*math.cos(angle),fy+16*math.sin(angle),neon,8)
            oval(fx,fy,6,6,light,2)
        elif act=="wipe":
            box(rx-22,ry-15,44,21,5,light,3)
            line(rx-15,ry-10,rx-15,ry+1,neon,4)
        elif act=="watch":
            box(lx-24,ly-7,48,14,4,ink)
            oval(lx,ly,16,16,light,4)
            line(lx,ly,lx-7,ly-4,ink,3)
            line(lx,ly,lx+11*math.sin(t),ly-11*math.cos(t),ink,2)
        elif act=="snack":
            y=ly+3*math.sin(t*3)
            for j,c in enumerate(("#ffca70","#6ebb55","#963d38","#ffd864","#ffca70")):
                box(80,y-15+j*6,60,10,5,c,2)
        elif act in ("phone","math"):
            box(89,123,42,67,7,ink,2)
            box(93,129,34,53 if act=="phone" else 13,3,neon)
            if act=="phone":
                for j in range(5):
                    y=134+(j*10-t*4)%44
                    line(98,y,119-j%2*9,y,ink,3)
            else:
                for j in range(12):
                    box(94+j%3*11,146+j//3*10,9,7,2,neon if j==int(t*4)%12 else light)
        if mode in ("pause","resume") or act=="coffee":
            if act=="coffee":
                age=elapsed/2
            f = min(1.,age/1.1) if mode=="resume" else 0
            p.save()
            p.translate(161-33*arc if act=="coffee" else 161-198*f, 138-18*math.sin(min(1,age/2)*math.pi) if not f else 138-340*f+305*f*f)
            p.rotate(-530*f)
            oval(16,0,8,8,light,3)
            oval(16,0,4,4,ink)
            box(-16,-11,31,26,6,light,3)
            oval(0,-10,15,4,"#673623",2)
            line(-9,2,8,2,neon,4)
            if not f:
                for dx in (-6,5):
                    for j in range(3):
                        oval(dx+2*math.sin(j+t),-17-j*5,2,3,"#aaffffff")
            p.restore()
            if f:
                for j in range(6):
                    oval(161-(135+19*j)*f,138-(340+j*22)*f+485*f*f,3,4,"#be7242",1)
        elif mode == "ace":
            oval(110,154,35,35,ink,3)
            for r in (30,24,18):
                p.setPen(QPen(QColor("#737792"),1))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(QPointF(110,154),r,r)
            oval(110,154,12,12,neon)
            oval(110,154,3,3,ink)
            line(110+15*math.cos(t),154+15*math.sin(t),110+30*math.cos(t),154+30*math.sin(t),light,3)
        elif mode in ("done","victory"):
            for i in range(26 if mode=="victory" else 10):
                x,y = (i*83+8*math.sin(t+i))%213, 28+(i*37+age*115)%187
                line(x,y,x+4*math.cos(t+i),y+5,COLORS[i%4],3)
        elif mode == "restart":
            p.setPen(QColor(neon))
            p.setFont(QFont("Segoe UI",22,QFont.Bold))
            p.drawText(QPointF(181,65+sway),"?")
        label = self.caption or {"hello":DJS[self.dj],"sleep":"z  z  Z"}.get(mode)
        if work:
            label = BREAKS.get(act) or (self.work_line if time.monotonic()<self.line_end else "")
            if act=="nap" and not sleep:
                label = "I'm awake!"
        if label:
            font = QFont("Segoe UI",10,QFont.Bold)
            font.setPixelSize(16)
            p.setFont(font)
            while p.fontMetrics().horizontalAdvance(label)>192 and font.pixelSize()>9:
                font.setPixelSize(font.pixelSize()-1)
                p.setFont(font)
            width = max(90,p.fontMetrics().horizontalAdvance(label)+20)
            box(110-width/2,1,width,25,12,ink)
            p.setPen(QColor(neon))
            p.drawText(QRectF(0,1,220,25),Qt.AlignCenter,label)
