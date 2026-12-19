"""Optional Phase 2 visuals; no queue mutations or permanent animation loops."""
from pathlib import Path
import json
import re
import weakref
from PySide6 import QtCore, QtGui, QtWidgets
from shiboken6 import isValid

DEFAULTS = {'tabs': 'underline', 'dynamic': False, 'reactive': False}
SETTINGS = Path(__file__).resolve().parent.parent / 'presets' / 'setsave' / 'living_interface.json'

def preferences():
    try:
        data = json.loads(SETTINGS.read_text(encoding='utf-8'))
        return {**DEFAULTS, **{k: data[k] for k in DEFAULTS if k in data}}
    except (OSError, ValueError, TypeError):
        return dict(DEFAULTS)

def save_preferences(values):
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    tmp = SETTINGS.with_suffix('.tmp')
    tmp.write_text(json.dumps(values, indent=2), encoding='utf-8')
    tmp.replace(SETTINGS)


def accent(widget):
    return widget.palette().color(QtGui.QPalette.ColorRole.Highlight)

class TabInk(QtWidgets.QWidget):
    def __init__(self, bar):
        super().__init__(bar)
        self.bar = bar
        self.mode = 'off'
        self.rect_now = QtCore.QRectF()
        self._destination = QtCore.QRectF()
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.animation = QtCore.QVariantAnimation(self)
        self.animation.setDuration(240)
        self.animation.setEasingCurve(QtCore.QEasingCurve.Type.OutCubic)
        self.animation.valueChanged.connect(self._step)
        self.animation.finished.connect(self._settle)
        # Tab widths/positions can change after the currentChanged signal,
        # without the tab bar itself being resized (text, icons, scroll, etc.).
        self._layout_check = QtCore.QTimer(self)
        self._layout_check.setSingleShot(True)
        self._layout_check.timeout.connect(self._settle)
        bar.currentChanged.connect(self.select)
        bar.tabMoved.connect(lambda *_: self.sync())
        bar.installEventFilter(self)
        self.hide()

    def _valid_bar(self):
        return isinstance(self.bar, QtWidgets.QTabBar) and isValid(self.bar)

    def target(self):
        if not self._valid_bar():
            return QtCore.QRectF()
        try:
            index = self.bar.currentIndex()
            if index >= 0 and index < self.bar.count() and self.bar.isTabVisible(index):
                return QtCore.QRectF(self.bar.tabRect(index))
        except (RuntimeError, AttributeError):
            pass
        return QtCore.QRectF()

    def configure(self, mode):
        self.mode = mode
        self.sync()

    def sync(self):
        self.animation.stop()
        if not self._valid_bar():
            self._layout_check.stop()
            self.rect_now = self._destination = QtCore.QRectF()
            self.hide()
            return
        self.setGeometry(self.bar.rect())
        self._destination = self.target()
        self.rect_now = self._destination
        self.setVisible(self.mode != 'off' and self.bar.isVisible())
        # Do not raise above the tab scroll arrow buttons.
        self.raise_()
        for child in self.bar.findChildren(QtWidgets.QToolButton, options=QtCore.Qt.FindChildOption.FindDirectChildrenOnly):
            child.raise_()
        self.update()

    def select(self, *_):
        if not self._valid_bar() or self.mode == 'off' or not self.bar.isVisible():
            self.sync(); return
        end = self.target()
        start = self.rect_now if not self.rect_now.isEmpty() else end
        self.animation.stop()
        self._destination = end
        if start == end or end.isEmpty():
            self.rect_now = end
            self.update()
        else:
            self.animation.setStartValue(start)
            self.animation.setEndValue(end)
            self.animation.start()
        self.show()
        self._layout_check.start(0)

    def _step(self, rect):
        self.rect_now = rect
        self.update()

    def _align_target(self):
        # Re-read Qt's actual, current rectangle. A stale animation must
        # never finish at an old location after the tab strip is relaid out.
        target = self.target()
        if target != self._destination:
            self.animation.stop()
            self._destination = target
            self.rect_now = target
            return True
        if self.animation.state() != QtCore.QAbstractAnimation.State.Running and self.rect_now != target:
            self.rect_now = target
            return True
        return False

    def _settle(self):
        if not self._valid_bar() or self.mode == 'off' or not self.bar.isVisible():
            return
        if self.geometry() != self.bar.rect() or self.isHidden():
            self.sync()
        elif self._align_target():
            self.update()

    def eventFilter(self, obj, event):
        if not self._valid_bar() or not isValid(event) or QtCore.QCoreApplication.closingDown():
            return False
        try:
            kind = event.type()
            if kind == QtCore.QEvent.Type.Hide:
                self._layout_check.stop()
                self.animation.stop()
                self.hide()
            elif kind in (QtCore.QEvent.Type.Resize, QtCore.QEvent.Type.Show,
                          QtCore.QEvent.Type.StyleChange, QtCore.QEvent.Type.FontChange,
                          QtCore.QEvent.Type.LayoutRequest, QtCore.QEvent.Type.LayoutDirectionChange,
                          QtCore.QEvent.Type.PolishRequest, QtCore.QEvent.Type.Paint):
                # Defer geometry queries until Qt is done handling its event.
                # This also handles scrolling and text changes without polling.
                if self.mode != 'off' and not self._layout_check.isActive():
                    self._layout_check.start(0)
        except (RuntimeError, AttributeError):
            pass
        return False

    def paintEvent(self, event):
        if self.mode == 'off' or not self._valid_bar() or self.rect_now.isEmpty():
            return
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        r = self.rect_now.adjusted(4, 2, -4, -2)
        color = accent(self.bar)
        shape = self.bar.shape()
        vertical = shape in (QtWidgets.QTabBar.Shape.RoundedWest, QtWidgets.QTabBar.Shape.RoundedEast, QtWidgets.QTabBar.Shape.TriangularWest, QtWidgets.QTabBar.Shape.TriangularEast)
        if self.mode == 'outline':
            color.setAlpha(165)
            p.setPen(QtGui.QPen(color, 2)); p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(r, 5, 5)
        else:
            if self.mode == 'glow':
                soft = QtGui.QColor(color); soft.setAlpha(45)
                p.setPen(QtCore.Qt.PenStyle.NoPen); p.setBrush(soft)
                p.drawRoundedRect(r, 5, 5)
            p.setPen(QtCore.Qt.PenStyle.NoPen); p.setBrush(color)
            line = QtCore.QRectF(r.right()-3, r.top(), 3, r.height()) if vertical else QtCore.QRectF(r.left(), r.bottom()-3, r.width(), 3)
            p.drawRoundedRect(line, 1.5, 1.5)

# Read only visible, explicitly labelled generation controls. Never read prompts.
FIELDS = {'model':'Model','checkpoint':'Model','engine':'Engine','backend':'Engine','resolution':'Resolution','width':'Width','height':'Height','frames':'Frames','num frames':'Frames','steps':'Steps','sampling steps':'Steps','fps':'FPS','frame rate':'FPS'}

def field_name(text):
    text = re.sub(r'[^a-z0-9 ]', ' ', str(text).lower())
    return FIELDS.get(' '.join(text.split()))

def control_value(w):
    if isinstance(w, QtWidgets.QComboBox): return w.currentText().strip()
    if isinstance(w, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)): return str(w.value())
    return ''

def metadata(scope):
    values = {}
    def add(label, widget):
        key = field_name(label)
        if key and widget is not None and widget.isVisible():
            val = control_value(widget)
            if val and val not in ('None', 'Select…', 'Select...'):
                values.setdefault(key, val.replace('\n',' ')[:80])
    for form in scope.findChildren(QtWidgets.QFormLayout):
        for i in range(form.rowCount()):
            label = form.itemAt(i, QtWidgets.QFormLayout.ItemRole.LabelRole)
            field = form.itemAt(i, QtWidgets.QFormLayout.ItemRole.FieldRole)
            if label and field and isinstance(label.widget(), QtWidgets.QLabel):
                add(label.widget().text(), field.widget())
    for label in scope.findChildren(QtWidgets.QLabel):
        if not label.isVisible() or not field_name(label.text()): continue
        widget = label.buddy()
        if widget is None:
            parent = label.parentWidget(); layout = parent.layout() if parent else None
            if layout:
                idx = layout.indexOf(label)
                if idx >= 0 and idx+1 < layout.count():
                    widget = layout.itemAt(idx+1).widget()
        add(label.text(), widget)
    if 'Width' in values and 'Height' in values:
        values.setdefault('Resolution', values['Width']+'×'+values['Height'])
    def format_field(k, v):
        if k in ('Model','Engine','Resolution'): return v
        if k == 'Frames':
            m = re.match(r'^\s*(\d+)\s*frames?\s*[—–-]\s*([\d.,]+)\s*s\s*$', v, re.I)
            if m: return f'{m.group(1)} frames · {m.group(2)}s'
        unit = k.lower()
        if re.search(r'\b'+re.escape(unit)+r'\b', v, re.I): return v
        return v+' '+unit
    return '  ·  '.join(format_field(k, values[k]) for k in ('Model','Engine','Resolution','Frames','Steps','FPS') if k in values)

class ToolInfo(QtWidgets.QLabel):
    """Inline, single-line information; never forces the selector row wider."""
    def __init__(self, combo, layout, caption):
        super().__init__(combo.parentWidget())
        self.combo, self.row, self.caption = combo, layout, caption
        self.detail = ''
        self.state = ''
        self.setObjectName('fvLiveToolInfo')
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
        self.setWordWrap(False)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Preferred)
        self.setFixedWidth(0)
        self.setStyleSheet('QLabel#fvLiveToolInfo { background: transparent; border: none; padding: 0px; }')
        self.hide()
        layout.insertWidget(layout.indexOf(combo)+1, self, 0)
        self.host = layout.parentWidget()
        self.resize_pending = QtCore.QTimer(self)
        self.resize_pending.setSingleShot(True)
        self.resize_pending.timeout.connect(self.fit)
        if self.host is not None: self.host.installEventFilter(self)
        self.original_tip = combo.toolTip()
        self.extra_tip = None

    def eventFilter(self, obj, event):
        if event.type() in (QtCore.QEvent.Type.Resize, QtCore.QEvent.Type.Show, QtCore.QEvent.Type.FontChange, QtCore.QEvent.Type.StyleChange):
            self.resize_pending.start(0)
        return False

    def configure(self, detail, state):
        self.detail, self.state = detail, state
        self.fit()

    def _tooltip(self, text=''):
        current = self.combo.toolTip()
        if current != self.extra_tip: self.original_tip = current
        self.extra_tip = '\n'.join(x for x in (self.original_tip, text) if x)
        if current != self.extra_tip: self.combo.setToolTip(self.extra_tip)

    def fit(self):
        from shiboken6 import isValid
        if not isValid(self.combo) or not isValid(self.row): return
        if not self.combo.isVisible() or not (self.detail or self.state):
            self._tooltip(); self.hide(); self.setFixedWidth(0); return
        text = self.state or self.detail
        fm = self.fontMetrics()
        width = self.row.geometry().width()
        if width <= 0 and self.host: width = self.host.width()
        # Reserve at least half the usable selector area for the dropdown;
        # additionally preserve its current label where possible.
        other = 0
        for i in range(self.row.count()):
            item = self.row.itemAt(i); w = item.widget()
            if w is not None and w not in (self, self.combo) and not w.isHidden():
                other += max(w.minimumSizeHint().width(), w.minimumWidth(), 0)
        margins = self.row.contentsMargins()
        usable = max(0, width - other - margins.left() - margins.right() - max(0,self.row.spacing()) * (self.row.count()+1))
        selected = self.combo.fontMetrics().horizontalAdvance(self.combo.currentText()) + 48
        reserve = max(int(usable * .52), min(selected, usable))
        budget = min(int(usable * .48), usable - reserve, usable - self.combo.minimumWidth())
        self.setToolTip(text)
        self._tooltip(text)
        if budget < fm.horizontalAdvance('768p · 6s'):
            self.hide(); self.setFixedWidth(0); return
        # First shorten units, then drop optional leading/ending fields; elide only as a last resort.
        compact = re.sub(r'(\d+) frames\b', r'\1f', text)
        compact = re.sub(r'(\d+) steps\b', r'\1s', compact)
        compact = re.sub(r'(\d+) fps\b', r'\1fps', compact)
        short = re.sub(r'\b\d+×(\d+)\b', r'\1p', compact) if ' frames' in text else compact
        parts = short.split('  ·  ')
        core = ' · '.join(v for v in parts if re.search(r'\d+(?:p|f|s|fps)\b|\d+×\d+', v))
        candidates = [text, compact, short, core] if not self.state else [text]
        visible = next((v for v in candidates if v and fm.horizontalAdvance(v)+4 <= budget), None)
        if visible is None:
            visible = fm.elidedText(core or short, QtCore.Qt.TextElideMode.ElideRight, max(0,budget-4))
        if not visible: self.hide(); self.setFixedWidth(0); return
        pal = self.combo.palette()
        color = pal.color(QtGui.QPalette.ColorRole.WindowText)
        if self.state.startswith('Running'): color = QtGui.QColor('#42bdf5')
        elif self.state.startswith('Completed'): color = QtGui.QColor('#46d68b')
        elif self.state.startswith('Failed'): color = QtGui.QColor('#ff7777')
        if self.state:
            bg = pal.color(QtGui.QPalette.ColorRole.Window)
            if bg.lightness() > 150: color = color.darker(175)
        style = 'QLabel#fvLiveToolInfo { background: transparent; border: none; padding: 0px; color: '+color.name()+'; }'
        if self.styleSheet() != style: self.setStyleSheet(style)
        if self.text() != visible: self.setText(visible)
        target = min(budget, fm.horizontalAdvance(visible)+4)
        if self.width() != target or self.minimumWidth() != target: self.setFixedWidth(target)
        if self.isHidden(): self.show()


def selector_row(pane):
    """Find the existing top-level tool selection row, not model combos inside tools."""
    for caption in pane.findChildren(QtWidgets.QLabel):
        text = ' '.join(re.sub(r'[^a-z/ ]', ' ', caption.text().lower()).split())
        if not re.search(r'\bselect\s+(?:model|tool|engine)\b', text): continue
        if not caption.isVisible(): continue
        for layout in pane.findChildren(QtWidgets.QHBoxLayout):
            index = layout.indexOf(caption)
            if index < 0: continue
            for i in range(index+1, layout.count()):
                combo = layout.itemAt(i).widget()
                if isinstance(combo, QtWidgets.QComboBox) and combo.isVisible():
                    return combo, layout, caption
    return None

class LivingInterface(QtCore.QObject):
    def __init__(self, root):
        super().__init__(root)
        self.root=root; self.opts=preferences()
        self.tabs=weakref.WeakKeyDictionary(); self.infos=weakref.WeakKeyDictionary()
        self.wired=weakref.WeakSet()
        self.state=''; self.counts=None
        self.pending=QtCore.QTimer(self); self.pending.setSingleShot(True); self.pending.setInterval(100); self.pending.timeout.connect(self.refresh)
        self.expire=QtCore.QTimer(self); self.expire.setSingleShot(True); self.expire.timeout.connect(self._expire)
        self.monitor=None
        self.watcher=QtCore.QFileSystemWatcher(self)
        self.watcher.directoryChanged.connect(self._queue_disk_changed)
        self.disk_pending=QtCore.QTimer(self); self.disk_pending.setSingleShot(True); self.disk_pending.setInterval(350); self.disk_pending.timeout.connect(self._queue_disk)
        self.running_names=None
        self.live_tick=QtCore.QTimer(self); self.live_tick.setInterval(1500); self.live_tick.timeout.connect(self._queue_disk)
        self.job_progress=''
        self.apply(self.opts)

    def schedule(self,*_):
        if self.opts['dynamic'] or self.opts['reactive'] or self.opts['tabs']!='off': self.pending.start()

    def apply(self, opts):
        self.opts={**DEFAULTS,**opts}
        if self.opts['tabs'] not in ('off','underline','outline','glow'): self.opts['tabs']='off'
        # A lightweight directory watcher avoids increasing the queue monitor's
        # hidden-tab scan interest. Only running manifests are enumerated.
        paths=self.watcher.directories()
        if paths: self.watcher.removePaths(paths)
        self.disk_pending.stop(); self.live_tick.stop()
        self.job_progress=''
        self.running_names=None; self.state=''; self.job_label=''; self.expire.stop()
        queue=getattr(self.root,'queue',None)
        self.folders=getattr(queue,'JOBS_DIRS',{}) or getattr(self.root,'JOBS_DIRS',{}) or {}
        if not self.folders:
            base=SETTINGS.parents[2] / 'jobs'
            self.folders={k:base/k for k in ('running','done','failed')}
        if self.opts['reactive']:
            for k in ('running','done','failed'):
                path=self.folders.get(k)
                if path and Path(path).is_dir(): self.watcher.addPath(str(path))
            self._queue_disk()
        self.refresh()

    def _queue_disk_changed(self, *_):
        if self.opts['reactive']: self.disk_pending.start()

    def _queue_disk(self):
        if not self.opts['reactive'] or not self.folders.get('running'): return
        try:
            names={p.name for p in Path(self.folders['running']).glob('*.json')
                   if not p.name.startswith('_') and not p.name.endswith(('.progress.json','.meta.json')) and p.is_file()}
            previous=self.running_names
            self.running_names=names
            departed=(previous or set())-names
            failed=any((Path(self.folders['failed'])/n).is_file() for n in departed) if self.folders.get('failed') else False
            done=any((Path(self.folders['done'])/n).is_file() for n in departed) if self.folders.get('done') else False
            if names:
                new='Running'; self.expire.stop()
                if not self.live_tick.isActive(): self.live_tick.start()
            elif self.live_tick.isActive():
                self.live_tick.stop()
                new='Failed' if failed else 'Completed' if done else 'Idle'
                if failed or done: self.expire.start(4500)
            elif failed or done:
                new='Failed' if failed else 'Completed'; self.expire.start(4500)
            elif self.expire.isActive(): new=self.state
            else: new='Running' if names else 'Idle'
            job_label=''; progress=''
            if new=='Running' and names:
                try:
                    job=json.loads((Path(self.folders['running'])/sorted(names)[0]).read_text(encoding='utf-8'))
                    job_label=str(job.get('title') or job.get('tool') or job.get('name') or job.get('type') or '')[:70].replace('\n',' ')
                    parts=[]
                    pct=job.get('pct')
                    if isinstance(pct,(int,float)) and 0 <= pct <= 100: parts.append(f'{pct:.0f}%')
                    eta=job.get('eta_sec')
                    if isinstance(eta,(int,float)) and 0 < eta < 8640000:
                        seconds=int(eta); hours,rest=divmod(seconds,3600); minutes,seconds=divmod(rest,60)
                        parts.append('ETA '+(f'{hours}h {minutes}m' if hours else f'{minutes}m {seconds:02d}s'))
                    progress=' · '.join(parts)
                except (OSError,ValueError,TypeError,AttributeError): pass
            if new!=self.state or job_label!=self.job_label or progress!=self.job_progress:
                self.state=new; self.job_label=job_label; self.job_progress=progress; self.schedule()
        except OSError:
            return

    def _expire(self):
        self.state='Running' if self.running_names else 'Idle'; self._queue_disk(); self.schedule()

    def refresh(self):
        if QtCore.QCoreApplication.closingDown(): return
        from shiboken6 import isValid
        for mapping in (self.tabs,self.infos):
            for key in list(mapping):
                if not isValid(key): mapping.pop(key,None)
        try:
            from helpers.fancy_banner import registered_banners
            labels=list(self.root.findChildren(QtWidgets.QLabel))+list(registered_banners())
        except Exception:
            labels=self.root.findChildren(QtWidgets.QLabel)
        roots=[self.root]
        for lab in labels:
            try:
                if lab.objectName().endswith('Banner') and lab.isVisible() and lab.window() not in roots: roots.append(lab.window())
            except RuntimeError: pass
        for root in roots:
            for tab in root.findChildren(QtWidgets.QTabWidget):
                if not isinstance(tab, QtWidgets.QTabWidget) or not isValid(tab):
                    continue
                if tab not in self.wired:
                    tab.currentChanged.connect(self.schedule); self.wired.add(tab)
                # Some PySide6 builds temporarily expose a tab bar as a
                # generic QWidget. Never force-cast or animate such wrappers.
                try:
                    bar=tab.tabBar()
                except (RuntimeError, AttributeError):
                    continue
                if not isinstance(bar, QtWidgets.QTabBar) or not isValid(bar):
                    continue
                if bar not in self.tabs and self.opts['tabs']!='off': self.tabs[bar]=TabInk(bar)
                if bar in self.tabs and self.tabs[bar].mode!=self.opts['tabs']: self.tabs[bar].configure(self.opts['tabs'])
            if self.opts['dynamic'] or self.opts['tabs']!='off':
                for cls in (QtWidgets.QComboBox,QtWidgets.QSpinBox,QtWidgets.QDoubleSpinBox,QtWidgets.QStackedWidget):
                    for widget in root.findChildren(cls):
                        if widget in self.wired or not widget.isVisible(): continue
                        if cls is QtWidgets.QComboBox:
                            if not self.opts['dynamic']: continue
                            widget.currentIndexChanged.connect(self.schedule)
                        elif cls is QtWidgets.QStackedWidget: widget.currentChanged.connect(self.schedule)
                        elif self.opts['dynamic']: widget.valueChanged.connect(self.schedule)
                        else: continue
                        self.wired.add(widget)
        # No banner overlays: the original rainbow/gradient artwork remains untouched.
        active = getattr(self.root, 'tabs', None)
        pane = active.currentWidget() if isinstance(active, QtWidgets.QTabWidget) else None
        for info in list(self.infos.values()):
            if not isValid(info): continue
            if pane is None or not pane.isAncestorOf(info) or not (self.opts['dynamic'] or self.opts['reactive']):
                info.configure('', '')
        if pane is None or not (self.opts['dynamic'] or self.opts['reactive']): return
        selected = selector_row(pane)
        if selected is None: return
        combo, layout, caption = selected
        if combo not in self.infos or not isValid(self.infos[combo]): self.infos[combo] = ToolInfo(combo, layout, caption)
        detail = metadata(pane) if self.opts['dynamic'] else ''
        state = ''
        if self.opts['reactive'] and self.state not in ('','Idle'):
            state = self.state
            if state == 'Running':
                if self.job_progress: state += ' · '+self.job_progress
                if self.job_label: state += ' · '+self.job_label
        self.infos[combo].configure(detail, state)


def install(root):
    manager=getattr(root,'_fv_living_interface',None)
    if manager is None:
        manager=LivingInterface(root); root._fv_living_interface=manager
    return manager


def add_controls(layout, root):
    row=QtWidgets.QWidget(); h=QtWidgets.QHBoxLayout(row); h.setContentsMargins(0,0,0,0); h.setSpacing(12)
    label=QtWidgets.QLabel('Animated tabs'); combo=QtWidgets.QComboBox()
    for text,key in [('Off','off'),('Sliding underline','underline'),('Sliding outline','outline'),('Soft highlight','glow')]: combo.addItem(text,key)
    opts=preferences(); combo.setCurrentIndex(max(0,combo.findData(opts['tabs'])))
    dynamic=QtWidgets.QCheckBox('Live tool info'); dynamic.setChecked(bool(opts['dynamic']))
    reactive=QtWidgets.QCheckBox('Reactive GUI'); reactive.setChecked(bool(opts['reactive']))
    combo.setToolTip('Animate the selected tab indicator without delaying navigation.')
    dynamic.setToolTip('Show available model and generation settings beside the tool selector without changing banner artwork.')
    reactive.setToolTip('Show queue activity and recent completion or failure without refreshing hidden queue lists.')
    for widget in (label,combo,dynamic,reactive): h.addWidget(widget)
    h.addStretch(1); layout.addWidget(row)
    def changed(*_):
        values={'tabs':combo.currentData(),'dynamic':dynamic.isChecked(),'reactive':reactive.isChecked()}
        try: save_preferences(values)
        except OSError as exc: QtWidgets.QMessageBox.warning(row,'GUI settings',str(exc))
        install(root).apply(values)
    combo.currentIndexChanged.connect(changed); dynamic.toggled.connect(changed); reactive.toggled.connect(changed)
    return row
