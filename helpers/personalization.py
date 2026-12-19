"""Optional workspace wallpaper and isolated theme preview for FrameVision."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from PySide6 import QtCore, QtGui, QtWidgets as W
from shiboken6 import isValid

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / 'presets' / 'setsave' / 'personalization.json'
CACHE = PATH.parent / 'wallpaper_cache'
MARK = '\n/* fv_workspace_wallpaper */\n'
STRUCT_MARK = '\n/* fv_wallpaper_structure */\n'
DEFAULT = dict(enabled=False, path='', opacity=30, panels=85, mode='Fill', blur=0)


def load():
    try:
        data = json.loads(PATH.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save(data):
    PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PATH.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    tmp.replace(PATH)


def options(data, theme, scope):
    value = data.get(theme, {})
    if not isinstance(value, dict):
        value = {}
    result = dict(DEFAULT)
    for key in ('all', scope):
        if isinstance(value.get(key), dict):
            result.update(value[key])
    return result


def active_theme():
    from helpers.framevision_app import config
    return str(config.get('theme') or 'Auto')


class _ThemeCapture:
    """Duck-typed target for themes.apply_theme; never mutates QApplication."""
    def __init__(self):
        app = W.QApplication.instance()
        self.qss = app.styleSheet()
        self.pal = QtGui.QPalette(app.palette())
    def setStyleSheet(self, qss): self.qss = qss
    def palette(self): return QtGui.QPalette(self.pal)
    def setPalette(self, pal): self.pal = QtGui.QPalette(pal)
    def topLevelWidgets(self): return []


def preview_theme(name):
    from helpers import themes
    capture = _ThemeCapture()
    themes.apply_theme(capture, name)
    return capture.qss, capture.pal


def read_image(path):
    reader = QtGui.QImageReader(path)
    reader.setAutoTransform(True)
    size = reader.size()
    if size.isValid() and max(size.width(), size.height()) > 2048:
        size.scale(2048, 2048, QtCore.Qt.AspectRatioMode.KeepAspectRatio)
        reader.setScaledSize(size)
    image = reader.read()
    if image.isNull():
        raise ValueError(reader.errorString())
    return image


def rgba(c, opacity):
    return f'rgba({c.red()},{c.green()},{c.blue()},{max(0,min(255,round(opacity*255/100)))})'


def wallpaper_file(opts, size, palette, image=None):
    path = Path(opts['path'])
    stat = path.stat()
    width, height = max(1, size.width()), max(1, size.height())
    scale = min(1., 1600/max(width,height))
    width, height = max(1, round(width*scale)), max(1, round(height*scale))
    bg = palette.color(QtGui.QPalette.ColorRole.Window)
    key = hashlib.sha256(repr((str(path),stat.st_mtime_ns,width,height,bg.name(),opts['opacity'],opts['mode'],opts['blur'])).encode()).hexdigest()[:24]
    target = CACHE / (key+'.png')
    if target.exists():
        try: target.touch()
        except OSError: pass
        return target
    image = read_image(str(path)) if image is None else image
    blur = max(0,min(100,int(opts['blur'])))
    if blur:
        # Down/up sampling: inexpensive soft focus, not a Gaussian blur.
        divisor = 1 + blur/4
        image = image.scaled(max(1,round(image.width()/divisor)),max(1,round(image.height()/divisor)),QtCore.Qt.AspectRatioMode.IgnoreAspectRatio,QtCore.Qt.TransformationMode.SmoothTransformation)
    canvas = QtGui.QImage(width,height,QtGui.QImage.Format.Format_RGB32)
    canvas.fill(bg)
    p = QtGui.QPainter(canvas)
    p.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
    p.setOpacity(max(0,min(1,int(opts['opacity'])/100)))
    mode = opts['mode']
    if mode == 'Tile':
        tile = image.scaled(320,320,QtCore.Qt.AspectRatioMode.KeepAspectRatio,QtCore.Qt.TransformationMode.SmoothTransformation)
        if not tile.isNull():
            p.drawTiledPixmap(canvas.rect(),QtGui.QPixmap.fromImage(tile))
    else:
        aspect = {'Fill':QtCore.Qt.AspectRatioMode.KeepAspectRatioByExpanding,'Fit':QtCore.Qt.AspectRatioMode.KeepAspectRatio,'Stretch':QtCore.Qt.AspectRatioMode.IgnoreAspectRatio}.get(mode,QtCore.Qt.AspectRatioMode.KeepAspectRatioByExpanding)
        fitted = image.scaled(width,height,aspect,QtCore.Qt.TransformationMode.SmoothTransformation)
        p.drawImage((width-fitted.width())//2,(height-fitted.height())//2,fitted)
    p.end()
    CACHE.mkdir(parents=True,exist_ok=True)
    if not canvas.save(str(target),'PNG'):
        raise OSError('Could not write wallpaper cache.')
    # Bound disk cache; current images are already held by Qt's pixmap cache.
    try:
        entries = sorted(CACHE.glob('*.png'),key=lambda f:f.stat().st_mtime,reverse=True)
        for old in entries[48:]:
            if old != target: old.unlink(missing_ok=True)
    except OSError:
        pass
    return target


def wallpaper_qss(opts, size, palette, image=None):
    if not opts.get('enabled') or not opts.get('path'):
        return ''
    target = wallpaper_file(opts,size,palette,image).as_posix()
    panel = rgba(palette.color(QtGui.QPalette.ColorRole.Base),int(opts['panels']))
    # Only ordinary structural widgets and labels; leave custom control styles,
    # model banners, text input, tab buttons and media surfaces intact.
    return f'''
.QWidget, QScrollArea, QWidget#qt_scrollarea_viewport, QStackedWidget {{ background: transparent; }}
QTabWidget::pane {{ background: transparent; }}
QLabel {{ background: transparent; }}
QGroupBox {{ background: {panel}; }}
QWidget[fvWallpaperRoot="true"] {{ background: transparent; border-image: url("{target}") 0 0 0 0 stretch stretch; }}
'''


def set_wallpaper(widget, qss):
    old = widget.styleSheet()
    base = old.split(MARK,1)[0]
    if qss and not widget.property('fvWallpaperRoot'):
        widget.setProperty('fvWallpaperPreviousStyled',widget.testAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground))
        widget.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground,True)
    elif not qss and widget.property('fvWallpaperRoot'):
        widget.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground,bool(widget.property('fvWallpaperPreviousStyled')))
    widget.setProperty('fvWallpaperRoot',bool(qss))
    new = base + MARK + qss if qss else base
    if new != old:
        widget.setStyleSheet(new)


class WallpaperManager(QtCore.QObject):
    def __init__(self, root):
        super().__init__(root)
        self.root = root
        self.tabs = getattr(root, 'tabs', None)
        self.page = None
        self.data = load()
        self.busy = False
        # Each instantiated workspace owns its own persistent style cache.
        self.pages = {}
        self.theme_signature = None
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.apply)
        # Never inspect every QApplication event (including transient native
        # editor/video events). Watch only active wallpaper containers.
        self._watched = set()
        app = W.QApplication.instance()
        if app is not None and hasattr(app, 'paletteChanged'):
            app.paletteChanged.connect(self.schedule)
        if isinstance(self.tabs, W.QTabWidget) and isValid(self.tabs):
            self.tabs.currentChanged.connect(self.schedule)
        self.schedule()

    def scope(self, i):
        page = self.tabs.widget(i)
        return 'tab:' + (page.objectName() or str(i))

    def schedule(self, *_):
        if not self.busy:
            self.timer.start(180)

    def _state(self, page):
        state = self.pages.get(page)
        if state is None:
            state = dict(signature=None, structures={}, active=False, dirty=True,
                         panel=None, qss='')
            self.pages[page] = state
            page.destroyed.connect(lambda *_: self.pages.pop(page, None))
        return state

    def _watch_active(self, page=None):
        state = self.pages.get(page)
        wanted = set()
        if state and state['active'] and isValid(page):
            wanted.add(page)
            wanted.update(widget for widget in state['structures'] if isValid(widget))
        for widget in self._watched - wanted:
            if isValid(widget):
                widget.removeEventFilter(self)
        for widget in wanted - self._watched:
            if isValid(widget):
                widget.installEventFilter(self)
        self._watched = wanted

    def eventFilter(self, obj, event):
        if self.busy or QtCore.QCoreApplication.closingDown():
            return False
        # In particular, do not inspect events or their child objects while
        # Qt is constructing or destroying an unrelated widget.
        try:
            if obj not in self._watched:
                return False
            if not isValid(obj) or not isValid(event):
                return False
            et = event.type()
            E = QtCore.QEvent.Type
            if obj is self.page and et in (E.Resize, E.PaletteChange, E.ApplicationPaletteChange):
                self.schedule()
            elif et in (E.ChildAdded, E.ChildRemoved, E.ParentChange):
                # ChildAdded can refer to a partially constructed widget;
                # only mark dirty here. Scan after Qt finishes building it.
                state = self.pages.get(self.page)
                if state and state['active']:
                    state['dirty'] = True
                    self.schedule()
        except (RuntimeError, AttributeError, TypeError):
            # A stale Shiboken wrapper during teardown is not a GUI error.
            pass
        return False

    def _restore_structure(self, widget, state):
        if not isValid(widget):
            return
        try:
            old = widget.styleSheet()
            if STRUCT_MARK in old:
                widget.setStyleSheet(old.split(STRUCT_MARK, 1)[0])
            widget.setProperty('fvWallpaperStructure', None)
            widget.setAutoFillBackground(state[0])
            widget.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, state[1])
            widget.setAttribute(QtCore.Qt.WidgetAttribute.WA_OpaquePaintEvent, state[2])
        except RuntimeError:
            pass

    def _clear_structures(self, cache):
        for widget, state in list(cache.items()):
            self._restore_structure(widget, state)
        cache.clear()

    def _structural_widgets(self, page):
        # Do not recurse into editors, item views, media canvases or custom
        # painted widgets. Ordinary containers and scroll areas are safe targets.
        protected = (W.QAbstractItemView, W.QTextEdit, W.QPlainTextEdit,
                     W.QGraphicsView, W.QAbstractButton, W.QComboBox,
                     W.QAbstractSpinBox, W.QLineEdit, W.QLabel,
                     W.QAbstractSlider, W.QProgressBar, W.QTabBar)
        def walk(parent):
            for widget in parent.findChildren(W.QWidget, options=QtCore.Qt.FindChildOption.FindDirectChildrenOnly):
                if not isValid(widget) or isinstance(widget, protected) or widget.isWindow():
                    continue
                name = (widget.objectName() + ' ' + type(widget).__name__).lower()
                if any(x in name for x in ('webengine', 'videowidget', 'opengl', 'timelinecanvas', 'waveform', 'previewcanvas', 'comparecanvas', 'imagecanvas', 'videocanvas', 'tabink')):
                    continue
                # A mis-typed native wrapper is not a plain structural QWidget.
                if type(widget) is W.QWidget and widget.metaObject().className() != 'QWidget':
                    continue
                if widget.testAttribute(QtCore.Qt.WidgetAttribute.WA_NativeWindow):
                    continue
                if isinstance(widget, W.QAbstractScrollArea) and not isinstance(widget, W.QScrollArea):
                    continue
                if isinstance(widget, (W.QScrollArea, W.QTabWidget, W.QStackedWidget,
                                       W.QSplitter, W.QMainWindow, W.QGroupBox)) or (
                        type(widget) is W.QWidget or widget.layout() is not None):
                    yield widget
                yield from walk(widget)
        yield from walk(page)

    def _sync_structures(self, page, opts, palette, state):
        cache = state['structures']
        panel = rgba(palette.color(QtGui.QPalette.ColorRole.Base), int(opts['panels']))
        current = set(self._structural_widgets(page))
        for widget in list(cache):
            if widget not in current:
                self._restore_structure(widget, cache.pop(widget))
        for widget in current:
            try:
                if widget not in cache:
                    cache[widget] = (
                        widget.autoFillBackground(),
                        widget.testAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground),
                        widget.testAttribute(QtCore.Qt.WidgetAttribute.WA_OpaquePaintEvent))
                if not widget.property('fvWallpaperStructure'):
                    widget.setProperty('fvWallpaperStructure', True)
                selector = 'QWidget[fvWallpaperStructure="true"]'
                # Match only marked structural surfaces, not control backgrounds.
                color = panel if isinstance(widget, W.QGroupBox) else 'transparent'
                rules = selector + ' { background-color: ' + color + '; background-image: none; }'
                if isinstance(widget, W.QTabWidget):
                    rules += '\nQTabWidget[fvWallpaperStructure="true"]::pane { background: transparent; }'
                old = widget.styleSheet()
                base = old.split(STRUCT_MARK, 1)[0]
                updated = base + STRUCT_MARK + rules
                if old == updated and not widget.autoFillBackground() and not widget.testAttribute(QtCore.Qt.WidgetAttribute.WA_OpaquePaintEvent) and widget.testAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground):
                    continue
                if old != updated:
                    widget.setStyleSheet(updated)
                widget.setAutoFillBackground(False)
                widget.setAttribute(QtCore.Qt.WidgetAttribute.WA_OpaquePaintEvent, False)
                widget.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
            except RuntimeError:
                cache.pop(widget, None)

    def _apply_page(self, page, index, theme, palette):
        state = self._state(page)
        opts = options(self.data, theme, self.scope(index))
        # LLM Chat keeps its independent visual styling.
        label = self.tabs.tabText(index).lower()
        if 'llm' in label or 'chat' in label:
            opts = dict(opts, enabled=False)
        enabled = bool(opts.get('enabled') and opts.get('path'))
        if not enabled:
            if state['active']:
                self._clear_structures(state['structures'])
                set_wallpaper(page, '')
            state.update(signature=None, active=False, dirty=False, panel=None, qss='')
            return
        panel = rgba(palette.color(QtGui.QPalette.ColorRole.Base), int(opts['panels']))
        sig = (repr(opts), page.width(), page.height(), self.theme_signature)
        if sig != state['signature']:
            try:
                qss = wallpaper_qss(opts, page.size(), palette)
            except (OSError, ValueError, TypeError):
                qss = ''
            if qss != state['qss'] or (qss and MARK not in page.styleSheet()):
                set_wallpaper(page, qss)
            state.update(signature=sig, active=bool(qss), qss=qss)
            if not qss:
                self._clear_structures(state['structures'])
                state.update(panel=None, dirty=False)
                return
        if state['active'] and (state['dirty'] or state['panel'] != panel):
            self._sync_structures(page, opts, palette, state)
            state.update(dirty=False, panel=panel)

    def apply(self):
        if self.busy or QtCore.QCoreApplication.closingDown() or not isinstance(self.tabs, W.QTabWidget) or not isValid(self.tabs):
            return
        self.busy = True
        try:
            for page in list(self.pages):
                if not isValid(page):
                    self.pages.pop(page, None)
            index = self.tabs.currentIndex()
            previous = self.page
            self.page = self.tabs.currentWidget()
            if previous is not self.page:
                self._watch_active()
            if self.page is None or not isValid(self.page):
                return
            if previous is not self.page:
                # The hidden workspace might have gained new widgets.
                self._state(self.page)['dirty'] = True
            theme = active_theme()
            palette = W.QApplication.instance().palette()
            # Color values, not palette cacheKey, which can change on repolish.
            theme_sig = (theme, palette.color(QtGui.QPalette.ColorRole.Window).name(),
                         palette.color(QtGui.QPalette.ColorRole.Base).name())
            changed = theme_sig != self.theme_signature
            self.theme_signature = theme_sig
            if changed:
                for page, state in list(self.pages.items()):
                    state['signature'] = None
                    state['dirty'] = True
                    state['panel'] = None
                    i = self.tabs.indexOf(page)
                    if i >= 0 and page is not self.page:
                        self._apply_page(page, i, theme, palette)
            self._apply_page(self.page, index, theme, palette)
            self._watch_active(self.page)
        except (RuntimeError, AttributeError):
            # The workspace can disappear while a deferred update is pending.
            self._watch_active()
        finally:
            self.busy = False

    def reload(self):
        self.data = load()
        # Explicit settings/theme application is the only full invalidation.
        self.theme_signature = None
        self.schedule()


def install(root):
    mgr = getattr(root,'_fv_wallpaper_manager',None)
    if mgr is None:
        mgr = WallpaperManager(root)
        root._fv_wallpaper_manager = mgr
    return mgr


class PersonalizationDialog(W.QDialog):
    def __init__(self, root, theme_box):
        super().__init__(root)
        self.setWindowTitle('FrameVision • Personalization & theme preview')
        self.resize(850,640)
        self.mgr = install(root)
        self.data = load()
        self.loading = False
        self.image = None
        self.image_path = ''
        self.key = None
        self.theme_cache = {}
        self.error = W.QLabel('')
        self.error.setWordWrap(True)
        outer = W.QVBoxLayout(self)
        controls = W.QGridLayout()
        outer.addLayout(controls)
        self.theme = W.QComboBox()
        self.theme.addItems([theme_box.itemText(i) for i in range(theme_box.count())])
        self.theme.setCurrentText(theme_box.currentText())
        self.scope = W.QComboBox()
        self.scope.addItem('All workspaces','all')
        if self.mgr.tabs:
            for i in range(self.mgr.tabs.count()):
                self.scope.addItem(self.mgr.tabs.tabText(i),self.mgr.scope(i))
        self.enabled = W.QCheckBox('Custom background')
        self.path = W.QLineEdit(); self.path.setReadOnly(True)
        browse = W.QPushButton('Browse…'); browse.clicked.connect(self.browse)
        clear = W.QPushButton('Clear'); clear.clicked.connect(self.clear)
        reset = W.QPushButton('Inherit / reset'); reset.setToolTip('Remove the saved override for this theme and workspace.'); reset.clicked.connect(self.reset_override)
        self.mode = W.QComboBox(); self.mode.addItems(['Fill','Fit','Stretch','Tile'])
        self.opacity = self.slider(30,0,100)
        self.panels = self.slider(85,30,100)
        self.blur = self.slider(0,0,100)
        controls.addWidget(W.QLabel('Theme'),0,0); controls.addWidget(self.theme,0,1); controls.addWidget(W.QLabel('Workspace'),0,2); controls.addWidget(self.scope,0,3)
        controls.addWidget(self.enabled,1,0); controls.addWidget(self.path,1,1); controls.addWidget(browse,1,2); controls.addWidget(clear,1,3)
        controls.addWidget(W.QLabel('Image layout'),2,0); controls.addWidget(self.mode,2,1); controls.addWidget(W.QLabel('Image opacity'),2,2); controls.addWidget(self.opacity,2,3)
        controls.addWidget(W.QLabel('Panel opacity'),3,0); controls.addWidget(self.panels,3,1); controls.addWidget(W.QLabel('Soft focus'),3,2); controls.addWidget(self.blur,3,3)
        controls.addWidget(reset,4,3)
        outer.addWidget(self.error)
        self.sample = W.QWidget(); self.sample.setMinimumHeight(285); self.sample.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground,True)
        layout = W.QVBoxLayout(self.sample)
        tabs = W.QTabWidget(); layout.addWidget(tabs)
        panel = W.QWidget(); tabs.addTab(panel,'Images'); tabs.addTab(W.QLabel('Video workspace'),'Video'); tabs.addTab(W.QLabel('Sound workspace'),'Sound')
        panel_layout = W.QVBoxLayout(panel)
        scroll = W.QScrollArea(); scroll.setWidgetResizable(True); scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOn); panel_layout.addWidget(scroll)
        body = W.QWidget(); scroll.setWidget(body); box = W.QVBoxLayout(body)
        group = W.QGroupBox('Generation settings'); form = W.QFormLayout(group); box.addWidget(group)
        combo = W.QComboBox(); combo.addItems(['MiniMax H3','Qwen Image','Krea 2']); form.addRow('Checkpoint',combo)
        edit = W.QLineEdit('Sample prompt — select this text'); form.addRow('Prompt',edit)
        slider = self.slider(65,0,100); form.addRow('Strength',slider)
        check = W.QCheckBox('Enable preview'); check.setChecked(True); form.addRow(check)
        progress = W.QProgressBar(); progress.setValue(65); form.addRow('Queue',progress)
        row = W.QHBoxLayout(); row.addWidget(W.QPushButton('Add to queue')); disabled = W.QPushButton('Unavailable'); disabled.setEnabled(False); row.addWidget(disabled); box.addLayout(row)
        box.addWidget(W.QLabel('Status: ready • Example information')); box.addStretch(1)
        outer.addWidget(self.sample,1)
        outer.addWidget(W.QLabel('Preview only. Save stores backgrounds; use the existing Apply or Safe apply button to change the application theme.'))
        buttons = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Save|W.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.commit); buttons.rejected.connect(self.reject); outer.addWidget(buttons)
        self.timer = QtCore.QTimer(self); self.timer.setSingleShot(True); self.timer.timeout.connect(self.refresh)
        self.theme.currentIndexChanged.connect(self.switch); self.scope.currentIndexChanged.connect(self.switch)
        for signal in (self.enabled.toggled,self.mode.currentTextChanged,self.opacity.valueChanged,self.panels.valueChanged,self.blur.valueChanged): signal.connect(self.changed)
        self.switch()

    def slider(self,value,low,high):
        w = W.QSlider(QtCore.Qt.Orientation.Horizontal); w.setRange(low,high); w.setValue(value); w.setToolTip(str(value)+'%'); w.valueChanged.connect(lambda v,w=w:w.setToolTip(str(v)+'%')); return w

    def current(self):
        return dict(enabled=self.enabled.isChecked(),path=self.path.text(),mode=self.mode.currentText(),opacity=self.opacity.value(),panels=self.panels.value(),blur=self.blur.value())

    def stash(self):
        if self.key:
            self.data.setdefault(self.key[0],{})[self.key[1]] = self.current()

    def switch(self,*_):
        if self.loading:return
        self.key = (self.theme.currentText(),self.scope.currentData())
        opts = options(self.data,*self.key)
        self.loading = True
        try:
            self.enabled.setChecked(bool(opts['enabled'])); self.path.setText(str(opts['path'])); self.mode.setCurrentText(opts['mode']); self.opacity.setValue(int(opts['opacity'])); self.panels.setValue(int(opts['panels'])); self.blur.setValue(int(opts['blur']))
        finally: self.loading = False
        self.timer.start(50)

    def changed(self,*_):
        if not self.loading:
            self.stash(); self.timer.start(100)

    def browse(self):
        path,_ = W.QFileDialog.getOpenFileName(self,'Choose background',self.path.text(),'Images (*.png *.jpg *.jpeg *.webp *.bmp);;All files (*)')
        if path:
            self.path.setText(path); self.enabled.setChecked(True); self.changed()

    def clear(self):
        self.path.clear(); self.enabled.setChecked(False); self.changed()

    def reset_override(self):
        if self.key:
            self.data.get(self.key[0],{}).pop(self.key[1],None)
            self.switch()

    def refresh(self):
        opts = self.current()
        name = self.theme.currentText()
        if name not in self.theme_cache:
            try:
                self.theme_cache[name] = preview_theme(name)
            except Exception as exc:
                self.error.setText('Theme preview unavailable: '+str(exc)); return
        qss,pal = self.theme_cache[name]
        self.sample.setPalette(pal)
        self.error.clear()
        try:
            if opts['enabled'] and opts['path']:
                if opts['path'] != self.image_path:
                    self.image = read_image(opts['path']); self.image_path = opts['path']
                qss += wallpaper_qss(opts,self.sample.size(),pal,self.image)
        except (OSError,ValueError,TypeError) as exc:
            self.error.setText(str(exc))
        self.sample.setProperty('fvWallpaperRoot',bool(opts['enabled'] and opts['path'] and not self.error.text()))
        self.sample.setStyleSheet(qss)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,'timer'): self.timer.start(100)

    def commit(self):
        try:
            for scopes in self.data.values():
                for opts in scopes.values():
                    if opts.get('enabled') and not Path(opts.get('path','')).is_file():
                        raise ValueError('A background image is missing. Choose another image or disable that background.')
            save(self.data)
        except (OSError,ValueError) as exc:
            W.QMessageBox.warning(self,'Personalization',str(exc)); return
        self.mgr.reload(); self.accept()


def show_dialog(root, theme_box):
    PersonalizationDialog(root,theme_box).exec()
