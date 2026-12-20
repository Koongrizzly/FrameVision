"""One optional, static FrameVision wallpaper. No per-tab processing."""
from pathlib import Path
import hashlib
import json
from PySide6 import QtCore, QtGui, QtWidgets as W
from shiboken6 import isValid

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / 'presets' / 'setsave' / 'wallpaper.json'
LEGACY = PATH.with_name('personalization.json')
CACHE = PATH.parent / 'wallpaper_cache'
MARK = '\n/* fv_workspace_wallpaper */\n'
DEFAULT_OPACITY = 30
IMAGE_TIP = 'For uncropped results, use a landscape image matching the app window’s aspect ratio (for example 16:9). Other aspect ratios are cropped to fill.'


def load():
    # Keep the old studio settings intact so reverting the patch is possible.
    try:
        if PATH.exists():
            data = json.loads(PATH.read_text(encoding='utf-8'))
            return str(data.get('path') or '') if isinstance(data, dict) else ''
        data = json.loads(LEGACY.read_text(encoding='utf-8'))
        # Prefer the existing active theme's global wallpaper. If there are
        # several different older images, don't arbitrarily choose one.
        try:
            from helpers.framevision_app import config
            active = data.get(str(config.get('theme') or 'Auto'), {}).get('all', {})
            if active.get('enabled') and Path(active.get('path') or '').is_file():
                return str(active['path'])
        except (ImportError, AttributeError, TypeError):
            pass
        paths = {str(opts['path']) for scopes in data.values() if isinstance(scopes, dict)
                 for opts in scopes.values() if isinstance(opts, dict)
                 and opts.get('enabled') and opts.get('path') and Path(opts['path']).is_file()}
        return next(iter(paths)) if len(paths) == 1 else ''
    except (OSError, ValueError, TypeError, AttributeError):
        return ''


def load_opacity():
    try:
        data = json.loads(PATH.read_text(encoding='utf-8'))
        return max(0, min(100, int(data.get('opacity', DEFAULT_OPACITY))))
    except (OSError, ValueError, TypeError, AttributeError):
        return DEFAULT_OPACITY


def save(path, opacity=DEFAULT_OPACITY):
    PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PATH.with_suffix('.tmp')
    tmp.write_text(json.dumps({'path': path, 'opacity': opacity}, indent=2), encoding='utf-8')
    tmp.replace(PATH)


def wallpaper_file(path, size, palette, opacity=DEFAULT_OPACITY):
    """Prepare a blended image once; Qt stretches it on resize."""
    source = Path(path)
    stat = source.stat()
    w, h = max(1, size.width()), max(1, size.height())
    scale = min(1., 1600 / max(w, h))
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    bg = palette.color(QtGui.QPalette.ColorRole.Window)
    key = hashlib.sha256(repr(('static', str(source), stat.st_mtime_ns, w, h, bg.name(), opacity)).encode()).hexdigest()[:24]
    target = CACHE / ('wallpaper-opacity-' + key + '.png')
    if target.is_file():
        try:
            target.touch()
        except OSError:
            pass
        return target
    reader = QtGui.QImageReader(str(source))
    reader.setAutoTransform(True)
    sz = reader.size()
    if sz.isValid() and max(sz.width(), sz.height()) > 2048:
        sz.scale(2048, 2048, QtCore.Qt.AspectRatioMode.KeepAspectRatio)
        reader.setScaledSize(sz)
    image = reader.read()
    if image.isNull():
        raise ValueError(reader.errorString())
    image = image.scaled(w, h, QtCore.Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                         QtCore.Qt.TransformationMode.SmoothTransformation)
    canvas = QtGui.QImage(w, h, QtGui.QImage.Format.Format_RGB32)
    canvas.fill(bg)
    painter = QtGui.QPainter(canvas)
    painter.setOpacity(opacity / 100)
    painter.drawImage((w - image.width()) // 2, (h - image.height()) // 2, image)
    painter.end()
    CACHE.mkdir(parents=True, exist_ok=True)
    if not canvas.save(str(target), 'PNG'):
        raise OSError('Could not write wallpaper cache.')
    # Limit slider-generated variants without touching old studio cache files.
    try:
        variants = sorted(CACHE.glob('wallpaper-opacity-*.png'),
                          key=lambda f: f.stat().st_mtime_ns, reverse=True)
        for previous in variants[16:]:
            if previous != target:
                previous.unlink(missing_ok=True)
    except OSError:
        pass
    return target


def wallpaper_qss(path, palette, opacity=DEFAULT_OPACITY):
    panel = palette.color(QtGui.QPalette.ColorRole.Base)
    alpha = round(255 * (100 - opacity) / 100)
    panel_color = f'rgba({panel.red()},{panel.green()},{panel.blue()},{alpha})'
    # Structural layers stay clear so their opacity never stacks. Only the
    # actual panels / editor surfaces get the inverse of wallpaper opacity.
    # Preserve text, borders, hover/selection colors and actual video pixels.
    root = 'QWidget[fvWallpaperRoot="true"]'
    clear = (' .QWidget', ' .QFrame', ' QSplitter', ' QScrollArea',
             ' QScrollArea > QWidget#qt_scrollarea_viewport', ' QStackedWidget',
             ' QTabWidget::pane', ' QLabel')
    panels = (' QGroupBox', ' QLineEdit', ' QComboBox', ' QSpinBox',
              ' QDoubleSpinBox', ' QTextEdit', ' QPlainTextEdit',
              ' QTreeView', ' QListView', ' QTableView')
    clear_selectors = ', '.join(root + selector for selector in clear)
    panel_selectors = ', '.join(root + selector for selector in panels)
    item_selectors = ', '.join(root + selector for selector in
                               (' QTreeView', ' QListView', ' QTableView'))
    return f"""
{clear_selectors} {{ background-color: transparent; background-image: none; }}
{panel_selectors} {{ background-color: {panel_color}; background-image: none; }}
{item_selectors} {{ alternate-background-color: {panel_color}; }}
{root} QWidget[fvWallpaperScreen="true"], {root} QVideoWidget {{
    background-color: #000000; background-image: none;
}}
{root} {{ background: transparent; border-image: url("{path.as_posix()}") 0 0 0 0 stretch stretch; }}
"""


class WallpaperManager(QtCore.QObject):
    def __init__(self, root):
        super().__init__(root)
        self.root = root
        self.path = load()
        self.opacity = load_opacity()
        self._surface = None
        self._signature = None
        self._qss = ''
        self._prior_styled = False
        # A single startup callback. No event filters, timers on tab selection
        # or resize, automatic scanning of pages, or theme-dependent studio.
        self._startup = QtCore.QTimer(self)
        self._startup.setSingleShot(True)
        self._startup.timeout.connect(self.apply)
        if self.path:
            self._startup.start(2500)

    def surface(self):
        if isinstance(self.root, W.QMainWindow):
            central = self.root.centralWidget()
            if isinstance(central, W.QWidget) and isValid(central):
                return central
        return self.root

    def apply(self):
        if QtCore.QCoreApplication.closingDown() or not isValid(self.root):
            return
        surface = self.surface()
        if not isValid(surface):
            return
        old = surface.styleSheet()
        base = old.split(MARK, 1)[0]
        if not self.path or self.opacity == 0:
            if MARK in old:
                surface.setStyleSheet(base)
            if surface.property('fvWallpaperRoot'):
                surface.setProperty('fvWallpaperRoot', None)
                surface.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, self._prior_styled)
            self._signature = None
            self._qss = ''
            return
        palette = W.QApplication.instance().palette()
        bg = palette.color(QtGui.QPalette.ColorRole.Window).name()
        panel = palette.color(QtGui.QPalette.ColorRole.Base).name()
        try:
            signature = (self.path, Path(self.path).stat().st_mtime_ns, bg, panel, self.opacity)
            if self._signature != signature or self._surface is not surface:
                size = surface.size()
                if size.width() < 200 or size.height() < 200:
                    size = self.root.size()
                target = wallpaper_file(self.path, size, palette, self.opacity)
                self._qss = wallpaper_qss(target, palette, self.opacity)
                self._signature = signature
        except (OSError, ValueError, TypeError):
            return
        self._surface = surface
        # The main player uses root.video.label for its actual picture.
        # Mark this one known surface only; never walk or restyle its children.
        video = getattr(self.root, 'video', None)
        screen = getattr(video, 'label', None)
        if isinstance(screen, W.QWidget) and isValid(screen):
            if not screen.property('fvWallpaperScreen'):
                screen.setProperty('fvWallpaperScreen', True)
        if not surface.property('fvWallpaperRoot'):
            self._prior_styled = surface.testAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground)
            surface.setProperty('fvWallpaperRoot', True)
            surface.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        updated = base + MARK + self._qss
        if old != updated:
            surface.setStyleSheet(updated)

    def reload(self):
        # Called by the existing explicit theme-apply action, not navigation.
        self.path = load()
        self.opacity = load_opacity()
        # Allow the explicit theme change to finish repolishing first.
        self._startup.start(1200)

    def choose(self, path):
        # Decode the selected image before saving so bad files don't replace
        # an existing good wallpaper.
        reader = QtGui.QImageReader(path)
        if not reader.canRead():
            raise ValueError('This image could not be read.')
        surface = self.surface()
        wallpaper_file(path, surface.size(), W.QApplication.instance().palette(), self.opacity)
        save(path, self.opacity)
        self.path = path
        self._startup.stop()
        self.apply()

    def set_opacity(self, value):
        value = max(0, min(100, int(value)))
        if value == self.opacity:
            return
        save(self.path, value)
        self.opacity = value
        self._startup.stop()
        self.apply()

    def remove(self):
        save('', self.opacity)
        self.path = ''
        self._startup.stop()
        self.apply()


def install(root):
    mgr = getattr(root, '_fv_wallpaper_manager', None)
    if mgr is None:
        mgr = WallpaperManager(root)
        root._fv_wallpaper_manager = mgr
    return mgr


def show_dialog(root, _theme_box=None):
    """A single image picker, with a way to remove the current image."""
    mgr = install(root)
    dlg = W.QDialog(root)
    dlg.setWindowTitle('Wallpaper')
    dlg.setMinimumWidth(420)
    layout = W.QVBoxLayout(dlg)
    label = W.QLabel()
    label.setWordWrap(True)
    layout.addWidget(label)
    opacity_row = W.QHBoxLayout()
    opacity_label = W.QLabel('Wallpaper visibility')
    opacity = W.QSlider(QtCore.Qt.Orientation.Horizontal)
    opacity.setRange(0, 100)
    opacity.setValue(mgr.opacity)
    opacity.setTracking(False)
    opacity_value = W.QLabel(f'{mgr.opacity}%')
    opacity_tip = '0% restores the normal theme. 100% shows the full wallpaper with transparent panel backgrounds. The player screen stays opaque. Default: 30%. Applied after releasing the slider.'
    for widget in (opacity_label, opacity, opacity_value):
        widget.setToolTip(opacity_tip)
    opacity_row.addWidget(opacity_label)
    opacity_row.addWidget(opacity, 1)
    opacity_row.addWidget(opacity_value)
    layout.addLayout(opacity_row)
    row = W.QHBoxLayout()
    choose = W.QPushButton('Choose image…')
    choose.setToolTip(IMAGE_TIP)
    remove = W.QPushButton('Remove wallpaper')
    close = W.QPushButton('Close')
    row.addWidget(choose)
    row.addWidget(remove)
    row.addStretch(1)
    row.addWidget(close)
    layout.addLayout(row)

    def refresh():
        label.setText(Path(mgr.path).name if mgr.path else 'No wallpaper selected')
        label.setToolTip((mgr.path + '\n\n' if mgr.path else '') + IMAGE_TIP)
        remove.setEnabled(bool(mgr.path))
        opacity.setEnabled(bool(mgr.path))

    # Coalesce keyboard adjustments too; never rebuild while dragging.
    pending = QtCore.QTimer(dlg)
    pending.setSingleShot(True)

    def commit_opacity():
        pending.stop()
        try:
            mgr.set_opacity(opacity.value())
        except OSError as exc:
            W.QMessageBox.warning(dlg, 'Wallpaper', str(exc))
            opacity.blockSignals(True)
            opacity.setValue(mgr.opacity)
            opacity.blockSignals(False)
            opacity_value.setText(f'{mgr.opacity}%')

    def queued_opacity(value):
        opacity_value.setText(f'{value}%')
        pending.start(300)

    opacity.sliderMoved.connect(lambda value: opacity_value.setText(f'{value}%'))
    opacity.valueChanged.connect(queued_opacity)
    pending.timeout.connect(commit_opacity)

    def browse():
        if pending.isActive():
            commit_opacity()
        folder = str(Path(mgr.path).parent) if mgr.path else ''
        path, _ = W.QFileDialog.getOpenFileName(dlg, 'Choose wallpaper', folder,
                                              'Images (*.png *.jpg *.jpeg *.webp *.bmp);;All files (*)')
        if path:
            try:
                mgr.choose(path)
                refresh()
            except (OSError, ValueError) as exc:
                W.QMessageBox.warning(dlg, 'Wallpaper', str(exc))

    def clear():
        pending.stop()
        try:
            mgr.remove()
            opacity.blockSignals(True)
            opacity.setValue(mgr.opacity)
            opacity.blockSignals(False)
            opacity_value.setText(f'{mgr.opacity}%')
            refresh()
        except OSError as exc:
            W.QMessageBox.warning(dlg, 'Wallpaper', str(exc))

    choose.clicked.connect(browse)
    remove.clicked.connect(clear)
    close.clicked.connect(dlg.accept)
    refresh()
    dlg.exec()
    if pending.isActive():
        commit_opacity()
