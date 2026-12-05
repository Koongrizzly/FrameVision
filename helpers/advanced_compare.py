# helpers/advanced_compare.py
"""FrameVision Advanced Compare — independent, reusable PySide6 comparison window.

Integration: from helpers.advanced_compare import open_compare
             open_compare(parent, original_path, edited_path)
Standalone (with FrameVision's Python): python helpers/advanced_compare.py [A B]
No new dependencies, no QSettings, no changes to the main player.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault('QT_MEDIA_BACKEND', 'ffmpeg')
from PySide6.QtCore import Qt, QPointF, QRectF, QTimer, QUrl, Signal, QSignalBlocker
from PySide6.QtGui import QColor, QImage, QImageReader, QPainter, QPen, QKeySequence, QShortcut, QPainterPath
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput, QVideoSink, QVideoFrame, QMediaMetaData
from PySide6.QtWidgets import (QApplication, QDialog, QWidget, QLabel, QPushButton,
    QLineEdit, QComboBox, QCheckBox, QSpinBox, QSlider, QVBoxLayout, QHBoxLayout,
    QGridLayout, QFileDialog, QScrollArea, QSizePolicy, QMessageBox)

ROOT = Path(__file__).resolve().parent
if ROOT.name.lower() == 'helpers':
    ROOT = ROOT.parent
SETTINGS = ROOT / 'presets' / 'setsave' / 'advanced_compare.json'
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff', '.gif', '.avif', '.heic', '.heif', '.jxl'}
VIDEO_EXTS = {'.mp4', '.mkv', '.mov', '.webm', '.avi', '.m4v', '.mpg', '.mpeg', '.wmv', '.ts', '.m2ts', '.flv', '.ogv'}
MEDIA_FILTER = 'Media (' + ' '.join('*' + e for e in sorted(IMAGE_EXTS | VIDEO_EXTS)) + ');;All files (*)'
IMAGE_BUDGET = 1024 * 1024 * 1024  # default estimated decoded pair, not process RSS
VIDEO_FRAME_BUDGET = 256 * 1024 * 1024
MAX_PAIR_BUDGET = 8 * 1024 * 1024 * 1024
MAX_IMAGE_EDGE = 16384

def log_compare(message):
    try:
        path = ROOT / "logs" / "advanced_compare.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > 2 * 1024 * 1024:
            os.replace(path, path.with_suffix(".log.old"))
        with path.open("a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S") + " " + str(message) + "\n")
    except OSError:
        pass

def image_identity(path):
    if not path:
        return None
    try:
        st = os.stat(path)
        return (os.path.normcase(path), st.st_size, st.st_mtime_ns)
    except OSError:
        return None


def decode_images(paths, budget=IMAGE_BUDGET, cached=(), approved=False):
    """Worker-only preflight and decode. Cache is limited to the previous displayed pair."""
    images = [QImage(), QImage()]
    errors = []
    readers = [None, None]
    estimates = [0, 0]
    keys = [image_identity(path) for path in paths]
    for i, path in enumerate(paths):
        if not path:
            continue
        if keys[i] is None:
            errors.append(f'{chr(65+i)}: file is unavailable.')
            continue
        hit = next((im for key, im in cached if key == keys[i] and not im.isNull()), None)
        if hit is not None:
            w, h = hit.width(), hit.height()
            estimates[i] = max(w*h*8, hit.sizeInBytes())
            images[i] = hit
        else:
            reader = QImageReader(path)
            reader.setAutoTransform(True)
            size = reader.size()
            w, h = size.width(), size.height()
            estimates[i] = w*h*8
            readers[i] = reader
        if min(w,h) <= 0 or max(w,h) > MAX_IMAGE_EDGE:
            errors.append(f'{chr(65+i)}: unsupported dimensions ({w} × {h}).')
            readers[i] = None
            images[i] = QImage()
            estimates[i] = 0
    total = sum(estimates)
    if total > MAX_PAIR_BUDGET:
        return [QImage(), QImage()], ['Image pair exceeds the 8 GiB absolute safety ceiling.'], keys, 0
    if total > budget and not approved:
        return [QImage(), QImage()], errors, keys, total
    for i, reader in enumerate(readers):
        if reader is None:
            continue
        image = reader.read()
        if image.isNull():
            errors.append(f'{chr(65+i)}: {reader.errorString()}')
            continue
        if image_identity(paths[i]) != keys[i]:
            errors.append(f'{chr(65+i)}: file changed during decoding; reopen it.')
            continue
        actual = max(estimates[i], image.sizeInBytes())
        total += actual - estimates[i]
        if total > MAX_PAIR_BUDGET:
            errors.append(f'{chr(65+i)}: decoded image exceeds safety ceiling.')
            continue
        if total > budget and not approved:
            return [QImage(), QImage()], errors, keys, total
        images[i] = image
    return images, errors, keys, 0


MODES = [('Vertical wipe', 'vertical'), ('Horizontal wipe', 'horizontal'),
         ('Side by side', 'side'), ('Overlay / blend', 'blend'),
         ('Difference', 'difference'), ('Blink A/B', 'blink'),
         ('Original only', 'a'), ('Edited only', 'b'),
         ('Checkerboard', 'checker'), ('Magnifying lens', 'lens')]


def media_kind(path):
    ext = Path(path).suffix.lower()
    if ext in VIDEO_EXTS:
        return 'video'
    if ext in IMAGE_EXTS:
        return 'image'
    return None


def time_text(ms):
    ms = max(0, int(ms))
    secs, fraction = divmod(ms, 1000)
    minutes, seconds = divmod(secs, 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours:02}:{minutes:02}:{seconds:02}.{fraction:03}' if hours else f'{minutes:02}:{seconds:02}.{fraction:03}'


def common_range(duration_a, duration_b, offset):
    """A-time overlap; B time = A time + offset, all in ms."""
    return max(0, -offset), min(duration_a, duration_b - offset)


def drift_rate(base, delta):
    """Small rate trim; never clamp a user-selected 0.25x/2x rate to ~1x."""
    if delta > 55:
        return max(0.25, base * 0.985)
    if delta < -55:
        return min(2.0, base * 1.015)
    return base


def read_settings():
    try:
        value = json.loads(SETTINGS.read_text(encoding='utf-8'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(value):
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    temp = SETTINGS.with_suffix('.json.tmp')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(temp, SETTINGS)


class CompareCanvas(QWidget):
    wipeChanged = Signal(int)
    zoomChanged = Signal(float)
    dropped = Signal(object, int)
    fullscreenRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.images = [QImage(), QImage()]
        self._layers = {}
        self._layer_keys = {}
        self._previews = {}
        self.preview_limit = None
        self.mode = 'vertical'
        self.alignment = 'fit'
        self.reference = 1
        self.wipe = 500
        self.zoom = 1.0
        self.pan = QPointF(0, 0)  # normalized relative to shared canvas dimensions
        self.pixel_mode = False
        self.smooth = True
        self.labels = True
        self.blink_b = False
        self._drag = None
        self.lens_pos = None
        self.lens_radius = 100
        self.lens_zoom = 2
        self.tile = 96
        self.navigator = False
        self.b_shift = QPointF()
        self.b_scale = 1.0
        self._nav_cache = None
        self._last = QPointF()
        self._drag_cell = 0
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def set_pair(self, a, b):
        old_keys = {im.cacheKey() for im in (a, b) if not im.isNull()}
        self._previews = {k: v for k, v in self._previews.items() if k[0] in old_keys}
        changed = any(old.cacheKey() != new.cacheKey() for old, new in zip(self.images, (a, b)))
        self.images = [a, b]
        if a.isNull() and b.isNull():
            self.release_render_cache()
        if changed:
            self.update()

    def release_render_cache(self):
        self._layers.clear()
        self._layer_keys.clear()
        self._previews.clear()
        self._nav_cache = None

    def _preview_image(self, image, target):
        # Native frames remain available for paused inspection and zoom. This
        # reduces painter sampling cost, not decoder or frame conversion cost.
        if self.mode == "lens" or self.preview_limit is None or self.pixel_mode or self.zoom > 1.01 or not self.smooth:
            return image
        if self.preview_limit == 'auto':
            dpr = max(1.0, self.devicePixelRatioF())
            limit = max(360, min(1080, math.ceil(target.height()*dpr/180)*180))
        else:
            limit = int(self.preview_limit)
        if image.height() <= limit:
            return image
        width = max(1, round(image.width()*limit/image.height()))
        key = (image.cacheKey(), width, limit)
        if key not in self._previews:
            if len(self._previews) >= 2:
                self._previews.clear()
            preview = image.scaled(width, limit, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            if preview.isNull():
                return image
            self._previews[key] = preview
        return self._previews[key]

    def reset_view(self):
        self.zoom = 1.0
        self.pan = QPointF()
        self.pixel_mode = False
        self.zoomChanged.emit(self.zoom)
        self.update()

    def set_wipe(self, value):
        self.wipe = max(0, min(1000, int(value)))
        self.update()

    def _ref_size(self):
        for i in (self.reference, 1 - self.reference):
            img = self.images[i]
            if not img.isNull():
                return img.width(), img.height()
        return 16, 9

    def _cells(self):
        r = QRectF(self.rect())
        if self.mode == 'side':
            w = max(1.0, (r.width() - 2) / 2)
            return [QRectF(r.x(), r.y(), w, r.height()),
                    QRectF(r.x() + w + 2, r.y(), w, r.height())]
        return [r, r]

    def _base(self, cell):
        w, h = self._ref_size()
        scale = min(cell.width() / w, cell.height() / h)
        if self.pixel_mode:
            # Physical screen pixels, rather than Qt's logical HiDPI units.
            scale = 1 / max(1.0, self.devicePixelRatioF())
        return w * scale, h * scale

    def _target(self, cell):
        w, h = self._base(cell)
        w, h = w * self.zoom, h * self.zoom
        center = cell.center() + QPointF(self.pan.x() * w, self.pan.y() * h)
        return QRectF(center.x() - w / 2, center.y() - h / 2, w, h)

    def _set_zoom(self, value, anchor=None, cell_index=0):
        value = min(32.0, max(0.125, float(value)))
        cell = self._cells()[cell_index]
        anchor = anchor if anchor is not None else cell.center()
        old = self._target(cell)
        nx = (anchor.x() - old.center().x()) / max(1, old.width())
        ny = (anchor.y() - old.center().y()) / max(1, old.height())
        self.zoom = value
        new = self._target(cell)
        self.pan = QPointF((anchor.x() - cell.center().x()) / max(1, new.width()) - nx,
                           (anchor.y() - cell.center().y()) / max(1, new.height()) - ny)
        self.zoomChanged.emit(self.zoom)
        self.update()

    def pixel_scale(self):
        self.pixel_mode = True
        self.zoom = 1.0
        self.pan = QPointF()
        self.zoomChanged.emit(self.zoom)
        self.update()

    def _draw_source(self, painter, image, cell, target):
        painter.save()
        painter.setClipRect(cell, Qt.ClipOperation.IntersectClip)
        painter.fillRect(cell, QColor('#111317'))
        if not image.isNull():
            sw, sh = image.width(), image.height()
            src = QRectF(0, 0, sw, sh)
            dst = QRectF(target)
            if image is self.images[1]:
                dst = QRectF(target.center().x() - target.width()*self.b_scale/2 + self.b_shift.x()*target.width(),
                             target.center().y() - target.height()*self.b_scale/2 + self.b_shift.y()*target.height(),
                             target.width()*self.b_scale, target.height()*self.b_scale)
            if self.alignment == 'fit':
                s = min(dst.width() / sw, dst.height() / sh)
                w, h = sw * s, sh * s
                dst = QRectF(dst.center().x() - w / 2, dst.center().y() - h / 2, w, h)
            elif self.alignment == 'fill':
                aspect = dst.width() / max(1e-6, dst.height())
                if sw / sh > aspect:
                    w = sh * aspect
                    src = QRectF((sw - w) / 2, 0, w, sh)
                else:
                    h = sw / aspect
                    src = QRectF(0, (sh - h) / 2, sw, h)
            # Explicit clipping to the shared media rectangle, not arbitrary viewport aspect.
            painter.setClipRect(target, Qt.ClipOperation.IntersectClip)
            preview = self._preview_image(image, target)
            if preview is not image:
                sx, sy = preview.width()/sw, preview.height()/sh
                src = QRectF(src.x()*sx, src.y()*sy, src.width()*sx, src.height()*sy)
            painter.drawImage(dst, preview, src)
        painter.restore()

    def _tag(self, p, cell, text, right=False):
        fm = p.fontMetrics()
        w = fm.horizontalAdvance(text) + 22
        h = fm.height() + 12
        x = cell.right() - w - 12 if right else cell.left() + 12
        box = QRectF(x, cell.top() + 12, w, h)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 175))
        p.drawRoundedRect(box, 5, 5)
        p.setPen(QColor('white'))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def _divider(self, p, cell):
        vertical = self.mode == 'vertical'
        x = cell.left() + cell.width() * self.wipe / 1000
        y = cell.top() + cell.height() * self.wipe / 1000
        if vertical:
            a, b, center = QPointF(x, cell.top()), QPointF(x, cell.bottom()), QPointF(x, cell.center().y())
        else:
            a, b, center = QPointF(cell.left(), y), QPointF(cell.right(), y), QPointF(cell.center().x(), y)
        p.setPen(QPen(QColor(0, 0, 0, 180), 4))
        p.drawLine(a, b)
        p.setPen(QPen(QColor('white'), 2))
        p.drawLine(a, b)
        # Keep the handle visible even at an endpoint.
        center.setX(max(cell.left() + 15, min(cell.right() - 15, center.x())))
        center.setY(max(cell.top() + 15, min(cell.bottom() - 15, center.y())))
        p.setBrush(QColor('#20262e'))
        p.drawEllipse(center, 15, 15)
        p.drawText(QRectF(center.x() - 15, center.y() - 15, 30, 30),
                   Qt.AlignmentFlag.AlignCenter, '↔' if vertical else '↕')

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            p.fillRect(self.rect(), QColor('#111317'))
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.smooth)
            a, b = self.images
            cells = self._cells()
            cell = cells[0]
            if a.isNull() and b.isNull():
                p.setPen(QColor('#d2d7df'))
                p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                           'Drop two images or videos here\n—or open Original and Edited above—')
                return
            if a.isNull() or b.isNull():
                i = 1 if a.isNull() else 0
                r = QRectF(self.rect())
                self._draw_source(p, self.images[i], r, self._target(r))
                if self.labels:
                    self._tag(p, r, 'B · Edited' if i else 'A · Original')
                return
            target = self._target(cell)
            draw = self._draw_source
            mode = self.mode
            if mode == 'side':
                for i, c in enumerate(cells):
                    draw(p, self.images[i], c, self._target(c))
            elif mode in ('vertical', 'horizontal'):
                p.save()
                if mode == 'vertical':
                    clip = QRectF(cell.left(), cell.top(), cell.width() * self.wipe / 1000, cell.height())
                else:
                    clip = QRectF(cell.left(), cell.top(), cell.width(), cell.height() * self.wipe / 1000)
                other = (QRectF(clip.right(), cell.top(), cell.width()-clip.width(), cell.height())
                         if mode == 'vertical' else QRectF(cell.left(), clip.bottom(), cell.width(), cell.height()-clip.height()))
                p.setClipRect(other, Qt.ClipOperation.IntersectClip)
                draw(p, b, cell, target)
                p.restore()
                p.save()
                p.setClipRect(clip, Qt.ClipOperation.IntersectClip)
                draw(p, a, cell, target)
                p.restore()
                self._divider(p, cell)
            elif mode == 'checker':
                draw(p, a, cell, target)
                path = QPainterPath()
                for y in range(0, self.height(), self.tile):
                    for x in range(0, self.width(), self.tile):
                        if (x//self.tile + y//self.tile) % 2:
                            path.addRect(QRectF(x, y, self.tile, self.tile))
                p.save()
                p.setClipPath(path, Qt.ClipOperation.IntersectClip)
                draw(p, b, cell, target)
                p.restore()
            elif mode == 'lens':
                draw(p, a, cell, target)
                pos = self.lens_pos if self.lens_pos is not None else cell.center()
                radius = self.lens_radius
                path = QPainterPath()
                path.addEllipse(pos, radius, radius)
                p.save()
                p.setClipPath(path, Qt.ClipOperation.IntersectClip)
                z = self.lens_zoom
                enlarged = QRectF(pos.x() + (target.x()-pos.x())*z,
                                  pos.y() + (target.y()-pos.y())*z,
                                  target.width()*z, target.height()*z)
                draw(p, b, cell, enlarged)
                p.restore()
                p.setPen(QPen(QColor('white'), 2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(pos, radius, radius)
            elif mode == 'blend':
                draw(p, a, cell, target)
                # Render B into one opaque surface, then blend once (not twice over its background).
                layer = self._layer(b, cell, target, "b")
                if layer.isNull():
                    self._tag(p, cell, "Preview too large for blend")
                    return
                p.setOpacity(self.wipe / 1000)
                p.drawImage(cell, layer)
                p.setOpacity(1)
            elif mode == 'difference':
                # Absolute RGB difference after display alignment/resampling; not a source metric.
                key = (self._render_key(a, cell, target), self._render_key(b, cell, target))
                first = self._layers.get('diff', QImage())
                if self._layer_keys.get('diff') != key or first.isNull():
                    # Reuse A's output surface and B's aligned surface. The
                    # result is cached until the frames or geometry change.
                    first = self._layer(a, cell, target, 'diff', force=True)
                    second = self._layer(b, cell, target, 'b')
                    if first.isNull() or second.isNull():
                        draw(p, a, cell, target)
                        self._tag(p, cell, "Preview too large for difference")
                        return
                    q = QPainter(first)
                    try:
                        q.setCompositionMode(QPainter.CompositionMode.CompositionMode_Difference)
                        q.drawImage(0, 0, second)
                    finally:
                        q.end()
                    self._layer_keys['diff'] = key
                p.drawImage(cell, first)
            else:
                i = int(mode == 'b' or (mode == 'blink' and self.blink_b))
                draw(p, self.images[i], cell, target)
            if self.labels:
                if mode in ('vertical', 'side'):
                    self._tag(p, cells[0], 'A · Original')
                    self._tag(p, cells[1], 'B · Edited', True)
                elif mode == 'horizontal':
                    self._tag(p, cell, 'A · Top / B · Bottom')
                elif mode in ('a', 'b', 'blink'):
                    self._tag(p, cell, 'B · Edited' if (mode == 'b' or (mode == 'blink' and self.blink_b)) else 'A · Original')
                elif mode in ('checker', 'lens'):
                    self._tag(p, cell, 'A/B checkerboard' if mode == 'checker' else f'A / B lens ×{self.lens_zoom}')
                else:
                    self._tag(p, cell, 'RGB difference' if mode == 'difference' else f'B opacity {self.wipe / 10:.0f}%')
            if self.navigator and (self.zoom > 1.01 or self.pixel_mode):
                self._draw_navigator(p, cells[0])
        finally:
            p.end()

    def _draw_navigator(self, p, cell):
        img = self.images[self.reference]
        if img.isNull():
            img = self.images[1-self.reference]
        if img.isNull():
            return
        # Small thumbnail, cached only for the current source frame.
        key = img.cacheKey()
        if self._nav_cache is None or self._nav_cache[0] != key:
            self._nav_cache = (key, img.scaled(150, 100, Qt.AspectRatioMode.KeepAspectRatio,
                                              Qt.TransformationMode.FastTransformation))
        thumb = self._nav_cache[1]
        r = QRectF(cell.right()-thumb.width()-12, cell.bottom()-thumb.height()-12, thumb.width(), thumb.height())
        p.drawImage(r, thumb)
        t = self._target(cell)
        v = t.intersected(cell)
        if not v.isEmpty():
            box = QRectF(r.x()+(v.x()-t.x())/t.width()*r.width(), r.y()+(v.y()-t.y())/t.height()*r.height(),
                         v.width()/t.width()*r.width(), v.height()/t.height()*r.height())
            p.setPen(QPen(QColor('#ffdf70'), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(box)
        p.setPen(QPen(QColor('white'), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(r)

    def _render_key(self, img, cell, target):
        return (img.cacheKey(), cell.x(), cell.y(), cell.width(), cell.height(),
                target.x(), target.y(), target.width(), target.height(),
                self.alignment, self.smooth, self.preview_limit, self.pixel_mode,
                self.zoom, self.devicePixelRatioF(), self.b_shift.x(), self.b_shift.y(), self.b_scale)

    def _layer(self, img, cell, target, slot, force=False):
        w, h = max(1, math.ceil(cell.width())), max(1, math.ceil(cell.height()))
        if w * h * 4 > 128 * 1024 * 1024:
            return QImage()
        key = self._render_key(img, cell, target)
        layer = self._layers.get(slot)
        if layer is None or layer.width() != w or layer.height() != h:
            layer = QImage(w, h, QImage.Format.Format_RGB32)
            self._layers[slot] = layer
            self._layer_keys.pop(slot, None)
        if layer.isNull():
            return layer
        if not force and self._layer_keys.get(slot) == key:
            return layer
        q = QPainter(layer)
        try:
            q.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.smooth)
            q.translate(-cell.topLeft())
            self._draw_source(q, img, cell, target)
        finally:
            q.end()
        self._layer_keys[slot] = key
        return layer

    def _cell_index(self, pos):
        return int(self.mode == 'side' and pos.x() >= self.width() / 2)

    def wheelEvent(self, e):
        delta = e.angleDelta().y()
        if delta:
            self._set_zoom(self.zoom * (1.2 ** (delta / 120)), e.position(), self._cell_index(e.position()))
        e.accept()

    def _near_divider(self, pos):
        if self.mode == 'vertical':
            return abs(pos.x() - self.width() * self.wipe / 1000) <= 23
        if self.mode == 'horizontal':
            return abs(pos.y() - self.height() * self.wipe / 1000) <= 23
        return False

    def _move_wipe(self, pos):
        f = pos.x() / max(1, self.width()) if self.mode == 'vertical' else pos.y() / max(1, self.height())
        self.set_wipe(round(f * 1000))
        self.wipeChanged.emit(self.wipe)

    def mousePressEvent(self, e):
        if e.button() not in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            return
        self._last = e.position()
        self._drag_cell = self._cell_index(self._last)
        self._drag = 'wipe' if e.button() == Qt.MouseButton.LeftButton and self._near_divider(self._last) else 'pan'
        self.setCursor(Qt.CursorShape.ClosedHandCursor if self._drag == 'pan' else
                       (Qt.CursorShape.SplitHCursor if self.mode == 'vertical' else Qt.CursorShape.SplitVCursor))
        e.accept()

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self.mode == 'lens':
            self.lens_pos = pos
            self.update()
        if self._drag == 'wipe':
            self._move_wipe(pos)
        elif self._drag == 'pan':
            r = self._target(self._cells()[self._drag_cell])
            d = pos - self._last
            self.pan += QPointF(d.x() / max(1, r.width()), d.y() / max(1, r.height()))
            self.update()
        else:
            cursor = (Qt.CursorShape.SplitHCursor if self.mode == 'vertical' else Qt.CursorShape.SplitVCursor) if self._near_divider(pos) else Qt.CursorShape.OpenHandCursor
            self.setCursor(cursor)
        self._last = pos

    def mouseReleaseEvent(self, e):
        self._drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.fullscreenRequested.emit()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and any(u.isLocalFile() for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.dropped.emit(paths, int(e.position().x() >= self.width() / 2))
            e.acceptProposedAction()


class AdvancedCompareDialog(QWidget):
    """Modeless comparison window. Two decoders are reused until the owner exits."""
    def __init__(self, parent=None, *, embedded=False, fullscreen_callback=None):
        super().__init__(parent, Qt.WindowType.Widget if embedded else Qt.WindowType.Window)
        self._embedded = embedded
        self._fullscreen_callback = fullscreen_callback
        for prop in ("_fv_own_settings", "_fv_skip_snapshot", "_fv_skip_restore"):
            self.setProperty(prop, True)
        self.setWindowTitle('FrameVision • Advanced Compare')
        self.resize(1250, 820)
        self.settings = read_settings()
        self.paths = ['', '']
        self.kind = None
        self._session = 0
        self._slots = []
        self._players = []
        self._sinks = []
        self._audio = []
        self._images = [QImage(), QImage()]
        self._pending = [None, None]
        self._frame_lock = threading.Lock()
        self._mailbox = [None, None]
        self._frame_serial = [0, 0]
        self._presented_serial = [0, 0]
        self._seek_serial = [0, 0]
        self._seek_deadline = 0.0
        self._seek_issued = False
        self._preview_deferred = False
        self._hidden_seek = None
        self._image_executor = None
        self._image_future = None
        self._image_request = None
        self._image_keys = [None, None]
        self._pts = [None, None]
        self._loaded = [False, False]
        self._durations = [0, 0]
        self._fps = [0.0, 0.0]
        self._sizes = [None, None]
        self._range = (0, 0)
        self._ready = False
        self._warming = False
        self._playing = False
        self._resume_after_seek = False
        self._scrub_resume = False
        self._seeking = False
        self._seek_pos = 0
        self._last_hard = 0.0
        self._last_present = 0.0
        self._last_a_frame = 0.0
        self._last_info = 0.0
        self._last_rate = None
        self._offset = 0
        self._full = False
        self._closing = False
        self._ending = False
        self._failed = False
        self._was_maximized = True
        self._build_ui()
        self._load_timer = self._timer(250, self._start_pair, True)
        self._present_timer = self._timer(0, self._present, True)
        self._sync_timer = self._timer(120, self._sync_tick)
        self._seek_timer = self._timer(60, self._finish_seek, True)
        self._frame_timer = self._timer(16, self._poll_frames)
        self._frame_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._image_timer = self._timer(50, self._poll_images)
        self._load_timeout = self._timer(30000, self._timed_out, True)
        self._warm_timer = self._timer(5000, self._finish_warmup, True)
        self._blink_timer = self._timer(500, self._blink)
        self._defer_timer = self._timer(0, self._run_deferred, True)
        self._deferred = []
        self._save_timer = self._timer(500, self._save, True)
        self._restore_settings()
        self._setup_usability()
        self._set_controls()
        self._shortcuts()
        if not self._embedded:
            escape = QShortcut(QKeySequence("Escape"), self)
            escape.activated.connect(self.reject)
        QApplication.instance().aboutToQuit.connect(self._shutdown)

    def _timer(self, interval, callback, single=False):
        timer = QTimer(self)
        timer.setSingleShot(single)
        timer.setInterval(interval)
        timer.timeout.connect(callback)
        return timer

    def _defer(self, callback):
        self._deferred.append((self._session, callback))
        if not self._defer_timer.isActive():
            self._defer_timer.start()

    def _run_deferred(self):
        pending, self._deferred = self._deferred, []
        for session, callback in pending:
            if session == self._session and not self._closing:
                callback()

    def _button(self, text, fn, layout, tip=''):
        b = QPushButton(text)
        b.setAutoDefault(False)
        b.setDefault(False)
        if tip:
            b.setToolTip(tip)
        b.clicked.connect(fn)
        layout.addWidget(b)
        return b

    def _combo(self, row, label, values, callback):
        row.addWidget(QLabel(label))
        c = QComboBox()
        for text, value in values:
            c.addItem(text, value)
        c.currentIndexChanged.connect(callback)
        row.addWidget(c)
        return c

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        if self._embedded:
            self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
            self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        outer.addWidget(self.scroll)
        content = QWidget()
        self.scroll.setWidget(content)
        root = QVBoxLayout(content)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)
        self.sources = QWidget()
        source_root = QVBoxLayout(self.sources)
        source_root.setContentsMargins(0, 0, 0, 0)
        grid = QGridLayout()
        self.edits, self.info = [], []
        for i, title in enumerate(('A · Original', 'B · Edited')):
            grid.addWidget(QLabel(title), i * 2, 0)
            edit = QLineEdit()
            edit.setReadOnly(True)
            edit.setPlaceholderText('Choose an image or video…')
            self.edits.append(edit)
            grid.addWidget(edit, i * 2, 1)
            button = QPushButton('Browse…')
            button.setAutoDefault(False)
            button.clicked.connect(lambda checked=False, index=i: self._browse(index))
            grid.addWidget(button, i * 2, 2)
            label = QLabel('—')
            label.setWordWrap(True)
            self.info.append(label)
            grid.addWidget(label, i * 2 + 1, 1, 1, 2)
        grid.setColumnStretch(1, 1)
        source_root.addLayout(grid)
        source_actions = QHBoxLayout()
        self._button('Open pair…', self._browse_pair, source_actions)
        self._button('Swap A/B', self._swap, source_actions)
        self._button('Clear', self.clear, source_actions)
        source_actions.addStretch(1)
        source_root.addLayout(source_actions)
        budget_row = QHBoxLayout()
        self.image_budget = self._combo(budget_row, 'Image budget', [(f'{n} MiB', n) for n in (512, 1024, 2048, 4096)], lambda *_: None)
        self.image_budget.setCurrentIndex(1)
        self.image_budget.setToolTip('Estimated combined decoded still-image memory. Larger pairs require confirmation; native resolution is retained. Not a total RAM limit.')
        budget_row.addStretch(1)
        source_root.addLayout(budget_row)
        root.addWidget(self.sources)

        self.canvas = CompareCanvas()
        self.canvas.wipeChanged.connect(self._canvas_wipe)
        self.canvas.zoomChanged.connect(self._zoom_changed)
        self.canvas.dropped.connect(self._drop)
        self.canvas.fullscreenRequested.connect(self.toggle_fullscreen)
        row = QHBoxLayout()
        self.mode = self._combo(row, 'Compare', MODES, self._mode_changed)
        self.alignment = self._combo(row, 'Align', [('Fit', 'fit'), ('Fill / crop', 'fill'), ('Stretch', 'stretch')], self._view_changed)
        self.ref = self._combo(row, 'Reference', [('Edited (B)', 1), ('Original (A)', 0)], self._view_changed)
        row.addStretch(1)
        self._button('Snapshot…', self._snapshot, row)
        self.full_button = self._button('Fullscreen', self.toggle_fullscreen, row, 'F11 or double-click canvas; Esc exits')
        root.addLayout(row)
        row = QHBoxLayout()
        self.wipe_label = QLabel('Wipe')
        row.addWidget(self.wipe_label)
        self.wipe = QSlider(Qt.Orientation.Horizontal)
        self.wipe.setRange(0, 1000)
        self.wipe.setValue(500)
        self.wipe.valueChanged.connect(self.canvas.set_wipe)
        row.addWidget(self.wipe, 1)
        self._button('50/50', lambda: self.wipe.setValue(500), row)
        self._button('−', lambda: self.canvas._set_zoom(self.canvas.zoom / 1.25), row)
        self.zoom_label = QLabel('Fit ×1.00')
        self.zoom_label.setMinimumWidth(85)
        row.addWidget(self.zoom_label)
        self._button('+', lambda: self.canvas._set_zoom(self.canvas.zoom * 1.25), row)
        self._button('Fit', self.canvas.reset_view, row, 'Reset zoom and pan')
        self._button('1:1', self.canvas.pixel_scale, row, 'One reference-image pixel per physical display pixel')
        self.smooth = QCheckBox('Smooth')
        self.smooth.setChecked(True)
        self.smooth.toggled.connect(self._view_changed)
        row.addWidget(self.smooth)
        self.labels = QCheckBox('Labels')
        self.labels.setChecked(True)
        self.labels.toggled.connect(self._view_changed)
        row.addWidget(self.labels)
        root.addLayout(row)
        row = QHBoxLayout()
        self.inspect_button = self._button('Inspection options', self._toggle_inspection, row, 'Show or hide alignment, lens, checkerboard and navigator controls.')
        self.keep_view = QCheckBox('Keep view')
        row.addWidget(self.keep_view)
        row.addStretch(1)
        self._button('Help', self._help, row, 'Mouse gestures, keyboard shortcuts and mode explanations.')
        root.addLayout(row)
        self.inspection = QWidget()
        il = QVBoxLayout(self.inspection)
        il.setContentsMargins(0,0,0,0)
        ir = QHBoxLayout()
        self.navigator = QCheckBox('Navigator')
        ir.addWidget(self.navigator)
        self.lens_radius = self._spin(ir, 'Lens radius', 40, 250, 100, ' px')
        self.lens_zoom = self._spin(ir, 'Lens zoom', 1, 8, 2, '×')
        self.tile = self._spin(ir, 'Tile', 32, 256, 96, ' px')
        il.addLayout(ir)
        ir = QHBoxLayout()
        self.b_x = self._spin(ir, 'B X', -1000, 1000, 0, '‰')
        self.b_y = self._spin(ir, 'B Y', -1000, 1000, 0, '‰')
        self.b_scale = self._spin(ir, 'B scale', 25, 400, 100, '%')
        self._button('Reset alignment', self._reset_alignment, ir, 'Reset B translation and scale without changing the shared zoom.')
        il.addLayout(ir)
        root.addWidget(self.inspection)
        self.inspection.hide()
        root.addWidget(self.canvas, 1)
        self.hint = QLabel('Drag divider to wipe  •  Mouse wheel to zoom  •  Drag elsewhere to pan  •  Double-click for fullscreen')
        self.hint.setWordWrap(True)
        root.addWidget(self.hint)

        self.transport = QWidget()
        transport = QVBoxLayout(self.transport)
        transport.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.timeline.setRange(0, 0)
        self.timeline.sliderPressed.connect(self._scrub_begin)
        self.timeline.sliderReleased.connect(self._scrub_end)
        self.timeline.valueChanged.connect(self._timeline_changed)
        self.clock = QLabel('00:00.000 / 00:00.000')
        row.addWidget(self.timeline, 1)
        row.addWidget(self.clock)
        transport.addLayout(row)
        row = QHBoxLayout()
        self.play_button = self._button('Play', self.toggle_play, row, 'Space')
        self._button('Stop', self.stop, row)
        self.resync_button = self._button('Resync', self._resync, row, 'Seek both videos to the current A time, preserving playback state and B offset.')
        self._button('◀ Frame', lambda: self.step(-1), row, 'Left arrow; approximate timestamp step')
        self._button('Frame ▶', lambda: self.step(1), row, 'Right arrow; approximate timestamp step')
        self.speed = self._combo(row, 'Speed', [('0.25×', .25), ('0.5×', .5), ('0.75×', .75), ('1×', 1.), ('1.5×', 1.5), ('2×', 2.)], self._speed_changed)
        self.speed.setCurrentIndex(3)
        self.loop = QCheckBox('Loop')
        self.loop.setChecked(True)
        row.addWidget(self.loop)
        row.addStretch(1)
        self.audio_choice = self._combo(row, 'Audio', [('Muted', -1), ('Original', 0), ('Edited', 1)], self._update_audio)
        transport.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel('B offset'))
        self.offset = QSpinBox()
        self.offset.setRange(-3600000, 3600000)
        self.offset.setSingleStep(10)
        self.offset.setSuffix(' ms')
        self.offset.setKeyboardTracking(False)
        self.offset.setToolTip('Positive: B is later than A. Negative: B is earlier. Only their overlapping times are playable.')
        self.offset.valueChanged.connect(self._offset_changed)
        row.addWidget(self.offset)
        self._button('Reset', lambda: self.offset.setValue(0), row)
        self.cap = self._combo(row, 'Display FPS cap', [('15', 15), ('24', 24), ('30', 30), ('60', 60)], self._cap_changed)
        self.cap.setCurrentIndex(2)
        transport.addLayout(row)
        row = QHBoxLayout()
        self.preview_quality = self._combo(row, 'Preview', [('Auto', 'auto'), ('Original', 'original'), ('1080p', 1080), ('720p', 720)], self._update_preview_quality)
        self.preview_quality.setToolTip('Video playback only: limits display sampling resolution at fit zoom with Smooth enabled. Pausing, zooming in or 1:1 restores native detail. Decoders still run at source resolution.')
        self.sync_label = QLabel('Sync: —')
        self.sync_label.setWordWrap(True)
        row.addWidget(self.sync_label, 1)
        transport.addLayout(row)
        root.addWidget(self.transport)
        self.status = QLabel('Choose two images or two videos.')
        self.status.setWordWrap(True)
        root.addWidget(self.status)

    def _spin(self, row, label, low, high, value, suffix):
        row.addWidget(QLabel(label))
        w = QSpinBox()
        w.setRange(low, high)
        w.setValue(value)
        w.setSuffix(suffix)
        w.setKeyboardTracking(False)
        row.addWidget(w)
        return w

    def _toggle_inspection(self):
        self.inspection.setVisible(self.inspection.isHidden())

    def _reset_alignment(self):
        for w, v in ((self.b_x, 0), (self.b_y, 0), (self.b_scale, 100)):
            with QSignalBlocker(w):
                w.setValue(v)
        self._inspection_changed()

    def _inspection_changed(self, *_):
        self.canvas.navigator = self.navigator.isChecked()
        self.canvas.lens_radius = self.lens_radius.value()
        self.canvas.lens_zoom = self.lens_zoom.value()
        self.canvas.tile = self.tile.value()
        self.canvas.b_shift = QPointF(self.b_x.value()/1000, self.b_y.value()/1000)
        self.canvas.b_scale = self.b_scale.value()/100
        self.canvas.update()

    def _resync(self):
        if self._ready and not self._warming:
            self._seek(self.timeline.value(), self._playing or self._resume_after_seek)

    def _help(self):
        QMessageBox.information(self, 'Advanced Compare — Help',
            'Open A (original) and B (edited) of the same media type. Swap if needed.\n\n'
            'Drag the wipe handle to reveal either source. Mouse wheel zooms around the cursor; drag elsewhere to pan. '
            'Fit resets the view; 1:1 uses physical display pixels of the reference source.\n\n'
            'Difference shows displayed RGB differences, not a quality score. Checkerboard alternates A/B tiles. '
            'Lens shows a magnified B region over A. Navigator shows the visible shared region. '
            'Inspection options allow B translation and scaling. These do not modify files.\n\n'
            'Space: play/pause; arrows: approximate frame step; Ctrl+0: fit; Ctrl+1: native pixels; '
            'Ctrl+O: open pair; Ctrl+S: snapshot; F11 or double-click: fullscreen. '
            'Use the fullscreen button to exit.\n\n'
            'Video sync is best-effort. Resync seeks both sources; B offset is in milliseconds. '
            'Preview quality affects rendering only; native frames are restored for paused inspection.')

    def _setup_usability(self):
        tips = {
            self.mode: 'Choose a comparison method. Difference compares aligned displayed RGB pixels, not source quality.',
            self.alignment: 'Fit preserves aspect ratio; Fill crops; Stretch distorts to match the reference rectangle.',
            self.ref: 'Shared coordinate system and native pixel scale. Choose B for inspecting an upscale.',
            self.smooth: 'Smooth display interpolation. Disable to inspect pixels without extra smoothing.',
            self.labels: 'Show A/B labels on the comparison canvas.',
            self.wipe: 'Position of the wipe divider, or B opacity in Blend mode.',
            self.timeline: 'Seek within the overlapping duration. Drag and release to seek both videos.',
            self.speed: 'Shared playback speed. Small automatic B rate corrections may occur.',
            self.audio_choice: 'Listen to A or B, or mute both.',
            self.loop: 'Repeat the overlapping video duration.',
            self.cap: 'Maximum presentation FPS, not decoder FPS. Lower values reduce rendering work.',
            self.sync_label: 'Clock and displayed frame timestamp differences, adjusted for B offset. Within tolerance is not frame-exact.',
            self.keep_view: 'Preserve shared zoom and pan when replacing media. B alignment resets for each pair.',
            self.navigator: 'Show a small overview of the visible shared region when zoomed or in 1:1 mode.',
            self.lens_radius: 'Radius of the B lens in logical display pixels.',
            self.lens_zoom: 'Additional magnification inside the lens.',
            self.tile: 'Checkerboard tile size in logical display pixels.',
            self.b_x: 'Horizontal B shift in thousandths of the shared image width.',
            self.b_y: 'Vertical B shift in thousandths of the shared image height.',
            self.b_scale: 'Scale B around the shared center. 100% is unchanged.',
            self.canvas: 'Drag divider to wipe; wheel to zoom; drag elsewhere to pan; double-click for fullscreen.',
            self.full_button: 'Toggle fullscreen (F11 or double-click). Use this button to exit.',
        }
        for widget, tip in tips.items():
            widget.setToolTip(tip)
        button_tips = {'Browse…':'Choose a file for this source.', 'Open pair…':'Select exactly two files; use Swap A/B to correct the order.',
                       'Swap A/B':'Exchange original and edited sources; invert video time offset.', 'Clear':'Unload both sources and release comparison resources.',
                       'Snapshot…':'Save the displayed canvas as a PNG, including visible comparison overlays.', '50/50':'Reset wipe or blend to midpoint.',
                       '−':'Zoom out around the viewport center.', '+':'Zoom in around the viewport center.', 'Stop':'Pause and return to the start of the overlap.',
                       'Reset':'Reset B time offset to zero.'}
        for button in self.findChildren(QPushButton):
            if not button.toolTip():
                button.setToolTip(button_tips.get(button.text(), button.text()))
        for widget, key, default in ((self.lens_radius,'lens_radius',100),(self.lens_zoom,'lens_zoom',2),(self.tile,'tile',96)):
            try:
                widget.setValue(int(self.settings.get(key,default)))
            except (TypeError, ValueError, OverflowError):
                pass
        self.navigator.setChecked(self.settings.get('navigator') is True)
        self.keep_view.setChecked(self.settings.get('keep_view') is True)
        for widget in (self.navigator,self.keep_view):
            widget.toggled.connect(self._inspection_changed)
            widget.toggled.connect(self._schedule_save)
        for widget in (self.lens_radius,self.lens_zoom,self.tile,self.b_x,self.b_y,self.b_scale):
            widget.valueChanged.connect(self._inspection_changed)
        for widget in (self.lens_radius,self.lens_zoom,self.tile):
            widget.valueChanged.connect(self._schedule_save)
        for widget in (self.mode,self.alignment,self.ref,self.cap,self.image_budget,self.preview_quality):
            widget.currentIndexChanged.connect(self._schedule_save)
        for widget in (self.smooth,self.labels,self.loop):
            widget.toggled.connect(self._schedule_save)
        self._inspection_changed()

    def _schedule_save(self, *_):
        if not self._closing:
            self._save_timer.start()

    def _shortcuts(self):
        for key, fn in [('Space', self.toggle_play), ('Left', lambda: self.step(-1)),
                        ('Right', lambda: self.step(1)), ('F11', self.toggle_fullscreen),
                        ('Ctrl+0', self.canvas.reset_view), ('Ctrl+1', self.canvas.pixel_scale),
                        ('Ctrl+O', self._browse_pair), ('Ctrl+S', self._snapshot)]:
            s = QShortcut(QKeySequence(key), self)
            s.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut if self._embedded else Qt.ShortcutContext.WindowShortcut)
            s.activated.connect(fn)

    def _restore_settings(self):
        for widget, key in [(self.mode, 'mode'), (self.alignment, 'alignment'), (self.ref, 'reference'), (self.cap, 'fps_cap'), (self.image_budget, 'image_budget_mib'), (self.preview_quality, 'preview_quality')]:
            i = widget.findData(self.settings.get(key))
            if i >= 0:
                widget.setCurrentIndex(i)
        self.smooth.setChecked(bool(self.settings.get('smooth', True)))
        self.labels.setChecked(bool(self.settings.get('labels', True)))
        self.loop.setChecked(bool(self.settings.get('loop', True)))
        self._mode_changed()
        self._view_changed()

    def _save(self):
        try:
            save_settings({'last_dir': self.settings.get('last_dir', str(ROOT)),
                           'mode': self.mode.currentData(), 'alignment': self.alignment.currentData(),
                           'reference': self.ref.currentData(), 'fps_cap': self.cap.currentData(),
                           'image_budget_mib': self.image_budget.currentData(), 'preview_quality': self.preview_quality.currentData(),
                           'navigator': self.navigator.isChecked(), 'keep_view': self.keep_view.isChecked(),
                           'lens_radius': self.lens_radius.value(), 'lens_zoom': self.lens_zoom.value(), 'tile': self.tile.value(),
                           'smooth': self.smooth.isChecked(), 'labels': self.labels.isChecked(), 'loop': self.loop.isChecked()})
        except OSError as exc:
            print('Advanced Compare: settings could not be saved:', exc, file=sys.stderr)

    def _mode_changed(self, *_):
        self.canvas.mode = self.mode.currentData() or 'vertical'
        self.canvas.release_render_cache()
        self.canvas.blink_b = False
        self.wipe_label.setText('B opacity' if self.canvas.mode == 'blend' else 'Wipe')
        self.wipe.setEnabled(self.canvas.mode in ('vertical', 'horizontal', 'blend'))
        if hasattr(self, '_blink_timer'):
            self._update_blink()
        self.canvas.update()

    def _update_blink(self):
        if self.isVisible() and self.canvas.mode == 'blink' and all(not im.isNull() for im in self._images):
            if not self._blink_timer.isActive():
                self._blink_timer.start()
        else:
            self._blink_timer.stop()

    def _blink(self):
        self.canvas.blink_b = not self.canvas.blink_b
        self.canvas.update()

    def _view_changed(self, *_):
        self.canvas.alignment = self.alignment.currentData() or 'fit'
        self.canvas.reference = self.ref.currentData() if self.ref.currentData() in (0, 1) else 1
        self.canvas.smooth = self.smooth.isChecked()
        self.canvas.labels = self.labels.isChecked()
        self.canvas.update()

    def _canvas_wipe(self, v):
        with QSignalBlocker(self.wipe):
            self.wipe.setValue(v)

    def _zoom_changed(self, zoom):
        self.zoom_label.setText(('1:1' if self.canvas.pixel_mode else 'Fit') + f' ×{zoom:.2f}')

    def _start_dir(self):
        d = self.settings.get('last_dir', str(ROOT))
        return str(d) if isinstance(d, str) and os.path.isdir(d) else str(ROOT)

    def _browse(self, index):
        path, _ = QFileDialog.getOpenFileName(self, 'Open ' + ('original' if index == 0 else 'edited'), self._start_dir(), MEDIA_FILTER)
        if path:
            self._select_one(index, path)

    def _browse_pair(self):
        paths, _ = QFileDialog.getOpenFileNames(self, 'Choose exactly two media files (A then B)', self._start_dir(), MEDIA_FILTER)
        if not paths:
            return
        if len(paths) != 2:
            self.status.setText('Select exactly two files, or use the individual Browse buttons.')
            return
        self.load_pair(*paths)

    def _select_one(self, index, path):
        pair = list(self.paths)
        pair[index] = path
        self.load_pair(*pair)

    def _drop(self, paths, index):
        if len(paths) == 2:
            self.load_pair(*paths)
        elif len(paths) == 1:
            if not self.paths[0]:
                index = 0
            elif not self.paths[1]:
                index = 1
            self._select_one(index, paths[0])
        else:
            self.status.setText('Drop one file or exactly two files.')

    def _swap(self):
        if not all(self.paths):
            return
        a, b = self.paths
        self.load_pair(b, a, offset=-self._offset)

    def load_pair(self, original='', edited='', *, offset=0):
        """Validate before replacing current pair; also accepts one file for staged selection."""
        paths = [str(Path(p).expanduser().resolve()) if p else '' for p in (original, edited)]
        kinds = [media_kind(p) if p else None for p in paths]
        for p, k in zip(paths, kinds):
            if p and (not os.path.isfile(p) or not k):
                self.status.setText(f'Unsupported or missing file: {p}')
                return False
        if all(paths) and kinds[0] != kinds[1]:
            self.status.setText('Both files must be images, or both must be videos. Clear the current pair to switch media types.')
            return False
        cached = tuple((key, im) for key, im in zip(self._image_keys, self._images)
                       if self.kind == 'image' and key is not None and not im.isNull()) if (kinds[0] or kinds[1]) == 'image' else ()
        self._release_media()
        self.paths = paths
        self.kind = kinds[0] or kinds[1]
        self._offset = int(offset)
        with QSignalBlocker(self.offset):
            self.offset.setValue(self._offset)
        self._offset = self.offset.value()
        if not self.keep_view.isChecked() or not any(paths):
            self.canvas.reset_view()
        self._reset_alignment()
        for i, p in enumerate(paths):
            self.edits[i].setText(p)
            self.edits[i].setToolTip(p)
            self.info[i].setText('—')
            if p:
                self.settings['last_dir'] = str(Path(p).parent)
                try:
                    self._sizes[i] = os.path.getsize(p)
                except OSError:
                    self._sizes[i] = None
                self._media_info(i)
        if self.kind == 'image':
            self._load_images(cached)
        elif self.kind == 'video' and all(paths):
            self.status.setText('Loading both video sources…')
            # Original FrameVision uses a 220ms source teardown gap; keep 250ms here.
            self._load_timer.start()
        else:
            self.status.setText('Choose the second video.' if any(paths) else 'Choose two images or two videos.')
        self._set_controls()
        self._schedule_save()
        return True

    def _load_images(self, cached=()):
        self._image_request = (self._session, tuple(self.paths), int(self.image_budget.currentData() or 1024)*1048576, cached, False)
        self.status.setText('Loading images…')
        self._image_timer.start()
        self._poll_images()

    def _poll_images(self):
        if self._image_future is not None:
            request, future = self._image_future
            session = request[0]
            if not future.done():
                return
            self._image_future = None
            try:
                images, errors, keys, warning = future.result()
            except Exception:
                images, errors, keys, warning = [QImage(), QImage()], ['Image decoding failed; see logs/advanced_compare.log.'], [None, None], 0
                log_compare(traceback.format_exc())
            if session == self._session and not self._closing:
                if warning:
                    # Stop polling during the modal dialog; nested event loops
                    # must not start another worker for this same request.
                    self._image_timer.stop()
                    answer = QMessageBox.question(self, 'Large image comparison',
                        f'Estimated pair memory: {warning/1048576:.0f} MiB.\nConfigured budget: {request[2]/1048576:.0f} MiB.\nActual peak RAM may be higher. Continue at full resolution?',
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
                    if session == self._session and not self._closing:
                        if answer == QMessageBox.StandardButton.Yes:
                            self._image_request = (*request[:4], True)
                        else:
                            self.status.setText('Large image loading cancelled.')
                    if self._image_request is not None or self._image_future is not None:
                        self._image_timer.start()
                    return
                self._images = images
                self._image_keys = keys
                for i in range(2):
                    self._media_info(i)
                self.canvas.set_pair(*images)
                self.status.setText('; '.join(errors) if errors else ('Images ready. Zoom and pan are linked.' if all(self.paths) else 'Choose the second image.'))
                if errors:
                    log_compare('; '.join(errors))
                self._update_blink()
            del future, images
        if self._image_request is not None and not self._closing:
            request = self._image_request
            session, paths, budget, cached, approved = request
            self._image_request = None
            if session == self._session:
                if self._image_executor is None:
                    self._image_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='FVCompareImage')
                self._image_future = (request, self._image_executor.submit(decode_images, paths, budget, cached, approved))
        if self._image_future is None and self._image_request is None:
            self._image_timer.stop()

    def _ensure_players(self):
        if self._players:
            return
        for _ in range(2):
            player = QMediaPlayer(self)
            sink = QVideoSink(self)
            audio = QAudioOutput(self)
            audio.setMuted(True)
            player.setVideoSink(sink)
            player.setAudioOutput(audio)
            self._players.append(player)
            self._sinks.append(sink)
            self._audio.append(audio)

    def _connect_session(self, signal, callback):
        session = self._session
        def guarded(*args):
            if session == self._session and not self._closing and not self._failed:
                callback(*args)
        signal.connect(guarded, Qt.ConnectionType.QueuedConnection)
        self._slots.append((signal, guarded))

    def _start_pair(self):
        if self.kind != 'video' or not all(self.paths) or self._closing:
            return
        self._ensure_players()
        for i, player in enumerate(self._players):
            # Direct callback only touches a locked, bounded mailbox; never widgets.
            session = self._session
            def receive(frame, i=i, session=session):
                if not frame.isValid():
                    return
                with self._frame_lock:
                    if session != self._session or self._closing:
                        return
                    self._frame_serial[i] += 1
                    self._mailbox[i] = (self._frame_serial[i], QVideoFrame(frame))
            signal = self._sinks[i].videoFrameChanged
            signal.connect(receive, Qt.ConnectionType.DirectConnection)
            self._slots.append((signal, receive))
            self._connect_session(player.mediaStatusChanged, lambda status, i=i: self._media_status(i, status))
            self._connect_session(player.durationChanged, lambda duration, i=i: self._duration_changed(i, duration))
            self._connect_session(player.errorOccurred, lambda error, text, i=i: self._error(i, text))
        self._connect_session(self._players[0].positionChanged, self._position_changed)
        self._load_timeout.start()
        if self.isVisible():
            self._frame_timer.start()
        session = self._session
        for i, player in enumerate(self._players):
            if session != self._session or self._failed:
                return
            player.setPlaybackRate(float(self.speed.currentData() or 1))
            player.setSource(QUrl.fromLocalFile(self.paths[i]))

    def _duration_changed(self, i, duration):
        self._durations[i] = max(0, int(duration))
        if self._ready:
            self._update_range()
            self._media_info(i)
        else:
            self._maybe_ready()

    def _media_status(self, i, status):
        S = QMediaPlayer.MediaStatus
        if status in (S.LoadedMedia, S.BufferedMedia, S.BufferingMedia):
            self._loaded[i] = True
            self._durations[i] = max(self._durations[i], self._players[i].duration())
            self._maybe_ready()
        elif status == S.InvalidMedia:
            self._error(i, self._players[i].errorString() or 'Invalid media')
        elif status == S.EndOfMedia and self._playing:
            self._end_playback()

    def _error(self, i, message):
        # Native decoder signals can be synchronous. Never unload from within one.
        if self._failed:
            return
        self._failed = True
        log_compare(f"Video {i}: {message}")
        session = self._session
        def cleanup():
            if session != self._session or self._closing:
                return
            self._release_media()
            self.status.setText(f'Video {"A" if i == 0 else "B"}: {message}. Choose files again to retry.')
            self._set_controls()
        self._defer(cleanup)

    def _timed_out(self):
        if not self._ready:
            log_compare("Video load timed out")
            self._release_media()
            self.status.setText('Video load timed out. Check codec support and try the pair again.')
            self._set_controls()

    def _maybe_ready(self):
        if self._ready or not all(self._loaded) or not all(self._durations):
            return
        self._ready = True
        self._warming = True  # block transport until deferred initial preview
        self._load_timeout.stop()
        self._defer(self._prepare_preview)

    def _prepare_preview(self):
        if self._failed or not self._ready:
            return
        if not self.isVisible():
            self._preview_deferred = True
            return
        self._preview_deferred = False
        for i, player in enumerate(self._players):
            try:
                self._fps[i] = float(player.metaData().value(QMediaMetaData.Key.VideoFrameRate) or 0)
            except (TypeError, ValueError, AttributeError):
                self._fps[i] = 0.0
            if not math.isfinite(self._fps[i]) or self._fps[i] < 0:
                self._fps[i] = 0.0
            self._media_info(i)
        self._update_range()
        self._set_controls()
        if self._range[1] <= self._range[0]:
            self._warming = False
            self._set_controls()
            self.status.setText('No overlapping video time at this offset. Adjust B offset.')
            return
        # Some Windows Qt backends do not output a frame from a stopped player.
        # Briefly prime both muted decoders, then pause and seek to the overlap start.
        self._warming = True
        self._update_audio()
        self._set_positions(self._range[0])
        self._warm_timer.start()
        self._frame_timer.setInterval(16)
        for player in self._players:
            player.play()
        self.status.setText('Preparing first frames…')
        self._set_controls()

    def _finish_warmup(self):
        if not self._warming or not self._ready:
            return
        self._warm_timer.stop()
        self._warming = False
        self._pause_players()
        self._seek(self._range[0], False)
        missing = [label for label, im in zip(('A', 'B'), self._images) if im.isNull()]
        self.status.setText(('No preview yet for ' + ', '.join(missing) + '; try Play or check the codec.') if missing else
                            'Videos ready. Playback is synchronized on a best-effort basis.')
        self._set_controls()

    def _poll_frames(self):
        if not self.isVisible() or self._failed:
            return
        now = time.monotonic()
        if now - self._last_present < 1 / float(self.cap.currentData() or 30):
            return
        with self._frame_lock:
            latest = self._mailbox
            self._mailbox = [None, None]
        if not any(item is not None for item in latest):
            return
        for i, item in enumerate(latest):
            if item is not None:
                self._presented_serial[i], self._pending[i] = item
        self._present()

    def _present(self):
        changed = False
        for i, frame in enumerate(self._pending):
            if frame is None:
                continue
            self._pending[i] = None
            try:
                size = frame.size()
                if size.width() <= 0 or size.height() <= 0 or size.width() * size.height() * 8 > VIDEO_FRAME_BUDGET:
                    self._error(i, 'Video frame exceeds safe presentation size')
                    return
                image = frame.toImage()
                if not image.isNull():
                    self._images[i] = image
                    self._pts[i] = frame.startTime() / 1000 if frame.startTime() >= 0 else None
                    changed = True
            except (RuntimeError, ValueError, MemoryError) as exc:
                self._error(i, f"Frame conversion failed: {exc}")
                return
        if changed:
            self._last_present = time.monotonic()
            self.canvas.set_pair(*self._images)
            self._update_blink()
            if self._last_present - self._last_info > .25 or not self._playing:
                self._last_info = self._last_present
                for i in range(2):
                    self._media_info(i)
                self._update_sync_label()
        if self._warming and self._warm_timer.isActive() and all(not im.isNull() for im in self._images):
            self._finish_warmup()

    def _media_info(self, i):
        path = self.paths[i]
        if not path:
            self.info[i].setText('—')
            return
        parts = []
        img = self._images[i]
        if not img.isNull():
            parts.append(f'{img.width()} × {img.height()}')
        if self.kind == 'video':
            if self._fps[i] > 0:
                parts.append(f'{self._fps[i]:.3g} fps')
            if self._durations[i]:
                parts.append(time_text(self._durations[i]))
        if self._sizes[i] is not None:
            parts.append(f'{self._sizes[i] / 1048576:.2f} MiB')
        text = '  •  '.join(parts) or 'Loading…'
        if self.info[i].text() != text:
            self.info[i].setText(text)

    def _update_range(self):
        self._range = common_range(*self._durations, self._offset)
        lo, hi = self._range
        with QSignalBlocker(self.timeline):
            self.timeline.setRange(lo, max(lo, hi))
        self._set_controls()

    def _set_controls(self):
        self.transport.setVisible(self.kind == 'video')
        usable = self._ready and self._range[1] > self._range[0] and not self._warming
        self.play_button.setEnabled(usable)
        self.resync_button.setEnabled(usable)
        self._update_sync_label()
        self.timeline.setEnabled(usable)
        self.offset.setEnabled(self._ready and not self._warming)
        self.play_button.setText('Pause' if self._playing or self._resume_after_seek else 'Play')

    def _set_positions(self, a_time):
        a, b = self._players
        a.setPosition(int(a_time))
        b.setPosition(int(a_time + self._offset))
        self._last_hard = time.monotonic()

    def _cap_changed(self, *_):
        if hasattr(self, '_frame_timer') and hasattr(self, 'cap'):
            self._frame_timer.setInterval(8 if self._playing else 33)

    def _update_preview_quality(self, *_):
        choice = self.preview_quality.currentData() if hasattr(self, 'preview_quality') else 'auto'
        limit = choice if self.kind == 'video' and self._playing and choice != 'original' else None
        if self.canvas.preview_limit != limit:
            self.canvas.preview_limit = limit
            self.canvas.release_render_cache()
            self.canvas.update()

    def _pause_players(self):
        self._playing = False
        self._frame_timer.setInterval(33)
        self._update_preview_quality()
        self._sync_timer.stop()
        if any(frame is not None for frame in self._pending):
            self._present_timer.start(0)
        for player in self._players:
            player.pause()
        self._set_rate(float(self.speed.currentData() or 1))
        self._update_audio()
        self._set_controls()

    def _seek(self, value, resume=False):
        if self._failed or not self._ready or self._range[1] <= self._range[0]:
            return
        self._pause_players()
        self._seeking = True
        self._resume_after_seek = bool(resume)
        self._seek_pos = max(self._range[0], min(self._range[1] - 1, int(value)))
        self._seek_issued = False
        self._show_time(self._seek_pos)
        self._seek_timer.start(60)  # coalesce repeated requests before touching decoders
        self._set_controls()

    def _finish_seek(self):
        if not self._ready or not self._seeking or self._failed:
            return
        if not self.isVisible():
            self._resume_after_seek = False
            self._seeking = False
            self._set_controls()
            return
        if not self._seek_issued:
            targets = [self._seek_pos, self._seek_pos + self._offset]
            # Seeking to the already displayed position may emit no new frame.
            if all(self._pts[i] is not None and abs(self._pts[i] - targets[i]) <= max(25, 1000 / (self._fps[i] or 24))
                   and abs(self._players[i].position() - targets[i]) <= 20 for i in range(2)):
                resume = self._resume_after_seek
                self._resume_after_seek = self._seeking = False
                if resume:
                    self._play_now()
                self._set_controls()
                return
            with self._frame_lock:
                self._mailbox = [None, None]
                self._seek_serial = list(self._frame_serial)
            self._pending = [None, None]
            self._set_positions(self._seek_pos)
            self._seek_issued = True
            self._seek_deadline = time.monotonic() + 3.0
        targets = [self._seek_pos, self._seek_pos + self._offset]
        matched = all(self._presented_serial[i] > self._seek_serial[i] and self._pts[i] is not None
                      and abs(self._pts[i] - targets[i]) <= max(50, 1500 / (self._fps[i] or 24))
                      for i in range(2))
        if not matched and time.monotonic() < self._seek_deadline:
            self._seek_timer.start(60)
            return
        resume = self._resume_after_seek
        self._resume_after_seek = False
        self._seeking = False
        if not matched:
            self.status.setText('Seek preview not confirmed by both decoders. Playback remains best-effort.')
            log_compare(f'Seek preview timeout at {self._seek_pos} ms')
        if resume:
            self._play_now()
        self._set_controls()
        self._update_sync_label()

    def _show_time(self, value):
        with QSignalBlocker(self.timeline):
            self.timeline.setValue(int(value))
        self.clock.setText(f'{time_text(value)} / {time_text(max(0, self._range[1]))}')

    def _position_changed(self, position):
        if self._ready and not self._seeking and not self.timeline.isSliderDown() and not self._warming:
            self._show_time(position)
            if self._playing and position >= self._range[1]:
                self._end_playback()

    def _scrub_begin(self):
        self._scrub_resume = self._playing or self._resume_after_seek
        self._resume_after_seek = False
        self._seek_timer.stop()
        self._seeking = False
        self._pause_players()

    def _scrub_end(self):
        self._seek(self.timeline.value(), self._scrub_resume)
        self._scrub_resume = False

    def _timeline_changed(self, value):
        if self.timeline.isSliderDown():
            self.clock.setText(f'{time_text(value)} / {time_text(max(0, self._range[1]))}')
        elif self._ready and not self._warming:
            self._seek(value, self._playing or self._resume_after_seek)

    def toggle_play(self):
        if not self._ready or self._warming or self._range[1] <= self._range[0]:
            return
        if self._playing or self._resume_after_seek:
            self._resume_after_seek = False
            self._pause_players()
        elif self._seeking:
            self._resume_after_seek = True
        else:
            # Always align explicitly once on resume, not three rapid decoder seeks.
            pos = self.timeline.value()
            if pos >= self._range[1] - 2:
                pos = self._range[0]
            self._seek(pos, True)
        self._set_controls()

    def _play_now(self):
        if not self._ready or (self._embedded and not self.isVisible()):
            return
        self._playing = True
        self._frame_timer.setInterval(8)
        self._update_preview_quality()
        base = float(self.speed.currentData() or 1)
        self._players[0].setPlaybackRate(base)
        self._set_rate(base)
        self._update_audio()
        for player in self._players:
            player.play()
        self._last_hard = time.monotonic()
        self._sync_timer.start()
        self._set_controls()

    def stop(self):
        if self._ready and not self._warming:
            self._seek(self._range[0], False)

    def step(self, direction):
        if not self._ready or self._warming:
            return
        fps = self._fps[0] if self._fps[0] > 0 else 24.0
        pos = self.timeline.value()
        # This is a timestamp step, not a decoded-frame-index guarantee (VFR/keyframes).
        index = round(pos * fps / 1000) + direction
        self._seek(round(index * 1000 / fps), False)

    def _end_playback(self):
        if not self._playing or self._ending:
            return
        self._ending = True
        self._defer(self._finish_end)

    def _finish_end(self):
        self._ending = False
        if not self._playing or self._failed:
            return
        looping = self.loop.isChecked()
        self._seek(self._range[0] if looping else max(self._range[0], self._range[1] - 1), looping)

    def _set_rate(self, rate):
        if len(self._players) == 2 and (self._last_rate is None or abs(self._last_rate - rate) > .0001):
            self._players[1].setPlaybackRate(rate)
            self._last_rate = rate

    def _speed_changed(self, *_):
        if self._players:
            base = float(self.speed.currentData() or 1)
            self._players[0].setPlaybackRate(base)
            self._set_rate(base)

    def _update_audio(self, *_):
        selected = self.audio_choice.currentData() if hasattr(self, 'audio_choice') else -1
        for i, audio in enumerate(self._audio):
            audio.setMuted(self._warming or not self._playing or selected != i)

    def _offset_changed(self, value):
        self._offset = int(value)
        if self._ready:
            resume = self._playing or self._resume_after_seek
            self._update_range()
            if self._range[1] <= self._range[0]:
                self._resume_after_seek = False
                self._seek_timer.stop()
                self._seeking = False
                self._pause_players()
                self.status.setText('No overlapping video time at this offset.')
            else:
                self._seek(self.timeline.value(), resume)
                self.status.setText('Offset applied. B time = A time + offset.')

    def _sync_tick(self):
        if not self._playing or self._seeking or not self._ready or self.timeline.isSliderDown():
            return
        a, b = self._players
        apos, bpos = a.position(), b.position()
        target = apos + self._offset
        if apos >= self._range[1] or target >= self._durations[1]:
            self._end_playback()
            return
        delta = bpos - target
        now = time.monotonic()
        base = float(self.speed.currentData() or 1)
        playing = QMediaPlayer.PlaybackState.PlayingState
        # Preserve FrameVision's conservative 120ms tick, 55ms dead band,
        # 140ms hard correction threshold, 750ms minimum between hard seeks.
        if now - self._last_hard >= .75 and (abs(delta) >= 140 or b.playbackState() != playing):
            self._last_hard = now
            b.setPosition(max(0, min(self._durations[1] - 1, target)))
            self._set_rate(base)
            if b.playbackState() != playing:
                b.play()
        else:
            self._set_rate(drift_rate(base, delta))
        self._update_sync_label()

    def _update_sync_label(self):
        if not self._ready:
            self.sync_label.setText('Sync: —')
            return
        delta = self._players[1].position() - self._players[0].position() - self._offset
        pts = self._pts
        gap = f'  •  frame Δ {pts[1] - pts[0] - self._offset:+.0f} ms' if all(p is not None for p in pts) else ''
        frame_gap = abs(pts[1]-pts[0]-self._offset) if all(p is not None for p in pts) else None
        tolerance = max(55, 1000/min([f for f in self._fps if f > 0] or [24]))
        if self._seeking or self._warming:
            state = 'Resynchronizing'
        elif frame_gap is None:
            state = 'Awaiting frames'
        elif abs(delta) <= 55 and frame_gap <= tolerance:
            state = 'Within tolerance'
        elif self._playing:
            state = 'Correcting drift'
        else:
            state = 'Frame mismatch'
        self.sync_label.setText(f'{state} • Clock Δ {delta:+d} ms{gap}')

    def _release_media(self):
        with self._frame_lock:
            self._session += 1
            self._mailbox = [None, None]
        self._image_request = None
        self._preview_deferred = False
        self._hidden_seek = None
        self._frame_timer.stop()
        for name in ('_load_timer', '_present_timer', '_sync_timer', '_seek_timer', '_load_timeout', '_warm_timer', '_blink_timer', '_defer_timer'):
            getattr(self, name).stop()
        self._ready = self._playing = self._warming = self._seeking = self._resume_after_seek = self._scrub_resume = False
        self._ending = self._failed = False
        self._deferred.clear()
        for signal, callback in self._slots:
            try:
                signal.disconnect(callback)
            except (RuntimeError, TypeError):
                pass
        self._slots.clear()
        for audio in self._audio:
            audio.setMuted(True)
        for player in self._players:
            player.stop()
            player.setSource(QUrl())
        self._loaded = [False, False]
        self._durations = [0, 0]
        self._fps = [0.0, 0.0]
        self._sizes = [None, None]
        self._images = [QImage(), QImage()]
        self._image_keys = [None, None]
        self.canvas.preview_limit = None
        self._pending = [None, None]
        self._pts = [None, None]
        self._range = (0, 0)
        self._last_rate = None
        self._last_present = self._last_a_frame = self._last_info = self._last_hard = 0.0
        self.canvas.set_pair(*self._images)
        with QSignalBlocker(self.timeline):
            self.timeline.setRange(0, 0)
        self.clock.setText('00:00.000 / 00:00.000')
        self.sync_label.setText('Sync: —')

    def clear(self):
        self.load_pair('', '')

    def _snapshot(self):
        if all(im.isNull() for im in self._images):
            self.status.setText('Load media before saving a snapshot.')
            return
        snapshot = self.canvas.grab()  # capture the frame displayed at click time
        default = ROOT / 'output' / 'screenshots' / ('compare_' + time.strftime('%Y%m%d_%H%M%S') + '.png')
        try:
            default.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            default = Path(self._start_dir()) / default.name
        path, _ = QFileDialog.getSaveFileName(self, 'Save displayed comparison (viewport resolution)', str(default), 'PNG image (*.png)')
        if path:
            if not path.lower().endswith('.png'):
                path += '.png'
            ok = snapshot.save(path, 'PNG')
            self.status.setText(f'Snapshot saved: {path}' if ok else f'Could not save snapshot: {path}')

    def toggle_fullscreen(self):
        if self._embedded:
            if self._fullscreen_callback is not None:
                self._fullscreen_callback()
            return
        if self._full:
            self._full = False
            self.sources.show()
            self.hint.show()
            self.full_button.setText('Fullscreen')
            if self._was_maximized:
                self.showMaximized()
            else:
                self.showNormal()
        else:
            self._was_maximized = self.isMaximized()
            self._full = True
            self.sources.hide()
            self.hint.hide()
            self.full_button.setText('Exit fullscreen')
            self.showFullScreen()

    def reject(self):
        if self._embedded:
            return
        if self._full:
            self.toggle_fullscreen()
        else:
            self.close()

    def showEvent(self, event):
        super().showEvent(event)
        self._update_blink()
        if self.kind == "video" and self._slots:
            self._frame_timer.start()
        if self._preview_deferred:
            self._prepare_preview()
        elif self._hidden_seek is not None:
            pos, self._hidden_seek = self._hidden_seek, None
            self._seek(pos, False)

    def hideEvent(self, event):
        if self._embedded and not self._closing:
            self._resume_after_seek = self._scrub_resume = False
            self._blink_timer.stop()
            self._frame_timer.stop()
            self.canvas.release_render_cache()
            if self._warming:
                self._warm_timer.stop()
                self._preview_deferred = True
            if self._playing or self._warming:
                self._pause_players()
            if self._seeking:
                self._hidden_seek = self._seek_pos
            self._seek_timer.stop()
            self._seeking = False
            self._save()
        super().hideEvent(event)

    def _shutdown(self):
        self._closing = True
        self._release_media()
        self._image_timer.stop()
        if self._image_executor is not None:
            self._image_executor.shutdown(wait=False, cancel_futures=True)
        self._save()

    def closeEvent(self, event):
        self._closing = True
        self._release_media()
        self._save()
        self.paths = ['', '']
        self.kind = None
        for edit, label in zip(self.edits, self.info):
            edit.clear()
            edit.setToolTip('')
            label.setText('—')
        self.status.setText('Choose two images or two videos.')
        self._set_controls()
        self._full = False
        self.sources.show()
        self.hint.show()
        self.full_button.setText('Fullscreen')
        self._closing = False
        event.accept()


def open_compare(parent=None, original_path='', edited_path='', kind=None, scale_mode=None):
    """Open/reuse a modeless window. `kind` is accepted for legacy call sites.

    Pass MainWindow (or its VideoPane); two optional paths bypass manual selection.
    Existing comparison code is not altered. Main player is not controlled here.
    """
    app = QApplication.instance()
    if app is None:
        raise RuntimeError('Advanced Compare requires an existing QApplication.')
    owner = parent.window() if isinstance(parent, QWidget) else None
    holder = owner if owner is not None else app
    dialog = getattr(holder, '_fv_advanced_compare', None)
    if dialog is None:
        dialog = AdvancedCompareDialog(owner)
        holder._fv_advanced_compare = dialog
    if not dialog.isVisible():
        dialog.showMaximized()
    if scale_mode in ('fit', 'fill', 'stretch'):
        dialog.alignment.setCurrentIndex(dialog.alignment.findData(scale_mode))
    if original_path or edited_path:
        dialog.load_pair(original_path, edited_path)
    dialog.raise_()
    dialog.activateWindow()
    return dialog


# A simple alias for tools menus that prefer a descriptive callable name.
open_advanced_compare = open_compare


if __name__ == '__main__':
    app = QApplication(sys.argv)
    open_compare(None, *(sys.argv[1:3]))
    sys.exit(app.exec())
