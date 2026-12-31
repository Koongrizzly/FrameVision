"""Shared FrameVision GUI headers, using the existing fancy QLabel banner style."""
from __future__ import annotations

import re
import weakref

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QLabel, QMainWindow, QSizePolicy, QVBoxLayout, QWidget


# Distinct default palettes for the current main-tab ownership of each tool.
PALETTES = {
    'images': ('#7138b5', '#aa55d4', '#54258e'),
    'video': ('#a85c00', '#ce8500', '#874000'),
    'sound': ('#207038', '#389653', '#15502c'),
    'production': ('#2357a0', '#397dd0', '#183e80'),
    'tools': ('#006b70', '#169397', '#004d55'),
    'chat': ('#a83264', '#ce5687', '#852348'),
    'queue': ('#ad4525', '#d96a36', '#82331e'),
    'explorer': ('#626d29', '#85963a', '#46501d'),
    'settings': ('#aa303b', '#d94b55', '#80232c'),
    'edit': ('#39428e', '#6269ba', '#292e6c'),
    'background': ('#475569', '#71849c', '#334155'),
    'describe': ('#862393', '#b144bf', '#60156c'),
    'presets': ('#72553a', '#a17a50', '#513d2a'),
}
_BANNERS = weakref.WeakSet()


def registered_banners():
    """Include detached/fullscreen tool windows in the existing Settings controls."""
    for label in list(_BANNERS):
        try:
            label.objectName()
        except RuntimeError:
            continue
        yield label


def _style(name, colors):
    # Copied from the working fixed-height fancy banners (e.g. ACE-Step/WAN).
    return (
        f'#{name} {{ font-size: 15px; font-weight: 600; padding: 8px 17px;'
        ' border-radius: 12px; margin: 0 0 6px 0; color: white;'
        ' background: qlineargradient(x1:0, y1:0, x2:1, y2:0,'
        f' stop:0 {colors[0]}, stop:0.5 {colors[1]}, stop:1 {colors[2]});'
        ' letter-spacing: 0.5px; }'
    )


def _apply_saved_state(label):
    # Read the existing banner preferences; never create a new persistence store.
    settings = QSettings('FrameVision', 'FrameVision')
    enabled = settings.value('banner_enabled', False, type=bool)
    colored = settings.value('banner_colored', True, type=bool)
    animated = settings.value('banner_gradient_enabled', False, type=bool)
    label.setVisible(enabled)
    if label.property('fv_banner_has_host') and label.parentWidget() is not None:
        label.parentWidget().setVisible(enabled)
    original = label.property('fv_banner_orig_style')
    if not colored and not animated:
        label.setStyleSheet(_style(label.objectName(), ('#e0e0e0', '#b0b0b0', '#707070')))
    else:
        label.setStyleSheet(original)


def set_banner_group(widget, group):
    """Use the owning tab's defaults, including for GUIs reused in several hosts."""
    widget.setProperty('fv_banner_group', group)
    for label in widget.findChildren(QLabel):
        if not label.objectName().endswith('Banner'):
            continue
        _BANNERS.add(label)
        if label.property('fv_banner_group') != group:
            original = _style(label.objectName(), PALETTES[group])
            label.setProperty('fv_banner_group', group)
            label.setProperty('fv_banner_orig_style', original)
            label.setStyleSheet(original)
        _apply_saved_state(label)


def install_fancy_banner(widget, title, group, *, reuse_nested=False):
    """Add/reuse a real banner in a tool GUI without replacing its controls."""
    existing = [label for label in widget.findChildren(QLabel)
                if label.objectName().endswith('Banner')
                and (reuse_nested or label.property('fv_banner_owner') in (None, str(id(widget))))]
    if existing:
        if not reuse_nested:
            existing[0].setProperty('fv_banner_owner', str(id(widget)))
        set_banner_group(widget, group)
        return existing[0]

    label = QLabel(title)
    label.setObjectName(re.sub(r'[^A-Za-z0-9]', '', type(widget).__name__ + title) + 'Banner')
    label.setProperty('fv_banner_owner', str(id(widget)))
    label.setAlignment(Qt.AlignCenter)
    label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    label.setFixedHeight(48)

    if isinstance(widget, QMainWindow):
        content = widget.centralWidget()
        if content is None:
            raise ValueError(f'{type(widget).__name__} has no central widget for its banner')
        layout = content.layout()
        if isinstance(layout, QVBoxLayout):
            layout.insertWidget(0, label)
        else:
            content = widget.takeCentralWidget()
            wrapper = QWidget(widget)
            layout = QVBoxLayout(wrapper)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(label)
            layout.addWidget(content, 1)
            widget.setCentralWidget(wrapper)
    else:
        layout = widget.layout()
        if layout is None:
            layout = QVBoxLayout(widget)
            layout.setContentsMargins(0, 0, 0, 0)
        if isinstance(layout, QVBoxLayout):
            layout.insertWidget(0, label)
        else:
            # Transfer an existing grid/form/horizontal layout intact into a body.
            body = QWidget()
            body.setLayout(layout)
            outer = QVBoxLayout(widget)
            outer.setContentsMargins(0, 0, 0, 0)
            outer.addWidget(label)
            outer.addWidget(body, 1)
    widget.setProperty('fv_fancy_banner_installed', True)
    set_banner_group(widget, group)
    return label
