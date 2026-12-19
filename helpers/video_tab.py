"""Independent, lazy-loaded host for FrameVision video-generation engines.

Only navigation and widget lifetime live here. Each engine still owns its
inference, command building, queue submission and configuration.
"""
from __future__ import annotations
from helpers.fancy_banner import set_banner_group

import importlib
import json
import os
import traceback
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QToolButton,
    QPushButton, QStyle, QSizePolicy, QScrollArea,
)

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_PATH = ROOT / 'presets' / 'setsave' / 'video_tab.json'
WAN_KEYS = ('wan22', 'wan22_turbo')


@dataclass(frozen=True)
class VideoTool:
    key: str
    name: str
    module: str
    factory: str
    hide_ids: tuple[str, ...]
    widget_attr: str
    shared_page: str = ''
    category: str = 'model'
    description: str = ''

    @property
    def label(self):
        return f'{self.name} — {self.description}' if self.description else self.name


TOOLS = (
    VideoTool('bernini_r_1p3b', 'Bernini R 1.3B', 'bernini_small', 'BerniniSmallWidget', ('bernini_r_1p3b', 'bernini'), '_bernini_widget'),
    VideoTool('hiar', 'HiAR', 'hiar', 'HiARPane', ('hiar',), '_hiar_widget'),
    VideoTool('hunyuan15', 'HunyuanVideo 1.5', 'hunyuan15', 'Hunyuan15ToolWidget', ('hunyuan15',), '_hunyuan_widget'),
    VideoTool('ltx23', 'LTX 2.3', 'ltx23_ui', 'LTX23RunnerWidget', ('ltx23', 'ltx'), '_ltx_widget'),
    VideoTool('ltx25', 'LTX 2.5', 'ltx25_helper', 'run_gui', ('ltx25', 'ltx_25'), '_ltx25_widget'),
    VideoTool('minimax_h3', 'MiniMax H3', 'minimax_h3_gui', 'MainWindow', ('minimax_h3', 'minimax'), '_minimax_widget'),
    VideoTool('wan22', 'WAN 2.2', 'wan22', 'Wan22Pane', ('wan22',), '_wan_widget', 'wan'),
    VideoTool('wan22_turbo', 'WAN 2.2 Turbo', 'wan22', 'Wan22Pane', ('wan22_turbo', 'wan22turbo'), '_wan_widget', 'wan'),
    VideoTool('extract_frames', 'Extract Frames', '', '', (), '', category='tool', description=''),
    VideoTool('reverse_video', 'Reverse Video / Boomerang', '', '', (), '', category='tool', description=''),
    VideoTool('rife_interpolation', 'RIFE Interpolation', '', '', (), '', category='tool', description='Add FPS for smoother video'),
    VideoTool('slow_motion_speedup', 'Slow Motion / Speedup', '', '', (), '', category='tool', description=''),
    VideoTool('taomate_refvsr', 'TaoMate-RefVSR', 'taomate_gui', 'TaoMateWindow', (), '_taomate_widget', category='tool', description='Reference-guided video upscaling'),
    VideoTool('video_vsr', 'Upscale video with VSR', 'nvidia_vsr_gui', 'Window', (), '_vsr_widget', category='tool'),
    VideoTool('video_split_glue', 'Video Split & Glue', '', '', (), '', category='tool', description=''),
    VideoTool('video_trim_lab', 'Video Trim Lab', '', '', (), '', category='tool', description=''),
)
BY_KEY = {tool.key: tool for tool in TOOLS}


def _read_json(path):
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _saved_engine():
    key = _read_json(SETTINGS_PATH).get('engine')
    if key in BY_KEY:
        return key
    old = _read_json(SETTINGS_PATH.with_name('wan22.json'))
    key = old.get('engine')
    if key in (None, '', 'wan22') and old.get('turbo_model'):
        key = 'wan22_turbo'
    if key in BY_KEY:
        return key
    return next((t.key for t in TOOLS if t.name.casefold() == str(key).casefold()), 'wan22')


def _hidden_ids():
    from helpers import remove_hide
    return set(remove_hide.runtime_hidden_ids())


def _import_tool(tool):
    # MiniMax must not import WebEngine/Multimedia for the first time after the
    # FrameVision QApplication has already been created. Match the old host.
    env_key = 'FRAMEVISION_MINIMAX_EMBEDDED_IMPORT'
    if tool.key == 'minimax_h3':
        old = os.environ.get(env_key)
        os.environ[env_key] = '1'
        try:
            module = importlib.import_module('helpers.' + tool.module)
        finally:
            if old is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = old
    else:
        module = importlib.import_module('helpers.' + tool.module)
    return getattr(module, tool.factory)


class VideoGenerationPane(QWidget):
    def __init__(self, app_window):
        super().__init__(app_window)
        self.app_window = self.main = app_window
        self.setObjectName('tab_video')
        self.setProperty('_fv_skip_restore', True)
        self.setProperty('_fv_skip_snapshot', True)
        self._preferred_key = _saved_engine()
        self._hidden_state = None
        self._cache = {}
        self._active_key = None
        self._loading = False
        self._closing = False
        self._fullscreen_restore = None
        self._error_page = None
        for tool in TOOLS:
            if tool.widget_attr:
                setattr(self, tool.widget_attr, None)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(2)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.engine_combo = QComboBox(self)
        self.cmb_engine = self.engine_combo  # legacy dropdown lookup
        self.engine_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.engine_combo.setMinimumContentsLength(12)
        self.engine_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.engine_combo.setToolTip('Select a video model or tool. Models and utilities are grouped separately.')
        self.selector_label = QLabel("Select model / tool:", self)
        self.selector_label.setBuddy(self.engine_combo)
        row.addWidget(self.selector_label)
        row.addWidget(self.engine_combo, 1)
        self.fullscreen_button = QToolButton(self)
        self.fullscreen_button.setAutoRaise(True)
        self.fullscreen_button.setCheckable(True)
        self._set_fullscreen_button(False)
        self.fullscreen_button.clicked.connect(self.set_fullscreen)
        row.addWidget(self.fullscreen_button)
        outer.addLayout(row)
        self._body = QWidget(self)
        self._body.setMinimumSize(0, 0)
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(0, 0, 0, 0)
        self._body_layout.setSpacing(0)
        outer.addWidget(self._body, 1)
        self._empty = QLabel('Select a video model', self._body)
        self._empty.setWordWrap(True)
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._active_page = self._empty
        self._body_layout.addWidget(self._empty, 1)
        self.engine_combo.currentIndexChanged.connect(self._selection_changed)
        self.refresh_hidden_tools(force=True)
        # Hide/Unhide is applied on restart; no live polling.

    def _wan_engine_key(self):
        return self.engine_combo.currentData()

    def _save_engine(self, key):
        try:
            SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = SETTINGS_PATH.with_suffix('.json.tmp')
            tmp.write_text(json.dumps({'engine': key}, indent=2) + '\n', encoding='utf-8')
            tmp.replace(SETTINGS_PATH)
        except OSError as exc:
            print('[video_tab] Could not save selection:', exc)

    def _is_current_tab(self):
        tabs = getattr(self.app_window, 'tabs', None)
        return tabs is not None and tabs.currentWidget() is self

    def _sync_tab_visibility(self):
        tabs = getattr(self.app_window, 'tabs', None)
        if tabs is None:
            return
        index = tabs.indexOf(self)
        if index < 0:
            return
        available = self.engine_combo.currentData() in BY_KEY
        if not available:
            self.set_fullscreen(False)
        if tabs.isTabVisible(index) != available:
            tabs.setTabVisible(index, available)

    def refresh_hidden_tools(self, force=False):
        if self._closing:
            return
        try:
            hidden = frozenset(_hidden_ids())
        except Exception as exc:
            if self._hidden_state is not None:
                return
            print('[video_tab] Could not read hide state:', exc)
            hidden = frozenset()
        if force or hidden != self._hidden_state:
            self._hidden_state = hidden
            old = self.engine_combo.currentData()
            visible = sorted((t for t in TOOLS if not hidden.intersection(t.hide_ids)), key=lambda t: t.name.casefold())
            previous = self.engine_combo.blockSignals(True)
            try:
                self.engine_combo.clear()
                for t in visible:
                    if t.category == 'model':
                        self.engine_combo.addItem(t.label, t.key)
                if any(t.category == 'tool' for t in visible):
                    if self.engine_combo.count():
                        self.engine_combo.insertSeparator(self.engine_combo.count())
                    self.engine_combo.addItem('— TOOLS —', None)
                    heading = self.engine_combo.model().item(self.engine_combo.count() - 1)
                    heading.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    font = heading.font()
                    font.setBold(True)
                    heading.setFont(font)
                    heading.setFlags(Qt.ItemFlag.NoItemFlags)
                    for t in visible:
                        if t.category == 'tool':
                            self.engine_combo.addItem(t.label, t.key)
                if visible:
                    keys = {t.key for t in visible}
                    preferred = next((k for k in (old, self._preferred_key, 'wan22') if k in keys), None)
                    if preferred is None:
                        preferred = next((t.key for t in visible if t.category == 'model'), visible[0].key)
                    self.engine_combo.setCurrentIndex(self.engine_combo.findData(preferred))
                else:
                    self.engine_combo.addItem('All video models hidden', None)
                self.engine_combo.setEnabled(bool(visible))
            finally:
                self.engine_combo.blockSignals(previous)
            if not visible:
                self._active_key = None
                self._empty.setText('All video models are hidden. Unhide a model in Remove / Hide.')
                self._display(self._empty)
            elif self._active_page is self._empty:
                self._empty.setText('Loading video model…')
        self._sync_tab_visibility()
        if self._is_current_tab() and self.isVisible() and self.engine_combo.currentData() != self._active_key:
            self._load_selected()

    def select_engine(self, key):
        index = self.engine_combo.findData(key)
        if index >= 0:
            self.engine_combo.setCurrentIndex(index)

    def _selection_changed(self, *_):
        key = self.engine_combo.currentData()
        if key in BY_KEY:
            self._preferred_key = key
            self._save_engine(key)
        self._load_selected()

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self._load_selected)

    def _display(self, page):
        if self._active_page is not page:
            self._active_page.hide()
            self._body_layout.removeWidget(self._active_page)
            self._active_page = page
            self._body_layout.addWidget(page, 1)
        page.show()
        if self._error_page is not None and self._error_page is not page:
            self._error_page.deleteLater()
            self._error_page = None

    def _new_page(self, tool):
        page = QWidget(self._body)
        page.main = self.app_window
        page.setMinimumSize(0, 0)
        page.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        try:
            if tool.category == 'tool' and not tool.module:
                scroll = QScrollArea(page)
                scroll.setWidgetResizable(True)
                scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
                scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
                widget = self.app_window.tools.mount_video_section(tool.key, scroll)
                scroll.setWidget(widget)
                layout.addWidget(scroll, 1)
                for inner in widget.findChildren(QScrollArea):
                    if inner.verticalScrollBarPolicy() != Qt.ScrollBarPolicy.ScrollBarAlwaysOff:
                        inner.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
                return page, widget
            factory = _import_tool(tool)
            if tool.shared_page == 'wan':
                widget = factory(main=self.app_window, parent=page, managed_engine=tool.key)
                # Preserve the old helper's direct-run and queue implementation.
                layout.addWidget(widget, 1)
            elif tool.key == 'hunyuan15':
                widget = factory(parent=page, standalone=False)
                layout.addWidget(widget, 1)
            elif tool.key in ('hiar', 'bernini_r_1p3b'):
                scroll = QScrollArea(page)
                scroll.setWidgetResizable(True)
                scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
                scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
                widget = factory(parent=scroll)
                scroll.setWidget(widget)
                layout.addWidget(scroll, 1)
                if tool.key == 'hiar' and hasattr(widget, 'build_footer_bar'):
                    try:
                        layout.addWidget(widget.build_footer_bar(), 0)
                    except Exception as exc:
                        print('[video_tab] HiAR footer:', exc)
            elif tool.key in ('ltx25', 'minimax_h3', 'taomate_refvsr'):
                widget = factory(parent=page, embedded=True)
                if not isinstance(widget, QWidget):
                    raise TypeError(f'{tool.factory} did not return a QWidget')
                widget.setWindowFlags(Qt.WindowType.Widget)
                widget.setMinimumSize(0, 0)
                widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
                layout.addWidget(widget, 1)
            else:
                widget = factory(parent=page)
                layout.addWidget(widget, 1)
            set_banner_group(widget, 'video')
            if not isinstance(widget, QWidget):
                raise TypeError(f'{tool.factory} did not return a QWidget')
            # Keep each model's own scrollable layout and explicitly expose any
            # existing vertical scrolling region; do not override horizontal-only strips.
            for scroll in widget.findChildren(QScrollArea):
                if scroll.verticalScrollBarPolicy() != Qt.ScrollBarPolicy.ScrollBarAlwaysOff:
                    scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
            setattr(self, tool.widget_attr, widget)
            return page, widget
        except Exception:
            page.deleteLater()
            raise

    def _load_selected(self):
        if self._closing or self._loading or not self._is_current_tab() or not self.isVisible():
            return
        key = self.engine_combo.currentData()
        tool = BY_KEY.get(key)
        if tool is None:
            self._active_key = None
            self._display(self._empty)
            return
        if self._active_key == key and self._error_page is None:
            return
        self._loading = True
        try:
            page_key = tool.shared_page or key
            if page_key not in self._cache:
                self._cache[page_key] = self._new_page(tool)
            page, widget = self._cache[page_key]
            if tool.shared_page == 'wan':
                widget.set_managed_engine(key)
            self._active_key = key
            self._display(page)
        except Exception as exc:
            traceback.print_exc()
            page = QWidget(self._body)
            layout = QVBoxLayout(page)
            label = QLabel(f'Could not load {tool.name}.\n\n{type(exc).__name__}: {exc}\n\nCheck the model helper and installation.', page)
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            layout.addWidget(label)
            retry = QPushButton('Retry', page)
            retry.clicked.connect(self._load_selected)
            layout.addWidget(retry)
            layout.addStretch(1)
            self._display(page)
            self._error_page = page
            self._active_key = key
        finally:
            self._loading = False
        if self.engine_combo.currentData() != key:
            QTimer.singleShot(0, self._load_selected)

    def _set_fullscreen_button(self, active):
        previous = self.fullscreen_button.blockSignals(True)
        self.fullscreen_button.setChecked(bool(active))
        icon = QStyle.StandardPixmap.SP_TitleBarNormalButton if active else QStyle.StandardPixmap.SP_TitleBarMaxButton
        self.fullscreen_button.setIcon(self.style().standardIcon(icon))
        self.fullscreen_button.setToolTip("Restore media pane" if active else "Fullscreen Video (hide media pane)")
        self.fullscreen_button.blockSignals(previous)

    def set_fullscreen(self, active):
        """Use the same workspace-style fullscreen as the other FrameVision tools."""
        active = bool(active)
        if active and self._fullscreen_restore is not None:
            return
        if not active and self._fullscreen_restore is None:
            self._set_fullscreen_button(False)
            return
        splitter = self.app_window._main_splitter()
        if splitter is None or splitter.count() < 2:
            self._set_fullscreen_button(False)
            return
        left = splitter.widget(0)
        if active:
            # Do not compete with the existing LLM splitter fullscreen owner.
            llm_state = getattr(self.app_window, "_llm_splitter_restore", {})
            if isinstance(llm_state, dict) and llm_state.get("active"):
                self.app_window.set_llm_chat_splitter_fullscreen(False)
            self._fullscreen_restore = (list(splitter.sizes()), left.minimumSize(), left.maximumSize(), splitter.childrenCollapsible(), splitter.isCollapsible(0))
            left.setMinimumWidth(0)
            left.setMaximumWidth(16777215)
            splitter.setChildrenCollapsible(True)
            splitter.setCollapsible(0, True)
            splitter.setSizes([0, max(1, sum(splitter.sizes()) or splitter.width())])
            self._set_fullscreen_button(True)
        else:
            self._restore_splitter(splitter, restore_sizes=True)

    def _restore_splitter(self, splitter, restore_sizes):
        if self._fullscreen_restore is None:
            return
        sizes, min_size, max_size, collapsible, left_collapsible = self._fullscreen_restore
        self._fullscreen_restore = None
        left = splitter.widget(0)
        left.setMinimumSize(min_size)
        left.setMaximumSize(max_size)
        splitter.setChildrenCollapsible(collapsible)
        splitter.setCollapsible(0, left_collapsible)
        if restore_sizes and sum(sizes) > 0:
            splitter.setSizes(sizes)
        self._set_fullscreen_button(False)

    def on_main_splitter_moved(self, *_):
        if self._fullscreen_restore is None:
            return
        splitter = self.app_window._main_splitter()
        if splitter is not None and splitter.count() >= 2 and splitter.sizes()[0] > 24:
            self._restore_splitter(splitter, restore_sizes=False)

    def on_main_tab_changed(self, *_):
        if not self._is_current_tab():
            self.set_fullscreen(False)
        else:
            QTimer.singleShot(0, self._load_selected)


    def shutdown(self):
        self._closing = True
        self.set_fullscreen(False)
        for _, widget in self._cache.values():
            try:
                widget.close()
            except Exception as exc:
                print('[video_tab] Tool shutdown failed:', exc)
