"""Independent, lazy-loaded host for FrameVision sound-generation engines.

Only navigation and widget lifetime live here. Each engine still owns its
inference, command building, queue submission and configuration.
"""
from __future__ import annotations
from helpers.fancy_banner import set_banner_group

import importlib
import json
import traceback
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QToolButton,
    QPushButton, QStyle, QSizePolicy, QScrollArea,
)

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_PATH = ROOT / 'presets' / 'setsave' / 'sound_tab.json'
@dataclass(frozen=True)
class SoundTool:
    key: str
    name: str
    module: str
    factory: str
    hide_ids: tuple[str, ...]
    widget_attr: str
    description: str = ""
    category: str = "model"

    @property
    def label(self):
        return f"{self.name} — {self.description}" if self.description else self.name


TOOLS = (
    SoundTool('ace_music_flash', 'ACE Music V1 Flash', 'ace_music_gui', 'AceMusicFlashContentPane', ('ace_music_flash',), '_ace_flash_widget', 'Create music'),
    SoundTool('ace_step_15', 'ACE-Step 1.5', 'ace_step_15', 'AceStep15ContentPane', ('ace_step_15',), '_ace_widget', 'Create music'),
    SoundTool('yue2', 'YuE2', 'yue2', 'Yue2Pane', ('yue2', 'yue_2'), '_yue_widget', 'Create music'),
    SoundTool('auk', 'AuK-Flash', 'auk_helper', 'AuKHelperWidget', ('auk',), '_auk_widget', 'Text to Speech / Audio Studio', 'model'),
    SoundTool('dotstts', 'dots.tts', 'dotstts', 'DotsTtsTab', ('dotstts',), '_dots_widget', 'Text to Speech', 'model'),
    SoundTool('qwentts', 'Qwen 3 TTS', 'qwentts_ui', 'MainWindow', ('qwentts', 'qwen3_tts'), '_qwentts_widget', 'Text to Speech', 'model'),
    SoundTool('sfxgen', 'Stable Audio 3 Small-SFX', 'sfx_gen', 'SFXGen', ('sfxgen', 'sfx_gen'), '_sfxgen_widget', 'AI Sound Effects', 'model'),
    SoundTool('sound_design_studio', 'Sound Design Studio', 'sound_design_studio', 'SoundDesignStudio', ('sound_design_studio',), '_sound_design_widget', 'Create & edit sounds', 'tool'),
    SoundTool('sound_edit', 'Sound Edit', '', '', (), '_sound_edit_widget', 'Mini Audacity-style editor', 'tool'),
    SoundTool('sound_mixer', 'Sound Mixer', '', '', (), '_sound_mixer_widget', 'Combine multiple sound sources with video', 'tool'),
    SoundTool('whisper', 'Whisper Lab', '', '', ('whisper',), '_whisper_widget', 'Speech to Text', 'model'),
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
    return key if key in BY_KEY else 'ace_step_15'


def _hidden_ids():
    from helpers import remove_hide
    return set(remove_hide.runtime_hidden_ids())


def _import_tool(tool):
    return getattr(importlib.import_module('helpers.' + tool.module), tool.factory)


class SoundGenerationPane(QWidget):
    def __init__(self, app_window):
        super().__init__(app_window)
        self.app_window = self.main = app_window
        self.setObjectName('tab_sound')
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
        self.engine_combo.setToolTip('Select a sound model or tool.')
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
        self._empty = QLabel('Select a sound model or tool', self._body)
        self._empty.setWordWrap(True)
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._active_page = self._empty
        self._body_layout.addWidget(self._empty, 1)
        self.engine_combo.currentIndexChanged.connect(self._selection_changed)
        self.refresh_hidden_tools(force=True)
        # Hide/Unhide is applied on restart; no live polling.

    def _save_engine(self, key):
        try:
            SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = SETTINGS_PATH.with_suffix('.json.tmp')
            tmp.write_text(json.dumps({'engine': key}, indent=2) + '\n', encoding='utf-8')
            tmp.replace(SETTINGS_PATH)
        except OSError as exc:
            print('[sound_tab] Could not save selection:', exc)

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
            print('[sound_tab] Could not read hide state:', exc)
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
                    # FrameVision can expose either the model or its root item.
                    # Decoration is optional; never let it prevent the tab loading.
                    row_index = self.engine_combo.count() - 1
                    try:
                        model = self.engine_combo.model()
                        item_at = getattr(model, 'item', None)
                        child_at = getattr(model, 'child', None)
                        heading = (item_at(row_index, 0) if callable(item_at)
                                   else child_at(row_index, 0) if callable(child_at)
                                   else None)
                        if heading is not None:
                            heading.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                            font = heading.font()
                            font.setBold(True)
                            heading.setFont(font)
                            heading.setFlags(Qt.ItemFlag.NoItemFlags)
                        else:
                            self.engine_combo.removeItem(row_index)
                    except Exception:
                        # Keep a separator even if the custom dropdown cannot style headings.
                        self.engine_combo.removeItem(row_index)
                    for t in visible:
                        if t.category == 'tool':
                            self.engine_combo.addItem(t.label, t.key)
                if visible:
                    visible_keys = {t.key for t in visible}
                    preferred = next((key for key in (old, self._preferred_key, 'ace_step_15')
                                      if key in visible_keys), None)
                    if preferred is None:
                        preferred = next((t.key for t in visible if t.category == 'model'), visible[0].key)
                    self.engine_combo.setCurrentIndex(self.engine_combo.findData(preferred))
                else:
                    self.engine_combo.addItem('All sound models and tools hidden', None)
                self.engine_combo.setEnabled(bool(visible))
            finally:
                self.engine_combo.blockSignals(previous)
            if not visible:
                self._active_key = None
                self._empty.setText('All sound models and tools are hidden. Unhide an entry in Remove / Hide.')
                self._display(self._empty)
            elif self._active_page is self._empty:
                self._empty.setText('Loading sound model or tool…')
        self._sync_tab_visibility()
        if self._is_current_tab() and self.isVisible() and self.engine_combo.currentData() != self._active_key:
            self._load_selected()

    def select_engine(self, key):
        index = self.engine_combo.findData(key)
        if index >= 0:
            self.engine_combo.setCurrentIndex(index)

    def import_into_sound_studio(self, path):
        from PySide6.QtWidgets import QMessageBox
        key = 'sound_design_studio'
        if self.engine_combo.findData(key) < 0:
            QMessageBox.information(self, 'Sound Design Studio', 'Unhide Sound Design Studio first.')
            return
        self.select_engine(key)
        self._load_selected()
        entry = self._cache.get(key)
        if entry is None:
            QMessageBox.warning(self, 'Sound Design Studio', 'The studio could not be loaded.')
            return
        _, studio = entry
        if studio.busy or studio.batch:
            QMessageBox.information(self, 'Sound Design Studio', 'Wait for the current render to finish before importing.')
            return
        studio.import_files([path])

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
            if not tool.module:
                # Preserve the original Tools pane's callback owner, including
                # current-media lookup, queue submission and remembered settings.
                scroll = QScrollArea(page)
                scroll.setWidgetResizable(True)
                scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
                scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
                widget = self.app_window.tools.mount_sound_section(tool.key, scroll)
                scroll.setWidget(widget)
                layout.addWidget(scroll, 1)
            elif tool.key == 'qwentts':
                widget = _import_tool(tool)()
                widget.setParent(page)
                widget.setWindowFlags(Qt.WindowType.Widget)
                scroll = QScrollArea(page)
                scroll.setWidgetResizable(True)
                scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
                scroll.setWidget(widget)
                layout.addWidget(scroll, 1)
            else:
                factory = _import_tool(tool)
                widget = factory(parent=page)
                layout.addWidget(widget, 1)
            set_banner_group(widget, 'sound')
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
            page_key = key
            if page_key not in self._cache:
                self._cache[page_key] = self._new_page(tool)
            page, widget = self._cache[page_key]
            self._active_key = key
            self._display(page)
        except Exception as exc:
            traceback.print_exc()
            page = QWidget(self._body)
            layout = QVBoxLayout(page)
            label = QLabel(f'Could not load {tool.name}.\n\n{type(exc).__name__}: {exc}\n\nCheck the helper and installation.', page)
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
        self.fullscreen_button.setToolTip("Restore media pane" if active else "Fullscreen Sound (hide media pane)")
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
                if hasattr(widget, "shutdown"):
                    widget.shutdown()
                widget.close()
            except Exception as exc:
                print('[sound_tab] Tool shutdown failed:', exc)
