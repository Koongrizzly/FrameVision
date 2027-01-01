"""Compact, lazy-loaded host for FrameVision production workflows."""
from helpers.fancy_banner import set_banner_group
from pathlib import Path
import json
import traceback
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QComboBox,
                               QToolButton, QLabel, QPushButton, QStyle, QSizePolicy, QScrollArea)

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_PATH = ROOT / 'presets' / 'setsave' / 'production.json'
TOOLS = (
    ('beat_synced_visuals', 'Beat-synced Visuals', ''),
    ('beatsyncfx', 'BeatSyncFX', 'Effects & Lyric studio for finished video'),
    ('bloodmotion', 'BloodMotion', 'Create and revise animations with a local model'),
    ('music_clip', 'Music Clip Creator', '3 music video creation tools'),
    ('planner', 'Planner', 'Automated long story creation'),
    ('timeline_director', 'Timeline Director', 'MiniMax H3 movie creation tool'),
    ('timeline_editor', 'Timeline Editor', 'Mini Openshot clone'),
    ('transition_video', 'Transition Video', 'Add transition effects between clips'),
    ('video_text_overlay', 'Video Text Overlay', ''),
)
TOOL_NAMES = {key: name for key, name, description in TOOLS}
MIGRATED_TOOLS = {'beatsyncfx', 'beat_synced_visuals', 'transition_video', 'video_text_overlay'}


class ProductionPane(QWidget):
    def __init__(self, app_window):
        super().__init__(app_window)
        self.app_window = self.main = app_window
        self.setObjectName('tab_production')
        self.setProperty('_fv_skip_restore', True)
        self.setProperty('_fv_skip_snapshot', True)
        self._cache = {}
        self._active_key = None
        self._loading = False
        self._closing = False
        self._fullscreen_restore = None
        self._error_page = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(2)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.tool_combo = QComboBox(self)
        self.tool_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for key, name, description in sorted(TOOLS, key=lambda x: x[1].casefold()):
            self.tool_combo.addItem(f"{name} — {description}" if description else name, key)
        self.selector_label = QLabel("Select tool:", self)
        self.selector_label.setBuddy(self.tool_combo)
        row.addWidget(self.selector_label)
        row.addWidget(self.tool_combo, 1)
        self.fullscreen_button = QToolButton(self)
        self.fullscreen_button.setAutoRaise(True)
        self.fullscreen_button.setCheckable(True)
        self._set_fullscreen_button(False)
        self.fullscreen_button.clicked.connect(self.set_fullscreen)
        row.addWidget(self.fullscreen_button)
        outer.addLayout(row)
        self._body = QWidget(self)
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(0, 0, 0, 0)
        self._body_layout.setSpacing(0)
        outer.addWidget(self._body, 1)
        self._active_page = QLabel('Select a production tool', self._body)
        self._active_page.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._body_layout.addWidget(self._active_page, 1)
        key = 'planner'
        try:
            key = json.loads(SETTINGS_PATH.read_text(encoding='utf-8')).get('tool', key)
        except (OSError, ValueError, AttributeError):
            pass
        self.tool_combo.setCurrentIndex(max(0, self.tool_combo.findData(key)))
        self.tool_combo.currentIndexChanged.connect(self._selection_changed)

    def select_tool(self, key):
        index = self.tool_combo.findData(key)
        if index >= 0:
            self.tool_combo.setCurrentIndex(index)

    def _selection_changed(self, *_):
        try:
            SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = SETTINGS_PATH.with_suffix('.tmp')
            tmp.write_text(json.dumps({'tool': self.tool_combo.currentData()}, indent=2), encoding='utf-8')
            tmp.replace(SETTINGS_PATH)
        except OSError as exc:
            print('[production] Could not save selection:', exc)
        self._load_selected()

    def _is_current_tab(self):
        return self.app_window.tabs.currentWidget() is self

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self._load_selected)

    def _pause_beatsyncfx(self):
        if self._active_key == 'beatsyncfx':
            editor = getattr(self.app_window.tools, '_beatsyncfx_widget', None)
            if editor is not None:
                editor.host_pause()

    def _display(self, page):
        if self._active_page is not page:
            self._pause_beatsyncfx()
            if self._active_key == 'bloodmotion':
                self._active_page.pause_preview()
            self._active_page.hide()
            self._body_layout.removeWidget(self._active_page)
            self._active_page = page
            self._body_layout.addWidget(page, 1)
        page.show()
        if self._error_page is not None and self._error_page is not page:
            self._error_page.deleteLater()
            self._error_page = None

    def _new_page(self, key):
        if key in MIGRATED_TOOLS:
            scroll = QScrollArea(self._body)
            scroll.setWidgetResizable(True)
            scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            try:
                widget = self.app_window.tools.mount_production_section(key, scroll)
                scroll.setWidget(widget)
                for inner in widget.findChildren(QScrollArea):
                    if inner.verticalScrollBarPolicy() != Qt.ScrollBarPolicy.ScrollBarAlwaysOff:
                        inner.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
                return scroll
            except Exception:
                scroll.deleteLater()
                raise
        if key == 'bloodmotion':
            from helpers.bloodmotion import MotionWindow
            widget = MotionWindow(self.app_window)
            widget.setObjectName('tab_bloodmotion')
        elif key == 'planner':
            from helpers.planner import PlannerPane
            widget = PlannerPane(self.app_window)
            widget.setObjectName('tab_planner')
            self.app_window.planner = widget
        elif key == 'music_clip':
            from helpers.auto_music_sync import OneClickVideoClipTab
            widget = OneClickVideoClipTab(main=self.app_window, parent=self.app_window)
            widget.setObjectName('music_clip_creator_tab')
            self.app_window.music_clip_creator = widget
        elif key == 'timeline_director':
            from helpers.timeline_director_fv import TimelineDirectorPane
            widget = TimelineDirectorPane(self.app_window)
            self.app_window.timeline_director = widget.timeline_widget
        elif key == 'timeline_editor':
            from helpers.timeline_editor import TimelineEditorWindow
            widget = TimelineEditorWindow(self.app_window, embedded=True)
            widget.setObjectName('tab_timeline_editor')
            self.app_window.timeline_editor = widget
        else:
            raise ValueError(f'Unknown production tool: {key}')
        set_banner_group(widget, 'production')
        widget.setParent(self._body)
        widget.setWindowFlags(Qt.WindowType.Widget)
        return widget

    def _load_selected(self):
        if self._loading or self._closing or not self.isVisible() or not self._is_current_tab():
            return
        key = self.tool_combo.currentData()
        if key == self._active_key and self._error_page is None:
            return
        self._loading = True
        try:
            if key not in self._cache:
                self._cache[key] = self._new_page(key)
            self._display(self._cache[key])
            self._active_key = key
        except Exception as exc:
            traceback.print_exc()
            page = QWidget(self._body)
            layout = QVBoxLayout(page)
            label = QLabel(f'Could not load {TOOL_NAMES.get(key, key)}.\n\n{type(exc).__name__}: {exc}', page)
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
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
        if self.tool_combo.currentData() != key:
            QTimer.singleShot(0, self._load_selected)

    def _set_fullscreen_button(self, active):
        previous = self.fullscreen_button.blockSignals(True)
        self.fullscreen_button.setChecked(bool(active))
        icon = QStyle.StandardPixmap.SP_TitleBarNormalButton if active else QStyle.StandardPixmap.SP_TitleBarMaxButton
        self.fullscreen_button.setIcon(self.style().standardIcon(icon))
        self.fullscreen_button.setToolTip("Restore media pane" if active else "Fullscreen Production (hide media pane)")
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
        if self._active_key == 'bloodmotion' and not self._is_current_tab():
            self._active_page.pause_preview()
        if not self._is_current_tab():
            self._pause_beatsyncfx()
            self.set_fullscreen(False)
        else:
            QTimer.singleShot(0, self._load_selected)


    def shutdown(self):
        self._closing = True
        self.set_fullscreen(False)
        for widget in self._cache.values():
            try:
                widget.close()
            except Exception as exc:
                print("[production] Tool shutdown failed:", exc)
