
try:
    from runtime.tool_preferences import tool_preferences
except ModuleNotFoundError:
    # Also support launching this helper directly from its own directory.
    import sys as _tool_pref_sys
    from pathlib import Path as _ToolPrefPath
    _tool_pref_sys.path.insert(0, str(_ToolPrefPath(__file__).resolve().parents[1]))
    from runtime.tool_preferences import tool_preferences

from helpers.fancy_banner import install_fancy_banner
from PySide6.QtWidgets import QMessageBox, QStyle
import subprocess
# helpers/tools_tab.py — extracted Tools pane (modular)
import os, re, subprocess, sys
from pathlib import Path
from helpers.background import install_background_tool
from helpers.meme_tool import MemeToolPane
from helpers.trim_tool import install_trim_tool
from helpers.cropper import install_cropper_tool
from helpers.audiotool import install_audio_tool
from helpers.prompt import install_prompt_tool
from helpers.renam import RenamPane
from helpers.batch import BatchSelectDialog
from helpers.frames import install_frames_tool
from helpers.musicedit import MusicEditWidget
from helpers.whisper import WhisperWidget
from helpers.metadata import MetadataEditorWidget

import re

def _slug_title(t:str)->str:
    try:
        return re.sub(r'[^a-z0-9]+','_', (t or '').lower()).strip('_')
    except Exception:
        return 'section'
# Ensure widget classes are imported for use below
from PySide6.QtWidgets import QSpinBox, QSlider, QHBoxLayout, QMessageBox
from PySide6.QtCore import Qt, QPropertyAnimation, QEasingCurve, QSettings, QTimer, QEvent
from PySide6.QtCore import QDate, QTime, QDateTime
from PySide6.QtCore import Signal, QMimeData
from PySide6.QtGui import QDrag
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSlider, QPushButton, QFormLayout, QSizePolicy, QToolButton, QGroupBox, QLineEdit, QComboBox, QCheckBox, QMessageBox, QFileDialog)

from PySide6.QtWidgets import QPlainTextEdit, QTextEdit, QRadioButton, QDateEdit, QTimeEdit, QDateTimeEdit, QMessageBox
def _fv_startup_lazy_load_tools_enabled() -> bool:
    """Return Settings > Fast startup / load some tools when opened.

    False = full startup / eager-load supported heavy tools.
    True  = fast startup / lazy-load supported heavy tools.
    """
    try:
        return bool(QSettings("FrameVision", "FrameVision").value("startup_lazy_load_tools", False, type=bool))
    except Exception:
        pass
    try:
        from helpers.framevision_app import config as _cfg
        return bool((_cfg or {}).get("startup_lazy_load_tools", False))
    except Exception:
        return False

from helpers import gif as gif_backend

# --- Safe imports for shared paths/constants ---
try:
    from helpers.framevision_app import ROOT, OUT_VIDEOS, OUT_TRIMS, OUT_SHOTS, OUT_TEMP
except Exception:
    from pathlib import Path as _Path
    ROOT = _Path('.').resolve()
    BASE = ROOT
    OUT_VIDEOS = BASE/'output'/'video'
    OUT_TRIMS  = BASE/'output'/'video'/'trims'
    OUT_SHOTS  = BASE/'output'/'screenshots'
    OUT_TEMP   = BASE/'output'/'_temp'

# Optional model visibility is fixed for the lifetime of this process.
def _optional_hide_state():
    try:
        from helpers.remove_hide import runtime_hidden_ids
        return {"hidden_ids": runtime_hidden_ids()}
    except Exception:
        return {"hidden_ids": []}

def _optional_hide_is_hidden(entry_id: str) -> bool:
    return entry_id in _optional_hide_state()["hidden_ids"]

# --- Normalize trims output folder (new default) ---
try:
    OUT_TRIMS = (OUT_VIDEOS / 'trims')
except Exception:
    try:
        OUT_TRIMS = ROOT/'output'/'video'/'trims'
    except Exception:
        pass
try:
    OUT_TRIMS.mkdir(parents=True, exist_ok=True)
except Exception:
    pass

try:
    OUT_REVERSE
except Exception:
    try:
        OUT_REVERSE = ROOT/'output'/'video'/'reverse'
    except Exception:
        from pathlib import Path as _Path
        OUT_REVERSE = _Path('output')/'video'/'reverse'


try:
    OUT_SLOW_FAST
except Exception:
    try:
        OUT_SLOW_FAST = ROOT/'output'/'video'/'slow_fast'
    except Exception:
        from pathlib import Path as _Path
        OUT_SLOW_FAST = _Path('output')/'video'/'slow_fast'

try:
    OUT_SLOW_FAST.mkdir(parents=True, exist_ok=True)
except Exception:
    pass


def ffmpeg_path():
    """Resolve ffmpeg, preferring app-local presets/bin first, then bin, then PATH."""
    exe = "ffmpeg.exe" if os.name=="nt" else "ffmpeg"
    candidates = [
        ROOT/"presets"/"bin"/exe,
        ROOT/"bin"/exe,
        "ffmpeg",
    ]
    for c in candidates:
        try:
            subprocess.check_output([str(c), "-version"], stderr=subprocess.STDOUT)
            return str(c)
        except Exception:
            continue
    return "ffmpeg"


try:
    from helpers.videotext import videotextPane
except Exception as _e:
    print("[framevision] videotext tool import failed:", _e)
    videotextPane = None

# --- HeartMuLa (removed from Tools tab) ---
HeartMuLaUI = None

def ffprobe_path():
    """Resolve ffprobe, preferring app-local presets/bin first, then bin, then PATH."""
    exe = 'ffprobe.exe' if os.name=='nt' else 'ffprobe'
    candidates = [
        ROOT/"presets"/"bin"/exe,
        ROOT/"bin"/exe,
        'ffprobe',
    ]
    for c in candidates:
        try:
            subprocess.check_output([str(c), '-version'], stderr=subprocess.STDOUT)
            return str(c)
        except Exception:
            continue
    return 'ffprobe'

def probe_media(path: Path):
    info = {"width": None, "height": None, "fps": None, "duration": None, "size": None}
    try:
        out = subprocess.check_output([ ffprobe_path(), "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,avg_frame_rate",
            "-show_entries", "format=duration,size",
            "-of", "default=noprint_wrappers=1:nokey=0",
            str(path) ], stderr=subprocess.STDOUT, universal_newlines=True)
        for line in out.splitlines():
            if line.startswith("width="): info["width"] = int(line.split("=")[1])
            if line.startswith("height="): info["height"] = int(line.split("=")[1])
            if line.startswith("avg_frame_rate="):
                fr = line.split("=")[1]
                if "/" in fr:
                    n,d = fr.split("/")
                    if float(d)!=0: info["fps"] = round(float(n)/float(d),2)
            if line.startswith("duration="):
                try: info["duration"] = float(line.split("=")[1])
                except: pass
            if line.startswith("size="):
                try: info["size"] = int(line.split("=")[1])
                except: pass
    except Exception:
        pass
    return info


def has_audio(path: Path) -> bool:
    """Return True if the media file has at least one audio stream."""
    try:
        out = subprocess.check_output([
            ffprobe_path(), "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=index",
            "-of", "csv=p=0",
            str(path)
        ], stderr=subprocess.STDOUT, universal_newlines=True)
        return bool((out or "").strip())
    except Exception:
        return False

# --- Themes (QSS condensed for size)
QSS_DAY = """
QWidget { background:#f3f7fb; color:#111; }
QPushButton { background:#e8f0ff; border:1px solid #a8c4ff; border-radius:8px; padding:6px 10px; }
QPushButton:hover { background:#dbe7ff; }
QPushButton:pressed { background:#cbd9fb; }
QMenuBar, QMenu { background:#f3f7fb; color:#111; }
QMenu::item:selected { background:#e0e8ff; }
QGroupBox { background:transparent; border:1px solid #cfd8ea; border-radius:8px; margin-top:8px; }
QScrollArea, QScrollArea > QWidget > QWidget { background:#f3f7fb; }
QTabWidget::pane { background:#f3f7fb; border:1px solid #cfd8ea; border-radius:10px; }
QTabBar::tab { background:#e9effa; color:#111; padding:6px 12px; border:1px solid #cfd8ea; border-bottom: none; border-top-left-radius:10px; border-top-right-radius:10px; margin-right:4px; }
QTabBar::tab:selected { background:#ffffff; }
QTabBar::tab:hover { background:#f6fbff; }
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox { background:#ffffff; color:#111; border:1px solid #cfd8ea; border-radius:8px; padding:4px 6px; }
QListView, QTreeView, QTableView { background:#ffffff; color:#111; border:1px solid #cfd8ea; border-radius:8px; }
QSlider::groove:horizontal { height:6px; background:#c9cfd9; border-radius:3px; }
QSlider::handle:horizontal { width:14px; background:#6a8cff; border:1px solid #3d5bd6; margin:-5px 0; border-radius:7px; }
QToolTip { background:#ffffff; color:#111; border:1px solid #a8c4ff; }
QMenuBar::item { background:#f3f7fb; color:#111; padding:4px 8px; }
QMenuBar::item:selected { background:#e0e8ff; }
QMenuBar::item:pressed { background:#e0e8ff; }

"""
QSS_EVENING = """


QWidget { background:#808080; color:#e7eefc; }              /* dark gray */
QPushButton { background:#2b3540; color:#e7eefc; border:1px solid #3a4a58; border-radius:12px; padding:8px 12px; }
QPushButton:hover { background:#34404c; }
QPushButton:pressed { background:#2a333d; }
QMenuBar, QMenu { background:#808080; color:#e7eefc; }
QMenu::item:selected { background:#2b3540; }
QGroupBox { background:transparent; border:1px solid #2f3a45; border-radius:10px; margin-top:8px; }
QScrollArea, QScrollArea > QWidget > QWidget { background:#808080; }
QTabWidget::pane { background:#808080; border:1px solid #2f3a45; border-radius:10px; }
QTabBar::tab { background:#222a33; color:#e7eefc; padding:6px 12px; border:1px solid #2f3a45; border-bottom:none; border-top-left-radius:10px; border-top-right-radius:10px; margin-right:4px; }
QTabBar::tab:selected { background:#2b3540; }
QTabBar::tab:hover { background:#2a333d; }
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox { background:#141920; color:#e7eefc; border:1px solid #2f3a45; border-radius:10px; padding:4px 6px; }
QListView, QTreeView, QTableView { background:#141920; color:#e7eefc; border:1px solid #2f3a45; border-radius:10px; }
QSlider::groove:horizontal { height:6px; background:#26303a; border-radius:3px; }
QSlider::handle:horizontal { width:14px; background:#49617a; border:1px solid #394d62; margin:-5px 0; border-radius:7px; }
QToolTip { background:#222a33; color:#e7eefc; border:1px solid #3a4a58; }
QMenuBar::item { background:#1a1f26; color:#e7eefc; padding:4px 8px; }
QMenuBar::item:selected { background:#2b3540; }
QMenuBar::item:pressed { background:#2b3540; }



"""
QSS_NIGHT = """
QWidget { background:#0b1118; color:#d8e6ff; }
QPushButton { background:#0f1b2a; color:#d8e6ff; border:1px solid #1f2e45; border-radius:12px; padding:8px 12px; }
QPushButton:hover { background:#122136; }
QPushButton:pressed { background:#0e1a2a; }
QMenuBar, QMenu { background:#0b1118; color:#d8e6ff; }
QMenu::item:selected { background:#142238; }
QGroupBox { background:transparent; border:1px solid #1a2a40; border-radius:10px; margin-top:8px; }
QScrollArea, QScrollArea > QWidget > QWidget { background:#0b1118; }
QTabWidget::pane { background:#0b1118; border:1px solid #1a2a40; border-radius:10px; }
QTabBar::tab { background:#0f1926; color:#d8e6ff; padding:6px 12px; border:1px solid #1a2a40; border-bottom:none; border-top-left-radius:10px; border-top-right-radius:10px; margin-right:4px; }
QTabBar::tab:selected { background:#142238; }
QTabBar::tab:hover { background:#122136; }
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox { background:#0b141f; color:#d8e6ff; border:1px solid #1a2a40; border-radius:10px; padding:4px 6px; }
QListView, QTreeView, QTableView { background:#0b141f; color:#d8e6ff; border:1px solid #1a2a40; border-radius:10px; }
QSlider::groove:horizontal { height:6px; background:#12213a; border-radius:3px; }
QSlider::handle:horizontal { width:14px; background:#1f3963; border:1px solid #12213a; margin:-5px 0; border-radius:7px; }
QToolTip { background:#0f1b2a; color:#d8e6ff; border:1px solid #1f2e45; }
QMenuBar::item { background:#0b1118; color:#d8e6ff; padding:4px 8px; }
QMenuBar::item:selected { background:#142238; }
QMenuBar::item:pressed { background:#142238; }

"""


class CollapsibleSection(QWidget):
    def __init__(self, title: str, parent=None, expanded=False):
        super().__init__(parent)
        try:
            self.setObjectName('sec_' + _slug_title(title))
        except Exception:
            pass
        self._expanded = bool(expanded)
        self.toggle = QToolButton(self)
        self.toggle.setStyleSheet("QToolButton { border:none; text-align:left; padding-left:0px; }")
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        try:
            self.toggle.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        except Exception:
            pass
        self.toggle.setArrowType(Qt.DownArrow if self._expanded else Qt.RightArrow)
        self.toggle.setText(title)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(self._expanded)

        # --- Reorder grip (shown only when reorder mode is enabled) ---
        self.title = title
        self._reorder_enabled = False
        self._drag_press_pos = None
        self.grip = QLabel("⠿", self)
        try:
            self.grip.setObjectName("reorder_grip")
        except Exception:
            pass
        self.grip.setFixedWidth(18)
        self.grip.setAlignment(Qt.AlignCenter)
        self.grip.setToolTip("Drag to reorder tools")
        self.grip.setCursor(Qt.ArrowCursor)
        self.grip.setVisible(False)
        self.grip.installEventFilter(self)

        self.header = QWidget(self)
        hlay = QHBoxLayout(self.header)
        hlay.setContentsMargins(0,0,0,0)
        hlay.setSpacing(6)
        try:
            hlay.setAlignment(Qt.AlignLeft)
        except Exception:
            pass
        hlay.addWidget(self.grip, 0)
        hlay.addWidget(self.toggle, 1)

        self.content = QWidget(self)
        self.content.setLayout(QVBoxLayout()); self.content.layout().setSpacing(8)
        self.content.layout().setContentsMargins(12, 6, 12, 12)
        self.content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.content.setVisible(self._expanded)
        self.content.setMaximumHeight(16777215 if self._expanded else 0)

        self.anim = QPropertyAnimation(self.content, b"maximumHeight", self)
        self.anim.setDuration(160)
        self.anim.finished.connect(self._on_anim_finished)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6,6,6,6)
        lay.setSpacing(6)
        lay.addWidget(self.header)
        lay.addWidget(self.content)

        def _on_toggled(on):
            self._expanded = on
            self.toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)

            # Critical: when collapsed, ensure the content does not reserve space in layouts.
            if not on:
                try:
                    self.content.setMinimumHeight(0)
                except Exception:
                    pass

            self.content.setVisible(True)  # visible during animation
            start = self.content.maximumHeight()

            if on:
                min_h = 0
                try:
                    min_h = int(self.content.property("expand_min_h") or 0)
                except Exception:
                    min_h = 0
                if not min_h:
                    try:
                        lay0 = self.content.layout()
                        if lay0 is not None and lay0.count() > 0:
                            w0 = lay0.itemAt(0).widget()
                            if w0 is not None:
                                min_h = int(w0.property("expand_min_h") or 0)
                    except Exception:
                        pass
                end = max(self.content.sizeHint().height(), min_h)
            else:
                end = 0

            self.anim.stop()
            self.anim.setStartValue(start)
            self.anim.setEndValue(end)
            self.anim.start()
        self.toggle.toggled.connect(_on_toggled)

    def _on_anim_finished(self):
        if self._expanded:
            self.content.setMaximumHeight(16777215)  # give natural height so scrollbars can appear
            min_h = 0
            try:
                min_h = int(self.content.property("expand_min_h") or 0)
            except Exception:
                min_h = 0
            if not min_h:
                try:
                    lay0 = self.content.layout()
                    if lay0 is not None and lay0.count() > 0:
                        w0 = lay0.itemAt(0).widget()
                        if w0 is not None:
                            min_h = int(w0.property("expand_min_h") or 0)
                except Exception:
                    pass
            if min_h:
                try:
                    self.content.setMinimumHeight(min_h)
                except Exception:
                    pass
        else:
            # Fully collapse without reserving layout space.
            try:
                self.content.setMinimumHeight(0)
            except Exception:
                pass
            self.content.setMaximumHeight(0)
            self.content.setVisible(False)

    def setContentLayout(self, layout):
        QWidget().setLayout(self.content.layout())
        self.content.setLayout(layout)
        if self._expanded:
            self.content.setMaximumHeight(16777215)
        else:
            self.content.setMaximumHeight(0)
    def setReorderEnabled(self, on: bool):
        """Show/hide the grip and enable drag-start only from the grip."""
        try:
            self._reorder_enabled = bool(on)
            self.grip.setVisible(self._reorder_enabled)
            self.grip.setCursor(Qt.OpenHandCursor if self._reorder_enabled else Qt.ArrowCursor)
        except Exception:
            pass

    def eventFilter(self, obj, event):
        # Only intercept events on the grip label while reorder mode is enabled.
        try:
            if obj is getattr(self, "grip", None) and getattr(self, "_reorder_enabled", False):
                et = event.type()
                if et == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
                    try:
                        self._drag_press_pos = event.position().toPoint()
                    except Exception:
                        self._drag_press_pos = event.pos()
                    try:
                        self.grip.setCursor(Qt.ClosedHandCursor)
                    except Exception:
                        pass
                    return True
                elif et == QEvent.MouseMove and self._drag_press_pos is not None:
                    try:
                        pos = event.position().toPoint()
                    except Exception:
                        pos = event.pos()
                    try:
                        dist = (pos - self._drag_press_pos).manhattanLength()
                    except Exception:
                        dist = 0
                    if dist >= QApplication.startDragDistance():
                        self._drag_press_pos = None
                        self._start_reorder_drag()
                        try:
                            self.grip.setCursor(Qt.OpenHandCursor)
                        except Exception:
                            pass
                        return True
                    return True
                elif et == QEvent.MouseButtonRelease:
                    self._drag_press_pos = None
                    try:
                        self.grip.setCursor(Qt.OpenHandCursor)
                    except Exception:
                        pass
                    return True
        except Exception:
            pass
        return super().eventFilter(obj, event)

    def _start_reorder_drag(self):
        try:
            drag = QDrag(self.grip)
            mime = QMimeData()
            mime.setData("application/x-framevision-tool-section", (self.title or "").encode("utf-8"))
            drag.setMimeData(mime)
            drag.exec(Qt.MoveAction)
        except Exception:
            pass



# --- Add safe helpers to expose expanded state for saving/restoring
def _cs_isChecked(self):
    try:
        return bool(self._expanded)
    except Exception:
        return False

def _cs_setChecked(self, on: bool):
    try:
        on = bool(on)
        # Drive via the toggle so animation/state stays consistent
        if getattr(self, '_expanded', None) is None:
            self._expanded = on
        if getattr(self, 'toggle', None) is not None:
            if self._expanded != on:
                self.toggle.setChecked(on)
            else:
                # ensure visuals are correct
                self.content.setVisible(on)
                self.toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        else:
            # Fallback: directly set
            self._expanded = on
    except Exception:
        pass

try:
    CollapsibleSection.isChecked = _cs_isChecked
    CollapsibleSection.setChecked = _cs_setChecked
except Exception:
    pass



class ToolsReorderHost(QWidget):
    """Drop target that reorders CollapsibleSection widgets inside the Tools scroll layout."""
    MIME = "application/x-framevision-tool-section"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._reorder_enabled = False
        self._pane = None
        self._layout = None
        try:
            self.setAcceptDrops(False)
        except Exception:
            pass

    def setContext(self, pane, layout):
        self._pane = pane
        self._layout = layout

    def setReorderEnabled(self, on: bool):
        self._reorder_enabled = bool(on)
        try:
            self.setAcceptDrops(self._reorder_enabled)
        except Exception:
            pass

    def dragEnterEvent(self, event):
        try:
            if self._reorder_enabled and event.mimeData().hasFormat(self.MIME):
                event.acceptProposedAction()
                return
        except Exception:
            pass
        try:
            event.ignore()
        except Exception:
            pass

    def dragMoveEvent(self, event):
        try:
            if self._reorder_enabled and event.mimeData().hasFormat(self.MIME):
                event.acceptProposedAction()
                return
        except Exception:
            pass
        try:
            event.ignore()
        except Exception:
            pass

    def dropEvent(self, event):
        try:
            if not (self._reorder_enabled and event.mimeData().hasFormat(self.MIME)):
                event.ignore()
                return

            try:
                raw = bytes(event.mimeData().data(self.MIME))
                title = raw.decode("utf-8", "ignore")
            except Exception:
                title = ""

            if not title or self._pane is None or self._layout is None:
                event.ignore()
                return

            w = None
            try:
                # Prefer a map keyed by the actual visible section titles.
                # (The remember-menu map uses friendlier names that don't always match the header text.)
                w = getattr(self._pane, "_reorder_by_title", {}).get(title, None)
            except Exception:
                w = None
            if w is None:
                # Fallback (older builds)
                try:
                    w = getattr(self._pane, "_sections_map", {}).get(title, None)
                except Exception:
                    w = None
            if w is None:
                event.ignore()
                return

            # Current widget order (ignore stretch/spacers)
            widgets = []
            for i in range(self._layout.count()):
                it = self._layout.itemAt(i)
                ww = it.widget() if it is not None else None
                if ww is not None and isinstance(ww, CollapsibleSection):
                    widgets.append(ww)

            if w not in widgets:
                event.ignore()
                return

            # Drop y position (Qt6: position(), Qt5: pos())
            try:
                y = event.position().toPoint().y()
            except Exception:
                y = event.pos().y()

            # Remove moving widget from list, then compute insertion index
            widgets_wo = [x for x in widgets if x is not w]
            insert_at = len(widgets_wo)
            for i, ww in enumerate(widgets_wo):
                cy = ww.y() + (ww.height() / 2.0)
                if y < cy:
                    insert_at = i
                    break

            new_order = list(widgets_wo)
            new_order.insert(insert_at, w)

            # Rebuild layout in the new order (keep widgets alive)
            # Remove widgets
            for ww in widgets:
                try:
                    self._layout.removeWidget(ww)
                except Exception:
                    pass
            # Remove trailing stretch/spacers
            for i in reversed(range(self._layout.count())):
                it = self._layout.itemAt(i)
                if it is not None and it.spacerItem() is not None:
                    try:
                        self._layout.removeItem(it)
                    except Exception:
                        pass

            for ww in new_order:
                self._layout.addWidget(ww)
            self._layout.addStretch(1)

            try:
                self._pane._save_tools_order()
            except Exception:
                pass

            event.acceptProposedAction()
        except Exception:
            try:
                event.ignore()
            except Exception:
                pass


class InstantToolsPane(QWidget):
    def __init__(self, main, parent=None):
        super().__init__(parent)
        self.main = main
        self.app_window = main
        self.setObjectName("tab_tools")
        self._fullscreen_restore = None
        self._explorer_page = None
        self._tool_selection_path = Path(__file__).resolve().parents[1] / "presets" / "setsave" / "tools_tab.json"

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0,0,0,0)
        outer.setSpacing(12)

        # Compact workspace selector, matching the other main tabs.
        outer.setSpacing(2)
        self._workspace_layout = outer
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        self.tool_combo = QComboBox(self)
        self.tool_combo.setObjectName("tools_workspace_selector")
        self.tool_combo.setProperty("_fv_own_settings", True)
        self.tool_combo.setProperty("_fv_skip_snapshot", True)
        self.tool_combo.setProperty("_fv_skip_restore", True)
        self.tool_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.tool_combo.setMinimumContentsLength(12)
        self.tool_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.selector_label = QLabel("Select tool:", self)
        self.selector_label.setBuddy(self.tool_combo)
        bar.addWidget(self.selector_label)
        bar.addWidget(self.tool_combo, 1)
        self.fullscreen_button = QToolButton(self)
        self.fullscreen_button.setAutoRaise(True)
        self.fullscreen_button.setCheckable(True)
        self._set_fullscreen_button(False)
        self.fullscreen_button.clicked.connect(self.set_fullscreen)
        bar.addWidget(self.fullscreen_button)
        outer.addLayout(bar)

        # --- Global remember toggle for Tools tab ---
        try:
            self._qs = tool_preferences('tools')
        except Exception:
            from PySide6.QtCore import QSettings as _QS
            self._qs = tool_preferences('tools')
        try:
            remember_enabled = bool(self._qs.value("ToolsPane/remember_enabled", True, type=bool))
        except Exception:
            remember_enabled = True
        topbar = QHBoxLayout(); topbar.setContentsMargins(0,0,0,0); topbar.addStretch(1)
        try:
            self.cb_remember = QCheckBox("Remember settings"); self.cb_remember.setChecked(remember_enabled)
            self.btn_remember_menu = QPushButton("Remember…")
            self.remember_menu = QMenu(self.btn_remember_menu)
            self.btn_remember_menu.setMenu(self.remember_menu)
            topbar.addWidget(self.cb_remember); topbar.addWidget(self.btn_remember_menu)
            outer.addLayout(topbar)
            self.cb_remember.toggled.connect(lambda v: self._qs.setValue("ToolsPane/remember_enabled", bool(v)))
        except Exception:
            pass

        # The dropdown is alphabetical; old drag ordering is no longer used.
        self._reorder_tools_enabled = False

        # --- Scroll container (shows vertical scrollbar only when needed) ---
        from PySide6.QtWidgets import QScrollArea
        self.tools_scroll = QScrollArea(self)
        self.tools_scroll.setWidgetResizable(True)
        self.tools_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.tools_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        _scroll_host = ToolsReorderHost(self.tools_scroll)
        root = QVBoxLayout(_scroll_host)
        root.setContentsMargins(0,0,0,0)
        root.setSpacing(10)

        # Reorder-drop host context
        self._tools_root_layout = root
        self._tools_reorder_host = _scroll_host
        try:
            _scroll_host.setContext(self, root)
        except Exception:
            pass

        self.tools_scroll.setWidget(_scroll_host)
        outer.addWidget(self.tools_scroll, 1)

        # --- Auto arrange width / prevent hidden horizontal scrolling ---
        # Sometimes touchpad/Qt can scroll the Tools area horizontally even when the bar is hidden,
        # making the left side look like it jumped off-screen. We hard-clamp horizontal scroll back
        # to 0 and keep the scroll-host at least as wide as the viewport.
        self._tools_scroll_host = _scroll_host
        self._install_tools_auto_width_guard()


# Sections
        sec_speed = CollapsibleSection("Slow motion - Speedup Video", expanded=False)
        sec_reverse = CollapsibleSection("Reverse video - Boomerang", expanded=False)
        sec_resize = CollapsibleSection("Resize/convert - Images/Video", expanded=False)
        sec_splitglue = CollapsibleSection("Video Split and glue together", expanded=False)
        sec_gif = CollapsibleSection("Create animated gifs from images or video", expanded=False)
        sec_extract = CollapsibleSection("Extract frames", expanded=False)
        sec_trim = CollapsibleSection("Video Trim Lab", expanded=False)
        # Advanced Compare is a direct workspace, like Media Explorer.
        self._advanced_compare_widget = None
        self._compare_page = QWidget(self)
        self._compare_page.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._compare_layout = QVBoxLayout(self._compare_page)
        self._compare_layout.setContentsMargins(0, 0, 0, 0)
        self._compare_placeholder = QLabel("Loading Advanced Compare…", self._compare_page)
        self._compare_placeholder.setWordWrap(True)
        self._compare_layout.addWidget(self._compare_placeholder)
        self._compare_retry = QPushButton("Retry Advanced Compare", self._compare_page)
        self._compare_layout.addWidget(self._compare_retry)
        self._compare_retry.clicked.connect(self._load_advanced_compare)
        outer.addWidget(self._compare_page, 1)
        self._compare_page.hide()
        sec_crop = CollapsibleSection("Cropping", expanded=False)
        sec_videotext = CollapsibleSection("Video Text Overlay", expanded=False)
        sec_transition_video = CollapsibleSection("Transition Video", expanded=False)
        sec_beatsyncvisuals = CollapsibleSection("Beat-synced visuals", expanded=False)
        sec_beatsyncfx = CollapsibleSection("BeatSyncFX", expanded=False)
        _bs_layout = QVBoxLayout()
        _bs_placeholder = QLabel("Loading BeatSyncFX…")
        _bs_placeholder.setWordWrap(True)
        _bs_layout.addWidget(_bs_placeholder)
        sec_beatsyncfx.setContentLayout(_bs_layout)
        self._beatsyncfx_widget = None
        def _load_beatsyncfx(on):
            if not on:
                if self._beatsyncfx_widget is not None:
                    self._beatsyncfx_widget.host_pause()
                return
            if self._beatsyncfx_widget is not None:
                return
            try:
                from helpers.beatsyncfx_bridge import create_widget
                editor = create_widget(self.main, sec_beatsyncfx.content, ROOT)
                self._beatsyncfx_widget = editor
                _bs_layout.removeWidget(_bs_placeholder)
                _bs_placeholder.hide()
                _bs_layout.addWidget(editor)
                sec_beatsyncfx.content.setProperty("expand_min_h", 850)
                sec_beatsyncfx.content.updateGeometry()
                sec_beatsyncfx.updateGeometry()
            except Exception as exc:
                _bs_placeholder.setText("BeatSyncFX could not load: " + str(exc) + "\nSelect Retry to try again.")
        self._load_production_beatsyncfx = _load_beatsyncfx
        sec_beatsyncfx.toggle.toggled.connect(_load_beatsyncfx)
        sec_describe = CollapsibleSection("Describe anything with Qwen3 VL", expanded=False)
        sec_lora_trainer = CollapsibleSection("LoRA Trainer", expanded=False)
        # Lazy-load the trainer only when this dropdown is opened. The embedded
        # trainer submits work to FrameVision's queue rather than spawning its own job.
        _lora_wrap = QWidget()
        _lora_layout = QVBoxLayout(_lora_wrap)
        _lora_layout.setContentsMargins(0, 0, 0, 0)
        _lora_placeholder = QLabel("Open this section to load the Ostris LoRA Trainer.")
        _lora_placeholder.setWordWrap(True)
        _lora_layout.addWidget(_lora_placeholder)
        sec_lora_trainer.setContentLayout(_lora_layout)
        self._lora_trainer_loaded = False

        def _load_lora_trainer(on=True):
            if not on or self._lora_trainer_loaded:
                return
            try:
                from helpers.ostris_lora_train import create_framevision_tools_widget
                trainer = create_framevision_tools_widget(sec_lora_trainer.content)
                try:
                    _lora_layout.removeWidget(_lora_placeholder)
                    _lora_placeholder.deleteLater()
                except Exception:
                    pass
                _lora_layout.addWidget(trainer, 1)
                self._lora_trainer_widget = trainer
                self._lora_trainer_loaded = True
                try:
                    sec_lora_trainer.content.setProperty("expand_min_h", 780)
                    sec_lora_trainer.content.setMaximumHeight(16777215)
                    sec_lora_trainer.content.updateGeometry()
                    sec_lora_trainer.updateGeometry()
                except Exception:
                    pass
            except Exception as exc:
                _lora_placeholder.setText(f"LoRA Trainer failed to load: {exc}")

        sec_lora_trainer.toggle.toggled.connect(_load_lora_trainer)
        self._describer_lazy_ready = False
        _desc_wrap = QWidget()
        _descl = QVBoxLayout(_desc_wrap)
        _descl.setContentsMargins(0, 0, 0, 0)
        _descl.setSpacing(6)

        if not _fv_startup_lazy_load_tools_enabled():
            # Full startup mode: restore the old eager behavior so Describer is
            # ready immediately after FrameVision opens.
            _desc = None
            try:
                from helpers.describer import DescriberWidget
                _desc = DescriberWidget()
                try:
                    _desc.setParent(self)
                except Exception:
                    pass
            except Exception:
                _desc = None
            if _desc is not None:
                try:
                    _desc.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
                except Exception:
                    pass
                try:
                    _desc.setMinimumHeight(560)
                except Exception:
                    pass
                _descl.addWidget(_desc, 1)
            else:
                _fallback = QLabel("Describe tool is unavailable (missing helpers/describer.py).")
                _fallback.setWordWrap(True)
                _descl.addWidget(_fallback)
        else:
            # Fast startup mode: keep Describer lazy so transformers/torch are
            # not imported during startup unless the user opens this section.
            _desc_state = {"loaded": False, "loading": False}
            _desc_label = QLabel(
                "Describer is not loaded yet.\n"
                "Open this section or click Load Describer to import it."
            )
            try:
                _desc_label.setWordWrap(True)
            except Exception:
                pass
            _desc_btn = QPushButton("Load Describer")
            try:
                _desc_btn.setToolTip("Load the Qwen3 VL Describer tool only when needed.")
            except Exception:
                pass
            _descl.addWidget(_desc_label)
            _descl.addWidget(_desc_btn)

            def _clear_describer_layout():
                try:
                    while _descl.count():
                        item = _descl.takeAt(0)
                        w = item.widget() if item is not None else None
                        if w is not None:
                            try:
                                w.setParent(None)
                            except Exception:
                                pass
                            try:
                                w.deleteLater()
                            except Exception:
                                pass
                except Exception:
                    pass

            def _load_describer_lazy():
                try:
                    if _desc_state.get("loaded") or _desc_state.get("loading"):
                        return
                    _desc_state["loading"] = True
                    try:
                        _desc_btn.setEnabled(False)
                        _desc_btn.setText("Loading Describer...")
                        _desc_label.setText("Loading Describer...")
                    except Exception:
                        pass

                    def _do_load_describer():
                        try:
                            from helpers.describer import DescriberWidget
                            _desc = DescriberWidget()
                            try:
                                _desc.setParent(self)
                            except Exception:
                                pass
                            try:
                                _desc.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
                            except Exception:
                                pass
                            try:
                                _desc.setMinimumHeight(560)
                            except Exception:
                                pass
                            _clear_describer_layout()
                            _descl.addWidget(_desc, 1)
                            _desc_state["loaded"] = True
                            try:
                                sec_describe.content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
                            except Exception:
                                pass
                        except Exception as e:
                            try:
                                _desc_label.setText(
                                    "Describer failed to load.\n\n"
                                    f"{e}"
                                )
                                _desc_btn.setText("Retry Load Describer")
                                _desc_btn.setEnabled(True)
                            except Exception:
                                pass
                        finally:
                            _desc_state["loading"] = False

                    try:
                        QTimer.singleShot(0, _do_load_describer)
                    except Exception:
                        _do_load_describer()
                except Exception:
                    try:
                        _desc_state["loading"] = False
                        _desc_btn.setEnabled(True)
                    except Exception:
                        pass

            try:
                _desc_btn.clicked.connect(_load_describer_lazy)
            except Exception:
                pass
            try:
                sec_describe.toggle.toggled.connect(
                    lambda on: _load_describer_lazy()
                    if bool(on) and bool(getattr(self, "_describer_lazy_ready", False))
                    else None
                )
            except Exception:
                pass

        sec_describe.setContentLayout(_descl)
        try:
            sec_describe.content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        except Exception:
            pass

        # Speech generators now belong to Sound and load only when selected.
        sec_qwen3tts = sec_dotstts = None

        sec_upscale = CollapsibleSection("Upscale Video and images", expanded=False)
        _upsc_wrap = QWidget(); _upscl = QVBoxLayout(_upsc_wrap); _upscl.setContentsMargins(0,0,0,0)
        _upscl.setSpacing(6)

        # IMPORTANT:
        # We used to have Upscale as a main tab. If a legacy "Upscale" tab still exists (even hidden),
        # it can fight with this Tools-embedded instance and cause settings/engine/model to appear stale.
        # So: if we find a legacy Upscale tab, we *move the existing upscaler pane here* and remove the tab.
        _upsc = None
        try:
            tabs = getattr(self.main, "tabs", None)
            if tabs is not None:
                for _i in range(tabs.count()):
                    try:
                        _nm = (tabs.tabText(_i) or "").strip().lower()
                    except Exception:
                        _nm = ""
                    if _nm == "upscale":
                        _w = tabs.widget(_i)
                        try:
                            tabs.removeTab(_i)
                        except Exception:
                            pass
                        # Extract actual pane (UpscTab wrapper uses .inner)
                        _inner = getattr(_w, "inner", None)
                        if _inner is not None:
                            try:
                                _inner.setParent(None)
                            except Exception:
                                pass
                            _upsc = _inner
                            try:
                                _w.setParent(None)
                                _w.deleteLater()
                            except Exception:
                                pass
                        else:
                            _upsc = _w
                        break
        except Exception:
            _upsc = None

        # If no legacy tab pane exists, create a fresh UpscPane as before.
        if _upsc is None:
            try:
                from helpers.upsc import UpscPane
                _upsc = UpscPane(self)
            except Exception:
                try:
                    from helpers.upsc import UpscPane
                    _upsc = UpscPane(None)
                except Exception:
                    _upsc = None

        # Wire the main-window "Upscale" button to this embedded Upscale tool.
        # (This prevents the old legacy quick-upscale popup from firing.)
        try:
            self.upsc_pane = _upsc
        except Exception:
            pass
        try:
            if _upsc is not None and hasattr(_upsc, "set_main"):
                _upsc.set_main(self.main)
        except Exception:
            pass
        # Deterministic re-wire: target the player's quick button by objectName if possible.
        try:
            from PySide6.QtWidgets import QPushButton as _FVQPushButton
            _btnq = None
            try:
                _btnq = self.main.findChild(_FVQPushButton, "btn_upscale_quick")
            except Exception:
                _btnq = None
            if _btnq is None:
                try:
                    _btnq = getattr(getattr(self.main, "video", None), "btn_upscale", None)
                except Exception:
                    _btnq = None
            if _btnq is not None and _upsc is not None:
                try:
                    _btnq.clicked.disconnect()
                except Exception:
                    pass
                def _fv_tools_upscale_quick():
                    try:
                        if hasattr(_upsc, "btn_upscale"):
                            _upsc.btn_upscale.click()
                        else:
                            _upsc._do_single()
                    except Exception:
                        try:
                            _upsc._do_single()
                        except Exception:
                            pass
                _btnq.clicked.connect(_fv_tools_upscale_quick)
        except Exception:
            pass

        if _upsc is not None:
            # Upscale and its embedded SeedVR2 own their settings JSON.
            # Never let either legacy FrameVision persistence layer touch them.
            _upsc.setProperty("_fv_skip_snapshot", True)
            _upsc.setProperty("_fv_skip_restore", True)
            _upsc.setProperty("_fv_own_settings", True)
            try:
                _upsc.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            except Exception:
                pass
            # Important: when embedded in a collapsible Tools section, Qt may otherwise pick a tiny sizeHint
            try:
                _upsc.setMinimumHeight(560)
            except Exception:
                pass
            _upscl.addWidget(_upsc, 1)
        else:
            _fallback = QLabel("Upscale tool is unavailable (missing helpers/upsc.py).")
            _fallback.setWordWrap(True)
            _upscl.addWidget(_fallback)
        sec_upscale.setContentLayout(_upscl)
        try:
            sec_upscale.content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        except Exception:
            pass

        

        # ---- RIFE FPS (Interpolation) ----
        sec_rife = CollapsibleSection("Rife interpolation", expanded=False)
        _rife_wrap = QWidget(); _rifel = QVBoxLayout(_rife_wrap); _rifel.setContentsMargins(0,0,0,0)
        _rifel.setSpacing(6)
        try:
            from helpers.interp import InterpPane
            _rife = InterpPane(self.main, {"ROOT": str(ROOT)}, parent=self)
        except Exception:
            try:
                from helpers.interp import InterpPane
                _rife = InterpPane(None, {"ROOT": str(ROOT)}, parent=self)
            except Exception:
                _rife = None
        if _rife is not None:
            try:
                _rife.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            except Exception:
                pass
            # Important: when embedded in a collapsible Tools section, Qt may otherwise pick a tiny sizeHint
            try:
                _rife.setMinimumHeight(640)
            except Exception:
                pass
            _rifel.addWidget(_rife, 1)
        else:
            _rfallback = QLabel("Rife Fps tool is unavailable (missing helpers/interp.py).")
            _rfallback.setWordWrap(True)
            _rifel.addWidget(_rfallback)
        sec_rife.setContentLayout(_rifel)
        try:
            sec_rife.content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        except Exception:
            pass

# ---- Meme / Caption ----
        sec_meme = CollapsibleSection("Thumbnail / Meme Creator", expanded=True)
        _meme_wrap = QWidget(); _memel = QVBoxLayout(_meme_wrap); _memel.setContentsMargins(0,0,0,0)
        try:
            _meme = MemeToolPane(self.main, self)
        except Exception:
            _meme = MemeToolPane(None, self)
        _memel.addWidget(_meme)
        sec_meme.setContentLayout(_memel)
        
        
        # ---- Prompt Generator ----
        sec_prompt = CollapsibleSection("Prompt Enhancement", expanded=False)
        try:
            install_prompt_tool(self, sec_prompt)
        except Exception:
            try:
                _p = QWidget(); _pl = QVBoxLayout(_p); _pl.setContentsMargins(0,0,0,0); _pl.addWidget(QLabel("Prompt tool failed to load."))
                sec_prompt.setContentLayout(_pl)
            except Exception:
                pass


        # ---- Background Remover / SDXL Mask Inpaint ----
        sec_bg = CollapsibleSection("Background Remover / SDXL Mask Inpaint", expanded=False)
        try:
            install_background_tool(self, sec_bg)
        except Exception:
            try:
                _bg_wrap = QWidget(); _bg_l = QVBoxLayout(_bg_wrap); _bg_l.setContentsMargins(0,0,0,0)
                _bg_l.addWidget(QLabel("Background Remover tool failed to load (missing helpers/background.py)."))
                sec_bg.setContentLayout(_bg_l)
            except Exception:
                pass

        # ---- Image FX Lab ----
        sec_image_fx_lab = CollapsibleSection("Image FX Lab", expanded=False)
        _ifx_wrap = QWidget()
        _ifx_layout = QVBoxLayout(_ifx_wrap)
        _ifx_layout.setContentsMargins(0, 0, 0, 0)
        _ifx_layout.setSpacing(6)
        try:
            try:
                from helpers.image_fx_lab import create_image_fx_lab_widget as _create_image_fx_lab_widget
                _ifx_widget = _create_image_fx_lab_widget(parent=self)
            except Exception:
                from helpers.image_fx_lab import ImageFxLab as _ImageFxLab
                _ifx_widget = _ImageFxLab(parent=self, embedded=True)
            try:
                _ifx_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            except Exception:
                pass
            try:
                _ifx_widget.setMinimumHeight(760)
                _ifx_widget.setProperty("expand_min_h", 760)
            except Exception:
                pass
        except Exception:
            _ifx_widget = QLabel("Image FX Lab failed to load.")
            try:
                _ifx_widget.setWordWrap(True)
            except Exception:
                pass
        _ifx_layout.addWidget(_ifx_widget, 1)
        sec_image_fx_lab.setContentLayout(_ifx_layout)
        try:
            sec_image_fx_lab.content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            sec_image_fx_lab.content.setProperty("expand_min_h", 760)
        except Exception:
            pass

        # ---- HunyuanVideo 1.5 (Diffusers) ----
        sec_hunyuan15 = None
        try:
            _hy_env = Path(str(ROOT)) / ".hunyuan15_env"
        except Exception:
            _hy_env = Path(".hunyuan15_env")
        _hunyuan15_installed = False
        try:
            _hunyuan15_installed = bool(_hy_env.exists() and _hy_env.is_dir())
        except Exception:
            _hunyuan15_installed = False
        if _hunyuan15_installed:
            sec_hunyuan15 = CollapsibleSection("HunyuanVideo 1.5", expanded=False)
            try:
                from helpers.hunyuan15 import install_hunyuan15_tool
                install_hunyuan15_tool(self, sec_hunyuan15)
            except Exception:
                _hy_wrap = QWidget(); _hy_l = QVBoxLayout(_hy_wrap); _hy_l.setContentsMargins(0,0,0,0)
                _hy_l.addWidget(QLabel("HunyuanVideo 1.5 tool failed to load."))
                sec_hunyuan15.setContentLayout(_hy_l)
        sec_ace = None  # removed
        sec_mula = None  # removed
        # ---- Multi Rename (moved to helpers/renam.py) ----
        sec_rename = CollapsibleSection("Multi Rename/Replace", expanded=False)
        _rn_wrap = QWidget(); _rn_layout = QVBoxLayout(_rn_wrap); _rn_layout.setContentsMargins(0,0,0,0)
        try:
            _rn_widget = RenamPane(self.main, self)
        except Exception:
            _rn_widget = RenamPane(None, self)
        _rn_layout.addWidget(_rn_widget)
        sec_rename.setContentLayout(_rn_layout)

        # Whisper Lab (Faster-Whisper)
        sec_whisper = CollapsibleSection("Whisper Lab", expanded=False)
        _whisper_wrap = QWidget(); _whisper_layout = QVBoxLayout(_whisper_wrap); _whisper_layout.setContentsMargins(0,0,0,0)
        try:
            _whisper_widget = WhisperWidget(self)
        except Exception:
            try:
                _whisper_widget = WhisperWidget(None)
            except Exception:
                _whisper_widget = QLabel("Whisper Lab failed to load.")
        _whisper_layout.addWidget(_whisper_widget)
        sec_whisper.setContentLayout(_whisper_layout)

        # Metadata editor (embedded directly in this section)
        sec_metadata = CollapsibleSection("Metadata editor", expanded=False)
        _meta_wrap = QWidget()
        _meta_layout = QVBoxLayout(_meta_wrap)
        _meta_layout.setContentsMargins(0, 0, 0, 0)
        try:
            # If the main window exposes a shared log QTextEdit, pass it through.
            if hasattr(self.main, "log_widget") and isinstance(getattr(self.main, "log_widget"), QTextEdit):
                _meta_widget = MetadataEditorWidget(parent=self, external_log_widget=self.main.log_widget)
            else:
                _meta_widget = MetadataEditorWidget(parent=self)
        except Exception:
            _meta_widget = QLabel("Metadata Editor failed to load.")
        _meta_layout.addWidget(_meta_widget)
        sec_metadata.setContentLayout(_meta_layout)

        # Speed
        self.speed = QSlider(Qt.Horizontal); self.speed.setRange(25, 250); self.speed.setValue(150)
        self.lbl_speed = QLabel("1.50x"); self.speed.valueChanged.connect(lambda v: self.lbl_speed.setText(f"{v/100:.2f}x"))
        from PySide6.QtWidgets import QDoubleSpinBox
        self.spin_speed = QDoubleSpinBox(); self.spin_speed.setRange(0.25, 2.50); self.spin_speed.setDecimals(2); self.spin_speed.setSingleStep(0.01); self.spin_speed.setValue(1.50)
        # sync both ways
        self.speed.valueChanged.connect(lambda v: self.spin_speed.setValue(round(v/100.0,2)))
        self.spin_speed.valueChanged.connect(lambda val: self.speed.setValue(int(round(val*100))))
        self.btn_speed = QPushButton("Change Speed"); self.btn_speed.setToolTip("Change playback speed. If Sound sync is on, audio pitch is preserved."); self.btn_speed.setToolTip("Change playback speed. 1.00x keeps pitch if Sound sync is on."); self.btn_speed_batch = QPushButton("Batch…"); self.btn_speed_batch.setToolTip("Batch with current Speed settings."); self.btn_speed_batch.setToolTip("Select multiple videos or a folder; one job per file using current Speed settings.")
        self.btn_speed_open_folder = QPushButton("View results")
        self.btn_speed_open_folder.setToolTip("Open these results in Media Explorer.")
        lay_speed = QFormLayout();
        row_speed = QHBoxLayout(); row_speed.addWidget(self.speed); row_speed.addWidget(self.spin_speed); lay_speed.addRow("Speed factor", row_speed); lay_speed.addRow("", self.lbl_speed); row_b = QHBoxLayout(); row_b.addWidget(self.btn_speed); row_b.addWidget(self.btn_speed_batch); lay_speed.addRow(row_b)
        try:
            row_b.addWidget(self.btn_speed_open_folder)
        except Exception:
            pass

        # Audio options
        try:
            self.cb_speed_sync = QCheckBox("Sound sync (adjust audio tempo)"); self.cb_speed_sync.setToolTip("Adjust audio tempo to match new speed."); self.cb_speed_sync.setToolTip("When enabled, audio tempo is adjusted to match the new speed.")
            self.cb_speed_sync.setChecked(True)
        except Exception:
            pass
        try:
            self.cb_speed_mute = QCheckBox("Mute audio"); self.cb_speed_mute.setToolTip("Output video without audio."); self.cb_speed_mute.setToolTip("Mute the audio track in the output.")
            self.cb_speed_mute.setChecked(False)
        except Exception:
            pass
        try:
            lay_speed.addRow(self.cb_speed_sync)
            lay_speed.addRow(self.cb_speed_mute)
        except Exception:
            pass
        
        try:
            lay_speed.addRow("Factor (type)", self.spin_speed)
        except Exception:
            pass
        sec_speed.setContentLayout(lay_speed)
        # Presets buttons
        row = QHBoxLayout(); btn_ss = QPushButton("Save preset"); btn_ls = QPushButton("Load preset"); row.addWidget(btn_ss); row.addWidget(btn_ls)
        lay_speed.addRow(row)
        btn_ss.clicked.connect(lambda: self._save_preset_speed())
        btn_ls.clicked.connect(lambda: self._load_preset_speed())

        
        # Reverse video
        self.cb_reverse_mute = QCheckBox("Mute audio")
        self.cb_reverse_mute.setToolTip("Output reversed video without audio.")
        self.btn_reverse_load = QPushButton("Load video…")
        self.btn_reverse_load.setToolTip("Pick a video file to use with the Reverse video tool.")
        self.btn_reverse = QPushButton("Reverse video")
        self.btn_reverse.setToolTip("Create a reversed playback copy of the selected video or the main player video.")
        self.btn_reverse_batch = QPushButton("Batch…")
        self.btn_reverse_batch.setToolTip("Reverse multiple videos at once using the current Reverse settings.")
        self.btn_reverse_open_folder = QPushButton("View results")
        self.btn_reverse_open_folder.setToolTip("Open these results in Media Explorer.")
        self.lbl_reverse_info = QLabel("Using main Media Player video. No separate file loaded.")
        try:
            self.lbl_reverse_info.setWordWrap(True)
        except Exception:
            pass
        lay_reverse = QFormLayout()
        lay_reverse.addRow(self.btn_reverse_load)
        lay_reverse.addRow(self.lbl_reverse_info)
        # Boomerang controls
        self.cb_reverse_boom = QCheckBox("Boomerang")
        self.cb_reverse_boom.setToolTip("Create a forward+backward boomerang loop instead of a simple reverse.")
        self.spin_reverse_loops = QSpinBox()
        self.spin_reverse_loops.setRange(1, 9)
        self.spin_reverse_loops.setValue(1)
        self.spin_reverse_loops.setToolTip("Number of forward+backward boomerang repeats (1–9).")
        try:
            self.spin_reverse_loops.setVisible(False)
        except Exception:
            pass
        try:
            self.cb_reverse_boom.toggled.connect(self.spin_reverse_loops.setVisible)
        except Exception:
            pass
        row_boom = QHBoxLayout()
        row_boom.addWidget(self.cb_reverse_boom)
        row_boom.addWidget(self.spin_reverse_loops)
        lay_reverse.addRow(row_boom)
        lay_reverse.addRow(self.cb_reverse_mute)
        row_reverse = QHBoxLayout()
        row_reverse.addWidget(self.btn_reverse)
        row_reverse.addWidget(self.btn_reverse_batch)
        row_reverse.addWidget(self.btn_reverse_open_folder)
        lay_reverse.addRow(row_reverse)
        sec_reverse.setContentLayout(lay_reverse)

        # Resize (moved to helpers/resize.py)

        try:

            from helpers.resize import install_resize_tool

            install_resize_tool(self, sec_resize)

        except Exception as e:

            try:

                QMessageBox.critical(self, 'Resize init failed', str(e))

            except Exception:

                pass
# GIF
        self.gif_fps = QSlider(Qt.Horizontal); self.gif_fps.setRange(5,30); self.gif_fps.setValue(12)
        self.lbl_gif_fps = QLabel("12"); self.gif_fps.valueChanged.connect(lambda v: self.lbl_gif_fps.setText(str(v)))
        self.spin_gif_fps = QSpinBox(); self.spin_gif_fps.setRange(5,30); self.spin_gif_fps.setValue(12)
        self.gif_fps.valueChanged.connect(lambda v: self.spin_gif_fps.setValue(int(v)))
        self.spin_gif_fps.valueChanged.connect(lambda val: self.gif_fps.setValue(int(val)))
        self.gif_same = QCheckBox("Same as video"); self.gif_same.setToolTip("Use the source video FPS for the GIF."); self.gif_same.toggled.connect(lambda on: (self.gif_fps.setEnabled(not on), self.spin_gif_fps.setEnabled(not on)))
        self.btn_gif = QPushButton("Export GIF"); self.btn_gif.setToolTip("Queue a GIF export using the settings above."); self.btn_gif_batch = QPushButton("Batch…"); self.btn_gif_batch.setToolTip("Batch with current GIF settings."); self.btn_gif_batch.setToolTip("Batch GIF export with current FPS setting.")
        self.btn_gif.setToolTip("Exports a GIF from the video using the chosen FPS. Lower FPS = smaller file.")
        lay_gif = QFormLayout();
        row_gfps = QHBoxLayout(); row_gfps.addWidget(self.gif_fps); row_gfps.addWidget(self.spin_gif_fps); lay_gif.addRow("GIF fps", row_gfps); lay_gif.addRow("", self.gif_same); row_gb = QHBoxLayout(); row_gb.addWidget(self.btn_gif); row_gb.addWidget(self.btn_gif_batch); lay_gif.addRow(row_gb)
        
        try:
            lay_gif.addRow("GIF fps (type)", self.spin_gif_fps)
        except Exception:
            pass
                # --- Advanced GIF options ---
        gif_backend.install_ui(self, lay_gif, sec_gif)
        sec_gif.setContentLayout(lay_gif)

        # Split & Glue Video (near frames tools)
        _sg_wrap = QWidget()
        _sg_layout = QVBoxLayout(_sg_wrap)
        _sg_layout.setContentsMargins(0, 0, 0, 0)
        try:
            from helpers.split_glue_video import SpliglueVideoTool
            try:
                _sg_widget = SpliglueVideoTool(self)
            except Exception:
                _sg_widget = SpliglueVideoTool(None)
        except Exception:
            _sg_widget = QLabel("Split & Glue tool failed to load.")
        _sg_layout.addWidget(_sg_widget)
        sec_splitglue.setContentLayout(_sg_layout)

        # Music Clip Creator (auto music sync) — embedded like other tools
        sec_musicclip = CollapsibleSection("VideoClip Creator", expanded=False)
        try:
            from helpers import auto_music_sync as _mcc
            # Preferred installer-style API
            if hasattr(_mcc, "install_auto_music_sync_tool"):
                _mcc.install_auto_music_sync_tool(self, sec_musicclip)
            elif hasattr(_mcc, "install_music_clip_creator"):
                _mcc.install_music_clip_creator(self, sec_musicclip)
            else:
                # Fallback to a direct widget, if provided
                _mcc_wrap = QWidget(); _mcc_layout = QVBoxLayout(_mcc_wrap); _mcc_layout.setContentsMargins(0,0,0,0)
                try:
                    widget_cls = getattr(_mcc, "MusicClipCreatorWidget", None) or getattr(_mcc, "MusicClipCreator", None)
                    if widget_cls is not None:
                        try:
                            _mcc_widget = widget_cls(self)
                        except Exception:
                            _mcc_widget = widget_cls(None)
                    else:
                        _mcc_widget = QLabel("Music Clip Creator tool loaded, but no UI entrypoint was found.")
                except Exception:
                    _mcc_widget = QLabel("Music Clip Creator tool failed to load.")
                _mcc_layout.addWidget(_mcc_widget)
                sec_musicclip.setContentLayout(_mcc_layout)
        except Exception:
            _mcc_wrap = QWidget(); _mcc_layout = QVBoxLayout(_mcc_wrap); _mcc_layout.setContentsMargins(0,0,0,0)
            _mcc_layout.addWidget(QLabel("Music Clip Creator tool failed to load."))
            sec_musicclip.setContentLayout(_mcc_layout)

        # Audio (moved to helpers/audiotool.py)
        sec_audio = CollapsibleSection("Sound Mixer", expanded=False)
        try:
            install_audio_tool(self, sec_audio)
        except Exception:
            pass

        # Music Edit
        sec_music = CollapsibleSection("Sound Edit", expanded=False)
        _music_wrap = QWidget(); _music_layout = QVBoxLayout(_music_wrap); _music_layout.setContentsMargins(0,0,0,0)
        try:
            _music_widget = MusicEditWidget(self)
        except Exception:
            try:
                _music_widget = MusicEditWidget(None)
            except Exception:
                _music_widget = QLabel("Music Edit tool failed to load.")
        _music_layout.addWidget(_music_widget)
        sec_music.setContentLayout(_music_layout)


        # moved below to reorder; see tuple later
        # root.addWidget(sec_audio)
        row = QHBoxLayout(); btn_sg = QPushButton("Save preset"); btn_lg = QPushButton("Load preset"); row.addWidget(btn_sg); row.addWidget(btn_lg)
        lay_gif.addRow(row)
        btn_sg.clicked.connect(lambda: self._save_preset_gif())
        btn_lg.clicked.connect(lambda: self._load_preset_gif())
        # Extract (moved to helpers/frames.py)
        try:
            install_frames_tool(self, sec_extract)
        except Exception:
            pass




        # Trim (moved to helpers/trim_tool.py)
        install_trim_tool(self, sec_trim)


        # Crop (moved to helpers/cropper.py)
        try:
            from helpers.cropper import install_cropper_tool
            install_cropper_tool(self, sec_crop)
        except Exception:
            pass

        # Video Text Overlay
        _vt_wrap = QWidget(); _vt_layout = QVBoxLayout(_vt_wrap); _vt_layout.setContentsMargins(0,0,0,0)
        _vt_layout.setSpacing(6)
        try:
            if videotextPane is not None:
                try:
                    _vt_widget = videotextPane(self)
                except Exception:
                    _vt_widget = videotextPane(None)
                _vt_layout.addWidget(_vt_widget, 1)
            else:
                _lbl = QLabel("Video Text tool is unavailable (missing or failed helpers/videotext.py).")
                _lbl.setWordWrap(True)
                _vt_layout.addWidget(_lbl)
        except Exception:
            _lbl = QLabel("Video Text tool failed to load.")
            _lbl.setWordWrap(True)
            _vt_layout.addWidget(_lbl)
        sec_videotext.setContentLayout(_vt_layout)

        # Transition Video
        _tv_layout = QVBoxLayout(); _tv_layout.setContentsMargins(0,0,0,0)
        _tv_layout.setSpacing(6)
        try:
            from helpers.transition_video import TransitionVideoTool
            _tv_widget = TransitionVideoTool(self)
            try:
                _tv_widget.setProperty("expand_min_h", 520)
            except Exception:
                pass
            _tv_layout.addWidget(_tv_widget)
        except Exception:
            _tv_lbl = QLabel("Transition Video tool failed to load.")
            _tv_lbl.setWordWrap(True)
            _tv_layout.addWidget(_tv_lbl)
        sec_transition_video.setContentLayout(_tv_layout)

        # Beat-synced visuals
        _bsv_layout = QVBoxLayout(); _bsv_layout.setContentsMargins(0,0,0,0)
        _bsv_layout.setSpacing(6)
        try:
            try:
                from helpers.Beatsyncvisuals import BeatSyncVisualsTool
            except Exception:
                from helpers.beatsyncvisuals import BeatSyncVisualsTool
            _bsv_widget = BeatSyncVisualsTool(self)
            try:
                _bsv_widget.setProperty("expand_min_h", 520)
            except Exception:
                pass
            _bsv_layout.addWidget(_bsv_widget)
        except Exception:
            _bsv_lbl = QLabel("Beat-synced visuals tool failed to load.")
            _bsv_lbl.setWordWrap(True)
            _bsv_layout.addWidget(_bsv_lbl)
        sec_beatsyncvisuals.setContentLayout(_bsv_layout)

        default_sections = [s for s in [sec_prompt, sec_lora_trainer, sec_bg, sec_image_fx_lab, sec_describe, sec_qwen3tts, sec_dotstts, sec_meme, sec_music, sec_audio, sec_speed, sec_reverse, sec_upscale, sec_rife,
                            sec_resize, sec_trim, sec_crop, sec_videotext, sec_transition_video, sec_beatsyncvisuals, sec_beatsyncfx, sec_splitglue, sec_gif, sec_extract, sec_whisper, sec_rename, sec_metadata] if s is not None]

# sec_musicclip,  # to re add put this back in default_sections

        # Keep the original instances (and their callbacks/settings) for Sound.
        self._sound_sections = {
            "sound_mixer": sec_audio,
            "sound_edit": sec_music,
            "whisper": sec_whisper,
        }
        for sec in self._sound_sections.values():
            sec.setParent(self)
            sec.hide()
        default_sections = [sec for sec in default_sections
                            if sec not in self._sound_sections.values()]

        # Keep the original callback owners and settings for Images utilities.
        self._image_sections = {
            "animated_gif": sec_gif,
            "background_remove_inpaint": sec_bg,
            "image_fx_lab": sec_image_fx_lab,
            "thumbnail_meme": sec_meme,
        }
        for sec in self._image_sections.values():
            sec.setParent(self)
            sec.hide()
        default_sections = [sec for sec in default_sections
                            if sec not in self._image_sections.values()]

        # Reuse the existing video utilities and their original callback owner.
        self._video_sections = {
            "extract_frames": sec_extract,
            "reverse_video": sec_reverse,
            "rife_interpolation": sec_rife,
            "slow_motion_speedup": sec_speed,
            "video_split_glue": sec_splitglue,
            "video_trim_lab": sec_trim,
        }
        for sec in self._video_sections.values():
            sec.setParent(self)
            sec.hide()
        default_sections = [sec for sec in default_sections
                            if sec not in self._video_sections.values()]

        # Production retains original tool owners and callback connections.
        self._production_sections = {
            "beatsyncfx": sec_beatsyncfx,
            "beat_synced_visuals": sec_beatsyncvisuals,
            "transition_video": sec_transition_video,
            "video_text_overlay": sec_videotext,
        }
        for sec in self._production_sections.values():
            sec.setParent(self)
            sec.hide()
        default_sections = [sec for sec in default_sections
                            if sec not in self._production_sections.values()]

        self._workspace_sections = {
            "advanced_compare": ("Advanced Compare — Images & Video", None),
            "cropping": ("Cropping — Images & Video", sec_crop),
            "describe": ("Describe anything — Qwen3 VL", sec_describe),
            "lora_trainer": ("LoRA Trainer", sec_lora_trainer),
            "media_explorer": ("Media Explorer", None),
            "metadata": ("Metadata Editor", sec_metadata),
            "rename": ("Multi Rename / Replace", sec_rename),
            "prompt": ("Prompt Enhancement", sec_prompt),
            "resize": ("Resize / Convert — Images & Video", sec_resize),
            "upscale": ("Upscale — Images & Video", sec_upscale),
        }
        self._reorder_sections = []
        self._reorder_by_title = {}
        for key, (label, sec) in sorted(self._workspace_sections.items(), key=lambda item: item[1][0].casefold()):
            self.tool_combo.addItem(label, key)
            if sec is not None:
                root.addWidget(sec, 1)
                sec.header.hide()
                sec.hide()
        # Do not let a trailing stretch consume space needed by the selected GUI.
        # --- Remember settings (per-tool + global) ---
        def _sec_name_map():
            d = {
                "Sound Lab": sec_audio,
                "Music Edit": sec_music,
                "Music Clip Creator": sec_musicclip,
                "Slow motion - Speedup Video": sec_speed,
                "Reverse video": sec_reverse,
                "Upscale": sec_upscale,
                "Resize Images & Video": sec_resize,
                "Split & Glue Video": sec_splitglue,
                "Animated Frames Lab": sec_gif,
                "Extract frames": sec_extract,
                "Trim Lab": sec_trim,
                "Cropping": sec_crop,

                "Video Text Overlay": sec_videotext,
                "Transition Video": sec_transition_video,
                "Beat-synced visuals": sec_beatsyncvisuals,
                "BeatSyncFX": sec_beatsyncfx,

                "Thumbnail / Meme Creator": sec_meme,
                "Prompt Enhancement": sec_prompt,
                "LoRA Trainer": sec_lora_trainer,
                "Background Remover": sec_bg,
                "Image FX Lab": sec_image_fx_lab,

                "Multi Rename": sec_rename,
                "Whisper Lab": sec_whisper,
                "Metadata editor": sec_metadata
            }
            if sec_hunyuan15 is not None:
                # Keep it near prompt-related tools in the menu ordering.
                try:
                    _items = list(d.items())
                    _nd = {}
                    for _k, _v in _items:
                        _nd[_k] = _v
                        if _k == "Prompt Enhancement":
                            _nd["HunyuanVideo 1.5"] = sec_hunyuan15
                    d = _nd
                except Exception:
                    d["HunyuanVideo 1.5"] = sec_hunyuan15
            return d

        self._sections_map = _sec_name_map()
        # Apply current reorder mode to show grips + enable drop handling
        try:
            self._set_reorder_tools_enabled(getattr(self, "_reorder_tools_enabled", False))
        except Exception:
            pass
        # These tools own their persistence; do not capture or restore their widgets.
        independent_tools = {
            "Upscale", "BeatSyncFX", "Music Clip Creator", "Video Text Overlay",
            "Transition Video", "Beat-synced visuals", "Prompt Enhancement",
            "HunyuanVideo 1.5", "LoRA Trainer",
        }
        menu_excluded = independent_tools | {"Trim Lab", "Sound Lab"}
        default_whitelist = [k for k in self._sections_map
                             if k not in menu_excluded | {"Background Remover"}]
        try:
            import json as _json
            wl_txt = self._qs.value("ToolsPane/remember_whitelist_json", "", type=str) or ""
            self._remember_whitelist = set(_json.loads(wl_txt)) if wl_txt else set(default_whitelist)
        except Exception:
            self._remember_whitelist = set(default_whitelist)
        # Do not let old whitelists re-enable duplicate persistence.
        self._remember_whitelist.difference_update(independent_tools)
        self._remember_whitelist.intersection_update(self._sections_map)
        try:
            raw = self._qs.value("ToolsPane/saved_json", "", type=str) or ""
            parsed = _json.loads(raw) if raw else {}
            saved_sections = parsed.get("sections", {}) if isinstance(parsed, dict) else {}
            if not isinstance(saved_sections, dict):
                saved_sections = {}
        except Exception:
            raw, saved_sections = "", {}
        dirty_tools = set()
        last_serialized = raw
        wired_widgets = set()
        # Helper: live read of the global "remember" toggle (checkbox if available, else QSettings)
        def _remember_enabled_now() -> bool:
            try:
                cb = getattr(self, "cb_remember", None)
                if cb is not None:
                    return bool(cb.isChecked())
            except Exception:
                pass
            try:
                return bool(self._qs.value("ToolsPane/remember_enabled", True, type=bool))
            except Exception:
                return True

        # Helper: skip snapshot/restore if widget (or any ancestor) opts out.
        def _has_skip_ancestor(w, prop_name: str) -> bool:
            try:
                cur = w
                while cur is not None:
                    try:
                        if bool(cur.property(prop_name)) or bool(cur.property("_fv_own_settings")):
                            return True
                    except Exception:
                        pass
                    try:
                        if cur.property("_fv_tool_snapshot_boundary"):
                            break
                        cur = cur.parent()
                    except Exception:
                        break
            except Exception:
                pass
            return False

# populate menu
        try:
            if self.remember_menu:
                self.remember_menu.clear()
                for name in self._sections_map.keys():
                    if name in menu_excluded: 
                        continue
                    act = self.remember_menu.addAction(name)
                    act.setCheckable(True); act.setChecked(name in self._remember_whitelist)
                    act.toggled.connect(lambda on, nm=name: self._toggle_remember_tool(nm, on))
        except Exception:
            pass

        def _widget_snapshot(w):
            from PySide6.QtWidgets import (QLineEdit, QPlainTextEdit, QTextEdit,
                                           QSpinBox, QDoubleSpinBox, QComboBox,
                                           QCheckBox, QRadioButton, QSlider,
                                           QDateEdit, QTimeEdit, QDateTimeEdit)
            from PySide6.QtCore import Qt
            classes = (QLineEdit, QPlainTextEdit, QTextEdit,
                       QSpinBox, QDoubleSpinBox, QSlider, QComboBox,
                       QCheckBox, QRadioButton, QDateEdit, QTimeEdit, QDateTimeEdit)
            snap = []
            try:
                for cls in classes:
                    children = w.findChildren(cls)
                    for idx, child in enumerate(children):
                        if _has_skip_ancestor(child, "_fv_skip_snapshot") or _has_skip_ancestor(child, "_fv_skip_restore"):
                            continue
                        name = child.objectName() or ""
                        try:
                            if isinstance(child, QLineEdit):
                                val = child.text()
                            elif isinstance(child, (QPlainTextEdit, QTextEdit)):
                                val = child.toPlainText()
                            elif isinstance(child, (QSpinBox, QSlider)):
                                val = int(child.value())
                            elif isinstance(child, QDoubleSpinBox):
                                val = float(child.value())
                            elif isinstance(child, QComboBox):
                                val = int(child.currentIndex())
                            elif isinstance(child, (QCheckBox, QRadioButton)):
                                val = bool(child.isChecked())
                            elif isinstance(child, QDateEdit):
                                val = child.date().toString(Qt.ISODate)
                            elif isinstance(child, QTimeEdit):
                                val = child.time().toString(Qt.ISODate)
                            elif isinstance(child, QDateTimeEdit):
                                val = child.dateTime().toString(Qt.ISODate)
                            else:
                                continue
                            snap.append((cls.__name__, idx, name, val))
                        except Exception:
                            continue
            except Exception:
                pass
            return snap

        def _widget_restore(w, snap):
            try:
                from PySide6.QtWidgets import (QLineEdit, QPlainTextEdit, QTextEdit,
                                               QSpinBox, QDoubleSpinBox, QComboBox,
                                               QCheckBox, QRadioButton, QSlider,
                                               QDateEdit, QTimeEdit, QDateTimeEdit)
                from PySide6.QtCore import Qt, QDate, QTime, QDateTime
            except Exception:
                return
            cls_map = {"QLineEdit":QLineEdit, "QPlainTextEdit":QPlainTextEdit, "QTextEdit":QTextEdit,
                       "QSpinBox":QSpinBox, "QDoubleSpinBox":QDoubleSpinBox, "QSlider":QSlider,
                       "QComboBox":QComboBox, "QCheckBox":QCheckBox, "QRadioButton":QRadioButton,
                       "QDateEdit":QDateEdit, "QTimeEdit":QTimeEdit, "QDateTimeEdit":QDateTimeEdit}
            children_by_class = {}
            for item in (snap or []):
                try:
                    cls_name, idx, name, val = item
                except Exception:
                    continue
                cls = cls_map.get(str(cls_name))
                if not cls:
                    continue
                target = None
                if name:
                    target = w.findChild(cls, name)
                if target is None:
                    if cls not in children_by_class:
                        children_by_class[cls] = w.findChildren(cls)
                    children = children_by_class[cls]
                    try:
                        idx_i = int(idx)
                    except Exception:
                        idx_i = -1
                    if 0 <= idx_i < len(children):
                        target = children[idx_i]
                if target is None:
                    continue
                if _has_skip_ancestor(target, "_fv_skip_restore") or _has_skip_ancestor(target, "_fv_skip_snapshot"):
                    continue
                try:
                    if isinstance(target, QLineEdit):
                        target.setText(str(val))
                    elif isinstance(target, (QPlainTextEdit, QTextEdit)):
                        target.setPlainText(str(val))
                    elif isinstance(target, (QSpinBox, QSlider)):
                        target.setValue(int(val))
                    elif isinstance(target, QDoubleSpinBox):
                        target.setValue(float(val))
                    elif isinstance(target, QComboBox):
                        # Skip comboboxes marked by other tabs (e.g., upscaler engine/model)
                        if target.property("_fv_skip_restore"):
                            continue
                        target.setCurrentIndex(int(val))
                    elif isinstance(target, (QCheckBox, QRadioButton)):
                        target.setChecked(bool(val))
                    elif isinstance(target, QDateEdit):
                        d = QDate.fromString(str(val), Qt.ISODate)
                        if d.isValid(): target.setDate(d)
                    elif isinstance(target, QTimeEdit):
                        t = QTime.fromString(str(val), Qt.ISODate)
                        if t.isValid(): target.setTime(t)
                    elif isinstance(target, QDateTimeEdit):
                        dt = QDateTime.fromString(str(val), Qt.ISODate)
                        if dt.isValid(): target.setDateTime(dt)
                except Exception:
                    continue

        def _save_dirty_tools():
            """Keep cached legacy snapshots; walk only sections that actually changed."""
            nonlocal last_serialized
            if not _remember_enabled_now():
                return
            pending = set(dirty_tools)
            try:
                for name, sec in self._sections_map.items():
                    if sec is None:
                        continue
                    previous = saved_sections.get(name, {})
                    entry = dict(previous) if isinstance(previous, dict) else {}
                    if name in independent_tools or name not in self._remember_whitelist:
                        entry.pop("snap", None)
                    elif name in pending:
                        entry["snap"] = _widget_snapshot(getattr(sec, "content", sec))
                    # Layout state is cheap to read and independent of widget traversal.
                    entry["expanded"] = bool(getattr(sec, "_expanded", True))
                    saved_sections[name] = entry
                # Discard obsolete entries for tools no longer registered here.
                data = {"sections": {name: saved_sections[name] for name in self._sections_map
                                      if name in saved_sections}}
                encoded = _json.dumps(data, ensure_ascii=False, separators=(",", ":"))
                if encoded != last_serialized:
                    self._qs.setValue("ToolsPane/saved_json", encoded)
                    last_serialized = encoded
                dirty_tools.difference_update(pending)
            except Exception:
                pass

        def _apply_saved():
            if not _remember_enabled_now():
                return
            for name, sec in self._sections_map.items():
                entry = saved_sections.get(name)
                if sec is None or not isinstance(entry, dict):
                    continue
                snap = entry.get("snap")
                if name not in independent_tools and snap and name in self._remember_whitelist:
                    _widget_restore(getattr(sec, "content", sec), snap)
                if "expanded" in entry and sec not in self._production_sections.values() and sec not in [v[1] for v in self._workspace_sections.values()]:
                    try:
                        sec.setChecked(bool(entry["expanded"]))
                    except Exception:
                        pass

        def _autosave(name):
            if name in independent_tools or name not in self._remember_whitelist or not _remember_enabled_now():
                return
            dirty_tools.add(name)
            try:
                self._autosave_timer.start()
            except Exception:
                pass

        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(1500)
        self._autosave_timer.timeout.connect(_save_dirty_tools)

        def _wire_watchers(name):
            if name in independent_tools or name not in self._remember_whitelist:
                return
            sec = self._sections_map.get(name)
            if sec is None:
                return
            from PySide6.QtWidgets import (QLineEdit, QPlainTextEdit, QTextEdit,
                QSpinBox, QDoubleSpinBox, QComboBox, QCheckBox, QRadioButton,
                QSlider, QDateEdit, QTimeEdit, QDateTimeEdit)
            root = getattr(sec, "content", sec)
            signals = ((QLineEdit, "textChanged"), (QPlainTextEdit, "textChanged"),
                       (QTextEdit, "textChanged"), (QSpinBox, "valueChanged"),
                       (QDoubleSpinBox, "valueChanged"), (QComboBox, "currentIndexChanged"),
                       (QCheckBox, "toggled"), (QRadioButton, "toggled"),
                       (QSlider, "valueChanged"), (QDateEdit, "dateChanged"),
                       (QTimeEdit, "timeChanged"), (QDateTimeEdit, "dateTimeChanged"))
            for cls, signal_name in signals:
                for w in root.findChildren(cls):
                    if _has_skip_ancestor(w, "_fv_skip_snapshot") or _has_skip_ancestor(w, "_fv_skip_restore"):
                        continue
                    key = (name, id(w), signal_name)
                    if key in wired_widgets:
                        continue
                    try:
                        getattr(w, signal_name).connect(lambda *_, nm=name: _autosave(nm))
                        wired_widgets.add(key)
                    except Exception:
                        pass

        def _toggle_remember_tool(name, on):
            if name in independent_tools:
                return
            try:
                if on:
                    self._remember_whitelist.add(name)
                    _wire_watchers(name)
                    dirty_tools.add(name)
                else:
                    self._remember_whitelist.discard(name)
                    dirty_tools.discard(name)
                self._qs.setValue("ToolsPane/remember_whitelist_json", _json.dumps(sorted(self._remember_whitelist)))
                _save_dirty_tools()
            except Exception:
                pass
        self._toggle_remember_tool = _toggle_remember_tool

        def _remember_toggled(on):
            if not on:
                self._autosave_timer.stop()
                return
            # Capture enabled legacy tools when the user explicitly re-enables remembering.
            for name in self._remember_whitelist:
                _wire_watchers(name)
                dirty_tools.add(name)
            self._autosave_timer.start()

        try:
            _apply_saved()
            self._describer_lazy_ready = True
            for name in self._remember_whitelist:
                _wire_watchers(name)
            if getattr(self, "cb_remember", None) is not None:
                self.cb_remember.setToolTip("Remember legacy tool settings. Tools with their own settings files save independently.")
                self.cb_remember.toggled.connect(_remember_toggled)
            # Compact old duplicate entries without recapturing every tool at startup.
            _save_dirty_tools()
        except Exception:
            pass
        # removed quality/img tool wiring
        # removed quality/img tool wiring
        # removed: batch_folder button
        # removed quality/img tool wiring
        # removed quality/img tool wiring
        # removed: batch_folder button
# Wire
        self.btn_reverse_load.clicked.connect(self._reverse_load_video)
        self.btn_reverse.clicked.connect(self.run_reverse)
        self.btn_reverse_batch.clicked.connect(self.run_reverse_batch)
        try:
            self.btn_reverse_open_folder.clicked.connect(self._reverse_open_folder)
        except Exception:
            pass
        self.btn_speed.clicked.connect(self.run_speed)
        self.btn_speed_batch.clicked.connect(self.run_speed_batch)
        try:
            self.btn_speed_open_folder.clicked.connect(self._speed_open_folder)
        except Exception:
            pass
        self.btn_gif.clicked.connect(self.run_gif)
        self.btn_gif_batch.clicked.connect(self.run_gif_batch)

        self.btn_trim.clicked.connect(self.run_trim)
        # Let the Trim tool own the batch popup; wire here only if provided.
        try:
            if hasattr(self, 'run_trim_batch'):
                self.btn_trim_batch.clicked.connect(self.run_trim_batch)
        except Exception:
            pass    # Helpers and actions stay the same as your previous version
    

        self._workspace_ready = True
        try:
            import json
            key = json.loads(self._tool_selection_path.read_text(encoding="utf-8")).get("tool", "cropping")
        except Exception:
            key = "cropping"
        index = self.tool_combo.findData(key)
        self.tool_combo.setCurrentIndex(max(0, index))
        self.tool_combo.currentIndexChanged.connect(self._workspace_selection_changed)

    def attach_media_explorer(self, widget):
        """Keep the original single Explorer instance outside the outer tools scroller."""
        if self._explorer_page is widget:
            return
        self._explorer_page = widget
        from helpers.fancy_banner import set_banner_group
        set_banner_group(widget, 'tools')
        self._workspace_layout.addWidget(widget, 1)
        widget.hide()
        if self.isVisible():
            self._show_workspace_tool()

    def select_tool(self, key):
        index = self.tool_combo.findData(key)
        if index < 0:
            return False
        self.tool_combo.setCurrentIndex(index)
        if self.isVisible():
            self._show_workspace_tool()
        return True

    def _workspace_selection_changed(self, *_):
        try:
            import json
            self._tool_selection_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._tool_selection_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"tool": self.tool_combo.currentData()}, indent=2), encoding="utf-8")
            tmp.replace(self._tool_selection_path)
        except OSError as exc:
            print("[tools] Could not save selection:", exc)
        if self.isVisible():
            self._show_workspace_tool()

    def _load_advanced_compare(self, *_):
        if self._advanced_compare_widget is not None:
            self._advanced_compare_widget.show()
            return
        self._compare_placeholder.show()
        self._compare_placeholder.setText("Loading Advanced Compare…")
        self._compare_retry.hide()
        try:
            from helpers.advanced_compare import AdvancedCompareDialog
            widget = AdvancedCompareDialog(parent=self._compare_page, embedded=True,
                fullscreen_callback=lambda: self.set_fullscreen(self._fullscreen_restore is None))
            widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            self._compare_layout.addWidget(widget, 1)
            self._advanced_compare_widget = widget
            widget.show()
            self._compare_placeholder.hide()
            self._compare_page.updateGeometry()
        except Exception as exc:
            import traceback
            detail = traceback.format_exc()
            self._compare_placeholder.setText("Advanced Compare failed to load:\n" + detail)
            self._compare_placeholder.show()
            self._compare_retry.show()
            try:
                log = Path(__file__).resolve().parents[1] / "logs" / "advanced_compare.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open("a", encoding="utf-8") as handle:
                    handle.write(detail + "\n")
            except OSError:
                print(detail)

    def _show_workspace_tool(self):
        if not getattr(self, "_workspace_ready", False):
            return
        key = self.tool_combo.currentData()
        explorer = key == "media_explorer" and self._explorer_page is not None
        compare_selected = key == "advanced_compare"
        self.tools_scroll.setVisible(not explorer and not compare_selected)
        self._compare_page.setVisible(compare_selected)
        if compare_selected:
            self._load_advanced_compare()
        if self._explorer_page is not None:
            self._explorer_page.setVisible(explorer)
        for item_key, (_, sec) in self._workspace_sections.items():
            if sec is None:
                continue
            if item_key != key:
                sec.hide()
                continue
            # Emit the original toggle signal on first opening: LoRA and Describe
            # rely on it to load lazily. Do not disconnect their callbacks.
            sec.toggle.setChecked(True)
            sec.anim.stop()
            sec._expanded = True
            sec.header.hide()
            sec.content.setMaximumHeight(16777215)
            sec.content.setMinimumHeight(int(sec.content.property("expand_min_h") or 0))
            install_fancy_banner(sec.content, self._workspace_sections[key][0], 'tools', reuse_nested=True)
            sec.content.show()
            sec.show()
        if getattr(self, "_displayed_workspace_key", None) != key:
            self.tools_scroll.verticalScrollBar().setValue(0)
            self._displayed_workspace_key = key

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self._show_workspace_tool)

    def on_main_tab_changed(self, *_):
        if self.main.tabs.currentWidget() is not self:
            self.set_fullscreen(False)
        else:
            QTimer.singleShot(0, self._show_workspace_tool)

    def _set_fullscreen_button(self, active):
        previous = self.fullscreen_button.blockSignals(True)
        self.fullscreen_button.setChecked(bool(active))
        icon = QStyle.StandardPixmap.SP_TitleBarNormalButton if active else QStyle.StandardPixmap.SP_TitleBarMaxButton
        self.fullscreen_button.setIcon(self.style().standardIcon(icon))
        self.fullscreen_button.setToolTip("Restore media pane" if active else "Fullscreen Tools (hide media pane)")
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

    # ------------------------------
    # Tools tab auto-arrange width guard
    # ------------------------------
    def _install_tools_auto_width_guard(self):
        """Prevent the Tools tab scroll area from drifting horizontally off-screen."""
        try:
            sa = getattr(self, "tools_scroll", None)
            host = getattr(self, "_tools_scroll_host", None)
            if sa is None or host is None:
                return

            # Hide horizontal bar and force its value to 0 if anything nudges it.
            try:
                sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
                hbar = sa.horizontalScrollBar()
                hbar.valueChanged.connect(self._on_tools_hscroll_changed)
            except Exception:
                pass

            # Track viewport changes so the host always stays at least as wide as the viewport.
            try:
                vp = sa.viewport()
                if vp is not None:
                    vp.installEventFilter(self)
            except Exception:
                pass

            QTimer.singleShot(0, self._sync_tools_host_width)
            QTimer.singleShot(0, self._force_tools_scroll_left)
        except Exception:
            pass

    # ------------------------------
    # Tools tab: reorder tools (drag via grip/handle)
    # ------------------------------
    def mount_sound_section(self, key, parent):
        """Move the existing section into Sound, keeping its original owner logic."""
        sec = self._sound_sections[key]
        install_fancy_banner(sec.content, sec.title, 'sound', reuse_nested=True)
        sec.anim.stop()
        sec.toggle.blockSignals(True)
        sec.toggle.setChecked(True)
        sec._expanded = True
        sec.toggle.blockSignals(False)
        sec.header.hide()
        sec.content.setProperty("_fv_tool_snapshot_boundary", True)
        sec.content.setMaximumHeight(16777215)
        sec.content.setMinimumHeight(0)
        sec.content.show()
        sec.setParent(parent)
        sec.show()
        return sec

    def mount_image_section(self, key, parent):
        """Host the existing tool without duplicating media/queue callbacks."""
        sec = self._image_sections[key]
        install_fancy_banner(sec.content, sec.title, 'images', reuse_nested=True)
        sec.anim.stop()
        sec.toggle.blockSignals(True)
        sec.toggle.setChecked(True)
        sec._expanded = True
        sec.toggle.blockSignals(False)
        sec.header.hide()
        sec.content.setProperty("_fv_tool_snapshot_boundary", True)
        sec.content.setMaximumHeight(16777215)
        sec.content.setMinimumHeight(int(sec.content.property("expand_min_h") or 0))
        sec.content.show()
        sec.setParent(parent)
        sec.show()
        return sec

    def mount_video_section(self, key, parent):
        """Host the existing tool without duplicating media/queue callbacks."""
        sec = self._video_sections[key]
        install_fancy_banner(sec.content, sec.title, 'video', reuse_nested=True)
        sec.anim.stop()
        sec.toggle.blockSignals(True)
        sec.toggle.setChecked(True)
        sec._expanded = True
        sec.toggle.blockSignals(False)
        sec.header.hide()
        sec.content.setProperty("_fv_tool_snapshot_boundary", True)
        sec.content.setMaximumHeight(16777215)
        sec.content.setMinimumHeight(int(sec.content.property("expand_min_h") or 0))
        sec.content.show()
        sec.setParent(parent)
        sec.show()
        return sec

    def mount_production_section(self, key, parent):
        """Keep the original tool instance and initialize BeatSyncFX on demand."""
        sec = self._production_sections[key]
        if key == "beatsyncfx":
            self._load_production_beatsyncfx(True)
            if self._beatsyncfx_widget is None:
                raise RuntimeError(sec.content.layout().itemAt(0).widget().text())
        install_fancy_banner(sec.content, sec.title, 'production', reuse_nested=True)
        sec.anim.stop()
        blocked = sec.toggle.blockSignals(True)
        sec.toggle.setChecked(True)
        sec._expanded = True
        sec.toggle.blockSignals(blocked)
        sec.header.hide()
        sec.content.setProperty("_fv_tool_snapshot_boundary", True)
        sec.content.setMaximumHeight(16777215)
        sec.content.setMinimumHeight(int(sec.content.property("expand_min_h") or 0))
        sec.content.show()
        sec.setParent(parent)
        sec.show()
        return sec

    def _apply_tools_order(self, default_sections):
        """Return sections ordered by saved user order, with new tools appended."""
        secs = [s for s in (default_sections or []) if s is not None]
        # Map by visible title
        by_title = {}
        default_titles = []
        for s in secs:
            try:
                t = getattr(s, "title", None) or (s.toggle.text() if hasattr(s, "toggle") else "")
            except Exception:
                t = ""
            by_title[t] = s
            default_titles.append(t)

        saved = []
        try:
            import json as _json
            txt = self._qs.value("ToolsPane/tools_order_json", "", type=str) or ""
            if txt:
                saved = _json.loads(txt)
                if not isinstance(saved, list):
                    saved = []
        except Exception:
            saved = []

        ordered = []
        seen = set()
        for t in saved:
            if t in by_title and t not in seen:
                ordered.append(by_title[t])
                seen.add(t)
        for t in default_titles:
            if t in by_title and t not in seen:
                ordered.append(by_title[t])
                seen.add(t)
        return ordered

    def _save_tools_order(self):
        """Persist current UI order."""
        try:
            import json as _json
            lay = getattr(self, "_tools_root_layout", None)
            if lay is None:
                return
            titles = []
            for i in range(lay.count()):
                it = lay.itemAt(i)
                w = it.widget() if it is not None else None
                if w is not None and isinstance(w, CollapsibleSection):
                    try:
                        t = getattr(w, "title", None) or (w.toggle.text() if hasattr(w, "toggle") else "")
                    except Exception:
                        t = ""
                    if t:
                        titles.append(t)
            self._qs.setValue("ToolsPane/tools_order_json", _json.dumps(titles))
        except Exception:
            pass

    def _set_reorder_tools_enabled(self, on: bool):
        self._reorder_tools_enabled = bool(on)
        try:
            self._qs.setValue("ToolsPane/reorder_tools_enabled", bool(self._reorder_tools_enabled))
        except Exception:
            pass

        try:
            host = getattr(self, "_tools_reorder_host", None)
            if host is not None:
                host.setReorderEnabled(self._reorder_tools_enabled)
        except Exception:
            pass

        try:
            secs = getattr(self, "_reorder_sections", None)
            if isinstance(secs, (list, tuple)) and secs:
                for sec in secs:
                    try:
                        sec.setReorderEnabled(self._reorder_tools_enabled)
                    except Exception:
                        pass
            else:
                # Fallback (older builds)
                smap = getattr(self, "_sections_map", None)
                if isinstance(smap, dict):
                    for sec in smap.values():
                        try:
                            sec.setReorderEnabled(self._reorder_tools_enabled)
                        except Exception:
                            pass
        except Exception:
            pass

    def _sync_tools_host_width(self):
        try:
            sa = getattr(self, "tools_scroll", None)
            host = getattr(self, "_tools_scroll_host", None)
            if sa is None or host is None:
                return
            vp = sa.viewport()
            if vp is None:
                return
            w = int(vp.width())
            if w > 0 and int(host.minimumWidth()) != w:
                host.setMinimumWidth(w)
        except Exception:
            pass

    def _force_tools_scroll_left(self):
        try:
            sa = getattr(self, "tools_scroll", None)
            if sa is None:
                return
            sa.horizontalScrollBar().setValue(0)
        except Exception:
            pass

    def _on_tools_hscroll_changed(self, v):
        try:
            if int(v) != 0:
                self._force_tools_scroll_left()
        except Exception:
            pass

    def eventFilter(self, obj, ev):
        try:
            sa = getattr(self, "tools_scroll", None)
            if sa is not None and obj == sa.viewport():
                et = ev.type()
                if et == QEvent.Resize:
                    QTimer.singleShot(0, self._sync_tools_host_width)
                    QTimer.singleShot(0, self._force_tools_scroll_left)
                elif et == QEvent.Wheel:
                    # Trackpads can sneak in horizontal deltas; clamp after the event.
                    QTimer.singleShot(0, self._force_tools_scroll_left)
        except Exception:
            pass
        return super().eventFilter(obj, ev)

    def _pick_batch_files(self, for_videos=True):
        try:
            from PySide6.QtWidgets import QFileDialog
            import os
            files, _ = QFileDialog.getOpenFileNames(self, "Select files", "", "Media files (*.*)")
            paths = [p for p in files or [] if os.path.isfile(p)]
            if not paths:
                folder = QFileDialog.getExistingDirectory(self, "Or select folder")
                if folder:
                    exts_vid = {".mp4",".mov",".mkv",".webm",".avi"}
                    exts_img = {".png",".jpg",".jpeg",".bmp",".tif",".tiff",".webp"}
                    for name in os.listdir(folder):
                        p=os.path.join(folder,name); ext=os.path.splitext(name)[1].lower()
                        if os.path.isfile(p) and ((for_videos and ext in exts_vid) or ((not for_videos) and ext in exts_img)):
                            paths.append(p)
            return paths
        except Exception:
            return []

    def _ensure_input(self, allow_images: bool=False):
        if not self.main.current_path:
            QMessageBox.warning(self, "No file", "Open a video first.");
            return None
        return self.main.current_path

    def _run(self, cmd_list, outfile):
        # Enqueue instead of executing immediately
        inp = self._ensure_input()
        if not inp:
            return
        from pathlib import Path as _P
        out_path = outfile if isinstance(outfile, _P) else _P(str(outfile))
        try:
            try:
                from helpers.queue_adapter import enqueue_tool_job as enq
            except Exception:
                from queue_adapter import enqueue_tool_job as enq
            jid = enq("tools_ffmpeg", str(inp), str(out_path.parent), {"ffmpeg_cmd": cmd_list, "outfile": str(out_path)}, priority=600)
            try:
                QMessageBox.information(self, "Queued", f"Job queued to jobs/pending.\n\n{jid}")
            except Exception:
                pass
            # Do NOT switch to the Queue tab after enqueue.
            # Queueing should be silent/non-stealing: keep the user on the current tool/model tab.
            # The queue pane will refresh from its normal timer when opened.
        except Exception as e:
            try:
                QMessageBox.warning(self, "Queue error", str(e))
            except Exception:
                pass
        return



    def run_speed(self):
        inp = self._ensure_input()
        if not inp:
            return
        factor = self.speed.value() / 100.0
        try:
            out_dir = OUT_SLOW_FAST
        except Exception:
            out_dir = Path('.')
        try:
            from pathlib import Path as _P
            _P(str(out_dir)).mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

        out = out_dir / f"{inp.stem}_spd_{factor:.2f}x.mp4"
        try:
            from pathlib import Path as _P
            self._speed_last_out_dir = _P(str(out)).parent
        except Exception:
            pass
        setpts = 1.0 / float(factor if factor != 0 else 1.0)
        mute = False
        sync = True
        try:
            mute = bool(self.cb_speed_mute.isChecked())
        except Exception:
            pass
        try:
            sync = bool(self.cb_speed_sync.isChecked())
        except Exception:
            pass
        cmd = [ffmpeg_path(), "-y", "-i", str(inp), "-vf", f"setpts={setpts:.6f}*PTS"]
        if mute:
            cmd += ["-an"]
        else:
            if sync:
                atempos = []
                f = float(factor)
                while f > 2.0:
                    atempos.append("2.0"); f /= 2.0
                while f < 0.5:
                    atempos.append("0.5"); f *= 2.0
                atempos.append(f"{f:.3f}")
                cmd += ["-filter:a", "atempo=" + ",".join(atempos)]
            else:
                cmd += ["-c:a", "copy", "-shortest"]
        # Match source bitrate so output keeps similar quality/size profile
        br_flags = []
        try:
            from pathlib import Path as _P
            info = probe_media(_P(str(inp)))
            dur = float(info.get("duration") or 0.0)
            size_b = float(info.get("size") or 0.0)
            if dur > 0.0 and size_b > 0.0:
                br_kbps = int((size_b * 8.0) / (dur * 1000.0))
                if br_kbps < 300:
                    br_kbps = 300
                if br_kbps > 50000:
                    br_kbps = 50000
                br_flags = [
                    "-b:v", f"{br_kbps}k",
                    "-maxrate", f"{br_kbps}k",
                    "-bufsize", f"{br_kbps * 2}k",
                ]
        except Exception:
            br_flags = []

        cmd += ["-c:v", "libx264", "-preset", "veryfast"]
        if br_flags:
            cmd += br_flags
        cmd += ["-movflags", "+faststart", str(out)]
        self._run(cmd, out)

    
    def run_gif(self):
        inp = self._ensure_input()
        if not inp:
            return
        fmt = self.gif_fmt.currentText().strip().lower() if hasattr(self, "gif_fmt") else "gif"
        opts = gif_backend.options_from_ui(self, inp, self.gif_same.isChecked(), int(self.gif_fps.value()) if hasattr(self, "gif_fps") else 0, batch=False)
        out = OUT_VIDEOS / gif_backend.output_name_for(inp.stem, fmt, batch=False)
        # Progress + ETA like interp.py
        try:
            gif_backend.encode_with_progress(self, inp, out, opts, ffmpeg=ffmpeg_path(), work_dir=OUT_TEMP)
        except Exception:
            gif_backend.encode(inp, out, opts, ffmpeg=ffmpeg_path(), work_dir=OUT_TEMP)
        # Remember output to enable "Play last" button in the GIF UI
        try:
            self._gif_last_out = out
        except Exception:
            pass
        inp = self._ensure_input();
        if not inp: return
        out=OUT_VIDEOS / f"{inp.stem}_lastframe.png"
        cmd=[ffmpeg_path(),"-y","-sseof","-1","-i",str(inp),"-update","1","-frames:v","1",str(out)]
        self._run(cmd,out)
        inp = self._ensure_input();
        if not inp: return

    def _reverse_set_input(self, path):
        """Remember reverse tool input and update the info label."""
        try:
            from pathlib import Path as _P
            p = _P(str(path)) if path else None
        except Exception:
            p = None
        try:
            self._reverse_input_path = p
        except Exception:
            pass
        try:
            label = getattr(self, "lbl_reverse_info", None)
        except Exception:
            label = None
        if label is None:
            return
        if not p or not p.exists():
            try:
                label.setText("Using main Media Player video. No separate file loaded.")
            except Exception:
                pass
            return
        info = probe_media(p)
        try:
            name = p.name
        except Exception:
            name = str(p)
        parts = []
        try:
            w = info.get("width")
            h = info.get("height")
            if w and h:
                parts.append(f"{w}x{h}")
        except Exception:
            pass
        try:
            dur = info.get("duration")
            if dur is not None:
                parts.append(self._fmt_duration(dur))
        except Exception:
            pass
        try:
            size_b = info.get("size")
            if size_b is not None:
                parts.append(self._fmt_size(size_b))
        except Exception:
            pass
        summary = " • ".join(parts) if parts else "No details"
        try:
            label.setText(f"{name} — {summary}")
        except Exception:
            pass

    def _reverse_get_input(self):
        """Prefer a manually loaded video; fall back to the main Media Player video."""
        try:
            p = getattr(self, "_reverse_input_path", None)
        except Exception:
            p = None
        if p:
            try:
                from pathlib import Path as _P
                return _P(str(p))
            except Exception:
                pass
        return self._ensure_input()

    def _reverse_load_video(self):
        """Pick a video file to use just for the Reverse tool."""
        try:
            from PySide6.QtWidgets import QFileDialog
        except Exception:
            QFileDialog = None
        if QFileDialog is None:
            return
        exts = "Videos (*.mp4 *.mkv *.mov *.webm *.avi *.m4v *.mpg *.mpeg *.ts *.m2ts)"
        files, _ = QFileDialog.getOpenFileNames(self, "Choose video for Reverse tool", "", exts)
        if not files:
            return
        try:
            path = files[0]
        except Exception:
            return
        self._reverse_set_input(path)

    def _fmt_duration(self, seconds):
        try:
            s = int(round(float(seconds)))
            h = s // 3600
            m = (s % 3600) // 60
            s = s % 60
            return f"{h:02d}:{m:02d}:{s:02d}"
        except Exception:
            return "?"

    def _fmt_size(self, size_bytes):
        try:
            b = float(size_bytes)
        except Exception:
            return "?"
        units = ["B","KB","MB","GB","TB"]
        i = 0
        while b >= 1024 and i < len(units)-1:
            b /= 1024.0
            i += 1
        try:
            return f"{b:.1f} {units[i]}"
        except Exception:
            return f"{int(b)} {units[i]}"

    def _open_folder_in_os(self, folder_path):
        """Open a folder in the system file manager (Explorer/Finder/etc.)."""
        try:
            from pathlib import Path as _P
            fp = _P(str(folder_path))
        except Exception:
            fp = None
        if fp is None:
            return
        try:
            fp.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        try:
            if os.name == "nt":
                os.startfile(str(fp))  # type: ignore[attr-defined]
                return
        except Exception:
            pass
        # macOS / Linux fallback
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", str(fp)])
            else:
                subprocess.Popen(["xdg-open", str(fp)])
        except Exception as e:
            try:
                QMessageBox.warning(self, "Open folder", str(e))
            except Exception:
                pass

    def _reverse_open_folder(self):
        """Open Reverse tool results in Media Explorer (fallback: OS folder)."""
        folder = None
        try:
            folder = getattr(self, "_reverse_last_out_dir", None)
        except Exception:
            folder = None
        if not folder:
            try:
                folder = OUT_REVERSE
            except Exception:
                try:
                    folder = OUT_VIDEOS
                except Exception:
                    folder = Path(".")
        try:
            from pathlib import Path as _P
            fp = folder if isinstance(folder, _P) else _P(str(folder))
            try:
                fp.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass
        except Exception:
            fp = None

        # Prefer Media Explorer (single shared entry-point) if available on the main window.
        main = None
        try:
            main = getattr(self, "main", None)
        except Exception:
            main = None
        if main is None:
            try:
                main = self.window() if hasattr(self, "window") else None
            except Exception:
                main = None

        if main is not None and hasattr(main, "open_media_explorer_folder") and fp is not None:
            try:
                main.open_media_explorer_folder(str(fp), preset="videos", include_subfolders=False)
                return
            except TypeError:
                try:
                    main.open_media_explorer_folder(str(fp))
                    return
                except Exception:
                    pass
            except Exception:
                pass

        # Fallback: open in OS file browser
        if fp is not None:
            self._open_folder_in_os(fp)

    def _speed_open_folder(self):
        """Open Speed tool results in Media Explorer (fallback: OS folder)."""
        folder = None
        try:
            folder = getattr(self, "_speed_last_out_dir", None)
        except Exception:
            folder = None
        if not folder:
            try:
                folder = OUT_SLOW_FAST
            except Exception:
                try:
                    from pathlib import Path as _P
                    folder = _P(".")
                except Exception:
                    folder = None

        try:
            from pathlib import Path as _P
            fp = _P(str(folder)) if folder else None
        except Exception:
            fp = None

        # Prefer Media Explorer if available
        main = None
        try:
            main = getattr(self, "main", None)
        except Exception:
            main = None
        if main is None:
            try:
                main = self.window() if hasattr(self, "window") else None
            except Exception:
                main = None

        if main is not None and hasattr(main, "open_media_explorer_folder") and fp is not None:
            try:
                main.open_media_explorer_folder(str(fp), preset="videos", include_subfolders=False)
                return
            except TypeError:
                try:
                    main.open_media_explorer_folder(str(fp))
                    return
                except Exception:
                    pass
            except Exception:
                pass

        # Fallback: open in OS file browser
        if fp is not None:
            self._open_folder_in_os(fp)

    def _mula_open_folder(self):
        """Open HeartMuLa results in Media Explorer (fallback: OS folder)."""
        folder = None
        try:
            # Prefer the tool's current Output folder field (if the widget exists)
            w = getattr(self, "_mula_widget", None)
            if w is not None and hasattr(w, "output_dir"):
                folder = str(w.output_dir.text()).strip()
        except Exception:
            folder = None

        if not folder:
            try:
                folder = str((ROOT / "output" / "music" / "heartmula").resolve())
            except Exception:
                folder = "output/music/heartmula"

        try:
            from pathlib import Path as _P
            fp = _P(str(folder))
            try:
                fp.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass
        except Exception:
            fp = None

        # Prefer Media Explorer if available
        main = None
        try:
            main = getattr(self, "main", None)
        except Exception:
            main = None
        if main is None:
            try:
                main = self.window() if hasattr(self, "window") else None
            except Exception:
                main = None

        if main is not None and hasattr(main, "open_media_explorer_folder") and fp is not None:
            try:
                main.open_media_explorer_folder(str(fp), preset="music", include_subfolders=False)
                return
            except TypeError:
                try:
                    main.open_media_explorer_folder(str(fp))
                    return
                except Exception:
                    pass
            except Exception:
                pass

        if fp is not None:
            self._open_folder_in_os(fp)

    def run_reverse(self):
        inp = self._reverse_get_input()
        if not inp:
            return
        # Ensure info label is in sync with the file we are actually using
        try:
            self._reverse_set_input(inp)
        except Exception:
            pass
        from pathlib import Path as _P
        try:
            out_dir = OUT_REVERSE
        except Exception:
            try:
                out_dir = OUT_VIDEOS
            except Exception:
                out_dir = _P(".")
        try:
            _P(out_dir).mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        inp_path = _P(str(inp))
        out = _P(out_dir) / f"{inp_path.stem}_reversed.mp4"

        try:
            self._reverse_last_out_dir = _P(str(out)).parent
        except Exception:
            pass

        # Options
        mute = False
        try:
            mute = bool(self.cb_reverse_mute.isChecked())
        except Exception:
            pass

        audio_ok = False
        try:
            if not mute:
                audio_ok = bool(has_audio(inp_path))
        except Exception:
            audio_ok = False
        boomerang = False
        loops = 1
        try:
            boomerang = bool(self.cb_reverse_boom.isChecked())
            if boomerang:
                try:
                    loops = int(self.spin_reverse_loops.value())
                except Exception:
                    loops = 1
        except Exception:
            boomerang = False
        if loops < 1:
            loops = 1
        if loops > 9:
            loops = 9

        # Try to approximate source bitrate so reversed output keeps similar quality/size
        br_flags = []
        try:
            info = probe_media(inp_path)
            dur = float(info.get("duration") or 0.0)
            size_b = float(info.get("size") or 0.0)
            if dur > 0.0 and size_b > 0.0:
                br_kbps = int((size_b * 8.0) / (dur * 1000.0))
                if br_kbps < 300:
                    br_kbps = 300
                if br_kbps > 50000:
                    br_kbps = 50000
                br_flags = [
                    "-b:v", f"{br_kbps}k",
                    "-maxrate", f"{br_kbps}k",
                    "-bufsize", f"{br_kbps * 2}k",
                ]
        except Exception:
            br_flags = []

        ff = ffmpeg_path()
        cmd = [ff, "-y", "-i", str(inp_path)]

        if boomerang and loops > 0:
            # Forward + reverse boomerang (repeatable): duplicate streams with split/asplit so FFmpeg
            # doesn't "consume" [fwd]/[rev] once and then collapse to a single direction.
            segments = 2 * loops
            with_audio = (not mute) and audio_ok

            parts = []
            parts.append("[0:v]split=2[fv0][vtmp]")
            parts.append("[vtmp]reverse[rv0]")

            if loops > 1:
                fvouts = "".join(f"[fv{i}]" for i in range(loops))
                rvouts = "".join(f"[rv{i}]" for i in range(loops))
                parts.append(f"[fv0]split={loops}{fvouts}")
                parts.append(f"[rv0]split={loops}{rvouts}")
                v_inter = "".join(f"[fv{i}][rv{i}]" for i in range(loops))
            else:
                v_inter = "[fv0][rv0]"

            parts.append(f"{v_inter}concat=n={segments}:v=1:a=0[vout]")

            if with_audio:
                parts.append("[0:a]asplit=2[fa0][atmp]")
                parts.append("[atmp]areverse[ra0]")

                if loops > 1:
                    faouts = "".join(f"[fa{i}]" for i in range(loops))
                    raouts = "".join(f"[ra{i}]" for i in range(loops))
                    parts.append(f"[fa0]asplit={loops}{faouts}")
                    parts.append(f"[ra0]asplit={loops}{raouts}")
                    a_inter = "".join(f"[fa{i}][ra{i}]" for i in range(loops))
                else:
                    a_inter = "[fa0][ra0]"

                parts.append(f"{a_inter}concat=n={segments}:v=0:a=1[aout]")

            vf = ";".join(parts)
            cmd += ["-filter_complex", vf, "-map", "[vout]"]

            if mute or (not audio_ok):
                cmd += ["-an"]
            else:
                cmd += ["-map", "[aout]"]
        else:
            # Simple full reverse
            cmd += ["-vf", "reverse"]
            if mute:
                cmd += ["-an"]
            else:
                if audio_ok:
                    cmd += ["-af", "areverse"]

        cmd += ["-c:v", "libx264", "-preset", "veryfast"]
        if br_flags:
            cmd += br_flags
        cmd += ["-movflags", "+faststart", str(out)]

        # Use the selected input path directly so manually loaded videos work even if the main player is empty
        ok = False
        try:
            ok = bool(self._enqueue_cmd_for_input(inp_path, cmd, out))
        except Exception:
            ok = False
        if not ok:
            # Fallback to legacy path that uses the main Media Player input
            self._run(cmd, out)




    def run_reverse_batch(self):
        """Batch reverse multiple videos using current Reverse settings."""
        try:
            paths = self._batch_paths_with_dialog(title="Batch Reverse", exts=BatchSelectDialog.VIDEO_EXTS)
        except Exception:
            paths = []
        if not paths:
            return
        # Confirm with user (optional)
        try:
            if QMessageBox.question(
                self,
                "Batch Reverse",
                f"Add {len(paths)} video(s) with current Reverse settings to the queue?"
            ) != QMessageBox.Yes:
                return
        except Exception:
            pass

        mute = False
        try:
            mute = bool(self.cb_reverse_mute.isChecked())
        except Exception:
            pass
        boomerang = False
        loops = 1
        try:
            boomerang = bool(self.cb_reverse_boom.isChecked())
            if boomerang:
                try:
                    loops = int(self.spin_reverse_loops.value())
                except Exception:
                    loops = 1
        except Exception:
            boomerang = False
        if loops < 1:
            loops = 1
        if loops > 9:
            loops = 9

        from pathlib import Path as _P

        for p in paths:
            try:
                inp = _P(str(p))
            except Exception:
                continue
            if not inp.exists():
                continue
            try:
                out_dir = OUT_REVERSE
            except Exception:
                try:
                    out_dir = OUT_VIDEOS
                except Exception:
                    out_dir = _P(".")
            try:
                _P(out_dir).mkdir(parents=True, exist_ok=True)
            except Exception:
                pass
            out = _P(out_dir) / f"{inp.stem}_reversed.mp4"

            try:
                self._reverse_last_out_dir = _P(str(out)).parent
            except Exception:
                pass

            # Bitrate estimation per input file
            br_flags = []
            try:
                info = probe_media(inp)
                dur = float(info.get("duration") or 0.0)
                size_b = float(info.get("size") or 0.0)
                if dur > 0.0 and size_b > 0.0:
                    br_kbps = int((size_b * 8.0) / (dur * 1000.0))
                    if br_kbps < 300:
                        br_kbps = 300
                    if br_kbps > 50000:
                        br_kbps = 50000
                    br_flags = [
                        "-b:v", f"{br_kbps}k",
                        "-maxrate", f"{br_kbps}k",
                        "-bufsize", f"{br_kbps * 2}k",
                    ]
            except Exception:
                br_flags = []

            ff = ffmpeg_path()
            cmd = [ff, "-y", "-i", str(inp)]

            audio_ok = False
            try:
                if not mute:
                    audio_ok = bool(has_audio(inp))
            except Exception:
                audio_ok = False

            if boomerang and loops > 0:
                # Forward + reverse boomerang (repeatable): duplicate streams with split/asplit
                # so FFmpeg doesn't reuse a consumed label and end up repeating one direction.
                segments = 2 * loops
                with_audio = (not mute) and audio_ok

                parts = []
                parts.append("[0:v]split=2[fv0][vtmp]")
                parts.append("[vtmp]reverse[rv0]")

                if loops > 1:
                    fvouts = "".join(f"[fv{i}]" for i in range(loops))
                    rvouts = "".join(f"[rv{i}]" for i in range(loops))
                    parts.append(f"[fv0]split={loops}{fvouts}")
                    parts.append(f"[rv0]split={loops}{rvouts}")
                    v_inter = "".join(f"[fv{i}][rv{i}]" for i in range(loops))
                else:
                    v_inter = "[fv0][rv0]"

                parts.append(f"{v_inter}concat=n={segments}:v=1:a=0[vout]")

                if with_audio:
                    parts.append("[0:a]asplit=2[fa0][atmp]")
                    parts.append("[atmp]areverse[ra0]")

                    if loops > 1:
                        faouts = "".join(f"[fa{i}]" for i in range(loops))
                        raouts = "".join(f"[ra{i}]" for i in range(loops))
                        parts.append(f"[fa0]asplit={loops}{faouts}")
                        parts.append(f"[ra0]asplit={loops}{raouts}")
                        a_inter = "".join(f"[fa{i}][ra{i}]" for i in range(loops))
                    else:
                        a_inter = "[fa0][ra0]"

                    parts.append(f"{a_inter}concat=n={segments}:v=0:a=1[aout]")

                vf = ";".join(parts)
                cmd += ["-filter_complex", vf, "-map", "[vout]"]

                if mute or (not audio_ok):
                    cmd += ["-an"]
                else:
                    cmd += ["-map", "[aout]"]
            else:
                cmd += ["-vf", "reverse"]
                if mute:
                    cmd += ["-an"]
                else:
                    if audio_ok:
                        cmd += ["-af", "areverse"]

            cmd += ["-c:v", "libx264", "-preset", "veryfast"]
            if br_flags:
                cmd += br_flags
            cmd += ["-movflags", "+faststart", str(out)]
            try:
                self._enqueue_cmd_for_input(inp, cmd, out)
            except Exception:
                continue


    def run_trim(self):
        inp = self._ensure_input();
        if not inp: return
        start=self.trim_start.text().strip(); end=self.trim_end.text().strip()
        out=OUT_TRIMS / f"{inp.stem}_trim_{start.replace(':','-').replace('.','_')}_{(end or 'end').replace(':','-').replace('.','_')}.mp4"
        if self.trim_mode.currentIndex()==0:
            cmd=[ffmpeg_path(),"-y"]+ (["-ss",start] if start else []) + (["-to",end] if end else []) + ["-i",str(inp),"-c","copy","-movflags","+faststart",str(out)]
        else:
            cmd=[ffmpeg_path(),"-y"] + (["-ss",start] if start else []) + ["-i",str(inp)] + (["-to",end] if end else []) + ["-c:v","libx264","-preset","veryfast","-c:a","aac","-movflags","+faststart",str(out)]
        self._run(cmd,out)
    # ---- Presets helpers ----
    def _preset_dir(self):
        try:
            base = Path(config.get("last_preset_dir", str(ROOT / "presets" / "Tools")))
        except Exception:
            base = ROOT / "presets" / "Tools"
        base.mkdir(parents=True, exist_ok=True)
        return base

    def _choose_save_path(self, suggested_name):
        d = self._preset_dir()
        path = d / suggested_name
        fn, _ = QFileDialog.getSaveFileName(self, "Save preset", str(path), "FrameVision Preset (*.json)")
        if not fn:
            return None
        p = Path(fn)
        if p.suffix.lower() != ".json":
            p = p.with_suffix(".json")
        # overwrite confirmation
        if p.exists():
            res = QMessageBox.question(self, "Overwrite?", f"{p.name} already exists. Overwrite?",
                                       QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if res != QMessageBox.Yes:
                return None
        # remember folder
        try:
            config["last_preset_dir"] = str(p.parent)
            save_config()
        except Exception:
            pass
        return p

    def _choose_open_path(self):
        d = self._preset_dir()
        fn, _ = QFileDialog.getOpenFileName(self, "Load preset", str(d), "FrameVision Preset (*.json)")
        if not fn:
            return None
        p = Path(fn)
        try:
            config["last_preset_dir"] = str(p.parent)
            save_config()
        except Exception:
            pass
        return p

    # ---- Speed ----
    def _save_preset_speed(self):
        factor = self.speed.value()/100.0
        name = f"speed_{int(round(factor*100))}pct_preset.json"
        p = self._choose_save_path(name)
        if not p: return
        data = {"tool":"speed","factor":factor}
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        QMessageBox.information(self, "Preset saved", str(p))

    def _load_preset_speed(self):
        p = self._choose_open_path()
        if not p: return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("tool")!="speed": raise ValueError("Wrong preset type")
            factor = float(data.get("factor", 1.0))
            self.speed.setValue(int(round(factor*100)))
        except Exception as e:
            QMessageBox.critical(self, "Preset error", str(e))

    # ---- Resize ----
    def _save_preset_gif(self):
        inp = self._ensure_input(silent=True)
        if not inp:
            # we can still save UI-only presets without an input
            inp = Path('dummy.mp4')
        name = 'gif_preset.json'
        p = self._choose_save_path(name)
        if not p:
            return
        data = gif_backend.preset_from_ui(self, inp, self.gif_same.isChecked(), int(self.gif_fps.value()) if hasattr(self,'gif_fps') else 0)
        p.write_text(json.dumps(data, indent=2), encoding='utf-8')
        try:
            QMessageBox.information(self, 'Preset saved', str(p))
        except Exception:
            pass

    def _load_preset_gif(self):
        p = self._choose_open_path()
        if not p:
            return
        try:
            data = json.loads(p.read_text(encoding='utf-8'))
            gif_backend.apply_preset(self, data)
            try:
                QMessageBox.information(self, 'Preset loaded', str(p))
            except Exception:
                pass
        except Exception as e:
            try:
                QMessageBox.critical(self, 'Preset error', str(e))
            except Exception:
                pass
        name = "extract_preset.json"
        p = self._choose_save_path(name)
        if not p: return
        data={"tool":"extract"}
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        QMessageBox.information(self, "Preset saved", str(p))
        p = self._choose_open_path()
        if not p: return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("tool")!="extract": raise ValueError("Wrong preset type")
            QMessageBox.information(self, "Preset", "Loaded extract preset (no parameters).")
        except Exception as e:
            QMessageBox.critical(self, "Preset error", str(e))

    # ---- Trim ----
    def _save_preset_trim(self):
        start=self.trim_start.text().strip(); end=self.trim_end.text().strip()
        mode="copy" if self.trim_mode.currentIndex()==0 else "encode"
        def safe(s):
            return (s or "none").replace(":", "-").replace(".", "_").replace(" ", "")
        name = f"trim_{safe(start)}_{safe(end)}_{mode}_preset.json"
        p = self._choose_save_path(name)
        if not p: return
        data={"tool":"trim","mode":mode,"start":start,"end":end}
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        QMessageBox.information(self, "Preset saved", str(p))

    def _load_preset_trim(self):
        p = self._choose_open_path()
        if not p: return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("tool")!="trim": raise ValueError("Wrong preset type")
            mode=data.get("mode","copy"); self.trim_mode.setCurrentIndex(0 if mode=="copy" else 1)
            self.trim_start.setText(data.get("start",""))
            self.trim_end.setText(data.get("end",""))
        except Exception as e:
            QMessageBox.critical(self, "Preset error", str(e))

    # ---- Crop ----
    def _map_preset(self, enc: str, preset_txt: str) -> list[str]:
        # Map generic preset to encoder-specific flags
        p = preset_txt.lower()
        if enc in ("libx264","libx265"):
            return ["-preset", p]
        if enc.endswith("_nvenc"):
            # map to p1..p7; medium->p5
            m = {"ultrafast":"p1","superfast":"p2","veryfast":"p3","faster":"p4","fast":"p4","medium":"p5","slow":"p6","slower":"p6","veryslow":"p7"}
            return ["-preset", m.get(p, "p5")]
        if enc == "libsvtav1":
            # 0 best quality/slowest .. 13 fastest; map around medium=6
            m = {"ultrafast":"12","superfast":"11","veryfast":"10","faster":"9","fast":"8","medium":"6","slow":"4","slower":"3","veryslow":"2"}
            return ["-preset", m.get(p, "6")]
        return []

    def _audio_flags(self):
        a = (self.q_audio.currentText() if hasattr(self, 'q_audio') else "copy").lower()
        if a.startswith("copy"):
            return ["-c:a","copy"]
        if "opus" in a:
            kb = re.findall(r"(\d+)", a)
            return ["-c:a","libopus","-b:a", f"{kb[0]}k" if kb else "128k"]
        # default aac
        kb = re.findall(r"(\d+)", a)
        return ["-c:a","aac","-b:a", f"{kb[0]}k" if kb else "128k"]

    def _build_quality_cmd_for(self, inp_path):
        from pathlib import Path as _P
        enc, short = self._codec_selected()
        fmt = (self.q_format.currentText() if hasattr(self,'q_format') else "mp4").lower()
        mode = 0 if (hasattr(self,'q_mode') and self.q_mode.currentIndex()==0) else 1
        crf = int(self.q_crf.value()) if hasattr(self,'q_crf') else 23
        br = int(self.q_bitrate.value()) if hasattr(self,'q_bitrate') else 3500
        preset = self._map_preset(enc, self.q_preset.currentText() if hasattr(self,'q_preset') else "medium")

        inp = _P(inp_path)
        suf = (f"{short}_crf{crf}" if mode==0 else f"{short}_b{br}k")
        out = (OUT_VIDEOS if 'OUT_VIDEOS' in globals() else _P('.')) / f"{inp.stem}_{suf}.{fmt}"
        cmd = [ffmpeg_path(), "-y", "-i", str(inp), "-c:v", enc]

        # presets
        cmd += preset

        if mode == 0:
            if enc.endswith("_nvenc"):
                # CQ mode for NVENC
                cmd += ["-rc","vbr","-cq", str(crf), "-b:v","0"]
            elif enc == "libsvtav1":
                cmd += ["-crf", str(crf)]
            else:
                cmd += ["-crf", str(crf)]
        else:
            cmd += ["-b:v", f"{br}k", "-maxrate", f"{br}k", "-bufsize", f"{br*2}k"]

        # audio
        cmd += self._audio_flags()

        # container tweaks
        if fmt == "mp4":
            cmd += ["-movflags","+faststart"]

        return cmd, out

    def run_quality(self):
        inp = self._ensure_input()
        if not inp: return
        try:
            cmd, out = self._build_quality_cmd_for(inp)
            self._run(cmd, out)
        except Exception as e:
            try: QMessageBox.warning(self, "Quality tool", str(e))
            except Exception: pass
    def run_quality_batch_popup(self):
        # Use the new batch dialog directly
        return self.run_quality_batch()

    def run_quality_batch(self):
        paths = self._batch_paths_with_dialog(title="Batch Quality/Size", exts=BatchSelectDialog.VIDEO_EXTS)
        if not paths:
            return
        ok = 0
        for p in paths:
            try:
                cmd, out = self._build_quality_cmd_for(p)
                self._enqueue_cmd_for_input(p, cmd, out); ok += 1
            except Exception:
                continue
        try: QMessageBox.information(self, "Batch Quality", f"Queued {ok} item(s).")
        except Exception: pass

    def _probe_codecs_and_disable_unavailable(self):
        """Probe ffmpeg encoders once and grey-out unsupported codec choices in the Quality/Size tool."""
        try:
            ff = ffmpeg_path()
            out = subprocess.check_output([ff, "-hide_banner", "-encoders"], stderr=subprocess.STDOUT, text=True, creationflags=0 if os.name!="nt" else 0x08000000)
        except Exception:
            out = ""
        encs = set()
        for ln in out.splitlines():
            m = re.match(r"\s*[A-Z\.]{6}\s+(\S+)", ln)
            if m:
                encs.add(m.group(1).strip().lower())
        # Map combobox display -> encoder id
        map_disp = {
            "H.264 (x264)": "libx264",
            "H.265 (x265)": "libx265",
            "AV1 (SVT-AV1)": "libsvtav1",
            "H.264 (NVENC)": "h264_nvenc",
            "HEVC (NVENC)": "hevc_nvenc",
            "AV1 (NVENC)": "av1_nvenc",
        }
        for i in range(self.q_codec.count()):
            disp = self.q_codec.itemText(i)
            enc = map_disp.get(disp, "").lower()
            available = (enc in encs) if enc else True
            try:
                # Grey-out
                itm = self.q_codec.model().item(i)
                if itm is not None:
                    itm.setEnabled(bool(available))
                    if not available:
                        itm.setToolTip("Not available in this ffmpeg build")
                else:
                    # Fallback method
                    from PySide6.QtCore import Qt
                    self.q_codec.setItemData(i, bool(available), Qt.ItemDataRole.EnabledRole)
                    if not available:
                        self.q_codec.setItemData(i, "Not available in this ffmpeg build", Qt.ItemDataRole.ToolTipRole)
            except Exception:
                pass
    

    # ---- Image conversion helpers ----

    def _batch_paths_prompt(self, for_videos: bool|str, title: str):
        """Return a list of paths chosen via a Files/Folder dialog.
        for_videos: True -> videos only, False -> images only, "both" -> videos+images."""
        choice = self._ask_files_or_folder(title)
        allow_both = (for_videos == "both")
        if choice == "files":
            if allow_both:
                exts = "Videos & Images (*.mp4 *.mkv *.mov *.webm *.avi *.m4v *.mpg *.mpeg *.ts *.m2ts *.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff *.gif)"
                files, _ = QFileDialog.getOpenFileNames(self, "Pick files", "", exts)
                return [str(p) for p in files]
            return self._pick_video_files() if for_videos else self._pick_image_files()
        elif choice == "folder":
            title_txt = "Pick a folder with videos" if (for_videos is True) else ("Pick a folder with images" if (for_videos is False) else "Pick a folder with media")
            d = QFileDialog.getExistingDirectory(self, title_txt, "")
            if not d:
                return []
            from pathlib import Path as _P
            if allow_both:
                exts = {".mp4",".mkv",".mov",".webm",".avi",".m4v",".mpg",".mpeg",".ts",".m2ts",".jpg",".jpeg",".png",".webp",".bmp",".tif",".tiff",".gif"}
            elif for_videos:
                exts = {".mp4",".mkv",".mov",".webm",".avi",".m4v",".mpg",".mpeg",".ts",".m2ts"}
            else:
                exts = {".jpg",".jpeg",".png",".webp",".bmp",".tif",".tiff",".gif"}
            paths = []
            try:
                for name in os.listdir(d):
                    pth = _P(d) / name
                    if pth.is_file() and pth.suffix.lower() in exts:
                        paths.append(str(pth))
            except Exception:
                pass
            return paths
        else:
            return []

    def _ask_files_or_folder(self, title: str = "Batch") -> str | None:
        """Ask user to choose 'files' or 'folder'. Returns 'files', 'folder', or None."""
        try:
            msg = QMessageBox(self)
            msg.setWindowTitle(title)
            msg.setText("Choose what to batch")
            btn_files = msg.addButton("Files…", QMessageBox.AcceptRole)
            btn_folder = msg.addButton("Folder…", QMessageBox.AcceptRole)
            msg.addButton(QMessageBox.Cancel)
            msg.exec()
            clicked = msg.clickedButton()
            if clicked == btn_files:
                return "files"
            if clicked == btn_folder:
                return "folder"
            return None
        except Exception:
            return None

    def _pick_video_files(self):

        exts = "Videos (*.mp4 *.mkv *.mov *.webm *.avi *.m4v *.mpg *.mpeg *.ts *.m2ts)"
        files, _ = QFileDialog.getOpenFileNames(self, "Pick videos", "", exts)
        return [str(p) for p in files]
    def _pick_image_files(self):
        try:
            files, _ = BatchSelectDialog.pick(self, title="Batch images", exts=getattr(BatchSelectDialog, "IMAGE_EXTS", {'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff','.gif'}))
            return list(files or [])
        except Exception:
            # Fallback to native file dialog if the shared dialog isn't available
            exts = "Images (*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff *.gif)"
            files, _ = QFileDialog.getOpenFileNames(self, "Pick images", "", exts)
            return [str(p) for p in files]

    
    def _estimate_quality_for_target_image(self, inp_path: str, fmt: str, target_bytes: int, mw: int, mh: int) -> int:
        """Estimate quality (1..100) for a target size after optional resize using heuristic bits-per-pixel curves."""
        import subprocess, json, os
        # Probe size
        w = h = None
        try:
            ff = ffmpeg_path()
            probe = ff.replace("ffmpeg", "ffprobe")
            out = subprocess.check_output([probe, "-v", "error", "-select_streams", "v:0",
                                           "-show_entries", "stream=width,height",
                                           "-of", "json", inp_path], text=True, creationflags=0x08000000 if os.name=="nt" else 0)
            data = json.loads(out)
            st = (data.get("streams") or [{}])[0]
            w = int(st.get("width") or 0) or None
            h = int(st.get("height") or 0) or None
        except Exception:
            pass
        if not w or not h:
            w, h = 1920, 1080
        # Apply resize box conservatively (decrease)
        if mw or mh:
            sx = (mw / w) if mw else 1.0
            sy = (mh / h) if mh else 1.0
            s = min(sx if mw else 1.0, sy if mh else 1.0)
            if s > 0: w, h = max(1, int(w*s)), max(1, int(h*s))
        pixels = max(1, w*h)
        bpp = (target_bytes * 8.0) / pixels

        def jpg_q(b):
            pts = [(0.15,50),(0.25,60),(0.35,70),(0.55,80),(0.9,90),(1.3,95),(2.0,98)]
            if b <= pts[0][0]: return 45
            for i in range(len(pts)-1):
                x1,y1=pts[i]; x2,y2=pts[i+1]
                if b<=x2: return int(round(y1+(y2-y1)*(b-x1)/(x2-x1)))
            return 98
        def webp_q(b):
            pts = [(0.10,45),(0.20,60),(0.30,70),(0.45,80),(0.65,88),(0.85,93),(1.1,97)]
            if b <= pts[0][0]: return 40
            for i in range(len(pts)-1):
                x1,y1=pts[i]; x2,y2=pts[i+1]
                if b<=x2: return int(round(y1+(y2-y1)*(b-x1)/(x2-x1)))
            return 97

        if (fmt or "jpg").lower() == "webp":
            return max(1, min(100, webp_q(bpp)))
        return max(1, min(100, jpg_q(bpp)))
    def _build_image_cmd_for(self, inp_path):
            from pathlib import Path as _P
            fmt = (self.img_format.currentText() if hasattr(self,'img_format') else "jpg")
            q = int(self.img_quality.value()) if hasattr(self,'img_quality') else 85
            mw = int(self.img_w.value()) if hasattr(self,'img_w') else 0
            mh = int(self.img_h.value()) if hasattr(self,'img_h') else 0
            keep_meta = bool(self.img_keep_meta.isChecked()) if hasattr(self,'img_keep_meta') else False
            use_target = bool(getattr(self,'img_mode',None) and self.img_mode.currentIndex()==1 and (self.img_format.currentText().lower()!="png"))
            if use_target:
                # Convert target to bytes
                unit = (self.img_target_unit.currentText() if hasattr(self,'img_target_unit') else 'KB')
                mult = 1024 if unit=='KB' else 1024*1024
                target_bytes = int(self.img_target.value()) * mult if hasattr(self,'img_target') else 400*1024
                q = self._estimate_quality_for_target_image(str(inp_path), fmt, target_bytes, mw, mh)
    
            inp = _P(inp_path)
            suf = (f"{fmt}_t{int(self.img_target.value())}{self.img_target_unit.currentText().lower()}" if (use_target and hasattr(self,'img_target')) else f"{fmt}_q{q}") + (f"_w{mw}" if mw else "") + (f"_h{mh}" if mh else "")
            out = (OUT_IMAGES if 'OUT_IMAGES' in globals() else _P('.')) / f"{inp.stem}_{suf}.{fmt}"
    
            cmd = [ffmpeg_path(), "-y", "-i", str(inp)]
    
            # Resize if requested
            if mw or mh:
                if mw == 0: mw = -1
                if mh == 0: mh = -1
                filt = f"scale=w={mw if mw>0 else 'iw'}:h={mh if mh>0 else 'ih'}:force_original_aspect_ratio=decrease"
                cmd += ["-vf", filt]
    
            # Map format & quality
            if fmt == "jpg":
                qscale = max(2, min(31, int(round(31 - (q/100.0)*29))))
                cmd += ["-q:v", str(qscale)]
            elif fmt == "webp":
                cmd += ["-c:v", "libwebp", "-q:v", str(q), "-compression_level", "4"]
            elif fmt == "png":
                clevel = max(0, min(9, int(round((100-q)/100.0 * 9))))
                cmd += ["-compression_level", str(clevel)]
    
            if keep_meta:
                cmd += ["-map_metadata", "0"]
            else:
                cmd += ["-map_metadata", "-1"]
    
            return cmd, out

    def run_img_convert(self):
        inp = self._ensure_input(allow_images=True)
        if not inp:
            files = self._pick_image_files()
            if not files: return
            inp = files[0]
        cmd, out = self._build_image_cmd_for(inp)
        self._run(cmd, out)
    def run_img_batch_popup(self):
        # Unified batch: use shared dialog for images
        return self.run_img_batch()
    def run_img_batch_popup(self):
        choice = self._ask_files_or_folder("Batch images")
        if choice == "files":
            return self.run_img_batch()
        elif choice == "folder":
            return self.run_img_batch_folder()
        return None





    def run_img_batch(self):
        files = self._pick_image_files()
        if not files: return
        ok = 0
        for p in files:
            try:
                cmd, out = self._build_image_cmd_for(p)
                self._enqueue_cmd_for_input(p, cmd, out); ok += 1
            except Exception:
                continue
        try: QMessageBox.information(self, "Batch images", f"Queued {ok} image(s).")
        except Exception: pass
    def run_img_batch_folder(self):
        files = self._pick_image_files()
        return
        import os
        img_exts = {".jpg",".jpeg",".png",".webp",".bmp",".tif",".tiff",".gif"}
        paths = []
        for name in os.listdir(d):
            p = Path(d) / name
            if p.is_file() and p.suffix.lower() in img_exts:
                paths.append(str(p))
        if not paths:
            try: QMessageBox.information(self, "Batch folder", "No images found in that folder.")
            except Exception: pass
            return
        ok = 0
        for p in paths:
            try:
                cmd, out = self._build_image_cmd_for(p)
                self._enqueue_cmd_for_input(p, cmd, out); ok += 1
            except Exception:
                continue
        try: QMessageBox.information(self, "Batch folder", f"Queued {ok} image(s).")
        except Exception: pass
    def _enqueue_cmd_for_input(self, inp_path, cmd_list, outfile):
                try:
                    from pathlib import Path as _P
                    out_path = outfile if isinstance(outfile, _P) else _P(str(outfile))
                    try:
                        from helpers.queue_adapter import enqueue_tool_job as enq
                    except Exception:
                        from queue_adapter import enqueue_tool_job as enq
                    enq("tools_ffmpeg", str(inp_path), str(out_path.parent), {"ffmpeg_cmd": cmd_list, "outfile": str(out_path)}, priority=600)
                    return True
                except Exception:
                    return False

    def _batch_paths_with_dialog(self, title="Batch", exts=None):
        """Use the shared BatchSelectDialog to pick files. Returns list of paths (or [])."""
        try:
            files, _ = BatchSelectDialog.pick(self, title=title, exts=exts or BatchSelectDialog.VIDEO_EXTS)
            return list(files or [])
        except Exception:
            return []
    

    def run_speed_batch(self):
        paths = self._batch_paths_with_dialog(title="Batch Speed", exts=BatchSelectDialog.VIDEO_EXTS)
        if not paths:
            return
        try:
            if QMessageBox.question(self, "Batch Speed", f"Add {len(paths)} video(s) with current Speed settings to the queue?") != QMessageBox.Yes:
                return
        except Exception:
            pass
        try:
            from pathlib import Path as _P
            self._speed_last_out_dir = _P(str(OUT_SLOW_FAST))
        except Exception:
            pass
        try:
            from pathlib import Path as _P
            _P(str(OUT_SLOW_FAST)).mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        for p in paths:
            try:
                from pathlib import Path as _P
                inp = _P(p)
                factor = self.speed.value() / 100.0
                setpts = 1.0 / float(factor if factor != 0 else 1.0)
                mute = bool(self.cb_speed_mute.isChecked()) if hasattr(self, "cb_speed_mute") else False
                sync = bool(self.cb_speed_sync.isChecked()) if hasattr(self, "cb_speed_sync") else True
                out = OUT_SLOW_FAST / f"{inp.stem}_spd_{factor:.2f}x.mp4"
                cmd = [ffmpeg_path(), "-y", "-i", str(inp), "-vf", f"setpts={setpts:.6f}*PTS"]
                if mute:
                    cmd += ["-an"]
                else:
                    if sync:
                        atempos = []
                        f = float(factor)
                        while f > 2.0:
                            atempos.append("2.0"); f /= 2.0
                        while f < 0.5:
                            atempos.append("0.5"); f *= 2.0
                        atempos.append(f"{f:.3f}")
                        cmd += ["-filter:a", "atempo=" + ",".join(atempos)]
                    else:
                        cmd += ["-c:a", "copy", "-shortest"]
                # Match source bitrate so output keeps similar quality/size profile
                br_flags = []
                try:
                    info = probe_media(inp)
                    dur = float(info.get("duration") or 0.0)
                    size_b = float(info.get("size") or 0.0)
                    if dur > 0.0 and size_b > 0.0:
                        br_kbps = int((size_b * 8.0) / (dur * 1000.0))
                        if br_kbps < 300:
                            br_kbps = 300
                        if br_kbps > 50000:
                            br_kbps = 50000
                        br_flags = [
                            "-b:v", f"{br_kbps}k",
                            "-maxrate", f"{br_kbps}k",
                            "-bufsize", f"{br_kbps * 2}k",
                        ]
                except Exception:
                    br_flags = []

                cmd += ["-c:v", "libx264", "-preset", "veryfast"]
                if br_flags:
                    cmd += br_flags
                cmd += ["-movflags", "+faststart", str(out)]
                self._enqueue_cmd_for_input(inp, cmd, out)
            except Exception:
                continue

    def run_gif_batch(self):
        paths = self._batch_paths_with_dialog(title="Batch GIF", exts=BatchSelectDialog.VIDEO_EXTS)
        if not paths:
            return
        fmt = self.gif_fmt.currentText().strip().lower() if hasattr(self, "gif_fmt") else "gif"
        for p in paths:
            try:
                inp = Path(p)
                opts = gif_backend.options_from_ui(self, inp, self.gif_same.isChecked(), int(self.gif_fps.value()) if hasattr(self, "gif_fps") else 0, batch=True)
                out = OUT_VIDEOS / gif_backend.output_name_for(inp.stem, fmt, batch=True)
                cmds = gif_backend.build_commands(inp, out, opts, ffmpeg=ffmpeg_path(), work_dir=OUT_TEMP)
                self._enqueue_cmd_for_input(inp, cmds[0], out)
            except Exception:
                continue
        # Use shared batch picker for videos
        try:
            paths, _ = BatchSelectDialog.pick(self, title="Batch Crop", exts=getattr(BatchSelectDialog, "VIDEO_EXTS", {'.mp4','.mov','.mkv','.avi','.m4v','.webm','.ts','.m2ts','.wmv','.flv','.mpg','.mpeg','.3gp','.3g2','.ogv'}))
        except Exception:
            paths = []
        paths = list(paths or [])
        if not paths:
            return
        try:
            if QMessageBox.question(self, "Batch Crop", f"Add {len(paths)} video(s) with current Crop settings to the queue?") != QMessageBox.Yes:
                return
        except Exception:
            pass
        for p in paths:
            try:
                from pathlib import Path as _P
                inp=_P(p)
                y=int(self.crop_y.value()); h=int(self.crop_h.value())
                out=OUT_VIDEOS / f"{inp.stem}_crop_y{y}_h{h}.mp4"
                filter_str = f"crop=iw:{h}:0:{y}"
                cmd=[ffmpeg_path(),"-y","-i",str(inp),"-vf",filter_str,"-c:v","libx264","-preset","veryfast","-movflags","+faststart",str(out)]
                self._enqueue_cmd_for_input(inp, cmd, out)
            except Exception:
                continue
        try:
            QMessageBox.information(self, "Batch Crop", f"Queued {len(paths)} item(s).")
        except Exception:
            pass