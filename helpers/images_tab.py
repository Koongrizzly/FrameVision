"""FrameVision Images: lightweight, lazy-loaded image GUI host.

Unified creation and editing host, including independent MiniMax H3 Image.
This module owns navigation, not inference, installations or job payloads.
"""
from __future__ import annotations
from helpers.fancy_banner import set_banner_group

from dataclasses import dataclass
import importlib
import json
from pathlib import Path
import traceback

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QToolButton,
    QSizePolicy, QStyle, QPushButton, QScrollArea,
)


@dataclass(frozen=True)
class ImageTool:
    key: str
    name: str
    capability: str
    module: str
    factory: str
    hide_ids: tuple[str, ...]
    options: tuple[tuple[str, object], ...] = ()
    shared_page: str = ""
    category: str = "model"

    @property
    def label(self) -> str:
        return f"{self.name} — {self.capability}" if self.capability else self.name

    def is_hidden(self, hidden: set[str]) -> bool:
        if self.key == "flux_klein":
            return bool(hidden.intersection({"flux_klein", "flux_klein_all"})) or (
                bool(hidden.intersection({"flux_klein_4b", "klein4b", "flux4b"}))
                and bool(hidden.intersection({"flux_klein_9b", "klein9b", "flux9b"}))
            )
        # Multiple IDs here are historical aliases, not separate variants.
        return any(key in hidden for key in self.hide_ids)


IMAGE_TOOLS = (
    ImageTool("diffusers", "SD models (SD15/SDXL)", "TXT2IMG", "txt2img", "Txt2ImgPane", ("sdxl_txt2img",), shared_page="legacy"),
    ImageTool("zimage", "Z-Image Turbo (FP16)", "TXT2IMG", "txt2img", "Txt2ImgPane", ("zimage_turbo_fp16",), shared_page="legacy"),
    ImageTool("zimage_gguf", "Z-Image Turbo (GGUF Low VRAM)", "TXT2IMG + Editing", "txt2img", "Txt2ImgPane", ("zimage_turbo_gguf",), shared_page="legacy"),
    ImageTool("qwen2512", "Qwen Image 2512 (GGUF)", "TXT2IMG", "txt2img", "Txt2ImgPane", ("qwen_image_2512",), shared_page="legacy"),
    ImageTool("ideogram46", "Ideogram 4.6 Dev (GGUF)", "TXT2IMG + Editing", "ideogram46", "Ideogram46Widget", ("ideogram46", "ideogram_46", "ideogram46_gguf", "ideogram46_q4", "ideogram46_q8"), (("parent", None),)),
    ImageTool("ideogram4_gguf", "Ideogram 4", "TXT2IMG", "ideogram4", "Ideogram4Widget", ("ideogram4_gguf", "ideogram4"), (("embedded", True),)),
    ImageTool("krea2", "Krea 2 GGUF", "TXT2IMG", "krea2", "Krea2Widget", ("krea2", "krea2_gguf"), (("parent", None),)),
    ImageTool("chroma", "Chroma", "TXT2IMG", "chroma", "ChromaWindow", ("chroma",)),
    ImageTool("lens_turbo_u4", "Lens Turbo U4", "TXT2IMG", "lens_turbo_u4_ui", "LensTurboWindow", ("lens_turbo_u4",), (("embedded", True),)),
    ImageTool("boogu_image", "Boogu Image", "TXT2IMG + Editing", "boogu_ui", "BooguUI", ("boogu_image", "boogu"), (("parent", None),)),
    ImageTool("mage_image", "Mage Image", "TXT2IMG", "mage", "MageUI", ("mage_image", "mage"), (("parent", None),)),
    ImageTool("qwen2511_gguf", "Qwen Edit 2511 (GGUF)", "Editing", "qwen2511", "Qwen2511Pane", ("qwen_edit_2511_gguf", "qwen_edit_2511", "qwen2511_gguf", "qwen2511_sd_cpp"), (("parent", None), ("managed_gguf", True))),
    ImageTool("qwen2511_int4", "Qwen Edit 2511 (INT4)", "Editing", "qwen2511_int", "Qwen2511IntWidget", ("qwen_edit_2511_int4", "qwen2511_int4", "qwen2511_nunchaku_int4"), (("parent", None),)),
    ImageTool("qwen_image_21", "Qwen Image 2.1", "TXT2IMG + Editing", "qwen_image_2_1_sd_cpp_gui", "QwenImage21Widget", ("qwen_image_21", "qwen_image_2_1"), (("parent", None),)),
    ImageTool("flux_klein", "Flux Klein (4B / 9B)", "TXT2IMG + Editing", "flux_klein_editor_ui", "MainWindow", ("flux_klein_4b", "flux_klein_9b")),
    ImageTool("hidream", "HiDream", "TXT2IMG + Editing", "hidream_ui", "HiDreamUI", ("hidream", "hidream_edit", "hidream_edit_base", "hidream_edit_dev", "hidream_edit_dev_2604_bf16", "hidream_edit_both", "hidream_edit_base_fp8", "hidream_edit_dev_fp8", "hidream_edit_both_fp8", "hidream_edit_all"), (("parent", None),)),
    ImageTool("mage_edit", "Mage Edit", "Editing", "mage_edit", "MageEditUI", ("mage_edit",), (("parent", None),)),
    ImageTool("firered", "FireRed 1.1", "Editing", "firered", "FireRedPane", ("firered_11_gguf", "firered"), (("parent", None),)),
    ImageTool("minimax_h3_image", "MiniMax H3 Image", "TXT2IMG + Editing", "h3_image_gui", "GUI", ("minimax_h3_image",), (("framevision_embedded", True), ("parent", None))),
    ImageTool("animated_gif", "Animated GIF Creator", "", "", "", (), category="tool"),
    ImageTool("background_remove_inpaint", "Background Remover / SDXL Mask Inpaint", "", "", "", (), category="tool"),
    ImageTool("image_fx_lab", "Image FX Lab", "Add effects or change colors in images", "", "", (), category="tool"),
    ImageTool("thumbnail_meme", "Thumbnail / Meme Creator", "", "", "", (), category="tool"),
)
TOOLS_BY_KEY = {tool.key: tool for tool in IMAGE_TOOLS}
ROOT = Path(__file__).resolve().parents[1]
SETTINGS_PATH = ROOT / "presets" / "setsave" / "images.json"


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _saved_engine() -> str:
    own = _read_json(SETTINGS_PATH)
    key = str(own.get("engine", ""))
    if key in TOOLS_BY_KEY:
        return key
    # Preserve the last selection from the old TXT to IMG page on first run.
    legacy = _read_json(SETTINGS_PATH.with_name("txt2img.json"))
    key = str(legacy.get("engine") or legacy.get("backend") or "").lower()
    return key if key in TOOLS_BY_KEY else "diffusers"


def _hidden_ids() -> set[str]:
    from helpers import remove_hide
    return set(remove_hide.runtime_hidden_ids())


class ImagesPane(QWidget):
    fileReady = Signal(str)

    def __init__(self, app_window):
        super().__init__(app_window)
        self.app_window = app_window
        self.main = app_window
        self.setObjectName("tab_images")
        self.setProperty("_fv_skip_restore", True)
        self.setProperty("_fv_skip_snapshot", True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._preferred_key = _saved_engine()
        self._hidden_state = None
        self._cache = {}  # page key -> (wrapper, original GUI)
        self._active_page = None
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
        self.engine_combo = QComboBox(self)
        self.engine_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.engine_combo.setMinimumContentsLength(12)
        self.engine_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.engine_combo.setToolTip("Select an image model or tool. Models and utilities are grouped separately.")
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
        self._empty = QLabel("Loading image tool…", self._body)
        self._empty.setWordWrap(True)
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._body_layout.addWidget(self._empty, 1)
        self._active_page = self._empty
        self.engine_combo.currentIndexChanged.connect(self._selection_changed)
        self.refresh_hidden_tools(force=True)
        # Hide/Unhide is applied on restart; no live polling.

    def _save_engine(self, key):
        try:
            SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = SETTINGS_PATH.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"engine": key}, indent=2) + "\n", encoding="utf-8")
            tmp.replace(SETTINGS_PATH)
        except OSError as exc:
            print("[images] Could not save selection:", exc)

    def _is_current_tab(self):
        tabs = getattr(self.app_window, "tabs", None)
        return tabs is not None and tabs.currentWidget() is self

    def _sync_tab_visibility(self):
        tabs = getattr(self.app_window, "tabs", None)
        if tabs is None:
            return
        index = tabs.indexOf(self)
        if index < 0:
            return
        available = self.engine_combo.currentData() is not None
        if not available:
            self.set_fullscreen(False)
        if hasattr(tabs, "setTabVisible") and tabs.isTabVisible(index) != available:
            tabs.setTabVisible(index, available)

    def refresh_hidden_tools(self, force=False):
        if self._closing:
            return
        try:
            hidden = _hidden_ids()
        except Exception as exc:
            # Keep previous state if the manager is temporarily unavailable.
            if self._hidden_state is not None:
                return
            print("[images] Could not load hide state:", exc)
            hidden = set()
        state = frozenset(hidden)
        if force or state != self._hidden_state:
            self._hidden_state = state
            old_key = self.engine_combo.currentData()
            visible = sorted((tool for tool in IMAGE_TOOLS if not tool.is_hidden(hidden)), key=lambda tool: tool.name.casefold())
            previous = self.engine_combo.blockSignals(True)
            try:
                self.engine_combo.clear()
                for tool in visible:
                    if tool.category == "model":
                        self.engine_combo.addItem(tool.label, tool.key)
                if any(tool.category == "tool" for tool in visible):
                    if self.engine_combo.count():
                        self.engine_combo.insertSeparator(self.engine_combo.count())
                    self.engine_combo.addItem("— TOOLS —", None)
                    heading = self.engine_combo.model().item(self.engine_combo.count() - 1)
                    heading.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    font = heading.font()
                    font.setBold(True)
                    heading.setFont(font)
                    heading.setFlags(Qt.ItemFlag.NoItemFlags)
                    for tool in visible:
                        if tool.category == "tool":
                            self.engine_combo.addItem(tool.label, tool.key)
                if visible:
                    keys = {tool.key for tool in visible}
                    preferred = next((key for key in (old_key, self._preferred_key, "diffusers") if key in keys), None)
                    if preferred is None:
                        preferred = next((tool.key for tool in visible if tool.category == "model"), visible[0].key)
                    self.engine_combo.setCurrentIndex(self.engine_combo.findData(preferred))
                else:
                    self.engine_combo.addItem("All image tools hidden", None)
                self.engine_combo.setEnabled(bool(visible))
            finally:
                self.engine_combo.blockSignals(previous)
            if not visible:
                self._active_key = None
                self._empty.setText("All image tools are hidden. Unhide a model in Remove / Hide.")
                self._display(self._empty)
            elif self._active_page is self._empty:
                self._empty.setText("Loading image tool…")
        self._sync_tab_visibility()
        if self.isVisible() and self._is_current_tab() and self.engine_combo.currentData() != self._active_key:
            self._load_selected()

    def showEvent(self, event):
        super().showEvent(event)
        # Defer construction until the main application/queue is fully built.
        QTimer.singleShot(0, self._load_selected)

    def _selection_changed(self, *_):
        key = self.engine_combo.currentData()
        if key in TOOLS_BY_KEY:
            self._preferred_key = key
            self._save_engine(key)
        if self._is_current_tab() and self.isVisible():
            self._load_selected()

    def _display(self, page):
        if self._active_page is not page:
            if self._active_page is not None:
                self._active_page.hide()
                self._body_layout.removeWidget(self._active_page)
            self._active_page = page
            self._body_layout.addWidget(page, 1)
        page.show()
        if self._error_page is not None and self._error_page is not page:
            self._error_page.deleteLater()
            self._error_page = None

    def _new_page(self, tool):
        wrapper = QWidget(self._body)
        wrapper.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(wrapper)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        try:
            if tool.category == "tool":
                scroll = QScrollArea(wrapper)
                scroll.setWidgetResizable(True)
                scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
                scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
                widget = self.app_window.tools.mount_image_section(tool.key, scroll)
                scroll.setWidget(widget)
                layout.addWidget(scroll, 1)
                for inner in widget.findChildren(QScrollArea):
                    if inner.verticalScrollBarPolicy() != Qt.ScrollBarPolicy.ScrollBarAlwaysOff:
                        inner.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
                return wrapper, widget
            module = importlib.import_module(f"helpers.{tool.module}")
            factory = getattr(module, tool.factory)
            if tool.shared_page == "legacy":
                widget = factory(self.app_window, managed_engine=tool.key)
                widget.fileReady.connect(self.fileReady.emit)
            else:
                kwargs = dict(tool.options)
                if "parent" in kwargs:
                    kwargs["parent"] = wrapper
                if tool.key in {"qwen2511_int4", "mage_edit"}:
                    kwargs["root"] = ROOT
                wrapper.main = self.app_window
                widget = factory(**kwargs)
                if tool.key == "qwen2511_int4":
                    widget.setProperty("_fv_skip_restore", True)
                    widget.setProperty("_fv_skip_snapshot", True)
                if tool.key == "qwen2511_gguf":
                    widget.main = self.app_window
                    self.app_window.qwen2511 = widget
                # Preserve the existing Mage signal connection from txt2img.
                if tool.key == "mage_image":
                    widget.generated.connect(self.fileReady.emit)
                if tool.key == "minimax_h3_image":
                    widget.sig.done.connect(self._h3_result)
            set_banner_group(widget, 'images')
            if not isinstance(widget, QWidget):
                raise TypeError(f"{tool.factory} did not return a PySide6 widget")
            widget.setParent(wrapper)
            widget.setWindowFlags(Qt.WindowType.Widget)
            widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            layout.addWidget(widget, 1)
            return wrapper, widget
        except Exception:
            wrapper.deleteLater()
            raise

    def _h3_result(self, paths, error):
        if not error and paths:
            self.fileReady.emit(str(paths[0]))

    def _load_selected(self):
        if self._loading or self._closing or not self._is_current_tab() or not self.isVisible():
            return
        key = self.engine_combo.currentData()
        tool = TOOLS_BY_KEY.get(key)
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
            if tool.shared_page == "legacy":
                widget.set_managed_engine(key)
            self._active_key = key
            self._display(page)
        except Exception as exc:
            traceback.print_exc()
            self._active_key = key
            self._show_error(tool, exc)
        finally:
            self._loading = False
        # Some existing constructors process Qt events. Respect a selection made
        # during construction rather than leaving a mismatched model visible.
        if self.engine_combo.currentData() != key:
            QTimer.singleShot(0, self._load_selected)

    def _show_error(self, tool, exc):
        page = QWidget(self._body)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 4)
        label = QLabel(f"Could not load {tool.name}.\n\n{type(exc).__name__}: {exc}\n\nCheck the model installation and required helper/runtime files.", page)
        label.setWordWrap(True)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(label)
        retry = QPushButton("Retry", page)
        retry.clicked.connect(self._load_selected)
        layout.addWidget(retry)
        layout.addStretch(1)
        self._display(page)
        self._error_page = page

    def _set_fullscreen_button(self, active):
        previous = self.fullscreen_button.blockSignals(True)
        self.fullscreen_button.setChecked(bool(active))
        icon = QStyle.StandardPixmap.SP_TitleBarNormalButton if active else QStyle.StandardPixmap.SP_TitleBarMaxButton
        self.fullscreen_button.setIcon(self.style().standardIcon(icon))
        self.fullscreen_button.setToolTip("Restore media pane" if active else "Fullscreen Images (hide media pane)")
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

    def prepare_optional_entry_removal(self, entry_id):
        # Release the persistent INT4 process before its environment is removed.
        # Ordinary hide/unhide never cancels a running job.
        if entry_id in TOOLS_BY_KEY["qwen2511_int4"].hide_ids:
            cached = self._cache.get("qwen2511_int4")
            if cached is not None:
                cached[1].stop_backend()

    def shutdown(self):
        """Close only instantiated tools, never destroy them on model switching."""
        if self._closing:
            return
        self._closing = True
        self.set_fullscreen(False)
        for _, widget in self._cache.values():
            try:
                widget.close()
            except Exception as exc:
                print("[images] Tool shutdown failed:", exc)
