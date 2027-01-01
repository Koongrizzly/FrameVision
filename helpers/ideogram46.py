"""Ideogram 4.6 GGUF widget; portable FrameVision paths, asynchronous CLI."""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets as W

ROOT = Path(__file__).resolve().parents[1]
INSTALLER = ROOT / "presets" / "extra_env" / "ideogram46.py"
SETTINGS = ROOT / "presets" / "setsave" / "ideogram46.json"
MODEL = ROOT / "models" / "ideogram4_gguf"
RUNTIME = ROOT / "presets" / "bin"

QUANTS = {
    "Q4_K_M": ("ideogram_4.6-Q4_K_M.gguf", 5_800_000_000),
    "Q8_0": ("ideogram_4.6-Q8_0.gguf", 10_000_000_000),
}

ASPECTS = {
    "Custom": None,
    "1:1 Square": (1, 1),
    "16:9 Landscape": (16, 9),
    "9:16 Portrait": (9, 16),
    "4:3 Landscape": (4, 3),
    "3:4 Portrait": (3, 4),
    "3:2 Landscape": (3, 2),
    "2:3 Portrait": (2, 3),
    "21:9 Ultrawide": (21, 9),
    "9:21 Tall": (9, 21),
    "6:1 Panorama": (6, 1),
    "1:6 Vertical Strip": (1, 6),
}

# Grouped by aspect; new presets use CLI-compatible multiples of 16.
# Retain the original presets and labels for existing saved settings.
_PRESET_SIZES = {
    "1:1": [(1024, 1024), (1536, 1536), (2048, 2048), (3072, 3072), (4096, 4096)],
    "16:9": [(1280, 720), (1920, 1080), (2560, 1440), (3072, 1728), (3840, 2160), (4096, 2304)],
    "9:16": [(720, 1280), (1080, 1920), (1440, 2560), (1728, 3072), (2160, 3840), (2304, 4096)],
    "4:3": [(1024, 768), (1600, 1200), (2048, 1536), (3072, 2304), (3840, 2880), (4096, 3072)],
    "3:4": [(768, 1024), (1200, 1600), (1536, 2048), (2304, 3072), (2880, 3840), (3072, 4096)],
    "3:2": [(1536, 1024), (2304, 1536), (3072, 2048), (3840, 2560), (4080, 2720)],
    "2:3": [(1024, 1536), (1536, 2304), (2048, 3072), (2560, 3840), (2720, 4080)],
    "21:9": [(1792, 768), (2560, 1080), (3136, 1344), (4032, 1728)],
    "9:21": [(768, 1792), (1152, 2688), (1344, 3136), (1728, 4032)],
    "6:1": [(1536, 256), (2304, 384), (3072, 512), (4032, 672)],
    "1:6": [(256, 1536), (384, 2304), (512, 3072), (672, 4032)],
}
RESOLUTION_PRESETS = {"Custom": None}
for _ratio, _sizes in _PRESET_SIZES.items():
    for _w, _h in _sizes:
        RESOLUTION_PRESETS[f"{_ratio} — {_w} × {_h}"] = (_w, _h)


def matching_aspect(w, h):
    # The legacy 1080p and ultrawide presets are nominal aspect ratios.
    for prefix, sizes in _PRESET_SIZES.items():
        if (w, h) in sizes:
            return next(label for label in ASPECTS if label.startswith(prefix + " "))
    for label, ratio in ASPECTS.items():
        if ratio and w * ratio[1] == h * ratio[0]:
            return label
    # Keep the correct orientation label when swapping a legacy nominal preset.
    for prefix, sizes in _PRESET_SIZES.items():
        if (h, w) in sizes:
            a, b = prefix.split(":")
            reverse = b + ":" + a + " "
            return next(label for label in ASPECTS if label.startswith(reverse))
    return "Custom"


def aspect_dimensions(ratio, long_side):
    """Keep the long side close to the current size while respecting CLI alignment."""
    from math import gcd
    rw, rh = ratio
    divisor = gcd(rw, rh)
    rw, rh = rw // divisor, rh // divisor
    lo = (256 + 16 * min(rw, rh) - 1) // (16 * min(rw, rh))
    hi = 4096 // (16 * max(rw, rh))
    units = max(lo, min(hi, round(long_side / (16 * max(rw, rh)))))
    return rw * units * 16, rh * units * 16


def valid(path,minimum,gguf=False):
    try:
        if path.stat().st_size<minimum: return False
        if gguf:
            with path.open('rb') as f: return f.read(4)==b'GGUF'
        return path.is_file()
    except OSError: return False


class NoWheelCombo(W.QComboBox):
    def wheelEvent(self, e):
        e.ignore()


class NoWheelSpin(W.QSpinBox):
    def wheelEvent(self, e):
        e.ignore()


class NoWheelDouble(W.QDoubleSpinBox):
    def wheelEvent(self, e):
        e.ignore()


class ClickableLabel(W.QLabel):
    doubleClicked = QtCore.Signal()

    def mouseDoubleClickEvent(self, event):
        self.doubleClicked.emit()
        super().mouseDoubleClickEvent(event)


class ImagePreviewView(W.QGraphicsView):
    def __init__(self, pixmap, parent=None):
        super().__init__(parent)
        self._scene = W.QGraphicsScene(self)
        self.setScene(self._scene)
        self._item = self._scene.addPixmap(pixmap)
        self._scene.setSceneRect(self._item.boundingRect())
        self.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(W.QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(W.QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self._fit = True
        self.fit_image()

    def fit_image(self):
        self._fit = True
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._apply_fit()

    def _apply_fit(self):
        if self._fit and not self._item.boundingRect().isEmpty():
            self.resetTransform()
            self.fitInView(self._item, QtCore.Qt.AspectRatioMode.KeepAspectRatio)
            self.centerOn(self._item)

    def showEvent(self, event):
        super().showEvent(event)
        QtCore.QTimer.singleShot(0, self._apply_fit)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if getattr(self, '_fit', False):
            self._apply_fit()

    def set_zoom(self, scale):
        self._fit = False
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scale = max(0.01, min(16.0, scale))
        self.resetTransform()
        self.scale(scale, scale)

    def zoom_by(self, factor):
        self.set_zoom(self.transform().m11() * factor)

    def wheelEvent(self, event):
        if event.angleDelta().y():
            self.zoom_by(1.25 if event.angleDelta().y() > 0 else 0.8)
            event.accept()
        else:
            super().wheelEvent(event)


class ImagePreviewDialog(W.QDialog):
    def __init__(self, image_path: str, title: str = "Preview", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setWindowFlag(QtCore.Qt.WindowType.WindowMaximizeButtonHint, True)
        self.resize(1000, 800)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        pixmap = QtGui.QPixmap(str(image_path))
        info = W.QLabel(f"{image_path} — {pixmap.width()} × {pixmap.height()}", self)
        info.setWordWrap(True)
        layout.addWidget(info)
        controls = W.QHBoxLayout()
        layout.addLayout(controls)
        if pixmap.isNull():
            label = W.QLabel("Could not load preview.", self)
            label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(label, 1)
        else:
            self.view = ImagePreviewView(pixmap, self)
            layout.addWidget(self.view, 1)
            for title, action in (
                ("Fit / Reset", self.view.fit_image),
                ("100%", lambda: self.view.set_zoom(1.0)),
                ("Zoom −", lambda: self.view.zoom_by(0.8)),
                ("Zoom +", lambda: self.view.zoom_by(1.25)),
            ):
                button = W.QPushButton(title, self)
                button.clicked.connect(action)
                controls.addWidget(button)
            self.view.setToolTip("Mouse wheel to zoom; drag to pan. Fit / Reset restores the full image.")
        controls.addStretch(1)
        close_btn = W.QPushButton("Close", self)
        close_btn.clicked.connect(self.accept)
        controls.addWidget(close_btn)


class Ideogram46Widget(W.QWidget):
    def __init__(self, parent=None, embedded=None):
        super().__init__(parent)
        self.embedded_in_framevision = (not __name__ == "__main__") if embedded is None else bool(embedded)
        self.proc = None
        self.kind = ""
        self.output = None
        self.logfile = None
        self.pixmap = None
        self._ignore_setting_updates = False
        self.settings = {}
        try:
            s = json.loads(SETTINGS.read_text(encoding="utf-8"))
            self.settings = s if isinstance(s, dict) else {}
        except (OSError, ValueError):
            pass

        outer = W.QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(6)

        self.tabs = W.QTabWidget(self)
        outer.addWidget(self.tabs, 1)
        self.gen = self.page("Generation")
        self.config = self.page("Settings")

        self.prompt = W.QPlainTextEdit(self)
        self.prompt.setPlaceholderText("Describe the image, or describe the changes to your reference images.")
        self.prompt.setMinimumHeight(140)
        self.gen.addWidget(W.QLabel("Prompt", self))
        self.gen.addWidget(self.prompt)

        self.mode = NoWheelCombo(self)
        self.mode.addItems(["Generate image", "Edit image / multiple references"])
        self.gen.addWidget(self.mode)

        self.refs = W.QListWidget(self)
        self.refs.setSelectionMode(W.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.refs.setMinimumHeight(170)
        self.refs.setIconSize(QtCore.QSize(72, 72))
        self.refs.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.refs.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.refs.itemDoubleClicked.connect(self.preview_selected_reference)
        self.gen.addWidget(W.QLabel("Reference images (in prompt order)", self))
        self.gen.addWidget(self.refs)

        row = W.QHBoxLayout()
        self.add_button = W.QPushButton("Add images", self)
        self.remove_button = W.QPushButton("Remove selected", self)
        self.clear_button = W.QPushButton("Clear", self)
        self.up = W.QPushButton("Up", self)
        self.down = W.QPushButton("Down", self)
        self.preview_ref_button = W.QPushButton("Preview selected", self)
        for b in (self.add_button, self.remove_button, self.clear_button, self.up, self.down, self.preview_ref_button):
            row.addWidget(b)
        self.gen.addLayout(row)
        self.add_button.clicked.connect(self.add_refs)
        self.remove_button.clicked.connect(self.remove_refs)
        self.clear_button.clicked.connect(self.clear_refs)
        self.up.clicked.connect(lambda: self.move_ref(-1))
        self.down.clicked.connect(lambda: self.move_ref(1))
        self.preview_ref_button.clicked.connect(self.preview_selected_reference)

        self.original = W.QCheckBox("Use first reference resolution for edits", self)
        self.original.setChecked(True)
        self.gen.addWidget(self.original)

        self.original.setToolTip("When checked, edits use the first reference image's resolution. Selecting or manually changing an output size turns this override off.")
        generation_form = W.QFormLayout()
        generation_form.setFieldGrowthPolicy(W.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.gen.addLayout(generation_form)

        self.aspect_preset = NoWheelCombo(self)
        self.aspect_preset.addItems(list(ASPECTS))
        self.aspect_preset.setToolTip("Selecting an aspect immediately updates width and height, keeping the long side as close as possible.")
        generation_form.addRow("Aspect preset", self.aspect_preset)

        self.resolution_preset = NoWheelCombo(self)
        self.resolution_preset.addItems(list(RESOLUTION_PRESETS))
        self.resolution_preset.setMaxVisibleItems(24)
        self.resolution_preset.setToolTip("Selecting a resolution updates width, height and aspect immediately. Large images may use substantially more VRAM.")
        generation_form.addRow("Resolution preset", self.resolution_preset)

        self.width = self.spin(256, 4096, 1024, 16)
        self.height = self.spin(256, 4096, 1024, 16)
        generation_form.addRow("Width", self.width)
        generation_form.addRow("Height", self.height)

        size_buttons = W.QHBoxLayout()
        self.swap_wh = W.QPushButton("Swap W/H", self)
        self.apply_aspect = W.QPushButton("Apply aspect", self)
        self.apply_preset = W.QPushButton("Apply resolution", self)
        size_buttons.addWidget(self.swap_wh)
        size_buttons.addWidget(self.apply_aspect)
        size_buttons.addWidget(self.apply_preset)
        generation_form.addRow("", self._wrap_layout(size_buttons))

        self.steps = self.spin(1, 100, 12)
        generation_form.addRow("Sampling steps", self.steps)

        self.preview = ClickableLabel("Output preview", self)
        self.preview.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumHeight(220)
        self.preview.setFrameShape(W.QFrame.Shape.StyledPanel)
        self.preview.doubleClicked.connect(self.preview_output)
        self.gen.addWidget(self.preview)
        self.output_preview_button = W.QPushButton("Open output preview", self)
        self.output_preview_button.clicked.connect(self.preview_output)
        self.gen.addWidget(self.output_preview_button)
        self.gen.addStretch(1)

        form = W.QFormLayout()
        form.setFieldGrowthPolicy(W.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.config.addLayout(form)

        self.quant = NoWheelCombo(self)
        self.quant.addItems(list(QUANTS))
        form.addRow("Checkpoint", self.quant)

        self.cfg = NoWheelDouble(self)
        self.cfg.setRange(1.0, 20.0)
        self.cfg.setDecimals(2)
        self.cfg.setValue(1.0)
        self.cfg.setSingleStep(0.1)
        form.addRow("CFG scale", self.cfg)

        self.seed = self.spin(0, 2_147_483_647, 42)
        self.random = W.QCheckBox("Randomize seed", self)
        self.random.setChecked(True)
        seed_row = W.QHBoxLayout()
        seed_row.addWidget(self.seed, 1)
        self.new_seed_btn = W.QPushButton("New seed", self)
        seed_row.addWidget(self.new_seed_btn)
        form.addRow("Seed", self._wrap_layout(seed_row))
        form.addRow("", self.random)

        self.offload = W.QCheckBox("Keep text encoder on CPU (lower VRAM, slower)", self)
        form.addRow("", self.offload)

        self.install_status = W.QLabel(self)
        self.install_status.setWordWrap(True)
        self.config.addWidget(self.install_status)

        self.verify = W.QPushButton("Verify Install", self)
        self.verify.clicked.connect(self.verify_install)
        self.config.addWidget(self.verify)

        info = W.QLabel(
            "Ideogram 4.6 Dev: non-commercial model licence.\n"
            "Native Snapback and Magic Prompt are not enabled in this CLI version.",
            self,
        )
        info.setWordWrap(True)
        self.config.addWidget(info)
        self.config.addStretch(1)

        self.status = W.QLabel("Ready", self)
        self.status.setWordWrap(True)
        outer.addWidget(self.status)

        self.logs = W.QPlainTextEdit(self)
        self.logs.setReadOnly(True)
        self.logs.document().setMaximumBlockCount(2000)
        self.logs.setMaximumHeight(140)
        outer.addWidget(self.logs)

        buttons = W.QHBoxLayout()
        self.generate = W.QPushButton("Generate", self)
        self.queue_button = W.QPushButton("Add to queue", self)
        self.cancel = W.QPushButton("Cancel", self)
        self.open_folder = W.QPushButton("Open output folder", self)
        self.cancel.setEnabled(False)
        for b in (self.generate, self.queue_button, self.cancel, self.open_folder):
            buttons.addWidget(b)
        outer.addLayout(buttons)
        self.generate.clicked.connect(self.run_generation)
        try:
            from helpers.batch import add_image_batch_button
        except ImportError:
            from batch import add_image_batch_button
        self.prompt_batch_button = add_image_batch_button(buttons, self, self._submit_prompt_batch, allow_files=lambda: self.mode.currentIndex() == 1, title='Ideogram 4.6 batch', ready=lambda: not self.proc)
        self.queue_button.clicked.connect(self.queue_generation)
        self.cancel.clicked.connect(self.stop)
        self.open_folder.clicked.connect(self.open_output)
        self.apply_host_button_visibility()

        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.save)

        self.restore()
        self.mode.currentIndexChanged.connect(self.update_mode)
        self.aspect_preset.currentIndexChanged.connect(self.on_aspect_changed)
        self.resolution_preset.currentIndexChanged.connect(self.on_resolution_preset_changed)
        self.apply_aspect.clicked.connect(self.apply_aspect_preset)
        self.apply_preset.clicked.connect(self.apply_resolution_preset)
        self.swap_wh.clicked.connect(self.swap_dimensions)
        self.random.toggled.connect(self.update_seed_enabled)
        self.new_seed_btn.clicked.connect(self.make_new_seed)

        for obj in (
            self.mode,
            self.quant,
            self.width,
            self.height,
            self.steps,
            self.cfg,
            self.seed,
            self.random,
            self.original,
            self.offload,
            self.aspect_preset,
            self.resolution_preset,
        ):
            sig = getattr(obj, "currentIndexChanged", None) or getattr(obj, "valueChanged", None) or getattr(obj, "toggled", None)
            if sig is not None:
                sig.connect(self.defer_save)

        self.prompt.textChanged.connect(self.defer_save)
        self.refs.model().rowsInserted.connect(self.defer_save)
        self.refs.model().rowsRemoved.connect(self.defer_save)
        self.width.valueChanged.connect(self.on_manual_size_changed)
        self.height.valueChanged.connect(self.on_manual_size_changed)
        self.update_mode()
        self.update_seed_enabled()
        self.refresh()
        self.update_preview()

    def apply_host_button_visibility(self):
        """Show direct-generate controls only in standalone mode.

        When embedded in FrameVision, the widget should use the queue system,
        so direct generation controls and the local log panel are hidden.
        """
        if self.embedded_in_framevision:
            self.generate.hide()
            self.cancel.hide()
            self.queue_button.show()
            self.logs.hide()
        else:
            self.generate.show()
            self.cancel.show()
            self.queue_button.show()
            self.logs.show()

    def _wrap_layout(self, layout: W.QLayout) -> W.QWidget:
        widget = W.QWidget(self)
        widget.setLayout(layout)
        return widget

    def page(self, name):
        scroll = W.QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = W.QWidget(scroll)
        layout = W.QVBoxLayout(body)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        scroll.setWidget(body)
        self.tabs.addTab(scroll, name)
        return layout

    def spin(self, lo, hi, val, step=1):
        s = NoWheelSpin(self)
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setValue(val)
        return s

    def restore(self):
        s = self.settings
        self._ignore_setting_updates = True
        try:
            for key, obj in [("width", self.width), ("height", self.height), ("steps", self.steps), ("seed", self.seed), ("cfg", self.cfg)]:
                try:
                    obj.setValue(float(s[key]) if key == "cfg" else int(s[key]))
                except (KeyError, ValueError, TypeError):
                    pass
            for key, obj in [("random", self.random), ("original", self.original), ("offload", self.offload)]:
                if isinstance(s.get(key), bool):
                    obj.setChecked(s[key])
            self.quant.setCurrentText(str(s.get("quant", "Q4_K_M")))
            self.mode.setCurrentIndex(1 if s.get("mode") == 1 else 0)
            self.prompt.setPlainText(str(s.get("prompt", "")))
            self.aspect_preset.setCurrentText(str(s.get("aspect_preset", "Custom")))
            self.resolution_preset.setCurrentText(str(s.get("resolution_preset", "Custom")))
            if isinstance(s.get("refs"), list):
                self.refs.clear()
                for p in s["refs"]:
                    if isinstance(p, str) and Path(p).is_file():
                        self.add_reference_item(p)
        finally:
            self._ignore_setting_updates = False
        self.sync_preset_labels_from_size()

    def defer_save(self, *args):
        if self._ignore_setting_updates:
            return
        self.timer.start(300)

    def save(self, *args):
        self.settings.update(
            dict(
                width=self.width.value(),
                height=self.height.value(),
                steps=self.steps.value(),
                seed=self.seed.value(),
                cfg=self.cfg.value(),
                random=self.random.isChecked(),
                original=self.original.isChecked(),
                offload=self.offload.isChecked(),
                quant=self.quant.currentText(),
                mode=self.mode.currentIndex(),
                prompt=self.prompt.toPlainText(),
                refs=self.reference_paths(),
                last_ref_dir=self.settings.get("last_ref_dir", str(ROOT)),
                aspect_preset=self.aspect_preset.currentText(),
                resolution_preset=self.resolution_preset.currentText(),
            )
        )
        try:
            SETTINGS.parent.mkdir(parents=True, exist_ok=True)
            tmp = SETTINGS.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.settings, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(SETTINGS)
        except OSError as e:
            self.status.setText(f"Settings save failed: {e}")

    def reference_paths(self):
        out = []
        for i in range(self.refs.count()):
            item = self.refs.item(i)
            out.append(item.data(QtCore.Qt.ItemDataRole.UserRole) or item.text())
        return out

    def add_reference_item(self, path: str):
        p = Path(path)
        item = W.QListWidgetItem(p.name)
        item.setData(QtCore.Qt.ItemDataRole.UserRole, str(p))
        item.setToolTip(str(p))
        pix = QtGui.QPixmap(str(p))
        if not pix.isNull():
            item.setIcon(QtGui.QIcon(pix.scaled(72, 72, QtCore.Qt.AspectRatioMode.KeepAspectRatio, QtCore.Qt.TransformationMode.SmoothTransformation)))
        self.refs.addItem(item)

    def add_refs(self):
        files, _ = W.QFileDialog.getOpenFileNames(
            self,
            "Reference images",
            self.settings.get("last_ref_dir", str(ROOT)),
            "Images (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if files:
            self.settings["last_ref_dir"] = str(Path(files[0]).parent)
            existing = set(self.reference_paths())
            for f in files:
                if f not in existing:
                    self.add_reference_item(f)
            self.save()

    def clear_refs(self):
        self.refs.clear()
        self.save()

    def remove_refs(self):
        for item in self.refs.selectedItems():
            self.refs.takeItem(self.refs.row(item))
        self.save()

    def move_ref(self, delta):
        i = self.refs.currentRow()
        j = i + delta
        if 0 <= i < self.refs.count() and 0 <= j < self.refs.count():
            item = self.refs.takeItem(i)
            self.refs.insertItem(j, item)
            self.refs.setCurrentRow(j)
            self.save()

    def preview_selected_reference(self, *args):
        item = self.refs.currentItem()
        if not item:
            W.QMessageBox.information(self, "No selection", "Select a reference image first.")
            return
        path = item.data(QtCore.Qt.ItemDataRole.UserRole) or item.text()
        if not Path(path).is_file():
            W.QMessageBox.warning(self, "Missing file", path)
            return
        dlg = ImagePreviewDialog(path, f"Reference preview — {Path(path).name}", self)
        dlg.exec()

    def preview_output(self):
        if not self.output or not Path(self.output).is_file():
            W.QMessageBox.information(self, "No output", "No generated output available yet.")
            return
        dlg = ImagePreviewDialog(str(self.output), f"Output preview — {Path(self.output).name}", self)
        dlg.exec()

    def update_mode(self, *args):
        edit = self.mode.currentIndex() == 1
        for w in (self.refs, self.add_button, self.remove_button, self.clear_button, self.up, self.down, self.preview_ref_button, self.original):
            w.setEnabled(edit)

    def update_seed_enabled(self, *args):
        manual = not self.random.isChecked()
        self.seed.setEnabled(manual)
        self.new_seed_btn.setEnabled(True)

    def make_new_seed(self):
        self.seed.setValue(random.randint(0, 2_147_483_647))
        self.save()

    def _use_explicit_resolution(self):
        # Explicit output size takes precedence over a previously selected reference-size override.
        if self.mode.currentIndex() == 1 and self.original.isChecked():
            self.original.setChecked(False)

    def _set_dimensions(self, w, h):
        # Change the pair atomically: a width-only signal must not reset the
        # selected aspect or trigger another preset before height is updated.
        previous = self._ignore_setting_updates
        self._ignore_setting_updates = True
        try:
            self._use_explicit_resolution()
            self.width.setValue(int(w))
            self.height.setValue(int(h))
        finally:
            self._ignore_setting_updates = previous
        self.sync_preset_labels_from_size()
        self.save()

    def swap_dimensions(self):
        self._set_dimensions(self.height.value(), self.width.value())

    def on_aspect_changed(self, *args):
        if self._ignore_setting_updates:
            return
        if ASPECTS.get(self.aspect_preset.currentText()):
            self.apply_aspect_preset()
        else:
            self.defer_save()

    def on_resolution_preset_changed(self, *args):
        if self._ignore_setting_updates:
            return
        if RESOLUTION_PRESETS.get(self.resolution_preset.currentText()):
            self.apply_resolution_preset()
        else:
            self.defer_save()

    def apply_aspect_preset(self):
        label = self.aspect_preset.currentText()
        ratio = ASPECTS.get(label)
        if ratio:
            long_side = max(self.width.value(), self.height.value())
            prefix = label.split(" ", 1)[0]
            # Keep familiar preset sizes (e.g. 1920×1080 -> 1080×1920)
            # whenever the chosen aspect has a preset with the same long side.
            dims = next((size for size in _PRESET_SIZES[prefix] if max(size) == long_side), None)
            self._set_dimensions(*(dims or aspect_dimensions(ratio, long_side)))

    def apply_resolution_preset(self):
        dims = RESOLUTION_PRESETS.get(self.resolution_preset.currentText())
        if dims:
            self._set_dimensions(*dims)

    def on_manual_size_changed(self, *args):
        if self._ignore_setting_updates:
            return
        self._use_explicit_resolution()
        self.sync_preset_labels_from_size()

    def sync_preset_labels_from_size(self, *args):
        if self._ignore_setting_updates:
            return
        dims = (self.width.value(), self.height.value())
        previous = self._ignore_setting_updates
        self._ignore_setting_updates = True
        try:
            self.aspect_preset.setCurrentText(matching_aspect(*dims))
            self.resolution_preset.setCurrentText(next(
                (label for label, size in RESOLUTION_PRESETS.items() if size == dims),
                "Custom",
            ))
        finally:
            self._ignore_setting_updates = previous
        self.defer_save()

    def refresh(self):
        installed = [q for q, (n, s) in QUANTS.items() if valid(MODEL / n, s, True)]
        self.install_status.setText(
            "Installed checkpoints: " + (", ".join(installed) or "none") +
            "\nCUDA executable: " + ("present" if (RUNTIME / "sd-cli.exe").exists() else "missing") +
            "\nUse Verify Install to repair missing files."
        )

    def verify_install(self):
        if self.proc:
            return
        if not INSTALLER.is_file():
            W.QMessageBox.warning(self, "Installer missing", str(INSTALLER))
            return
        self.start(sys.executable, ["-u", str(INSTALLER)], ROOT, "install")

    def output_dir(self):
        return ROOT / "output" / ("edits" if self.mode.currentIndex() == 1 else "images") / "ideogram46"

    def open_output(self):
        p = self.output_dir()
        p.mkdir(parents=True, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(p)))

    def _current_mode_name(self) -> str:
        return "edit" if self.mode.currentIndex() == 1 else "generate"

    def _validate_inputs(self, require_install: bool = True, prompt_override=None, source_override=None, update_seed=True):
        prompt = self.prompt.toPlainText().strip() if prompt_override is None else prompt_override
        q = self.quant.currentText()
        n, s = QUANTS[q]
        model = MODEL / n
        exe = RUNTIME / "sd-cli.exe"
        enc = MODEL / "qwen3-vl-8b-instruct-q4_k_m.gguf"
        vae = MODEL / "flux2-vae.safetensors"
        if not prompt:
            W.QMessageBox.warning(self, "Missing prompt", "Enter a prompt.")
            return None
        if require_install and not (exe.is_file() and valid(model, s, True) and valid(enc, 1024**3, True) and valid(vae, 50 * 1024 * 1024)):
            self.tabs.setCurrentIndex(1)
            W.QMessageBox.warning(self, "Install required", "Use Verify Install in Settings to install the selected model and runtime.")
            return None

        refs = ([source_override] if source_override is not None else self.reference_paths()) if self.mode.currentIndex() == 1 else []
        if self.mode.currentIndex() == 1 and (not refs or not all(Path(p).is_file() for p in refs)):
            W.QMessageBox.warning(self, "References required", "Add valid reference images.")
            return None

        w, h = self.width.value(), self.height.value()
        used_original_resolution = False
        if refs and self.original.isChecked():
            size = QtGui.QImageReader(refs[0]).size()
            if not size.isValid():
                W.QMessageBox.warning(self, "Invalid reference", "Cannot read the first reference image.")
                return None
            w, h = size.width(), size.height()
            used_original_resolution = True

        w, h = max(64, round(w / 16) * 16), max(64, round(h / 16) * 16)
        if max(w, h) > 4096 or max(w / h, h / w) > 6.01:
            W.QMessageBox.warning(self, "Resolution", "Use dimensions no greater than 4096 and aspect ratio up to 6:1.")
            return None

        seed = random.randint(0, 2_147_483_647) if self.random.isChecked() else self.seed.value()
        if update_seed: self.seed.setValue(seed)
        return {
            'prompt': prompt,
            'mode': self._current_mode_name(),
            'refs': refs,
            'width': int(w),
            'height': int(h),
            'steps': int(self.steps.value()),
            'cfg': float(self.cfg.value()),
            'seed': int(seed),
            'quant': q,
            'offload': bool(self.offload.isChecked()),
            'used_original_resolution': bool(used_original_resolution),
            'gguf_diffusion_file': n,
            'gguf_llm_file': 'qwen3-vl-8b-instruct-q4_k_m.gguf',
            'gguf_vae_file': 'flux2-vae.safetensors',
            'sd_cli_path': str(exe),
            'output_dir': str(self.output_dir()),
            'aspect_preset': self.aspect_preset.currentText(),
            'resolution_preset': self.resolution_preset.currentText(),
        }

    def _submit_prompt_batch(self, prompt, source, index, total):
        settings = self._validate_inputs(prompt_override=prompt, source_override=source, update_seed=False)
        if not settings: return False
        from helpers.queue_adapter import enqueue_ideogram46_generate
        job_path = enqueue_ideogram46_generate(settings, priority=610)
        if not job_path: return False
        self.status.setText(f"Queued Ideogram 4.6 job: {job_path}")
        return True

    def queue_generation(self):
        if self.proc:
            return
        settings = self._validate_inputs(require_install=True)
        if not settings:
            return
        try:
            from helpers.queue_adapter import enqueue_ideogram46_generate
        except Exception as exc:
            W.QMessageBox.warning(self, "Queue helper missing", f"Could not import queue adapter: {exc}")
            return
        try:
            self.save()
            job_path = enqueue_ideogram46_generate(settings, priority=610)
            self.status.setText(f"Queued Ideogram 4.6 job: {job_path}")
            self.logs.appendPlainText(f"Queued Ideogram 4.6 job\n{job_path}")
        except Exception as exc:
            W.QMessageBox.warning(self, "Queue failed", str(exc))

    def run_generation(self):
        if self.proc:
            return
        settings = self._validate_inputs(require_install=True)
        if not settings:
            return
        model = MODEL / settings['gguf_diffusion_file']
        exe = RUNTIME / "sd-cli.exe"
        enc = MODEL / settings['gguf_llm_file']
        vae = MODEL / settings['gguf_vae_file']
        out = self.output_dir()
        out.mkdir(parents=True, exist_ok=True)
        self.output = out / f"ideogram46_{time.time_ns()}_{settings['seed']}.png"
        args = [
            "--diffusion-model", str(model),
            "--llm", str(enc),
            "--vae", str(vae),
            "-p", settings['prompt'],
            "-W", str(settings['width']),
            "-H", str(settings['height']),
            "--steps", str(settings['steps']),
            "--cfg-scale", str(settings['cfg']),
            "-s", str(settings['seed']),
            "-o", str(self.output),
        ]
        for r in settings['refs']:
            args.extend(["-r", r])
        if settings['offload']:
            args.append("--clip-on-cpu")
        self.save()
        self.start(str(exe), args, RUNTIME, "generation")

    def start(self, program, args, cwd, kind):
        self.kind = kind
        self.logs.clear()
        self.status.setText("Installing / verifying…" if kind == "install" else "Generating…")
        self.generate.setEnabled(False)
        self.queue_button.setEnabled(False)
        self.verify.setEnabled(False)
        self.cancel.setEnabled(True)
        logdir = ROOT / "logs"
        logdir.mkdir(parents=True, exist_ok=True)
        try:
            self.logfile = (logdir / f"ideogram46_{kind}_{time.time_ns()}.log").open("w", encoding="utf-8")
        except OSError:
            self.logfile = None
        self.proc = QtCore.QProcess(self)
        self.proc.setWorkingDirectory(str(cwd))
        self.proc.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.read_log)
        self.proc.finished.connect(self.finished)
        self.proc.errorOccurred.connect(self.error)
        self.proc.start(str(program), args)

    def read_log(self):
        if not self.proc:
            return
        text = bytes(self.proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        if text:
            self.logs.moveCursor(QtGui.QTextCursor.MoveOperation.End)
            self.logs.insertPlainText(text.replace("\r", "\n"))
            self.logs.ensureCursorVisible()
            if self.logfile:
                self.logfile.write(text)
                self.logfile.flush()

    def stop(self):
        if self.proc:
            self.status.setText("Cancelling…")
            self.proc.kill()

    def error(self, e):
        if e == QtCore.QProcess.ProcessError.FailedToStart:
            self.finished(-1, QtCore.QProcess.ExitStatus.CrashExit)

    def finished(self, code, exit_status):
        if not self.proc:
            return
        self.read_log()
        p = self.proc
        self.proc = None
        p.deleteLater()
        if self.logfile:
            self.logfile.close()
            self.logfile = None
        ok = code == 0 and exit_status == QtCore.QProcess.ExitStatus.NormalExit
        if self.kind == "generation":
            ok = ok and self.output is not None and Path(self.output).is_file()
            if ok:
                self.pixmap = QtGui.QPixmap(str(self.output))
                self.update_preview()
                self.status.setText(f"Saved: {self.output}")
            else:
                self.status.setText(f"Generation stopped or failed ({code}). See logs.")
        else:
            self.status.setText("Installer finished. Check installed models." if ok else f"Installation stopped or failed ({code}). See the logs folder.")
            self.refresh()
        self.generate.setEnabled(True)
        self.queue_button.setEnabled(True)
        self.verify.setEnabled(True)
        self.cancel.setEnabled(False)

    def update_preview(self):
        if self.pixmap and not self.pixmap.isNull():
            self.preview.setPixmap(
                self.pixmap.scaled(
                    max(100, self.preview.width() - 8),
                    360,
                    QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                    QtCore.Qt.TransformationMode.SmoothTransformation,
                )
            )
        elif not self.proc:
            self.preview.setText("Output preview")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_preview()

    def closeEvent(self, event):
        self.save()
        if self.proc:
            self.proc.kill()
            self.proc.waitForFinished(2000)
        super().closeEvent(event)


Ideogram46GUI = Ideogram46Widget


def create_widget(parent=None):
    return Ideogram46Widget(parent=parent, embedded=True)


if __name__ == "__main__":
    app = W.QApplication(sys.argv)
    widget = Ideogram46Widget(embedded=False)
    widget.setWindowTitle("FrameVision — Ideogram 4.6")
    widget.showMaximized()
    sys.exit(app.exec())
