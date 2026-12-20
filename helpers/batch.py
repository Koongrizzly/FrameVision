
"""
Reusable Batch Selection Dialog (PySide6)
----------------------------------------
This module extracts and generalizes the "Batch…" file picker dialog from the
trim tool so it can be reused by any tool that feeds a list of files into the
shared queue system.

Key features:
- Add individual files or whole folders (recursive).
- Filter by allowed extensions.
- De-duplicate entries.
- Remove selected items with Delete/Backspace or via button.
- "If output file already exists" options: Skip / Overwrite / Auto rename.
- Returns a list of selected files and the chosen conflict policy.
- Optional prompt mode: Load JSON containing numbered text prompts. Existing
  file callers remain unchanged; text-generation tools opt in explicitly.

Prompt batch usage:
    entries, conflict = BatchSelectDialog.pick_prompts(parent)
    if entries is not None:
        for number, prompt in entries:
            # Copy the active tool's normal job settings, set its prompt,
            # then enqueue using that tool's existing queue integration.
            ...
    JSON format: {"1": "First prompt", "2": "Second prompt"}
    Only prompt numbers and text are imported, never job settings.

Usage (example):
    from helpers.batch import BatchSelectDialog
    dlg = BatchSelectDialog(parent, title="Batch trim")
    if dlg.exec() == dlg.Accepted:
        files = dlg.selected_files()
        conflict = dlg.conflict_mode()  # 'skip' | 'overwrite' | 'version'
        # enqueue your jobs here...

Convenience one-liner:
    files, conflict = BatchSelectDialog.pick(parent, title="Batch", exts=BatchSelectDialog.VIDEO_EXTS)
    if files is not None:
        # enqueue...
"""

from __future__ import annotations
import os
import json
from typing import Iterable, List, Optional, Sequence, Tuple

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QGroupBox, QRadioButton, QDialogButtonBox, QPushButton, QHBoxLayout,
    QFileDialog, QMessageBox, QProgressDialog
)


def load_numbered_prompts(path: str) -> List[Tuple[int, str]]:
    """Read a UTF-8 JSON object with positive integer keys and text values.

    Return numeric order regardless of object key order. Preserve repeated
    prompt text (different numbers may intentionally request the same prompt).
    Reject the entire file if any entry is invalid.
    """
    def unique_keys(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"Duplicate JSON key: {key!r}")
            obj[key] = value
        return obj

    with open(path, "r", encoding="utf-8-sig") as handle:
        data = json.load(handle, object_pairs_hook=unique_keys)
    if not isinstance(data, dict) or not data:
        raise ValueError('Expected a non-empty object: {"1": "First prompt", "2": "Second prompt"}')

    entries = []
    numbers = set()
    for key, value in data.items():
        if not key.isascii() or not key.isdecimal():
            raise ValueError(f"Prompt number must be a positive integer: {key!r}")
        number = int(key)
        if number < 1:
            raise ValueError(f"Prompt number must be greater than zero: {key!r}")
        if number in numbers:
            raise ValueError(f"Duplicate prompt number: {number}")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Prompt {number} must contain non-empty text.")
        entries.append((number, value))
        numbers.add(number)
    return sorted(entries, key=lambda entry: entry[0])


class _DeletableListWidget(QListWidget):
    """QListWidget that deletes selected items on Delete/Backspace."""
    def keyPressEvent(self, ev):  # type: ignore[override]
        try:
            if ev.key() in (Qt.Key_Delete, Qt.Key_Backspace):
                for it in list(self.selectedItems()):
                    row = self.row(it)
                    self.takeItem(row)
                return
        except Exception:
            pass
        super().keyPressEvent(ev)


class BatchSelectDialog(QDialog):
    IMAGE_EXTS = {'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff','.gif'}
    # Common extension presets
    VIDEO_EXTS = {".mp4",".mov",".mkv",".avi",".m4v",".webm",".ts",".m2ts",".wmv",".flv",".mpg",".mpeg",".3gp",".3g2",".ogv"}

    def __init__(
        self,
        parent=None,
        *,
        title: str = "Batch",
        exts: Optional[Sequence[str]] = None,
        start_dir: str = "",
        prompt_mode: bool = False,
        image_batch: bool = False,
        allow_files: bool = True,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self._start_dir = start_dir or ""
        self._image_batch = image_batch
        self._allow_files = allow_files
        self._prompt_mode = prompt_mode or image_batch

        # Normalize extension set
        self._exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in (exts or self.VIDEO_EXTS)}

        v = QVBoxLayout(self)

        # File list
        self.list_label = QLabel("Prompts to process:" if prompt_mode else "Files to process:")
        v.addWidget(self.list_label)
        if prompt_mode or image_batch:
            self.resize(760, 500)
            hint = QLabel('JSON format: {"1": "First prompt", "2": "Second prompt"}')
            hint.setWordWrap(True)
            v.addWidget(hint)
            info = QLabel("One job per prompt or source image. JSON uses current references; file batches use the current prompt and one source per job." if image_batch else "One job per prompt. All other settings come from the active tool.")
            info.setWordWrap(True)
            v.addWidget(info)
        self.files_list = _DeletableListWidget(self)
        self.files_list.setSelectionMode(QListWidget.ExtendedSelection)
        v.addWidget(self.files_list)
        if prompt_mode or image_batch:
            self.files_list.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
            self.files_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            self.files_list.setWordWrap(True)

        # Conflict group
        grp = QGroupBox("If output file already exists:")
        gvl = QVBoxLayout(grp)
        self.rb_skip = QRadioButton("Skip existing")
        self.rb_over = QRadioButton("Overwrite")
        self.rb_ver  = QRadioButton("Auto rename (Versioned filename)")
        self.rb_ver.setChecked(True)
        gvl.addWidget(self.rb_skip)
        gvl.addWidget(self.rb_over)
        gvl.addWidget(self.rb_ver)
        v.addWidget(grp)
        if image_batch: grp.hide()  # Image tools retain their own output-naming policy.

        # Add controls
        row = QHBoxLayout()
        self.btn_add_files  = QPushButton("Add files…")
        self.btn_add_folder = QPushButton("Add folder…")
        self.btn_load_json = QPushButton("Load JSON…")
        self.btn_load_json.setToolTip("Load a numbered prompt list from JSON. Replaces the current list.")
        if image_batch:
            row.addWidget(self.btn_add_files)
            row.addWidget(self.btn_add_folder)
            row.addWidget(self.btn_load_json)
            self.btn_add_files.setEnabled(allow_files)
            self.btn_add_folder.setEnabled(allow_files)
            if not allow_files:
                self.btn_add_files.setToolTip("File batches require an image editing model or mode.")
                self.btn_add_folder.setToolTip("Folder batches require an image editing model or mode.")
        elif prompt_mode:
            self.btn_add_files.hide()
            self.btn_add_folder.hide()
            row.addWidget(self.btn_load_json)
        else:
            self.btn_load_json.hide()
            row.addWidget(self.btn_add_files)
            row.addWidget(self.btn_add_folder)
        v.addLayout(row)

        # Removal controls
        row2 = QHBoxLayout()
        self.btn_remove_sel = QPushButton("Remove selected")
        self.btn_clear      = QPushButton("Clear list")
        row2.addWidget(self.btn_remove_sel)
        row2.addWidget(self.btn_clear)
        v.addLayout(row2)

        # OK/Cancel
        self.box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, parent=self)
        v.addWidget(self.box)

        # Wire up
        self.btn_add_files.clicked.connect(self._on_add_files)
        self.btn_add_folder.clicked.connect(self._on_add_folder)
        self.btn_load_json.clicked.connect(self._on_load_json)
        self.btn_remove_sel.clicked.connect(self._delete_selected)
        self.btn_clear.clicked.connect(self.files_list.clear)
        self.box.accepted.connect(self.accept)
        self.box.rejected.connect(self.reject)
        if prompt_mode or image_batch:
            model = self.files_list.model()
            model.rowsInserted.connect(self._update_prompt_count)
            model.rowsRemoved.connect(self._update_prompt_count)
            model.modelReset.connect(self._update_prompt_count)
            self._update_prompt_count()

    # ---------------------------- helpers ----------------------------
    def _update_prompt_count(self, *_args) -> None:
        count = self.files_list.count()
        self.list_label.setText(f"{'Prompts' if self._prompt_mode else 'Files'} to process: {count}")
        self.box.button(QDialogButtonBox.Ok).setEnabled(count > 0)

    def _on_load_json(self) -> None:
        if not self._prompt_mode and not self._image_batch:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Load numbered prompts", self._start_dir, "JSON files (*.json)"
        )
        if not path:
            return
        try:
            entries = load_numbered_prompts(path)
        except (OSError, ValueError, RecursionError) as exc:
            QMessageBox.warning(self, "Could not load JSON", str(exc))
            return

        # Validate before replacing the list, so an invalid file cannot
        # discard the current selection.
        if self._image_batch and self.files_list.count():
            if QMessageBox.question(self, "Replace batch", "Replace the current list with these prompts?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
        self._prompt_mode = True
        self.files_list.clear()
        for number, prompt in entries:
            preview = " ".join(prompt.split())
            if len(preview) > 180:
                preview = preview[:180] + "…"
            it = QListWidgetItem(f"{number}. {preview}")
            it.setToolTip(prompt)
            it.setData(Qt.UserRole, prompt)
            it.setData(Qt.UserRole + 1, str(number))
            self.files_list.addItem(it)
        self._start_dir = os.path.dirname(path)
        self._update_prompt_count()

    def _delete_selected(self) -> None:
        try:
            for it in list(self.files_list.selectedItems()):
                row = self.files_list.row(it)
                self.files_list.takeItem(row)
        except Exception:
            pass

    def _file_filter(self) -> str:
        # e.g., "Video files (*.mp4 *.mov ...);;All files (*)"
        if not self._exts:
            return "All files (*)"
        star_exts = " ".join(f"*{e}" for e in sorted(self._exts))
        return f"Supported files ({star_exts});;All files (*)"

    def _ext_ok(self, path: str) -> bool:
        return os.path.splitext(path)[1].lower() in self._exts

    def _add_files(self, paths: Iterable[str]) -> None:
        if self._image_batch:
            if not self._allow_files: return
            paths = [p for p in paths if p and os.path.isfile(p) and self._ext_ok(p)]
            if not paths: return
            if self._prompt_mode:
                if self.files_list.count() and QMessageBox.question(
                    self, "Replace batch", "Replace the prompt list with source images?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                    return
                self._prompt_mode = False
                self.files_list.clear()
        existing = {self.files_list.item(i).data(Qt.UserRole) for i in range(self.files_list.count())}
        for p in paths:
            if p and os.path.isfile(p) and self._ext_ok(p) and p not in existing:
                it = QListWidgetItem(os.path.basename(p))
                it.setToolTip(p)
                it.setData(Qt.UserRole, p)
                self.files_list.addItem(it)
                existing.add(p)

    def _on_add_files(self) -> None:
        filt = self._file_filter()
        paths, _ = QFileDialog.getOpenFileNames(self, "Select files", self._start_dir, filt)
        if self._image_batch and paths:
            self._start_dir = os.path.dirname(paths[0])
        self._add_files(paths)

    def _on_add_folder(self) -> None:
        dirp = QFileDialog.getExistingDirectory(self, "Select folder", self._start_dir)
        if not dirp:
            return
        to_add: List[str] = []
        for root, _dirs, files in os.walk(dirp):
            for f in files:
                fp = os.path.join(root, f)
                if self._ext_ok(fp):
                    to_add.append(fp)
        if self._image_batch:
            self._start_dir = dirp
        self._add_files(sorted(to_add))

    # --------------------------- results API -------------------------
    def selected_files(self) -> List[str]:
        if self._prompt_mode:
            return []
        return [self.files_list.item(i).data(Qt.UserRole) for i in range(self.files_list.count())]

    def selected_prompts(self) -> List[Tuple[int, str]]:
        """Return (number, full prompt) pairs in the displayed order."""
        if not self._prompt_mode:
            return []
        return [
            (int(self.files_list.item(i).data(Qt.UserRole + 1)),
             self.files_list.item(i).data(Qt.UserRole))
            for i in range(self.files_list.count())
        ]

    def conflict_mode(self) -> str:
        # 'skip' | 'overwrite' | 'version'
        if self.rb_over.isChecked():
            return "overwrite"
        if self.rb_skip.isChecked():
            return "skip"
        return "version"

    # ------------------------- convenience API ----------------------
    @classmethod
    def pick(
        cls,
        parent=None,
        *,
        title: str = "Batch",
        exts: Optional[Sequence[str]] = None,
        start_dir: str = "",
    ) -> Tuple[Optional[List[str]], Optional[str]]:
        """
        Show a modal dialog and return (files, conflict) if accepted,
        or (None, None) if cancelled.
        """
        dlg = cls(parent, title=title, exts=exts, start_dir=start_dir)
        if dlg.exec() != QDialog.Accepted:
            return None, None
        files = dlg.selected_files()
        if not files:
            return [], dlg.conflict_mode()
        return files, dlg.conflict_mode()


    @classmethod
    def pick_prompts(
        cls,
        parent=None,
        *,
        title: str = "Batch",
        start_dir: str = "",
    ) -> Tuple[Optional[List[Tuple[int, str]]], Optional[str]]:
        """Return (numbered prompts, conflict), or (None, None) on cancel.

        The caller owns job creation and must use its current settings for
        each job, replacing only the prompt (and any normal job identity /
        output bookkeeping). The JSON cannot change tool settings.
        """
        dlg = cls(parent, title=title, start_dir=start_dir, prompt_mode=True)
        if dlg.exec() != QDialog.Accepted:
            return None, None
        return dlg.selected_prompts(), dlg.conflict_mode()



def run_image_batch(parent, submit, *, allow_files=False, title="Batch", start_dir=""):
    """Run the active image tool's queue submission once for each selected item.

    submit(prompt, source, index, total) returns truthy only after native queue
    acceptance. Exactly one of prompt/source is non-None. The caller retains
    all normal generation settings, including output count and seed policy.
    """
    if getattr(parent, "_image_batch_active", False):
        return 0
    dlg = BatchSelectDialog(parent, title=title, exts=BatchSelectDialog.IMAGE_EXTS,
                            start_dir=getattr(parent, "_image_batch_last_dir", start_dir), image_batch=True, allow_files=allow_files)
    result = dlg.exec()
    parent._image_batch_last_dir = dlg._start_dir
    if result != QDialog.Accepted:
        return 0
    entries = [(p, None) for _, p in dlg.selected_prompts()] if dlg._prompt_mode else [(None, p) for p in dlg.selected_files()]
    if not entries:
        return 0
    progress = QProgressDialog("Adding jobs to the FrameVision queue…", "Stop adding jobs", 0, len(entries), parent)
    progress.setWindowModality(Qt.WindowModality.ApplicationModal)
    progress.setMinimumDuration(0)
    progress.setAutoClose(False)
    progress.setAutoReset(False)
    added = 0
    reason = ""
    parent._image_batch_active = True
    try:
        for i, (prompt, source) in enumerate(entries, 1):
            progress.setLabelText(f"Adding job {i} of {len(entries)}…")
            progress.setValue(added)
            if progress.wasCanceled():
                reason = "Stopped by user."
                break
            if source and not os.path.isfile(source):
                raise ValueError(f"Source image not found: {source}")
            if not submit(prompt, source, i, len(entries)):
                reason = "The tool did not accept the next job."
                break
            added += 1
    except Exception as exc:
        reason = str(exc)
    finally:
        parent._image_batch_active = False
        progress.close()
    if added == len(entries):
        QMessageBox.information(parent, title, f"Added {added} jobs to the FrameVision queue.")
    else:
        QMessageBox.warning(parent, title, f"Added {added} of {len(entries)} jobs.\n{reason}\nAlready queued jobs were kept. Retry only the remaining items.")
    return added


def add_image_batch_button(layout, parent, submit, *, allow_files=False, title="Batch", start_dir="", ready=None, label="Batch…"):
    """Place the shared Batch button beside a tool's existing queue action."""
    button = QPushButton(label, parent)
    button.setToolTip("Queue numbered JSON prompts (or source images in an editing mode).")
    def clicked(_checked=False):
        if ready is not None and not ready():
            QMessageBox.information(parent, title, "Finish the current operation before adding a batch.")
            return
        files = allow_files() if callable(allow_files) else allow_files
        run_image_batch(parent, submit, allow_files=bool(files), title=title, start_dir=start_dir)
    button.clicked.connect(clicked)
    layout.addWidget(button)
    return button


def unique_batch_filename(name, index):
    """Preserve the provided name/template and append a unique per-job suffix."""
    import uuid
    stem, suffix = os.path.splitext(str(name))
    # A template may have no extension; preserve it unchanged before suffixing.
    return f"{stem}_b{index:03d}_{uuid.uuid4().hex[:8]}{suffix}"


from contextlib import contextmanager


@contextmanager
def temporary_prompt(widget, prompt):
    """Supply a temporary UI prompt to widget-based queue adapters without autosaves."""
    if prompt is None:
        yield
        return
    old = widget.toPlainText()
    blocked = widget.blockSignals(True)
    try:
        widget.setPlainText(prompt)
        yield
    finally:
        widget.setPlainText(old)
        widget.blockSignals(blocked)
