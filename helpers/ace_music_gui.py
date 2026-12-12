"""FrameVision ACE Music V1 Flash GUI (first standalone integration).
Uses upstream CLI and its local service; does not embed a web browser or custom queue.
FrameVision may later replace launch_generation() with its existing queue adapter.
"""
from __future__ import annotations

import json
import re
from typing import Optional
from PySide6 import QtCore, QtWidgets
import os
import secrets
import sys
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QProcess, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPushButton, QScrollArea, QSpinBox, QTextEdit, QVBoxLayout, QWidget,
)

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "runtime" / "fv_ace_music" / "acemusic.exe"
MODEL_DIR = ROOT / "models" / "ace_music_v1_flash"
OUTPUT_DIR = ROOT / "output" / "audio" / "ace_music"
SAVE_DIR = ROOT / "presets" / "setsave"
SETTINGS = SAVE_DIR / "ace_music.json"
LOG_DIR = ROOT / "logs"
LIBRARY_DIR = ROOT / "runtime" / "fv_ace_music" / "library"
REQUEST_DIR = ROOT / "runtime" / "fv_ace_music" / "requests"
INSTALLER = ROOT / "presets" / "extra_env" / "install_ace_music.bat"


def environment():
    env = dict(os.environ)
    env.update({
        "ACEMUSIC_RUNTIME_DIR": str(ROOT / "environments" / "fv_ace_music"),
        "XDG_CONFIG_HOME": str(SAVE_DIR / "ace_music_config"),
        "HF_HOME": str(ROOT / "models" / ".hf_cache"),
        "HF_HUB_CACHE": str(ROOT / "models" / ".hf_cache" / "hub"),
        "UV_CACHE_DIR": str(ROOT / "environments" / ".uv_cache"),
        "PIP_CACHE_DIR": str(ROOT / "environments" / ".pip_cache"),
    })
    return env


def generation_command(prompt, lyrics, duration, seed, file_path, score=False):
    """Return upstream-supported CLI arguments; usable by FrameVision's queue worker."""
    args = ["run", prompt, "--duration", str(duration), "--seed", str(seed),
            "-o", str(file_path), "--json"]
    if lyrics:
        args.extend(["--lyrics-file", str(lyrics)])
    if score:
        args.append("--abc")
    return args



FLASH_PRESETS = SAVE_DIR / "aceflashpresets"
FLASH_GENRES = FLASH_PRESETS / "flash_presetmanager.json"
FLASH_LYRICS = FLASH_PRESETS / "flash_lyrics.json"
LEGACY_PRESETS = SAVE_DIR / "ace15presets"


def flash_payload(data):
    prompt = str(data.get("prompt", data.get("caption", "")) or "").strip()
    extras = []
    for key, label in (("bpm", "BPM"), ("timesignature", "Time signature"), ("keyscale", "Key"), ("vocal_language", "Vocal language")):
        val = data.get(key)
        if val is not None and str(val).strip().lower() not in ("", "0", "auto", "none", "-1"):
            if key == "bpm":
                if not re.search(r"\b\d+(?:\.\d+)?\s*bpm\b", prompt, re.I):
                    extras.append(f"{val} BPM")
            elif key != "timesignature" or str(val) not in ("4", "4/4"):
                extras.append(f"{label}: {val}")
    if extras:
        prompt = ". ".join(filter(None, (prompt.rstrip(". "), ", ".join(extras)))) + "."
    result = {"prompt": prompt}
    if "instrumental" in data:
        result["instrumental"] = bool(data["instrumental"])
    if "duration" in data:
        try:
            duration = int(float(data["duration"]))
            if duration > 0:
                result["duration"] = max(15, min(600, duration))
        except (ValueError, TypeError, OverflowError):
            pass
    return result


def flash_genres(data):
    if not isinstance(data, dict) or not isinstance(data.get("genres"), dict):
        raise ValueError("Invalid genre library")
    return {"version": 1, "genres": {g: {"subgenres": {n: flash_payload(v) for n,v in gd["subgenres"].items()}} for g,gd in data["genres"].items()}}


def flash_lyrics(data):
    if not isinstance(data, dict):
        raise ValueError("Invalid lyrics library")
    entries = data.get("lyrics", data)
    if not isinstance(entries, dict) or not all(isinstance(v, str) for v in entries.values()):
        raise ValueError("Invalid lyrics entries")
    return {"version": 1, "lyrics": entries}


def write_library(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_library(path, legacy, convert, default):
    if path.exists():
        original = json.loads(path.read_text(encoding="utf-8-sig"))
        clean = convert(original)
        if clean != original:
            write_library(path, clean)
        return clean
    data = convert(json.loads(legacy.read_text(encoding="utf-8-sig"))) if legacy.exists() else default
    write_library(path, data)
    return data

DEFAULT_GENRES = {'version': 1, 'genres': {'EDM': {'subgenres': {'Progressive House': {'backend': 'vllm', 'device': 'auto', 'caption': 'Uplifting progressive house anthem at 128 BPM with bright plucks, driving four-on-the-floor kick, rolling bass, and airy female vocal chops. Big build with risers into a euphoric drop. Clean club mix, wide stereo pads, punchy drums.', 'timesignature': '4', 'thinking': False, 'use_cot_caption': False, 'use_cot_language': False, 'use_cot_metas': False, 'main_model_path': 'acestep-v15-base', 'lm_model_path': 'acestep-5Hz-lm-4B', 'instrumental': False, 'use_cot_lyrics': False, 'lm_negative_prompt': 'lofi, jazz, acoustic, orchestral, ambient drone'}, 'Deep House': {'backend': 'vllm', 'device': 'auto', 'caption': 'Warm deep house groove at 122 BPM with round sub-bass, shuffled hats, silky Rhodes chords, subtle vinyl texture, and a late-night underground vibe. Minimal vocals, tasteful reverb, tight mix.', 'timesignature': '4', 'thinking': False, 'use_cot_caption': False, 'use_cot_language': False, 'use_cot_metas': False, 'main_model_path': 'acestep-v15-base', 'lm_model_path': 'acestep-5Hz-lm-4B', 'instrumental': False, 'use_cot_lyrics': False, 'lm_negative_prompt': 'trap, dubstep, heavy distortion, screech leads'}}}, 'Rock': {'subgenres': {'Alt Rock': {'backend': 'vllm', 'device': 'auto', 'caption': 'Energetic alternative rock track with crunchy guitars, steady live drums, and a catchy hook. Modern mix, tight low end, wide choruses, slightly gritty male vocal.', 'timesignature': '4', 'thinking': True, 'use_cot_caption': True, 'use_cot_language': True, 'use_cot_metas': True, 'main_model_path': 'acestep-v15-base', 'lm_model_path': 'acestep-5Hz-lm-4B', 'instrumental': False, 'use_cot_lyrics': False, 'lm_negative_prompt': 'EDM, four-on-the-floor club kick, synthwave'}}}, 'Reggae': {'subgenres': {'Roots Reggae': {'backend': 'vllm', 'device': 'auto', 'caption': 'Classic roots reggae groove with offbeat guitar skank, warm organ bubble, steady one-drop drum feel, and deep melodic bass. Positive conscious vibe, sunny mix, relaxed tempo.', 'timesignature': '4', 'thinking': False, 'use_cot_caption': False, 'use_cot_language': False, 'use_cot_metas': False, 'main_model_path': 'acestep-v15-base', 'lm_model_path': 'acestep-5Hz-lm-4B', 'instrumental': False, 'use_cot_lyrics': False, 'lm_negative_prompt': 'metal, harsh screaming, aggressive distortion'}}}}}

class PresetManagerDialog(QtWidgets.QDialog):
    """ACE Music Flash Preset Manager popup."""

    def __init__(self, parent: "AceMusicWindow", presets_path: Path):
        super().__init__(parent)
        self.setWindowTitle("ACE Music Flash — Preset Manager")
        self.resize(980, 560)
        self._mw = parent
        self._path = presets_path
        self._data = self._mw._flash_preset_mgr_load(self._path)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        root.addWidget(splitter, 1)

        # Left: genres
        left = QtWidgets.QWidget()
        lyt_l = QtWidgets.QVBoxLayout(left)
        lyt_l.setContentsMargins(0, 0, 0, 0)
        lyt_l.setSpacing(6)
        lyt_l.addWidget(QtWidgets.QLabel("Genres"))
        self.lst_genres = QtWidgets.QListWidget()
        self.lst_genres.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        lyt_l.addWidget(self.lst_genres, 1)
        splitter.addWidget(left)

        # Right: subgenres/presets
        right = QtWidgets.QWidget()
        lyt_r = QtWidgets.QVBoxLayout(right)
        lyt_r.setContentsMargins(0, 0, 0, 0)
        lyt_r.setSpacing(6)
        self.lbl_right = QtWidgets.QLabel("Subgenres / Presets")
        lyt_r.addWidget(self.lbl_right)
        self.lst_presets = QtWidgets.QListWidget()
        self.lst_presets.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.lst_presets.itemDoubleClicked.connect(self._apply_selected_preset)
        lyt_r.addWidget(self.lst_presets, 1)
        splitter.addWidget(right)

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)

        # Bottom buttons
        row = QtWidgets.QHBoxLayout()
        self.btn_add = QtWidgets.QPushButton("Add to presets")
        self.btn_remove = QtWidgets.QPushButton("Remove from presets")
        self.btn_edit = QtWidgets.QPushButton("Edit preset")
        self.btn_close = QtWidgets.QPushButton("Close")
        self.btn_add.clicked.connect(self._add_preset)
        self.btn_remove.clicked.connect(self._remove_preset)
        self.btn_edit.clicked.connect(self._edit_preset)
        self.btn_close.clicked.connect(self.accept)
        btn_apply = QtWidgets.QPushButton("Apply preset")
        btn_apply.clicked.connect(self._apply_selected_preset)
        row.addWidget(btn_apply)
        row.addWidget(self.btn_add)
        row.addWidget(self.btn_remove)
        row.addWidget(self.btn_edit)
        row.addStretch(1)
        row.addWidget(self.btn_close)
        root.addLayout(row)

        self.lst_genres.currentItemChanged.connect(self._refresh_right)
        self._refresh_left()
        self._select_all()

    def _select_all(self):
        for i in range(self.lst_genres.count()):
            it = self.lst_genres.item(i)
            if it and it.data(QtCore.Qt.UserRole) == "__all__":
                self.lst_genres.setCurrentItem(it)
                return

    def _genres_dict(self) -> dict:
        return dict((self._data or {}).get("genres") or {})

    def _refresh_left(self):
        self.lst_genres.blockSignals(True)
        self.lst_genres.clear()
        it_all = QtWidgets.QListWidgetItem("All")
        it_all.setData(QtCore.Qt.UserRole, "__all__")
        self.lst_genres.addItem(it_all)
        for g in sorted(self._genres_dict().keys(), key=lambda s: s.lower()):
            it = QtWidgets.QListWidgetItem(g)
            it.setData(QtCore.Qt.UserRole, g)
            self.lst_genres.addItem(it)
        self.lst_genres.blockSignals(False)

    def _selected_genre_key(self) -> str:
        it = self.lst_genres.currentItem()
        if not it:
            return "__all__"
        return str(it.data(QtCore.Qt.UserRole) or "__all__")

    def _refresh_right(self):
        self.lst_presets.clear()
        gk = self._selected_genre_key()
        genres = self._genres_dict()

        if gk == "__all__":
            self.lbl_right.setText("Subgenres / Presets (All)")
            rows = []
            for g, gd in genres.items():
                subs = (gd or {}).get("subgenres") or {}
                for sname in subs.keys():
                    rows.append((g, sname))
            for g, sname in sorted(rows, key=lambda t: (t[0].lower(), t[1].lower())):
                it = QtWidgets.QListWidgetItem(f"{g} / {sname}")
                it.setData(QtCore.Qt.UserRole, {"genre": g, "subgenre": sname})
                self.lst_presets.addItem(it)
            return

        self.lbl_right.setText(f"Subgenres / Presets ({gk})")
        subs = ((genres.get(gk) or {}).get("subgenres") or {})
        for sname in sorted(subs.keys(), key=lambda s: s.lower()):
            it = QtWidgets.QListWidgetItem(sname)
            it.setData(QtCore.Qt.UserRole, {"genre": gk, "subgenre": sname})
            self.lst_presets.addItem(it)

    def _get_selected_pair(self) -> Optional[tuple[str, str]]:
        it = self.lst_presets.currentItem()
        if not it:
            return None
        d = it.data(QtCore.Qt.UserRole) or {}
        g = str(d.get("genre") or "").strip()
        s = str(d.get("subgenre") or "").strip()
        if not g or not s:
            return None
        return (g, s)

    def _add_preset(self):
        # Ask for genre
        genre, ok = QtWidgets.QInputDialog.getText(self, "Add to presets", "What genre?")
        if not ok:
            return
        genre = (genre or "").strip()
        if not genre:
            return

        # Ask for subgenre
        sub, ok = QtWidgets.QInputDialog.getText(self, "Add to presets", "What subgenre?")
        if not ok:
            return
        sub = (sub or "").strip()
        if not sub:
            return

        genres = self._data.setdefault("genres", {})
        gd = genres.setdefault(genre, {})
        subs = gd.setdefault("subgenres", {})

        payload = self._mw._flash_current_preset_payload()
        if sub in subs and QtWidgets.QMessageBox.question(self, "Overwrite preset?", f"Replace '{genre} / {sub}'?") != QtWidgets.QMessageBox.Yes:
            return
        subs[sub] = payload
        self._mw._flash_preset_mgr_save(self._path, self._data)

        self._refresh_left()
        # Select genre and sub
        for i in range(self.lst_genres.count()):
            it = self.lst_genres.item(i)
            if it and it.data(QtCore.Qt.UserRole) == genre:
                self.lst_genres.setCurrentItem(it)
                break
        self._refresh_right()
        for i in range(self.lst_presets.count()):
            it = self.lst_presets.item(i)
            if it:
                d = it.data(QtCore.Qt.UserRole) or {}
                if d.get("genre") == genre and d.get("subgenre") == sub:
                    self.lst_presets.setCurrentItem(it)
                    break

    def _remove_preset(self):
        pair = self._get_selected_pair()
        if not pair:
            QtWidgets.QMessageBox.information(self, "Remove", "Select a preset (subgenre) on the right to remove.")
            return
        g, s = pair

        if QtWidgets.QMessageBox.question(
            self,
            "Confirm removal",
            f"Remove preset '{g} / {s}'?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        ) != QtWidgets.QMessageBox.Yes:
            return

        genres = self._data.setdefault("genres", {})
        gd = genres.get(g) or {}
        subs = gd.get("subgenres") or {}
        if s in subs:
            subs.pop(s, None)
        gd["subgenres"] = subs

        # If genre has 0 subgenres, ask whether to remove it too.
        if not subs:
            if QtWidgets.QMessageBox.question(
                self,
                "Remove genre?",
                f"'{g}' now has 0 presets. Remove this genre too?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            ) == QtWidgets.QMessageBox.Yes:
                genres.pop(g, None)
            else:
                genres[g] = gd
        else:
            genres[g] = gd

        self._data["genres"] = genres
        self._mw._flash_preset_mgr_save(self._path, self._data)
        self._refresh_left()
        self._select_all()
        self._refresh_right()

    def _edit_preset(self):
        pair = self._get_selected_pair()
        if not pair:
            QtWidgets.QMessageBox.information(self, "Edit", "Select a preset (subgenre) on the right to edit.")
            return
        g, s = pair
        genres = self._data.setdefault("genres", {})
        pd = (((genres.get(g) or {}).get("subgenres") or {}).get(s) or {})

        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle(f"Edit preset — {g} / {s}")
        dlg.resize(860, 520)
        ly = QtWidgets.QVBoxLayout(dlg)

        form = QtWidgets.QFormLayout()
        ed_genre = QtWidgets.QLineEdit(g)
        ed_sub = QtWidgets.QLineEdit(s)
        form.addRow("Genre", ed_genre)
        form.addRow("Subgenre", ed_sub)
        ly.addLayout(form)

        txt = QtWidgets.QPlainTextEdit()
        txt.setPlainText(json.dumps(pd, indent=2, ensure_ascii=False))
        txt.setToolTip("Edit this preset JSON. It must remain a JSON object.")
        ly.addWidget(txt, 1)

        chk_overwrite = QtWidgets.QCheckBox("Overwrite settings with current UI state (instead of the JSON above)")
        ly.addWidget(chk_overwrite)

        row = QtWidgets.QHBoxLayout()
        btn_ok = QtWidgets.QPushButton("Save")
        btn_cancel = QtWidgets.QPushButton("Cancel")
        row.addStretch(1)
        row.addWidget(btn_ok)
        row.addWidget(btn_cancel)
        ly.addLayout(row)

        def _do_save():
            new_g = ed_genre.text().strip()
            new_s = ed_sub.text().strip()
            if not new_g or not new_s:
                QtWidgets.QMessageBox.warning(dlg, "Invalid", "Genre and Subgenre cannot be empty.")
                return

            if chk_overwrite.isChecked():
                new_pd = self._mw._flash_current_preset_payload()
            else:
                try:
                    new_pd = json.loads(txt.toPlainText().strip() or "{}")
                    if not isinstance(new_pd, dict):
                        raise ValueError("Preset JSON must be an object")
                except Exception as e:
                    QtWidgets.QMessageBox.warning(dlg, "Invalid JSON", f"Cannot parse preset JSON: {e}")
                    return

            if (new_g, new_s) != (g, s) and new_s in ((genres.get(new_g) or {}).get("subgenres") or {}):
                if QtWidgets.QMessageBox.question(dlg, "Overwrite preset?", f"Replace '{new_g} / {new_s}'?") != QtWidgets.QMessageBox.Yes:
                    return
            new_pd = flash_payload(new_pd)
            # Remove old
            genres = self._data.setdefault("genres", {})
            old_gd = genres.get(g) or {}
            old_subs = old_gd.get("subgenres") or {}
            old_subs.pop(s, None)
            old_gd["subgenres"] = old_subs
            if old_subs:
                genres[g] = old_gd
            else:
                genres.pop(g, None)

            # Insert new
            gd = genres.setdefault(new_g, {})
            subs = gd.setdefault("subgenres", {})
            subs[new_s] = new_pd
            gd["subgenres"] = subs
            genres[new_g] = gd
            self._data["genres"] = genres
            self._mw._flash_preset_mgr_save(self._path, self._data)

            dlg.accept()

        btn_ok.clicked.connect(_do_save)
        btn_cancel.clicked.connect(dlg.reject)

        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return

        self._refresh_left()
        # Select edited genre
        for i in range(self.lst_genres.count()):
            it = self.lst_genres.item(i)
            if it and it.data(QtCore.Qt.UserRole) == ed_genre.text().strip():
                self.lst_genres.setCurrentItem(it)
                break
        self._refresh_right()

    def _apply_selected_preset(self):
        pair = self._get_selected_pair()
        if not pair:
            return
        g, s = pair
        genres = self._genres_dict()
        pd = (((genres.get(g) or {}).get("subgenres") or {}).get(s) or {})
        if not pd:
            return
        if QtWidgets.QMessageBox.question(
            self,
            "Apply preset",
            f"Apply preset '{g} / {s}' to the current UI?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.Yes,
        ) != QtWidgets.QMessageBox.Yes:
            return
        # Remember which preset the user applied, so we can name outputs nicely.
        try:
            self._mw._flash_last_preset_genre = str(g or "").strip()
            self._mw._flash_last_preset_subgenre = str(s or "").strip()
        except Exception:
            pass
        self._mw._flash_apply_preset_payload(pd)

class LyricsManagerDialog(QtWidgets.QDialog):
    """Saved Lyrics manager for ACE Music Flash.

    Left: saved lyric names
    Right: editable name + lyrics text
    Supports edit/save/delete and loading into the main Lyrics box.
    """

    def __init__(self, parent: "AceMusicWindow", lyrics_path: Path):
        super().__init__(parent)
        self.setWindowTitle("ACE Music Flash — Saved Lyrics")
        self.resize(980, 560)

        self._mw = parent
        self._path = lyrics_path
        self._data = self._mw._flash_lyrics_load(self._path)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        root.addWidget(splitter, 1)

        # Left
        left = QtWidgets.QWidget()
        left_l = QtWidgets.QVBoxLayout(left)
        left_l.setContentsMargins(0, 0, 0, 0)
        left_l.setSpacing(8)
        self.lst = QtWidgets.QListWidget()
        self.lst.setToolTip("Saved lyric names")
        left_l.addWidget(QtWidgets.QLabel("Saved"))
        left_l.addWidget(self.lst, 1)

        btn_row_left = QtWidgets.QHBoxLayout()
        self.btn_new = QtWidgets.QPushButton("New")
        self.btn_delete = QtWidgets.QPushButton("Delete")
        btn_row_left.addWidget(self.btn_new)
        btn_row_left.addWidget(self.btn_delete)
        btn_row_left.addStretch(1)
        left_l.addLayout(btn_row_left)
        splitter.addWidget(left)

        # Right
        right = QtWidgets.QWidget()
        right_l = QtWidgets.QVBoxLayout(right)
        right_l.setContentsMargins(0, 0, 0, 0)
        right_l.setSpacing(8)

        self.ed_name = QtWidgets.QLineEdit()
        self.ed_name.setPlaceholderText("Name")
        right_l.addWidget(QtWidgets.QLabel("Name"))
        right_l.addWidget(self.ed_name)

        self.ed_text = QtWidgets.QPlainTextEdit()
        self.ed_text.setPlaceholderText("Lyrics")
        right_l.addWidget(QtWidgets.QLabel("Lyrics"))
        right_l.addWidget(self.ed_text, 1)

        btn_row = QtWidgets.QHBoxLayout()
        self.btn_save = QtWidgets.QPushButton("Save")
        self.btn_use = QtWidgets.QPushButton("Use in main UI")
        self.btn_close = QtWidgets.QPushButton("Close")
        btn_row.addWidget(self.btn_save)
        btn_row.addWidget(self.btn_use)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_close)
        right_l.addLayout(btn_row)

        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        # Signals
        self.lst.currentItemChanged.connect(self._on_select)
        self.lst.itemDoubleClicked.connect(self._use_selected)
        self.btn_new.clicked.connect(self._new)
        self.btn_delete.clicked.connect(self._delete)
        self.btn_save.clicked.connect(self._save)
        self.btn_use.clicked.connect(self._use_selected)
        self.btn_close.clicked.connect(self.reject)

        self._refresh_list(select_first=True)

    def _lyrics_map(self) -> dict:
        return dict((self._data or {}).get("lyrics", {}) or {})

    def _set_lyrics_map(self, m: dict) -> None:
        if self._data is None:
            self._data = {"version": 1, "lyrics": {}}
        self._data["version"] = int(self._data.get("version", 1) or 1)
        self._data["lyrics"] = dict(m)

    def _refresh_list(self, select_first: bool = False, select_name: str | None = None) -> None:
        self.lst.blockSignals(True)
        try:
            self.lst.clear()
            names = sorted(self._lyrics_map().keys(), key=lambda s: s.lower())
            for n in names:
                self.lst.addItem(n)
        finally:
            self.lst.blockSignals(False)

        if select_name:
            items = self.lst.findItems(select_name, QtCore.Qt.MatchExactly)
            if items:
                self.lst.setCurrentItem(items[0])
                return
        if select_first and self.lst.count() > 0:
            self.lst.setCurrentRow(0)
        else:
            self.ed_name.setText("")
            self.ed_text.setPlainText("")

    def _on_select(self, cur: QtWidgets.QListWidgetItem, prev: QtWidgets.QListWidgetItem):
        if not cur:
            return
        name = cur.text().strip()
        text = (self._lyrics_map().get(name) or "")
        self.ed_name.setText(name)
        self.ed_text.setPlainText(text)

    def _new(self):
        self.lst.setCurrentItem(None)
        self.lst.clearSelection()
        self.ed_name.setText("")
        self.ed_text.setPlainText("")
        self.ed_name.setFocus()

    def _delete(self):
        item = self.lst.currentItem()
        if not item:
            return
        name = item.text().strip()
        if not name:
            return
        resp = QtWidgets.QMessageBox.question(
            self,
            "Delete saved lyrics",
            f"Delete '{name}'?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        if resp != QtWidgets.QMessageBox.Yes:
            return
        m = self._lyrics_map()
        if name in m:
            del m[name]
            self._set_lyrics_map(m)
            self._mw._flash_lyrics_save(self._path, self._data)
            self._refresh_list(select_first=True)

    def _save(self):
        name = self.ed_name.text().strip()
        text = self.ed_text.toPlainText().rstrip() + "\n" if self.ed_text.toPlainText().rstrip() else ""
        if not name:
            QtWidgets.QMessageBox.warning(self, "Name required", "Please enter a name.")
            return

        m = self._lyrics_map()

        # Handle rename: if a different item is selected, and the new name differs.
        selected = self.lst.currentItem().text().strip() if self.lst.currentItem() else ""
        if name in m and name != selected:
            if QtWidgets.QMessageBox.question(self, "Overwrite lyrics?", f"Replace '{name}'?") != QtWidgets.QMessageBox.Yes:
                return
        if selected and selected != name and selected in m:
            del m[selected]

        m[name] = text
        self._set_lyrics_map(m)
        self._mw._flash_lyrics_save(self._path, self._data)
        self._refresh_list(select_name=name)

    def _use_selected(self):
        # Use current editor fields, not strictly current selection.
        text = self.ed_text.toPlainText()
        self._mw.lyrics.setPlainText(text)
        self.accept()


class AceMusicWindow(QMainWindow):
    def __init__(self, parent=None, embedded=False):
        super().__init__(parent)
        self.embedded = bool(embedded)
        if self.embedded:
            self.setWindowFlags(Qt.WindowType.Widget)
        for path in (OUTPUT_DIR, SAVE_DIR, LOG_DIR):
            path.mkdir(parents=True, exist_ok=True)
        self.setWindowTitle("FrameVision — ACE Music V1 Flash")
        self.resize(1100, 850)
        if not self.embedded:
            self.showMaximized()
        self.proc = None
        self.task = None
        self.pending_run = None
        self.last_output = None
        self.cleanup_reason = None
        self.closing_after_stop = False
        self._ui()
        self.load_settings()
        self.state("Ready" if BIN.is_file() else "Not installed — use Install / Repair")

    def _ui(self):
        base = QWidget()
        self.setCentralWidget(base)
        layout = QVBoxLayout(base)
        header = QLabel("ACE MUSIC V1 FLASH     •     Local NVIDIA / CUDA     •     48 kHz stereo")
        header.setStyleSheet("font-size: 19px; font-weight: bold; padding: 8px;")
        layout.addWidget(header)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        layout.addWidget(scroll, 1)
        content = QWidget()
        scroll.setWidget(content)
        form = QVBoxLayout(content)

        box = QGroupBox("Song description")
        v = QVBoxLayout(box)
        self.prompt = QTextEdit()
        self.prompt.setPlaceholderText("E.g. 160 BPM energetic Slopcore, punchy kick and bass, fast female talk-singing, no belting...")
        self.prompt.setMinimumHeight(115)
        genre_btn = QPushButton("Genre / Preset Manager")
        genre_btn.setToolTip("Browse, apply, edit and save Flash genre presets. Imports ACE 1.5 presets once if available.")
        genre_btn.clicked.connect(self.open_genres)
        v.addWidget(genre_btn)
        v.addWidget(self.prompt)
        form.addWidget(box)

        box = QGroupBox("Custom lyrics — leave empty for instrumental")
        v = QVBoxLayout(box)
        self.lyrics = QTextEdit()
        self.lyrics.setPlaceholderText("[Verse]\nLyrics here...\n\n[Chorus]\nChorus lyrics...")
        self.lyrics.setMinimumHeight(170)
        lyric_buttons = QHBoxLayout()
        save_lyrics = QPushButton("Save lyrics")
        save_lyrics.clicked.connect(self.save_current_lyrics)
        load_lyrics = QPushButton("Load / manage lyrics")
        load_lyrics.clicked.connect(self.open_lyrics)
        lyric_buttons.addWidget(save_lyrics)
        lyric_buttons.addWidget(load_lyrics)
        lyric_buttons.addStretch(1)
        v.addLayout(lyric_buttons)
        v.addWidget(self.lyrics)
        form.addWidget(box)

        box = QGroupBox("Generation options")
        opt = QFormLayout(box)
        self.duration = QSpinBox()
        self.duration.setRange(15, 600)
        self.duration.setValue(180)
        self.duration.setSuffix(" seconds")
        self.duration.setToolTip("Target duration, not a guarantee. Maximum 600 seconds.")
        opt.addRow("Target duration", self.duration)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2147483647)
        self.seed.setValue(42)
        self.random_seed = QCheckBox("Random seed each generation")
        self.random_seed.setChecked(True)
        seedrow = QHBoxLayout()
        seedrow.addWidget(self.seed)
        seedrow.addWidget(self.random_seed)
        opt.addRow("Seed", seedrow)
        self.format = QComboBox()
        self.format.addItems(["flac", "wav", "mp3"])
        opt.addRow("Output format", self.format)
        self.score = QCheckBox("Generate ABC score alongside song")
        self.score.setToolTip("Official --abc option. Adds a score file when score generation succeeds.")
        opt.addRow("Score", self.score)
        self.instrumental = QCheckBox("Instrumental (ignore lyrics)")
        opt.addRow("Mode", self.instrumental)
        self.keep_warm = QCheckBox("Keep models warm until another queue engine needs them")
        self.keep_warm.setChecked(True)
        self.keep_warm.setToolTip("Queue only. Retain Flash after successful songs; unload before any different job or when requested. Uses GPU memory while idle.")
        opt.addRow(self.keep_warm)
        self.keep_warm.setVisible(self.embedded)
        self.keep_warm.toggled.connect(lambda _: self.save_settings())
        form.addWidget(box)

        self.status = QLabel()
        layout.addWidget(self.status)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(135)
        layout.addWidget(self.log)
        self.log.setVisible(not self.embedded)
        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        self.install_btn = QPushButton("Install / Repair")
        self.install_btn.setToolTip("Runs the portable installer; downloads the upstream CLI and model into FrameVision folders.")
        self.install_btn.clicked.connect(self.install)
        buttons.addWidget(self.install_btn)
        self.start_btn = QPushButton("Generate Music")
        self.start_btn.clicked.connect(self.launch_generation)
        buttons.addWidget(self.start_btn)
        self.stop_btn = QPushButton("Stop Song")
        self.stop_btn.clicked.connect(self.stop_song)
        buttons.addWidget(self.stop_btn)
        self.shutdown_btn = QPushButton("Unload Models")
        self.shutdown_btn.setToolTip("Stops the local ACE Music service to free GPU VRAM.")
        self.shutdown_btn.clicked.connect(self.request_unload)
        buttons.addWidget(self.shutdown_btn)
        self.queue_btn = QPushButton("Add to Queue")
        self.queue_btn.setToolTip("Queue a Flash job in FrameVision. The worker manages model residency and unloads before other engines.")
        self.queue_btn.clicked.connect(self.enqueue_generation)
        buttons.addWidget(self.queue_btn)
        self.queue_btn.setVisible(self.embedded)
        for button in (self.start_btn, self.stop_btn):
            button.setVisible(not self.embedded)
        self.folder_btn = QPushButton("Output Folder")
        self.folder_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(OUTPUT_DIR))))
        buttons.addWidget(self.folder_btn)

    def _flash_preset_mgr_load(self, path):
        return read_library(path, LEGACY_PRESETS / "presetmanager.json", flash_genres, flash_genres(DEFAULT_GENRES))

    def _flash_preset_mgr_save(self, path, data):
        write_library(path, flash_genres(data))

    def _flash_lyrics_load(self, path):
        return read_library(path, LEGACY_PRESETS / "lyrics.json", flash_lyrics, {"version": 1, "lyrics": {}})

    def _flash_lyrics_save(self, path, data):
        write_library(path, flash_lyrics(data))

    def _flash_current_preset_payload(self):
        return {"prompt": self.prompt.toPlainText().strip(), "instrumental": self.instrumental.isChecked(), "duration": self.duration.value()}

    def _flash_apply_preset_payload(self, data):
        # Only musical fields may affect Flash; no legacy engine parameters.
        data = flash_payload(data)
        self.prompt.setPlainText(data["prompt"])
        if "duration" in data:
            self.duration.setValue(data["duration"])
        if "instrumental" in data:
            self.instrumental.setChecked(data["instrumental"])
        self.save_settings()

    def open_genres(self):
        try:
            PresetManagerDialog(self, FLASH_GENRES).exec()
        except Exception as exc:
            QMessageBox.warning(self, "Genre library", str(exc))

    def open_lyrics(self):
        try:
            LyricsManagerDialog(self, FLASH_LYRICS).exec()
        except Exception as exc:
            QMessageBox.warning(self, "Lyrics library", str(exc))

    def save_current_lyrics(self):
        try:
            name, ok = QtWidgets.QInputDialog.getText(self, "Save lyrics", "Name:")
            name = name.strip()
            if not ok or not name:
                return
            data = self._flash_lyrics_load(FLASH_LYRICS)
            if name in data["lyrics"] and QMessageBox.question(self, "Overwrite lyrics?", f"Replace '{name}'?") != QMessageBox.Yes:
                return
            data["lyrics"][name] = self.lyrics.toPlainText()
            self._flash_lyrics_save(FLASH_LYRICS, data)
            self.append(f"Saved lyrics: {name}")
        except Exception as exc:
            QMessageBox.warning(self, "Lyrics library", str(exc))

    def state(self, msg):
        self.status.setText("Status: " + msg)

    def append(self, text):
        if text:
            self.log.append(text.strip())

    def load_settings(self):
        try:
            data = json.loads(SETTINGS.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        self.prompt.setPlainText(data.get("prompt", ""))
        self.lyrics.setPlainText(data.get("lyrics", ""))
        self.duration.setValue(int(data.get("duration", 180)))
        self.seed.setValue(int(data.get("seed", 42)))
        self.random_seed.setChecked(bool(data.get("random_seed", True)))
        self.format.setCurrentText(data.get("format", "flac"))
        self.score.setChecked(bool(data.get("score", False)))
        self.instrumental.setChecked(bool(data.get("instrumental", False)))
        self.keep_warm.blockSignals(True)
        self.keep_warm.setChecked(bool(data.get("keep_warm", True)))
        self.keep_warm.blockSignals(False)

    def save_settings(self):
        data = dict(prompt=self.prompt.toPlainText(), lyrics=self.lyrics.toPlainText(),
                    duration=self.duration.value(), seed=self.seed.value(),
                    random_seed=self.random_seed.isChecked(), format=self.format.currentText(),
                    score=self.score.isChecked(), instrumental=self.instrumental.isChecked(), keep_warm=self.keep_warm.isChecked())
        tmp = SETTINGS.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(SETTINGS)

    def install(self):
        if self.proc is not None:
            self.append("A task is already running.")
            return
        self.save_settings()
        if not INSTALLER.exists():
            QMessageBox.warning(self, "Missing installer", str(INSTALLER))
            return
        # Open installer separately: it performs long downloads, shows a console and logs.
        os.startfile(str(INSTALLER)) if sys.platform == "win32" else self.append("Installer requires Windows.")

    def execute(self, task, args):
        if self.proc is not None:
            self.append("A task is already running.")
            return
        if not BIN.is_file():
            QMessageBox.warning(self, "Not installed", "Run Install / Repair first.")
            return
        self.task = task
        self.proc = QProcess(self)
        from PySide6.QtCore import QProcessEnvironment
        penv = QProcessEnvironment.systemEnvironment()
        for k, v in environment().items():
            if k.startswith(("ACEMUSIC_", "XDG_", "HF_", "UV_", "PIP_")):
                penv.insert(k, v)
        self.proc.setProcessEnvironment(penv)
        self.proc.setWorkingDirectory(str(ROOT))
        self.proc.setProgram(str(BIN))
        self.proc.setArguments(args)
        self.proc.readyReadStandardOutput.connect(lambda: self.append(bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")))
        self.proc.readyReadStandardError.connect(lambda: self.append(bytes(self.proc.readAllStandardError()).decode("utf-8", "replace")))
        self.proc.finished.connect(self.finished)
        self.proc.errorOccurred.connect(lambda e: self.append("Process error: " + str(e)))
        self.state(task + "...")
        self.proc.start()
        self.start_btn.setEnabled(False)

    def request_unload(self):
        if not self.embedded:
            self.execute("shutdown", ["service", "stop"])
            return
        try:
            from helpers.queue_adapter import enqueue_ace_music_flash_unload
            enqueue_ace_music_flash_unload()
            self.state("Unload added to FrameVision Queue")
        except Exception as exc:
            QMessageBox.warning(self, "Queue error", str(exc))

    def enqueue_generation(self):
        if not self.embedded:
            return
        prompt = self.prompt.toPlainText().strip()
        if not prompt:
            QMessageBox.warning(self, "Description required", "Enter a song description first.")
            return
        if not BIN.is_file() or not MODEL_DIR.is_dir():
            QMessageBox.warning(self, "Not installed", "Run Install / Repair first.")
            return
        try:
            from helpers.queue_adapter import enqueue_ace_music_flash
            self.save_settings()
            seed = secrets.randbelow(2147483647) if self.random_seed.isChecked() else self.seed.value()
            lyrics = "" if self.instrumental.isChecked() else self.lyrics.toPlainText().strip()
            enqueue_ace_music_flash(prompt=prompt, lyrics=lyrics, duration=self.duration.value(),
                                    seed=seed, audio_format=self.format.currentText(), score=self.score.isChecked(), keep_warm=self.keep_warm.isChecked())
            self.state("Added to FrameVision Queue")
            self.append("Queued ACE Music V1 Flash. Track progress and cancel in the Queue tab.")
        except Exception as exc:
            self.state("Queue submission failed")
            QMessageBox.warning(self, "Queue error", str(exc))

    def launch_generation(self):
        if self.embedded:
            return
        if self.proc is not None:
            return
        prompt = self.prompt.toPlainText().strip()
        if not prompt:
            QMessageBox.warning(self, "Description required", "Enter a song description first.")
            return
        self.save_settings()
        seed = secrets.randbelow(2147483647) if self.random_seed.isChecked() else self.seed.value()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        destination = OUTPUT_DIR / (f"ace_{stamp}_{seed}.{self.format.currentText()}")
        lyric_file = None
        lyrics = "" if self.instrumental.isChecked() else self.lyrics.toPlainText().strip()
        if lyrics:
            lyric_dir = REQUEST_DIR
            lyric_dir.mkdir(parents=True, exist_ok=True)
            lyric_file = lyric_dir / ("lyrics_" + stamp + ".txt")
            lyric_file.write_text(lyrics, encoding="utf-8")
        self.last_output = destination
        self.pending_run = generation_command(prompt, lyric_file, self.duration.value(), seed,
                                              destination, self.score.isChecked())
        # Explicit paths at service start prevent escaping FrameVision folder structure.
        self.execute("start", ["service", "start", "--models", str(MODEL_DIR),
                               "--out", str(LIBRARY_DIR)])

    def finished(self, exit_code, exit_status):
        task = self.task
        if self.proc is None:
            return
        self.proc.deleteLater()
        self.proc = None
        self.task = None
        self.start_btn.setEnabled(True)
        if task == "shutdown":
            reason = self.cleanup_reason
            self.cleanup_reason = None
            self.state((reason + "; " if reason else "") + ("service stopped" if exit_code == 0 else "service stop failed; check log"))
            if self.closing_after_stop:
                self.closing_after_stop = False
                if exit_code == 0:
                    self.close_after_cleanup = True
                    self.close()
            return
        if exit_code != 0:
            self.state(f"{task} failed (exit {exit_code}); see log")
            self.pending_run = None
            if task in ("start", "generate"):
                self.cleanup_reason = f"{task} failed (exit {exit_code})"
                self.execute("shutdown", ["service", "stop"])
            return
        if task == "start" and self.pending_run:
            args = self.pending_run
            self.pending_run = None
            self.execute("generate", args)
            return
        if task == "generate" and self.last_output and self.last_output.is_file():
            self.state("Complete: " + self.last_output.name)
        elif task == "generate":
            self.state("Command succeeded but no output file found; see log")
        else:
            self.state(task + " completed")

    def stop_song(self):
        if not BIN.is_file():
            return
        # Stop the ACE song without killing a shared service. Uses a separate process.
        from subprocess import Popen, DEVNULL
        if sys.platform == "win32":
            from subprocess import CREATE_NO_WINDOW
            Popen([str(BIN), "stop"], cwd=str(ROOT), env=environment(),
                  stdout=DEVNULL, stderr=DEVNULL, creationflags=CREATE_NO_WINDOW)
            self.append("Stop requested (song only).")

    def closeEvent(self, event):
        self.save_settings()
        if self.embedded:
            event.accept()
            return
        # Do not destroy QProcess while running; user can Stop Song then close once done.
        if self.proc is not None:
            QMessageBox.information(self, "ACE Music busy",
                "A command is running. Stop the song if necessary and close when it finishes.")
            event.ignore()
            return
        if BIN.is_file() and not getattr(self, "close_after_cleanup", False):
            self.closing_after_stop = True
            event.ignore()
            self.execute("shutdown", ["service", "stop"])
            return
        event.accept()


class AceMusicFlashContentPane(AceMusicWindow):
    """Embedded Sound tab: the central queue owns all inference processes."""
    def __init__(self, parent=None):
        super().__init__(parent=parent, embedded=True)


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet("QWidget { font-size: 14px; } QPushButton { min-height: 34px; padding: 4px 10px; }")
    window = AceMusicWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
