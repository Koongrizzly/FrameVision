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
    QApplication,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "runtime" / "fv_ace_music" / "acemusic.exe"
MODEL_DIR = ROOT / "models" / "ace_music_v1_flash"
OUTPUT_DIR = ROOT / "output" / "audio" / "ace_music"
SAVE_DIR = ROOT / "presets" / "setsave"
SETTINGS = SAVE_DIR / "ace_music.json"
LOG_DIR = ROOT / "logs"
LIBRARY_DIR = ROOT / "data" / "ace-flash"
REQUEST_DIR = LIBRARY_DIR / "requests"
INSTALLER = ROOT / "presets" / "extra_env" / "install_ace_music.bat"


ACE_RELEASE_API = "https://api.github.com/repos/ACE-Music/ACE-Music-V1-Flash/releases/latest"
ACE_RELEASE_ROOT = "https://github.com/ACE-Music/ACE-Music-V1-Flash/releases"


def ace_version_tuple(value):
    match = re.fullmatch(r"(?:acemusic(?:\.exe)?\s+)?v?(\d+)\.(\d+)\.(\d+)(?:[ \t]+\(ACE Music(?: [^()\r\n]+)?\))?", str(value).strip(), re.I)
    if not match:
        raise ValueError(f"Unrecognized ACE version: {value}")
    return tuple(int(part) for part in match.groups())


def ace_release_info(release):
    tag = release.get("tag_name", "")
    if (release.get("draft") is not False or release.get("prerelease") is not False
            or not re.fullmatch(r"v\d+\.\d+\.\d+", tag)):
        raise ValueError("No supported stable ACE release")
    assets = [a for a in release.get("assets", []) if a.get("name") == "acemusic-windows-amd64.zip"]
    url = f"{ACE_RELEASE_ROOT}/download/{tag}/acemusic-windows-amd64.zip"
    if (len(assets) != 1 or assets[0].get("state") != "uploaded"
            or assets[0].get("browser_download_url") != url
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", assets[0].get("digest") or "", re.I)):
        raise ValueError(f"{tag}: verified Windows CLI not available")
    return tag, ace_version_tuple(tag)


def ace_latest_release():
    from urllib.request import Request, urlopen
    req = Request(ACE_RELEASE_API, headers={
        "User-Agent": "FrameVision-ACE",
        "Accept": "application/vnd.github+json",
    })
    with urlopen(req, timeout=8) as response:
        return ace_release_info(json.load(response))


def environment():
    env = dict(os.environ)
    env.update(
        {
            "ACEMUSIC_RUNTIME_DIR": str(ROOT / "environments" / "fv_ace_music"),
            "XDG_CONFIG_HOME": str(SAVE_DIR / "ace_music_config"),
            "HF_HOME": str(ROOT / "models" / ".hf_cache"),
            "HF_HUB_CACHE": str(ROOT / "models" / ".hf_cache" / "hub"),
            "UV_CACHE_DIR": str(ROOT / "environments" / ".uv_cache"),
            "PIP_CACHE_DIR": str(ROOT / "environments" / ".pip_cache"),
        }
    )
    return env


FLASH_PRESETS = SAVE_DIR / "aceflashpresets"
FLASH_GENRES = FLASH_PRESETS / "flash_presetmanager.json"
FLASH_LYRICS = FLASH_PRESETS / "flash_lyrics.json"
LEGACY_PRESETS = SAVE_DIR / "ace15presets"


def flash_payload(data):
    prompt = str(data.get("prompt", data.get("caption", "")) or "").strip()
    extras = []
    for key, label in (
        ("bpm", "BPM"),
        ("timesignature", "Time signature"),
        ("keyscale", "Key"),
        ("vocal_language", "Vocal language"),
    ):
        val = data.get(key)
        if val is not None and str(val).strip().lower() not in (
            "",
            "0",
            "auto",
            "none",
            "-1",
        ):
            if key == "bpm":
                if not re.search(r"\b\d+(?:\.\d+)?\s*bpm\b", prompt, re.I):
                    extras.append(f"{val} BPM")
            elif key != "timesignature" or str(val) not in ("4", "4/4"):
                extras.append(f"{label}: {val}")
    if extras:
        prompt = ". ".join(filter(None, (prompt.rstrip(". "), ", ".join(extras)))) + "."
    result = {
        "prompt": prompt,
        **(
            {"musical": data["musical"]}
            if isinstance(data.get("musical"), dict)
            else {}
        ),
    }
    if "instrumental" in data:
        result["instrumental"] = bool(data["instrumental"])
    if "duration" in data:
        try:
            duration = int(float(data["duration"]))
            if duration > 0:
                result["duration"] = max(1, min(600, duration))
        except (ValueError, TypeError, OverflowError):
            pass
    return result


def flash_genres(data):
    if not isinstance(data, dict) or not isinstance(data.get("genres"), dict):
        raise ValueError("Invalid genre library")
    return {
        "version": 1,
        "genres": {
            g: {"subgenres": {n: flash_payload(v) for n, v in gd["subgenres"].items()}}
            for g, gd in data["genres"].items()
        },
    }


def flash_lyrics(data):
    if not isinstance(data, dict):
        raise ValueError("Invalid lyrics library")
    entries = data.get("lyrics", data)
    if not isinstance(entries, dict) or not all(
        isinstance(v, str) for v in entries.values()
    ):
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
        return clean
    data = (
        convert(json.loads(legacy.read_text(encoding="utf-8-sig")))
        if legacy.exists()
        else default
    )
    write_library(path, data)
    return data


DEFAULT_GENRES = {
    "version": 1,
    "genres": {
        "EDM": {
            "subgenres": {
                "Progressive House": {
                    "backend": "vllm",
                    "device": "auto",
                    "caption": "Uplifting progressive house anthem at 128 BPM with bright plucks, driving four-on-the-floor kick, rolling bass, and airy female vocal chops. Big build with risers into a euphoric drop. Clean club mix, wide stereo pads, punchy drums.",
                    "timesignature": "4",
                    "thinking": False,
                    "use_cot_caption": False,
                    "use_cot_language": False,
                    "use_cot_metas": False,
                    "main_model_path": "acestep-v15-base",
                    "lm_model_path": "acestep-5Hz-lm-4B",
                    "instrumental": False,
                    "use_cot_lyrics": False,
                    "lm_negative_prompt": "lofi, jazz, acoustic, orchestral, ambient drone",
                },
                "Deep House": {
                    "backend": "vllm",
                    "device": "auto",
                    "caption": "Warm deep house groove at 122 BPM with round sub-bass, shuffled hats, silky Rhodes chords, subtle vinyl texture, and a late-night underground vibe. Minimal vocals, tasteful reverb, tight mix.",
                    "timesignature": "4",
                    "thinking": False,
                    "use_cot_caption": False,
                    "use_cot_language": False,
                    "use_cot_metas": False,
                    "main_model_path": "acestep-v15-base",
                    "lm_model_path": "acestep-5Hz-lm-4B",
                    "instrumental": False,
                    "use_cot_lyrics": False,
                    "lm_negative_prompt": "trap, dubstep, heavy distortion, screech leads",
                },
            }
        },
        "Rock": {
            "subgenres": {
                "Alt Rock": {
                    "backend": "vllm",
                    "device": "auto",
                    "caption": "Energetic alternative rock track with crunchy guitars, steady live drums, and a catchy hook. Modern mix, tight low end, wide choruses, slightly gritty male vocal.",
                    "timesignature": "4",
                    "thinking": True,
                    "use_cot_caption": True,
                    "use_cot_language": True,
                    "use_cot_metas": True,
                    "main_model_path": "acestep-v15-base",
                    "lm_model_path": "acestep-5Hz-lm-4B",
                    "instrumental": False,
                    "use_cot_lyrics": False,
                    "lm_negative_prompt": "EDM, four-on-the-floor club kick, synthwave",
                }
            }
        },
        "Reggae": {
            "subgenres": {
                "Roots Reggae": {
                    "backend": "vllm",
                    "device": "auto",
                    "caption": "Classic roots reggae groove with offbeat guitar skank, warm organ bubble, steady one-drop drum feel, and deep melodic bass. Positive conscious vibe, sunny mix, relaxed tempo.",
                    "timesignature": "4",
                    "thinking": False,
                    "use_cot_caption": False,
                    "use_cot_language": False,
                    "use_cot_metas": False,
                    "main_model_path": "acestep-v15-base",
                    "lm_model_path": "acestep-5Hz-lm-4B",
                    "instrumental": False,
                    "use_cot_lyrics": False,
                    "lm_negative_prompt": "metal, harsh screaming, aggressive distortion",
                }
            }
        },
    },
}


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
        self.lst_genres.setToolTip(
            _help_text(
                "Choose a genre to narrow the preset list. All shows every saved style."
            )
        )
        self.lst_presets.setToolTip(
            _help_text(
                "Select a style to edit it or double-click to apply it to Create."
            )
        )
        self.btn_add.setToolTip(
            _help_text(
                "Save the current description and musical settings as a named genre preset. Save lyrics separately."
            )
        )
        self.btn_remove.setToolTip(
            _help_text(
                "Remove the selected preset from your collection after confirmation. Saved songs are unaffected."
            )
        )
        self.btn_edit.setToolTip(
            _help_text(
                "Rename or move the selected preset, edit its JSON, or replace its settings from Create."
            )
        )
        self.btn_close.setToolTip(
            _help_text("Return to Create. Changes already saved to presets are kept.")
        )
        btn_apply.setToolTip(
            _help_text(
                "Copy the selected description and musical settings into Create. Your lyrics stay in place."
            )
        )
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
        subs = (genres.get(gk) or {}).get("subgenres") or {}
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
        genre, ok = QtWidgets.QInputDialog.getText(
            self, "Add to presets", "What genre?"
        )
        if not ok:
            return
        genre = (genre or "").strip()
        if not genre:
            return

        # Ask for subgenre
        sub, ok = QtWidgets.QInputDialog.getText(
            self, "Add to presets", "What subgenre?"
        )
        if not ok:
            return
        sub = (sub or "").strip()
        if not sub:
            return

        genres = self._data.setdefault("genres", {})
        gd = genres.setdefault(genre, {})
        subs = gd.setdefault("subgenres", {})

        payload = self._mw._flash_current_preset_payload()
        if (
            sub in subs
            and QtWidgets.QMessageBox.question(
                self, "Overwrite preset?", f"Replace '{genre} / {sub}'?"
            )
            != QtWidgets.QMessageBox.Yes
        ):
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
            QtWidgets.QMessageBox.information(
                self, "Remove", "Select a preset (subgenre) on the right to remove."
            )
            return
        g, s = pair

        if (
            QtWidgets.QMessageBox.question(
                self,
                "Confirm removal",
                f"Remove preset '{g} / {s}'?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            )
            != QtWidgets.QMessageBox.Yes
        ):
            return

        genres = self._data.setdefault("genres", {})
        gd = genres.get(g) or {}
        subs = gd.get("subgenres") or {}
        if s in subs:
            subs.pop(s, None)
        gd["subgenres"] = subs

        # If genre has 0 subgenres, ask whether to remove it too.
        if not subs:
            if (
                QtWidgets.QMessageBox.question(
                    self,
                    "Remove genre?",
                    f"'{g}' now has 0 presets. Remove this genre too?",
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                    QtWidgets.QMessageBox.No,
                )
                == QtWidgets.QMessageBox.Yes
            ):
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
            QtWidgets.QMessageBox.information(
                self, "Edit", "Select a preset (subgenre) on the right to edit."
            )
            return
        g, s = pair
        genres = self._data.setdefault("genres", {})
        pd = ((genres.get(g) or {}).get("subgenres") or {}).get(s) or {}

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

        chk_overwrite = QtWidgets.QCheckBox(
            "Overwrite settings with current UI state (instead of the JSON above)"
        )
        ly.addWidget(chk_overwrite)

        row = QtWidgets.QHBoxLayout()
        btn_ok = QtWidgets.QPushButton("Save")
        btn_cancel = QtWidgets.QPushButton("Cancel")
        ed_genre.setToolTip(
            _help_text(
                "Choose the group where the preset will appear. Changing the name moves this preset."
            )
        )
        ed_sub.setToolTip(
            _help_text(
                "Name this style within its genre. Change the name to rename the preset."
            )
        )
        chk_overwrite.setToolTip(
            _help_text(
                "Use the current Create settings instead of the JSON shown here when saving. Default: Off."
            )
        )
        btn_ok.setToolTip(
            _help_text("Save changes to this named preset in your genre library.")
        )
        btn_cancel.setToolTip(
            _help_text(
                "Discard edits made in this window and return to the preset list."
            )
        )
        row.addStretch(1)
        row.addWidget(btn_ok)
        row.addWidget(btn_cancel)
        ly.addLayout(row)

        def _do_save():
            new_g = ed_genre.text().strip()
            new_s = ed_sub.text().strip()
            if not new_g or not new_s:
                QtWidgets.QMessageBox.warning(
                    dlg, "Invalid", "Genre and Subgenre cannot be empty."
                )
                return

            if chk_overwrite.isChecked():
                new_pd = self._mw._flash_current_preset_payload()
            else:
                try:
                    new_pd = json.loads(txt.toPlainText().strip() or "{}")
                    if not isinstance(new_pd, dict):
                        raise ValueError("Preset JSON must be an object")
                except Exception as e:
                    QtWidgets.QMessageBox.warning(
                        dlg, "Invalid JSON", f"Cannot parse preset JSON: {e}"
                    )
                    return

            genres = self._data.setdefault("genres", {})
            if (new_g, new_s) != (g, s) and new_s in (
                (genres.get(new_g) or {}).get("subgenres") or {}
            ):
                if (
                    QtWidgets.QMessageBox.question(
                        dlg, "Overwrite preset?", f"Replace '{new_g} / {new_s}'?"
                    )
                    != QtWidgets.QMessageBox.Yes
                ):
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
        pd = ((genres.get(g) or {}).get("subgenres") or {}).get(s) or {}
        if not pd:
            return
        if (
            QtWidgets.QMessageBox.question(
                self,
                "Apply preset",
                f"Apply preset '{g} / {s}' to the current UI?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.Yes,
            )
            != QtWidgets.QMessageBox.Yes
        ):
            return
        self._mw._flash_apply_preset_payload(pd)
        self._mw._set_output_genre(s if s.casefold() not in ("default", "general", "") else g)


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
        self.lst.setToolTip(
            "Select lyrics to edit them. Double-click to use them on Create."
        )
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
        self.ed_name.setToolTip(
            _help_text(
                "Name this entry. Changing a selected entry’s name and saving renames it."
            )
        )
        self.ed_text.setToolTip(
            _help_text(
                "Edit the words here. Save updates the collection. Use in main UI copies the text to Create."
            )
        )
        self.btn_save.setToolTip(
            _help_text(
                "Store these words under the name above. Editing a selected entry updates that entry."
            )
        )
        self.btn_new.setToolTip(
            _help_text(
                "Clear the editor to start a separate entry. Save any edits first."
            )
        )
        self.btn_delete.setToolTip(
            _help_text(
                "Delete the selected lyrics from your saved collection after confirmation."
            )
        )
        self.btn_use.setToolTip(
            _help_text(
                "Copy the edited words into Create without saving changes to the collection."
            )
        )
        self.btn_close = QtWidgets.QPushButton("Close")
        btn_row.addWidget(self.btn_save)
        btn_row.addWidget(self.btn_use)
        btn_row.addStretch(1)
        self.btn_close.setToolTip(
            "Return to Create without copying the editor text. Unsaved edits are discarded."
        )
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

    def _refresh_list(
        self, select_first: bool = False, select_name: str | None = None
    ) -> None:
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

    def _on_select(
        self, cur: QtWidgets.QListWidgetItem, prev: QtWidgets.QListWidgetItem
    ):
        if not cur:
            return
        name = cur.text().strip()
        text = self._lyrics_map().get(name) or ""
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
        text = (
            self.ed_text.toPlainText().rstrip() + "\n"
            if self.ed_text.toPlainText().rstrip()
            else ""
        )
        if not name:
            QtWidgets.QMessageBox.warning(self, "Name required", "Please enter a name.")
            return

        m = self._lyrics_map()

        # Handle rename: if a different item is selected, and the new name differs.
        selected = (
            self.lst.currentItem().text().strip() if self.lst.currentItem() else ""
        )
        if name in m and name != selected:
            if (
                QtWidgets.QMessageBox.question(
                    self, "Overwrite lyrics?", f"Replace '{name}'?"
                )
                != QtWidgets.QMessageBox.Yes
            ):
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


from PySide6 import QtGui, QtNetwork
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QTabWidget,
    QPlainTextEdit,
    QSlider,
)
from concurrent.futures import ThreadPoolExecutor
import uuid, time, subprocess, shutil

try:
    from helpers.ace_flash_edit import source_stamp, edit_body
except ModuleNotFoundError:
    from ace_flash_edit import source_stamp, edit_body

MARKER = BIN.parent / "queue_resident.json"


def read_json(p):
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (ValueError, OSError):
        return {}


def project_path(value):
    return ROOT / Path(value)


def service_url():
    address = read_json(MARKER).get("preview", {}).get("base", "")
    if not re.fullmatch(r"http://127[.]0[.]0[.]1:[0-9]{1,5}", address):
        raise RuntimeError("No active Flash service in the queue.")
    return address


def preview_get(base, route):
    from urllib.request import build_opener, ProxyHandler

    if not re.fullmatch(r"http://127[.]0[.]0[.]1:[0-9]{1,5}", base):
        raise ValueError("Invalid local service address")
    with build_opener(ProxyHandler({})).open(
        base + "/api/" + route, timeout=10
    ) as response:
        payload = response.read()
    return payload if "/pcm?" in route else json.loads(payload)


try:
    from PySide6 import QtMultimedia as M
except ImportError:
    M = None


class Wave(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(31)
        self.peaks = []
        self.pos = 0
        self.total = 1

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setPen(self.palette().mid().color())
        p.drawLine(0, 15, self.width(), 15)
        dx = self.width() / max(1, self.total * 10, len(self.peaks))
        for x in range(0, self.width(), 3):
            part = self.peaks[int(x / dx) : max(int(x / dx) + 1, int((x + 3) / dx))]
            if not part:
                break
            h = min(15, int(max(part) * 19) + 1)
            p.setPen(
                QtGui.QPen(
                    (
                        self.palette().highlight().color()
                        if x < self.pos * 10 * dx
                        else self.palette().text().color()
                    ),
                    2,
                )
            )
            p.drawLine(x, 15 - h, x, 15 + h)


class EditWave(QWidget):
    """Compact selectable source waveform, independent of the live preview."""
    selection = QtCore.Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(100)
        self.duration = 0
        self.peaks = []
        self.start = self.end = 0
        self.anchor = None

    def set_data(self, peaks, duration):
        self.peaks = peaks
        self.duration = duration
        self.update()

    def set_selection(self, start, end):
        self.start, self.end = start, end
        self.update()

    def _time(self, event):
        return max(0, min(self.duration, event.position().x() / max(1, self.width()) * self.duration))

    def mousePressEvent(self, event):
        if self.duration and event.button() == Qt.MouseButton.LeftButton:
            self.anchor = self._time(event)
            event.accept()

    def mouseMoveEvent(self, event):
        if self.anchor is not None:
            self.set_selection(*sorted((self.anchor, self._time(event))))

    def mouseReleaseEvent(self, event):
        if self.anchor is not None:
            start, end = sorted((self.anchor, self._time(event)))
            self.anchor = None
            self.selection.emit(start, end)

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), self.palette().base())
        center = (h-18)/2
        if not self.duration or not self.peaks:
            p.setPen(self.palette().text().color())
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No source waveform loaded")
            return
        scale = w / self.duration
        a, b = [max(0, min(w-1, x*scale)) for x in sorted((self.start, self.end))]
        color = self.palette().highlight().color()
        shade = QtGui.QColor(color)
        shade.setAlpha(70)
        p.fillRect(QtCore.QRectF(a, 0, max(2, b-a), h-18), shade)
        p.setPen(self.palette().text().color())
        for x in range(0, w, 2):
            lo = int(x/w*len(self.peaks))
            hi = max(lo+1, int((x+2)/w*len(self.peaks)))
            peak = max(self.peaks[lo:hi], default=0.0)
            height = max(1, min(center, peak*center))
            p.drawLine(QtCore.QPointF(x, center-height), QtCore.QPointF(x, center+height))
        p.setPen(QtGui.QPen(color, 2))
        for x in (a, b):
            p.drawLine(QtCore.QPointF(x, 0), QtCore.QPointF(x, h-18))
        p.setPen(self.palette().text().color())
        for i in range(5):
            x = i*w/4
            label = stamp(self.duration*i/4)
            x = min(max(2, x-12), w-34)
            p.drawText(QtCore.QPointF(x, h-3), label)


def row(*items):
    w = QWidget()
    l = QHBoxLayout(w)
    l.setContentsMargins(0, 0, 0, 0)
    for i in items:
        if i is None:
            l.addStretch()
        else:
            l.addWidget(QLabel(i) if isinstance(i, str) else i)
    return w


# Keep help local. Opening or hovering a control never starts a service.
_ACTION_HELP = {
    "Queue model load": "Queue a warm-up without making a song. Use it while writing lyrics so the first take can start sooner. Normally you can skip this: Flash loads automatically when a song runs. It uses VRAM until unloaded or another engine needs it.",
    "Queue unload": "Ask FrameVision to free Flash’s GPU memory when this job reaches the front of the queue. It won’t interrupt a running song. The next Flash job will load the models again.",
    "Benchmark": "Queue ACE’s speed test. It uses the GPU to render test tracks and saves a Markdown report in your output folder. Your current song is not used.",
    "ACE library ↗": "Open the running ACE service in your browser to browse saved songs and scores. If Flash is idle and unloaded, queue a model load first.",
    "Service details": "View the running service’s backend, precision, model loading times and sampling defaults. Useful for investigating slow starts. Requires loaded models.",
    "Open logs": "Open the ACE diagnostic folder in Explorer. Check the newest queue log if loading or generation fails.",
    "Refresh": "Check the installed ACE version again and look for the newest verified stable Windows CLI on GitHub. No update is installed automatically.",
    "Check for updates": "Compare the installed version with the official stable ACE release. This does not change or download the runtime.",
    "Install / update": "Check and install the latest stable ACE release. The updater waits for a safe queue, stops the idle worker, and tells you when to close FrameVision completely.",
    "Install SheetSage2": "Download the optional tools that turn recordings into scores for covers. Skip this for normal songs or references with an existing score. Requires extra disk space.",
    "Reset checkpoints": "Clear custom model paths and the LoRA selection, and restore strength to 1.0. Keeps the models folder and all files on disk.",
    "Reset performance": "Restore automatic precision, memory options and loop depth. Turn off forced staged loading. These settings apply to future jobs.",
    "Reset advanced": "Restore one parallel take, streaming and ACE’s rendering and sampling defaults for all three stages. Keeps your lyrics and musical settings.",
    "Genres": "Browse your own saved styles. Apply one to reuse its description and musical settings, or save your current style as a preset.",
    "Examples": "Search the built-in examples by genre name. Preview the description and lyrics before replacing your current text.",
    "Use example": "Replace the description and lyrics on Create. An example without lyrics switches on Instrumental. Nothing is queued.",
    "Cancel": "Close the example browser without changing the song.",
    "Save lyrics": "Save the current lyrics under a name for reuse with another song. You’ll be asked before replacing an existing entry.",
    "Saved lyrics": "Browse, edit, rename or delete lyrics in your collection. Double-click an entry to load it into Create.",
    "Add to Queue": "Submit the current Create settings to FrameVision. The job waits its turn and loads Flash automatically if needed. Later edits won’t change queued jobs.",
    "Output folder": "Open the current export folder in Explorer. To change where new songs go, use Settings → General → Output.",
    "Preview plan": "Queue a musical outline using your description and lyrics. No audio is rendered. When it finishes, click Load last plan to review it.",
    "Load last plan": "Copy the last previewed plan into the form, including its tempo, key and length when available. This locks the plan’s seed and turns Random off.",
    "Import inputs": "Restore a song’s description, lyrics, seed and generation settings from JSON. Checkpoints and LoRA stay as selected. Nothing is queued.",
    "Export inputs": "Save this setup as JSON for reuse. If Random is on, a seed is chosen and Random is switched off. No audio is saved.",
    "Clear overrides": "Let Flash choose the tempo, key, meter, language and plan description again. Clears the maximum length but keeps the target length on Create.",
    "Latest song": "Select the most recent Flash song remembered by this panel as the reference. Its score opens below if one was saved.",
    "Play file": "Listen to the selected reference in the player below. With a song JSON, the player opens its linked audio.",
    "Retake from": "Queue a new version that keeps the opening up to the selected second and rewrites the rest. The original stays intact. Requires the original ACE library session.",
    "Use playhead": "Copy the player’s current position into the retake cut point. Play your reference first. This does not start a retake.",
    "Make cover": "Use the Create description and lyrics. ACE 0.4.4 also uses Instrumental and the BPM field, falling back to BPM in the description. Unscored recordings need SheetSage2.",
    "Open": "Load an ABC notation file into the score editor, replacing the current text. Save any edits first.",
    "Save": "Save the score editor’s contents as an .abc file. This saves notation only.",
    "Render score": "Queue audio using the notes and chords in the editor and the description and lyrics on Create.",
    "Export MIDI": "Convert the edited ABC score into a MIDI file for a sequencer. Requires abc2midi in Settings → Extras or on PATH.",
    "Export MusicXML": "Convert the edited ABC score into sheet music data for a notation editor. Requires abc2xml in Settings → Extras or on PATH.",
    "Piano roll & library ↗": "Open ACE’s local editor in your browser to inspect and edit saved scores visually. Requires a running Flash service. Unsaved text here is not transferred.",
    "−10 s": "Move playback back ten seconds, or to the beginning if less is available. Generation continues.",
    "Play": "Listen to the available audio, or pause listening while Flash keeps generating. Press Play again to continue.",
    "Pause job": "Ask the worker to pause generation at the next safe point. The queue waits until you resume or stop this take. To silence playback only, use the player on the left.",
    "Resume job": "Continue generating the paused take so the queue can move on when it finishes.",
    "Stop & keep": "End this take early and export the audio already generated. Use Cancel in the Queue tab to cancel the whole job instead.",
}

_FIELD_HELP = {
    "prompt": "Describe what you want to hear, including style, instruments, mood and voice. Use BPM for a specific tempo.",
    "instrumental": "Ignore the lyrics for this take while keeping them in the editor. Turn off to use the words again.",
    "lyrics": "Enter the words to sing. Put section names such as [Verse] and [Chorus] on separate lines. Leave empty for instrumental music.",
    "mode": "Audio makes a song directly. Score + audio writes melody and chords first, then follows them. Score only creates editable notation without sound.",
    "duration": "Target length in seconds. A song can finish earlier. Set to Auto to let Flash decide, or set a limit under Song plan.",
    "bpm": "Set the tempo in beats per minute. For example, try 124 for deep house. Auto lets Flash choose from your description.",
    "takes": "How many versions to make with these inputs. Each additional take uses the next seed. Parallel takes controls how many run together.",
    "seed": "Starting number for a repeatable variation. Turn Random off to use it. Matching results also depend on the models and render settings.",
    "random_seed": "Choose a fresh starting seed when you queue a song. Turn off to reuse the number on the left.",
    "format": "FLAC is lossless and compressed. WAV is convenient for editing. MP3 and OGG use less space but discard some audio detail.",
    "keyscale": "Set the musical key, for example F# minor. Leave blank for Flash to choose.",
    "timesignature": "Set how many beats are in each bar. Use 4 for a typical four-beat dance rhythm. Auto lets Flash choose.",
    "language": "Enter a vocal language code, such as en for English or nl for Dutch. This guides the voice and does not translate lyrics.",
    "max_duration": "Limit the song length in seconds even when the target is longer. Auto leaves the engine limit in place.",
    "plan_caption": "Replace the description Flash would write in its song plan. Leave blank to use the generated description.",
    "plan_caption_prompt": "Also use the edited plan description instead of the original prompt when writing the score and music. Requires text in the plan editor.",
    "reference": "Choose a recording or score for a cover. For a retake, use a Flash export with a session ID or its matching JSON.",
    "cut": "Keep the first part of the reference up to this time in seconds. The retake generates a new ending. Choose a point before the song ends.",
    "score_octaves": "Move the vocal melody up or down by whole octaves to fit a different vocal range. Zero keeps its register.",
    "score_semitones": "Transpose the whole score, including chords, by this many semitones. Positive moves up, negative moves down.",
    "abc_text": "Edit melody and chord notation here. Render score uses these edits. Save first if you want to keep a separate copy.",
    "parallel": "How many takes may render at once inside one queue job. Higher values need more VRAM. Leave at 1 for staged loading or when memory is tight.",
    "streaming": "Streaming renders audio in sections so you can listen early. Whole song waits for all music tokens first. Staged loading can delay playback.",
    "sampler": "The solver turns the music into audio. Midpoint runs the model twice per step. Euler runs it once. AB3 makes one extra call on the first step.",
    "steps": "More steps take longer and can change the sound. Auto follows the solver. Midpoint, Euler and Euler16 use 16 steps, AB3 uses 15 and Euler50 uses 50. A number you enter stays fixed when you switch solvers.",
    "cfg_scale": "At 1.0, extra guidance is off. Raise it to push the render closer to the musical instructions. Too much can exaggerate details. Range 1.0 to 20.",
    "redo": "Flash reworks the end of the previous audio section to blend it into the next. A longer overlap can smooth the join and takes more time.",
    "score_batch": "Flash writes the score in groups of 4 or 8 bars. Choose 4 for more frequent score updates. This does not set the song length.",
    "output": "Where FrameVision saves new audio, scores and reports. Changing this does not move earlier exports.",
    "models": "Main folder holding the Flash language model, DiT and decoder. Use Checkpoints to override individual components.",
    "keep_warm": "Keep Flash in GPU memory after a successful song or a verified recoverable early-ending error. The worker releases it when another engine needs the GPU or the idle timeout expires. Turn off to free memory after each job.",
    "keep_warm_idle_minutes": "Unload idle ACE after this many minutes. 0 disables the timer; LLM and queued GPU handoffs still unload it when needed.",
    "save_metadata": "Write an extra JSON file beside each song with inputs, seed, plan and session ID. Useful for recreating a take. With this off, FrameVision stores only the session link and genre in its central ACE export index.",
    "autoplay": "Start listening as soon as preview audio arrives. Leave off to start playback yourself. This does not change rendering speed.",
    "target": "Override the language model that writes the plan and music tokens. A selected checkpoint takes precedence over LM precision.",
    "dit": "Override the audio rendering model. Select a compatible Flash DiT directory or leave blank for automatic selection.",
    "decoder": "Override the model that converts the rendered audio representation into sound. Select a compatible Flash decoder folder.",
    "drafter": "Select an optional draft model that proposes tokens to speed up generation. Leave blank for automatic selection.",
    "lora": "Select a compatible Flash language-model adapter to influence the style. Clear the path to remove the override.",
    "scale": "How strongly to apply the selected LoRA. Try a lower value if the style dominates. Has no effect without an adapter.",
    "precision": "Choose the language model’s weight precision. Lower-bit weights can save VRAM. The selected weights must be installed and supported by your GPU.",
    "depth": "How many passes the language model makes through its repeated layers. One favors speed. Three spends more time refining each token.",
    "decoder_half": "Use lower precision in the audio decoder to save GPU memory. Try Off if decoding causes audio problems.",
    "low_vram": "Ask Flash to use memory-saving settings. Try On if the model runs out of GPU memory. Generation may take longer.",
    "split_vocab": "Process the language model’s vocabulary in smaller portions to reduce peak GPU memory use. May slow generation.",
    "staged": "Finish writing the music tokens before loading the audio models. This reduces peak VRAM use but delays playback. Set Parallel takes to 1.",
    "edit_reference": "Source audio to edit. Load its waveform before queueing.",
    "edit_operation": "Choose whether to append, replace, insert, remove, retake or re-render.",
    "edit_start": "Start position in seconds. ACE rounds cuts to 80 ms.",
    "edit_end": "End position in seconds for replacement or removal.",
    "edit_length": "Amount of extra music to insert at the selected point, in seconds.",
    "edit_target_duration": "Requested final song length for native audio Continue, including the original recording. The language model may finish before this target.",
    "edit_strength": "Lower values preserve more of the original audio latent. 1 uses a fresh rendering.",
    "edit_next_line": "Line after the changed part: -1 auto, 0 disabled, or 1-based line number.",
    "edit_filter_override": "Use Advanced Hissyfilter strength instead of the original setting.",
    "edit_caption": "Optional description for new music. Leave blank to keep the original.",
    "edit_change_lyrics": "Replace the full lyrics for the new version. Off preserves source lyrics.",
    "edit_lyrics": "Whole song's revised lyrics. Empty with Change lyrics enabled requests instrumental.",
    "edit_import": "Ignore any existing session and upload/encode this file as new source audio.",
    "edit_source_caption": "Description of the imported original, not the desired new music.",
    "edit_source_lyrics": "Original recording's lyrics, if known. Helps the audio tokenizer.",
    "hissyfilter": "Post-decoder hiss reduction. 0 disables it. Requires optional Hissyfilter weights.",
    "dit_lora": "Select compatible ACE Flash DiT LoRA weights. Empty disables the adapter.",
    "dit_lora_scale": "Strength of the DiT adapter, independent of LM LoRA strength.",
    "abc2midi": "Choose the abc2midi executable used to convert notation to MIDI. Only needed for MIDI export.",
    "abc2xml": "Choose the abc2xml executable used to convert notation to MusicXML. Only needed for MusicXML export.",
}

# Reference values from ACE's API example. The installed backend owns these choices.
_SAMPLE_HELP = {
    "temperature": (
        "Higher values make choices more varied. Lower values favor predictable results.",
        (1.0, 0.7, 1.0),
    ),
    "top_k": (
        "Limit each choice to the K most likely candidates. A smaller pool narrows the variation.",
        (30, 30, 100),
    ),
    "top_p": (
        "Keep likely choices until their combined probability reaches this fraction. Lower values narrow the pool.",
        (0.9, 0.9, 0.95),
    ),
    "penalty": (
        "Values above 1 discourage recently repeated patterns. A value of 1 leaves repetition unpenalized.",
        (1.0, 1.005, 1.2),
    ),
    "window": (
        "How many recent tokens the repetition penalty checks. Zero switches the penalty off. A larger window looks farther back.",
        (0, 100, 50),
    ),
}


def _help_text(message, default=None):
    from textwrap import fill

    body = fill(message, width=58)
    if default is not None:
        body += "\n\n" + fill("Default: " + str(default), width=58)
    return body


def _field_tip(k, d, w):
    for i, stage in enumerate(("plan", "abc", "music")):
        name = k[len(stage) + 1 :]
        if k.startswith(stage + "_") and name in _SAMPLE_HELP:
            desc, values = _SAMPLE_HELP[name]
            return _help_text(
                ("Song plan", "Score", "Music")[i] + " — " + desc,
                str(values[i]) + (" tokens" if name == "window" else ""),
            )
    display = {
        "duration": f"{d} seconds (3 minutes)",
        "cut": f"{d:g} seconds" if k == "cut" else "",
        "seed": f"{d} when Random is off",
        "format": str(d).upper(),
        "max_duration": "Auto (no custom limit)",
        "steps": "16 steps with Midpoint",
        "sampler": "Midpoint",
        "depth": "2 passes",
        "bpm": "Flash chooses the tempo for each song.",
        "timesignature": "Flash chooses the meter for each song.",
        "language": "No language forced. Flash follows the song and lyrics.",
        "keyscale": "Flash chooses the key for each song.",
        "target": "Use the configured Flash language model.",
        "dit": "Use the audio model from the Flash installation.",
        "decoder": "Use the decoder from the Flash installation.",
        "drafter": "No draft checkpoint override.",
        "precision": "Use the Flash launch configuration for the selected weights.",
        "decoder_half": "Inherit decoder precision from the Flash service.",
        "low_vram": "Inherit memory handling from the Flash service.",
        "split_vocab": "Inherit vocabulary handling from the Flash service.",
        "lora": "None",
        "abc2midi": "Look on PATH",
        "abc2xml": "Look on PATH",
        "cfg_scale": "1.0 (extra guidance off)",
        "redo": "16 frames",
        "score_batch": "4 bars",
    }
    if isinstance(w, QComboBox):
        fallback = w.itemText(w.findData(d))
    elif isinstance(d, bool):
        fallback = "On" if d else "Off"
    else:
        fallback = str(d) if d != "" else "Empty"
    return _help_text(_FIELD_HELP[k], display.get(k, fallback))


def button(text, slot, tip=""):
    w = QPushButton(text)
    w.setToolTip(_help_text(_ACTION_HELP.get(text, tip)))
    w.clicked.connect(lambda _: slot())
    return w


def stamp(t):
    return f"{int(t)//60}:{int(t)%60:02}"


class FlashExamples(QtWidgets.QDialog):
    def __init__(self, parent, data):
        super().__init__(parent)
        import unicodedata

        def normalized(value):
            return "".join(
                ch
                for ch in unicodedata.normalize("NFKD", str(value).casefold())
                if not unicodedata.combining(ch)
            )

        self.setWindowTitle("ACE Flash — Examples")
        self.resize(880, 570)
        layout = QVBoxLayout(self)
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText("Search genre names…")
        self.search.setToolTip(
            "Search genre names only, e.g. rock or deep house. Press ↓ to browse or Enter to apply."
        )
        count = QLabel()
        layout.addWidget(row(self.search, count))
        self.results = QtWidgets.QListWidget()
        self.results.setToolTip(
            "Select an example to preview it. Double-click to use its description and lyrics."
        )
        self.results.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.results.setTextElideMode(Qt.ElideRight)
        self.results.setUniformItemSizes(True)
        layout.addWidget(self.results, 3)
        self.preview = QPlainTextEdit()
        self.preview.setToolTip(
            "Read the selected example here before replacing your own description and lyrics."
        )
        self.preview.setReadOnly(True)
        layout.addWidget(self.preview, 1)
        self.apply_btn = button(
            "Use example",
            self.accept,
            "Replace the description and lyrics with this example.",
        )
        self.apply_btn.setDefault(True)
        cancel = button("Cancel", self.reject)
        cancel.setAutoDefault(False)
        layout.addWidget(row(None, cancel, self.apply_btn))
        index = []
        self.selected = None
        for n, x in enumerate(data):
            if not isinstance(x, dict):
                continue
            caption = str(x.get("caption") or x.get("description") or "")
            style = str(x.get("style") or x.get("family") or "")
            language = str(x.get("language") or "")
            code = str(x.get("id", n))
            title = "   ·   ".join(
                filter(None, [code, style, language, " ".join(caption.split())])
            )
            index.append((normalized(style), title, n, caption))

        def select(item, *_):
            self.apply_btn.setEnabled(item is not None)
            self.selected = None if item is None else data[item.data(Qt.UserRole)]
            if self.selected is None:
                self.preview.setPlainText("No matches. Try a shorter search.")
                return
            x = self.selected
            self.preview.setPlainText(
                str(x.get("caption") or x.get("description") or "")
                + "\n\n"
                + str(x.get("lyrics") or "Instrumental")
            )

        def filter_items(query):
            terms = normalized(query).split()
            self.results.blockSignals(True)
            self.results.clear()
            for key, title, n, caption in index:
                if all(t in key for t in terms):
                    item = QtWidgets.QListWidgetItem(title)
                    item.setData(Qt.UserRole, n)
                    item.setToolTip(caption)
                    self.results.addItem(item)
            count.setText(f"{self.results.count()} / {len(index)}")
            self.results.setCurrentRow(0)
            self.results.blockSignals(False)
            select(self.results.currentItem())

        self.results.currentItemChanged.connect(select)
        self.results.itemDoubleClicked.connect(lambda *_: self.accept())
        self.search.textChanged.connect(filter_items)
        self.search.installEventFilter(self)
        filter_items("")
        self.search.setFocus()

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.KeyPress and obj is getattr(
            self, "search", None
        ):
            if event.key() in (Qt.Key_Down, Qt.Key_Up):
                step = 1 if event.key() == Qt.Key_Down else -1
                self.results.setCurrentRow(
                    max(
                        0,
                        min(self.results.count() - 1, self.results.currentRow() + step),
                    )
                )
                return True
        return super().eventFilter(obj, event)

    def accept(self):
        if self.selected is not None:
            super().accept()


# ACE Music Flash v0.2.1, acemusic/options.py and acemusic/solver.py.
# Keep the omitted-option state distinct from an explicit numeric override.
class _FlashStep:
    def stepEnabled(self):
        flags = super().stepEnabled()
        if self.value() == self.minimum() and self.flash_value > self.minimum() + self.singleStep() and not self.isReadOnly():
            flags |= QtWidgets.QAbstractSpinBox.StepEnabledFlag.StepDownEnabled
        return flags

    def stepBy(self, count):
        if self.value() == self.minimum() and count:
            self.setValue(self.flash_value + self.singleStep() * count)
        else:
            super().stepBy(count)


class _FlashFloat(_FlashStep, QDoubleSpinBox):
    pass


class _FlashInt(_FlashStep, QSpinBox):
    pass


class AceMusicWindow(QMainWindow):
    def __init__(self, parent=None, embedded=False):
        super().__init__(parent)
        self.embedded = embedded
        if embedded:
            self.setWindowFlags(Qt.WindowType.Widget)
        self.setWindowTitle("FrameVision • ACE Music V1 Flash")
        self.fields = {}
        self.defaults = {}
        self.pool = ThreadPoolExecutor(4)
        self.tasks = []
        self.live = {}
        self.token = ""
        self.fetch = False
        self._preview_reply = None
        self._preview_network = QtNetwork.QNetworkAccessManager(self)
        self._preview_network.setProxy(QtNetwork.QNetworkProxy(QtNetwork.QNetworkProxy.ProxyType.NoProxy))
        self.pcm = bytearray()
        self.sent = 0
        self.sink = None
        self.device = None
        self.origin = 0.0
        self._position_floor = 0.0
        self._audio_epoch = 0
        self._closing = False
        self._decode = None
        self._decoded_pcm = bytearray()
        self.final_loading = False
        self.playing = False
        self.local = False
        self.next_check = 0
        self.marker_stamp = None
        self.marker_data = {}
        self.notice = 0
        self.data = read_json(SETTINGS)
        self._ace_version = None
        self.recent = self.data.get("recent", {})
        self._output_genre = str(self.data.get("output_genre") or "")
        self._genre_prompt = str(self.data.get("genre_prompt") or "")
        self.last = self.data.get("last", str(OUTPUT_DIR))
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.save_settings)
        self.base = QWidget()
        self.setCentralWidget(self.base)
        layout = QVBoxLayout(self.base)
        layout.setContentsMargins(5, 5, 5, 5)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self.create_page()
        self.plan_ui()
        self.remix()
        self.edit_ui()
        self.advanced()
        self.settings_ui()
        self.player(layout)
        for label in self.findChildren(QLabel):
            parent = label.parentWidget()
            layout = parent.layout() if parent else None
            if layout is None:
                continue
            field = None
            if isinstance(layout, QFormLayout):
                r, role = layout.getWidgetPosition(label)
                if r >= 0 and role == QFormLayout.LabelRole:
                    item = layout.itemAt(r, QFormLayout.FieldRole)
                    if item:
                        field = item.widget()
            elif isinstance(layout, QtWidgets.QGridLayout):
                idx = layout.indexOf(label)
                if idx >= 0:
                    r, c, _, _ = layout.getItemPosition(idx)
                    item = layout.itemAtPosition(r, c + 1)
                    if item:
                        field = item.widget()
            elif isinstance(layout, QHBoxLayout):
                idx = layout.indexOf(label)
                if 0 <= idx < layout.count() - 1:
                    field = layout.itemAt(idx + 1).widget()
            if field and field.toolTip():
                label.setToolTip(field.toolTip())
        self.resident = QLabel()
        self.resident.setToolTip(
            "Idle means Flash is unloaded. Busy means a job is underway. Ready means the models are still in memory for the next job."
        )
        self.status = QLabel()
        self.status.setMinimumWidth(1)
        self.status.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred
        )
        self.go = button(
            "Add to Queue",
            self.submit_current,
            "Queue the current Create mode, or the selected operation on Edit & Extend.",
        )
        self.go.setToolTip("Queue Create settings, or the selected edit on Edit & Extend. Queued settings are fixed.")
        self.go.setMinimumHeight(36)
        def action_label(*_):
            remix = self.tabs.currentWidget() is self.remix_tab
            self.go.setText("Queue remix" if remix else "Add to Queue")
            self.go.setToolTip("Queue a remix using the reference and Remix settings." if remix else
                               "Queue Create settings, or the selected edit on Edit & Extend.")
        self.tabs.currentChanged.connect(action_label)
        action_label()
        self.status.setTextFormat(Qt.PlainText)
        layout.addWidget(
            row(
                self.resident,
                self.status,
                button("Output folder", self.open_output),
                self.go,
            )
        )
        self.status.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred
        )
        self.tick = QtCore.QTimer(self)
        self.tick.timeout.connect(self.poll)
        self.tick.start(120)
        snapshot = read_json(MARKER).get("preview", {})
        if snapshot.get("finished"):
            self.token = snapshot.get("token", "")
            self.remember(snapshot)
        app = QApplication.instance()
        if app:
            app.aboutToQuit.connect(self.shutdown)
        self.version_check(online=False)
        if not embedded:
            self.showMaximized()
        self.state("Ready")

    def remember(self, s):
        if s.get("error"):
            return
        if s.get("action") == "plan" and s.get("plan"):
            self.recent["plan"] = {"plan": s["plan"], "seed": s.get("seed", 42)}
        if s.get("file") and s.get("frames"):
            self.recent["song"] = {
                "file": s["file"],
                "abc_file": s.get("abc_file"),
                "session": s.get("session"),
            }
        self.timer.start(500)

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.Wheel and isinstance(
            obj, (QtWidgets.QAbstractSpinBox, QComboBox)
        ):
            event.ignore()
            return True
        return super().eventFilter(obj, event)

    def state(self, s, seconds=4):
        self.status.setText(s)
        self.status.setToolTip(
            _help_text(
                "Current activity or last message. Open Queue for full job progress."
            )
            + "\n"
            + s
        )
        self.notice = time.monotonic() + seconds

    append = state

    def async_call(self, func, callback=None, fail=None):
        if not self._closing:
            self.tasks.append((self.pool.submit(func), callback, fail))

    def page(self, name, tabs=None):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        (tabs or self.tabs).addTab(scroll, name)
        w = QWidget()
        scroll.setWidget(w)
        v = QVBoxLayout(w)
        v.setContentsMargins(8, 6, 8, 6)
        return v

    def field(self, k, d, tip, choices=None, limits=None, multi=False, flash=None):
        self.defaults[k] = d
        if choices is not None:
            w = QComboBox()
            for item in choices:
                name, val = item if isinstance(item, tuple) else (str(item), item)
                w.addItem(name, val)
            sig = w.currentIndexChanged
        elif limits:
            if flash is None:
                w = QDoubleSpinBox() if isinstance(d, float) else QSpinBox()
            else:
                w = _FlashFloat() if isinstance(d, float) else _FlashInt()
                if isinstance(w, QDoubleSpinBox):
                    w.setDecimals(3)
                w.flash_value = flash
                w.setSpecialValueText(f"{flash} (ACE)")

            w.setRange(*limits[:2])
            if len(limits) > 2:
                w.setSingleStep(limits[2])
            sig = w.valueChanged
        elif isinstance(d, bool):
            w = QCheckBox()
            sig = w.toggled
        elif multi:
            w = QPlainTextEdit()
            w.setMinimumHeight(76)
            sig = w.textChanged
        else:
            w = QLineEdit()
            sig = w.textChanged
        self.fields[k] = w
        setattr(self, k, w)
        self.put(k, self.data.get(k, d))
        w.setToolTip(_help_text(tip) if k.startswith(("ref44_", "mix44_")) else _field_tip(k, d, w))
        w.installEventFilter(self)
        sig.connect(lambda *_: self.timer.start(500))
        return w

    def put(self, k, v):
        w = self.fields[k]
        if isinstance(w, QComboBox):
            w.setCurrentIndex(max(0, w.findData(v)))
        elif isinstance(w, QCheckBox):
            w.setChecked(bool(v))
        elif isinstance(w, QPlainTextEdit):
            w.setPlainText(str(v))
        elif isinstance(w, QLineEdit):
            w.setText(str(v))
        else:
            if hasattr(w, "flash_value") and float(v) == self.defaults[k]:
                v = w.minimum()
            w.setValue(float(v) if isinstance(w, QDoubleSpinBox) else int(v))

    def val(self, k):
        w = self.fields[k]
        if isinstance(w, QComboBox):
            return w.currentData()
        if isinstance(w, QCheckBox):
            return w.isChecked()
        if isinstance(w, QPlainTextEdit):
            return w.toPlainText()
        if isinstance(w, QLineEdit):
            return w.text().strip()
        if hasattr(w, "flash_value") and w.value() == w.minimum():
            return self.defaults[k]
        return w.value()

    def values(self):
        return {k: self.val(k) for k in self.fields}

    def save_settings(self):
        try:
            write_library(
                SETTINGS,
                dict(
                    self.values(),
                    last=self.last,
                    volume=self.vol.value(),
                    recent=self.recent,
                    output_genre=self._get_output_genre(),
                    genre_prompt=self._genre_prompt if self._get_output_genre() else "",
                ),
            )
        except OSError as e:
            self.state(str(e))

    def check(self, k, d, title, tip):
        w = self.field(k, d, tip)
        w.setText(title)
        return w

    def auto(self, k, label, high, default=0):
        w = self.field(
            k, default, label + " • Auto lets Flash choose.", limits=(0, high)
        )
        w.setSpecialValueText("Auto")
        return w

    def create_page(self):
        v = self.page("Create")
        v.addWidget(
            row(
                "Description",
                None,
                button("Genres", self.open_genres),
                button("Examples", self.examples),
            )
        )
        v.addWidget(
            self.field(
                "prompt",
                "",
                "Describe style, instruments, mood and vocals.",
                multi=True,
            ),
            2,
        )
        self.prompt.setPlaceholderText(
            "Deep house, rolling bass, warm Rhodes, understated female vocal…"
        )
        v.addWidget(
            row(
                "Lyrics",
                self.check(
                    "instrumental",
                    False,
                    "Instrumental",
                    "Ignore lyrics without clearing them.",
                ),
                None,
                button("Save lyrics", self.save_current_lyrics),
                button("Saved lyrics", self.open_lyrics),
            )
        )
        v.addWidget(
            self.field("lyrics", "", "Leave empty for instrumental music.", multi=True),
            3,
        )
        self.lyrics.setPlaceholderText("[Verse]\n…\n\n[Chorus]")
        self.instrumental.toggled.connect(self.lyrics.setDisabled)
        self.lyrics.setDisabled(self.instrumental.isChecked())
        mode = self.field(
            "mode",
            "song",
            "Score + audio writes melody and chords before rendering.",
            [("Audio", "song"), ("Score + audio", "both"), ("Score only", "score")],
        )
        if "mode" not in self.data and self.data.get("score"):
            self.put("mode", "both")
        duration = self.auto("duration", "Target seconds", 600, 180)
        duration.setSuffix(" s")
        v.addWidget(
            row(
                mode,
                "Length",
                duration,
                "BPM",
                self.auto("bpm", "Beats per minute", 400),
                "Takes",
                self.field(
                    "takes",
                    1,
                    "Queue separate variations with different seeds.",
                    limits=(1, 50),
                ),
            )
        )
        v.addWidget(
            row(
                "Seed",
                self.field(
                    "seed",
                    42,
                    "Use the same settings to reproduce a take.",
                    limits=(0, 2147483647),
                ),
                self.check("random_seed", True, "Random", "Draw a new seed per take."),
                None,
                self.field("format", "flac", "Export format", ["flac", "wav", "mp3", "ogg"]),
            )
        )
        self.seed.setDisabled(self.random_seed.isChecked())
        self.random_seed.toggled.connect(self.seed.setDisabled)

        self.audio_reference_ui(v)

    def audio_reference_ui(self, layout):
        enabled = self.check("ref44_enabled", False, "Audio references  •  ACE 0.4.4+",
                             "Enable singer and style references for new audio takes. Uncheck to keep the files without using them.")
        layout.addWidget(enabled)
        panel = QWidget()
        box = QVBoxLayout(panel)
        box.setContentsMargins(8, 0, 0, 0)
        note = QLabel("Whole-song render • no streaming. Requires the audio encoder. Singer needs new lyrics, Audio mode and separated vocals.")
        note.setWordWrap(True)
        box.addWidget(note)
        for kind, title in (("voice", "Singer"), ("style", "Style")):
            key = "ref44_" + kind
            pick = self.picker(key, "", "Choose audio for the " + title.lower() + " reference.",
                               "Audio (*.wav *.mp3 *.flac *.ogg *.m4a *.aac *.opus)")
            box.addWidget(row(title, pick,
                              button("Clear", lambda k=key: self.put(k, ""), "Remove this reference.")))
            start = self.field(key+"_start", -1.0, "Start in seconds. Auto lets ACE select the passage during generation.",
                               limits=(-1, 86400, 1))
            start.setSpecialValueText("Auto")
            start.setSuffix(" s")
            start.setMinimumWidth(96)
            preview = button("Preview 20 s", lambda k=key: self.preview_passage(k),
                             "Hear the original mix at this offset. Auto previews the first 20 seconds, since ACE chooses its passage during generation.")
            auto = button("Auto", lambda k=key: self.put(k+"_start", -1), "Let ACE choose the passage.")
            def update_preview(*_, spin=start, play=preview):
                play.setText("Play first 20 s" if spin.value() < 0 else "Preview 20 s")
            start.valueChanged.connect(update_preview)
            update_preview()
            box.addWidget(row("Start", start, auto, preview, None))
        self.field("ref44_words", "", "Optional exact words sung in the singer passage. Otherwise ACE uses speech recognition.")
        self.ref44_words.setPlaceholderText("Optional singer passage lyrics • leave empty for recognition")
        box.addWidget(self.ref44_words)
        def reset_singer(*_):
            self.put("ref44_voice_start", -1)
            self.put("ref44_words", "")
        self.ref44_voice.textChanged.connect(reset_singer)
        self.ref44_style.textChanged.connect(lambda *_: self.put("ref44_style_start", -1))
        self.ref44_words.setEnabled(bool(self.val("ref44_voice")))
        self.ref44_voice.textChanged.connect(lambda text: self.ref44_words.setEnabled(bool(text.strip())))
        box.addWidget(row("Style conditioning", self.field("ref44_slot", "slot",
            "Slot is the default. Turn uses earlier context. Both may cause Flash to skip some lyrics.",
            [("Slot", "slot"), ("Turn", "turn"), ("Both", "both")]), None))
        layout.addWidget(panel)
        enabled.toggled.connect(panel.setVisible)
        panel.setVisible(enabled.isChecked())

    def preview_passage(self, key):
        try:
            path = project_path(self.val(key))
            source_stamp(path)
            if not M:
                raise ValueError("Qt audio playback unavailable.")
            if self.live and not self.live.get("finished"):
                raise ValueError("Finish the live song preview first.")
            self.final_audio(str(path), 0, True, passage=max(0., self.val(key+"_start")))
        except (ValueError, OSError) as exc:
            self.state(str(exc), 8)

    def reference_options(self, v, mode, opts):
        if mode == "score":
            raise ValueError("Audio references require audio output. Disable references to write only a score.")
        refs = {}
        for role in ("voice", "style"):
            key = "ref44_" + role
            if not v[key]:
                continue
            path, data = self.ref(v[key])
            refs[role] = dict(path=str(path), session=data.get("session"),
                              stamp=source_stamp(path), start=v[key+"_start"])
        if not refs:
            raise ValueError("Select a singer or style file, or turn off Audio references.")
        if "voice" in refs:
            if mode != "song" or not opts["lyrics"].strip():
                raise ValueError("Singer requires Audio mode and new song lyrics. Turn off Instrumental.")
            words = v["ref44_words"].strip()
            if words:
                if refs["voice"]["start"] < 0:
                    raise ValueError("Set the singer start time for your passage lyrics, or clear them to use Auto.")
                refs["voice"]["words"] = words
        if "style" in refs:
            opts.update(style_slot=v["ref44_slot"] != "turn", style_turn=v["ref44_slot"] != "slot")
        opts["streaming"] = False
        return refs

    def plan_ui(self):
        v = self.page("Song plan")
        f = QFormLayout()
        v.addLayout(f)
        f.addRow(
            "Key",
            self.field("keyscale", "", "Example: F# minor. Empty uses the model plan."),
        )
        self.keyscale.setPlaceholderText("Auto")
        f.addRow(
            "Beats per bar",
            self.auto("timesignature", "Beats per bar, e.g. 4 for 4/4", 16),
        )
        f.addRow(
            "Vocal language",
            self.field("language", "", "One language code such as en, nl or fr."),
        )
        self.language.setPlaceholderText("Auto")
        f.addRow(
            "Maximum seconds",
            self.auto(
                "max_duration", "Hard upper limit, including automatic songs", 600
            ),
        )
        v.addWidget(
            row(
                button(
                    "Preview plan",
                    lambda: self.submit("plan"),
                    "Create a plan without rendering audio. Load the result when ready.",
                ),
                button("Load last plan", self.load_plan),
                None,
            )
        )
        v.addWidget(
            self.field(
                "plan_caption",
                "",
                "Replace the generated description. Clear to let Flash write it.",
                multi=True,
            ),
            1,
        )
        self.plan_caption.setPlaceholderText("Optional plan description")
        v.addWidget(
            self.check(
                "plan_caption_prompt",
                False,
                "Use edited description for all later stages",
                "Use this description for the score and music stages too.",
            )
        )
        v.addWidget(
            row(
                button("Import inputs", self.import_input),
                button("Export inputs", self.export_input),
                button(
                    "Clear overrides",
                    lambda: self.reset(
                        "bpm keyscale timesignature language max_duration plan_caption plan_caption_prompt".split()
                    ),
                ),
            )
        )

    def picker(self, k, d, tip, kind="folder"):
        field = self.field(k, d, tip)
        browse = button("…", lambda: self.pick(k, kind), tip)
        browse.setToolTip(
            ("Choose a folder." if kind == "folder" else "Choose a file.")
            + "\n"
            + field.toolTip()
        )
        picker = row(field, browse)
        picker.setToolTip(field.toolTip())
        return picker

    def pick(self, k, kind):
        q = QFileDialog
        p = (
            q.getExistingDirectory(self, "Select directory", self.last)
            if kind == "folder"
            else q.getOpenFileName(self, "Select file", self.last, kind)[0]
        )
        if p:
            self.last = str(Path(p).parent)
            try:
                p = str(Path(p).relative_to(ROOT))
            except ValueError:
                pass
            self.put(k, p)

    def remix_controls(self, layout):
        group = QtWidgets.QGroupBox("Remix  •  ACE 0.4.4+")
        box = QVBoxLayout(group)
        style = self.field("mix44_prompt", "", "Describe the new arrangement. Leave empty to use Create.")
        style.setPlaceholderText("New style • empty uses the Create description")
        box.addWidget(style)
        tempo = self.field("mix44_tempo", "original", "Use the source tempo, enter BPM or multiply the original speed.",
                           [("Original tempo","original"),("Custom BPM","bpm"),("Speed","speed")])
        bpm = self.field("mix44_bpm", 124, "Target tempo in beats per minute.", limits=(30,300))
        bpm.setSuffix(" BPM")
        speed = self.field("mix44_speed", 1.0, "Multiplier relative to original tempo.", limits=(.5,2.,.05))
        speed.setSuffix(" ×")
        chords = self.check("mix44_chords", True, "Keep chords", "Uncheck for melody only. Flash will choose new chords.")
        box.addWidget(row(tempo,bpm,speed,chords,None))
        words = self.field("mix44_vocals", "original", "Original uses the saved song lyrics. For an outside recording, enter replacement lyrics or select Instrumental.",
                           [("Original lyrics","original"),("Replace lyrics","replace"),("Instrumental","instrumental")])
        box.addWidget(row(words, None, button("Queue remix",lambda: self.submit("remix"),
                            "Use the reference above. Songs without scores need SheetSage2.")))
        lyrics = self.field("mix44_lyrics", "", "Full replacement lyrics for this remix.", multi=True)
        lyrics.setPlaceholderText("Replacement lyrics for this remix")
        lyrics.setMaximumHeight(130)
        box.addWidget(lyrics)
        note = QLabel("Uses Reference above. Unscored audio needs SheetSage2. Original lyrics require a song with saved words.")
        note.setWordWrap(True)
        box.addWidget(note)
        def sync(*_):
            bpm.setVisible(tempo.currentData()=="bpm")
            speed.setVisible(tempo.currentData()=="speed")
            lyrics.setVisible(words.currentData()=="replace")
        tempo.currentIndexChanged.connect(sync)
        words.currentIndexChanged.connect(sync)
        sync()
        layout.addWidget(group)

    def remix_options(self, v, opts, args, data):
        if Path(args["reference"]).suffix.lower() == ".json" and not args.get("source"):
            raise ValueError("Select the source audio or a JSON with a saved session.")
        for key in ("bpm","duration","max_duration","plan_caption","plan_caption_prompt","keyscale","timesignature","language"):
            opts.pop(key, None)
        opts.update(abc=True, score_chords=v["mix44_chords"])
        if v["mix44_tempo"] in ("bpm","speed"):
            opts["score_"+v["mix44_tempo"]] = v["mix44_"+v["mix44_tempo"]]
        vocal_mode = v["mix44_vocals"]
        args["remix_vocals"] = vocal_mode
        opts["lyrics"] = ""
        if vocal_mode == "instrumental":
            opts["score_instrumental"] = True
        elif vocal_mode == "replace":
            opts["lyrics"] = v["mix44_lyrics"].strip()
            if not opts["lyrics"]:
                raise ValueError("Enter replacement lyrics or choose Instrumental.")
        else:
            opts["lyrics"] = (data.get("options") or {}).get("lyrics") or data.get("lyrics") or ""
            if not opts["lyrics"] and not args.get("source") and Path(args["reference"]).suffix.lower()==".abc":
                raise ValueError("Select Replace lyrics or Instrumental for an ABC score without lyrics.")

    def remix(self):
        v = self.page("Remix & score")
        self.remix_tab = self.tabs.widget(self.tabs.count()-1)
        v.addWidget(
            row(
                "Reference",
                self.picker(
                    "reference",
                    "",
                    "Choose audio, an ABC score or a FrameVision song JSON.",
                    "Songs (*.json *.abc *.wav *.mp3 *.flac *.ogg *.m4a)",
                ),
            )
        )
        v.addWidget(
            row(
                button("Latest song", self.latest),
                button("Play file", self.play_reference),
                button(
                    "Retake from",
                    lambda: self.submit("retake"),
                    "Requires a Flash session saved in the ACE library. Keeps the original.",
                ),
                self.field(
                    "cut",
                    30.0,
                    "Keep this many seconds. Set to a position before the end.",
                    limits=(0, 600, 0.5),
                ),
                button("Use playhead", lambda: self.put("cut", self.position())),
            )
        )
        self.remix_controls(v)
        v.addWidget(
            row(
                "Octaves",
                self.field(
                    "score_octaves", 0, "Move the vocal register.", limits=(-2, 2)
                ),
                "Semitones",
                self.field(
                    "score_semitones",
                    0,
                    "Transpose the entire score.",
                    limits=(-12, 12),
                ),
                button(
                    "Make cover",
                    lambda: self.submit("cover"),
                    "Use Create description and lyrics. Unscored recordings require SheetSage2.",
                ),
            )
        )
        v.addWidget(
            row(
                "ABC score",
                None,
                button("Open", self.open_abc),
                button("Save", self.save_abc),
                button("Render score", lambda: self.submit("abc")),
            )
        )
        v.addWidget(
            self.field(
                "abc_text", "", "Edit notes and chords in ABC notation.", multi=True
            ),
            1,
        )
        v.addWidget(
            row(
                button("Export MIDI", lambda: self.convert("mid")),
                button("Export MusicXML", lambda: self.convert("xml")),
                button(
                    "Piano roll & library ↗",
                    self.web,
                    "Open the official local ACE editor. Load models first.",
                ),
            )
        )

    def edit_ui(self):
        v = self.page("Edit & Extend")
        self.edit_tab = self.tabs.widget(self.tabs.count() - 1)
        self._edit_snapshot = None
        self._edit_request = 0
        self.edit_summary = QLabel("Choose a completed recording, then load its waveform.")
        self.edit_summary.setTextFormat(Qt.PlainText)
        self.edit_summary.setWordWrap(True)
        v.addWidget(row("Source", self.picker("edit_reference", "", "Choose the original audio file.",
            "Audio (*.wav *.flac *.mp3 *.ogg *.m4a *.opus *.aac)")))
        self.edit_listen_button = button("Listen to source", self.edit_listen)
        v.addWidget(row(button("Latest ACE song", self.edit_latest),
                        button("Load waveform", self.edit_load),
                        self.edit_listen_button, None))
        v.addWidget(self.edit_summary)
        self.edit_wave = EditWave()
        self.edit_wave.setToolTip("Drag across the waveform to select the edit region. Click to set the start.")
        v.addWidget(self.edit_wave)
        f = QFormLayout()
        self.edit_form = f
        v.addLayout(f)
        f.addRow("Operation", self.field("edit_operation", "extend", "", [
            ("Extend at end", "extend"), ("Regenerate section / change lyrics", "replace"),
            ("Insert music", "insert"), ("Remove section", "remove"),
            ("Retake from position", "retake"), ("Re-render whole song", "rerender")]))
        self.edit_selection_row = row(
            "Start", self.field("edit_start", 10.0, "", limits=(0, 600, 0.08)),
            "End", self.field("edit_end", 20.0, "", limits=(0, 600, 0.08)))
        f.addRow("Selection (seconds)", self.edit_selection_row)
        f.addRow("Target total (seconds)", self.field("edit_target_duration", 240.0, "", limits=(0.08, 600, 1)))
        self.edit_added = QLabel("Load a source to calculate the extension.")
        self.edit_added.setWordWrap(True)
        f.addRow(self.edit_added)
        f.addRow("Extra seconds", self.field("edit_length", 30.0, "", limits=(0.08, 600, 1)))
        f.addRow("Variation strength", self.field("edit_strength", 0.35, "", limits=(0.01, 1.0, 0.05)))
        f.addRow("Next lyric line", self.field("edit_next_line", -1, "", limits=(-1, 10000)))
        self.edit_next_line.setSpecialValueText("Auto")
        self.edit_filter_override = self.check("edit_filter_override", False, "Override Hissyfilter",
            "Use the strength from Advanced. Otherwise retain the source's filter setting.")
        v.addWidget(self.edit_filter_override)
        v.addWidget(self.field("edit_caption", "", "", multi=True))
        self.edit_caption.setPlaceholderText("Optional new description for the regenerated music; blank keeps the original.")
        v.addWidget(row(self.check("edit_change_lyrics", False, "Change lyrics", ""),
                        None, button("Load source lyrics", self.edit_saved_lyrics),
                        button("Copy Create lyrics", self.edit_copy_lyrics)))
        v.addWidget(self.field("edit_lyrics", "", "", multi=True))
        self.edit_lyrics.setPlaceholderText("Enter the WHOLE song's revised lyrics, not only the replacement line.")
        self.edit_import = self.check("edit_import", False, "Import as audio (requires optional encoder)",
            "Use for non-ACE recordings or when an older ACE session is missing.")
        v.addWidget(self.edit_import)
        self.edit_original_group = QGroupBox("Original recording — required for imported audio")
        group = QVBoxLayout(self.edit_original_group)
        group.addWidget(self.field("edit_source_caption", "", "", multi=True))
        self.edit_source_caption.setPlaceholderText("Describe the original recording: style, instruments, vocals…")
        group.addWidget(self.field("edit_source_lyrics", "", "", multi=True))
        self.edit_source_lyrics.setPlaceholderText("Original full lyrics, if known (leave empty for instrumental).")
        group.addWidget(button("Copy Create text as original", self.edit_copy_source))
        v.addWidget(self.edit_original_group)
        v.addWidget(button("Install audio encoder & Hissyfilter", self.install_encoder))
        self.edit_hint = QLabel()
        self.edit_hint.setWordWrap(True)
        v.addWidget(self.edit_hint)
        v.addStretch(1)
        self.edit_reference.textChanged.connect(self.edit_invalidate)
        for w in (self.edit_start, self.edit_end, self.edit_length, self.edit_strength, self.edit_target_duration):
            w.valueChanged.connect(self.edit_refresh)
        self.edit_next_line.valueChanged.connect(self.edit_refresh)
        self.edit_operation.currentIndexChanged.connect(self.edit_refresh)
        self.edit_import.toggled.connect(self.edit_refresh)
        self.edit_change_lyrics.toggled.connect(self.edit_refresh)
        self.edit_wave.selection.connect(self.edit_select)
        self.edit_refresh()

    def edit_copy_lyrics(self):
        self.put("edit_lyrics", self.val("lyrics"))
        self.put("edit_change_lyrics", True)

    def edit_saved_lyrics(self):
        snapshot = self._edit_snapshot
        if not snapshot:
            self.state("Load the source waveform first.")
            return
        d = read_json(Path(snapshot["path"]).with_suffix(".json"))
        if not isinstance(d.get("resolved"), dict):
            d["resolved"] = d.get("options") or {}
        # Prefer actual source session data rather than the Create field,
        # particularly for an edited take whose original inputs may differ.
        if snapshot.get("session") and not self.val("edit_import"):
            ticket = self._edit_request
            def load():
                from urllib.parse import quote
                base = service_url()
                obj = preview_get(base, "sessions/" + quote(str(snapshot["session"]), safe=""))
                opts = obj.get("options") or {}
                if "lyrics" not in opts:
                    raise ValueError("Source session has no lyrics.")
                return opts["lyrics"]
            def done(lyrics):
                if ticket == self._edit_request:
                    self.put("edit_lyrics", lyrics or "")
                    self.put("edit_change_lyrics", True)
            def failed(exc):
                if ticket != self._edit_request:
                    return
                if "lyrics" in d["resolved"] and not d.get("edit"):
                    done(d["resolved"]["lyrics"])
                else:
                    self.state("Load ACE models first, or enter the original lyrics manually.", 10)
            self.async_call(load, done, failed)
        elif self.val("edit_source_lyrics").strip():
            self.put("edit_lyrics", self.val("edit_source_lyrics"))
            self.put("edit_change_lyrics", True)
        elif "lyrics" in d["resolved"] and not d.get("edit"):
            self.put("edit_lyrics", d["resolved"]["lyrics"] or "")
            self.put("edit_change_lyrics", True)
        else:
            self.state("No saved source lyrics; enter them manually.", 10)

    def edit_copy_source(self):
        self.put("edit_source_caption", self.val("prompt"))
        self.put("edit_source_lyrics", "" if self.val("instrumental") else self.val("lyrics"))

    def edit_latest(self):
        source = self.recent.get("song", {}).get("file")
        if not source:
            self.state("No recent ACE song. Browse to an audio file.")
            return
        self.put("edit_reference", source)
        self.edit_load()

    def edit_invalidate(self, *_):
        self._edit_request += 1
        self._edit_snapshot = None
        self.edit_wave.set_data([], 0)
        self.edit_summary.setText("Load the waveform to check this source.")
        self.edit_refresh()

    def edit_select(self, start, end):
        if self.val("edit_operation") in ("extend", "rerender"):
            self.edit_refresh()
            return
        self.put("edit_start", start)
        if end - start >= 0.08:
            self.put("edit_end", end)
        self.edit_refresh()

    def edit_row_visible(self, widget, visible):
        # setRowVisible is available on recent Qt 6. Keep the older fallback.
        if hasattr(self.edit_form, "setRowVisible"):
            self.edit_form.setRowVisible(widget, visible)
        else:
            widget.setVisible(visible)
            label = self.edit_form.labelForField(widget)
            if label is not None:
                label.setVisible(visible)

    def edit_refresh(self, *_):
        op = self.val("edit_operation")
        snapshot = self._edit_snapshot or {}
        uses_selection = op in ("replace", "insert", "remove", "retake")
        self.edit_start.setEnabled(uses_selection)
        self.edit_end.setEnabled(op in ("replace", "remove"))
        self.edit_listen_button.setText("Listen from selection" if uses_selection else "Listen to source")
        for widget, visible in (
                (self.edit_selection_row, uses_selection),
                (self.edit_target_duration, op == "extend"),
                (self.edit_added, op == "extend"),
                (self.edit_length, op == "insert"),
                (self.edit_strength, op == "rerender"),
                (self.edit_next_line, op in ("replace", "insert"))):
            self.edit_row_visible(widget, visible)
        can_text = op not in ("remove", "rerender")
        self.edit_caption.setEnabled(can_text)
        self.edit_change_lyrics.setEnabled(can_text)
        self.edit_lyrics.setEnabled(can_text and self.val("edit_change_lyrics"))
        self.edit_original_group.setVisible(self.val("edit_import") or not snapshot.get("session"))
        start, end = self.val("edit_start"), self.val("edit_end")
        sec = snapshot.get("duration", 0)
        if op == "extend":
            start = end = sec
        elif op == "insert":
            end = start
        elif op == "retake":
            end = sec
        elif op == "rerender":
            start, end = 0, sec
        self.edit_wave.set_selection(start, end)
        hints = {
            "extend": "Append music to the end of the original. Total song limit: 600 seconds.",
            "replace": "Regenerate the selected region at its original length. Use complete revised lyrics for a lyric change.",
            "insert": "Insert extra music at Start, retaining the rest. Total limit: 600 seconds.",
            "remove": "Cut the selected region and join the remaining parts.",
            "retake": "Keep the prefix and let Flash regenerate the rest; resulting length can vary.",
            "rerender": "Render the music tokens again. Smaller strength stays closer to the original.",
        }
        if op == "extend":
            target = self.val("edit_target_duration")
            def fmt(seconds):
                return f"{seconds:.2f}".rstrip("0").rstrip(".")
            if not sec:
                self.edit_added.setText("Load a source to calculate the extension.")
            elif target < sec + 0.08:
                self.edit_added.setText(f"Original: {fmt(sec)} seconds — target must be longer.")
            else:
                self.edit_added.setText(f"Original: {fmt(sec)} seconds  +  {fmt(target-sec)} seconds added")
            hints[op] = "ACE continues toward the target total duration and may finish earlier."
        self.edit_hint.setText(hints[op] + " A new output file is always created. Source files are not overwritten.")

    def edit_load(self):
        self.edit_invalidate()
        ticket = self._edit_request
        try:
            p = project_path(self.val("edit_reference")).resolve()
            original_stamp = source_stamp(p)
        except Exception as exc:
            self.state(str(exc), 10)
            return
        self.edit_summary.setText("Reading source waveform…")
        def load():
            ffmpeg = next((str(x) for x in (ROOT / "presets/bin/ffmpeg.exe",
                ROOT / "presets/bin/ffmpeg", ROOT / "bin/ffmpeg.exe") if x.is_file()), None) or shutil.which("ffmpeg")
            if not ffmpeg:
                raise RuntimeError("FFmpeg not found.")
            r = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", str(p),
                "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "4000", "-t", "601",
                "-f", "s16le", "pipe:1"], capture_output=True, timeout=120,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if r.returncode or not r.stdout:
                raise RuntimeError("Cannot decode source: " + r.stderr.decode(errors="replace")[-350:])
            samples = memoryview(r.stdout[:len(r.stdout)//2*2]).cast("h")
            duration = len(samples) / 4000
            if not 0.08 <= duration <= 600.001:
                raise ValueError("ACE edits require audio between 0.08 and 600 seconds.")
            if source_stamp(p) != original_stamp:
                raise ValueError("Source changed during reading.")
            step = max(1, (len(samples) + 999)//1000)
            peaks = [max(abs(n) for n in samples[i:i+step])/32768
                     for i in range(0, len(samples), step)]
            # Exact path or explicit metadata; never guess from an ordinary basename.
            records = read_json(SAVE_DIR / "ace_music_exports.json")
            entry = records.get(os.path.normcase(os.path.abspath(p))) or {}
            sidecar = read_json(p.with_suffix(".json"))
            if not isinstance(entry, dict):
                entry = {}
            sid = entry.get("session") or sidecar.get("session")
            if not sid:
                # Legacy FrameVision exports explicitly store the ACE session ID
                # in their filename. Only accept the actual 32-hex ID format.
                match = re.search(r"_sid-([0-9a-f]{32})$", p.stem, re.IGNORECASE)
                if match:
                    sid = match.group(1).lower()
            genre = entry.get("output_genre") or sidecar.get("output_genre") or ""
            return dict(path=str(p), stamp=original_stamp, duration=duration,
                        peaks=peaks, session=sid, genre=genre)
        def done(snapshot):
            if ticket != self._edit_request:
                return
            self._edit_snapshot = snapshot
            self.edit_wave.set_data(snapshot["peaks"], snapshot["duration"])
            limit = min(600, snapshot["duration"])
            self.edit_start.setMaximum(limit)
            self.edit_end.setMaximum(limit)
            self.edit_summary.setText(f"{Path(snapshot['path']).name} · {snapshot['duration']:.2f} s · "
                + ("ACE session linked" if snapshot["session"] else "Needs audio encoder"))
            self.edit_refresh()
        def failed(exc):
            if ticket == self._edit_request:
                self.edit_summary.setText(str(exc))
        self.async_call(load, done, failed)

    def edit_listen(self):
        if self.live and not self.live.get("finished"):
            self.state("Wait for the current ACE preview to finish before auditioning a source.")
            return
        snapshot = self._edit_snapshot
        if not snapshot:
            self.state("Load the source waveform first.")
            return
        start = 0 if self.val("edit_operation") in ("extend", "rerender") else self.val("edit_start")
        self.final_audio(snapshot["path"], min(snapshot["duration"], start), True)

    def install_encoder(self):
        if QMessageBox.question(self, "Optional ACE models",
            "Download the audio encoder, tokenizer and Hissyfilter into your ACE model folder? "
            "These weights are for research, learning and personal use only. Setup may download several GB, "
            "including the BF16 language model if missing. The queue will install them safely after earlier jobs.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self.submit("setup_encoder")

    def submit_current(self):
        if self.tabs.currentWidget() is self.remix_tab:
            self.submit("remix")
        else:
            self.submit("edit" if self.tabs.currentWidget() is self.edit_tab else self.mode.currentData())

    def edit_args(self, v, seed):
        snapshot = self._edit_snapshot
        if not snapshot or source_stamp(snapshot["path"]) != snapshot["stamp"]:
            raise ValueError("Load the current source waveform before queueing.")
        if str(project_path(v["edit_reference"]).resolve()) != snapshot["path"]:
            raise ValueError("Source selection changed. Reload the waveform.")
        sid = None if v["edit_import"] else snapshot.get("session")
        if not sid and not v["edit_source_caption"].strip():
            raise ValueError("Enter the original recording description in the import section.")
        edit = dict(operation=v["edit_operation"], start=v["edit_start"], end=v["edit_end"],
                    length=v["edit_length"], strength=v["edit_strength"], next_line=v["edit_next_line"],
                    caption=v["edit_caption"], change_lyrics=v["edit_change_lyrics"],
                    lyrics=v["edit_lyrics"], source_caption=v["edit_source_caption"],
                    source_lyrics=v["edit_source_lyrics"], filter_override=v["edit_filter_override"],
                    hissyfilter=v["hissyfilter"], duration=snapshot["duration"],
                    stamp=snapshot["stamp"])
        if edit["operation"] == "extend":
            edit.update(extend_mode="target", target_duration=v["edit_target_duration"])
        edit_body(edit, seed, snapshot["duration"])
        return dict(edit=edit, source=sid, reference=snapshot["path"],
                    output_genre=snapshot["genre"], keep_warm=v["keep_warm"])

    def advanced(self):
        v = self.page("Advanced")
        f = QFormLayout()
        v.addLayout(f)
        f.addRow(
            "Parallel takes",
            self.field(
                "parallel",
                1,
                "Group up to four takes in one queue job. Requires streamed loading and sufficient GPU memory. Preview follows one session at a time.",
                limits=(1, 4),
            ),
        )
        f.addRow(
            "Audio rendering",
            self.field(
                "streaming",
                True,
                "Whole song delays audio until all tokens are ready.",
                [("Streaming", True), ("Whole song", False)],
            ),
        )
        f.addRow(
            "Solver",
            self.field(
                "sampler",
                "",
                "Use the engine default unless experimenting.",
                [("Midpoint (ACE)", ""), ("Midpoint", "midpoint"), ("AB3", "ab3"),
                 ("Euler", "euler"), ("Euler16", "euler16"), ("Euler50", "euler50")],
            ),
        )
        f.addRow("Hissyfilter", self.field("hissyfilter", 0.0, "", limits=(0.0, 1.0, 0.05)))
        self.hissyfilter.setSpecialValueText("Off")
        f.addRow("Steps", self.field("steps", 0, "", limits=(0, 100), flash=16))
        steps_label = f.labelForField(self.steps)

        def update_steps():
            solver = self.val("sampler") or "midpoint"
            n = {"ab3": 15, "euler50": 50}.get(solver, 16)
            self.steps.flash_value = n
            self.steps.setSpecialValueText(f"{n} (Auto)")
            tip = _help_text(_FIELD_HELP["steps"], f"{n} steps with {self.sampler.currentText()}")
            self.steps.setToolTip(tip)
            steps_label.setToolTip(tip)

        self.sampler.currentIndexChanged.connect(update_steps)
        update_steps()
        f.addRow("Guidance", self.field("cfg_scale", -1.0, "", limits=(0.999, 20, 0.1), flash=1.0))
        f.addRow("Recompute tail", self.field("redo", -1, "", [
            ("16 frames (ACE)", -1), ("12 frames", 12), ("16 frames", 16), ("32 frames", 32)]))
        f.addRow("Bars per update", self.field("score_batch", -1, "", [
            ("4 bars (ACE)", -1), ("4 bars", 4), ("8 bars", 8)]))
        v.addWidget(
            row(
                "Sampling",
                None,
                button("Reset advanced", lambda: self.reset(self.advkeys)),
            )
        )
        self.advkeys = [
            "parallel",
            "streaming",
            "sampler",
            "steps",
            "cfg_scale",
            "redo",
            "score_batch",
            "hissyfilter",
        ]
        t = QTabWidget()
        v.addWidget(t)
        for stage, label in [("plan", "Plan"), ("abc", "Score"), ("music", "Music")]:
            page = QWidget()
            t.addTab(page, label)
            grid = QtWidgets.QGridLayout(page)
            # Reserve one representable value below each legal range for inheritance.
            for i, (k, title, low, high, step) in enumerate([
                ("temperature", "Temperature", 0.05, 2, 0.05),
                ("top_k", "Top K", 1, 1000, 1),
                ("top_p", "Top P", 0.01, 1, 0.01),
                ("penalty", "Repeat penalty", 1.0, 2, 0.005),
                ("window", "Window", 0, 100, 1),
            ]):
                key = stage + "_" + k
                self.advkeys.append(key)
                value = _SAMPLE_HELP[k][1][("plan", "abc", "music").index(stage)]
                fl = isinstance(value, float)
                minimum = low - (0.001 if fl else 1)
                w = self.field(key, -1.0 if fl else -1, "",
                               limits=(minimum, high, step), flash=value)
                grid.addWidget(QLabel(title), i // 2, 2 * (i % 2))
                grid.addWidget(w, i // 2, 2 * (i % 2) + 1)
        v.addStretch()

    def settings_ui(self):
        t = QTabWidget()
        self.tabs.addTab(t, "Settings")
        v = self.page("General", t)
        self.version = QLabel("Checking installed ACE…")
        self.version.setTextFormat(Qt.PlainText)
        self.version.setToolTip("Installed ACE command-line version.")
        self.latest_version = QLabel("Updates not checked")
        self.latest_version.setTextFormat(Qt.PlainText)
        self.latest_version.setWordWrap(True)
        self.latest_version.setToolTip("Click Check for updates to check the official ACE Music GitHub repository. No automatic online check.")
        self.check_update_btn = button("Check for updates", self.version_check)
        self.install_btn = button("Install / update", self.install)
        v.addWidget(row(self.version, None, self.check_update_btn))
        v.addWidget(row(self.latest_version, None, self.install_btn))
        f = QFormLayout()
        v.addLayout(f)
        f.addRow(
            "Output",
            self.picker(
                "output",
                "output/audio/ace_music",
                "Folder for exported songs and settings",
            ),
        )
        f.addRow(
            "Models",
            self.picker(
                "models",
                "models/ace_music_v1_flash",
                "Root containing the Flash checkpoints",
            ),
        )
        v.addWidget(
            self.check(
                "keep_warm",
                True,
                "Keep models warm",
                "Release when the next engine needs VRAM.",
            )
        )
        f.addRow("Idle unload (minutes)", self.field("keep_warm_idle_minutes", 5, "", limits=(0, 1440)))
        self.keep_warm_idle_minutes.setSpecialValueText("Disabled")
        v.addWidget(
            self.check(
                "save_metadata",
                False,
                "Save JSON beside each song",
                "Optional copy of the generation settings, plan, seed and ACE session.",
            )
        )
        v.addWidget(
            self.check(
                "autoplay",
                False,
                "Play previews automatically",
                "Starts playback when the first samples arrive.",
            )
        )
        v.addWidget(
            row(
                button("Queue model load", lambda: self.submit("load")),
                button("Queue unload", self.unload),
                button(
                    "Benchmark",
                    lambda: self.submit("benchmark"),
                    "Run the official profile and save a Markdown report.",
                ),
            )
        )
        v.addWidget(
            row(
                button("ACE library ↗", self.web),
                button("Service details", self.details),
                button("Open logs", lambda: self.open_dir(LOG_DIR)),
            )
        )
        v.addStretch()
        v = self.page("Checkpoints", t)
        f = QFormLayout()
        v.addLayout(f)
        self.enginekeys = [
            "models",
            "target",
            "dit",
            "decoder",
            "drafter",
            "lora",
            "scale",
            "dit_lora",
            "dit_lora_scale",
            "precision",
            "depth",
            "staged",
            "low_vram",
            "decoder_half",
            "split_vocab",
        ]
        for k, n in [
            ("target", "Language model"),
            ("dit", "DiT"),
            ("decoder", "Decoder"),
            ("drafter", "Drafter"),
        ]:
            f.addRow(
                n,
                self.picker(
                    k,
                    "",
                    "Optional checkpoint directory. Clear to use automatic selection.",
                ),
            )
            self.fields[k].setPlaceholderText("Auto")
        f.addRow(
            "Flash LM LoRA",
            self.picker(
                "lora",
                "",
                "Select a compatible Flash LM adapter.",
                "LoRA (*.safetensors)",
            ),
        )
        f.addRow(
            "LoRA strength",
            self.field("scale", 1.0, "Adapter weight", limits=(0, 3, 0.05)),
        )
        f.addRow("Flash DiT LoRA", self.picker("dit_lora", "",
                 "Select compatible Flash DiT LoRA weights.", "LoRA (*.safetensors)"))
        f.addRow("DiT LoRA strength", self.field("dit_lora_scale", 1.0, "", limits=(0, 3, 0.05)))
        v.addWidget(
            button("Reset checkpoints", lambda: self.reset(self.enginekeys[1:9]))
        )
        v.addStretch()
        v = self.page("Performance", t)
        f = QFormLayout()
        v.addLayout(f)
        f.addRow(
            "LM precision",
            self.field(
                "precision",
                "",
                "Requires installed weights. A custom LM path takes precedence.",
                [("Auto", ""), "int4", "int8", "bf16", "fp8", "mxfp8"],
            ),
        )
        f.addRow(
            "Loop depth",
            self.field(
                "depth",
                0,
                "Extra recurrent passes increase computation.",
                [("2 passes (ACE)", 0), ("1 pass", 1), ("2 passes", 2), ("3 passes", 3)],
            ),
        )
        for k, n in [
            ("decoder_half", "Half precision decoder"),
            ("low_vram", "Low VRAM"),
            ("split_vocab", "Split vocabulary"),
        ]:
            f.addRow(
                n,
                self.field(
                    k,
                    "",
                    n + " • Applied at service startup.",
                    [("Auto", ""), ("On", "1"), ("Off", "0")],
                ),
            )
        v.addWidget(
            self.check(
                "staged",
                False,
                "Force staged loading",
                "Saves VRAM by delaying audio until music tokens are complete.",
            )
        )
        v.addWidget(
            button("Reset performance", lambda: self.reset(self.enginekeys[9:]))
        )
        v.addStretch()
        v = self.page("Extras", t)
        v.addWidget(button("Install audio encoder & Hissyfilter", self.install_encoder))
        v.addWidget(
            button(
                "Install SheetSage2",
                self.sheets,
                "Optional transcription models and separate ACE-managed environment. Stop the worker first.",
            )
        )
        for k, n in [("abc2midi", "abc2midi"), ("abc2xml", "abc2xml")]:
            v.addWidget(
                row(
                    n,
                    self.picker(
                        k,
                        "",
                        "Optional converter executable. Empty uses PATH.",
                        "Programs (*.exe)",
                    ),
                )
            )
        v.addStretch()

    def reset(self, keys):
        for k in keys:
            self.put(k, self.defaults[k])

    def _flash_preset_mgr_load(self, path):
        return read_library(
            path,
            LEGACY_PRESETS / "presetmanager.json",
            flash_genres,
            flash_genres(DEFAULT_GENRES),
        )

    def _flash_preset_mgr_save(self, path, data):
        write_library(path, flash_genres(data))

    def _flash_lyrics_load(self, path):
        return read_library(
            path,
            LEGACY_PRESETS / "lyrics.json",
            flash_lyrics,
            {"version": 1, "lyrics": {}},
        )

    def _flash_lyrics_save(self, path, data):
        write_library(path, flash_lyrics(data))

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
            if (
                name in data["lyrics"]
                and QMessageBox.question(
                    self, "Overwrite lyrics?", f"Replace '{name}'?"
                )
                != QMessageBox.Yes
            ):
                return
            data["lyrics"][name] = self.lyrics.toPlainText()
            self._flash_lyrics_save(FLASH_LYRICS, data)
            self.append(f"Saved lyrics: {name}")
        except Exception as exc:
            QMessageBox.warning(self, "Lyrics library", str(exc))

    def _set_output_genre(self, genre):
        self._output_genre = str(genre or "").strip()
        self._genre_prompt = self.val("prompt").strip() if self._output_genre else ""
        self.timer.start(500)

    def _get_output_genre(self):
        # A manually replaced description must not inherit a stale genre name.
        if self.val("prompt").strip() == self._genre_prompt:
            return self._output_genre
        return ""

    def _flash_current_preset_payload(self):
        return dict(
            prompt=self.val("prompt"),
            instrumental=self.val("instrumental"),
            duration=self.val("duration"),
            musical={
                k: self.val(k)
                for k in ("bpm", "keyscale", "language", "timesignature", "duration")
            },
        )

    def _flash_apply_preset_payload(self, p):
        for k in ("prompt", "instrumental", "duration"):
            if k in p:
                self.put(k, p[k])
        for k in ("bpm", "keyscale", "language", "timesignature", "duration"):
            if k in p.get("musical", {}):
                self.put(k, p["musical"][k])
        self.save_settings()

    def version_check(self, online=True):
        if not self.check_update_btn.isEnabled():
            return
        self.check_update_btn.setEnabled(False)
        if online:
            self.latest_version.setText("Checking official release…")
        self.version.setText("Checking installed ACE…")

        def check():
            installed = None
            try:
                if BIN.is_file():
                    installed = self.command(["--version"], limit=5).strip()
                    local_version = ace_version_tuple(installed)
                else:
                    installed = "Not installed"
                    local_version = None
            except Exception as exc:
                return installed or "Version unavailable", None, f"Installed version check failed: {exc}"
            if not online:
                return installed, None, ""
            try:
                tag, online_version = ace_latest_release()
                if local_version is None:
                    status = f"{tag} available to install"
                elif online_version > local_version:
                    status = f"Update available: {tag}"
                elif online_version == local_version:
                    status = f"Up to date ({tag})"
                else:
                    status = f"Installed version is newer than {tag}"
                return installed, status, ""
            except Exception as exc:
                return installed, None, str(exc)

        def done(result):
            installed, status, error = result
            try:
                self._ace_version = ace_version_tuple(installed)
            except ValueError:
                self._ace_version = None
            self.version.setText(f"Installed: {installed}")
            self.version.setToolTip(error if not online and error else "Installed ACE command-line version.")
            if online:
                self.latest_version.setText(status or "Update check unavailable — try again")
                self.latest_version.setToolTip(error or "Official stable ACE release. Install / update opens the portable updater.")
            self.check_update_btn.setEnabled(True)
            # Startup only reads the local executable. Manual check offers
            # installation once, for the exact stable version just resolved.
            if online and status:
                match = re.fullmatch(r"Update available: v(\d+\.\d+\.\d+)", status)
                if match and sys.platform == "win32" and QMessageBox.question(
                    self, "ACE Music update",
                    f"Install ACE Music v{match.group(1)} now? The updater will wait for the queue, stop the idle worker and update the runtime.",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                ) == QMessageBox.Yes:
                    self.install(match.group(1))

        def failed(exc):
            done(("Version unavailable", None, str(exc)))

        self.async_call(check, done, failed)

    def command(self, args, limit=30):
        r = subprocess.run(
            [str(BIN), *args],
            cwd=ROOT,
            env=environment(),
            capture_output=True,
            encoding="utf8",
            errors="replace",
            timeout=limit,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if r.returncode:
            raise ValueError((r.stderr or r.stdout)[-800:])
        return r.stdout

    def install(self, confirmed_version=None):
        if sys.platform == "win32" and INSTALLER.exists():
            # The installer resolves the exact release and asks once, then
            # coordinates the independent worker outside the GUI process.
            try:
                if confirmed_version:
                    backend = INSTALLER.with_name("install_ace_music_backend.ps1")
                    if not backend.is_file():
                        raise OSError("ACE updater script is missing.")
                    subprocess.Popen(
                        [os.environ.get("ComSpec", "cmd.exe"), "/d", "/c", INSTALLER.name],
                        env=dict(os.environ, FV_ACE_VERSION=str(confirmed_version)),
                        cwd=str(INSTALLER.parent), creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
                    )
                else:
                    os.startfile(str(INSTALLER))
                self.state("ACE updater opened. Follow its instructions.", 10)
            except OSError as exc:
                QMessageBox.warning(self, "ACE updater", str(exc))
        else:
            self.state("Windows installer unavailable")

    def sheets(self):
        if (
            QMessageBox.question(
                self,
                "SheetSage2",
                "Stop the worker first. Download transcription models and install their environment?",
            )
            != QMessageBox.Yes
        ):
            return
        models = str(project_path(self.val("models")))

        def setup():
            self.command(["download", "--models", models, "--sheetsage2"], 7200)
            self.command(["setup", "--sheetsage2"], 7200)

        self.state("Installing SheetSage2…", 7200)
        self.async_call(setup, lambda _: self.state("SheetSage2 installed"))

    def web(self):
        self.async_call(
            lambda: service_url(),
            lambda b: QDesktopServices.openUrl(QUrl(b)),
        )

    def details(self):
        def info():
            b = service_url()
            return {k: preview_get(b, k) for k in ("info", "startup", "launch")}

        self.async_call(
            info,
            lambda d: self.show_text(
                "Service details", json.dumps(d, indent=2, ensure_ascii=False)
            ),
        )

    def show_text(self, title, s):
        d = QtWidgets.QDialog(self)
        d.setWindowTitle(title)
        d.resize(650, 470)
        v = QVBoxLayout(d)
        w = QPlainTextEdit(s)
        w.setReadOnly(True)
        v.addWidget(w)
        d.exec()

    def examples(self):
        def show(s):
            data = json.loads(s)
            if isinstance(data, dict):
                data = data.get("examples") or data.get("prompts") or data.get("items")
            if not data:
                raise ValueError("No examples returned")
            dialog = FlashExamples(self, data)
            if dialog.exec() == QtWidgets.QDialog.Accepted:
                x = dialog.selected
                self.put("prompt", x.get("caption") or x.get("description", ""))
                self.put("lyrics", x.get("lyrics") or "")
                self.put("instrumental", not x.get("lyrics"))
                self._set_output_genre(x.get("style") or x.get("family") or "")

        self.async_call(lambda: self.command(["examples", "--json"]), show)

    def open_dir(self, p):
        p.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def open_output(self):
        self.open_dir(project_path(self.val("output")))

    def options(self):
        v = self.values()
        o = dict(
            caption=v["prompt"].strip(),
            lyrics="" if v["instrumental"] else v["lyrics"].strip(),
            seed=secrets.randbelow(2147483647) if v["random_seed"] else v["seed"],
            abc=v["mode"] != "song",
            streaming=v["streaming"],
        )
        for k in (
            "bpm",
            "keyscale",
            "timesignature",
            "language",
            "duration",
            "max_duration",
            "plan_caption",
            "plan_caption_prompt",
            "sampler",
            "steps",
        ):
            if v[k]:
                o[k] = v[k]
        if v["hissyfilter"] > 0:
            o["hissyfilter"] = v["hissyfilter"]
        for k in ("cfg_scale", "redo", "score_batch"):
            if v[k] >= 0:
                o[k] = v[k]
        for s in ("plan", "music", "abc"):
            p = {
                k: v[s + "_" + k]
                for k in ("temperature", "top_p", "top_k", "penalty", "window")
                if v[s + "_" + k] >= 0
            }
            if p:
                o.setdefault("sampling", {})[s] = p
        return o

    def export_input(self):
        p, _ = QFileDialog.getSaveFileName(
            self, "Export generation inputs", self.last, "JSON (*.json)"
        )
        if p and Path(p).suffix.lower() == ".json":
            opts = self.options()
            self.put("seed", opts["seed"])
            self.put("random_seed", False)
            opts["music"] = self.val("mode") != "score"
            write_library(
                Path(p),
                dict(
                    format="acemusic-generation-inputs",
                    version=1,
                    options=opts,
                    runtime={"model": "flash"},
                    framevision={"format": self.val("format")},
                    output_genre=self._get_output_genre(),
                ),
            )
            self.state("Inputs saved • seed " + str(opts["seed"]))

    def import_input(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Open inputs or sidecar", self.last, "JSON (*.json)"
        )
        if not p:
            return
        d = read_json(Path(p))
        o = d.get("options")
        if not isinstance(o, dict) or not isinstance(o.get("caption"), str):
            self.state("Invalid Flash inputs")
            return
        before = self.values()
        try:
            for k in self.advkeys + [
                "duration",
                "bpm",
                "keyscale",
                "timesignature",
                "language",
                "max_duration",
                "plan_caption",
                "plan_caption_prompt",
            ]:
                self.put(k, o.get(k, 0 if k == "duration" else self.defaults[k]))
            for stage, x in o.get("sampling", {}).items():
                for k, v in x.items():
                    if stage + "_" + k in self.advkeys:
                        self.put(stage + "_" + k, v)
            self.put("prompt", o["caption"])
            self.put("lyrics", o.get("lyrics") or "")
            self.put("instrumental", not o.get("lyrics"))
            self.put(
                "mode",
                (
                    "score"
                    if o.get("music") is False
                    else "both" if o.get("abc") else "song"
                ),
            )
            self.put("random_seed", o.get("seed", -1) < 0)
            self.put("seed", max(0, o.get("seed", 0)))
            if o.get("score"):
                self.put("abc_text", o["score"])
            if d.get("framevision", {}).get("format"):
                self.put("format", d["framevision"]["format"])
            self._set_output_genre(d.get("output_genre", ""))
            self.state("Imported • runtime and LoRA unchanged")
        except Exception as e:
            for k, v in before.items():
                self.put(k, v)
            self.state(str(e))

    def load_plan(self):
        d = self.recent.get("plan", {})
        if not d.get("plan"):
            self.state("No plan yet • run Preview plan first")
            return
        for k, v in d["plan"].items():
            if (
                k
                in (
                    "bpm",
                    "duration",
                    "keyscale",
                    "timesignature",
                    "language",
                    "caption",
                )
                and v is not None
            ):
                self.put("plan_caption" if k == "caption" else k, v)
        self.put("seed", d["seed"])
        self.put("random_seed", False)
        self.state("Plan loaded • seed locked")

    def ref(self, selected=None):
        p = project_path(self.val("reference") if selected is None else selected)
        j = read_json(p.with_suffix(".json")) if p.is_file() else {}
        if not j.get("session"):
            match = re.search(r"_sid-([A-Za-z0-9_-]+)$", p.stem)
            if match:
                j["session"] = match.group(1)
        if p.is_file() and not j.get("session"):
            # A small central index preserves session links without exporting
            # extra JSON alongside each song when the metadata option is off.
            records = read_json(SAVE_DIR / "ace_music_exports.json")
            key = os.path.normcase(os.path.abspath(p))
            entry = records.get(key)
            if not isinstance(entry, dict):
                # If the file was moved, match only an unambiguous original name.
                matches = [
                    value for path, value in records.items()
                    if isinstance(value, dict)
                    and os.path.normcase(Path(path).name) == os.path.normcase(p.name)
                ]
                if len({str(x.get("session")) for x in matches}) == 1 and matches:
                    entry = matches[0]
            if isinstance(entry, dict) and entry.get("session"):
                j.update(session=entry["session"], output_genre=entry.get("output_genre", ""))
        return p, j

    def latest(self):
        d = self.recent.get("song", {})
        if not d:
            self.state("Select a saved audio file under Reference.")
        if d.get("file"):
            self.put("reference", d["file"])
        if d.get("abc_file"):
            (
                self.put("abc_text", Path(d["abc_file"]).read_text(encoding="utf8"))
                if Path(d["abc_file"]).exists()
                else self.state("Score moved")
            )

    def play_reference(self):
        p, d = self.ref()
        if p.suffix.lower() == ".json" and d.get("files"):
            p = Path(d["files"][0])
        if p.is_file():
            self.final_audio(str(p), 0, True)

    def open_abc(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Open score", self.last, "Scores (*.abc)"
        )
        if p:
            self.put("abc_text", Path(p).read_text(encoding="utf-8-sig"))

    def save_abc(self):
        p, _ = QFileDialog.getSaveFileName(
            self, "Save score", self.last, "Scores (*.abc)"
        )
        if p and Path(p).suffix.lower() == ".abc":
            Path(p).write_text(self.val("abc_text"), encoding="utf8")

    def convert(self, ext):
        key = "abc2midi" if ext == "mid" else "abc2xml"
        exe = str(project_path(self.val(key))) if self.val(key) else shutil.which(key)
        if not exe:
            self.state("Select " + key + " in Settings → Extras")
            return
        p, _ = QFileDialog.getSaveFileName(
            self, "Export", self.last, "Score (*." + ext + ")"
        )
        if not p or Path(p).suffix.lower() != "." + ext:
            return
        txt = self.val("abc_text")

        def work():
            import tempfile

            with tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp) / "song.abc"
                src.write_text(txt, encoding="utf8")
                cmd = [exe, str(src)] + (
                    ["-o", str(Path(tmp) / "song.mid")] if ext == "mid" else []
                )
                r = subprocess.run(
                    cmd,
                    cwd=tmp,
                    capture_output=True,
                    check=True,
                    timeout=60,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                buf = (
                    (Path(tmp) / "song.mid").read_bytes() if ext == "mid" else r.stdout
                )
                if not buf:
                    raise ValueError("Empty converter output")
                Path(p).write_bytes(buf)

        self.async_call(work, lambda _: self.state("Score exported"))

    def submit(self, mode):
        try:
            if not BIN.exists():
                raise ValueError("Install ACE from Settings first.")
            self.save_settings()
            v = self.values()
            o = self.options()
            with_refs = mode in ("song","score","both") and v["ref44_enabled"]
            if mode == "remix" or with_refs:
                if self._ace_version is not None and self._ace_version < (0,4,4):
                    raise ValueError("Update ACE Music Flash to 0.4.4 or newer for references and remixes.")
            if mode == "remix":
                o["caption"] = v["mix44_prompt"].strip() or o["caption"]
            if (mode in ("edit", "setup_encoder") or v["dit_lora"] or v["hissyfilter"] > 0 or v["format"] == "ogg") and (
                self._ace_version is not None and self._ace_version < (0, 4, 1)):
                raise ValueError("Update ACE Music to 0.4.1 or later first.")
            if mode not in ("load", "benchmark", "retake", "edit", "setup_encoder") and not o["caption"]:
                raise ValueError("Enter a song description.")
            if mode not in ("edit", "setup_encoder", "load", "benchmark", "remix") and o.get("plan_caption_prompt") and not o.get("plan_caption"):
                raise ValueError("Enter a plan description or disable its override.")
            if not v["output"] or not v["models"]:
                raise ValueError("Select models and output folders.")
            if mode == "abc":
                if not v["abc_text"].strip():
                    raise ValueError("Load a score first.")
                o.update(score=v["abc_text"], abc=True)
            a = dict(
                config={k: v[k] for k in self.enginekeys},
                output=v["output"],
                action=mode,
                keep_warm=True if mode == "load" else v["keep_warm"],
                audio_format=v["format"],
                save_metadata=v["save_metadata"],
                output_genre=self._get_output_genre(),
                queue_family="ace_music_flash",
                engine_name="ace_music_flash",
            )
            # Keep unchanged configurations compatible with earlier versions
            # and with already queued jobs; only emit a DiT LoRA when selected.
            if not v["dit_lora"]:
                a["config"].pop("dit_lora", None)
                a["config"].pop("dit_lora_scale", None)
            if mode == "setup_encoder":
                a.update(keep_warm=False, config={"models": v["models"]})
                o = dict(seed=o["seed"], caption="Install audio encoder & Hissyfilter", lyrics="", abc=False)
            elif mode == "edit":
                a.update(self.edit_args(v, o["seed"]))
                o = dict(seed=o["seed"], caption=v["edit_caption"].strip() or Path(a["reference"]).stem,
                         lyrics="", abc=False)
            if with_refs:
                a["flash_references"] = self.reference_options(v,mode,o)
            if mode in ("retake", "cover", "remix"):
                p, d = self.ref()
                if not p.is_file():
                    raise ValueError("Select a reference song.")
                a.update(source=d.get("session"), reference=str(p), cut=v["cut"])
                if mode == "remix":
                    self.remix_options(v,o,a,d)
                if mode == "retake":
                    a["output_genre"] = d.get("output_genre", "")
                if mode == "retake" and not a["source"]:
                    raise ValueError(
                        "Select a Flash export with its session ID or matching song JSON."
                    )
                if mode == "cover" and not o.get("lyrics") and not v["instrumental"]:
                    o["lyrics"] = d.get("options", {}).get("lyrics", "")
            if mode == "cover" and self._ace_version is not None and self._ace_version >= (0,4,4):
                if v["instrumental"]:
                    o["score_instrumental"] = True
                bpm = v["bpm"]
                if not bpm:
                    tempo_match = re.search(r"(?<![.\d])(\d{2,3})\s*bpm\b", o["caption"], re.I)
                    bpm = int(tempo_match.group(1)) if tempo_match else 0
                if bpm:
                    if not 30 <= bpm <= 300:
                        raise ValueError("ACE cover tempo must be between 30 and 300 BPM.")
                    o.pop("bpm", None)
                    o["score_bpm"] = bpm
            if mode in ("abc", "cover"):
                o.update(
                    score_octaves=v["score_octaves"],
                    score_semitones=v["score_semitones"],
                )
            a["engine"] = "ace_music_flash"
            count = v["takes"] if mode in ("song", "both", "score") else 1
            jobs = []
            group = v["parallel"] if mode in ("song", "both") else 1
            if group > 1 and v["staged"]:
                raise ValueError("Staged mode requires Parallel takes = 1.")
            for i in range(0, count, group):
                seed = (o["seed"] + i) % 2147483648
                args = dict(
                    a,
                    options=dict(o, seed=seed),
                    prompt=o["caption"],
                    lyrics=o["lyrics"],
                    duration=o.get("duration", 0),
                    seed=seed,
                    score=o.get("abc"),
                    request_id=uuid.uuid4().hex,
                    label="Flash • "
                    + (v["edit_operation"] if mode == "edit" else "Install audio encoder" if mode == "setup_encoder" else mode)
                    + " • "
                    + o["caption"][:64].replace("\n", " "),
                )
                if group > 1:
                    args["options"].update(
                        batch=min(group, count - i), concurrency=min(group, count - i)
                    )
                jobs.append(args)
            from helpers.queue_adapter import enqueue_tool_job

            for args in jobs:
                enqueue_tool_job(
                    "ace_music_flash_generate",
                    "",
                    str(project_path(v["output"])),
                    args,
                    priority=620,
                )
            self.state(f"Queued {count} • " + (v["edit_operation"] if mode == "edit" else mode))
        except Exception as e:
            QMessageBox.warning(self, "ACE Flash", str(e))

    def unload(self):
        try:
            from helpers.queue_adapter import enqueue_ace_music_flash_unload

            enqueue_ace_music_flash_unload()
            self.state("Unload queued")
        except Exception as e:
            QMessageBox.warning(self, "Queue", str(e))

    def player(self, layout):
        self.wave = Wave()
        self.wave.setToolTip(
            "Shows the audio generated so far. Use the slider below to seek."
        )
        layout.addWidget(self.wave)
        self.back = button(
            "−10 s", self.back_ten, "Go back ten seconds in the current take."
        )
        self.play = button(
            "Play", self.toggle, "Play or pause audio. Generation continues."
        )
        self.seek = QSlider(Qt.Horizontal)
        self.seek.sliderReleased.connect(self.jump)
        self.seek.actionTriggered.connect(
            lambda action: (
                QtCore.QTimer.singleShot(0, self.jump)
                if not self.seek.isSliderDown()
                else None
            )
        )
        self.vol = QSlider(Qt.Horizontal)
        self.vol.setRange(0, 100)
        self.vol.setMaximumWidth(86)
        self.vol.setValue(self.data.get("volume", 70))
        self.vol.setToolTip(
            _help_text(
                "Adjust listening volume without changing the saved audio.", "70%"
            )
        )
        self.seek.setToolTip(
            "Drag to listen to a different part of the available audio. Generation continues."
        )
        self.vol.valueChanged.connect(self.volume_changed)
        self.clock = QLabel("0:00 / 0:00")
        self.clock.setToolTip("Playback position / audio currently available to hear.")
        self.pause = button(
            "Pause job",
            lambda: self.control(
                "resume" if self.live.get("phase") == "paused" else "pause"
            ),
            "Pause the generator at its next safe point. The worker waits until you resume or stop.",
        )
        self.keep = button(
            "Stop & keep",
            lambda: self.control("stop"),
            "Export the audio generated so far.",
        )
        self.pause.setEnabled(False)
        self.keep.setEnabled(False)
        layout.addWidget(
            row(
                self.play,
                self.back,
                self.seek,
                self.clock,
                self.vol,
                self.pause,
                self.keep,
            )
        )
        if not M:
            self.play.setDisabled(True)
            self.play.setToolTip(
                "PySide6 QtMultimedia unavailable. Use ACE library for playback."
            )

    def volume_changed(self, *_):
        if self._closing:
            return
        if self.sink:
            self.sink.setVolume(self.vol.value() / 100)
        self.timer.start(500)

    def control(self, cmd):
        # The worker owns this take. Only send a user request; never run service commands.
        import mmap

        current = read_json(MARKER).get("preview", {})
        name = current.get("control", "")
        if (
            os.name != "nt"
            or current.get("finished")
            or current.get("token") != self.token
            or not re.fullmatch("FVFlash_[0-9a-f]{32}", name)
        ):
            self.state("This take is no longer active.")
            return
        try:
            with mmap.mmap(-1, 1, tagname=name) as channel:
                if channel[0]:
                    self.state("Waiting for the previous request")
                    return
                channel[0] = {"pause": 1, "resume": 2, "stop": 3}[cmd]
            self.state(cmd.title() + " requested", 1)
        except OSError as exc:
            self.state(str(exc))

    def _reset_device(self):
        # The QIODevice returned by start() belongs to QAudioSink. Drop our
        # wrapper before resetting the native device; never delete it ourselves.
        self.device = None
        if self.sink is not None:
            self.sink.reset()

    def _cancel_decode(self):
        proc, self._decode = self._decode, None
        self.final_loading = False
        self._decoded_pcm = bytearray()
        if proc is not None:
            if proc.state() != QProcess.ProcessState.NotRunning:
                proc.kill()
            # Finished/error slots disregard a process that is no longer current.
            # Do not destroy a running QProcess synchronously on the GUI thread.
            if proc.state() == QProcess.ProcessState.NotRunning:
                proc.deleteLater()

    def _cancel_fetch(self):
        reply, self._preview_reply = self._preview_reply, None
        self.fetch = False
        if reply is not None:
            reply.abort()
            reply.deleteLater()

    def reset_audio(self):
        self._audio_epoch += 1
        self._cancel_fetch()
        self._cancel_decode()
        self.playing = self.local = False
        self._reset_device()
        self.sent = 0
        self.origin = self._position_floor = 0.0
        self.pcm.clear()
        self.clock.setText("0:00 / 0:00")
        self.seek.setRange(0, 0)
        self.play.setText("Play")
        if self.play.isEnabled():
            self.play.setToolTip(_help_text(_ACTION_HELP["Play"]))
        self.wave.peaks.clear()
        self.wave.pos = 0
        self.wave.total = 1
        self.wave.update()

    def position(self):
        if self.device is None or self.sink is None:
            return min(self.sent, len(self.pcm)) / 384000
        # processedUSecs can stall or change at an underrun. Cap it to audio
        # actually submitted and do not move backwards unless the user seeks.
        heard = self.origin + self.sink.processedUSecs() / 1e6
        self._position_floor = min(
            self.sent / 384000, max(self._position_floor, heard)
        )
        return min(len(self.pcm) / 384000, self._position_floor)

    def final_audio(self, p, pos, play, preserve=False, passage=None):
        if not M or self._closing:
            return
        # Final audio uses the very same PCM output as live preview.
        # Decode the exported track in the background without closing/reopening
        # the audio device. Keep playing the buffered preview while it loads.
        if not preserve:
            self.reset_audio()
            self.playing = bool(play)
        else:
            self._cancel_decode()
        self._cancel_fetch()
        self.local = True
        self.final_loading = True
        self._decoded_pcm = bytearray()
        ffmpeg = next(
            (str(x) for x in (ROOT / "presets/bin/ffmpeg.exe",
                             ROOT / "presets/bin/ffmpeg",
                             ROOT / "bin/ffmpeg.exe",
                             ROOT / "bin/ffmpeg") if x.is_file()),
            None,
        ) or shutil.which("ffmpeg")
        if not ffmpeg:
            self.final_loading = False
            self.state("Final preview unavailable: FFmpeg not found.", 10)
            return
        proc = QProcess(self)
        self._decode = proc
        proc.setProgram(ffmpeg)
        proc.setArguments([
            "-nostdin", "-v", "error",
            *(["-ss", str(passage)] if passage is not None else []),
            "-i", str(p), *(["-t", "20"] if passage is not None else []), "-map", "0:a:0",
            "-vn", "-ac", "2", "-ar", "48000", "-f", "f32le", "pipe:1",
        ])
        # Read in chunks from Qt's process notifications; no filesystem scans
        # and no blocking decode on the GUI thread.
        def read():
            chunk = proc.readAllStandardOutput()
            if self._decode is proc and not self._closing:
                self._decoded_pcm.extend(bytes(chunk))
                if len(self._decoded_pcm) > 512 * 1024 * 1024:
                    self._cancel_decode()
                    self.state("Audio is too long for the in-app preview. Open the saved file in the main player.", 10)

        def done(code, status):
            if self._decode is not proc or self._closing:
                proc.deleteLater()
                return
            read()
            if self._decode is not proc:
                return
            self._decode = None
            self.final_loading = False
            data, self._decoded_pcm = self._decoded_pcm, bytearray()
            proc.deleteLater()
            if code or status != QProcess.ExitStatus.NormalExit or not data:
                self.state("Check the passage start and audio file." if passage is not None else "Could not decode the finished audio for preview.", 10)
                return
            # Preserve the write cursor, including any samples already queued
            # in the audio device. No seek back to an older playback timestamp.
            del data[len(data) - len(data) % 8:]
            self.pcm = data
            if not preserve:
                self.sent = min(len(data), max(0, int(pos * 48000)) * 8)
            else:
                self.sent = min(self.sent, len(data))
            # The completed file is now authoritative, including its final tail.
            samples = memoryview(data).cast("f")
            self.wave.peaks = [
                max((abs(samples[k]) for k in range(i, min(i + 9600, len(samples)), 96)), default=0)
                for i in range(0, len(samples), 9600)
            ]
            self.pump()

        def failed(error):
            if error == QProcess.ProcessError.FailedToStart and self._decode is proc:
                self._decode = None
                self.final_loading = False
                self._decoded_pcm = bytearray()
                proc.deleteLater()
                if not self._closing:
                    self.state("Could not start FFmpeg for the finished preview.", 10)

        proc.readyReadStandardOutput.connect(read)
        proc.finished.connect(done)
        proc.errorOccurred.connect(failed)
        proc.start()

    def toggle(self):
        if not M or self._closing:
            return
        if not self.playing and self.local and not self.final_loading and self.pcm and self.position() >= len(self.pcm) / 384000 - 0.02:
            self._reset_device()
            self.sent = 0
            self.origin = self._position_floor = 0.0
        self.playing = not self.playing
        if self.device is not None and self.sink is not None:
            if self.playing:
                self.sink.resume()
            else:
                self.sink.suspend()

    def back_ten(self):
        self.seek.setValue(max(0, self.seek.value() - 10000))
        self.jump()

    def jump(self):
        if self._closing:
            return
        self._reset_device()
        self.sent = min(len(self.pcm), self.seek.value() * 384)
        self.sent -= self.sent % 8
        self.origin = self._position_floor = self.sent / 384000

    def pump(self):
        if not M or self._closing:
            return
        if self.playing and self.sent < len(self.pcm):
            if self.device is None:
                if self.sink is None:
                    fmt = M.QAudioFormat()
                    fmt.setSampleRate(48000)
                    fmt.setChannelCount(2)
                    fmt.setSampleFormat(M.QAudioFormat.SampleFormat.Float)
                    self.sink = M.QAudioSink(fmt, self)
                    self.sink.setBufferSize(192000)
                    self.sink.setVolume(self.vol.value() / 100)
                self.origin = self._position_floor = self.sent / 384000
                self.device = self.sink.start()
                if self.device is None or not self.device.isOpen():
                    self.device = None
                    self.playing = False
                    self.state("48 kHz stereo device unavailable")
                    return
            n = min(self.sink.bytesFree(), len(self.pcm) - self.sent)
            n -= n % 8
            if n > 0:
                written = self.device.write(bytes(self.pcm[self.sent : self.sent + n]))
                if written < 0:
                    self.playing = False
                    self._reset_device()
                    self.state("Preview audio output stopped.")
                else:
                    self.sent += written
        t = self.position()
        length = len(self.pcm) / 384000
        if (self.local and not self.final_loading and self.playing
                and self.sent >= len(self.pcm)
                and (self.device is None or self.sink.state() == M.QAudio.State.IdleState)):
            self.playing = False
            self._position_floor = length
            t = length
        if not self.seek.isSliderDown():
            self.seek.setRange(0, int(length * 1000))
            self.seek.setValue(int(t * 1000))
        self.clock.setText(stamp(t) + " / " + stamp(length))
        self.play.setText("Pause" if self.playing else "Play")
        if self.play.isEnabled():
            self.play.setToolTip(
                "Pause listening. Generation keeps running."
                if self.playing else _help_text(_ACTION_HELP["Play"])
            )
        self.wave.pos = t
        self.wave.total = length if self.local and not self.final_loading else max(length, self.live.get("target") or 0)
        self.wave.update()

    def fetch_audio(self, s):
        start = len(self.pcm) // 8
        end = min(start + 480000, s["frames"])
        if self._closing or end <= start or self.fetch:
            return
        base = str(s.get("base") or "")
        if not re.fullmatch(r"http://127[.]0[.]0[.]1:[0-9]{1,5}", base):
            return
        from urllib.parse import quote
        route = f"sessions/{quote(str(s['id']), safe='')}/pcm?start={start}&end={end}&mix=preview"
        request = QtNetwork.QNetworkRequest(QUrl(base + "/api/" + route))
        request.setTransferTimeout(10000)
        request.setAttribute(
            QtNetwork.QNetworkRequest.Attribute.RedirectPolicyAttribute,
            QtNetwork.QNetworkRequest.RedirectPolicy.ManualRedirectPolicy,
        )
        self.fetch = True
        epoch = self._audio_epoch
        reply = self._preview_reply = self._preview_network.get(request)

        def received():
            if reply is not self._preview_reply:
                return
            self._preview_reply = None
            self.fetch = False
            try:
                if self._closing or epoch != self._audio_epoch or self.token != s["token"] or self.local:
                    return
                if reply.error() != QtNetwork.QNetworkReply.NetworkError.NoError:
                    raise ValueError(reply.errorString())
                data = bytes(reply.readAll())
                if len(data) != (end - start) * 8 or len(self.pcm) != start * 8:
                    raise ValueError("Unexpected PCM length")
                self.pcm.extend(data)
                x = memoryview(data).cast("f")
                self.wave.peaks.extend(
                    max((abs(x[k]) for k in range(i, min(i + 9600, len(x)), 96)), default=0)
                    for i in range(0, len(x), 9600)
                )
            except Exception as e:
                if not self.live.get("finished"):
                    self.state("Preview • " + str(e), 2)
            finally:
                reply.deleteLater()

        reply.finished.connect(received)

    def poll(self):
        if self._closing:
            return
        for task in self.tasks[:]:
            future, callback, fail = task
            if future.done():
                self.tasks.remove(task)
                try:
                    r = future.result()
                    if callback:
                        callback(r)
                except Exception as e:
                    if fail:
                        fail(e)
                    else:
                        self.state(str(e), 10)
        if time.monotonic() < self.next_check:
            if self.local or self.sink or self.playing or self.pcm:
                self.pump()
            return
        self.next_check = time.monotonic() + (
            0.32 if self.live and not self.live.get("finished") else 1.0
        )
        try:
            stamp = MARKER.stat().st_mtime_ns
        except OSError:
            stamp = None
        if stamp != self.marker_stamp:
            mark = read_json(MARKER) if stamp is not None else {}
            if stamp is not None and not mark:
                return
            self.marker_stamp, self.marker_data = stamp, mark
        mark = self.marker_data
        s = mark.get("preview", {})
        if (
            self.live
            and not self.live.get("finished")
            and (not s or s.get("job_name") != self.live.get("job_name"))
        ):
            name = Path(self.live.get("job_name") or "").name
            if name and name.endswith(".json"):
                for folder in ("done", "running", "failed"):
                    record = read_json(ROOT / "jobs" / folder / name)
                    s = record.get("flash_preview", {})
                    if s.get("finished"):
                        break
            if not s:
                s = dict(self.live, finished=True, error=True, status="Session ended")
        self.resident.setText(
            "● Ready" if mark.get("ready") else "● Busy" if mark else "○ Idle"
        )
        if s and s != self.live and (self.live or self.token != s.get("token")):
            if self.token != s["token"]:
                self.token = s["token"]
                self.reset_audio()
                self.playing = self.val("autoplay") and bool(M)
            self.live = s
            self.wave.setToolTip(
                "Available audio and playback position.\nSeed "
                + str(s.get("seed", "—"))
                + "  •  "
                + str(s.get("precision") or "Auto")
                + "  •  "
                + str(s.get("timings", {}))
            )
            active = bool(s.get("control") and not s.get("finished"))
            self.pause.setEnabled(active)
            self.keep.setEnabled(active and bool(s.get("frames")))
            self.pause.setToolTip(
                _help_text(
                    _ACTION_HELP[
                        "Resume job" if s.get("phase") == "paused" else "Pause job"
                    ]
                )
            )
            self.pause.setText(
                "Resume job" if s.get("phase") == "paused" else "Pause job"
            )
            if s.get("finished"):
                self.remember(s)
                if s.get("file") and s.get("frames") and not self.local:
                    self.final_audio(s["file"], self.position(), self.playing, preserve=True)
                if s.get("abc_file") and s.get("action") == "score":
                    self.state("Score saved • open it on Remix & score")
                self.state(
                    s["status"]
                    + (
                        " • Load last plan"
                        if s.get("action") == "plan" and not s.get("error")
                        else ""
                    ),
                    6,
                )
        if self.live and not self.live.get("finished"):
            if time.monotonic() > self.notice:
                self.state(self.live["status"], 0.35)
            if M and not self.local and self.live.get("frames"):
                self.fetch_audio(self.live)
        if self.local or self.sink or self.playing or self.pcm:
            self.pump()

    def shutdown(self):
        if self._closing:
            return
        self._closing = True
        self.tick.stop()
        self.timer.stop()
        try:
            self.save_settings()
        except Exception as exc:
            print("ACE preview settings save:", exc)
        self._audio_epoch += 1
        self.playing = False
        self._cancel_fetch()
        self._cancel_decode()
        self._reset_device()
        self.pcm.clear()
        for future, _, _ in self.tasks:
            future.cancel()
        self.tasks.clear()
        self.pool.shutdown(wait=False, cancel_futures=True)

    def closeEvent(self, event):
        self.shutdown()
        event.accept()


class AceMusicFlashContentPane(AceMusicWindow):
    def __init__(self, parent=None):
        super().__init__(parent, embedded=True)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    app = QApplication.instance() or QApplication(sys.argv)
    win = AceMusicWindow()
    win.show()
    app.exec()
