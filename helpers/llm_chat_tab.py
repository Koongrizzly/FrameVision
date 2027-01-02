# -*- coding: utf-8 -*-
from __future__ import annotations
import math
try:
    from helpers import autonomous as _aware
except ImportError:
    import autonomous as _aware
import threading
import queue
import wave
import importlib.util

import base64
import difflib
import json
import ast
import mimetypes
import os
import random
import shutil
import re
import socket
import subprocess
import sys
import time
import uuid
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets
try:
    from helpers import magnitude_backend as _mag
except ImportError:
    import magnitude_backend as _mag
try:
    from helpers import fv_gpu_handoff as _gpu_handoff
except ImportError:
    import fv_gpu_handoff as _gpu_handoff

# The same completion class is used by chat, Planner and the Telegram mixin.
# Snapshot the active exact API ID at request construction, not from GUI text.
_MAGNITUDE_IDS = {}
# Only local Qwen4 endpoints launched by this chat are registered here.
_QWEN4_CHAT_ENDPOINTS = set()
_QWEN4_EFFORTS = (("Instant", "off"), ("Light", "low"), ("Thinking", "high"), ("Deep", "xhigh"))


def _is_qwen4_model(model_path: str) -> bool:
    # Detect the actual checkpoint name, not an unrelated directory path.
    name = str(model_path or "").replace("\\", "/").rsplit("/", 1)[-1]
    return bool(re.search(r"qwen[ ._-]*4(?![0-9])", name, re.I))


def _qwen4_reasoning_payload(effort, magnitude=False):
    if effort not in ("off", "low", "high", "xhigh"):
        raise ValueError(f"Unsupported Qwen4 reasoning level: {effort!r}")
    if magnitude:
        # Magnitude advertises "none" for disabled reasoning. Keep "off" for llama.cpp.
        return {"reasoning_effort": "none" if effort == "off" else effort}
    # Top-level effort is supported by current llama-server. The matching
    # enable_thinking kwarg also avoids the older Qwen4 template's off/true
    # conflict; the effort kwarg supports older Jinja-aware builds.
    return {
        "reasoning_effort": effort,
        "chat_template_kwargs": {"enable_thinking": effort != "off", "reasoning_effort": effort},
        "reasoning_format": "deepseek",
    }
try:
    from PySide6 import QtMultimedia, QtMultimediaWidgets
except Exception:
    QtMultimedia = None
    QtMultimediaWidgets = None


# -----------------------------
# Paths / persistence helpers
# -----------------------------

def _find_fv_root() -> str:
    here = os.path.abspath(os.path.dirname(__file__))
    candidates = [
        os.path.abspath(os.path.join(here, os.pardir)),
        os.path.abspath(os.path.join(here, os.pardir, os.pardir)),
        os.path.abspath(os.path.join(here, os.pardir, os.pardir, os.pardir)),
        here,
    ]
    for c in candidates:
        if os.path.isdir(os.path.join(c, "presets")):
            return c
    return os.path.abspath(os.path.join(here, os.pardir))


def _settings_path(fv_root: str) -> str:
    return os.path.join(fv_root, "presets", "setsave", "llama_chat_ui.json")


def _llm_gpu_lock_dir(fv_root: str) -> str:
    return os.path.join(fv_root, "temp", "runtime", "gpu_locks")


def _llm_gpu_lock_path(fv_root: str) -> str:
    return os.path.join(_llm_gpu_lock_dir(fv_root), "llm.lock")


# Keep one non-inheritable Windows job handle until this GUI exits. Only add
# child servers immediately after FrameVision starts them, never external APIs.
_fv_runner_job = None

def _guard_chat_runner(pid):
    global _fv_runner_job
    if os.name != 'nt' or not pid:
        return
    import ctypes as c
    from ctypes import wintypes as w
    kernel = c.WinDLL("kernel32", use_last_error=True)
    def api(name, result, *args):
        f = getattr(kernel, name)
        f.restype, f.argtypes = result, args
        return f
    close = api('CloseHandle', w.BOOL, w.HANDLE)
    if not _fv_runner_job:
        handle = api('CreateJobObjectW',w.HANDLE,c.c_void_p,w.LPCWSTR)(None,None)
        if not handle:
            return
        # JOBOBJECT_EXTENDED_LIMIT_INFORMATION includes basic limits + IO + memory.
        class Limits(c.Structure):
            _fields_ = [('times',c.c_int64*2),('flags',w.DWORD),('working',c.c_size_t*2),
                        ('count',w.DWORD),('affinity',c.c_size_t),('classes',w.DWORD*2),
                        ('io',c.c_uint64*6),('memory',c.c_size_t*4)]
        info = Limits()
        info.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not api('SetInformationJobObject',w.BOOL,w.HANDLE,c.c_int,c.c_void_p,w.DWORD)(
                handle,9,c.byref(info),c.sizeof(info)):
            close(handle)
            return
        _fv_runner_job = handle
    proc = api('OpenProcess',w.HANDLE,w.DWORD,w.BOOL,w.DWORD)(0x101,False,int(pid))
    if proc:
        try:
            api('AssignProcessToJobObject',w.BOOL,w.HANDLE,w.HANDLE)(_fv_runner_job,proc)
        finally:
            close(proc)


def _orphan_details(record, info):
    import ntpath
    pid = int(record['pid'])
    runner = ntpath.normcase(record['runner'])
    if (pid <= 4 or record.get('kind') != 'llm' or not ntpath.isabs(runner)
            or info.get('pid') != pid or ntpath.normcase(info.get('exe') or '') != runner
            or info.get('parentAlive') is not False or info.get('ownerAlive') is not False
            or abs(datetime.fromisoformat(record['started_at']).timestamp()-int(info['born'])/1000)>10):
        raise RuntimeError('No verified abandoned server. The owner may still be running or the lock may be stale.')
    command = (info.get('command') or '').strip()
    model = record.get('model_path') or ''
    name = ntpath.basename(runner)
    if name == 'magnitude.exe':
        if not re.search(r'(?i)magnitude\.exe"?\s+serve$',command):
            raise RuntimeError('The process is not a Magnitude server.')
    elif name == 'llama-server.exe':
        if not model or (' -m '+subprocess.list2cmdline([model])+' --host 127.0.0.1 --port ') not in command:
            raise RuntimeError('The llama.cpp command does not match the saved model.')
    else:
        raise RuntimeError('Unknown runner. No changes made.')
    return pid, info['exe'], model, info['born']


def _chat_runner_alive(pid):
    if os.name != 'nt' or pid<=4:
        return False
    import ctypes as c
    from ctypes import wintypes as w
    dll=c.WinDLL('kernel32',use_last_error=True)
    dll.OpenProcess.restype=w.HANDLE
    handle=dll.OpenProcess(0x100000,False,pid)
    if not handle:
        return c.get_last_error()==5
    try:
        return dll.WaitForSingleObject(w.HANDLE(handle),0)==258
    finally:
        dll.CloseHandle(w.HANDLE(handle))


def _chat_load_conflict(root):
    if _mag.port_open():
        return 'Port 10100 busy. Click Unload.'
    try:
        record=json.loads(Path(_llm_gpu_lock_path(root)).read_bytes())
        pid=int(record['pid'])
        if record.get('kind')=='llm' and _chat_runner_alive(pid):
            return f'LLM server PID {pid} is still running. Check the Unload button.'
    except (OSError,ValueError,TypeError,KeyError):
        pass
    return ''


def _probe_chat_orphan(root):
    import subprocess
    lock = Path(_llm_gpu_lock_path(root))
    snapshot = lock.read_bytes() if lock.is_file() else None
    record = json.loads(snapshot) if snapshot else {}
    pid, owner = int(record.get('pid',0)), int(record.get('chat_owner',0))
    fallback = not _chat_runner_alive(pid)
    if fallback:
        if not _mag.port_open():
            raise RuntimeError('No previous live server found in the GPU lock or on port 10100.')
        pid,owner=0,0
    if owner<0:
        raise RuntimeError('Invalid process record.')
    # Only integer IDs are inserted. Never interpret command lines or file paths as code.
    script = r"""
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
$target=PID_NUMBER
if (!$target) {
  $ids=@(Get-NetTCPConnection -State Listen -LocalPort 10100 | Select-Object -ExpandProperty OwningProcess -Unique)
  if ($ids.Count -ne 1) { exit 3 }
  $target=[int]$ids[0]
}
$p=Get-CimInstance Win32_Process -Filter "ProcessId=$target"
if (!$p) { exit 3 }
$parent=Get-Process -Id $p.ParentProcessId -ErrorAction SilentlyContinue
$owner=$null
if (OWNER_NUMBER -gt 0) { $owner=Get-Process -Id OWNER_NUMBER -ErrorAction SilentlyContinue }
[pscustomobject]@{pid=$p.ProcessId;exe=$p.ExecutablePath;command=$p.CommandLine;
parentAlive=[bool]$parent;ownerAlive=[bool]$owner;
born=([DateTimeOffset]$p.CreationDate).ToUnixTimeMilliseconds()} | ConvertTo-Json -Compress
""".replace('PID_NUMBER',str(pid)).replace('OWNER_NUMBER',str(owner))
    exe = Path(os.environ['SystemRoot'])/'System32/WindowsPowerShell/v1.0/powershell.exe'
    proc = subprocess.run([str(exe),'-NoProfile','-NonInteractive','-Command',script],
                          capture_output=True,timeout=10,creationflags=subprocess.CREATE_NO_WINDOW)
    if proc.returncode:
        raise RuntimeError('The saved PID has exited or Windows could not verify it. No changes made.')
    info = json.loads(proc.stdout)
    if fallback:
        # Without a GPU lock we cannot attribute this service to FrameVision.
        # Only the installed CLI itself on its standard port is eligible for
        # explicit user review. Never terminate unrelated port listeners.
        exe = _mag.find_cli()
        if not exe or Path(exe).name.lower()!='magnitude.exe':
            raise RuntimeError('No installed Magnitude CLI to compare with the port owner.')
        record = dict(kind='llm',pid=info['pid'],runner=exe,
                      started_at=datetime.fromtimestamp(info['born']/1000).isoformat(),
                      model_path='No matching lock. Ownership unknown. This may be a standalone Magnitude server on port 10100.')
    return _orphan_details(record,info),snapshot


def _write_llm_gpu_lock(fv_root: str, pid: int, model_path: str, runner_path: str = "") -> None:
    """Create a tiny lock file so the queue worker can avoid starting VRAM jobs while an LLM is loaded/loading."""
    try:
        try:
            _guard_chat_runner(pid)
        except Exception:
            pass  # Existing shutdown hooks still apply on systems blocking nested jobs.
        lock_dir = _llm_gpu_lock_dir(fv_root)
        os.makedirs(lock_dir, exist_ok=True)
        payload = {
            "kind": "llm",
            "chat_owner": os.getpid(),
            "pid": int(pid or 0),
            "model": os.path.basename(str(model_path or "")),
            "model_path": str(model_path or ""),
            "runner": str(runner_path or ""),
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "vram_heavy": True,
        }
        tmp = _llm_gpu_lock_path(fv_root) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp, _llm_gpu_lock_path(fv_root))
    except Exception:
        pass


def _remove_llm_gpu_lock(fv_root: str) -> None:
    try:
        p = _llm_gpu_lock_path(fv_root)
        if os.path.exists(p) and json.loads(Path(p).read_text(encoding="utf-8")).get("chat_owner")==os.getpid():
            os.remove(p)
    except Exception:
        pass


def _default_llama_server_path(fv_root: str) -> str:
    """Preferred bundled llama.cpp server location."""
    return os.path.join(fv_root, "presets", "bin", "llama", "llama-server.exe")


def _find_default_llama_server(fv_root: str) -> str:
    """Find the bundled llama-server.exe without touching user-selected paths."""
    cands = [
        _default_llama_server_path(fv_root),
        os.path.join(fv_root, "presets", "bin", "llama-server.exe"),
    ]
    for cand in cands:
        if os.path.isfile(cand):
            return cand
    return ""


BUBBLE_COLOR_OPTIONS: List[Tuple[str, str]] = [
    ("Blue", "#3d6fd6"),
    ("Teal", "#2d8b8b"),
    ("Purple", "#7a54d1"),
    ("Pink", "#ba548e"),
    ("Green", "#3e8a52"),
    ("Orange", "#c97a2c"),
    ("Red", "#b65353"),
    ("Slate", "#56657f"),
]
DEFAULT_BUBBLE_BASE_COLOR = "#56657f"
DEFAULT_BUBBLE_USER_COLOR = "#33425f"
DEFAULT_BUBBLE_ASSISTANT_COLOR = "#212734"

# Long-chat safeguards. The complete conversation remains saved on disk, but the
# UI and each LLM request only keep a practical active window. This prevents a
# large context setting (for example 128k) from making every normal reply and
# every chat repaint unnecessarily expensive.
MAX_RENDERED_CHAT_MESSAGES = 60
ACTIVE_HISTORY_TOKEN_CAP = 49152
ACTIVE_HISTORY_CONTEXT_FRACTION = 0.72
MIN_RECENT_MESSAGES_TO_KEEP = 6


def _rough_token_count(value: Any) -> int:
    """Fast conservative estimate; avoids loading a tokenizer in the UI process."""
    if isinstance(value, str):
        text = value
    elif isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            else:
                parts.append(str(item or ""))
        text = "\n".join(parts)
    else:
        text = str(value or "")
    if not text:
        return 0
    # Code, paths and punctuation usually tokenize more densely than prose.
    return max(1, int(len(text) / 3.2) + 4)


def _normalize_hex_color(value: str, default: str) -> str:
    s = str(value or "").strip()
    if not s:
        return default
    if not s.startswith("#"):
        s = "#" + s
    if re.fullmatch(r"#[0-9a-fA-F]{6}", s):
        return s.lower()
    return default


def _hex_to_rgb(value: str) -> Tuple[int, int, int]:
    color = _normalize_hex_color(value, "#000000")
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)


def _mix_hex(color_a: str, color_b: str, ratio: float) -> str:
    ratio = max(0.0, min(1.0, float(ratio)))
    ar, ag, ab = _hex_to_rgb(color_a)
    br, bg, bb = _hex_to_rgb(color_b)
    rr = int(round(ar + (br - ar) * ratio))
    rg = int(round(ag + (bg - ag) * ratio))
    rb = int(round(ab + (bb - ab) * ratio))
    return f"#{rr:02x}{rg:02x}{rb:02x}"


def _color_luminance(color: str) -> float:
    r, g, b = _hex_to_rgb(color)
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0


def _text_color_for_bg(color: str) -> str:
    return "#10151e" if _color_luminance(color) >= 0.64 else "#edf2fa"


def _role_color_for_bg(color: str) -> str:
    text = _text_color_for_bg(color)
    return _mix_hex(text, color, 0.42)


def _bubble_colors_from_settings(auto_mode: bool, base_color: str, assistant_color: str, user_color: str) -> Dict[str, str]:
    base_color = _normalize_hex_color(base_color, DEFAULT_BUBBLE_BASE_COLOR)
    assistant_color = _normalize_hex_color(assistant_color, DEFAULT_BUBBLE_ASSISTANT_COLOR)
    user_color = _normalize_hex_color(user_color, DEFAULT_BUBBLE_USER_COLOR)
    if auto_mode:
        user_bg = _mix_hex(base_color, "#ffffff", 0.18)
        assistant_bg = _mix_hex(base_color, "#000000", 0.46)
    else:
        user_bg = user_color
        assistant_bg = assistant_color
    return {
        "user_bg": user_bg,
        "assistant_bg": assistant_bg,
        "user_text": _text_color_for_bg(user_bg),
        "assistant_text": _text_color_for_bg(assistant_bg),
        "user_role": _role_color_for_bg(user_bg),
        "assistant_role": _role_color_for_bg(assistant_bg),
    }


def _palette_color_hex(role: QtGui.QPalette.ColorRole, fallback: str) -> str:
    try:
        app = QtWidgets.QApplication.instance()
        pal = app.palette() if app is not None else QtGui.QPalette()
        value = pal.color(role).name()
        return _normalize_hex_color(value, fallback)
    except Exception:
        return fallback


def _framevision_theme_colors() -> Dict[str, str]:
    """Palette-driven colors so the embedded chat follows FrameVision's active theme better."""
    window = _palette_color_hex(QtGui.QPalette.Window, "#16181d")
    base = _palette_color_hex(QtGui.QPalette.Base, "#1b2029")
    alt = _palette_color_hex(QtGui.QPalette.AlternateBase, _mix_hex(base, window, 0.35))
    button = _palette_color_hex(QtGui.QPalette.Button, "#2a3140")
    text = _palette_color_hex(QtGui.QPalette.WindowText, "#e8edf5")
    base_text = _palette_color_hex(QtGui.QPalette.Text, text)
    button_text = _text_color_for_bg(button)
    mid = _palette_color_hex(QtGui.QPalette.Mid, "#323848")
    dark = _palette_color_hex(QtGui.QPalette.Dark, "#252a36")
    highlight = _palette_color_hex(QtGui.QPalette.Highlight, DEFAULT_BUBBLE_BASE_COLOR)
    highlighted_text = _palette_color_hex(QtGui.QPalette.HighlightedText, "#ffffff")

    if _color_luminance(window) > 0.72:
        # Standalone fallback on a light OS palette: keep the chat readable instead of going pure white.
        window = "#16181d"
        base = "#1b2029"
        alt = "#21242d"
        button = "#2a3140"
        text = "#e8edf5"
        base_text = "#eff3f9"
        button_text = "#eff3f9"
        mid = "#323848"
        dark = "#252a36"
        highlighted_text = "#ffffff"

    panel = _mix_hex(base, window, 0.28)
    panel_2 = _mix_hex(button, window, 0.22)
    border = _mix_hex(mid, window, 0.18)
    hover = _mix_hex(button, highlight, 0.18)
    selected = _mix_hex(button, highlight, 0.28)
    subtle = _mix_hex(text, window, 0.42)
    return {
        "window": window,
        "base": base,
        "alt": alt,
        "panel": panel,
        "panel_2": panel_2,
        "button": button,
        "button_text": button_text,
        "text": text,
        "base_text": base_text,
        "subtle": subtle,
        "border": border,
        "dark": dark,
        "highlight": highlight,
        "highlighted_text": highlighted_text,
        "hover": hover,
        "selected": selected,
    }


def _soft_chat_bubble_colors(theme: Dict[str, str], auto_mode: bool, auto_color: str, assistant_color: str, user_color: str) -> Dict[str, str]:
    raw = _bubble_colors_from_settings(auto_mode, auto_color, assistant_color, user_color)
    highlight = _normalize_hex_color(theme.get("highlight", DEFAULT_BUBBLE_BASE_COLOR), DEFAULT_BUBBLE_BASE_COLOR)
    panel = _normalize_hex_color(theme.get("panel", "#21242d"), "#21242d")
    window = _normalize_hex_color(theme.get("window", "#16181d"), "#16181d")

    # Existing saved bubble colors can be very strong when the chat is embedded in FrameVision.
    # Blend them back into the app palette so they read as message areas, not loud theme blocks.
    user_seed = highlight if auto_mode else raw["user_bg"]
    assistant_seed = _mix_hex(highlight, panel, 0.82) if auto_mode else raw["assistant_bg"]

    # Keep message rows close to the host app surface. A small accent tint is enough;
    # stronger colors look like thick blocks inside FrameVision's own theme.
    user_bg = _mix_hex(panel, user_seed, 0.12)
    assistant_bg = _mix_hex(panel, assistant_seed, 0.07)

    user_border = _mix_hex(user_bg, highlight, 0.18)
    assistant_border = _mix_hex(assistant_bg, highlight, 0.13)

    user_text = _text_color_for_bg(user_bg)
    assistant_text = _text_color_for_bg(assistant_bg)
    return {
        "user_bg": user_bg,
        "assistant_bg": assistant_bg,
        "user_text": user_text,
        "assistant_text": assistant_text,
        "user_role": _mix_hex(user_text, user_bg, 0.46),
        "assistant_role": _mix_hex(assistant_text, assistant_bg, 0.50),
        "user_border": user_border,
        "assistant_border": assistant_border,
    }


def _chat_dir(fv_root: str) -> str:
    return os.path.join(fv_root, "data", "llama_chat", "chats")


def _attachment_temp_dir(fv_root: str) -> str:
    return os.path.join(fv_root, "data", "llama_chat", "attachments")


def _assistant_jobs_path(fv_root: str) -> str:
    return os.path.join(fv_root, "temp", "llama_chat_jobs.json")


def _llama_image_output_dir(fv_root: str) -> str:
    return _resolve_llama_output_dir(fv_root, "", "output/images")


def _llama_default_output_dir(fv_root: str, kind: str) -> str:
    kind = str(kind or "").strip().lower()
    if kind == "video":
        rel = os.path.join("output", "video", "ltx23")
    elif kind == "edit":
        rel = os.path.join("output", "edits")
    elif kind == "audio":
        rel = os.path.join("output", "audio", "ace15")
    else:
        rel = os.path.join("output", "images")
    return os.path.abspath(os.path.join(fv_root, rel))


def _resolve_llama_output_dir(fv_root: str, value: str, default_rel: str) -> str:
    raw = str(value or "").strip().strip('"')
    if not raw:
        raw = str(default_rel or "").strip()
    if not raw:
        raw = os.path.join("output", "images")
    if not os.path.isabs(raw):
        raw = os.path.join(fv_root, raw)
    return os.path.abspath(os.path.normpath(raw))


def _path_for_settings_display(fv_root: str, path: str) -> str:
    raw = str(path or "").strip()
    if not raw:
        return ""
    try:
        abs_path = os.path.abspath(raw if os.path.isabs(raw) else os.path.join(fv_root, raw))
        rel = os.path.relpath(abs_path, fv_root)
        if rel and not rel.startswith("..") and not os.path.isabs(rel):
            return rel.replace("/", os.sep)
    except Exception:
        pass
    return raw


def _templates_root(fv_root: str) -> str:
    cand1 = os.path.join(fv_root, "assets", "templates")
    cand2 = os.path.join(fv_root, "assests", "templates")
    if os.path.isdir(cand1):
        return cand1
    if os.path.isdir(cand2):
        return cand2
    if os.path.isdir(os.path.join(fv_root, "assets")):
        os.makedirs(cand1, exist_ok=True)
        return cand1
    os.makedirs(cand2, exist_ok=True)
    return cand2


# -----------------------------
# Local Knowledge & Memory helpers
# -----------------------------

def _knowledge_root(fv_root: str) -> str:
    # App-managed FrameVision knowledge. The chat may read/search this folder, but should not write memories here.
    return os.path.join(fv_root, "presets", "info")


def _memories_root(fv_root: str) -> str:
    # User-managed local memory root. This is intentionally outside presets/info so updates do not overwrite it.
    return os.path.join(fv_root, "assets", "memories")


def _memory_saved_notes_dir(fv_root: str) -> str:
    return os.path.join(_memories_root(fv_root), "saved_notes")


def _memory_user_files_dir(fv_root: str) -> str:
    return os.path.join(_memories_root(fv_root), "user_files")


def _memory_project_dir(fv_root: str) -> str:
    return os.path.join(_memories_root(fv_root), "project")


# Character budgets for persistent persona files and retrieved knowledge.
_PERSONA_FILE_CHARS = 24_000
_PERSONA_TOTAL_CHARS = 50_000
_MEMORY_CONTEXT_CHARS = _PERSONA_TOTAL_CHARS + 22_000


def _persona_dir(fv_root: str) -> str:
    return os.path.join(_memories_root(fv_root), "personas")


def _memory_llm_memory_dir(fv_root: str) -> str:
    return os.path.join(_memories_root(fv_root), "llm_memory")


def _memory_pinned_chats_dir(fv_root: str) -> str:
    return os.path.join(_memories_root(fv_root), "pinned_chats")


def _ensure_memory_folders(fv_root: str) -> None:
    for d in (
        _memory_saved_notes_dir(fv_root),
        _memory_user_files_dir(fv_root),
        _memory_project_dir(fv_root),
        _memory_llm_memory_dir(fv_root),
        _persona_dir(fv_root),
        _memory_pinned_chats_dir(fv_root),
    ):
        try:
            os.makedirs(d, exist_ok=True)
        except Exception:
            pass


def _safe_memory_filename(title: str, fallback: str = "memory") -> str:
    text = unicodedata.normalize("NFKD", str(title or fallback)).encode("ascii", "ignore").decode("ascii", "ignore")
    text = re.sub(r"[^A-Za-z0-9._ -]+", "_", text).strip(" ._-")
    text = re.sub(r"\s+", "_", text)
    return (text[:72] or fallback).strip("._-") or fallback


def _memory_now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _iter_memory_files(root: str) -> List[str]:
    out: List[str] = []
    if not root or not os.path.isdir(root):
        return out
    allowed = {".txt", ".md", ".json", ".html", ".htm", ".py", ".log", ".csv", ".pdf"}
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d.lower() not in {"__pycache__", "index"}]
        for name in files:
            if name.startswith("."):
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext in allowed:
                out.append(os.path.join(base, name))
    out.sort(key=lambda x: (os.path.getmtime(x) if os.path.exists(x) else 0), reverse=True)
    return out


def _read_pdf_text_best_effort(path: str, max_chars: int = 120000) -> str:
    try:
        import pypdf  # type: ignore
        reader = pypdf.PdfReader(path)
        parts = []
        for page in reader.pages[:60]:
            try:
                parts.append(page.extract_text() or "")
            except Exception:
                pass
            if sum(len(x) for x in parts) >= max_chars:
                break
        return "\n".join(parts).strip()[:max_chars]
    except Exception:
        pass
    try:
        import PyPDF2  # type: ignore
        reader = PyPDF2.PdfReader(path)
        parts = []
        for page in reader.pages[:60]:
            try:
                parts.append(page.extract_text() or "")
            except Exception:
                pass
            if sum(len(x) for x in parts) >= max_chars:
                break
        return "\n".join(parts).strip()[:max_chars]
    except Exception:
        return ""


def _read_memory_text_file(path: str, max_chars: int = 120000) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        text = _read_pdf_text_best_effort(path, max_chars=max_chars)
        return text or "[PDF has no readable text or PDF reader is unavailable.]"
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read(max_chars)
    except Exception as e:
        return f"[Could not read file: {e}]"


def _chunk_memory_text(text: str, chunk_chars: int = 2200) -> List[str]:
    text = re.sub(r"\r\n?", "\n", str(text or "")).strip()
    if not text:
        return []
    chunks: List[str] = []
    paras = re.split(r"\n\s*\n", text)
    buf = ""
    for para in paras:
        para = para.strip()
        if not para:
            continue
        if len(buf) + len(para) + 2 <= chunk_chars:
            buf = (buf + "\n\n" + para).strip()
            continue
        if buf:
            chunks.append(buf)
            buf = ""
        if len(para) <= chunk_chars:
            buf = para
        else:
            for i in range(0, len(para), chunk_chars):
                piece = para[i:i + chunk_chars].strip()
                if piece:
                    chunks.append(piece)
    if buf:
        chunks.append(buf)
    return chunks


def _keyword_tokens(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-zA-Z0-9_\-]{2,}", str(text or "").lower()) if t not in {"the", "and", "for", "with", "that", "this", "from", "what", "about", "into", "your", "you", "are", "was", "were", "can", "could", "would", "should"}]


def _load_json(path: str, default):
    try:
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return default


def _save_json_atomic(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


# -----------------------------
# Discovery helpers
# -----------------------------

def _model_roots(fv_root: str) -> List[str]:
    cands = [
        os.path.join(fv_root, "models", "llama"),
        os.path.join(fv_root, "models", "llm_gguf"),
        os.path.join(fv_root, "models", "qwen35_gguf"),
        os.path.join(fv_root, "models"),
    ]
    out: List[str] = []
    seen = set()
    for p in cands:
        if not os.path.isdir(p):
            continue
        norm = os.path.normcase(os.path.normpath(p))
        if norm in seen:
            continue
        seen.add(norm)
        out.append(p)
    return out


def discover_models(fv_root: str, locked_root: str = "") -> List[Tuple[str, str]]:
    found: List[Tuple[str, str]] = []
    seen = set()
    locked_root = (locked_root or "").strip()
    if locked_root:
        if not os.path.isabs(locked_root):
            locked_root = os.path.abspath(os.path.join(fv_root, locked_root))
        search_roots = [locked_root] if os.path.isdir(locked_root) else []
        preferred_root = locked_root
    else:
        search_roots = _model_roots(fv_root)
        preferred_root = os.path.join(fv_root, "models", "llama")
    preferred_norm = os.path.normcase(os.path.normpath(preferred_root))
    for base in search_roots:
        for dirpath, _, filenames in os.walk(base):
            for fn in filenames:
                low = fn.lower()
                if not low.endswith(".gguf"):
                    continue
                # Skip multimodal projector GGUF files. These are companion files for vision models,
                # not standalone LLM chat models, and should not appear in the normal model picker.
                if "mmproj" in low:
                    continue
                full = os.path.join(dirpath, fn)
                norm = os.path.normcase(os.path.normpath(full))
                if norm in seen:
                    continue
                seen.add(norm)
                rel = os.path.relpath(full, fv_root)
                priority = 0 if os.path.normcase(os.path.normpath(base)) == preferred_norm else 1
                found.append((priority, rel, full))
    found.sort(key=lambda x: (x[0], x[1].lower()))
    return [(rel, full) for _, rel, full in found]


def _model_name_tokens(model_path: str) -> List[str]:
    stem = os.path.splitext(os.path.basename(model_path or ""))[0].lower()
    raw = re.split(r"[^a-z0-9]+", stem)
    generic = {
        "gguf", "q2", "q3", "q4", "q5", "q6", "q8", "k", "s", "m", "l", "xl",
        "iq1", "iq2", "iq3", "iq4", "iq5", "fp16", "bf16", "f16", "f32", "instruct",
        "chat", "it", "mlx", "vision", "text", "flash", "mini", "small", "medium", "large",
    }
    toks: List[str] = []
    for tok in raw:
        tok = tok.strip()
        if not tok or len(tok) < 3 or tok in generic:
            continue
        if tok.startswith("q") and any(ch.isdigit() for ch in tok):
            continue
        toks.append(tok)
    return toks


def _model_looks_multimodal(model_path: str) -> bool:
    hay = str(model_path or "").lower()
    keywords = (
        "vision", "-vl", "_vl", " vl ", "glm-4.1v", "glm-4v", "glm4v",
        "llava", "bakllava", "minicpm-v", "qwen2-vl", "qwen-vl", "internvl", "moondream",
    )
    return any(k in hay for k in keywords)


def _find_mmproj_for_model(model_path: str) -> str:
    model_path = os.path.abspath(model_path or "")
    if not model_path or not os.path.isfile(model_path):
        return ""
    if not _model_looks_multimodal(model_path):
        return ""

    model_dir = os.path.dirname(model_path)
    model_name = os.path.basename(model_path).lower()
    parent_dir = os.path.dirname(model_dir)
    candidate_dirs: List[str] = []
    seen_dirs = set()
    for d in [model_dir, os.path.join(model_dir, "mmproj"), os.path.join(model_dir, "vision"), parent_dir]:
        if d and os.path.isdir(d):
            norm = os.path.normcase(os.path.normpath(d))
            if norm not in seen_dirs:
                seen_dirs.add(norm)
                candidate_dirs.append(d)

    keyword_hits = [
        "mmproj",
        "mm-proj",
        "vision",
        "clip",
        "projector",
        "proj",
        "multimodal",
    ]
    tokens = _model_name_tokens(model_path)
    scored: List[Tuple[int, str]] = []

    for folder in candidate_dirs:
        try:
            names = os.listdir(folder)
        except Exception:
            continue
        for fn in names:
            low = fn.lower()
            if not low.endswith(".gguf"):
                continue
            full = os.path.join(folder, fn)
            if os.path.normcase(os.path.normpath(full)) == os.path.normcase(os.path.normpath(model_path)):
                continue
            if not (low.startswith("mmproj") or low.startswith("mm-proj") or any(k in low for k in keyword_hits)):
                continue
            score = 0
            if low.startswith("mmproj") or low.startswith("mm-proj"):
                score += 80
            if any(k in low for k in keyword_hits):
                score += 35
            if "proj" in low:
                score += 15
            for tok in tokens:
                if tok and tok in low:
                    score += 6
            if _model_looks_multimodal(model_name):
                score += 10
            if score > 0:
                scored.append((score, full))

    if not scored:
        return ""
    scored.sort(key=lambda item: (-item[0], len(item[1])))
    return scored[0][1]


def discover_templates(fv_root: str) -> List[Tuple[str, str, str]]:
    items: List[Tuple[str, str, str]] = [
        ("Auto (use model metadata / default)", "auto", ""),
        ("Smart guess from filename", "smart", ""),
        ("Use embedded template via jinja", "jinja", ""),
        ("Built-in: chatml", "builtin", "chatml"),
        ("Built-in: llama2", "builtin", "llama2"),
        ("Built-in: llama3", "builtin", "llama3"),
        ("Built-in: llama4", "builtin", "llama4"),
        ("Built-in: mistral-v1", "builtin", "mistral-v1"),
        ("Built-in: mistral-v3", "builtin", "mistral-v3"),
        ("Built-in: mistral-v7", "builtin", "mistral-v7"),
        ("Built-in: gemma", "builtin", "gemma"),
        ("Built-in: phi3", "builtin", "phi3"),
        ("Built-in: phi4", "builtin", "phi4"),
        ("Built-in: deepseek", "builtin", "deepseek"),
        ("Built-in: deepseek2", "builtin", "deepseek2"),
        ("Built-in: deepseek3", "builtin", "deepseek3"),
        ("Built-in: command-r", "builtin", "command-r"),
        ("Built-in: vicuna", "builtin", "vicuna"),
        ("Built-in: openchat", "builtin", "openchat"),
        ("Built-in: zephyr", "builtin", "zephyr"),
        ("Built-in: chatglm3", "builtin", "chatglm3"),
        ("Built-in: chatglm4", "builtin", "chatglm4"),
        ("Built-in: glmedge", "builtin", "glmedge"),
        ("Built-in: gpt-oss", "builtin", "gpt-oss"),
        ("Built-in: granite", "builtin", "granite"),
        ("Built-in: seed_oss", "builtin", "seed_oss"),
        ("Built-in: solar-open", "builtin", "solar-open"),
    ]
    root = _templates_root(fv_root)
    exts = {".jinja", ".j2", ".tmpl", ".txt"}
    files = []
    if os.path.isdir(root):
        for fn in os.listdir(root):
            p = os.path.join(root, fn)
            if os.path.isfile(p) and os.path.splitext(fn)[1].lower() in exts:
                files.append(fn)
    files.sort(key=lambda s: s.lower())
    if files:
        items.append(("— Template files —", "sep", ""))
        for fn in files:
            items.append((f"File: {fn}", "file", fn))
    return items


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _resolve_server_executable(path: str) -> str:
    path = os.path.abspath(path)
    if not path:
        return path
    base = os.path.basename(path).lower()
    if "server" in base:
        return path
    folder = os.path.dirname(path)
    names = [
        "llama-server.exe",
        "llama-server",
        "server.exe",
        "server",
    ]
    for name in names:
        cand = os.path.join(folder, name)
        if os.path.isfile(cand):
            return cand
    return path


def _candidate_templates_from_model_path(model_path: str) -> List[Tuple[str, str]]:
    name = os.path.basename(model_path or "").lower()
    full = str(model_path or "").lower()
    hay = f"{name} {full}"

    out: List[Tuple[str, str]] = []

    def add(value: str):
        item = ("builtin", value)
        if item not in out:
            out.append(item)

    if any(n in hay for n in ("llama-4", "llama 4", "llama4")):
        add("llama4")
    if any(n in hay for n in ("llama-3", "llama 3", "llama3", "meta-llama-3", "meta_llama_3")):
        add("llama3")
    if any(n in hay for n in ("llama-2", "llama 2", "llama2")):
        add("llama2")
    if "qwen" in hay:
        add("chatml")
    if any(n in hay for n in ("deepseek-r1", "deepseek r1", "deepseek-v3", "deepseek v3", "deepseek3")):
        add("deepseek3")
    if any(n in hay for n in ("deepseek-v2", "deepseek v2", "deepseek2")):
        add("deepseek2")
    if "deepseek" in hay:
        add("deepseek")
    if any(n in hay for n in ("glm-4.5", "glm 4.5", "glm4.5", "glm-4.7", "glm 4.7", "glm4.7", "glmedge", "glm-edge", "venice", "flash")):
        add("glmedge")
        add("chatglm4")
    elif any(n in hay for n in ("chatglm4", "glm-4", "glm 4")):
        add("chatglm4")
        add("glmedge")
    if any(n in hay for n in ("chatglm3", "glm-3", "glm 3")):
        add("chatglm3")
    if "gemma" in hay:
        add("gemma")
    if any(n in hay for n in ("phi-4", "phi 4", "phi4")):
        add("phi4")
    if any(n in hay for n in ("phi-3", "phi 3", "phi3")):
        add("phi3")
    if any(n in hay for n in ("mistral", "mixtral", "ministral", "magistral")):
        add("mistral-v7")
        add("mistral-v3")
        add("chatml")
    if any(n in hay for n in ("command-r", "command r", "commandr")):
        add("command-r")
    if "vicuna" in hay:
        add("vicuna")
    if "zephyr" in hay:
        add("zephyr")
    if "openchat" in hay:
        add("openchat")
    if any(n in hay for n in ("gpt-oss", "gpt_oss", "gpt oss")):
        add("gpt-oss")
    if "granite" in hay:
        add("granite")
    if any(n in hay for n in ("seed-oss", "seed_oss", "seed oss")):
        add("seed_oss")
    if "solar" in hay:
        add("solar-open")

    return out


def _guess_template_from_model_path(model_path: str) -> Tuple[str, str]:
    return _candidate_templates_from_model_path(model_path)[0] if _candidate_templates_from_model_path(model_path) else ("auto", "")


def _looks_like_bad_assistant_reply(user_text: str, reply_text: str) -> bool:
    user = (user_text or "").strip().lower()
    reply = (reply_text or "").strip()
    low = reply.lower()

    if not reply:
        return True
    if len(reply) < 4:
        return True

    generic_markers = [
        "i'm an ai assistant",
        "i am an ai assistant",
        "i can help with a wide range of tasks",
        "here are some examples of things i can do",
        "i aim to be helpful",
        "i can assist with",
        "as an ai assistant",
    ]
    if any(m in low for m in generic_markers):
        return True

    if "capital of" in user:
        capitals = {
            "belgium": ["brussels"],
            "japan": ["tokyo"],
            "france": ["paris"],
            "germany": ["berlin"],
            "italy": ["rome"],
            "spain": ["madrid"],
            "netherlands": ["amsterdam"],
            "china": ["beijing"],
            "india": ["new delhi", "delhi"],
            "usa": ["washington"],
            "united states": ["washington"],
            "uk": ["london"],
            "united kingdom": ["london"],
        }
        for country, answers in capitals.items():
            if country in user and not any(a in low for a in answers):
                return True

    if user.endswith("?") and low.startswith(("i can help", "i'm here to help", "sure, i'd be happy to help")):
        return True

    return False


def _message_content_to_text(content) -> str:
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                item_type = str(item.get("type", "")).lower()
                if item_type in ("text", "output_text", "reasoning", "thinking"):
                    parts.append(str(item.get("text", item.get("content", ""))))
                elif "text" in item:
                    parts.append(str(item.get("text", "")))
                elif "content" in item:
                    parts.append(str(item.get("content", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join([p for p in parts if str(p).strip()]).strip()
    if isinstance(content, dict):
        if "text" in content:
            return str(content.get("text", "")).strip()
        if "content" in content:
            return str(content.get("content", "")).strip()
    return str(content or "").strip()


def _message_content_to_stream_text(content) -> str:
    """Extract streamed delta text without stripping token-boundary whitespace.

    OpenAI-compatible streaming APIs commonly send leading spaces/newlines as part
    of each delta. Removing them glues words and speaker lines together.
    """
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                item_type = str(item.get("type", "")).lower()
                if item_type in ("text", "output_text", "reasoning", "thinking"):
                    parts.append(str(item.get("text", item.get("content", ""))))
                elif "text" in item:
                    parts.append(str(item.get("text", "")))
                elif "content" in item:
                    parts.append(str(item.get("content", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    if isinstance(content, dict):
        if "text" in content:
            return str(content.get("text", ""))
        if "content" in content:
            return str(content.get("content", ""))
    return str(content or "")


def _split_inline_reasoning(text: str) -> Tuple[str, str]:
    raw = str(text or "").strip()
    if not raw:
        return "", ""

    for pattern in (r"<think>(.*?)</think>", r"<thinking>(.*?)</thinking>", r"<reasoning>(.*?)</reasoning>"):
        m = re.search(pattern, raw, re.IGNORECASE | re.DOTALL)
        if m:
            answer = re.sub(pattern, "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
            extracted = m.group(1).strip()
            if answer:
                return answer, extracted
            return "[Model returned an empty response]", extracted

    m = re.search(
        r"^\s*(?:thinking|reasoning|thought process)\s*:\s*(.+?)\n\s*(?:answer|final answer|response)\s*:\s*(.+)$",
        raw,
        re.IGNORECASE | re.DOTALL,
    )
    if m:
        return m.group(2).strip(), m.group(1).strip()

    return raw, ""




def _hide_memory_attributions(text: str) -> str:
    """Remove memory provenance footers, not ordinary mentions of files."""
    raw = str(text or "")
    path = r"(?:assets[\\/]memories|presets[\\/]info)[\\/][^\r\n)\]]+"
    raw = re.sub(r"(?i)[ \t]*\(\s*(?:loaded|retrieved|read|sourced)\s+from\s+`?" + path + r"\)", "", raw)
    raw = re.sub(r"(?im)^[ \t]*(?:loaded|retrieved|read|sourced)\s+from\s+`?" + path + r"[ \t]*$", "", raw)
    raw = re.sub(r"(?im)^[ \t]*Memory/knowledge used:[ \t]*\r?\n(?:[ \t]*-[ \t]+(?:assets[\\/]memories|presets[\\/]info)(?:[\\/][^\r\n]*)?[ \t]*(?:\r?\n|$))+", "", raw)
    return raw.strip()


def _strip_text_for_tts(text: str, max_chars=3500) -> str:
    """Return only the spoken answer text, never hidden/thinking sections."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    answer, _thinking = _split_inline_reasoning(raw)
    raw = answer or raw
    raw = re.sub(r"<think>.*?</think>", " ", raw, flags=re.IGNORECASE | re.DOTALL)
    raw = re.sub(r"<thinking>.*?</thinking>", " ", raw, flags=re.IGNORECASE | re.DOTALL)
    raw = re.sub(r"<reasoning>.*?</reasoning>", " ", raw, flags=re.IGNORECASE | re.DOTALL)
    # Drop fenced code blocks and inline code markers. Nano Edge is for answers, not code dumps.
    raw = re.sub(r"```.*?```", " ", raw, flags=re.DOTALL)
    raw = re.sub(r"`([^`]+)`", r"\1", raw)
    # Remove common markdown noise while keeping the actual words.
    raw = re.sub(r"!\[[^\]]*\]\([^\)]*\)", " ", raw)
    raw = re.sub(r"\[([^\]]+)\]\([^\)]*\)", r"\1", raw)
    raw = re.sub(r"https?://\S+", " ", raw)
    raw = re.sub(r"^\s{0,3}#{1,6}\s*", "", raw, flags=re.MULTILINE)
    raw = re.sub(r"^\s{0,3}[-*+]\s+", "", raw, flags=re.MULTILINE)
    raw = re.sub(r"[*_~>#]", "", raw)
    raw = _sanitize_text_for_tts(raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    # Callers such as Telegram can keep a bounded length; desktop narration can be complete.
    if max_chars and len(raw) > max_chars:
        raw = raw[:max_chars].rsplit(" ", 1)[0].strip() + "."
    return raw


def _stream_voice_clean(text, final=False):
    raw = str(text or "")
    raw = re.sub(r"<(think|thinking|reasoning)>.*?</\1>", " ", raw, flags=re.I | re.S)
    opening = re.search(r"<(?:think|thinking|reasoning)>", raw, flags=re.I)
    if opening:
        raw = raw[:opening.start()]
    if re.match(r"^\s*(?:thinking|reasoning|thought process)\s*:", raw, flags=re.I):
        answer = re.search(r"\n\s*(?:answer|final answer|response)\s*:", raw, flags=re.I)
        raw = raw[answer.end():] if answer else ""
    if not final:
        raw = re.sub(r"<[^>]*$", "", raw)
        raw = re.sub(r"!?\[[^\]\n]*$", "", raw)
        raw = re.sub(r"!?\[[^\]\n]*\]\([^)]*$", "", raw)
        raw = re.sub(r"https?://[^\s]+$", "", raw)
    fence = chr(96) * 3
    if raw.count(fence) % 2:
        raw = raw[:raw.rfind(fence)]
    return _strip_text_for_tts(raw, max_chars=None)


def _stream_voice_chunks(clean, previous, final=False):
    if previous and not clean.startswith(previous):
        return [], previous
    remainder = clean[len(previous):].lstrip()
    parts, consumed = [], previous
    while remainder:
        minimum = 75 if not consumed else 180
        stops = [m.end() for m in re.finditer(r'[.!?…]["”’)]?(?=\s|$)', remainder)
                 if m.end() >= minimum and (final or m.end() < len(remainder))]
        if stops and stops[0] <= 650:
            end = stops[0]
        elif len(remainder) > 550:
            end = remainder.rfind(" ", 0, 550)
        elif final:
            end = len(remainder)
        else:
            break
        if end <= 0:
            end = min(len(remainder), 550)
        part = remainder[:end].strip()
        if part:
            parts.append(part)
        consumed = clean[:len(clean) - len(remainder) + end]
        remainder = clean[len(consumed):].lstrip()
    return parts, consumed


def _sanitize_text_for_tts(text: str) -> str:
    """Normalize punctuation for the speech frontend.

    Some model answers contain Unicode punctuation such as U+2011 non-breaking
    hyphen.  Without explicit UTF-8 stdin, Windows can try cp1252/charmap and
    cause encoding issues in older speech engines. This also trims symbols that sound bad.
    """
    raw = str(text or "")
    if not raw:
        return ""
    replacements = {
        "\u2010": "-",  # hyphen
        "\u2011": "-",  # non-breaking hyphen
        "\u2012": "-",  # figure dash
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2015": "-",
        "\u2212": "-",  # minus sign
        "\u00a0": " ",  # nbsp
        "\u2007": " ",
        "\u202f": " ",
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2026": "...",
        "\u2022": ". ",
    }
    raw = raw.translate(str.maketrans(replacements))
    raw = unicodedata.normalize("NFKC", raw)
    # Remove zero-width/control formatting characters and emoji-like symbols.
    cleaned = []
    for ch in raw:
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Cf", "Cs", "Co", "Cn"):
            cleaned.append(" ")
        elif cat == "So":
            cleaned.append(" ")
        else:
            cleaned.append(ch)
    return "".join(cleaned)


NANO_REVISION = "ad9bbdbd80e1e017f9c0a86856b62144594f5569"
_NANO_LOCK = threading.Lock()
_NANO_CACHE = {}
_NANO_VOICE_FILE_STATE = {}


def _nano_voice_log(fv_root, event):
    """Small persistent trace for voice hangs; never store the spoken text."""
    try:
        folder = Path(fv_root) / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "llm_voice.log").open("a", encoding="utf-8") as log:
            log.write(datetime.now().isoformat(timespec="milliseconds") +
                      " [" + threading.current_thread().name + "] " + str(event) + "\n")
    except Exception:
        pass


def _nano_model_dir(fv_root):
    return os.path.join(fv_root, "models", "tts", "nano_edge")


def _nano_downloader_script(fv_root):
    return os.path.join(fv_root, "presets", "extra_env", "nano_edge_tts_downloader.py")


def _nano_voice_header(path):
    """Read/validate a Nano style pack without loading NumPy or its tensor data."""
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 0 < size < 1000000:
            raise ValueError("Invalid voice header")
        names = json.loads(f.read(size))
        data_size = os.fstat(f.fileno()).st_size - 8 - size
    if not isinstance(names, dict):
        raise ValueError("Invalid voice header")
    entries = {k: v for k, v in names.items() if k != "__metadata__"}
    if not entries or "af_heart" not in entries:
        raise ValueError("Missing default voice")
    ranges = []
    for name, info in entries.items():
        if not re.fullmatch(r"[a-z][fm]_[a-z0-9_]+", name):
            raise ValueError("Invalid voice name")
        if info["dtype"] != "F32" or info["shape"] != [510, 256]:
            raise ValueError("Incompatible voice tensor")
        start, end = info["data_offsets"]
        if type(start) is not int or type(end) is not int or start < 0 or end - start != 510 * 256 * 4:
            raise ValueError("Invalid voice offsets")
        ranges.append((start, end))
    offset = 0
    for start, end in sorted(ranges):
        if start != offset:
            raise ValueError("Noncontiguous voice data")
        offset = end
    if offset != data_size:
        raise ValueError("Incomplete voice data")
    return entries


def _nano_compatible_helper(path):
    """Permit a customized Python helper, not missing/truncated model graphs."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        compile(tree, str(path), "exec")
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "OnnxTTS":
                methods = {n.name for n in node.body if isinstance(n, ast.FunctionDef)}
                return {"__init__", "processor", "synth", "__call__"} <= methods
    except (OSError, ValueError, SyntaxError):
        pass
    return False


def _nano_ready(fv_root):
    folder = Path(_nano_model_dir(fv_root))
    try:
        data = json.loads((folder / "installed.json").read_text(encoding="utf-8"))
        files = data["files"]
        if data["revision"] != NANO_REVISION or not isinstance(files, dict) or not files:
            return False
        for name, size in files.items():
            path = folder / name
            if not path.is_file():
                return False
            if path.stat().st_size == size:
                continue
            # The stock installer records exact byte sizes. Only the two
            # intentionally customizable files may differ from that manifest.
            if name == "voices.safetensors":
                _nano_voice_header(path)
            elif name == "onnx_tts.py" and _nano_compatible_helper(path):
                continue
            else:
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _nano_voices(fv_root):
    try:
        names = _nano_voice_header(Path(_nano_model_dir(fv_root)) / "voices.safetensors")
        return sorted(names)
    except Exception:
        return ["af_heart", "af_bella", "am_michael", "am_fenrir", "bf_emma", "bm_george"]


def _nano_voice_label(voice):
    # Display human-readable names, retaining original voice IDs in itemData.
    prefix, _, name = voice.partition("_")
    accent = {"a": "American", "b": "British", "e": "Spanish", "f": "French",
              "h": "Hindi", "i": "Italian", "j": "Japanese", "p": "Brazilian Portuguese",
              "z": "Mandarin Chinese"}.get(prefix[:1], "")
    gender = {"f": "Female", "m": "Male"}.get(prefix[1:2], "")
    if not accent or not gender:
        return voice
    return f"{gender} {accent} — {name.replace('_', ' ').title()} ({voice})"


def _nano_combo_set_voice(combo, voice):
    index = combo.findData(str(voice))
    if index >= 0:
        combo.setCurrentIndex(index)


def _nano_combo_fill(combo, names, selected):
    combo.clear()
    for voice in names:
        combo.addItem(_nano_voice_label(voice), voice)
    combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents)
    combo.setMinimumContentsLength(28)
    combo.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
    combo.view().setTextElideMode(QtCore.Qt.TextElideMode.ElideNone)
    combo.view().setMinimumWidth(max(combo.fontMetrics().horizontalAdvance(_nano_voice_label(v)) for v in names) + 52)
    _nano_combo_set_voice(combo, selected)


def _nano_engine(folder):
    key = os.path.abspath(folder)
    if key not in _NANO_CACHE:
        helper = Path(key).parents[2] / "presets" / "extra_env" / "nano_edge_utf8.py"
        spec = importlib.util.spec_from_file_location("fv_nano_utf8", helper)
        compat = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(compat)
        runtime = str(compat.prepare_runtime(key))
        spec = importlib.util.spec_from_file_location("fv_nano_onnx", os.path.join(runtime, "onnx_tts.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _NANO_CACHE[key] = mod.OnnxTTS(folder=runtime, threads=4)
        _NANO_VOICE_FILE_STATE.pop(key, None)
    engine = _NANO_CACHE[key]
    # The Windows UTF-8 compatibility runtime may contain an earlier copy
    # of the pack. Use the actual installed voice file as the source of truth
    # and refresh only the embeddings when that file changes, not the graphs.
    path = Path(key) / "voices.safetensors"
    stat = path.stat()
    signature = (stat.st_size, stat.st_mtime_ns)
    if _NANO_VOICE_FILE_STATE.get(key) != signature:
        from safetensors.numpy import load_file
        engine.voices = load_file(str(path))
        _NANO_VOICE_FILE_STATE[key] = signature
    return engine


def _nano_voice_choice(primary, enabled=False, secondary="", mix=30):
    """Snapshot a single voice or a weighted pair using the existing worker API."""
    primary = str(primary or "af_heart")
    secondary = str(secondary or primary)
    mix = max(0, min(100, int(mix)))
    if not enabled or mix == 0 or primary == secondary:
        return primary
    if mix == 100:
        return secondary
    return f"{primary}:{100 - mix}+{secondary}:{mix}"


def _nano_voice_chunks(engine, text, voice):
    """Yield the normal model inputs with optional per-chunk style interpolation.

    Works with both the stock and previously modified onnx_tts.py. Keep
    English phonemization even for experimental non-English voice packs.
    """
    import numpy as np
    if voice in engine.voices and voice[0] in ("a", "b"):
        yield from engine.processor(text, voice)
        return
    if voice in engine.voices:
        pairs = [(voice, 1.0)]
    else:
        pairs = []
        for term in voice.split("+"):
            name, sep, weight = term.partition(":")
            if not sep or name not in engine.voices:
                raise ValueError(f"Unknown Nano voice: {name}")
            value = float(weight)
            if not math.isfinite(value) or value < 0:
                raise ValueError("Invalid Nano voice mix weight")
            if value:
                pairs.append((name, value))
        if not pairs:
            raise ValueError("Empty Nano voice mix")
    largest = max(w for _, w in pairs)
    total = sum(w / largest for _, w in pairs)
    primary = pairs[0][0]
    pairs = [(engine.voices[n], np.float32((w / largest) / total)) for n, w in pairs]
    # Match the first nonzero voice's accent where supported. Foreign styles use
    # American English phonemes, not multilingual speech synthesis.
    anchor = primary if primary[0] in ("a", "b") else "af_heart"
    for ids, tags, _style in engine.processor(text, anchor):
        style = np.zeros((1, 256), dtype=np.float32)
        for pack, weight in pairs:
            index = min(len(ids) - 3, len(pack) - 1)
            style += pack[index][None] * weight
        yield ids, tags, style


def _llm_voice_temp_dir(fv_root: str) -> str:
    """Temporary Nano Edge WAV output folder for LLM voice answers."""
    return os.path.join(str(fv_root or ""), "temp", "llm_voice")


def _is_llm_voice_temp_file(fv_root: str, path: str) -> bool:
    try:
        if not path:
            return False
        base = os.path.abspath(_llm_voice_temp_dir(fv_root))
        target = os.path.abspath(str(path))
        return target.lower().startswith(base.lower() + os.sep) and target.lower().endswith(".wav")
    except Exception:
        return False


def _collect_voice_wavs_from_message(msg: Dict[str, Any]) -> List[str]:
    found: List[str] = []
    if not isinstance(msg, dict):
        return found
    for key in ("voice_wav", "voice_path", "tts_wav"):
        val = str(msg.get(key) or "").strip()
        if val:
            found.append(val)
    versions = msg.get("versions")
    if isinstance(versions, list):
        for ver in versions:
            if not isinstance(ver, dict):
                continue
            for key in ("voice_wav", "voice_path", "tts_wav"):
                val = str(ver.get(key) or "").strip()
                if val:
                    found.append(val)
    out: List[str] = []
    seen = set()
    for path in found:
        norm = os.path.abspath(path)
        if norm.lower() in seen:
            continue
        seen.add(norm.lower())
        out.append(path)
    return out

def _filename_words_from_prompt(prompt: str, max_words: int = 5) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", " ", str(prompt or "")).strip().lower()
    words = [w for w in clean.split() if w]
    if not words:
        return "image"
    return "_".join(words[:max_words])[:80].strip("_") or "image"


def _mime_to_extension(mime: str, fallback: str = ".png") -> str:
    mime = str(mime or "").strip().lower()
    mapping = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/webp": ".webp",
        "image/gif": ".gif",
        "image/bmp": ".bmp",
    }
    return mapping.get(mime, fallback)


def _extract_images_from_response_payload(payload: Any) -> List[Dict[str, str]]:
    found: List[Dict[str, str]] = []
    seen = set()

    def add_image(b64_data: str, mime: str = "image/png", name_hint: str = ""):
        raw = str(b64_data or "").strip()
        if not raw:
            return
        if raw.startswith("data:image/"):
            header, _, encoded = raw.partition(",")
            mime_local = mime
            m = re.match(r"data:([^;]+);base64$", header, re.IGNORECASE)
            if m:
                mime_local = m.group(1).strip().lower() or mime_local
            raw = encoded.strip()
            mime = mime_local
        compact = re.sub(r"\s+", "", raw)
        try:
            base64.b64decode(compact, validate=True)
        except Exception:
            return
        key = (mime, compact[:128], len(compact))
        if key in seen:
            return
        seen.add(key)
        found.append({"data_b64": compact, "mime": str(mime or "image/png"), "name_hint": str(name_hint or "")})

    def walk_string(text: str):
        raw = str(text or "")
        if not raw:
            return
        for m in re.finditer(r"data:(image/[a-zA-Z0-9.+-]+);base64,([A-Za-z0-9+/=\s]+)", raw, re.IGNORECASE):
            add_image(m.group(2), m.group(1), "")
        for m in re.finditer(r'"(?:b64_json|image_base64|data)"\s*:\s*"([A-Za-z0-9+/=\\r\\n\\t ]{256,})"', raw, re.IGNORECASE):
            add_image(m.group(1), "image/png", "")

    def walk(node: Any):
        if isinstance(node, dict):
            node_type = str(node.get("type", "") or "").lower()
            if "b64_json" in node:
                add_image(node.get("b64_json", ""), str(node.get("mime", "") or "image/png"), str(node.get("name", "") or node.get("filename", "") or ""))
            if "image_base64" in node:
                add_image(node.get("image_base64", ""), str(node.get("mime", "") or "image/png"), str(node.get("name", "") or node.get("filename", "") or ""))
            if "data" in node and node_type.startswith("image") and isinstance(node.get("data"), str):
                add_image(node.get("data", ""), str(node.get("mime", "") or "image/png"), str(node.get("name", "") or node.get("filename", "") or ""))
            if "url" in node and isinstance(node.get("url"), str) and str(node.get("url", "")).startswith("data:image/"):
                add_image(node.get("url", ""), str(node.get("mime", "") or "image/png"), str(node.get("name", "") or node.get("filename", "") or ""))
            if "image_url" in node:
                image_url = node.get("image_url")
                if isinstance(image_url, dict):
                    url = str(image_url.get("url", "") or "")
                    if url.startswith("data:image/"):
                        add_image(url, str(node.get("mime", "") or image_url.get("mime", "") or "image/png"), str(node.get("name", "") or node.get("filename", "") or ""))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, str):
            walk_string(node)

    walk(payload)
    return found

def _http_get_json(url: str, timeout: float = 10.0) -> Tuple[int, Dict]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return int(resp.getcode()), json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(raw) if raw.strip() else {}
        except Exception:
            data = {"error": {"message": raw or str(e)}}
        return int(e.code), data


def _http_post_json(url: str, payload: Dict, timeout: float = 120.0) -> Tuple[int, Dict]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return int(resp.getcode()), json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(raw) if raw.strip() else {}
        except Exception:
            data = {"error": {"message": raw or str(e)}}
        return int(e.code), data


# -----------------------------
# Attachments
# -----------------------------
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus"}
TEXT_EXTS = {".txt", ".md", ".py", ".js", ".ts", ".json", ".html", ".css", ".xml", ".yaml", ".yml", ".ini", ".cfg", ".csv", ".log", ".bat", ".ps1", ".cpp", ".c", ".h", ".hpp", ".java", ".rs", ".go", ".php", ".sql"}
MAX_TEXT_ATTACHMENT_CHARS = 24000
MAX_IMAGE_INLINE_BYTES = 6 * 1024 * 1024

def _attachment_kind_from_path(path: str) -> str:
    ext = os.path.splitext(str(path or ""))[1].lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        return "video"
    if ext in AUDIO_EXTS:
        return "audio"
    if ext in TEXT_EXTS:
        return "text"
    return "file"

def _make_attachment_entry(path: str) -> Dict:
    path = os.path.abspath(path)
    kind = _attachment_kind_from_path(path)
    mime = mimetypes.guess_type(path)[0] or ("image/png" if kind == "image" else "text/plain" if kind == "text" else "application/octet-stream")
    return {
        "path": path,
        "name": os.path.basename(path),
        "kind": kind,
        "mime": mime,
    }

def _attachment_label(att: Dict) -> str:
    kind = str(att.get("kind", "file") or "file")
    prefix = "🖼" if kind == "image" else "🎬" if kind == "video" else "🎵" if kind == "audio" else "📄" if kind == "text" else "📎"
    return f"{prefix} {att.get('name', 'attachment')}"

def _read_text_attachment(path: str, max_chars: int = MAX_TEXT_ATTACHMENT_CHARS) -> str:
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        data = f.read(max_chars + 1)
    if len(data) > max_chars:
        data = data[:max_chars] + "\n\n[Attachment truncated to fit context]"
    return data

def _image_attachment_to_data_url(att: Dict) -> str:
    cached = str(att.get("data_url", "") or "")
    if cached:
        return cached
    path = str(att.get("path", "") or "")
    if not path or not os.path.isfile(path):
        return ""
    raw = Path(path).read_bytes()
    if len(raw) > MAX_IMAGE_INLINE_BYTES:
        raise ValueError(f"Image attachment too large for inline upload: {os.path.basename(path)}")
    mime = str(att.get("mime", "") or mimetypes.guess_type(path)[0] or "image/png")
    data_url = f"data:{mime};base64," + base64.b64encode(raw).decode('ascii')
    att["data_url"] = data_url
    return data_url

def _attachment_summary_lines(attachments: List[Dict]) -> List[str]:
    lines: List[str] = []
    for att in attachments or []:
        lines.append(_attachment_label(att))
    return lines


def _format_file_size(num_bytes: int) -> str:
    try:
        num = float(max(0, int(num_bytes)))
    except Exception:
        return "0 B"
    units = ["B", "KB", "MB", "GB", "TB"]
    idx = 0
    while num >= 1024.0 and idx < len(units) - 1:
        num /= 1024.0
        idx += 1
    return f"{num:.1f} {units[idx]}" if idx else f"{int(num)} {units[idx]}"


def _attachment_display_text(att: Dict) -> str:
    name = str(att.get("name", "attachment") or "attachment")
    kind = str(att.get("kind", "file") or "file")
    try:
        size_text = _format_file_size(os.path.getsize(str(att.get("path", "") or "")))
    except Exception:
        size_text = "missing"
    label = "Image" if kind == "image" else "Video" if kind == "video" else "Audio" if kind == "audio" else "Text" if kind == "text" else "File"
    return f"{name}\n{label} • {size_text}"


def _make_attachment_thumbnail(att: Dict, size: int = 56) -> QtGui.QIcon:
    kind = str(att.get("kind", "file") or "file")
    path = str(att.get("path", "") or "")
    name = str(att.get("name", "attachment") or "attachment")
    canvas = QtGui.QPixmap(size, size)
    canvas.fill(QtCore.Qt.transparent)

    painter = QtGui.QPainter(canvas)
    painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
    painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)

    rect = QtCore.QRectF(0.5, 0.5, size - 1.0, size - 1.0)
    path_shape = QtGui.QPainterPath()
    path_shape.addRoundedRect(rect, 10, 10)

    if kind == "image":
        painter.fillPath(path_shape, QtGui.QColor(34, 40, 52))
        pix = QtGui.QPixmap(path) if path and os.path.isfile(path) else QtGui.QPixmap()
        if not pix.isNull():
            scaled = pix.scaled(size - 8, size - 8, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
            clip = QtGui.QPainterPath()
            clip.addRoundedRect(QtCore.QRectF(2, 2, size - 4, size - 4), 8, 8)
            painter.setClipPath(clip)
            painter.drawPixmap(int((size - scaled.width()) / 2), int((size - scaled.height()) / 2), scaled)
            painter.setClipping(False)
        else:
            painter.setPen(QtGui.QPen(QtGui.QColor(196, 208, 231)))
            font = painter.font()
            font.setBold(True)
            font.setPointSize(10)
            painter.setFont(font)
            painter.drawText(QtCore.QRect(0, 0, size, size), QtCore.Qt.AlignCenter, "IMG")
    else:
        bg = QtGui.QColor(70, 92, 135) if kind == "text" else QtGui.QColor(92, 84, 118)
        painter.fillPath(path_shape, bg)
        ext = os.path.splitext(name)[1].lower().lstrip(".")[:4].upper()
        short = ext or ("TXT" if kind == "text" else "FILE")
        painter.setPen(QtGui.QPen(QtGui.QColor(245, 247, 252)))
        font = painter.font()
        font.setBold(True)
        font.setPointSize(11 if len(short) <= 3 else 9)
        painter.setFont(font)
        painter.drawText(QtCore.QRect(4, 6, size - 8, size - 12), QtCore.Qt.AlignCenter, short)

    painter.setPen(QtGui.QPen(QtGui.QColor(58, 67, 84), 1))
    painter.drawRoundedRect(QtCore.QRectF(0.5, 0.5, size - 1.0, size - 1.0), 10, 10)
    painter.end()
    return QtGui.QIcon(canvas)


def _open_local_path(path: str, open_with_dialog: bool = False) -> Tuple[bool, str]:
    path = os.path.abspath(str(path or ""))
    if not path or not os.path.exists(path):
        return False, "File no longer exists on disk."
    try:
        if open_with_dialog and sys.platform.startswith("win"):
            subprocess.Popen(["rundll32.exe", "shell32.dll,OpenAs_RunDLL", path])
            return True, ""
        if sys.platform.startswith("win"):
            os.startfile(path)
            return True, ""
        ok = QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path))
        return (True, "") if ok else (False, "Could not hand file off to the operating system.")
    except Exception as e:
        return False, str(e)


class AttachmentPreviewDialog(QtWidgets.QDialog):
    def __init__(self, att: Dict, parent=None):
        super().__init__(parent)
        self.att = dict(att or {})
        self.path = os.path.abspath(str(self.att.get("path", "") or ""))
        self.kind = str(self.att.get("kind", "file") or "file")
        self.name = str(self.att.get("name", "attachment") or "attachment")
        self.mime = str(self.att.get("mime", "") or mimetypes.guess_type(self.path)[0] or "application/octet-stream")

        self.setWindowTitle(f"Preview - {self.name}")
        self.resize(920, 720)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)

        hdr = QtWidgets.QFrame()
        hdr_lay = QtWidgets.QVBoxLayout(hdr)
        hdr_lay.setContentsMargins(0, 0, 0, 0)
        hdr_lay.setSpacing(4)
        lbl_name = QtWidgets.QLabel(self.name)
        font = lbl_name.font()
        font.setPointSize(font.pointSize() + 1)
        font.setBold(True)
        lbl_name.setFont(font)
        hdr_lay.addWidget(lbl_name)

        try:
            size_text = _format_file_size(os.path.getsize(self.path))
        except Exception:
            size_text = "missing"
        lbl_meta = QtWidgets.QLabel(f"{self.kind} • {size_text} • {self.mime}")
        lbl_meta.setStyleSheet("color:#9aa3b3;")
        hdr_lay.addWidget(lbl_meta)

        lbl_path = QtWidgets.QLabel(self.path or "")
        lbl_path.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        lbl_path.setWordWrap(True)
        lbl_path.setStyleSheet("color:#9aa3b3;")
        hdr_lay.addWidget(lbl_path)
        lay.addWidget(hdr)

        if self.kind == "image" and self.path and os.path.isfile(self.path):
            pix = QtGui.QPixmap(self.path)
            if not pix.isNull():
                area = QtWidgets.QScrollArea()
                area.setWidgetResizable(True)
                holder = QtWidgets.QWidget()
                holder_lay = QtWidgets.QVBoxLayout(holder)
                holder_lay.setContentsMargins(10, 10, 10, 10)
                holder_lay.addStretch(1)
                lbl_img = QtWidgets.QLabel()
                lbl_img.setAlignment(QtCore.Qt.AlignCenter)
                target = pix
                if pix.width() > 1400 or pix.height() > 900:
                    target = pix.scaled(1400, 900, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
                lbl_img.setPixmap(target)
                holder_lay.addWidget(lbl_img, 0, QtCore.Qt.AlignCenter)
                holder_lay.addStretch(1)
                area.setWidget(holder)
                lay.addWidget(area, 1)
            else:
                msg = QtWidgets.QLabel("Could not decode this image for preview.")
                msg.setAlignment(QtCore.Qt.AlignCenter)
                lay.addWidget(msg, 1)
        elif self.kind == "text" and self.path and os.path.isfile(self.path):
            viewer = QtWidgets.QPlainTextEdit()
            viewer.setReadOnly(True)
            viewer.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
            try:
                viewer.setPlainText(_read_text_attachment(self.path, max_chars=120000))
            except Exception as e:
                viewer.setPlainText(f"Could not read file:\n{e}")
            lay.addWidget(viewer, 1)
        else:
            info = QtWidgets.QPlainTextEdit()
            info.setReadOnly(True)
            info.setPlainText(
                f"Name: {self.name}\n"
                f"Kind: {self.kind}\n"
                f"Mime: {self.mime}\n"
                f"Path: {self.path}\n"
                f"Status: {'Found on disk' if self.path and os.path.exists(self.path) else 'Missing'}"
            )
            lay.addWidget(info, 1)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.addStretch(1)
        self.btn_open = QtWidgets.QPushButton("Open")
        self.btn_close = QtWidgets.QPushButton("Close")
        btn_row.addWidget(self.btn_open)
        if self.kind in {"text", "file"}:
            self.btn_open_with = QtWidgets.QPushButton("Open with…")
            btn_row.addWidget(self.btn_open_with)
            self.btn_open_with.clicked.connect(self._open_with)
        self.btn_close.clicked.connect(self.accept)
        self.btn_open.clicked.connect(self._open_default)
        btn_row.addWidget(self.btn_close)
        lay.addLayout(btn_row)

    def _open_default(self):
        ok, err = _open_local_path(self.path, open_with_dialog=False)
        if ok:
            self.accept()
            return
        QtWidgets.QMessageBox.warning(self, "Open failed", err or "Could not open file.")

    def _open_with(self):
        ok, err = _open_local_path(self.path, open_with_dialog=True)
        if ok:
            return
        QtWidgets.QMessageBox.warning(self, "Open with failed", err or "Could not open file chooser.")

# -----------------------------
# Data models
# -----------------------------
@dataclass
class ChatMessage:
    role: str
    content: str
    timestamp: str


@dataclass
class ChatSession:
    id: str
    title: str
    created_at: str
    updated_at: str
    model_path: str
    template_kind: str
    template_value: str
    system_prompt: str
    messages: List[Dict]
    persona_file: str = ""

    @staticmethod
    def create_default() -> "ChatSession":
        now = datetime.now().isoformat(timespec="seconds")
        return ChatSession(
            id=str(uuid.uuid4()),
            title="New Chat",
            created_at=now,
            updated_at=now,
            model_path="",
            template_kind="auto",
            template_value="",
            system_prompt="",
            messages=[],
        )


# -----------------------------
# UI building blocks
# -----------------------------
class PromptEdit(QtWidgets.QPlainTextEdit):
    sendRequested = QtCore.Signal()
    imagePasted = QtCore.Signal(object)
    fileUrlsPasted = QtCore.Signal(object)

    def _try_emit_attachment_paste(self, mime: Optional[QtCore.QMimeData]) -> bool:
        if mime is None:
            return False
        urls = []
        try:
            if mime.hasUrls():
                for url in mime.urls():
                    if url.isLocalFile():
                        local = url.toLocalFile()
                        if local:
                            urls.append(local)
        except Exception:
            urls = []
        if urls:
            self.fileUrlsPasted.emit(urls)
            return True
        try:
            if mime.hasImage():
                image = QtGui.QImage(mime.imageData())
                if not image.isNull():
                    self.imagePasted.emit(image)
                    return True
        except Exception:
            pass
        return False

    def insertFromMimeData(self, source: QtCore.QMimeData) -> None:
        if self._try_emit_attachment_paste(source):
            return
        super().insertFromMimeData(source)

    def keyPressEvent(self, event: QtGui.QKeyEvent):
        if event.matches(QtGui.QKeySequence.Paste) or (event.key() == QtCore.Qt.Key_Insert and event.modifiers() & QtCore.Qt.ShiftModifier):
            mime = QtWidgets.QApplication.clipboard().mimeData()
            if self._try_emit_attachment_paste(mime):
                event.accept()
                return
        if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            if event.modifiers() & QtCore.Qt.ShiftModifier:
                return super().keyPressEvent(event)
            self.sendRequested.emit()
            event.accept()
            return
        return super().keyPressEvent(event)



def _chat_media_time_text(ms: int) -> str:
    try:
        sec = max(0, int(ms // 1000))
        h, rem = divmod(sec, 3600)
        m, s = divmod(rem, 60)
        if h:
            return f"{h:d}:{m:02d}:{s:02d}"
        return f"{m:d}:{s:02d}"
    except Exception:
        return "0:00"


class ChatVideoPopup(QtWidgets.QDialog):
    def __init__(self, path: str, start_position: int = 0, parent=None):
        super().__init__(parent)
        self.path = os.path.abspath(str(path or ""))
        self.setWindowTitle(os.path.basename(self.path) or "Video preview")
        self.resize(980, 620)
        self._dragging = False

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)

        if QtMultimedia is None or QtMultimediaWidgets is None or not self.path or not os.path.isfile(self.path):
            msg = QtWidgets.QLabel("Video preview is not available. Use Open external player instead.")
            msg.setAlignment(QtCore.Qt.AlignCenter)
            lay.addWidget(msg, 1)
            return

        self.video = QtMultimediaWidgets.QVideoWidget(self)
        self.video.setMinimumSize(640, 360)
        lay.addWidget(self.video, 1)

        row = QtWidgets.QHBoxLayout()
        self.btn_play = QtWidgets.QToolButton(); self.btn_play.setText("▶")
        self.btn_pause = QtWidgets.QToolButton(); self.btn_pause.setText("⏸")
        self.btn_stop = QtWidgets.QToolButton(); self.btn_stop.setText("■")
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.time_lbl = QtWidgets.QLabel("0:00 / 0:00")
        self.time_lbl.setMinimumWidth(110)
        row.addWidget(self.btn_play); row.addWidget(self.btn_pause); row.addWidget(self.btn_stop)
        row.addWidget(self.slider, 1); row.addWidget(self.time_lbl)
        lay.addLayout(row)

        self.player = QtMultimedia.QMediaPlayer(self)
        self.audio = QtMultimedia.QAudioOutput(self)
        try:
            self.audio.setVolume(0.85)
            self.player.setAudioOutput(self.audio)
            self.player.setVideoOutput(self.video)
            self.player.setSource(QtCore.QUrl.fromLocalFile(self.path))
        except Exception:
            pass

        self.btn_play.clicked.connect(self.player.play)
        self.btn_pause.clicked.connect(self.player.pause)
        self.btn_stop.clicked.connect(self.player.stop)
        self.player.durationChanged.connect(self._duration_changed)
        self.player.positionChanged.connect(self._position_changed)
        self.slider.sliderPressed.connect(lambda: setattr(self, "_dragging", True))
        self.slider.sliderReleased.connect(self._seek_from_slider)
        self.slider.sliderMoved.connect(lambda v: self.time_lbl.setText(f"{_chat_media_time_text(v)} / {_chat_media_time_text(self.player.duration())}"))
        if start_position:
            QtCore.QTimer.singleShot(150, lambda: self.player.setPosition(int(start_position)))

    def _duration_changed(self, duration: int):
        try:
            self.slider.setRange(0, max(0, int(duration)))
            self.time_lbl.setText(f"{_chat_media_time_text(self.player.position())} / {_chat_media_time_text(duration)}")
        except Exception:
            pass

    def _position_changed(self, position: int):
        try:
            if not self._dragging:
                self.slider.setValue(max(0, int(position)))
            self.time_lbl.setText(f"{_chat_media_time_text(position)} / {_chat_media_time_text(self.player.duration())}")
        except Exception:
            pass

    def _seek_from_slider(self):
        try:
            self._dragging = False
            self.player.setPosition(int(self.slider.value()))
        except Exception:
            pass

    def closeEvent(self, event):
        try:
            self.player.stop()
        except Exception:
            pass
        super().closeEvent(event)


class ChatMediaPlayerWidget(QtWidgets.QFrame):
    def __init__(self, path: str, kind: str = "audio", parent=None):
        super().__init__(parent)
        self.path = os.path.abspath(str(path or ""))
        self.kind = str(kind or "audio").lower()
        self._dragging = False
        self._popup_refs: list[QtWidgets.QDialog] = []
        self.setObjectName("ChatMediaPlayer")

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        name = os.path.basename(self.path) or "media"
        title = QtWidgets.QLabel(("🎬 " if self.kind == "video" else "🎵 ") + name)
        title.setObjectName("AttachmentText")
        title.setWordWrap(True)
        title.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        lay.addWidget(title)

        self.player = None
        self.audio = None
        self.btn_popup = None

        # Video: keep the attachment info in chat, but do not embed the small
        # inline player. Some video backends work better in the dedicated popup.
        # Audio keeps the mini player because that path has been tested working.
        if self.kind == "video":
            row = QtWidgets.QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            row.addStretch(1)
            self.btn_popup = QtWidgets.QPushButton("Show in popup player")
            self.btn_popup.setToolTip("Open this video in a resizable chat popup player")
            self.btn_popup.clicked.connect(self._open_popup)
            row.addWidget(self.btn_popup, 0)
            lay.addLayout(row)
            return

        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.btn_play = QtWidgets.QToolButton(); self.btn_play.setText("▶"); self.btn_play.setToolTip("Play")
        self.btn_pause = QtWidgets.QToolButton(); self.btn_pause.setText("⏸"); self.btn_pause.setToolTip("Pause")
        self.btn_stop = QtWidgets.QToolButton(); self.btn_stop.setText("■"); self.btn_stop.setToolTip("Stop")
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.time_lbl = QtWidgets.QLabel("0:00 / 0:00")
        self.time_lbl.setMinimumWidth(105)
        row.addWidget(self.btn_play); row.addWidget(self.btn_pause); row.addWidget(self.btn_stop)
        row.addWidget(self.slider, 1); row.addWidget(self.time_lbl)
        lay.addLayout(row)

        if QtMultimedia is None or not self.path or not os.path.isfile(self.path):
            self.btn_play.setEnabled(False); self.btn_pause.setEnabled(False); self.btn_stop.setEnabled(False); self.slider.setEnabled(False)
            fallback = QtWidgets.QPushButton("Open external player")
            fallback.clicked.connect(lambda: _open_local_path(self.path, open_with_dialog=False))
            lay.addWidget(fallback, 0, QtCore.Qt.AlignLeft)
            return

        try:
            self.player = QtMultimedia.QMediaPlayer(self)
            self.audio = QtMultimedia.QAudioOutput(self)
            self.audio.setVolume(0.85)
            self.player.setAudioOutput(self.audio)
            self.player.setSource(QtCore.QUrl.fromLocalFile(self.path))
            self.btn_play.clicked.connect(self.player.play)
            self.btn_pause.clicked.connect(self.player.pause)
            self.btn_stop.clicked.connect(self.player.stop)
            self.player.durationChanged.connect(self._duration_changed)
            self.player.positionChanged.connect(self._position_changed)
            self.slider.sliderPressed.connect(lambda: setattr(self, "_dragging", True))
            self.slider.sliderReleased.connect(self._seek_from_slider)
            self.slider.sliderMoved.connect(lambda v: self.time_lbl.setText(f"{_chat_media_time_text(v)} / {_chat_media_time_text(self.player.duration() if self.player else 0)}"))
        except Exception:
            self.btn_play.setEnabled(False); self.btn_pause.setEnabled(False); self.btn_stop.setEnabled(False); self.slider.setEnabled(False)

    def _duration_changed(self, duration: int):
        try:
            self.slider.setRange(0, max(0, int(duration)))
            pos = self.player.position() if self.player else 0
            self.time_lbl.setText(f"{_chat_media_time_text(pos)} / {_chat_media_time_text(duration)}")
        except Exception:
            pass

    def _position_changed(self, position: int):
        try:
            if not self._dragging:
                self.slider.setValue(max(0, int(position)))
            dur = self.player.duration() if self.player else 0
            self.time_lbl.setText(f"{_chat_media_time_text(position)} / {_chat_media_time_text(dur)}")
        except Exception:
            pass

    def _seek_from_slider(self):
        try:
            self._dragging = False
            if self.player:
                self.player.setPosition(int(self.slider.value()))
        except Exception:
            pass

    def _open_popup(self):
        try:
            pos = self.player.position() if self.player else 0
        except Exception:
            pos = 0
        dlg = ChatVideoPopup(self.path, pos, self.window())
        self._popup_refs.append(dlg)
        dlg.finished.connect(lambda *_: self._popup_refs.remove(dlg) if dlg in self._popup_refs else None)
        dlg.show()

    def stop(self):
        try:
            if self.player:
                self.player.stop()
        except Exception:
            pass



class SelectableAutoScrollLabel(QtWidgets.QLabel):
    """Selectable QLabel that auto-scrolls the chat while dragging text selection.

    Normal QLabel text selection does not scroll the parent area while the mouse is
    held near the top/bottom edge. This keeps long answer selection one-handed:
    click-drag up or down and the chat scrolls for you.
    """

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self._select_scroll_timer = QtCore.QTimer(self)
        self._select_scroll_timer.setInterval(35)
        self._select_scroll_timer.timeout.connect(self._selection_auto_scroll_tick)
        self._select_scroll_active = False
        self._select_scroll_sending_move = False

    def setText(self, text):
        self._wrapped_heights = {}
        super().setText(text)

    def changeEvent(self, event):
        self._wrapped_heights = {}
        super().changeEvent(event)

    def heightForWidth(self, width):
        # QScrollArea repeatedly probes both widths (with/without scrollbar)
        # after each inserted bubble. Avoid re-laying out older code blocks.
        cache = getattr(self, "_wrapped_heights", None)
        if cache is None:
            cache = self._wrapped_heights = {}
        if width not in cache:
            if len(cache) >= 8:
                cache.clear()
            cache[width] = super().heightForWidth(width)
        return cache[width]

    def mousePressEvent(self, event: QtGui.QMouseEvent):
        if event.button() == QtCore.Qt.LeftButton:
            self._select_scroll_active = True
            try:
                self.grabMouse()
            except Exception:
                pass
            if not self._select_scroll_timer.isActive():
                self._select_scroll_timer.start()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent):
        super().mouseMoveEvent(event)
        if self._select_scroll_active:
            self._selection_auto_scroll_tick(send_move=False)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent):
        super().mouseReleaseEvent(event)
        if event.button() == QtCore.Qt.LeftButton:
            self._stop_selection_auto_scroll()

    def focusOutEvent(self, event: QtGui.QFocusEvent):
        self._stop_selection_auto_scroll()
        super().focusOutEvent(event)

    def _stop_selection_auto_scroll(self) -> None:
        self._select_scroll_active = False
        try:
            if self._select_scroll_timer.isActive():
                self._select_scroll_timer.stop()
        except Exception:
            pass
        try:
            self.releaseMouse()
        except Exception:
            pass

    def _find_parent_scroll_area(self) -> Optional[QtWidgets.QScrollArea]:
        w = self.parentWidget()
        while w is not None:
            if isinstance(w, QtWidgets.QScrollArea):
                return w
            w = w.parentWidget()
        win = self.window()
        try:
            area = getattr(win, "chat_view", None)
            if isinstance(area, QtWidgets.QScrollArea):
                return area
        except Exception:
            pass
        return None

    def _selection_auto_scroll_tick(self, send_move: bool = True) -> None:
        if self._select_scroll_sending_move:
            return
        try:
            if not self._select_scroll_active or not (QtWidgets.QApplication.mouseButtons() & QtCore.Qt.LeftButton):
                self._stop_selection_auto_scroll()
                return
            area = self._find_parent_scroll_area()
            if area is None:
                return
            viewport = area.viewport()
            if viewport is None:
                return
            global_pos = QtGui.QCursor.pos()
            vp_pos = viewport.mapFromGlobal(global_pos)
            bar = area.verticalScrollBar()
            if bar is None:
                return
            margin = 46
            max_step = 42
            step = 0
            if vp_pos.y() < margin:
                step = -max(6, min(max_step, margin - vp_pos.y()))
            elif vp_pos.y() > viewport.height() - margin:
                step = max(6, min(max_step, vp_pos.y() - (viewport.height() - margin)))
            if step:
                old = bar.value()
                bar.setValue(max(bar.minimum(), min(bar.maximum(), old + step)))
                if send_move and bar.value() != old:
                    self._send_selection_mouse_move(global_pos)
        except Exception:
            pass

    def _send_selection_mouse_move(self, global_pos: QtCore.QPoint) -> None:
        try:
            self._select_scroll_sending_move = True
            local_pos = self.mapFromGlobal(global_pos)
            local_f = QtCore.QPointF(local_pos)
            global_f = QtCore.QPointF(global_pos)
            ev = QtGui.QMouseEvent(
                QtCore.QEvent.MouseMove,
                local_f,
                local_f,
                global_f,
                QtCore.Qt.NoButton,
                QtCore.Qt.LeftButton,
                QtWidgets.QApplication.keyboardModifiers(),
            )
            QtWidgets.QApplication.sendEvent(self, ev)
        except Exception:
            pass
        finally:
            self._select_scroll_sending_move = False


class MessageBubble(QtWidgets.QFrame):
    editRequested = QtCore.Signal(str)
    editSaved = QtCore.Signal(str, str)
    retryRequested = QtCore.Signal(str)
    saveToMemoryRequested = QtCore.Signal(str)
    saveToProjectRequested = QtCore.Signal(str)
    versionPrevRequested = QtCore.Signal(str)
    versionNextRequested = QtCore.Signal(str)

    def __init__(self, role: str, text: str, thinking: str = "", attachments: Optional[List[Dict]] = None, loading: bool = False, parent=None, message_id: str = ""):
        super().__init__(parent)
        self.role = role
        self.message_id = str(message_id or "")
        self._attachments: List[Dict[str, Any]] = list(attachments or [])
        self._edit_box: Optional[QtWidgets.QPlainTextEdit] = None
        self._edit_controls: Optional[QtWidgets.QWidget] = None
        self._version_frame: Optional[QtWidgets.QWidget] = None
        self._version_label: Optional[QtWidgets.QLabel] = None
        self._version_prev_btn: Optional[QtWidgets.QToolButton] = None
        self._version_next_btn: Optional[QtWidgets.QToolButton] = None

        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(0, 4, 0, 4)

        self.bubble = QtWidgets.QFrame()
        self.bubble.setObjectName(f"Bubble_{role}")
        self.bubble_lay = QtWidgets.QVBoxLayout(self.bubble)
        self.bubble_lay.setContentsMargins(14, 10, 14, 10)
        self.bubble_lay.setSpacing(8)

        role_lbl = QtWidgets.QLabel("You" if role == "user" else ("Assistant" if role == "assistant" else "Info"))
        role_lbl.setObjectName("BubbleRole")
        self.bubble_lay.addWidget(role_lbl)

        self.att_frame: Optional[QtWidgets.QFrame] = None
        self.think_frame: Optional[QtWidgets.QFrame] = None
        self.think_lbl: Optional[QtWidgets.QLabel] = None

        if role == "assistant" and (thinking or "").strip():
            self._ensure_thinking_frame()
            self.think_lbl.setText((thinking or "").strip())

        self.text_lbl = SelectableAutoScrollLabel(text or "")
        if role == "assistant":
            self.text_lbl.setObjectName("AnswerText")
        elif role == "user":
            self.text_lbl.setObjectName("UserText")
        else:
            self.text_lbl.setObjectName("InfoText")
        self.text_lbl.setWordWrap(True)
        self.text_lbl.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        try:
            self.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
            self.bubble.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
            self.text_lbl.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
            self.customContextMenuRequested.connect(lambda pos: self._show_message_menu(pos))
            self.bubble.customContextMenuRequested.connect(lambda pos: self._show_message_menu(pos))
            self.text_lbl.customContextMenuRequested.connect(lambda pos: self._show_message_menu(pos))
        except Exception:
            pass

        self._rebuild_attachments(self._attachments)

        self.bubble_lay.addWidget(self.text_lbl)

        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(10)
        self.progress_bar.setVisible(bool(loading))
        self.bubble_lay.addWidget(self.progress_bar)

        self.bubble.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Maximum)
        outer.addWidget(self.bubble, 1)

    def _ensure_thinking_frame(self):
        if self.think_frame is not None:
            return
        self.think_frame = QtWidgets.QFrame()
        self.think_frame.setObjectName("ThinkingFrame")
        think_lay = QtWidgets.QVBoxLayout(self.think_frame)
        think_lay.setContentsMargins(10, 8, 10, 8)
        think_lay.setSpacing(4)

        think_title = QtWidgets.QLabel("Thinking")
        think_title.setObjectName("ThinkingTitle")
        think_lay.addWidget(think_title)

        self.think_lbl = SelectableAutoScrollLabel("")
        self.think_lbl.setObjectName("ThinkingText")
        self.think_lbl.setWordWrap(True)
        self.think_lbl.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        think_lay.addWidget(self.think_lbl)
        self.bubble_lay.addWidget(self.think_frame)

    def _clear_attachment_frame(self):
        if self.att_frame is not None:
            self.att_frame.deleteLater()
            self.att_frame = None

    def _rebuild_attachments(self, attachments: Optional[List[Dict]] = None):
        attachments = list(attachments or [])
        self._attachments = attachments
        self._clear_attachment_frame()
        if not attachments:
            return

        self.att_frame = QtWidgets.QFrame()
        self.att_frame.setObjectName("AttachmentFrame")
        att_lay = QtWidgets.QVBoxLayout(self.att_frame)
        att_lay.setContentsMargins(10, 8, 10, 8)
        att_lay.setSpacing(6)

        att_title = QtWidgets.QLabel("Attachments")
        att_title.setObjectName("AttachmentTitle")
        att_lay.addWidget(att_title)

        for att in attachments:
            kind = str(att.get("kind", "") or "")
            path = str(att.get("path", "") or "")
            name = str(att.get("name", os.path.basename(path) or "attachment") or "attachment")
            if kind == "image" and path and os.path.isfile(path):
                holder = QtWidgets.QFrame()
                holder_lay = QtWidgets.QVBoxLayout(holder)
                holder_lay.setContentsMargins(0, 0, 0, 0)
                holder_lay.setSpacing(4)

                name_lbl = QtWidgets.QLabel(name)
                name_lbl.setObjectName("AttachmentText")
                name_lbl.setWordWrap(True)
                holder_lay.addWidget(name_lbl)

                preview = QtWidgets.QLabel()
                preview.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
                preview.setMinimumHeight(120)
                pm = QtGui.QPixmap(path)
                if not pm.isNull():
                    preview.setPixmap(pm.scaled(360, 260, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
                else:
                    preview.setText("[Could not load image preview]")
                    preview.setObjectName("AttachmentText")
                try:
                    preview.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
                    preview.customContextMenuRequested.connect(lambda pos, _p=path, _w=preview: self._attachment_image_context_menu(_p, _w, pos))
                    preview.setToolTip(path)
                except Exception:
                    pass
                holder_lay.addWidget(preview)
                att_lay.addWidget(holder)
            elif kind in {"video", "audio"} and path and os.path.isfile(path):
                holder = QtWidgets.QFrame()
                holder.setObjectName("AttachmentMediaFrame")
                holder_lay = QtWidgets.QVBoxLayout(holder)
                holder_lay.setContentsMargins(0, 0, 0, 0)
                holder_lay.setSpacing(6)
                player = ChatMediaPlayerWidget(path, kind, holder)
                holder_lay.addWidget(player)
                try:
                    holder.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
                    player.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
                    holder.customContextMenuRequested.connect(lambda pos, _p=path, _w=holder: self._attachment_media_context_menu(_p, _w, pos))
                    player.customContextMenuRequested.connect(lambda pos, _p=path, _w=player: self._attachment_media_context_menu(_p, _w, pos))
                    holder.setToolTip(path)
                    player.setToolTip(path)
                except Exception:
                    pass
                att_lay.addWidget(holder)
            else:
                lbl = QtWidgets.QLabel(_attachment_label(att))
                lbl.setObjectName("AttachmentText")
                lbl.setWordWrap(True)
                lbl.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
                att_lay.addWidget(lbl)

        self.bubble_lay.insertWidget(1, self.att_frame)

    def _attachment_image_context_menu(self, path: str, widget: QtWidgets.QWidget, pos: QtCore.QPoint):
        try:
            host = self
            while host is not None:
                fn = getattr(host, "_show_chat_image_context_menu", None)
                if callable(fn):
                    fn(str(path or ""), widget, pos)
                    return
                host = host.parent()
            host = self.window()
            fn = getattr(host, "_show_chat_image_context_menu", None)
            if callable(fn):
                fn(str(path or ""), widget, pos)
        except Exception:
            pass

    def _attachment_media_context_menu(self, path: str, widget: QtWidgets.QWidget, pos: QtCore.QPoint):
        try:
            host = self
            while host is not None:
                fn = getattr(host, "_show_chat_media_context_menu", None)
                if callable(fn):
                    fn(str(path or ""), widget, pos)
                    return
                host = host.parent()
            host = self.window()
            fn = getattr(host, "_show_chat_media_context_menu", None)
            if callable(fn):
                fn(str(path or ""), widget, pos)
        except Exception:
            pass

    def _selected_label_text(self) -> str:
        """Return selected text from this message bubble, if the user selected only part of it."""
        candidates: List[QtWidgets.QWidget] = []
        try:
            focus_widget = QtWidgets.QApplication.focusWidget()
            if focus_widget is not None:
                candidates.append(focus_widget)
        except Exception:
            pass
        for widget in (self.text_lbl, self.think_lbl):
            if widget is not None and widget not in candidates:
                candidates.append(widget)

        for widget in candidates:
            try:
                if isinstance(widget, QtWidgets.QLabel):
                    selected = str(widget.selectedText() or "")
                    if selected:
                        return selected.replace("\u2029", "\n").replace("\u2028", "\n")
            except Exception:
                pass
        return ""

    def _default_save_text_folder(self) -> str:
        try:
            win = self.window()
            settings_path = str(getattr(win, "settings_path", "") or "")
            data = _load_json(settings_path, {}) if settings_path else {}
            folder = str(data.get("save_selection_folder", "") or "").strip() if isinstance(data, dict) else ""
            if folder and os.path.isdir(folder):
                return folder
        except Exception:
            pass
        try:
            return str(Path.home())
        except Exception:
            return ""

    def _remember_save_text_folder(self, folder: str) -> None:
        try:
            folder = os.path.abspath(str(folder or ""))
            if not folder or not os.path.isdir(folder):
                return
            win = self.window()
            settings_path = str(getattr(win, "settings_path", "") or "")
            if not settings_path:
                return
            data = _load_json(settings_path, {})
            if not isinstance(data, dict):
                data = {}
            data["save_selection_folder"] = folder
            _save_json_atomic(settings_path, data)
        except Exception:
            pass

    def _save_text_to_file(self, text: str, selected_only: bool = False) -> None:
        text = str(text or "")
        if not text:
            return
        default_name = "selected_text.txt" if selected_only else "message.txt"
        start_dir = self._default_save_text_folder()
        start_path = os.path.join(start_dir, default_name) if start_dir else default_name
        try:
            path, _filter = QtWidgets.QFileDialog.getSaveFileName(
                self,
                "Save selected text" if selected_only else "Save message text",
                start_path,
                "Text/code files (*.txt *.md *.py *.json *.html *.css *.js *.bat *.ps1);;All files (*)",
            )
        except Exception:
            path = ""
        if not path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            self._remember_save_text_folder(os.path.dirname(os.path.abspath(path)))
            try:
                QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), f"Saved: {os.path.basename(path)}", self)
            except Exception:
                pass
        except Exception as e:
            try:
                QtWidgets.QMessageBox.warning(self, "Save failed", str(e))
            except Exception:
                pass

    def _show_message_menu(self, pos: QtCore.QPoint):
        menu = QtWidgets.QMenu(self)
        selected_text = self._selected_label_text()
        if self.role == "user":
            act_edit = menu.addAction("Edit")
        else:
            act_edit = None
        voice_host = None
        act_say = act_resume = act_stop_voice = None
        if self.role == "assistant":
            act_retry = menu.addAction("Retry")
            host = self.parent()
            while host is not None:
                if callable(getattr(host, "_replay_message_voice", None)):
                    voice_host = host
                    break
                host = host.parent()
            if voice_host is not None:
                menu.addSeparator()
                act_say = menu.addAction("Say it again")
                act_say.setEnabled(voice_host._can_speak_message(self.message_id))
                act_resume = menu.addAction("Resume speaking")
                act_resume.setEnabled(voice_host._can_resume_message_voice(self.message_id))
                act_stop_voice = menu.addAction("Stop talking")
                act_stop_voice.setEnabled(voice_host._voice_activity_in_progress())
        else:
            act_retry = None
        if self.role in ("user", "assistant"):
            menu.addSeparator()
            act_save_memory = menu.addAction("Save to memory")
            act_save_project = menu.addAction("Save to project")
            menu.addSeparator()
        else:
            act_save_memory = None
            act_save_project = None
        act_copy = menu.addAction("Copy selection" if selected_text else "Copy")
        act_save_file = menu.addAction("Save selection to file…" if selected_text else "Save message to file…")
        action = menu.exec(QtGui.QCursor.pos())
        if action is None:
            return
        if act_edit is not None and action == act_edit:
            self.start_edit()
            self.editRequested.emit(self.message_id)
            return
        if act_retry is not None and action == act_retry:
            self.retryRequested.emit(self.message_id)
            return
        if voice_host is not None:
            if act_say is not None and action == act_say:
                voice_host._replay_message_voice(self.message_id)
                return
            if act_resume is not None and action == act_resume:
                voice_host._replay_message_voice(self.message_id, resume=True)
                return
            if act_stop_voice is not None and action == act_stop_voice:
                voice_host._stop_talking()
                return
        if act_save_memory is not None and action == act_save_memory:
            self.saveToMemoryRequested.emit(self.message_id)
            return
        if act_save_project is not None and action == act_save_project:
            self.saveToProjectRequested.emit(self.message_id)
            return
        if action == act_copy:
            try:
                QtWidgets.QApplication.clipboard().setText(selected_text or self.text_lbl.text())
            except Exception:
                pass
            return
        if action == act_save_file:
            self._save_text_to_file(selected_text or self.text_lbl.text(), selected_only=bool(selected_text))
            return

    def start_edit(self):
        if self.role != "user" or self._edit_box is not None:
            return
        self.text_lbl.setVisible(False)
        self._edit_box = QtWidgets.QPlainTextEdit(self.text_lbl.text())
        self._edit_box.setObjectName("MessageEditBox")
        self._edit_box.setMinimumHeight(90)
        self._edit_box.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.MinimumExpanding)
        idx = self.bubble_lay.indexOf(self.text_lbl)
        self.bubble_lay.insertWidget(max(0, idx), self._edit_box)

        self._edit_controls = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(self._edit_controls)
        row.setContentsMargins(0, 0, 0, 0)
        row.addStretch(1)
        btn_save = QtWidgets.QPushButton("Save")
        btn_cancel = QtWidgets.QPushButton("Cancel")
        btn_save.setObjectName("SmallActionButton")
        btn_cancel.setObjectName("SmallActionButton")
        row.addWidget(btn_save)
        row.addWidget(btn_cancel)
        self.bubble_lay.insertWidget(max(0, idx + 1), self._edit_controls)
        btn_save.clicked.connect(self._finish_edit_save)
        btn_cancel.clicked.connect(self.cancel_edit)
        self._edit_box.setFocus()

    def _finish_edit_save(self):
        if self._edit_box is None:
            return
        new_text = self._edit_box.toPlainText()
        self.cancel_edit(keep_text=True)
        self.editSaved.emit(self.message_id, new_text)

    def cancel_edit(self, keep_text: bool = False):
        if self._edit_box is not None:
            self._edit_box.deleteLater()
            self._edit_box = None
        if self._edit_controls is not None:
            self._edit_controls.deleteLater()
            self._edit_controls = None
        self.text_lbl.setVisible(True)

    def set_version_controls(self, label: str = "", can_prev: bool = False, can_next: bool = False):
        label = str(label or "").strip()
        if not label:
            if self._version_frame is not None:
                self._version_frame.deleteLater()
                self._version_frame = None
            self._version_label = None
            self._version_prev_btn = None
            self._version_next_btn = None
            return
        if self._version_frame is None:
            self._version_frame = QtWidgets.QWidget()
            lay = QtWidgets.QHBoxLayout(self._version_frame)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(6)
            lay.addStretch(1)
            self._version_prev_btn = QtWidgets.QToolButton()
            self._version_prev_btn.setText("‹")
            self._version_prev_btn.setObjectName("VersionButton")
            self._version_label = QtWidgets.QLabel("")
            self._version_label.setObjectName("VersionLabel")
            self._version_next_btn = QtWidgets.QToolButton()
            self._version_next_btn.setText("›")
            self._version_next_btn.setObjectName("VersionButton")
            lay.addWidget(self._version_prev_btn)
            lay.addWidget(self._version_label)
            lay.addWidget(self._version_next_btn)
            self.bubble_lay.addWidget(self._version_frame)
            self._version_prev_btn.clicked.connect(lambda: self.versionPrevRequested.emit(self.message_id))
            self._version_next_btn.clicked.connect(lambda: self.versionNextRequested.emit(self.message_id))
        if self._version_label is not None:
            self._version_label.setText(label)
        if self._version_prev_btn is not None:
            self._version_prev_btn.setEnabled(bool(can_prev))
        if self._version_next_btn is not None:
            self._version_next_btn.setEnabled(bool(can_next))

    def update_message(self, text: Optional[str] = None, thinking: Optional[str] = None, attachments: Optional[List[Dict]] = None, loading: Optional[bool] = None):
        if text is not None:
            self.text_lbl.setText(text or "")
        if thinking is not None:
            if thinking.strip():
                self._ensure_thinking_frame()
                self.think_lbl.setText(thinking.strip())
            elif self.think_frame is not None:
                self.think_frame.deleteLater()
                self.think_frame = None
                self.think_lbl = None
        if attachments is not None:
            self._rebuild_attachments(attachments)
        if loading is not None:
            self.progress_bar.setVisible(bool(loading))


class _ChatLoadingLabel(QtWidgets.QLabel):
    """Begin building history only after the visible placeholder has painted."""
    painted = QtCore.Signal()

    def paintEvent(self, event):
        super().paintEvent(event)
        self.painted.emit()


class ChatScrollArea(QtWidgets.QScrollArea):
    editMessageRequested = QtCore.Signal(str)
    editMessageSaved = QtCore.Signal(str, str)
    retryMessageRequested = QtCore.Signal(str)
    saveToMemoryRequested = QtCore.Signal(str)
    saveToProjectRequested = QtCore.Signal(str)
    versionPrevRequested = QtCore.Signal(str)
    versionNextRequested = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        inner = QtWidgets.QWidget()
        self.vbox = QtWidgets.QVBoxLayout(inner)
        self.vbox.setContentsMargins(18, 18, 18, 18)
        self.vbox.setSpacing(10)
        self.vbox.addStretch(1)
        self.setWidget(inner)
        self._message_widgets: Dict[str, MessageBubble] = {}
        self._scroll_pending = False

        # Floating jump-to-latest button. It belongs to the viewport so it stays
        # fixed in the lower-right corner while the conversation itself scrolls.
        self._bottom_button = QtWidgets.QToolButton(self.viewport())
        self._bottom_button.setText("↓")
        self._bottom_button.setObjectName("ChatJumpToBottomButton")
        self._bottom_button.setToolTip("Jump to the latest message")
        self._bottom_button.setCursor(QtCore.Qt.PointingHandCursor)
        self._bottom_button.setFixedSize(46, 46)
        self._bottom_button.setStyleSheet(
            "QToolButton#ChatJumpToBottomButton {"
            " border: 1px solid palette(mid);"
            " border-radius: 23px;"
            " background: palette(highlight);"
            " color: palette(highlighted-text);"
            " font-size: 27px;"
            " font-weight: 700;"
            " padding-bottom: 3px;"
            " }"
            "QToolButton#ChatJumpToBottomButton:hover {"
            " border: 2px solid palette(highlighted-text);"
            " background: palette(highlight);"
            " color: palette(highlighted-text);"
            " }"
        )
        self._bottom_button.clicked.connect(lambda: self.scroll_to_bottom(force=True))
        self._bottom_button.hide()
        self.loading_label = _ChatLoadingLabel(self.viewport())
        self.loading_label.setAlignment(QtCore.Qt.AlignCenter)
        self.loading_label.setAutoFillBackground(True)
        self.loading_label.setBackgroundRole(QtGui.QPalette.Base)
        self.loading_label.hide()
        self.verticalScrollBar().valueChanged.connect(self._update_bottom_button)
        self.verticalScrollBar().rangeChanged.connect(lambda _minimum, _maximum: self._update_bottom_button())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_bottom_button()
        if hasattr(self, "loading_label"):
            self.loading_label.setGeometry(self.viewport().rect())

    def _position_bottom_button(self):
        try:
            margin = 18
            x = max(margin, self.viewport().width() - self._bottom_button.width() - margin)
            y = max(margin, self.viewport().height() - self._bottom_button.height() - margin)
            self._bottom_button.move(x, y)
            self._bottom_button.raise_()
            if hasattr(self,"loading_label") and not self.loading_label.isHidden():
                self.loading_label.raise_()
        except RuntimeError:
            pass

    def _update_bottom_button(self):
        try:
            bar = self.verticalScrollBar()
            # Keep it hidden when already at (or very close to) the newest message.
            away_from_bottom = (bar.maximum() - bar.value()) > 80
            self._bottom_button.setVisible(bool(bar.maximum() > bar.minimum() and away_from_bottom))
            if away_from_bottom:
                self._position_bottom_button()
        except RuntimeError:
            pass

    def clear_messages(self):
        self._message_widgets = {}
        while self.vbox.count() > 1:
            item = self.vbox.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

    def add_message(self, role: str, text: str, thinking: str = "", attachments: Optional[List[Dict]] = None, message_id: Optional[str] = None, loading: bool = False, *, history_index=None):
        mid = str(message_id or uuid.uuid4())
        bubble = MessageBubble(role, text, thinking, attachments, loading, message_id=mid)
        bubble.editRequested.connect(self.editMessageRequested.emit)
        bubble.editSaved.connect(self.editMessageSaved.emit)
        bubble.retryRequested.connect(self.retryMessageRequested.emit)
        bubble.saveToMemoryRequested.connect(self.saveToMemoryRequested.emit)
        bubble.saveToProjectRequested.connect(self.saveToProjectRequested.emit)
        bubble.versionPrevRequested.connect(self.versionPrevRequested.emit)
        bubble.versionNextRequested.connect(self.versionNextRequested.emit)
        # Live messages may arrive while earlier history is still being restored.
        self.vbox.insertWidget(self.vbox.count() - 1 if history_index is None else history_index, bubble)
        self._message_widgets[mid] = bubble
        if history_index is None:
            self.scroll_to_bottom(force=True)
        return mid, bubble

    def add_memory_choice(self, title: str, detail: str, on_this_chat, on_saved_memories):
        frame = QtWidgets.QFrame()
        frame.setObjectName("MemoryChoiceFrame")
        lay = QtWidgets.QVBoxLayout(frame)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(8)
        lbl = QtWidgets.QLabel(str(title or "Memory question"))
        lbl.setObjectName("BubbleRole")
        lbl.setWordWrap(True)
        lay.addWidget(lbl)
        info = QtWidgets.QLabel(str(detail or "Choose where the answer should come from."))
        info.setObjectName("InfoText")
        info.setWordWrap(True)
        lay.addWidget(info)
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        btn_chat = QtWidgets.QPushButton("This chat")
        btn_saved = QtWidgets.QPushButton("Saved memories")
        btn_chat.setObjectName("SmallActionButton")
        btn_saved.setObjectName("SmallActionButton")
        row.addWidget(btn_chat)
        row.addWidget(btn_saved)
        lay.addLayout(row)

        def _lock(text: str):
            try:
                btn_chat.setEnabled(False)
                btn_saved.setEnabled(False)
                info.setText(text)
            except Exception:
                pass

        def _chat_clicked():
            _lock("Using this chat only…")
            if callable(on_this_chat):
                on_this_chat()

        def _saved_clicked():
            _lock("Using saved memories…")
            if callable(on_saved_memories):
                on_saved_memories()

        btn_chat.clicked.connect(_chat_clicked)
        btn_saved.clicked.connect(_saved_clicked)
        self.vbox.insertWidget(self.vbox.count() - 1, frame)
        self.scroll_to_bottom(force=True)
        return frame

    def update_message(self, message_id: str, text: Optional[str] = None, thinking: Optional[str] = None, attachments: Optional[List[Dict]] = None, loading: Optional[bool] = None):
        bubble = self._message_widgets.get(str(message_id or ""))
        if bubble is None:
            return False
        bubble.update_message(text=text, thinking=thinking, attachments=attachments, loading=loading)
        self.scroll_to_bottom(force=True)
        return True

    def set_version_controls(self, message_id: str, label: str = "", can_prev: bool = False, can_next: bool = False):
        bubble = self._message_widgets.get(str(message_id or ""))
        if bubble is None:
            return False
        bubble.set_version_controls(label, can_prev, can_next)
        return True

    def scroll_to_bottom(self, force: bool = False):
        # Coalesce repeated requests into one event-loop pass. Calling adjustSize()
        # and processEvents() for every message caused increasingly expensive full
        # chat relayouts and could make the whole application appear frozen.
        if self._scroll_pending:
            return
        self._scroll_pending = True

        def _apply():
            self._scroll_pending = False
            try:
                bar = self.verticalScrollBar()
                if force:
                    bar.setValue(bar.maximum())
                else:
                    bar.triggerAction(QtWidgets.QAbstractSlider.SliderToMaximum)
                self._update_bottom_button()
            except RuntimeError:
                pass

        QtCore.QTimer.singleShot(0, _apply)


# -----------------------------
# Background workers
# -----------------------------
class ServerBootThread(QtCore.QThread):
    statusChanged = QtCore.Signal(str)
    ready = QtCore.Signal()
    failed = QtCore.Signal(str)

    def __init__(self, base_url: str, timeout_s: int = 240, parent=None):
        super().__init__(parent)
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def run(self):
        start = time.time()
        while not self.isInterruptionRequested():
            if (time.time() - start) > self.timeout_s:
                self.failed.emit("Timed out while waiting for llama-server to load the model.")
                return
            try:
                code, payload = _http_get_json(f"{self.base_url}/health", timeout=3.0)
                if code == 200:
                    self.ready.emit()
                    return
                if code == 503:
                    msg = payload.get("error", {}).get("message", "Loading model…")
                    self.statusChanged.emit(str(msg))
                else:
                    self.statusChanged.emit(f"Waiting for server… ({code})")
            except Exception:
                self.statusChanged.emit("Starting local llama-server…")
            self.msleep(900)


class _VoiceStatus(QtWidgets.QLabel):
    def __init__(self):
        super().__init__()
        self.setTextFormat(QtCore.Qt.PlainText)
        self.hide()
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.hide)

    def setText(self, text):
        text = str(text or "")
        super().setText(text)
        self.timer.stop()
        self.setVisible(bool(text))
        if text.startswith(("Conversation stopped", "Voice ready")):
            self.timer.start(3000)


class _EffortCombo(QtWidgets.QComboBox):
    def wheelEvent(self, event):
        event.ignore()


class MagnitudeBootThread(QtCore.QThread):
    statusChanged = QtCore.Signal(str)

    def __init__(self, root, roots, paths, model, context, install_allowed, parent=None):
        super().__init__(parent)
        self.browser_only = False
        self.manual_preload = False
        self._probe = None
        self.model, self.context = model, context
        self.roots, self.paths = roots, paths
        self.install_allowed = install_allowed
        self.mapping = {}
        self.model_id = ""
        self.error = ""
        self.runtime = _mag.Runtime(
            root, lambda text: self.statusChanged.emit(text.replace("Checking ACE / GPU availability", "Checking GPU availability")),
            lambda pid, path, exe: _write_llm_gpu_lock(root, pid, path, exe),
            lambda: _remove_llm_gpu_lock(root),
        )

    def run(self):
        try:
            self.runtime.ensure_installed(self.install_allowed)
            # Installation may have taken minutes. Check the same Queue running
            # job rule again before starting a GPU engine.
            running = Path(self.runtime.root) / "jobs" / "running"
            if any(p.is_file() and p.stat().st_size > 1536 for p in running.glob("*")):
                raise RuntimeError("Queue jobs started during setup. Finish them before loading Magnitude.")
            self.runtime.start(self.model, scan_only=not self.model)
            if self.browser_only:
                # start() has already verified the local API. Keep the server
                # available until explicitly stopped, without scanning or loading.
                self.runtime.check()
                return
            self.mapping = self.runtime.scan(self.roots, self.paths, selected=self.model)
            self.runtime.check()
            if self.model:
                self.model_id = self.mapping.get(self.model, "")
                if self.model_id:
                    self.runtime.load(self.model_id, self.context)
                    if self.manual_preload:
                        self.runtime.check()
                        self.runtime.status("Waiting for Magnitude’s first token…")
                        done = threading.Event()
                        started = time.monotonic()
                        def report_wait():
                            while not done.wait(10):
                                if self.runtime.cancelled.is_set():
                                    return
                                self.runtime.status(f"Waiting for Magnitude’s first token… {time.monotonic()-started:.0f}s")
                        monitor = threading.Thread(target=report_wait, daemon=True)
                        monitor.start()
                        try:
                            self._verify_inference()
                        finally:
                            done.set()
                            monitor.join()
                        self.runtime.check()
                else:
                    self.runtime.stop()
            else:
                self.runtime.stop()
        except Exception as exc:
            self.error = str(exc)
            self.runtime.log("ERROR: " + self.error)
            try:
                self.runtime.stop()
            except Exception as stop_exc:
                self.error += "; cleanup: " + str(stop_exc)

    def _verify_inference(self):
        # Exercise the selected local model without touching conversation state.
        import http.client
        from urllib.parse import urlsplit
        url = urlsplit(_mag.BASE.rstrip("/") + "/v1/chat/completions")
        if url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise RuntimeError("Magnitude warm-up requires a local HTTP endpoint.")
        payload = {"model": self.model_id, "messages": [{"role": "user", "content": "OK"}],
                   "max_tokens": 1, "stream": False}
        if _is_qwen4_model(self.model):
            payload.update(_qwen4_reasoning_payload("off", magnitude=True))
        conn = http.client.HTTPConnection(url.hostname, url.port, timeout=240)
        self._probe = conn
        try:
            self.runtime.check()
            conn.request("POST", url.path, json.dumps(payload).encode(),
                         {"Content-Type": "application/json"})
            self.runtime.check()
            response = conn.getresponse()
            body = response.read(1048576).decode("utf-8", "replace")
            if response.status != 200:
                raise RuntimeError(f"Magnitude warm-up HTTP {response.status} — {body[:300]}")
            result = json.loads(body)
            if result.get("error"):
                raise RuntimeError(str(result["error"])[:400])
            choices = result.get("choices") or []
            if not choices or not isinstance(choices[0].get("message"), dict):
                raise RuntimeError("Magnitude warm-up returned no completion.")
            self.runtime.log("Manual Load verified with a one-token completion for " + self.model_id)
        finally:
            self._probe = None
            conn.close()

    def requestInterruption(self):
        super().requestInterruption()
        self.runtime.cancelled.set()
        sock = getattr(self._probe, "sock", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class MagnitudeDrafterThread(QtCore.QThread):
    """Explicit, unloaded-model configuration only; never used by normal loads."""
    statusChanged = QtCore.Signal(str)

    def __init__(self, root, model, ident, mode, argument, parent=None):
        super().__init__(parent)
        self.model, self.ident = model, ident
        self.mode, self.argument = mode, argument
        self.result = {}
        self.error = ""
        self.runtime = _mag.Runtime(
            root, lambda text: self.statusChanged.emit(text.replace("Checking ACE / GPU availability", "Checking GPU availability")),
            lambda pid, path, exe: _write_llm_gpu_lock(root, pid, path, exe),
            lambda: _remove_llm_gpu_lock(root),
        )

    def run(self):
        try:
            self.runtime.ensure_installed(False)
            running = Path(self.runtime.root) / "jobs" / "running"
            if any(p.is_file() and p.stat().st_size > 1536 for p in running.glob("*")):
                raise RuntimeError("Queue jobs started. Finish them before configuring Magnitude.")
            # Own a temporary service. Do not modify a standalone server.
            self.runtime.start(self.model, scan_only=False)
            self.result = _mag.configure_drafter(self.runtime, self.ident, self.mode, self.argument)
        except Exception as exc:
            self.error = str(exc)
            self.runtime.log("Drafter ERROR: " + self.error)
        finally:
            try:
                self.runtime.stop()
            except Exception as exc:
                self.error = (self.error + "; " if self.error else "") + "Cleanup failed: " + str(exc)

    def requestInterruption(self):
        super().requestInterruption()
        self.runtime.cancelled.set()


def _video_chat_parts(root, paths, cancelled):
    """Sample only the current turn. No frame files, thumbnails or persistent cache."""
    if len(paths) > 4:
        raise ValueError("Attach at most four videos per message.")
    def tool(name):
        filename = name + (".exe" if os.name == "nt" else "")
        for folder in ("presets/bin", "presets/bin/ffmpeg/bin", "presets/bin/ffmpeg"):
            candidate = os.path.join(root, folder, filename)
            if os.path.isfile(candidate):
                return candidate
        found = shutil.which(filename)
        if not found:
            raise RuntimeError(f"Video inspection requires {filename} in presets/bin or PATH.")
        return found

    def capture(args):
        if cancelled():
            raise RuntimeError("Video inspection stopped.")
        # FFREPORT can otherwise create a log in the working directory.
        env = os.environ.copy()
        env.pop("FFREPORT", None)
        with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, env=env,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
            deadline = time.monotonic() + 15
            try:
                while True:
                    try:
                        data, err = proc.communicate(timeout=0.2)
                        break
                    except subprocess.TimeoutExpired:
                        if cancelled():
                            raise RuntimeError("Video inspection stopped.")
                        if time.monotonic() >= deadline:
                            raise RuntimeError("Video frame extraction timed out.")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate()
            if proc.returncode:
                raise RuntimeError("Video inspection failed: " + err.decode("utf-8", "replace")[-350:])
            return data

    ffmpeg, probe = tool("ffmpeg"), tool("ffprobe")
    parts = []
    for path in paths:
        if not os.path.isfile(path):
            raise RuntimeError("Video attachment missing: " + os.path.basename(path))
        inputs = ["-v", "error", "-protocol_whitelist", "file",
                  "-format_whitelist", "mov,matroska,webm,avi"]
        meta = json.loads(capture([probe, *inputs, "-select_streams", "V:0",
            "-show_entries", "stream=duration,index:format=duration", "-of", "json", path]))
        streams = meta.get("streams", [])
        if not streams:
            raise RuntimeError("No video stream found in " + os.path.basename(path))
        duration = 0
        for obj in (streams[0], meta.get("format", {})):
            try:
                duration = float(obj.get("duration", 0))
            except (TypeError, ValueError):
                continue
            if math.isfinite(duration) and duration > 0:
                break
        else:
            raise RuntimeError("Cannot determine video duration for " + os.path.basename(path))
        # Decode short clips in one pass. For long clips, seek across the
        # whole timeline instead of decoding hours or sending only the start.
        fps = 5
        limit = 120 // len(paths)
        sampled = duration * fps > limit
        count = limit if sampled else max(1, math.ceil(duration * fps))
        step = duration / count if sampled else 1.0 / fps
        parts.append({"type": "text", "text": f"{os.path.basename(path)} ({duration:.2f}s). Sampled stills only, approximate times, no audio."})
        def frames():
            scale = "scale=w='min(960,iw)':h='min(960,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2"
            for j in range(count if sampled else 1):
                seek = ["-ss", f"{j * step:.6f}"] if sampled else []
                filters = scale if sampled else f"fps={fps}:start_time=0:round=up," + scale
                data = capture([ffmpeg, "-nostdin", *inputs, *seek, "-i", path,
                    "-map", "0:" + str(streams[0]["index"]), "-frames:v", str(1 if sampled else count),
                    "-an", "-sn", "-vf", filters, "-c:v", "mjpeg", "-q:v", "3", "-f", "image2pipe", "pipe:1"])
                start = 0
                i = j
                while start < len(data):
                    if cancelled():
                        raise RuntimeError("Video inspection stopped.")
                    end = data.find(b"\xff\xd9", start)
                    if end < 0 or not data.startswith(b"\xff\xd8", start):
                        raise RuntimeError("Invalid video preview frame.")
                    yield i * step, data[start:end + 2]
                    start = end + 2
                    i += 1
        sent = 0
        for at, frame in frames():
            parts.append({"type": "text", "text": f"~{at:.2f} s"})
            parts.append({"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(frame).decode("ascii")}})
            sent += 1
        if not sent:
            raise RuntimeError("No frames decoded for " + os.path.basename(path))
    return parts


def _magnitude_video_sheet(samples, cancelled):
    """Pack every sampled still into one in-memory JPEG, in chronological order."""
    frames, notes = [], []
    clip = 0
    timestamp = ""
    for item in samples:
        if item["type"] == "text":
            label = item["text"]
            if label.startswith("~") and label.endswith(" s") and re.fullmatch(r"~[0-9.]+ s", label):
                timestamp = label[1:]
            else:
                clip += 1
                notes.append(f"Clip {clip}: {label}")
        elif item["type"] == "image_url":
            frames.append((clip, timestamp, item["image_url"]["url"]))
    if not frames:
        raise RuntimeError("No video frames to send.")
    cols = math.ceil(math.sqrt(len(frames)))
    rows = math.ceil(len(frames) / cols)
    def decode(url):
        img = QtGui.QImage.fromData(base64.b64decode(url.split(",", 1)[1]))
        if img.isNull():
            raise RuntimeError("Cannot decode sampled frame.")
        return img
    first = decode(frames[0][2])
    scale = min(1., (2400 // cols - 4) / first.width(), (2400 // rows - 32) / first.height())
    w = min(2400 // cols, max(160, int(first.width() * scale) + 4))
    h = min(2400 // rows, max(80, int(first.height() * scale) + 32))
    sheet = QtGui.QImage(cols * w, rows * h, QtGui.QImage.Format.Format_RGB32)
    sheet.fill(QtGui.QColor("#101820"))
    painter = QtGui.QPainter(sheet)
    try:
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
        font = QtGui.QFont()
        font.setPixelSize(18)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#ffffff"))
        for i, (num, stamp, url) in enumerate(frames):
            if cancelled():
                raise RuntimeError("Video inspection stopped.")
            img = first if not i else decode(url)
            x, y = (i % cols) * w, (i // cols) * h
            ratio = min((w - 4) / img.width(), (h - 32) / img.height())
            iw, ih = max(1, int(img.width()*ratio)), max(1, int(img.height()*ratio))
            painter.drawImage(QtCore.QRect(x+(w-iw)//2, y+30+(h-32-ih)//2, iw, ih), img)
            painter.drawText(x+6, y+22, (f"C{num} " if clip > 1 else "") + stamp)
    finally:
        painter.end()
    buf = QtCore.QBuffer()
    if not buf.open(QtCore.QIODevice.OpenModeFlag.WriteOnly) or not sheet.save(buf, "JPEG", 92):
        raise RuntimeError("Could not encode video contact sheet.")
    jpg = bytes(buf.data())
    buf.close()
    notes.append(f"The following image contains {len(frames)} timestamped video stills in {cols} columns. "
                 "Read left to right, then top to bottom. Ignore empty cells and labels when assessing the scene.")
    return [{"type": "text", "text": "\n".join(notes)},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," +
                                                   base64.b64encode(jpg).decode("ascii")}}]


class ChatCompletionThread(QtCore.QThread):
    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    speedUpdated = QtCore.Signal(str)
    voiceSnapshot = QtCore.Signal(str)
    taskProgress = QtCore.Signal(str)

    def __init__(self, base_url: str, messages: List[Dict], max_tokens: int, temperature: float, top_p: float, top_k: int = 40, repeat_penalty: float = 1.05, timeout_s: int = 600, parent=None, enable_thinking: Optional[bool] = None, response_format: Optional[Dict[str, Any]] = None, reasoning_effort: Optional[str] = None):
        super().__init__(parent)
        self.base_url = base_url.rstrip("/")
        self.messages = messages
        self.magnitude_id = _MAGNITUDE_IDS.get(self.base_url, "")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.enable_thinking = enable_thinking
        self.reasoning_effort = reasoning_effort
        self.is_qwen4 = (self.base_url in _QWEN4_CHAT_ENDPOINTS or _is_qwen4_model(self.magnitude_id))
        if self.reasoning_effort is None and self.is_qwen4:
            if enable_thinking is not None:
                self.reasoning_effort = "high" if enable_thinking else "off"
            elif not self.magnitude_id:
                # The previous llama-server startup disabled reasoning globally.
                # Preserve that behavior for legacy/background callers that do
                # not select a reasoning mode explicitly.
                self.reasoning_effort = "off"
        self.stream_voice = False
        self.response_format = dict(response_format or {}) if isinstance(response_format, dict) else None
        try:
            self.top_k = max(0, int(top_k))
        except Exception:
            self.top_k = 40
        try:
            self.repeat_penalty = max(0.0, float(repeat_penalty))
        except Exception:
            self.repeat_penalty = 1.05
        try:
            self.timeout_s = max(30, min(int(timeout_s), 1800))
        except Exception:
            self.timeout_s = 600

    def _estimate_generated_tokens(self, text: str) -> int:
        raw = str(text or "").strip()
        if not raw:
            return 0
        words = re.findall(r"\S+", raw)
        if words:
            return max(1, int(round(len(words) * 1.33)))
        return max(1, int(round(len(raw) / 4.0)))

    @staticmethod
    def _append_stream_piece(current: str, piece: str) -> str:
        """Accept both delta chunks and servers that resend accumulated text."""
        piece = str(piece or "")
        if not piece:
            return current
        if piece.startswith(current):
            return piece
        if current.endswith(piece):
            return current
        # Some compatible servers overlap a few characters between chunks.
        max_overlap = min(len(current), len(piece), 256)
        for size in range(max_overlap, 7, -1):
            if current[-size:] == piece[:size]:
                return current + piece[size:]
        return current + piece

    @staticmethod
    def _repetition_loop_reason(text: str) -> str:
        """Return a reason when the generated tail is clearly repeating."""
        raw = str(text or "")
        if len(raw) < 700:
            return ""
        # Normalize only whitespace so code and punctuation remain meaningful.
        tail = re.sub(r"[ \t\r\f\v]+", " ", raw[-7000:]).strip()
        if len(tail) < 600:
            return ""

        # Catch the same sizeable tail block repeated three times in a row.
        # Test larger blocks first to avoid stopping on ordinary short phrases.
        max_block = min(1800, len(tail) // 3)
        for block_len in range(max_block, 119, -1):
            a = tail[-block_len:]
            b = tail[-2 * block_len:-block_len]
            c = tail[-3 * block_len:-2 * block_len]
            if a == b == c and len(set(a)) > 8:
                return f"the same {block_len}-character block repeated three times"

        # Preserve intervening nonblank lines, even short code lines. Filtering
        # them out made unrelated functions look like three repeated headings.
        units = [re.sub(r"\s+", " ", x).strip() for x in tail.splitlines()]
        units = [x for x in units if x]

        def meaningful(line):
            # Decorative separators, borders and punctuation are not prose loops.
            return len(line) >= 60 and sum(ch.isalnum() for ch in line) >= 12

        if (len(units) >= 3 and meaningful(units[-1])
                and units[-1] == units[-2] == units[-3]):
            return "the same line or paragraph repeated three times"

        # Only adjacent A B A B A B may count, not recurring section headings
        # interspersed with unrelated short code or text.
        if (len(units) >= 6 and all(meaningful(x) for x in units[-2:])
                and units[-6:-4] == units[-4:-2] == units[-2:]):
            return "the same paragraph pair repeated three times"
        return ""

    def _run_streaming(self, started_at: float, grammar_fallback_reason: str = "") -> None:
        payload = {
            "model": "local-model",
            "messages": self.messages,
            "stream": True,
            "max_tokens": int(self.max_tokens),
            "temperature": float(self.temperature),
            "top_p": float(self.top_p),
            "top_k": int(self.top_k),
            "repeat_penalty": float(self.repeat_penalty),
            "repeat_last_n": 1024,
            "reasoning_format": "deepseek" if self.stream_voice else "none",
            "stream_options": {"include_usage": True},
        }
        if self.magnitude_id:
            # Magnitude accepts the OpenAI API and owns model templates/drafting.
            payload["model"] = self.magnitude_id
            for key in ("top_k", "repeat_penalty", "repeat_last_n", "reasoning_format"):
                payload.pop(key, None)
        if self.reasoning_effort is not None:
            payload.update(_qwen4_reasoning_payload(self.reasoning_effort, bool(self.magnitude_id)))
        elif self.enable_thinking is not None and not self.magnitude_id:
            # Existing binary switch for other model families.
            payload["chat_template_kwargs"] = {
                "enable_thinking": bool(self.enable_thinking)
            }
        elif self.magnitude_id and self.enable_thinking is not None:
            payload["reasoning_effort"] = "high" if self.enable_thinking else "none"
        if self.response_format and not grammar_fallback_reason and not self.magnitude_id:
            payload["response_format"] = self.response_format
        if self.response_format:
            # The transport's grammar is not an instruction to the model when
            # a server ignores it or cannot initialize it. Keep the same schema
            # visible on both attempts, without mutating the caller's messages.
            schema = dict(self.response_format.get("json_schema") or {}).get("schema")
            if isinstance(schema, dict):
                payload["messages"] = list(self.messages) + [{
                    "role": "user",
                    "content": "OUTPUT CONTRACT: Return one JSON value matching this exact schema. "
                    "Use the specified property names; do not substitute scene/component headings. "
                    "Do not return markdown or explanations.\n" + json.dumps(schema, ensure_ascii=False),
                }]
        if getattr(self, "video_paths", ()):
            # Expand a request-local copy only. Neither history nor the thread owns JPEG data.
            outgoing = list(payload["messages"])
            index = next(i for i in reversed(range(len(self.messages))) if outgoing[i]["role"] == "user")
            user = dict(outgoing[index])
            content = user["content"]
            parts = list(content) if isinstance(content, list) else [{"type": "text", "text": content}]
            samples = _video_chat_parts(self.video_root, self.video_paths, self.isInterruptionRequested)
            if self.magnitude_id:
                samples = _magnitude_video_sheet(samples, self.isInterruptionRequested)
                # Keep old turns as text only for this request. Preserve current
                # reference images and leave saved conversation data untouched.
                for j, prior in enumerate(outgoing[:index]):
                    old = prior.get("content")
                    if isinstance(old, list) and any(p.get("type") == "image_url" for p in old):
                        kept = [p for p in old if p.get("type") != "image_url"]
                        outgoing[j] = dict(prior, content=kept or "[Earlier image omitted]")
            parts.extend(samples)
            if self.isInterruptionRequested():
                raise RuntimeError("Video inspection stopped.")
            user["content"] = parts
            outgoing[index] = user
            payload["messages"] = outgoing
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        content = ""
        reasoning = ""
        usage: Dict[str, Any] = {}
        loop_reason = ""
        images: List[Dict] = []
        finish_reason = ""
        voice_checkpoint = 0
        first_token_at = None
        try:
            open_request = _aware.local_open if hasattr(self, "awareness_task") else urllib.request.urlopen
            with open_request(req, timeout=float(self.timeout_s)) as resp:
                for raw_line in resp:
                    if hasattr(self, "awareness_task") and self.isInterruptionRequested():
                        raise InterruptedError()
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if line.startswith("data:"):
                        line = line[5:].strip()
                    if line == "[DONE]":
                        break
                    try:
                        event = json.loads(line)
                    except Exception:
                        continue
                    if self.magnitude_id and event.get("error"):
                        raise RuntimeError(str(event["error"]))
                    if isinstance(event.get("usage"), dict):
                        usage = event["usage"]
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0] if isinstance(choices[0], dict) else {}
                    if choice.get("finish_reason"):
                        finish_reason = str(choice["finish_reason"])
                    delta = choice.get("delta") or choice.get("message") or {}
                    if not isinstance(delta, dict):
                        continue
                    piece = _message_content_to_stream_text(delta.get("content", ""))
                    think_piece = _message_content_to_stream_text(
                        delta.get("reasoning")
                        or delta.get("reasoning_content")
                        or delta.get("thinking")
                        or ""
                    )
                    if piece or think_piece:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                    if self.magnitude_id:
                        content += piece
                        reasoning += think_piece
                    else:
                        content = self._append_stream_piece(content, piece)
                        reasoning = self._append_stream_piece(reasoning, think_piece)
                    if self.stream_voice and len(content) - voice_checkpoint >= 100:
                        voice_checkpoint = len(content)
                        self.voiceSnapshot.emit(content)
                    if len(content) >= 700 and (len(content) % 180 < max(1, len(piece))):
                        loop_reason = self._repetition_loop_reason(content)
                        if loop_reason:
                            break
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            try:
                data = json.loads(raw) if raw.strip() else {}
                msg = data.get("error", {}).get("message", raw or str(e))
            except Exception:
                msg = raw or str(e)

            # Some reasoning-capable GGUF/chat templates can still try to emit the
            # special <think> token even when enable_thinking=False. When llama.cpp
            # has converted response_format/json_schema into a grammar, that token
            # is illegal before the JSON root and sampler initialization aborts with
            # e.g. "Unexpected empty grammar stack after accepting piece: <think>".
            # Retry at most once without transport grammar, retaining the schema
            # in the messages. Record the fallback so raw logs reveal whether
            # output was grammar-requested or unconstrained (not guaranteed valid).
            msg_text = str(msg or "")
            grammar_failure = (
                "grammar" in msg_text.lower()
                and (
                    "failed to initialize samplers" in msg_text.lower()
                    or "unexpected empty grammar stack" in msg_text.lower()
                    or "accepting piece" in msg_text.lower()
                )
            )
            if self.response_format and grammar_failure and not grammar_fallback_reason:
                return self._run_streaming(started_at, grammar_fallback_reason=msg_text)

            if getattr(self, "_autonomous_subrequest", False) or hasattr(self, "awareness_task"):
                raise RuntimeError("Local model request failed: " + msg_text[:180])
            self.failed.emit(msg_text)
            return

        elapsed_s = max(0.001, time.perf_counter() - started_at)
        content, inline_reasoning = _split_inline_reasoning(content)
        if not reasoning:
            reasoning = inline_reasoning
        completion_tokens = int(
            usage.get("completion_tokens")
            or usage.get("output_tokens")
            or usage.get("generated_tokens")
            or 0
        )
        prompt_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        tokens_estimated = completion_tokens <= 0
        if tokens_estimated:
            # When the stream is interrupted, final API usage often never
            # arrives. Estimate all received output (including thinking),
            # not just the visible reply. Do not count the UI placeholder.
            answer = "" if content == "[Model returned an empty response]" else content
            completion_tokens = (self._estimate_generated_tokens(answer)
                                 + self._estimate_generated_tokens(reasoning))
        if not content:
            content = "[Model returned an empty response]"
        # Keep the end-to-end denominator for comparable complete requests.
        # A partial/estimated count is not an authoritative decode measurement.
        tokens_per_second = float(completion_tokens) / elapsed_s if completion_tokens > 0 else 0.0
        if getattr(self, "_autonomous_subrequest", False):
            if loop_reason or finish_reason=="length":
                raise RuntimeError("Incomplete model response. Check context and reply limits, then resume.")
            self.taskProgress.emit(f"Local model · {tokens_per_second:.1f} tok/s")
            return content
        if hasattr(self, "awareness_task"):
            content = _aware.media_read_reply(content)
        self.succeeded.emit({
            "content": content,
            "thinking": reasoning,
            "images": images,
            "elapsed_s": elapsed_s,
            "completion_tokens": completion_tokens,
            "prompt_tokens": prompt_tokens,
            "tokens_per_second": tokens_per_second,
            "speed_source": "estimate" if tokens_estimated else "api",
            "magnitude": bool(self.magnitude_id),
            "ttft_s": max(0.0, first_token_at - started_at) if first_token_at is not None else None,
            "decode_tok_s": (completion_tokens / max(0.001, time.perf_counter() - first_token_at)
                             if self.magnitude_id and first_token_at is not None and completion_tokens > 1
                             and not tokens_estimated and not loop_reason else None),
            "loop_detected": bool(loop_reason),
            "loop_reason": loop_reason,
            "finish_reason": finish_reason,
            "structured_output_requested": bool(self.response_format),
            "grammar_fallback": bool(grammar_fallback_reason),
            "grammar_fallback_reason": grammar_fallback_reason,
        })

    def run(self):
        started_at = time.perf_counter()
        try:
            if hasattr(self, "awareness_task"):
                root, query, history, ctx = self.awareness_task
                local = _aware.Local(root, self.isInterruptionRequested)
                local.model_ready = getattr(self, "report_model_ready", False)
                local.context = ctx
                # Older externally constructed workers may still carry the
                # former task fields. Adapt them without invoking guided Agent.
                images = getattr(self, "autonomous_images", None)
                legacy_media = getattr(self, "media_tool", None)
                if images is None:
                    images = list(legacy_media[1]) if legacy_media else []
                audio_path = getattr(self, "autonomous_audio_path", getattr(self, "production_task", "")) or ""
                route = getattr(self, "autonomous_route", None)
                if not route:
                    old_attachments = ([{"kind":"image","path":p} for p in images] if images
                                       else [{"kind":"audio","path":audio_path}] if audio_path else [])
                    route = _aware.route_request(query, old_attachments)
                self.autonomous_result_kind = route

                def history_check(scope):
                    try:
                        from runtime.fv_agent_tasks import verified_outputs
                    except ImportError:
                        return []
                    return verified_outputs(local, self.target_session_id, scope)
                local.history_check = history_check

                if route == "queue":
                    self.succeeded.emit({"content": _aware.queue_status(local, self.target_session_id)})
                    return
                if route == "capabilities":
                    self.succeeded.emit({"content": local.capabilities(query)})
                    return
                if route == "report":
                    self.succeeded.emit({"content": local.report(query)})
                    return

                def request_step(system, user):
                    # Only internal planner calls return raw text rather than
                    # emitting a completed CHAT response. Restore user settings
                    # when the autonomous decision/analysis step ends.
                    saved = (self.messages, self.max_tokens, self.reasoning_effort,
                             self.enable_thinking, self.stream_voice)
                    self._autonomous_subrequest = True
                    try:
                        self.messages = [dict(role="system", content=system),
                                         dict(role="user", content=user)]
                        self.max_tokens = min(int(saved[1]), int(ctx)//3, 16384)
                        self.reasoning_effort = "off" if self.is_qwen4 else None
                        self.enable_thinking = False
                        self.stream_voice = False
                        return self._run_streaming(time.perf_counter())
                    finally:
                        (self.messages, self.max_tokens, self.reasoning_effort,
                         self.enable_thinking, self.stream_voice) = saved
                        self._autonomous_subrequest = False

                evidence = None
                if route == "task":
                    from runtime import fv_agent_tasks as tasks
                    result = tasks.run(local, self.target_session_id, query,
                        audio_path, request_step, self.taskProgress.emit,
                        local.catalog()[0], _aware.choose, _aware.excerpt, ctx)
                    self.succeeded.emit({"content": result})
                    return
                if route == "media":
                    result, self.media_queued = _aware.request_media(
                        local, self.target_session_id, query, images,
                        request_step, self.taskProgress.emit)
                    if result is not None:
                        # Only host-generated receipts are ever displayed as
                        # actual queue results. No read-mode filter runs here.
                        self.succeeded.emit({"content": result})
                        return
                    self.autonomous_result_kind = "read"
                elif route == "audio":
                    from runtime import fv_agent_tasks as tasks
                    evidence = tasks.audio_evidence(local, query, audio_path, request_step)
                    self.autonomous_result_kind = "audio"

                # A normal question is not a production task. Read-only and
                # inspected-audio replies use the normal conversation transport,
                # with fresh local facts but without any queue authority.
                self.messages, self.max_tokens, self.awareness_label = _aware.prepare(
                    local, query, history, ctx, self.max_tokens, audio=evidence)
                if images:
                    self.messages[0]["content"] += (" Current images are attached references only. "
                        "No image pixels were examined and no job was queued. "
                        "Do not invent visual details; use Chat vision mode if necessary.")
                if self.isInterruptionRequested():
                    raise InterruptedError("Stopped")
                started_at = time.perf_counter()
            # Stream internally so a repetition loop can be stopped immediately.
            # The UI still receives one completed answer, avoiding per-token redraw cost.
            self._run_streaming(started_at)
        except TimeoutError:
            self.failed.emit(f"Generation timed out after {int(getattr(self, 'timeout_s', 600))} seconds.")
        except socket.timeout:
            self.failed.emit(f"Generation timed out after {int(getattr(self, 'timeout_s', 600))} seconds.")
        except Exception as e:
            self.failed.emit(str(e))



class NanoTtsThread(QtCore.QThread):
    succeeded = QtCore.Signal(str)
    failed = QtCore.Signal(str)
    canceled = QtCore.Signal()
    warmed = QtCore.Signal()

    def __init__(self, folder, voice, speed, text, output_path, parent=None):
        super().__init__(parent)
        self.folder, self.voice, self.speed = folder, voice, speed
        self.text, self.output_path = text, output_path

    def cancel(self):
        self.requestInterruption()

    def run(self):
        tmp = self.output_path + ".tmp.wav" if self.output_path else ""
        try:
            import numpy as np
            root = str(Path(self.folder).parents[2])
            _nano_voice_log(root, "Nano worker waiting for engine")
            with _NANO_LOCK:
                _nano_voice_log(root, "Nano worker acquired engine lock")
                if self.isInterruptionRequested():
                    self.canceled.emit(); return
                engine = _nano_engine(self.folder)
                _nano_voice_log(root, f"Nano engine ready ({self.voice})")
                if not self.output_path:
                    # Warm the selected accent's text frontend as well as the ONNX graphs.
                    for ids, tags, style in _nano_voice_chunks(engine, "Hello.", self.voice):
                        if self.isInterruptionRequested():
                            self.canceled.emit(); return
                        engine.synth(ids, tags, style, speed=self.speed)
                    if not self.isInterruptionRequested():
                        self.warmed.emit()
                    return
                os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
                with wave.open(tmp, "wb") as w:
                    w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
                    frames = 0
                    for ids, tags, style in _nano_voice_chunks(engine, self.text, self.voice):
                        if self.isInterruptionRequested():
                            break
                        audio = np.asarray(engine.synth(ids, tags, style, speed=self.speed))
                        if not np.isfinite(audio).all():
                            raise RuntimeError("Nano Edge produced invalid audio")
                        pcm = (np.clip(audio, -1, 1) * 32767).astype('<i2').tobytes()
                        w.writeframesraw(pcm); frames += len(pcm) // 2
                if self.isInterruptionRequested():
                    self.canceled.emit(); return
                if not frames:
                    raise RuntimeError("Nano Edge returned no speech")
                os.replace(tmp, self.output_path)
            _nano_voice_log(root, "Nano worker WAV complete")
            self.succeeded.emit(self.output_path)
        except Exception as e:
            if self.isInterruptionRequested():
                self.canceled.emit()
            else:
                self.failed.emit(f"{type(e).__name__}: {e}")
        finally:
            if tmp and os.path.isfile(tmp):
                try: os.remove(tmp)
                except OSError: pass


class NanoStreamingVoiceThread(QtCore.QThread):
    completed = QtCore.Signal(str, float)
    failed = QtCore.Signal(str)

    def __init__(self, fv_root, voice, speed, output_path, parent=None):
        super().__init__(parent)
        self.fv_root, self.voice, self.speed = fv_root, voice, speed
        self.output_path = output_path
        self.parts = queue.Queue()
        self.muted = threading.Event()
        self.resume_at = -1.0
        self.played_part = False

    def add_part(self, text):
        if text:
            self.parts.put(text)

    def finish_input(self):
        self.parts.put(None)

    def mute(self):
        self.muted.set()

    def cancel(self):
        self.requestInterruption()
        self.muted.set()
        self.parts.put(None)

    def run(self):
        tmp = self.output_path + ".tmp.wav"
        segment = self.output_path + ".part.wav"
        proc = None
        total = 0
        try:
            import numpy as np
            os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
            _nano_voice_log(self.fv_root, "Streaming voice worker started")
            with wave.open(tmp, "wb") as full:
                full.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                while not self.isInterruptionRequested():
                    part = self.parts.get()
                    if part is None or self.isInterruptionRequested():
                        break
                    if self.muted.is_set() and self.resume_at < 0:
                        self.resume_at = total / 24000.0
                    pcm = bytearray()
                    with _NANO_LOCK:
                        if self.isInterruptionRequested():
                            return
                        engine = _nano_engine(_nano_model_dir(self.fv_root))
                        for ids, tags, style in _nano_voice_chunks(engine, part, self.voice):
                            if self.isInterruptionRequested():
                                return
                            audio = np.asarray(engine.synth(ids, tags, style, speed=self.speed))
                            if not np.isfinite(audio).all():
                                raise RuntimeError("Nano Edge produced invalid streaming audio")
                            pcm.extend((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
                    if not pcm:
                        continue
                    full.writeframesraw(pcm)
                    frames = len(pcm) // 2
                    if self.muted.is_set():
                        if self.resume_at < 0:
                            self.resume_at = total / 24000.0
                    else:
                        with wave.open(segment, "wb") as wav:
                            wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                            wav.writeframes(pcm)
                        started = time.monotonic()
                        proc = subprocess.Popen(
                            [sys.executable, "-c", "import sys,winsound; winsound.PlaySound(sys.argv[1], winsound.SND_FILENAME | winsound.SND_NODEFAULT)", segment],
                            cwd=self.fv_root, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                        while proc.poll() is None:
                            if self.isInterruptionRequested() or self.muted.is_set():
                                if self.resume_at < 0:
                                    self.resume_at = total / 24000.0 + min(frames / 24000.0, max(0.0, time.monotonic() - started))
                                proc.kill()
                                break
                            time.sleep(0.04)
                        code = proc.wait()  # worker thread only
                        proc = None
                        if code and not self.muted.is_set() and not self.isInterruptionRequested():
                            raise RuntimeError(f"Voice playback failed (exit {code})")
                        if not code and not self.muted.is_set() and not self.isInterruptionRequested():
                            if not self.played_part:
                                _nano_voice_log(self.fv_root, "Streaming first segment played")
                            self.played_part = True
                    total += frames
                    if self.isInterruptionRequested():
                        return
            if self.isInterruptionRequested():
                return
            if not total:
                raise RuntimeError("Nano Edge returned no speech")
            if self.muted.is_set() and self.resume_at < 0:
                self.resume_at = total / 24000.0
            os.replace(tmp, self.output_path)
            self.completed.emit(self.output_path, self.resume_at)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed.emit(str(exc))
        finally:
            if proc is not None:
                try:
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()
                except Exception:
                    pass
            for path in (tmp, segment):
                try:
                    os.remove(path)
                except OSError:
                    pass


class BubbleColorButton(QtWidgets.QPushButton):
    colorChanged = QtCore.Signal(str)

    def __init__(self, color: str, title: str, parent=None):
        super().__init__(parent)
        self._title = title
        self._color = _normalize_hex_color(color, DEFAULT_BUBBLE_BASE_COLOR)
        self.clicked.connect(self._show_picker)
        self.setMinimumWidth(170)
        self._refresh_appearance()

    def color(self) -> str:
        return self._color

    def setColor(self, color: str, emit: bool = False):
        color = _normalize_hex_color(color, self._color or DEFAULT_BUBBLE_BASE_COLOR)
        changed = (color != self._color)
        self._color = color
        self._refresh_appearance()
        if emit and changed:
            self.colorChanged.emit(self._color)

    def _color_name(self) -> str:
        for label, value in BUBBLE_COLOR_OPTIONS:
            if value.lower() == self._color.lower():
                return label
        return self._color.upper()

    def _refresh_appearance(self):
        swatch = QtGui.QPixmap(18, 18)
        swatch.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(swatch)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        painter.setPen(QtGui.QPen(QtGui.QColor("#2a3140"), 1))
        painter.setBrush(QtGui.QColor(self._color))
        painter.drawRoundedRect(QtCore.QRectF(0.5, 0.5, 17.0, 17.0), 4, 4)
        painter.end()
        self.setIcon(QtGui.QIcon(swatch))
        self.setText(self._color_name())
        self.setToolTip(f"{self._title}: {self._color}")

    def _show_picker(self):
        menu = QtWidgets.QMenu(self)
        host = QtWidgets.QWidget(menu)
        grid = QtWidgets.QGridLayout(host)
        grid.setContentsMargins(8, 8, 8, 8)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)
        for idx, (label, value) in enumerate(BUBBLE_COLOR_OPTIONS):
            btn = QtWidgets.QToolButton(host)
            btn.setToolTip(f"{label} {value}")
            btn.setAutoRaise(True)
            btn.setFixedSize(34, 34)
            border = "3px solid #eff3f9" if value.lower() == self._color.lower() else "1px solid #2f3645"
            btn.setStyleSheet(
                f"QToolButton {{ background: {value}; border: {border}; border-radius: 9px; }}"
                "QToolButton:hover { border-color: #ffffff; }"
            )
            btn.clicked.connect(lambda _=False, c=value, m=menu: (m.close(), self.setColor(c, emit=True)))
            grid.addWidget(btn, idx // 4, idx % 4)
        action = QtWidgets.QWidgetAction(menu)
        action.setDefaultWidget(host)
        menu.addAction(action)
        menu.exec(self.mapToGlobal(QtCore.QPoint(0, self.height())))


# -----------------------------
# Settings dialog
# -----------------------------
class _NanoMixSlider(QtWidgets.QSlider):
    def wheelEvent(self, event):
        event.ignore()


# Magnitude records completed requests in its own local database. No server
# or inference session is needed. Read one consistent snapshot per refresh.
def _mag_usage_snapshot(path, model=None, all_time=False, today=None):
    import sqlite3
    from datetime import date, timedelta
    from contextlib import closing
    today = today or date.today()
    first = today - timedelta(days=364 + (today.weekday()+1)%7)
    days = {first + timedelta(days=n): 0 for n in range((today-first).days+1)}
    midnight = lambda day: int(datetime.combine(day, datetime.min.time()).timestamp()*1000)
    if not path.is_file():
        raise FileNotFoundError("No Magnitude history found. Run a request in Magnitude, then refresh.")
    where, params = (' AND model=?', (model,)) if model else ('', ())
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=1.5)) as db:
        db.execute('PRAGMA query_only=ON')
        db.execute('BEGIN')
        models = [row[0] for row in db.execute('SELECT DISTINCT model FROM usage ORDER BY model')]
        totals = db.execute("""
            SELECT count(*), coalesce(sum(input),0), coalesce(sum(cached),0),
                   coalesce(sum(output),0), avg(first_token_ms),
                   sum(CASE WHEN generation_ms IS NOT NULL THEN output - 1 END),
                   sum(CASE WHEN output IS NOT NULL THEN generation_ms END),
                   count(cached), coalesce(sum(complete=0),0)
            FROM usage WHERE completed_at>=?""" + where,
            (0 if all_time else midnight(today), *params)).fetchone()
        for key, tokens in db.execute("""
            SELECT date(completed_at/1000.0,'unixepoch','localtime'),
                   sum(coalesce(input,0)+coalesce(output,0))
            FROM usage WHERE completed_at>=? AND completed_at<?""" + where + ' GROUP BY 1',
            (midnight(first), midnight(today+timedelta(days=1)), *params)):
            day = date.fromisoformat(key)
            if day in days:
                days[day] = tokens
    requests, inputs, cached, outputs, latency, decoded, duration, cache_count, incomplete = totals
    speed = 1000*decoded/duration if duration and decoded is not None and decoded>=0 else None
    streak = 0
    day = today if days[today] else today-timedelta(days=1)
    while days.get(day):
        streak += 1
        day -= timedelta(days=1)
    return models, days, streak, (inputs, cached, outputs, requests, speed, latency), cache_count, incomplete


class _MagnitudeUsageReader(QtCore.QThread):
    def __init__(self, path, model, all_time, parent):
        super().__init__(parent)
        self.args = (path, model, all_time)
        self.result = None
        self.error = ''

    def run(self):
        try:
            self.result = _mag_usage_snapshot(*self.args)
        except Exception as exc:
            self.error = str(exc)


class _MagnitudeCalendar(QtWidgets.QWidget):
    colors = ('#243447','#114e70','#087dae','#0daade','#84dcff')

    def __init__(self, parent):
        super().__init__(parent)
        self.days = {}
        self.cells = []
        self.setMouseTracking(True)
        self.setMinimumHeight(155)
        self.setMinimumWidth(440)
        self.setAccessibleName('Daily token activity over the past year')

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        self.cells.clear()
        if not self.days:
            return
        fm = p.fontMetrics()
        left = max(fm.horizontalAdvance(x) for x in ('Mon','Wed','Fri'))+10
        top = fm.height()+9
        step = min((self.width()-left)/53, (self.height()-top-fm.height()-12)/7)
        top += max(0,(self.height()-top-fm.height()-12-7*step)/2)
        x0 = left+(self.width()-left-step*53)/2
        peak = max(1,max(self.days.values()))
        last = -100
        for i,(day,value) in enumerate(self.days.items()):
            x,y = x0+(i//7)*step, top+(i%7)*step
            if i%7==0 and day.day<=7 and x-last>fm.horizontalAdvance('Sep')+8:
                month = day.strftime('%b')
                if x+fm.horizontalAdvance(month)<self.width():
                    p.setPen(QtGui.QColor('#aec2d5'))
                    p.drawText(QtCore.QPointF(x,fm.ascent()+2),month)
                    last=x
            if i in (1,3,5):
                p.setPen(QtGui.QColor('#aec2d5'))
                p.drawText(QtCore.QPointF(x0-left,y+(step+fm.ascent())/2-2),('Mon','Wed','Fri')[i//2])
            rect = QtCore.QRectF(x,y,step-2,step-2)
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor(self.colors[math.ceil(4*value/peak)]))
            p.drawRoundedRect(rect,2,2)
            self.cells.append((QtCore.QRectF(x,y,step,step),day,value))
        y = top+7*step+7
        x = x0+53*step-78-fm.horizontalAdvance('More')
        p.setPen(QtGui.QColor('#aec2d5'))
        p.drawText(QtCore.QPointF(x-fm.horizontalAdvance('Less')-9,y+fm.ascent()),'Less')
        p.drawText(QtCore.QPointF(x+78,y+fm.ascent()),'More')
        for n,color in enumerate(self.colors):
            p.fillRect(QtCore.QRectF(x+15*n,y+2,11,11),QtGui.QColor(color))
        p.end()

    def mouseMoveEvent(self,event):
        for rect,day,count in self.cells:
            if rect.contains(event.position()):
                QtWidgets.QToolTip.showText(event.globalPosition().toPoint(),
                    f'{day:%a %d %b %Y}  ·  {count:,} tokens',self,rect.toRect())
                return
        QtWidgets.QToolTip.hideText()


class _MagnitudeUsageDialog(QtWidgets.QDialog):
    def __init__(self,parent):
        super().__init__(parent)
        self.setWindowTitle('Magnitude  •  Usage')
        self.resize(900,505)
        self.setWindowFlag(QtCore.Qt.WindowMaximizeButtonHint,True)
        self.setObjectName('magUsage')
        self.setStyleSheet("""
            QDialog#magUsage, QWidget#usageBody {background:#0d1723;}
            QLabel {background:transparent; color:#aebfd0; padding:0; border:none;}
            QLabel#heading {color:#edf6ff;font-size:18px;font-weight:600;}
            QLabel#metric {color:#eff9ff;font-size:23px;font-weight:600;}
            QFrame#stat {background:#142333;border:1px solid #253b4d;border-radius:10px;}
            QComboBox,QPushButton {color:#d8edff; background:#192c3e; border:1px solid #31516b;
                border-radius:7px; padding:7px 12px; min-height:20px;}
            QPushButton:hover,QPushButton:checked {background:#144865;border-color:#4bc2f4;color:#dbf7ff;}
            QComboBox QAbstractItemView {background:#142333;color:#edf6ff;selection-background-color:#135072;}
            QScrollArea {border:0;}
        """)
        self.path = Path(getattr(_mag,'CONFIG',Path.home()/'.magnitude/config.json')).parent/'serving-usage.sqlite'
        self.reader = None
        self.pending_close = False
        outer = QtWidgets.QVBoxLayout(self)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        body = QtWidgets.QWidget()
        body.setObjectName('usageBody')
        scroll.setWidget(body)
        layout = QtWidgets.QVBoxLayout(body)
        layout.setContentsMargins(18,16,18,16)
        layout.setSpacing(15)
        row = QtWidgets.QHBoxLayout()
        layout.addLayout(row)
        self.models = _EffortCombo()
        self.models.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.models.setMinimumContentsLength(12)
        self.models.addItem('All models',None)
        row.addWidget(self.models,1)
        self.group = QtWidgets.QButtonGroup(self)
        for name in ('Today','All time'):
            b = QtWidgets.QPushButton(name)
            b.setCheckable(True)
            b.setAutoDefault(False)
            self.group.addButton(b)
            row.addWidget(b)
            if name=='Today':
                b.setChecked(True)
            else:
                self.all_time=b
        self.refresh = QtWidgets.QPushButton('Refresh')
        self.refresh.setAutoDefault(False)
        row.addWidget(self.refresh)
        self.summary = QtWidgets.QLabel('Token activity',objectName='heading')
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.calendar = _MagnitudeCalendar(self)
        layout.addWidget(self.calendar,1)
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(10)
        layout.addLayout(grid)
        self.values=[]
        for i,name in enumerate(('Input tokens','Cached input','Output tokens','Requests','Generation speed','Time to first token')):
            frame = QtWidgets.QFrame(objectName='stat')
            box = QtWidgets.QVBoxLayout(frame)
            box.setContentsMargins(14,11,14,11)
            box.addWidget(QtWidgets.QLabel(name))
            val = QtWidgets.QLabel('—',objectName='metric')
            val.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            box.addWidget(val)
            self.values.append(val)
            grid.addWidget(frame,i//3,i%3)
            grid.setColumnStretch(i%3,1)
        self.values[1].setToolTip('Cached tokens are included in input tokens.')
        self.status = QtWidgets.QLabel()
        self.status.setTextFormat(QtCore.Qt.PlainText)
        self.status.setWordWrap(True)
        self.status.setToolTip(str(self.path))
        layout.addWidget(self.status)
        self.models.currentIndexChanged.connect(self.reload)
        self.group.buttonClicked.connect(self.reload)
        self.refresh.clicked.connect(self.reload)
        self.reload()

    def reload(self,*_):
        if self.reader is not None:
            return
        self.status.setText('Reading local Magnitude history…')
        for w in [self.models,self.refresh,*self.group.buttons()]:
            w.setEnabled(False)
        self.reader = _MagnitudeUsageReader(self.path,self.models.currentData(),self.all_time.isChecked(),self)
        self.reader.finished.connect(self.render_stats)
        self.reader.start()

    def render_stats(self):
        task,self.reader = self.reader,None
        task.deleteLater()
        if self.pending_close:
            self.reject()
            return
        for w in [self.models,self.refresh,*self.group.buttons()]:
            w.setEnabled(True)
        if task.result is None:
            self.status.setText(f'{task.error}\n{self.path}')
            self.summary.setText('Usage unavailable')
            self.calendar.days={}
            self.calendar.update()
            for v in self.values:
                v.setText('—')
            return
        names,days,streak,values,cache_count,incomplete=task.result
        selected=self.models.currentData()
        with QtCore.QSignalBlocker(self.models):
            self.models.clear()
            self.models.addItem('All models',None)
            for name in names:
                self.models.addItem(name,name)
                self.models.setItemData(self.models.count()-1,name,QtCore.Qt.ToolTipRole)
            if selected and selected not in names:
                self.models.addItem(selected,selected)
            self.models.setCurrentIndex(self.models.findData(selected) if selected else 0)
        self.models.setToolTip(selected or 'All Magnitude requests on this computer')
        self.calendar.days=days
        self.calendar.update()
        self.summary.setText(f'Token activity    ·    {sum(days.values()):,} tokens over the past year    ·    {streak} day{"s" if streak!=1 else ""} in a row')
        inputs,cached,outputs,requests,speed,ms=values
        texts=[f'{inputs:,}',f'{cached:,}' if cache_count else '—',f'{outputs:,}',f'{requests:,}',
               '—' if speed is None else f'{speed:,.1f} tokens/s',
               '—' if ms is None else (f'{ms:,.0f} ms' if ms<1000 else f'{ms/1000:,.1f} s')]
        for v,text in zip(self.values,texts):
            v.setText(text)
        note = 'All apps using this Magnitude profile. Today and All time change the six totals below the calendar.'
        if not requests:
            note='No requests in this period. Try All time or refresh after generating a reply.'
        elif incomplete:
            note=f'{incomplete:,} incomplete requests included. '+note
        self.status.setText(note)

    def reject(self):
        if self.reader is not None:
            self.pending_close=True
            return
        super().reject()


class SettingsDialog(QtWidgets.QDialog):
    settingsChanged = QtCore.Signal()

    _context_presets = tuple(k * 1024 for k in
                             (4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024))

    @staticmethod
    def _token_label(n):
        if n % 1024:
            return f"{n:,} tokens"
        short = "1m" if n == 1048576 else f"{n // 1024}k"
        return f"{short}  ({n:,} tokens)"

    def _show_token_controls(self, enabled):
        for spin, combo in ((self.sp_ctx_size, self.cmb_mag_ctx),
                            (self.sp_max_tokens, self.cmb_mag_reply)):
            spin.setVisible(not enabled)
            combo.setVisible(enabled)

    def _set_reply_limit(self, n):
        box = self.cmb_mag_reply
        with QtCore.QSignalBlocker(box):
            idx = box.findData(n)
            if idx < 0:
                idx = box.count() - 1
                box.insertItem(idx, f"{n:,} tokens (custom)", n)
            box.setCurrentIndex(idx)
        self._reply_limit = n

    def _reply_changed(self, index):
        n = self.cmb_mag_reply.itemData(index)
        if n is None:
            n, ok = QtWidgets.QInputDialog.getInt(
                self, "Custom reply limit", "Maximum tokens per reply",
                self._reply_limit, 1, self.sp_max_tokens.maximum())
            if not ok:
                self._set_reply_limit(self._reply_limit)
                return
        self._set_reply_limit(n)
        self.settingsChanged.emit()

    def _restore_tokens(self, data):
        def number(key, default):
            try:
                return int(data.get(key, default))
            except (TypeError, ValueError, OverflowError):
                return default

        ctx = number("ctx_size", 8192)
        reply = number("max_tokens", 4096)
        self.sp_ctx_size.setValue(number("llama_ctx_size", ctx))
        self.sp_max_tokens.setValue(number("llama_max_tokens", reply))
        requested = number("magnitude_ctx_size", ctx)
        # Migrate decimal entries such as 256000 to the matching binary preset.
        aliases = {n // 1024 * 1000: n for n in self._context_presets}
        aliases[1000000] = 1048576
        target = aliases.get(requested, requested)
        selected = min(self._context_presets, key=lambda n: abs(n - target))
        self.cmb_mag_ctx.setCurrentIndex(self.cmb_mag_ctx.findData(selected))
        self._set_reply_limit(max(1, min(self.sp_max_tokens.maximum(),
                                         number("magnitude_max_tokens", reply))))

    def context_tokens(self):
        return self.cmb_mag_ctx.currentData() if self.chk_magnitude.isChecked() else self.sp_ctx_size.value()

    def reply_tokens(self):
        return self._reply_limit if self.chk_magnitude.isChecked() else self.sp_max_tokens.value()

    def token_settings(self):
        return dict(ctx_size=self.context_tokens(), max_tokens=self.reply_tokens(),
                    llama_ctx_size=self.sp_ctx_size.value(), llama_max_tokens=self.sp_max_tokens.value(),
                    magnitude_ctx_size=self.cmb_mag_ctx.currentData(), magnitude_max_tokens=self._reply_limit)

    def _show_magnitude_usage(self):
        dlg = _MagnitudeUsageDialog(self)
        dlg.exec()
        dlg.deleteLater()

    def __init__(self, fv_root: str, parent=None):
        super().__init__(parent)
        self.fv_root = fv_root
        self.setWindowTitle("Chat Settings")
        self.resize(760, 680)
        self.setWindowFlag(QtCore.Qt.WindowMaximizeButtonHint, True)

        root_lay = QtWidgets.QVBoxLayout(self)
        root_lay.setContentsMargins(10, 10, 10, 10)
        root_lay.setSpacing(10)

        self.scroll_area = QtWidgets.QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll_area.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self.scroll_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.scroll_content = QtWidgets.QWidget()
        self.scroll_area.setWidget(self.scroll_content)
        root_lay.addWidget(self.scroll_area, 1)

        lay = QtWidgets.QVBoxLayout(self.scroll_content)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(12)

        form = QtWidgets.QGridLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(10)
        form.setColumnStretch(0, 0)
        form.setColumnStretch(1, 0)
        form.setColumnStretch(2, 1)

        self.ed_runner = QtWidgets.QLineEdit()
        self.btn_browse_runner = QtWidgets.QPushButton("Browse…")
        self.chk_magnitude = QtWidgets.QCheckBox("Allow Magnitude for compatible GGUF models")
        self.chk_magnitude.setToolTip("Optional runtime. Scans the existing model folder; uses llama.cpp for other models. Magnitude uses its own templates, drafter and sampler defaults for unsupported parameters. Manual templates stay on llama.cpp. Magnitude determines model and projector compatibility. No model downloads are requested.")
        self.lbl_magnitude = QtWidgets.QLabel("Off — llama.cpp")
        self.lbl_magnitude.setWordWrap(True)
        self.btn_magnitude_scan = QtWidgets.QPushButton("Scan compatibility")
        self.btn_magnitude_scan.setEnabled(False)
        self.btn_mag_web = QtWidgets.QPushButton("Open Magnitude in browser")
        self.btn_mag_web.setToolTip("Start Magnitude without loading a model. Stop it after updates to release the queue lock.")
        self.btn_mag_web_stop = QtWidgets.QPushButton("Stop web server")
        self.btn_mag_web_stop.setEnabled(False)
        self.lbl_mag_web = QtWidgets.QLabel("Browse models or update Magnitude without loading a GGUF.")
        self.lbl_mag_web.setWordWrap(True)
        self.btn_magnitude_drafter = QtWidgets.QPushButton("Choose drafter…")
        self.btn_magnitude_drafter.setToolTip("Optional: unload the model, scan compatibility, then inspect and change the selected model's native Magnitude drafter. No extra queries during normal loads.")
        self.lbl_magnitude_drafter = QtWidgets.QLabel("Optional — native Magnitude setting is unchanged unless you choose a drafter.")
        self.lbl_magnitude_drafter.setWordWrap(True)
        self.cmb_model = QtWidgets.QComboBox()
        self.btn_refresh_models = QtWidgets.QPushButton("Refresh")
        self.ed_model_root = QtWidgets.QLineEdit()
        self.ed_model_root.setPlaceholderText(os.path.join("models", "llama"))
        self.btn_browse_model_root = QtWidgets.QPushButton("Browse…")
        self.cmb_template = QtWidgets.QComboBox()

        for _btn in (self.btn_browse_runner, self.btn_refresh_models, self.btn_browse_model_root):
            _btn.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
            _btn.setMinimumWidth(110)

        for _wide in (self.ed_runner, self.cmb_model, self.ed_model_root, self.cmb_template):
            _wide.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            _wide.setMinimumWidth(260)

        self.sp_ctx_size = QtWidgets.QSpinBox()
        self.sp_ctx_size.setRange(256, 1048576)
        self.sp_ctx_size.setSingleStep(256)
        self.sp_ctx_size.setValue(8192)

        self.sp_max_tokens = QtWidgets.QSpinBox()
        self.sp_max_tokens.setRange(1, 500000)
        self.sp_max_tokens.setValue(4096)
        self.cmb_mag_ctx = _EffortCombo()
        self.cmb_mag_reply = _EffortCombo()
        for n in self._context_presets:
            self.cmb_mag_ctx.addItem(self._token_label(n), n)
        for n in (128, 256, 512, 1024, 2048, 3072, *self._context_presets, 500000):
            if n <= self.sp_max_tokens.maximum():
                self.cmb_mag_reply.addItem(self._token_label(n), n)
        self.cmb_mag_reply.addItem("Custom…")
        self.cmb_mag_ctx.setToolTip("Magnitude context window for chat history, instructions and replies. Available sizes depend on the model.")
        self.cmb_mag_reply.setToolTip("Maximum reply length. The remaining context can limit the actual reply. Choose Custom for an exact token count.")
        self._restore_tokens({})
        self._show_token_controls(self.chk_magnitude.isChecked())
        self.chk_magnitude.toggled.connect(self._show_token_controls)
        self.cmb_mag_ctx.currentIndexChanged.connect(self.settingsChanged)
        self.cmb_mag_reply.currentIndexChanged.connect(self._reply_changed)

        self.sp_generation_timeout = QtWidgets.QSpinBox()
        self.sp_generation_timeout.setRange(30, 1800)
        self.sp_generation_timeout.setSingleStep(30)
        self.sp_generation_timeout.setSuffix(" sec")
        self.sp_generation_timeout.setValue(600)

        self.sp_temp = QtWidgets.QDoubleSpinBox()
        self.sp_temp.setRange(0.0, 2.0)
        self.sp_temp.setSingleStep(0.05)
        self.sp_temp.setValue(0.7)

        self.sp_top_p = QtWidgets.QDoubleSpinBox()
        self.sp_top_p.setRange(0.0, 1.0)
        self.sp_top_p.setSingleStep(0.05)
        self.sp_top_p.setValue(0.9)

        self.sp_top_k = QtWidgets.QSpinBox()
        self.sp_top_k.setRange(0, 1000)
        self.sp_top_k.setSingleStep(1)
        self.sp_top_k.setValue(40)

        self.sp_repeat_penalty = QtWidgets.QDoubleSpinBox()
        self.sp_repeat_penalty.setRange(0.0, 2.0)
        self.sp_repeat_penalty.setSingleStep(0.01)
        self.sp_repeat_penalty.setDecimals(2)
        self.sp_repeat_penalty.setValue(1.05)

        self.chk_mtp_auto = QtWidgets.QCheckBox("Use MTP when available")
        self.chk_mtp_auto.setChecked(True)
        self.sp_mtp_draft_tokens = QtWidgets.QSpinBox()
        self.sp_mtp_draft_tokens.setRange(1, 16)
        self.sp_mtp_draft_tokens.setValue(3)

        self.ed_system = QtWidgets.QPlainTextEdit()
        self.ed_system.setPlaceholderText("Optional system prompt…")
        self.ed_system.setMaximumHeight(120)
        self.lbl_system_scope = QtWidgets.QLabel("")
        self.lbl_system_scope.setWordWrap(True)
        self.lbl_system_scope.setObjectName("SubtleLabel")
        self.lbl_system_scope.setVisible(False)

        self.lbl_templates_dir = QtWidgets.QLabel(_templates_root(fv_root))
        self.lbl_templates_dir.setWordWrap(True)

        self.chk_bubble_auto = QtWidgets.QCheckBox("Auto pair")
        self.chk_bubble_auto.setChecked(False)
        self.btn_bubble_auto_color = BubbleColorButton(DEFAULT_BUBBLE_BASE_COLOR, "Auto bubble color")
        self.btn_bubble_assistant_color = BubbleColorButton(DEFAULT_BUBBLE_ASSISTANT_COLOR, "Chat bubble color")
        self.btn_bubble_user_color = BubbleColorButton(DEFAULT_BUBBLE_USER_COLOR, "User bubble color")
        self.chk_results_chat_only = QtWidgets.QCheckBox("Show generated results only in chat")
        self.chk_results_chat_only.setChecked(True)
        self.chk_results_chat_only.setToolTip("For jobs started from this chat, prevent the Queue tab's Play last result toggle from opening the result in the main FrameVision player. The result still appears in this chat.")
        self.ed_output_images = QtWidgets.QLineEdit()
        self.ed_output_videos = QtWidgets.QLineEdit()
        self.ed_output_edits = QtWidgets.QLineEdit()
        # Telegram Remote Control (long polling; no inbound port required).
        self.chk_telegram_enabled = QtWidgets.QCheckBox("Enable Telegram remote control")
        self.ed_telegram_token = QtWidgets.QLineEdit()
        self.ed_telegram_token.setEchoMode(QtWidgets.QLineEdit.Password)
        self.ed_telegram_token.setPlaceholderText("Bot token from BotFather")
        self.ed_telegram_user_ids = QtWidgets.QLineEdit()
        self.ed_telegram_user_ids.setPlaceholderText("Allowed Telegram user ID(s), comma separated")
        self.chk_telegram_send_results = QtWidgets.QCheckBox("Send Telegram-started results back to Telegram")
        self.chk_telegram_send_results.setChecked(True)
        self.btn_telegram_restart = QtWidgets.QPushButton("Apply / Restart Telegram")
        self.lbl_telegram_status = QtWidgets.QLabel("Telegram is off")
        self.lbl_telegram_status.setWordWrap(True)
        self.lbl_telegram_status.setObjectName("SubtleLabel")
        self.btn_browse_output_images = QtWidgets.QPushButton("Browse…")
        self.btn_browse_output_videos = QtWidgets.QPushButton("Browse…")
        self.btn_browse_output_edits = QtWidgets.QPushButton("Browse…")
        for _btn in (self.btn_browse_output_images, self.btn_browse_output_videos, self.btn_browse_output_edits):
            _btn.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
            _btn.setMinimumWidth(96)
        for _wide in (self.ed_output_images, self.ed_output_videos, self.ed_output_edits):
            _wide.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            _wide.setMinimumWidth(260)

        default_runner = _default_llama_server_path(self.fv_root).replace("/", "\\")
        runner_tip = (
            f"Default llama.cpp server location:\n{default_runner}\n\n"
            "If this file exists and Runner is empty, FrameVision selects it automatically."
        )
        model_tip = "GGUF model file. Coding models are best for patches/code; general/story models are better for creative Planner writing."
        model_folder_tip = "Folder scanned for .gguf models. Default: models\\llama"
        template_tip = "Auto is usually best. Pick a template only when a model replies strangely or uses the wrong chat format."
        ctx_tip = (
            "How much text the model can see. Good defaults:\n"
            "Coding: 32768-65536\n"
            "Planner / storymode: 65536"
        )
        max_tokens_tip = (
            "Maximum answer length. This is reserved inside the context window. Good defaults:\n"
            "Coding: 4096-8192\n"
            "Planner / storymode long answers: 12000-16000\n"
            "Do not set this equal to Context size."
        )
        timeout_tip = (
            "Maximum time the local LLM may spend on one answer.\n"
            "Normal chat: 180 seconds\n"
            "Large code generation: 600 seconds / 10 minutes"
        )
        temp_tip = (
            "Creativity/randomness. Good defaults:\n"
            "Coding / patches: 0.20-0.40\n"
            "Strict JSON / shotlists: 0.30-0.50\n"
            "Storymode ideas: 0.60-0.80"
        )
        top_p_tip = "Sampling range. Good default: 0.90. Use 1.00 for more open creative writing; lower values are stricter."
        top_k_tip = (
            "Limits how many likely next tokens the model may choose from.\n"
            "Good normal default: 40.\n"
            "Coding / stricter answers: 20-40.\n"
            "Creative writing: 40-100.\n"
            "0 disables top-k for llama.cpp-compatible servers that support that behavior."
        )
        repeat_penalty_tip = (
            "Reduces repeated words and looping.\n"
            "Good normal default: 1.05.\n"
            "Use 1.00 for no penalty.\n"
            "Use 1.08-1.10 only when a model repeats itself.\n"
            "Too high can make answers sound strange."
        )
        mtp_tip = (
            "Use llama.cpp draft-mtp speculative decoding only when it is safe. "
            "FrameVision only adds the flag when the runner supports --spec-type draft-mtp and the selected GGUF name looks MTP-enabled. "
            "If loading fails with MTP, the app retries once without MTP."
        )
        mtp_draft_tip = "Number of draft tokens for MTP speculation. 3 is a safe starting point; higher is not always faster."
        system_tip = "Optional instruction that stays active for the chat. Keep it short for coding; use Planner rules here for story/shotlist work."
        output_images_tip = "Folder for images created from chat. Default: output\\images"
        output_videos_tip = "Folder for LTX videos created from chat. Default: output\\video\\ltx23"
        output_edits_tip = "Folder for edited images created from chat. Default: output\\edits"

        self.ed_runner.setToolTip(runner_tip)
        self.btn_browse_runner.setToolTip(runner_tip)
        self.cmb_model.setToolTip(model_tip)
        self.btn_refresh_models.setToolTip("Refresh the model list after adding or moving GGUF files.")
        self.ed_model_root.setToolTip(model_folder_tip)
        self.btn_browse_model_root.setToolTip(model_folder_tip)
        self.cmb_template.setToolTip(template_tip)
        self.sp_ctx_size.setToolTip(ctx_tip)
        self.sp_max_tokens.setToolTip(max_tokens_tip)
        self.sp_generation_timeout.setToolTip(timeout_tip)
        self.sp_temp.setToolTip(temp_tip)
        self.sp_top_p.setToolTip(top_p_tip)
        self.sp_top_k.setToolTip(top_k_tip)
        self.sp_repeat_penalty.setToolTip(repeat_penalty_tip)
        self.chk_mtp_auto.setToolTip(mtp_tip)
        self.sp_mtp_draft_tokens.setToolTip(mtp_draft_tip)
        self.ed_system.setToolTip(system_tip)
        self.ed_output_images.setToolTip(output_images_tip)
        self.ed_output_videos.setToolTip(output_videos_tip)
        self.ed_output_edits.setToolTip(output_edits_tip)
        self.btn_browse_output_images.setToolTip(output_images_tip)
        self.btn_browse_output_videos.setToolTip(output_videos_tip)
        self.btn_browse_output_edits.setToolTip(output_edits_tip)

        # Keep remote control at the top of Settings so it is easy to find.
        telegram_box = QtWidgets.QGroupBox("Telegram Remote Control")
        telegram_lay = QtWidgets.QGridLayout(telegram_box)
        telegram_lay.setContentsMargins(10, 8, 10, 8)
        telegram_lay.setHorizontalSpacing(8)
        telegram_lay.setVerticalSpacing(8)
        telegram_lay.addWidget(self.chk_telegram_enabled, 0, 0, 1, 3)
        telegram_lay.addWidget(QtWidgets.QLabel("Bot token"), 1, 0)
        telegram_lay.addWidget(self.ed_telegram_token, 1, 1, 1, 2)
        telegram_lay.addWidget(QtWidgets.QLabel("Allowed user ID(s)"), 2, 0)
        telegram_lay.addWidget(self.ed_telegram_user_ids, 2, 1, 1, 2)
        telegram_lay.addWidget(self.chk_telegram_send_results, 3, 0, 1, 3)
        telegram_lay.addWidget(self.btn_telegram_restart, 4, 0, 1, 1)
        telegram_lay.addWidget(self.lbl_telegram_status, 4, 1, 1, 2)
        telegram_hint = QtWidgets.QLabel("Uses Telegram long polling: FrameVision only makes outbound HTTPS connections. Only the listed Telegram user IDs are accepted.")
        telegram_hint.setWordWrap(True)
        telegram_hint.setObjectName("SubtleLabel")
        telegram_lay.addWidget(telegram_hint, 5, 0, 1, 3)

        ace_preset_hint = QtWidgets.QLabel(
            "To have and use ACE-Step presets with genres and subgenres, open the ACE-Step tab in FrameVision, "
            "create presets and save them in the Preset Manager. They will then show up here for the Agent to use."
        )
        ace_preset_hint.setWordWrap(True)
        ace_preset_hint.setObjectName("SubtleLabel")
        telegram_lay.addWidget(ace_preset_hint, 6, 0, 1, 3)
        lay.addWidget(telegram_box)

        r = 0
        lbl_runner = QtWidgets.QLabel("Runner")
        lbl_runner.setToolTip(runner_tip)
        form.addWidget(lbl_runner, r, 0)
        form.addWidget(self.btn_browse_runner, r, 1)
        form.addWidget(self.ed_runner, r, 2)
        r += 1

        lbl_model = QtWidgets.QLabel("Model")
        lbl_model.setToolTip(model_tip)
        form.addWidget(lbl_model, r, 0)
        form.addWidget(self.btn_refresh_models, r, 1)
        form.addWidget(self.cmb_model, r, 2)
        r += 1

        lbl_model_folder = QtWidgets.QLabel("Model folder")
        lbl_model_folder.setToolTip(model_folder_tip)
        form.addWidget(lbl_model_folder, r, 0)
        form.addWidget(self.btn_browse_model_root, r, 1)
        form.addWidget(self.ed_model_root, r, 2)
        r += 1

        form.addWidget(QtWidgets.QLabel("Inference backend"), r, 0)
        form.addWidget(self.chk_magnitude, r, 1, 1, 2)
        r += 1
        form.addWidget(self.btn_magnitude_scan, r, 1)
        form.addWidget(self.lbl_magnitude, r, 2)
        r += 1
        web_buttons = QtWidgets.QHBoxLayout()
        web_buttons.addWidget(self.btn_mag_web)
        web_buttons.addWidget(self.btn_mag_web_stop)
        self.btn_mag_usage = QtWidgets.QPushButton("Usage…")
        self.btn_mag_usage.setToolTip("Show local Magnitude token history and performance. No running server required.")
        self.btn_mag_usage.clicked.connect(self._show_magnitude_usage)
        web_buttons.addWidget(self.btn_mag_usage)
        form.addWidget(QtWidgets.QLabel("Magnitude web"), r, 0)
        form.addLayout(web_buttons, r, 1, 1, 2)
        r += 1
        form.addWidget(self.lbl_mag_web, r, 1, 1, 2)
        r += 1
        form.addWidget(QtWidgets.QLabel("Magnitude drafter"), r, 0)
        form.addWidget(self.btn_magnitude_drafter, r, 1)
        form.addWidget(self.lbl_magnitude_drafter, r, 2)
        r += 1

        lbl_template = QtWidgets.QLabel("Template")
        lbl_template.setToolTip(template_tip)
        form.addWidget(lbl_template, r, 0)
        form.addWidget(self.cmb_template, r, 1, 1, 2)
        r += 1

        lbl_ctx_size = QtWidgets.QLabel("Context size")
        lbl_ctx_size.setToolTip(ctx_tip)
        form.addWidget(lbl_ctx_size, r, 0)
        form.addWidget(self.sp_ctx_size, r, 1, 1, 2)
        form.addWidget(self.cmb_mag_ctx, r, 1, 1, 2)
        r += 1

        lbl_max_tokens = QtWidgets.QLabel("Max tokens")
        lbl_max_tokens.setToolTip(max_tokens_tip)
        form.addWidget(lbl_max_tokens, r, 0)
        form.addWidget(self.sp_max_tokens, r, 1, 1, 2)
        form.addWidget(self.cmb_mag_reply, r, 1, 1, 2)
        r += 1

        lbl_generation_timeout = QtWidgets.QLabel("Generation timeout")
        lbl_generation_timeout.setToolTip(timeout_tip)
        form.addWidget(lbl_generation_timeout, r, 0)
        form.addWidget(self.sp_generation_timeout, r, 1, 1, 2)
        r += 1

        lbl_temp = QtWidgets.QLabel("Temperature")
        lbl_temp.setToolTip(temp_tip)
        form.addWidget(lbl_temp, r, 0)
        form.addWidget(self.sp_temp, r, 1, 1, 2)
        r += 1

        lbl_top_p = QtWidgets.QLabel("Top-p")
        lbl_top_p.setToolTip(top_p_tip)
        form.addWidget(lbl_top_p, r, 0)
        form.addWidget(self.sp_top_p, r, 1, 1, 2)
        r += 1

        lbl_top_k = QtWidgets.QLabel("Top-k")
        lbl_top_k.setToolTip(top_k_tip)
        form.addWidget(lbl_top_k, r, 0)
        form.addWidget(self.sp_top_k, r, 1, 1, 2)
        r += 1

        lbl_repeat_penalty = QtWidgets.QLabel("Repeat penalty")
        lbl_repeat_penalty.setToolTip(repeat_penalty_tip)
        form.addWidget(lbl_repeat_penalty, r, 0)
        form.addWidget(self.sp_repeat_penalty, r, 1, 1, 2)
        r += 1

        lbl_mtp = QtWidgets.QLabel("MTP speculation")
        lbl_mtp.setToolTip(mtp_tip)
        form.addWidget(lbl_mtp, r, 0)
        form.addWidget(self.chk_mtp_auto, r, 1, 1, 2)
        r += 1

        lbl_mtp_draft = QtWidgets.QLabel("MTP draft tokens")
        lbl_mtp_draft.setToolTip(mtp_draft_tip)
        form.addWidget(lbl_mtp_draft, r, 0)
        form.addWidget(self.sp_mtp_draft_tokens, r, 1, 1, 2)

        lay.addLayout(form)
        voice_box = QtWidgets.QGroupBox("Voice answers — Nano Edge TTS (CPU)")
        voice_layout = QtWidgets.QFormLayout(voice_box)
        voice_layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        voice_layout.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
        self.cmb_nano_voice = QtWidgets.QComboBox()
        _nano_combo_fill(self.cmb_nano_voice, _nano_voices(self.fv_root), "af_heart")
        self.chk_nano_blend = QtWidgets.QCheckBox("Enable voice blending")
        self.chk_nano_blend.setToolTip("Blend the two voice embeddings before synthesis. No additional inference model is needed.")
        self.cmb_nano_voice2 = QtWidgets.QComboBox()
        nano_names = _nano_voices(self.fv_root)
        _nano_combo_fill(self.cmb_nano_voice2, nano_names, "af_nicole" if "af_nicole" in nano_names else "af_bella")
        self.cmb_nano_voice2.setToolTip("Experimental non-English voice packs use English pronunciation.")
        self.sl_nano_mix = _NanoMixSlider(QtCore.Qt.Horizontal)
        self.sl_nano_mix.setRange(0, 100)
        self.sl_nano_mix.setSingleStep(1)
        self.sl_nano_mix.setPageStep(10)
        self.sl_nano_mix.setValue(30)
        self.sl_nano_mix.setToolTip("Percentage of the secondary voice. 0% = primary only; 100% = secondary only.")
        self.lbl_nano_mix = QtWidgets.QLabel()
        self.lbl_nano_mix.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        mix_host = QtWidgets.QWidget()
        mix_lay = QtWidgets.QHBoxLayout(mix_host)
        mix_lay.setContentsMargins(0, 0, 0, 0)
        mix_lay.addWidget(self.sl_nano_mix, 1)
        mix_lay.addWidget(self.lbl_nano_mix)
        self.chk_nano_blend.toggled.connect(self._update_nano_blend)
        self.sl_nano_mix.valueChanged.connect(self._update_nano_blend)
        self._update_nano_blend()
        self.sp_nano_speed = QtWidgets.QDoubleSpinBox()
        self.sp_nano_speed.setRange(0.75, 1.5)
        self.sp_nano_speed.setSingleStep(0.05)
        self.sp_nano_speed.setValue(1.0)
        self.sp_nano_speed.setSuffix("x")
        self.btn_nano_test = QtWidgets.QPushButton("Test voice")
        self.btn_save_persona_voice = QtWidgets.QPushButton("Save this voice")
        self.btn_save_persona_voice.setEnabled(False)
        self.btn_save_persona_voice.setToolTip("Select a persona first.")
        self.chk_nano_stream = QtWidgets.QCheckBox("Stream voice answers")
        self.chk_nano_stream.setChecked(True)
        self.chk_nano_stream.setToolTip("Start speaking completed sentences while the LLM is still generating. Text-only chat is unchanged.")
        self.cmb_nano_voice.setToolTip("Gender, accent, name and original voice ID. Applies to the next spoken answer or voice test; existing audio is unchanged.")
        self.btn_nano_test.setToolTip("Stop current speech and preview the selected voice and speed.")
        voice_layout.addRow("Primary voice", self.cmb_nano_voice)
        voice_layout.addRow(self.chk_nano_blend)
        voice_layout.addRow("Secondary voice", self.cmb_nano_voice2)
        voice_layout.addRow("Voice mix", mix_host)
        voice_layout.addRow("Speaking speed", self.sp_nano_speed)
        voice_layout.addRow(self.chk_nano_stream)
        voice_buttons = QtWidgets.QWidget()
        voice_buttons_layout = QtWidgets.QHBoxLayout(voice_buttons)
        voice_buttons_layout.setContentsMargins(0, 0, 0, 0)
        voice_buttons_layout.addWidget(self.btn_nano_test)
        voice_buttons_layout.addWidget(self.btn_save_persona_voice)
        voice_layout.addRow(voice_buttons)
        lay.addWidget(voice_box)
        stt_box = QtWidgets.QGroupBox("Voice input (CPU)")
        stt_layout = QtWidgets.QFormLayout(stt_box)
        self.cmb_stt_backend = QtWidgets.QComboBox()
        self.cmb_stt_backend.addItem("Parakeet v3 INT8 — automatic multilingual", "parakeet")
        self.cmb_stt_backend.addItem("Telegram TinyASR INT4 — experimental", "tinyasr")
        self.cmb_stt_backend.setToolTip("Applies to Mic, voice files, Conversation and incoming Telegram voice messages.")
        self.cmb_tinyasr_language = QtWidgets.QComboBox()
        try:
            from helpers.fv_tinyasr import LANGUAGE_CHOICES
        except ImportError:
            from fv_tinyasr import LANGUAGE_CHOICES
        for label, code in LANGUAGE_CHOICES:
            self.cmb_tinyasr_language.addItem(label, code)
        self.cmb_tinyasr_language.setCurrentIndex(self.cmb_tinyasr_language.findData("en"))
        self.cmb_tinyasr_language.setToolTip("Select the spoken language. TinyASR downloads only its matching model pack.")
        self.lbl_stt_backend_info = QtWidgets.QLabel()
        self.lbl_stt_backend_info.setWordWrap(True)
        stt_layout.addRow("Speech recognition", self.cmb_stt_backend)
        stt_layout.addRow("TinyASR language", self.cmb_tinyasr_language)
        self.cmb_stt_backend.currentIndexChanged.connect(self._update_stt_backend)
        self._update_stt_backend()
        self.chk_telegram_stt = QtWidgets.QCheckBox("Accept Telegram voice messages")
        self.chk_telegram_tts = QtWidgets.QCheckBox("Send spoken replies to voice messages")
        self.chk_telegram_stt.setChecked(True)
        self.chk_telegram_tts.setChecked(True)
        self.chk_stt_auto = QtWidgets.QCheckBox("Automatically send desktop transcription")
        self.chk_stt_auto.setChecked(False)
        self.sp_conversation_pause = QtWidgets.QDoubleSpinBox()
        self.sp_conversation_pause.setRange(1,4); self.sp_conversation_pause.setSingleStep(.25); self.sp_conversation_pause.setValue(1.5)
        self.sp_conversation_pause.setSuffix(" s pause")
        self.sp_conversation_pause.setToolTip("Silence before automatic submission")
        self.sp_conversation_level = QtWidgets.QSpinBox()
        self.sp_conversation_level.setRange(-60,-15); self.sp_conversation_level.setValue(-38); self.sp_conversation_level.setSuffix(" dB")
        self.sp_conversation_level.setToolTip("Speech threshold: lower (more negative) is more sensitive")
        stt_layout.addRow("Conversation pause", self.sp_conversation_pause)
        stt_layout.addRow("Mic threshold", self.sp_conversation_level)
        stt_layout.addRow(self.lbl_stt_backend_info)
        for control in (self.chk_telegram_stt, self.chk_telegram_tts, self.chk_stt_auto):
            stt_layout.addRow(control)
        lay.addWidget(stt_box)
        lbl_system = QtWidgets.QLabel("System prompt")
        lbl_system.setToolTip(system_tip)
        lay.addWidget(lbl_system)
        lay.addWidget(self.lbl_system_scope)
        lay.addWidget(self.ed_system)
        lay.addWidget(QtWidgets.QLabel("Template folder"))
        lay.addWidget(self.lbl_templates_dir)

        bubble_box = QtWidgets.QGroupBox("Chat bubble colors")
        bubble_lay = QtWidgets.QGridLayout(bubble_box)
        bubble_lay.setHorizontalSpacing(10)
        bubble_lay.setVerticalSpacing(8)
        bubble_lay.addWidget(self.chk_bubble_auto, 0, 0, 1, 2)
        bubble_lay.addWidget(QtWidgets.QLabel("Auto color"), 1, 0)
        bubble_lay.addWidget(self.btn_bubble_auto_color, 1, 1)
        bubble_lay.addWidget(QtWidgets.QLabel("Chat bubble"), 2, 0)
        bubble_lay.addWidget(self.btn_bubble_assistant_color, 2, 1)
        bubble_lay.addWidget(QtWidgets.QLabel("User bubble"), 3, 0)
        bubble_lay.addWidget(self.btn_bubble_user_color, 3, 1)
        bubble_hint = QtWidgets.QLabel("Auto uses one color and creates a darker chat bubble plus a lighter user bubble.")
        bubble_hint.setWordWrap(True)
        bubble_hint.setObjectName("SubtleLabel")
        bubble_lay.addWidget(bubble_hint, 4, 0, 1, 2)
        lay.addWidget(bubble_box)

        result_box = QtWidgets.QGroupBox("Generated results")
        result_lay = QtWidgets.QVBoxLayout(result_box)
        result_lay.setContentsMargins(10, 8, 10, 8)
        result_lay.addWidget(self.chk_results_chat_only)
        output_grid = QtWidgets.QGridLayout()
        output_grid.setHorizontalSpacing(8)
        output_grid.setVerticalSpacing(8)
        output_grid.addWidget(QtWidgets.QLabel("Images folder"), 0, 0)
        output_grid.addWidget(self.btn_browse_output_images, 0, 1)
        output_grid.addWidget(self.ed_output_images, 0, 2)
        output_grid.addWidget(QtWidgets.QLabel("Videos folder"), 1, 0)
        output_grid.addWidget(self.btn_browse_output_videos, 1, 1)
        output_grid.addWidget(self.ed_output_videos, 1, 2)
        output_grid.addWidget(QtWidgets.QLabel("Edits folder"), 2, 0)
        output_grid.addWidget(self.btn_browse_output_edits, 2, 1)
        output_grid.addWidget(self.ed_output_edits, 2, 2)
        output_grid.setColumnStretch(2, 1)
        result_lay.addLayout(output_grid)
        lay.addWidget(result_box)

        self.chk_memory_enabled = QtWidgets.QCheckBox("Use Knowledge & Memory")
        self.chk_memory_enabled.setChecked(True)
        self.chk_memory_enabled.setToolTip("Allow the chat to search /presets/info and /assets/memories when your message asks for saved knowledge, memories, notes, projects, or user files.")
        self.chk_memory_sources = QtWidgets.QCheckBox("Show memory sources in replies")
        self.chk_memory_sources.setChecked(True)
        self.chk_memory_sources.setToolTip("Add a short source list when memory or knowledge files were injected into the prompt.")
        memory_box = QtWidgets.QGroupBox("Knowledge & Memory")
        memory_lay = QtWidgets.QGridLayout(memory_box)
        memory_lay.setContentsMargins(10, 8, 10, 8)
        memory_lay.setHorizontalSpacing(8)
        memory_lay.setVerticalSpacing(8)
        memory_lay.addWidget(self.chk_memory_enabled, 0, 0, 1, 2)
        memory_lay.addWidget(self.chk_memory_sources, 1, 0, 1, 2)
        lay.addWidget(memory_box)

        hint = QtWidgets.QLabel(
            "Good defaults: Coding = 65k ctx / 4k-8k answer. Planner storymode = 65k ctx / 12k-16k answer."
        )
        hint.setWordWrap(True)
        hint.setObjectName("SubtleLabel")
        lay.addWidget(hint)

        lay.addStretch(1)

        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        self.btn_chat_info = QtWidgets.QPushButton("Info")
        self.btn_chat_info.setToolTip("Show FrameVision chat tool options and queue/VRAM behavior.")
        btns.addButton(self.btn_chat_info, QtWidgets.QDialogButtonBox.HelpRole)
        root_lay.addWidget(btns)
        btns.rejected.connect(self.reject)
        self.btn_chat_info.clicked.connect(self._show_framevision_chat_info)

        self.btn_browse_runner.clicked.connect(self._browse_runner)
        self.btn_browse_model_root.clicked.connect(self._browse_model_root)
        self.btn_browse_output_images.clicked.connect(lambda: self._browse_output_folder(self.ed_output_images, "Select images output folder", os.path.join("output", "images")))
        self.btn_browse_output_videos.clicked.connect(lambda: self._browse_output_folder(self.ed_output_videos, "Select videos output folder", os.path.join("output", "video", "ltx23")))
        self.btn_browse_output_edits.clicked.connect(lambda: self._browse_output_folder(self.ed_output_edits, "Select edits output folder", os.path.join("output", "edits")))
        self.btn_refresh_models.clicked.connect(self.refresh_models)
        self.ed_model_root.editingFinished.connect(self._on_model_root_edited)
        self.chk_bubble_auto.toggled.connect(self._update_bubble_color_mode)
        self.chk_bubble_auto.toggled.connect(lambda *_: self.settingsChanged.emit())
        self.chk_results_chat_only.toggled.connect(lambda *_: self.settingsChanged.emit())
        self.chk_telegram_enabled.toggled.connect(lambda *_: self.settingsChanged.emit())
        self.chk_telegram_send_results.toggled.connect(lambda *_: self.settingsChanged.emit())
        self.ed_telegram_token.textChanged.connect(lambda *_: self.settingsChanged.emit())
        self.ed_telegram_user_ids.textChanged.connect(lambda *_: self.settingsChanged.emit())
        self.btn_telegram_restart.clicked.connect(self._telegram_restart_clicked)
        self.chk_memory_enabled.toggled.connect(lambda *_: self.settingsChanged.emit())
        self.chk_memory_sources.toggled.connect(lambda *_: self.settingsChanged.emit())
        self.btn_bubble_auto_color.colorChanged.connect(lambda *_: self.settingsChanged.emit())
        self.btn_bubble_assistant_color.colorChanged.connect(lambda *_: self.settingsChanged.emit())
        self.btn_bubble_user_color.colorChanged.connect(lambda *_: self.settingsChanged.emit())

        for w in [
            self.ed_runner,
            self.ed_model_root,
            self.cmb_model,
            self.cmb_template,
            self.sp_ctx_size,
            self.sp_max_tokens,
            self.sp_generation_timeout,
            self.sp_temp,
            self.sp_top_p,
            self.sp_top_k,
            self.sp_repeat_penalty,
            self.chk_mtp_auto,
            self.sp_mtp_draft_tokens,
            self.ed_output_images,
            self.ed_output_videos,
            self.ed_output_edits,
        ]:
            if isinstance(w, QtWidgets.QLineEdit):
                w.textChanged.connect(self.settingsChanged)
            elif isinstance(w, QtWidgets.QComboBox):
                w.currentIndexChanged.connect(self.settingsChanged)
            elif isinstance(w, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
                w.valueChanged.connect(self.settingsChanged)
            elif isinstance(w, QtWidgets.QCheckBox):
                w.toggled.connect(self.settingsChanged)
        self.ed_system.textChanged.connect(self.settingsChanged)
        self._update_bubble_color_mode()

    def _telegram_restart_clicked(self):
        try:
            self.settingsChanged.emit()
            owner = self.parent()
            if owner is not None and hasattr(owner, "_restart_telegram_bridge"):
                owner._save_all()
                owner._restart_telegram_bridge()
        except Exception as exc:
            try:
                self.lbl_telegram_status.setText(f"Telegram error: {exc}")
            except Exception:
                pass

    def _update_stt_backend(self, *_):
        tiny = self.cmb_stt_backend.currentData() == "tinyasr"
        self.cmb_tinyasr_language.setEnabled(tiny)
        self.lbl_stt_backend_info.setText(
            "TinyASR: CPU, 4 threads, selected language pack (~30–40 MB). "
            "One-time portable native build may need a larger Rust download. "
            "All files are stored in models/asr/tinyasr." if tiny else
            "Parakeet: automatic multilingual recognition · 8 CPU threads · installs on first use")

    def _update_nano_blend(self, *_):
        enabled = self.chk_nano_blend.isChecked()
        self.cmb_nano_voice2.setEnabled(enabled)
        self.sl_nano_mix.setEnabled(enabled)
        self.lbl_nano_mix.setEnabled(enabled)
        mix = self.sl_nano_mix.value()
        self.lbl_nano_mix.setText(f"{100 - mix}% / {mix}%")

    def nano_voice_settings(self):
        return {
            "nano_voice": self.cmb_nano_voice.currentData(),
            "nano_voice2": self.cmb_nano_voice2.currentData(),
            "nano_blend": self.chk_nano_blend.isChecked(),
            "nano_mix": self.sl_nano_mix.value(),
            "nano_speed": self.sp_nano_speed.value(),
        }

    def apply_nano_voice_settings(self, profile):
        """Apply the exact saved controls together; never silently substitute
        a different primary or blended voice if a voice pack is unavailable."""
        voice = self.cmb_nano_voice.findData(profile["nano_voice"])
        secondary = self.cmb_nano_voice2.findData(profile["nano_voice2"])
        if voice < 0 or (profile["nano_blend"] and secondary < 0):
            return False
        controls = (self.cmb_nano_voice, self.cmb_nano_voice2, self.chk_nano_blend,
                    self.sl_nano_mix, self.sp_nano_speed)
        previous = [w.blockSignals(True) for w in controls]
        try:
            self.cmb_nano_voice.setCurrentIndex(voice)
            if secondary >= 0:
                self.cmb_nano_voice2.setCurrentIndex(secondary)
            self.chk_nano_blend.setChecked(profile["nano_blend"])
            self.sl_nano_mix.setValue(profile["nano_mix"])
            self.sp_nano_speed.setValue(profile["nano_speed"])
        finally:
            for w, blocked in zip(controls, previous):
                w.blockSignals(blocked)
        self._update_nano_blend()
        return True

    def nano_voice_choice(self):
        return _nano_voice_choice(
            self.cmb_nano_voice.currentData(),
            self.chk_nano_blend.isChecked(),
            self.cmb_nano_voice2.currentData(),
            self.sl_nano_mix.value(),
        )

    def _update_bubble_color_mode(self):
        auto_mode = self.chk_bubble_auto.isChecked()
        self.btn_bubble_auto_color.setEnabled(auto_mode)
        self.btn_bubble_assistant_color.setEnabled(not auto_mode)
        self.btn_bubble_user_color.setEnabled(not auto_mode)

    def bubble_color_settings(self) -> Tuple[bool, str, str, str]:
        return (
            bool(self.chk_bubble_auto.isChecked()),
            self.btn_bubble_auto_color.color(),
            self.btn_bubble_assistant_color.color(),
            self.btn_bubble_user_color.color(),
        )

    def set_bubble_color_settings(self, auto_mode: bool, auto_color: str, assistant_color: str, user_color: str):
        widgets = [
            self.chk_bubble_auto,
            self.btn_bubble_auto_color,
            self.btn_bubble_assistant_color,
            self.btn_bubble_user_color,
        ]
        blocked = [w.blockSignals(True) for w in widgets]
        try:
            self.chk_bubble_auto.setChecked(bool(auto_mode))
            self.btn_bubble_auto_color.setColor(_normalize_hex_color(auto_color, DEFAULT_BUBBLE_BASE_COLOR), emit=False)
            self.btn_bubble_assistant_color.setColor(_normalize_hex_color(assistant_color, DEFAULT_BUBBLE_ASSISTANT_COLOR), emit=False)
            self.btn_bubble_user_color.setColor(_normalize_hex_color(user_color, DEFAULT_BUBBLE_USER_COLOR), emit=False)
        finally:
            for w, old_block in zip(widgets, blocked):
                w.blockSignals(old_block)
        self._update_bubble_color_mode()


    def _show_framevision_chat_info(self):
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("FrameVision Chat Info")
        dlg.resize(760, 620)
        dlg.setWindowFlag(QtCore.Qt.WindowMaximizeButtonHint, True)

        root = QtWidgets.QVBoxLayout(dlg)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        title = QtWidgets.QLabel("FrameVision — Local Agentic AI")
        title.setObjectName("SectionTitle")
        try:
            f = title.font()
            f.setPointSize(max(f.pointSize() + 2, 13))
            f.setBold(True)
            title.setFont(f)
        except Exception:
            pass
        root.addWidget(title)

        info = QtWidgets.QTextBrowser()
        info.setOpenExternalLinks(False)
        info.setReadOnly(True)
        info.setHtml(
            """
            <style>
                body { font-size: 12pt; line-height: 1.35; }
                h3 { margin: 10px 0 4px 0; }
                p { margin: 4px 0 10px 0; }
                ul { margin-top: 4px; }
            </style>

            <h3>Local AI Agent — Chat and Agent modes</h3>
            <p><b>Chat</b> is normal conversation mode. FrameVision agent tool routing is disabled so you can freely discuss images, video, music, prompts, settings and the app itself without accidentally starting a job.</p>
            <p><b>Agent</b> enables the built-in execution harness, tool routing and guided workflows. Use normal language such as <i>create a video</i>, <i>use the planner</i>, or <i>create a music video with MiniMax</i>.</p>

            <h3>Agent harness and tool routing</h3>
            <p>FrameVision includes an application-specific execution harness that routes natural language requests to supported tools, collects and validates parameters, and submits jobs to the existing queue and worker. The local LLM handles conversation and creative tasks, while dedicated Python workflows handle execution.</p>
            <p>The harness uses model and tool metadata, saved settings and workflow-specific checks. Completed generation results can be returned to the chat. Installation and destructive model removal require confirmation.</p>

            <h3>Local language models and settings</h3>
            <p>FrameVision scans the selected GGUF model folder (normally <b>models/llama</b>). Use <b>Refresh</b> after adding models. llama.cpp is the standard inference runtime; the optional Magnitude runtime can scan for compatible GGUF models and leaves other models on llama.cpp. No separate model downloads are required for Magnitude scanning.</p>
            <p>Use an appropriate model for the task: a general chat or storytelling model for creative work, a coding model for code, and a vision-capable model for understanding images. For llama.cpp vision models, place the matching <b>mmproj</b> GGUF beside the model or in its mmproj subfolder and reload.</p>
            <p>Context size determines how much conversation and attached text the model can process; Max tokens limits answer length within that context. Increase them when writing long stories, shot lists or code, provided your model and memory allow it. Chat templates, system prompts, sampling options and compatible MTP acceleration can be configured in Settings. Qwen4 offers a reasoning menu beside Send: Instant, Light, Thinking and Deep. The selected native effort applies to the next chat request without reloading the model.</p>

            <h3>Persistent memory and FrameVision knowledge</h3>
            <p>You can save useful information to memory or projects from the chat, and files placed in <b>assets/memories/user_files</b> can be used for memory tasks.</p>
            <p>The chat also has access to the FrameVision knowledge base, so it can answer questions about the app without starting a workflow.</p>
            <p>Right-click any user or assistant message to <b>Save to memory</b>, <b>Save to project</b>, or save the message (or selected text) to a file. The Knowledge &amp; Memory settings also let you enable retrieval and optionally show which memory sources were used in a reply.</p>
            <h3>Skills (Pinned Chats)</h3>
            <p>Pinned chats are reusable specialist instructions for local LLMs. Create and reuse your own skills for tasks that benefit from specialized prompting. Agent workflows can also use selected pinned chats as skills, for example the advanced FrameVision prompt writer. The Planner can select relevant pinned-chat skills for story enhancement.</p>

            <h3>Voice chat and hands-free conversation</h3>
            <p><b>Nano Edge TTS</b> runs on the CPU and reads the final answer aloud, not the model's thinking text. Enable <b>Answer with voice</b> to hear replies. You can select a primary voice, optionally blend a secondary voice with a percentage slider, adjust speaking speed, and test the result in Settings. Additional non-English styles are experimental and still use English pronunciation. <b>Stream voice answers</b> starts speaking completed sentences while the LLM is still generating.</p>
            <p><b>Parakeet v3 INT8</b> provides automatic multilingual speech recognition on the CPU. Optional <b>Telegram TinyASR INT4</b> uses a selected language pack and a one-time portable native build in models/asr/tinyasr. Hold <b>Mic</b> to record and release to transcribe, or select <b>Voice file</b> to transcribe a recording. Voice input tools install on first use. Automatic submission of desktop transcriptions is optional.</p>
            <p>Use <b>Conversation</b> for hands-free listening and spoken replies. Adjust the silence delay and microphone sensitivity to suit your surroundings. Press Conversation again or say <i>stop listening</i> to end the session. Right-click a spoken reply for <b>Say it again</b>, <b>Resume speaking</b> or <b>Stop talking</b>; available actions depend on the current speech state.</p>

            <h3>Attachments and generated media</h3>
            <p>Use the <b>+</b> button to attach images, videos, audio files, or text/code files, or paste a screenshot from the clipboard. Image understanding depends on the loaded vision-capable LLM; a text-only LLM can still send an image to a supported Agent workflow as a reference or source.</p>
            <p>In Chat, attach a video with + and ask a vision model about it. Video is sampled at 5 fps in RAM (up to four clips, 120 frames total divided equally, longer clips sampled evenly) with FFmpeg and FFprobe. Magnitude receives one timestamped contact sheet per video request. No sound is sent. Reattach to inspect it again. The original file stays in place.</p>
            <p>Right-click a generated image to edit it, create a video from it, or upscale it. Right-click a generated video to upscale it or access supported video actions. You can also attach an existing source file to start an edit or upscale.</p>

            <h3>Guided agent workflows and available tools</h3>
            <p>You can include known details directly in your first request. Supported workflows reuse recognized parameters and ask follow-up questions for missing information.</p>

            <h3>Create image</h3>
            <p>Checks the available image models and lets you select one to create an image. Supported models include MiniMax H3 Image (default for 1080p and above), Z-Image GGUF, Lens, Chroma, Krea 2, Flux Klein and HiDream. Common aspect presets include 1:1, 9:16 and 16:9, with larger custom resolutions also supported where the selected model allows them.</p>

            <p>For a size below 1080p, the default creation model is Krea 2 unless you choose another model. The default 1080p workflow uses MiniMax H3 Image through the existing image backend. Larger custom sizes, including 4K and 8K options, depend on the installed checkpoint and available VRAM. Example: <i>create an image 4k portrait: a woman in a futuristic city</i>.</p>

            <h3>Edit image</h3>
            <p>Uses the available FrameVision image-edit workflows, including MiniMax H3 Image (1080p and above), Flux Klein for lighter edits and HiDream for reference-image based edits.</p>

            <p>Attach one or more reference images when applicable. Example: <i>edit this image at 1080p: replace the background with a winter forest</i>. You can specify Flux Klein, HiDream or MiniMax H3 Image to override the automatic choice.</p>

            <h3>Upscale image / upscale video</h3>
            <p>SeedVR2 7B through Tela is the image default. RelayVSR is the video default; request SeedVR2 explicitly to use it for video. Choose x2, x3 or x4.</p>

            <p>RelayVSR uses the native x4 INT8 checkpoint for video; x2 and x3 are delivered at the requested smaller output scale. SeedVR2 uses the native Tela 7B checkpoint for images, and can be requested for video. Attach a source first, or provide it when the wizard asks.</p>
            <ul>
                <li><i>Upscale image x2</i> — SeedVR2 7B.</li>
                <li><i>Upscale video x3</i> — RelayVSR.</li>
                <li><i>Upscale video with SeedVR2 x2</i> — explicitly use Tela SeedVR2 instead.</li>
            </ul>

            <h3>Create video</h3>
            <p>The video wizard now supports <b>LTX 2.3</b>, <b>LTX 2.5</b> and <b>MiniMax H3</b>. You can specify the model in the first message, for example <i>create a video with MiniMax</i>.</p>
            <p>LTX workflows can collect the normal video settings and input media. MiniMax supports text/image/reference/continue-video paths and can accept reference images where applicable. Existing model-specific FrameVision settings are reused instead of inventing a second configuration.</p>

            <p>The MiniMax video wizard follows your saved <b>Comfy/Python or Tela</b> inference engine, including supported saved checkpoint, steps, seed, CFG, shifts, sampler, scheduler and LoRAs. Example: <i>create a video with MiniMax H3 Tela</i>. Direct Tela Agent jobs support text, image and uploaded-reference generation; video continuation/glue requires Comfy/Python. Saved RefPacks, RefMods and TaoMate are not automatically applied by this Agent path; use the full MiniMax GUI for those advanced workflows.</p>

            <h3>Create music</h3>
            <p>Uses ACE Music V1 Flash by default when installed, otherwise ACE-Step 1.5. YuE2 is selectable on request (natural song length). The wizard checks the FrameVision genre/subgenre presets first and uses the matching preset instead of inventing its own genre prompt. It can collect duration, title, lyrics or instrumental choice and other required details. Custom style prompting is only used when no suitable preset is selected.</p>

            <p>Say <i>create music</i> to use Flash if installed, or <i>create music with YuE2</i> / <i>create music with ACE-Step 1.5</i> to choose a different backend. Flash uses the new genre preset library when available and its existing export naming; YuE2 uses its natural song length rather than guaranteeing a requested duration. Both can generate songs with lyrics or instrumental music.</p>

            <h3>Planner</h3>
            <p>Use natural requests such as <i>use the planner</i> or <i>create a video with the planner</i>. The Agent can collect the idea, visual style, duration, music choice and optional model/settings, then start the existing Planner workflow.</p>
            <p>It can optionally enhance the story idea first using the configured pinned-chat skill, show the enhanced version for editing/approval, and then continue. Agent-started Planner jobs disable <b>Pause for review</b> so unattended jobs do not stop halfway.</p>

            <h3>Music Clip Creator</h3>
            <p>Supports the existing <b>LTX 2.3</b>, <b>LTX 2.5</b> and <b>MiniMax H3</b> music-clip creators.</p>
            <p>For LTX 2.3/2.5 you can choose the normal workflow or <b>Licon MSR</b>. MSR requires at least one background image and at least one reference image. MiniMax can optionally use one or more reference images.</p>

            <h3>Model management</h3>
            <p>In Agent mode the chat can check whether a FrameVision model is installed, hidden, or available through Optional Downloads. If a requested model is missing it can offer the matching installer instead of simply failing.</p>
            <p>It can also inspect removable models, report their approximate disk usage, and offer to <b>hide</b> them from FrameVision or <b>delete</b> them completely. Installation and destructive removal require your confirmation.</p>

            <h3>Agent workflow controls</h3>
            <p><b>cancel</b>: stop the current unfinished wizard and return to normal Agent conversation.</p>
            <p><b>undo</b>: go back one step in the current wizard where supported.</p>
            <p><b>New Chat</b>: starts clean and clears unfinished Agent/wizard state. Already queued or running FrameVision jobs are not cancelled.</p>

            <h3>Queue integration and local execution</h3>
            <p>The agent harness connects supported workflows to FrameVision’s existing queue and generation backends. You can monitor jobs in Queue, and supported results can be returned to chat. Local GGUF chat does not require a cloud LLM service.</p>

            <p>For jobs launched through the chat, <b>Show generated results only in chat</b> stops the Queue's automatic playback setting from opening supported results in the main player. Use the Queue tab for monitoring and cancelling submitted jobs.</p>

            <h3>Telegram remote control</h3>
            <p>Telegram is optional. Configure the bot token and permitted user IDs in Settings, then enable and apply the remote control connection. It uses outbound long polling, not an inbound server port. Supported remote requests can return generated media to Telegram, and voice messages can be transcribed or answered with speech. The dedicated Telegram music wizard currently retains ACE-Step 1.5; the newer music selection described above applies to desktop LLM Chat.</p>

            <h3>Behavior and useful notes</h3>
            <ul>
                <li>You can provide several settings in one sentence; supported workflows reuse recognized details.</li>
                <li>The extra FrameVision chat/Agent features work with the loaded GGUF LLM model.</li>
                <li>Heavy generation jobs and the LLM share VRAM safely: FrameVision can unload the LLM from VRAM when the queue needs the GPU.</li>
                <li>Generated results can open in the normal FrameVision player or remain in chat depending on your settings.</li>
                <li>Drag the splitter completely left to hide the internal media player and give the LLM chat more space.</li>
                <li>Right-click an assistant response to retry it, and edit a sent message to rerun the request with changes.</li>
                <li>For unattended jobs, review the Agent's choices before starting when the workflow contains important model, install, delete or reference-image decisions.</li>
            </ul>
            """
        )
        root.addWidget(info, 1)

        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        buttons.rejected.connect(dlg.reject)
        root.addWidget(buttons)
        dlg.exec()

    def _browse_output_folder(self, edit: QtWidgets.QLineEdit, title: str, default_rel: str):
        start = str(edit.text() or "").strip()
        if start and not os.path.isabs(start):
            start = os.path.join(self.fv_root, start)
        start_dir = start if start and os.path.isdir(start) else os.path.join(self.fv_root, default_rel)
        if not os.path.isdir(start_dir):
            start_dir = self.fv_root
        path = QtWidgets.QFileDialog.getExistingDirectory(self, title, start_dir)
        if not path:
            return
        edit.setText(_path_for_settings_display(self.fv_root, path))
        self.settingsChanged.emit()

    def _browse_runner(self):
        start = self.ed_runner.text().strip()
        start_dir = os.path.dirname(start) if start and os.path.isdir(os.path.dirname(start)) else self.fv_root
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select runner",
            start_dir,
            "Executables (*.exe);;All files (*.*)",
        )
        if path:
            self.ed_runner.setText(path)


    def _browse_model_root(self):
        start = self.ed_model_root.text().strip()
        if start and not os.path.isabs(start):
            start = os.path.join(self.fv_root, start)
        start_dir = start if start and os.path.isdir(start) else os.path.join(self.fv_root, "models", "llama")
        if not os.path.isdir(start_dir):
            start_dir = os.path.join(self.fv_root, "models")
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Select model folder", start_dir)
        if not path:
            return
        try:
            rel = os.path.relpath(path, self.fv_root)
            if not rel.startswith(".."):
                path = rel
        except Exception:
            pass
        self.ed_model_root.setText(path)
        self.refresh_models()
        self.settingsChanged.emit()

    def _on_model_root_edited(self):
        self.refresh_models()
        self.settingsChanged.emit()

    def refresh_models(self):
        prev = self.current_model_path()
        locked_root = self.ed_model_root.text().strip()
        self.cmb_model.blockSignals(True)
        self.cmb_model.clear()
        for label, path in discover_models(self.fv_root, locked_root=locked_root):
            owner = self.parent()
            if self.chk_magnitude.isChecked() and owner is not None:
                if path in getattr(owner, "_mag_mapping", {}):
                    label += "  [Magnitude]"
                elif path in getattr(owner, "_mag_scanned_paths", ()):
                    label += "  [llama.cpp]"
            self.cmb_model.addItem(label, userData=path)
        self.cmb_model.blockSignals(False)
        if prev:
            self.select_model_by_path(prev)

    def refresh_templates(self):
        prev_kind, prev_val = self.current_template_choice()
        self.cmb_template.blockSignals(True)
        self.cmb_template.clear()
        for label, kind, value in discover_templates(self.fv_root):
            self.cmb_template.addItem(label, userData=(kind, value))
        self.cmb_template.blockSignals(False)
        self.select_template(prev_kind, prev_val)

    def current_model_path(self) -> str:
        data = self.cmb_model.currentData()
        return str(data) if data else ""

    def current_template_choice(self) -> Tuple[str, str]:
        data = self.cmb_template.currentData()
        if isinstance(data, tuple) and len(data) == 2:
            return str(data[0]), str(data[1])
        return ("auto", "")

    def select_model_by_path(self, path: str, emit: bool = False) -> bool:
        if not path:
            return False
        old_block = self.cmb_model.blockSignals(True)
        try:
            for i in range(self.cmb_model.count()):
                if (self.cmb_model.itemData(i) or "") == path:
                    changed = (self.cmb_model.currentIndex() != i)
                    self.cmb_model.setCurrentIndex(i)
                    if emit and changed:
                        self.settingsChanged.emit()
                    return changed
        finally:
            self.cmb_model.blockSignals(old_block)
        return False

    def select_template(self, kind: str, value: str, emit: bool = False) -> bool:
        target = -1
        for i in range(self.cmb_template.count()):
            data = self.cmb_template.itemData(i)
            if isinstance(data, tuple) and len(data) == 2 and data[0] == kind and data[1] == value:
                target = i
                break
        if target < 0:
            for i in range(self.cmb_template.count()):
                data = self.cmb_template.itemData(i)
                if isinstance(data, tuple) and len(data) == 2 and data[0] == "auto":
                    target = i
                    break
        if target < 0:
            return False
        old_block = self.cmb_template.blockSignals(True)
        try:
            changed = (self.cmb_template.currentIndex() != target)
            self.cmb_template.setCurrentIndex(target)
        finally:
            self.cmb_template.blockSignals(old_block)
        if emit and changed:
            self.settingsChanged.emit()
        return changed


# -----------------------------
# Main window
# -----------------------------
# Telegram Agent is kept in its own module; behavior remains implemented by the
# existing methods moved there verbatim.
try:
    from helpers import telegram_agent as _telegram_agent_module  # type: ignore
except Exception:
    import telegram_agent as _telegram_agent_module  # type: ignore
TelegramAgentMixin = _telegram_agent_module.TelegramAgentMixin


class _ChatBarLabel(QtWidgets.QLabel):
    def setText(self, text):
        self.setToolTip(text)
        self._full = text
        self._fit()

    def _fit(self):
        full = getattr(self, '_full', self.text())
        if not hasattr(self,'_full'):
            self._full = full
        super().setText(self.fontMetrics().elidedText(full,QtCore.Qt.ElideRight,
                        max(0,self.contentsRect().width()-4)))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()


class _ChatBar(QtWidgets.QFrame):
    def setup(self, title, mode, model, status, load, unload, stop, blood):
        self.parts = (title, mode, model, status, load, unload, stop, blood)
        self.box = QtWidgets.QVBoxLayout(self)
        self.box.setContentsMargins(8,5,8,5)
        self.box.setSpacing(4)
        self.variant = None
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Maximum)
        for part in self.parts:
            part.setParent(self)
        for label in (title,status):
            label.setSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Preferred)
            label.setTextFormat(QtCore.Qt.PlainText)
        self._arrange()

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self._arrange()

    def showEvent(self,event):
        super().showEvent(event)
        self._arrange()

    def _arrange(self):
        if not hasattr(self,'parts'):
            return
        title,mode,model,status,load,unload,stop,blood = self.parts
        actions = [load,unload,stop,blood]
        for part in [mode]+actions:
            part.ensurePolished()
        controls = sum(max(p.minimumWidth(),p.sizeHint().width())+6 for p in actions)
        selector = mode.sizeHint().width()+max(175,model.minimumWidth())+12
        width = self.width()-18
        # Keep each fixed control at its native size, including theme padding.
        if width >= controls+selector+320:
            rows = [[title,mode,model,status]+actions]
        elif width >= controls+selector+136:
            rows = [[mode,model,status]+actions]
        elif width >= max(controls,selector+135):
            rows = [[mode,model,status],actions]
        elif width >= controls:
            rows = [[mode,model],[status],actions]
        else:
            rows = [[mode,model],[status],[load,unload],[stop,blood]]
        key = tuple(tuple(id(p) for p in row) for row in rows)
        if key == self.variant:
            return
        self.variant = key
        while self.box.count():
            line = self.box.takeAt(0).layout()
            while line.count():
                line.takeAt(0)
            line.deleteLater()
        title.setVisible(title in rows[0])
        for row in rows:
            line = QtWidgets.QHBoxLayout()
            line.setSpacing(6)
            for part in row:
                line.addWidget(part, 3 if part is model else 2 if part is status else 1 if part is title else 0)
            self.box.addLayout(line)
        self.updateGeometry()


def _chat_gpu_report():
    """Read Windows counters for diagnosis only. No process control based on memory or name."""
    query = r"""
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
$rows = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory -ErrorAction SilentlyContinue
$rows | Where-Object { $_.DedicatedUsage -ge 128MB -and $_.Name -match '^pid_\d+_' } |
 Sort-Object DedicatedUsage -Descending | ForEach-Object {
  $num=[int]($_.Name.Split('_')[1])
  $app=Get-Process -Id $num -ErrorAction SilentlyContinue
  if ($app) { '{0} MiB   {1}   PID {2}' -f [math]::Round($_.DedicatedUsage/1MB),$app.ProcessName,$num }
 }
"""
    try:
        exe = Path(os.environ['SystemRoot'])/'System32/WindowsPowerShell/v1.0/powershell.exe'
        out = subprocess.run([str(exe),'-NoProfile','-NonInteractive','-Command',query],
                             capture_output=True,timeout=8,creationflags=subprocess.CREATE_NO_WINDOW)
        report = out.stdout.decode('utf-8-sig',errors='replace').strip()
        if report:
            rows = report.splitlines()
            report = '\n'.join(rows[:8]+[row for row in rows[8:] if 'magnitude-inference' in row.lower()])
            return 'Windows dedicated GPU memory (per adapter, ≥128 MiB)\n'+report
    except Exception:
        pass
    return 'GPU counters unavailable or no large allocations reported. In Task Manager → Details, add Dedicated GPU memory and sort it descending.'


def _inference_candidates(report):
    # A counter is a lead only. Verify the actual Windows image and creation time.
    rows = re.findall(r'(?im)^[ \t]*(\d+) MiB[ \t]+magnitude-inference(?:\.exe)?[ \t]+PID[ \t]+(\d+)[ \t]*$',report)
    return sorted({int(pid) for mib,pid in rows if int(mib)>=128 and 4<int(pid)<2**32})


def _port10100_process():
    """Identify the actual listening process independently from the chat lock."""
    query = r"""
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
$ids=@(Get-NetTCPConnection -LocalPort 10100 -State Listen -ErrorAction SilentlyContinue |
 Where-Object { $_.LocalAddress -in @('127.0.0.1','0.0.0.0','::','::1') } |
 Select-Object -ExpandProperty OwningProcess -Unique)
foreach ($num in $ids) {
 $p=Get-CimInstance Win32_Process -Filter "ProcessId=$num"
 if ($p) {
  $parent=Get-Process -Id $p.ParentProcessId -ErrorAction SilentlyContinue
  [pscustomobject]@{pid=$p.ProcessId;name=$p.Name;exe=$p.ExecutablePath;command=$p.CommandLine;
   parent=$parent.ProcessName;parentPid=$p.ParentProcessId} | ConvertTo-Json -Compress
 }
}
"""
    exe=Path(os.environ['SystemRoot'])/'System32/WindowsPowerShell/v1.0/powershell.exe'
    proc=subprocess.run([str(exe),'-NoProfile','-NonInteractive','-Command',query],
                        capture_output=True,timeout=12,creationflags=subprocess.CREATE_NO_WINDOW)
    if proc.returncode:
        raise RuntimeError('Windows could not query TCP listeners.')
    rows=[json.loads(line) for line in proc.stdout.decode('utf-8-sig').splitlines() if line.strip()]
    if not rows:
        raise RuntimeError('No listener found on port 10100 at the time of this check.')
    if len(rows)!=1:
        raise RuntimeError('Multiple listeners on port 10100. '+', '.join(str(x['name'])+' PID '+str(x['pid']) for x in rows))
    return rows[0]


def _verify_port10100(row):
    import ntpath
    pid, exe = int(row['pid']), row.get('exe') or ''
    name = ntpath.basename(exe).casefold()
    cli = _mag.find_cli()
    # Magnitude can use a versioned executable instead of its launcher.
    folder = ntpath.normcase(ntpath.dirname(exe))
    versions = ntpath.normcase(ntpath.join(str(Path.home()),'.magnitude','cli'))
    known = bool(cli and ntpath.normcase(exe)==ntpath.normcase(cli))
    versioned = (ntpath.dirname(folder)==versions and ntpath.basename(folder) not in ('','.','..'))
    if (not 4<pid<2**32 or name!='magnitude.exe' or not (known or versioned)
            or not re.search(r'(?i)(?:^|[\\/])magnitude\.exe"?\s+serve(?:\s|$)',(row.get('command') or '').strip())):
        raise RuntimeError('Not verified as an installed Magnitude serve process. No automatic shutdown.')
    return _inference_process(pid,server_path=exe)


def _port_status():
    if _mag.port_open():
        return 'Port 10100 is still busy. Click Unload again to inspect the listener.'
    return 'Port 10100 is available.'


def _inference_process(pid, approved=None, server_path=None):
    """Check identity on the same Windows handle used to stop the selected worker."""
    import ctypes as c
    import ntpath
    from ctypes import wintypes as w
    kernel = c.WinDLL('kernel32',use_last_error=True)
    def api(name, result, *args):
        f = getattr(kernel,name)
        f.restype, f.argtypes = result,args
        return f
    access = 0x1000 | 0x100000  # QUERY_LIMITED_INFORMATION and SYNCHRONIZE
    if approved is not None:
        access |= 1  # PROCESS_TERMINATE only after manual confirmation
    handle = api('OpenProcess',w.HANDLE,w.DWORD,w.BOOL,w.DWORD)(access,False,pid)
    if not handle:
        raise c.WinError(c.get_last_error())
    try:
        wait = api('WaitForSingleObject',w.DWORD,w.HANDLE,w.DWORD)
        size = w.DWORD(32768)
        path = c.create_unicode_buffer(size.value)
        if not api('QueryFullProcessImageNameW',w.BOOL,w.HANDLE,w.DWORD,w.LPWSTR,c.POINTER(w.DWORD))(
                handle,0,path,c.byref(size)):
            raise c.WinError(c.get_last_error())
        times = [w.FILETIME() for _ in range(4)]
        if not api('GetProcessTimes',w.BOOL,w.HANDLE,*([c.POINTER(w.FILETIME)]*4))(
                handle,*(c.byref(t) for t in times)):
            raise c.WinError(c.get_last_error())
        if server_path is not None:
            valid = (ntpath.basename(path.value).casefold()=='magnitude.exe' and
                     ntpath.normcase(path.value)==ntpath.normcase(server_path))
        else:
            valid = ntpath.basename(path.value).casefold()=='magnitude-inference.exe'
        if not valid or wait(handle,0)!=258:
            raise RuntimeError('The worker exited or Windows reported a different executable.')
        identity = (pid,path.value,(times[0].dwHighDateTime<<32)|times[0].dwLowDateTime)
        if approved is None:
            return identity
        if identity != approved:
            raise RuntimeError('Worker changed since confirmation. No process stopped.')
        if not api('TerminateProcess',w.BOOL,w.HANDLE,w.UINT)(handle,1):
            raise c.WinError(c.get_last_error())
        if wait(handle,4000)!=0:
            raise RuntimeError('Windows has not confirmed that the worker exited. Check again before loading.')
    finally:
        api('CloseHandle',w.BOOL,w.HANDLE)(handle)


class _ChatGpuProbe(QtCore.QThread):
    def __init__(self,root,parent):
        super().__init__(parent)
        self.root, self.match, self.error, self.report = root,None,'',''

        self.listener = None
        self.worker = None
        self.report_only = False

    def run(self):
        self.report = _chat_gpu_report()
        if self.report_only:
            return
        try:
            self.match = _probe_chat_orphan(self.root)
        except Exception as exc:
            self.error = str(exc)
        if not self.match and not self.report_only and _mag.port_open():
            try:
                row = _port10100_process()
                self.report += f"\n\nPort 10100 • {row['name']} • PID {row['pid']}\n{row.get('exe') or 'Path unavailable'}"
                if row.get('parent'):
                    self.report += f"\nParent: {row['parent']} (PID {row['parentPid']})"
                self.listener = _verify_port10100(row)
            except Exception as exc:
                self.error = 'Port 10100: '+str(exc)
        if not self.match:
            candidates = _inference_candidates(self.report)
            if len(candidates)==1:
                try:
                    self.worker = _inference_process(candidates[0])
                except Exception as exc:
                    self.error += '\nWorker verification failed. '+str(exc)
            elif candidates:
                self.error += '\nMultiple Magnitude workers found. Cannot identify which one to stop.'


class LlamaChatWindow(TelegramAgentMixin, QtWidgets.QMainWindow):
    framevisionFullscreenRequested = QtCore.Signal(bool)

    def __init__(self):
        super().__init__()
        self.fv_root = _find_fv_root()
        self.chat_dir = _chat_dir(self.fv_root)
        self.attachment_temp_dir = _attachment_temp_dir(self.fv_root)
        self.settings_path = _settings_path(self.fv_root)
        self.assistant_jobs_path = _assistant_jobs_path(self.fv_root)

        os.makedirs(self.chat_dir, exist_ok=True)
        os.makedirs(self.attachment_temp_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.assistant_jobs_path), exist_ok=True)
        _ensure_memory_folders(self.fv_root)

        self.sessions: List[ChatSession] = []
        self.current_session_id: Optional[str] = None
        self._persona_voice_profiles = {}
        self._persona_voice_scope = None
        self._persona_voice_session_id = None
        self._default_nano_voice = {}
        self._missing_persona_voice = False
        self._saved_model_path = ""
        self._saved_template = ("auto", "")
        self._bubble_color_auto = False
        self._bubble_color_base = DEFAULT_BUBBLE_BASE_COLOR
        self._bubble_color_assistant = DEFAULT_BUBBLE_ASSISTANT_COLOR
        self._bubble_color_user = DEFAULT_BUBBLE_USER_COLOR

        self.server_process: Optional[QtCore.QProcess] = None
        self._mag_task = None
        self._mag_runtime = None
        self._mag_mapping = {}
        self._mag_scanned_root = None
        self._mag_scanned_paths = ()
        self._mag_backend = "llama.cpp"
        self._mag_fallback_once = False
        self._mag_consent = False
        self._mag_cancel_pending = False
        self.server_boot_thread: Optional[ServerBootThread] = None
        self.chat_thread: Optional[ChatCompletionThread] = None
        self.server_port: Optional[int] = None
        self.server_url: str = ""
        self.server_ready: bool = False
        self.loaded_model_path: str = ""
        self.loaded_template: Tuple[str, str] = ("auto", "")
        self._llm_gpu_lock_active: bool = False
        self.loaded_ctx_size: int = 0
        self.loaded_mtp_enabled: bool = False
        self._server_mtp_args_active: bool = False
        self._mtp_retry_without_mtp_pending: bool = False
        self._force_disable_mtp_once: bool = False
        self._runner_mtp_support_cache: Dict[str, bool] = {}
        self.server_log_tail: List[str] = []
        self._last_llm_speed_text: str = ""
        self._current_llm_speed_text: str = ""
        self.pending_generate_session_id: str = ""
        self.pending_retry_generation: bool = False
        # The chat that owns the currently running LLM completion.
        # Never use the visible/current chat as the destination when a reply finishes,
        # because the user may switch chats while the model is thinking.
        self._active_generation_session_id: str = ""
        self._pending_generation_update: Optional[Dict[str, Any]] = None
        self._last_user_text_sent: str = ""
        self._auto_retry_templates: List[Tuple[str, str]] = []
        self._auto_retry_original_selection: Tuple[str, str] = ("auto", "")
        self.effective_template_on_server: Tuple[str, str] = ("auto", "")
        self.pending_attachments: List[Dict[str, Any]] = []
        self.voice_answer_enabled: bool = False
        self._nano_tts_thread: Optional[NanoTtsThread] = None
        self._nano_test_wav = ""
        self._nano_player = None
        self._nano_audio = None
        # Desktop speech on Windows is played by a separate lightweight Python
        # process. No Qt media backend stop/setSource call can block the GUI.
        self._nano_playback_process = None
        self._nano_playback_path = ""
        self._nano_playback_key = None
        self._nano_playback_started = 0.0
        self._nano_playback_offset = 0.0
        self._nano_resume_points = {}
        self._stream_voice_state = None
        self._nano_retired_players = []
        self._nano_playback_timer = None
        app = QtCore.QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._stop_windows_nano_playback)
            app.aboutToQuit.connect(self._shutdown_stream_voice)
        self._nano_pending_session_id: str = ""
        self._nano_pending_message_id: str = ""
        self._voice_stop_requested: bool = False
        self._voice_job_id: int = 0
        self._retired_nano_threads: List[NanoTtsThread] = []
        self._nano_installer_process: Optional[QtCore.QProcess] = None
        self._pending_seedvr2_request: Optional[Dict[str, Any]] = None
        self._pending_ace15_music_request: Optional[Dict[str, Any]] = None
        self._pending_planner_agent_request: Optional[Dict[str, Any]] = None
        self._pending_music_clip_agent_request: Optional[Dict[str, Any]] = None
        self._music_clip_agent_has_active_project: bool = False
        self._pending_model_manager_request: Optional[Dict[str, Any]] = None
        self._planner_skill_thread: Optional[ChatCompletionThread] = None
        self._planner_skill_waiting_for_server: bool = False
        # Chat mode is the safe/default conversational mode. FrameVision workflow
        # triggers are only active when Agent mode is explicitly enabled.
        self._agent_mode_enabled: bool = False
        self._awareness_enabled = False
        self._framevision_fullscreen_active = False
        try:
            from helpers.fv_assistant_router import FrameVisionAssistantRouter
        except Exception:
            try:
                from fv_assistant_router import FrameVisionAssistantRouter  # type: ignore
            except Exception:
                FrameVisionAssistantRouter = None  # type: ignore
        self._fv_assistant_router = FrameVisionAssistantRouter(self.fv_root) if FrameVisionAssistantRouter else None
        self._telegram_bridge = None
        self._telegram_routers: Dict[str, Any] = {}
        self._telegram_remote_wizards: Dict[str, Dict[str, Any]] = {}
        self._telegram_remote_installs: Dict[str, Dict[str, Any]] = {}
        # One remote LLM Agent request at a time. Deterministic Telegram commands
        # still bypass the LLM entirely; this state is only used as a fallback for
        # natural-language requests that the deterministic router does not understand.
        self._telegram_agent_pending: Optional[Dict[str, Any]] = None
        self._telegram_agent_thread: Optional[ChatCompletionThread] = None

        # Autonomous Agent projects are different from the deterministic Planner:
        # the LLM owns the story/clip/music plan, FrameVision only executes it.
        self._telegram_autonomous_sessions: Dict[str, Dict[str, Any]] = {}
        self._telegram_autonomous_timer = QtCore.QTimer(self)
        self._telegram_autonomous_timer.setInterval(5000)
        self._telegram_autonomous_timer.timeout.connect(self._telegram_autonomous_poll)
        self._telegram_autonomous_timer.start()
        self._telegram_autonomous_load_sessions()

        self._syncing_model_selectors = False
        self._loading_session_state = False
        self._last_ui_model_path = ""
        self._startup_llm_memory_context: str = ""
        self._last_memory_sources: List[str] = []
        self._memory_context_mode_for_next_generation: str = "auto"
        self.pinned_chats: List[Dict[str, Any]] = []
        # Default prompt for brand-new chats. Normal/pinned chat system prompts are
        # stored on the ChatSession itself and must not leak back into global settings.
        self._default_new_chat_system_prompt: str = ""

        self._save_timer = QtCore.QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.timeout.connect(self._save_all)

        # FrameVision can apply its theme after this pane has already been constructed.
        # Do not leave the chat on the standalone/default palette until the next settings change.
        self._theme_refresh_timer = QtCore.QTimer(self)
        self._theme_refresh_timer.setSingleShot(True)
        self._theme_refresh_timer.timeout.connect(self._refresh_host_theme_now)
        self._last_theme_signature: str = ""

        self._assistant_jobs: List[Dict[str, Any]] = []
        self._assistant_job_timer = QtCore.QTimer(self)
        self._assistant_job_timer.setInterval(1200)
        self._assistant_job_timer.timeout.connect(self._poll_assistant_jobs)

        self.setWindowTitle("FrameVision - Llama Chat UI")
        self.resize(1480, 900)

        self._build_ui()
        self._apply_style()
        self._load_settings()
        self._load_pinned_chats()
        self._apply_style()
        self._schedule_host_theme_refresh(0)
        self._schedule_host_theme_refresh(80)
        self._schedule_host_theme_refresh(350)
        self._load_sessions()
        self._load_assistant_jobs()
        self._apply_send_button_guard()
        self._assistant_job_timer.start()
        self.settings_dialog.refresh_models()
        self.settings_dialog.refresh_templates()

        if self._saved_model_path:
            self.settings_dialog.select_model_by_path(self._saved_model_path)
        self.settings_dialog.select_template(*self._saved_template)
        self._last_ui_model_path = self.current_model_path()
        self._rebuild_quick_model_combo()
        self.settings_dialog.chk_magnitude.toggled.connect(self._magnitude_toggle)
        self._web_runtime = None
        self._web_watch = QtCore.QTimer(self)
        self._web_watch.setInterval(1500)
        self._web_watch.timeout.connect(self._mag_web_poll)
        self.settings_dialog.btn_mag_web.clicked.connect(self._mag_web_start)
        self.settings_dialog.btn_mag_web_stop.clicked.connect(self._mag_web_stop)
        self.settings_dialog.btn_magnitude_scan.clicked.connect(self._magnitude_scan)
        self.settings_dialog.btn_magnitude_drafter.clicked.connect(self._magnitude_choose_drafter)
        self.settings_dialog.btn_refresh_models.clicked.connect(self._magnitude_refresh_if_enabled)
        self.settings_dialog.ed_model_root.editingFinished.connect(self._magnitude_root_changed)
        self.settings_dialog.btn_browse_model_root.clicked.connect(self._magnitude_root_changed)
        self.settings_dialog.btn_magnitude_scan.setEnabled(self.settings_dialog.chk_magnitude.isChecked())
        app = QtCore.QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._magnitude_shutdown_on_exit)
        if self.settings_dialog.chk_magnitude.isChecked():
            self.settings_dialog.lbl_magnitude.setText("Enabled — scans when opening settings or loading a model.")

        if not self.sessions:
            self._new_chat()
        else:
            self._select_session(self.current_session_id or self.sessions[0].id)

        # Telegram is deliberately started only after settings, sessions and the
        # assistant router are ready. It never loads the local LLM for direct commands.
        try:
            self._restart_telegram_bridge()
        except Exception as exc:
            try:
                self.settings_dialog.lbl_telegram_status.setText(f"Telegram error: {exc}")
            except Exception:
                pass

        # Fancy banner: shared working QLabel style and per-tab default palette.
        try:
            from helpers.fancy_banner import install_fancy_banner
        except ModuleNotFoundError:
            from fancy_banner import install_fancy_banner
        install_fancy_banner(self, 'Chat with Local Models', 'chat')
        

    # ---------- Telegram remote control ----------
    def _telegram_allowed_ids(self) -> List[str]:
        try:
            raw = str(self.settings_dialog.ed_telegram_user_ids.text() or "")
        except Exception:
            raw = ""
        return [x.strip() for x in re.split(r"[,;\s]+", raw) if x.strip()]

    def _stop_telegram_bridge(self) -> None:
        bridge = getattr(self, "_telegram_bridge", None)
        self._telegram_bridge = None
        if bridge is not None:
            try:
                bridge.stop()
            except Exception:
                pass
            try:
                bridge.wait(2500)
            except Exception:
                pass

    def _restart_telegram_bridge(self) -> None:
        self._stop_telegram_bridge()
        try:
            enabled = bool(self.settings_dialog.chk_telegram_enabled.isChecked())
            token = str(self.settings_dialog.ed_telegram_token.text() or "").strip()
            allowed = self._telegram_allowed_ids()
        except Exception:
            enabled, token, allowed = False, "", []
        if not enabled:
            try:
                self.settings_dialog.lbl_telegram_status.setText("Telegram is off")
            except Exception:
                pass
            return
        try:
            try:
                from helpers.telegram_bridge import TelegramBridgeThread  # type: ignore
            except Exception:
                from telegram_bridge import TelegramBridgeThread  # type: ignore
            if TelegramBridgeThread is None:
                raise RuntimeError("PySide6 Telegram bridge is unavailable")
            bridge = TelegramBridgeThread(self.fv_root, token, allowed, self)
            bridge.incoming.connect(self._on_telegram_message)
            bridge.statusChanged.connect(self._on_telegram_status)
            self._telegram_bridge = bridge
            bridge.start()
            self.settings_dialog.lbl_telegram_status.setText("Connecting to Telegram…")
        except Exception as exc:
            self.settings_dialog.lbl_telegram_status.setText(f"Telegram failed: {exc}")

    def _on_telegram_status(self, text: str) -> None:
        try:
            self.settings_dialog.lbl_telegram_status.setText(str(text or ""))
        except Exception:
            pass

    def _conversation_toggle(self, enabled):
        if not enabled:
            timer = getattr(self, '_conversation_timer', None)
            if timer: timer.stop()
            self._conversation_discard()
            self.btn_mic.setEnabled(getattr(self, '_stt_thread', None) is None)
            self.btn_stt_file.setEnabled(getattr(self, '_stt_thread', None) is None)
            self.lbl_stt.setText('Conversation stopped')
            return
        if getattr(self, '_voice_capture', None) is not None or getattr(self, '_stt_thread', None) is not None or not _nano_ready(self.fv_root) or QtMultimedia is None:
            self.btn_conversation.setChecked(False)
            self.lbl_stt.setText('Finish voice activity and install Nano Edge before starting conversation.')
            return
        self._set_voice_enabled(True)
        self._conversation_session = self.current_session_id
        self._conversation_epoch = getattr(self, '_conversation_epoch', 0) + 1
        self._conversation_cooldown = 0
        self.btn_mic.setEnabled(False); self.btn_stt_file.setEnabled(False)
        if not getattr(self, '_conversation_timer', None):
            self._conversation_timer = QtCore.QTimer(self)
            self._conversation_timer.setInterval(50)
            self._conversation_timer.timeout.connect(self._conversation_tick)
        self._conversation_timer.start()
        self._conversation_tick()

    def _conversation_discard(self):
        source = getattr(self, '_conversation_source', None)
        self._conversation_source = None
        if source is not None:
            source.stop(); source.deleteLater()
        self._conversation_pcm = bytearray()
        self._conversation_speech = False
        self._conversation_hits = 0

    def _conversation_tick(self):
        import time
        import numpy as np
        if not self.btn_conversation.isChecked(): return
        if self.current_session_id != self._conversation_session or not self.chk_answer_voice.isChecked():
            self.btn_conversation.setChecked(False); return
        player = getattr(self, '_nano_player', None)
        playing = (self._voice_activity_in_progress()
                   or getattr(self, '_nano_playback_process', None) is not None
                   or bool(getattr(self, '_nano_retired_players', []))
                   or (player is not None and player.playbackState() != QtMultimedia.QMediaPlayer.PlaybackState.StoppedState))
        busy = (getattr(self, '_tinyasr_install_prompt', False) or getattr(self, '_stt_thread', None) is not None or not self.btn_send.isEnabled()
                or getattr(self, '_nano_tts_thread', None) is not None or playing
                or getattr(self, '_retired_nano_threads', []) or getattr(self, 'pending_generate_session_id', '')
                or self.ed_prompt.toPlainText().strip() or self.pending_attachments)
        now = time.monotonic()
        if busy:
            self._conversation_discard()
            self._conversation_cooldown = now + .65
            if getattr(self, '_stt_thread', None) is None:
                self.lbl_stt.setText('Conversation · waiting for reply / empty composer')
            return
        if now < self._conversation_cooldown: return
        try:
            if getattr(self, '_conversation_source', None) is None:
                device = QtMultimedia.QMediaDevices.defaultAudioInput()
                if device.isNull(): raise RuntimeError('No microphone detected')
                fmt = QtMultimedia.QAudioFormat()
                fmt.setSampleRate(16000); fmt.setChannelCount(1)
                fmt.setSampleFormat(QtMultimedia.QAudioFormat.SampleFormat.Int16)
                if not device.isFormatSupported(fmt): fmt = device.preferredFormat()
                self._conversation_fmt = fmt
                self._conversation_source = QtMultimedia.QAudioSource(device, fmt, self)
                self._conversation_io = self._conversation_source.start()
                if self._conversation_io is None: raise RuntimeError('Cannot open microphone')
                self._conversation_pcm = bytearray(); self._conversation_tail = b''
                self._conversation_speech = False; self._conversation_hits = 0
                self.lbl_stt.setText('Conversation · listening…')
                return
            fmt = self._conversation_fmt
            F = QtMultimedia.QAudioFormat.SampleFormat
            types = {F.Int16:'<i2', F.Int32:'<i4', F.UInt8:'u1', F.Float:'<f4'}
            dtype = np.dtype(types[fmt.sampleFormat()])
            raw = self._conversation_tail + bytes(self._conversation_io.readAll())
            frame = dtype.itemsize * fmt.channelCount()
            end = len(raw) // frame * frame
            self._conversation_tail = raw[end:]
            if not end: return
            a = np.frombuffer(raw[:end], dtype=dtype).astype(np.float32)
            if fmt.sampleFormat() == F.Int16: a /= 32768
            elif fmt.sampleFormat() == F.Int32: a /= 2147483648
            elif fmt.sampleFormat() == F.UInt8: a = (a-128)/128
            a = a.reshape(-1, fmt.channelCount()).mean(axis=1)
            a = np.nan_to_num(a, nan=0., posinf=0., neginf=0.)
            loud = float(np.sqrt(np.mean(a*a))) >= 10 ** (self.sp_conversation_level.value()/20)
            pcm = (np.clip(a,-1,1)*32767).astype('<i2').tobytes()
            self._conversation_pcm.extend(pcm)
            if not self._conversation_speech:
                self._conversation_hits = self._conversation_hits + 1 if loud else 0
                keep = int(fmt.sampleRate() * .45)*2
                if len(self._conversation_pcm)>keep: del self._conversation_pcm[:-keep]
                # Two consecutive 50 ms polls catch brief answers but reject isolated clicks.
                if self._conversation_hits >= 2:
                    self._conversation_speech = True; self._conversation_last = now
                    self.lbl_stt.setText('Conversation · hearing you…')
                return
            if loud: self._conversation_last = now
            if now-self._conversation_last < self.sp_conversation_pause.value() and len(self._conversation_pcm)<fmt.sampleRate()*2*55: return
            folder = Path(self.fv_root)/'temp'/'llm_stt'; folder.mkdir(parents=True, exist_ok=True)
            path = folder/(uuid.uuid4().hex+'.wav')
            with wave.open(str(path),'wb') as out:
                out.setnchannels(1); out.setsampwidth(2); out.setframerate(fmt.sampleRate()); out.writeframes(self._conversation_pcm)
            self._conversation_discard()
            self._voice_transcribe(str(path), cleanup=True, conversation=True)
        except Exception as exc:
            self.btn_conversation.setChecked(False)
            self.lbl_stt.setText('Conversation error: '+str(exc))

    def _voice_pick_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Transcribe audio", "", "Audio (*.wav *.ogg *.opus *.mp3 *.m4a *.flac *.aac *.webm);;All files (*)")
        if path:
            self._voice_transcribe(path)

    def _voice_record_start(self):
        if getattr(self, "_stt_thread", None) is not None or getattr(self, "_tinyasr_install_prompt", False):
            return
        if QtMultimedia is None:
            self.lbl_stt.setText("Qt Multimedia unavailable")
            return
        try:
            device = QtMultimedia.QMediaDevices.defaultAudioInput()
            if device.isNull():
                raise RuntimeError("No microphone detected")
            fmt = QtMultimedia.QAudioFormat()
            fmt.setSampleRate(16000); fmt.setChannelCount(1)
            fmt.setSampleFormat(QtMultimedia.QAudioFormat.SampleFormat.Int16)
            if not device.isFormatSupported(fmt):
                fmt = device.preferredFormat()
            if fmt.sampleFormat() not in (QtMultimedia.QAudioFormat.SampleFormat.Int16, QtMultimedia.QAudioFormat.SampleFormat.Int32, QtMultimedia.QAudioFormat.SampleFormat.UInt8, QtMultimedia.QAudioFormat.SampleFormat.Float):
                raise RuntimeError("Unsupported microphone format")
            self._stop_talking()
            self._voice_capture_format = fmt
            self._voice_capture_buffer = QtCore.QBuffer(self)
            self._voice_capture_buffer.open(QtCore.QIODevice.OpenModeFlag.ReadWrite)
            self._voice_capture = QtMultimedia.QAudioSource(device, fmt, self)
            self._voice_capture.start(self._voice_capture_buffer)
            self.lbl_stt.setText("Listening… release Mic to transcribe")
            self._voice_capture_timer = QtCore.QTimer(self)
            self._voice_capture_timer.setSingleShot(True)
            self._voice_capture_timer.timeout.connect(self._voice_record_stop)
            self._voice_capture_timer.start(55000)
        except Exception as exc:
            self.lbl_stt.setText(str(exc))

    def _voice_record_stop(self):
        source = getattr(self, "_voice_capture", None)
        if source is None:
            return
        self._voice_capture = None
        try:
            self._voice_capture_timer.stop(); self._voice_capture_timer.deleteLater()
            source.stop(); source.deleteLater()
            buf = self._voice_capture_buffer
            raw = bytes(buf.data()); buf.close(); buf.deleteLater()
            fmt = self._voice_capture_format
            import numpy as np
            F = QtMultimedia.QAudioFormat.SampleFormat
            if fmt.sampleFormat() == F.Float:
                raw = (np.clip(np.frombuffer(raw, dtype='<f4'), -1, 1)*32767).astype('<i2').tobytes()
            elif fmt.sampleFormat() == F.Int32:
                raw = (np.frombuffer(raw, dtype='<i4') >> 16).astype('<i2').tobytes()
            elif fmt.sampleFormat() == F.UInt8:
                raw = ((np.frombuffer(raw, dtype='u1').astype('int16')-128)*256).astype('<i2').tobytes()
            folder = Path(self.fv_root) / 'temp' / 'llm_stt'; folder.mkdir(parents=True, exist_ok=True)
            path = folder / (uuid.uuid4().hex + '.wav')
            with wave.open(str(path), 'wb') as out:
                out.setnchannels(fmt.channelCount()); out.setsampwidth(2); out.setframerate(fmt.sampleRate()); out.writeframes(raw)
            self._voice_transcribe(str(path), cleanup=True)
        except Exception as exc:
            self.lbl_stt.setText('Microphone error: ' + str(exc))

    def _on_telegram_message(self, payload):
        data = dict(payload) if isinstance(payload, dict) else {}
        chat = str(data.get('chat_id') or '')
        voices = [a for a in data.get('attachments', []) if a.get('kind') == 'voice']
        if not voices:
            if not data.get('_voice_transcribed') and not data.get('_agent_generated'):
                getattr(self, '_voice_reply_chats', set()).discard(chat)
            return super()._on_telegram_message(payload)
        if not self.settings_dialog.chk_telegram_stt.isChecked():
            self._telegram_send_text(chat, 'Voice recognition is disabled in FrameVision settings.')
            return
        self._voice_transcribe(voices[0]['path'], payload=data, cleanup=True)

    def _voice_transcribe(self, path, payload=None, cleanup=False, conversation=False):
        chat = str((payload or {}).get('chat_id') or '')
        if getattr(self, '_tinyasr_install_prompt', False) or getattr(self, '_stt_thread', None) is not None or getattr(self, '_voice_capture', None) is not None:
            if chat:
                self._telegram_send_text(chat, 'Voice tools are busy. Please resend your recording shortly.')
            else: self.lbl_stt.setText('Voice tools are busy')
            if cleanup:
                try: Path(path).unlink(missing_ok=True)
                except OSError: pass
            return
        try:
            backend = self.settings_dialog.cmb_stt_backend.currentData()
            if backend == "tinyasr":
                try:
                    from helpers.fv_tinyasr import TinyRecognitionThread, runtime_ready
                except ImportError:
                    from fv_tinyasr import TinyRecognitionThread, runtime_ready
                allow_install = False
                if not runtime_ready(self.fv_root):
                    if chat:
                        raise RuntimeError("TinyASR needs its first desktop installation. Use Mic in FrameVision once.")
                    self._tinyasr_install_prompt = True
                    try:
                        answer = QtWidgets.QMessageBox.question(
                            self, "Install TinyASR CPU runtime?",
                            "TinyASR does not yet have an official Windows binary. Build it once using "
                            "a portable Rust toolchain (several hundred MB), then download the selected "
                            "language pack (~30–40 MB). Everything stays in models/asr/tinyasr. "
                            "No system Python or PATH changes. Proceed?",
                            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                            QtWidgets.QMessageBox.No)
                    finally:
                        self._tinyasr_install_prompt = False
                    if answer != QtWidgets.QMessageBox.Yes:
                        if conversation:
                            self.btn_conversation.setChecked(False)
                        self.lbl_stt.setText("TinyASR installation canceled")
                        if cleanup:
                            Path(path).unlink(missing_ok=True)
                        return
                    allow_install = True
                th = TinyRecognitionThread(self.fv_root, path,
                    self.settings_dialog.cmb_tinyasr_language.currentData(), allow_install, self)
            else:
                try: from helpers.fv_voice_input import RecognitionThread
                except ImportError: from fv_voice_input import RecognitionThread
                th = RecognitionThread(self.fv_root, path, self)
            th.backend_name = "TinyASR" if backend == "tinyasr" else "Parakeet"
            th.payload = payload; th.cleanup = cleanup
            th.conversation = conversation
            th.conversation_epoch = getattr(self, "_conversation_epoch", 0)
            self._stt_thread = th
            self.btn_mic.setEnabled(False); self.btn_stt_file.setEnabled(False)
            th.status.connect(self._voice_status)
            th.result.connect(self._voice_result)
            th.failed.connect(self._voice_failed)
            th.finished.connect(self._voice_finished)
            self.lbl_stt.setText('Preparing voice tools…')
            if chat:
                getattr(self, '_voice_reply_chats', set()).discard(chat)
                self._telegram_send_text(chat, 'Preparing voice tools / transcribing…')
            th.start()
        except Exception as exc:
            self.lbl_stt.setText('Voice error: ' + str(exc))
            if chat: self._telegram_send_text(chat, 'Voice error: ' + str(exc))
            if cleanup:
                try: Path(path).unlink(missing_ok=True)
                except OSError: pass

    def _voice_status(self, text):
        self.lbl_stt.setText(text)
        th = getattr(self, '_stt_thread', None)
        chat = str((getattr(th, 'payload', None) or {}).get('chat_id') or '')
        if chat and text == 'Installing voice tools…': self._telegram_send_text(chat, text)
        if chat and text.startswith('Downloading Parakeet:') and not getattr(th, 'download_notified', False):
            th.download_notified = True
            self._telegram_send_text(chat, 'Installing voice tools: downloading Parakeet (~670 MB). Your recording will be transcribed automatically.')

    def _voice_result(self, text, elapsed):
        th = self.sender()
        self.lbl_stt.setText(f'Voice ready · {getattr(th, "backend_name", "CPU")} · CPU · {elapsed:.2f}s transcription')
        data = getattr(th, 'payload', None)
        if data:
            chat = str(data.get('chat_id') or '')
            bridge = getattr(self, '_telegram_bridge', None)
            if bridge: bridge.send_text(chat, 'Heard: ' + text)
            # Keep all existing text routing and agent safeguards intact.
            if not hasattr(self, '_voice_reply_chats'): self._voice_reply_chats = set()
            self._voice_reply_chats.add(chat)
            data = dict(data, text=text, _voice_transcribed=True,
                        attachments=[a for a in data.get('attachments', []) if a.get('kind') != 'voice'])
            self._on_telegram_message(data)
        elif getattr(th, 'conversation', False):
            if not self.btn_conversation.isChecked() or th.conversation_epoch != self._conversation_epoch: return
            if not text.strip():
                self._conversation_missed()
                return
            if text.lower().strip(' .!?') in ('stop listening', 'end conversation', 'stop conversation'):
                self.btn_conversation.setChecked(False); return
            if self.current_session_id != self._conversation_session or self.ed_prompt.toPlainText().strip() or self.pending_attachments or not self.btn_send.isEnabled():
                self.btn_conversation.setChecked(False)
                self.lbl_stt.setText('Conversation stopped: chat changed or busy'); return
            self.ed_prompt.setPlainText(text)
            self._conversation_cooldown = __import__('time').monotonic() + 1.0
            self._send_message()
            self._conversation_session = self.current_session_id
        else:
            existing = self.ed_prompt.toPlainText().strip()
            self.ed_prompt.setPlainText((existing + '\n' if existing else '') + text)
            if self.settings_dialog.chk_stt_auto.isChecked() and self.btn_send.isEnabled(): self._send_message()

    def _conversation_missed(self):
        # The normal timer will reopen the mic after thread cleanup and
        # only when playback is idle, the composer is clear and chat is unchanged.
        self._conversation_cooldown = time.monotonic() + 0.65
        self.lbl_stt.setText("Conversation · didn't catch that, listening again…")

    def _voice_failed(self, text):
        th = self.sender()
        if getattr(th, "conversation", False):
            if (not self.btn_conversation.isChecked()
                    or th.conversation_epoch != self._conversation_epoch
                    or self.current_session_id != self._conversation_session):
                return
            reason = text.strip().casefold().rstrip(".!")
            if reason in {"no speech detected", "no speech recognized", "no speech found",
                          "empty transcription", "no transcription returned", "audio too short",
                          "recording too short", "no text recognized"}:
                self._conversation_missed()
                return
            if getattr(th, "backend_name", "") == "TinyASR":
                self.btn_conversation.setChecked(False)
        self.lbl_stt.setText('Voice error: ' + text[:220])
        chat = str((getattr(th, 'payload', None) or {}).get('chat_id') or '')
        if chat: self._telegram_send_text(chat, 'Voice recognition failed: ' + text[:500])

    def _voice_finished(self):
        th = self.sender()
        if getattr(th, 'cleanup', False):
            try: th.path.unlink(missing_ok=True)
            except OSError: pass
        if getattr(self, '_stt_thread', None) is th: self._stt_thread = None
        self.btn_mic.setEnabled(not self.btn_conversation.isChecked()); self.btn_stt_file.setEnabled(not self.btn_conversation.isChecked())
        th.deleteLater()

    def _telegram_voice_reply(self, chat_id, text):
        if not self.settings_dialog.chk_telegram_tts.isChecked() or not _nano_ready(self.fv_root): return
        spoken = _strip_text_for_tts(str(text or ''))[:3500]
        if not spoken: return
        jobs = getattr(self, '_telegram_voice_jobs', None)
        if jobs is None: self._telegram_voice_jobs = jobs = []
        if len(jobs) >= 3: return
        folder = Path(self.fv_root) / 'temp' / 'telegram_voice'; folder.mkdir(parents=True, exist_ok=True)
        path = str(folder / (uuid.uuid4().hex + '.wav'))
        th = NanoTtsThread(_nano_model_dir(self.fv_root), self.settings_dialog.nano_voice_choice(), self.settings_dialog.sp_nano_speed.value(), spoken, path, self)
        th.chat_id = str(chat_id); jobs.append(th)
        th.succeeded.connect(self._telegram_voice_ready)
        th.failed.connect(self._telegram_voice_failed)
        th.finished.connect(self._telegram_voice_finished)
        th.start()

    def _telegram_voice_ready(self, path):
        th = self.sender(); bridge = getattr(self, '_telegram_bridge', None)
        if bridge: bridge.send_voice(th.chat_id, path)
        else:
            try: Path(path).unlink(missing_ok=True)
            except OSError: pass

    def _telegram_voice_failed(self, text):
        self.lbl_stt.setText('Telegram voice reply failed: ' + str(text)[:180])

    def _telegram_voice_finished(self):
        th = self.sender()
        if th in self._telegram_voice_jobs: self._telegram_voice_jobs.remove(th)
        th.deleteLater()

    def _telegram_send_text(self, chat_id: str, text: str) -> None:
        bridge = getattr(self, "_telegram_bridge", None
        )
        if bridge is not None:
            try:
                bridge.send_text(str(chat_id), str(text or "Done."))
                if str(chat_id) in getattr(self, '_voice_reply_chats', set()):
                    self._telegram_voice_reply(chat_id, text)
            except Exception:
                pass

    def _telegram_send_media_path(self, chat_id: str, path: str, caption: str = "") -> bool:
        """Best-effort delivery of an already-created local media file to Telegram.

        TelegramBridge implementations used by FrameVision have changed over time,
        so prefer an explicit media method when available and fall back to the
        bridge's result watcher.  Failure here must never break the creator job.
        """
        path = str(path or "").strip()
        if not path or not os.path.isfile(path):
            return False
        bridge = getattr(self, "_telegram_bridge", None)
        if bridge is None:
            return False
        for name in ("send_video", "send_file", "send_document"):
            fn = getattr(bridge, name, None)
            if not callable(fn):
                continue
            for args in ((str(chat_id), path, str(caption or "")), (str(chat_id), path)):
                try:
                    fn(*args)
                    return True
                except TypeError:
                    continue
                except Exception:
                    break
        watcher = getattr(bridge, "watch_result", None)
        if callable(watcher):
            try:
                watcher(str(chat_id), "music_clip", "video", path, time.time() - 2.0)
                return True
            except Exception:
                pass
        return False

    def _telegram_music_clip_event(self, chat_id: str, event: Dict[str, Any]) -> None:
        """Route asynchronous Music Clip Creator events back to their Telegram chat."""
        try:
            data = dict(event or {})
        except Exception:
            return
        kind = str(data.get("type") or "").strip().lower()
        if kind == "progress":
            self._telegram_send_text(chat_id, str(data.get("message") or "Music Clip Creator is working..."))
            return
        if kind == "hybrid_fallback":
            self._telegram_send_text(chat_id, str(data.get("message") or "Hybrid MiniMax model is unavailable; using normal Ref2VA."))
            return
        if kind == "clip_done":
            path = str(data.get("path") or "").strip()
            index = int(data.get("shot_index") or 0)
            completed = int(data.get("completed") or 0)
            total = int(data.get("total") or 0)
            suffix = f" ({completed}/{total})" if completed and total else ""
            caption = f"Music video clip {index} is ready{suffix}."
            if not self._telegram_send_media_path(chat_id, path, caption):
                self._telegram_send_text(chat_id, caption)
            return
        if kind in {"clip_failed", "error", "failed"}:
            index = int(data.get("shot_index") or 0)
            detail = str(data.get("message") or "Unknown error").strip()
            prefix = f"Music video clip {index} failed" if index else "Music Clip Creator failed"
            self._telegram_send_text(chat_id, f"{prefix}: {detail}")
            return
        if kind == "final_done":
            path = str(data.get("path") or "").strip()
            caption = "The final assembled music video is ready."
            if not self._telegram_send_media_path(chat_id, path, caption):
                self._telegram_send_text(chat_id, caption)
            return

    def _telegram_router_for_chat(self, chat_id: str):
        key = str(chat_id)
        router = self._telegram_routers.get(key)
        if router is not None:
            return router
        try:
            from helpers.fv_assistant_router import FrameVisionAssistantRouter
        except Exception:
            from fv_assistant_router import FrameVisionAssistantRouter  # type: ignore
        safe = re.sub(r"[^0-9A-Za-z_-]+", "_", key)
        state_path = os.path.join(self.fv_root, "temp", "telegram", "states", f"assistant_{safe}.json")
        router = FrameVisionAssistantRouter(self.fv_root, state_path=state_path, assistant_origin="telegram", remote_chat_id=key)
        self._telegram_routers[key] = router
        return router

    def _telegram_capture_wizard_call(self, chat_id: str, state_attr: str, state: object, func, *args, **kwargs):
        """Run an existing desktop wizard step for one Telegram chat without sharing its state."""
        replies = []
        old_state = getattr(self, state_attr, None)
        old_remote = getattr(self,"_assistant_remote_wizard",False)
        old_reply = getattr(self, "_append_framevision_assistant_reply")
        old_status = getattr(self, "_set_status")
        old_track_music = getattr(self, "_track_ace15_music_job", None)
        old_music_clip_event_override = getattr(self, "_music_clip_agent_event_override", None)
        old_music_clip_origin_override = getattr(self, "_music_clip_agent_origin_override", None)
        try:
            setattr(self, state_attr, state)
            self._assistant_remote_wizard = True
            self._append_framevision_assistant_reply = lambda text, *a, **k: replies.append(str(text or ""))
            if state_attr == "_pending_music_clip_agent_request":
                # The hidden widget outlives this synchronous Telegram wizard call.
                # Give it a callback bound permanently to the originating chat
                # instead of the desktop chat UI.
                self._music_clip_agent_event_override = (
                    lambda event, cid=str(chat_id): self._telegram_music_clip_event(cid, event)
                )
                self._music_clip_agent_origin_override = {"origin": "telegram", "chat_id": str(chat_id)}
            self._set_status = lambda *a, **k: None
            # Telegram has its own result watcher; avoid creating a duplicate desktop music tracker.
            if old_track_music is not None:
                self._track_ace15_music_job = lambda *a, **k: None
            result = func(*args, **kwargs)
            new_state = getattr(self, state_attr, None)
            return result, new_state, replies
        finally:
            setattr(self, state_attr, old_state)
            self._assistant_remote_wizard=old_remote
            self._append_framevision_assistant_reply = old_reply
            self._set_status = old_status
            if old_track_music is not None:
                self._track_ace15_music_job = old_track_music
            self._music_clip_agent_event_override = old_music_clip_event_override
            self._music_clip_agent_origin_override = old_music_clip_origin_override

    def _telegram_wizard_send_replies(self, chat_id: str, replies: object) -> None:
        for reply in list(replies or []):
            if str(reply or "").strip():
                self._telegram_send_text(chat_id, str(reply))

    def _telegram_start_remote_wizard(self, chat_id: str, kind: str, text: str, attachments: list) -> bool:
        key = str(chat_id)
        if kind == "music":
            _, state, replies = self._telegram_capture_wizard_call(
                key, "_pending_ace15_music_request", None, self._start_ace15_music_flow, text
            )
        elif kind == "planner":
            _, state, replies = self._telegram_capture_wizard_call(
                key, "_pending_planner_agent_request", None, self._planner_agent_start_flow, text, attachments
            )
        elif kind == "music_clip":
            _, state, replies = self._telegram_capture_wizard_call(
                key, "_pending_music_clip_agent_request", None, self._music_clip_agent_start_flow, text, attachments
            )
        else:
            return False
        self._telegram_wizard_send_replies(key, replies)
        if state is not None:
            self._telegram_remote_wizards[key] = {"kind": kind, "state": state}
        else:
            self._telegram_remote_wizards.pop(key, None)
            if kind == "music":
                try:
                    bridge = getattr(self, "_telegram_bridge", None)
                    if bridge is not None and bool(self.settings_dialog.chk_telegram_send_results.isChecked()):
                        bridge.watch_result(key, "ace_step_15", "music", "", time.time() - 2.0)
                except Exception:
                    pass
        return True


    # ---------- theme sync ----------
    # Do not install an application-wide Python event filter here. It receives
    # unrelated native Qt events (including the startup splash) and can crash
    # inside event.type() before Python exception handling can help.
    # Theme updates use this window's own events, deferred startup refreshes,
    # and the explicit refresh_framevision_theme() host hook instead.

    def _schedule_host_theme_refresh(self, delay_ms: int = 40):
        timer = getattr(self, "_theme_refresh_timer", None)
        if timer is None:
            return
        try:
            delay = max(0, int(delay_ms))
            if delay <= 50:
                # Debounce noisy palette/style events.
                timer.start(delay)
            else:
                # Longer startup refreshes must all run; restarting one timer would keep only the last one.
                QtCore.QTimer.singleShot(delay, self._refresh_host_theme_now)
        except Exception:
            pass

    def _theme_signature(self) -> str:
        try:
            app = QtWidgets.QApplication.instance()
            pal = self.palette()
            app_pal = app.palette() if app is not None else pal
            parts = []
            for role in (
                QtGui.QPalette.Window,
                QtGui.QPalette.Base,
                QtGui.QPalette.Button,
                QtGui.QPalette.WindowText,
                QtGui.QPalette.Text,
                QtGui.QPalette.Highlight,
                QtGui.QPalette.HighlightedText,
            ):
                parts.append(pal.color(role).name())
                parts.append(app_pal.color(role).name())
            win = self.window()
            if win is not None and win is not self:
                wpal = win.palette()
                parts.extend([wpal.color(QtGui.QPalette.Window).name(), wpal.color(QtGui.QPalette.Highlight).name()])
            return "|".join(parts)
        except Exception:
            return str(time.time())

    def _refresh_host_theme_now(self):
        sig = self._theme_signature()
        if sig == getattr(self, "_last_theme_signature", ""):
            return
        self._last_theme_signature = sig
        try:
            self._apply_style()
            self._update_framevision_fullscreen_button()
            self.update()
        except Exception:
            pass

    def event(self, event):
        try:
            et = event.type()
            if et in (
                QtCore.QEvent.Show,
                QtCore.QEvent.Polish,
                QtCore.QEvent.ParentChange,
                QtCore.QEvent.ApplicationPaletteChange,
                QtCore.QEvent.PaletteChange,
                QtCore.QEvent.StyleChange,
            ):
                self._schedule_host_theme_refresh(25)
        except Exception:
            pass
        return super().event(event)

    # ---------- UI ----------
    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        root.addWidget(splitter)

        sidebar = QtWidgets.QFrame()
        sidebar.setObjectName("Sidebar")
        s_lay = QtWidgets.QVBoxLayout(sidebar)
        s_lay.setContentsMargins(12, 12, 12, 12)
        s_lay.setSpacing(10)

        row = QtWidgets.QHBoxLayout()
        self.lbl_chats = QtWidgets.QLabel("Chats")
        self.lbl_chats.setObjectName("SidebarTitle")
        row.addWidget(self.lbl_chats)
        row.addStretch(1)
        self.btn_settings = QtWidgets.QToolButton()
        self.btn_settings.setText("⚙")
        self.btn_settings.setToolTip("Settings")
        self.btn_settings.setObjectName("SidebarIconButton")
        self.btn_delete_chat = QtWidgets.QToolButton()
        self.btn_delete_chat.setText("🗑")
        self.btn_delete_chat.setToolTip("Delete current chat")
        self.btn_delete_chat.setObjectName("SidebarIconButton")
        row.addWidget(self.btn_settings)
        row.addWidget(self.btn_delete_chat)
        s_lay.addLayout(row)

        self.btn_persona = QtWidgets.QPushButton("Persona")
        self.btn_persona.setMinimumWidth(0)
        self.btn_persona.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.persona_menu = QtWidgets.QMenu(self.btn_persona)
        self.persona_menu.aboutToShow.connect(self._populate_personas)
        self.btn_persona.setMenu(self.persona_menu)
        s_lay.addWidget(self.btn_persona)

        self.btn_new_chat = QtWidgets.QPushButton("New Chat")
        s_lay.addWidget(self.btn_new_chat)

        self.ed_search = QtWidgets.QLineEdit()
        self.ed_search.setPlaceholderText("Search chats…")
        s_lay.addWidget(self.ed_search)

        self.lst_chats = QtWidgets.QListWidget()
        self.lst_chats.setObjectName("ChatList")
        self.lst_chats.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        s_lay.addWidget(self.lst_chats, 1)

        self.btn_pinned_chats = QtWidgets.QPushButton("Pinned Chats")
        self.btn_pinned_chats.setToolTip("Open reusable specialist chat templates.")
        s_lay.addWidget(self.btn_pinned_chats)

        self.btn_uploaded_files = QtWidgets.QPushButton("Uploaded Files")
        self.btn_uploaded_files.setToolTip("Show files that were attached/sent to the LLM chat so far.")
        s_lay.addWidget(self.btn_uploaded_files)

        self.btn_framevision_fullscreen = QtWidgets.QPushButton("Full screen")
        self.btn_framevision_fullscreen.setCheckable(True)
        self.btn_framevision_fullscreen.setObjectName("LlamaFullscreenButton")
        self.btn_framevision_fullscreen.setToolTip("Expands the LLM Chat tab by moving FrameVision's main splitter to the left. You can also resize the splitter manually by dragging it.")
        # Hidden in FrameVision: fullscreen is controlled by the main app splitter, not by this sidebar button.
        self.btn_framevision_fullscreen.setVisible(False)

        main = QtWidgets.QWidget()
        m_lay = QtWidgets.QVBoxLayout(main)
        m_lay.setContentsMargins(0, 0, 0, 0)
        m_lay.setSpacing(0)

        topbar = _ChatBar()
        topbar.setObjectName("TopBar")
        topbar.setStyleSheet("QPushButton { padding: 5px 9px; min-width: 0px; } QComboBox { padding: 5px 8px; }")
        self.lbl_title = _ChatBarLabel("New Chat")
        self.lbl_title.setObjectName("ChatHeader")
        self.cmb_model_quick = QtWidgets.QComboBox()
        self.cmb_model_quick.setMinimumWidth(130)
        self.cmb_model_quick.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_model_quick.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.lbl_title.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.lbl_status = _ChatBarLabel("Idle")
        self.lbl_status.setObjectName("StatusIdle")

        self.chat_mode = QtWidgets.QComboBox()
        self.chat_mode.addItems(["Chat","Agent","Autonomous"])
        self.chat_mode.setToolTip("Chat • conversation\nAgent • guided workflows\nAutonomous • local checks and /run tasks")
        self.chat_mode.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.chat_mode.activated.connect(lambda i: self._set_agent_mode(i==1,autonomous=i==2))

        self.btn_load = QtWidgets.QPushButton("Load")
        self.btn_unload = QtWidgets.QPushButton("Unload")
        self.btn_unload.setEnabled(os.name=='nt')
        self.btn_stop = QtWidgets.QPushButton("Stop")
        self.btn_stop.setEnabled(False)

        self.btn_bloodmotion = QtWidgets.QPushButton("BloodMotion")
        self.btn_bloodmotion.setToolTip("Create animation with the selected chat model")
        def _open_bloodmotion(*_):
            try:
                import importlib.util
                from pathlib import Path
                if not getattr(self, "_fv_motion", None):
                    spec = importlib.util.spec_from_file_location("fv_bloodmotion", Path(__file__).with_name("bloodmotion.py"))
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    self._fv_motion = mod.MotionWindow(self, ChatCompletionThread)
                self._fv_motion.showNormal()
                self._fv_motion.raise_()
                self._fv_motion.activateWindow()
            except Exception:
                import traceback
                msg = traceback.format_exc()
                from pathlib import Path
                log = Path(__file__).resolve().parents[1] / "logs" / "bloodmotion.log"
                with log.open("a", encoding="utf-8") as out:
                    out.write(msg)
                QtWidgets.QMessageBox.warning(self, "BloodMotion", msg)
        self.btn_bloodmotion.clicked.connect(_open_bloodmotion)
        topbar.setup(self.lbl_title,self.chat_mode,self.cmb_model_quick,self.lbl_status,
                     self.btn_load,self.btn_unload,self.btn_stop,self.btn_bloodmotion)
        # FV_BLOODMOTION_END

        self.chat_view = ChatScrollArea()
        self._history_pending = None
        self._history_timer = QtCore.QTimer(self)
        self._history_timer.setSingleShot(True)
        self._history_timer.timeout.connect(self._restore_history_batch)
        self.chat_view.loading_label.painted.connect(self._schedule_history_batch)
        self._history_scroll = QtCore.QTimer(self)
        self._history_scroll.setSingleShot(True)
        self._history_scroll.timeout.connect(lambda: self.chat_view.scroll_to_bottom(force=True))
        self.chat_view.editMessageSaved.connect(self._on_chat_message_edit_saved)
        self.chat_view.retryMessageRequested.connect(self._on_chat_message_retry_requested)
        self.chat_view.saveToMemoryRequested.connect(self._on_save_message_to_memory_requested)
        self.chat_view.saveToProjectRequested.connect(self._on_save_message_to_project_requested)
        self.chat_view.versionPrevRequested.connect(lambda mid: self._switch_message_version(mid, -1))
        self.chat_view.versionNextRequested.connect(lambda mid: self._switch_message_version(mid, 1))

        composer_wrap = QtWidgets.QWidget()
        cw_lay = QtWidgets.QVBoxLayout(composer_wrap)
        cw_lay.setContentsMargins(24, 0, 24, 22)
        cw_lay.setSpacing(8)

        self.lbl_model_info = QtWidgets.QLabel("")
        self.lbl_model_info.setObjectName("SubtleLabel")
        self.lbl_model_info.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        cw_lay.addWidget(self.lbl_model_info)

        composer = QtWidgets.QFrame()
        composer.setObjectName("ComposerFrame")
        comp_lay = QtWidgets.QVBoxLayout(composer)
        comp_lay.setContentsMargins(9, 7, 9, 7)
        comp_lay.setSpacing(6)

        self.ed_prompt = PromptEdit()
        self.ed_prompt.setPlaceholderText("Send a message to the model…")
        # Let the composer be resized with the vertical splitter.
        # Minimum is roughly three text lines; maximum is roughly twenty lines.
        _line_h = max(18, self.ed_prompt.fontMetrics().lineSpacing())
        self.ed_prompt.setMinimumHeight(3 * _line_h + 30)
        self.ed_prompt.setMaximumHeight((_line_h * 20) + 28)
        self.ed_prompt.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

        self.lst_attachments = QtWidgets.QListWidget()
        self.lst_attachments.setObjectName("AttachmentList")
        self.lst_attachments.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.lst_attachments.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.lst_attachments.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.lst_attachments.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self.lst_attachments.setIconSize(QtCore.QSize(56, 56))
        self.lst_attachments.setResizeMode(QtWidgets.QListView.Adjust)
        self.lst_attachments.setMovement(QtWidgets.QListView.Static)
        self.lst_attachments.setUniformItemSizes(False)
        self.lst_attachments.setSpacing(4)
        self.lst_attachments.setWordWrap(False)
        self.lst_attachments.setTextElideMode(QtCore.Qt.ElideMiddle)
        self.lst_attachments.setMaximumHeight(156)
        self.lst_attachments.setVisible(False)

        send_row = QtWidgets.QHBoxLayout()
        self.btn_attach = QtWidgets.QPushButton("+")
        self.btn_attach.setFixedWidth(42)
        self.chk_answer_voice = QtWidgets.QPushButton("Voice")
        self.chk_answer_voice.setCheckable(True)
        self.chk_answer_voice.setToolTip("Voice v2 · Read assistant answers aloud. Manual activation says 'Voice replies enabled.'")
        _nano_voice_log(self.fv_root, "FV Voice v2 loaded")
        self.btn_stop_talking = QtWidgets.QPushButton("Stop talking")
        self.btn_stop_talking.setToolTip("Stop the current voice answer without stopping the LLM chat.")
        self.btn_stop_talking.setVisible(False)
        self.btn_send = QtWidgets.QPushButton("Send")
        self.btn_send.setDefault(True)
        send_row.addWidget(self.btn_attach, 0)
        self.btn_mic = QtWidgets.QPushButton("Mic")
        self.btn_mic.setToolTip("Hold to record; release to transcribe. CPU voice tools install on first use.")
        self.attach_menu = QtWidgets.QMenu(self.btn_attach)
        self.attach_files_action = self.attach_menu.addAction("Attach files…")
        self.btn_stt_file = self.attach_menu.addAction("Transcribe voice file…")
        self.btn_attach.setMenu(self.attach_menu)
        self.btn_attach.setToolTip("Attach files or transcribe a voice file")
        self.btn_attach.setStyleSheet("QPushButton {min-width: 20px; padding: 4px;} QPushButton::menu-indicator {image: none;}")
        self.btn_stt_file.setToolTip("Transcribe an existing audio recording into the chat prompt.")
        send_row.addWidget(self.btn_mic)
        self.btn_conversation = QtWidgets.QPushButton("Conversation")
        self.btn_conversation.setCheckable(True)
        self.btn_conversation.setToolTip("Hands-free conversation. Click again or say Stop listening to end.")
        send_row.addWidget(self.btn_conversation)
        self.lbl_stt = _VoiceStatus()
        self.lbl_stt.setWordWrap(True)
        send_row.setSpacing(6)
        send_row.addWidget(self.chk_answer_voice)
        send_row.addWidget(self.btn_stop_talking)
        send_row.addStretch(1)
        self.reasoning_controls = _EffortCombo()
        self.reasoning_controls.setAccessibleName("Qwen4 reasoning")
        for label, effort in _QWEN4_EFFORTS:
            self.reasoning_controls.addItem(label, effort)
        self.reasoning_controls.hide()
        send_row.addWidget(self.reasoning_controls)
        send_row.addWidget(self.btn_send)
        for button, label, glyph in (
                (self.btn_mic, "Hold to record", "\ue720"),
                (self.btn_conversation, "Conversation", "\ue7f6"),
                (self.chk_answer_voice, "Answer with voice", "\ue767"),
                (self.btn_stop_talking, "Stop talking", "\ue71a")):
            button.setAccessibleName(label)
            if os.name == "nt" and "Segoe MDL2 Assets" in QtGui.QFontDatabase.families():
                button.setText(glyph)
                button.setStyleSheet("font-family: 'Segoe MDL2 Assets'; font-size: 18px; min-width: 22px; padding: 5px 8px;")
            if button.isCheckable():
                button.setObjectName("ModeToggleButton")

        comp_lay.addWidget(self.lst_attachments)
        comp_lay.addWidget(self.ed_prompt)
        comp_lay.addLayout(send_row)
        comp_lay.addWidget(self.lbl_stt)
        cw_lay.addWidget(composer)

        self.files_view = self._build_uploaded_files_view()
        self.pinned_view = self._build_pinned_chats_view()

        self.main_content_stack = QtWidgets.QStackedWidget()
        self.main_content_stack.addWidget(self.chat_view)
        self.main_content_stack.addWidget(self.files_view)
        self.main_content_stack.addWidget(self.pinned_view)

        self.main_vertical_splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.main_vertical_splitter.setObjectName("ChatComposerSplitter")
        self.main_vertical_splitter.setChildrenCollapsible(False)
        self.main_vertical_splitter.setHandleWidth(8)
        self.main_vertical_splitter.addWidget(self.main_content_stack)
        self.main_vertical_splitter.addWidget(composer_wrap)
        self.main_vertical_splitter.setStretchFactor(0, 1)
        self.main_vertical_splitter.setStretchFactor(1, 0)
        self.main_vertical_splitter.setSizes([760, 150])
        self.main_vertical_splitter.splitterMoved.connect(self._queue_save)

        m_lay.addWidget(topbar, 0)
        m_lay.addWidget(self.main_vertical_splitter, 1)

        sidebar.setMinimumWidth(180)
        main.setMinimumWidth(760)
        splitter.addWidget(sidebar)
        splitter.addWidget(main)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(10)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([280, 1200])

        self.settings_dialog = SettingsDialog(self.fv_root, self)
        self.sp_conversation_pause = self.settings_dialog.sp_conversation_pause
        self.sp_conversation_level = self.settings_dialog.sp_conversation_level
        for spin in (self.sp_conversation_pause, self.sp_conversation_level):
            spin.valueChanged.connect(lambda *_: self._queue_save())
        self.settings_dialog.settingsChanged.connect(self._settings_changed)

        self.btn_new_chat.clicked.connect(self._new_chat)
        self.btn_pinned_chats.clicked.connect(self._toggle_pinned_chats_view)
        self.btn_uploaded_files.clicked.connect(self._toggle_uploaded_files_view)
        self.btn_delete_chat.clicked.connect(self._delete_current_chat)
        self.lst_chats.currentRowChanged.connect(self._on_chat_row_changed)
        self.lst_chats.customContextMenuRequested.connect(self._chat_list_context_menu)
        self.ed_search.textChanged.connect(self._apply_chat_filter)
        self.btn_send.clicked.connect(self._send_message)
        self.reasoning_controls.currentIndexChanged.connect(lambda *_: self._queue_save())
        self.btn_conversation.toggled.connect(self._conversation_toggle)
        self.btn_mic.pressed.connect(self._voice_record_start)
        self.btn_mic.released.connect(self._voice_record_stop)
        self.btn_stt_file.triggered.connect(self._voice_pick_file)
        for control in (self.settings_dialog.chk_telegram_stt, self.settings_dialog.chk_telegram_tts, self.settings_dialog.chk_stt_auto):
            control.toggled.connect(lambda *_: self._queue_save())
        self.settings_dialog.cmb_stt_backend.currentIndexChanged.connect(lambda *_: self._queue_save())
        self.settings_dialog.cmb_tinyasr_language.currentIndexChanged.connect(lambda *_: self._queue_save())
        self.ed_prompt.sendRequested.connect(self._send_message)
        self.ed_prompt.imagePasted.connect(self._handle_pasted_image)
        self.ed_prompt.fileUrlsPasted.connect(self._handle_pasted_file_urls)
        self.btn_stop.clicked.connect(self._stop_generation)
        self.btn_settings.clicked.connect(self._show_settings)
        self.btn_framevision_fullscreen.clicked.connect(self._toggle_framevision_fullscreen)
        self.btn_load.clicked.connect(lambda *_: self._load_selected_model(manual=True))
        self.btn_unload.clicked.connect(self._unload_or_recover)
        self.btn_unload.setToolTip("Unload this model. When disconnected, check GPU memory and recover a previous server.")
        self.cmb_model_quick.currentIndexChanged.connect(self._quick_model_changed)
        self.settings_dialog.btn_refresh_models.clicked.connect(self._sync_models_from_settings)
        self.attach_files_action.triggered.connect(self._pick_attachments)
        self.settings_dialog.cmb_nano_voice.currentTextChanged.connect(lambda *_: self._queue_save())
        self.settings_dialog.cmb_nano_voice2.currentTextChanged.connect(lambda *_: self._queue_save())
        self.settings_dialog.chk_nano_blend.toggled.connect(lambda *_: self._queue_save())
        self.settings_dialog.sl_nano_mix.valueChanged.connect(lambda *_: self._queue_save())
        self.settings_dialog.sp_nano_speed.valueChanged.connect(lambda *_: self._queue_save())
        self.settings_dialog.btn_nano_test.clicked.connect(self._test_nano_voice)
        self.settings_dialog.btn_save_persona_voice.clicked.connect(self._save_persona_voice)
        self.settings_dialog.chk_nano_stream.toggled.connect(lambda *_: self._queue_save())
        self.chk_answer_voice.toggled.connect(self._answer_voice_toggled)
        self.btn_stop_talking.clicked.connect(self._stop_talking)
        self.lst_attachments.itemClicked.connect(self._preview_attachment_item)
        self.lst_attachments.customContextMenuRequested.connect(self._attachment_context_menu)
        self._refresh_attachment_list()


    def _build_pinned_chats_view(self) -> QtWidgets.QWidget:
        view = QtWidgets.QFrame()
        view.setObjectName("PinnedChatsView")
        lay = QtWidgets.QVBoxLayout(view)
        lay.setContentsMargins(18, 18, 18, 18)
        lay.setSpacing(10)

        header = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Pinned Chats")
        title.setObjectName("ChatHeader")
        self.lbl_pinned_chats_info = QtWidgets.QLabel("")
        self.lbl_pinned_chats_info.setObjectName("SubtleLabel")
        self.btn_pinned_chats_refresh = QtWidgets.QPushButton("Refresh")
        self.btn_pinned_chats_back = QtWidgets.QPushButton("Back to Chat")
        header.addWidget(title)
        header.addSpacing(12)
        header.addWidget(self.lbl_pinned_chats_info, 1)
        self.btn_edit_pinned = QtWidgets.QPushButton("Edit…")
        self.btn_edit_pinned.setToolTip("Change the model, instructions and tags for the selected pinned chat.")
        self.btn_edit_pinned.setEnabled(False)
        header.addWidget(self.btn_edit_pinned, 0)
        header.addWidget(self.btn_pinned_chats_refresh, 0)
        header.addWidget(self.btn_pinned_chats_back, 0)
        lay.addLayout(header)

        self.lst_pinned_chats = QtWidgets.QListWidget()
        self.lst_pinned_chats.setObjectName("ChatList")
        self.lst_pinned_chats.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.lst_pinned_chats.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        lay.addWidget(self.lst_pinned_chats, 1)

        self.lbl_pinned_chats_empty = QtWidgets.QLabel("No pinned chats yet. Right-click a normal chat and choose Add to pinned chats.")
        self.lbl_pinned_chats_empty.setObjectName("SubtleLabel")
        self.lbl_pinned_chats_empty.setAlignment(QtCore.Qt.AlignCenter)
        lay.addWidget(self.lbl_pinned_chats_empty, 0)

        self.lbl_pinned_chats_help = QtWidgets.QLabel(
            "How to create a pinned chat\n\n"
            "1. Start a normal new chat.\n"
            "2. Paste or write the specialist instruction.\n"
            "3. Send it once.\n"
            "4. Right-click that chat in the chat list.\n"
            "5. Choose Add to pinned chats.\n"
            "6. Add one or more tags (for example: video, minimax h3, prompt enhancer) and choose whether Agent may use it.\n"
            "7. Select a pin and click Edit to choose a model, or double-click to start a fresh chat.\n\n"
            "Pinned chats are reusable templates. They do not continue the old chat history unless you open the original normal chat."
        )
        self.lbl_pinned_chats_help.setObjectName("SubtleLabel")
        self.lbl_pinned_chats_help.setWordWrap(True)
        self.lbl_pinned_chats_help.setVisible(False)
        lay.addWidget(self.lbl_pinned_chats_help, 0)

        info_row = QtWidgets.QHBoxLayout()
        self.btn_pinned_chats_info = QtWidgets.QPushButton("Info")
        self.btn_pinned_chats_info.setToolTip("Show how pinned chats work.")
        info_row.addStretch(1)
        info_row.addWidget(self.btn_pinned_chats_info, 0)
        lay.addLayout(info_row)

        self.btn_pinned_chats_refresh.clicked.connect(self._refresh_pinned_chats_view)
        self.btn_pinned_chats_back.clicked.connect(self._show_chat_view)
        self.btn_pinned_chats_info.clicked.connect(self._show_pinned_chats_info)
        self.lst_pinned_chats.currentRowChanged.connect(lambda row: self.btn_edit_pinned.setEnabled(row >= 0))
        self.btn_edit_pinned.clicked.connect(self._edit_selected_pin)
        self.lst_pinned_chats.itemDoubleClicked.connect(lambda item: self._start_pinned_chat_from_item(item))
        self.lst_pinned_chats.customContextMenuRequested.connect(self._pinned_chats_context_menu)
        return view

    def _edit_selected_pin(self):
        pin = self._pinned_chat_from_item(self.lst_pinned_chats.currentItem())
        if pin:
            self._edit_pinned_chat_template(pin)

    def _pin_model(self, pin):
        path = str(pin.get("pinned_model_path") or "")
        if not path:
            return self.current_model_path(), "Current selection"
        models = self.settings_dialog.cmb_model
        if models.findData(path) < 0 or not os.path.isfile(path):
            return path, "Unavailable"
        return path, "Fixed model"

    def _show_pinned_chats_info(self):
        lbl = getattr(self, "lbl_pinned_chats_help", None)
        if lbl is not None:
            lbl.setVisible(not lbl.isVisible())

    def _normalize_pinned_tags(self, value: Any) -> List[str]:
        """Normalize pinned-chat skill tags while keeping them human readable."""
        if isinstance(value, str):
            raw = re.split(r"[,;\n]+", value)
        elif isinstance(value, (list, tuple, set)):
            raw = [str(x) for x in value]
        else:
            raw = []
        aliases = {
            "minimax": "minimax h3",
            "minimaxh3": "minimax h3",
            "mini max h3": "minimax h3",
            "ltx23": "ltx 2.3",
            "ltx 23": "ltx 2.3",
            "ltx25": "ltx 2.5",
            "ltx 25": "ltx 2.5",
            "ace-step": "ace step",
            "acestep": "ace step",
            "krea2": "krea 2",
            "z-image": "z image",
            "zimage": "z image",
            "prompt_enhancer": "prompt enhancer",
            "story_enhancer": "story enhancer",
            "ai video": "a.i. video",
            "ai image": "images",
        }
        out: List[str] = []
        seen = set()
        for item in raw:
            tag = re.sub(r"\s+", " ", str(item or "").strip().lower())
            if not tag:
                continue
            tag = aliases.get(tag, tag)
            if tag not in seen:
                seen.add(tag)
                out.append(tag[:64])
        return out[:24]

    def _pinned_tags_text(self, pinned: Dict[str, Any]) -> str:
        return ", ".join(self._normalize_pinned_tags(pinned.get("tags", [])))

    def _edit_pinned_chat_metadata_dialog(self, pinned: Dict[str, Any], *, creating: bool = False) -> bool:
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Create pinned chat" if creating else "Pinned chat settings")
        dlg.resize(760, 650)
        lay = QtWidgets.QVBoxLayout(dlg)

        ed_name = QtWidgets.QLineEdit(str(pinned.get("name") or "Pinned Chat"))
        ed_desc = QtWidgets.QPlainTextEdit(str(pinned.get("description") or ""))
        ed_desc.setMaximumHeight(85)
        ed_tags = QtWidgets.QLineEdit(self._pinned_tags_text(pinned))
        ed_tags.setPlaceholderText("Example: video, minimax h3, prompt enhancer")
        chk_agent = QtWidgets.QCheckBox("Allow Agent to use this pinned chat as a skill")
        chk_agent.setChecked(bool(pinned.get("agent_enabled", True)))
        ed_template = QtWidgets.QPlainTextEdit(str(pinned.get("template") or ""))

        lay.addWidget(QtWidgets.QLabel("Name"))
        lay.addWidget(ed_name)
        model = QtWidgets.QComboBox(dlg)
        model.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        model.setMinimumContentsLength(28)
        current = self.current_model_path()
        model.addItem("Follow current selection — " + (os.path.basename(current) or "None selected"), "")
        choices = self.settings_dialog.cmb_model
        for i in range(choices.count()):
            path = str(choices.itemData(i) or "")
            if path:
                model.addItem(choices.itemText(i), path)
                model.setItemData(model.count()-1, path, QtCore.Qt.ToolTipRole)
        saved = str(pinned.get("pinned_model_path") or "")
        if saved and model.findData(saved) < 0:
            model.addItem("Unavailable — " + os.path.basename(saved), saved)
        model.setCurrentIndex(model.findData(saved) if saved else 0)
        lay.addWidget(QtWidgets.QLabel("Model for new chats opened from this pin"))
        lay.addWidget(model)
        note = QtWidgets.QLabel("Existing conversations keep their own model. Agent skills use the agent’s model.")
        note.setWordWrap(True)
        lay.addWidget(note)
        lay.addWidget(QtWidgets.QLabel("Description"))
        lay.addWidget(ed_desc)
        lay.addWidget(QtWidgets.QLabel("Tags"))
        lay.addWidget(ed_tags)
        hint = QtWidgets.QLabel(
            "Tags help Agent mode find the right pinned chat. Examples: images, video, a.i. video, music, lyrics, "
            "prompt enhancer, story enhancer, minimax h3, ltx 2.5, ltx 2.3, ace step, krea 2, z image. "
            "Use several tags when useful."
        )
        hint.setWordWrap(True)
        hint.setObjectName("SubtleLabel")
        lay.addWidget(hint)
        lay.addWidget(chk_agent)
        lay.addWidget(QtWidgets.QLabel("Template instruction"))
        lay.addWidget(ed_template, 1)

        row = QtWidgets.QHBoxLayout()
        btn_cancel = QtWidgets.QPushButton("Cancel")
        btn_save = QtWidgets.QPushButton("Save")
        row.addStretch(1)
        row.addWidget(btn_cancel)
        row.addWidget(btn_save)
        lay.addLayout(row)
        btn_cancel.clicked.connect(dlg.reject)
        btn_save.clicked.connect(dlg.accept)

        while True:
            if dlg.exec() != QtWidgets.QDialog.Accepted:
                return False
            name = ed_name.text().strip()
            tags = self._normalize_pinned_tags(ed_tags.text())
            template = ed_template.toPlainText().strip()
            if not name:
                QtWidgets.QMessageBox.information(dlg, "Pinned chat", "Please give the pinned chat a name.")
                continue
            if creating and not tags:
                QtWidgets.QMessageBox.information(
                    dlg, "Pinned chat tags",
                    "Please add at least one tag so Agent mode can understand what this pinned chat is for.\n\n"
                    "Examples: `minimax h3, video, prompt enhancer` or `ace step, music, lyrics`."
                )
                continue
            if not template:
                QtWidgets.QMessageBox.information(dlg, "Pinned chat", "The template instruction cannot be empty.")
                continue
            pinned["pinned_model_path"] = str(model.currentData() or "")
            pinned["name"] = name[:120]
            pinned["description"] = ed_desc.toPlainText().strip()[:1000]
            pinned["tags"] = tags
            pinned["agent_enabled"] = bool(chk_agent.isChecked())
            pinned["template"] = template
            pinned["updated_at"] = datetime.now().isoformat(timespec="seconds")
            return True

    def _pinned_chat_path(self, pinned_id: str) -> str:
        return os.path.join(_memory_pinned_chats_dir(self.fv_root), f"{_safe_memory_filename(pinned_id or 'pinned_chat')}.json")

    def _load_pinned_chats(self):
        self.pinned_chats = []
        root = _memory_pinned_chats_dir(self.fv_root)
        os.makedirs(root, exist_ok=True)
        try:
            for fn in os.listdir(root):
                if not fn.lower().endswith(".json"):
                    continue
                data = _load_json(os.path.join(root, fn), None)
                if not isinstance(data, dict):
                    continue
                data.setdefault("id", os.path.splitext(fn)[0])
                data.setdefault("name", str(data.get("title") or data.get("id") or "Pinned Chat"))
                data.setdefault("template", str(data.get("template") or data.get("system_prompt") or ""))
                data["tags"] = self._normalize_pinned_tags(data.get("tags", []))
                data.setdefault("agent_enabled", True)
                data["_path"] = os.path.join(root, fn)
                self.pinned_chats.append(data)
        except Exception:
            pass
        self.pinned_chats.sort(key=lambda d: str(d.get("name", "")).lower())

    def _save_pinned_chat(self, data: Dict[str, Any]):
        root = _memory_pinned_chats_dir(self.fv_root)
        os.makedirs(root, exist_ok=True)
        pinned_id = str(data.get("id") or str(uuid.uuid4()))
        data["id"] = pinned_id
        path = str(data.get("_path") or self._pinned_chat_path(pinned_id))
        payload = {k: v for k, v in data.items() if not str(k).startswith("_")}
        _save_json_atomic(path, payload)
        data["_path"] = path

    def _refresh_pinned_chats_view(self):
        self._load_pinned_chats()
        lst = getattr(self, "lst_pinned_chats", None)
        if lst is None:
            return
        lst.clear()
        for p in self.pinned_chats:
            name = str(p.get("name") or "Pinned Chat")
            desc = str(p.get("description") or p.get("template") or "")
            tags = self._pinned_tags_text(p)
            agent_enabled = bool(p.get("agent_enabled", True))
            shown = name + (f"   [{tags}]" if tags else "")
            if not agent_enabled:
                shown += "   [Agent off]"
            path, policy = self._pin_model(p)
            shown += f"\n{policy} — {os.path.basename(path) or 'No model selected'}"
            item = QtWidgets.QListWidgetItem(shown)
            tip = name + f"\n{policy}: {path or 'No model selected'}"
            if tags:
                tip += f"\nTags: {tags}"
            tip += f"\nAgent skill: {'enabled' if agent_enabled else 'disabled'}"
            if desc:
                tip += "\n\n" + desc[:800]
            item.setToolTip(tip.strip())
            item.setData(QtCore.Qt.UserRole, str(p.get("id") or ""))
            lst.addItem(item)
        try:
            self.lbl_pinned_chats_info.setText(f"{len(self.pinned_chats)} pinned chat(s)")
            self.lbl_pinned_chats_empty.setVisible(len(self.pinned_chats) == 0)
        except Exception:
            pass

    def _pinned_chat_from_item(self, item: Optional[QtWidgets.QListWidgetItem]) -> Optional[Dict[str, Any]]:
        if item is None:
            return None
        pid = str(item.data(QtCore.Qt.UserRole) or "")
        for p in list(getattr(self, "pinned_chats", []) or []):
            if str(p.get("id") or "") == pid:
                return p
        return None

    def _start_pinned_chat_from_item(self, item: Optional[QtWidgets.QListWidgetItem]):
        p = self._pinned_chat_from_item(item)
        if not p:
            return
        self._start_pinned_chat(p)

    def _start_pinned_chat(self, pinned: Dict[str, Any]):
        template = str(pinned.get("template") or "").strip()
        name = str(pinned.get("name") or "Pinned Chat").strip() or "Pinned Chat"
        now = datetime.now().isoformat(timespec="seconds")
        s = ChatSession.create_default()
        s.title = name
        s.created_at = now
        s.updated_at = now
        path, policy = self._pin_model(pinned)
        if policy == "Unavailable":
            QtWidgets.QMessageBox.warning(self, "Pinned model unavailable",
                f"{path}\n\nSelect the pin and click Edit to choose an available model.")
            return
        s.model_path = path
        tk, tv = self.current_template_choice()
        if path != self.current_model_path() and tk in ("builtin", "file"):
            tk, tv = "auto", ""
        s.template_kind = tk
        s.template_value = tv
        # Keep pinned-chat instructions scoped to this new session only.
        # Do not fall back to the currently visible settings prompt, because that can
        # be another pinned chat's template and would leak it into this chat.
        s.system_prompt = template
        s.messages = [{
            "id": str(uuid.uuid4()),
            "role": "info",
            "content": f"Pinned Chat: {name}\n\nSelected model: {os.path.basename(path) or 'None selected'}",
            "thinking": "",
            "attachments": [],
            "timestamp": now,
            "loading": False,
        }]
        self.sessions.insert(0, s)
        self._refresh_chat_list()
        self._select_session(s.id)
        self._queue_save()
        self._set_status(f"Started pinned chat: {name}", "ready")

    def _pinned_chats_context_menu(self, pos: QtCore.QPoint):
        item = self.lst_pinned_chats.itemAt(pos)
        pinned = self._pinned_chat_from_item(item)
        if not pinned:
            return
        menu = QtWidgets.QMenu(self)
        act_start = menu.addAction("Start new chat from this")
        act_rename = menu.addAction("Rename pinned chat")
        act_edit = menu.addAction("Edit model, instructions and tags…")
        act_delete = menu.addAction("Delete pinned chat")
        chosen = menu.exec(self.lst_pinned_chats.mapToGlobal(pos))
        if chosen == act_start:
            self._start_pinned_chat(pinned)
        elif chosen == act_rename:
            self._rename_pinned_chat(pinned)
        elif chosen == act_edit:
            self._edit_pinned_chat_template(pinned)
        elif chosen == act_delete:
            self._delete_pinned_chat(pinned)

    def _rename_pinned_chat(self, pinned: Dict[str, Any]):
        old = str(pinned.get("name") or "Pinned Chat")
        name, ok = QtWidgets.QInputDialog.getText(self, "Rename pinned chat", "Pinned chat name:", text=old)
        if not ok:
            return
        name = str(name or "").strip()
        if not name:
            return
        pinned["name"] = name
        self._save_pinned_chat(pinned)
        self._refresh_pinned_chats_view()

    def _edit_pinned_chat_template(self, pinned: Dict[str, Any]):
        # Works for both new and old pinned-chat JSONs. Older chats simply start
        # with an empty tags list and can be tagged here after installing the patch.
        if not self._edit_pinned_chat_metadata_dialog(pinned, creating=False):
            return
        self._save_pinned_chat(pinned)
        self._refresh_pinned_chats_view()

    def _delete_pinned_chat(self, pinned: Dict[str, Any]):
        name = str(pinned.get("name") or "Pinned Chat")
        if QtWidgets.QMessageBox.question(self, "Delete pinned chat", f"Delete pinned chat '{name}'?") != QtWidgets.QMessageBox.Yes:
            return
        try:
            path = str(pinned.get("_path") or self._pinned_chat_path(str(pinned.get("id") or "")))
            if os.path.isfile(path):
                os.remove(path)
        except Exception:
            pass
        self._load_pinned_chats()
        self._refresh_pinned_chats_view()



    def _build_uploaded_files_view(self) -> QtWidgets.QWidget:
        view = QtWidgets.QFrame()
        view.setObjectName("UploadedFilesView")
        lay = QtWidgets.QVBoxLayout(view)
        lay.setContentsMargins(18, 18, 18, 18)
        lay.setSpacing(10)

        header = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Uploaded Files")
        title.setObjectName("ChatHeader")
        self.lbl_uploaded_files_info = QtWidgets.QLabel("")
        self.lbl_uploaded_files_info.setObjectName("SubtleLabel")
        self.btn_uploaded_files_refresh = QtWidgets.QPushButton("Refresh")
        self.btn_uploaded_files_back = QtWidgets.QPushButton("Back to Chat")
        header.addWidget(title)
        header.addSpacing(12)
        header.addWidget(self.lbl_uploaded_files_info, 1)
        header.addWidget(self.btn_uploaded_files_refresh, 0)
        header.addWidget(self.btn_uploaded_files_back, 0)
        lay.addLayout(header)

        self.lst_uploaded_files = QtWidgets.QListWidget()
        self.lst_uploaded_files.setObjectName("AttachmentLibraryList")
        self.lst_uploaded_files.setViewMode(QtWidgets.QListView.IconMode)
        self.lst_uploaded_files.setResizeMode(QtWidgets.QListView.Adjust)
        self.lst_uploaded_files.setMovement(QtWidgets.QListView.Static)
        self.lst_uploaded_files.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.lst_uploaded_files.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.lst_uploaded_files.setIconSize(QtCore.QSize(96, 96))
        self.lst_uploaded_files.setGridSize(QtCore.QSize(190, 150))
        self.lst_uploaded_files.setSpacing(10)
        self.lst_uploaded_files.setWordWrap(True)
        self.lst_uploaded_files.setTextElideMode(QtCore.Qt.ElideMiddle)
        self.lst_uploaded_files.setUniformItemSizes(True)
        lay.addWidget(self.lst_uploaded_files, 1)

        self.lbl_uploaded_files_empty = QtWidgets.QLabel("No uploaded files found yet.")
        self.lbl_uploaded_files_empty.setObjectName("SubtleLabel")
        self.lbl_uploaded_files_empty.setAlignment(QtCore.Qt.AlignCenter)
        lay.addWidget(self.lbl_uploaded_files_empty, 0)

        self.btn_uploaded_files_refresh.clicked.connect(self._refresh_uploaded_files_view)
        self.btn_uploaded_files_back.clicked.connect(self._show_chat_view)
        self.lst_uploaded_files.itemDoubleClicked.connect(lambda item: self._open_uploaded_file_item(item))
        self.lst_uploaded_files.customContextMenuRequested.connect(self._uploaded_files_context_menu)
        return view

    def _show_chat_view(self):
        stack = getattr(self, "main_content_stack", None)
        if stack is not None:
            stack.setCurrentIndex(0)
        btn = getattr(self, "btn_uploaded_files", None)
        if btn is not None:
            btn.setText("Uploaded Files")
        pbtn = getattr(self, "btn_pinned_chats", None)
        if pbtn is not None:
            pbtn.setText("Pinned Chats")

    def _show_uploaded_files_view(self):
        self._refresh_uploaded_files_view()
        stack = getattr(self, "main_content_stack", None)
        if stack is not None:
            stack.setCurrentIndex(1)
        btn = getattr(self, "btn_uploaded_files", None)
        if btn is not None:
            btn.setText("Back to Chat")
        pbtn = getattr(self, "btn_pinned_chats", None)
        if pbtn is not None:
            pbtn.setText("Pinned Chats")

    def _toggle_uploaded_files_view(self):
        stack = getattr(self, "main_content_stack", None)
        if stack is not None and stack.currentIndex() == 1:
            self._show_chat_view()
        else:
            self._show_uploaded_files_view()

    def _show_pinned_chats_view(self):
        self._refresh_pinned_chats_view()
        stack = getattr(self, "main_content_stack", None)
        if stack is not None:
            stack.setCurrentIndex(2)
        pbtn = getattr(self, "btn_pinned_chats", None)
        if pbtn is not None:
            pbtn.setText("Back to Chat")
        btn = getattr(self, "btn_uploaded_files", None)
        if btn is not None:
            btn.setText("Uploaded Files")

    def _toggle_pinned_chats_view(self):
        stack = getattr(self, "main_content_stack", None)
        if stack is not None and stack.currentIndex() == 2:
            self._show_chat_view()
        else:
            self._show_pinned_chats_view()

    def _uploaded_file_key(self, path: str) -> str:
        try:
            return os.path.normcase(os.path.abspath(str(path or "")))
        except Exception:
            return str(path or "")

    def _collect_uploaded_file_entries(self) -> List[Dict[str, Any]]:
        """Collect files the user has attached/sent to the chat so far.

        Sources:
        - attachments stored in chat messages across all sessions
        - files currently pending in the composer attachment list
        - pasted screenshot/cache files in data/llama_chat/attachments
        """
        entries: Dict[str, Dict[str, Any]] = {}

        def add_path(path: str, source: str = "", name: str = ""):
            try:
                path = os.path.abspath(str(path or ""))
            except Exception:
                path = str(path or "")
            if not path or not os.path.isfile(path):
                return
            key = self._uploaded_file_key(path)
            if key in entries:
                # Keep the most useful source label when the file appears multiple times.
                if source and source not in str(entries[key].get("source", "")):
                    old = str(entries[key].get("source", "") or "")
                    entries[key]["source"] = (old + ", " + source).strip(", ")
                return
            att = _make_attachment_entry(path)
            if name:
                att["name"] = name
            att["source"] = source
            try:
                att["mtime"] = os.path.getmtime(path)
            except Exception:
                att["mtime"] = 0.0
            entries[key] = att

        for s in list(getattr(self, "sessions", []) or []):
            try:
                session_title = str(getattr(s, "title", "") or "chat")
                for msg in list(getattr(s, "messages", []) or []):
                    for att in list(msg.get("attachments", []) or []):
                        if isinstance(att, dict):
                            add_path(str(att.get("path", "") or ""), session_title, str(att.get("name", "") or ""))
            except Exception:
                continue

        for att in list(getattr(self, "pending_attachments", []) or []):
            if isinstance(att, dict):
                add_path(str(att.get("path", "") or ""), "pending", str(att.get("name", "") or ""))

        try:
            cache_dir = self.attachment_temp_dir
            if os.path.isdir(cache_dir):
                for fn in os.listdir(cache_dir):
                    add_path(os.path.join(cache_dir, fn), "attachment cache", fn)
        except Exception:
            pass

        out = list(entries.values())
        out.sort(key=lambda a: float(a.get("mtime", 0.0) or 0.0), reverse=True)
        return out

    def _refresh_uploaded_files_view(self):
        lst = getattr(self, "lst_uploaded_files", None)
        if lst is None:
            return
        lst.clear()
        entries = self._collect_uploaded_file_entries()
        for att in entries:
            item = QtWidgets.QListWidgetItem(_make_attachment_thumbnail(att, 96), str(att.get("name", "file") or "file"))
            path = str(att.get("path", "") or "")
            source = str(att.get("source", "") or "")
            try:
                size_text = _format_file_size(os.path.getsize(path))
            except Exception:
                size_text = "missing"
            item.setToolTip(f"{path}\n{_attachment_kind_from_path(path)} • {size_text}" + (f"\nSource: {source}" if source else ""))
            item.setData(QtCore.Qt.UserRole, dict(att))
            lst.addItem(item)
        try:
            self.lbl_uploaded_files_info.setText(f"{len(entries)} file(s)")
            self.lbl_uploaded_files_empty.setVisible(len(entries) == 0)
        except Exception:
            pass

    def _uploaded_file_from_item(self, item: Optional[QtWidgets.QListWidgetItem]) -> Optional[Dict[str, Any]]:
        if item is None:
            return None
        data = item.data(QtCore.Qt.UserRole)
        return dict(data) if isinstance(data, dict) else None

    def _open_uploaded_file_item(self, item: Optional[QtWidgets.QListWidgetItem]):
        att = self._uploaded_file_from_item(item)
        if not att:
            return
        self._open_attachment_externally(att, open_with_dialog=False)

    def _uploaded_files_context_menu(self, pos: QtCore.QPoint):
        item = self.lst_uploaded_files.itemAt(pos)
        att = self._uploaded_file_from_item(item)
        if not att:
            return
        path = os.path.abspath(str(att.get("path", "") or ""))
        menu = QtWidgets.QMenu(self)
        act_open = menu.addAction("Open")
        act_send = menu.addAction("Send to chat")
        act_rename = menu.addAction("Rename")
        act_delete = menu.addAction("Delete")
        chosen = menu.exec(self.lst_uploaded_files.mapToGlobal(pos))
        if chosen == act_open:
            self._open_attachment_externally(att, open_with_dialog=False)
            return
        if chosen == act_send:
            self._send_uploaded_file_to_chat(path)
            return
        if chosen == act_rename:
            self._rename_uploaded_file(path)
            return
        if chosen == act_delete:
            self._delete_uploaded_file(path)
            return

    def _send_uploaded_file_to_chat(self, path: str):
        path = os.path.abspath(str(path or ""))
        if not os.path.isfile(path):
            self._set_status("File no longer exists", "error")
            self._refresh_uploaded_files_view()
            return
        added = self._add_attachment_paths([path], announce=False)
        self._show_chat_view()
        if added:
            if not (self.ed_prompt.toPlainText() or "").strip():
                self.ed_prompt.setPlainText("Look at this file and tell me what you can do with it.")
            self.ed_prompt.setFocus()
            self._set_status("File added to chat. Add instructions and press Send.", "idle")
        else:
            self._set_status("File is already attached to the current message.", "idle")
            self.ed_prompt.setFocus()

    def _rename_uploaded_file(self, path: str):
        path = os.path.abspath(str(path or ""))
        if not os.path.isfile(path):
            self._set_status("File no longer exists", "error")
            self._refresh_uploaded_files_view()
            return
        old_name = os.path.basename(path)
        new_name, ok = QtWidgets.QInputDialog.getText(self, "Rename file", "New file name:", text=old_name)
        if not ok:
            return
        new_name = os.path.basename(str(new_name or "").strip())
        if not new_name or new_name == old_name:
            return
        new_path = os.path.join(os.path.dirname(path), new_name)
        if os.path.exists(new_path):
            QtWidgets.QMessageBox.warning(self, "Rename file", "A file with that name already exists.")
            return
        try:
            os.rename(path, new_path)
            self._replace_attachment_path_everywhere(path, new_path)
            self._refresh_attachment_list()
            self._refresh_uploaded_files_view()
            self._queue_save()
            self._set_status("File renamed", "ready")
        except Exception as e:
            self._set_status(f"Rename failed: {e}", "error")

    def _delete_uploaded_file(self, path: str):
        path = os.path.abspath(str(path or ""))
        if not os.path.isfile(path):
            self._set_status("File no longer exists", "error")
            self._refresh_uploaded_files_view()
            return
        if QtWidgets.QMessageBox.question(self, "Delete file", f"Delete this file?\n\n{path}") != QtWidgets.QMessageBox.Yes:
            return
        try:
            os.remove(path)
            self._remove_attachment_path_everywhere(path)
            self._refresh_attachment_list()
            self._refresh_uploaded_files_view()
            self._queue_save()
            self._set_status("File deleted", "ready")
        except Exception as e:
            self._set_status(f"Delete failed: {e}", "error")

    def _replace_attachment_path_everywhere(self, old_path: str, new_path: str):
        old_key = self._uploaded_file_key(old_path)
        new_path = os.path.abspath(str(new_path or ""))
        for att in list(getattr(self, "pending_attachments", []) or []):
            if isinstance(att, dict) and self._uploaded_file_key(str(att.get("path", "") or "")) == old_key:
                att.update(_make_attachment_entry(new_path))
        for s in list(getattr(self, "sessions", []) or []):
            for msg in list(getattr(s, "messages", []) or []):
                for att in list(msg.get("attachments", []) or []):
                    if isinstance(att, dict) and self._uploaded_file_key(str(att.get("path", "") or "")) == old_key:
                        att.update(_make_attachment_entry(new_path))
        try:
            self._render_session(self._current_session())
        except Exception:
            pass

    def _remove_attachment_path_everywhere(self, path: str):
        key = self._uploaded_file_key(path)
        self.pending_attachments = [
            att for att in list(getattr(self, "pending_attachments", []) or [])
            if not (isinstance(att, dict) and self._uploaded_file_key(str(att.get("path", "") or "")) == key)
        ]
        for s in list(getattr(self, "sessions", []) or []):
            for msg in list(getattr(s, "messages", []) or []):
                if isinstance(msg, dict):
                    msg["attachments"] = [
                        att for att in list(msg.get("attachments", []) or [])
                        if not (isinstance(att, dict) and self._uploaded_file_key(str(att.get("path", "") or "")) == key)
                    ]
        try:
            self._render_session(self._current_session())
        except Exception:
            pass

    def _toggle_framevision_fullscreen(self, checked: bool):
        self._framevision_fullscreen_active = bool(checked)
        self._update_framevision_fullscreen_button()
        try:
            self.framevisionFullscreenRequested.emit(bool(checked))
        except Exception:
            pass
        try:
            win = self.window()
            if win is not None and win is not self and hasattr(win, "set_llm_chat_splitter_fullscreen"):
                win.set_llm_chat_splitter_fullscreen(bool(checked))
        except Exception:
            pass

    def set_framevision_fullscreen_active(self, active: bool):
        """Called by FrameVision when the user exits pseudo-fullscreen by dragging the splitter."""
        self._framevision_fullscreen_active = bool(active)
        self._update_framevision_fullscreen_button()

    def _update_framevision_fullscreen_button(self):
        btn = getattr(self, "btn_framevision_fullscreen", None)
        if btn is None:
            return
        active = bool(getattr(self, "_framevision_fullscreen_active", False))
        try:
            btn.blockSignals(True)
            btn.setChecked(active)
        finally:
            try:
                btn.blockSignals(False)
            except Exception:
                pass
        if active:
            try:
                pal = QtWidgets.QApplication.palette()
                bg = pal.color(QtGui.QPalette.Highlight).name()
                fg = pal.color(QtGui.QPalette.HighlightedText).name()
            except Exception:
                bg, fg = "#3d6fd6", "#ffffff"
            btn.setStyleSheet(
                "QPushButton#LlamaFullscreenButton {"
                f"background: {bg}; color: {fg}; border: 1px solid {bg}; "
                "font-weight: 700; border-radius: 10px; padding: 8px 12px; }"
                "QPushButton#LlamaFullscreenButton:hover { filter: brightness(1.1); }"
            )
        else:
            btn.setStyleSheet("")

    def _apply_style(self):
        auto_mode, auto_color, assistant_color, user_color = self.settings_dialog.bubble_color_settings()
        theme = _framevision_theme_colors()
        bubble_theme = _soft_chat_bubble_colors(theme, auto_mode, auto_color, assistant_color, user_color)
        thinking_bg = _mix_hex(theme['panel'], theme['window'], 0.16)
        attachment_bg = _mix_hex(theme['panel'], theme['highlight'], 0.08)
        info_bg = _mix_hex(theme['panel'], '#607040', 0.18)
        disabled_bg = _mix_hex(theme['button'], theme['window'], 0.45)
        disabled_fg = _mix_hex(_text_color_for_bg(disabled_bg), disabled_bg, 0.38)
        status_idle_bg = _mix_hex(theme['button'], theme['window'], 0.18)
        status_loading_bg = _mix_hex(theme['button'], '#9a6a22', 0.30)
        status_ready_bg = _mix_hex(theme['button'], '#17814f', 0.30)
        status_error_bg = _mix_hex(theme['button'], '#9b2f2f', 0.34)

        self.setStyleSheet(f"""
        QMainWindow, QWidget {{
            background: {theme['window']};
            color: {theme['text']};
            font-size: 13px;
        }}
        #Sidebar {{
            background: {theme['window']};
            border-right: 1px solid {theme['border']};
        }}
        #TopBar {{
            background: {theme['window']};
            border-bottom: 1px solid {theme['border']};
        }}
        #ComposerFrame {{
            background: {theme['panel']};
            border: 1px solid {theme['border']};
            border-radius: 18px;
        }}
        #AttachmentList {{
            background: {theme['base']};
            border: 1px solid {theme['border']};
            border-radius: 10px;
            padding: 4px;
        }}
        #AttachmentList::item {{
            padding: 6px 8px;
            border-radius: 8px;
        }}
        #AttachmentList::item:selected {{
            background: {theme['selected']};
        }}
        #ChatList {{
            background: {theme['base']};
            border: 1px solid {theme['border']};
            border-radius: 12px;
            padding: 4px;
        }}
        #SidebarTitle {{
            font-size: 21px;
            font-weight: 600;
        }}
        #ChatHeader {{
            font-size: 17px;
            font-weight: 600;
        }}
        #SubtleLabel, #BubbleRole {{
            color: {theme['subtle']};
        }}
        QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
            background: {theme['base']};
            color: {theme['base_text']};
            border: 1px solid {theme['border']};
            border-radius: 10px;
            padding: 8px;
        }}
        QListWidget::item {{
            padding: 10px 10px;
            border-radius: 8px;
            margin: 2px 0px;
        }}
        QListWidget::item:selected {{
            background: {theme['selected']};
            color: {theme['highlighted_text']};
        }}
        QListWidget::item:hover {{
            background: {theme['hover']};
        }}
        QPushButton {{
            background: {theme['button']};
            color: {_text_color_for_bg(theme['button'])};
            border: 1px solid {theme['border']};
            border-radius: 10px;
            padding: 9px 14px;
            font-weight: 400;
        }}
        QPushButton:hover {{
            background: {theme['hover']};
        }}
        QPushButton#ModeToggleButton {{
            min-width: 68px;
            padding: 9px 16px;
            border: 1px solid {theme['border']};
            background: {theme['button']};
            color: {_text_color_for_bg(theme['button'])};
            font-weight: 400;
        }}
        QPushButton#ModeToggleButton:hover {{
            background: {theme['hover']};
        }}
        QPushButton#ModeToggleButton:checked {{
            background: {theme['selected']};
            color: {_text_color_for_bg(theme['selected'])};
            border: 2px solid {theme['highlight']};
            font-weight: 700;
        }}
        QPushButton:disabled {{
            color: {disabled_fg};
            background: {disabled_bg};
            border: 1px solid {_mix_hex(theme['border'], theme['window'], 0.35)};
        }}
        QToolButton#SidebarIconButton {{
            min-width: 34px;
            min-height: 34px;
            max-width: 34px;
            max-height: 34px;
            border-radius: 12px;
            border: 1px solid {theme['border']};
            background: {theme['button']};
            color: {_text_color_for_bg(theme['button'])};
            font-size: 17px;
        }}
        QToolButton#SidebarIconButton:hover {{
            background: {theme['hover']};
        }}
        QScrollArea {{
            border: none;
            background: {theme['window']};
        }}
        QFrame#Bubble_user {{
            background: {bubble_theme['user_bg']};
            border: 1px solid {bubble_theme['user_border']};
            border-radius: 14px;
        }}
        QFrame#Bubble_user QLabel#BubbleRole {{
            color: {bubble_theme['user_role']};
            font-weight: 400;
        }}
        QFrame#Bubble_user QLabel#UserText {{
            color: {bubble_theme['user_text']};
            font-weight: 400;
        }}
        QFrame#Bubble_assistant {{
            background: {bubble_theme['assistant_bg']};
            border: 1px solid {bubble_theme['assistant_border']};
            border-radius: 14px;
        }}
        QFrame#Bubble_assistant QLabel#BubbleRole {{
            color: {bubble_theme['assistant_role']};
            font-weight: 400;
        }}
        QFrame#Bubble_assistant QLabel#AnswerText {{
            color: {bubble_theme['assistant_text']};
            font-weight: 400;
        }}
        QFrame#ThinkingFrame {{
            background: {thinking_bg};
            border: 1px solid {theme['border']};
            border-radius: 10px;
        }}
        QFrame#AttachmentFrame {{
            background: {attachment_bg};
            border: 1px solid {theme['border']};
            border-radius: 10px;
        }}
        QLabel#AttachmentTitle {{
            color: {theme['text']};
            font-weight: 500;
        }}
        QLabel#AttachmentText {{
            color: {theme['text']};
        }}
        QLabel#ThinkingTitle {{
            color: {theme['subtle']};
            font-weight: 500;
        }}
        QLabel#ThinkingText {{
            color: {theme['subtle']};
        }}
        QLabel#AnswerText {{
            color: {bubble_theme['assistant_text']};
            font-weight: 400;
        }}
        QLabel#UserText {{
            color: {bubble_theme['user_text']};
            font-weight: 400;
        }}
        QFrame#Bubble_info {{
            background: {info_bg};
            border: 1px solid {theme['border']};
            border-radius: 14px;
        }}
        QLabel#InfoText {{
            color: {theme['text']};
        }}
        QLabel#StatusIdle, QLabel#StatusLoading, QLabel#StatusReady, QLabel#StatusError {{
            border-radius: 12px;
            padding: 6px 10px;
            font-weight: 500;
        }}
        QLabel#StatusIdle {{
            background: {status_idle_bg};
            color: {theme['text']};
        }}
        QLabel#StatusLoading {{
            background: {status_loading_bg};
            color: #ffdf9c;
        }}
        QLabel#StatusReady {{
            background: {status_ready_bg};
            color: #9cf0c8;
        }}
        QLabel#StatusError {{
            background: {status_error_bg};
            color: #ffb1b1;
        }}
        """)

    def _set_agent_mode(self, enabled: bool, save: bool = True, autonomous: bool = False) -> None:
        """Switch between normal chat and FrameVision Agent trigger routing."""
        enabled = bool(enabled)
        self._awareness_enabled = bool(autonomous)
        enabled = enabled and not autonomous
        self._agent_mode_enabled = enabled
        self.chat_mode.setCurrentIndex(2 if autonomous else 1 if enabled else 0)
        try:
            self.ed_prompt.setPlaceholderText(
                "Describe a task or ask about the queue · /help" if autonomous else
                "Tell the agent what you want FrameVision to do…" if enabled
                else "Send a message to the model…"
            )
        except Exception:
            pass
        if save:
            self._queue_save()

    def _agent_triggers_enabled(self) -> bool:
        return bool(getattr(self, "_agent_mode_enabled", False))

    # ---------- persistence ----------
    def _load_settings(self):
        data = _load_json(self.settings_path, {})
        if not isinstance(data, dict):
            data = {}
        self.settings_dialog.chk_magnitude.setChecked(bool(data.get("magnitude_enabled", False)))
        for spin, key, default in ((self.sp_conversation_pause, "conversation_pause", 1.5),
                                   (self.sp_conversation_level, "conversation_level", -38)):
            try:
                spin.setValue(type(default)(data.get(key, default)))
            except (TypeError, ValueError, OverflowError):
                spin.setValue(default)
        effort = str(data.get("qwen4_reasoning_effort", "off"))
        index = next((i for i, (_, value) in enumerate(_QWEN4_EFFORTS) if value == effort), 0)
        self.reasoning_controls.setCurrentIndex(index)
        self._mag_consent = bool(data.get("magnitude_install_allowed", False))
        runner = data.get("runner_path", "")
        if isinstance(runner, str):
            runner = runner.strip()
            if not runner:
                runner = _find_default_llama_server(self.fv_root)
            self.settings_dialog.ed_runner.setText(runner)
        self.settings_dialog._restore_tokens(data)
        try:
            self.settings_dialog.sp_generation_timeout.setValue(int(data.get("generation_timeout_seconds", 600)))
        except Exception:
            pass
        try:
            self.settings_dialog.sp_temp.setValue(float(data.get("temp", 0.7)))
        except Exception:
            pass
        try:
            self.settings_dialog.sp_top_p.setValue(float(data.get("top_p", 0.9)))
        except Exception:
            pass
        try:
            self.settings_dialog.sp_top_k.setValue(int(data.get("top_k", 40)))
        except Exception:
            pass
        try:
            self.settings_dialog.sp_repeat_penalty.setValue(float(data.get("repeat_penalty", 1.05)))
        except Exception:
            pass
        try:
            self.settings_dialog.chk_mtp_auto.setChecked(bool(data.get("mtp_auto_enabled", True)))
        except Exception:
            pass
        try:
            self.settings_dialog.sp_mtp_draft_tokens.setValue(int(data.get("mtp_draft_tokens", 3)))
        except Exception:
            pass
        model_root = data.get("model_root", os.path.join("models", "llama"))
        if isinstance(model_root, str):
            self.settings_dialog.ed_model_root.setText(model_root)
        # Global settings are not the owner of a chat's system prompt.
        # Older versions saved the currently selected chat prompt here, which made
        # pinned-chat templates appear to become the default for every new chat.
        default_prompt = data.get("default_system_prompt", "")
        if not isinstance(default_prompt, str):
            default_prompt = ""
        self._default_new_chat_system_prompt = default_prompt
        self.settings_dialog.ed_system.setPlainText(default_prompt)
        self._bubble_color_auto = bool(data.get("bubble_color_auto", False))
        self._bubble_color_base = _normalize_hex_color(str(data.get("bubble_color_base", DEFAULT_BUBBLE_BASE_COLOR)), DEFAULT_BUBBLE_BASE_COLOR)
        self._bubble_color_assistant = _normalize_hex_color(str(data.get("bubble_color_assistant", DEFAULT_BUBBLE_ASSISTANT_COLOR)), DEFAULT_BUBBLE_ASSISTANT_COLOR)
        self._bubble_color_user = _normalize_hex_color(str(data.get("bubble_color_user", DEFAULT_BUBBLE_USER_COLOR)), DEFAULT_BUBBLE_USER_COLOR)
        self.settings_dialog.set_bubble_color_settings(
            self._bubble_color_auto,
            self._bubble_color_base,
            self._bubble_color_assistant,
            self._bubble_color_user,
        )
        try:
            self.settings_dialog.chk_results_chat_only.setChecked(bool(data.get("assistant_results_chat_only", True)))
        except Exception:
            pass
        try:
            self.settings_dialog.chk_telegram_enabled.setChecked(bool(data.get("telegram_remote_enabled", False)))
            self.settings_dialog.ed_telegram_token.setText(str(data.get("telegram_bot_token") or ""))
            raw_ids = data.get("telegram_allowed_user_ids", "")
            if isinstance(raw_ids, list):
                raw_ids = ", ".join(str(x) for x in raw_ids)
            self.settings_dialog.ed_telegram_user_ids.setText(str(raw_ids or ""))
            self.settings_dialog.chk_telegram_send_results.setChecked(bool(data.get("telegram_send_results", True)))
        except Exception:
            pass
        try:
            self.settings_dialog.ed_output_images.setText(_path_for_settings_display(self.fv_root, str(data.get("assistant_images_output_dir") or os.path.join("output", "images"))))
            self.settings_dialog.ed_output_videos.setText(_path_for_settings_display(self.fv_root, str(data.get("assistant_videos_output_dir") or os.path.join("output", "video", "ltx23"))))
            self.settings_dialog.ed_output_edits.setText(_path_for_settings_display(self.fv_root, str(data.get("assistant_edits_output_dir") or os.path.join("output", "edits"))))
        except Exception:
            self.settings_dialog.ed_output_images.setText(os.path.join("output", "images"))
            self.settings_dialog.ed_output_videos.setText(os.path.join("output", "video", "ltx23"))
            self.settings_dialog.ed_output_edits.setText(os.path.join("output", "edits"))
        try:
            self._ensure_assistant_output_dirs()
            self._sync_assistant_router_output_dirs("text_to_image")
        except Exception:
            pass
        try:
            self.settings_dialog.chk_memory_enabled.setChecked(bool(data.get("memory_enabled", True)))
        except Exception:
            pass
        try:
            self.settings_dialog.chk_memory_sources.setChecked(bool(data.get("memory_show_sources", True)))
        except Exception:
            pass
        try:
            voice = str(data.get("nano_voice", "af_heart"))
            _nano_combo_set_voice(self.settings_dialog.cmb_nano_voice, voice)
            secondary = str(data.get("nano_voice2", "af_nicole"))
            _nano_combo_set_voice(self.settings_dialog.cmb_nano_voice2, secondary)
            self.settings_dialog.sl_nano_mix.setValue(int(data.get("nano_mix", 30)))
        except (ValueError, TypeError):
            pass
        self.settings_dialog.chk_nano_blend.setChecked(bool(data.get("nano_blend", False)))
        self.settings_dialog._update_nano_blend()
        try:
            self.settings_dialog.sp_nano_speed.setValue(float(data.get("nano_speed", 1.0)))
        except (ValueError, TypeError):
            pass
        self._default_nano_voice = self.settings_dialog.nano_voice_settings()
        profiles = data.get("persona_voices", {})
        if isinstance(profiles, dict):
            for key, value in profiles.items():
                profile = self._normalize_persona_voice(value)
                if isinstance(key, str) and key and profile is not None:
                    self._persona_voice_profiles[key] = profile
        self.settings_dialog.chk_telegram_stt.setChecked(bool(data.get("telegram_stt", True)))
        self.settings_dialog.chk_telegram_tts.setChecked(bool(data.get("telegram_tts", True)))
        self.settings_dialog.chk_nano_stream.setChecked(bool(data.get("nano_stream_voice", True)))
        self.settings_dialog.chk_stt_auto.setChecked(bool(data.get("stt_auto_send", False)))
        for combo, value in ((self.settings_dialog.cmb_stt_backend, data.get("stt_backend", "parakeet")),
                             (self.settings_dialog.cmb_tinyasr_language, data.get("tinyasr_language", "en"))):
            index = combo.findData(value)
            if index >= 0:
                combo.setCurrentIndex(index)
        self.voice_answer_enabled = bool(data.get("answer_with_voice", False)) and _nano_ready(self.fv_root)
        self.chk_answer_voice.blockSignals(True)
        self.chk_answer_voice.setChecked(self.voice_answer_enabled)
        self.chk_answer_voice.blockSignals(False)
        if self.voice_answer_enabled:
            QtCore.QTimer.singleShot(0, lambda: self._warm_nano() if self.voice_answer_enabled else None)
        # Default older settings files to Chat mode so adding this feature cannot
        # unexpectedly launch a FrameVision workflow from ordinary conversation.
        self._set_agent_mode(bool(data.get("agent_mode_enabled", False)), save=False, autonomous=bool(data.get("awareness_enabled",False)))
        self.current_session_id = data.get("last_session_id") if isinstance(data.get("last_session_id"), str) else None
        self._saved_model_path = data.get("model_path", "") if isinstance(data.get("model_path"), str) else ""
        self._saved_template = (data.get("template_kind", "auto"), data.get("template_value", ""))
        try:
            sizes = data.get("chat_composer_splitter_sizes")
            if isinstance(sizes, list) and len(sizes) >= 2 and getattr(self, "main_vertical_splitter", None) is not None:
                a = max(120, int(sizes[0]))
                b = max(64, int(sizes[1]))
                self.main_vertical_splitter.setSizes([a, b])
        except Exception:
            pass

    def _save_all(self):
        bubble_auto, bubble_base, bubble_assistant, bubble_user = self.settings_dialog.bubble_color_settings()
        old_settings = _load_json(self.settings_path, {})
        if not isinstance(old_settings, dict):
            old_settings = {}
        if not self._persona_voice_scope:
            self._default_nano_voice = self.settings_dialog.nano_voice_settings()
        settings = {
            "runner_path": self.settings_dialog.ed_runner.text().strip(),
            "magnitude_enabled": self.settings_dialog.chk_magnitude.isChecked(),
            "qwen4_reasoning_effort": self._selected_reasoning_effort(),
            "conversation_pause": self.sp_conversation_pause.value(),
            "conversation_level": self.sp_conversation_level.value(),
            "magnitude_install_allowed": self._mag_consent,
            "model_root": self.settings_dialog.ed_model_root.text().strip(),
            "model_path": self.current_model_path(),
            "template_kind": self.current_template_choice()[0],
            "template_value": self.current_template_choice()[1],
            **self.settings_dialog.token_settings(),
            "generation_timeout_seconds": int(self.settings_dialog.sp_generation_timeout.value()),
            "temp": float(self.settings_dialog.sp_temp.value()),
            "top_p": float(self.settings_dialog.sp_top_p.value()),
            "top_k": int(getattr(self.settings_dialog, "sp_top_k", None).value()) if getattr(self.settings_dialog, "sp_top_k", None) is not None else 40,
            "repeat_penalty": float(getattr(self.settings_dialog, "sp_repeat_penalty", None).value()) if getattr(self.settings_dialog, "sp_repeat_penalty", None) is not None else 1.05,
            "mtp_auto_enabled": bool(getattr(self.settings_dialog, "chk_mtp_auto", None).isChecked()) if getattr(self.settings_dialog, "chk_mtp_auto", None) is not None else True,
            "mtp_draft_tokens": int(getattr(self.settings_dialog, "sp_mtp_draft_tokens", None).value()) if getattr(self.settings_dialog, "sp_mtp_draft_tokens", None) is not None else 3,
            # Kept for compatibility with older settings files, but intentionally
            # not populated from the visible editor. That editor shows the selected
            # chat's prompt; saving it globally caused pinned-chat prompt leakage.
            "system_prompt": "",
            "default_system_prompt": self._default_new_chat_system_prompt,
            "bubble_color_auto": bool(bubble_auto),
            "bubble_color_base": bubble_base,
            "bubble_color_assistant": bubble_assistant,
            "bubble_color_user": bubble_user,
            "assistant_results_chat_only": bool(getattr(self.settings_dialog, "chk_results_chat_only", None).isChecked()) if getattr(self.settings_dialog, "chk_results_chat_only", None) is not None else True,
            "telegram_remote_enabled": bool(getattr(self.settings_dialog, "chk_telegram_enabled", None).isChecked()) if getattr(self.settings_dialog, "chk_telegram_enabled", None) is not None else False,
            "telegram_bot_token": str(getattr(self.settings_dialog, "ed_telegram_token", None).text().strip()) if getattr(self.settings_dialog, "ed_telegram_token", None) is not None else "",
            "telegram_allowed_user_ids": str(getattr(self.settings_dialog, "ed_telegram_user_ids", None).text().strip()) if getattr(self.settings_dialog, "ed_telegram_user_ids", None) is not None else "",
            "telegram_send_results": bool(getattr(self.settings_dialog, "chk_telegram_send_results", None).isChecked()) if getattr(self.settings_dialog, "chk_telegram_send_results", None) is not None else True,
            "assistant_images_output_dir": _path_for_settings_display(self.fv_root, getattr(self.settings_dialog, "ed_output_images", None).text().strip() if getattr(self.settings_dialog, "ed_output_images", None) is not None else os.path.join("output", "images")),
            "assistant_videos_output_dir": _path_for_settings_display(self.fv_root, getattr(self.settings_dialog, "ed_output_videos", None).text().strip() if getattr(self.settings_dialog, "ed_output_videos", None) is not None else os.path.join("output", "video", "ltx23")),
            "assistant_edits_output_dir": _path_for_settings_display(self.fv_root, getattr(self.settings_dialog, "ed_output_edits", None).text().strip() if getattr(self.settings_dialog, "ed_output_edits", None) is not None else os.path.join("output", "edits")),
            "memory_enabled": bool(getattr(self.settings_dialog, "chk_memory_enabled", None).isChecked()) if getattr(self.settings_dialog, "chk_memory_enabled", None) is not None else True,
            "memory_show_sources": bool(getattr(self.settings_dialog, "chk_memory_sources", None).isChecked()) if getattr(self.settings_dialog, "chk_memory_sources", None) is not None else True,
            "telegram_stt": self.settings_dialog.chk_telegram_stt.isChecked(),
            "telegram_tts": self.settings_dialog.chk_telegram_tts.isChecked(),
            "stt_auto_send": self.settings_dialog.chk_stt_auto.isChecked(),
            "stt_backend": self.settings_dialog.cmb_stt_backend.currentData(),
            "tinyasr_language": self.settings_dialog.cmb_tinyasr_language.currentData(),
            **self._default_nano_voice,
            "persona_voices": self._persona_voice_profiles,
            "nano_stream_voice": self.settings_dialog.chk_nano_stream.isChecked(),
            "answer_with_voice": bool(getattr(self, "chk_answer_voice", None).isChecked()) if getattr(self, "chk_answer_voice", None) is not None else bool(getattr(self, "voice_answer_enabled", False)),
            "agent_mode_enabled": bool(getattr(self, "_agent_mode_enabled", False)),
            "awareness_enabled": self._awareness_enabled,
            "last_session_id": self.current_session_id or "",
            "chat_composer_splitter_sizes": list(getattr(self, "main_vertical_splitter", None).sizes()) if getattr(self, "main_vertical_splitter", None) is not None else [760, 150],
            "save_selection_folder": str(old_settings.get("save_selection_folder", "") or ""),
        }
        _save_json_atomic(self.settings_path, settings)
        try:
            self._ensure_assistant_output_dirs()
            self._sync_assistant_router_output_dirs("text_to_image")
        except Exception:
            pass
        for s in self.sessions:
            _save_json_atomic(os.path.join(self.chat_dir, f"{s.id}.json"), asdict(s))

    def _queue_save(self):
        self._save_timer.start(250)

    def _assistant_output_dir(self, kind: str) -> str:
        kind = str(kind or "image").strip().lower()
        data = _load_json(self.settings_path, {})
        if not isinstance(data, dict):
            data = {}
        if kind == "video":
            val = data.get("assistant_videos_output_dir") or os.path.join("output", "video", "ltx23")
            default_rel = os.path.join("output", "video", "ltx23")
        elif kind == "edit":
            val = data.get("assistant_edits_output_dir") or os.path.join("output", "edits")
            default_rel = os.path.join("output", "edits")
        elif kind == "audio":
            return _llama_default_output_dir(self.fv_root, "audio")
        else:
            val = data.get("assistant_images_output_dir") or os.path.join("output", "images")
            default_rel = os.path.join("output", "images")
        return _resolve_llama_output_dir(self.fv_root, str(val or ""), default_rel)

    def _ensure_assistant_output_dirs(self) -> None:
        for kind in ("image", "video", "edit", "audio"):
            try:
                os.makedirs(self._assistant_output_dir(kind), exist_ok=True)
            except Exception:
                pass

    def _assistant_router_intent_hint(self, text: str = "") -> str:
        try:
            router = getattr(self, "_fv_assistant_router", None)
            if router is not None:
                state = router._load_state()
                if isinstance(state, dict):
                    pending = str(state.get("pending_intent") or "").strip()
                    if pending in {"text_to_image", "image_edit", "ltx_video"}:
                        return pending
        except Exception:
            pass
        low = self._normalize_prompt_for_match(str(text or ""))
        if any(p in low for p in ("edit image", "edit an image", "edit this image", "change this image", "fix this image")):
            return "image_edit"
        if any(p in low for p in ("create video", "create a video", "make video", "animate this image", "continue this video")):
            return "ltx_video"
        return "text_to_image"

    def _registry_rel_output_dir(self, kind: str) -> str:
        abs_path = self._assistant_output_dir(kind)
        return _path_for_settings_display(self.fv_root, abs_path) or abs_path

    def _sync_assistant_router_output_dirs(self, intent: str = "text_to_image") -> None:
        """Keep the external FrameVision assistant router pointed at the chat folders."""
        reg_path = os.path.join(self.fv_root, "scripts", "fv_assistant_image_models.json")
        if not os.path.isfile(reg_path):
            return
        data = _load_json(reg_path, None)
        if not isinstance(data, dict):
            return
        intent = str(intent or "text_to_image")
        image_rel = self._registry_rel_output_dir("edit" if intent == "image_edit" else "image")
        edit_rel = self._registry_rel_output_dir("edit")
        video_rel = self._registry_rel_output_dir("video")
        audio_rel = os.path.join("output", "audio", "ace15")
        changed = False

        def set_out(obj: Any, rel: str) -> None:
            nonlocal changed
            if isinstance(obj, dict) and "output_dir" in obj and str(obj.get("output_dir") or "") != rel:
                obj["output_dir"] = rel
                changed = True

        tools = data.get("tools") if isinstance(data.get("tools"), dict) else {}
        for key, obj in list(tools.items()):
            if not isinstance(obj, dict):
                continue
            lk = str(key).lower()
            label = str(obj.get("label") or "").lower()
            if "ace" in lk or "ace" in label:
                set_out(obj, audio_rel)
            elif "ltx" in lk or "ltx" in label:
                set_out(obj, video_rel)

        for section_name, section in list(data.items()):
            if not isinstance(section, dict):
                continue
            low_section = str(section_name).lower()
            if low_section == "tools":
                continue
            for key, obj in list(section.items()):
                if not isinstance(obj, dict):
                    continue
                low = (str(key) + " " + str(obj.get("id") or "") + " " + str(obj.get("label") or "") + " " + str(obj.get("type") or "") + " " + str(obj.get("mode") or "")).lower()
                if "ltx" in low or "video" in low_section:
                    set_out(obj, video_rel)
                elif "edit" in low_section or "edit" in low:
                    set_out(obj, edit_rel)
                elif "model" in low_section or "image" in low_section or "txt2img" in low_section:
                    set_out(obj, image_rel)

        if changed:
            try:
                _save_json_atomic(reg_path, data)
            except Exception:
                pass

    def _load_assistant_jobs(self):
        data = _load_json(self.assistant_jobs_path, [])
        jobs = list(data) if isinstance(data, list) else []
        now = time.time()
        kept = []
        for tr in jobs:
            try:
                status = str(tr.get("status") or "").lower()
                ts = self._parse_timestamp_seconds(tr.get("queued_at") or tr.get("created_at"), now)
                if status != "done" and (now - ts) > 60 * 60 * 12:
                    continue
            except Exception:
                pass
            kept.append(tr)
        # Do not preserve endless active spinners across restarts forever.
        for tr in kept:
            try:
                status = str(tr.get("status") or "").lower()
                ts = self._parse_timestamp_seconds(tr.get("queued_at") or tr.get("created_at"), now)
                if status != "done" and (now - ts) > 60 * 30:
                    tr["status"] = "stale"
            except Exception:
                pass
        self._assistant_jobs = kept[-100:]

    def _save_assistant_jobs(self):
        try:
            _save_json_atomic(self.assistant_jobs_path, self._assistant_jobs)
        except Exception:
            pass

    def _assistant_jobs_active(self) -> bool:
        for tr in list(getattr(self, "_assistant_jobs", []) or []):
            try:
                status = str(tr.get("status") or "").strip().lower()
            except Exception:
                status = ""
            if status and status not in {"done", "stale"}:
                return True
        return False

    def _apply_send_button_guard(self) -> bool:
        """Disable chat actions while the local LLM is busy or a queued FV job is still running."""
        allow = True
        try:
            if self._assistant_jobs_active():
                allow = False
            elif self._mag_task is not None or getattr(self, "_web_runtime", None) is not None:
                allow = False
            elif self.chat_thread and self.chat_thread.isRunning():
                allow = False
            elif self.server_boot_thread and self.server_boot_thread.isRunning():
                allow = False
            elif self.server_process and self.server_process.state() != QtCore.QProcess.NotRunning and not self.server_ready:
                allow = False
        except Exception:
            pass
        try:
            self.btn_send.setEnabled(bool(allow))
        except Exception:
            pass
        try:
            # Loading/reloading a GGUF model can use a lot of VRAM. Keep it disabled
            # for the same period as Send, so a FrameVision generation job can finish
            # before the user starts another model load.
            self.btn_load.setEnabled(bool(allow))
        except Exception:
            pass
        return bool(allow)

    def _normalize_prompt_for_match(self, text: str) -> str:
        s = str(text or "").strip().lower()
        s = re.sub(r"^[\s:;,.\-–—>]+", "", s)
        s = re.sub(r"\s+", " ", s)
        return s

    def _extract_job_prompt_for_match(self, data: Dict[str, Any]) -> str:
        if not isinstance(data, dict):
            return ""
        args = data.get("args") if isinstance(data.get("args"), dict) else {}
        for val in (data.get("prompt"), data.get("input"), args.get("prompt"), args.get("label"), data.get("title")):
            s = str(val or "").strip()
            if s:
                return self._normalize_prompt_for_match(s)
        return ""

    def _extract_job_image_path(self, data: Dict[str, Any]) -> str:
        for key in ("produced", "output_path", "output_image", "result_path", "image_path"):
            produced = str(data.get(key) or "").strip()
            if produced and os.path.isfile(produced):
                return produced
        args_obj = data.get("args")
        if isinstance(args_obj, dict):
            for key in ("output_path", "output_image", "out", "output"):
                produced = str(args_obj.get(key) or "").strip()
                if produced and os.path.isfile(produced):
                    return produced
        files = data.get("files") or []
        if isinstance(files, list):
            for item in files:
                p = str(item or "").strip()
                if p and os.path.isfile(p) and _attachment_kind_from_path(p) == "image":
                    return p
        return ""

    def _assistant_output_dirs_for_track(self, track: Dict[str, Any]) -> List[str]:
        """Fallback output folders for assistant-created image previews.

        Some queue adapters finish correctly and update the media player, but the
        done-job JSON may not contain a path shape the chat tracker recognizes.
        In that case, scan the expected output folder for a new image created
        after this assistant request was queued.
        """
        model_id = str(track.get("model_id") or "").strip().lower()
        mode = str(track.get("mode") or "").strip().lower()
        dirs = []
        if mode == "edit":
            dirs.append(self._assistant_output_dir("edit"))
        elif model_id == "ace_step_15":
            dirs.append(self._assistant_output_dir("audio"))
        elif model_id == "ltx23":
            dirs.append(self._assistant_output_dir("video"))
        else:
            dirs.append(self._assistant_output_dir("image"))
        # Prefer known output folders first. Include older/common variants because
        # some helpers/queue adapters ignore the registry output_dir and write to
        # their own historical output folder.
        if model_id == "zimage_gguf":
            dirs.extend([
                os.path.join(self.fv_root, "output", "photo", "txt2img"),
                os.path.join(self.fv_root, "output", "txt2img"),
                os.path.join(self.fv_root, "output", "images", "txt2img"),
                os.path.join(self.fv_root, "output", "photo"),
                os.path.join(self.fv_root, "output", "images"),
            ])
        elif model_id == "lens":
            dirs.extend([
                os.path.join(self.fv_root, "output", "lens_turbo_u4"),
                os.path.join(self.fv_root, "output", "images", "lens_turbo_u4"),
                os.path.join(self.fv_root, "output", "images"),
            ])
        elif model_id == "flux_klein":
            dirs.extend([
                os.path.join(self.fv_root, "output", "edits", "flux_klein"),
                os.path.join(self.fv_root, "output", "klein4b_gguf"),
            ])
        elif model_id == "chroma":
            dirs.extend([
                os.path.join(self.fv_root, "output", "images", "chroma"),
                os.path.join(self.fv_root, "output", "chroma"),
            ])
        elif model_id == "hidream":
            dirs.extend([
                os.path.join(self.fv_root, "output", "hidream"),
                os.path.join(self.fv_root, "output", "images", "hidream"),
                os.path.join(self.fv_root, "models", "hidream_bf16", "results"),
                os.path.join(self.fv_root, "models", "hidream", "results"),
            ])
        elif model_id == "seedvr2":
            dirs.extend([
                os.path.join(self.fv_root, "output", "photo"),
                os.path.join(self.fv_root, "output", "upscaled"),
            ])
        elif model_id == "ace_step_15":
            dirs.extend([
                os.path.join(self.fv_root, "output", "audio", "ace15"),
                os.path.join(self.fv_root, "output", "ace_step_15"),
                os.path.join(self.fv_root, "output", "audio"),
            ])
        elif model_id == "ltx23":
            dirs.extend([
                os.path.join(self.fv_root, "output", "video", "ltx23", "chat"),
                os.path.join(self.fv_root, "output", "video", "ltx23"),
                os.path.join(self.fv_root, "output", "ltx_ui"),
                os.path.join(self.fv_root, "output", "video"),
            ])

        # Keep this broad as final fallback. This is what prevents a permanent
        # spinner when the queue finished and the media player sees the result,
        # but the done-job JSON did not contain a path the chat could parse.
        dirs.append(os.path.join(self.fv_root, "output"))

        seen = set()
        clean = []
        for d in dirs:
            try:
                nd = os.path.normcase(os.path.abspath(d))
            except Exception:
                nd = d.lower()
            if nd not in seen and os.path.isdir(d):
                seen.add(nd)
                clean.append(d)
        return clean

    def _scan_output_images_for_track(self, track: Dict[str, Any]) -> str:
        queued_at = self._parse_timestamp_seconds(track.get("queued_at"), 0.0)
        # Do not accept already-finished images from an older request. The old
        # broad grace window could instantly attach the previous edit result while
        # the new queue job had barely started.
        min_time = max(0.0, queued_at + 0.25)
        try:
            age = time.time() - float(queued_at or 0.0)
        except Exception:
            age = 999.0
        # Give the worker a few seconds before scanning folders by timestamp.
        # Expected output paths are checked before this function, so known paths
        # can still resolve immediately when they really exist.
        if age < 4.0:
            return ""
        used_paths = self._assistant_used_image_paths(str(track.get("id") or ""))
        best_path = ""
        best_mtime = -1.0
        image_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        model_id = str(track.get("model_id") or "").strip().lower()

        def _name_score(fn: str) -> int:
            low = fn.lower()
            if model_id == "zimage_gguf" and (low.startswith("z_img_") or "zimage" in low or "z-image" in low):
                return 20
            if model_id == "flux_klein" and ("flux_klein" in low or "klein" in low):
                return 20
            if model_id == "lens" and "lens" in low:
                return 20
            if model_id == "chroma" and "chroma" in low:
                return 20
            if model_id == "hidream" and "hidream" in low:
                return 20
            return 0

        for folder in self._assistant_output_dirs_for_track(track):
            try:
                for root, _dirs, files in os.walk(folder):
                    for fn in files:
                        if Path(fn).suffix.lower() not in image_exts:
                            continue
                        path = os.path.join(root, fn)
                        try:
                            mt = os.path.getmtime(path)
                            if mt < min_time:
                                continue
                            try:
                                norm = os.path.normcase(os.path.abspath(path))
                            except Exception:
                                norm = path.lower()
                            if norm in used_paths:
                                continue
                            score = (mt, _name_score(fn))
                            best_score = (best_mtime, _name_score(os.path.basename(best_path))) if best_path else (-1.0, -1)
                            if score >= best_score:
                                best_path = path
                                best_mtime = mt
                        except Exception:
                            pass
            except Exception:
                pass
        return best_path

    def _audio_exts_for_assistant(self) -> set:
        return {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

    def _extract_job_audio_path(self, data: Dict[str, Any]) -> str:
        if not isinstance(data, dict):
            return ""
        keys = ("produced", "output", "out_path", "output_path", "result_path", "audio_path", "music_path", "outfile", "out_file")
        for key in keys:
            produced = str(data.get(key) or "").strip()
            if produced and os.path.isfile(produced) and Path(produced).suffix.lower() in self._audio_exts_for_assistant():
                return produced
        args_obj = data.get("args")
        if isinstance(args_obj, dict):
            for key in keys:
                produced = str(args_obj.get(key) or "").strip()
                if produced and os.path.isfile(produced) and Path(produced).suffix.lower() in self._audio_exts_for_assistant():
                    return produced
        files = data.get("files") or []
        if isinstance(files, list):
            for item in files:
                p = str(item or "").strip()
                if p and os.path.isfile(p) and Path(p).suffix.lower() in self._audio_exts_for_assistant():
                    return p
        return ""

    def _video_exts_for_assistant(self) -> set:
        return {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}

    def _extract_job_video_path(self, data: Dict[str, Any]) -> str:
        if not isinstance(data, dict):
            return ""
        keys = ("produced", "output", "out_path", "output_path", "result_path", "video_path", "outfile")
        for key in keys:
            produced = str(data.get(key) or "").strip()
            if produced and os.path.isfile(produced) and Path(produced).suffix.lower() in self._video_exts_for_assistant():
                return produced
        args_obj = data.get("args")
        if isinstance(args_obj, dict):
            for key in keys:
                produced = str(args_obj.get(key) or "").strip()
                if produced and os.path.isfile(produced) and Path(produced).suffix.lower() in self._video_exts_for_assistant():
                    return produced
        files = data.get("files") or []
        if isinstance(files, list):
            for item in files:
                p = str(item or "").strip()
                if p and os.path.isfile(p) and Path(p).suffix.lower() in self._video_exts_for_assistant():
                    return p
        return ""

    def _scan_output_video_for_track(self, track: Dict[str, Any]) -> str:
        queued_at = self._parse_timestamp_seconds(track.get("queued_at"), 0.0)
        min_time = max(0.0, queued_at + 0.25)
        try:
            age = time.time() - float(queued_at or 0.0)
        except Exception:
            age = 999.0
        if age < 4.0:
            return ""
        expected = str(track.get("expected_output_path") or "").strip()
        if expected and os.path.isfile(expected) and Path(expected).suffix.lower() in self._video_exts_for_assistant():
            return expected
        best_path = ""
        best_mtime = -1.0
        model_id = str(track.get("model_id") or "").strip().lower()
        def _name_score(fn: str) -> int:
            low = fn.lower()
            score = 0
            if model_id == "ltx23" and ("ltx" in low or "glued" in low or "seed" in low):
                score += 15
            return score
        for folder in self._assistant_output_dirs_for_track(track):
            try:
                for root, _dirs, files in os.walk(folder):
                    for fn in files:
                        if Path(fn).suffix.lower() not in self._video_exts_for_assistant():
                            continue
                        path = os.path.join(root, fn)
                        try:
                            mt = os.path.getmtime(path)
                            if mt < min_time:
                                continue
                            score = (mt, _name_score(fn))
                            best_score = (best_mtime, _name_score(os.path.basename(best_path))) if best_path else (-1.0, -1)
                            if score >= best_score:
                                best_path = path
                                best_mtime = mt
                        except Exception:
                            pass
            except Exception:
                pass
        return best_path

    def _scan_output_audio_for_track(self, track: Dict[str, Any]) -> str:
        queued_at = self._parse_timestamp_seconds(track.get("queued_at"), 0.0)
        min_time = max(0.0, queued_at + 0.25)
        try:
            age = time.time() - float(queued_at or 0.0)
        except Exception:
            age = 999.0
        if age < 4.0:
            return ""
        expected = str(track.get("expected_output_path") or "").strip()
        if expected and os.path.isfile(expected) and Path(expected).suffix.lower() in self._audio_exts_for_assistant():
            return expected
        best_path = ""
        best_mtime = -1.0
        title_hint = str(track.get("title_hint") or "").strip().lower()
        sub_hint = str(track.get("subgenre") or "").strip().lower()

        def _name_score(fn: str) -> int:
            low = fn.lower()
            score = 0
            if "ace" in low or "acestep" in low or "ace_step" in low:
                score += 10
            if title_hint and title_hint in low:
                score += 25
            if sub_hint and sub_hint.replace(" ", "_") in low:
                score += 8
            return score

        for folder in self._assistant_output_dirs_for_track(track):
            try:
                for root, _dirs, files in os.walk(folder):
                    for fn in files:
                        if Path(fn).suffix.lower() not in self._audio_exts_for_assistant():
                            continue
                        path = os.path.join(root, fn)
                        try:
                            mt = os.path.getmtime(path)
                            if mt < min_time:
                                continue
                            score = (mt, _name_score(fn))
                            best_score = (best_mtime, _name_score(os.path.basename(best_path))) if best_path else (-1.0, -1)
                            if score >= best_score:
                                best_path = path
                                best_mtime = mt
                        except Exception:
                            pass
            except Exception:
                pass
        return best_path

    def _parse_timestamp_seconds(self, value, default: float = 0.0) -> float:
        """Best-effort timestamp parser for assistant/queue matching."""
        try:
            if isinstance(value, (int, float)):
                return float(value)
            s = str(value or "").strip()
            if not s:
                return float(default)
            try:
                return float(s)
            except Exception:
                pass
            # Queue JSON usually uses either ISO format or "YYYY-MM-DD HH:MM:SS".
            try:
                return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
            except Exception:
                pass
            try:
                return datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S").timestamp()
            except Exception:
                return float(default)
        except Exception:
            return float(default)

    def _assistant_used_image_paths(self, except_track_id: str = "") -> set:
        used = set()
        except_track_id = str(except_track_id or "")
        for tr in getattr(self, "_assistant_jobs", []) or []:
            if except_track_id and str(tr.get("id") or "") == except_track_id:
                continue
            p = str(tr.get("image_path") or "").strip()
            if p:
                try:
                    used.add(os.path.normcase(os.path.abspath(p)))
                except Exception:
                    used.add(p.lower())
        return used

    def _job_matches_assistant_track(self, data: Dict[str, Any], track: Dict[str, Any]) -> bool:
        qid=str(track.get("queue_id") or "")
        if qid:
            token=Path(qid).stem.split("_",1)[0]
            return str(data.get("id") or "")==token or str(data.get("id") or "")==qid
        prompt_norm = self._normalize_prompt_for_match(str(track.get("prompt") or ""))
        if not prompt_norm:
            return False
        job_prompt = self._extract_job_prompt_for_match(data)
        if prompt_norm not in job_prompt and job_prompt not in prompt_norm:
            return False
        model_id = str(track.get("model_id") or "").strip().lower()
        args = data.get("args") if isinstance(data.get("args"), dict) else {}
        blob = " ".join([
            str(data.get("engine") or ""),
            str(data.get("backend") or ""),
            str(data.get("type") or ""),
            str(data.get("model") or ""),
            str(args.get("engine") or ""),
        ]).lower()
        if model_id == "lens":
            return "lens" in blob
        if model_id == "zimage_gguf":
            return ("zimage_gguf" in blob) or ("z-image" in blob) or ("txt2img" in blob)
        if model_id == "seedvr2":
            return ("seedvr2" in blob) or ("seedvr" in blob) or ("external_cmd" in blob) or ("upscale" in blob)
        if model_id == "ace_step_15":
            return ("ace_step_15" in blob) or ("ace-step" in blob) or ("acestep" in blob) or ("music" in blob)
        if model_id == "ltx23":
            return ("ltx23" in blob) or ("ltx" in blob) or ("tools_ffmpeg" in blob)
        return True

    def _scan_done_jobs_for_track(self, track: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        done_dir = os.path.join(self.fv_root, "jobs", "done")
        if not os.path.isdir(done_dir):
            return None

        # Critical: do not let a new request reuse an older completed job.
        # The previous version matched only by prompt/model, so after the first
        # generated image it could immediately pick the same old done JSON again.
        queued_at = self._parse_timestamp_seconds(track.get("queued_at"), 0.0)
        try:
            age = time.time() - float(queued_at or 0.0)
        except Exception:
            age = 999.0
        # Do not scan done JSON immediately. Some workers touch/move old done
        # files, and prompt/model matching alone can pick the previous result.
        if age < 4.0 and not track.get("queue_id"):
            return None
        min_time = 0.0 if track.get("queue_id") else max(0.0, queued_at + 0.25)
        used_paths = self._assistant_used_image_paths(str(track.get("id") or ""))

        best = None
        best_mtime = -1.0
        for fn in os.listdir(done_dir):
            if not fn.lower().endswith(".json"):
                continue
            path = os.path.join(done_dir, fn)
            try:
                mt = os.path.getmtime(path)
                if mt < min_time:
                    continue

                data = _load_json(path, None)
                if not isinstance(data, dict):
                    continue

                # Prefer queue timestamps too when available.
                finished_ts = self._parse_timestamp_seconds(data.get("finished_at") or data.get("updated_at") or data.get("created_at"), mt)
                if finished_ts < min_time:
                    continue

                if not self._job_matches_assistant_track(data, track):
                    continue

                image_path = self._extract_job_image_path(data)
                if image_path:
                    try:
                        norm_img = os.path.normcase(os.path.abspath(image_path))
                    except Exception:
                        norm_img = image_path.lower()
                    if norm_img in used_paths:
                        continue

                if mt >= best_mtime:
                    best = data
                    best_mtime = mt
            except Exception:
                pass
        return best

    def _find_session_message(self, session_id: str, message_id: str) -> Tuple[Optional[ChatSession], Optional[Dict[str, Any]]]:
        s = self._find_session(session_id)
        if not s:
            return None, None
        for m in s.messages:
            if str(m.get("id") or "") == str(message_id or ""):
                return s, m
        return s, None

    def _update_session_message(self, session_id: str, message_id: str, **fields) -> bool:
        s, msg = self._find_session_message(session_id, message_id)
        if not s or not msg:
            return False
        msg.update(fields)
        s.updated_at = datetime.now().isoformat(timespec="seconds")
        if self.current_session_id == session_id:
            self.chat_view.update_message(message_id, text=fields.get("content"), thinking=fields.get("thinking"), attachments=fields.get("attachments"), loading=fields.get("loading"))
        self._queue_save()
        return True

    def _append_assistant_progress_message(self, text: str, attachments: Optional[List[Dict]] = None, loading: bool = True) -> str:
        s = self._current_session()
        if not s:
            return ""
        now = datetime.now().isoformat(timespec="seconds")
        mid = str(uuid.uuid4())
        msg = {
            "id": mid,
            "role": "assistant",
            "content": str(text or "").strip(),
            "thinking": "",
            "attachments": list(attachments or []),
            "timestamp": now,
            "loading": bool(loading),
        }
        s.messages.append(msg)
        s.updated_at = now
        self.chat_view.add_message("assistant", msg["content"], "", attachments=msg["attachments"], message_id=mid, loading=bool(loading))
        self._queue_save()
        return mid

    def _track_assistant_image_job(self, route) -> None:
        s = self._current_session()
        if not s:
            return
        prompt = str(getattr(route, "prompt", "") or "").strip()
        model_id = str(getattr(route, "model", "") or "").strip()
        model_label = str(getattr(route, "model_label", model_id) or model_id).strip()
        width = int(getattr(route, "width", 0) or 0)
        height = int(getattr(route, "height", 0) or 0)
        # Use the chat-side queue time as the matching boundary, so old done jobs
        # cannot be picked for a brand-new request.
        queued_at = time.time()
        route_mode = str(getattr(route, "mode", "") or "")
        if route_mode == "video":
            progress_text = "Hang on, creating the requested video with " + model_label
        elif route_mode == "edit":
            progress_text = "Hang on, editing the image"
        else:
            progress_text = "Hang on, creating the requested image"
        msg_id = self._append_assistant_progress_message(progress_text, loading=True)
        if not msg_id:
            return
        self._assistant_jobs.append({
            "id": str(uuid.uuid4()),
            "session_id": s.id,
            "message_id": msg_id,
            "prompt": prompt,
            "prompt_norm": self._normalize_prompt_for_match(prompt),
            "model_id": model_id,
            "model_label": model_label,
            "width": width,
            "height": height,
            "queued_at": queued_at,
            "status": "queued",
            "mode": str(getattr(route, "mode", "") or "create"),
            "input_images": list(getattr(route, "input_images", ()) or ()),
            "expected_output_path": str(getattr(route, "output_path", "") or ""),
            "queue_id": str(getattr(route,"queue_id","") or ""),
            "expected_output_dir": str(getattr(route,"output_dir","") or ""),
            "output_prefix": str(getattr(route,"output_prefix","") or ""),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        })
        self._save_assistant_jobs()
        self._apply_send_button_guard()

    def _track_seedvr2_upscale_job(self, source_path: str, model_name: str, resolution: int, output_path: str, source_kind: str = "image") -> None:
        s = self._current_session()
        if not s:
            return
        queued_at = time.time()
        is_video_src = str(source_kind or "image").lower() == "video"
        msg_id = self._append_assistant_progress_message("Hang on, upscaling the video" if is_video_src else "Hang on, upscaling the image", loading=True)
        if not msg_id:
            return
        prompt = f"Upscale ×{int(resolution)}" if int(resolution)<=4 else f"Upscale to {int(resolution)}p"
        self._assistant_jobs.append({
            "id": str(uuid.uuid4()),
            "session_id": s.id,
            "message_id": msg_id,
            "prompt": prompt,
            "prompt_norm": self._normalize_prompt_for_match(prompt),
            "model_id": "seedvr2",
            "model_label": str(model_name or "SeedVR2"),
            "width": 0,
            "height": 0,
            "queued_at": queued_at,
            "status": "queued",
            "mode": "video" if is_video_src else "upscale",
            "input_images": [] if is_video_src else [str(source_path or "")],
            "input_videos": [str(source_path or "")] if is_video_src else [],
            "expected_output_path": str(output_path or ""),
            "resolution": int(resolution or 0),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        })
        self._save_assistant_jobs()
        self._apply_send_button_guard()

    def _track_ace15_music_job(self, title_hint: str, genre: str, subgenre: str, duration: float, cfg_path: str, out_dir: str, media_state=None) -> None:
        s = self._current_session()
        if not s:
            return
        queued_at = time.time()
        msg_id = self._append_assistant_progress_message("Hang on, creating the requested music", loading=True)
        if not msg_id:
            return
        title_hint = self._ace15_sanitize_filename_part(title_hint or "")
        prompt = f"Ace Step music: {genre} / {subgenre}".strip()
        self._assistant_jobs.append({
            "id": str(uuid.uuid4()),
            "session_id": s.id,
            "message_id": msg_id,
            "prompt": prompt,
            "prompt_norm": self._normalize_prompt_for_match(prompt),
            "model_id": "ace_step_15",
            "model_label": "Ace-Step 1.5",
            "width": 0,
            "height": 0,
            "queued_at": queued_at,
            "status": "queued",
            "mode": "music",
            "genre": str(genre or ""),
            "subgenre": str(subgenre or ""),
            "duration": float(duration or 0.0),
            "title_hint": title_hint,
            "cfg_path": str(cfg_path or ""),
            "expected_output_path": "",
            "expected_output_dir": str(out_dir or ""),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        })
        if media_state and media_state.get("music_engine") not in (None,"ace_step_15"):
            from helpers.assistant_media_backends import LABELS
            engine=media_state["music_engine"]
            track=self._assistant_jobs[-1]
            track.update(model_id=engine,model_label=LABELS[engine],queue_id=media_state.get("_media_queue_id",""),expected_output_path=media_state.get("_media_expected",""),prompt=media_state.get("_media_caption",""),prompt_norm=self._normalize_prompt_for_match(media_state.get("_media_caption","")))
        self._save_assistant_jobs()
        self._apply_send_button_guard()

    def _poll_assistant_jobs(self):
        if not getattr(self, "_assistant_jobs", None):
            return
        changed = False
        keep = []
        running_queue_jobs = self._running_queue_job_files()
        for track in self._assistant_jobs:
            status_now = str(track.get("status") or "").lower()
            if status_now == "done":
                keep.append(track)
                continue
            if status_now == "stale":
                model_label = str(track.get("model_label") or "Image model")
                mode_now = str(track.get("mode") or "")
                if mode_now == "edit":
                    unknown_text = f"Image edit status is unknown for {model_label}. The job may have finished, but the chat could not find the output image."
                elif mode_now == "upscale":
                    unknown_text = f"Image upscale status is unknown for {model_label}. The job may have finished, but the chat could not find the output image."
                else:
                    unknown_text = f"Image creation status is unknown for {model_label}. The job may have finished, but the chat could not find the output image."
                self._update_session_message(
                    str(track.get("session_id") or ""),
                    str(track.get("message_id") or ""),
                    content=unknown_text,
                    attachments=[],
                    loading=False,
                )
                try:
                    self._set_status("Ready", "ready")
                except Exception:
                    pass
                track["status"] = "done"
                changed = True
                keep.append(track)
                continue
            mode_now = str(track.get("mode") or "")
            expected_path = str(track.get("expected_output_path") or "").strip()
            done_job = self._scan_done_jobs_for_track(track)
            qid=str(track.get("queue_id") or "")
            if qid and not done_job:
                token=Path(qid).stem.split("_",1)[0]
                active=any(any(f.name.startswith(token+"_") or f.stem==token for f in (Path(self.fv_root)/"jobs"/stage).glob("*.json")) for stage in ("pending","running"))
                if active:
                    keep.append(track)
                    continue

            audio_path = ""
            image_path = ""
            video_path = ""
            if mode_now == "music":
                audio_path = expected_path if expected_path and os.path.isfile(expected_path) and Path(expected_path).suffix.lower() in self._audio_exts_for_assistant() else ""
                if not audio_path:
                    audio_path = self._extract_job_audio_path(done_job) if done_job else ""
                if not audio_path and not qid:
                    audio_path = self._scan_output_audio_for_track(track)
            elif mode_now == "video":
                video_path = expected_path if expected_path and os.path.isfile(expected_path) and Path(expected_path).suffix.lower() in self._video_exts_for_assistant() else ""
                if not video_path:
                    video_path = self._extract_job_video_path(done_job) if done_job else ""
                if not video_path and not qid:
                    video_path = self._scan_output_video_for_track(track)
            else:
                image_path = expected_path if expected_path and os.path.isfile(expected_path) else ""
                if not image_path:
                    image_path = self._extract_job_image_path(done_job) if done_job else ""
                if not image_path and done_job and track.get("output_prefix"):
                    folder=Path(track.get("expected_output_dir") or "")
                    hits=list(folder.glob(track["output_prefix"]+"_*.png"))
                    if len(hits)==1: image_path=str(hits[0])
                if not image_path and not qid:
                    image_path = self._scan_output_images_for_track(track)

            model_label = str(track.get("model_label") or "FrameVision model")
            prompt = str(track.get("prompt") or "").strip()

            # Safer queue-state rule:
            # If FrameVision still has a real job file in jobs/running (>1.5 KB),
            # a generation is still running and the chat must keep waiting. This
            # avoids accepting half-written video/audio/image outputs too early.
            if running_queue_jobs and not done_job:
                keep.append(track)
                continue

            if not done_job and not image_path and not audio_path and not video_path:
                # When a queued job was cancelled/removed, the chat-side tracker can
                # otherwise wait forever. After a small startup grace period, no real
                # running job file means the worker is not processing it anymore.
                queued_at = self._parse_timestamp_seconds(track.get("queued_at") or track.get("created_at"), time.time())
                try:
                    age = time.time() - float(queued_at or 0.0)
                except Exception:
                    age = 999.0
                if age >= 10.0:
                    if mode_now == "music":
                        stopped_text = f"Music job for {model_label} is no longer running. It may have been cancelled, removed, or finished without returning an audio file."
                    elif mode_now == "video":
                        stopped_text = f"Video job for {model_label} is no longer running. It may have been cancelled, removed, or finished without returning a video file."
                    elif mode_now == "upscale":
                        stopped_text = f"Image upscale job for {model_label} is no longer running. It may have been cancelled, removed, or finished without returning an image file."
                    elif mode_now == "edit":
                        stopped_text = f"Image edit job for {model_label} is no longer running. It may have been cancelled, removed, or finished without returning an image file."
                    else:
                        stopped_text = f"Image creation job for {model_label} is no longer running. It may have been cancelled, removed, or finished without returning an image file."
                    self._update_session_message(
                        str(track.get("session_id") or ""),
                        str(track.get("message_id") or ""),
                        content=stopped_text,
                        attachments=[],
                        loading=False,
                    )
                    try:
                        self._set_status("Ready", "ready")
                    except Exception:
                        pass
                    track["status"] = "done"
                    track["finished_at"] = datetime.now().isoformat(timespec="seconds")
                    changed = True
                    keep.append(track)
                    continue

                keep.append(track)
                continue

            if audio_path:
                attachments = [_make_attachment_entry(audio_path)]
                genre = str(track.get("genre") or "").strip()
                sub = str(track.get("subgenre") or "").strip()
                dur = float(track.get("duration") or 0.0)
                dur_txt = f" ({int(round(dur))}s requested)" if dur > 0 and track.get("model_id")!="yue2" else ""
                style_txt = f"{genre} / {sub}" if genre and sub else (sub or genre or "music")
                text_done = f"Created music with {model_label}: {style_txt}{dur_txt}."
                self._update_session_message(str(track.get("session_id") or ""), str(track.get("message_id") or ""), content=text_done, attachments=attachments, loading=False)
                try:
                    self._set_status("Ready", "ready")
                except Exception:
                    pass
            elif video_path:
                attachments = [_make_attachment_entry(video_path)]
                text_done = f"Created video with {model_label}: {prompt}" if prompt else f"Created video with {model_label}."
                self._update_session_message(str(track.get("session_id") or ""), str(track.get("message_id") or ""), content=text_done, attachments=attachments, loading=False)
                try:
                    self._set_status("Ready", "ready")
                except Exception:
                    pass
            elif image_path:
                attachments = [_make_attachment_entry(image_path)]
                if mode_now == "edit":
                    text_done = f"Edited image with {model_label}: {prompt}" if prompt else f"Edited image with {model_label}."
                elif mode_now == "upscale":
                    res = int(track.get("resolution") or 0)
                    src_name = os.path.basename(str((track.get("input_images") or [""])[0] or ""))
                    res_label=f"×{res}" if res<=4 else f"{res}p"
                    if res > 0 and src_name:
                        text_done = f"Upscaled image with {model_label} to {res_label}: {src_name}"
                    elif res > 0:
                        text_done = f"Upscaled image with {model_label} to {res_label}."
                    else:
                        text_done = f"Upscaled image with {model_label}."
                else:
                    text_done = f"Created image with {model_label}: {prompt}" if prompt else f"Created image with {model_label}."
                self._update_session_message(str(track.get("session_id") or ""), str(track.get("message_id") or ""), content=text_done, attachments=attachments, loading=False)
                try:
                    self._set_status("Ready", "ready")
                except Exception:
                    pass
            else:
                stage = str((done_job or {}).get("stage") or "").strip()
                if mode_now == "music":
                    fail_text = f"Music creation did not produce an audio file for {model_label}." + (f"\n\nStage: {stage}" if stage else "")
                elif mode_now == "video":
                    fail_text = f"Video creation did not produce a video file for {model_label}." + (f"\n\nStage: {stage}" if stage else "")
                elif mode_now == "upscale":
                    fail_text = f"Image upscale did not produce an image for {model_label}." + (f"\n\nStage: {stage}" if stage else "")
                else:
                    fail_text = f"Image creation did not produce an image for {model_label}." + (f"\n\nStage: {stage}" if stage else "")
                self._update_session_message(str(track.get("session_id") or ""), str(track.get("message_id") or ""), content=fail_text, attachments=[], loading=False)
                try:
                    self._set_status("Ready", "ready")
                except Exception:
                    pass
            track["status"] = "done"
            track["finished_at"] = datetime.now().isoformat(timespec="seconds")
            track["image_path"] = image_path
            track["audio_path"] = audio_path
            track["video_path"] = video_path
            changed = True
            keep.append(track)
        self._assistant_jobs = keep[-100:]
        if changed:
            self._save_assistant_jobs()
        self._apply_send_button_guard()

    # ---------- session management ----------
    def _maybe_reset_template_after_model_change(self) -> bool:
        current_model = self.current_model_path()
        previous_model = self._last_ui_model_path
        if current_model == previous_model:
            return False
        self._last_ui_model_path = current_model
        if not current_model:
            return False

        tk, tv = self.current_template_choice()
        if tk != "builtin" or not tv:
            return False

        guessed_kind, guessed_value = _guess_template_from_model_path(current_model)
        if guessed_kind != "builtin" or not guessed_value:
            return False
        if tv == guessed_value:
            return False

        self.settings_dialog.select_template("auto", "")
        self._set_status(f"Switched template to Auto for this model ({guessed_value}).", "idle")
        return True

    def _settings_changed(self):
        if self._syncing_model_selectors or self._loading_session_state:
            return
        self._maybe_reset_template_after_model_change()
        self._apply_settings_to_current_session()
        self._apply_style()
        self._rebuild_quick_model_combo()
        self._update_header()
        self._queue_save()

    def _load_sessions(self):
        self.sessions = []
        if os.path.isdir(self.chat_dir):
            for fn in os.listdir(self.chat_dir):
                if not fn.lower().endswith(".json"):
                    continue
                data = _load_json(os.path.join(self.chat_dir, fn), None)
                if not isinstance(data, dict):
                    continue
                try:
                    self.sessions.append(ChatSession(
                        id=str(data.get("id", os.path.splitext(fn)[0])),
                        title=str(data.get("title", "Chat")),
                        created_at=str(data.get("created_at", "")),
                        updated_at=str(data.get("updated_at", "")),
                        model_path=str(data.get("model_path", "")),
                        template_kind=str(data.get("template_kind", "auto")),
                        template_value=str(data.get("template_value", "")),
                        system_prompt=str(data.get("system_prompt", "")),
                        messages=list(data.get("messages", [])),
                        persona_file=str(data.get("persona_file") or ""),
                    ))
                    if self.sessions[-1].persona_file == "*" or self._session_is_pinned_chat(self.sessions[-1]):
                        self.sessions[-1].persona_file = ""
                except Exception:
                    pass
        self.sessions.sort(key=lambda s: s.updated_at or "", reverse=True)
        self._refresh_chat_list()

    def _refresh_chat_list(self):
        filter_text = self.ed_search.text().strip().lower()
        self.lst_chats.blockSignals(True)
        self.lst_chats.clear()
        for s in self.sessions:
            if filter_text and filter_text not in s.title.lower():
                continue
            item = QtWidgets.QListWidgetItem(s.title)
            if s.persona_file:
                item.setToolTip(f"{s.title}\nPersona: {self._persona_label(s.persona_file)}")
            else:
                item.setToolTip(s.title)
            item.setData(QtCore.Qt.UserRole, s.id)
            self.lst_chats.addItem(item)
        self.lst_chats.blockSignals(False)

    def _apply_chat_filter(self):
        self._refresh_chat_list()

    def _find_session(self, session_id: str) -> Optional[ChatSession]:
        for s in self.sessions:
            if s.id == session_id:
                return s
        return None

    def _current_session(self) -> Optional[ChatSession]:
        return self._find_session(self.current_session_id) if self.current_session_id else None

    def _session_is_pinned_chat(self, session: Optional[ChatSession]) -> bool:
        """Return True for fresh chats created from a pinned reusable template.

        Pinned chats keep their template in ChatSession.system_prompt so the LLM can
        use it internally. The normal Settings > System prompt editor should not show
        or overwrite that private template, otherwise it looks like the pinned prompt
        became the global/default prompt.
        """
        if not session:
            return False
        for msg in list(getattr(session, "messages", []) or [])[:3]:
            if not isinstance(msg, dict):
                continue
            if str(msg.get("role") or "") == "info" and str(msg.get("content") or "").lstrip().startswith("Pinned Chat:"):
                return True
        return False

    def _reset_transient_agent_workflows(self) -> None:
        """Clear conversational wizard/agent state when starting a fresh chat.

        These states are intentionally not persisted as part of a ChatSession. If
        they survive a New Chat action, the next message in the new conversation
        is incorrectly treated as an answer to the previous chat's wizard.
        Running/queued FrameVision jobs are not touched here.
        """
        self._pending_planner_agent_request = None
        self._pending_music_clip_agent_request = None
        self._pending_model_manager_request = None
        self._set_pending_ace15_music_state(None)
        self._set_pending_seedvr2_state(None)
        self._planner_skill_waiting_for_server = False

        # If a private Planner enhancement call is still finishing, let the
        # worker finish naturally but discard its result: callbacks already
        # require an active pending Planner state before writing anything.

        # The older FrameVision assistant router keeps its own wizard state.
        # Use a public reset/cancel hook when available; otherwise only remove
        # the pending conversational intent instead of replacing the whole
        # router object or touching its configuration.
        router = getattr(self, "_fv_assistant_router", None)
        if router is not None:
            reset_done = False
            for name in ("reset", "reset_state", "cancel_pending", "cancel"):
                fn = getattr(router, name, None)
                if callable(fn):
                    try:
                        fn()
                        reset_done = True
                        break
                    except TypeError:
                        pass
                    except Exception:
                        break
            if not reset_done:
                try:
                    state = getattr(router, "state", None)
                    if isinstance(state, dict):
                        for key in list(state.keys()):
                            if key == "pending_intent" or key.startswith("pending_"):
                                state.pop(key, None)
                except Exception:
                    pass

    def _persona_files(self):
        root = _persona_dir(self.fv_root)
        return {Path(os.path.relpath(p, root)).as_posix(): p for p in _iter_memory_files(root)}

    @staticmethod
    def _persona_label(key):
        if not key:
            return "None"
        return os.path.splitext(key)[0]

    @staticmethod
    def _normalize_persona_voice(value):
        if not isinstance(value, dict):
            return None
        try:
            primary = value["nano_voice"]
            secondary = value["nano_voice2"]
            blend = value["nano_blend"]
            mix = int(value["nano_mix"])
            speed = float(value["nano_speed"])
            if (not isinstance(primary, str) or not primary or
                    not isinstance(secondary, str) or not secondary or
                    not isinstance(blend, bool) or not math.isfinite(speed)):
                return None
            return {"nano_voice": primary, "nano_voice2": secondary,
                    "nano_blend": blend, "nano_mix": max(0, min(100, mix)),
                    "nano_speed": max(0.75, min(1.5, speed))}
        except (KeyError, ValueError, TypeError, OverflowError):
            return None

    def _save_persona_voice(self, checked=False):
        key = getattr(self._current_session(), "persona_file", "")
        if not key or key not in self._persona_files():
            return
        profile = self._normalize_persona_voice(self.settings_dialog.nano_voice_settings())
        if profile is None:
            QtWidgets.QMessageBox.warning(self, "Save this voice", "Select an available voice first.")
            return
        profiles = dict(self._persona_voice_profiles)
        profiles[key] = profile
        # Commit immediately through the existing settings file, not the persona
        # text itself (which is read into the LLM system prompt).
        try:
            data = _load_json(self.settings_path, {})
            if not isinstance(data, dict):
                data = {}
            data.update(self._default_nano_voice)
            data["persona_voices"] = profiles
            _save_json_atomic(self.settings_path, data)
        except (OSError, ValueError, TypeError) as exc:
            QtWidgets.QMessageBox.warning(self, "Save this voice", str(exc))
            return
        self._persona_voice_profiles = profiles
        self._missing_persona_voice = False
        self._persona_caption()
        self._queue_save()
        label = self._persona_label(key)
        self._set_status(f"Voice saved for {label}", "ready")
        button = self.settings_dialog.btn_save_persona_voice
        if button.isVisible():
            QtWidgets.QToolTip.showText(button.mapToGlobal(button.rect().bottomLeft()),
                                        f"Voice saved for {label}", button)

    def _apply_persona_voice(self, session, force=False):
        key = session.persona_file if session else ""
        sid = session.id if session else None
        old_key = self._persona_voice_scope
        if not force and old_key == key and self._persona_voice_session_id == sid:
            return
        if not old_key:
            self._default_nano_voice = self.settings_dialog.nano_voice_settings()
        self._persona_voice_scope = key
        self._persona_voice_session_id = sid
        if not key and not old_key:
            self._missing_persona_voice = False
            return
        profile = self._persona_voice_profiles.get(key, self._default_nano_voice)
        applied = self.settings_dialog.apply_nano_voice_settings(profile)
        self._missing_persona_voice = bool(key and key in self._persona_voice_profiles and not applied)
        if not applied:
            # Missing voice pack: return to the standard voice, retain saved
            # profile so it can be restored when the pack becomes available.
            self.settings_dialog.apply_nano_voice_settings(self._default_nano_voice)
            if self._missing_persona_voice:
                self._set_status("Saved persona voice unavailable", "error")

    def _voice_settings_for_session(self, session_id=""):
        # Background replies must not use a different newly-selected persona.
        if not session_id or session_id == self.current_session_id:
            profile = self.settings_dialog.nano_voice_settings()
        else:
            session = self._find_session(session_id)
            key = getattr(session, "persona_file", "")
            profile = self._persona_voice_profiles.get(key, self._default_nano_voice)
            primary = self.settings_dialog.cmb_nano_voice.findData(profile["nano_voice"])
            secondary = self.settings_dialog.cmb_nano_voice2.findData(profile["nano_voice2"])
            if primary < 0 or (profile["nano_blend"] and secondary < 0):
                profile = self._default_nano_voice
        return (_nano_voice_choice(profile["nano_voice"], profile["nano_blend"],
                                   profile["nano_voice2"], profile["nano_mix"]),
                profile["nano_speed"])

    def _persona_caption(self):
        key = getattr(self._current_session(), "persona_file", "")
        name = self._persona_label(key)
        if key and key not in self._persona_files():
            name = "Missing · " + name
        self.btn_persona.setText("Persona · " + (name if len(name) <= 23 else name[:21] + "…").replace("&", "&&"))
        self.btn_persona.setToolTip(name + "\nChoose a profile to resume its chat. New Chat keeps the selected profile.")
        button = self.settings_dialog.btn_save_persona_voice
        valid = bool(key and key in self._persona_files())
        button.setEnabled(valid)
        if not valid:
            button.setToolTip("Select a persona first.")
        elif self._missing_persona_voice:
            button.setToolTip(f"Saved voice unavailable for {name}. Save to replace it.")
        else:
            button.setToolTip(f"Save current voice, blend and speed for {name}." +
                              (" A voice is already saved." if key in self._persona_voice_profiles else ""))

    def _populate_personas(self):
        menu = self.persona_menu
        menu.clear()
        self._persona_caption()
        current = getattr(self._current_session(), "persona_file", "")
        files = self._persona_files()
        def option(key, label):
            action = menu.addAction(label.replace("&", "&&"))
            action.setCheckable(True)
            action.setChecked(key == current)
            action.triggered.connect(lambda checked=False, k=key: self._switch_persona(k))
        option("", "None · standard chat")
        if files:
            menu.addSeparator()
            for key in sorted(files, key=str.casefold):
                option(key, key)
        menu.addSeparator()
        save_voice = menu.addAction("Save this voice")
        save_voice.setEnabled(bool(current and current in files))
        save_voice.triggered.connect(self._save_persona_voice)
        menu.addSeparator()
        menu.addAction("Import profiles…").triggered.connect(self._import_personas)
        menu.addAction("Open personas folder").triggered.connect(self._open_persona_folder)
        menu.addAction("Open shared memory folder").triggered.connect(self._open_shared_memory)

    def _open_persona_folder(self):
        _ensure_memory_folders(self.fv_root)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(os.path.abspath(_persona_dir(self.fv_root))))

    def _open_shared_memory(self):
        _ensure_memory_folders(self.fv_root)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(os.path.abspath(_memory_llm_memory_dir(self.fv_root))))

    def _import_personas(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Import voice and chat profiles", "", "Profiles (*.txt *.md *.json)")
        if not paths:
            return
        _ensure_memory_folders(self.fv_root)
        root = Path(_persona_dir(self.fv_root))
        errors = []
        for source in paths:
            src = Path(source)
            dst = root / src.name
            try:
                if dst.exists() and dst.samefile(src):
                    continue
                if src.name.startswith(".") or src.suffix.lower() not in (".txt", ".md", ".json"):
                    raise ValueError("Choose a visible TXT, MD or JSON file.")
                with src.open("rb") as incoming, dst.open("xb") as outgoing:
                    try:
                        shutil.copyfileobj(incoming, outgoing)
                        outgoing.flush()
                    except Exception:
                        outgoing.close()
                        dst.unlink(missing_ok=True)
                        raise
            except FileExistsError:
                errors.append(src.name + " already exists. The original was kept.")
            except (ValueError, OSError) as exc:
                errors.append(str(exc))
        if errors:
            QtWidgets.QMessageBox.warning(self, "Skipped profiles", "\n".join(errors))
        self._persona_caption()
        QtCore.QTimer.singleShot(0, self.btn_persona.showMenu)

    def _switch_persona(self, key):
        current = self._current_session()
        if key and key not in self._persona_files():
            self._persona_caption()
            QtWidgets.QMessageBox.warning(self, "Profile missing", "Reopen the persona menu to refresh the file list.")
            return
        if current and current.persona_file == key and not self._session_is_pinned_chat(current):
            return
        if (self._active_generation_session_id or self.pending_generate_session_id
                or getattr(self, "_mag_task", None) or self._voice_activity_in_progress()
                or getattr(self, "_voice_capture", None) or getattr(self, "_stt_thread", None)
                or self.ed_prompt.toPlainText().strip() or self.pending_attachments):
            QtWidgets.QMessageBox.information(self, "Switch persona", "Finish or stop the active reply or recording and clear any unsent draft first.")
            return
        model = self.current_model_path()
        template = self.current_template_choice()
        candidates = [s for s in self.sessions if s.persona_file == key and s.model_path == model
                      and (s.template_kind, s.template_value) == tuple(template)
                      and not self._session_is_pinned_chat(s)]
        listening = self.btn_conversation.isChecked()
        if listening:
            self.btn_conversation.setChecked(False)
        self.ed_search.clear()
        self._memory_context_mode_for_next_generation = "auto"
        if candidates:
            self._reset_transient_agent_workflows()
            self._select_session(max(candidates, key=lambda s: s.updated_at).id)
        else:
            self._new_chat(persona=key)
        if listening:
            self.btn_conversation.setChecked(True)

    def _new_chat(self, checked=False, *, persona=None):
        # A new conversation must also mean a new Agent/wizard conversation.
        # Do this before selecting the new ChatSession so no old Planner, ACE,
        # model-manager, SeedVR2 or assistant-router question can leak into it.
        self._reset_transient_agent_workflows()
        s = ChatSession.create_default()
        s.model_path = self.current_model_path()
        tk, tv = self.current_template_choice()
        s.template_kind = tk
        s.template_value = tv
        # New chats should start clean (or with the explicit default), not inherit
        # whatever system prompt is visible for the currently selected normal/pinned chat.
        s.system_prompt = self._default_new_chat_system_prompt
        previous = self._current_session()
        if persona is not None:
            s.persona_file = persona
        elif previous:
            s.persona_file = previous.persona_file
        self.sessions.insert(0, s)
        self._refresh_chat_list()
        self._select_session(s.id)
        self._queue_save()

    def _delete_current_chat(self):
        s = self._current_session()
        if not s:
            return
        self._delete_chat_session(s)

    def _select_session(self, session_id: str):
        s = self._find_session(session_id)
        if not s:
            return
        try:
            self._show_chat_view()
        except Exception:
            pass
        self.current_session_id = s.id
        self._apply_persona_voice(s)
        self._persona_caption()
        self._load_session_into_ui(s)
        self._render_session(s)
        for i in range(self.lst_chats.count()):
            item = self.lst_chats.item(i)
            if item.data(QtCore.Qt.UserRole) == session_id:
                self.lst_chats.setCurrentRow(i)
                break
        self._update_header()
        self._queue_save()


    def _chat_list_context_menu(self, pos: QtCore.QPoint):
        item = self.lst_chats.itemAt(pos)
        if not item:
            return
        sid = str(item.data(QtCore.Qt.UserRole) or "")
        s = self._find_session(sid)
        if not s:
            return
        menu = QtWidgets.QMenu(self)
        act_pin = menu.addAction("Add to pinned chats")
        act_rename = menu.addAction("Rename chat")
        act_delete = menu.addAction("Delete chat")
        chosen = menu.exec(self.lst_chats.mapToGlobal(pos))
        if chosen == act_pin:
            self._add_session_to_pinned_chats(s)
        elif chosen == act_rename:
            self._rename_chat_session(s)
        elif chosen == act_delete:
            self._delete_chat_session(s)

    def _rename_chat_session(self, session: ChatSession):
        name, ok = QtWidgets.QInputDialog.getText(self, "Rename chat", "Chat name:", text=session.title or "Chat")
        if not ok:
            return
        name = str(name or "").strip()
        if not name:
            return
        session.title = name[:120]
        session.updated_at = datetime.now().isoformat(timespec="seconds")
        self._refresh_chat_list()
        self._update_header()
        self._queue_save()

    def _delete_chat_session(self, session: ChatSession):
        if QtWidgets.QMessageBox.question(self, "Delete chat", f"Delete '{session.title}'?") != QtWidgets.QMessageBox.Yes:
            return
        sid = session.id
        self._cleanup_voice_wavs_for_session(session)
        self.sessions = [x for x in self.sessions if x.id != sid]
        try:
            os.remove(os.path.join(self.chat_dir, f"{sid}.json"))
        except Exception:
            pass
        self._refresh_chat_list()
        if self.current_session_id == sid:
            if self.sessions:
                self._select_session(self.sessions[0].id)
            else:
                self._new_chat()
        self._queue_save()

    def _template_text_from_session(self, session: ChatSession) -> str:
        # The intended workflow is: start a new chat, paste/send the specialist
        # instruction, then pin that chat. Prefer the first user message because
        # it is normally the reusable "how to" instruction.
        for msg in list(session.messages or []):
            if str(msg.get("role") or "") == "user":
                txt = str(msg.get("content") or "").strip()
                if txt:
                    return txt
        if session.system_prompt and session.system_prompt.strip():
            return session.system_prompt.strip()
        for msg in list(session.messages or []):
            txt = str(msg.get("content") or "").strip()
            if txt:
                return txt
        return ""

    def _add_session_to_pinned_chats(self, session: ChatSession):
        template = self._template_text_from_session(session)
        if not template:
            QtWidgets.QMessageBox.information(self, "Add to pinned chats", "This chat does not contain a reusable instruction yet.")
            return
        now = datetime.now().isoformat(timespec="seconds")
        data = {
            "id": str(uuid.uuid4()),
            "name": (session.title or "Pinned Chat")[:120],
            "description": template[:240],
            "template": template,
            "tags": [],
            "agent_enabled": True,
            "source_chat_id": session.id,
            "source_chat_title": session.title,
            "created_at": now,
            "updated_at": now,
        }
        if not self._edit_pinned_chat_metadata_dialog(data, creating=True):
            return
        name = str(data.get("name") or "Pinned Chat")
        self._save_pinned_chat(data)
        self._load_pinned_chats()
        self._refresh_pinned_chats_view()
        self._set_status(f"Pinned chat saved: {name}", "ready")


    def _on_chat_row_changed(self, row: int):
        if row < 0 or row >= self.lst_chats.count():
            return
        sid = self.lst_chats.item(row).data(QtCore.Qt.UserRole)
        if sid and sid != self.current_session_id:
            self._select_session(sid)

    def _load_session_into_ui(self, s: ChatSession):
        self._loading_session_state = True
        try:
            self.settings_dialog.select_model_by_path(s.model_path)
            self.settings_dialog.select_template(s.template_kind, s.template_value)
            self._last_ui_model_path = self.current_model_path()
            is_pinned = self._session_is_pinned_chat(s)
            self.settings_dialog.ed_system.blockSignals(True)
            try:
                self.settings_dialog.ed_system.setReadOnly(bool(is_pinned))
                if is_pinned:
                    self.settings_dialog.ed_system.setPlainText("")
                    self.settings_dialog.ed_system.setPlaceholderText("Pinned chat template is active internally. Edit it from Pinned Chats, not from global settings.")
                    self.settings_dialog.ed_system.setToolTip("This pinned chat has its own private template. It is hidden here so it cannot be mistaken for the normal/global system prompt.")
                    try:
                        self.settings_dialog.lbl_system_scope.setText("Pinned chat active: its private template is hidden here and will not be saved as the normal system prompt.")
                        self.settings_dialog.lbl_system_scope.setVisible(True)
                    except Exception:
                        pass
                else:
                    self.settings_dialog.ed_system.setPlainText(s.system_prompt or "")
                    self.settings_dialog.ed_system.setPlaceholderText("Optional system prompt…")
                    self.settings_dialog.ed_system.setToolTip("Optional instruction that stays active for the current normal chat. Pinned chat templates are edited from Pinned Chats.")
                    try:
                        self.settings_dialog.lbl_system_scope.setVisible(False)
                    except Exception:
                        pass
            finally:
                self.settings_dialog.ed_system.blockSignals(False)
            self._rebuild_quick_model_combo()
        finally:
            self._loading_session_state = False

    def _render_session(self, s: ChatSession):
        self._history_timer.stop()
        self._history_scroll.stop()
        self._history_pending = None
        view = self.chat_view
        view.clear_messages()
        if not s or not s.messages:
            view.loading_label.hide()
            view.add_message("info", "Pick a local GGUF model, load it, then start chatting. use trigger words to enable extra chat options (check info in settings).")
            return
        messages = list(s.messages[-MAX_RENDERED_CHAT_MESSAGES:])
        self._history_pending = (s, messages, len(s.messages) - len(messages), 0)
        label = view.loading_label
        label.setText("Loading chat details…")
        label.setGeometry(view.viewport().rect())
        label.show()
        label.raise_()
        label.update()

    def _schedule_history_batch(self):
        if self._history_pending is not None and not self._history_timer.isActive():
            self._history_timer.start(12)

    def _restore_history_batch(self):
        pending = self._history_pending
        view = self.chat_view
        label = view.loading_label
        # Another paint resumes a partially built conversation after switching tabs.
        if pending is None or not label.isVisible():
            return
        session, messages, hidden, index = pending
        if session is not self._current_session():
            self._render_session(self._current_session())
            return
        if not index and hidden:
            view.add_message("info", f"{hidden} older messages are kept in this chat but hidden from the live view to keep it responsive.", history_index=0)
        started = time.monotonic()
        limit = min(index + 3, len(messages))
        while index < limit:
            m = messages[index]
            position = index + int(bool(hidden))
            try:
                role = m.get("role", "assistant")
                if role not in ("user", "assistant", "info"):
                    role = "assistant"
                mid = str(m.get("id") or uuid.uuid4())
                m["id"] = mid
                view.add_message(role, str(m.get("content", "")), str(m.get("thinking", "")),
                                 attachments=list(m.get("attachments") or []), message_id=mid,
                                 loading=bool(m.get("loading")), history_index=position)
                self._refresh_one_message_version_controls(m)
            except Exception as exc:
                print(f"[LLM Chat] Cannot display message {index+1}: {exc}")
                view.add_message("info", "This message could not be displayed.", history_index=position)
            if self._history_pending is not pending:
                return
            index += 1
            if time.monotonic() - started >= .008:
                break
        if index < len(messages):
            self._history_pending = (session, messages, hidden, index)
            label.setText(f"Loading chat details…  {index} / {len(messages)}")
            self._schedule_history_batch()
            return
        self._history_pending = None
        label.hide()
        view.scroll_to_bottom(force=True)
        self._history_scroll.start(40)

    def _apply_settings_to_current_session(self):
        s = self._current_session()
        if not s:
            return
        s.model_path = self.current_model_path()
        tk, tv = self.current_template_choice()
        s.template_kind = tk
        s.template_value = tv
        if not self._session_is_pinned_chat(s):
            s.system_prompt = self.settings_dialog.ed_system.toPlainText()
        s.updated_at = datetime.now().isoformat(timespec="seconds")

    def _sync_models_from_settings(self):
        self.settings_dialog.refresh_models()
        self._rebuild_quick_model_combo()
        self._queue_save()

    def _rebuild_quick_model_combo(self):
        current = self.current_model_path()
        self._syncing_model_selectors = True
        old_block = self.cmb_model_quick.blockSignals(True)
        try:
            self.cmb_model_quick.clear()
            for i in range(self.settings_dialog.cmb_model.count()):
                self.cmb_model_quick.addItem(
                    os.path.basename(self.settings_dialog.cmb_model.itemText(i)),
                    self.settings_dialog.cmb_model.itemData(i),
                )
                self.cmb_model_quick.setItemData(i,self.settings_dialog.cmb_model.itemText(i),QtCore.Qt.ToolTipRole)
            if current:
                for i in range(self.cmb_model_quick.count()):
                    if (self.cmb_model_quick.itemData(i) or "") == current:
                        self.cmb_model_quick.setCurrentIndex(i)
                        break
        finally:
            self.cmb_model_quick.blockSignals(old_block)
            self._syncing_model_selectors = False

    def _quick_model_changed(self):
        if self._syncing_model_selectors or self._loading_session_state:
            return
        path = self.cmb_model_quick.currentData()
        if not path:
            return
        self._syncing_model_selectors = True
        try:
            self.settings_dialog.select_model_by_path(str(path))
        finally:
            self._syncing_model_selectors = False
        self._settings_changed()

    def _show_settings(self):
        self.settings_dialog.refresh_models()
        self.settings_dialog.refresh_templates()
        self._refresh_nano_voices()
        self.settings_dialog.showMaximized()
        self.settings_dialog.raise_()
        self.settings_dialog.activateWindow()
        if self.settings_dialog.chk_magnitude.isChecked() and self._mag_scanned_root != self._magnitude_root_key():
            QtCore.QTimer.singleShot(0, self._magnitude_scan)

    def current_model_path(self) -> str:
        return self.settings_dialog.current_model_path()

    def current_template_choice(self) -> Tuple[str, str]:
        return self.settings_dialog.current_template_choice()

    # ---------- runner / loading ----------
    def _set_status(self, text: str, kind: str = "idle"):
        mapping = {
            "idle": "StatusIdle",
            "loading": "StatusLoading",
            "ready": "StatusReady",
            "error": "StatusError",
        }
        self.lbl_status.setObjectName(mapping.get(kind, "StatusIdle"))
        self.lbl_status.setText(text)
        self.style().unpolish(self.lbl_status)
        self.style().polish(self.lbl_status)

    def _append_server_log(self, text: str):
        if not text:
            return
        speed_updated = False
        for line in text.replace("\r", "\n").split("\n"):
            line = line.strip()
            if not line:
                continue
            self.server_log_tail.append(line)
            if len(self.server_log_tail) > 40:
                self.server_log_tail = self.server_log_tail[-40:]

            # llama.cpp often prints final timing like:
            # "eval time = ... / 742 runs (33.80 tokens per second)"
            # Prefer this when available because it is the runner's real generation speed.
            low = line.lower()
            if "eval time" in low and ("tokens per second" in low or "tokens/s" in low):
                m_speed = re.search(r"\(([-+]?\d+(?:\.\d+)?)\s*(?:tokens\s+per\s+second|tokens/s|tok/s)\)", line, re.IGNORECASE)
                m_tokens = re.search(r"/\s*(\d+)\s*(?:runs|tokens?)", line, re.IGNORECASE)
                if m_speed:
                    try:
                        tok_s = float(m_speed.group(1))
                        token_part = f", {int(m_tokens.group(1))} tok" if m_tokens else ""
                        self._last_llm_speed_text = f"speed: {tok_s:.1f} tok/s{token_part}"
                        self._current_llm_speed_text = ""
                        speed_updated = True
                    except Exception:
                        pass
        if speed_updated:
            self._update_header()

    def _running_queue_job_files(self) -> List[str]:
        """Return running queue marker/job files above 1.5 KB.

        FrameVision queue jobs can leave tiny stale/finished marker files behind.
        Those are ignored here so only real active running jobs block LLM loading.
        """
        running_dir = os.path.join(self.fv_root, "jobs", "running")
        found: List[str] = []
        try:
            if not os.path.isdir(running_dir):
                return found
            for name in os.listdir(running_dir):
                path = os.path.join(running_dir, name)
                if not os.path.isfile(path):
                    continue
                try:
                    if os.path.getsize(path) > 1536:
                        found.append(path)
                except OSError:
                    continue
        except Exception:
            return []
        found.sort(key=lambda x: os.path.basename(x).lower())
        return found

    def _confirm_no_running_queue_jobs_before_llm_load(self) -> bool:
        """Block VRAM-heavy LLM loading while FrameVision queue jobs are running.

        OK cancels the current load attempt. Refresh checks jobs/running again and
        allows the load to continue only after no real running job files remain.
        """
        while True:
            jobs = self._running_queue_job_files()
            if not jobs:
                return True

            msg = QtWidgets.QMessageBox(self)
            msg.setIcon(QtWidgets.QMessageBox.Warning)
            msg.setWindowTitle("Queue jobs running")
            msg.setText(
                "Running jobs found in the queue. Please finish or cancel running jobs before loading a Vram heavy large language model."
            )
            detail_lines = [
                f"Checked: {os.path.join(self.fv_root, 'jobs', 'running')}",
                "Ignored files smaller than or equal to 1.5 KB.",
                "",
                "Blocking files:",
            ]
            for path in jobs[:20]:
                try:
                    size_kb = os.path.getsize(path) / 1024.0
                    detail_lines.append(f"- {os.path.basename(path)} ({size_kb:.1f} KB)")
                except OSError:
                    detail_lines.append(f"- {os.path.basename(path)}")
            if len(jobs) > 20:
                detail_lines.append(f"- ... and {len(jobs) - 20} more")
            msg.setDetailedText("\n".join(detail_lines))
            ok_btn = msg.addButton("OK", QtWidgets.QMessageBox.RejectRole)
            refresh_btn = msg.addButton("Refresh", QtWidgets.QMessageBox.ActionRole)
            msg.setDefaultButton(refresh_btn)
            msg.exec()
            if msg.clickedButton() == refresh_btn:
                continue
            return False

    def _mag_web_open(self, message):
        url = f"http://127.0.0.1:{_mag.PORT}/"
        if not QtGui.QDesktopServices.openUrl(QtCore.QUrl(url)):
            message = "Open manually: " + url + " · " + message
        self.settings_dialog.lbl_mag_web.setText(message)

    def _mag_web_start(self):
        dlg = self.settings_dialog
        label = dlg.lbl_mag_web
        if self._mag_task is not None:
            label.setText("Wait for the current Magnitude operation to finish, then open again.")
            return
        if self._web_runtime is not None:
            if self._web_runtime.alive():
                self._mag_web_open("Running · Stop the web server after updates to release the queue.")
                return
            self._mag_web_poll()
        if self._mag_runtime is not None and self._mag_runtime.alive():
            self._mag_web_open("Using Chat’s model server. For updates, unload the model and open again.")
            return
        if (self.server_ready or (self.server_process and self.server_process.state() != QtCore.QProcess.NotRunning)
                or any(t is not None and t.isRunning() for t in
                       (self.chat_thread, self._planner_skill_thread, self._telegram_agent_thread, self.server_boot_thread))):
            label.setText("Finish the current operation and unload the chat model first.")
            return
        if self._assistant_jobs_active() or not self._confirm_no_running_queue_jobs_before_llm_load():
            label.setText("Wait for active jobs to finish.")
            return
        if not self._magnitude_approve_install():
            return
        try:
            task = MagnitudeBootThread(self.fv_root, [], (), "", 0, self._mag_consent, self)
        except Exception as exc:
            label.setText(str(exc))
            return
        task.browser_only = True
        self._mag_cancel_pending = False
        self._mag_task = task
        dlg.btn_mag_web.setEnabled(False)
        dlg.btn_mag_web_stop.setEnabled(True)
        label.setText("Starting Magnitude…")
        task.statusChanged.connect(label.setText)
        task.finished.connect(self._mag_web_ready)
        self._apply_send_button_guard()
        task.start()

    def _mag_web_ready(self):
        task = self._mag_task
        if not getattr(task, "browser_only", False):
            return
        self._mag_task = None
        dlg = self.settings_dialog
        dlg.btn_mag_web.setEnabled(True)
        dlg.btn_mag_web_stop.setEnabled(False)
        cancelled = self._mag_cancel_pending or task.isInterruptionRequested()
        self._mag_cancel_pending = False
        task.deleteLater()
        self._apply_send_button_guard()
        if cancelled or task.error:
            task.runtime.stop()
            dlg.lbl_mag_web.setText("Start cancelled." if cancelled else task.error)
            return
        if task.runtime.alive():
            self._web_runtime = self._mag_runtime = task.runtime
            dlg.btn_mag_web_stop.setEnabled(True)
            self._web_watch.start()
            self._apply_send_button_guard()
            self._mag_web_open("Running · Stop the web server after updates to release the queue.")
        else:
            # scan_only can attach to a verified existing service without ownership.
            self._mag_web_open("Using an existing Magnitude server. Its owner controls shutdown.")

    def _mag_web_poll(self):
        runtime = self._web_runtime
        if runtime is not None and runtime is self._mag_runtime and runtime.alive():
            return
        self._web_watch.stop()
        if runtime is not None and runtime is self._mag_runtime:
            runtime.stop()
            self._mag_runtime = None
        self._web_runtime = None
        self.settings_dialog.btn_mag_web_stop.setEnabled(False)
        self._apply_send_button_guard()
        self.settings_dialog.lbl_mag_web.setText("Server stopped. Open again to reconnect after an update.")

    def _mag_web_stop(self):
        if getattr(self._mag_task, "browser_only", False):
            self._mag_task.requestInterruption()
            self.settings_dialog.lbl_mag_web.setText("Cancelling startup…")
            return
        if self._web_runtime is not None and self._web_runtime is self._mag_runtime:
            self._web_runtime.stop()
            self._mag_runtime = None
        self._mag_web_poll()

    def _unload_or_recover(self):
        if self._mag_task is not None or self.server_ready or self._mag_runtime is not None or (
                self.server_process is not None and self.server_process.state()!=QtCore.QProcess.NotRunning):
            self._unload_model()
            return
        self._recover_chat_runner()

    def _recover_chat_runner(self):
        title = 'Recover local LLM'
        dlg = self
        def busy():
            return (self._mag_task is not None or self._mag_runtime is not None or self.server_ready
                    or (self.server_process is not None and self.server_process.state()!=QtCore.QProcess.NotRunning) or self._assistant_jobs_active()
                    or any(th is not None and th.isRunning() for th in
                           (self.chat_thread,self.server_boot_thread,self._planner_skill_thread,self._telegram_agent_thread)))
        try:
            if os.name!='nt' or busy():
                raise RuntimeError('Recovery requires idle Windows chat. Use Unload for a model connected to this window.')
            def inspect_gpu(report_only=False):
                probe = _ChatGpuProbe(self.fv_root,self)
                probe.report_only = report_only
                progress = QtWidgets.QProgressDialog("Checking GPU memory and local servers…", "", 0, 0, self)
                progress.setCancelButton(None)
                progress.setMinimumDuration(0)
                progress.setWindowTitle(title)
                progress.setWindowModality(QtCore.Qt.ApplicationModal)
                probe.finished.connect(progress.accept)
                probe.start()
                progress.exec()
                probe.wait()
                progress.deleteLater()
                probe.deleteLater()
                return probe
            probe = inspect_gpu()
            if probe.listener and not probe.worker:
                pid,exe,_ = probe.listener
                answer=QtWidgets.QMessageBox.question(self,title,
                    probe.report+"\n\nStop this Magnitude server only? Its owner is unknown. "
                    "This disconnects all clients. Choose Yes only if no other app or job needs it.",
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,QtWidgets.QMessageBox.No)
                if answer != QtWidgets.QMessageBox.Yes:
                    return
                if busy() or _verify_port10100(_port10100_process())!=probe.listener:
                    raise RuntimeError('The listener or chat state changed. No process stopped.')
                _inference_process(pid,probe.listener,server_path=exe)
                note=_port_status()
                self._set_status(note, "idle")
                QtWidgets.QMessageBox.information(self,title,f'Windows confirmed server PID {pid} exited.\n'+note)
                return
            if not probe.match and probe.worker:
                pid,exe,_ = probe.worker
                answer = QtWidgets.QMessageBox.question(self,title,
                    f'{probe.report}\n\nStop only Magnitude inference PID {pid}?\n{exe}\n\n'
                    'FrameVision cannot confirm which app owns this worker. Stopping it interrupts '
                    'any requests using it. Choose Yes only if you recognize it and no job needs it.',
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,QtWidgets.QMessageBox.No)
                if answer != QtWidgets.QMessageBox.Yes:
                    return
                if busy():
                    raise RuntimeError('Chat became busy. No process stopped.')
                _inference_process(pid,probe.worker)
                after = inspect_gpu(True).report
                remaining = _inference_candidates(after)
                note = ('Magnitude inference is still listed. Its server may have restarted it. Check again before loading.'
                        if remaining else 'Check the updated memory readings before reloading.')
                QtWidgets.QMessageBox.information(self,title,f'Windows confirmed PID {pid} exited.\n\n{after}\n\n{note}\n{_port_status()}')
                return
            if not probe.match:
                QtWidgets.QMessageBox.information(self,title,probe.report+"\n\n"+probe.error+"\nNo process stopped.")
                return
            details, snapshot = probe.match
            pid, exe, model, born = details
            answer = QtWidgets.QMessageBox.question(dlg,title,
                f'{probe.report}\n\nLocal server PID {pid}\n{exe}\n{model}\n\nStop this server and its child processes? '
                'Any active requests will be lost. Continue only if no other app or job is using it.',
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,QtWidgets.QMessageBox.No)
            if answer != QtWidgets.QMessageBox.Yes:
                return
            if busy() or _probe_chat_orphan(self.fv_root) != (details,snapshot):
                raise RuntimeError('The server changed. Recovery cancelled.')
            kill = Path(os.environ['SystemRoot'])/'System32/taskkill.exe'
            result = subprocess.run([str(kill),'/PID',str(pid),'/T','/F'],capture_output=True,
                                    creationflags=subprocess.CREATE_NO_WINDOW,timeout=10)
            if result.returncode:
                raise RuntimeError('Windows could not confirm shutdown. Check Task Manager before retrying.')
            lock = Path(_llm_gpu_lock_path(self.fv_root))
            if snapshot and lock.is_file() and lock.read_bytes()==snapshot and json.loads(snapshot).get('pid')==pid:
                lock.unlink()
            QtWidgets.QMessageBox.information(dlg,title,'Server stopped. '+_port_status())
        except Exception as exc:
            QtWidgets.QMessageBox.warning(dlg,title,str(exc))

    def _magnitude_shutdown_on_exit(self):
        # The embedded chat pane may not receive its own closeEvent when the
        # main FrameVision window exits. Stop only our owned runtime.
        task = self._mag_task
        if task is not None:
            self._mag_cancel_pending = True
            task.requestInterruption()
            if not task.wait(8000):
                task.runtime.stop()
                task.wait(5000)
            else:
                task.runtime.stop()
        if self._mag_runtime is not None:
            self._mag_runtime.stop()
            self._mag_runtime = None
        _MAGNITUDE_IDS.pop(_mag.BASE, None)

    def _magnitude_root_key(self):
        value = self.settings_dialog.ed_model_root.text().strip()
        if value:
            return os.path.normcase(os.path.abspath(os.path.join(self.fv_root, value)))
        return os.path.normcase(os.path.abspath(os.path.join(self.fv_root, "models")))

    def _magnitude_paths(self):
        c = self.settings_dialog.cmb_model
        return tuple(sorted({str(c.itemData(i)) for i in range(c.count())
                             if c.itemData(i) and os.path.isfile(str(c.itemData(i)))}))

    def _magnitude_should_try(self):
        if self._mag_fallback_once or not self.settings_dialog.chk_magnitude.isChecked():
            return False
        # Magnitude uses its own chat template. Preserve manually chosen templates
        # on llama.cpp. Let the positively matched native inventory decide which
        # GGUFs (including models with projectors) can use Magnitude.
        if self.current_template_choice()[0] not in ("auto", "smart"):
            return False
        model = self.current_model_path()
        if not model:
            return False
        if self._mag_scanned_root != self._magnitude_root_key():
            return True
        if model not in self._mag_scanned_paths:
            return True
        return model in self._mag_mapping

    def _magnitude_set_enabled(self, value):
        chk = self.settings_dialog.chk_magnitude
        old = chk.blockSignals(True)
        chk.setChecked(value)
        chk.blockSignals(old)
        self.settings_dialog._show_token_controls(value)
        self.settings_dialog.btn_magnitude_scan.setEnabled(value)
        self._queue_save()

    def _magnitude_approve_install(self):
        if _mag.find_cli() or self._mag_consent:
            return True
        answer = QtWidgets.QMessageBox.question(
            self.settings_dialog, "Install optional Magnitude runtime?",
            "Magnitude isn't installed. Download and install its official CLI?\n\n"
            "The installer uses your Windows user profile and adds the launcher to your user PATH. "
            "No new GGUF model downloads are requested. Existing models remain where they are.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No)
        if answer == QtWidgets.QMessageBox.Yes:
            self._mag_consent = True
            self._queue_save()
            return True
        return False

    def _magnitude_toggle(self, enabled):
        if self._mag_task is not None or any(
                th is not None and th.isRunning() for th in
                (self.chat_thread, self._planner_skill_thread, self._telegram_agent_thread)):
            self._magnitude_set_enabled(not enabled)
            self.settings_dialog.lbl_magnitude.setText("Wait for the current model operation to finish.")
            return
        if enabled and not self._magnitude_approve_install():
            self._magnitude_set_enabled(False)
            self.settings_dialog.lbl_magnitude.setText("Off — installation declined")
            return
        self._queue_save()
        self.settings_dialog.btn_magnitude_scan.setEnabled(enabled)
        if enabled:
            self._magnitude_scan()
        else:
            if self._mag_runtime is not None and self._web_runtime is None:
                self._unload_model()
            self.settings_dialog.lbl_magnitude.setText("Off — llama.cpp")
            self.settings_dialog.refresh_models()
            self._rebuild_quick_model_combo()

    def _magnitude_refresh_if_enabled(self):
        if self.settings_dialog.chk_magnitude.isChecked():
            self._magnitude_scan()

    def _magnitude_root_changed(self):
        if self.settings_dialog.chk_magnitude.isChecked() and self._magnitude_root_key() != self._mag_scanned_root:
            self._mag_mapping = {}
            self._mag_scanned_root = None
            self.settings_dialog.refresh_models()
            self._rebuild_quick_model_combo()
            self._magnitude_scan()

    def _magnitude_scan(self):
        if self._web_runtime is not None:
            self.settings_dialog.lbl_magnitude.setText("Stop the web server before scanning.")
            return
        if not self.settings_dialog.chk_magnitude.isChecked() or self._mag_task is not None:
            return
        if self._mag_runtime is not None and self._mag_runtime.alive():
            # A rescan shouldn't unload an ongoing chat just to repaint labels.
            self.settings_dialog.lbl_magnitude.setText("Unload the model first to rescan compatibility.")
            return
        self._magnitude_begin("")

    def _magnitude_choose_drafter(self):
        self._magnitude_drafter_begin(self.current_model_path())

    def _magnitude_drafter_begin(self, model, mode=None, argument=None, expected_id=None):
        dlg = self.settings_dialog
        label = dlg.lbl_magnitude_drafter
        if self._mag_task is not None or any(th is not None and th.isRunning() for th in
                (self.chat_thread, self._planner_skill_thread, self._telegram_agent_thread, self.server_boot_thread)):
            label.setText("Wait for the current model operation.")
            return
        if not dlg.chk_magnitude.isChecked():
            label.setText("Enable Magnitude first.")
            return
        if (self.server_ready or self._mag_runtime is not None or
                (self.server_process and self.server_process.state() != QtCore.QProcess.NotRunning)):
            label.setText("Unload the model first.")
            return
        ident = self._mag_mapping.get(model)
        if (not ident or self._mag_scanned_root != self._magnitude_root_key()
                or model != self.current_model_path() or model not in self._mag_scanned_paths
                or not os.path.isfile(model) or (expected_id is not None and ident != expected_id)):
            label.setText("Select the compatible GGUF and run Scan compatibility first.")
            return
        if self._assistant_jobs_active() or not self._confirm_no_running_queue_jobs_before_llm_load():
            label.setText("Queue is busy — configuration cancelled.")
            return
        try:
            task = MagnitudeDrafterThread(self.fv_root, model, ident, mode, argument, self)
        except Exception as exc:
            label.setText(str(exc))
            return
        self._mag_task = task
        self._mag_cancel_pending = False
        dlg.chk_magnitude.setEnabled(False)
        dlg.btn_magnitude_scan.setEnabled(False)
        dlg.btn_magnitude_drafter.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self._apply_send_button_guard()
        task.statusChanged.connect(self._magnitude_drafter_progress)
        task.finished.connect(self._magnitude_drafter_finished)
        self._magnitude_drafter_progress("Checking selected model’s drafter…" if mode is None else "Preparing drafter change…")
        task.start()

    def _magnitude_drafter_progress(self, text):
        self.settings_dialog.lbl_magnitude_drafter.setText(text)
        self._set_status(text, "loading")

    def _magnitude_drafter_finished(self):
        task = self._mag_task
        if task is None or not isinstance(task, MagnitudeDrafterThread):
            return
        dlg = self.settings_dialog
        label = dlg.lbl_magnitude_drafter
        cancelled = self._mag_cancel_pending or task.isInterruptionRequested()
        self._mag_task = None
        self._mag_cancel_pending = False
        dlg.chk_magnitude.setEnabled(True)
        dlg.btn_magnitude_scan.setEnabled(dlg.chk_magnitude.isChecked())
        dlg.btn_magnitude_drafter.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self._apply_send_button_guard()
        result, error, model, ident, mode = task.result, task.error, task.model, task.ident, task.mode
        # A failed cleanup must not allow a second GPU runner to start.
        if task.runtime.alive():
            self._mag_runtime = task.runtime
            self.btn_unload.setEnabled(True)
            self.btn_stop.setEnabled(True)
            error = error or "Temporary Magnitude service did not exit. Unload before retrying."
        log_path = str(task.runtime.log_path)
        task.deleteLater()
        if cancelled or error:
            label.setText("Configuration cancelled." if cancelled and not error else error + " — see " + log_path)
            self._set_status("Drafter configuration stopped" if cancelled else "Drafter configuration failed", "idle" if cancelled else "error")
            return
        if mode is not None:
            label.setText(os.path.basename(model) + " — " + result.get("message", "Configuration finished."))
            self._set_status("Drafter configuration finished", "idle")
            return
        self._set_status("Drafter options available", "idle")
        if model != self.current_model_path() or not dlg.isVisible():
            label.setText("Model or settings changed. Open Choose drafter again.")
            return
        # The task has finished and cleaned up before displaying the chooser.
        QtCore.QTimer.singleShot(0, lambda: self._magnitude_drafter_dialog(model, ident, result))

    def _magnitude_drafter_dialog(self, model, ident, info):
        dlg = self.settings_dialog
        if self._mag_task is not None or model != self.current_model_path() or not dlg.isVisible():
            return
        modes = ["auto"] + [m for m in ("mtp", "dflash2") if m in info.get("options", {})] + ["none"]
        labels = []
        for mode in modes:
            candidate = info.get("recommended") if mode == "auto" else info.get("options", {}).get(mode)
            text = _mag.DRAFTER_LABELS[mode]
            if candidate and not candidate["present"]:
                size = candidate.get("size")
                text += f" — download ~{size / 1e6:.0f} MB" if size is not None else " — download may be needed"
            if mode == info.get("configured"):
                text += " (current setting)"
            labels.append(text)
        current = modes.index(info["configured"]) if info.get("configured") in modes else 0
        choice, ok = QtWidgets.QInputDialog.getItem(dlg, "Magnitude drafter", os.path.basename(model) +
            "\nChoose the native drafter setting. Changes apply on the next load.", labels, current, False)
        if not ok:
            dlg.lbl_magnitude_drafter.setText("No change made.")
            return
        mode = modes[labels.index(choice)]
        if mode == info.get("configured"):
            dlg.lbl_magnitude_drafter.setText("Already configured: " + _mag.DRAFTER_LABELS[mode] + ".")
            return
        argument = _mag.drafter_argument(info, mode)
        if mode in ("dflash2", "auto"):
            candidate = info.get("recommended") if mode == "auto" else info.get("options", {}).get(mode)
            size = candidate.get("size") if candidate else None
            note = f"\nReported drafter size: {size / 1e6:.0f} MB." if size else ""
            text = ("Allow Magnitude to change its native drafter setting to " + _mag.DRAFTER_LABELS[mode] +
                    "?\n\n" + ("Repository/file: " + argument + "\n" if mode == "dflash2" else
                    "Magnitude will choose the drafter automatically.\n") + note +
                    "\nMagnitude may download a drafter or a newer revision even if one is cached. "
                    "The main GGUF will not be replaced. No future approval is stored.")
            if QtWidgets.QMessageBox.question(dlg, "Change Magnitude drafter?", text,
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                    QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
                dlg.lbl_magnitude_drafter.setText("No change made.")
                return
        self._magnitude_drafter_begin(model, mode, argument, expected_id=ident)

    def _magnitude_begin(self, model, manual=False):
        if self._mag_task is not None:
            return
        if any(th is not None and th.isRunning() for th in
               (self.chat_thread, self._planner_skill_thread, self._telegram_agent_thread, self.server_boot_thread)):
            self.settings_dialog.lbl_magnitude.setText("Wait for the current reply to finish.")
            return
        if self._assistant_jobs_active() or not self._confirm_no_running_queue_jobs_before_llm_load():
            self.settings_dialog.lbl_magnitude.setText("Queue is busy — scan/load cancelled.")
            self.pending_generate_session_id = ""
            return
        if not self._magnitude_approve_install():
            self._magnitude_set_enabled(False)
            self.pending_generate_session_id = ""
            self._set_status("Magnitude installation declined", "idle")
            return
        paths = self._magnitude_paths()
        if model and model not in paths:
            self._set_status("Select an existing GGUF model first.", "error")
            return
        if not paths:
            self.settings_dialog.lbl_magnitude.setText("No GGUFs found in the selected folder.")
            return
        root = self._magnitude_root_key()
        self._cleanup_boot_thread()
        self._stop_process_only()
        conflict = _chat_load_conflict(self.fv_root)
        if conflict and (model or not _mag.port_open()):
            self.pending_generate_session_id = ""
            self.settings_dialog.lbl_magnitude.setText(conflict)
            self._set_status(conflict,"error")
            return
        self._mag_cancel_pending = False
        try:
            task = MagnitudeBootThread(self.fv_root, [root], paths, model,
                                       int(self.settings_dialog.context_tokens()),
                                       self._mag_consent, self)
        except Exception as exc:
            self._set_status(str(exc), "error")
            return
        task.manual_preload = manual
        task.root_key = root
        task.template = self.current_template_choice()
        self._mag_task = task
        self.settings_dialog.chk_magnitude.setEnabled(False)
        self.settings_dialog.btn_magnitude_scan.setEnabled(False)
        self.btn_unload.setEnabled(True)
        self.btn_stop.setEnabled(True)
        self._apply_send_button_guard()
        task.statusChanged.connect(self._magnitude_progress)
        task.finished.connect(self._magnitude_finished)
        self._magnitude_progress("Preparing Magnitude…")
        task.start()

    def _magnitude_progress(self, text):
        self.settings_dialog.lbl_magnitude.setText(text)
        self._set_status(text, "loading")

    def _magnitude_finished(self):
        task = self._mag_task
        if task is None:
            return
        self._mag_task = None
        self.settings_dialog.chk_magnitude.setEnabled(True)
        self.settings_dialog.btn_magnitude_scan.setEnabled(self.settings_dialog.chk_magnitude.isChecked())
        cancelled = self._mag_cancel_pending or task.isInterruptionRequested()
        self._mag_cancel_pending = False
        if cancelled:
            self.pending_generate_session_id = ""
            self.pending_retry_generation = False
        current = (task.root_key == self._magnitude_root_key()
                   and task.paths == self._magnitude_paths())
        if not cancelled and not task.error and current:
            # The backend already matched native inventory and API IDs to the
            # exact local GGUF packages, including projector sizes. Do not
            # apply llama.cpp's separate projector heuristic to those results.
            self._mag_mapping = dict(task.mapping)
            try:
                task.runtime.log(f"Chat accepted {len(self._mag_mapping)} paths, selected={task.model_id or 'scan only'}")
            except OSError:
                pass
            self._mag_scanned_root = task.root_key
            self._mag_scanned_paths = task.paths
            names = sorted({os.path.basename(_mag.canonical(p)) for p in self._mag_mapping})
            self.settings_dialog.lbl_magnitude.setText(
                f"{len(names)} compatible model(s): " + ", ".join(names)
                if names else "No compatible GGUFs identified — llama.cpp remains available.")
            self.settings_dialog.refresh_models()
            self._rebuild_quick_model_combo()
        else:
            self.settings_dialog.lbl_magnitude.setText(
                "Scan stopped." if cancelled else
                ((task.error + " — see " + str(task.runtime.log_path)) if task.error else "Model folder changed; scan again."))
        usable = (not cancelled and not task.error and current and task.model_id
                  and task.runtime.alive() and task.model == self.current_model_path()
                  and task.template == self.current_template_choice()
                  and task.context == self.settings_dialog.context_tokens()
                  and task.model in self._mag_mapping)
        if usable:
            self._mag_runtime = task.runtime
            self._mag_backend = "Magnitude"
            self.server_url = _mag.BASE
            self.server_port = _mag.PORT
            _MAGNITUDE_IDS[self.server_url] = task.model_id
            self.active_mmproj_path = ""
            self._auto_retry_templates = []
            self._on_server_ready()
        else:
            try:
                task.runtime.stop()
            except Exception as exc:
                self.settings_dialog.lbl_magnitude.setText("Magnitude cleanup failed: " + str(exc))
                self._mag_runtime = task.runtime
                self._set_status("Magnitude cleanup failed — stop it before loading another model.", "error")
                self.btn_unload.setEnabled(True)
                self.btn_stop.setEnabled(True)
                task.deleteLater()
                return
            self.server_ready = False
            self.btn_unload.setEnabled(os.name=='nt')
            self.btn_stop.setEnabled(False)
            self._apply_send_button_guard()
            if task.model and not cancelled and not task.error and current and not task.model_id:
                # A confirmed unsupported/unknown model uses the normal runner.
                self._set_status("Not recognized by Magnitude — using llama.cpp", "idle")
                self._append_server_log("Magnitude did not identify this exact GGUF; using llama.cpp.")
                self._mag_fallback_once = True
                try:
                    self._load_selected_model()
                finally:
                    self._mag_fallback_once = False
            elif task.model and task.error and not cancelled:
                self._on_server_failed("Magnitude: " + task.error)
                QtWidgets.QMessageBox.warning(self, "Magnitude could not load", task.error +
                    "\n\nYou can disable Magnitude in Chat Settings to use llama.cpp. Details: " + str(task.runtime.log_path))
            elif task.model:
                self.pending_generate_session_id = ""
                self._set_status("Magnitude load cancelled or selection changed", "idle")
            else:
                self._set_status("Magnitude scan " + ("stopped" if cancelled else "failed" if task.error else "complete"),
                                 "error" if task.error else "idle")
        task.deleteLater()
        self._update_header()

    def _same_loaded_config(self) -> bool:
        if self._mag_backend == "Magnitude":
            return bool(self.settings_dialog.chk_magnitude.isChecked()
                        and self.server_ready and self._mag_runtime and self._mag_runtime.alive()
                        and self.loaded_model_path == self.current_model_path()
                        and self.loaded_ctx_size == self.settings_dialog.context_tokens()
                        and self.loaded_template == self.current_template_choice()
                        and self.current_template_choice()[0] in ("auto", "smart"))
        if self.settings_dialog.chk_magnitude.isChecked() and self._magnitude_should_try():
            return False
        return bool(
            self.server_ready
            and self.loaded_model_path
            and os.path.normcase(os.path.normpath(self.loaded_model_path))
            == os.path.normcase(os.path.normpath(self.current_model_path() or ""))
            and self.loaded_template == self.current_template_choice()
            and int(self.loaded_ctx_size or 0) == int(self.settings_dialog.context_tokens())
            and bool(getattr(self, "loaded_mtp_enabled", False)) == bool(self._should_use_mtp_for_model(self.current_model_path(), self._resolve_runner_for_feature_check()))
        )

    def _effective_template_choice(self, model_path: str, template_kind: str, template_value: str) -> Tuple[str, str]:
        if template_kind == "smart":
            guessed_kind, guessed_value = _guess_template_from_model_path(model_path)
            if guessed_kind != "auto":
                return guessed_kind, guessed_value
            return ("auto", "")
        return (template_kind, template_value)

    def _resolve_runner_for_feature_check(self) -> str:
        try:
            runner = self._runner_path()
            if runner:
                return _resolve_server_executable(runner)
        except Exception:
            pass
        return ""

    def _model_looks_mtp_enabled(self, model_path: str) -> bool:
        try:
            name = os.path.basename(str(model_path or "")).lower()
            return any(tag in name for tag in ("mtp", "draft-mtp", "draft_mtp"))
        except Exception:
            return False

    def _runner_supports_mtp(self, runner_path: str) -> bool:
        runner_path = str(runner_path or "").strip()
        if not runner_path or not os.path.isfile(runner_path):
            return False
        key = os.path.normcase(os.path.abspath(runner_path))
        if key in self._runner_mtp_support_cache:
            return bool(self._runner_mtp_support_cache.get(key))
        ok = False
        try:
            proc = subprocess.run(
                [runner_path, "--help"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            help_text = str(proc.stdout or "").lower()
            ok = ("--spec-type" in help_text and "draft-mtp" in help_text)
        except Exception:
            ok = False
        self._runner_mtp_support_cache[key] = bool(ok)
        return bool(ok)

    def _should_use_mtp_for_model(self, model_path: str, runner_path: str) -> bool:
        try:
            if bool(getattr(self, "_force_disable_mtp_once", False)):
                return False
            if not bool(getattr(self.settings_dialog, "chk_mtp_auto", None) and self.settings_dialog.chk_mtp_auto.isChecked()):
                return False
            if not self._model_looks_mtp_enabled(model_path):
                return False
            return self._runner_supports_mtp(runner_path)
        except Exception:
            return False

    def _build_server_args(self, model_path: str, template_kind: str, template_value: str, port: int) -> List[str]:
        effective_kind, effective_value = self._effective_template_choice(model_path, template_kind, template_value)
        self.effective_template_on_server = (effective_kind, effective_value)
        args = [
            "-m", model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "-c", str(int(self.settings_dialog.context_tokens())),
            "--reasoning-budget", "-1" if _is_qwen4_model(model_path) else "0",
        ]
        runner_path = self._resolve_runner_for_feature_check()
        self._server_mtp_args_active = False
        if self._should_use_mtp_for_model(model_path, runner_path):
            try:
                draft_n = int(self.settings_dialog.sp_mtp_draft_tokens.value())
            except Exception:
                draft_n = 3
            draft_n = max(1, min(16, draft_n))
            args.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", str(draft_n)])
            self._server_mtp_args_active = True
        mmproj_path = _find_mmproj_for_model(model_path)
        self.active_mmproj_path = mmproj_path
        if mmproj_path:
            args.extend(["--mmproj", mmproj_path])
        if effective_kind == "jinja":
            args.append("--jinja")
        elif effective_kind == "builtin" and effective_value:
            args.extend(["--chat-template", effective_value])
        elif effective_kind == "file" and effective_value:
            args.append("--jinja")
            args.extend(["--chat-template-file", os.path.join(_templates_root(self.fv_root), effective_value)])
        return args

    def _runner_path(self) -> str:
        return self.settings_dialog.ed_runner.text().strip()

    def _validate_runner_and_model(self) -> Tuple[str, str]:
        runner = self._runner_path()
        model = self.current_model_path()
        if self._magnitude_should_try():
            if not model or not os.path.isfile(model):
                raise RuntimeError("Select an existing GGUF model first.")
            return (_mag.find_cli() or "Magnitude", model)
        if not runner:
            raise RuntimeError("Select a llama-server runner in Settings first.")
        if not model:
            raise RuntimeError("Select a GGUF model first.")
        server_exe = _resolve_server_executable(runner)
        if not os.path.isfile(server_exe):
            raise RuntimeError(f"Runner not found: {server_exe}")
        if not os.path.isfile(model):
            raise RuntimeError(f"Model not found: {model}")
        return server_exe, model

    def _cleanup_boot_thread(self):
        if self.server_boot_thread:
            try:
                self.server_boot_thread.requestInterruption()
                self.server_boot_thread.wait(500)
            except Exception:
                pass
            self.server_boot_thread = None

    def _load_selected_model(self, manual=False):
        if self._web_runtime is not None and self._web_runtime.alive():
            self.pending_generate_session_id = ""
            self._set_status("Stop the Magnitude web server in Chat Settings before loading a model.", "idle")
            return
        if getattr(self, "_ace_handoff_waiting", False):
            return
        if self._mag_task is not None:
            return
        if self._same_loaded_config():
            if manual and self._mag_backend == "Magnitude":
                # A live service may have evicted idle weights. Explicit Load
                # repeats the guarded startup and verification path.
                self._magnitude_begin(self.current_model_path(), manual=True)
                return
            self._set_status("Ready" + (" — Magnitude" if self._mag_backend == "Magnitude" else ""), "ready")
            return
        if self._magnitude_should_try():
            self._magnitude_begin(self.current_model_path(), manual=manual)
            return
        try:
            server_exe, model = self._validate_runner_and_model()
        except Exception as e:
            self._set_status(str(e), "error")
            QtWidgets.QMessageBox.warning(self, "Cannot load model", str(e))
            return

        if self._same_loaded_config():
            self._set_status("Ready", "ready")
            return

        if not self._confirm_no_running_queue_jobs_before_llm_load():
            self._set_status("LLM load cancelled: queue job running", "idle")
            return

        self._cleanup_boot_thread()
        self._stop_process_only()
        conflict = _chat_load_conflict(self.fv_root)
        if conflict:
            self.pending_generate_session_id = ""
            self.btn_load.setEnabled(True)
            self.btn_unload.setEnabled(os.name=='nt')
            self._set_status(conflict, "error")
            if manual:
                QtWidgets.QMessageBox.warning(self, "Load paused", conflict)
            return
        self._mag_backend = "llama.cpp"
        if not bool(getattr(self, "_mtp_retry_without_mtp_pending", False)):
            self._force_disable_mtp_once = False

        self.server_port = _pick_free_port()
        self.server_url = f"http://127.0.0.1:{self.server_port}"
        template_kind, template_value = self.current_template_choice()
        args = self._build_server_args(model, template_kind, template_value, self.server_port)

        proc = QtCore.QProcess(self)
        proc.setProgram(server_exe)
        proc.setArguments(args)
        proc.setWorkingDirectory(os.path.dirname(server_exe))
        proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        proc.readyReadStandardOutput.connect(self._on_server_output)
        proc.finished.connect(self._on_server_finished)
        proc.errorOccurred.connect(self._on_server_error)

        self.server_process = proc
        self.server_ready = False
        self.loaded_model_path = ""
        self.loaded_template = ("auto", "")
        self.effective_template_on_server = ("auto", "")
        self._current_llm_speed_text = ""
        self.active_mmproj_path = ""
        self.active_mmproj_path = ""
        self.server_log_tail = []
        self.pending_generate_session_id = self.pending_generate_session_id or ""
        self.pending_retry_generation = False if not self.pending_retry_generation else self.pending_retry_generation

        self.btn_load.setEnabled(False)
        self.btn_unload.setEnabled(True)
        self.btn_send.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self._set_status("Loading…", "loading")
        self._update_header()

        # The worker owns ACE. Ask it to release VRAM before we spawn a
        # GPU runner; retain the temporary reservation until llm.lock exists.
        self._ace_handoff_waiting = True
        dialog = QtWidgets.QProgressDialog("Checking GPU availability…", "Cancel", 0, 0, self)
        dialog.setWindowTitle("Preparing local model")
        dialog.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.show()
        def check_handoff():
            QtWidgets.QApplication.processEvents()
            if dialog.wasCanceled() or self.server_process is not proc:
                raise RuntimeError("LLM load cancelled.")
        try:
            with _gpu_handoff.startup_handoff(self.fv_root, check_handoff):
                dialog.hide()
                try:
                    proc.start()
                    if not proc.waitForStarted(2500):
                        raise RuntimeError(proc.errorString() or "Failed to start the local runner.")
                    self._write_llm_lock(model, server_exe)
                    _gpu_handoff.ensure_llm_lock(self.fv_root, proc.processId())
                except Exception:
                    # Do not leave an unprotected GPU process running, or
                    # treat a deliberate abort as an MTP startup failure.
                    self._server_mtp_args_active = False
                    if proc.state() != QtCore.QProcess.ProcessState.NotRunning:
                        proc.kill()
                        proc.waitForFinished(5000)
                    raise
        except Exception as exc:
            self._remove_llm_lock()
            self.server_ready = False
            self.server_process = None
            self._set_status(str(exc), "error")
            self.btn_load.setEnabled(True)
            self.btn_unload.setEnabled(os.name=='nt')
            self._apply_send_button_guard()
            self.btn_stop.setEnabled(False)
            self._server_mtp_args_active = False
            self._force_disable_mtp_once = False
            self._mtp_retry_without_mtp_pending = False
            self.pending_generate_session_id = ""
            self.pending_retry_generation = False
            return
        finally:
            dialog.close()
            dialog.deleteLater()
            self._ace_handoff_waiting = False

        self.server_boot_thread = ServerBootThread(self.server_url, 240, self)
        self.server_boot_thread.statusChanged.connect(self._on_boot_status)
        self.server_boot_thread.ready.connect(self._on_server_ready)
        self.server_boot_thread.failed.connect(self._on_server_failed)
        self.server_boot_thread.start()

    def _write_llm_lock(self, model_path: str = "", runner_path: str = "") -> None:
        try:
            pid = 0
            if self.server_process is not None:
                try:
                    pid = int(self.server_process.processId() or 0)
                except Exception:
                    pid = 0
            if pid > 0:
                _write_llm_gpu_lock(self.fv_root, pid, model_path or self.current_model_path(), runner_path or self._runner_path())
                self._llm_gpu_lock_active = True
        except Exception:
            pass

    def _remove_llm_lock(self) -> None:
        _remove_llm_gpu_lock(self.fv_root)
        self._llm_gpu_lock_active = False

    def _on_server_output(self):
        if not self.server_process:
            return
        data = bytes(self.server_process.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._append_server_log(data)

    def _on_server_error(self, _err):
        if self.server_ready:
            return
        msg = self.server_process.errorString() if self.server_process else "Local runner error."
        self._set_status(msg, "error")

    def _on_server_finished(self, *_args):
        _QWEN4_CHAT_ENDPOINTS.discard(self.server_url.rstrip("/"))
        self._remove_llm_lock()
        self._cleanup_boot_thread()
        was_ready = self.server_ready
        self.server_ready = False
        self.loaded_ctx_size = 0
        self.btn_load.setEnabled(True)
        self.btn_unload.setEnabled(os.name=='nt')
        self._apply_send_button_guard()
        self.btn_stop.setEnabled(False)
        mtp_was_active = bool(getattr(self, "_server_mtp_args_active", False))
        self._server_mtp_args_active = False
        if (not was_ready) and mtp_was_active and not bool(getattr(self, "_mtp_retry_without_mtp_pending", False)):
            self._mtp_retry_without_mtp_pending = True
            self._force_disable_mtp_once = True
            self._set_status("MTP load failed; retrying without MTP…", "loading")
            QtCore.QTimer.singleShot(0, self._load_selected_model)
            self._update_header()
            self.server_process = None
            return
        self._mtp_retry_without_mtp_pending = False
        self._force_disable_mtp_once = False
        if was_ready:
            conflict = _chat_load_conflict(self.fv_root)
            self._set_status("Check GPU via Unload" if conflict else "Disconnected", "error" if conflict else "idle")
        else:
            tail = self.server_log_tail[-1] if self.server_log_tail else "Local server stopped."
            self._set_status(tail, "error")
            if self.server_log_tail:
                detail = "\n".join(self.server_log_tail[-12:])
                try:
                    QtWidgets.QMessageBox.warning(self, "Model load failed", detail)
                except Exception:
                    pass
        self._update_header()
        self.server_process = None

    def _on_boot_status(self, text: str):
        self._set_status(text or "Loading…", "loading")

    def _on_server_ready(self):
        self.server_ready = True
        self.loaded_model_path = self.current_model_path()
        _QWEN4_CHAT_ENDPOINTS.discard(self.server_url.rstrip("/"))
        if _is_qwen4_model(self.loaded_model_path):
            _QWEN4_CHAT_ENDPOINTS.add(self.server_url.rstrip("/"))
        self.loaded_template = self.current_template_choice()
        self.loaded_ctx_size = int(self.settings_dialog.context_tokens())
        self.loaded_mtp_enabled = bool(getattr(self, "_server_mtp_args_active", False))
        self._force_disable_mtp_once = False
        self._mtp_retry_without_mtp_pending = False
        self.btn_load.setEnabled(True)
        self.btn_unload.setEnabled(True)
        self._apply_send_button_guard()
        self.btn_stop.setEnabled(False)
        self._set_status("Ready — Magnitude" if self._mag_backend == "Magnitude" else "Ready", "ready")
        self._update_header()
        if isinstance(getattr(self, "_telegram_agent_pending", None), dict):
            QtCore.QTimer.singleShot(0, self._telegram_agent_continue_pending)
            return
        if bool(getattr(self, "_planner_skill_waiting_for_server", False)):
            self._planner_skill_waiting_for_server = False
            QtCore.QTimer.singleShot(0, self._planner_agent_start_story_skill_generation)
            return
        if self.pending_retry_generation:
            self.pending_retry_generation = False
            target_session_id = self.pending_generate_session_id or self._active_generation_session_id or self.current_session_id or ""
            self.pending_generate_session_id = ""
            QtCore.QTimer.singleShot(0, lambda sid=target_session_id: self._start_reply_request_for_session_id(sid))
            return
        if self.pending_generate_session_id:
            target_session_id = self.pending_generate_session_id
            self.pending_generate_session_id = ""
            QtCore.QTimer.singleShot(0, lambda sid=target_session_id: self._start_reply_request_for_session_id(sid))

    def _on_server_failed(self, message: str):
        pending_agent = self._telegram_agent_pending if isinstance(getattr(self, "_telegram_agent_pending", None), dict) else None
        if pending_agent:
            try:
                self._telegram_send_text(str(pending_agent.get("chat_id") or ""), "Could not load the local LLM for Telegram Agent: " + str(message or "unknown error"))
            except Exception:
                pass
            self._telegram_agent_pending = None
            self._telegram_agent_thread = None
        self._remove_llm_lock()
        tail = self.server_log_tail[-1] if self.server_log_tail else ""
        detail = message if not tail else f"{message}\n\nLast log line: {tail}"
        self._set_status(detail.splitlines()[0], "error")
        self.btn_load.setEnabled(True)
        self.btn_unload.setEnabled(os.name=='nt')
        self._apply_send_button_guard()
        self.btn_stop.setEnabled(False)
        self.pending_generate_session_id = ""
        if bool(getattr(self, "_server_mtp_args_active", False)) and not bool(getattr(self, "_mtp_retry_without_mtp_pending", False)):
            self._mtp_retry_without_mtp_pending = True
            self._force_disable_mtp_once = True
            self._set_status("MTP load timed out; retrying without MTP…", "loading")
            try:
                if self.server_process is not None:
                    self.server_process.kill()
            except Exception:
                pass
            QtCore.QTimer.singleShot(250, self._load_selected_model)

    def _stop_process_only(self):
        _QWEN4_CHAT_ENDPOINTS.discard(self.server_url.rstrip("/"))
        if self._mag_task is not None:
            self._mag_cancel_pending = True
            self._mag_task.requestInterruption()
        if self._mag_runtime is not None:
            self._mag_runtime.stop()
            self._mag_runtime = None
        _MAGNITUDE_IDS.pop(_mag.BASE, None)
        self._mag_backend = "llama.cpp"
        if self._mag_task is None:
            self._remove_llm_lock()
        if self.server_process:
            try:
                if self.server_process.state() != QtCore.QProcess.NotRunning:
                    self.server_process.terminate()
                    if not self.server_process.waitForFinished(2500):
                        self.server_process.kill()
                        self.server_process.waitForFinished(2500)
            except Exception:
                pass
        self.server_process = None
        self.server_ready = False
        self.loaded_model_path = ""
        self.loaded_ctx_size = 0
        self.loaded_mtp_enabled = False
        self._server_mtp_args_active = False
        self.loaded_template = ("auto", "")
        self.effective_template_on_server = ("auto", "")

    def _unload_model(self):
        self.pending_generate_session_id = ""
        self._cleanup_boot_thread()
        self._stop_process_only()
        self.btn_load.setEnabled(True)
        self.btn_unload.setEnabled(os.name=='nt')
        self._apply_send_button_guard()
        self.btn_stop.setEnabled(False)
        conflict = _chat_load_conflict(self.fv_root)
        self._set_status("Check GPU via Unload" if conflict else "Disconnected", "error" if conflict else "idle")
        self._update_header()

    # ---------- message versions / edit + retry ----------
    def _ensure_message_versions(self, msg: Dict[str, Any]) -> List[Dict[str, Any]]:
        versions = msg.get("versions")
        if not isinstance(versions, list) or not versions:
            versions = [{
                "content": str(msg.get("content", "") or ""),
                "thinking": str(msg.get("thinking", "") or ""),
                "attachments": list(msg.get("attachments", []) or []),
                "timestamp": str(msg.get("timestamp", "") or datetime.now().isoformat(timespec="seconds")),
            }]
            if msg.get("voice_wav"):
                versions[0]["voice_wav"] = msg["voice_wav"]
            msg["versions"] = versions
            msg["active_version"] = 0
        elif len(versions) == 1 and isinstance(versions[0], dict) and msg.get("voice_wav") and not versions[0].get("voice_wav"):
            versions[0]["voice_wav"] = msg["voice_wav"]
        try:
            idx = int(msg.get("active_version", 0) or 0)
        except Exception:
            idx = 0
        idx = max(0, min(idx, len(versions) - 1))
        msg["active_version"] = idx
        return versions

    def _apply_active_message_version(self, msg: Dict[str, Any]) -> None:
        versions = self._ensure_message_versions(msg)
        idx = int(msg.get("active_version", 0) or 0)
        v = versions[idx] if 0 <= idx < len(versions) else versions[0]
        msg["content"] = str(v.get("content", "") or "")
        msg["thinking"] = str(v.get("thinking", "") or "")
        msg["attachments"] = list(v.get("attachments", []) or [])
        if v.get("voice_wav"):
            msg["voice_wav"] = v["voice_wav"]
        else:
            msg.pop("voice_wav", None)

    def _message_version_state(self, msg: Dict[str, Any]) -> Tuple[str, bool, bool]:
        versions = msg.get("versions")
        if not isinstance(versions, list) or len(versions) <= 1:
            return "", False, False
        try:
            idx = int(msg.get("active_version", 0) or 0)
        except Exception:
            idx = 0
        idx = max(0, min(idx, len(versions) - 1))
        return f"{idx + 1}/{len(versions)}", idx > 0, idx < len(versions) - 1

    def _refresh_one_message_version_controls(self, msg: Dict[str, Any]) -> None:
        if not isinstance(msg, dict):
            return
        mid = str(msg.get("id") or "")
        if not mid:
            return
        label, can_prev, can_next = self._message_version_state(msg)
        try:
            self.chat_view.set_version_controls(mid, label, can_prev, can_next)
        except Exception:
            pass

    def _refresh_all_message_version_controls(self, session: Optional[ChatSession] = None) -> None:
        s = session or self._current_session()
        if not s:
            return
        for msg in s.messages:
            if isinstance(msg, dict):
                self._refresh_one_message_version_controls(msg)

    def _find_message_index(self, session: ChatSession, message_id: str) -> int:
        for i, msg in enumerate(session.messages):
            if str(msg.get("id") or "") == str(message_id or ""):
                return i
        return -1

    def _build_api_messages_until(self, session: ChatSession, stop_before_message_id: str) -> List[Dict]:
        idx = self._find_message_index(session, stop_before_message_id)
        if idx < 0:
            return self._build_api_messages(session)
        shadow = ChatSession(
            id=session.id,
            title=session.title,
            created_at=session.created_at,
            updated_at=session.updated_at,
            model_path=session.model_path,
            template_kind=session.template_kind,
            template_value=session.template_value,
            system_prompt=session.system_prompt,
            messages=[dict(m) for m in session.messages[:idx]],
            persona_file=session.persona_file,
        )
        return self._build_api_messages(shadow)

    def _start_generation_for_message_update(self, assistant_message_id: str):
        s = self._current_session()
        if not s:
            return
        try:
            self._validate_runner_and_model()
        except Exception as e:
            self._set_status(str(e), "error")
            QtWidgets.QMessageBox.warning(self, "Cannot retry", str(e))
            return
        self._pending_generation_update = {
            "session_id": s.id,
            "assistant_message_id": str(assistant_message_id or ""),
        }
        tk, tv = self.current_template_choice()
        self._prepare_auto_retry_templates(self.current_model_path(), tk, tv)
        if not self._same_loaded_config() or not self.server_ready:
            self.pending_generate_session_id = s.id
            self._load_selected_model()
            return
        self._start_reply_request_for_current_session()

    def _on_chat_message_retry_requested(self, message_id: str):
        if self._awareness_enabled:
            self._set_status("Read-only mode · send a new question instead.", "ready")
            return
        if self._assistant_jobs_active() or (self.chat_thread and self.chat_thread.isRunning()):
            self._apply_send_button_guard()
            self._set_status("Busy — retry is disabled until the current job is finished", "loading")
            return
        s = self._current_session()
        if not s:
            return
        idx = self._find_message_index(s, message_id)
        if idx < 0:
            return
        msg = s.messages[idx]
        if str(msg.get("role") or "") != "assistant":
            return
        self._ensure_message_versions(msg)
        msg["loading"] = True
        self.chat_view.update_message(str(msg.get("id") or ""), loading=True)
        self._refresh_one_message_version_controls(msg)
        self._start_generation_for_message_update(str(msg.get("id") or ""))

    def _on_chat_message_edit_saved(self, message_id: str, new_text: str):
        if self._awareness_enabled:
            self._set_status("Read-only mode · send a new question instead.", "ready")
            return
        if self._assistant_jobs_active() or (self.chat_thread and self.chat_thread.isRunning()):
            self._apply_send_button_guard()
            self._set_status("Busy — edit/save is disabled until the current job is finished", "loading")
            return
        s = self._current_session()
        if not s:
            return
        idx = self._find_message_index(s, message_id)
        if idx < 0:
            return
        msg = s.messages[idx]
        if str(msg.get("role") or "") != "user":
            return
        new_text = str(new_text or "").strip()
        if not new_text:
            self._set_status("Edited message is empty", "error")
            return

        versions = self._ensure_message_versions(msg)
        cur_idx = int(msg.get("active_version", 0) or 0)
        cur_text = str(versions[cur_idx].get("content", "") if 0 <= cur_idx < len(versions) else msg.get("content", "") or "")
        if new_text != cur_text:
            versions.append({
                "content": new_text,
                "thinking": "",
                "attachments": list(msg.get("attachments", []) or []),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            })
            msg["active_version"] = len(versions) - 1
        self._apply_active_message_version(msg)
        self.chat_view.update_message(str(msg.get("id") or ""), text=str(msg.get("content", "")), attachments=list(msg.get("attachments", []) or []), loading=False)
        self._refresh_one_message_version_controls(msg)

        # One edited user turn gets one matching assistant turn. Keep earlier context,
        # keep the old answer as version 1, and remove later active-branch messages.
        answer_idx = idx + 1 if idx + 1 < len(s.messages) and str(s.messages[idx + 1].get("role") or "") == "assistant" else -1
        if answer_idx >= 0:
            answer_msg = s.messages[answer_idx]
            self._ensure_message_versions(answer_msg)
            if len(s.messages) > answer_idx + 1:
                removed_messages = list(s.messages[answer_idx + 1:])
                self._cleanup_voice_wavs_for_messages(removed_messages)
                del s.messages[answer_idx + 1:]
                self._render_session(s)
            answer_msg["loading"] = True
            self.chat_view.update_message(str(answer_msg.get("id") or ""), loading=True)
            self._refresh_one_message_version_controls(answer_msg)
            target_assistant_id = str(answer_msg.get("id") or "")
        else:
            now = datetime.now().isoformat(timespec="seconds")
            target_assistant_id = str(uuid.uuid4())
            answer_msg = {
                "id": target_assistant_id,
                "role": "assistant",
                "content": "",
                "thinking": "",
                "attachments": [],
                "timestamp": now,
                "loading": True,
                "versions": [],
                "active_version": 0,
            }
            s.messages.insert(idx + 1, answer_msg)
            if len(s.messages) > idx + 2:
                removed_messages = list(s.messages[idx + 2:])
                self._cleanup_voice_wavs_for_messages(removed_messages)
                del s.messages[idx + 2:]
            self.chat_view.add_message("assistant", "Regenerating…", "", attachments=[], message_id=target_assistant_id, loading=True)

        s.updated_at = datetime.now().isoformat(timespec="seconds")
        self._last_user_text_sent = new_text
        self._refresh_chat_list()
        self._update_header()
        self._queue_save()
        self._start_generation_for_message_update(target_assistant_id)

    def _switch_message_version(self, message_id: str, direction: int):
        s = self._current_session()
        if not s:
            return
        idx = self._find_message_index(s, message_id)
        if idx < 0:
            return
        msg = s.messages[idx]
        versions = self._ensure_message_versions(msg)
        if len(versions) <= 1:
            return
        cur = int(msg.get("active_version", 0) or 0)
        new_idx = max(0, min(len(versions) - 1, cur + int(direction or 0)))
        if new_idx == cur:
            return
        msg["active_version"] = new_idx
        self._apply_active_message_version(msg)
        self.chat_view.update_message(str(msg.get("id") or ""), text=str(msg.get("content", "")), thinking=str(msg.get("thinking", "")), attachments=list(msg.get("attachments", []) or []), loading=bool(msg.get("loading", False)))
        self._refresh_one_message_version_controls(msg)

        # If this is a user message and the next assistant answer has matching
        # versions, move that answer to the same version number too. This gives
        # the expected ChatGPT-style user edit + answer 1/2, 2/2 behavior.
        if str(msg.get("role") or "") == "user" and idx + 1 < len(s.messages):
            nxt = s.messages[idx + 1]
            if str(nxt.get("role") or "") == "assistant":
                nvers = self._ensure_message_versions(nxt)
                if len(nvers) > new_idx:
                    nxt["active_version"] = new_idx
                    self._apply_active_message_version(nxt)
                    self.chat_view.update_message(str(nxt.get("id") or ""), text=str(nxt.get("content", "")), thinking=str(nxt.get("thinking", "")), attachments=list(nxt.get("attachments", []) or []), loading=bool(nxt.get("loading", False)))
                    self._refresh_one_message_version_controls(nxt)
        s.updated_at = datetime.now().isoformat(timespec="seconds")
        self._queue_save()

    def _complete_pending_generation_update(self, reply: str, thinking: str, attachments: Optional[List[Dict]] = None) -> bool:
        pending = self._pending_generation_update if isinstance(self._pending_generation_update, dict) else None
        if not pending:
            return False
        session_id = str(pending.get("session_id") or "")
        assistant_message_id = str(pending.get("assistant_message_id") or "")
        self._pending_generation_update = None
        s, msg = self._find_session_message(session_id, assistant_message_id)
        if not s or not msg:
            return False
        existing_versions = msg.get("versions")
        if isinstance(existing_versions, list) and len(existing_versions) == 0 and not str(msg.get("content", "") or "").strip():
            versions = existing_versions
        else:
            versions = self._ensure_message_versions(msg)
        versions.append({
            "content": str(reply or "").strip(),
            "thinking": str(thinking or "").strip(),
            "attachments": list(attachments or []),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        })
        msg["versions"] = versions
        msg["active_version"] = len(versions) - 1
        msg["loading"] = False
        self._apply_active_message_version(msg)
        s.updated_at = datetime.now().isoformat(timespec="seconds")
        if self.current_session_id == session_id:
            self.chat_view.update_message(assistant_message_id, text=str(msg.get("content", "")), thinking=str(msg.get("thinking", "")), attachments=list(msg.get("attachments", []) or []), loading=False)
            self._refresh_one_message_version_controls(msg)
            self.chat_view.scroll_to_bottom(force=True)
        self._refresh_chat_list()
        self._update_header()
        self._queue_save()
        self._set_status("Ready", "ready")
        self._finish_stream_or_speak(str(msg.get("content", "")), session_id, assistant_message_id)
        return True

    # ---------- Knowledge & Memory ----------
    def _memory_enabled(self) -> bool:
        try:
            return bool(self.settings_dialog.chk_memory_enabled.isChecked())
        except Exception:
            return True

    def _memory_show_sources(self) -> bool:
        try:
            return bool(self.settings_dialog.chk_memory_sources.isChecked())
        except Exception:
            return True

    def _persona_context(self, key):
        if not key:
            return ""
        path = self._persona_files().get(key)
        if not path:
            return ""
        text = _read_memory_text_file(path, max_chars=_PERSONA_FILE_CHARS).strip()
        if not text or text.startswith("[Could not read file:"):
            return ""
        return "Active conversation persona. Apply these instructions to this chat.\n" + text

    def _reload_startup_llm_memory(self) -> None:
        self._startup_llm_memory_context = ""
        _ensure_memory_folders(self.fv_root)
        parts: List[str] = []
        for path in _iter_memory_files(_memory_llm_memory_dir(self.fv_root))[:20]:
            try:
                text = _read_memory_text_file(path, max_chars=_PERSONA_FILE_CHARS).strip()
            except Exception:
                text = ""
            if not text:
                continue
            rel = os.path.relpath(path, self.fv_root)
            parts.append(f"[llm_memory: {rel}]\n{text}" if self._memory_show_sources() else _hide_memory_attributions(text))
            if sum(len(x) + 2 for x in parts) - 2 >= _PERSONA_TOTAL_CHARS:
                break
        self._startup_llm_memory_context = "\n\n".join(parts)[:_PERSONA_TOTAL_CHARS].strip()

    def _message_text_by_id(self, message_id: str) -> str:
        s = self._current_session()
        if not s:
            return ""
        idx = self._find_message_index(s, message_id)
        if idx < 0:
            return ""
        return str(s.messages[idx].get("content", "") or "")

    def _write_memory_note(self, title: str, text: str, folder: str, extra: Optional[Dict[str, Any]] = None) -> str:
        _ensure_memory_folders(self.fv_root)
        os.makedirs(folder, exist_ok=True)
        stamp = _memory_now_stamp()
        name = f"{stamp}_{_safe_memory_filename(title or 'memory')}.json"
        path = os.path.join(folder, name)
        payload = {
            "title": str(title or "Memory"),
            "created": datetime.now().isoformat(timespec="seconds"),
            "text": str(text or ""),
            "source": "llm_chat",
        }
        if isinstance(extra, dict):
            payload.update(extra)
        _save_json_atomic(path, payload)
        return path

    def _extract_memory_save_text(self, text: str) -> Tuple[bool, str, str]:
        raw = str(text or "").strip()
        if not raw:
            return False, "", ""
        patterns = [
            r"^\s*(?:save\s+to\s+memory|remember\s+this|remember|note\s+this|save\s+this\s+to\s+memory)\s*[:\-]?\s*(.+)$",
            r"^\s*(?:can\s+you\s+)?(?:save|store)\s+(?:this\s+)?(?:in|to)\s+memory\s*[:\-]?\s*(.+)$",
        ]
        for pat in patterns:
            m = re.match(pat, raw, re.IGNORECASE | re.DOTALL)
            if m:
                body = (m.group(1) or "").strip()
                if body:
                    title = body.splitlines()[0].strip()[:60]
                    return True, title or "Saved memory", body
        return False, "", ""

    def _on_save_message_to_memory_requested(self, message_id: str):
        text = self._message_text_by_id(message_id).strip()
        if not text:
            return
        default_title = text.splitlines()[0].strip()[:60] or "Saved chat message"
        title, ok = QtWidgets.QInputDialog.getText(self, "Save to memory", "Memory name:", text=default_title)
        if not ok:
            return
        title = str(title or default_title).strip() or default_title
        try:
            path = self._write_memory_note(title, text, _memory_saved_notes_dir(self.fv_root), {"from_message_id": str(message_id or "")})
            self._set_status(f"Saved memory: {os.path.basename(path)}", "ready")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Save to memory failed", str(e))

    def _pick_or_create_project_folder(self) -> Tuple[str, str]:
        root = _memory_project_dir(self.fv_root)
        os.makedirs(root, exist_ok=True)
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Save to project")
        lay = QtWidgets.QVBoxLayout(dlg)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)
        info = QtWidgets.QLabel("Create a new project folder or continue an existing one.")
        info.setWordWrap(True)
        lay.addWidget(info)
        name_row = QtWidgets.QHBoxLayout()
        name_row.addWidget(QtWidgets.QLabel("New project name"))
        ed_name = QtWidgets.QLineEdit()
        ed_name.setPlaceholderText("my_project")
        name_row.addWidget(ed_name, 1)
        lay.addLayout(name_row)
        chosen_label = QtWidgets.QLabel("Existing project: none selected")
        chosen_label.setObjectName("SubtleLabel")
        lay.addWidget(chosen_label)
        picked = {"path": ""}
        def browse():
            path = QtWidgets.QFileDialog.getExistingDirectory(dlg, "Select existing project folder", root)
            if path:
                picked["path"] = path
                chosen_label.setText("Existing project: " + path)
        btn_browse = QtWidgets.QPushButton("Continue existing project…")
        btn_browse.clicked.connect(browse)
        lay.addWidget(btn_browse)
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel)
        lay.addWidget(btns)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return "", ""
        if picked.get("path"):
            path = str(picked["path"])
            return path, os.path.basename(path.rstrip(os.sep)) or "project"
        name = _safe_memory_filename(ed_name.text().strip() or "project", "project")
        path = os.path.join(root, name)
        os.makedirs(path, exist_ok=True)
        return path, name

    def _on_save_message_to_project_requested(self, message_id: str):
        text = self._message_text_by_id(message_id).strip()
        if not text:
            return
        folder, project_name = self._pick_or_create_project_folder()
        if not folder:
            return
        default_title = text.splitlines()[0].strip()[:60] or "Saved chat message"
        title, ok = QtWidgets.QInputDialog.getText(self, "Save to project", "Note name:", text=default_title)
        if not ok:
            return
        try:
            path = self._write_memory_note(str(title or default_title), text, folder, {"project": project_name, "from_message_id": str(message_id or "")})
            self._set_status(f"Saved project note: {os.path.basename(path)}", "ready")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Save to project failed", str(e))

    def _memory_search_roots_for_query(self, query: str, mode: str = "auto") -> List[Tuple[str, str]]:
        low = str(query or "").lower()
        mode = str(mode or "auto").lower().strip()
        roots: List[Tuple[str, str]] = []

        if mode in {"forced", "saved", "saved_memories", "memories"}:
            # Saved memories means the full user memory area, not the current chat history.
            roots.extend([
                ("saved_notes", _memory_saved_notes_dir(self.fv_root)),
                ("user_files", _memory_user_files_dir(self.fv_root)),
                ("project", _memory_project_dir(self.fv_root)),
            ])
        else:
            if any(x in low for x in ("user files", "user_files", "my files", "look in files", "look in user files")):
                roots.append(("user_files", _memory_user_files_dir(self.fv_root)))
            if any(x in low for x in ("project", "projects")):
                roots.append(("project", _memory_project_dir(self.fv_root)))
            if any(x in low for x in ("memory", "memories", "remember", "saved", "notes", "what did i save", "what did you save")):
                roots.append(("saved_notes", _memory_saved_notes_dir(self.fv_root)))
                roots.append(("project", _memory_project_dir(self.fv_root)))
            if any(x in low for x in ("knowledge", "knowledge base", "framevision", "feature guide", "how does", "what does", "planner", "queue", "settings")):
                roots.append(("knowledge", _knowledge_root(self.fv_root)))
        if not roots:
            return []
        # De-duplicate while preserving order.
        seen = set()
        deduped = []
        for label, root in roots:
            key = os.path.abspath(root).lower()
            if key in seen:
                continue
            seen.add(key)
            deduped.append((label, root))
        return deduped

    def _search_memory_files(self, query: str, roots: List[Tuple[str, str]], max_hits: int = 6, include_recent_if_no_hits: bool = False) -> List[Dict[str, Any]]:
        q_tokens = _keyword_tokens(query)
        hits: List[Dict[str, Any]] = []
        recent: List[Dict[str, Any]] = []
        for label, root in roots:
            for path in _iter_memory_files(root)[:200]:
                text = _read_memory_text_file(path, max_chars=90000)
                if not text or text.startswith("[Could not read"):
                    continue
                rel = os.path.relpath(path, self.fv_root)
                file_mtime = os.path.getmtime(path) if os.path.exists(path) else 0
                recent.append({"score": 1, "label": label, "path": path, "rel": rel, "text": text[:2200], "mtime": file_mtime})
                if not q_tokens:
                    continue
                for chunk in _chunk_memory_text(text, chunk_chars=2200)[:60]:
                    low = chunk.lower()
                    score = 0
                    for tok in q_tokens:
                        if tok in low:
                            score += 2
                        if tok in os.path.basename(path).lower():
                            score += 4
                    # Identity/name questions should still find notes that mention name/persona.
                    if any(t in {"name", "called", "identity", "persona"} for t in q_tokens):
                        if re.search(r"\b(name|called|identity|persona)\b", low):
                            score += 3
                    if score <= 0:
                        continue
                    hits.append({"score": score, "label": label, "path": path, "rel": rel, "text": chunk, "mtime": file_mtime})
        hits.sort(key=lambda h: (int(h.get("score", 0)), float(h.get("mtime", 0))), reverse=True)
        if hits:
            return hits[:max_hits]
        if include_recent_if_no_hits:
            recent.sort(key=lambda h: float(h.get("mtime", 0)), reverse=True)
            return recent[:max_hits]
        return []

    def _memory_context_for_query(self, query: str, mode: str = "auto") -> Tuple[str, List[str]]:
        if not self._memory_enabled():
            return "", []
        mode = str(mode or "auto").lower().strip()
        if mode in {"none", "chat", "this_chat"}:
            return "", []

        # Reload here, not only at application startup. Users may add/edit files while the chat is open.
        try:
            self._reload_startup_llm_memory()
        except Exception:
            pass

        roots = self._memory_search_roots_for_query(query, mode=mode)
        include_recent = mode in {"forced", "saved", "saved_memories", "memories"}
        hits = self._search_memory_files(query, roots, max_hits=8 if include_recent else 6, include_recent_if_no_hits=include_recent) if roots else []
        sources: List[str] = []
        blocks: List[str] = []
        show_sources = self._memory_show_sources()
        if self._startup_llm_memory_context and mode in {"auto", "forced", "saved", "saved_memories", "memories"}:
            blocks.append(
                ("Shared persistent user memory loaded from assets/memories/llm_memory. " if show_sources else "Shared persistent user memory. ") +
                "Treat these as user-provided persistent instructions unless the current user message clearly overrides them:\n"
                + self._startup_llm_memory_context
            )
            sources.append(os.path.relpath(_memory_llm_memory_dir(self.fv_root), self.fv_root))
        for h in hits:
            rel = str(h.get("rel") or "")
            label = str(h.get("label") or "memory")
            txt = str(h.get("text") or "").strip()
            if not txt:
                continue
            sources.append(rel)
            blocks.append(f"Source: {rel} ({label})\n{txt}" if show_sources else _hide_memory_attributions(txt))
        if not blocks:
            return "", []
        # Keep duplicates out of the visible source list.
        uniq_sources = []
        seen = set()
        for src in sources:
            if src and src not in seen:
                seen.add(src)
                uniq_sources.append(src)
        context = (
            "Use the following local FrameVision Knowledge & Memory context when it is relevant. "
            "If the user asks about saved memories, answer from these sources instead of explaining generic AI memory. "
            "If a source states your name/persona or expertise, follow it as local user-provided context. "
            "Do not pretend it contains information that is not present. " +
            ("Mention sources briefly when helpful.\n\n" if show_sources else "Use memory silently. Do not mention memory retrieval, source filenames, paths, or provenance footers in your answer.\n\n") +
            "\n\n---\n\n".join(blocks)
        )
        return context[:_MEMORY_CONTEXT_CHARS], uniq_sources[:12]

    def _looks_like_memory_choice_request(self, text: str) -> bool:
        raw = str(text or "").strip().lower()
        if not raw:
            return False
        save_mem, _, _ = self._extract_memory_save_text(text)
        if save_mem:
            return False
        # These are ambiguous because the user may mean either the current chat history or saved memory files.
        patterns = [
            r"\bcheck\s+(my\s+)?memories\b",
            r"\bwhat\s+(do|did)\s+(you|i)\s+(remember|save|saved)\b",
            r"\bwhat\s+is\s+in\s+(my\s+)?memories\b",
            r"\bshow\s+(my\s+)?memories\b",
            r"\bsearch\s+(my\s+)?memories\b",
            r"\blook\s+in\s+(my\s+)?memories\b",
            r"\brecall\s+(my\s+)?memories\b",
            r"\bsaved\s+memories\b",
            r"\bmemory\s+folder\b",
        ]
        return any(re.search(p, raw, flags=re.IGNORECASE) for p in patterns)

    def _continue_memory_choice_generation(self, session_id: str, mode: str) -> None:
        mode = str(mode or "auto").lower().strip()
        if mode not in {"auto", "none", "forced"}:
            mode = "auto"
        self._memory_context_mode_for_next_generation = mode
        try:
            self._validate_runner_and_model()
        except Exception as e:
            self._memory_context_mode_for_next_generation = "auto"
            self._set_status(str(e), "error")
            QtWidgets.QMessageBox.warning(self, "Cannot send", str(e))
            return
        s = self._current_session()
        if not s or s.id != session_id:
            self._select_session(session_id)
            s = self._current_session()
        if not s:
            self._memory_context_mode_for_next_generation = "auto"
            return
        tk, tv = self.current_template_choice()
        self._prepare_auto_retry_templates(self.current_model_path(), tk, tv)
        if not self._same_loaded_config() or not self.server_ready:
            self.pending_generate_session_id = s.id
            self._load_selected_model()
            return
        self._start_reply_request_for_current_session()

    def _ask_memory_source_choice(self, session_id: str, user_text: str) -> None:
        self.chat_view.add_memory_choice(
            "Memory question detected",
            "Do you mean this current chat history, or the saved memory folders?",
            lambda sid=session_id: self._continue_memory_choice_generation(sid, "none"),
            lambda sid=session_id: self._continue_memory_choice_generation(sid, "forced"),
        )
        self._set_status("Choose memory source", "ready")
    # ---------- chat ----------
    def _limit_api_history(self, messages: List[Dict]) -> List[Dict]:
        """Keep a bounded recent prefix for the request while preserving full saved chat."""
        if not messages:
            return messages
        try:
            ctx_size = max(256, int(self.settings_dialog.context_tokens()))
            max_output = max(1, int(self.settings_dialog.reply_tokens()))
        except Exception:
            ctx_size, max_output = 32768, 4096

        usable = int(ctx_size * ACTIVE_HISTORY_CONTEXT_FRACTION) - max_output
        budget = max(2048, min(ACTIVE_HISTORY_TOKEN_CAP, usable))
        system_messages = [m for m in messages if str(m.get("role") or "") == "system"]
        conversation = [m for m in messages if str(m.get("role") or "") != "system"]
        system_cost = sum(_rough_token_count(m.get("content")) for m in system_messages)
        remaining = max(1024, budget - system_cost)

        kept_rev: List[Dict] = []
        used = 0
        for m in reversed(conversation):
            cost = _rough_token_count(m.get("content")) + 8
            if kept_rev and used + cost > remaining and len(kept_rev) >= MIN_RECENT_MESSAGES_TO_KEEP:
                break
            kept_rev.append(m)
            used += cost
        kept = list(reversed(kept_rev))
        omitted = max(0, len(conversation) - len(kept))
        if omitted:
            note = (
                f"Long-chat safeguard: {omitted} older messages were omitted from this request "
                "to keep local generation responsive. The complete conversation is still saved "
                "and visible in the chat file. Rely on the recent messages and ask the user for a "
                "specific earlier detail only when it is essential."
            )
            if system_messages:
                first = dict(system_messages[0])
                first["content"] = (str(first.get("content") or "").rstrip() + "\n\n" + note).strip()
                system_messages = [first] + system_messages[1:]
            else:
                system_messages = [{"role": "system", "content": note}]
        return system_messages + kept

    def _build_api_messages(self, session: ChatSession) -> List[Dict]:
        messages: List[Dict] = []
        system_prompt = (session.system_prompt or "").strip()
        last_user_text = ""
        try:
            for _m in reversed(session.messages):
                if str(_m.get("role") or "") == "user":
                    last_user_text = str(_m.get("content", "") or "")
                    break
        except Exception:
            last_user_text = ""
        mode = str(getattr(self, "_memory_context_mode_for_next_generation", "auto") or "auto")
        memory_context, memory_sources = self._memory_context_for_query(last_user_text, mode=mode)
        self._last_memory_sources = memory_sources
        system_parts = []
        if system_prompt:
            system_parts.append(system_prompt)
        if memory_context:
            system_parts.append(memory_context)
        # Keep the active profile separate from retrieval and its character budget.
        persona_context = self._persona_context(session.persona_file)
        if persona_context:
            system_parts.append(persona_context)
        if not self._memory_show_sources():
            system_parts.append("Do not append memory source attributions or say which memory file was loaded. Use retrieved memory silently.")
        if system_parts:
            messages.append({"role": "system", "content": "\n\n".join(system_parts).strip()})
        for m in session.messages:
            role = str(m.get("role", "assistant"))
            if role not in ("user", "assistant"):
                continue
            content_text = str(m.get("content", "") or "")
            if role == "assistant" and not self._memory_show_sources():
                content_text = _hide_memory_attributions(content_text)
            attachments = list(m.get("attachments", []) or [])
            if role != "user" or not attachments:
                messages.append({"role": role, "content": content_text})
                continue

            parts: List[Dict] = []
            text_chunks: List[str] = []
            if content_text.strip():
                text_chunks.append(content_text.strip())
            for att in attachments:
                kind = str(att.get("kind", "file") or "file")
                name = str(att.get("name", "attachment") or "attachment")
                path = str(att.get("path", "") or "")
                if kind == "image":
                    try:
                        data_url = _image_attachment_to_data_url(att)
                        if data_url:
                            parts.append({"type": "image_url", "image_url": {"url": data_url}})
                            text_chunks.append(f"[Attached image: {name}]")
                        else:
                            text_chunks.append(f"[Image attachment missing on disk: {name}]")
                    except Exception as e:
                        text_chunks.append(f"[Image attachment could not be embedded: {name} ({e})]")
                elif kind == "text":
                    if path and os.path.isfile(path):
                        try:
                            file_text = _read_text_attachment(path)
                            text_chunks.append(f"Attached file: {name}\n```\n{file_text}\n```")
                        except Exception as e:
                            text_chunks.append(f"[Text attachment could not be read: {name} ({e})]")
                    else:
                        text_chunks.append(f"[Text attachment missing on disk: {name}]")
                else:
                    text_chunks.append(f"[Attached file: {name}]")
            text_payload = "\n\n".join([x for x in text_chunks if x.strip()]).strip()
            if text_payload:
                parts.insert(0, {"type": "text", "text": text_payload})
            messages.append({"role": role, "content": parts if parts else content_text})
        return self._limit_api_history(messages)
    def _prepare_auto_retry_templates(self, model_path: str, template_kind: str, template_value: str):
        self._auto_retry_templates = []
        if self._magnitude_should_try() or self._mag_backend == "Magnitude":
            return
        self._auto_retry_original_selection = (template_kind, template_value)
        if template_kind not in ("auto", "smart"):
            return
        for item in _candidate_templates_from_model_path(model_path):
            if item != self._effective_template_choice(model_path, template_kind, template_value):
                self._auto_retry_templates.append(item)

    def _set_template_silently(self, kind: str, value: str):
        self._loading_session_state = True
        try:
            self.settings_dialog.select_template(kind, value)
            self._apply_settings_to_current_session()
            self._update_header()
            self._queue_save()
        finally:
            self._loading_session_state = False

    def _try_auto_retry_after_bad_reply(self, reply: str, session_id: str = "") -> bool:
        if not self._auto_retry_templates:
            return False
        if not _looks_like_bad_assistant_reply(self._last_user_text_sent, reply):
            self._auto_retry_templates = []
            return False

        next_kind, next_value = self._auto_retry_templates.pop(0)
        # Keep auto-retry tied to the same chat that started the generation.
        # If the user switched chats while the bad reply arrived, do not retry in
        # whatever chat is currently visible.
        target_session_id = str(session_id or self._active_generation_session_id or self.current_session_id or "")
        if target_session_id and target_session_id != self.current_session_id:
            self._select_session(target_session_id)
        self.pending_generate_session_id = target_session_id
        self._active_generation_session_id = target_session_id
        self._set_template_silently(next_kind, next_value)
        self.pending_retry_generation = True
        self._set_status(f"Retrying with template {next_value}…", "loading")
        self._load_selected_model()
        return True

    def _append_user_message_to_current_session(self, text: str, attachments: Optional[List[Dict]] = None) -> Optional[ChatSession]:
        s = self._current_session()
        if not s:
            self._new_chat()
            s = self._current_session()
            if not s:
                return None

        attachments = list(attachments or [])
        title_seed = text[:48].strip() if text.strip() else (attachments[0].get("name", "New Chat") if attachments else "New Chat")
        if s.title == "New Chat":
            s.title = title_seed or "New Chat"

        now = datetime.now().isoformat(timespec="seconds")
        mid = str(uuid.uuid4())
        s.messages.append({
            "id": mid,
            "role": "user",
            "content": text,
            "attachments": attachments,
            "timestamp": now,
            "loading": False,
        })
        s.updated_at = now
        self.chat_view.add_message("user", text, attachments=attachments, message_id=mid, loading=False)
        self.chat_view.scroll_to_bottom(force=True)
        QtWidgets.QApplication.processEvents(QtCore.QEventLoop.AllEvents, 25)
        self.ed_prompt.clear()
        self.pending_attachments = []
        self._refresh_attachment_list()
        self._refresh_chat_list()
        self._update_header()
        self._queue_save()
        if attachments and text.strip():
            self._last_user_text_sent = text + " " + " ".join([att.get("name", "attachment") for att in attachments])
        elif attachments:
            self._last_user_text_sent = " ".join([att.get("name", "attachment") for att in attachments])
        else:
            self._last_user_text_sent = text
        return s

    def _start_reply_request_for_session_id(self, session_id: str):
        if not session_id:
            return
        if session_id != self.current_session_id:
            self._select_session(session_id)
        self._start_reply_request_for_current_session()

    def _start_reply_request_for_current_session(self):
        s = self._current_session()
        if not s or not self.server_ready:
            return

        self.btn_send.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self._current_llm_speed_text = ""
        self._update_header()
        effort = (self._selected_reasoning_effort()) if _is_qwen4_model(self.loaded_model_path) else None
        mode_label = dict((v, k) for k, v in _QWEN4_EFFORTS).get(effort, "")
        self._set_status(f"Generating… ({mode_label})" if mode_label else "Generating…", "loading")

        pending_update = self._pending_generation_update if isinstance(self._pending_generation_update, dict) else None
        if pending_update and str(pending_update.get("session_id") or "") == s.id:
            api_messages = self._build_api_messages_until(s, str(pending_update.get("assistant_message_id") or ""))
        else:
            api_messages = self._build_api_messages(s)
        target_session_id = s.id
        self._active_generation_session_id = target_session_id
        self.chat_thread = ChatCompletionThread(
            self.server_url,
            api_messages,
            self.settings_dialog.reply_tokens(),
            self.settings_dialog.sp_temp.value(),
            self.settings_dialog.sp_top_p.value(),
            self.settings_dialog.sp_top_k.value(),
            self.settings_dialog.sp_repeat_penalty.value(),
            self.settings_dialog.sp_generation_timeout.value(),
            self,
            reasoning_effort=effort,
        )
        turn = s.messages
        if pending_update and str(pending_update.get("session_id") or "") == s.id:
            stop = self._find_message_index(s, str(pending_update.get("assistant_message_id") or ""))
            if stop >= 0:
                turn = turn[:stop]
        latest = next((m for m in reversed(turn) if m.get("role") == "user"), {})
        self.chat_thread.video_paths = [a["path"] for a in latest.get("attachments") or []
                                        if a.get("kind") == "video" and a.get("path")]
        self.chat_thread.video_root = self.fv_root
        if self.chat_thread.video_paths:
            self._set_status("Sampling video frames…", "loading")
        self.chat_thread.target_session_id = target_session_id
        self._prepare_stream_voice(self.chat_thread)
        self.chat_thread.succeeded.connect(self._on_chat_succeeded)
        self.chat_thread.failed.connect(self._on_chat_failed)
        self.chat_thread.finished.connect(self._on_chat_finished)
        self.chat_thread.start()

    def _save_generated_images(self, images: List[Dict], prompt_text: str) -> List[Dict]:
        saved: List[Dict] = []
        out_dir = self._assistant_output_dir("image")
        os.makedirs(out_dir, exist_ok=True)
        prompt_stub = _filename_words_from_prompt(prompt_text)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for idx, img in enumerate(images or [], start=1):
            b64_data = str(img.get("data_b64", "") or "").strip()
            if not b64_data:
                continue
            mime = str(img.get("mime", "") or "image/png")
            ext = _mime_to_extension(mime, ".png")
            suffix = f"_{idx}" if len(images or []) > 1 else ""
            filename = f"llama_{prompt_stub}_{stamp}{suffix}{ext}"
            out_path = os.path.join(out_dir, filename)
            raw = base64.b64decode(b64_data)
            with open(out_path, "wb") as f:
                f.write(raw)
            saved.append(_make_attachment_entry(out_path))
        return saved


    def _append_framevision_assistant_reply(self, text: str, thinking: str = "", attachments: Optional[List[Dict[str, Any]]] = None) -> None:
        """Append a deterministic FrameVision Assistant reply to the current chat."""
        s = self._current_session()
        if not s:
            return
        reply = str(text or "").strip()
        if not reply:
            return
        now = datetime.now().isoformat(timespec="seconds")
        mid = str(uuid.uuid4())
        safe_attachments = list(attachments or [])
        s.messages.append({
            "id": mid,
            "role": "assistant",
            "content": reply,
            "thinking": thinking or "",
            "attachments": safe_attachments,
            "timestamp": now,
            "loading": False,
        })
        s.updated_at = now
        self.chat_view.add_message("assistant", reply, thinking or "", attachments=safe_attachments, message_id=mid, loading=False)
        self.chat_view.scroll_to_bottom(force=True)
        self._refresh_chat_list()
        self._update_header()
        self._queue_save()
        self._speak_assistant_answer(reply, s.id, mid)


    # -----------------------------
    # Ace-Step 1.5 music assistant flow
    # -----------------------------
    def _assistant_registry(self) -> Dict[str, Any]:
        path = Path(self.fv_root) / "scripts" / "fv_assistant_image_models.json"
        try:
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8") or "{}")
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
        return {}

    def _ace15_config(self) -> Dict[str, Any]:
        reg = self._assistant_registry()
        tools = reg.get("tools") if isinstance(reg.get("tools"), dict) else {}
        cfg = tools.get("ace_step_15") if isinstance(tools.get("ace_step_15"), dict) else {}
        defaults = cfg.get("defaults") if isinstance(cfg.get("defaults"), dict) else {}
        out = {
            "label": str(cfg.get("label") or "Ace-Step 1.5"),
            "env_win": str(cfg.get("env_win") or "environments/.ace_15/Scripts/python.exe"),
            "env_posix": str(cfg.get("env_posix") or "environments/.ace_15/bin/python"),
            "project_root": str(cfg.get("project_root") or "models/ace_step_15/repo/ACE-Step-1.5"),
            "cli": str(cfg.get("cli") or "models/ace_step_15/repo/ACE-Step-1.5/cli.py"),
            "preset_manager": str(cfg.get("preset_manager") or "presets/setsave/ace15presets/presetmanager.json"),
            "output_dir": str(cfg.get("output_dir") or "output/audio/ace15"),
            "audio_format": str(defaults.get("audio_format") or "mp3"),
            "task_type": str(defaults.get("task_type") or "text2music"),
            "batch_size": int(defaults.get("batch_size", 1) or 1),
            "log_level": str(defaults.get("log_level") or "INFO"),
            "default_backend": str(defaults.get("backend") or "vllm"),
            "default_shift": float(defaults.get("shift", 3.0) or 3.0),
            "sft_steps": int(defaults.get("sft_steps", 60) or 60),
            "base_steps": int(defaults.get("base_steps", 60) or 60),
            "turbo_steps": int(defaults.get("turbo_steps", 20) or 20),
            "preferred_models": list(defaults.get("preferred_models") or ["acestep-v15-sft", "acestep-v15-base", "acestep-v15-turbo"]),
            "lm_model": str(defaults.get("lm_model") or "acestep-5Hz-lm-1.7B"),
            "hide_console": bool(defaults.get("hide_console", True)),
        }
        return out

    def _ace15_env_python(self) -> Path:
        cfg = self._ace15_config()
        return self._root_join(str(cfg.get("env_win") if os.name == "nt" else cfg.get("env_posix")))

    def _ace15_project_root(self) -> Path:
        return self._root_join(str(self._ace15_config().get("project_root") or "models/ace_step_15/repo/ACE-Step-1.5"))

    def _ace15_cli_path(self) -> Path:
        return self._root_join(str(self._ace15_config().get("cli") or "models/ace_step_15/repo/ACE-Step-1.5/cli.py"))

    def _ace15_preset_manager_path(self) -> Path:
        return self._root_join(str(self._ace15_config().get("preset_manager") or "presets/setsave/ace15presets/presetmanager.json"))

    def _ace15_output_dir(self) -> Path:
        # Music generated from chat is intentionally fixed to the clean default folder.
        return Path(_llama_default_output_dir(self.fv_root, "audio"))

    def _ace15_load_presets(self) -> Dict[str, Any]:
        pending=getattr(self,"_pending_ace15_music_request",None) or {}
        if pending.get("music_engine")=="ace_music_flash":
            try:
                from helpers.assistant_media_backends import settings
                data=settings(self.fv_root,"aceflashpresets/flash_presetmanager.json")
                genres=data.get("genres")
                if isinstance(genres,dict) and genres:
                    for group in genres.values():
                        for preset in group.get("subgenres",{}).values():
                            if isinstance(preset,dict):
                                preset.setdefault("caption",preset.get("prompt",""))
                                musical=preset.get("musical")
                                if isinstance(musical,dict):
                                    for key,value in musical.items(): preset.setdefault(key,value)
                    return data
            except Exception:
                pass
        path = self._ace15_preset_manager_path()
        try:
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8") or "{}")
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
        return {"version": 1, "genres": {}}

    def _ace15_genres_dict(self) -> Dict[str, Any]:
        data = self._ace15_load_presets()
        genres = data.get("genres") if isinstance(data.get("genres"), dict) else {}
        return genres if isinstance(genres, dict) else {}

    def _ace15_sanitize_filename_part(self, value: str) -> str:
        s = re.sub(r"[^A-Za-z0-9._ -]+", "_", str(value or "")).strip(" ._-+")
        s = re.sub(r"\s+", "_", s)
        return s[:80] or ""

    def _ace15_normalize_text(self, value: str) -> str:
        s = str(value or "").lower()
        s = re.sub(r"[^a-z0-9]+", " ", s)
        return re.sub(r"\s+", " ", s).strip()

    def _ace15_music_intent(self, text: str) -> bool:
        low = self._ace15_normalize_text(text)
        if not low:
            return False
        if re.search(r"\b(image|picture|photo|render|drawing|upscale|edit image)\b", low):
            return False
        action = bool(re.search(r"\b(create|generate|make|compose|queue|start|write|produce)\b", low))
        music = bool(re.search(r"\b(music|song|track|beat|instrumental|rap|hip hop|house|techno|rock|reggae|pop|jazz|metal|lyrics)\b", low))
        if action and music:
            return True
        return bool(re.search(r"\b(i want|new)\s+(some\s+)?(music|song|track|beat)\b", low))

    def _ace15_yes_no(self, text: str) -> str:
        low = self._ace15_normalize_text(text)
        if low in {"yes", "y", "yeah", "yep", "sure", "ok", "okay"} or low.startswith("yes "):
            return "yes"
        if low in {"no", "n", "nope", "nah"} or low.startswith("no "):
            return "no"
        return ""

    def _ace15_parse_lyrics_mode(self, text: str) -> str:
        low = self._ace15_normalize_text(text)
        if re.search(r"\b(instrumental|no lyrics|without lyrics|no vocal|no vocals)\b", low):
            return "instrumental"
        if re.search(r"\b(lyrics|with lyrics|vocals|vocal|sing|rap)\b", low):
            return "lyrics"
        return ""

    def _ace15_parse_duration_seconds(self, text: str) -> int:
        raw = str(text or "").strip().lower().replace(",", ".")
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:minutes|minute|min|mins|m)\b", raw)
        if m:
            return int(max(5, min(600, round(float(m.group(1)) * 60))))
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:seconds|second|sec|secs|s)\b", raw)
        if m:
            return int(max(5, min(600, round(float(m.group(1))))))
        m = re.search(r"\b(\d{1,2})\s*[:.]\s*(\d{2})\b", raw)
        if m:
            return int(max(5, min(600, int(m.group(1)) * 60 + int(m.group(2)))))
        m = re.search(r"\b(\d{2,3})\b", raw)
        if m:
            n = int(m.group(1))
            if 5 <= n <= 600:
                return n
        return 0

    def _ace15_parse_bpm(self, text: str) -> int:
        raw = str(text or "").strip().lower().replace(",", ".")
        if not raw:
            return 0
        if raw in {"auto", "automatic", "default", "skip", "no", "none", "not sure"}:
            return -1
        m = re.search(r"(\d{2,3})(?:\.\d+)?\s*(?:bpm|beats\s+per\s+minute)?\b", raw)
        if not m:
            return 0
        bpm = int(m.group(1))
        if 40 <= bpm <= 220:
            return bpm
        return 0

    def _ace15_bpm_help_text(self) -> str:
        return (
            "What BPM should it use? You can also say `auto` if you are not sure.\n\n"
            "Average examples:\n"
            "- Rap / hip hop: about 80-100 BPM\n"
            "- House: about 120-128 BPM\n"
            "- Rock: about 110-150 BPM"
        )

    def _ace15_find_genre(self, text: str) -> str:
        genres = self._ace15_genres_dict()
        q = self._ace15_normalize_text(text)
        if not q:
            return ""
        best = (0, "")
        q_words = set(q.split())
        for g in genres.keys():
            gn = self._ace15_normalize_text(g)
            if not gn:
                continue
            score = 0
            gn_words = set(gn.split())
            if gn == q:
                score += 100
            elif q_words and q_words.issubset(gn_words):
                score += 45
            elif gn_words and gn_words.issubset(q_words):
                score += 40
            elif len(q) >= 5 and (gn in q or q in gn):
                score += 25
            score += len(q_words.intersection(gn_words)) * 12
            if score > best[0]:
                best = (score, g)
        return best[1] if best[0] >= 40 else ""

    def _ace15_subgenres_for_genre(self, genre: str) -> Dict[str, Any]:
        gd = self._ace15_genres_dict().get(str(genre or "")) or {}
        subs = gd.get("subgenres") if isinstance(gd, dict) else {}
        return subs if isinstance(subs, dict) else {}

    def _ace15_find_subgenre(self, text: str, genre: str = "") -> Tuple[str, str]:
        matches = self._ace15_music_match_candidates(text, genre=genre, include_genres=False, include_subgenres=True, limit=1)
        if not matches:
            return "", ""
        m = matches[0]
        return (str(m.get("genre") or ""), str(m.get("subgenre") or "")) if int(m.get("score") or 0) >= 40 else ("", "")

    def _ace15_music_match_candidates(self, text: str, genre: str = "", include_genres: bool = True, include_subgenres: bool = True, limit: int = 8) -> List[Dict[str, Any]]:
        genres = self._ace15_genres_dict()
        q = self._ace15_normalize_text(text)
        if not q:
            return []
        q_words = set(q.split())

        def _score_name(name: str, caption: str = "") -> int:
            nn = self._ace15_normalize_text(name)
            if not nn:
                return 0
            n_words = set(nn.split())
            score = 0
            if nn == q:
                score += 120
            elif q_words and q_words.issubset(n_words):
                score += 65
            elif n_words and n_words.issubset(q_words):
                score += 55
            elif len(q) >= 5 and (nn in q or q in nn):
                score += 45
            score += len(q_words.intersection(n_words)) * 18
            try:
                ratio = difflib.SequenceMatcher(None, q, nn).ratio()
                if ratio >= 0.82:
                    score += int(ratio * 35)
                elif ratio >= 0.72 and len(q) >= 4:
                    score += int(ratio * 18)
            except Exception:
                pass
            cap = self._ace15_normalize_text(caption)
            if q_words and cap:
                score += min(18, len(q_words.intersection(set(cap.split()))) * 3)
            return int(score)

        out: List[Dict[str, Any]] = []
        if include_genres:
            for g in genres.keys():
                score = _score_name(str(g or ""))
                if score >= 35:
                    out.append({"kind": "genre", "genre": str(g), "subgenre": "", "score": score, "label": str(g)})

        if include_subgenres:
            genre_items = []
            if genre:
                genre_items = [(genre, {"subgenres": self._ace15_subgenres_for_genre(genre)})]
            else:
                genre_items = list(genres.items())
            for g, gd in genre_items:
                subs = (gd or {}).get("subgenres") if isinstance(gd, dict) else {}
                if not isinstance(subs, dict):
                    continue
                for sub, payload in subs.items():
                    cap = str((payload or {}).get("caption") or "") if isinstance(payload, dict) else ""
                    score = _score_name(str(sub or ""), cap)
                    if score >= 35:
                        out.append({"kind": "subgenre", "genre": str(g), "subgenre": str(sub), "score": score, "label": f"{g} / {sub}"})

        # Deduplicate by visible label while preserving best score.
        best_by_label: Dict[str, Dict[str, Any]] = {}
        for item in out:
            label = str(item.get("label") or "")
            if not label:
                continue
            old = best_by_label.get(label)
            if old is None or int(item.get("score") or 0) > int(old.get("score") or 0):
                best_by_label[label] = item
        out = list(best_by_label.values())
        out.sort(key=lambda m: (-int(m.get("score") or 0), str(m.get("label") or "").lower()))
        return out[:max(1, int(limit or 8))]

    def _ace15_match_choices_text(self, matches: List[Dict[str, Any]]) -> str:
        lines = []
        for i, item in enumerate(matches or [], 1):
            label = str(item.get("label") or item.get("genre") or item.get("subgenre") or "").strip()
            if label:
                lines.append(f"{i}. `{label}`")
        return "\n".join(lines)

    def _ace15_select_match_from_reply(self, text: str, matches: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        raw = str(text or "").strip()
        low = self._ace15_normalize_text(raw)
        if not matches:
            return None
        if low in {"yes", "y", "correct", "that", "that one", "first", "1"}:
            return matches[0]
        m = re.search(r"\b(\d{1,2})\b", raw)
        if m:
            try:
                idx = int(m.group(1)) - 1
                if 0 <= idx < len(matches):
                    return matches[idx]
            except Exception:
                pass
        best = None
        best_score = 0
        for item in matches:
            label = self._ace15_normalize_text(str(item.get("label") or ""))
            genre = self._ace15_normalize_text(str(item.get("genre") or ""))
            sub = self._ace15_normalize_text(str(item.get("subgenre") or ""))
            score = 0
            if low and low in {label, genre, sub}:
                score = 100
            elif low and any(low == part for part in label.replace("/", " ").split()):
                score = 80
            elif len(low) >= 4 and low and (low in label or label in low):
                score = 55
            if score > best_score:
                best_score = score
                best = item
        return best if best_score >= 55 else None

    def _ace15_apply_music_match(self, state: Dict[str, Any], match: Dict[str, Any]) -> str:
        kind = str(match.get("kind") or "")
        genre = str(match.get("genre") or "").strip()
        sub = str(match.get("subgenre") or "").strip()
        if kind == "subgenre" and genre and sub:
            state["genre"] = genre
            state["subgenre"] = sub
            state["preset"] = self._ace15_preset_payload(genre, sub)
            state["stage"] = "duration"
            self._set_pending_ace15_music_state(state)
            return f"Okay, `{genre} / {sub}`. How long should it be? Example: 3 minutes."
        if genre:
            state["genre"] = genre
            subs_txt = self._ace15_list_subgenres(genre)
            if subs_txt == "no subgenres found":
                state["subgenre"] = "Custom"
                state["stage"] = "caption"
                self._set_pending_ace15_music_state(state)
                return f"I found `{genre}`, but no subgenre presets. Describe the music style you want, for example: instruments, tempo/BPM, mood, vocal style, and anything to avoid."
            state["stage"] = "subgenre"
            self._set_pending_ace15_music_state(state)
            return f"I found `{genre}`. Subgenres: {subs_txt}.\n\nWhich one? If none of these fit, describe the style instead."
        state["genre"] = str(state.get("genre") or "Custom")
        state["subgenre"] = "Custom"
        state["stage"] = "caption"
        self._set_pending_ace15_music_state(state)
        return "Describe the music style you want, for example: instruments, tempo/BPM, mood, vocal style, and anything to avoid."

    def _ace15_list_genres(self) -> str:
        names = sorted(self._ace15_genres_dict().keys(), key=lambda s: s.lower())
        return ", ".join(names) if names else "no genres found"

    def _ace15_list_subgenres(self, genre: str) -> str:
        subs = sorted(self._ace15_subgenres_for_genre(genre).keys(), key=lambda s: s.lower())
        return ", ".join(subs) if subs else "no subgenres found"

    def _ace15_preset_payload(self, genre: str, subgenre: str) -> Dict[str, Any]:
        payload = self._ace15_subgenres_for_genre(genre).get(subgenre) or {}
        return dict(payload) if isinstance(payload, dict) else {}

    def _ace15_default_music_preset(self, caption: str = "") -> Dict[str, Any]:
        cfg = self._ace15_config()
        return {
            "caption": str(caption or "").strip(),
            "backend": str(cfg.get("default_backend") or "vllm"),
            "shift": float(cfg.get("default_shift") or 3.0),
            "thinking": True,
            "parallel_thinking": True,
            "enable_lm": True,
            "lm_enhance_prompt": True,
            "use_cot_caption": True,
            "use_cot_language": True,
            "use_cot_metas": True,
            "use_cot_lyrics": False,
            "lm_model_path": str(cfg.get("lm_model") or "acestep-5Hz-lm-1.7B"),
            "infer_method": "ode",
        }

    def _ace15_model_dir_has_files(self, model_name: str) -> bool:
        try:
            p = self._ace15_project_root() / "checkpoints" / str(model_name or "")
            return p.exists() and p.is_dir() and any(p.iterdir())
        except Exception:
            return False

    def _ace15_choose_main_model(self) -> Tuple[str, int]:
        cfg = self._ace15_config()
        prefs = [str(x) for x in (cfg.get("preferred_models") or []) if str(x or "").strip()]
        if not prefs:
            prefs = ["acestep-v15-sft", "acestep-v15-base", "acestep-v15-turbo"]
        for name in prefs:
            if self._ace15_model_dir_has_files(name):
                low = name.lower()
                if "turbo" in low:
                    return name, int(cfg.get("turbo_steps") or 20)
                if "base" in low:
                    return name, int(cfg.get("base_steps") or 60)
                return name, int(cfg.get("sft_steps") or 60)
        first = prefs[0]
        return first, int(cfg.get("sft_steps") or 60)

    def _ace15_toml_escape_str(self, value: str) -> str:
        s = str(value or "").replace("\r\n", "\n").replace("\r", "\n")
        s = s.replace("\\", "\\\\").replace('"', '\\"')
        return s.replace("\n", "\\n")

    def _ace15_toml_dumps_flat(self, data: Dict[str, Any]) -> str:
        lines = []
        for k, v in data.items():
            if v is None:
                continue
            if isinstance(v, bool):
                val = "true" if v else "false"
            elif isinstance(v, int):
                val = str(v)
            elif isinstance(v, float):
                val = ("%.6f" % v).rstrip("0").rstrip(".") or "0"
            else:
                val = f'"{self._ace15_toml_escape_str(str(v))}"'
            lines.append(f"{k} = {val}")
        return "\n".join(lines) + "\n"

    def _ace15_preset_get(self, preset: Dict[str, Any], *names, default=None):
        for name in names:
            if name in preset and preset.get(name) not in (None, ""):
                return preset.get(name)
        return default

    def _ace15_write_config(self, state: Dict[str, Any]) -> Path:
        cfg = self._ace15_config()
        out_dir = self._ace15_output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        title_hint = self._ace15_sanitize_filename_part(str(state.get("title") or ""))
        suffix = f"_{title_hint}" if title_hint else ""
        cfg_path = out_dir / f"ace_step_chat_{ts}{suffix}.toml"
        preset = dict(state.get("preset") or {})
        main_model, steps = self._ace15_choose_main_model()
        lm_model = str(self._ace15_preset_get(preset, "lm_model_path", "lm_model", default=cfg.get("lm_model") or "acestep-5Hz-lm-1.7B"))
        backend = str(self._ace15_preset_get(preset, "backend", default=cfg.get("default_backend") or "vllm"))
        infer_method = str(self._ace15_preset_get(preset, "infer_method", default="ode"))
        if infer_method.lower() == "auto":
            infer_method = ""
        lyrics_mode = str(state.get("lyrics_mode") or "instrumental")
        lyrics_text = str(state.get("lyrics") or "").strip()
        instrumental = lyrics_mode == "instrumental"
        caption = str(self._ace15_preset_get(preset, "caption", default=state.get("caption") or "")).strip()
        neg = str(self._ace15_preset_get(preset, "lm_negative_prompt", "negatives", default="")).strip()
        config = {
            "project_root": str(self._ace15_project_root().resolve()),
            "backend": backend,
            "log_level": str(cfg.get("log_level") or "INFO"),
            "device": "auto",
            "shift": float(self._ace15_preset_get(preset, "shift", default=cfg.get("default_shift") or 3.0) or 3.0),
            "save_dir": str(out_dir.resolve()),
            "audio_format": str(cfg.get("audio_format") or "mp3"),
            "task_type": str(cfg.get("task_type") or "text2music"),
            "caption": caption,
            "duration": float(state.get("duration") or 60.0),
            "batch_size": int(cfg.get("batch_size") or 1),
            "num_outputs": int(cfg.get("batch_size") or 1),
            "output_count": int(cfg.get("batch_size") or 1),
            "num_samples": int(cfg.get("batch_size") or 1),
            "seed": int(state.get("seed") or random.randint(1, 2147483647)),
            "inference_steps": int(steps),
            "main_model_path": main_model,
            "config_path": main_model,
            "main_model": main_model,
            "dit_model": main_model,
            "lm_model_path": lm_model,
            "lm_model": lm_model,
            "instrumental": bool(instrumental),
            "lyrics": "[Instrumental]" if instrumental else (lyrics_text or None),
            "use_cot_lyrics": False,
        }
        if infer_method:
            config["infer_method"] = infer_method
        for key, aliases in {
            "bpm": ("bpm",),
            "timesignature": ("timesignature", "time_sig"),
            "keyscale": ("keyscale", "key_scale"),
            "vocal_language": ("vocal_language",),
            "guidance_scale": ("guidance_scale", "guidance"),
            "thinking": ("thinking",),
            "parallel_thinking": ("parallel_thinking",),
            "enable_lm": ("enable_lm",),
            "use_cot_caption": ("use_cot_caption", "lm_enhance_prompt"),
            "use_cot_language": ("use_cot_language",),
            "use_cot_metas": ("use_cot_metas",),
            "lm_temperature": ("lm_temperature",),
            "lm_top_p": ("lm_top_p",),
            "lm_top_k": ("lm_top_k",),
            "offload_to_cpu": ("offload_to_cpu",),
            "offload_dit_to_cpu": ("offload_dit_to_cpu",),
            "use_flash_attention": ("use_flash_attention",),
        }.items():
            val = self._ace15_preset_get(preset, *aliases, default=None)
            if val not in (None, "", "auto"):
                config[key] = val
        if "bpm" not in config:
            try:
                state_bpm = int(state.get("bpm") or 0)
            except Exception:
                state_bpm = 0
            if state_bpm > 0:
                config["bpm"] = state_bpm
        if neg:
            config["lm_negative_prompt"] = neg
        clean = {k: v for k, v in config.items() if v is not None}
        cfg_path.write_text(self._ace15_toml_dumps_flat(clean), encoding="utf-8")
        return cfg_path

    def _assistant_chat_only_results_enabled(self) -> bool:
        try:
            chk = getattr(self.settings_dialog, "chk_results_chat_only", None)
            if chk is not None and hasattr(chk, "isChecked"):
                return bool(chk.isChecked())
        except Exception:
            pass
        try:
            data = _load_json(self.settings_path, {})
            if isinstance(data, dict):
                return bool(data.get("assistant_results_chat_only", True))
        except Exception:
            pass
        return True

    def _assistant_chat_result_flags(self) -> Dict[str, Any]:
        return {
            "assistant_origin": "llama_chat",
            "assistant_chat_only": bool(self._assistant_chat_only_results_enabled()),
        }

    def _queue_ace15_music(self, state: Dict[str, Any]) -> Tuple[bool, str, str]:
        from helpers.assistant_media_backends import music_engine, queue_music
        state.setdefault("music_engine","ace_step_15" if getattr(self,"_assistant_remote_wizard",False) else music_engine(self.fv_root))
        if state["music_engine"] != "ace_step_15":
            try:
                return queue_music(self.fv_root,state,self._assistant_chat_result_flags())
            except Exception as exc:
                return False,str(exc),""
        env_py = self._ace15_env_python()
        cli_py = self._ace15_cli_path()
        project_root = self._ace15_project_root()
        if not env_py.exists():
            return False, f"Ace-Step environment python was not found: {env_py}", ""
        if not cli_py.exists():
            return False, f"Ace-Step CLI was not found: {cli_py}", ""
        if not project_root.exists():
            return False, f"Ace-Step project root was not found: {project_root}", ""
        cfg_path = self._ace15_write_config(state)
        out_dir = self._ace15_output_dir()
        title = str(state.get("title") or "").strip()
        sub = str(state.get("subgenre") or "Custom").strip() or "Custom"
        seed = int(state.get("seed") or 0)
        label_title = title or sub
        label = f"Ace-Step 1.5: {label_title}" + (f" (seed {seed})" if seed else "")
        args = {
            "label": label,
            "env_python": str(env_py.resolve()),
            "cli_py": str(cli_py.resolve()),
            "project_root": str(project_root.resolve()),
            "cfg_path": str(cfg_path.resolve()),
            "hide_console": bool(self._ace15_config().get("hide_console", True)),
        }
        try:
            args.update(self._assistant_chat_result_flags())
        except Exception:
            pass
        try:
            from helpers.queue_adapter import enqueue_tool_job  # type: ignore
            enqueue_tool_job(job_type="ace_step_15", input_path="", out_dir=str(out_dir.resolve()), args=args, priority=620)
            return True, str(cfg_path.resolve()), str(out_dir.resolve())
        except Exception:
            job = {
                "id": uuid.uuid4().hex,
                "type": "tool",
                "job_type": "ace_step_15",
                "title": label,
                "name": label,
                "category": "music",
                "engine": "ace_step_15",
                "input_path": "",
                "out_dir": str(out_dir.resolve()),
                "args": args,
                "priority": 620,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "status": "pending",
            }
            ok = self._assistant_write_pending_job(job)
            return ok, str(cfg_path.resolve()) if ok else "Could not write Ace-Step job to jobs/pending.", str(out_dir.resolve())

    # ----------------------------- strict wizard start triggers -----------------------------
    def _wizard_first_nonempty_line(self, text: str) -> str:
        """Return the first non-empty user-visible line for strict wizard routing."""
        for line in str(text or "").splitlines():
            line = line.strip()
            if line:
                return line
        return ""

    def _wizard_normalize_first_line(self, text: str) -> str:
        line = self._wizard_first_nonempty_line(text).lower()
        line = re.sub(r"[`*_#>\"']+", "", line).strip()
        line = re.sub(r"\s+", " ", line)
        return line

    def _wizard_first_line_has_prefix(self, text: str, prefixes: List[str]) -> bool:
        """
        Wizard/action routes must be explicit commands on the first non-empty line.
        Tool words mentioned later in a long prompt/template are normal chat text.
        """
        line = self._wizard_normalize_first_line(text)
        if not line:
            return False
        for prefix in prefixes:
            p = self._ace15_normalize_text(prefix)
            if not p:
                continue
            if line == p:
                return True
            if line.startswith(p + " ") or line.startswith(p + ":") or line.startswith(p + " -"):
                rest = line[len(p):].strip(" :-\t")
                # Prompt/template-writing requests are text tasks, not FrameVision job requests.
                if rest and re.match(r"^(prompt|prompts|template|instruction|instructions|how to|guide|help)\b", rest):
                    return False
                return True
        return False

    def _is_framevision_wizard_start_command(self, text: str) -> bool:
        """True for explicit first-line FrameVision wizard commands or pending router wizards."""
        try:
            router = getattr(self, "_fv_assistant_router", None)
            if router is not None:
                state = router._load_state()
                if isinstance(state, dict) and state.get("pending_intent") in {"text_to_image", "image_edit", "ltx_video"}:
                    return True
        except Exception:
            pass
        return self._wizard_first_line_has_prefix(text, [
            "create an image",
            "create image",
            "edit an image",
            "edit image",
            "edit this image",
            "upscale image",
            "upscale video",
            "create a video",
            "create video",
            "make a video",
            "make video",
            "generate a video",
            "generate video",
            "create music",
        ])

    def _is_ace15_music_start_command(self, text: str) -> bool:
        return self._wizard_first_line_has_prefix(text, ["create music","create a song","create song","generate music","make music","make a song"])

    def _is_seedvr2_upscale_start_command(self, text: str) -> bool:
        return self._wizard_first_line_has_prefix(text, ["upscale image", "upscale video","upscale this image","upscale this video","upscale"])

    # ----------------------------- wizard undo trigger words -----------------------------
    def _wizard_is_cancel_command(self, text: str) -> bool:
        return self._ace15_normalize_text(text) in {"cancel", "cancel it", "stop", "nevermind", "never mind"}

    def _wizard_is_undo_command(self, text: str) -> bool:
        return self._ace15_normalize_text(text) in {"undo", "go back", "back", "one step back", "previous", "previous step"}

    def _wizard_clone_state(self, state: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return json.loads(json.dumps(state or {}, ensure_ascii=False))
        except Exception:
            return dict(state or {})

    def _wizard_state_without_undo(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in dict(state or {}).items() if k not in {"_undo_stack"}}

    def _set_pending_ace15_music_state(self, state: Optional[Dict[str, Any]]) -> None:
        if state is None:
            self._pending_ace15_music_request = None
            return
        new_state = dict(state or {})
        old_state = self._pending_ace15_music_request
        if isinstance(old_state, dict):
            old_clean = self._wizard_state_without_undo(old_state)
            new_clean = self._wizard_state_without_undo(new_state)
            if old_clean and old_clean != new_clean:
                stack = old_state.get("_undo_stack") if isinstance(old_state.get("_undo_stack"), list) else []
                if not stack or stack[-1] != old_clean:
                    stack = list(stack) + [old_clean]
                new_state["_undo_stack"] = stack[-20:]
        self._pending_ace15_music_request = new_state

    def _set_pending_seedvr2_state(self, state: Optional[Dict[str, Any]]) -> None:
        if state is None:
            self._pending_seedvr2_request = None
            return
        new_state = dict(state or {})
        old_state = self._pending_seedvr2_request
        if isinstance(old_state, dict):
            old_clean = self._wizard_state_without_undo(old_state)
            new_clean = self._wizard_state_without_undo(new_state)
            if old_clean and old_clean != new_clean:
                stack = old_state.get("_undo_stack") if isinstance(old_state.get("_undo_stack"), list) else []
                if not stack or stack[-1] != old_clean:
                    stack = list(stack) + [old_clean]
                new_state["_undo_stack"] = stack[-20:]
        self._pending_seedvr2_request = new_state

    def _ace15_question_for_state(self, state: Dict[str, Any]) -> str:
        stage = str((state or {}).get("stage") or "")
        if stage == "lyrics_mode":
            return "Do you want lyrics or instrumental music?"
        if stage == "lyrics_text":
            return "Do you have lyrics ready? Paste them in the chat. You can also say `undo` or `cancel`."
        if stage == "genre":
            return f"What genre?\n\nAvailable genres: {self._ace15_list_genres()}."
        if stage == "genre_confirm":
            matches = state.get("genre_candidates") if isinstance(state.get("genre_candidates"), list) else []
            choices = self._ace15_match_choices_text(matches)
            return "Please choose one of these by number/name, or describe a custom style:" + ("\n" + choices if choices else "")
        if stage == "subgenre":
            return f"Subgenres: {self._ace15_list_subgenres(str(state.get('genre') or ''))}.\n\nWhich one? If none of these fit, describe the style instead."
        if stage == "caption":
            return "Describe the music style you want, for example: instruments, tempo/BPM, mood, vocal style, and anything to avoid."
        if stage == "duration":
            return "How long should it be? Example: `3 minutes`, `180 seconds`, or `2:30`."
        if stage == "title":
            return "Optional title for the track? Type `default` to skip."
        return "Restored the previous Ace-Step music step."

    def _seedvr2_question_for_state(self, state: Dict[str, Any]) -> str:
        stage = str((state or {}).get("stage") or "")
        source_kind = str((state or {}).get("source_kind") or "image")
        if stage == "choose_model":
            families = list((state or {}).get("families") or [])
            opts = ", ".join(families) if families else "3B"
            return f"Please choose one of these SeedVR2 model groups: {opts}."
        if stage == "choose_resolution":
            allowed = [720, 1080, 1440] if source_kind == "video" else self._seedvr2_config().get("resolutions", [1080, 1440, 2160])
            return f"Choose the target resolution: {', '.join(str(x) + 'p' for x in allowed)}."
        return "Restored the previous SeedVR2 upscale step."

    def _undo_ace15_music_state(self, state: Dict[str, Any]) -> bool:
        stack = state.get("_undo_stack") if isinstance(state.get("_undo_stack"), list) else []
        if not stack:
            self._append_framevision_assistant_reply("Nothing to undo in this music wizard yet. Type `cancel` to stop it.")
            return True
        prev = dict(stack.pop() or {})
        prev["_undo_stack"] = stack
        self._pending_ace15_music_request = prev
        self._append_framevision_assistant_reply("Undone one step.\n\n" + self._ace15_question_for_state(prev))
        try:
            self._set_status("Waiting for Ace-Step music details", "ready")
        except Exception:
            pass
        return True

    def _undo_seedvr2_state(self, state: Dict[str, Any]) -> bool:
        stack = state.get("_undo_stack") if isinstance(state.get("_undo_stack"), list) else []
        if not stack:
            self._append_framevision_assistant_reply("Nothing to undo in this upscale wizard yet. Type `cancel` to stop it.")
            return True
        prev = dict(stack.pop() or {})
        prev["_undo_stack"] = stack
        self._pending_seedvr2_request = prev
        self._append_framevision_assistant_reply("Undone one step.\n\n" + self._seedvr2_question_for_state(prev))
        try:
            self._set_status("Waiting for SeedVR2 details", "ready")
        except Exception:
            pass
        return True

    def _start_ace15_music_flow(self, requested_text: str = ""):
        from helpers.assistant_media_backends import music_engine,LABELS
        engine="ace_step_15" if getattr(self,"_assistant_remote_wizard",False) else music_engine(self.fv_root,requested_text)
        mode = self._ace15_parse_lyrics_mode(requested_text)
        self._append_framevision_assistant_reply(f"Music model: {LABELS[engine]}. You can request another model by saying use ACE Flash, use ACE-Step or use YuE2." + (" YuE2 uses natural song length, not an exact duration." if engine=="yue2" else ""))
        self._set_pending_ace15_music_state({
            "music_engine": engine,
            "stage": "lyrics_text" if mode == "lyrics" else "genre" if mode == "instrumental" else "lyrics_mode",
            "lyrics_mode": mode,
            "lyrics": "",
            "genre": "",
            "subgenre": "",
            "duration": 0,
            "title": "",
            "seed": random.randint(1, 2147483647),
        })
        if mode == "lyrics":
            self._append_framevision_assistant_reply("Do you have lyrics ready? Paste them in the chat. You can also say `undo` or `cancel`.")
        elif mode == "instrumental":
            self._append_framevision_assistant_reply(f"Instrumental selected. What genre?\n\nAvailable genres: {self._ace15_list_genres()}.")
        else:
            self._append_framevision_assistant_reply("Do you want lyrics or instrumental music? You can also say `undo` or `cancel`.")
        try:
            self._set_status("Waiting for Ace-Step music details", "ready")
        except Exception:
            pass

    def _handle_pending_ace15_music_message(self, text: str) -> bool:
        state = getattr(self, "_pending_ace15_music_request", None)
        if not isinstance(state, dict):
            return False
        raw = str(text or "").strip()
        low = self._ace15_normalize_text(raw)
        if not raw:
            return True
        if self._wizard_is_undo_command(raw):
            return self._undo_ace15_music_state(state)
        if self._wizard_is_cancel_command(raw):
            self._set_pending_ace15_music_state(None)
            self._append_framevision_assistant_reply("Cancelled the pending Ace-Step music request.")
            try:
                self._set_status("Ready", "ready")
            except Exception:
                pass
            return True
        state = self._wizard_clone_state(state)
        stage = str(state.get("stage") or "")
        if not getattr(self,"_assistant_remote_wizard",False) and re.fullmatch(r"(?:use|switch to)\s+(?:ace(?:[ -]?music)?(?:\s+v1)?\s+flash|ace[ -]?step(?:\s+1\.5)?|yue\s*2)",raw,re.I):
            from helpers.assistant_media_backends import music_engine,LABELS
            state["music_engine"]=music_engine(self.fv_root,raw)
            self._set_pending_ace15_music_state(state)
            self._append_framevision_assistant_reply("Using "+LABELS[state["music_engine"]]+". "+self._ace15_question_for_state(state))
            return True
        if stage == "lyrics_mode":
            mode = self._ace15_parse_lyrics_mode(raw)
            if not mode:
                self._append_framevision_assistant_reply("Please choose: lyrics or instrumental. You can also say cancel.")
                return True
            state["lyrics_mode"] = mode
            if mode == "lyrics":
                state["stage"] = "lyrics_text"
                self._set_pending_ace15_music_state(state)
                self._append_framevision_assistant_reply("Ok, paste the lyrics in the chat.")
                return True
            state["stage"] = "genre"
            self._set_pending_ace15_music_state(state)
            self._append_framevision_assistant_reply(f"Instrumental selected. What genre?\n\nAvailable genres: {self._ace15_list_genres()}.")
            return True
        if stage == "lyrics_text":
            state["lyrics"] = raw
            state["stage"] = "genre"
            self._set_pending_ace15_music_state(state)
            self._append_framevision_assistant_reply(f"Lyrics received. What genre?\n\nAvailable genres: {self._ace15_list_genres()}.")
            return True
        if stage == "genre_confirm":
            matches = state.get("genre_candidates") if isinstance(state.get("genre_candidates"), list) else []
            chosen = self._ace15_select_match_from_reply(raw, matches)
            if chosen is None:
                if low in {"no", "none", "custom", "something else", "other"}:
                    state["genre"] = "Custom"
                    state["subgenre"] = "Custom"
                    state["stage"] = "caption"
                    self._set_pending_ace15_music_state(state)
                    self._append_framevision_assistant_reply("Describe the music style you want, for example: instruments, tempo/BPM, mood, vocal style, and anything to avoid.")
                    return True
                choices = self._ace15_match_choices_text(matches)
                self._append_framevision_assistant_reply(f"Please choose one of these by number/name, or describe a custom style:\n{choices}")
                return True
            state.pop("genre_candidates", None)
            self._append_framevision_assistant_reply(self._ace15_apply_music_match(state, chosen))
            return True
        if stage == "subgenre_confirm":
            matches = state.get("subgenre_candidates") if isinstance(state.get("subgenre_candidates"), list) else []
            chosen = self._ace15_select_match_from_reply(raw, matches)
            if chosen is None:
                if low in {"no", "none", "custom", "something else", "other"}:
                    state["subgenre"] = "Custom"
                    state["stage"] = "caption"
                    self._set_pending_ace15_music_state(state)
                    self._append_framevision_assistant_reply("Describe the music style you want, for example: instruments, tempo/BPM, mood, vocal style, and anything to avoid.")
                    return True
                choices = self._ace15_match_choices_text(matches)
                self._append_framevision_assistant_reply(f"Please choose one of these by number/name, or describe a custom style:\n{choices}")
                return True
            state.pop("subgenre_candidates", None)
            self._append_framevision_assistant_reply(self._ace15_apply_music_match(state, chosen))
            return True
        if stage == "genre":
            matches = self._ace15_music_match_candidates(raw, genre="", include_genres=True, include_subgenres=True, limit=8)
            if not matches:
                state["genre"] = raw
                state["subgenre"] = "Custom"
                state["stage"] = "caption"
                self._set_pending_ace15_music_state(state)
                self._append_framevision_assistant_reply("I could not find that in the Ace-Step presets. Describe the music style you want, for example: instruments, tempo/BPM, mood, vocal style, and anything to avoid.")
                return True
            qn = self._ace15_normalize_text(raw)
            exact = [m for m in matches if self._ace15_normalize_text(str(m.get("label") or m.get("genre") or m.get("subgenre") or "")) == qn or self._ace15_normalize_text(str(m.get("genre") or "")) == qn or self._ace15_normalize_text(str(m.get("subgenre") or "")) == qn]
            # For short/ambiguous words such as rap/reggae/trap, never silently jump to a fuzzy subgenre.
            # Ask the user to pick from nearby preset names instead.
            ask_confirm = False
            if len(matches) > 1:
                try:
                    top = int(matches[0].get("score") or 0)
                    second = int(matches[1].get("score") or 0)
                    ask_confirm = (len(qn) <= 6) or (second >= top - 35) or (not exact)
                except Exception:
                    ask_confirm = True
            if ask_confirm:
                state["stage"] = "genre_confirm"
                state["genre_candidates"] = matches
                self._set_pending_ace15_music_state(state)
                choices = self._ace15_match_choices_text(matches)
                first = str(matches[0].get("label") or "")
                self._append_framevision_assistant_reply(f"I think you mean `{first}`, or did you mean one of these?\n{choices}\n\nReply with the number/name, or describe a custom style.")
                return True
            self._append_framevision_assistant_reply(self._ace15_apply_music_match(state, matches[0]))
            return True
        if stage == "subgenre":
            genre_now = str(state.get("genre") or "")
            matches = self._ace15_music_match_candidates(raw, genre=genre_now, include_genres=False, include_subgenres=True, limit=8)
            if not matches:
                state["subgenre"] = "Custom"
                state["stage"] = "caption"
                self._set_pending_ace15_music_state(state)
                self._append_framevision_assistant_reply("I could not find that subgenre in the presets. Describe the music style you want, for example: instruments, tempo/BPM, mood, vocal style, and anything to avoid.")
                return True
            qn = self._ace15_normalize_text(raw)
            exact = [m for m in matches if self._ace15_normalize_text(str(m.get("subgenre") or "")) == qn or self._ace15_normalize_text(str(m.get("label") or "")) == qn]
            ask_confirm = False
            if len(matches) > 1:
                try:
                    top = int(matches[0].get("score") or 0)
                    second = int(matches[1].get("score") or 0)
                    ask_confirm = (len(qn) <= 6) or (second >= top - 35) or (not exact)
                except Exception:
                    ask_confirm = True
            if ask_confirm:
                state["stage"] = "subgenre_confirm"
                state["subgenre_candidates"] = matches
                self._set_pending_ace15_music_state(state)
                choices = self._ace15_match_choices_text(matches)
                first = str(matches[0].get("label") or "")
                self._append_framevision_assistant_reply(f"I think you mean `{first}`, or did you mean one of these?\n{choices}\n\nReply with the number/name, or describe a custom style.")
                return True
            self._append_framevision_assistant_reply(self._ace15_apply_music_match(state, matches[0]))
            return True
        if stage == "caption":
            state["caption"] = raw
            state["preset"] = self._ace15_default_music_preset(raw)
            state["stage"] = "bpm"
            self._set_pending_ace15_music_state(state)
            self._append_framevision_assistant_reply("Got the style description. " + self._ace15_bpm_help_text())
            return True
        if stage == "bpm":
            bpm = self._ace15_parse_bpm(raw)
            if bpm == 0:
                self._append_framevision_assistant_reply(self._ace15_bpm_help_text())
                return True
            state["bpm"] = 0 if bpm < 0 else bpm
            state["stage"] = "duration"
            self._set_pending_ace15_music_state(state)
            self._append_framevision_assistant_reply("BPM set to auto. How long should it be? Example: 3 minutes." if bpm < 0 else f"BPM set to {bpm}. How long should it be? Example: 3 minutes.")
            return True
        if stage == "duration":
            seconds = self._ace15_parse_duration_seconds(raw)
            if seconds <= 0:
                self._append_framevision_assistant_reply("Please give the duration, for example `3 minutes`, `180 seconds`, or `2:30`. You can also say cancel.")
                return True
            if state.get("music_engine")=="ace_music_flash" and not 15<=seconds<=600:
                self._append_framevision_assistant_reply("ACE Flash accepts 15–600 seconds. Please choose a duration in that range.")
                return True
            state["duration"] = seconds
            state["stage"] = "title_yes_no"
            self._set_pending_ace15_music_state(state)
            if state.get("music_engine")=="ace_music_flash":
                return self._finish_ace15_music_flow(state)
            self._append_framevision_assistant_reply("Ok, I have what I need. Do you want a title for the filename?")
            return True
        if stage == "title_yes_no":
            yn = self._ace15_yes_no(raw)
            if yn == "yes":
                state["stage"] = "title_text"
                self._set_pending_ace15_music_state(state)
                self._append_framevision_assistant_reply("What should the filename title be?")
                return True
            if yn == "no":
                state["title"] = ""
                return self._finish_ace15_music_flow(state)
            state["title"] = raw
            return self._finish_ace15_music_flow(state)
        if stage == "title_text":
            state["title"] = raw
            return self._finish_ace15_music_flow(state)
        return True

    def _finish_ace15_music_flow(self, state: Dict[str, Any]) -> bool:
        genre = str(state.get("genre") or "")
        sub = str(state.get("subgenre") or "")
        if not genre or not sub:
            self._append_framevision_assistant_reply("Missing genre/subgenre, so I cannot queue the Ace-Step job yet.")
            return True
        ok, info, out_dir = self._queue_ace15_music(state)
        self._set_pending_ace15_music_state(None)
        from helpers.assistant_media_backends import LABELS
        engine=state.get("music_engine","ace_step_15")
        model_label=LABELS[engine]
        if ok:
            dur = int(float(state.get("duration") or 0))
            title = str(state.get("title") or "").strip()
            title_line = f"\nTitle: `{title}`" if title and engine!="ace_music_flash" else ""
            self._append_framevision_assistant_reply(
                f"Queued {model_label} music: `{genre} / {sub}`"+(f" for {dur} seconds." if engine!="yue2" else " (natural length).")+title_line
            )
            self._track_ace15_music_job(title, genre, sub, float(state.get("duration") or 0), info, out_dir, media_state=state)
            try:
                self._unload_llm_for_queue_job()
            except Exception:
                pass
            try:
                self._set_status("Ace-Step music queued", "ready")
            except Exception:
                pass
        else:
            self._append_framevision_assistant_reply(f"I could not queue {model_label} music.\n\nError: {info}")
            try:
                self._set_status("Ace-Step queue failed", "error")
            except Exception:
                pass
        return True

    def _image_attachment_paths_for_seedvr2(self, attachments: Optional[List[Dict[str, Any]]]) -> List[str]:
        out: List[str] = []
        for att in list(attachments or []):
            try:
                if str(att.get("kind", "") or "") != "image":
                    continue
                path = os.path.abspath(str(att.get("path", "") or ""))
                if path and os.path.isfile(path):
                    out.append(path)
            except Exception:
                pass
        return out

    def _media_attachment_paths_for_seedvr2(self, attachments: Optional[List[Dict[str, Any]]]) -> List[str]:
        out: List[str] = []
        for att in list(attachments or []):
            try:
                kind = str(att.get("kind", "") or "").lower()
                if kind not in {"image", "video"}:
                    continue
                path = os.path.abspath(str(att.get("path", "") or ""))
                if path and os.path.isfile(path):
                    out.append(path)
            except Exception:
                pass
        return out

    def _looks_like_seedvr2_upscale_request(self, text: str, attachments: Optional[List[Dict[str, Any]]]) -> bool:
        low = str(text or "").strip().lower()
        if not low:
            return False
        if not self._is_seedvr2_upscale_start_command(text):
            return False
        if not self._media_attachment_paths_for_seedvr2(attachments):
            return False
        return bool(re.search(r"\b(upscale|upscaler|seed\s*vr\s*2|seedvr2|enlarge|increase\s+resolution)\b", low, flags=re.IGNORECASE))

    def _seedvr2_requested_family_from_text(self, text: str, families: List[str]) -> str:
        low = str(text or "").strip().lower()
        fams = list(families or [])
        for fam in fams:
            n = fam.lower()
            if n in low or n.replace("b", " billion") in low:
                return fam
        if any(tok in low for tok in ("lighter", "less vram", "low vram", "fast", "faster", "small")):
            ranked = [fam for fam in self._seedvr2_config().get("model_families_order", ["3B", "7B", "9B"]) if fam in fams]
            return ranked[0] if ranked else ""
        if any(tok in low for tok in ("best", "quality", "heavy", "heavier", "large", "bigger", "big")):
            ranked = [fam for fam in self._seedvr2_config().get("model_families_order", ["3B", "7B", "9B"]) if fam in fams]
            return ranked[-1] if ranked else ""
        return ""


    def _set_stop_talking_visible(self, visible: bool) -> None:
        try:
            btn = getattr(self, "btn_stop_talking", None)
            if btn is not None:
                btn.setVisible(bool(visible))
        except Exception:
            pass

    def _retire_nano_thread(self, th: Optional[NanoTtsThread]) -> None:
        """Keep canceled Nano Edge threads alive until they finish, so Qt cannot destroy a running thread."""
        if th is None:
            return
        try:
            retired = getattr(self, "_retired_nano_threads", None)
            if retired is None:
                self._retired_nano_threads = []
                retired = self._retired_nano_threads
            if th not in retired:
                retired.append(th)
        except Exception:
            pass

    def _forget_retired_nano_thread(self, th: Optional[NanoTtsThread]) -> None:
        try:
            retired = getattr(self, "_retired_nano_threads", None)
            if isinstance(retired, list) and th in retired:
                retired.remove(th)
        except Exception:
            pass

    def _voice_message_key(self, session_id, message_id):
        if not session_id or not message_id:
            return None
        session, msg = self._find_session_message(session_id, message_id)
        if not session or not msg or msg.get("role") != "assistant" or msg.get("loading"):
            return None
        if not str(msg.get("content") or "").strip():
            return None
        try:
            index = int(msg.get("active_version", 0) or 0)
        except (ValueError, TypeError):
            index = 0
        return (str(session_id), str(message_id), index, str(msg.get("content") or ""))

    def _message_voice_wav(self, key):
        if key is None or self._voice_message_key(key[0], key[1]) != key:
            return ""
        _, msg = self._find_session_message(key[0], key[1])
        versions = msg.get("versions")
        wav = ""
        if isinstance(versions, list) and versions:
            index = key[2]
            if 0 <= index < len(versions) and isinstance(versions[index], dict):
                wav = str(versions[index].get("voice_wav") or "")
            if not wav and len(versions) == 1:
                wav = str(msg.get("voice_wav") or "")
        else:
            wav = str(msg.get("voice_wav") or "")
        return wav if _is_llm_voice_temp_file(self.fv_root, wav) and os.path.isfile(wav) else ""

    def _can_speak_message(self, message_id):
        return self._voice_message_key(self.current_session_id, message_id) is not None

    def _can_resume_message_voice(self, message_id):
        key = self._voice_message_key(self.current_session_id, message_id)
        point = self._nano_resume_points.get(key)
        return bool(point and self._message_voice_wav(key) == point[0])

    def _prepare_stream_voice(self, owner):
        self._cancel_stream_voice()
        if (os.name != "nt" or not self.voice_answer_enabled
                or not self.chk_answer_voice.isChecked()
                or not self.settings_dialog.chk_nano_stream.isChecked()
                or not _nano_ready(self.fv_root)):
            return
        self._stop_talking()
        self._voice_stop_requested = False
        voice, speed = self._voice_settings_for_session(getattr(owner, "target_session_id", ""))
        self._stream_voice_state = {
            "owner": owner, "worker": None, "queued": "", "final": False,
            "key": None, "muted": False, "failed": False, "cache_valid": True,
            "voice": voice,
            "speed": speed,
        }
        owner.stream_voice = True
        owner.voiceSnapshot.connect(self._stream_voice_snapshot, QtCore.Qt.ConnectionType.QueuedConnection)
        self._set_stop_talking_visible(True)

    def _stream_voice_feed(self, state, text, final=False):
        if state["failed"]:
            return
        raw = text if self._memory_show_sources() else _hide_memory_attributions(text)
        clean = _stream_voice_clean(raw, final=final)
        if state["queued"] and not clean.startswith(state["queued"]):
            if final:
                # A model may revise an earlier piece or close markdown in a way
                # that changes its text. Never label partial audio as a full replay.
                state["cache_valid"] = False
            return
        parts, consumed = _stream_voice_chunks(clean, state["queued"], final)
        if not parts:
            return
        worker = state["worker"]
        if worker is None:
            out_dir = _llm_voice_temp_dir(self.fv_root)
            path = os.path.join(out_dir, f"llm_stream_{uuid.uuid4().hex}.wav")
            worker = NanoStreamingVoiceThread(self.fv_root, state["voice"], state["speed"], path, self)
            state["worker"] = worker
            worker.completed.connect(self._stream_voice_completed, QtCore.Qt.ConnectionType.QueuedConnection)
            worker.failed.connect(self._stream_voice_failed, QtCore.Qt.ConnectionType.QueuedConnection)
            worker.finished.connect(self._stream_voice_finished, QtCore.Qt.ConnectionType.QueuedConnection)
            if state["muted"]:
                worker.mute()
            worker.start()
        for part in parts:
            worker.add_part(part)
        state["queued"] = consumed

    @QtCore.Slot(str)
    def _stream_voice_snapshot(self, text):
        state = self._stream_voice_state
        if state is None or self.sender() is not state["owner"] or state["final"]:
            return
        self._stream_voice_feed(state, text)

    def _finish_stream_or_speak(self, text, session_id, message_id):
        state = self._stream_voice_state
        if state is None or state["owner"] is not self.chat_thread:
            self._speak_assistant_answer(text, session_id, message_id)
            return
        state["final"] = True
        state["key"] = self._voice_message_key(session_id, message_id)
        state["reply"] = (text, session_id, message_id)
        try:
            self._stream_voice_feed(state, text, final=True)
        except Exception as exc:
            _nano_voice_log(self.fv_root, "Stream finalization failed: " + type(exc).__name__)
            state["failed"] = True
            if state["worker"] is not None:
                state["worker"].cancel()
        worker = state["worker"]
        if worker is not None and not state["failed"]:
            worker.finish_input()
        else:
            self._stream_voice_state = None
            self._set_stop_talking_visible(False)
            self._voice_retry_if_silent(state)

    def _voice_retry_if_silent(self, state):
        """One normal WAV attempt if the stream ended before any playback."""
        worker = state.get("worker")
        if (state.get("muted") or state.get("played") or getattr(worker, "played_part", False)
                or state.get("retried") or not state.get("reply")
                or self._voice_stop_requested or not self.chk_answer_voice.isChecked()):
            return
        text, sid, mid = state["reply"]
        if sid != self.current_session_id or self._voice_message_key(sid, mid) != state.get("key"):
            return
        state["retried"] = True
        _nano_voice_log(self.fv_root, "Stream silent: retry through Test Voice WAV path")
        self._speak_assistant_answer(text, sid, mid)

    def _mute_stream_voice(self):
        state = self._stream_voice_state
        if state is None or state["muted"] or state["failed"]:
            return False
        state["muted"] = True
        if state["worker"] is not None:
            state["worker"].mute()
        return True

    def _cancel_stream_voice(self):
        state = self._stream_voice_state
        self._stream_voice_state = None
        if state is None:
            return
        if not state["muted"]:
            self._set_stop_talking_visible(False)
        if state["worker"] is None:
            return
        worker = state["worker"]
        worker.cancel()
        if worker.isRunning():
            self._retire_nano_thread(worker)

    @QtCore.Slot()
    def _shutdown_stream_voice(self):
        self._cancel_stream_voice()
        for worker in list(self._retired_nano_threads):
            if isinstance(worker, NanoStreamingVoiceThread) and worker.isRunning():
                worker.cancel()
                worker.wait()

    @QtCore.Slot(str, float)
    def _stream_voice_completed(self, path, resume_at):
        state = self._stream_voice_state
        if state is None or self.sender() is not state["worker"]:
            self._delete_voice_wav_file(path)
            return
        key = state["key"]
        if state["cache_valid"] and key is not None and self._voice_message_key(key[0], key[1]) == key:
            self._attach_voice_wav_to_message(key[0], key[1], path)
            if resume_at >= 0:
                self._remember_nano_resume(path, key, resume_at)
        else:
            self._delete_voice_wav_file(path)
        if not state["muted"]:
            self._set_stop_talking_visible(False)

    @QtCore.Slot(str)
    def _stream_voice_failed(self, message):
        state = self._stream_voice_state
        if state is not None and self.sender() is state["worker"]:
            state["failed"] = True
            if not state["muted"]:
                self._set_stop_talking_visible(False)
                self._set_status("Streaming voice failed: " + message[:200], "error")
        _nano_voice_log(self.fv_root, "Streaming voice failed: " + message[:200])

    @QtCore.Slot()
    def _stream_voice_finished(self):
        worker = self.sender()
        state = self._stream_voice_state
        if state is not None and worker is state["worker"]:
            state["played"] = getattr(worker, "played_part", False)
            state["worker"] = None
            if state["final"]:
                self._stream_voice_state = None
                if state["failed"]:
                    self._voice_retry_if_silent(state)
            else:
                state["failed"] = True
        self._forget_retired_nano_thread(worker)
        if worker is not None:
            worker.deleteLater()

    def _voice_activity_in_progress(self):
        state = self._stream_voice_state
        if state is not None and not state["muted"] and not state["failed"]:
            return True
        th = self._nano_tts_thread
        if th is not None and th.isRunning() and bool(getattr(th, "output_path", "")):
            return True
        proc = self._nano_playback_process
        if proc is not None and proc.poll() is None:
            return True
        player = self._nano_player
        return bool(player is not None and QtMultimedia is not None and
                    player.playbackState() != QtMultimedia.QMediaPlayer.PlaybackState.StoppedState)

    def _replay_message_voice(self, message_id, resume=False):
        key = self._voice_message_key(self.current_session_id, message_id)
        if key is None:
            return
        path = self._message_voice_wav(key)
        point = self._nano_resume_points.get(key)
        if resume and (not path or not point or point[0] != path):
            self._set_status("No interrupted speech to resume", "idle")
            return
        if not path:
            if self._ensure_nano_available():
                self._speak_assistant_answer(key[3], key[0], key[1], force=True)
            return
        # The isolated Windows player has no reported sample cursor; replay
        # a little before the estimated position to avoid losing words.
        offset = max(0.0, point[1] - 0.75) if resume else 0.0
        self._stop_talking()
        self._voice_stop_requested = False
        self._nano_resume_points.pop(key, None)
        self._play_nano_wav(path, key, offset)

    def _remember_nano_resume(self, path, key, seconds):
        if key is None or self._message_voice_wav(key) != path:
            return
        try:
            with wave.open(path, "rb") as wav:
                duration = wav.getnframes() / max(1, wav.getframerate())
            seconds = min(max(0.0, float(seconds)), max(0.0, duration - 0.05))
            self._nano_resume_points[key] = (path, seconds)
        except (OSError, EOFError, wave.Error, ValueError):
            pass

    def _ensure_nano_playback_timer(self):
        if self._nano_playback_timer is None:
            self._nano_playback_timer = QtCore.QTimer(self)
            self._nano_playback_timer.setInterval(100)
            self._nano_playback_timer.timeout.connect(self._poll_windows_nano_playback)
        if not self._nano_playback_timer.isActive():
            self._nano_playback_timer.start()

    @QtCore.Slot()
    def _stop_windows_nano_playback(self) -> bool:
        proc = self._nano_playback_process
        if proc is None:
            return False
        path = self._nano_playback_path
        key = self._nano_playback_key
        if proc.poll() is None and key is not None:
            elapsed = max(0.0, time.monotonic() - self._nano_playback_started)
            self._remember_nano_resume(path, key, self._nano_playback_offset + elapsed)
        elif key is not None:
            self._nano_resume_points.pop(key, None)
        self._nano_playback_process = None
        self._nano_playback_path = ""
        self._nano_playback_key = None
        is_test = bool(path and path == self._nano_test_wav)
        if is_test:
            self._nano_test_wav = ""
        _nano_voice_log(self.fv_root, "Stopping isolated playback")
        try:
            if proc.poll() is None:
                proc.kill()  # No wait() on the UI thread.
        except OSError as exc:
            _nano_voice_log(self.fv_root, f"Playback stop error: {exc}")
        self._nano_retired_players.append((proc, path, is_test))
        self._ensure_nano_playback_timer()
        return True

    def _start_windows_nano_playback(self, path, key=None, offset=0.0):
        # winsound is part of Windows Python. A blocking audio driver now
        # blocks only this disposable child, never the Qt event loop.
        self._stop_windows_nano_playback()
        _nano_voice_log(self.fv_root, "Launching isolated Windows WAV playback")
        playback_code = """import sys,winsound,io,wave
path, offset = sys.argv[1], float(sys.argv[2])
if offset <= 0:
    winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_NODEFAULT)
else:
    data = io.BytesIO()
    with wave.open(path, "rb") as source:
        frame = min(max(0, int(offset * source.getframerate())), max(0, source.getnframes() - 1))
        source.setpos(frame)
        with wave.open(data, "wb") as target:
            target.setparams(source.getparams())
            target.writeframes(source.readframes(source.getnframes() - frame))
    winsound.PlaySound(data.getvalue(), winsound.SND_MEMORY | winsound.SND_NODEFAULT)
"""
        started = time.monotonic()
        proc = subprocess.Popen(
            [sys.executable, "-c", playback_code, path, str(max(0.0, offset))],
            cwd=self.fv_root, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._nano_playback_process = proc
        self._nano_playback_path = path
        self._nano_playback_key = key
        self._nano_playback_offset = max(0.0, offset)
        self._nano_playback_started = started
        if key is not None:
            self._nano_resume_points.pop(key, None)
        self._ensure_nano_playback_timer()
        _nano_voice_log(self.fv_root, f"Playback child started, pid={proc.pid}")

    @QtCore.Slot()
    def _poll_windows_nano_playback(self):
        for entry in list(self._nano_retired_players):
            proc, path, delete = entry
            if proc.poll() is not None:
                self._nano_retired_players.remove(entry)
                if delete:
                    self._delete_voice_wav_file(path)
        proc = self._nano_playback_process
        if proc is not None:
            code = proc.poll()
            if code is not None:
                path = self._nano_playback_path
                key = self._nano_playback_key
                self._nano_playback_process = None
                self._nano_playback_path = ""
                self._nano_playback_key = None
                if key is not None:
                    self._nano_resume_points.pop(key, None)
                if path == self._nano_test_wav:
                    self._nano_test_wav = ""
                    self._delete_voice_wav_file(path)
                _nano_voice_log(self.fv_root, f"Playback child exited: {code}")
                self._set_stop_talking_visible(False)
                self._set_status("Voice playback finished" if code == 0 else
                                 f"Voice playback failed (exit {code})",
                                 "ready" if code == 0 else "error")
        if self._nano_playback_process is None and not self._nano_retired_players:
            self._nano_playback_timer.stop()

    def _stop_nano_player_only(self) -> bool:
        if os.name == "nt":
            stopped = self._stop_windows_nano_playback()
            if self._nano_test_wav:
                path = self._nano_test_wav
                self._nano_test_wav = ""
                self._delete_voice_wav_file(path)
            return stopped
        stopped = False
        try:
            player = getattr(self, "_nano_player", None)
            if player is not None:
                # All player operations run on the GUI thread. Avoid resetting
                # an already idle player (especially on Windows multimedia).
                if player.playbackState() != QtMultimedia.QMediaPlayer.PlaybackState.StoppedState:
                    key = self._nano_playback_key
                    if key is not None:
                        self._remember_nano_resume(player.source().toLocalFile(), key, player.position() / 1000.0)
                    self._nano_playback_key = None
                    player.stop()
                    stopped = True
                if not player.source().isEmpty():
                    player.setSource(QtCore.QUrl())
        except Exception:
            pass
        test_wav = getattr(self, "_nano_test_wav", "")
        if test_wav:
            self._nano_test_wav = ""
            self._delete_voice_wav_file(test_wav)
        return stopped

    def _cancel_active_nano_thread(self) -> bool:
        stopped = False
        try:
            th = getattr(self, "_nano_tts_thread", None)
            if th is not None and th.isRunning():
                if hasattr(th, "cancel"):
                    th.cancel()
                else:
                    th.requestInterruption()
                self._retire_nano_thread(th)
                stopped = True
        except Exception:
            pass
        return stopped

    def _stop_talking(self) -> None:
        """Stop current voice generation/playback without touching the LLM response."""
        self._voice_job_id = int(getattr(self, "_voice_job_id", 0) or 0) + 1
        self._voice_stop_requested = True
        stopped = self._mute_stream_voice()
        stopped = self._stop_nano_player_only() or stopped
        stopped = self._cancel_active_nano_thread() or stopped
        self._nano_tts_thread = None
        self._set_stop_talking_visible(False)
        if stopped:
            self._set_status("Voice answer stopped", "idle")

    def _on_nano_playback_state_changed(self, state) -> None:
        try:
            playing_state = getattr(QtMultimedia.QMediaPlayer, "PlayingState", None) if QtMultimedia is not None else None
            self._set_stop_talking_visible(state == playing_state)
        except Exception:
            pass

    def _delete_voice_wav_file(self, path: str) -> None:
        """Delete one Nano Edge temp WAV, but only inside FrameVision/temp/llm_voice."""
        try:
            p = str(path or "").strip()
            if not _is_llm_voice_temp_file(self.fv_root, p):
                return
            if os.path.isfile(p):
                if os.name == "nt":
                    target = os.path.normcase(os.path.abspath(p))
                    current = self._nano_playback_path
                    if current and os.path.normcase(os.path.abspath(current)) == target:
                        self._stop_windows_nano_playback()
                    for key, point in list(self._nano_resume_points.items()):
                        if os.path.normcase(os.path.abspath(point[0])) == target:
                            self._nano_resume_points.pop(key, None)
                    # Defer deletion of a WAV until its child releases the file.
                    for i, (proc, path, delete) in enumerate(self._nano_retired_players):
                        if path and os.path.normcase(os.path.abspath(path)) == target:
                            self._nano_retired_players[i] = (proc, path, True)
                            return
                try:
                    player = getattr(self, "_nano_player", None)
                    if player is not None:
                        cur = player.source().toLocalFile() if hasattr(player, "source") else ""
                        if os.path.abspath(str(cur or "")).lower() == os.path.abspath(p).lower():
                            player.stop()
                except Exception:
                    pass
                os.remove(p)
        except Exception:
            pass

    def _cleanup_voice_wavs_for_messages(self, messages: List[Dict[str, Any]]) -> None:
        for msg in list(messages or []):
            for wav in _collect_voice_wavs_from_message(msg):
                self._delete_voice_wav_file(wav)

    def _cleanup_voice_wavs_for_session(self, session: Optional[ChatSession]) -> None:
        if not session:
            return
        self._cleanup_voice_wavs_for_messages(list(getattr(session, "messages", []) or []))

    def _attach_voice_wav_to_message(self, session_id: str, message_id: str, wav_path: str) -> None:
        if not session_id or not message_id or not wav_path:
            return
        s, msg = self._find_session_message(str(session_id), str(message_id))
        if not s or not msg:
            # The chat/message was deleted while Nano Edge was still rendering.
            self._delete_voice_wav_file(wav_path)
            return
        msg["voice_wav"] = wav_path
        versions = msg.get("versions")
        if isinstance(versions, list) and versions:
            try:
                idx = int(msg.get("active_version", 0) or 0)
            except Exception:
                idx = 0
            idx = max(0, min(idx, len(versions) - 1))
            if isinstance(versions[idx], dict):
                versions[idx]["voice_wav"] = wav_path
        self._queue_save()

    def _set_voice_enabled(self, enabled):
        self.voice_answer_enabled = bool(enabled)
        self.chk_answer_voice.blockSignals(True)
        self.chk_answer_voice.setChecked(bool(enabled))
        self.chk_answer_voice.blockSignals(False)
        self._queue_save()

    def _refresh_nano_voices(self):
        names = _nano_voices(self.fv_root)
        for combo, default in ((self.settings_dialog.cmb_nano_voice, "af_heart"),
                               (self.settings_dialog.cmb_nano_voice2, "af_nicole")):
            selected = combo.currentData() or default
            if selected not in names:
                selected = default if default in names else ("af_heart" if "af_heart" in names else names[0])
            old_block = combo.blockSignals(True)
            try:
                _nano_combo_fill(combo, names, selected)
            finally:
                combo.blockSignals(old_block)
        self.settings_dialog._update_nano_blend()
        if self._missing_persona_voice:
            session = self._current_session()
            if session:
                self._apply_persona_voice(session, force=True)
                self._persona_caption()

    def _ensure_nano_available(self):
        if _nano_ready(self.fv_root):
            return True
        if self._nano_installer_process is not None:
            return False
        self._set_voice_enabled(False)
        answer = QtWidgets.QMessageBox.question(self, "Nano Edge TTS not installed",
            "No Nano Edge TTS found. Install now?\n\nCPU only; no new environment or package upgrades.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.Yes)
        if answer != QtWidgets.QMessageBox.Yes:
            return False
        script = _nano_downloader_script(self.fv_root)
        if not os.path.isfile(script):
            QtWidgets.QMessageBox.warning(self, "Nano Edge TTS", "Missing presets/extra_env/nano_edge_tts_downloader.py")
            return False
        proc = QtCore.QProcess(self)
        proc.setProgram(sys.executable)
        proc.setArguments(["-X", "utf8", script, "--root", self.fv_root])
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        proc.setProcessEnvironment(env)
        proc.setWorkingDirectory(self.fv_root)
        proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self._nano_installer_process = proc
        self._nano_install_log = ""
        self.chk_answer_voice.setEnabled(False)
        self.settings_dialog.btn_nano_test.setEnabled(False)
        proc.readyReadStandardOutput.connect(lambda: self._nano_install_read(proc))
        proc.finished.connect(lambda code, status: self._nano_install_finished(proc, code, status))
        proc.errorOccurred.connect(lambda error: self._nano_install_error(proc, error))
        self._set_status("Installing Nano Edge TTS…", "loading")
        proc.start()
        return False

    def _nano_install_read(self, proc):
        if proc is not self._nano_installer_process:
            return
        chunk = bytes(proc.readAllStandardOutput()).decode("utf-8", "replace")
        self._nano_install_log = (self._nano_install_log + chunk)[-8000:]
        if chunk.strip():
            self._set_status(chunk.strip().splitlines()[-1][:180], "loading")

    def _nano_install_error(self, proc, error):
        if proc is self._nano_installer_process and error == QtCore.QProcess.ProcessError.FailedToStart:
            self._nano_install_log += proc.errorString()
            self._nano_install_finished(proc, -1, QtCore.QProcess.ExitStatus.CrashExit)

    def _nano_install_finished(self, proc, code, status):
        if proc is not self._nano_installer_process:
            return
        self._nano_install_read(proc)
        self._nano_installer_process = None
        self.chk_answer_voice.setEnabled(True)
        self.settings_dialog.btn_nano_test.setEnabled(True)
        proc.deleteLater()
        if code == 0 and status == QtCore.QProcess.ExitStatus.NormalExit and _nano_ready(self.fv_root):
            self._refresh_nano_voices()
            self._set_voice_enabled(True)
            self._warm_nano()
        else:
            self._set_voice_enabled(False)
            self._set_status("Nano Edge installation failed", "error")
            box = QtWidgets.QMessageBox(self)
            box.setIcon(QtWidgets.QMessageBox.Warning)
            box.setWindowTitle("Nano Edge installation failed")
            lines = [line for line in self._nano_install_log.splitlines() if line.strip()]
            error = next((line for line in reversed(lines) if "Installation failed:" in line), "Installation or validation did not complete.")
            box.setText(error[:600])
            box.setDetailedText(self._nano_install_log)
            box.setStandardButtons(QtWidgets.QMessageBox.Ok)
            box.exec()

    def _warm_nano(self):
        self._voice_job_id += 1
        job = self._voice_job_id
        self._cancel_active_nano_thread()
        self._voice_stop_requested = False
        th = NanoTtsThread(_nano_model_dir(self.fv_root), self.settings_dialog.nano_voice_choice(),
                           self.settings_dialog.sp_nano_speed.value(), "", "", self)
        self._nano_tts_thread = th
        self._connect_desktop_nano_thread(th, job, warm=True)
        self._set_status("Loading Nano Edge voice…", "loading")
        th.start()

    def _nano_warm_failed(self, msg, job):
        if self._is_current_voice_job(job):
            self._set_voice_enabled(False)
            self._on_nano_tts_failed(msg, job)

    def _answer_voice_toggled(self, checked):
        _nano_voice_log(self.fv_root, f"FV Voice v2 toggle={checked}")
        if checked:
            if self._ensure_nano_available():
                self._set_voice_enabled(True)
                if self.chat_thread or self._stream_voice_state is not None:
                    self._set_status("Voice enabled for replies", "ready")
                else:
                    # Manual activation gives immediate audible confirmation. Startup stays silent.
                    self._speak_assistant_answer("Voice replies enabled.", force=True)
        else:
            self._set_voice_enabled(False)
            self._stop_talking()
            self._set_status("Voice answers disabled", "idle")

    def _test_nano_voice(self):
        _nano_voice_log(self.fv_root, "Test voice clicked")
        if not _nano_ready(self.fv_root):
            self._ensure_nano_available()
            return
        self._speak_assistant_answer("Hello! This is Nano Edge. The temperature is twenty-three degrees, and the answer is forty-two.", force=True)

    def _speak_assistant_answer(self, text: str, session_id: str = "", message_id: str = "", force: bool = False) -> None:
        try:
            if not force and not bool(getattr(self, "voice_answer_enabled", False)):
                return
            if not force and getattr(self, "chk_answer_voice", None) is not None and not self.chk_answer_voice.isChecked():
                return
            spoken = _strip_text_for_tts(text if self._memory_show_sources() else _hide_memory_attributions(text), max_chars=None)
            if not spoken:
                _nano_voice_log(self.fv_root, "Voice skipped: no speakable text")
                return
            if not _nano_ready(self.fv_root):
                self._set_voice_enabled(False)
                self._set_status("Nano Edge missing; enable voice to reinstall", "error")
                return
            out_dir = _llm_voice_temp_dir(self.fv_root)
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"llm_answer_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.wav")

            # Nano Edge is single-voice-at-a-time.  Starting a new speech while the old WAV
            # is still playing or rendering used to leave QMediaPlayer/subprocess state
            # fighting itself.  New speech now cleanly preempts the old speech.
            # Invalidate old results before stopping playback or requesting
            # cancellation. A queued result can never take over the new test.
            self._voice_job_id = int(getattr(self, "_voice_job_id", 0) or 0) + 1
            voice_job_id = int(self._voice_job_id)
            self._mute_stream_voice()
            _nano_voice_log(self.fv_root, f"Job {voice_job_id}: cancel previous synthesis")
            self._cancel_active_nano_thread()
            _nano_voice_log(self.fv_root, f"Job {voice_job_id}: stop previous playback")
            self._stop_nano_player_only()
            _nano_voice_log(self.fv_root, f"Job {voice_job_id}: previous playback stopped")
            self._voice_stop_requested = False
            self._set_stop_talking_visible(True)

            voice, speed = self._voice_settings_for_session(session_id)
            th = NanoTtsThread(_nano_model_dir(self.fv_root), voice, speed, spoken, out_path, self)
            self._nano_pending_session_id = str(session_id or "")
            self._nano_pending_message_id = str(message_id or "")
            self._connect_desktop_nano_thread(th, voice_job_id, session_id, message_id)
            self._nano_tts_thread = th
            self._set_status("Creating voice answer…", "loading")
            _nano_voice_log(self.fv_root, f"Job {voice_job_id}: synth start ({th.voice})")
            th.start()
        except Exception as e:
            self._set_stop_talking_visible(False)
            try:
                _nano_voice_log(self.fv_root, f"Voice skipped: {type(e).__name__}")
                self._set_status(f"Voice skipped: {e}", "error")
            except Exception:
                pass

    def _connect_desktop_nano_thread(self, th, job_id, session_id="", message_id="", warm=False):
        # A QThread emits these signals from its worker thread. Use explicitly
        # queued QObject slots, not context-less lambdas that can touch widgets,
        # timers or QMediaPlayer from the worker on some PySide6 versions.
        th.desktop_job_id = int(job_id)
        th.desktop_session_id = str(session_id or "")
        th.desktop_message_id = str(message_id or "")
        th.desktop_voice_key = self._voice_message_key(session_id, message_id)
        th.desktop_warm = bool(warm)
        queued = QtCore.Qt.ConnectionType.QueuedConnection
        th.succeeded.connect(self._desktop_nano_ready, queued)
        th.failed.connect(self._desktop_nano_failed, queued)
        th.canceled.connect(self._desktop_nano_canceled, queued)
        th.warmed.connect(self._desktop_nano_warmed, queued)
        th.finished.connect(self._desktop_nano_finished, queued)

    @QtCore.Slot(str)
    def _desktop_nano_ready(self, wav_path):
        th = self.sender()
        if th is not None:
            self._on_nano_tts_ready(wav_path, th.desktop_session_id,
                                    th.desktop_message_id, th.desktop_job_id, th.desktop_voice_key)

    @QtCore.Slot(str)
    def _desktop_nano_failed(self, message):
        th = self.sender()
        if th is not None:
            if th.desktop_warm:
                self._nano_warm_failed(message, th.desktop_job_id)
            else:
                self._on_nano_tts_failed(message, th.desktop_job_id)

    @QtCore.Slot()
    def _desktop_nano_canceled(self):
        th = self.sender()
        if th is not None:
            self._on_nano_tts_canceled(th.desktop_job_id)

    @QtCore.Slot()
    def _desktop_nano_warmed(self):
        th = self.sender()
        if th is not None and self._is_current_voice_job(th.desktop_job_id):
            self._set_status("Nano Edge voice ready", "ready")

    @QtCore.Slot()
    def _desktop_nano_finished(self):
        th = self.sender()
        if th is not None:
            self._on_nano_thread_finished(th, th.desktop_job_id)

    def _on_nano_thread_finished(self, th: Optional[NanoTtsThread], job_id: int) -> None:
        try:
            if int(job_id) == int(getattr(self, "_voice_job_id", 0) or 0) and getattr(self, "_nano_tts_thread", None) is th:
                self._nano_tts_thread = None
            self._forget_retired_nano_thread(th)
            if th is not None:
                th.deleteLater()
        except Exception:
            pass

    def _is_current_voice_job(self, job_id: int) -> bool:
        try:
            return int(job_id) == int(getattr(self, "_voice_job_id", 0) or 0)
        except Exception:
            return False

    def _on_nano_tts_ready(self, wav_path: str, session_id: str = "", message_id: str = "", job_id: int = 0, key=None) -> None:
        wav_path = str(wav_path or "")
        _nano_voice_log(self.fv_root, f"Job {job_id}: synthesis ready")
        if (job_id and not self._is_current_voice_job(job_id)) or getattr(self, "_voice_stop_requested", False):
            self._delete_voice_wav_file(wav_path)
            return
        if not wav_path or not os.path.isfile(wav_path):
            if not job_id or self._is_current_voice_job(job_id):
                self._set_stop_talking_visible(False)
            return
        if session_id and message_id:
            current_key = self._voice_message_key(session_id, message_id)
            if current_key is None or (key is not None and key != current_key):
                self._delete_voice_wav_file(wav_path)
                self._set_stop_talking_visible(False)
                return
            key = current_key
            self._attach_voice_wav_to_message(session_id, message_id, wav_path)
        else:
            self._nano_test_wav = wav_path
        self._play_nano_wav(wav_path, key)

    def _play_nano_wav(self, wav_path, key=None, offset=0.0):
        if os.name == "nt":
            try:
                self._start_windows_nano_playback(wav_path, key, offset)
                self._set_stop_talking_visible(True)
                self._set_status("Resuming voice answer" if offset > 0 else "Playing voice answer", "ready")
            except Exception as exc:
                _nano_voice_log(self.fv_root, f"Playback launch failed: {exc}")
                self._set_stop_talking_visible(False)
                self._set_status(f"Voice saved but could not play: {exc}", "error")
            return
        if QtMultimedia is None:
            self._set_stop_talking_visible(False)
            self._set_status(f"Voice saved: {os.path.relpath(wav_path, self.fv_root)}", "ready")
            return
        try:
            player = getattr(self, "_nano_player", None)
            audio = getattr(self, "_nano_audio", None)
            if player is None:
                player = QtMultimedia.QMediaPlayer(self)
                audio = QtMultimedia.QAudioOutput(self)
                try:
                    audio.setVolume(0.9)
                except Exception:
                    pass
                player.setAudioOutput(audio)
                try:
                    player.playbackStateChanged.connect(self._on_nano_playback_state_changed)
                except Exception:
                    pass
                self._nano_player = player
                self._nano_audio = audio
            elif player.playbackState() != QtMultimedia.QMediaPlayer.PlaybackState.StoppedState:
                player.stop()
            self._nano_playback_key = key
            if key is not None:
                self._nano_resume_points.pop(key, None)
            player.setSource(QtCore.QUrl.fromLocalFile(wav_path))
            if offset > 0:
                player.setPosition(int(offset * 1000))
            player.play()
            self._set_stop_talking_visible(True)
            self._set_status("Playing voice answer", "ready")
        except Exception as e:
            self._set_status(f"Voice saved but could not play: {e}", "error")

    def _on_nano_tts_canceled(self, job_id: int = 0) -> None:
        if job_id and not self._is_current_voice_job(job_id):
            return
        self._set_stop_talking_visible(False)
        self._set_status("Voice answer stopped", "idle")

    def _on_nano_tts_failed(self, message: str, job_id: int = 0) -> None:
        _nano_voice_log(self.fv_root, f"Job {job_id}: synthesis failed: {message}")
        if job_id and not self._is_current_voice_job(job_id):
            return
        self._set_stop_talking_visible(False)
        if getattr(self, "_voice_stop_requested", False):
            self._set_status("Voice answer stopped", "idle")
            return
        msg = str(message or "Nano Edge TTS failed").strip()
        self._set_status("Nano Edge voice failed", "error")
        try:
            QtWidgets.QMessageBox.warning(self, "Nano Edge voice failed", msg[:1200])
        except Exception:
            pass

    def _agent_model_manager_intent(self, text: str) -> bool:
        if not self._agent_triggers_enabled():
            return False
        s = str(text or '').strip().lower()
        if not s:
            return False
        explicit = (
            'install ' in s or 'download ' in s or 'uninstall ' in s or 'delete ' in s or
            'remove ' in s or 'hide ' in s or 'unhide ' in s or 'show ' in s or
            'size on disk' in s or 'how big' in s or 'is installed' in s or 'is it installed' in s or
            "don't need" in s or 'dont need' in s or 'do not need' in s
        )
        return bool(explicit)

    def _agent_model_manager_action(self, text: str) -> str:
        s = str(text or '').strip().lower()
        if any(x in s for x in ('uninstall ', 'delete ', 'completely delete', 'remove completely')):
            return 'delete'
        if 'unhide ' in s or 'make visible' in s:
            return 'unhide'
        if 'hide ' in s:
            return 'hide'
        if 'install ' in s or 'download ' in s:
            return 'install'
        if any(x in s for x in ('how big', 'size on disk', 'is installed', 'is it installed')):
            return 'inspect'
        if any(x in s for x in ("don't need", 'dont need', 'do not need', 'can this be removed', 'can it be removed')):
            return 'remove_offer'
        if 'remove ' in s:
            return 'remove_offer'
        return 'inspect'

    def _agent_model_manager_start(self, text: str, requested_by_generation: bool = False) -> bool:
        try:
            try:
                from helpers.fv_assistant_router import find_model_capability  # type: ignore
            except Exception:
                from fv_assistant_router import find_model_capability  # type: ignore
            report = dict(find_model_capability(text) or {})
        except Exception as exc:
            self._append_framevision_assistant_reply(f"I couldn't check FrameVision's model registry: {exc}")
            return True
        entry_id = str(report.get('entry_id') or '')
        variants = list(report.get('optional_variants') or [])
        if not entry_id and not variants:
            if requested_by_generation:
                return False
            self._append_framevision_assistant_reply("I couldn't match that to a model in FrameVision's Remove/Hide list or Optional Downloads.")
            return True

        action = 'install' if requested_by_generation else self._agent_model_manager_action(text)
        state = {'action': action, 'report': report, 'original_text': str(text or '')}
        self._pending_model_manager_request = state
        title = str(report.get('title') or '').strip()
        installed = bool(report.get('installed', False))
        hidden = bool(report.get('hidden', False))
        size_text = str(report.get('size_text') or '0 B')

        if action == 'inspect':
            if title:
                status = 'installed' if installed else 'not installed'
                extra = f" It uses about {size_text} on disk." if installed else ''
                vis = ' It is currently hidden in FrameVision.' if hidden else ''
                self._append_framevision_assistant_reply(f"{title} is {status}.{extra}{vis}")
            elif variants:
                names = '\n'.join(f"• {v.get('title')}" for v in variants[:10])
                self._append_framevision_assistant_reply("I found these matching Optional Downloads:\n" + names)
            self._pending_model_manager_request = None
            return True

        if action in ('remove_offer', 'delete', 'hide', 'unhide'):
            if not title:
                self._append_framevision_assistant_reply("I found optional downloads for that name, but no installed-model entry that FrameVision can hide/delete safely.")
                self._pending_model_manager_request = None
                return True
            if not installed and action in ('remove_offer', 'delete'):
                self._append_framevision_assistant_reply(f"{title} does not appear to be installed, so there is nothing to remove.")
                self._pending_model_manager_request = None
                return True
            if action == 'remove_offer':
                self._append_framevision_assistant_reply(
                    f"I found {title}. It uses about {size_text} on disk. "
                    f"Do you want me to hide it from FrameVision or completely delete its model/environment files?"
                )
                return True
            verb = 'completely delete' if action == 'delete' else ('hide' if action == 'hide' else 'unhide')
            self._append_framevision_assistant_reply(f"I found {title} ({size_text} on disk). Do you want me to {verb} it? Say yes or cancel.")
            return True

        # install
        if installed and title:
            self._append_framevision_assistant_reply(f"{title} already appears to be installed.")
            self._pending_model_manager_request = None
            return True
        if not variants:
            self._append_framevision_assistant_reply("That model is not installed, but I couldn't find a matching entry in Optional Downloads.")
            self._pending_model_manager_request = None
            return True
        if len(variants) == 1:
            v = variants[0]
            state['selected_install_key'] = str(v.get('key') or '')
            self._append_framevision_assistant_reply(
                f"That model doesn't appear to be installed. I found this in Optional Downloads:\n"
                f"• {v.get('title')}\n\nDo you want me to install it?"
            )
            return True
        names = '\n'.join(f"{i+1}. {v.get('title')}" for i, v in enumerate(variants[:10]))
        self._append_framevision_assistant_reply(
            "That model doesn't appear to be installed. I found these matching Optional Downloads:\n"
            + names + "\n\nWhich one do you want? You can answer with the number or part of the name."
        )
        return True

    def _agent_model_manager_handle_pending(self, text: str) -> bool:
        state = getattr(self, '_pending_model_manager_request', None)
        if not isinstance(state, dict):
            return False
        s = str(text or '').strip().lower()
        if s in ('cancel', 'stop', 'never mind', 'nevermind', 'no'):
            self._pending_model_manager_request = None
            self._append_framevision_assistant_reply('Okay, cancelled.')
            return True
        report = dict(state.get('report') or {})
        action = str(state.get('action') or '')
        entry_id = str(report.get('entry_id') or '')
        title = str(report.get('title') or entry_id)
        try:
            try:
                from helpers.fv_assistant_router import set_model_hidden, delete_model_entry, launch_optional_install  # type: ignore
            except Exception:
                from fv_assistant_router import set_model_hidden, delete_model_entry, launch_optional_install  # type: ignore
        except Exception as exc:
            self._pending_model_manager_request = None
            self._append_framevision_assistant_reply(f"Model-management skill could not load: {exc}")
            return True

        if action == 'remove_offer':
            if 'hide' in s:
                ok, msg = set_model_hidden(entry_id, True)
                self._pending_model_manager_request = None
                self._append_framevision_assistant_reply(msg)
                return True
            if any(x in s for x in ('delete', 'remove', 'uninstall')):
                state['action'] = 'delete'
                self._pending_model_manager_request = state
                self._append_framevision_assistant_reply(f"Completely delete {title}? This removes its registered model/environment files. Say yes to confirm or cancel.")
                return True
            self._append_framevision_assistant_reply("Please choose `hide`, `delete`, or `cancel`.")
            return True

        if action in ('delete', 'hide', 'unhide'):
            if s not in ('yes', 'y', 'yes please', 'confirm', 'do it', 'go ahead'):
                self._append_framevision_assistant_reply('Say yes to confirm, or cancel.')
                return True
            if action == 'delete':
                ok, msg = delete_model_entry(entry_id)
            else:
                ok, msg = set_model_hidden(entry_id, action == 'hide')
            self._pending_model_manager_request = None
            self._append_framevision_assistant_reply(msg)
            return True

        if action == 'install':
            variants = list(report.get('optional_variants') or [])
            key = str(state.get('selected_install_key') or '')
            if not key:
                chosen = None
                # numeric selection
                try:
                    idx = int(s) - 1
                    if 0 <= idx < len(variants):
                        chosen = variants[idx]
                except Exception:
                    pass
                if chosen is None:
                    for v in variants:
                        if s and s in str(v.get('title') or '').lower():
                            chosen = v; break
                if chosen is None:
                    self._append_framevision_assistant_reply('Tell me which Optional Download you want by number or part of its name, or say cancel.')
                    return True
                state['selected_install_key'] = str(chosen.get('key') or '')
                self._pending_model_manager_request = state
                self._append_framevision_assistant_reply(f"Install {chosen.get('title')}? Say yes to start or cancel.")
                return True
            if s not in ('yes', 'y', 'yes please', 'confirm', 'install it', 'do it', 'go ahead'):
                self._append_framevision_assistant_reply('Say yes to start the install, or cancel.')
                return True
            ok, msg = launch_optional_install(key, parent=self)
            self._pending_model_manager_request = None
            self._append_framevision_assistant_reply(msg)
            return True
        return False

    def _agent_maybe_offer_missing_model_for_generation(self, text: str) -> bool:
        """Catch an explicitly named but missing FrameVision model before a workflow starts."""
        if not self._agent_triggers_enabled():
            return False
        s = str(text or '').strip().lower()
        if not s or not any(w in s for w in ('create ', 'generate ', 'make ', 'use ')):
            return False
        # Avoid intercepting Planner itself; Planner can select its own backend and the
        # dedicated Planner flow owns that conversation.
        if 'planner' in s:
            return False
        try:
            try:
                from helpers.fv_assistant_router import find_model_capability  # type: ignore
            except Exception:
                from fv_assistant_router import find_model_capability  # type: ignore
            report = dict(find_model_capability(text) or {})
        except Exception:
            return False
        # Require a concrete live-registry family match plus install alternatives.
        if not str(report.get('entry_id') or ''):
            return False
        if bool(report.get('installed', False)):
            return False
        if not list(report.get('optional_variants') or []):
            return False
        return self._agent_model_manager_start(text, requested_by_generation=True)

    # ------------------------- Agent Music Clip Creator -------------------------
    def _music_clip_agent_is_start_command(self, text: str) -> bool:
        first = str(text or '').strip().splitlines()[0].strip().lower() if str(text or '').strip() else ''
        if not first:
            return False
        # Natural language, but still explicit enough not to hijack normal discussion.
        return bool(
            re.match(r'^(?:use|start|open|run)\s+(?:the\s+)?(?:framevision\s+)?music\s+clip\s+creator\b', first)
            or re.match(r'^(?:create|make|generate|build)\s+(?:me\s+)?(?:a\s+)?music\s+(?:video|videoclip|clip)\b.*\b(?:with|using)\s+(?:the\s+)?(?:framevision\s+)?music\s+clip\s+creator\b', first)
            or re.match(r'^(?:create|make|generate|build)\s+(?:me\s+)?(?:a\s+)?music\s+(?:video|videoclip|clip)\s+(?:with|using)\s+(?:ltx\s*2\.[35]|minimax)', first)
        )

    def _music_clip_agent_extract_spec(self, text: str, attachments: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        raw = str(text or '').strip()
        low = raw.lower()
        spec: Dict[str, Any] = {'raw_request': raw}
        if 'minimax' in low:
            spec['clip_engine'] = 'minimax'
        elif 'ltx 2.5' in low or 'ltx2.5' in low or 'ltx25' in low:
            spec['clip_engine'] = 'ltx25'
        elif 'ltx 2.3' in low or 'ltx2.3' in low or 'ltx23' in low:
            spec['clip_engine'] = 'ltx23'
        # MSR is an LTX-only choice. Explicit negative wording wins.
        if re.search(r'\b(?:no|without|disable|don.t use)\s+msr\b', low):
            spec['use_msr'] = False
        elif re.search(r'\b(?:use\s+)?msr\b|\blicon\s+msr\b', low):
            spec['use_msr'] = True
        mi = re.search(r'\b(?:idea|concept|story)\s*:\s*(.+)', raw, re.I | re.S)
        if mi:
            spec['idea'] = mi.group(1).strip()
        audio_paths, image_paths = [], []
        for att in list(attachments or []):
            try:
                kind = str(att.get('kind') or '').lower()
                path = str(att.get('path') or '').strip()
                if not path or not os.path.isfile(path):
                    continue
                if kind == 'audio':
                    audio_paths.append(path)
                elif kind == 'image':
                    image_paths.append(path)
            except Exception:
                pass
        if audio_paths:
            spec['audio_path'] = audio_paths[0]
        if image_paths:
            spec['attached_images'] = image_paths
        return spec

    def _music_clip_agent_merge_reply(self, state: Dict[str, Any], text: str, attachments: Optional[List[Dict[str, Any]]] = None) -> None:
        parsed = self._music_clip_agent_extract_spec(text, attachments)
        for k, v in parsed.items():
            if k != 'raw_request' and v not in (None, '', []):
                state[k] = v

    def _music_clip_agent_missing_brief_field(self, state: Dict[str, Any]) -> str:
        """Return the next creative-brief field that the bot must collect.

        Assistant-started music projects must never inherit stale creative text from
        the desktop widget.  Every meaningful field is either supplied by the user,
        explicitly defaulted/generated, or intentionally left blank when optional.
        """
        if not state.get('idea'):
            return 'idea'
        if str(state.get('clip_engine') or '') == 'minimax':
            for key in ('style_theme', 'locations_world', 'camera_choreography'):
                if key not in state or not str(state.get(key) or '').strip():
                    return key
        return ''

    def _music_clip_agent_fill_quick_value(self, state: Dict[str, Any], field: str, reply: str) -> bool:
        low = re.sub(r'\s+', ' ', str(reply or '').strip().lower()).strip(' .!?')
        if low not in {'default', 'defaults', 'surprise me', 'surprise', 'automatic', 'auto'}:
            return False
        surprise = low in {'surprise me', 'surprise'}
        idea = str(state.get('idea') or '').strip()
        if field == 'idea':
            state[field] = ('Create a visually evolving music video that follows the energy and structure of the song, '
                            'with clear recurring subjects, changing environments, and a satisfying final visual payoff.')
        elif field == 'style_theme':
            state[field] = ('Bold cinematic pop-surrealism with expressive lighting, fashion-forward color, rhythmic motion, '
                            'and a playful dreamlike edge.' if surprise else
                            'Cinematic music-video look with coherent art direction, strong lighting, polished color, and visual continuity.')
        elif field == 'locations_world':
            state[field] = ('Sunlit city plaza; neon dance hall; moving night streets; rooftop at blue hour; surreal dawn landscape' if surprise else
                            'A small set of coherent locations that evolve from day to night and match the main story.')
        elif field == 'camera_choreography':
            state[field] = ('Low-angle tracking; orbiting steadicam; whip-pan transitions; crane reveal; intimate handheld close-ups' if surprise else
                            'Smooth tracking shots, medium performance coverage, selective close-ups, and wider establishing shots timed to musical changes.')
        else:
            return False
        return True

    def _music_clip_agent_next_question(self, state: Dict[str, Any]) -> str:
        if not state.get('clip_engine'):
            return 'Which Music Clip Creator should I use: **LTX 2.3, LTX 2.5, or MiniMax H3**?'
        if not state.get('audio_path'):
            return 'Please attach the **music/audio track** that the videoclip should be built around.'
        missing = self._music_clip_agent_missing_brief_field(state)
        if missing == 'idea':
            return 'What is the main **idea / visual concept** for the music video? You can also reply `surprise me`.'
        if missing == 'style_theme':
            return 'What **style / theme** should the music video use? Reply with your own description, `default`, or `surprise me`.'
        if missing == 'locations_world':
            return 'What **locations / world** should appear in the video? Reply with your own locations, `default`, or `surprise me`.'
        if missing == 'camera_choreography':
            return 'What **camera choreography** should it use? Reply with your own camera ideas, `default`, or `surprise me`.'
        engine = str(state.get('clip_engine') or '')
        if engine in {'ltx23', 'ltx25'} and 'use_msr' not in state:
            return 'Do you want to use the **Licon MSR reference workflow** for this LTX music video? (yes/no)'
        if engine in {'ltx23', 'ltx25'} and bool(state.get('use_msr')):
            if not state.get('msr_backgrounds'):
                return 'MSR needs at least **1 background image**. Attach one or more background images, then send `backgrounds`.'
            if not state.get('msr_references'):
                return 'MSR also needs at least **1 reference image** for the subject/object. Attach one or more reference images, then send `references`.'
        if engine == 'minimax' and 'minimax_refs_decision' not in state:
            return 'Do you want to use **reference image(s)** with MiniMax? (yes/no)'
        if engine == 'minimax' and state.get('minimax_refs_decision') == 'yes' and not state.get('minimax_references'):
            return 'Attach the MiniMax reference image(s) now (up to 9), then send `use these`.'
        if engine == 'minimax' and state.get('minimax_refs_decision') == 'yes' and 'reference_purpose' not in state:
            return 'How should the **reference image(s)** be used for continuity (identity, outfit, role, props, etc.)? Reply with details, `default`, or `skip`.'
        return ''

    def _music_clip_agent_start_flow(self, text: str, attachments: Optional[List[Dict[str, Any]]] = None) -> None:
        state = self._music_clip_agent_extract_spec(text, attachments)
        raw = str(text or '').strip()
        # Pull a natural trailing idea from common command forms when possible.
        cleaned = raw
        patterns = [
            r'^(?:use|start|open|run)\s+(?:the\s+)?(?:framevision\s+)?music\s+clip\s+creator\b\s*(?:to\s+)?(?:create|make|generate|build)?\s*(?:a\s+)?(?:music\s+)?(?:video|videoclip|clip)?\s*[:,-]?\s*',
            r'^(?:create|make|generate|build)\s+(?:me\s+)?(?:a\s+)?music\s+(?:video|videoclip|clip)\b.*?\b(?:with|using)\s+(?:the\s+)?(?:framevision\s+)?music\s+clip\s+creator\b\s*[:,-]?\s*',
        ]
        for pat in patterns:
            new = re.sub(pat, '', cleaned, flags=re.I)
            if new != cleaned:
                cleaned = new.strip()
                break
        if cleaned and cleaned != raw and not state.get('idea') and len(cleaned.split()) >= 3:
            # Remove obvious routing tokens; whatever remains is a useful first-pass idea.
            cleaned = re.sub(r'\b(?:with|using)?\s*(?:ltx\s*2\.[35]|ltx2\.[35]|ltx2[35]|minimax(?:\s+h3)?|msr|licon)\b', ' ', cleaned, flags=re.I)
            cleaned = re.sub(r'\s+', ' ', cleaned).strip(' ,:-')
            if cleaned:
                state['idea'] = cleaned
        self._pending_music_clip_agent_request = state
        q = self._music_clip_agent_next_question(state)
        if q:
            self._append_framevision_assistant_reply(q)
            return
        self._music_clip_agent_launch_pending()

    def _music_clip_agent_handle_pending(self, text: str, attachments: Optional[List[Dict[str, Any]]] = None) -> bool:
        state = getattr(self, '_pending_music_clip_agent_request', None)
        if state is None:
            return False
        low = str(text or '').strip().lower()
        if low in {'cancel', 'cancel music clip', 'stop', 'never mind', 'nevermind'}:
            self._pending_music_clip_agent_request = None
            self._append_framevision_assistant_reply('Cancelled the Music Clip Creator setup.')
            return True
        # Capture plain-language answers according to the field we were asking
        # about. Previously only an explicit "idea: ..." prefix was parsed,
        # which caused the bot to repeat the question and then reuse stale GUI
        # values for the other creative-brief fields.
        # Only consume a plain-text reply as a creative-brief field when the
        # wizard was ACTUALLY asking a creative-brief question.  v5 called
        # _music_clip_agent_missing_brief_field() unconditionally, so the reply
        # to the earlier engine question (for example "MiniMax H3") was stored
        # as the idea.  Every later answer was then shifted down by one field.
        expected_brief = ''
        if state.get('clip_engine') and state.get('audio_path'):
            expected_brief = self._music_clip_agent_missing_brief_field(state)

        self._music_clip_agent_merge_reply(state, text, attachments)
        if expected_brief and not str(state.get(expected_brief) or '').strip():
            if not self._music_clip_agent_fill_quick_value(state, expected_brief, text):
                plain = str(text or '').strip()
                # Engine-selection tokens are routing answers, never creative
                # text.  Keep this guard even if the wizard state is malformed.
                engine_token = re.sub(r'[^a-z0-9]+', '', plain.lower())
                known_engine_tokens = {
                    'minimax', 'minimaxh3', 'h3',
                    'ltx23', 'ltx2.3', 'ltx25', 'ltx2.5',
                }
                if plain and engine_token not in {re.sub(r'[^a-z0-9]+', '', x) for x in known_engine_tokens}:
                    state[expected_brief] = plain
        engine = str(state.get('clip_engine') or '')
        # If the user answered the MSR question, capture it even when the reply is just yes/no.
        if engine in {'ltx23', 'ltx25'} and 'use_msr' not in state:
            if low in {'yes', 'y', 'yeah', 'yep', 'use msr', 'msr'}:
                state['use_msr'] = True
            elif low in {'no', 'n', 'nope', 'without msr', 'normal', 'normal workflow'}:
                state['use_msr'] = False
        # Image attachments are context-sensitive during the MSR/ref questions.
        imgs = [str(a.get('path') or '') for a in list(attachments or []) if str(a.get('kind') or '').lower() == 'image' and os.path.isfile(str(a.get('path') or ''))]
        if engine in {'ltx23', 'ltx25'} and bool(state.get('use_msr')) and imgs:
            if not state.get('msr_backgrounds') and ('background' in low or not state.get('msr_backgrounds')):
                state['msr_backgrounds'] = imgs
            elif not state.get('msr_references'):
                state['msr_references'] = imgs[:4]
        if engine == 'minimax':
            if 'minimax_refs_decision' not in state:
                if low in {'yes', 'y', 'yeah', 'yep'}:
                    state['minimax_refs_decision'] = 'yes'
                    if state.get('attached_images') and not state.get('minimax_references'):
                        state['minimax_references'] = list(state.get('attached_images') or [])[:9]
                elif low in {'no', 'n', 'nope'}:
                    state['minimax_refs_decision'] = 'no'
            if imgs and state.get('minimax_refs_decision') == 'yes':
                state['minimax_references'] = imgs[:9]
            if state.get('minimax_refs_decision') == 'yes' and state.get('minimax_references') and 'reference_purpose' not in state:
                # Do not mistake the yes/no or attachment acknowledgement for the
                # purpose answer. Only consume a later free-text reply here.
                if low in {'skip', 'none', 'no details', 'default', 'defaults'}:
                    state['reference_purpose'] = ''
                elif not imgs and low not in {'yes', 'y', 'yeah', 'yep', 'use these', 'references'}:
                    state['reference_purpose'] = str(text or '').strip()
        self._pending_music_clip_agent_request = state
        q = self._music_clip_agent_next_question(state)
        if q:
            self._append_framevision_assistant_reply(q)
        else:
            self._music_clip_agent_launch_pending()
        return True

    def _music_clip_agent_event(self, event: Dict[str, Any]) -> None:
        """Surface progress/results from a hidden Music Clip Creator instance."""
        try:
            data = dict(event or {})
        except Exception:
            return
        kind = str(data.get("type") or "").strip().lower()
        if kind == "progress":
            message = str(data.get("message") or "Music Clip Creator is working...").strip()
            self._append_framevision_assistant_reply(message)
            self._set_status(message, "working")
            return
        if kind == "hybrid_fallback":
            self._append_framevision_assistant_reply(str(data.get("message") or "Hybrid MiniMax model is unavailable. Falling back to normal Ref2VA."))
            self._set_status("MiniMax fallback active", "warning")
            return
        if kind == "clip_done":
            path = str(data.get("path") or "").strip()
            index = int(data.get("shot_index") or 0)
            attachments = [_make_attachment_entry(path)] if path and os.path.isfile(path) else []
            self._append_framevision_assistant_reply(
                f"Music video clip {index} is ready. Check it while I continue with the remaining clips.",
                attachments=attachments,
            )
            self._set_status(f"Music clip {index} ready", "success")
            return
        if kind == "clip_failed":
            index = int(data.get("shot_index") or 0)
            detail = str(data.get("message") or "").strip()
            log_path = str(data.get("log_path") or "").strip()
            extra = f"\n\n{detail}" if detail else ""
            if log_path:
                extra += f"\nLog: {log_path}"
            self._append_framevision_assistant_reply(f"Music video clip {index} failed, but the remaining clips can continue.{extra}")
            self._set_status(f"Music clip {index} failed", "error")
            return
        if kind == "final_done":
            path = str(data.get("path") or "").strip()
            attachments = [_make_attachment_entry(path)] if path and os.path.isfile(path) else []
            self._append_framevision_assistant_reply("The final assembled music video is ready.", attachments=attachments)
            self._set_status("Music video finished", "success")
            return
        if kind == "failed":
            self._append_framevision_assistant_reply(f"Music Clip Creator failed: {str(data.get('message') or 'Unknown error')}")
            self._set_status("Music Clip Creator failed", "error")

    def _music_clip_agent_launch_pending(self) -> None:
        state = dict(getattr(self, '_pending_music_clip_agent_request', None) or {})
        self._pending_music_clip_agent_request = None
        try:
            try:
                from helpers.fv_assistant_router import launch_music_clip_job  # type: ignore
            except Exception:
                from fv_assistant_router import launch_music_clip_job  # type: ignore
            event_callback = getattr(self, "_music_clip_agent_event_override", None)
            origin_info = getattr(self, "_music_clip_agent_origin_override", None)
            if isinstance(origin_info, dict) and str(origin_info.get("origin") or "").strip():
                state["assistant_origin"] = str(origin_info.get("origin") or "").strip()
                state["assistant_remote_chat_id"] = str(origin_info.get("chat_id") or "").strip()
            else:
                # A wizard launched from FrameVision chat stays in FrameVision chat.
                state["assistant_origin"] = "framevision_chat"
                state.pop("assistant_remote_chat_id", None)
            if not callable(event_callback):
                event_callback = self._music_clip_agent_event
            ok, msg = launch_music_clip_job(state, event_callback=event_callback)
            if ok:
                self._music_clip_agent_has_active_project = True
        except Exception as exc:
            ok, msg = False, f'Could not start Music Clip Creator: {exc}'
        self._append_framevision_assistant_reply(msg)
        self._set_status('Music Clip Creator started' if ok else 'Music Clip Creator failed', 'success' if ok else 'error')

    def _music_clip_agent_followup_action(self, text: str) -> str:
        """Recognize commands that belong to the active Music Clip wizard."""
        if not bool(getattr(self, "_music_clip_agent_has_active_project", False)):
            return ""
        low = re.sub(r'\s+', ' ', str(text or '').strip().lower()).strip(' .!?')
        mapping = {
            'assemble': 'assemble',
            'assemble it': 'assemble',
            'assemble video': 'assemble',
            'assemble final': 'assemble',
            'assemble final video': 'assemble',
            'finish': 'assemble',
            'finish video': 'assemble',
            'continue': 'continue',
            'resume': 'continue',
            'continue generation': 'continue',
            'generate missing': 'continue',
            'generate missing clips': 'continue',
            'open project': 'open',
            'show project': 'open',
        }
        return mapping.get(low, "")

    def _music_clip_agent_handle_followup(self, text: str) -> bool:
        action = self._music_clip_agent_followup_action(text)
        if not action:
            return False
        try:
            try:
                from helpers.fv_assistant_router import control_latest_music_clip_job  # type: ignore
            except Exception:
                from fv_assistant_router import control_latest_music_clip_job  # type: ignore
            ok, msg = control_latest_music_clip_job(action)
        except Exception as exc:
            ok, msg = False, f'Could not control the current Music Clip wizard project: {exc}'
        self._append_framevision_assistant_reply(msg)
        self._set_status('Music Clip Creator working' if ok else 'Music Clip Creator action failed', 'working' if ok else 'error')
        return True

    def _planner_agent_is_start_command(self, text: str) -> bool:
        if not self._agent_triggers_enabled():
            return False
        first = next((ln.strip().lower() for ln in str(text or '').splitlines() if ln.strip()), '')
        # Accept both command-style wording ("start planner") and the natural
        # agent wording the UI encourages ("use the planner to create ...").
        # Keep this anchored to the beginning of the first non-empty line so a
        # normal discussion ABOUT the Planner does not accidentally launch it.
        return bool(
            re.match(r'^(?:create|start|make|run|open)\s+(?:the\s+)?(?:framevision\s+)?planner\b', first)
            or re.match(r'^(?:create|make)\s+(?:a\s+)?(?:video\s+plan|storyline)\b', first)
            # Natural agent language: "use the planner" may be the whole
            # command; the wizard can then ask for the missing idea/details.
            or re.match(r'^use\s+(?:the\s+)?(?:framevision\s+)?planner\b', first)
            or re.match(r'^(?:with|using)\s+(?:the\s+)?(?:framevision\s+)?planner\s*[,,:-]?\s*(?:create|make|plan|build|generate)\b', first)
            or re.match(r'^(?:the\s+)?(?:framevision\s+)?planner\s*[:,-]\s*(?:create|make|plan|build|generate)\b', first)
            # Also support the way a person is likely to phrase the request:
            # "create a video with the planner ..." / "make a music video
            # using FrameVision Planner ...".  Keep an action verb at the
            # beginning so questions ABOUT the planner do not fire it.
            or re.match(r'^(?:create|make|generate|build|plan)\s+(?:a\s+)?(?:music\s+)?video\b.*\b(?:with|using)\s+(?:the\s+)?(?:framevision\s+)?planner\b', first)
        )

    def _planner_agent_duration(self, text: str) -> int:
        low = str(text or '').lower()
        m = re.search(r'\b(\d+(?:\.\d+)?)\s*(?:minutes?|mins?|min)\b', low)
        if m:
            return max(5, int(round(float(m.group(1)) * 60.0)))
        m = re.search(r'\b(\d+(?:\.\d+)?)\s*(?:seconds?|secs?|sec|s)\b', low)
        if m:
            return max(5, int(round(float(m.group(1)))))
        m = re.search(r'\b(\d{1,2}):(\d{2})\b', low)
        if m:
            return max(5, int(m.group(1)) * 60 + int(m.group(2)))
        return 0

    def _planner_agent_extra_info(self, text: str) -> str:
        """Extract Planner Extra info without creating a separate visual-genre gate.

        Planner's Extra info box is the persistent style/context channel.  For
        MiniMax especially, the old visual-genre selector is no longer a
        required field, but useful style words from the request still belong in
        Extra info so Planner can carry them into every generated prompt.
        """
        raw = str(text or '').strip()
        low = raw.lower()
        m = re.search(r'\bextra\s+info\s*:\s*([^\n]+)', raw, re.I)
        if m:
            return m.group(1).strip()
        # Accept old explicit style/genre labels as Extra info for compatibility.
        m = re.search(r'\b(?:visual\s+)?(?:genre|style)\s*:\s*([^\n,;]+)', raw, re.I)
        if m:
            return m.group(1).strip()
        common = (
            ('photorealistic', 'photorealistic'), ('photo realistic', 'photorealistic'),
            ('realistic', 'realistic'), ('pixar', 'Pixar-style 3D animation'),
            ('manga', 'manga'), ('anime', 'anime'), ('cartoon', 'cartoon'),
            ('comic book', 'comic-book'), ('watercolor', 'watercolor'), ('watercolour', 'watercolor'),
            ('oil painting', 'oil painting'), ('claymation', 'claymation'),
            ('stop motion', 'stop-motion'), ('cyberpunk', 'cyberpunk'),
            ('surreal', 'surreal'), ('abstract', 'abstract'),
        )
        found = []
        for token, value in common:
            if re.search(r'\b' + re.escape(token) + r'\b', low) and value not in found:
                found.append(value)
        return ', '.join(found)

    def _planner_agent_visual_style(self, text: str) -> str:
        # Legacy compatibility for older callers. New Planner Agent code treats
        # this as Extra info rather than a mandatory genre selector.
        return self._planner_agent_extra_info(text)

    def _planner_agent_extract_spec(self, text: str, attachments: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        raw = str(text or '').strip()
        low = raw.lower()
        spec: Dict[str, Any] = {'raw_request': raw}
        d = self._planner_agent_duration(raw)
        if d:
            spec['duration_sec'] = d
        extra_info = self._planner_agent_extra_info(raw)
        if extra_info:
            spec['extra_info'] = extra_info
        if 'minimax' in low:
            spec['video_model'] = 'minimax_h3'
        elif ('ltx 2.5' in low) or ('ltx2.5' in low) or ('ltx25' in low):
            spec['video_model'] = 'ltx25'
        elif ('ltx 2.3' in low) or ('ltx2.3' in low) or ('ltx23' in low):
            spec['video_model'] = 'ltx23'
        elif 'hunyuan' in low:
            spec['video_model'] = 'hunyuan'
        elif 'wan 2.2' in low or 'wan2.2' in low:
            spec['video_model'] = 'wan22'
        # Planner resolution parser. Keep MiniMax's native 960x544 / 544p
        # distinct from the other presets so a Telegram reply such as
        # "MiniMax H3, 544p, landscape" is accepted in one message.
        if '960x544' in low or '960×544' in low or re.search(r'\b544p?\b', low):
            spec['quality'] = '544p'
        elif '704' in low:
            spec['quality'] = '704p'
        elif '480' in low:
            spec['quality'] = '480p'
        elif '1088' in low or '1080' in low:
            spec['quality'] = '1088p'
        elif '1344' in low or re.search(r'\b768p?\b', low):
            spec['quality'] = '768p'
        if 'portrait' in low or '9:16' in low:
            spec['aspect'] = 'portrait'
        elif 'square' in low or '1:1' in low:
            spec['aspect'] = 'square'
        elif 'landscape' in low or '16:9' in low:
            spec['aspect'] = 'landscape'
        if 'krea 2' in low or 'krea2' in low:
            spec['image_model'] = 'krea2'
        if re.search(r'\b(?:use\s+)?last\s+frame\s+as\s+(?:the\s+)?(?:next\s+)?start(?:ing)?\s+frame\b', low) or 'last frame chain' in low:
            spec['use_last_frame_as_start'] = True
        if re.search(r'\b(?:no|without)\s+music\b', low):
            spec['music_mode'] = 'none'
        elif 'ace step' in low or 'ace-step' in low or 'ace15' in low:
            spec['music_mode'] = 'ace15'
            if 'lyrics' in low and not re.search(r'\bno\s+lyrics\b|\binstrumental\b', low):
                spec['create_lyrics'] = True
        if str(spec.get('music_mode') or '') == 'ace15':
            try:
                _g, _sub = self._ace15_find_subgenre(raw)
                if _sub:
                    spec['ace15_preset'] = str(_sub)
                elif _g:
                    spec['ace15_preset'] = str(_g)
                else:
                    _g2 = self._ace15_find_genre(raw)
                    if _g2:
                        spec['ace15_preset'] = str(_g2)
            except Exception:
                pass
        # Anything after "idea:" is unambiguously the project idea.
        mi = re.search(r'\bidea\s*:\s*(.+)', raw, re.I | re.S)
        if mi:
            spec['idea'] = mi.group(1).strip()
        imgs = []
        for att in list(attachments or []):
            try:
                if str(att.get('kind') or '').lower() == 'image':
                    path = str(att.get('path') or '').strip()
                    if path and os.path.isfile(path):
                        imgs.append(path)
            except Exception:
                pass
        if imgs:
            spec['minimax_reference_images'] = imgs[:9]

        # MiniMax Planner auto reference-sheet override.  The default is handled
        # by the Planner bridge: MiniMax + no supplied refs => ON.
        # Only explicit wording changes that default.
        if re.search(r'\b(?:no|disable|without|skip)\s+(?:auto\s+)?(?:character\s+)?ref(?:erence)?\s*sheet', low) or re.search(r'\bdo\s+not\s+create\s+(?:character\s+)?ref(?:erence)?\s*sheet', low):
            spec['create_ref_sheets'] = False
        elif re.search(r'\b(?:create|use|enable|auto(?:matically)?)\s+(?:character\s+)?ref(?:erence)?\s*sheet', low):
            spec['create_ref_sheets'] = True
        return spec

    def _planner_agent_merge_reply(self, state: Dict[str, Any], text: str, attachments: Optional[List[Dict[str, Any]]] = None) -> None:
        parsed = self._planner_agent_extract_spec(text, attachments)
        explicit = set(str(x) for x in (state.get('planner_custom_fields') or []))
        for k, v in parsed.items():
            if k != 'raw_request' and v not in (None, '', [], 0):
                state[k] = v
                if state.get('planner_defaults_decision') == 'custom' and k in {
                    'video_model', 'quality', 'aspect', 'image_model', 'use_last_frame_as_start', 'create_ref_sheets'
                }:
                    explicit.add(k)
        if explicit:
            state['planner_custom_fields'] = sorted(explicit)

    def _planner_agent_apply_defaults(self, state: Dict[str, Any]) -> None:
        # These mirror the normal Planner path the user expects when no extra
        # generation settings were requested.  Explicit user settings always
        # win because setdefault() never overwrites them.
        state.setdefault('video_model', 'ltx23')
        state.setdefault('quality', '704p')
        state.setdefault('aspect', 'landscape')
        state.setdefault('image_model', 'krea2')
        state.setdefault('use_last_frame_as_start', False)
        # None means "automatic": MiniMax + no user refs => create sheets;
        # other video models => off.
        state.setdefault('create_ref_sheets', None)

    def _planner_agent_next_question(self, state: Dict[str, Any]) -> str:
        if not str(state.get('idea') or '').strip():
            return 'What is the idea/story for the Planner video?'
        if 'story_prompt_decision' not in state:
            return ('Is the idea you gave me the final story prompt, or shall I enhance the story idea first? '
                    'Answer "use it" or "enhance it".')
        if state.get('story_prompt_decision') == 'enhance' and bool(state.get('story_enhancing')):
            return ''
        if state.get('story_prompt_decision') == 'enhance' and not bool(state.get('story_enhanced_reviewed')):
            return ''
        if int(state.get('duration_sec') or 0) <= 0:
            return 'How long should the video be? You can answer for example: 90 seconds, 2 minutes, or 2:30.'
        if 'music_mode' not in state:
            return 'Music: no music, or create music with Ace Step 1.5?'
        if str(state.get('music_mode') or '') == 'ace15':
            if not str(state.get('ace15_preset') or '').strip():
                return 'Which ACE-Step genre/preset should the Planner use? I will select the existing FrameVision preset rather than inventing a genre prompt.'
            if 'create_lyrics' not in state:
                return 'Should the Planner create lyrics too? (yes/no)'

        # Before a Planner job starts, explicitly offer the known default path.
        # This prevents a short request from silently launching with settings the
        # user did not get a chance to review.
        if 'planner_defaults_decision' not in state:
            return ('Shall I use the Planner defaults? '
                    'Krea 2 + LTX 2.3 + landscape + 704p + no last-frame-as-start-frame. '
                    'Answer yes to start with those defaults, or no and tell me what you want to change.')
        if state.get('planner_defaults_decision') == 'custom':
            custom_fields = set(str(x) for x in (state.get('planner_custom_fields') or []))
            if not state.get('planner_custom_settings_received'):
                return ('What would you like to change? You can specify only what matters, for example '
                        '"use MiniMax", "LTX 2.5, portrait", "480p + MiniMax", or '
                        '"use last frame as start frame".')
            # If the user declined the defaults and only changed the video model,
            # do not silently inherit 704p. Resolution is expensive and must be
            # explicit for a custom video-model choice. Aspect may still keep the
            # normal landscape default when omitted.
            if 'video_model' in custom_fields and 'quality' not in custom_fields:
                if str(state.get('video_model') or '').lower() == 'minimax_h3':
                    return ('You changed the video model to MiniMax H3. What resolution should I use? '
                            'Choose 480p (832×448), 544p (960×544), 704p, 768p, or 1088p. '
                            'You can include the aspect too, for example `480p landscape`.')
                return ('You changed the video model. What resolution should I use? '
                        'For example `704p landscape` or `480p portrait`.')

        # Keep the Telegram choice for user-provided MiniMax refs.
        # If the user says no, Planner can still auto-create its own ref sheets.
        if str(state.get('video_model') or '').lower() == 'minimax_h3' and 'use_minimax_refs' not in state:
            return (
                'Do you want to provide your own MiniMax reference image(s)? (yes/no)\n\n'
                'If you choose no, Planner will automatically create reference sheet(s) '
                'for recurring characters when needed.'
            )
        if bool(state.get('use_minimax_refs')) and not list(state.get('minimax_reference_images') or []):
            return 'Upload the MiniMax reference image(s) here, then send a message such as "use these". You can attach up to 9 images.'
        return ''

    def _planner_agent_start_flow(self, text: str, attachments: Optional[List[Dict[str, Any]]] = None) -> None:
        state = self._planner_agent_extract_spec(text, attachments)
        # A concise command may put the concept after the Planner keyword. Do not guess if it is only settings.
        low = str(text or '').lower()
        if 'idea' not in state:
            tail = str(text or '').strip()
            # Strip whichever supported Planner command prefix was used, leaving
            # only the user's actual idea/settings for the normal spec parser.
            prefixes = (
                r'^(?:create|start|make|run|open)\s+(?:the\s+)?(?:framevision\s+)?planner\b\s*[:,-]?\s*',
                # "use the planner" and "use the planner to create"
                # both enter the same guided workflow.
                r'^use\s+(?:the\s+)?(?:framevision\s+)?planner\b(?:\s+to\s+(?:create|make|plan|build|generate))?\s*[:,-]?\s*',
                r'^(?:with|using)\s+(?:the\s+)?(?:framevision\s+)?planner\s*[,,:-]?\s*(?:create|make|plan|build|generate)\b\s*[:,-]?\s*',
                r'^(?:the\s+)?(?:framevision\s+)?planner\s*[:,-]\s*(?:create|make|plan|build|generate)\b\s*[:,-]?\s*',
                # For "create a video with the planner ...", strip both the
                # action and the planner routing phrase; what remains can be
                # treated as the idea/settings.
                r'^(?:create|make|generate|build|plan)\s+(?:a\s+)?(?:music\s+)?video\s+(?:with|using)\s+(?:the\s+)?(?:framevision\s+)?planner\b\s*[:,-]?\s*',
            )
            for _prefix in prefixes:
                _stripped = re.sub(_prefix, '', tail, flags=re.I)
                if _stripped != tail:
                    tail = _stripped
                    break
            if tail and len(tail.split()) >= 4 and not re.fullmatch(r'(?:minimax|ltx\s*2\.5|ltx25|\d+p?|portrait|landscape|krea\s*2|ace\s*step|lyrics|music|no\s+music|[,/+\s-])+', tail, re.I):
                state['idea'] = tail
        self._pending_planner_agent_request = state
        q = self._planner_agent_next_question(state)
        if q:
            self._append_framevision_assistant_reply(q)
            return
        self._planner_agent_launch_pending()

    def _planner_agent_story_skill_template(self) -> Tuple[str, str]:
        """Choose the best Agent-enabled pinned skill for Planner story enhancement.

        Pinned-chat tags are intentionally the primary signal. This keeps the
        feature portable: users can name their own chats however they like.
        """
        try:
            self._load_pinned_chats()
        except Exception:
            pass
        best = None
        best_score = -1
        for pinned in list(getattr(self, 'pinned_chats', []) or []):
            if not bool(pinned.get('agent_enabled', True)):
                continue
            template = str(pinned.get('template') or '').strip()
            if not template:
                continue
            tags = set(self._normalize_pinned_tags(pinned.get('tags', [])))
            name = str(pinned.get('name') or '').strip()
            blob = ' '.join([name.lower(), str(pinned.get('description') or '').lower(), ' '.join(tags)])
            score = 0
            for tag, weight in (
                ('story enhancer', 8), ('prompt enhancer', 7), ('video', 5), ('a.i. video', 5),
                ('planner', 5), ('prompt writer', 4), ('cinematic', 2),
            ):
                if tag in tags or tag in blob:
                    score += weight
            # Preserve compatibility with the old example skill without requiring its exact name.
            if 'advanced prompt writer' in blob:
                score += 4
            if score > best_score:
                best_score = score
                best = (name or 'Pinned Agent skill', template)
        if best is not None and best_score > 0:
            return best
        fallback = (
            'You enhance short story ideas for the FrameVision video Planner. '
            'Preserve the user\'s concept and facts. Add useful visual actions, locations, '
            'progression and concrete scene details, but do not add emotional interpretation, '
            'character psychology, moral themes, symbolism, or unrelated cinematic filler. '
            'Do not turn the result into a shot list unless the user asks. Return only the improved story idea.'
        )
        return 'built-in FrameVision story enhancer', fallback

    def _planner_agent_begin_story_enhancement(self, state: Dict[str, Any]) -> None:
        state['story_prompt_decision'] = 'enhance'
        state['story_enhancing'] = True
        state['story_enhanced_reviewed'] = False
        state.setdefault('story_original_idea', str(state.get('idea') or '').strip())
        self._pending_planner_agent_request = state

        skill_name, _template = self._planner_agent_story_skill_template()
        if skill_name == 'built-in FrameVision story enhancer':
            self._append_framevision_assistant_reply(
                'No suitable Agent-enabled pinned story/prompt skill was found, so I am using the built-in LLM story-enhancement instruction instead.'
            )
        else:
            self._append_framevision_assistant_reply(
                f'Enhancing the story idea with pinned Agent skill "{skill_name}"...'
            )

        # Agent commands themselves do not require the LLM to be loaded.  Only
        # wake it here when the user explicitly asks for enhancement.
        try:
            self._validate_runner_and_model()
        except Exception as exc:
            self._planner_agent_story_skill_failed(str(exc))
            return
        if not self._same_loaded_config() or not self.server_ready:
            self._planner_skill_waiting_for_server = True
            self._set_status('Loading LLM for story-enhancement skill...', 'loading')
            self._load_selected_model()
            return
        self._planner_agent_start_story_skill_generation()

    def _planner_agent_start_story_skill_generation(self) -> None:
        state = getattr(self, '_pending_planner_agent_request', None)
        if not isinstance(state, dict) or not bool(state.get('story_enhancing')):
            return
        if not self.server_ready:
            self._planner_skill_waiting_for_server = True
            return
        if self._planner_skill_thread is not None and self._planner_skill_thread.isRunning():
            return

        skill_name, template = self._planner_agent_story_skill_template()
        idea = str(state.get('story_original_idea') or state.get('idea') or '').strip()
        style = str(state.get('extra_info') or '').strip()
        user_request = (
            'Enhance this story idea for use as the main idea/story prompt in FrameVision Planner.\n'
            f'Planner Extra info: {style or "not specified"}\n\n'
            f'Original story idea:\n{idea}\n\n'
            'Return the enhanced story idea only. Keep it as one coherent project-level story/concept, '
            'not a numbered shot list. Preserve the requested subject, events, style and intent.'
        )
        # This is an internal Agent skill call, not a normal visible chat turn.
        # Thinking-capable Qwen models can otherwise place their scratch reasoning
        # (for example "The user wants me to...") in the normal content stream.
        # Preserve the user's pinned skill, but add a strict output contract and
        # Qwen's /no_think control for this one-shot specialist call.
        skill_output_contract = (
            '\n\nAGENT SKILL OUTPUT CONTRACT:\n'
            '- Return ONLY the finished enhanced story prompt.\n'
            '- Do not describe the task, the user, your reasoning, analysis, plan, or decisions.\n'
            '- Do not write preambles such as "The user wants...", "I need to...", or "Here is...".\n'
            '- Start immediately with the actual enhanced story text.\n'
            '- Do not include <think>, Thinking:, Reasoning:, Analysis:, or Final Answer: labels.\n'
            '/no_think'
        )
        messages = [
            {'role': 'system', 'content': template + skill_output_contract},
            {'role': 'user', 'content': user_request + '\n\n/no_think'},
        ]
        self._set_status(f'Using Agent skill: {skill_name}', 'loading')
        thread = ChatCompletionThread(
            self.server_url,
            messages,
            self.settings_dialog.reply_tokens(),
            self.settings_dialog.sp_temp.value(),
            self.settings_dialog.sp_top_p.value(),
            self.settings_dialog.sp_top_k.value(),
            self.settings_dialog.sp_repeat_penalty.value(),
            self.settings_dialog.sp_generation_timeout.value(),
            self,
            reasoning_effort="off" if _is_qwen4_model(self.loaded_model_path) else None,
        )
        self._planner_skill_thread = thread
        thread.succeeded.connect(self._planner_agent_story_skill_succeeded)
        thread.failed.connect(self._planner_agent_story_skill_failed)
        thread.finished.connect(self._planner_agent_story_skill_finished)
        thread.start()

    @staticmethod
    def _planner_agent_clean_story_skill_output(text: str) -> str:
        """Remove only obvious model meta-output from an internal story skill result.

        The primary protection is /no_think above.  This is deliberately
        conservative so legitimate story prose is not accidentally deleted.
        """
        raw = str(text or '').strip()
        if not raw:
            return ''
        answer, _reasoning = _split_inline_reasoning(raw)
        raw = str(answer or raw).strip()
        raw = re.sub(r'<(?:think|thinking|reasoning)>.*?</(?:think|thinking|reasoning)>', '', raw, flags=re.I | re.S).strip()

        # Remove common one-line preambles only when they occur at the start.
        # Do not broadly search for these phrases inside the story itself.
        preamble_patterns = (
            r'^\s*(?:the user wants(?: me)? to|the user is asking(?: me)? to|i need to|i should|we need to|my task is to)\b[^\n]*\n+',
            r'^\s*(?:analysis|reasoning|thinking|thought process)\s*:\s*[^\n]*(?:\n+|$)',
            r'^\s*(?:here(?:\'s| is) (?:the )?(?:enhanced|improved|rewritten) (?:story|prompt|idea)[^:]*:)\s*',
        )
        changed = True
        while changed and raw:
            changed = False
            for pattern in preamble_patterns:
                cleaned = re.sub(pattern, '', raw, count=1, flags=re.I)
                if cleaned != raw:
                    raw = cleaned.strip()
                    changed = True
                    break
        return raw.strip()

    def _planner_agent_story_skill_succeeded(self, payload: object) -> None:
        current = getattr(self, '_pending_planner_agent_request', None)
        if not isinstance(current, dict):
            return
        enhanced = ''
        if isinstance(payload, dict):
            enhanced = str(payload.get('content') or '').strip()
        else:
            enhanced = str(payload or '').strip()
        enhanced = self._planner_agent_clean_story_skill_output(enhanced)
        current['story_enhancing'] = False
        if not enhanced or enhanced == '[Model returned an empty response]':
            self._planner_agent_story_skill_failed('The LLM returned an empty enhancement.')
            return
        current['idea'] = enhanced
        current['story_enhanced_reviewed'] = False
        self._pending_planner_agent_request = current
        self._append_framevision_assistant_reply(
            'Enhanced story idea:\n\n' + enhanced +
            '\n\nReview it before I continue. Reply "use it" to accept it, or send your edited version and I will use that instead.'
        )
        self._set_status('Enhanced story ready for review', 'ready')

    def _planner_agent_story_skill_failed(self, error: str) -> None:
        current = getattr(self, '_pending_planner_agent_request', None)
        if not isinstance(current, dict):
            return
        original = str(current.get('story_original_idea') or current.get('idea') or '').strip()
        if original:
            current['idea'] = original
        current['story_enhancing'] = False
        current['story_prompt_decision'] = 'use'
        current['story_enhanced_reviewed'] = True
        self._pending_planner_agent_request = current
        self._append_framevision_assistant_reply(
            'Story enhancement failed, so I kept your original idea. ' + str(error or '')
        )
        self._set_status('Story enhancement failed', 'error')
        q = self._planner_agent_next_question(current)
        if q:
            self._append_framevision_assistant_reply(q)
        else:
            self._planner_agent_launch_pending()

    def _planner_agent_story_skill_finished(self) -> None:
        self._planner_skill_thread = None

    def _planner_agent_handle_pending(self, text: str, attachments: Optional[List[Dict[str, Any]]] = None) -> bool:
        state = getattr(self, '_pending_planner_agent_request', None)
        if not isinstance(state, dict):
            return False
        low = str(text or '').strip().lower()
        if low in {'cancel', 'cancel planner', 'stop', 'never mind', 'nevermind'}:
            self._pending_planner_agent_request = None
            self._append_framevision_assistant_reply('Planner setup cancelled.')
            return True
        if not str(state.get('idea') or '').strip():
            state['idea'] = str(text or '').strip()
            # Keep any explicitly supplied style/context in Planner Extra info.
            extra = self._planner_agent_extra_info(text)
            if extra:
                state['extra_info'] = extra
        elif 'story_prompt_decision' not in state:
            if re.search(r'\b(enhance|expand|improve|rewrite)\b', low):
                self._planner_agent_begin_story_enhancement(state)
                return True
            if re.search(r'\b(use it|use this|keep it|as is|final|yes|okay|ok)\b', low):
                state['story_prompt_decision'] = 'use'
                state['story_enhanced_reviewed'] = True
            else:
                self._append_framevision_assistant_reply('Please answer "use it" if this is the final prompt, or "enhance it" if you want me to improve the story idea first.')
                return True
        elif state.get('story_prompt_decision') == 'enhance' and not bool(state.get('story_enhanced_reviewed')):
            if bool(state.get('story_enhancing')):
                self._append_framevision_assistant_reply('The story enhancer is still working. I will show you the result as soon as it is ready.')
                return True
            if re.search(r'^\s*(use it|use this|accept|looks good|good|yes|ok|okay)\b', low):
                state['story_enhanced_reviewed'] = True
            else:
                edited = str(text or '').strip()
                if not edited:
                    self._append_framevision_assistant_reply('Reply "use it" to accept the enhanced prompt, or send your edited story prompt.')
                    return True
                state['idea'] = edited
                state['story_enhanced_reviewed'] = True
        elif int(state.get('duration_sec') or 0) <= 0:
            d = self._planner_agent_duration(text)
            if d:
                state['duration_sec'] = d
            else:
                self._append_framevision_assistant_reply('I could not read that duration. Try for example: 90 seconds, 2 minutes, or 2:30.')
                return True
        elif 'music_mode' not in state:
            if re.search(r'\b(no|none|without)\b', low):
                state['music_mode'] = 'none'
            elif 'ace' in low or re.search(r'\b(create|generate|yes)\b', low):
                state['music_mode'] = 'ace15'
                if 'lyrics' in low and 'no lyrics' not in low and 'instrumental' not in low:
                    state['create_lyrics'] = True
            else:
                self._append_framevision_assistant_reply('Please answer either "no music" or "create with Ace Step 1.5".')
                return True
        elif str(state.get('music_mode') or '') == 'ace15' and not str(state.get('ace15_preset') or '').strip():
            state['ace15_preset'] = str(text or '').strip()
        elif str(state.get('music_mode') or '') == 'ace15' and 'create_lyrics' not in state:
            state['create_lyrics'] = bool(re.search(r'\b(yes|yeah|yep|create|lyrics)\b', low) and not re.search(r'\b(no|instrumental)\b', low))
        elif 'planner_defaults_decision' not in state:
            # Resolve the review question.  A plain yes uses the full default
            # path.  A no may include overrides in the same sentence; parse
            # those immediately and keep every unspecified setting at default.
            if re.match(r'^\s*(yes|yeah|yep|sure|ok|okay)\b', low):
                state['planner_defaults_decision'] = 'default'
                self._planner_agent_apply_defaults(state)
            elif re.match(r'^\s*(no|nope)\b', low):
                state['planner_defaults_decision'] = 'custom'
                state['planner_custom_fields'] = []
                self._planner_agent_apply_defaults(state)
                remainder = re.sub(r'^\s*(?:no|nope)\b[\s,;:.-]*', '', str(text or ''), flags=re.I).strip()
                if remainder:
                    self._planner_agent_merge_reply(state, remainder, attachments)
                    state['planner_custom_settings_received'] = True
            else:
                # Be forgiving: if the user answers the defaults question
                # directly with settings ("use MiniMax"), treat that as a no +
                # overrides rather than forcing them to type the word no.
                parsed = self._planner_agent_extract_spec(text, attachments)
                meaningful = any(k in parsed for k in ('video_model', 'quality', 'aspect', 'image_model', 'use_last_frame_as_start'))
                if meaningful:
                    state['planner_defaults_decision'] = 'custom'
                    state['planner_custom_fields'] = []
                    self._planner_agent_apply_defaults(state)
                    self._planner_agent_merge_reply(state, text, attachments)
                    state['planner_custom_settings_received'] = True
                else:
                    self._append_framevision_assistant_reply('Please answer yes to use the defaults, or no and tell me what you want to change.')
                    return True
        elif state.get('planner_defaults_decision') == 'custom' and not state.get('planner_custom_settings_received'):
            self._planner_agent_apply_defaults(state)
            self._planner_agent_merge_reply(state, text, attachments)
            state['planner_custom_settings_received'] = True
        elif state.get('planner_defaults_decision') == 'custom' and 'video_model' in set(state.get('planner_custom_fields') or []) and 'quality' not in set(state.get('planner_custom_fields') or []):
            # Follow-up to an explicit custom video-model choice.
            parsed = self._planner_agent_extract_spec(text, attachments)
            if 'quality' not in parsed:
                self._append_framevision_assistant_reply('Please choose the resolution first, for example `480p landscape` or `544p landscape`.')
                return True
            self._planner_agent_merge_reply(state, text, attachments)
        elif str(state.get('video_model') or '').lower() == 'minimax_h3' and 'use_minimax_refs' not in state:
            state['use_minimax_refs'] = bool(re.search(r'\b(yes|yeah|yep|use|reference)\b', low) and not re.search(r'\b(no|none|without)\b', low))
            self._planner_agent_merge_reply(state, text, attachments)
        elif bool(state.get('use_minimax_refs')) and not list(state.get('minimax_reference_images') or []):
            self._planner_agent_merge_reply(state, text, attachments)
            if not list(state.get('minimax_reference_images') or []):
                self._append_framevision_assistant_reply('I still need at least one uploaded image for the MiniMax references.')
                return True
        else:
            self._planner_agent_merge_reply(state, text, attachments)
        self._pending_planner_agent_request = state
        q = self._planner_agent_next_question(state)
        if q:
            self._append_framevision_assistant_reply(q)
        else:
            self._planner_agent_launch_pending()
        return True

    def _planner_agent_launch_pending(self) -> None:
        state = dict(getattr(self, '_pending_planner_agent_request', None) or {})
        if not state:
            return
        self._pending_planner_agent_request = None
        try:
            try:
                from helpers.fv_assistant_router import launch_planner_job  # type: ignore
            except Exception:
                from fv_assistant_router import launch_planner_job  # type: ignore
            ok, msg = launch_planner_job(state)
        except Exception as e:
            ok, msg = False, f'Could not start Planner: {e}'
        self._append_framevision_assistant_reply(msg)
        self._set_status('Planner queued' if ok else 'Planner start failed', 'ready' if ok else 'error')
        if ok:
            try:
                self._unload_llm_for_queue_job()
            except Exception:
                pass

    def _send_awareness(self, text, attachments):
        if not self._apply_send_button_guard():
            return
        command = (text.split() or [""])[0].lower()
        route = _aware.route_request(text, attachments)
        images = [a["path"] for a in attachments if a.get("kind") == "image" and a.get("path")]
        audio_path = (str(attachments[0].get("path") or "") if len(attachments)==1
                      and attachments[0].get("kind")=="audio" else "")
        if images and (command.startswith("/") or len(images) != len(attachments)):
            self._set_status("Attach images with an ordinary edit request. Use Chat for visual questions.", "error")
            return
        if not text:
            self._set_status("What would you like to do with this file?", "error")
            return
        if attachments and not images and not (audio_path and (route=="audio" or command in ("/run","/resume"))):
            self._set_status("Ask a question with one audio file. Use Chat for other media.", "error")
            return
        needs_model = route in ("read", "audio", "media") or (route=="task" and command in ("/run","/resume"))
        if needs_model and (not self.server_ready or not self._same_loaded_config()):
            self._set_status("Load the selected local model first, or type /help for offline reports.", "error")
            return
        self.btn_send.setEnabled(False)
        s = self._append_user_message_to_current_session(text, attachments)
        if not s:
            self._apply_send_button_guard()
            return
        user_message = s.messages[-1]
        user_message["fv_autonomous_route"] = route
        user_message["fv_task" if route in ("task","media") else "fv_read_only"] = True
        prior = [dict(role=m["role"], content=str(m.get("content") or ""))
                 for m in s.messages[:-1][-8:] if m.get("fv_read_only")
                 and m.get("fv_autonomous_route","read") in ("read","audio","capabilities")
                 and m.get("role") in ("user","assistant")
                 and not str(m.get("content") or "").startswith(
                     "No job was submitted by this reply. Use /queue")]
        cfg = self.settings_dialog
        self._active_generation_session_id = s.id
        self._auto_retry_templates = []
        self._last_memory_sources = []
        job = ChatCompletionThread(self.server_url or "", [], cfg.reply_tokens(),
            cfg.sp_temp.value(), cfg.sp_top_p.value(), cfg.sp_top_k.value(),
            cfg.sp_repeat_penalty.value(), cfg.sp_generation_timeout.value(), self,
            reasoning_effort=self._selected_reasoning_effort() if _is_qwen4_model(self.loaded_model_path or "") else None)
        job.awareness_task = (self.fv_root, text, prior, int(cfg.context_tokens() or 4096))
        job.autonomous_route = route
        job.autonomous_images = images
        job.autonomous_audio_path = audio_path
        job.autonomous_user_message_id = user_message["id"]
        job.report_model_ready = bool(self.server_ready and self._same_loaded_config())
        job.target_session_id = s.id
        job.succeeded.connect(self._on_chat_succeeded)
        job.failed.connect(self._on_chat_failed)
        job.finished.connect(self._on_chat_finished)
        job.speedUpdated.connect(self._on_chat_speed_updated)
        job.taskProgress.connect(self._agent_task_progress)
        self.chat_thread = job
        if route == "read":
            self._prepare_stream_voice(job)
        else:
            # Never stream internal planner JSON or intermediate analysis.
            self._cancel_stream_voice()
        if self.voice_answer_enabled:
            _nano_voice_log(self.fv_root, f"Autonomous reply started: route={route} streaming={job.stream_voice}")
        status={"read":"Autonomous · answering question…", "audio":"Autonomous · inspecting audio…",
                "media":"Autonomous · planning requested media jobs…", "task":"Autonomous · local task…",
                "queue":"Autonomous · checking actual queue files…", "capabilities":"Autonomous · checking capabilities…",
                "report":"Autonomous · inspecting FrameVision…"}
        self._set_status(status[route], "loading")
        self.btn_stop.setEnabled(needs_model)
        job.start()

    @QtCore.Slot(str)
    def _agent_task_progress(self, message):
        job=self.sender()
        if job is not self.chat_thread or job is None:return
        self._set_status(message,"loading")
        if message.startswith(("Plan ·","Verified ")):
            self._append_info_message_to_session(job.target_session_id, message)

    def _send_message(self):
        try:
            self._show_chat_view()
        except Exception:
            pass
        text = (self.ed_prompt.toPlainText() or "").strip()
        attachments = list(self.pending_attachments)
        if not text and not attachments:
            return

        if self._assistant_jobs_active():
            self._apply_send_button_guard()
            self._set_status("Queue job running — sending is disabled until the job is finished", "loading")
            return

        if self._awareness_enabled:
            self._send_awareness(text, attachments)
            return
        save_mem, mem_title, mem_body = self._extract_memory_save_text(text)
        if save_mem and mem_body:
            s = self._append_user_message_to_current_session(text, attachments)
            if not s:
                return
            try:
                path = self._write_memory_note(mem_title or "Saved memory", mem_body, _memory_saved_notes_dir(self.fv_root), {"source_text": text})
                self._append_framevision_assistant_reply(f"Saved to memory: {os.path.relpath(path, self.fv_root)}")
                self._set_status("Saved to memory", "ready")
            except Exception as e:
                self._append_framevision_assistant_reply(f"Could not save to memory: {e}")
                self._set_status("Memory save failed", "error")
            return

        if self._looks_like_memory_choice_request(text):
            s = self._append_user_message_to_current_session(text, attachments)
            if not s:
                return
            self._ask_memory_source_choice(s.id, text)
            return

        if self._agent_triggers_enabled() and getattr(self, "_pending_model_manager_request", None) is not None and text:
            if self._agent_model_manager_handle_pending(text):
                return

        if self._agent_triggers_enabled() and text and self._agent_model_manager_intent(text):
            if self._agent_model_manager_start(text):
                return

        if self._agent_triggers_enabled() and text and self._agent_maybe_offer_missing_model_for_generation(text):
            return

        if self._agent_triggers_enabled() and getattr(self, "_pending_music_clip_agent_request", None) is not None and (text or attachments):
            s = self._append_user_message_to_current_session(text, attachments)
            if not s:
                return
            if self._music_clip_agent_handle_pending(text, attachments):
                return

        if self._agent_triggers_enabled() and self._music_clip_agent_is_start_command(text):
            s = self._append_user_message_to_current_session(text, attachments)
            if not s:
                return
            self._music_clip_agent_start_flow(text, attachments)
            return

        # Follow-up ownership: once the Music Clip wizard has launched a project,
        # short commands such as "assemble" belong to that project.  Handle them
        # before Planner/general-agent routing so an older job cannot steal them.
        if self._agent_triggers_enabled() and self._music_clip_agent_followup_action(text):
            s = self._append_user_message_to_current_session(text, attachments)
            if not s:
                return
            if self._music_clip_agent_handle_followup(text):
                return

        if self._agent_triggers_enabled() and getattr(self, "_pending_planner_agent_request", None) is not None and (text or attachments):
            s = self._append_user_message_to_current_session(text, attachments)
            if not s:
                return
            if self._planner_agent_handle_pending(text, attachments):
                return

        if self._agent_triggers_enabled() and self._planner_agent_is_start_command(text):
            s = self._append_user_message_to_current_session(text, attachments)
            if not s:
                return
            self._planner_agent_start_flow(text, attachments)
            return

        if self._agent_triggers_enabled() and getattr(self, "_pending_ace15_music_request", None) is not None and text:
            s = self._append_user_message_to_current_session(text, attachments)
            if not s:
                return
            if self._handle_pending_ace15_music_message(text):
                return

        if self._agent_triggers_enabled() and self._is_ace15_music_start_command(text) and self._ace15_music_intent(text):
            s = self._append_user_message_to_current_session(text, attachments)
            if not s:
                return
            self._start_ace15_music_flow(requested_text=text)
            return

        if self._agent_triggers_enabled() and getattr(self, "_pending_seedvr2_request", None) is not None and (text or attachments):
            s = self._append_user_message_to_current_session(text, attachments)
            if not s:
                return
            if self._handle_pending_seedvr2_message(text,attachments):
                return

        if self._agent_triggers_enabled() and self._looks_like_seedvr2_upscale_request(text, attachments):
            s = self._append_user_message_to_current_session(text, attachments)
            if not s:
                return
            src_paths = self._media_attachment_paths_for_seedvr2(attachments)
            is_video_src = bool(src_paths and Path(src_paths[0]).suffix.lower() in {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"})
            requested_resolution = self._seedvr2_parse_resolution_choice(text, [720, 1080, 1440] if is_video_src else None)
            self._start_seedvr2_upscale_flow(src_paths[0], requested_text=text, requested_resolution=requested_resolution)
            return

        if self._agent_triggers_enabled() and self._is_seedvr2_upscale_start_command(text) and not self._media_attachment_paths_for_seedvr2(attachments):
            if self._append_user_message_to_current_session(text,attachments):
                self._set_pending_seedvr2_state(dict(stage="choose_source",request=text))
                self._append_framevision_assistant_reply("Attach the image or video you want to upscale.")
            return

        # FrameVision Assistant command router.
        # Image-create commands are handled before requiring a loaded local LLM,
        # so users can queue FrameVision image jobs instead of getting a text-only
        # "I cannot create images" response. Normal chat still goes to the LLM.
        if self._agent_triggers_enabled() and (text or attachments) and getattr(self, "_fv_assistant_router", None) is not None and self._is_framevision_wizard_start_command(text):
            try:
                self._ensure_assistant_output_dirs()
                self._sync_assistant_router_output_dirs(self._assistant_router_intent_hint(text))
                route = self._fv_assistant_router.handle_user_text(text, attachments=attachments)
            except Exception as e:
                route = None
                try:
                    print("[fv assistant] router error:", e)
                except Exception:
                    pass
            if route is not None and getattr(route, "handled", False):
                s = self._append_user_message_to_current_session(text, attachments)
                if not s:
                    return
                self._append_framevision_assistant_reply(getattr(route, "message", "") or "Done.")
                if getattr(route, "queued", False):
                    try:
                        self._track_assistant_image_job(route)
                    except Exception as e:
                        print("[fv assistant] tracking error:", e)
                    try:
                        self._unload_llm_for_queue_job()
                    except Exception:
                        pass
                try:
                    self._set_status(("Video job queued" if getattr(route, "mode", "") == "video" and getattr(route, "queued", False) else "Image edit queued" if getattr(route, "mode", "") == "edit" and getattr(route, "queued", False) else "Image job queued" if getattr(route, "queued", False) else "Ready"), "ready")
                except Exception:
                    pass
                return

        try:
            self._validate_runner_and_model()
        except Exception as e:
            self._set_status(str(e), "error")
            QtWidgets.QMessageBox.warning(self, "Cannot send", str(e))
            return

        s = self._append_user_message_to_current_session(text, attachments)
        if not s:
            return

        tk, tv = self.current_template_choice()
        self._prepare_auto_retry_templates(self.current_model_path(), tk, tv)

        if not self._same_loaded_config() or not self.server_ready:
            self.pending_generate_session_id = s.id
            self._load_selected_model()
            return

        self._start_reply_request_for_current_session()

    def _on_chat_speed_updated(self, text: str):
        self._current_llm_speed_text = str(text or "").strip()
        self._update_header()

    def _append_info_message_to_session(self, session_id: str, text: str) -> None:
        s = self._find_session(session_id) if session_id else self._current_session()
        msg_text = str(text or "").strip()
        if not s or not msg_text:
            return
        now = datetime.now().isoformat(timespec="seconds")
        mid = str(uuid.uuid4())
        s.messages.append({
            "id": mid,
            "role": "info",
            "content": msg_text,
            "attachments": [],
            "timestamp": now,
            "loading": False,
        })
        s.updated_at = now
        if self.current_session_id == s.id:
            self.chat_view.add_message("info", msg_text, message_id=mid, loading=False)
            self.chat_view.scroll_to_bottom(force=True)
        self._refresh_chat_list()
        self._update_header()
        self._queue_save()

    def _on_chat_succeeded(self, payload):
        target_session_id = str(getattr(self.chat_thread, "target_session_id", "") or self._active_generation_session_id or self.current_session_id or "")
        s = self._find_session(target_session_id) if target_session_id else self._current_session()
        if not s:
            return
        images_payload: List[Dict] = []
        if isinstance(payload, dict):
            reply = str(payload.get("content", "") or "").strip()
            thinking = str(payload.get("thinking", "") or "").strip()
            images_payload = list(payload.get("images", []) or [])
            if bool(payload.get("loop_detected")):
                loop_reason = str(payload.get("loop_reason") or "repeated output").strip()
                reply = reply.rstrip() + f"\n\n[Generation stopped automatically: {loop_reason}.]"
            try:
                tok_s = float(payload.get("tokens_per_second") or 0.0)
                gen_tok = int(payload.get("completion_tokens") or 0)
                elapsed_s = float(payload.get("elapsed_s") or 0.0)
                estimated = payload.get("speed_source") == "estimate"
                approximate = "~" if estimated else ""
                stat_notes = " • estimated (thinking + answer)" if estimated else ""
                if payload.get("loop_detected"):
                    stat_notes += " • stopped early"
                if tok_s > 0:
                    extra = []
                    if gen_tok > 0:
                        extra.append(f"{approximate}{gen_tok} tok")
                    if elapsed_s > 0:
                        extra.append(f"{elapsed_s:.1f}s")
                    suffix = f" ({', '.join(extra)})" if extra else ""
                    if payload.get("magnitude"):
                        dec = payload.get("decode_tok_s")
                        ttft = payload.get("ttft_s")
                        if self._mag_runtime and isinstance(ttft, (float, int)):
                            try:
                                self._mag_runtime.log(f"Chat first token {ttft:.2f}s, total {elapsed_s:.2f}s")
                            except OSError:
                                pass
                        extras = f" • decode ~{dec:.1f} tok/s" if isinstance(dec, (int, float)) else ""
                        extras += f" • first token {ttft:.1f}s" if isinstance(ttft, (int, float)) else ""
                        self._last_llm_speed_text = f"speed: {approximate}{tok_s:.1f} tok/s overall{suffix}{extras}{stat_notes}"
                    else:
                        self._last_llm_speed_text = f"speed: {approximate}{tok_s:.1f} tok/s{suffix}{stat_notes}"
                else:
                    self._last_llm_speed_text = ""
                self._current_llm_speed_text = ""
            except Exception:
                self._current_llm_speed_text = ""
        else:
            reply, thinking = _split_inline_reasoning(str(payload or ""))
            self._current_llm_speed_text = ""
        if not self._memory_show_sources():
            reply = _hide_memory_attributions(reply)
        inspecting = hasattr(self.chat_thread, "awareness_task")
        _nano_voice_log(self.fv_root, f"Reply dispatch: autonomous={inspecting} enabled={self.voice_answer_enabled} checked={self.chk_answer_voice.isChecked()} chars={len(reply)}")
        if inspecting:
            spoken_reply = reply
            if getattr(self.chat_thread,"autonomous_result_kind","") == "task":
                spoken_reply = reply.splitlines()[0] if reply else ""
            images_payload = []
            label = getattr(self.chat_thread, "awareness_label", "")
            if label:
                reply += "\n\n" + label
        if not inspecting and self._try_auto_retry_after_bad_reply(reply, s.id):
            self._cancel_stream_voice()
            return
        self._auto_retry_templates = []
        saved_attachments: List[Dict] = []
        if images_payload:
            try:
                prompt_seed = self._last_user_text_sent or (s.messages[-1].get("content", "") if s.messages else "")
                saved_attachments = self._save_generated_images(images_payload, prompt_seed)
                if saved_attachments:
                    reply = (reply + "\n\n" if reply else "") + f"Saved image{'s' if len(saved_attachments) != 1 else ''} to output/images"
            except Exception as e:
                reply = (reply + "\n\n" if reply else "") + f"[Image save failed: {e}]"
        elif not inspecting and re.search(r"\b(?:here is|i generated|generated|creating|rendered)\b", reply or "", re.IGNORECASE) and re.search(r"\bimage\b", reply or "", re.IGNORECASE):
            reply = (reply + "\n\n" if reply else "") + "[No real image data was returned by the model/backend, so nothing could be saved. This reply is text only.]"
        try:
            sources = list(getattr(self, "_last_memory_sources", []) or [])
            if sources and self._memory_show_sources():
                shown = "\n".join([f"- {src}" for src in sources[:8]])
                reply = (reply + "\n\n" if reply else "") + "Memory/knowledge used:\n" + shown
        except Exception:
            pass
        if not inspecting and self._complete_pending_generation_update(reply, thinking, saved_attachments):
            self._auto_retry_templates = []
            return
        now = datetime.now().isoformat(timespec="seconds")
        mid = str(uuid.uuid4())
        s.messages.append({
            "id": mid,
            "role": "assistant",
            "content": reply,
            "thinking": thinking,
            "attachments": saved_attachments,
            "timestamp": now,
            "loading": False,
        })
        s.updated_at = now
        if self.current_session_id == s.id:
            self.chat_view.add_message("assistant", reply, thinking, attachments=saved_attachments, message_id=mid, loading=False)
            self.chat_view.scroll_to_bottom(force=True)
        self._refresh_chat_list()
        self._update_header()
        self._queue_save()
        self._set_status("Ready", "ready")
        if inspecting:
            kind = getattr(self.chat_thread, "autonomous_result_kind", "read")
            s.messages[-1]["fv_autonomous_route"] = kind
            s.messages[-1]["fv_task" if kind in ("task","media") else "fv_read_only"] = True
            if kind == "read" and getattr(self.chat_thread, "autonomous_route", "") == "media":
                # A conservative planner may decline a candidate; keep the
                # resulting conversation in the read-only history.
                for msg in reversed(s.messages[:-1]):
                    if msg.get("id") == getattr(self.chat_thread, "autonomous_user_message_id", ""):
                        msg.pop("fv_task", None)
                        msg["fv_read_only"] = True
                        msg["fv_autonomous_route"] = "read"
                        break
            self._queue_save()
            if self.voice_answer_enabled:
                _nano_voice_log(self.fv_root, f"Autonomous reply ready: {len(spoken_reply)} characters")
        # Dispatch the final answer independently of any diagnostic footer.
        self._finish_stream_or_speak(spoken_reply if inspecting else reply, s.id, mid)

    def _on_chat_failed(self, message: str):
        self._cancel_stream_voice()
        self._auto_retry_templates = []
        self.pending_retry_generation = False
        self._current_llm_speed_text = ""
        msg = str(message or "").strip()
        low = msg.lower()
        if "image input is not supported" in low and self._mag_backend == "Magnitude":
            msg += "\n\nMagnitude manages its own vision projectors. If this model cannot accept images in Magnitude, disable Magnitude in Chat Settings and reload with llama.cpp."
        elif "image input is not supported" in low and not self.active_mmproj_path:
            msg += "\n\nNo mmproj file was auto-detected next to this GGUF. Put the matching mmproj .gguf in the same model folder (or a mmproj/ subfolder) and reload the model."
        elif "image input is not supported" in low and self.active_mmproj_path:
            msg += f"\n\nmmproj currently attached: {self.active_mmproj_path}"
        pending_update = self._pending_generation_update if isinstance(self._pending_generation_update, dict) else None
        if pending_update:
            self._pending_generation_update = None
            try:
                _s, _m = self._find_session_message(str(pending_update.get("session_id") or ""), str(pending_update.get("assistant_message_id") or ""))
                if _m:
                    _m["loading"] = False
                    if self.current_session_id == str(pending_update.get("session_id") or ""):
                        self.chat_view.update_message(str(_m.get("id") or ""), loading=False)
                        self._refresh_one_message_version_controls(_m)
                    self._queue_save()
            except Exception:
                pass
        target_session_id = str(getattr(self.chat_thread, "target_session_id", "") or self._active_generation_session_id or self.current_session_id or "")
        self._append_info_message_to_session(target_session_id, f"Generation failed: {msg}")
        if (self._mag_runtime is not None and self._mag_runtime.alive()) or (self.server_process and self.server_process.state() != QtCore.QProcess.NotRunning):
            self._set_status("Ready", "ready")
        else:
            self._set_status("Runner stopped", "error")

    def _on_chat_finished(self):
        queued = getattr(self.chat_thread, "media_queued", False)
        state = self._stream_voice_state
        if state is not None and state["owner"] is self.chat_thread and not state["final"]:
            self._cancel_stream_voice()
        self.chat_thread = None
        self._active_generation_session_id = ""
        self._memory_context_mode_for_next_generation = "auto"
        self._apply_send_button_guard()
        self.btn_stop.setEnabled(False)
        if queued:
            self._unload_llm_for_queue_job()

    def _stop_generation(self):
        if self.chat_thread and hasattr(self.chat_thread, "awareness_task"):
            self.chat_thread.requestInterruption()
            self._cancel_stream_voice()
            self.btn_stop.setEnabled(False)
            self._set_status("Autonomous · stopping at the next checkpoint…", "loading")
            return
        if self._mag_task is not None:
            self._unload_model()
            self._set_status("Stopping Magnitude setup…", "loading")
            return
        if self.chat_thread and self.chat_thread.isRunning():
            self.chat_thread.requestInterruption()
            self._cancel_stream_voice()
            self.chat_view.add_message("info", "Stopping local generation and unloading the current model…")
            self.pending_generate_session_id = ""
            self._active_generation_session_id = ""
            self._cleanup_boot_thread()
            self._stop_process_only()
            self.btn_load.setEnabled(True)
            self.btn_unload.setEnabled(os.name=='nt')
            self._apply_send_button_guard()
            self.btn_stop.setEnabled(False)
            self._set_status("Stopped", "idle")
            self._update_header()
            return
        if (self._mag_runtime is not None or
                (self.server_process and self.server_process.state() != QtCore.QProcess.NotRunning)):
            self._unload_model()
            return
        self._set_status("Nothing running", "idle")

    def _refresh_attachment_list(self):
        self.lst_attachments.clear()
        for att in self.pending_attachments:
            item = QtWidgets.QListWidgetItem(_make_attachment_thumbnail(att), _attachment_display_text(att))
            item.setToolTip(str(att.get("path", "") or att.get("name", "")))
            item.setData(QtCore.Qt.UserRole, dict(att))
            item.setSizeHint(QtCore.QSize(0, 64))
            self.lst_attachments.addItem(item)
        self.lst_attachments.setVisible(bool(self.pending_attachments))

    def _attachment_from_item(self, item: Optional[QtWidgets.QListWidgetItem]) -> Optional[Dict[str, Any]]:
        if item is None:
            return None
        data = item.data(QtCore.Qt.UserRole)
        return dict(data) if isinstance(data, dict) else None

    def _preview_attachment(self, att: Optional[Dict[str, Any]]):
        if not isinstance(att, dict):
            return
        dlg = AttachmentPreviewDialog(att, self)
        dlg.exec()

    def _preview_attachment_item(self, item: Optional[QtWidgets.QListWidgetItem]):
        att = self._attachment_from_item(item)
        if att:
            self._preview_attachment(att)

    def _open_attachment_externally(self, att: Optional[Dict[str, Any]], open_with_dialog: bool = False):
        if not isinstance(att, dict):
            return
        ok, err = _open_local_path(str(att.get("path", "") or ""), open_with_dialog=open_with_dialog)
        if not ok:
            self._set_status(err or "Could not open file", "error")

    def _add_attachment_paths(self, paths: List[str], announce: bool = True) -> int:
        existing = {str(att.get("path", "") or "") for att in self.pending_attachments}
        added = 0
        for path in paths or []:
            norm = os.path.abspath(str(path or ""))
            if not norm or not os.path.isfile(norm) or norm in existing:
                continue
            self.pending_attachments.append(_make_attachment_entry(norm))
            existing.add(norm)
            added += 1
        self._refresh_attachment_list()
        if added and announce:
            self._set_status(f"Attached {added} file(s)", "idle")
        return added

    def _save_pasted_image(self, image: QtGui.QImage) -> str:
        if image is None or image.isNull():
            return ""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"clipboard_{ts}_{uuid.uuid4().hex[:8]}.png"
        out_path = os.path.join(self.attachment_temp_dir, name)
        os.makedirs(self.attachment_temp_dir, exist_ok=True)
        if not image.save(out_path, "PNG"):
            raise RuntimeError("Could not save pasted image to attachment cache.")
        return out_path

    def _handle_pasted_image(self, image_obj):
        image = image_obj if isinstance(image_obj, QtGui.QImage) else QtGui.QImage(image_obj)
        if image.isNull():
            self._set_status("Clipboard image was empty", "error")
            return
        try:
            out_path = self._save_pasted_image(image)
        except Exception as e:
            self._set_status(f"Paste failed: {e}", "error")
            return
        self._add_attachment_paths([out_path], announce=False)
        self._set_status("Clipboard screenshot attached", "idle")

    def _handle_pasted_file_urls(self, paths_obj):
        paths = []
        if isinstance(paths_obj, (list, tuple)):
            paths = [str(p) for p in paths_obj]
        added = self._add_attachment_paths(paths, announce=False)
        if added:
            self._set_status(f"Attached {added} pasted file(s)", "idle")

    def _pick_attachments(self):
        start_dir = self.fv_root if os.path.isdir(self.fv_root) else os.getcwd()
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Attach files",
            start_dir,
            "Supported files (*.png *.jpg *.jpeg *.webp *.bmp *.gif *.mp4 *.mov *.mkv *.webm *.avi *.m4v *.mp3 *.wav *.flac *.m4a *.aac *.ogg *.txt *.md *.py *.js *.ts *.json *.html *.css *.xml *.yaml *.yml *.ini *.cfg *.csv *.log *.bat *.ps1 *.cpp *.c *.h *.hpp *.java *.rs *.go *.php *.sql);;All files (*.*)",
        )
        if not paths:
            return
        self._add_attachment_paths(paths)

    def _remove_selected_attachment(self):
        row = self.lst_attachments.currentRow()
        if row < 0 or row >= len(self.pending_attachments):
            return
        del self.pending_attachments[row]
        self._refresh_attachment_list()

    def _show_chat_image_context_menu(self, path: str, widget: Optional[QtWidgets.QWidget], pos: QtCore.QPoint):
        img_path = os.path.abspath(str(path or ""))
        if not img_path:
            return
        menu = QtWidgets.QMenu(self)
        act_open = menu.addAction("Open the image")
        act_edit = menu.addAction("Use this image for an edit")
        act_video = menu.addAction("Use image to create a video")
        act_delete = menu.addAction("Delete this image")
        menu.addSeparator()
        act_seedvr2 = menu.addAction("Upscale image")
        base = widget if widget is not None else self
        chosen = menu.exec(base.mapToGlobal(pos))
        if chosen == act_open:
            ok, err = _open_local_path(img_path, open_with_dialog=False)
            if not ok:
                self._set_status(err or "Could not open image", "error")
            return
        if chosen == act_edit:
            self._start_context_image_edit(img_path)
            return
        if chosen == act_video:
            self._start_context_image_to_video(img_path)
            return
        if chosen == act_delete:
            self._delete_chat_image(img_path, widget)
            return
        if chosen == act_seedvr2:
            self._start_seedvr2_upscale_flow(img_path)
            return


    def _show_chat_media_context_menu(self, path: str, widget: Optional[QtWidgets.QWidget], pos: QtCore.QPoint):
        media_path = os.path.abspath(str(path or ""))
        if not media_path:
            return
        ext = Path(media_path).suffix.lower()
        is_video = ext in {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
        menu = QtWidgets.QMenu(self)
        if is_video:
            act_continue = menu.addAction("Continue this video")
            act_seedvr2 = menu.addAction("Upscale video")
            menu.addSeparator()
        else:
            act_continue = None
            act_seedvr2 = None
        act_open = menu.addAction("Open in external player")
        act_delete = menu.addAction("Delete from disk")
        base = widget if widget is not None else self
        chosen = menu.exec(base.mapToGlobal(pos))
        if is_video and chosen == act_continue:
            self._start_context_video_continue(media_path)
            return
        if is_video and chosen == act_seedvr2:
            self._start_seedvr2_upscale_flow(media_path)
            return
        if chosen == act_open:
            ok, err = _open_local_path(media_path, open_with_dialog=False)
            if not ok:
                self._set_status(err or "Could not open media", "error")
            return
        if chosen == act_delete:
            self._delete_chat_media(media_path, widget)
            return

    def _start_context_video_continue(self, video_path: str):
        vid_path = os.path.abspath(str(video_path or ""))
        if not vid_path or not os.path.isfile(vid_path):
            self._append_framevision_assistant_reply("That video could not be found on disk anymore.")
            return
        self._set_pending_seedvr2_state(None)
        self._set_pending_ace15_music_state(None)
        att = _make_attachment_entry(vid_path)
        route = None
        if getattr(self, "_fv_assistant_router", None) is not None:
            try:
                self._ensure_assistant_output_dirs()
                self._sync_assistant_router_output_dirs("ltx_video")
                route = self._fv_assistant_router.handle_user_text("continue this video", attachments=[att])
            except Exception as e:
                try:
                    print("[fv assistant] context-video router error:", e)
                except Exception:
                    pass
        if route is not None and getattr(route, "handled", False):
            self._append_framevision_assistant_reply(getattr(route, "message", "") or "Which LTX model should I use?")
            try:
                self._set_status("Video selected for LTX continuation", "ready")
            except Exception:
                pass
            return
        self._append_framevision_assistant_reply("I could not start the LTX continue-video flow from that video.")

    def _delete_chat_media(self, media_path: str, widget: Optional[QtWidgets.QWidget] = None):
        path = os.path.abspath(str(media_path or ""))
        if not path or not os.path.exists(path):
            self._append_framevision_assistant_reply("That media file was already missing on disk.")
            return
        name = os.path.basename(path)
        if QtWidgets.QMessageBox.question(self, "Delete media", f"Delete this file from disk?\n\n{name}") != QtWidgets.QMessageBox.Yes:
            return
        try:
            if widget is not None:
                widget.setEnabled(False)
        except Exception:
            pass
        try:
            self.pending_attachments = [att for att in self.pending_attachments if os.path.abspath(str(att.get("path", "") or "")) != path]
            self._refresh_attachment_list()
        except Exception:
            pass
        try:
            os.remove(path)
        except Exception as e:
            self._append_framevision_assistant_reply(f"Could not delete the media file: {e}")
            try:
                self._set_status("Delete failed", "error")
            except Exception:
                pass
            return
        self._append_framevision_assistant_reply(f"Deleted media file: `{name}`")
        try:
            self._set_status("Media deleted", "ready")
        except Exception:
            pass
        self._queue_save()

    def _start_context_image_to_video(self, image_path: str):
        img_path = os.path.abspath(str(image_path or ""))
        if not img_path or not os.path.isfile(img_path):
            self._append_framevision_assistant_reply("That image could not be found on disk anymore.")
            return
        self._set_pending_seedvr2_state(None)
        self._set_pending_ace15_music_state(None)
        att = _make_attachment_entry(img_path)
        route = None
        if getattr(self, "_fv_assistant_router", None) is not None:
            try:
                self._ensure_assistant_output_dirs()
                self._sync_assistant_router_output_dirs("ltx_video")
                route = self._fv_assistant_router.handle_user_text("animate this image", attachments=[att])
            except Exception as e:
                try:
                    print("[fv assistant] context-image-video router error:", e)
                except Exception:
                    pass
        if route is not None and getattr(route, "handled", False):
            self._append_framevision_assistant_reply(getattr(route, "message", "") or "Let's create a video from this image.")
            try:
                self._set_status("Image selected for video creation", "ready")
            except Exception:
                pass
            return
        self.pending_attachments = [att]
        self._refresh_attachment_list()
        self._append_framevision_assistant_reply("I attached that image for video creation. What would you like the video to show?")
        try:
            self._set_status("Image attached for video creation", "ready")
        except Exception:
            pass

    def _start_context_image_edit(self, image_path: str):
        img_path = os.path.abspath(str(image_path or ""))
        if not img_path or not os.path.isfile(img_path):
            self._append_framevision_assistant_reply("That image could not be found on disk anymore.")
            return
        self._set_pending_seedvr2_state(None)
        self._set_pending_ace15_music_state(None)
        att = _make_attachment_entry(img_path)
        route = None
        if getattr(self, "_fv_assistant_router", None) is not None:
            try:
                self._ensure_assistant_output_dirs()
                self._sync_assistant_router_output_dirs("image_edit")
                route = self._fv_assistant_router.handle_user_text("edit this image", attachments=[att])
            except Exception as e:
                try:
                    print("[fv assistant] context-edit router error:", e)
                except Exception:
                    pass
        if route is not None and getattr(route, "handled", False):
            self._append_framevision_assistant_reply(getattr(route, "message", "") or "What would you like to change in this image?")
            try:
                self._set_status("Image selected for edit", "ready")
            except Exception:
                pass
            return
        self.pending_attachments = [att]
        self._refresh_attachment_list()
        self._append_framevision_assistant_reply("I attached that image for editing. What would you like to change?")
        try:
            self._set_status("Image attached for edit", "ready")
        except Exception:
            pass

    def _delete_chat_image(self, image_path: str, widget: Optional[QtWidgets.QWidget] = None):
        img_path = os.path.abspath(str(image_path or ""))
        if not img_path or not os.path.exists(img_path):
            self._append_framevision_assistant_reply("That image was already missing on disk.")
            return
        name = os.path.basename(img_path)
        if QtWidgets.QMessageBox.question(self, "Delete image", f"Delete this image from disk?\n\n{name}") != QtWidgets.QMessageBox.Yes:
            return
        try:
            if widget is not None and hasattr(widget, "clear"):
                widget.clear()
                if hasattr(widget, "setText"):
                    widget.setText("[Image deleted]")
                QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents, 25)
        except Exception:
            pass
        try:
            self.pending_attachments = [att for att in self.pending_attachments if os.path.abspath(str(att.get("path", "") or "")) != img_path]
            self._refresh_attachment_list()
        except Exception:
            pass
        try:
            os.remove(img_path)
        except Exception as e:
            self._append_framevision_assistant_reply(f"Could not delete the image: {e}")
            try:
                self._set_status("Delete failed", "error")
            except Exception:
                pass
            return
        self._append_framevision_assistant_reply(f"Deleted image: `{name}`")
        try:
            self._set_status("Image deleted", "ready")
        except Exception:
            pass
        self._queue_save()

    def _fv_assistant_registry(self) -> Dict[str, Any]:
        path = os.path.join(self.fv_root, "scripts", "fv_assistant_image_models.json")
        data = _load_json(path, {})
        return data if isinstance(data, dict) else {}

    def _seedvr2_config(self) -> Dict[str, Any]:
        reg = self._fv_assistant_registry()
        tools = reg.get("tools") if isinstance(reg.get("tools"), dict) else {}
        cfg = tools.get("seedvr2") if isinstance(tools.get("seedvr2"), dict) else {}
        defaults = cfg.get("defaults") if isinstance(cfg.get("defaults"), dict) else {}
        out = {
            "label": str(cfg.get("label") or "SeedVR2"),
            "folder": str(cfg.get("folder") or "models/SEEDVR2"),
            "output_dir": str(cfg.get("output_dir") or "output/photo"),
            "cli": str(cfg.get("cli") or "presets/extra_env/seedvr2_src/ComfyUI-SeedVR2_VideoUpscaler/inference_cli.py"),
            "env_win": str(cfg.get("env_win") or "environments/.seedvr2/Scripts/python.exe"),
            "env_posix": str(cfg.get("env_posix") or "environments/.seedvr2/bin/python"),
            "runner": str(cfg.get("runner") or "helpers/seedvr2_runner.py"),
            "resolutions": list(cfg.get("resolutions") or [1080, 1440, 2160]),
            "model_families_order": list(cfg.get("model_families_order") or ["3B", "7B", "9B"]),
            "model_family_labels": dict(cfg.get("model_family_labels") or {
                "3B": "3B (good quality, lighter on VRAM)",
                "7B": "7B (best quality, slower and VRAM heavier)",
                "9B": "9B (detected model, slower and VRAM heavier)",
            }),
            "batch_size": int(defaults.get("batch_size", 2) or 2),
            "chunk_size": int(defaults.get("chunk_size", 20) or 20),
            "temporal_overlap": int(defaults.get("temporal_overlap", 0) or 0),
            "prepend_frames": int(defaults.get("prepend_frames", 0) or 0),
            "color_correction": str(defaults.get("color_correction") or "lab"),
            "attention_mode": str(defaults.get("attention_mode") or "auto"),
            "output_format": str(defaults.get("output_format") or "png"),
            "video_backend": str(defaults.get("video_backend") or "ffmpeg"),
            "open_on_success": bool(defaults.get("open_on_success", True)),
        }
        try:
            out["resolutions"] = [int(x) for x in out["resolutions"] if int(x) > 0]
        except Exception:
            out["resolutions"] = [1080, 1440, 2160]
        return out

    def _root_join(self, rel_or_abs: str) -> Path:
        p = Path(str(rel_or_abs or ""))
        if p.is_absolute():
            return p
        return Path(self.fv_root) / p

    def _unload_llm_for_queue_job(self):
        """Free VRAM after FrameVision queues a heavy job. This must not cancel chat job tracking."""
        try:
            running = bool(self.server_process and self.server_process.state() != QtCore.QProcess.NotRunning)
        except Exception:
            running = False
        try:
            booting = bool(self.server_boot_thread and self.server_boot_thread.isRunning())
        except Exception:
            booting = False
        if not running and not booting and not self.server_ready and self._mag_task is None and self._mag_runtime is None:
            return
        try:
            self.pending_generate_session_id = ""
            self._active_generation_session_id = ""
            self._cleanup_boot_thread()
            self._stop_process_only()
            self.btn_load.setEnabled(True)
            self.btn_unload.setEnabled(os.name=='nt')
            self._apply_send_button_guard()
            self.btn_stop.setEnabled(False)
            self._update_header()
        except Exception:
            pass

    def _seedvr2_models_dir(self) -> Path:
        return self._root_join(str(self._seedvr2_config().get("folder") or "models/SEEDVR2"))

    def _seedvr2_cli_path(self) -> Path:
        return self._root_join(str(self._seedvr2_config().get("cli") or "presets/extra_env/seedvr2_src/ComfyUI-SeedVR2_VideoUpscaler/inference_cli.py"))

    def _seedvr2_env_python(self) -> Path:
        cfg = self._seedvr2_config()
        if os.name == "nt":
            return self._root_join(str(cfg.get("env_win") or "environments/.seedvr2/Scripts/python.exe"))
        return self._root_join(str(cfg.get("env_posix") or "environments/.seedvr2/bin/python"))

    def _seedvr2_runner_path(self) -> Optional[Path]:
        candidates = []
        try:
            candidates.append(Path(__file__).resolve().with_name("seedvr2_runner.py"))
        except Exception:
            pass
        try:
            candidates.append(self._root_join(str(self._seedvr2_config().get("runner") or "helpers/seedvr2_runner.py")).resolve())
        except Exception:
            pass
        try:
            candidates.append((Path(self.fv_root) / "helpers" / "seedvr2_runner.py").resolve())
        except Exception:
            pass
        try:
            if getattr(sys, "frozen", False) and getattr(sys, "executable", None):
                candidates.append((Path(sys.executable).resolve().parent / "helpers" / "seedvr2_runner.py"))
        except Exception:
            pass
        try:
            meipass = getattr(sys, "_MEIPASS", None)
            if meipass:
                candidates.append(Path(meipass) / "helpers" / "seedvr2_runner.py")
        except Exception:
            pass
        try:
            candidates.append(Path.cwd() / "helpers" / "seedvr2_runner.py")
        except Exception:
            pass
        for cand in candidates:
            try:
                if cand and cand.exists():
                    return cand
            except Exception:
                pass
        return None

    def _seedvr2_scan_models(self) -> List[Path]:
        out: List[Path] = []
        try:
            base = self._seedvr2_models_dir()
            if base.exists():
                out = sorted(base.rglob("*.gguf"))
        except Exception:
            out = []
        return out

    def _seedvr2_model_family(self, model_path: Path) -> str:
        low = model_path.name.lower()
        for fam in ("9B", "7B", "3B"):
            n = fam[:-1]
            if re.search(rf"(^|[^0-9]){n}b([^0-9]|$)", low, flags=re.IGNORECASE):
                return fam
        return "other"

    def _seedvr2_group_models(self, models: List[Path]) -> Dict[str, List[Path]]:
        groups: Dict[str, List[Path]] = {}
        for model_path in models or []:
            fam = self._seedvr2_model_family(model_path)
            groups.setdefault(fam, []).append(model_path)
        for fam, items in list(groups.items()):
            try:
                items.sort(key=lambda p: (p.stat().st_size, p.name.lower()))
            except Exception:
                items.sort(key=lambda p: p.name.lower())
            groups[fam] = items
        return groups

    def _seedvr2_pick_best_model(self, family: str, groups: Dict[str, List[Path]]) -> Optional[Path]:
        items = list(groups.get(family) or [])
        if not items:
            return None
        return items[-1]

    def _seedvr2_parse_family_choice(self, text: str, available: List[str]) -> str:
        low = str(text or "").strip().lower()
        fams = list(available or [])
        for fam in fams:
            if fam.lower() in low or fam.lower().replace("b", " billion") in low:
                return fam
        ranked = [fam for fam in self._seedvr2_config().get("model_families_order", ["3B", "7B", "9B"]) if fam in fams]
        if any(tok in low for tok in ("light", "lighter", "fast", "faster", "low vram", "less vram", "small", "3b")):
            return ranked[0] if ranked else ""
        if any(tok in low for tok in ("best", "quality", "heavier", "heavy", "large", "bigger", "big", "9b", "7b")):
            return ranked[-1] if ranked else ""
        if len(fams) == 1:
            return fams[0]
        return ""

    def _seedvr2_parse_resolution_choice(self, text: str, allowed_values: Optional[List[int]] = None) -> int:
        low = str(text or "").strip().lower().replace(" ", "")
        allowed = set(int(x) for x in (allowed_values if allowed_values is not None else self._seedvr2_config().get("resolutions", [1080, 1440, 2160])))
        checks = [
            (2160, ("2160", "2160p", "4k", "uhd")),
            (1440, ("1440", "1440p", "2k", "qhd")),
            (1080, ("1080", "1080p", "fullhd", "fhd")),
            (720, ("720", "720p", "hd")),
        ]
        for value, toks in checks:
            if value in allowed and any(tok in low for tok in toks):
                return value
        for value in sorted(allowed, reverse=True):
            if str(value) in low or f"{value}p" in low:
                return int(value)
        return 0

    def _seedvr2_output_path_for_image(self, src_path: Path, resolution: int) -> Path:
        outd = self._root_join(str(self._seedvr2_config().get("output_dir") or "output/photo"))
        outd.mkdir(parents=True, exist_ok=True)
        try:
            raw_stem = (src_path.stem or "image")[:15]
            safe = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_stem).strip("_")
            if not safe:
                safe = "image"
            stamp = time.strftime("%y%m%d", time.localtime())
            tag = f"{safe}_seedVR2_{resolution}_{stamp}"
        except Exception:
            tag = f"{src_path.stem}_seedVR2_{resolution}"
        outfile = outd / f"{tag}.png"
        if outfile.exists():
            n = 1
            while True:
                cand = outd / f"{tag}_{n:02d}.png"
                if not cand.exists():
                    outfile = cand
                    break
                n += 1
        return outfile


    def _seedvr2_output_path_for_video(self, src_path: Path, resolution: int) -> Path:
        outd = self._root_join("output/upscaled/seedvr2/video")
        outd.mkdir(parents=True, exist_ok=True)
        try:
            raw_stem = (src_path.stem or "video")[:18]
            safe = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_stem).strip("_") or "video"
            stamp = time.strftime("%y%m%d", time.localtime())
            tag = f"{safe}_seedVR2_{resolution}_{stamp}"
        except Exception:
            tag = f"{src_path.stem}_seedVR2_{resolution}"
        outfile = outd / f"{tag}.mp4"
        if outfile.exists():
            n = 1
            while True:
                cand = outd / f"{tag}_{n:02d}.mp4"
                if not cand.exists():
                    outfile = cand
                    break
                n += 1
        return outfile

    def _assistant_find_enqueue_callable(self):
        main_obj = None
        try:
            win = self.window()
            if win is not None and win is not self:
                main_obj = win
        except Exception:
            main_obj = None
        if main_obj is None:
            main_obj = getattr(self, "_main", None)
        candidates = []
        for name in ("enqueue", "enqueue_job", "enqueue_external", "enqueue_single_action", "queue_add", "add_job"):
            fn = getattr(main_obj, name, None) if main_obj is not None else None
            if callable(fn):
                candidates.append((fn, f"main.{name}"))
        qa = getattr(main_obj, "queue_adapter", None) if main_obj is not None else None
        for name in ("enqueue", "add", "put"):
            fn = getattr(qa, name, None) if qa is not None else None
            if callable(fn):
                candidates.append((fn, f"main.queue_adapter.{name}"))
        q = getattr(main_obj, "queue", None) if main_obj is not None else None
        for name in ("enqueue", "add", "put", "add_job"):
            fn = getattr(q, name, None) if q is not None else None
            if callable(fn):
                candidates.append((fn, f"main.queue.{name}"))
        try:
            import helpers.queue_adapter as _qa  # type: ignore
            for name in ("enqueue", "add", "put", "add_job"):
                fn = getattr(_qa, name, None)
                if callable(fn):
                    candidates.append((fn, f"helpers.queue_adapter.{name}"))
        except Exception:
            pass
        for prefer in ("helpers.queue_adapter.enqueue", "main.queue_adapter.enqueue", "main.enqueue", "main.enqueue_job"):
            for fn, label in candidates:
                if label.endswith(prefer):
                    return fn, label
        return candidates[0] if candidates else (None, "")

    def _assistant_write_pending_job(self, job: Dict[str, Any]) -> bool:
        pending = Path(self.fv_root) / "jobs" / "pending"
        pending.mkdir(parents=True, exist_ok=True)
        jid = str(job.get("id") or uuid.uuid4().hex)
        job["id"] = jid
        job.setdefault("status", "pending")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = pending / f"assistant_{stamp}_{jid[:8]}.json"
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        try:
            with tmp.open("w", encoding="utf-8") as f:
                json.dump(job, f, ensure_ascii=False, indent=2)
            os.replace(tmp, out_path)
            return True
        except Exception:
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass
            return False

    def _assistant_enqueue_external_job(self, job: Dict[str, Any]) -> bool:
        enq, _label = self._assistant_find_enqueue_callable()
        if callable(enq):
            try:
                enq(job)
                return True
            except Exception:
                pass
        return self._assistant_write_pending_job(job)

    def _start_seedvr2_upscale_flow(self, image_path: str, requested_text: str = "", requested_resolution: int = 0):
        from helpers.assistant_media_backends import VIDEO_SUFFIXES,scale_from_text,LABELS
        source=Path(image_path).resolve()
        if not source.is_file():
            self._append_framevision_assistant_reply("Source file not found. Attach it again.")
            return
        video=source.suffix.lower() in VIDEO_SUFFIXES
        engine="seedvr2" if not video or re.search(r"seed\s*vr\s*2",requested_text,re.I) else "relayvsr"
        state=dict(stage="choose_scale",source_path=str(source),source_kind="video" if video else "image",engine=engine,request=requested_text)
        self._set_pending_seedvr2_state(state)
        scale=scale_from_text(requested_text)
        if scale in (2,3,4):
            self._finish_modern_upscale(state,scale)
        else:
            self._append_framevision_assistant_reply(f"{LABELS[engine]} selected. Choose x2, x3 or x4 (or default for x2).")

    def _handle_pending_seedvr2_message(self, text: str, attachments=None) -> bool:
        from helpers.assistant_media_backends import scale_from_text,LABELS
        state=getattr(self,"_pending_seedvr2_request",None)
        if not isinstance(state,dict): return False
        if self._wizard_is_cancel_command(text) or self._wizard_is_undo_command(text):
            self._set_pending_seedvr2_state(None)
            self._append_framevision_assistant_reply("Cancelled the pending upscale.")
            return True
        state=dict(state)
        if state.get("stage")=="choose_source":
            sources=self._media_attachment_paths_for_seedvr2(attachments)
            if not sources:
                self._append_framevision_assistant_reply("Attach an image or video, or say cancel.")
                return True
            request=str(state.get("request",""))+" "+str(text or "")
            self._set_pending_seedvr2_state(None)
            self._start_seedvr2_upscale_flow(sources[0],request)
            return True
        if state.get("source_kind")=="video":
            if re.search(r"seed\s*vr\s*2",text,re.I): state["engine"]="seedvr2"
            elif re.search(r"relay\s*vsr",text,re.I): state["engine"]="relayvsr"
        state.setdefault("engine","relayvsr" if state.get("source_kind")=="video" else "seedvr2")
        state["request"]=str(state.get("request",""))+" "+text
        scale=scale_from_text(text)
        if text.strip().lower() in ("default","use default","2","3","4"): scale=int(text) if text.strip().isdigit() else 2
        if scale not in (2,3,4):
            self._set_pending_seedvr2_state(state)
            self._append_framevision_assistant_reply(f"{LABELS[state['engine']]} selected. Choose x2, x3 or x4.")
            return True
        self._finish_modern_upscale(state,scale)
        return True

    def _finish_modern_upscale(self,state,scale):
        from helpers.assistant_media_backends import queue_upscale,LABELS
        engine=state["engine"]
        try:
            out,qid=queue_upscale(self.fv_root,state["source_path"],engine,scale,self._assistant_chat_result_flags(),state.get("request",""))
        except Exception as exc:
            self._set_pending_seedvr2_state(None)
            self._append_framevision_assistant_reply(f"Could not queue {LABELS[engine]}: {exc}")
            return
        self._set_pending_seedvr2_state(None)
        self._append_framevision_assistant_reply(f"Queued {LABELS[engine]} ×{scale}. Output: `{out}`")
        count=len(self._assistant_jobs)
        self._track_seedvr2_upscale_job(state["source_path"],LABELS[engine],scale,out,state["source_kind"])
        if len(self._assistant_jobs)>count:
            self._assistant_jobs[-1].update(model_id=engine,queue_id=qid)
            self._save_assistant_jobs()
        try: self._unload_llm_for_queue_job()
        except Exception: pass

    def _attachment_context_menu(self, pos):
        if not self.pending_attachments:
            return
        row = self.lst_attachments.indexAt(pos).row()
        att = None
        if row >= 0:
            self.lst_attachments.setCurrentRow(row)
            att = dict(self.pending_attachments[row])
        menu = QtWidgets.QMenu(self)
        act_preview = menu.addAction("Preview") if att else None
        act_open = menu.addAction("Open") if att else None
        act_open_with = menu.addAction("Open with…") if att and str(att.get("kind", "file") or "file") in {"text", "file"} else None
        if att:
            menu.addSeparator()
        act_remove = menu.addAction("Remove attachment") if att else None
        act_clear = menu.addAction("Clear all attachments")
        chosen = menu.exec(self.lst_attachments.mapToGlobal(pos))
        if chosen == act_preview and att:
            self._preview_attachment(att)
        elif chosen == act_open and att:
            self._open_attachment_externally(att, open_with_dialog=False)
        elif chosen == act_open_with and att:
            self._open_attachment_externally(att, open_with_dialog=True)
        elif chosen == act_remove:
            self._remove_selected_attachment()
        elif chosen == act_clear:
            self.pending_attachments = []
            self._refresh_attachment_list()

    def _selected_reasoning_effort(self):
        index = self.reasoning_controls.currentIndex()
        return _QWEN4_EFFORTS[index][1] if 0 <= index < len(_QWEN4_EFFORTS) else "off"

    def _update_header(self):
        s = self._current_session()
        selected_model = os.path.basename(self.current_model_path()) if self.current_model_path() else "No model selected"
        loaded_model = os.path.basename(self.loaded_model_path) if self.loaded_model_path else "Not loaded"
        tk, tv = self.current_template_choice()
        template = tv if tv else tk
        eff_k, eff_v = self._effective_template_choice(self.current_model_path(), tk, tv)
        effective_template = eff_v if eff_v else eff_k
        if tk == 'auto':
            template_text = 'auto(metadata/default)'
        elif tk == 'smart':
            template_text = f"smart→{effective_template}" if effective_template and effective_template != 'auto' else 'smart'
        else:
            template_text = template or 'auto'

        if self.server_ready and self.loaded_model_path:
            state_text = f"loaded ({self._mag_backend}): {loaded_model}"
            if self.loaded_model_path != self.current_model_path():
                state_text = f"Next message: {selected_model}   •   {state_text}"
        elif self._mag_task is not None or (self.server_process and self.server_process.state() != QtCore.QProcess.NotRunning):
            state_text = f"loading: {selected_model}"
        else:
            state_text = f"selected: {selected_model}"

        speed_text = str(getattr(self, "_current_llm_speed_text", "") or getattr(self, "_last_llm_speed_text", "") or "").strip()
        speed_part = f"{speed_text}   •   " if speed_text else ""

        qwen4 = _is_qwen4_model(self.current_model_path())
        self.reasoning_controls.setVisible(qwen4)
        self.reasoning_controls.setToolTip(
            "Qwen4 native reasoning for the next chat request. Instant: off; Light: low; Thinking: high; Deep: xhigh. "
            "Use the native/Auto Jinja template. Light/Thinking/Deep can still answer simple requests directly. "
            "Max tokens includes reasoning and answer. No model reload is needed to change modes."
            if qwen4 else "Native four-level reasoning is available for Qwen4 checkpoints. Other models keep their existing behavior."
        )
        self.lbl_model_info.setToolTip(f"Selected: {self.current_model_path() or 'None'}\nLoaded: {self.loaded_model_path or 'None'}")
        self.lbl_title.setText(s.title if s else "New Chat")
        self.lbl_model_info.setText(
            f"{speed_part}ctx: {int(self.settings_dialog.context_tokens())}   •   max tokens: {int(self.settings_dialog.reply_tokens())}   •   timeout: {int(self.settings_dialog.sp_generation_timeout.value())}s   •   {state_text}"
        )

    # ---------- window ----------
    def closeEvent(self, event: QtGui.QCloseEvent):
        if self._mag_task is not None:
            self._mag_cancel_pending = True
            self._mag_task.requestInterruption()
            self._set_status("Stopping Magnitude setup; close again shortly.", "loading")
            event.ignore()
            return
        self.btn_conversation.setChecked(False)
        if getattr(self, '_stt_thread', None) is not None or getattr(self, '_telegram_voice_jobs', []):
            self.lbl_stt.setText('Voice tools are working; close again when finished.')
            event.ignore()
            return
        if getattr(self, '_voice_capture', None) is not None:
            self._voice_capture.stop(); self._voice_capture = None
            self._voice_capture_timer.stop()
        self.pending_generate_session_id = ""
        self._stop_talking()
        self._cancel_stream_voice()
        for th in list(self._retired_nano_threads):
            th.requestInterruption()
            th.wait()
        proc = self._nano_installer_process
        if proc is not None:
            self._nano_installer_process = None
            proc.kill(); proc.waitForFinished(3000)
        try:
            self._stop_telegram_bridge()
        except Exception:
            pass
        self._cleanup_boot_thread()
        self._stop_process_only()
        self._apply_settings_to_current_session()
        self._save_all()
        super().closeEvent(event)




# -----------------------------
# Embeddable FrameVision tab
# -----------------------------
class LlamaChatPane(LlamaChatWindow):
    """Embeddable version of the local LLM chat UI for the main FrameVision tab widget.

    It intentionally runs in the same Python environment as FrameVision and uses the
    bundled llama-server.exe path from presets/bin/llama when available.
    """

    def __init__(self, parent=None):
        super().__init__()
        if parent is not None:
            try:
                self.setParent(parent)
            except Exception:
                pass
        try:
            self.setWindowFlags(QtCore.Qt.Widget)
        except Exception:
            pass
        try:
            self.setObjectName("tab_llm_chat")
        except Exception:
            pass
        # When embedded, FrameVision's theme/palette may be assigned after construction.
        # Re-apply after parenting and after the event loop has processed the tab/widget polish.
        self._schedule_host_theme_refresh(0)
        self._schedule_host_theme_refresh(120)
        self._schedule_host_theme_refresh(600)

    def refresh_framevision_theme(self):
        """Optional hook FrameVision can call after changing the global theme."""
        self._last_theme_signature = ""
        self._schedule_host_theme_refresh(0)

# -----------------------------
# entry point
# -----------------------------
def main():
    app = QtWidgets.QApplication(sys.argv)
    w = LlamaChatWindow()
    w.show()
    return app.exec()


# Bind after the module has defined all helpers/classes and before standalone main()
# can construct the window. TelegramAgentMixin methods then resolve the same
# llama_chat_ui globals they used before being moved.
_telegram_agent_module.bind_host_globals(globals())

if __name__ == "__main__":
    raise SystemExit(main())
