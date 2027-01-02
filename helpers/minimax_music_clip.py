from __future__ import annotations

"""MiniMax H3 Music Clip Creator.

A MiniMax-native music-video helper for FrameVision / standalone PySide6 use.

Design rules:
- Ref2VA is the generation path because it can condition on the song audio slice.
- The master song timeline is authoritative; MiniMax frame counts are generation constraints.
- MiniMax native frame counts are selected from the 17-frame grid (73 + n*17).
- Generated clips may include a small head/tail margin and are trimmed during assembly.
- Lyric songs prefer Whisper phrase boundaries; instrumental songs use evenly distributed,
  beat-aware cuts without treating tiny timing mismatches as fatal.
- A visual change may be directed *inside* one MiniMax generation when a lyric/section
  boundary does not fit a useful physical clip boundary.
- The original full song is muxed back at final assembly; generated clip audio is not used
  as the final soundtrack.

This helper intentionally does not import the old LTX Music Clip Creator. Each MiniMax job
now owns a complete persistent project manifest in its output folder and calls the existing
helpers/generate_ref.py backend.
"""

from copy import deepcopy
import json
import importlib.util
import hashlib
import concurrent.futures
import math
import os
import re
import random
import shutil
import struct
import subprocess
import threading
import sys
import tempfile
import urllib.request
import urllib.error
import socket
import zipfile
import time
import uuid
from datetime import datetime, timezone
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from PySide6.QtCore import QThread, Qt, Signal, QUrl, QTimer, QEvent
    from PySide6.QtGui import QDesktopServices, QPixmap, QPalette
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QFileDialog,
        QFormLayout,
        QGroupBox,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMessageBox,
        QPlainTextEdit,
        QProgressBar,
        QPushButton,
        QSlider,
        QScrollArea,
        QFrame,
        QSizePolicy,
        QSpinBox,
        QDoubleSpinBox,
        QTabWidget,
        QTableWidget,
        QTableWidgetItem,
        QVBoxLayout,
        QWidget,
        QAbstractItemView,
    )
except Exception as exc:  # pragma: no cover - useful error when launched from wrong env
    raise RuntimeError("MiniMax Music Clip Creator requires PySide6.") from exc


def _safe_table_header_call(table, orientation, method, *args):
    """Keep optional header formatting from preventing GUI startup."""
    header = table.horizontalHeader() if orientation == "horizontal" else table.verticalHeader()
    call = getattr(header, method, None)
    if callable(call):
        call(*args)
        return
    # Public table APIs remain available even if Qt returns a generic wrapper.
    if method == "resizeSection" and orientation == "horizontal":
        table.setColumnWidth(*args)
    elif method == "setSectionResizeMode" and orientation == "horizontal":
        if args[1] == QHeaderView.ResizeToContents:
            table.resizeColumnToContents(args[0])
    elif method == "setDefaultSectionSize" and orientation == "vertical":
        for row in range(table.rowCount()):
            table.setRowHeight(row, args[0])
    try:
        log = ROOT / "logs" / "minimax_music_clip_qt_headers.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat()} {orientation} {method}: returned {type(header)!r}\n")
    except OSError:
        pass


def _detect_project_root() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [here, here.parent, here.parent.parent]
    for candidate in candidates:
        if (candidate / "environments").is_dir() and (candidate / "helpers").is_dir():
            return candidate
    return here.parent


ROOT = _detect_project_root()
HELPERS_DIR = ROOT / "helpers"
OUTPUT_ROOT = ROOT / "output" / "videoclips" / "minimaxh3"
SETTINGS_PATH = ROOT / "presets" / "minimax_music_clip_settings.json"
AUTOSAVE_PATH = ROOT / "presets" / "setsave" / "minimax_music_clip.json"
FOLDER_HISTORY_PATH = AUTOSAVE_PATH.with_name("minimax_music_clip_folders.json")
AUTOSAVE_BACKUP_PATH = AUTOSAVE_PATH.with_suffix(".json.bak")
ASSISTANT_HANDOFF_PATH = ROOT / "presets" / "setsave" / "minimax_music_clip_assistant_handoff.json"
PROJECT_MANIFEST_NAME = "minimax_music_project.json"
PROJECT_MARKER_NAME = ".minimax_music_project.json"
PROJECT_ASSETS_DIRNAME = "project_assets"
_PROJECT_MANIFEST_LOCK = threading.Lock()
WHISPER_DIR = ROOT / "presets" / "bin" / "whisper"
WHISPER_MODEL = WHISPER_DIR / "ggml-small.bin"
WHISPER_RUNTIME_ZIP = WHISPER_DIR / "_whisper_runtime.zip"
WHISPER_RUNTIME_URL = "https://github.com/ggml-org/whisper.cpp/releases/download/v1.9.1/whisper-bin-x64.zip"
WHISPER_MODEL_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin?download=true"
MINIMAX_ENV = ROOT / "environments" / ".minimax_h3_int4"
MINIMAX_PY = MINIMAX_ENV / "python.exe"
if not MINIMAX_PY.is_file():
    MINIMAX_PY = MINIMAX_ENV / "Scripts" / "python.exe"
GENERATE_REF = HELPERS_DIR / "generate_ref.py"
DIFFUSION_MODELS_DIR = ROOT / "models" / "minimax_h3" / "diffusion_models"
LORA_MODELS_DIR = ROOT / "models" / "minimax_h3" / "loras"

def _find_music_hybrid_checkpoint() -> Optional[Path]:
    """Prefer the newer SparseRef/hybrid checkpoints for Ref2VA music jobs."""
    if not DIFFUSION_MODELS_DIR.is_dir():
        return None
    candidates = [p for p in DIFFUSION_MODELS_DIR.glob("*.safetensors") if p.is_file()]
    def score(path: Path) -> tuple[int, str]:
        name = path.name.lower()
        if "sparseref" in name and "hybrid" in name:
            rank = 0
        elif "sparseref" in name:
            rank = 1
        elif "hybrid" in name:
            rank = 2
        elif "fused" in name and "ref" in name:
            rank = 3
        else:
            rank = 99
        return rank, name
    candidates = [p for p in candidates if score(p)[0] < 99]
    return min(candidates, key=score).resolve() if candidates else None

def _find_music_turbo_lora() -> Optional[Path]:
    """Pick a speed/Turbo LoRA only when the project has no explicit saved LoRA."""
    if not LORA_MODELS_DIR.is_dir():
        return None
    candidates = [p for p in LORA_MODELS_DIR.glob("*.safetensors") if p.is_file()]
    def score(path: Path) -> tuple[int, str]:
        name = path.name.lower()
        if "turbo" in name and "ema" in name:
            rank = 0
        elif "turbo" in name:
            rank = 1
        elif "ema" in name:
            rank = 2
        else:
            rank = 99
        return rank, name
    candidates = [p for p in candidates if score(p)[0] < 99]
    return min(candidates, key=score).resolve() if candidates else None

NORMAL_FRAME_MAX = 719
MUSIC_FRAME_MIN = 73
MUSIC_FRAME_DEFAULT_MAX = 396
MUSIC_FRAME_GRID = tuple(range(MUSIC_FRAME_MIN, MUSIC_FRAME_DEFAULT_MAX + 1, 17))
FPS = 24.0


_BG_REMOVE_HELPER = None
_BG_REMOVE_HELPER_ERROR = ""


def _load_background_helper():
    global _BG_REMOVE_HELPER, _BG_REMOVE_HELPER_ERROR
    if _BG_REMOVE_HELPER is not None:
        return _BG_REMOVE_HELPER
    candidates = [
        ROOT / "helpers" / "background.py",
        Path(__file__).resolve().with_name("background.py"),
    ]
    for candidate in candidates:
        try:
            if not candidate.is_file():
                continue
            spec = importlib.util.spec_from_file_location("fv_background_helper", str(candidate))
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _BG_REMOVE_HELPER = module
            _BG_REMOVE_HELPER_ERROR = ""
            return module
        except Exception as exc:
            _BG_REMOVE_HELPER_ERROR = str(exc)
    if not _BG_REMOVE_HELPER_ERROR:
        _BG_REMOVE_HELPER_ERROR = "helpers/background.py was not found"
    return None


def _remove_background_from_reference_image(path: str, out_dir: Path) -> tuple[str, str]:
    try:
        helper = _load_background_helper()
        if helper is None:
            return path, _BG_REMOVE_HELPER_ERROR or "background helper unavailable"
        models_dir = Path(helper.ROOT) / "models" / "bg"
        modnet = helper.OnnxModel(helper._modnet_model_path(models_dir), "MODNet")
        biref = helper.OnnxModel(helper._birefnet_model_path(models_dir), "BiRefNet")
        if modnet.is_available():
            engine = "modnet"
            engine_label = "MODNet"
        elif biref.is_available():
            engine = "birefnet"
            engine_label = "BiRefNet"
        else:
            return path, f"no MODNet/BiRefNet model found in {models_dir}"
        source = Path(path).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        cached = out_dir / f"{source.stem}_cutout.png"
        try:
            if cached.is_file() and cached.stat().st_mtime >= source.stat().st_mtime:
                return str(cached), f"{engine_label} cached cutout"
        except Exception:
            pass
        produced = helper.remove_background_file(
            str(source),
            engine=engine,
            mode="keep_subject",
            feather=6,
            out_dir=str(out_dir),
        )
        return str(produced), f"{engine_label} cutout"
    except Exception as exc:
        return path, f"background removal failed: {exc}"


def _should_remove_reference_background(kind: str) -> bool:
    return _normalise_reference_kind(kind) in ("Character", "Object / Prop")


def _prepare_music_generation_references(project: MusicProject, refs: Sequence[ReferenceAsset], out_dir: str | Path) -> tuple[List[ReferenceAsset], List[str]]:
    if not bool(getattr(project, "remove_reference_backgrounds", True)):
        return list(refs), []
    cache_dir = Path(out_dir).resolve() / "_reference_cutouts"
    prepared: List[ReferenceAsset] = []
    notes: List[str] = []
    for ref in refs:
        if not _should_remove_reference_background(ref.kind):
            prepared.append(ref)
            continue
        new_path, note = _remove_background_from_reference_image(ref.path, cache_dir)
        if os.path.normcase(str(new_path)) != os.path.normcase(str(ref.path)):
            prepared.append(ReferenceAsset(name=ref.name, kind=ref.kind, path=str(new_path), description=ref.description, enabled=ref.enabled))
            notes.append(f"{ref.name}: {note}")
        else:
            prepared.append(ref)
            if note and ("failed" in note.lower() or "unavailable" in note.lower() or "no modnet" in note.lower()):
                notes.append(f"{ref.name}: {note}; using original reference")
    return prepared, notes



def _music_project_identity(title: str, audio_path: str) -> str:
    """Stable identity: same project title + same master track means same project folder."""
    title_key = re.sub(r"\s+", " ", (title or "").strip()).casefold()
    audio_key = ""
    if audio_path:
        try:
            audio_key = str(Path(audio_path).expanduser().resolve()).casefold()
        except Exception:
            audio_key = str(audio_path).strip().casefold()
    if not title_key and not audio_key:
        return ""
    return hashlib.sha1((title_key + "\n" + audio_key).encode("utf-8", "ignore")).hexdigest()



def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_asset_name(index: int, path: str) -> str:
    src = Path(path)
    stem = _safe_stem(src.stem) or f"asset_{index:03d}"
    suffix = src.suffix.lower() or ".bin"
    return f"{index:03d}_{stem}{suffix}"


def _copy_project_asset(source: str | Path, destination: Path) -> str:
    """Keep a project-local snapshot without rewriting the live source path."""
    try:
        src = Path(source).expanduser().resolve()
        if not src.is_file():
            return ""
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            if src == destination.resolve():
                return str(destination)
        except Exception:
            pass
        need_copy = not destination.is_file()
        if not need_copy:
            try:
                ss, ds = src.stat(), destination.stat()
                need_copy = ss.st_size != ds.st_size or ss.st_mtime_ns > ds.st_mtime_ns
            except Exception:
                need_copy = False
        if need_copy:
            shutil.copy2(src, destination)
        return str(destination)
    except Exception:
        return ""


def _project_manifest_path(project: "MusicProject") -> Optional[Path]:
    try:
        out_dir = Path(str(project.output_dir or "")).expanduser()
        if not project.output_identity or not str(out_dir) or out_dir.resolve() == OUTPUT_ROOT.resolve():
            return None
        return out_dir.resolve() / PROJECT_MANIFEST_NAME
    except Exception:
        return None


def _persist_project_manifest(project: "MusicProject", snapshot_assets: bool = True) -> Optional[Path]:
    """Atomically persist the complete reopenable job state inside the job folder."""
    manifest = _project_manifest_path(project)
    if manifest is None:
        return None
    try:
        out_dir = manifest.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        if not project.project_id:
            project.project_id = uuid.uuid4().hex
        if not project.created_at:
            project.created_at = _utc_now_iso()
        project.updated_at = _utc_now_iso()

        assets = {"master_audio": {}, "references": [], "audio_chunks_dir": "audio_chunks", "prompt_files": {}}
        assets_root = out_dir / PROJECT_ASSETS_DIRNAME
        if snapshot_assets:
            audio_src = str(project.audio_path or "")
            if audio_src and Path(audio_src).is_file():
                suffix = Path(audio_src).suffix.lower() or ".audio"
                local_audio = assets_root / f"master_track{suffix}"
                copied = _copy_project_asset(audio_src, local_audio)
                assets["master_audio"] = {
                    "source": audio_src,
                    "snapshot": str(local_audio.relative_to(out_dir)) if copied else "",
                }
            refs_dir = assets_root / "references"
            for idx, ref in enumerate(project.references, start=1):
                src = str(ref.path or "")
                local = refs_dir / _safe_asset_name(idx, src or ref.name)
                copied = _copy_project_asset(src, local) if src else ""
                assets["references"].append({
                    "name": ref.name,
                    "source": src,
                    "snapshot": str(local.relative_to(out_dir)) if copied else "",
                })
        else:
            # Preserve asset metadata from an existing manifest when this is a fast state-only update.
            try:
                if manifest.is_file():
                    old = json.loads(_read_text_tolerant(manifest))
                    if isinstance(old.get("assets"), dict):
                        assets = old["assets"]
            except Exception:
                pass

        raw_dir = out_dir / "raw_clips"
        if raw_dir.is_dir():
            for shot in project.shots:
                prompt_file = raw_dir / f"shot_{shot.index:03d}_prompt.txt"
                if prompt_file.is_file():
                    assets.setdefault("prompt_files", {})[str(shot.index)] = str(prompt_file.relative_to(out_dir))

        payload = {
            "manifest_version": 1,
            "project_id": project.project_id,
            "identity": project.output_identity,
            "created_at": project.created_at,
            "updated_at": project.updated_at,
            "project": asdict(project),
            "assets": assets,
        }
        with _PROJECT_MANIFEST_LOCK:
            tmp = manifest.with_suffix(manifest.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(str(tmp), str(manifest))
            # Keep the old hidden identity marker for compatibility, but never use it as a project save.
            marker = out_dir / PROJECT_MARKER_NAME
            marker.write_text(json.dumps({
                "identity": project.output_identity,
                "project_id": project.project_id,
                "title": project.title,
                "audio_path": project.audio_path,
                "manifest": PROJECT_MANIFEST_NAME,
            }, indent=2, ensure_ascii=False), encoding="utf-8")
        return manifest
    except Exception:
        return None


def _load_project_manifest(job_dir: Path) -> tuple["MusicProject", Path]:
    """Load a persistent job folder and repair asset/output paths when originals moved."""
    job_dir = job_dir.expanduser().resolve()
    manifest = job_dir / PROJECT_MANIFEST_NAME
    if not manifest.is_file():
        # Allow selecting the manifest's parent/raw_clips/audio_chunks by mistake.
        for parent in (job_dir.parent,):
            candidate = parent / PROJECT_MANIFEST_NAME
            if candidate.is_file():
                job_dir, manifest = parent, candidate
                break
    if not manifest.is_file():
        legacy = job_dir / PROJECT_MARKER_NAME
        if legacy.is_file():
            raise RuntimeError(
                "This is a legacy MiniMax music job. It only has the old identity marker and no full project snapshot. "
                "New jobs created with this version are reopenable automatically."
            )
        raise RuntimeError(f"No {PROJECT_MANIFEST_NAME} was found in the selected job folder.")

    data = json.loads(_read_text_tolerant(manifest))
    project_data = data.get("project") if isinstance(data.get("project"), dict) else data
    project = MiniMaxMusicClipWidget._project_from_dict(project_data)
    project.project_id = str(data.get("project_id") or project.project_id or uuid.uuid4().hex)
    project.created_at = str(data.get("created_at") or project.created_at or "")
    project.updated_at = str(data.get("updated_at") or project.updated_at or "")
    project.output_dir = str(job_dir)

    assets = data.get("assets") if isinstance(data.get("assets"), dict) else {}
    master = assets.get("master_audio") if isinstance(assets.get("master_audio"), dict) else {}
    if not Path(str(project.audio_path or "")).is_file():
        rel = str(master.get("snapshot") or "")
        local = job_dir / rel if rel else None
        if local is not None and local.is_file():
            project.audio_path = str(local.resolve())

    ref_meta = assets.get("references") if isinstance(assets.get("references"), list) else []
    by_name = {str(x.get("name") or ""): x for x in ref_meta if isinstance(x, dict)}
    for ref in project.references:
        if Path(str(ref.path or "")).is_file():
            continue
        meta = by_name.get(ref.name, {})
        rel = str(meta.get("snapshot") or "") if isinstance(meta, dict) else ""
        local = job_dir / rel if rel else None
        if local is not None and local.is_file():
            ref.path = str(local.resolve())

    raw_dir = job_dir / "raw_clips"
    if raw_dir.is_dir():
        for shot in project.shots:
            if shot.output_path and Path(shot.output_path).is_file():
                continue
            preferred = raw_dir / f"shot_{shot.index:03d}.mp4"
            if preferred.is_file():
                shot.output_path = str(preferred.resolve())
                shot.status = "Generated"
                continue
            retries = sorted(raw_dir.glob(f"shot_{shot.index:03d}_retry_*.mp4"), key=lambda x: x.stat().st_mtime_ns, reverse=True)
            if retries:
                shot.output_path = str(retries[0].resolve())
                shot.status = "Generated"
            prompt_file = raw_dir / f"shot_{shot.index:03d}_prompt.txt"
            if prompt_file.is_file() and not shot.generation_prompt:
                try:
                    shot.generation_prompt = _read_text_tolerant(prompt_file)
                except Exception:
                    pass
    return project, manifest


def _cleanup_music_clip_temp_artifacts() -> None:
    """Remove stale scratch data without touching rendered raw clips or final videos."""
    now = time.time()
    try:
        temp_root = Path(tempfile.gettempdir())
        for child in temp_root.glob("fv_minimax_music_an_*"):
            try:
                if child.is_dir() and now - child.stat().st_mtime > 3600:
                    shutil.rmtree(child, ignore_errors=True)
            except Exception:
                pass
    except Exception:
        pass

    for folder, max_age in ((OUTPUT_ROOT / "_temp", 3600), (OUTPUT_ROOT / "_preview_cache", 7 * 86400)):
        try:
            if not folder.is_dir():
                continue
            for child in folder.iterdir():
                try:
                    if now - child.stat().st_mtime > max_age:
                        if child.is_dir():
                            shutil.rmtree(child, ignore_errors=True)
                        else:
                            child.unlink(missing_ok=True)
                except Exception:
                    pass
            try:
                if not any(folder.iterdir()):
                    folder.rmdir()
            except Exception:
                pass
        except Exception:
            pass

    try:
        if OUTPUT_ROOT.is_dir():
            for folder in OUTPUT_ROOT.rglob("_assembly"):
                try:
                    if folder.is_dir() and now - folder.stat().st_mtime > 6 * 3600:
                        shutil.rmtree(folder, ignore_errors=True)
                except Exception:
                    pass
    except Exception:
        pass

    # Final prune: scratch cleanup can leave empty directory shells behind.
    # Walk deepest-first so empty children are removed before their parents.
    # Keep OUTPUT_ROOT itself as the permanent default destination.
    try:
        if OUTPUT_ROOT.is_dir():
            dirs = [p for p in OUTPUT_ROOT.rglob("*") if p.is_dir()]
            dirs.sort(key=lambda p: len(p.parts), reverse=True)
            for folder in dirs:
                try:
                    if not any(folder.iterdir()):
                        folder.rmdir()
                except Exception:
                    pass
    except Exception:
        pass

RESOLUTION_PRESETS: Dict[str, Dict[str, Tuple[int, int]]] = {
    "576 × 320": {"16:9": (576, 320), "9:16": (320, 576), "1:1": (320, 320)},
    "736 × 384": {"16:9": (736, 384), "9:16": (384, 736), "1:1": (384, 384)},
    "832 × 480": {"16:9": (832, 480), "9:16": (480, 832), "1:1": (480, 480)},
    "960 × 544": {"16:9": (960, 544), "9:16": (544, 960), "1:1": (544, 544)},
    "1280 × 720": {"16:9": (1280, 704), "9:16": (704, 1280), "1:1": (704, 704)},
    "1344 × 768": {"16:9": (1344, 768), "9:16": (768, 1344), "1:1": (768, 768)},
    "1920 × 1088": {"16:9": (1920, 1088), "9:16": (1088, 1920), "1:1": (1088, 1088)},
}

REFERENCE_TYPES = ("Character", "Background / Location", "Object / Prop", "Style / Mood", "Picture / Composition anchor", "Other")
REFERENCE_TYPE_ALIASES = {
    "Location": "Background / Location",
    "Object": "Object / Prop",
    "Style": "Style / Mood",
}

def _normalise_reference_kind(kind: str) -> str:
    k = (kind or "").strip()
    k = REFERENCE_TYPE_ALIASES.get(k, k)
    return k if k in REFERENCE_TYPES else "Other"


def _safe_stem(value: str) -> str:
    stem = Path(value or "music_video").stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return stem[:80] or "music_video"


def _fmt_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds or 0.0))
    minutes = int(seconds // 60)
    sec = seconds - minutes * 60
    return f"{minutes:02d}:{sec:05.2f}"


def _read_text_tolerant(path) -> str:
    """Read user/generated text without crashing on non-UTF-8 bytes.

    Prefer UTF-8/UTF-8-BOM, then Windows-1252 for legacy Windows text,
    and finally replace only undecodable bytes instead of aborting the workflow.
    """
    p = Path(path)
    raw = p.read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="replace")


def _subprocess_text_kwargs() -> dict:
    """Never let odd console glyphs/legacy bytes crash subprocess capture."""
    return {"text": True, "encoding": "utf-8", "errors": "replace"}


def _existing_executable(candidates: Iterable[Path | str]) -> str:
    for candidate in candidates:
        text = str(candidate)
        if not text:
            continue
        p = Path(text)
        if p.is_file():
            return str(p)
        found = shutil.which(text)
        if found:
            return found
    return ""


def ffmpeg_path() -> str:
    return _existing_executable(
        [
            ROOT / "presets" / "bin" / "ffmpeg.exe",
            ROOT / "presets" / "bin" / "ffmpeg",
            "ffmpeg.exe",
            "ffmpeg",
        ]
    )


def ffprobe_path() -> str:
    return _existing_executable(
        [
            ROOT / "presets" / "bin" / "ffprobe.exe",
            ROOT / "presets" / "bin" / "ffprobe",
            "ffprobe.exe",
            "ffprobe",
        ]
    )


def probe_duration(path: str) -> float:
    probe = ffprobe_path()
    if not probe:
        return 0.0
    cp = subprocess.run(
        [probe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", path],
        capture_output=True,
        text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        return max(0.0, float((cp.stdout or "").strip()))
    except Exception:
        return 0.0


def minimax_frame_grid(max_frames: int) -> List[int]:
    max_frames = max(MUSIC_FRAME_MIN, min(NORMAL_FRAME_MAX, int(max_frames)))
    values = list(range(MUSIC_FRAME_MIN, max_frames + 1, 17))
    # 480 is supported by the existing MiniMax GUI/backend even though it is off-grid.
    if MUSIC_FRAME_MIN <= 480 <= max_frames:
        values.append(480)
    return sorted(set(values))


def nearest_generation_frames(required_seconds: float, max_frames: int, prefer_longer: bool = True) -> int:
    """Choose a valid MiniMax frame count for a required amount of source time.

    Prefer a duration that is at least as long as requested. If the request exceeds
    the user's max, return the maximum and let the planner split the edit interval.
    """
    grid = minimax_frame_grid(max_frames)
    if not grid:
        return MUSIC_FRAME_MIN
    wanted = max(0.0, float(required_seconds)) * FPS
    if prefer_longer:
        for frames in grid:
            if frames + 1e-9 >= wanted:
                return frames
    return min(grid, key=lambda f: abs(float(f) - wanted))


def _clean_minimax_env() -> Dict[str, str]:
    env = os.environ.copy()
    for key in (
        "PYTHONPATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
        "CONDA_DEFAULT_ENV",
        "CONDA_PROMPT_MODIFIER",
        "_CE_CONDA",
        "_CE_M",
    ):
        env.pop(key, None)
    if MINIMAX_PY.is_file():
        prefix = MINIMAX_PY.parents[1]
        env["CONDA_PREFIX"] = str(prefix)
        preferred = [prefix, prefix / "Scripts", prefix / "Library" / "bin"]
        old_parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]
        cleaned: List[str] = []
        for part in old_parts:
            low = os.path.normcase(os.path.abspath(part))
            if os.path.normcase(str(ROOT / "environments")) in low and os.path.normcase(str(prefix)) not in low:
                continue
            cleaned.append(part)
        env["PATH"] = os.pathsep.join([str(p) for p in preferred] + cleaned)
    env["PYTHONNOUSERSITE"] = "1"
    return env


@dataclass
class Beat:
    time: float
    strength: float
    kind: str


@dataclass
class Section:
    start: float
    end: float
    kind: str


@dataclass
class AnalysisResult:
    duration: float = 0.0
    beats: List[Beat] = field(default_factory=list)
    sections: List[Section] = field(default_factory=list)


@dataclass
class LyricSegment:
    start: float
    end: float
    text: str


@dataclass
class ReferenceAsset:
    name: str
    kind: str
    path: str
    description: str = ""
    enabled: bool = True


@dataclass
class MusicShot:
    index: int
    edit_start: float
    edit_end: float
    frames: int
    generation_start: float
    generation_end: float
    trim_in: float
    lyrics: str = ""
    section: str = ""
    prompt: str = ""
    generation_prompt: str = ""  # exact prompt handed to MiniMax for the latest generation
    reference_names: List[str] = field(default_factory=list)
    internal_cuts: List[float] = field(default_factory=list)  # song-absolute seconds
    output_path: str = ""
    status: str = "Planned"
    seed: int = -1
    # Planner-style music-direction fields. These are deliberately separate from the
    # final H3 prompt so the creative plan can be inspected/rebuilt without asking
    # the LLM to know MiniMax prompt syntax.
    director_action: str = ""
    director_location: str = ""
    director_camera: str = ""
    director_section: str = ""
    director_performance_mode: str = ""
    director_reference_names: List[str] = field(default_factory=list)

    @property
    def edit_duration(self) -> float:
        return max(0.0, self.edit_end - self.edit_start)

    @property
    def generation_duration(self) -> float:
        return self.frames / FPS


@dataclass
class MusicProject:
    use_generation_refpacks: bool = False
    use_generation_refmods: bool = False
    advanced_reference_settings: Dict[str, Any] = field(default_factory=dict)
    generation_reference_disabled: Dict[str, List[str]] = field(default_factory=dict)
    generation_reference_removed: Dict[str, List[str]] = field(default_factory=dict)
    version: int = 2
    project_id: str = ""
    created_at: str = ""
    updated_at: str = ""
    audio_path: str = ""
    output_dir: str = ""
    output_identity: str = ""
    title: str = ""
    main_idea: str = ""
    style_theme: str = ""
    characters_subjects: str = ""
    locations_world: str = ""
    camera_choreography: str = ""
    qwen_director: bool = False
    auto_fill_locations: bool = False
    auto_fill_camera: bool = False
    resolution: str = "832 × 480"
    aspect: str = "16:9"
    max_frames: int = MUSIC_FRAME_DEFAULT_MAX
    head_padding: float = 0.35
    tail_padding: float = 0.45
    phrase_snap_tolerance: float = 1.25
    beat_sensitivity: int = 10
    dance_timing: bool = False
    random_seed_per_clip: bool = False
    instrumental_dance_action: bool = False
    whisper_timing_enabled: bool = True
    visible_lyric_subtitles: bool = False
    job_seed: int = -1
    steps: int = 10
    cfg: float = 1.0
    shift: float = 12.0
    audio_shift: float = 3.0
    ref_image_size: str = "match"
    remove_reference_backgrounds: bool = True
    sage_attention: bool = False
    sla_attention: bool = True
    spectrum: bool = True
    use_hybrid_model: bool = False
    hybrid_model_path: str = ""
    vram_manager_enabled: bool = True
    vram_auto_bypass: bool = True
    # Keep the MiniMax GUI fresh-install VRAM defaults here so Music Clip Creator
    # launches Ref2VA with the same protection policy instead of only passing the
    # abbreviated --vram-manager-auto flag.
    vram_residency_engine: str = "static"
    vram_runtime_free_gb: float = 0.50
    vram_text_headroom_gb: float = 1.0
    vram_diffusion_headroom_gb: float = 1.0
    vram_offload_chunk_mb: int = 512
    vram_max_resident_weights_gb: float = 0.0
    vram_block_check_interval: int = 1
    vram_async_streams: int = 2
    vram_video_vae_reserve_gb: float = 2.0
    vram_audio_vae_reserve_gb: float = 1.0
    vram_residency_fill: bool = False
    vram_residency_target_free_gb: float = 0.50
    vram_residency_warmup_blocks: int = 2
    vram_residency_refill_interval: int = 1
    turbo_lora_path: str = ""
    turbo_lora_strength: float = 1.0
    extra_lora1_path: str = ""
    extra_lora1_strength: float = 1.0
    extra_lora2_path: str = ""
    extra_lora2_strength: float = 1.0
    randomize_reference_characters: bool = False
    fixed_cast_prompt_mode: bool = False
    help_avoid_duplicates: bool = False
    single_character_reference_per_clip: bool = False
    unlimited_random_references: bool = False
    use_framevision_queue: bool = True
    use_tela: bool = False
    tela_settings_snapshot: Dict[str, Any] = field(default_factory=dict)
    sampler: str = "Default"
    scheduler: str = "Default"
    sol_attention: bool = False
    ref2va_model: str = ""
    text_encoder_model: str = ""
    video_vae_model: str = ""
    audio_vae_model: str = ""
    additional_loras: str = ""
    use_lanczos_x2_upsampling: bool = False
    reference_random_seed: int = -1
    references: List[ReferenceAsset] = field(default_factory=list)
    lyrics: List[LyricSegment] = field(default_factory=list)
    analysis: AnalysisResult = field(default_factory=AnalysisResult)
    shots: List[MusicShot] = field(default_factory=list)


# ---------------------- planner-style music direction ----------------------
#
# The creative/LLM director is deliberately isolated in minimax_music_director.py.
# Both the FrameVision-imported widget and the standalone MiniMax music creator can
# import the same director module. Future creative-planner changes therefore live in
# one file instead of requiring duplicate edits to both applications.
try:
    from .minimax_music_director import (
        music_director_safe_task as _shared_music_director_safe_task,
        apply_music_director_result as _shared_apply_music_director_result,
        assign_music_shot_references as _shared_assign_music_shot_references,
    )
except ImportError:
    from minimax_music_director import (
        music_director_safe_task as _shared_music_director_safe_task,
        apply_music_director_result as _shared_apply_music_director_result,
        assign_music_shot_references as _shared_assign_music_shot_references,
    )


def _music_director_safe_task(progress, project: MusicProject) -> Dict[str, Any]:
    if project.qwen_director:
        # Keep the actual per-clip constraints alongside the locked timing.
        project._qwen_constraints = {}
        mode = _generation_reference_mode(project)
        if mode:
            project.references = []  # RefPacks/RefMods are bound at generation time.
            paths = list(dict.fromkeys(_generation_asset_paths(project, mode, project.advanced_reference_settings.get(mode) or [])))
            assets = {path: {"role": role, "description": _read_subject_description(path)[:320]}
                      for path, role in _generation_subject_rows(project, mode, paths) if role != "Audio"}
        for shot in project.shots:
            row = project._qwen_constraints[shot.index] = {}
            if project.locations_world and not project.auto_fill_locations:
                row["locked_location"] = _creative_pool_choice(project.locations_world, shot.index, allow_commas=True)[0]
            if project.camera_choreography and not project.auto_fill_camera:
                row["locked_camera"] = _creative_pool_choice(project.camera_choreography, shot.index, allow_commas=True)[0]
            if mode:
                chosen = _randomized_generation_paths(project, shot, mode, paths)
                row["generation_roles"] = [assets[path] for path in chosen if path in assets]
            elif project.fixed_cast_prompt_mode or project.randomize_reference_characters:
                row["locked_references"] = _assign_music_shot_references(project, shot)
                if project.fixed_cast_prompt_mode or project.single_character_reference_per_clip:
                    for ref in project.references:
                        if ref.name in row["locked_references"] and _normalise_reference_kind(ref.kind) == "Background / Location":
                            row["locked_location"] = ref.name
                            break
    return _shared_music_director_safe_task(
        progress, project, root=ROOT,
        clean_lyric=_clean_whisper_lyric_text,
        normalize_ref_kind=_normalise_reference_kind,
    )


def _apply_music_director_result(project: MusicProject, result: Dict[str, Any]) -> bool:
    return _shared_apply_music_director_result(project, result)


def _assign_music_shot_references(project: MusicProject, shot: MusicShot) -> List[str]:
    if _generation_reference_mode(project):
        return []
    if project.fixed_cast_prompt_mode or project.randomize_reference_characters:
        return auto_assign_references(project, shot)
    return _shared_assign_music_shot_references(
        project, shot, normalize_ref_kind=_normalise_reference_kind,
        fallback_assign=auto_assign_references,
    )

# ------------------------- lightweight music analysis -------------------------


def analyze_music(audio_path: str, sensitivity: int = 10) -> AnalysisResult:
    """Port of the useful lightweight RMS beat/energy analysis from Music Clip Creator."""
    ffmpeg = ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found in presets/bin or PATH.")
    tmpdir = Path(tempfile.mkdtemp(prefix="fv_minimax_music_an_"))
    wav_path = tmpdir / "mono.wav"
    try:
        cp = subprocess.run(
            [ffmpeg, "-y", "-i", audio_path, "-vn", "-ac", "1", "-ar", "44100", "-acodec", "pcm_s16le", str(wav_path)],
            capture_output=True,
            text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if cp.returncode != 0 or not wav_path.is_file():
            raise RuntimeError("Failed to convert audio for analysis:\n" + (cp.stderr or cp.stdout or ""))

        with wave.open(str(wav_path), "rb") as wf:
            fr = wf.getframerate()
            total_frames = wf.getnframes()
            duration = total_frames / float(fr) if fr else 0.0
            win_size = max(1, int(fr * 0.05))
            values: List[float] = []
            times: List[float] = []
            read = 0
            while read < total_frames:
                n = min(win_size, total_frames - read)
                raw = wf.readframes(n)
                read += n
                if not raw:
                    break
                count = len(raw) // 2
                if not count:
                    rms = 0.0
                else:
                    samples = struct.unpack("<" + "h" * count, raw)
                    acc = sum((s / 32768.0) ** 2 for s in samples)
                    rms = math.sqrt(acc / count)
                values.append(rms)
                times.append(read / float(fr))

        if not values:
            raise RuntimeError("Audio analysis produced no samples.")
        max_v = max(values) or 1.0
        norm = [v / max_v for v in values]
        mean = sum(norm) / len(norm)
        std = math.sqrt(sum((v - mean) ** 2 for v in norm) / len(norm))
        sens = max(0.0, min(20.0, float(sensitivity)))
        if sens <= 10.0:
            frac = (10.0 - sens) / 10.0
            scale = 1.0 + (frac ** 1.75) * 2.60
        else:
            frac = (sens - 10.0) / 10.0
            scale = 1.0 - (frac ** 1.20) * 0.42
        scale = max(0.55, min(3.60, scale))
        beat_thr = mean + std * 0.7 * scale
        major_thr = mean + std * 1.4 * scale

        beats: List[Beat] = []
        last_peak = -9999
        min_dist = max(1, int(0.15 / 0.05))
        for i in range(1, len(norm) - 1):
            v = norm[i]
            if v < beat_thr or not (v >= norm[i - 1] and v >= norm[i + 1]):
                continue
            if i - last_peak < min_dist:
                if beats and v > beats[-1].strength:
                    beats[-1] = Beat(times[i], v, "major" if v >= major_thr else "minor")
                    last_peak = i
                continue
            beats.append(Beat(times[i], v, "major" if v >= major_thr else "minor"))
            last_peak = i
        beats.sort(key=lambda b: b.time)

        win1 = max(1, int(1.0 / 0.05))
        e_vals: List[float] = []
        e_times: List[float] = []
        for i in range(0, len(norm), win1):
            chunk = norm[i : i + win1]
            if chunk:
                e_vals.append(sum(chunk) / len(chunk))
                e_times.append(i * 0.05)
        if not e_vals:
            e_vals, e_times = [mean], [0.0]
        e_mean = sum(e_vals) / len(e_vals)
        e_std = math.sqrt(sum((v - e_mean) ** 2 for v in e_vals) / len(e_vals))
        low_thr, high_thr = e_mean - 0.4 * e_std, e_mean + 0.4 * e_std
        raw_sections: List[Section] = []
        cur_kind: Optional[str] = None
        cur_start = 0.0
        for t, value in zip(e_times, e_vals):
            kind = "intro_or_break" if value < low_thr else ("chorus_or_drop" if value > high_thr else "verse_or_mid")
            if cur_kind is None:
                cur_kind, cur_start = kind, t
            elif kind != cur_kind:
                raw_sections.append(Section(cur_start, t, cur_kind))
                cur_kind, cur_start = kind, t
        if cur_kind is not None:
            raw_sections.append(Section(cur_start, duration, cur_kind))
        labelled: List[Section] = []
        chorus_seen = False
        for idx, section in enumerate(raw_sections):
            if idx == 0:
                kind = "intro"
            elif section.kind == "chorus_or_drop":
                kind = "chorus" if not chorus_seen else "drop"
                chorus_seen = True
            elif section.kind == "intro_or_break":
                kind = "break"
            else:
                kind = "verse"
            labelled.append(Section(section.start, section.end, kind))
        if labelled:
            labelled[-1] = Section(labelled[-1].start, labelled[-1].end, "outro")
        return AnalysisResult(duration=duration, beats=beats, sections=labelled)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ------------------------------ shot planning -------------------------------


def _section_at(t: float, sections: Sequence[Section]) -> str:
    for section in sections:
        if section.start - 1e-6 <= t < section.end + 1e-6:
            return section.kind
    return "unknown"


def _lyrics_overlapping(start: float, end: float, lyrics: Sequence[LyricSegment]) -> str:
    parts: List[str] = []
    for seg in lyrics:
        if max(start, seg.start) < min(end, seg.end):
            text = re.sub(r"\s+", " ", seg.text or "").strip()
            if text:
                parts.append(text)
    return " ".join(parts).strip()


def _nearest_beat(target: float, beats: Sequence[Beat], tolerance: float = 0.75) -> float:
    candidates = [b.time for b in beats if abs(b.time - target) <= tolerance]
    if not candidates:
        return target
    return min(candidates, key=lambda x: abs(x - target))


def _choose_next_instrumental_boundary(
    cursor: float,
    hard_limit: float,
    sections: Sequence[Section],
    beats: Sequence[Beat],
    project: MusicProject,
    max_frames: int,
) -> float:
    """Choose an instrumental edit from the detected musical grid.

    Instrumental planning must not be duration packing.  The detector's beat grid
    is the timing skeleton: low-energy passages span more beats, high-energy
    passages span fewer, and strong/major accents plus analysed section boundaries
    are preferred as the actual cut.  Only *after* this returns does the normal
    MiniMax frame-grid code choose enough generation frames to cover the edit.
    """
    valid_lengths = _valid_edit_lengths(cursor, project, max_frames)
    if not valid_lengths:
        return hard_limit

    min_edit = max(1.5, valid_lengths[0][0])
    max_edit = max(min_edit, min(hard_limit - cursor, valid_lengths[-1][0]))
    if max_edit <= min_edit + 0.05:
        return min(hard_limit, cursor + max_edit)

    ordered = sorted(
        [b for b in beats if math.isfinite(float(getattr(b, "time", 0.0) or 0.0))],
        key=lambda b: float(getattr(b, "time", 0.0) or 0.0),
    )
    usable_beats = [b for b in ordered if cursor + 0.02 < float(b.time) <= hard_limit + 1e-6]

    # Weak/no beat detection: use a real analysed section boundary if available,
    # otherwise fall back to a medium clip rather than the previous maximum pack.
    if len(ordered) < 2 or not usable_beats:
        structural = sorted({
            float(t)
            for sec in sections
            for t in (sec.start, sec.end)
            if cursor + min_edit <= float(t) <= hard_limit + 1e-6
        })
        if structural:
            return structural[0]
        return min(hard_limit, cursor + min(max_edit, max(min_edit, 6.5)))

    # Estimate the useful musical pulse from detected beat spacing.  Ignore very
    # tiny duplicate peaks and huge gaps so a breakdown does not corrupt the BPM.
    intervals = []
    for a, b in zip(ordered, ordered[1:]):
        dt = float(b.time) - float(a.time)
        if 0.22 <= dt <= 1.50:
            intervals.append(dt)
    if intervals:
        intervals.sort()
        beat_interval = intervals[len(intervals) // 2]
    else:
        beat_interval = 0.50

    # Local energy comes from the strength of the *actual forthcoming beats*, not
    # from a fixed shot-duration ratio.  This makes a rise/drop shorten the next
    # shot while quieter stretches naturally breathe longer.
    strengths_all = [max(0.0, float(getattr(b, "strength", 0.0) or 0.0)) for b in ordered]
    peak_strength = max(strengths_all) if strengths_all else 1.0
    peak_strength = peak_strength or 1.0
    local = [
        max(0.0, float(getattr(b, "strength", 0.0) or 0.0)) / peak_strength
        for b in usable_beats
        if float(b.time) <= min(hard_limit, cursor + 8.0)
    ]
    local_energy = (sum(local) / len(local)) if local else 0.5

    section = _section_at(cursor + 0.05, sections)
    # Beat counts are deliberately different by musical role. At ~120 BPM these
    # correspond roughly to 5-10 second edits, comfortably inside H3's limits.
    base_beats = {
        "intro": 18,
        "break": 18,
        "verse": 15,
        "chorus": 12,
        "drop": 10,
        "outro": 17,
    }.get(section, 15)
    if local_energy >= 0.76:
        base_beats -= 2
    elif local_energy >= 0.62:
        base_beats -= 1
    elif local_energy <= 0.36:
        base_beats += 3
    elif local_energy <= 0.48:
        base_beats += 1
    target_beats = max(8, min(22, int(base_beats)))

    # Important section entries are first-class cuts.  Prefer one when it lands in
    # the useful musical window instead of marching through a fixed beat count.
    min_end = cursor + min_edit
    structural = []
    for sec in sections:
        for t in (sec.start, sec.end):
            t = float(t)
            if min_end <= t <= hard_limit + 1e-6:
                structural.append(t)
    structural = sorted(set(structural))

    # Enumerate actual beat candidates and count beats from this shot's start.
    candidates = []
    count = 0
    prev_strength = None
    for beat in usable_beats:
        t = float(beat.time)
        if t < min_end - 1e-6:
            continue
        count += 1
        duration = t - cursor
        if duration > max_edit + 0.05:
            break
        strength = max(0.0, float(getattr(beat, "strength", 0.0) or 0.0)) / peak_strength
        kind = str(getattr(beat, "kind", "") or "").lower()
        novelty = abs(strength - prev_strength) if prev_strength is not None else 0.0
        prev_strength = strength

        # Prefer the musically appropriate beat count, but allow a nearby strong
        # accent to win. This is what creates genuine variable shot lengths.
        beat_error = abs(count - target_beats)
        score = beat_error * 0.19
        score -= strength * 0.85
        score -= novelty * 0.45
        if kind == "major":
            score -= 1.15
        # Do not drift to the hard maximum just because it exists.
        if t >= hard_limit - 0.18:
            score += 1.10
        candidates.append((score, t, count, strength, kind))

    if structural:
        # Section boundaries get a large priority bonus, but only when the shot is
        # not absurdly short. This preserves drops/breaks even if they interrupt a
        # normal 12/16-beat grouping.
        for t in structural:
            duration = t - cursor
            approx_beats = max(1, int(round(duration / max(0.001, beat_interval))))
            if duration < min_edit - 1e-6 or duration > max_edit + 0.05:
                continue
            beat_error = abs(approx_beats - target_beats)
            candidates.append((beat_error * 0.13 - 1.65, t, approx_beats, 1.0, "section"))

    if candidates:
        return min(candidates, key=lambda item: (item[0], item[1]))[1]

    # Last resort: stay on a detected beat near a section/energy-derived beat count.
    wanted = cursor + target_beats * beat_interval
    in_range = [b for b in usable_beats if min_end <= float(b.time) <= hard_limit + 1e-6]
    if in_range:
        return min(in_range, key=lambda b: abs(float(b.time) - wanted)).time
    return min(hard_limit, cursor + min(max_edit, max(min_edit, 6.5)))

def _dance_grid(beats: Sequence[Beat]) -> Tuple[float, float]:
    """Estimate a steady dance pulse and phase from RMS peaks, not peak count."""
    peaks = sorted((float(b.time), max(0.01, float(b.strength))) for b in beats
                   if math.isfinite(float(b.time)))
    if len(peaks) < 4:
        return 0.0, 0.0
    # Search 85–180 BPM; tolerate missed kicks and offbeat peaks. Prefer the
    # stronger events and a typical dance tempo only as a weak tie-breaker.
    peaks = peaks[:2400]
    total = sum(w for _, w in peaks)
    best = None
    for bpm in range(850, 1801):
        period = 600.0 / bpm
        x = sum(w * math.cos(2 * math.pi * t / period) for t, w in peaks)
        y = sum(w * math.sin(2 * math.pi * t / period) for t, w in peaks)
        coherence = math.hypot(x, y) / total
        score = coherence - 0.035 * abs(bpm / 10 - 125) / 55
        if best is None or score > best[0]:
            best = (score, period, math.atan2(y, x) * period / (2 * math.pi), coherence)
    if best is None or best[3] < 0.20:
        return 0.0, 0.0
    return best[1], best[2] % best[1]


def _choose_next_dance_boundary(cursor: float, hard_limit: float,
                                project: MusicProject, grid: Tuple[float, float],
                                lyric_bounds: Sequence[float],
                                recent_frames: Sequence[int] = ()) -> float:
    period, phase = grid
    if period <= 0:
        return _choose_next_instrumental_boundary(cursor, hard_limit,
            project.analysis.sections, project.analysis.beats, project, project.max_frames)
    if hard_limit >= project.analysis.duration - 0.001 and project.analysis.duration > 0:
        if hard_limit - cursor <= 4 * period:
            return hard_limit
    # Keep a single track-wide pulse phase; do not restart the beat count after
    # each clip. The initial partial beat is aligned to the inferred pulse.
    start_tick = round((cursor - phase) / period)
    section = _section_at(cursor + 0.05, project.analysis.sections)
    preferred = {"intro": 16, "break": 16, "verse": 8, "chorus": 8,
                 "drop": 8, "outro": 16}.get(section, 8)
    bounds = [float(t) for sec in project.analysis.sections for t in (sec.start, sec.end)]
    padding = min(cursor, project.head_padding) + project.tail_padding
    choices = []
    # Powers of two are preferences, not exclusive choices. Six, ten and
    # twelve beats are useful when a full phrase cannot fit the frame budget.
    counts = range(2, max(2, int((hard_limit - cursor) / period) + 2) + 1, 2)
    peak = max((float(b.strength) for b in project.analysis.beats), default=1.0) or 1.0
    local = [float(b.strength) / peak for b in project.analysis.beats
             if cursor <= b.time <= cursor + 4 * period]
    energy = sum(local) / len(local) if local else 0.5
    preferred = preferred * (0.78 if energy >= 0.76 else 1.15 if energy <= 0.36 else 1.0)
    # Fit the preference to the available budget without forcing the maximum.
    preferred = min(preferred, max(2.0, (hard_limit - cursor) / period * 0.82))
    for count in counts:
        end = phase + (start_tick + count) * period
        if not cursor + 1.25 < end <= hard_limit + 1e-7:
            continue
        frames = nearest_generation_frames(end - cursor + padding, project.max_frames)
        score = abs(math.log2(count / preferred))
        if count not in (2, 4, 8, 16, 32):
            score += 0.24
        # Favor musically meaningful alternatives over repetitive shot lengths.
        score += sum(0.48 if f == frames else 0.0 for f in recent_frames[-3:])
        if any(abs(end - t) <= period * 0.5 for t in bounds):
            score -= 0.65
        if project.whisper_timing_enabled and any(abs(end - t) <= period * 0.5 for t in lyric_bounds):
            score -= 0.35
        choices.append((score, end))
    if choices:
        return min(choices)[1]
    # If even a two-beat grouping cannot fit, use the last usable beat.
    tick = math.floor((hard_limit - phase) / period + 1e-8)
    end = phase + tick * period
    return end if end > cursor + 1.25 else hard_limit


def _candidate_lyric_boundaries(lyrics: Sequence[LyricSegment], duration: float) -> List[float]:
    """Return lyric *line ends* as the primary physical edit anchors.

    Whisper segment starts are useful for prompt context, but a line ending is the
    natural place to hand the song to the next generated clip.  Using starts and
    ends equally was one reason the old planner could cut through phrases.
    """
    vals = {max(0.0, duration)}
    for seg in lyrics:
        if 0.0 < seg.end < duration:
            vals.add(round(seg.end, 3))
    return sorted(vals)


def _candidate_lyric_starts(lyrics: Sequence[LyricSegment], duration: float) -> List[float]:
    vals = set()
    for seg in lyrics:
        if 0.0 < seg.start < duration:
            vals.add(round(seg.start, 3))
    return sorted(vals)


def _valid_edit_lengths(cursor: float, project: MusicProject, max_frames: int) -> List[Tuple[float, int]]:
    """Map valid H3 frame counts to the edit length they can safely cover here."""
    generation_start = max(0.0, cursor - project.head_padding)
    trim_in = cursor - generation_start
    out: List[Tuple[float, int]] = []
    for frames in minimax_frame_grid(max_frames):
        edit_len = frames / FPS - trim_in - project.tail_padding
        if edit_len > 1.20:
            out.append((edit_len, frames))
    return out


def _choose_next_lyric_boundary(
    cursor: float,
    hard_limit: float,
    lyric_ends: Sequence[float],
    lyric_starts: Sequence[float],
    section_bounds: Sequence[float],
    beats: Sequence[Beat],
    project: MusicProject,
    max_frames: int,
) -> float:
    """Choose a physical cut with lyric line endings as the timing skeleton.

    Priority is deliberately different from the old duration-packing planner:
      1. lyric line end that is already close to a valid MiniMax frame duration
      2. other lyric line ends that can be covered by a valid duration and trimmed
      3. section boundaries / lyric starts
      4. beats only as a small tie-breaker

    The song edit boundary remains authoritative; MiniMax may generate a little past
    it and final assembly trims the excess.
    """
    min_end = cursor + 1.25
    valid_lengths = _valid_edit_lengths(cursor, project, max_frames)
    if not valid_lengths:
        return hard_limit

    def frame_fit_error(end: float) -> Tuple[float, int]:
        wanted = end - cursor
        # Prefer a frame count that covers the boundary; trimming is allowed.
        covering = [(length - wanted, frames) for length, frames in valid_lengths if length + 1e-6 >= wanted]
        if not covering:
            return (999.0, max_frames)
        return min(covering, key=lambda x: x[0])

    def beat_distance(t: float) -> float:
        if not beats:
            return 9.0
        return min(abs(b.time - t) for b in beats)

    lyric_candidates = [v for v in lyric_ends if min_end < v <= hard_limit + 1e-6]
    if lyric_candidates:
        scored = []
        for value in lyric_candidates:
            excess, frames = frame_fit_error(value)
            if excess >= 998.0:
                continue
            # Near-grid lyric endings are the jackpot.  Otherwise still prefer a
            # lyric ending and trim the generation overrun rather than crossing it.
            near_grid = 0 if excess <= 0.35 else 1
            # Prefer useful clip lengths over tiny fragments, then smaller trim.
            short_penalty = max(0.0, 4.0 - (value - cursor))
            scored.append((near_grid, short_penalty, excess, beat_distance(value), -value, value, frames))
        if scored:
            return min(scored)[5]

    # No usable lyric ending before the current H3 limit. Use meaningful structural
    # boundaries before falling back to pure duration packing.
    structural = [v for v in section_bounds if min_end < v <= hard_limit + 1e-6]
    structural += [v for v in lyric_starts if min_end < v <= hard_limit + 1e-6]
    if structural:
        candidates = []
        for value in sorted(set(structural)):
            excess, _frames = frame_fit_error(value)
            if excess < 998.0:
                candidates.append((excess, beat_distance(value), -value, value))
        if candidates:
            return min(candidates)[3]

    return hard_limit


def _assign_random_clip_seeds(shots: Sequence[MusicShot]) -> None:
    """Assign distinct seeds to unset shots without changing saved/manual seeds."""
    used = {shot.seed for shot in shots if shot.seed >= 0}
    rng = random.SystemRandom()
    for shot in shots:
        if shot.seed >= 0:
            continue
        seed = rng.randint(1, 99_000_000)
        while seed in used:
            seed = rng.randint(1, 99_000_000)
        shot.seed = seed
        used.add(seed)


def build_shot_plan(project: MusicProject) -> List[MusicShot]:
    duration = float(project.analysis.duration or probe_duration(project.audio_path))
    if duration <= 0.05:
        raise RuntimeError("Could not determine song duration.")

    max_frames = max(MUSIC_FRAME_MIN, int(project.max_frames))
    max_gen_seconds = max_frames / FPS
    usable_edit_max = max_gen_seconds - project.head_padding - project.tail_padding
    if usable_edit_max < 0.25:
        raise ValueError("Reduce head/tail padding or increase maximum generated shot length.")
    target_edit = usable_edit_max * 0.90
    lyrics = list(project.lyrics)
    use_lyric_timing = bool(project.whisper_timing_enabled and lyrics)
    lyric_bounds = _candidate_lyric_boundaries(lyrics, duration)
    lyric_starts = _candidate_lyric_starts(lyrics, duration)
    section_bounds = sorted({round(s.start, 3) for s in project.analysis.sections} | {round(s.end, 3) for s in project.analysis.sections})

    edit_ranges: List[Tuple[float, float]] = []
    cursor = 0.0
    dance_recent_frames: List[int] = []
    dance_grid = _dance_grid(project.analysis.beats) if project.dance_timing else (0.0, 0.0)
    while cursor < duration - 0.0005:
        hard_limit = min(duration, cursor + usable_edit_max)
        target = min(duration, cursor + target_edit)
        if project.dance_timing and dance_grid[0] > 0:
            end = _choose_next_dance_boundary(cursor, hard_limit, project, dance_grid, lyric_bounds, dance_recent_frames)
            # Never extend a dance edit beyond its generation budget.
            end = min(hard_limit, end)
            if duration <= hard_limit + 1e-7 and duration - end < 1.25:
                end = duration
        elif use_lyric_timing:
            end = _choose_next_lyric_boundary(
                cursor, hard_limit, lyric_bounds, lyric_starts, section_bounds,
                project.analysis.beats, project, max_frames
            )
        else:
            # Instrumental/default mode: music chooses the physical cut first.
            # MiniMax frame fitting happens afterwards when the shot is constructed.
            end = _choose_next_instrumental_boundary(
                cursor, hard_limit, project.analysis.sections, project.analysis.beats,
                project, max_frames
            )
            if end <= cursor + 1.25 or end > hard_limit + 0.05:
                end = min(hard_limit, target)
        end = min(hard_limit, end)
        if duration - end < 1.0 and duration <= hard_limit + 1e-7:
            end = duration
        if end <= cursor + 0.20:
            end = min(duration, cursor + usable_edit_max)
        if project.dance_timing:
            dance_recent_frames.append(nearest_generation_frames(
                end - cursor + min(cursor, project.head_padding) + project.tail_padding, max_frames))
        edit_ranges.append((round(cursor, 3), round(end, 3)))
        cursor = end

    # Avoid a tiny final physical clip: fold it into the previous edit interval when
    # the previous generation can still cover it. Otherwise keep it; assembly is best effort.
    if len(edit_ranges) >= 2 and edit_ranges[-1][1] - edit_ranges[-1][0] < 1.25:
        prev = edit_ranges[-2]
        merged = (prev[0], edit_ranges[-1][1])
        needed = merged[1] - merged[0] + project.head_padding + project.tail_padding
        if needed <= max_gen_seconds + 1e-7:
            edit_ranges[-2:] = [merged]

    shots: List[MusicShot] = []
    all_visual_boundaries = sorted(set(lyric_bounds + lyric_starts + section_bounds))
    for idx, (edit_start, edit_end) in enumerate(edit_ranges, start=1):
        generation_start = max(0.0, edit_start - project.head_padding)
        trim_in = edit_start - generation_start
        required = trim_in + (edit_end - edit_start) + project.tail_padding
        frames = nearest_generation_frames(required, max_frames, prefer_longer=True)
        generation_duration = frames / FPS
        generation_end = min(duration, generation_start + generation_duration)
        # If the requested range is too close to the song end, the audio slice may be
        # shorter than the MiniMax generation. This is allowed; final trim remains authoritative.
        internal = [
            b for b in all_visual_boundaries
            if frames >= 141 and edit_start + 0.30 < b < edit_end - 0.30
        ]
        lyric_text = _lyrics_overlapping(edit_start, edit_end, lyrics)
        section = _section_at((edit_start + edit_end) * 0.5, project.analysis.sections)
        shots.append(
            MusicShot(
                index=idx,
                edit_start=edit_start,
                edit_end=edit_end,
                frames=frames,
                generation_start=round(generation_start, 3),
                generation_end=round(generation_end, 3),
                trim_in=round(trim_in, 3),
                lyrics=lyric_text,
                section=section,
                internal_cuts=internal,
            )
        )
    if project.random_seed_per_clip:
        _assign_random_clip_seeds(shots)
    return shots


def _selected_refs_for_shot(project: MusicProject, shot: MusicShot) -> List[ReferenceAsset]:
    by_name = {r.name: r for r in project.references if r.enabled and Path(r.path).is_file()}
    return [by_name[name] for name in shot.reference_names if name in by_name][:9]


def _h3_ref_subject_definitions(project: MusicProject, refs: Sequence[ReferenceAsset], *, has_lyrics: bool = True) -> List[str]:
    lines: List[str] = []
    subject_no = 0
    for picture_no, ref in enumerate(refs, 1):
        name = (ref.name or f"reference {picture_no}").strip()
        detail = re.sub(r"\s+", " ", (ref.description or "").strip())
        kind = _normalise_reference_kind(ref.kind)
        if kind == "Picture / Composition anchor":
            text = f"<Picture {picture_no}> is the composition/shot-planning reference named {name}. Use its framing, spatial arrangement and visual layout as a concrete shot anchor."
        else:
            subject_no += 1
            if kind == "Character":
                purpose = "reusable character/person"
            elif kind == "Background / Location":
                purpose = "reusable background/location environment"
            elif kind == "Object / Prop":
                purpose = "reusable object/prop"
            elif kind == "Style / Mood":
                purpose = "reusable visual style/mood reference"
            else:
                purpose = "reusable referenced subject"
            text = f"<Subject {subject_no}> is {name}, the {purpose} defined by <Picture {picture_no}>."
        if detail:
            text += f" Purpose/details: {detail}."
        lines.append(text)
    if project.characters_subjects.strip():
        lines.append(
            "Project reference-purpose details: "
            + re.sub(r"\s+", " ", project.characters_subjects.strip())
            + ". Apply these named roles, outfit/prop rules, environment rules and continuity details to the matching references above."
        )
    if has_lyrics:
        lines.append(
            "<Audio 1> is the supplied song segment for this shot. It is the authoritative music/performance source for vocals, lyrics, rhythm, beat, timing and continuity."
        )
    else:
        lines.append(
            "<Audio 1> is the supplied instrumental song segment for this shot. It is the authoritative audio source for rhythm, beat, timing, continuity and musical energy. It contains no requested vocal performance."
        )
    return lines


def _h3_reference_labels(refs: Sequence[ReferenceAsset]) -> Dict[str, List[Tuple[int, int, ReferenceAsset]]]:
    """Return H3 labels grouped by semantic role.

    Tuple format is ``(subject_no, picture_no, ref)``. Composition anchors have a
    subject number of 0 because they remain standalone <Picture N> references.
    """
    groups: Dict[str, List[Tuple[int, int, ReferenceAsset]]] = {
        "characters": [],
        "backgrounds": [],
        "objects": [],
        "styles": [],
        "others": [],
        "pictures": [],
    }
    subject_no = 0
    for picture_no, ref in enumerate(refs, 1):
        kind = _normalise_reference_kind(ref.kind)
        if kind == "Picture / Composition anchor":
            groups["pictures"].append((0, picture_no, ref))
            continue
        subject_no += 1
        item = (subject_no, picture_no, ref)
        if kind == "Character":
            groups["characters"].append(item)
        elif kind == "Background / Location":
            groups["backgrounds"].append(item)
        elif kind == "Object / Prop":
            groups["objects"].append(item)
        elif kind == "Style / Mood":
            groups["styles"].append(item)
        else:
            groups["others"].append(item)
    return groups


def _creative_pool_items(value: str, *, allow_commas: bool = False) -> List[str]:
    """Parse a Creative brief field as an option pool without breaking real sequences.

    New lines, semicolons and pipes are explicit option separators.  Location/camera
    fields also accept simple comma-separated lists, but connected choreography such as
    "from the basement through the hallway to the roof" or "whip pan then rack focus"
    stays one instruction.
    """
    raw = str(value or "").strip()
    if not raw:
        return []

    sequence_markers = (
        " then ", " followed by ", " before ", " after ", " while ",
        " from ", " through ", " into ", " to the ", " and then ", "->", "→",
    )
    normalized_raw = re.sub(r"\s+", " ", raw)
    low = f" {normalized_raw.lower()} "
    connected_sequence = any(marker in low for marker in sequence_markers)

    parts = re.split(r"[\r\n;|]+", raw)
    parts = [re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*", "", p).strip() for p in parts]
    parts = [p for p in parts if p]

    if allow_commas and len(parts) == 1 and "," in parts[0]:
        comma_parts = [p.strip() for p in parts[0].split(",") if p.strip()]

        # Explicit named-option lists use the user-facing format
        # "Name - description, Name - description, ...".  In that format commas are
        # guaranteed option separators, so words such as "from" or "to the" inside a
        # description must NOT cause the entire list to collapse into one option.
        # This is especially important for location/camera pools such as
        # "Zion - humans live free from machines, Rooftop - ..." and
        # "Overhead Shot - shows action from directly above, ...".
        named_options = [
            item for item in comma_parts
            if re.match(r"^.{1,80}?\s+[-–—:]\s+\S+", item)
        ]
        looks_like_named_pool = len(comma_parts) >= 2 and len(named_options) == len(comma_parts)

        # Preserve the older compact-list fallback for simple alternatives while still
        # protecting genuine connected prose/choreography from incidental commas.
        looks_like_compact_pool = (
            len(comma_parts) >= 2
            and not connected_sequence
            and max(len(item) for item in comma_parts) <= 140
        )

        if looks_like_named_pool or looks_like_compact_pool:
            parts = comma_parts

    out: List[str] = []
    seen = set()
    for part in parts:
        clean = re.sub(r"\s+", " ", part).strip(" .")
        key = clean.casefold()
        if clean and key not in seen:
            seen.add(key)
            out.append(clean)
    return out


def _creative_pool_choice(value: str, shot_index: int, *, allow_commas: bool = False) -> Tuple[str, int]:
    """Return this shot's option and the total pool size, rotating before reuse."""
    items = _creative_pool_items(value, allow_commas=allow_commas)
    if not items:
        return "", 0
    idx = max(0, int(shot_index or 1) - 1) % len(items)
    return items[idx], len(items)


def build_h3_reference_prompt(
    project: MusicProject,
    shot: MusicShot,
    selected_refs: Sequence[ReferenceAsset],
) -> str:
    """Build a MiniMax-H3 full-reference prompt using the official Ref2VA layout.

    Reference roles stay semantically separate: characters are performers, locations
    are environments, props are objects, style refs guide appearance, and composition
    pictures anchor framing. This prevents a background reference from being treated as
    another visible person/performer.
    """
    refs = list(selected_refs)[:9]
    lyric_text = _clean_whisper_lyric_text(shot.lyrics)
    has_lyrics = bool(lyric_text)

    # 1) subject_definitions
    sections: List[str] = ["subject_definitions:"]
    sections.extend(_h3_ref_subject_definitions(project, refs, has_lyrics=has_lyrics))

    # Keep role groups separate throughout the prompt. A background may legitimately be
    # a reusable <Subject N> in H3, but it must never be grouped with character performers.
    groups = _h3_reference_labels(refs)
    characters = groups["characters"]
    backgrounds = groups["backgrounds"]
    objects = groups["objects"]
    styles = groups["styles"]
    others = groups["others"]
    picture_anchors = groups["pictures"]

    def labels(items: Sequence[Tuple[int, int, ReferenceAsset]]) -> str:
        return ", ".join(f"<Subject {subject_no}>" for subject_no, _picture_no, _ref in items if subject_no)

    # Keep the visual-text rule close to the reference definitions so written lyrics are
    # not mistaken for a request to create karaoke/subtitle graphics later in the prompt.
    sections.append("visual_text_policy:")
    if not has_lyrics:
        sections.append(
            "This is an instrumental-only shot. There is no speech, no singing, no narration, no lip-sync, no spoken words, and no visible subtitles or lyric text. "
            "Only physical scene text explicitly requested by the user may appear. Do not invent dialogue, captions, karaoke text, lyric overlays, title cards, lower-thirds or floating text."
        )
    elif bool(getattr(project, "visible_lyric_subtitles", False)):
        sections.append(
            "Visible lyric subtitles are enabled. The current lyric phrase from the supplied song may appear as synchronized readable subtitle/lyric text. "
            "Do not invent unrelated captions, title cards, logos, lower-thirds or other text. Text explicitly requested as a physical part of the scene may also remain visible."
        )
    else:
        sections.append(
            "Lyrics and dialogue inside <d>...</d> are audio/performance instructions only. They are heard and lip-synced, never displayed as subtitles, captions, karaoke lyrics, lyric overlays, title cards, lower-thirds or floating text. "
            "Only text explicitly requested as a physical part of a scene, object, poster, sign, monitor or interface may be visible. Do not turn spoken or sung words into on-screen text."
        )

    # 2) summary. Planner-directed action wins; old creative-pool behavior remains
    # as a fully compatible fallback when no local LLM is configured.
    if str(getattr(shot, "director_action", "") or "").strip():
        story_focus = str(shot.director_action).strip()
        story_pool_count = 1
    else:
        story_focus, story_pool_count = _creative_pool_choice(project.main_idea, shot.index, allow_commas=False)
    story = re.sub(r"\s+", " ", story_focus.strip()) if story_focus.strip() else "the current music-video performance"
    if project.qwen_director and shot.director_action:
        summary_bits = ["[reference generation + audio reuse] " + (shot.director_section or "Music video").rstrip(".") + "."]
    else:
        summary_bits = [f"[reference generation + audio reuse] Create a music-video shot for {story}."]
    if story_pool_count > 1:
        summary_bits.append("This is one selected story beat from the larger project idea; keep the other listed story beats for other clips instead of combining them here.")
    if characters:
        if has_lyrics:
            summary_bits.append(f"Use {labels(characters)} as the visible character/performer reference{'s' if len(characters) != 1 else ''}.")
        else:
            summary_bits.append(f"Use {labels(characters)} as the visible character reference{'s' if len(characters) != 1 else ''}; this interval is instrumental-only, so the character action is visual rather than vocal.")
    if backgrounds:
        summary_bits.append(f"Use {labels(backgrounds)} only as the scene environment/background reference{'s' if len(backgrounds) != 1 else ''}, not as additional people or performers.")
    if objects:
        summary_bits.append(f"Use {labels(objects)} only as referenced objects/props when they belong in the scene.")
    if styles:
        summary_bits.append(f"Use {labels(styles)} only for visual style/mood guidance.")
    if others:
        summary_bits.append(f"Use {labels(others)} according to their explicitly defined purposes.")
    if picture_anchors:
        picture_summary = ", ".join(f"<Picture {picture_no}>" for _subject_no, picture_no, _ref in picture_anchors)
        summary_bits.append(f"Use {picture_summary} as concrete composition/shot-planning anchors rather than as character identities.")
    if has_lyrics:
        summary_bits.append("Reuse the supplied audio as the continuous authoritative song/performance source for this shot.")
    else:
        summary_bits.append("Reuse the supplied instrumental audio as the continuous authoritative audio source for this shot; the visible character performs silent story action while the music continues unchanged.")
    sections.append("summary:")
    sections.append(" ".join(summary_bits))

    # 3) retention_analysis
    sections.append("retention_analysis:")
    for group_name in ("characters", "backgrounds", "objects", "styles", "others"):
        for i, _picture_no, ref in groups[group_name]:
            name = (ref.name or f"Subject {i}").strip()
            detail = re.sub(r"\s+", " ", (ref.description or "").strip())
            kind = _normalise_reference_kind(ref.kind)
            if kind == "Background / Location":
                rule = f"<Subject {i}>: fully_preserved - keep {name} strictly as the referenced environment/background, preserving its recognizable room design, lighting, layout and named recurring features; it is not a person or performer."
            elif kind == "Object / Prop":
                rule = f"<Subject {i}>: fully_preserved - keep {name} strictly as the referenced object/prop with its recognizable appearance and intended purpose; it is not an additional person or performer."
            elif kind == "Style / Mood":
                rule = f"<Subject {i}>: weak_reference - use {name} only for the intended visual style/mood without turning it into a physical character or object."
            elif kind == "Character":
                rule = f"<Subject {i}>: fully_preserved - keep {name}'s referenced identity, appearance and defined character role consistent."
            else:
                rule = f"<Subject {i}>: fully_preserved - keep {name}'s explicitly defined reference role consistent."
            if detail:
                rule += f" Preserve these reference details: {detail}."
            sections.append(rule)
    for _subject_no, picture_no, ref in picture_anchors:
        name = (ref.name or f"Picture {picture_no}").strip()
        detail = re.sub(r"\s+", " ", (ref.description or "").strip())
        rule = f"<Picture {picture_no}>: partially_preserved - use {name} as the requested framing/composition anchor while allowing scene motion and shot development."
        if detail:
            rule += f" Follow these anchor details: {detail}."
        sections.append(rule)
    if project.characters_subjects.strip() and refs:
        sections.append(
            "Named subject rules: fully_preserved - "
            + re.sub(r"\s+", " ", project.characters_subjects.strip())
            + "."
        )
    if has_lyrics:
        sections.append(
            "Supplied audio: fully_copy - keep the supplied song segment continuous as the target performance track; preserve its existing vocals, lyrics, instrumental passages, rhythm and timing instead of inventing replacement vocals or music."
        )
    else:
        sections.append(
            "Supplied audio: fully_copy - keep the supplied instrumental audio unchanged as the complete sound for this shot. Do not add any extra voice, speech, singing, humming, mumbling, narration or replacement music. Preserve its rhythm, beat, timing, continuity and musical energy."
        )

    # 4) detailed_description
    sections.append("detailed_description:")
    style = re.sub(r"\s+", " ", project.style_theme.strip()) if project.style_theme.strip() else "cinematic music-video"
    directed_location = str(getattr(shot, "director_location", "") or "").strip()
    if project.fixed_cast_prompt_mode and backgrounds:
        location, location_pool_count = backgrounds[0][2].name, 1
    elif project.randomize_reference_characters and project.single_character_reference_per_clip and backgrounds:
        location, location_pool_count = backgrounds[0][2].name, 1
    elif directed_location:
        location, location_pool_count = directed_location, 1
    else:
        location, location_pool_count = _creative_pool_choice(project.locations_world, shot.index, allow_commas=True)
    location = re.sub(r"\s+", " ", location.strip())
    if location:
        # Avoid awkward output such as "set in in the basement" when the user already
        # typed a leading "in".
        location_text = re.sub(r"^(?:set\s+in\s+|in\s+)", "", location, flags=re.IGNORECASE).strip()
        sections.append(f"The target video uses a {style} style and takes place in {location_text}.")
        if location_pool_count > 1:
            sections.append("Use only this selected project location as the primary setting for this clip. The other locations listed in the Creative brief are alternatives reserved for other clips; do not visit or combine them in this shot unless the selected location itself explicitly describes a continuous transition.")
    else:
        sections.append(f"The target video uses a {style} style.")

    shot1: List[str] = ["[Shot 1]"]
    if shot.frames < 141:
        shot.internal_cuts = []
    if characters:
        if len(characters) == 1:
            shot1.append(f"The visible character is {labels(characters)}; preserve this character's identity and role.")
        else:
            shot1.append(f"The visible characters are {labels(characters)}; preserve their identities and roles.")
    if backgrounds:
        shot1.append(f"Place the character action inside {labels(backgrounds)} as the referenced background/location; preserve the environment but do not create a second person from it.")
    if objects:
        shot1.append(f"Use {labels(objects)} only as props/objects where relevant to the action.")
    if styles:
        shot1.append(f"Apply {labels(styles)} only as visual style/mood guidance.")
    if picture_anchors:
        first_pictures = ", ".join(f"<Picture {picture_no}>" for _subject_no, picture_no, _ref in picture_anchors)
        shot1.append(f"Use {first_pictures} for the specified composition/framing purpose.")
    if story_focus.strip():
        shot1.append(re.sub(r"\s+", " ", story_focus.strip()) + ("" if project.qwen_director and story_focus.endswith((".", "!", "?")) else "."))
    section_name = str(getattr(shot, "director_section", "") or shot.section or "current").strip()
    shot1.append(f"This is the {section_name} section of the music video.")
    directed_camera = str(getattr(shot, "director_camera", "") or "").strip()
    if directed_camera:
        camera_choice, camera_pool_count = directed_camera, 1
    else:
        camera_choice, camera_pool_count = _creative_pool_choice(project.camera_choreography, shot.index, allow_commas=True)
    if camera_choice.strip():
        shot1.append("Primary camera concept: " + re.sub(r"\s+", " ", camera_choice.strip()) + ".")
        if camera_pool_count > 1:
            shot1.append("Use this one selected camera concept as the dominant camera language for the clip. Do not stack the other camera moves from the Creative brief into this shot; they are reserved for later clips.")
    performance_mode = re.sub(r"\s+", " ", str(getattr(shot, "director_performance_mode", "") or "").strip())
    if performance_mode:
        shot1.append(f"Performance mode: {performance_mode}.")
    shot1.append(
        "Music-video priority: keep the visible performers physically engaged with the music from the opening moment. "
        "Use convincing rhythmic full-body action, choreography, vocal performance or other role-appropriate beat-driven interaction; avoid passive standing, blank posing or merely staring at the camera unless a brief deliberate visual break is explicitly directed. "
        "Do not invent musical instruments or make any performer play an instrument unless the user-defined role, story direction or selected reference explicitly requires that instrument performance. Rappers and vocalists perform with voice, lip-sync, gestures, body movement and choreography rather than being turned into guitarists or drummers."
    )
    if has_lyrics:
        shot1.append("The supplied song begins immediately and remains continuous and synchronized with the visible vocal performance.")
    else:
        shot1.append(
            "The supplied instrumental audio begins immediately and remains continuous. "
            "Every visible character remains completely silent. Use expressive body movement, arm movement, eye movement and silent facial acting to communicate the story and react to the beat. "
            "Mouth movement stays minimal, natural and non-speaking, with no lip-sync, no sung articulation and no speech-like mouth shapes."
        )

    if has_lyrics:
        lyric = lyric_text
        visible_subtitles = bool(getattr(project, "visible_lyric_subtitles", False))
        if len(characters) == 1:
            performer = f"<Subject {characters[0][0]}>"
            if visible_subtitles:
                shot1.append(
                    f"Lyric performance: <d>[Original language] {lyric}</d>. {performer} is the singer/performer and lip-syncs/sings these words in time with the supplied song. Visible lyric subtitles are enabled, so the current phrase may also appear as synchronized readable subtitle text."
                )
            else:
                shot1.append(
                    f"Audio-only lyric performance: <d>[Original language] {lyric}</d>. {performer} is the singer/performer and lip-syncs/sings these words in time with the supplied song. These lyric words are heard and lip-synced only; do not display them anywhere in the image."
                )
        elif len(characters) > 1:
            suffix = " Visible lyric subtitles are enabled for this phrase." if visible_subtitles else " The lyric words are audio-only and must not be displayed visually."
            shot1.append(
                f"Lyric performance: <d>[Original language] {lyric}</d>. Only the character whose user-defined purpose identifies them as the singer/lead vocalist performs the lyric; keep every other referenced character in their defined role." + suffix
            )
        else:
            if visible_subtitles:
                shot1.append(
                    f"Lyric performance: <d>[Original language] {lyric}</d>. Synchronize the visible performance and mouth movement to the supplied song. Visible lyric subtitles are enabled and may show the current phrase."
                )
            else:
                shot1.append(
                    f"Audio-only lyric performance: <d>[Original language] {lyric}</d>. Synchronize the visible performance and mouth movement to the supplied song. These words are heard only and must not appear visually."
                )
    else:
        shot1.append(
            "Instrumental interval: the supplied audio contains the complete intended sound for this section. "
            "Translate every story idea into visible physical action rather than spoken or sung content. Characters may dance, gesture, react, work, move through the environment and interact with props, but they do not talk, sing, narrate, hum, mumble or mouth words. "
            "Do not interpret phrases such as asks, tells, explains, argues, jokes, calls, sings or says as permission to create audible speech; express the intended meaning silently through action and reaction instead."
        )
    sections.append(" ".join(shot1))

    for cut_no, absolute in enumerate(shot.internal_cuts[:4], start=2):
        rel = max(0.0, absolute - shot.generation_start)
        mm = int(rel // 60)
        ss = rel - mm * 60
        timestamp = f"{mm:02d}:{ss:06.3f}"
        if has_lyrics:
            continuity = "The supplied song continues seamlessly across the cut with unchanged musical timing and vocal continuity."
        else:
            continuity = "The supplied instrumental audio continues seamlessly across the cut; every character remains completely silent with minimal natural non-speaking mouth movement and communicates only through visible action and reaction."
        sections.append(
            f"[Shot {cut_no}] At {timestamp}, the camera cuts to a complementary new angle or visual beat within the same established scene. "
            "Keep the same character identities, performer roles, props and background/location roles. " + continuity
        )

    if bool(getattr(project, "visible_lyric_subtitles", False)):
        sections.append("Keep all visible character identities and all reference-purpose details stable across shots. Background/location references remain environments, and prop references remain objects. Start useful action immediately. Do not invent unrelated captions or title cards beyond the explicitly enabled lyric subtitles and explicitly requested physical scene text.")
    else:
        if has_lyrics:
            sections.append("Keep all visible character identities and all reference-purpose details stable across shots. Background/location references remain environments, and prop references remain objects. Start useful action immediately. No visible lyric subtitles, captions, karaoke text, lyric overlays or title cards; only explicitly requested physical scene text may appear.")
        else:
            sections.append("Keep all visible character identities and all reference-purpose details stable across shots. Background/location references remain environments, and prop references remain objects. Start useful action immediately. Do not create any extra person, assistant, mascot, floating icon or shoulder creature. No speech, singing, narration, lip-sync, humming, mumbling, visible lyric subtitles, captions, karaoke text, lyric overlays or title cards; only explicitly requested physical scene text may appear.")

    # 5/6) audio sections. The master/reference song is the only music layer we want.
    sections.append("overall_soundscape:")
    if has_lyrics:
        sections.append(
            "Natural physical ambience and incidental scene sounds may be subtle and secondary. Keep the supplied song dominant, continuous and clearly synchronized with the vocal performance."
        )
    else:
        sections.append(
            "The supplied instrumental audio is the complete soundtrack for this interval. Natural physical ambience may be subtle and secondary, but must not replace, interrupt or compete with it. Every visible character remains a silent visual participant rather than a speaker or singer."
        )
    sections.append("non_diegetic_music:")
    if has_lyrics:
        sections.append("The supplied audio is directly reused as the complete music track for this shot. Do not add a separate score or replacement music.")
    else:
        sections.append("The supplied audio is directly reused as the complete music track for this shot. Do not add a separate score, voice, vocalization or replacement music.")

    return _apply_duplicate_avoidance(project, _apply_phase1_prompt_rules(project, shot, "\n".join(x.strip() for x in sections if x and x.strip())))

_SHORT_CLIP_RULE = "One continuous camera shot throughout the entire clip. No hard cuts, shot changes or scene transitions."
_DANCE_ACTION_RULE = "Create energetic, natural dance action driven by the music in the referenced environment."


def _apply_phase1_prompt_rules(project: MusicProject, shot: MusicShot, prompt: str) -> str:
    """Apply timing constraints without rebuilding saved Director prompts."""
    lines = prompt.splitlines()
    # Remove only our own previously inserted dance rule, so disabling the option
    # also works on restored prompts without discarding manual story edits.
    lines = [line for line in lines if line.strip() not in (_DANCE_ACTION_RULE, _SHORT_CLIP_RULE)]
    if shot.frames < 141:
        shot.internal_cuts = []
        # FrameVision's generated internal cut blocks occupy one line each.
        lines = [line for line in lines if not re.match(r"^\s*\[Shot\s+(?:[2-9]|[1-9]\d+)\]", line, re.I)]
    rules = []
    if shot.frames < 141 and _SHORT_CLIP_RULE not in "\n".join(lines):
        rules.append(_SHORT_CLIP_RULE)
    if project.instrumental_dance_action and not _clean_whisper_lyric_text(shot.lyrics):
        rules.append(_DANCE_ACTION_RULE)
    if rules:
        pos = next((i + 1 for i, line in enumerate(lines) if line.strip().lower() in ("detailed_description:", "[scene description]")), len(lines))
        lines[pos:pos] = rules
    return "\n".join(lines)


_DUPLICATE_CALLOUTS = (
    r"The visible characters? (?:is|are) <Subject \d+>(?:, <Subject \d+>)*; preserve (?:this character's identity and role|their identities and roles)\.",
    r"Place the character action inside <Subject \d+>(?:, <Subject \d+>)* as the referenced background/location; preserve the environment but do not create a second person from it\.",
    r"Use <Subject \d+>(?:, <Subject \d+>)* only as props/objects where relevant to the action\.",
    r"Apply <Subject \d+>(?:, <Subject \d+>)* only as visual style/mood guidance\.",
    r"Use <Picture \d+>(?:, <Picture \d+>)* for the specified composition/framing purpose\.",
)


def _apply_duplicate_avoidance(project, prompt):
    if not project.help_avoid_duplicates:
        return prompt
    lines = prompt.splitlines()
    for i, line in enumerate(lines):
        if re.match(r"^\s*\[Shot\s+\d+\]", line, re.I):
            for pattern in _DUPLICATE_CALLOUTS:
                line = re.sub(pattern + r"[ \t]*", "", line, flags=re.I)
            lines[i] = line
    return "\n".join(lines)


def build_default_prompt(project: MusicProject, shot: MusicShot) -> str:
    return build_h3_reference_prompt(project, shot, [] if _generation_reference_mode(project) else _selected_refs_for_shot(project, shot))


def _migrate_saved_creative_pool_prompt(project: MusicProject, shot: MusicShot, saved_prompt: str) -> str:
    """Repair stale Director prompts that embedded whole location/camera option pools.

    Director edits remain authoritative.  We therefore do not rebuild a saved prompt.
    Instead, only the exact Creative-brief pool text is replaced when that complete
    pool is still present in the saved prompt.  A manually edited/simplified location
    or camera instruction is left untouched.
    """
    prompt = str(saved_prompt or "")
    if not prompt:
        return prompt

    location_items = _creative_pool_items(project.locations_world, allow_commas=True)
    if len(location_items) > 1:
        selected_location, _ = _creative_pool_choice(project.locations_world, shot.index, allow_commas=True)
        raw_location = re.sub(r"\s+", " ", str(project.locations_world or "").strip())
        # The old broken parser stripped terminal spaces/periods before the builder
        # re-added sentence punctuation, so accept both the raw form and that form.
        location_candidates = [raw_location, raw_location.strip(" .")]
        for candidate in sorted({x for x in location_candidates if x}, key=len, reverse=True):
            if candidate in prompt:
                prompt = prompt.replace(candidate, selected_location, 1)
                break

    camera_items = _creative_pool_items(project.camera_choreography, allow_commas=True)
    if len(camera_items) > 1:
        selected_camera, _ = _creative_pool_choice(project.camera_choreography, shot.index, allow_commas=True)
        raw_camera = re.sub(r"\s+", " ", str(project.camera_choreography or "").strip())
        camera_candidates = [raw_camera, raw_camera.strip(" .")]
        for candidate in sorted({x for x in camera_candidates if x}, key=len, reverse=True):
            if candidate in prompt:
                prompt = prompt.replace(candidate, selected_camera, 1)
                break

    return prompt


def build_generation_prompt(project: MusicProject, shot: MusicShot, selected_refs: List[ReferenceAsset]) -> str:
    """Return the exact Director prompt for generation when one exists.

    The Director prompt editor is authoritative.  Rebuilding the prompt here from the
    project Idea/Story box used to silently discard manual Director edits on retry and
    recreate, which could re-introduce story text the user had explicitly removed.
    Only legacy/restored shots with no saved Director prompt are rebuilt automatically.
    """
    saved_prompt = (shot.prompt or "").strip()
    if saved_prompt:
        migrated_prompt = _apply_phase1_prompt_rules(project, shot, _migrate_saved_creative_pool_prompt(project, shot, saved_prompt))
        if migrated_prompt != saved_prompt:
            # Persist the repaired prompt so the Director view, retries, queue sidecar
            # and subsequent saves all agree on the exact prompt used for generation.
            shot.prompt = migrated_prompt
        return _apply_duplicate_avoidance(project, migrated_prompt)
    prompt = build_h3_reference_prompt(project, shot, selected_refs)
    shot.prompt = prompt
    return prompt



def _randomized_character_reference_names(project: MusicProject, shot: MusicShot, enabled: Sequence[ReferenceAsset]) -> List[str]:
    """Return a stable per-shot random Character subset.

    Normal random mode keeps the established one-or-two random picks.  Unlimited
    random mode treats the full Character pool as a shuffled deck: references are
    consumed across clips without repetition until every item has been used, then a
    new deterministic shuffled round begins.  The saved project seed makes rebuilds
    and retries reproduce the exact same assignment.
    """
    if not bool(getattr(project, "randomize_reference_characters", False)):
        return []
    chars = [r for r in enabled if _normalise_reference_kind(r.kind) == "Character" and r.name]
    if not chars:
        return []
    max_count = min(2, len(chars))
    try:
        base_seed = int(getattr(project, "reference_random_seed", -1))
    except Exception:
        base_seed = -1
    if base_seed < 0:
        base_seed = random.SystemRandom().randint(0, 2_147_483_647)
        try:
            project.reference_random_seed = int(base_seed)
        except Exception:
            pass

    try:
        shot_index = max(1, int(getattr(shot, "index", 1) or 1))
    except Exception:
        shot_index = 1

    # Existing random behavior for the normal <=9-reference mode.
    if not bool(getattr(project, "unlimited_random_references", False)):
        rng = random.Random(f"{base_seed}:{shot_index}:{len(chars)}")
        count = rng.randint(1, max_count)
        names = [r.name for r in chars]
        if count >= len(names):
            rng.shuffle(names)
            return names
        return list(rng.sample(names, count))

    names = [r.name for r in chars]

    # Determine how many cards all earlier clips consumed.  Counts are generated from
    # per-shot deterministic RNGs so requesting shot N never depends on call order.
    def count_for(index: int) -> int:
        if len(names) <= 1:
            return 1
        return random.Random(f"{base_seed}:count:{index}:{len(names)}").randint(1, 2)

    offset = sum(count_for(i) for i in range(1, shot_index))
    count = count_for(shot_index)

    # Build only the rounds needed for this shot.  Each round contains every ref once.
    needed = offset + count
    stream: List[str] = []
    round_no = 0
    while len(stream) < needed:
        deck = list(names)
        random.Random(f"{base_seed}:round:{round_no}:{len(names)}").shuffle(deck)
        stream.extend(deck)
        round_no += 1
    return stream[offset:offset + count]


def _randomized_single_reference_per_kind_names(project: MusicProject, shot: MusicShot, names: Sequence[str], enabled: Sequence[ReferenceAsset]) -> List[str]:
    """Pick one rotating/random reference for each represented role/type.

    This is active only when both reference randomization and the one-ref-per-type
    cap are enabled.  Each role gets its own deterministic shuffled deck, so a
    Background / Location pool cycles through every candidate before repeating.
    The saved reference_random_seed keeps rebuilds/retries reproducible.
    """
    ordered = []
    for name in names:
        if name and name not in ordered:
            ordered.append(name)
    if not (bool(getattr(project, "randomize_reference_characters", False)) and bool(getattr(project, "single_character_reference_per_clip", False))):
        return ordered

    kind_by_name = {r.name: _normalise_reference_kind(r.kind) for r in enabled if r.name}
    try:
        base_seed = int(getattr(project, "reference_random_seed", -1))
    except Exception:
        base_seed = -1
    if base_seed < 0:
        base_seed = random.SystemRandom().randint(0, 2_147_483_647)
        try:
            project.reference_random_seed = int(base_seed)
        except Exception:
            pass
    try:
        shot_index = max(1, int(getattr(shot, "index", 1) or 1))
    except Exception:
        shot_index = 1

    by_kind: Dict[str, List[str]] = {}
    kind_order: List[str] = []
    for name in ordered:
        kind = kind_by_name.get(name, "Other")
        if kind not in by_kind:
            by_kind[kind] = []
            kind_order.append(kind)
        if name not in by_kind[kind]:
            by_kind[kind].append(name)

    result: List[str] = []
    offset = shot_index - 1
    for kind in kind_order:
        candidates = by_kind[kind]
        if not candidates:
            continue
        if len(candidates) == 1:
            result.append(candidates[0])
            continue
        round_no, position = divmod(offset, len(candidates))
        deck = list(candidates)
        random.Random(f"{base_seed}:role:{kind}:round:{round_no}:{len(candidates)}").shuffle(deck)
        result.append(deck[position])
    return result


def _subject_key(path):
    return os.path.normcase(os.path.abspath(str(path)))


def _read_saved_subject_description(path):
    """None means no valid saved description; an empty string is a saved clear."""
    try:
        data = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
        if data.get("subject_description_asset", Path(path).name) != Path(path).name:
            return None
        value = data.get("subject_description")
        return value if isinstance(value, str) else None
    except (OSError, ValueError, AttributeError):
        return None


def _read_subject_description(path):
    return _read_saved_subject_description(path) or ""


def _save_subject_description(path, description):
    sidecar = Path(path).with_suffix(".json")
    data = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
    if not isinstance(data, dict):
        raise ValueError("Existing JSON is not an object; cannot safely update it.")
    owner = data.get("subject_description_asset")
    if owner and owner != Path(path).name:
        raise ValueError(f"This JSON description already belongs to {owner}.")
    data["subject_description_asset"] = Path(path).name
    data["subject_description"] = description
    tmp = sidecar.with_name(sidecar.name + ".subject.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, sidecar)


def _generation_subject_rows(project, mode, paths):
    if mode == "refpacks":
        try:
            from helpers.refpacks import expand, header
        except ModuleNotFoundError:
            from refpacks import expand, header
        return [(str(p), header(p)[0]["role"]) for p in expand(paths)]
    rows = []
    for path in paths:
        p = Path(path)
        with p.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if not 0 < size <= 16 * 1024 * 1024:
                raise ValueError(f"Invalid RefMod header: {path}")
            meta = json.loads(f.read(size)).get("__metadata__", {})
        raw = meta.get("refmod_meta") or meta.get("audio_refmod_meta")
        info = json.loads(raw) if raw else json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        rows.append((str(p), "Audio" if info.get("kind") == "audio" else "Character"))
    return rows


def _generation_description_lines(project, mode, paths):
    lines = []
    if mode == "refpacks":
        try:
            from helpers.refpacks import plan
        except ModuleNotFoundError:
            from refpacks import plan
        mapping, _, _ = plan(paths, "", False, False, 0, 0, 1)
        rows = [(str(path), f"<{label}>" if label.startswith("Subject ") else ", ".join(markers))
                for path, meta, entries, label, markers in mapping]
    else:
        counts = {"Subject": 0, "Audio": 0}
        rows = []
        for path, role in _generation_subject_rows(project, mode, paths):
            alias = "Subject" if role == "Character" else "Audio"
            counts[alias] += 1
            rows.append((path, f"<{alias} {counts[alias]}>"))
    for path, label in rows:
        desc = _read_subject_description(path)
        desc = re.sub(r"\s+", " ", desc).strip()
        if desc:
            lines.append(f"{label}: {desc}")
    return lines


def _insert_generation_descriptions(project, mode, paths, prompt):
    # Separate managed section so manual Director subject definitions remain untouched.
    prompt = re.sub(r"(?im)^\[SUBJECT DESCRIPTIONS\][ \t]*\n[\s\S]*?(?=^\[[^\n]+\][ \t]*$|\Z)", "", prompt)
    lines = _generation_description_lines(project, mode, paths)
    if not lines:
        return prompt
    return "[SUBJECT DESCRIPTIONS]\n" + "\n".join(lines) + "\n\n" + prompt


def _generation_reference_mode(project: MusicProject) -> str:
    if getattr(project, "use_generation_refpacks", False):
        return "refpacks"
    if getattr(project, "use_generation_refmods", False):
        return "refmods"
    return ""


def _generation_asset_paths(project, mode, paths):
    # Expand bundles before applying project-local selection so individual members
    # can be disabled or removed without changing the original bundle.
    if mode == "refpacks" and paths:
        try:
            from helpers.refpacks import expand
        except ModuleNotFoundError:
            from refpacks import expand
        paths = [str(p) for p in expand(paths)]
    excluded = set(project.generation_reference_disabled.get(mode, [])) | set(project.generation_reference_removed.get(mode, []))
    return [str(p) for p in paths if _subject_key(p) not in excluded]


def _randomized_generation_paths(project, shot, mode, paths):
    """Resolve a repeatable shuffled turn-taking deck per role, before slot numbering."""
    if project.fixed_cast_prompt_mode:
        groups = {}
        for path, role in _generation_subject_rows(project, mode, paths):
            groups.setdefault(role, []).append(path)
        locations = groups.get("Location", [])
        if locations:
            chosen = locations[(max(1, int(getattr(shot, "index", 1))) - 1) % len(locations)]
            return [p for p in paths if p not in locations or p == chosen]
        return paths
    if not getattr(project, "randomize_reference_characters", False):
        return paths
    seed = int(getattr(project, "reference_random_seed", -1))
    if seed < 0:
        seed = random.SystemRandom().randint(0, 2_147_483_647)
        project.reference_random_seed = seed
    index = max(1, int(getattr(shot, "index", 1)))
    single = bool(getattr(project, "single_character_reference_per_clip", False))
    groups = {}
    for path, role in _generation_subject_rows(project, mode, paths):
        groups.setdefault(role, []).append(path)
    chosen = set()
    for role, pool in groups.items():
        # Without the per-role cap, keep supporting locations, props, outfits and audio.
        if role != "Character" and not single:
            chosen.update(_subject_key(p) for p in pool)
            continue
        deck, round_no, picked = [], 0, []
        for number in range(1, index + 1):
            count = 1 if single or len(pool) == 1 else random.Random(f"{seed}:{mode}:{role}:count:{number}").randint(1, 2)
            picked = []
            while len(picked) < count:
                if not deck:
                    deck = list(pool)
                    random.Random(f"{seed}:{mode}:{role}:round:{round_no}").shuffle(deck)
                    round_no += 1
                # At a round boundary do not select the same asset twice in one shot.
                position = next(i for i, path in enumerate(deck) if path not in picked)
                picked.append(deck.pop(position))
        chosen.update(_subject_key(p) for p in picked)
    # Preserve the pool's submission order. The compiler rebuilds local Subject/Picture/Audio IDs.
    return [p for p in paths if _subject_key(p) in chosen]


def _selected_generation_assets(project: MusicProject, shot=None):
    mode = _generation_reference_mode(project)
    cfg = project.advanced_reference_settings
    if not mode:
        return mode, [], 0
    paths = [str(p) for p in (cfg.get(mode) or []) if str(p).strip()]
    if not paths:
        raise ValueError(f"Create/select {'RefPacks' if mode == 'refpacks' else 'RefMods'} using the Advanced references controls first.")
    paths = _generation_asset_paths(project, mode, paths)
    if not paths:
        raise ValueError("No enabled references in Music Clip Creator. Restore or enable references, or turn off the reference mode.")
    for path in paths:
        if not Path(path).is_file():
            raise ValueError(f"Selected reference is missing: {path}")
    paths = list(dict.fromkeys(paths))
    paths = _randomized_generation_paths(project, shot, mode, paths)
    if mode == "refpacks":
        try:
            from helpers.refpacks import plan
        except ModuleNotFoundError:
            from refpacks import plan
        _, _, counts = plan(paths, "", bool(cfg.get("refpack_auto_outfit", True)), False, 0, 0, 1)
        return mode, paths, counts["audio"]
    if len(paths) > 8:
        raise ValueError("Select no more than 8 RefMods.")
    voice_count = 0
    for path in paths:
        p = Path(path)
        if p.suffix.lower() != ".safetensors":
            raise ValueError(f"Invalid RefMod: {path}")
        with p.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if not 0 < size <= 16 * 1024 * 1024:
                raise ValueError(f"Invalid RefMod header: {path}")
            meta = json.loads(f.read(size)).get("__metadata__", {})
        raw = meta.get("refmod_meta") or meta.get("audio_refmod_meta")
        if raw:
            info = json.loads(raw)
        elif p.with_suffix(".json").is_file():
            info = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        else:
            raise ValueError(f"Missing RefMod metadata: {path}")
        if info.get("kind") not in ("image", "video", "audio"):
            raise ValueError(f"Unsupported RefMod kind: {path}")
        voice_count += int(info.get("kind") == "audio")
    if voice_count + 1 > 3:
        raise ValueError("At most two audio RefMods can accompany the locked song.")
    return mode, paths, voice_count


def _apply_generation_cast_direction(project, shot, prompt, mode, paths):
    """Bind this shot's selected cast to scene action using job-local subject IDs."""
    subjects, extras = [], []
    if mode == "refpacks":
        try:
            from helpers.refpacks import plan
        except ModuleNotFoundError:
            from refpacks import plan
        mapping, _, _ = plan(paths, "", False, False, 0, 0, 1)
        for path, meta, entries, label, markers in mapping:
            role = meta["role"]
            if role == "Character":
                subjects.append(f"<{label}>")
            elif role == "Location":
                extras.append(f"Stage the scene inside {label}; preserve its environment and layout.")
            elif role == "Motion":
                extras.append(f"Use {label} for the requested movement, not its original identity or background.")
            elif role == "Item":
                extras.append(f"Integrate {label} as a physical object when appropriate to the scene.")
    elif mode == "refmods":
        for path in paths:
            p = Path(path)
            with p.open("rb") as f:
                size = int.from_bytes(f.read(8), "little")
                meta = json.loads(f.read(size)).get("__metadata__", {})
            raw = meta.get("refmod_meta") or meta.get("audio_refmod_meta")
            info = json.loads(raw) if raw else json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
            if info.get("kind") in ("image", "video"):
                # The worker numbers visual mods independently of audio mods.
                name = re.sub(r"[<>\[\]\r\n]", " ", str(info.get("name") or p.stem)).strip()
                subjects.append(f"<Subject {len(subjects)+1}> ({name})")
    # Remove only our generated lines so rebuilding/queueing is idempotent.
    prompt = re.sub(r"(?im)^Cast direction(?: \(automatic\))?[ \t]*:[^\n]*\n?", "", prompt)
    header = re.search(r"(?im)^\[SCENE DESCRIPTION\][ \t]*$", prompt)
    if not header:
        return prompt
    end = re.search(r"(?m)^\[[^\n]+\][ \t]*$", prompt[header.end():])
    scene = prompt[header.end():header.end()+end.start()] if end else prompt[header.end():]
    lines = []
    if subjects and not re.search(r"(?i)<?\bSubject\s+\d+\b>?", scene):
        cast = ", ".join(subjects)
        action = "perform the requested dance action together" if (project.instrumental_dance_action and not _clean_whisper_lyric_text(shot.lyrics)) else "take part in the requested scene action in their appropriate roles"
        if len(subjects) == 1:
            action = "performs the requested dance action" if (project.instrumental_dance_action and not _clean_whisper_lyric_text(shot.lyrics)) else "takes part in the requested scene action"
            lines.append(f"{cast} is the featured character and {action}. Preserve this character's distinct identity and appearance; integrate the character into the described setting instead of reproducing character reference backgrounds.")
        else:
            lines.append(f"{cast} are all present in the same scene and {action}. Preserve each distinct identity and appearance; integrate them into the described setting instead of reproducing character reference backgrounds.")
        camera = re.search(r"(?im)^Camera choreography:\s*(.*)$", scene)
        if len(subjects)>1 and not (camera and re.search(r"(?i)\b(wide|establishing|aerial|overhead|group shot)\b", camera.group(1))):
            seed = f"{getattr(project, 'project_id', '')}:{getattr(shot, 'seed', -1)}:{shot.index}"
            focus = random.Random(seed).choice(subjects)
            lines.append(f"Give {focus} the main camera emphasis while the remaining cast continues the scene nearby; do not remove them from the setting. Respect the requested framing and camera movement.")
    lines.extend(extras)
    if lines:
        prompt = prompt[:header.end()] + "\nCast direction: " + " ".join(lines) + prompt[header.end():]
    return prompt


def _music_reference_payload(project: MusicProject, prompt: str, selected, shot=None):
    if _generation_reference_mode(project) and project.use_tela:
        raise ValueError("Tela supports ordinary image references only. Select Comfy for RefPacks/RefMods.")
    mode, paths, audio_offset = _selected_generation_assets(project, shot)
    if not mode:
        return prompt, [arg for ref in selected for arg in ("--ref-image", ref.path)]
    # FrameVision uses colon-delimited sections; compile into GrizzlyMax format.
    if re.search(r"(?i)<(?:Subject|Picture)\s+\d+>", prompt):
        raise ValueError("Existing image/subject IDs may refer to a different cast. Rebuild prompts before using advanced references.")
    prompt = re.sub(r"(?im)^subject_definitions:\s*$", "[SUBJECTS]", prompt)
    # The empty-image FrameVision builder defines the song, not visual subjects.
    prompt = re.sub(r"(?im)^\[SUBJECTS\][ \t]*\n([\s\S]*?)(?=^visual_text_policy:|^summary:|\Z)", lambda m: "[AUDIO AND PROJECT RULES]\n" + m.group(1), prompt)
    prompt = re.sub(r"(?im)^detailed_description:\s*$", "[SCENE DESCRIPTION]", prompt)
    prompt = re.sub(r"(?im)^(visual_text_policy|summary|retention_analysis|soundscape|audio_description):[ \t]*$", lambda m: "["+m.group(1).replace("_", " ").upper()+"]", prompt)
    # Old image-mode Director prompts must not silently address different people.
    # New pack/mod plans have empty image and subject sections by design.
    pattern = r"(?im)^\[(?:REFERENCE IMAGES|REFERENCES|SUBJECTS)\][ \t]*\n(.*?)(?=^\[[^\n]+\][ \t]*$|\Z)"
    pattern = pattern.replace("(.*?)", r"([\s\S]*?)")
    if any(m.group(1).strip() for m in re.finditer(pattern, prompt)):
        raise ValueError("This Director prompt contains existing reference definitions. Rebuild prompts for the selected reference mode, or remove the old reference/subject definitions manually.")
    prompt = re.sub(pattern, "", prompt).strip()
    if shot is not None:
        prompt = _apply_generation_cast_direction(project, shot, prompt, mode, paths)
    prompt = re.sub(r"(?im)^\[SUBJECT DESCRIPTIONS\][ \t]*\n[\s\S]*?(?=^\[[^\n]+\][ \t]*$|\Z)", "", prompt)
    # Music Creator's Audio 1 always means the locked song, even if packs/voice mods precede it.
    prompt = re.sub(r"(?i)<?\bAudio\s+1\b>?", f"<Audio {audio_offset + 1}>", prompt)
    cfg = project.advanced_reference_settings
    if mode == "refmods":
        args = [arg for path in paths for arg in ("--refmod", path)]
        if cfg.get("refmod_qwen_vision", False):
            args.append("--refmod-qwen-vision")
        return _insert_generation_descriptions(project, mode, paths, prompt).replace("[SUBJECT DESCRIPTIONS]", "[SUBJECTS]"), args
    try:
        from helpers.refpacks import plan
    except ModuleNotFoundError:
        from refpacks import plan
    # Keep Music Creator's style, scene and soundscape blocks intact rather than
    # nesting a complete structured prompt inside the compiler's scene block.
    _, compiled, _ = plan(paths, prompt, bool(cfg.get("refpack_auto_outfit", True)), False, 0, 0, 1)
    prefix, separator, body = compiled.partition("[SCENE DESCRIPTION]\n")
    if separator and re.search(r"(?im)^\[SCENE DESCRIPTION\]", body):
        compiled = prefix + body
    for line in _generation_description_lines(project, mode, paths):
        label, _, detail = line.partition(": ")
        # Keep the compiler's explicit picture-to-subject bindings, adding the
        # description to the same definition instead of defining subjects twice.
        if label.startswith("<Subject "):
            pattern = r"(?m)^" + re.escape(label) + r" is the character shown in [^\n]+$"
            compiled, found = re.subn(pattern, lambda m: m.group(0) + " " + detail, compiled, count=1)
            if found:
                continue
        compiled = compiled.replace("[SUBJECTS]\n", "[SUBJECTS]\n" + line + "\n", 1)
    # Already compiled and validated; prevent the worker compiling it a second time.
    plan(paths, compiled, False, True, 0, 0, 1)
    return compiled, [arg for path in paths for arg in ("--refpack", path)] + ["--refpack-raw"]




def auto_assign_references(project: MusicProject, shot: MusicShot) -> List[str]:
    """Conservative first-pass router with optional per-shot random character refs.

    Users can edit the assignment in the shot table. This avoids sending all nine references
    blindly while still giving the director useful defaults. When random character refs are
    enabled, one or two Character references are chosen per shot while non-character
    context (background/style plus explicitly named props/anchors) stays stable.
    """
    unlimited_pool = bool(getattr(project, "randomize_reference_characters", False) and getattr(project, "unlimited_random_references", False))
    source_refs = project.references if unlimited_pool else project.references[:9]
    enabled = [r for r in source_refs if r.enabled and Path(r.path).is_file()]
    randomize_chars = bool(getattr(project, "randomize_reference_characters", False))
    if project.fixed_cast_prompt_mode:
        backgrounds = [r.name for r in enabled if _normalise_reference_kind(r.kind) == "Background / Location"]
        others = [r.name for r in enabled if _normalise_reference_kind(r.kind) != "Background / Location"]
        chosen = list(dict.fromkeys(others))[:8 if backgrounds else 9]
        if backgrounds:
            chosen.append(backgrounds[(max(1, shot.index)-1) % len(backgrounds)])
        return list(dict.fromkeys(chosen))[:9]
    if randomize_chars and project.single_character_reference_per_clip:
        return _randomized_single_reference_per_kind_names(project, shot, [r.name for r in enabled], enabled)[:9]
    blob = " ".join((shot.prompt, shot.lyrics, project.characters_subjects, project.main_idea)).lower()
    chosen: List[str] = []
    for ref in enabled:
        if ref.name and ref.name.lower() in blob:
            kind = _normalise_reference_kind(ref.kind)
            if randomize_chars and kind == "Character":
                continue
            chosen.append(ref.name)
    # Background/location and style refs are normally project-wide context, so include
    # them even when the user did not repeat their names in every shot prompt.
    for ref in enabled:
        kind = _normalise_reference_kind(ref.kind)
        if kind in ("Background / Location", "Style / Mood") and ref.name not in chosen:
            chosen.append(ref.name)
    if randomize_chars:
        for name in _randomized_character_reference_names(project, shot, enabled):
            if name not in chosen:
                chosen.append(name)
    elif not any(_normalise_reference_kind(r.kind) == "Character" and r.name in chosen for r in enabled):
        # Non-random mode must still use the whole enabled character pool over the
        # course of a music video.  The old fallback always selected chars[:2],
        # which meant references 3..N could never reach MiniMax unless their names
        # were explicitly written into a shot prompt.  Use a stable round-robin
        # pair instead: shot 1 -> refs 1+2, shot 2 -> refs 3+4, shot 3 -> refs 5+1,
        # etc.  This keeps retries/rebuilds deterministic while giving every enabled
        # character a turn.  A single available character is simply reused.
        chars = [r.name for r in enabled if _normalise_reference_kind(r.kind) == "Character" and r.name]
        if chars:
            try:
                shot_index = max(1, int(getattr(shot, "index", 1) or 1))
            except Exception:
                shot_index = 1
            pair_count = min(2, len(chars))
            start = ((shot_index - 1) * pair_count) % len(chars)
            for offset in range(pair_count):
                name = chars[(start + offset) % len(chars)]
                if name not in chosen:
                    chosen.append(name)
    # Objects/props and picture/composition anchors remain opt-in by name/purpose so an
    # unrelated prop or storyboard image is not injected into every shot automatically.
    return chosen[:9]


def _append_optional_music_loras(cmd: List[str], project: MusicProject) -> None:
    """Append the two user-selectable LoRAs after the creator's existing Turbo/4-step LoRA."""
    slots = (
        ("Extra LoRA 1", str(getattr(project, "extra_lora1_path", "") or "").strip(), float(getattr(project, "extra_lora1_strength", 1.0))),
        ("Extra LoRA 2", str(getattr(project, "extra_lora2_path", "") or "").strip(), float(getattr(project, "extra_lora2_strength", 1.0))),
    )
    for label, path_text, strength in slots:
        if not path_text or strength == 0.0:
            continue
        path = Path(path_text)
        if not path.is_file():
            raise RuntimeError(f"{label} not found: {path_text}")
        cmd += ["--lora", str(path.resolve()), "--lora-strength", str(float(strength))]


# ----------------------------- worker threads ------------------------------


class FunctionWorker(QThread):
    progress = Signal(str)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs

    def run(self) -> None:
        try:
            result = self.fn(self.progress.emit, *self.args, **self.kwargs)
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


def _analysis_task(progress, audio_path: str, sensitivity: int) -> AnalysisResult:
    progress("Analyzing music energy and beat candidates...")
    result = analyze_music(audio_path, sensitivity)
    progress(f"Analysis complete: {len(result.beats)} beat candidates, {len(result.sections)} sections.")
    return result


def _whisper_cli_path() -> Optional[Path]:
    direct = WHISPER_DIR / "whisper-cli.exe"
    if direct.is_file():
        return direct
    if WHISPER_DIR.is_dir():
        for candidate in WHISPER_DIR.rglob("whisper-cli.exe"):
            if candidate.is_file():
                return candidate
    return None


def _whisper_cpp_ready() -> bool:
    return _whisper_cli_path() is not None and WHISPER_MODEL.is_file() and WHISPER_MODEL.stat().st_size > 100_000_000


def _download_with_resume(url: str, destination: Path, label: str, progress) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(1, 4):
        try:
            existing = part.stat().st_size if part.is_file() else 0
            headers = {"User-Agent": "MiniMax-H3-Music-Clip-Creator/1.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=45) as response:
                code = getattr(response, "status", 200)
                append = existing > 0 and code == 206
                if not append and existing:
                    existing = 0
                total_header = response.headers.get("Content-Length")
                total = (int(total_header) + existing) if total_header and append else (int(total_header) if total_header else 0)
                mode = "ab" if append else "wb"
                done = existing
                last_report = -1
                with open(part, mode) as f:
                    while True:
                        chunk = response.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if total:
                            pct = int(done * 100 / total)
                            if pct >= last_report + 5:
                                last_report = pct
                                progress(f"Downloading {label}: {pct}% ({done / (1024**2):.0f}/{total / (1024**2):.0f} MiB)")
                        elif done // (64 * 1024 * 1024) != (done - len(chunk)) // (64 * 1024 * 1024):
                            progress(f"Downloading {label}: {done / (1024**2):.0f} MiB")
            if not part.is_file() or part.stat().st_size < 1024:
                raise RuntimeError(f"Downloaded {label} is empty.")
            os.replace(str(part), str(destination))
            return destination
        except Exception as exc:
            if attempt >= 3:
                raise RuntimeError(f"Could not download {label}: {exc}") from exc
            progress(f"{label} download retry {attempt}/3...")
            time.sleep(1.0 * attempt)
    return destination


def _install_whisper_runtime(runtime_zip: Path) -> None:
    extract_dir = WHISPER_DIR / "_runtime_extract"
    if extract_dir.exists():
        shutil.rmtree(extract_dir, ignore_errors=True)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(runtime_zip, "r") as zf:
        zf.extractall(extract_dir)
    exe = next((x for x in extract_dir.rglob("whisper-cli.exe") if x.is_file()), None)
    if exe is None:
        raise RuntimeError("Downloaded whisper.cpp runtime does not contain whisper-cli.exe")
    # Current Windows releases dynamically link the DLLs beside whisper-cli.exe.
    # Flatten that runtime directory into presets/bin/whisper so the folder is portable.
    for item in exe.parent.iterdir():
        if item.is_file():
            shutil.copy2(item, WHISPER_DIR / item.name)
    shutil.rmtree(extract_dir, ignore_errors=True)
    runtime_zip.unlink(missing_ok=True)


def _download_whisper_cpp_task(progress) -> str:
    WHISPER_DIR.mkdir(parents=True, exist_ok=True)
    if _whisper_cpp_ready():
        return str(WHISPER_DIR)
    progress("Downloading standalone multilingual Whisper.cpp Small model and runtime...")
    # Runtime and model are independent, so download them simultaneously. The .part
    # files are retained on interruption and HTTP Range is used on the next attempt.
    jobs = []
    if _whisper_cli_path() is None:
        jobs.append((WHISPER_RUNTIME_URL, WHISPER_RUNTIME_ZIP, "Whisper.cpp runtime"))
    if not WHISPER_MODEL.is_file() or WHISPER_MODEL.stat().st_size < 100_000_000:
        jobs.append((WHISPER_MODEL_URL, WHISPER_MODEL, "Whisper Small multilingual model"))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(jobs))) as pool:
        futures = [pool.submit(_download_with_resume, url, dest, label, progress) for url, dest, label in jobs]
        for future in futures:
            future.result()
    if WHISPER_RUNTIME_ZIP.is_file():
        progress("Installing Whisper.cpp runtime...")
        _install_whisper_runtime(WHISPER_RUNTIME_ZIP)
    if not _whisper_cpp_ready():
        raise RuntimeError("Whisper.cpp installation validation failed. whisper-cli.exe or ggml-small.bin is missing.")
    progress("Whisper.cpp Small multilingual is ready.")
    return str(WHISPER_DIR)


def _parse_whisper_json_segments(data: Dict[str, Any]) -> List[LyricSegment]:
    lyrics: List[LyricSegment] = []
    for seg in data.get("transcription", []) if isinstance(data, dict) else []:
        if not isinstance(seg, dict):
            continue
        text = re.sub(r"\s+", " ", str(seg.get("text") or "")).strip()
        offsets = seg.get("offsets") if isinstance(seg.get("offsets"), dict) else {}
        try:
            start = float(offsets.get("from", 0)) / 1000.0
            end = float(offsets.get("to", 0)) / 1000.0
        except Exception:
            continue
        if text and end > start:
            lyrics.append(LyricSegment(start, end, text))
    return lyrics


# Whisper Small is intentionally used to keep the portable standalone install light.
# Its transcription is good enough for lyric-aware planning, but its raw segment cuts
# can occur in the middle of a sentence/lyric phrase.  The planner only needs *safe*
# phrase ends, so clean the segmentation before exposing it as MusicProject.lyrics.
_WHISPER_CONTINUATION_WORDS = {
    "a", "an", "and", "as", "at", "because", "but", "by", "for", "from", "if",
    "in", "into", "is", "it", "of", "on", "or", "so", "than", "that", "the",
    "then", "through", "to", "when", "where", "while", "with", "without", "yet",
    "i", "i'm", "i've", "i'll", "you", "you're", "we", "we're", "they", "they're",
    "my", "your", "our", "their", "this", "these", "those", "one", "two", "every",
}


_WHISPER_NON_LYRIC_EVENTS = {
    "music", "instrumental", "instrumental music", "intro", "outro", "silence",
    "silent", "noise", "background music", "applause", "clapping", "cheering",
    "laughter", "laughing", "singing", "vocalizing", "humming", "hum",
}


def _clean_whisper_lyric_text(text: str) -> str:
    """Return actual lyric words only; Whisper event markers such as [Music] are not lyrics."""
    value = re.sub(r"\s+", " ", text or "").strip()
    if not value:
        return ""

    # Remove leading/trailing bracketed event tags only when the tag is a known
    # non-lexical audio event. Preserve ordinary brackets that are part of real text.
    event_pattern = re.compile(r"^\s*[\[(]([^\]\)]+)[\])]")
    while True:
        match = event_pattern.match(value)
        if not match:
            break
        event = re.sub(r"[^a-z ]+", " ", match.group(1).lower())
        event = re.sub(r"\s+", " ", event).strip()
        if event not in _WHISPER_NON_LYRIC_EVENTS:
            break
        value = value[match.end():].strip(" -–—:;,.\t")

    # A segment consisting solely of a non-lyrical marker is intentionally empty.
    bare = re.sub(r"^[\[(]|[\])]$", "", value.strip()).strip().lower()
    bare = re.sub(r"[^a-z ]+", " ", bare)
    bare = re.sub(r"\s+", " ", bare).strip()
    if bare in _WHISPER_NON_LYRIC_EVENTS:
        return ""
    return value


def _whisper_phrase_cleanup(raw: Sequence[LyricSegment]) -> List[LyricSegment]:
    """Merge obviously broken Whisper.cpp Small segments into safer lyric phrases.

    This deliberately errs toward a slightly longer phrase: for music-video planning a
    late cut is preferable to a cut halfway through a sung phrase.  Strong punctuation
    or a real timestamp gap remains a boundary.  Very long merged phrases are capped so
    the director still receives useful edit anchors.
    """
    cleaned_raw: List[LyricSegment] = []
    for seg in raw:
        text = _clean_whisper_lyric_text(seg.text)
        if text:
            cleaned_raw.append(LyricSegment(float(seg.start), float(seg.end), text))
    if not cleaned_raw:
        return []

    result: List[LyricSegment] = []
    cur_start = float(cleaned_raw[0].start)
    cur_end = float(cleaned_raw[0].end)
    cur_text = cleaned_raw[0].text

    def last_word(text: str) -> str:
        words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9']+", text.lower())
        return words[-1] if words else ""

    def strong_end(text: str) -> bool:
        return bool(re.search(r"[.!?][\"')\]]*$", text.strip()))

    for nxt in cleaned_raw[1:]:
        nxt_text = nxt.text
        if not nxt_text:
            continue
        gap = max(0.0, float(nxt.start) - cur_end)
        merged_duration = float(nxt.end) - cur_start
        current_duration = cur_end - cur_start
        tail = last_word(cur_text)

        # A noticeable pause or strong sentence punctuation is a trustworthy phrase end.
        boundary_is_safe = gap >= 0.38 or strong_end(cur_text)

        # Small's most damaging cuts are contiguous fragments such as "down the" /
        # "page ...".  Always join those.  Also join short contiguous fragments because
        # Whisper's segment boundary is not a lyric boundary in that case.
        clearly_continues = (
            gap <= 0.20 and (
                tail in _WHISPER_CONTINUATION_WORDS
                or current_duration < 3.0
                or len(cur_text.split()) < 7
            )
        )

        # When punctuation is absent (common on sung material), allow contiguous chunks
        # to grow to a normal lyric-phrase size, but do not merge half a verse forever.
        phrase_needs_more_context = (
            gap <= 0.12
            and not boundary_is_safe
            and current_duration < 5.2
            and merged_duration <= 8.5
        )

        should_merge = clearly_continues or phrase_needs_more_context
        if should_merge and merged_duration <= 9.5:
            cur_text = (cur_text + " " + nxt_text).strip()
            cur_end = float(nxt.end)
            continue

        result.append(LyricSegment(round(cur_start, 3), round(cur_end, 3), cur_text))
        cur_start = float(nxt.start)
        cur_end = float(nxt.end)
        cur_text = nxt_text

    if cur_text:
        result.append(LyricSegment(round(cur_start, 3), round(cur_end, 3), cur_text))
    return result


def _whisper_task(progress, audio_path: str) -> List[LyricSegment]:
    cli = _whisper_cli_path()
    if cli is None or not WHISPER_MODEL.is_file():
        raise RuntimeError("Standalone Whisper.cpp is not installed. Use 'Download Whisper.cpp Small' on the Song Analysis tab first.")
    ffmpeg = ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found; it is required to prepare audio for Whisper.cpp.")
    progress("Preparing 16 kHz mono audio for Whisper.cpp...")
    payload_dir = OUTPUT_ROOT / "_temp"
    payload_dir.mkdir(parents=True, exist_ok=True)
    stamp = int(time.time() * 1000)
    wav_path = payload_dir / f"whisper_input_{stamp}.wav"
    result_prefix = payload_dir / f"whisper_result_{stamp}"
    result_json = result_prefix.with_suffix(".json")
    try:
        cp = subprocess.run(
            [ffmpeg, "-y", "-i", audio_path, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav_path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if cp.returncode != 0 or not wav_path.is_file():
            raise RuntimeError("Could not prepare audio for Whisper.cpp:\n" + (cp.stderr or cp.stdout or ""))
        threads = max(2, min(12, (os.cpu_count() or 8) // 2))
        progress(f"Transcribing with standalone Whisper.cpp Small multilingual ({threads} CPU threads, language auto-detect)...")
        cmd = [
            str(cli), "-m", str(WHISPER_MODEL), "-f", str(wav_path),
            "-l", "auto", "-t", str(threads), "-oj", "-of", str(result_prefix), "-np",
        ]
        cp = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
            cwd=str(cli.parent), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if cp.returncode != 0:
            raise RuntimeError("Whisper.cpp transcription failed:\n" + (cp.stderr or cp.stdout or ""))
        if not result_json.is_file():
            raise RuntimeError("Whisper.cpp completed but did not create its JSON result.")
        data = json.loads(_read_text_tolerant(result_json))
        raw_lyrics = _parse_whisper_json_segments(data)
        lyrics = _whisper_phrase_cleanup(raw_lyrics)
        language = ""
        try:
            language = str(data.get("result", {}).get("language") or "")
        except Exception:
            pass
        suffix = f" ({language})" if language else ""
        if len(lyrics) != len(raw_lyrics):
            progress(f"Whisper.cpp complete: {len(raw_lyrics)} raw segments -> {len(lyrics)} cleaned lyric phrases{suffix}.")
        else:
            progress(f"Whisper.cpp complete: {len(lyrics)} cleaned lyric phrases{suffix}.")
        return lyrics
    finally:
        # whisper.cpp may create sidecar files next to the requested JSON prefix.
        for cleanup in [wav_path, *payload_dir.glob(result_prefix.name + "*")]:
            try:
                cleanup.unlink(missing_ok=True)
            except Exception:
                pass
        try:
            if payload_dir.is_dir() and not any(payload_dir.iterdir()):
                payload_dir.rmdir()
        except Exception:
            pass

def _extract_audio_slice(audio: str, out_path: Path, start: float, duration: float) -> None:
    ffmpeg = ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-ss", f"{max(0.0, start):.6f}", "-i", audio,
        "-t", f"{max(0.10, duration):.6f}", "-vn", "-ac", "2", "-ar", "32000",
        "-c:a", "pcm_s16le", str(out_path),
    ]
    cp = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if cp.returncode != 0 or not out_path.is_file():
        raise RuntimeError("Could not create Ref2VA audio slice:\n" + (cp.stderr or cp.stdout or ""))


_GENERATION_CANCEL = threading.Event()
_ACTIVE_GENERATION_PROCESS = None
_ACTIVE_GENERATION_LOCK = threading.Lock()


def _terminate_generation_process_tree() -> None:
    global _ACTIVE_GENERATION_PROCESS
    with _ACTIVE_GENERATION_LOCK:
        proc = _ACTIVE_GENERATION_PROCESS
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            proc.terminate()
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass


def _recreate_output_path(raw_dir: Path, shot_index: int) -> Tuple[Path, bool]:
    """Return an output path that cannot collide with a clip already being reviewed.

    First generation keeps the stable shot_###.mp4 name. Any recreation/retry of an
    existing shot ALWAYS gets a new versioned filename. Do not probe by unlinking the
    existing clip: on Windows a player/review widget can acquire or reacquire a handle
    during the several-minute render, creating a race that only fails at final mux.
    """
    preferred = raw_dir / f"shot_{shot_index:03d}.mp4"
    if not preferred.exists():
        return preferred, False

    stamp = time.strftime("%Y%m%d_%H%M%S")
    candidate = raw_dir / f"shot_{shot_index:03d}_retry_{stamp}.mp4"
    serial = 2
    while candidate.exists():
        candidate = raw_dir / f"shot_{shot_index:03d}_retry_{stamp}_{serial}.mp4"
        serial += 1
    return candidate, True


def _music_tela_backend():
    # Use FrameVision's existing native backend, including its model/quant validation.
    path = ROOT / "runtime" / "fv_tela" / "backend.py"
    if not path.is_file():
        raise RuntimeError("FrameVision Tela backend missing: " + str(path))
    spec = importlib.util.spec_from_file_location("fv_music_native_tela", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load FrameVision Tela backend.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tela_snapshot(project):
    backend = _music_tela_backend()
    saved = dict(project.tela_settings_snapshot or {})
    settings = {**backend.DEFAULT, **saved}
    # Music project controls are authoritative, including for old snapshots.
    settings.update(steps=int(project.steps), cfg=float(project.cfg),
                    shift=f"{float(project.shift):g}/{float(project.audio_shift):g}")
    if not saved.get("ref_checkpoint") or not Path(saved["ref_checkpoint"]).is_file():
        if not saved.get("music_local_controls") or not saved.get("ref_checkpoint"):
            settings["ref_checkpoint"] = backend.native_checkpoint("Ref2VA")
    settings["scheduler"] = saved.get("scheduler", "Native") if saved.get("music_local_controls") else "Native"
    settings["sampler"] = "euler"
    settings["ref_lora"] = str(project.turbo_lora_path or "").strip()
    settings["lora_strength"] = float(project.turbo_lora_strength)
    if not settings["ref_lora"] and saved.get("auto_pika", True):
        candidates = []
        for folder in (LORA_MODELS_DIR, ROOT / "models/tela/models/loras", ROOT / "models/tela/models/lora"):
            if folder.is_dir():
                candidates.extend(x for x in folder.rglob("*.safetensors") if "pika" in x.name.lower() and "ref" in x.name.lower())
        if candidates:
            settings["ref_lora"] = str(sorted(candidates, key=lambda x: str(x).lower())[0].resolve())
        else:
            raise ValueError("Pika Ref2VA LoRA not found. Browse to it under Turbo / speed LoRA, or disable Auto Pika to render without it.")
    settings["extra_loras"] = []
    for path, weight in ((project.extra_lora1_path, project.extra_lora1_strength), (project.extra_lora2_path, project.extra_lora2_strength)):
        if path and float(weight):
            settings["extra_loras"].append((path, float(weight)))
    settings["extra_loras"].extend(_music_additional_loras(project))
    return settings


def _music_additional_loras(project):
    result = []
    for line in project.additional_loras.splitlines():
        if not line.strip():
            continue
        path, sep, strength = line.rpartition("|")
        if not sep:
            path, strength = line, "1"
        path = Path(path.strip().strip('"')).expanduser()
        weight = float(strength.strip())
        if not math.isfinite(weight) or not -10 <= weight <= 10:
            raise ValueError("Invalid LoRA strength: " + line)
        if weight == 0:
            continue
        if not path.is_file():
            raise ValueError("Missing additional LoRA: " + str(path))
        result.append((str(path.resolve()), weight))
    return result


def _append_music_engine_options(args, project):
    for key in ("sampler", "scheduler"):
        value = getattr(project, key).strip()
        if value and value != "Default":
            args += ["--" + key, value]
    for key, flag in (("text_encoder_model", "--text-encoder"), ("video_vae_model", "--video-vae"), ("audio_vae_model", "--audio-vae")):
        value = getattr(project, key).strip()
        if value:
            path = Path(value)
            if not path.is_file():
                raise RuntimeError("Selected model missing: " + value)
            args += [flag, str(path.resolve())]
    if project.sol_attention:
        args += ["--sol-attention"]
    if project.sla_attention:
        args += ["--sla-attention"]
    if project.spectrum:
        args += ["--spectrum"]


def _append_more_music_loras(args, project):
    for path, weight in _music_additional_loras(project):
        args += ["--lora", path, "--lora-strength", str(weight)]


def _music_explicit_checkpoint(project):
    if project.ref2va_model.strip() and not project.use_hybrid_model:
        path = Path(project.ref2va_model)
        if not path.is_file():
            raise RuntimeError("Selected Ref2VA checkpoint missing: " + str(path))
        return path.resolve()
    return None


def _music_tela_command(project, shot, width, height, prompt, selected, audio_chunk, out_path):
    backend = _music_tela_backend()
    settings = _tela_snapshot(project)
    if (shot.frames - 5) % 17 or width % 32 or height % 32:
        raise ValueError("Tela requires 17k+5 frames and dimensions divisible by 32.")
    refs = [str(Path(ref.path).resolve()) for ref in selected]
    audio = str(Path(audio_chunk).resolve())
    # The source song is Audio 1, both a Ref2VA reference and the target audio.
    # Keep one native render per music shot, with no overlapping temporal windows.
    settings.update(mode="Ref2VA", prompt=prompt, width=width, height=height,
                    frames=shot.frames, seed=shot.seed, references=refs + [audio],
                    reference_sizes={}, audio=audio, window=0, overlap=0,
                    output=str(out_path.parent), output_file=str(out_path))
    settings["extra_loras"] = list(settings.get("extra_loras") or [])
    cmd, actual_out, seed = backend.command(settings)
    if Path(actual_out).resolve() != out_path.resolve() or int(seed) != int(shot.seed):
        raise RuntimeError("Tela command output/seed mismatch.")
    if cmd.count("--ref") != len(refs) + 1:
        raise RuntimeError("Tela reference count mismatch.")
    env = backend.env(settings)
    ff = ffmpeg_path(); fp = ffprobe_path()
    if not ff or not fp:
        raise RuntimeError("FFmpeg and FFprobe required for Tela music generation.")
    env["PATH"] = os.pathsep.join([str(Path(ff).resolve().parent), str(Path(fp).resolve().parent), env.get("PATH", "")])
    env["TELA_OUTPUT_DIR"] = str(out_path.parent)
    return cmd, env, int(settings.get("steps", backend.DEFAULT["steps"]))


def _generation_task(progress, project: MusicProject, shot_indices: List[int]) -> List[Dict[str, Any]]:
    global _ACTIVE_GENERATION_PROCESS
    _GENERATION_CANCEL.clear()
    if project.use_tela:
        _tela_snapshot(project)
    if not project.use_tela and not MINIMAX_PY.is_file():
        raise RuntimeError(f"MiniMax environment Python not found. Checked: {MINIMAX_ENV / 'python.exe'} and {MINIMAX_ENV / 'Scripts' / 'python.exe'}")
    if not project.use_tela and not GENERATE_REF.is_file():
        raise RuntimeError("MiniMax Ref2VA launcher not found: helpers/generate_ref.py")
    if not Path(project.audio_path).is_file():
        raise RuntimeError("The project song file is missing.")

    out_dir = Path(project.output_dir or OUTPUT_ROOT / _safe_stem(project.audio_path)).resolve()
    raw_dir = out_dir / "raw_clips"
    audio_dir = out_dir / "audio_chunks"
    logs_dir = ROOT / "logs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    width, height = RESOLUTION_PRESETS[project.resolution][project.aspect]
    refs_by_name = {r.name: r for r in project.references if r.enabled and Path(r.path).is_file()}
    hybrid_checkpoint: Optional[Path] = None
    if not project.use_tela and project.use_hybrid_model:
        hybrid = Path(str(project.hybrid_model_path or "").strip())
        if hybrid.is_file():
            hybrid_checkpoint = hybrid.resolve()
        else:
            hybrid_checkpoint = _find_music_hybrid_checkpoint()
            if hybrid_checkpoint is not None:
                progress(f"Music clip: saved hybrid path unavailable; using detected hybrid {hybrid_checkpoint.name}")
            else:
                progress(f"__MINIMAX_HYBRID_FALLBACK__|{hybrid}")
    elif not project.use_tela:
        # New SparseRef/hybrid checkpoints are valid Ref2VA music backends even though
        # the legacy Ref2VA filename validator does not recognize them. Prefer one when present.
        hybrid_checkpoint = _find_music_hybrid_checkpoint()
        if hybrid_checkpoint is not None:
            progress(f"Music clip: using detected hybrid Ref2VA checkpoint {hybrid_checkpoint.name}")
    if not project.use_tela:
        hybrid_checkpoint = _music_explicit_checkpoint(project) or hybrid_checkpoint
    results: List[Dict[str, Any]] = []
    targets = [s for s in project.shots if s.index in shot_indices]
    for pos, shot in enumerate(targets, start=1):
        if _GENERATION_CANCEL.is_set():
            progress("Generation stopped. Completed clips were kept.")
            break
        progress(f"Generating shot {shot.index} ({pos}/{len(targets)})...")
        audio_chunk = audio_dir / f"shot_{shot.index:03d}.wav"
        _extract_audio_slice(project.audio_path, audio_chunk, shot.generation_start, shot.frames / FPS)
        out_path, used_retry_name = _recreate_output_path(raw_dir, shot.index)
        if used_retry_name:
            progress(f"Shot {shot.index}: recreation uses a new output file {out_path.name}; the existing clip is left untouched.")
        shot.output_path = str(out_path)
        selected_names = [n for n in shot.reference_names if n in refs_by_name]
        if not selected_names:
            # Older/restored projects can have an empty shot assignment even though valid
            # project references exist. Re-run the same conservative router at generation
            # time so a selected project character image is never silently dropped.
            selected_names = [n for n in auto_assign_references(project, shot) if n in refs_by_name]
        if not selected_names and refs_by_name:
            # Last-resort safety: Ref2VA music shots should not silently ignore all images.
            selected_names = [next(iter(refs_by_name))]
        selected = [refs_by_name[n] for n in selected_names[:9]]
        selected, ref_cleanup_notes = ([], []) if _generation_reference_mode(project) else _prepare_music_generation_references(project, selected, out_dir)
        for note in ref_cleanup_notes:
            progress(f"Shot {shot.index}: {note}")
        if _generation_reference_mode(project):
            selected = []
        generation_prompt = build_generation_prompt(project, shot, selected)
        generation_prompt, reference_args = _music_reference_payload(project, generation_prompt, selected, shot)
        shot.generation_prompt = generation_prompt
        (raw_dir / f"shot_{shot.index:03d}_prompt.txt").write_text(generation_prompt, encoding="utf-8")
        _persist_project_manifest(project, snapshot_assets=False)
        launch_env = os.environ.copy()
        launch_cwd = ROOT
        if project.use_tela:
            cmd, launch_env, _ = _music_tela_command(project, shot, width, height, generation_prompt, selected, audio_chunk, out_path)
            launch_cwd = Path(cmd[0]).parent
        else:
            cmd = [
                str(MINIMAX_PY), "-u", str(GENERATE_REF),
                "--prompt", generation_prompt,
                "--width", str(width), "--height", str(height),
                "--frames", str(shot.frames), "--steps", str(project.steps),
                "--cfg", str(project.cfg), "--seed", str(shot.seed),
                "--shift", str(project.shift), "--audio-shift", str(project.audio_shift),
                "--ref-image-size", project.ref_image_size,
                "--ref-audio", str(audio_chunk),
                "--lock-source-audio-index", "1",
                "--output", str(out_path),
            ]
            if hybrid_checkpoint is not None:
                cmd += ["--ref2va-checkpoint", str(hybrid_checkpoint)]
            if project.vram_manager_enabled:
                cmd += ["--vram-manager-auto" if project.vram_auto_bypass else "--vram-manager"]
                cmd += [
                    "--vram-residency-engine", str(project.vram_residency_engine or "static"),
                    "--vram-runtime-free-gb", str(float(project.vram_runtime_free_gb)),
                    "--vram-text-headroom-gb", str(float(project.vram_text_headroom_gb)),
                    "--vram-diffusion-headroom-gb", str(float(project.vram_diffusion_headroom_gb)),
                    "--vram-offload-chunk-mb", str(int(project.vram_offload_chunk_mb)),
                    "--vram-max-resident-weights-gb", str(float(project.vram_max_resident_weights_gb)),
                    "--vram-block-check-interval", str(int(project.vram_block_check_interval)),
                    "--vram-async-streams", str(int(project.vram_async_streams)),
                    "--vram-video-vae-reserve-gb", str(float(project.vram_video_vae_reserve_gb)),
                    "--vram-audio-vae-reserve-gb", str(float(project.vram_audio_vae_reserve_gb)),
                    "--vram-residency-target-free-gb", str(float(project.vram_residency_target_free_gb)),
                    "--vram-residency-warmup-blocks", str(int(project.vram_residency_warmup_blocks)),
                    "--vram-residency-refill-interval", str(int(project.vram_residency_refill_interval)),
                ]
                cmd += ["--vram-residency-fill" if project.vram_residency_fill else "--no-vram-residency-fill"]
            if project.sage_attention:
                cmd += ["--sage-attention"]
            _append_music_engine_options(cmd, project)
            turbo_lora = str(project.turbo_lora_path or "").strip()
            turbo_path = Path(turbo_lora) if turbo_lora else None
            if turbo_path is None or not turbo_path.is_file():
                detected_turbo = _find_music_turbo_lora()
                if detected_turbo is not None:
                    turbo_path = detected_turbo
                    project.turbo_lora_path = str(detected_turbo)
                    progress(f"Music clip: using detected Turbo LoRA {detected_turbo.name}")
                elif turbo_lora:
                    raise RuntimeError(f"Turbo LoRA not found: {turbo_lora}")
            if turbo_path is not None and turbo_path.is_file():
                cmd += ["--lora", str(turbo_path.resolve()), "--lora-strength", str(float(project.turbo_lora_strength))]
            _append_optional_music_loras(cmd, project)
            _append_more_music_loras(cmd, project)
            cmd += reference_args
        # Ref2VA only requires at least one reference. The song chunk already fills that requirement.
        out_path.with_suffix(".generation.json").write_text(json.dumps({"backend": "Tela" if project.use_tela else "Comfy", "command": cmd}, ensure_ascii=False, indent=2), encoding="utf-8")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        log_path = logs_dir / f"minimax_music_clip_{stamp}_shot{shot.index:03d}.log"
        original_seed = int(shot.seed)
        attempt_seed = original_seed
        success = False
        last_rc = None
        last_tail: List[str] = []
        cancelled_attempt = False

        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            log.write(f"MiniMax Music Clip Creator - {'Tela' if project.use_tela else 'Comfy'} Ref2VA shot log\n")
            log.write(f"Shot: {shot.index}\n")
            log.write(f"MiniMax Python: {MINIMAX_PY}\n")
            log.write(f"Working directory: {ROOT}\n")
            log.write(f"Audio chunk: {audio_chunk}\n")
            log.write(f"Output: {out_path}\n")
            log.flush()

            for attempt in (1, 2):
                if attempt == 2:
                    if _GENERATION_CANCEL.is_set():
                        cancelled_attempt = True
                        break
                    attempt_seed = random.SystemRandom().randint(0, 2_147_483_647)
                    shot.seed = int(attempt_seed)
                    try:
                        out_path.unlink(missing_ok=True)
                    except Exception:
                        pass
                    # Replace the existing CLI seed without rebuilding the complete command.
                    try:
                        seed_pos = cmd.index("--seed") + 1
                        cmd[seed_pos] = str(attempt_seed)
                    except Exception:
                        pass
                    progress(f"Shot {shot.index}: first attempt failed; retrying once with random seed {attempt_seed}...")
                    log.write(f"\n===== AUTOMATIC RETRY 1/1 | new seed {attempt_seed} =====\n")

                if attempt == 2:
                    out_path.with_suffix(".generation.json").write_text(json.dumps({"backend": "Tela" if project.use_tela else "Comfy", "command": cmd}, ensure_ascii=False, indent=2), encoding="utf-8")
                log.write(f"Attempt {attempt}/2 seed: {attempt_seed}\n")
                log.write("Command: " + subprocess.list2cmdline(cmd) + "\n\n")
                log.flush()
                cp = subprocess.Popen(
                    cmd,
                    cwd=str(launch_cwd),
                    env=launch_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace",
                    bufsize=1,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                with _ACTIVE_GENERATION_LOCK:
                    _ACTIVE_GENERATION_PROCESS = cp
                tail: List[str] = []
                # MiniMax/Comfy's sampler reports progress with tqdm lines such as
                #   20%|##        | 1/5 [03:01<12:04, ...]
                # Those lines do not contain the literal word "step", so the old
                # filter silently discarded them and the GUI looked frozen during
                # long 768p sampling runs. Track the completed count and display the
                # step that is currently being worked on instead.
                sampler_last_displayed = None
                sampler_progress_re = re.compile(r"(?<!\d)(\d+)\s*/\s*(\d+)(?!\d)")
                assert cp.stdout is not None
                for line in cp.stdout:
                    if _GENERATION_CANCEL.is_set() and cp.poll() is None:
                        _terminate_generation_process_tree()
                    log.write(line)
                    log.flush()
                    text = line.rstrip()
                    if text:
                        tail.append(text)
                        tail = tail[-40:]
                        low = text.lower()
                        sampler_match = sampler_progress_re.search(text)
                        is_sampler_line = sampler_match is not None and (
                            "%|" in text or "it/s" in low or "s/it" in low
                        )
                        if is_sampler_line:
                            completed = int(sampler_match.group(1))
                            total = int(sampler_match.group(2))
                            if total > 0:
                                # tqdm prints 0/N before step 1 starts and N/N after
                                # the final step finishes. While between updates, the
                                # useful user-facing value is the next/current step.
                                if completed >= total:
                                    display_step = total
                                    label = f"Shot {shot.index}: Sampling step {display_step}/{total} complete..."
                                else:
                                    display_step = completed + 1
                                    label = f"Shot {shot.index}: Sampling step {display_step}/{total}..."
                                state = (display_step, total, completed >= total)
                                if state != sampler_last_displayed:
                                    sampler_last_displayed = state
                                    progress(label)
                        elif "step" in low or "saved" in low or "error" in low:
                            progress(f"Shot {shot.index}: {text}")
                rc = cp.wait()
                last_rc = rc
                last_tail = list(tail)
                log.write(f"\n[Music Clip] attempt {attempt}/2 exited with code {rc}; output_exists={out_path.is_file()}\n")
                log.flush()
                with _ACTIVE_GENERATION_LOCK:
                    if _ACTIVE_GENERATION_PROCESS is cp:
                        _ACTIVE_GENERATION_PROCESS = None

                if _GENERATION_CANCEL.is_set():
                    cancelled_attempt = True
                    break
                if rc == 0 and out_path.is_file() and out_path.stat().st_size > 0:
                    success = True
                    break

        if cancelled_attempt or _GENERATION_CANCEL.is_set():
            if out_path.is_file():
                shot.output_path = str(out_path)
                shot.status = "Generated"
                _persist_project_manifest(project, snapshot_assets=False)
                results.append({"index": shot.index, "ok": True, "output_path": str(out_path), "log_path": str(log_path)})
                progress(f"__MINIMAX_SHOT_DONE__|{shot.index}|{out_path}")
            else:
                results.append({"index": shot.index, "ok": False, "cancelled": True, "message": "Cancelled", "log_path": str(log_path)})
            progress("Generation stopped. Completed clips were kept.")
            break

        if not success:
            results.append({
                "index": shot.index,
                "ok": False,
                "message": ("\n".join(last_tail) or f"Exit code {last_rc}") + f"\n\nAutomatic retry with a new random seed also failed.\nLog: {log_path}",
                "log_path": str(log_path),
            })
            progress(f"__MINIMAX_SHOT_FAILED__|{shot.index}|{log_path}")
            continue

        shot.output_path = str(out_path)
        shot.status = "Generated"
        shot.seed = int(attempt_seed)
        _persist_project_manifest(project, snapshot_assets=False)
        results.append({"index": shot.index, "ok": True, "output_path": str(out_path), "log_path": str(log_path), "seed": int(attempt_seed), "retried": attempt_seed != original_seed})
        progress(f"__MINIMAX_SHOT_DONE__|{shot.index}|{out_path}")
    return results


def _probe_video_frame_count(path: str) -> int:
    """Return decoded video-frame count, or 0 when ffprobe cannot provide it."""
    probe = ffprobe_path()
    if not probe:
        return 0
    cp = subprocess.run(
        [probe, "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames", "-of", "default=nw=1:nk=1", path],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        return max(0, int((cp.stdout or "").strip()))
    except Exception:
        return 0


def _assembly_frame_plan(project: MusicProject) -> List[Tuple[Shot, int]]:
    """Build one authoritative 24-fps edit timeline for the whole song.

    The old assembler converted every floating-point shot duration independently.
    FFmpeg necessarily rounded each of those durations to whole frames, so a long
    edit could gain roughly one frame at many cuts.  The plan below quantizes the
    *shared absolute boundaries* once.  Adjacent shots therefore share the same
    boundary and rounding cannot accumulate across the song.
    """
    if not project.shots:
        return []
    ordered = list(project.shots)
    plan: List[Tuple[Shot, int]] = []
    previous_boundary = int(round(float(ordered[0].edit_start) * FPS))
    for pos, shot in enumerate(ordered):
        start_boundary = int(round(float(shot.edit_start) * FPS))
        # A MiniMax music plan is contiguous.  Reject a genuinely broken plan
        # instead of hiding a timeline gap/overlap during assembly.
        if pos and abs(start_boundary - previous_boundary) > 1:
            raise RuntimeError(
                f"Shot timeline is not contiguous at shot {shot.index}: "
                f"previous boundary={previous_boundary}, start={start_boundary} frames."
            )
        end_boundary = int(round(float(shot.edit_end) * FPS))
        target_frames = end_boundary - previous_boundary
        if target_frames <= 0:
            raise RuntimeError(
                f"Shot {shot.index} has an invalid edit range "
                f"({shot.edit_start:.6f} -> {shot.edit_end:.6f})."
            )
        plan.append((shot, target_frames))
        previous_boundary = end_boundary
    return plan


def _assembly_task(progress, project: MusicProject) -> str:
    ffmpeg = ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found.")
    if not project.shots:
        raise RuntimeError("No shot plan exists.")
    missing = [s.index for s in project.shots if not s.output_path or not Path(s.output_path).is_file()]
    if missing:
        raise RuntimeError("Missing generated clips for shots: " + ", ".join(map(str, missing)))

    # One frame plan for the complete song is the key sync invariant.  Do not
    # independently round shot.edit_duration values.
    frame_plan = _assembly_frame_plan(project)
    expected_total_frames = sum(frame_count for _shot, frame_count in frame_plan)

    out_dir = Path(project.output_dir or OUTPUT_ROOT / _safe_stem(project.audio_path)).resolve()
    temp_dir = out_dir / "_assembly"
    temp_dir.mkdir(parents=True, exist_ok=True)
    trimmed: List[Path] = []
    for i, (shot, target_frames) in enumerate(frame_plan, start=1):
        progress(
            f"Trimming shot {shot.index} ({i}/{len(frame_plan)}) - "
            f"{target_frames} frames @ {FPS} fps..."
        )
        target = temp_dir / f"trim_{shot.index:03d}.mp4"

        # Preserve the existing, already-tested MiniMax audio-context cut point
        # (shot.trim_in).  After that cut, reset timestamps, normalize to the
        # native 24-fps edit clock, and take an exact integer number of frames.
        # This removes the root cause of cumulative drift without changing clip
        # playback speed or retiming the completed music video.
        vf = (
            "tpad=stop_mode=clone:stop_duration=1.0,"
            f"trim=start={shot.trim_in:.6f},"
            "setpts=PTS-STARTPTS,"
            f"fps={FPS},"
            f"trim=start_frame=0:end_frame={target_frames},"
            "setpts=PTS-STARTPTS"
        )
        cmd = [
            ffmpeg, "-y", "-i", shot.output_path, "-an", "-vf", vf,
            "-r", str(FPS), "-fps_mode", "cfr",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(target),
        ]
        cp = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if cp.returncode != 0 or not target.is_file():
            raise RuntimeError(f"Could not trim shot {shot.index}:\n" + (cp.stderr or cp.stdout or ""))
        actual_frames = _probe_video_frame_count(str(target))
        if actual_frames and actual_frames != target_frames:
            raise RuntimeError(
                f"Shot {shot.index} trim produced {actual_frames} frames; "
                f"the timeline requires {target_frames}. Assembly stopped rather than hiding sync drift."
            )
        trimmed.append(target)

    concat_file = temp_dir / "concat.txt"
    concat_file.write_text(
        "\n".join("file '" + str(p).replace("'", "'\\''") + "'" for p in trimmed),
        encoding="utf-8",
    )
    video_only = temp_dir / "video_only.mp4"
    progress("Concatenating frame-locked shots...")

    # Match the robust LTX strategy: re-encode the stitch instead of packet-copying
    # dozens of independently encoded MP4 timelines.  Because every input is now
    # exact CFR 24 fps, this is normalization, not a speed/duration correction.
    cp = subprocess.run(
        [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
         "-an", "-r", str(FPS), "-fps_mode", "cfr",
         "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(video_only)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if cp.returncode != 0 or not video_only.is_file():
        raise RuntimeError("Could not concatenate clips:\n" + (cp.stderr or cp.stdout or ""))

    actual_total_frames = _probe_video_frame_count(str(video_only))
    if actual_total_frames and actual_total_frames != expected_total_frames:
        raise RuntimeError(
            f"Assembled timeline produced {actual_total_frames} frames; expected "
            f"{expected_total_frames}. Assembly stopped rather than stretching the video or masking drift."
        )

    expected_duration = expected_total_frames / float(FPS)
    progress(
        f"Timeline verified: {expected_total_frames} frames @ {FPS} fps "
        f"({expected_duration:.3f}s). Muxing the untouched master song..."
    )
    final = out_dir / f"{_safe_stem(project.title or project.audio_path)}_minimax_music_video.mp4"
    cmd = [
        ffmpeg, "-y", "-i", str(video_only), "-i", project.audio_path,
        "-map", "0:v:0", "-map", "1:a:0",
        *(["-vf", "scale=iw*2:ih*2:flags=lanczos", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p"] if project.use_lanczos_x2_upsampling else ["-c:v", "copy"]),
        "-c:a", "aac", "-b:a", "256k",
        str(final),
    ]
    cp = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if cp.returncode != 0 or not final.is_file():
        raise RuntimeError("Final mux failed:\n" + (cp.stderr or cp.stdout or ""))

    progress(f"Saved final music video: {final}")
    # The WAV chunks are permanent project assets now: they are required to reopen
    # an old job and regenerate only one shot without rebuilding the whole project.
    # Assembly scratch and queue handoff data remain disposable.
    for disposable in (temp_dir, out_dir / "_queue"):
        try:
            if disposable.is_dir():
                shutil.rmtree(disposable, ignore_errors=True)
        except Exception:
            pass
    _persist_project_manifest(project, snapshot_assets=False)
    return str(final)


# ---------------------------------- GUI ------------------------------------


class MiniMaxMusicClipWidget(QWidget):
    """Embeddable MiniMax Music Clip Creator widget."""

    # Optional integration signal used by hidden/assistant-launched instances.
    # Payload examples: {"type": "clip_done", "shot_index": 2, "path": "..."}.
    music_clip_event = Signal(object)

    def __init__(self, parent: Optional[QWidget] = None, queue_adapter=None):
        super().__init__(parent)
        self.queue_adapter = queue_adapter
        self.project = MusicProject(output_dir=str(OUTPUT_ROOT))
        self.project_path = ""
        self.worker: Optional[FunctionWorker] = None
        self._autosave_last_text = ""
        self._autosave_ready = False
        self._folder_history = {}
        try:
            data = json.loads(_read_text_tolerant(FOLDER_HISTORY_PATH))
            if isinstance(data, dict): self._folder_history = data
        except Exception:
            pass
        self._one_click_active = False
        self._assistant_emitted_clip_paths = set()
        self._hybrid_fallback_announced = False
        self._assistant_event_callback = None
        self._assistant_origin = "desktop_ui"
        self._assistant_remote_chat_id = ""
        self._assistant_run = False
        self._one_click_assemble_after_generation = False
        # Treat any handoff file that already existed before this visible widget
        # started as already consumed.  Only handoffs created/updated after startup
        # are eligible for live import.  This prevents stale assistant projects from
        # being resurrected on every FrameVision launch.
        try:
            self._assistant_handoff_mtime_ns = (
                ASSISTANT_HANDOFF_PATH.stat().st_mtime_ns
                if ASSISTANT_HANDOFF_PATH.is_file() else 0
            )
        except Exception:
            self._assistant_handoff_mtime_ns = 0
        self._assistant_output_monitor = QTimer(self)
        self._assistant_output_monitor.setInterval(1500)
        self._assistant_output_monitor.timeout.connect(self._assistant_poll_outputs)
        self._assistant_monitor_final_path = ""
        self._assistant_monitor_total = 0
        self._assistant_queue_assembly_when_ready = False
        self._assistant_assembly_queued = False
        self._assistant_handoff_timer = QTimer(self)
        self._assistant_handoff_timer.setInterval(1000)
        self._assistant_handoff_timer.timeout.connect(self._poll_assistant_handoff)
        self._assistant_handoff_timer.start()
        _cleanup_music_clip_temp_artifacts()
        self._build_ui()
        # Give every persistent control a stable identity. FrameVision also has a
        # generic widget-state restorer; unnamed child widgets can otherwise be
        # matched by construction/order after this helper gains or moves controls,
        # which can put one field's saved value into another field on startup.
        self._assign_persistence_object_names()
        # Restore the complete working session first. The older small settings file
        # remains only as a fallback for installs that do not have a session save yet.
        if not self._load_autosave():
            self._load_settings()
        # Do not silently restore direct generation from an older autosave.
        self.project.use_framevision_queue = True
        self._sync_ui_from_project()
        self._start_autosave()
        # The parent FrameVision window may run its generic restore only after this
        # embedded widget has finished constructing. Re-assert our authoritative
        # key-based project state after that pass, before the 1.5 s autosave can
        # accidentally persist values injected into the wrong controls.
        QTimer.singleShot(0, self._startup_reassert_project_state)
        QTimer.singleShot(250, self._finish_startup_restore)

    def _emit_music_clip_event(self, event_type: str, **payload) -> None:
        """Best-effort event bridge for assistant/hidden launches."""
        event = {"type": str(event_type or "status")}
        event.update(payload)
        callback = getattr(self, "_assistant_event_callback", None)
        if bool(getattr(self, "_assistant_run", False)):
            # Assistant jobs have exactly one reply target. Never broadcast to the
            # widget signal as a fallback: a Telegram-origin job must not leak into
            # FrameVision chat, and a FrameVision-chat job must not leak to Telegram.
            if callable(callback):
                try:
                    callback(event)
                except Exception:
                    pass
            return
        if callable(callback):
            try:
                callback(event)
                return
            except Exception:
                pass
        try:
            self.music_clip_event.emit(event)
        except Exception:
            pass

    def _assistant_start_output_monitor(self, final_path: str = "") -> None:
        """Monitor queued outputs even when this hidden widget is not the host queue UI."""
        self._assistant_monitor_final_path = str(final_path or "")
        self._assistant_monitor_total = len(self.project.shots)
        if not self._assistant_output_monitor.isActive():
            self._assistant_output_monitor.start()
        self._assistant_poll_outputs()

    def _assistant_poll_outputs(self) -> None:
        completed = 0
        for shot in list(self.project.shots or []):
            output = str(getattr(shot, "output_path", "") or "").strip()
            if not output or not Path(output).is_file():
                continue
            completed += 1
            try:
                norm_path = str(Path(output).resolve())
            except Exception:
                norm_path = output
            if norm_path not in self._assistant_emitted_clip_paths:
                self._assistant_emitted_clip_paths.add(norm_path)
                self._emit_music_clip_event("clip_done", shot_index=int(shot.index), path=norm_path, completed=completed, total=self._assistant_monitor_total)
        final = str(getattr(self, "_assistant_monitor_final_path", "") or "").strip()
        if final and Path(final).is_file():
            try:
                final = str(Path(final).resolve())
            except Exception:
                pass
            self._emit_music_clip_event("final_done", path=final)
            self._assistant_output_monitor.stop()
            return

        # For assistant runs do not put assembly into the queue ahead of unfinished
        # clip files.  Some FrameVision queue configurations do not guarantee that a
        # later assembly item will physically execute after every MiniMax child job.
        # Queue it only once the output monitor can see every planned clip on disk.
        if (
            bool(getattr(self, "_assistant_queue_assembly_when_ready", False))
            and not bool(getattr(self, "_assistant_assembly_queued", False))
            and self._assistant_monitor_total > 0
            and completed >= self._assistant_monitor_total
        ):
            self._assistant_assembly_queued = True
            self._assistant_queue_assembly_when_ready = False
            self._emit_music_clip_event("progress", message="All clips are ready. Queueing final music-video assembly now...")
            try:
                self._queue_assembly()
            except Exception as exc:
                self._assistant_assembly_queued = False
                self._emit_music_clip_event("failed", message=f"Could not queue final assembly: {exc}")

    def _notify_hybrid_fallback(self, missing_path: str = "") -> None:
        if self._hybrid_fallback_announced:
            return
        self._hybrid_fallback_announced = True
        message = (
            "Hybrid MiniMax checkpoint is unavailable; falling back to the normal Ref2VA checkpoint for this music clip run."
        )
        if missing_path:
            message += f" Missing: {missing_path}"
        self.status.setText(message)
        self._emit_music_clip_event("hybrid_fallback", message=message, missing_path=missing_path, fallback="ref2va")

    def _write_assistant_handoff(self) -> None:
        """Publish the assistant-run project so the visible MiniMax tab can adopt it."""
        if not bool(getattr(self, "_assistant_run", False)):
            return
        try:
            self._pull_ui()
            payload = {
                "version": 1,
                "updated_ns": time.time_ns(),
                "project_path": str(self.project_path or ""),
                "assistant_origin": str(getattr(self, "_assistant_origin", "desktop_ui") or "desktop_ui"),
                "assistant_remote_chat_id": str(getattr(self, "_assistant_remote_chat_id", "") or ""),
                "project": asdict(self.project),
            }
            ASSISTANT_HANDOFF_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = ASSISTANT_HANDOFF_PATH.with_suffix(ASSISTANT_HANDOFF_PATH.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(str(tmp), str(ASSISTANT_HANDOFF_PATH))
            try:
                self._assistant_handoff_mtime_ns = ASSISTANT_HANDOFF_PATH.stat().st_mtime_ns
            except Exception:
                pass
        except Exception:
            pass

    def _poll_assistant_handoff(self) -> None:
        """Visible widgets live-sync the latest assistant-created Music Clip project."""
        if bool(getattr(self, "_assistant_run", False)):
            return
        try:
            if not ASSISTANT_HANDOFF_PATH.is_file():
                return
            stat = ASSISTANT_HANDOFF_PATH.stat()
            if stat.st_mtime_ns <= int(getattr(self, "_assistant_handoff_mtime_ns", 0) or 0):
                return
            data = json.loads(_read_text_tolerant(ASSISTANT_HANDOFF_PATH))
            project_data = data.get("project") if isinstance(data, dict) else None
            if not isinstance(project_data, dict):
                return
            self.project = self._project_from_dict(project_data)
            self.project_path = str(data.get("project_path") or "")
            self._assistant_handoff_mtime_ns = stat.st_mtime_ns
            self._sync_ui_from_project()
            self._write_autosave(force=True)
            self.status.setText("Loaded the latest Music Clip project created by the assistant.")
        except Exception:
            pass

    def _assign_persistence_object_names(self) -> None:
        """Use stable names so host-level persistence never depends on widget order."""
        persistent = {
            "tabs": "minimax_music_tabs",
            "edit_audio": "minimax_music_audio_path",
            "edit_output": "minimax_music_output_dir",
            "edit_title": "minimax_music_project_title",
            "edit_idea": "minimax_music_main_idea",
            "edit_style": "minimax_music_style_theme",
            "edit_subjects": "minimax_music_reference_details",
            "edit_world": "minimax_music_locations_world",
            "edit_camera": "minimax_music_camera_choreography",
            "check_qwen_director": "minimax_music_qwen_director",
            "check_auto_fill_locations": "minimax_music_auto_fill_locations",
            "check_auto_fill_camera": "minimax_music_auto_fill_camera",
            "check_fixed_cast_prompt": "minimax_music_fixed_cast_prompt_mode",
            "check_help_avoid_duplicates": "minimax_music_help_avoid_duplicates",
            "check_single_character_ref": "minimax_music_single_character_reference_per_clip",
            "check_randomize_ref_characters": "minimax_music_randomize_ref_characters",
            "check_unlimited_random_refs": "minimax_music_unlimited_random_refs",
            "spin_sensitivity": "minimax_music_beat_sensitivity",
            "check_dance_timing": "minimax_music_dance_timing",
            "check_random_seed_per_clip": "minimax_music_random_seed_per_clip",
            "check_instrumental_dance_action": "minimax_music_instrumental_dance_action",
            "check_whisper_timing": "minimax_music_whisper_timing",
            "check_visible_lyric_subtitles": "minimax_music_visible_lyrics",
            "combo_resolution": "minimax_music_resolution",
            "combo_aspect": "minimax_music_aspect",
            "slider_frames": "minimax_music_max_frames",
            "spin_head": "minimax_music_head_padding",
            "spin_tail": "minimax_music_tail_padding",
            "spin_snap": "minimax_music_phrase_snap",
            "spin_steps": "minimax_music_steps",
            "check_tela": "minimax_music_use_tela",
            "combo_tela_scheduler": "minimax_music_combo_tela_scheduler",
            "edit_tela_knots": "minimax_music_edit_tela_knots",
            "check_tela_spark": "minimax_music_check_tela_spark",
            "combo_tela_cache": "minimax_music_combo_tela_cache",
            "check_tela_pika": "minimax_music_check_tela_pika",
            "edit_tela_checkpoint": "minimax_music_edit_tela_checkpoint",
            "check_tela_experimental": "minimax_music_check_tela_experimental",
            "advanced_mode": "minimax_music_advanced_mode",
            "advanced_paths": "minimax_music_advanced_paths",
            "advanced_auto_outfit": "minimax_music_advanced_auto_outfit",
            "advanced_qwen": "minimax_music_advanced_qwen",
            "refs_table": "minimax_music_refs_table",

            "combo_sampler": "minimax_music_sampler",
            "combo_scheduler": "minimax_music_scheduler",
            "check_sol": "minimax_music_sol_attention",
            "edit_additional_loras": "minimax_music_additional_loras",
            "edit_ref2va_model": "minimax_music_ref2va_model",
            "edit_text_encoder_model": "minimax_music_text_encoder_model",
            "edit_video_vae_model": "minimax_music_video_vae_model",
            "edit_audio_vae_model": "minimax_music_audio_vae_model",
            "spin_cfg": "minimax_music_cfg",
            "spin_shift": "minimax_music_shift",
            "spin_audio_shift": "minimax_music_audio_shift",
            "combo_ref_size": "minimax_music_ref_image_size",
            "edit_turbo_lora": "minimax_music_turbo_lora_path",
            "spin_turbo_lora": "minimax_music_turbo_lora_strength",
            "edit_extra_lora1": "minimax_music_extra_lora1_path",
            "spin_extra_lora1": "minimax_music_extra_lora1_strength",
            "edit_extra_lora2": "minimax_music_extra_lora2_path",
            "spin_extra_lora2": "minimax_music_extra_lora2_strength",
            "check_hybrid_model": "minimax_music_use_hybrid_model",
            "edit_hybrid_model": "minimax_music_hybrid_model_path",
            "check_vram_manager": "minimax_music_vram_manager",
            "check_vram_auto_bypass": "minimax_music_vram_auto_bypass",
            "check_sage": "minimax_music_sage_attention",
            "check_sla": "minimax_music_sla_attention",
            "check_spectrum": "minimax_music_spectrum",
            "check_lanczos_x2_upsampling": "minimax_music_lanczos_x2",
            "check_framevision_queue": "minimax_music_framevision_queue",
        }
        for attr, name in persistent.items():
            widget = getattr(self, attr, None)
            if widget is not None:
                try:
                    widget.setObjectName(name)
                except Exception:
                    pass

    def _startup_reassert_project_state(self) -> None:
        """Undo any late host-level positional restore before autosave reads UI."""
        try:
            self._sync_ui_from_project()
        except Exception:
            pass

    def _finish_startup_restore(self):
        self.project.use_framevision_queue = True
        self._startup_reassert_project_state()
        self._autosave_ready = True
        self._write_autosave(force=True)

    def _dialog_start(self, key, fallback=""):
        for value in (self._folder_history.get(key), fallback, str(ROOT)):
            if not value: continue
            path = Path(str(value)).expanduser()
            if path.is_file(): path = path.parent
            if path.is_dir(): return str(path)
        return str(ROOT)

    def _remember_dialog(self, key, selected, directory=False):
        if not selected: return
        path = Path(selected) if directory else Path(selected).parent
        if not path.is_dir(): return
        self._folder_history[key] = str(path)
        try:
            FOLDER_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = FOLDER_HISTORY_PATH.with_name(FOLDER_HISTORY_PATH.name + "." + uuid.uuid4().hex + ".tmp")
            tmp.write_text(json.dumps(self._folder_history, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, FOLDER_HISTORY_PATH)
        except OSError as exc:
            print(f"[music clip] Folder history save failed: {exc}", file=sys.stderr)

    def _pick_file(self, key, title, fallback, filters):
        result = QFileDialog.getOpenFileName(self, title, self._dialog_start(key, fallback), filters)
        self._remember_dialog(key, result[0])
        return result

    def _pick_files(self, key, title, fallback, filters):
        result = QFileDialog.getOpenFileNames(self, title, self._dialog_start(key, fallback), filters)
        if result[0]: self._remember_dialog(key, result[0][0])
        return result

    def _pick_directory(self, key, title, fallback):
        result = QFileDialog.getExistingDirectory(self, title, self._dialog_start(key, fallback))
        self._remember_dialog(key, result, directory=True)
        return result

    # ---- UI construction ----
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(6)
        self.tabs = QTabWidget(self)
        outer.addWidget(self.tabs, 1)

        self.page_project = QWidget(self)
        self.page_refs = QWidget(self)
        self.page_analysis = QWidget(self)
        self.page_director = QWidget(self)
        self.page_generate = QWidget(self)
        self.page_settings = QWidget(self)
        for page, title in (
            (self.page_project, "Project"),
            (self.page_refs, "References"),
            (self.page_analysis, "Song Analysis"),
            (self.page_director, "Director / Shot List"),
            (self.page_generate, "Generate & Review"),
            (self.page_settings, "Settings"),
        ):
            self.tabs.addTab(page, title)

        self._build_project_tab()
        self._build_refs_tab()
        self._build_analysis_tab()
        self._build_director_tab()
        self._build_generate_tab()
        self._build_settings_tab()
        self._build_global_action_bar(outer)

        # QTableWidget headers can fall back to the native Windows style even
        # when FrameVision has already themed the table viewport.  Apply a tiny
        # palette-derived fallback after Qt has polished the widgets so those
        # headers/corner cells track the host theme instead of turning white.
        QTimer.singleShot(0, self._apply_host_theme_fallbacks)

        footer = QHBoxLayout()
        self.progress = QProgressBar(self)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.status = QLabel("Ready.", self)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        footer.addWidget(self.progress, 1)
        footer.addWidget(self.status, 2)
        outer.addLayout(footer)

    @staticmethod
    def _css_color(color) -> str:
        """Return a Qt stylesheet-safe ARGB/RGB color string."""
        return color.name()

    def _apply_host_theme_fallbacks(self) -> None:
        """Keep native table chrome aligned with FrameVision's active theme.

        FrameVision styles the table viewport globally, but on some Windows Qt
        styles QHeaderView and the top-left corner button can still be painted by
        the native light theme.  We sample each table's *effective* palette after
        host styling and only style that native chrome.  No fixed MiniMax colors
        are used, so light/dark/custom FrameVision themes remain authoritative.
        """
        tables = [
            getattr(self, "refs_table", None),
            getattr(self, "lyrics_table", None),
            getattr(self, "shot_table", None),
            getattr(self, "review_table", None),
        ]
        for table in tables:
            if table is None:
                continue
            # The viewport is the best source when a host stylesheet targets
            # QAbstractItemView/QTableWidget rather than QApplication's palette.
            pal = table.viewport().palette()
            base = self._css_color(pal.color(QPalette.ColorRole.Base))
            text = self._css_color(pal.color(QPalette.ColorRole.Text))
            border = self._css_color(pal.color(QPalette.ColorRole.Mid))
            alt = self._css_color(pal.color(QPalette.ColorRole.AlternateBase))
            highlight = self._css_color(pal.color(QPalette.ColorRole.Highlight))
            highlighted_text = self._css_color(pal.color(QPalette.ColorRole.HighlightedText))
            qss = f"""
                QHeaderView {{ background: {base}; color: {text}; }}
                QHeaderView::section {{
                    background: {base}; color: {text}; border: 0px;
                    border-right: 1px solid {border};
                    border-bottom: 1px solid {border}; padding: 4px;
                }}
                QHeaderView::section:hover {{ background: {alt}; }}
                QHeaderView::section:checked {{ background: {highlight}; color: {highlighted_text}; }}
                QTableCornerButton::section {{
                    background: {base}; border: 0px;
                    border-right: 1px solid {border};
                    border-bottom: 1px solid {border};
                }}
            """
            table.horizontalHeader().setStyleSheet(qss)
            table.verticalHeader().setStyleSheet(qss)
            # Corner button belongs to QTableWidget rather than either header.
            # Append only this narrow fallback; existing host rules still style
            # the table body, selection, grid, scrollbars, etc.
            table.setStyleSheet(table.styleSheet() + f"""
                QTableWidget QTableCornerButton::section {{
                    background: {base}; border: 0px;
                    border-right: 1px solid {border};
                    border-bottom: 1px solid {border};
                }}
            """)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.StyleChange):
            # Theme switches can happen while FrameVision is running. Delay until
            # the host style has finished propagating to child viewports.
            QTimer.singleShot(0, self._apply_host_theme_fallbacks)

    def _build_global_action_bar(self, outer: QVBoxLayout) -> None:
        """Keep the primary music-clip actions visible on every tab."""
        bar = QHBoxLayout()
        bar.setSpacing(6)

        self.btn_create_video_clip = QPushButton("Create video clip", self)
        self.btn_create_video_clip.setToolTip(
            "One-click workflow: analyze the selected song, use Whisper lyric timing when enabled, "
            "build/direct the complete shot list, add all missing MiniMax clips to the FrameVision queue, "
            "then queue final trim and assembly."
        )
        self.btn_generate_selected = QPushButton("Generate selected shot", self)
        self.btn_generate_all = QPushButton("Generate all missing shots", self)
        self.btn_stop_generation = QPushButton("Stop generation", self)
        self.btn_stop_generation.setEnabled(False)
        self.btn_stop_generation.setToolTip(
            "Stops the current direct MiniMax clip. When FrameVision queue mode is active, "
            "cancel or requeue running jobs from FrameVision's main Queue tab."
        )
        self.btn_assemble = QPushButton("Assemble final music video", self)
        self.btn_open_output = QPushButton("Open output folder", self)

        for button in (
            self.btn_create_video_clip,
            self.btn_generate_selected,
            self.btn_generate_all,
            self.btn_stop_generation,
            self.btn_assemble,
            self.btn_open_output,
        ):
            bar.addWidget(button)
        bar.addStretch(1)
        outer.addLayout(bar)

        self.btn_create_video_clip.clicked.connect(self.create_video_clip)
        self.btn_generate_selected.clicked.connect(self._generate_selected)
        self.btn_generate_all.clicked.connect(self._generate_all)
        self.btn_stop_generation.clicked.connect(self._stop_generation)
        self.btn_assemble.clicked.connect(self._assemble)
        self.btn_open_output.clicked.connect(self._open_output_folder)

    def _scrollable_tab_body(self, page: QWidget) -> tuple[QVBoxLayout, QWidget, QVBoxLayout]:
        """Create a vertically scrollable tab body plus a fixed bottom area.

        The returned outer layout belongs to the tab page. Add normal content to
        body_layout and add action rows directly to outer after the scroll area so
        buttons stay visible at the bottom while only the content scrolls.
        """
        outer = QVBoxLayout(page)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)
        scroll = QScrollArea(page)
        scroll.setWidgetResizable(True)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        # Do not paint a private dark theme here.  This widget is embedded in
        # FrameVision, so the host application's global stylesheet/palette must
        # remain authoritative (and standalone mode should inherit Qt/app style).
        body = QWidget(scroll)
        body.setMinimumWidth(0)
        body.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(2, 2, 2, 2)
        body_layout.setSpacing(6)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)
        return outer, body, body_layout

    def _build_project_tab(self) -> None:
        outer, body, lay = self._scrollable_tab_body(self.page_project)
        audio_box = QGroupBox("Song", body)
        form = QFormLayout(audio_box)
        row = QHBoxLayout()
        self.edit_audio = QLineEdit(audio_box)
        self.btn_audio = QPushButton("Browse...", audio_box)
        row.addWidget(self.edit_audio, 1); row.addWidget(self.btn_audio)
        form.addRow("Master song:", row)
        self.label_duration = QLabel("Duration: not analyzed", audio_box)
        form.addRow("", self.label_duration)
        row2 = QHBoxLayout()
        self.edit_output = QLineEdit(audio_box)
        self.btn_output = QPushButton("Browse...", audio_box)
        row2.addWidget(self.edit_output, 1); row2.addWidget(self.btn_output)
        form.addRow("Project output:", row2)
        self.edit_title = QLineEdit(audio_box)
        form.addRow("Project title:", self.edit_title)
        lay.addWidget(audio_box)

        brief = QGroupBox("Creative brief", body)
        bf = QFormLayout(brief)
        self.edit_idea = QPlainTextEdit(brief); self.edit_idea.setMaximumHeight(90)
        self.edit_style = QLineEdit(brief)
        self.edit_subjects = QPlainTextEdit(brief); self.edit_subjects.setMaximumHeight(90)
        self.edit_world = QLineEdit(brief)
        self.edit_camera = QLineEdit(brief)
        self.check_qwen_director = QCheckBox("Let Qwen LLM do it", brief)
        self.check_qwen_director.setToolTip(
            "Use local Qwen4 from Planner or LLM Chat for story, scenes and choreography. "
            "Blank locations and camera moves are filled automatically. Supplied choices are locked "
            "unless their Auto Fill box is checked. Create a shot plan or rebuild prompts to apply.")
        self.check_auto_fill_locations = QCheckBox("Auto Fill locations with LLM", brief)
        self.check_auto_fill_camera = QCheckBox("Auto Fill camera / effects with LLM", brief)
        self.edit_subjects.setToolTip("Optional continuity details for named reference images. Example: Erica is the blue-haired woman in her reference, keeps that outfit, and is always the drummer when the drum kit is present. Leave blank when MiniMax may invent role, outfit or props.")
        self.edit_idea.setToolTip("The Music Director treats this as the creative authority for the complete song. A short idea is enough: the LLM expands it into music-driven clip actions instead of repeating the same sentence in every prompt.")
        self.edit_world.setToolTip("Optional location material. With Auto Fill OFF, these locations are distributed without inventing unrelated worlds. With Auto Fill ON, the LLM expands them into a coherent section-by-section location plan.")
        self.edit_camera.setToolTip("Optional camera/choreography material. With Auto Fill OFF, supplied ideas are distributed across clips. With Auto Fill ON, the LLM invents varied music-video camera positions, moves and effects for individual prompts while respecting your ideas.")
        self.check_auto_fill_locations.setToolTip("When enabled, the Planner-style Music Director creates a suitable primary location for each detected musical section. If you supplied locations, they remain mandatory creative ingredients and the LLM expands around them.")
        self.check_auto_fill_camera.setToolTip("When enabled, the Music Director creates varied camera positions, movements and music-video effects for individual clips, matched to the action and song energy. User-supplied camera ideas remain preferred ingredients.")
        bf.addRow("", self.check_qwen_director)
        bf.addRow("Main idea / story:", self.edit_idea)
        bf.addRow("Style / theme:", self.edit_style)
        bf.addRow("Ref image purpose details:", self.edit_subjects)
        bf.addRow("Locations / world:", self.edit_world)
        bf.addRow("", self.check_auto_fill_locations)
        bf.addRow("Camera choreography:", self.edit_camera)
        bf.addRow("", self.check_auto_fill_camera)
        lay.addWidget(brief)

        actions = QHBoxLayout()
        self.btn_new = QPushButton("New project", self.page_project)
        self.btn_open = QPushButton("Load project...", self.page_project)
        self.btn_open.setToolTip("Load a previously created MiniMax music job folder. Projects are saved automatically inside each job folder.")
        actions.addWidget(self.btn_new); actions.addWidget(self.btn_open); actions.addStretch(1)
        lay.addStretch(1)
        outer.addLayout(actions)

        self.btn_audio.clicked.connect(self._browse_audio)
        self.btn_output.clicked.connect(self._browse_output)
        self.btn_new.clicked.connect(self._new_project)
        self.btn_open.clicked.connect(self._open_project)

    def _build_refs_tab(self) -> None:
        outer, body, lay = self._scrollable_tab_body(self.page_refs)
        info = QLabel(
            "Project references are sent directly to MiniMax Ref2VA. Choose what each image is for: Character, Background / Location, Object / Prop, Style / Mood, or Picture / Composition anchor. "
            "MiniMax then receives the correct <Subject N> or <Picture N> relationship automatically. For Character refs, add a short identity/appearance description so multi-reference shots can keep the characters distinct. "
            "Each shot can use a different subset; up to 9 images can be passed to one Ref2VA job.",
            body,
        )
        info.setWordWrap(True); lay.addWidget(info)
        advanced = QGroupBox("Advanced references (Comfy only)", body)
        adv = QVBoxLayout(advanced)
        self.advanced_mode = QComboBox(advanced)
        self.advanced_mode.addItems(["Ordinary images", "RefPacks", "RefMods"])
        adv.addWidget(self.advanced_mode)
        self.advanced_paths = QPlainTextEdit(advanced)
        self.advanced_paths.setPlaceholderText("One enabled asset path per line. Ordinary images are kept separately.")
        self.advanced_paths.setMaximumHeight(110)
        adv.addWidget(self.advanced_paths)
        buttons = QHBoxLayout()
        for text, callback in (("Add packs/mods…", self._add_advanced_refs), ("Restore from Generation…", self._restore_advanced_refs), ("Validate", self._validate_advanced_refs)):
            button = QPushButton(text, advanced)
            button.clicked.connect(callback)
            buttons.addWidget(button)
        adv.addLayout(buttons)
        self.advanced_auto_outfit = QCheckBox("RefPack automatic outfit", advanced)
        self.advanced_auto_outfit.setChecked(True)
        self.advanced_qwen = QCheckBox("RefMod Qwen vision", advanced)
        adv.addWidget(self.advanced_auto_outfit)
        adv.addWidget(self.advanced_qwen)
        hint = QLabel("Choose Comfy, then rebuild prompts after changing reference mode or assets. Tela cannot consume packs/mods. Remove a path to exclude it from this project; original files are untouched.", advanced)
        hint.setWordWrap(True)
        adv.addWidget(hint)
        lay.addWidget(advanced)
        self.advanced_mode.currentIndexChanged.connect(self._advanced_mode_changed)
        self.check_fixed_cast_prompt = QCheckBox("Fixed cast", body)
        self.check_fixed_cast_prompt.setToolTip("Keep every enabled cast/prop/style reference, rotate one location per shot. Overrides automatic Director reference selection and randomization; rebuild prompts to apply.")
        lay.addWidget(self.check_fixed_cast_prompt)
        self.check_help_avoid_duplicates = QCheckBox("Help avoid duplicates", body)
        self.check_help_avoid_duplicates.setToolTip("Remove repeated generated reference callouts from shot descriptions while retaining subject definitions and lyric directions. Rebuild prompts after disabling.")
        lay.addWidget(self.check_help_avoid_duplicates)
        self.check_randomize_ref_characters = QCheckBox("Randomize reference characters per clip", body)
        self.check_randomize_ref_characters.setToolTip(
            "When enabled, automatic reference selection overrides the Director reference assignments. Each shot picks a random subset of enabled Character references. "
            "The shot uses either 1 or 2 character refs at a time (or fewer when fewer are available). "
            "When disabled, the existing Director assignments or fallback round-robin selection are retained. "
            "Backgrounds, style refs and other non-character references keep their normal behavior. Rebuild prompts or create a new plan to refresh assignments."
        )

        lay.addWidget(self.check_randomize_ref_characters)
        self.check_single_character_ref = QCheckBox("Use only 1 ref per role per clip", body)
        self.check_single_character_ref.setToolTip("With randomization enabled, cycle through one reference per role (Character, Location, Prop, Style, etc.). Overrides Director reference selection. Rebuild prompts to apply.")
        lay.addWidget(self.check_single_character_ref)
        self.check_fixed_cast_prompt.toggled.connect(self._update_unlimited_random_ref_controls)
        self.check_unlimited_random_refs = QCheckBox("Unlimited random refs", body)
        self.check_unlimited_random_refs.setToolTip(
            "Only available while random reference characters are enabled. Removes the 9-image project-pool limit, "
            "allows loading a whole folder, and cycles through the complete enabled Character pool without repeats "
            "before starting a newly shuffled round. Each individual MiniMax shot receives at most 9 images; normally 1 or 2 random Character refs, or one per role with the new option."
        )
        self.check_unlimited_random_refs.setVisible(False)
        lay.addWidget(self.check_unlimited_random_refs)
        self.check_randomize_ref_characters.toggled.connect(self._update_unlimited_random_ref_controls)
        self.check_unlimited_random_refs.toggled.connect(self._update_unlimited_random_ref_controls)
        self.check_remove_ref_backgrounds = QCheckBox("Remove backgrounds from Character and Object / Prop references", body)
        self.check_remove_ref_backgrounds.setChecked(True)
        self.check_remove_ref_backgrounds.setToolTip(
            "Default: on. Character and prop reference images are pre-cleaned before MiniMax Ref2VA generation. "
            "MODNet is preferred for people because it keeps the subject while dropping the source background. "
            "If MODNet is unavailable the helper falls back to BiRefNet. Background / Location and Style / Mood refs stay untouched."
        )
        lay.addWidget(self.check_remove_ref_backgrounds)
        self.refs_table = QTableWidget(0, 7, body)
        # Put the useful editable fields first. Long filenames/paths are supporting
        # metadata and must never consume the reference tab at the expense of role
        # and identity/purpose descriptions.
        self.refs_table.setHorizontalHeaderLabels(["Use", "Preview", "Reference role", "Character / image description", "Name", "Path", "Save"])
        _safe_table_header_call(self.refs_table, "horizontal", "setSectionResizeMode", 0, QHeaderView.ResizeToContents)
        _safe_table_header_call(self.refs_table, "horizontal", "setSectionResizeMode", 1, QHeaderView.Fixed)
        _safe_table_header_call(self.refs_table, "horizontal", "resizeSection", 1, 122)
        _safe_table_header_call(self.refs_table, "horizontal", "setSectionResizeMode", 2, QHeaderView.Fixed)
        _safe_table_header_call(self.refs_table, "horizontal", "resizeSection", 2, 190)
        _safe_table_header_call(self.refs_table, "horizontal", "setSectionResizeMode", 3, QHeaderView.Stretch)
        _safe_table_header_call(self.refs_table, "horizontal", "setSectionResizeMode", 4, QHeaderView.Fixed)
        _safe_table_header_call(self.refs_table, "horizontal", "resizeSection", 4, 180)
        _safe_table_header_call(self.refs_table, "horizontal", "setSectionResizeMode", 5, QHeaderView.Fixed)
        _safe_table_header_call(self.refs_table, "horizontal", "resizeSection", 5, 150)
        _safe_table_header_call(self.refs_table, "horizontal", "setSectionResizeMode", 6, QHeaderView.ResizeToContents)
        self.refs_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.refs_table.setWordWrap(True)
        self.refs_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.refs_table.setMinimumHeight(320)
        lay.addWidget(self.refs_table, 1)
        row = QHBoxLayout()
        self.btn_add_ref = QPushButton("Add reference image...", self.page_refs)
        self.btn_add_ref_folder = QPushButton("Add reference folder...", self.page_refs)
        self.btn_add_ref_folder.setToolTip("Add every supported image in a folder to the unlimited random Character reference pool.")
        self.btn_add_ref_folder.setVisible(False)
        self.btn_remove_ref = QPushButton("Remove selected", self.page_refs)
        row.addWidget(self.btn_add_ref); row.addWidget(self.btn_add_ref_folder); row.addWidget(self.btn_remove_ref)
        self.btn_select_all_refs = QPushButton("Select all", self.page_refs)
        self.btn_clear_refs = QPushButton("Clear list", self.page_refs)
        self.btn_restore_descriptions = QPushButton("Reload saved descriptions", self.page_refs)
        self.btn_select_all_refs.clicked.connect(self.refs_table.selectAll)
        self.btn_clear_refs.clicked.connect(self._clear_reference_list)
        self.btn_restore_descriptions.clicked.connect(self._reload_reference_descriptions)
        for button in (self.btn_select_all_refs, self.btn_clear_refs, self.btn_restore_descriptions):
            row.addWidget(button)
        row.addStretch(1)
        outer.addLayout(row)
        self.btn_add_ref.clicked.connect(self._add_reference)
        self.btn_add_ref_folder.clicked.connect(self._add_reference_folder)
        self.btn_remove_ref.clicked.connect(self._remove_reference)

    def _pull_advanced_refs(self):
        mode = ("", "refpacks", "refmods")[self.advanced_mode.currentIndex()]
        cfg = self.project.advanced_reference_settings
        previous = _generation_reference_mode(self.project)
        if previous:
            cfg[previous] = list(dict.fromkeys(x.strip() for x in self.advanced_paths.toPlainText().splitlines() if x.strip()))
        self.project.use_generation_refpacks = mode == "refpacks"
        self.project.use_generation_refmods = mode == "refmods"
        cfg["refpack_auto_outfit"] = self.advanced_auto_outfit.isChecked()
        cfg["refmod_qwen_vision"] = self.advanced_qwen.isChecked()

    def _sync_advanced_refs(self):
        mode = _generation_reference_mode(self.project)
        self.advanced_mode.blockSignals(True)
        self.advanced_mode.setCurrentIndex(("", "refpacks", "refmods").index(mode))
        self.advanced_mode.blockSignals(False)
        cfg = self.project.advanced_reference_settings
        self.advanced_paths.setPlainText("\n".join(cfg.get(mode, [])))
        self.advanced_paths.setEnabled(bool(mode))
        self.advanced_auto_outfit.setChecked(bool(cfg.get("refpack_auto_outfit", True)))
        self.advanced_qwen.setChecked(bool(cfg.get("refmod_qwen_vision", False)))

    def _advanced_mode_changed(self, *_):
        self._pull_advanced_refs()
        self._sync_advanced_refs()

    def _add_advanced_refs(self):
        self._pull_advanced_refs()
        mode = _generation_reference_mode(self.project)
        if not mode:
            QMessageBox.information(self, "Advanced references", "Select RefPacks or RefMods first.")
            return
        paths, _ = self._pick_files(mode, "Select advanced reference assets", str(ROOT / "models"), "All files (*)" if mode == "refpacks" else "RefMods (*.safetensors)")
        if paths:
            cfg = self.project.advanced_reference_settings
            cfg[mode] = list(dict.fromkeys(cfg.get(mode, []) + paths))
            self._sync_advanced_refs()
            self._write_autosave()

    def _restore_advanced_refs(self):
        self._pull_advanced_refs()
        mode = _generation_reference_mode(self.project)
        if not mode:
            QMessageBox.information(self, "Advanced references", "Select RefPacks or RefMods first.")
            return
        default = ROOT / "presets" / "setsave" / "minimax_h3_gui_last.json"
        path, _ = self._pick_file("generation_settings", "Select Generation settings JSON", str(default), "JSON (*.json)")
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            paths = data.get(mode)
            if not isinstance(paths, list) or not paths or not all(isinstance(p, str) for p in paths):
                raise ValueError("No valid " + mode + " path list in this settings file.")
            cfg = self.project.advanced_reference_settings
            cfg[mode] = list(dict.fromkeys(paths))
            for key in ("refpack_auto_outfit", "refmod_qwen_vision"):
                if key in data: cfg[key] = bool(data[key])
            self.project.generation_reference_disabled.pop(mode, None)
            self.project.generation_reference_removed.pop(mode, None)
            self._sync_advanced_refs()
            self._write_autosave()
        except Exception as exc:
            QMessageBox.warning(self, "Restore advanced references", str(exc))

    def _validate_advanced_refs(self):
        self._pull_ui()
        try:
            if not _generation_reference_mode(self.project):
                raise ValueError("Select RefPacks or RefMods first.")
            if self.project.use_tela:
                raise ValueError("Select Comfy for advanced references.")
            shots = self.project.shots or [None]
            for shot in shots:
                mode, paths, count = _selected_generation_assets(self.project, shot)
                if shot is not None:
                    _music_reference_payload(self.project, build_generation_prompt(self.project, shot, []), [], shot)
            QMessageBox.information(self, "Advanced references", f"Validated {len(shots)} selection(s). Last selection: {len(paths)} assets, {count} additional audio references.")
        except Exception as exc:
            QMessageBox.warning(self, "Advanced reference validation", str(exc))

    def _build_analysis_tab(self) -> None:
        outer, body, lay = self._scrollable_tab_body(self.page_analysis)
        box = QGroupBox("Analysis", body)
        form = QFormLayout(box)
        self.spin_sensitivity = QSpinBox(box); self.spin_sensitivity.setRange(0, 20); self.spin_sensitivity.setValue(10)
        self.spin_sensitivity.setToolTip("Beat detector sensitivity. 0 = strict/fewer peaks, 10 = normal, 20 = loose/more peaks.")
        form.addRow("Beat sensitivity:", self.spin_sensitivity)
        self.check_dance_timing = QCheckBox("Dance / beat-priority timing", box)
        self.check_dance_timing.setToolTip("Prefer a steady beat grid, musical phrasing and varied shot lengths. Falls back to normal planning if no reliable pulse is detected. Rebuild the shot plan to apply.")
        form.addRow("Music timing:", self.check_dance_timing)
        self.check_instrumental_dance_action = QCheckBox("Dance action in instrumental clips", box)
        self.check_instrumental_dance_action.setToolTip("Optional: add dance direction to clips without lyrics. Leave off for cinematic or narrative music videos. Check lyric timing before enabling.")
        form.addRow("Performance:", self.check_instrumental_dance_action)
        self.check_whisper_timing = QCheckBox("Use Whisper lyrics for shot timing", box)
        self.check_whisper_timing.setChecked(True)
        self.check_whisper_timing.setToolTip(
            "On: Whisper phrase endings are the preferred shot boundaries when they can be covered by a valid MiniMax H3 frame count. "
            "Beat/energy analysis becomes supporting information. Off: use the normal beat/energy duration planner. If no lyrics are loaded, normal planning is used automatically."
        )
        form.addRow("Lyric-aware planning:", self.check_whisper_timing)
        self.check_visible_lyric_subtitles = QCheckBox("Generate visible lyric subtitles", box)
        self.check_visible_lyric_subtitles.setChecked(False)
        self.check_visible_lyric_subtitles.setToolTip(
            "Off (default): Whisper lyrics are audio/performance timing guidance only and must not appear as subtitles, captions, karaoke text or lyric overlays. "
            "On: MiniMax may render the current lyric phrase as visible subtitles. Text explicitly requested as a physical part of the scene remains independent of this option."
        )
        form.addRow("Visible lyrics:", self.check_visible_lyric_subtitles)
        lay.addWidget(box)
        row = QHBoxLayout()
        self.btn_analyze = QPushButton("Analyze track", self.page_analysis)
        self.btn_whisper = QPushButton("Transcribe lyrics with Whisper.cpp", self.page_analysis)
        self.btn_download_whisper = QPushButton("Download Whisper.cpp Small", self.page_analysis)
        self.btn_download_whisper.setToolTip(
            "Downloads the standalone multilingual Whisper.cpp Small model (~488 MiB) plus the small Windows runtime into presets/bin/whisper. "
            "It is independent of FrameVision's old Whisper environment and can be reused when this creator is added to the standalone MiniMax app."
        )
        self.btn_clear_lyrics = QPushButton("Treat as instrumental", self.page_analysis)
        row.addWidget(self.btn_analyze); row.addWidget(self.btn_whisper); row.addWidget(self.btn_download_whisper); row.addWidget(self.btn_clear_lyrics); row.addStretch(1)
        self.analysis_summary = QLabel("No analysis yet.", body); self.analysis_summary.setWordWrap(True); lay.addWidget(self.analysis_summary)
        self.lyrics_table = QTableWidget(0, 3, body)
        self.lyrics_table.setHorizontalHeaderLabels(["Start", "End", "Whisper phrase"])
        _safe_table_header_call(self.lyrics_table, "horizontal", "setSectionResizeMode", 0, QHeaderView.ResizeToContents)
        _safe_table_header_call(self.lyrics_table, "horizontal", "setSectionResizeMode", 1, QHeaderView.ResizeToContents)
        _safe_table_header_call(self.lyrics_table, "horizontal", "setSectionResizeMode", 2, QHeaderView.Stretch)
        self.lyrics_table.setMinimumHeight(360)
        lay.addWidget(self.lyrics_table, 1)
        outer.addLayout(row)
        self.btn_analyze.clicked.connect(self._start_analysis)
        self.btn_whisper.clicked.connect(self._start_whisper)
        self.btn_download_whisper.clicked.connect(self._download_whisper_cpp)
        self.btn_clear_lyrics.clicked.connect(self._clear_lyrics)
        self._update_whisper_buttons()

    def _build_director_tab(self) -> None:
        outer, body, lay = self._scrollable_tab_body(self.page_director)
        top = QHBoxLayout()
        self.btn_plan = QPushButton("Create / rebuild shot plan", self.page_director)
        self.btn_refresh_prompts = QPushButton("Rebuild H3 Ref2VA prompts", self.page_director)
        self.btn_refresh_prompts.setToolTip("With Qwen enabled, rewrite prompts using the current shot timings. Otherwise recompile the saved directions. Both replace manual prompt edits.")
        top.addWidget(self.btn_plan); top.addWidget(self.btn_refresh_prompts); top.addStretch(1)
        note = QLabel(
            "Prompts are built in MiniMax-H3 full-reference format: subject definitions, reference retention, shot-by-shot description and explicit audio roles. "
            "Lyric/section boundaries that fall inside a generated clip become timestamped H3 shots while the supplied audio continues across the cut.",
            body,
        ); note.setWordWrap(True); lay.addWidget(note)
        self.shot_table = QTableWidget(0, 10, body)
        self.shot_table.setHorizontalHeaderLabels([
            "#", "Song range", "Edit", "MiniMax frames", "Gen", "Section", "Lyrics", "Internal cuts", "References", "Prompt"
        ])
        for col in (0, 2, 3, 4): _safe_table_header_call(self.shot_table, "horizontal", "setSectionResizeMode", col, QHeaderView.ResizeToContents)
        for col in (1, 5, 6, 7, 8, 9): _safe_table_header_call(self.shot_table, "horizontal", "setSectionResizeMode", col, QHeaderView.Stretch)
        self.shot_table.setWordWrap(True)
        self.shot_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        _safe_table_header_call(self.shot_table, "vertical", "setDefaultSectionSize", 72)
        _safe_table_header_call(self.shot_table, "vertical", "setMinimumSectionSize", 56)
        self.shot_table.setMinimumHeight(420)
        lay.addWidget(self.shot_table, 1)

        prompt_box = QGroupBox("Selected shot H3 prompt", body)
        prompt_lay = QVBoxLayout(prompt_box)
        self.shot_prompt_editor = QPlainTextEdit(prompt_box)
        self.shot_prompt_editor.setPlaceholderText("Select a shot above to view or edit its complete MiniMax-H3 Ref2VA prompt.")
        self.shot_prompt_editor.setMinimumHeight(260)
        self.shot_prompt_editor.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        prompt_lay.addWidget(self.shot_prompt_editor)
        lay.addWidget(prompt_box)

        outer.addLayout(top)
        self.btn_plan.clicked.connect(self._create_plan)
        self.btn_refresh_prompts.clicked.connect(self._rebuild_prompts)
        self.shot_table.itemChanged.connect(self._shot_table_item_changed)
        self.shot_table.itemSelectionChanged.connect(self._show_selected_shot_prompt)
        self.shot_prompt_editor.textChanged.connect(self._selected_shot_prompt_changed)

    def _build_generate_tab(self) -> None:
        outer, body, lay = self._scrollable_tab_body(self.page_generate)
        self.check_random_seed_per_clip = QCheckBox("Random seed for every clip", body)
        self.check_random_seed_per_clip.setToolTip("New shots receive distinct random seeds. Saved/manual seeds are preserved; enter -1 to assign a fresh seed before generation. Rebuild the plan for all-new seeds.")
        lay.addWidget(self.check_random_seed_per_clip)
        self.label_job_seed = QLabel("Job seed: auto (first generation locks one random seed for the whole job). Edit a shot's Seed value below to override it for retries.", body)
        self.label_job_seed.setWordWrap(True)
        lay.addWidget(self.label_job_seed)
        self.check_random_seed_per_clip.toggled.connect(self._random_seed_mode_changed)
        self.review_table = QTableWidget(0, 6, body)
        self.review_table.setHorizontalHeaderLabels(["#", "Status", "Frames", "Edit range", "Output", "Seed"])
        _safe_table_header_call(self.review_table, "horizontal", "setSectionResizeMode", 0, QHeaderView.ResizeToContents)
        _safe_table_header_call(self.review_table, "horizontal", "setSectionResizeMode", 1, QHeaderView.ResizeToContents)
        _safe_table_header_call(self.review_table, "horizontal", "setSectionResizeMode", 2, QHeaderView.ResizeToContents)
        _safe_table_header_call(self.review_table, "horizontal", "setSectionResizeMode", 3, QHeaderView.ResizeToContents)
        _safe_table_header_call(self.review_table, "horizontal", "setSectionResizeMode", 4, QHeaderView.Stretch)
        _safe_table_header_call(self.review_table, "horizontal", "setSectionResizeMode", 5, QHeaderView.ResizeToContents)
        self.review_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.review_table.setMinimumHeight(320)
        lay.addWidget(self.review_table, 1)

        preview_box = QGroupBox("Selected clip preview", body)
        preview_lay = QVBoxLayout(preview_box)
        self.review_preview = QLabel("Select a generated shot to preview it.", preview_box)
        self.review_preview.setAlignment(Qt.AlignCenter)
        self.review_preview.setMinimumHeight(180)
        self.review_preview.setMaximumHeight(280)
        # Let the host theme draw this panel instead of forcing MiniMax-specific
        # dark colors that can clash with FrameVision themes.
        self.review_preview.setFrameShape(QFrame.Shape.StyledPanel)
        preview_lay.addWidget(self.review_preview, 1)
        preview_actions = QHBoxLayout()
        self.btn_play_clip = QPushButton("Play selected clip", preview_box)
        self.btn_open_clip_folder = QPushButton("Open clip folder", preview_box)
        preview_actions.addWidget(self.btn_play_clip); preview_actions.addWidget(self.btn_open_clip_folder); preview_actions.addStretch(1)
        preview_lay.addLayout(preview_actions)
        lay.addWidget(preview_box)
        self.btn_play_clip.clicked.connect(self._play_selected_clip)
        self.btn_open_clip_folder.clicked.connect(self._open_selected_clip_folder)
        self.review_table.itemSelectionChanged.connect(self._show_selected_clip_preview)
        self.review_table.itemChanged.connect(self._review_table_item_changed)
        self.review_table.cellDoubleClicked.connect(lambda _r, _c: self._play_selected_clip())

    def _build_settings_tab(self) -> None:
        outer, body, lay = self._scrollable_tab_body(self.page_settings)
        gen = QGroupBox("MiniMax generation", body)
        form = QFormLayout(gen)
        self.check_tela = QCheckBox("Use Tela native backend", gen)
        self.check_tela.setToolTip("Use FrameVision's installed Tela runtime with editable music project settings. Comfy model and acceleration controls below apply only when Tela is off.")
        import importlib.util as _tela_update_import
        _update_spec = _tela_update_import.spec_from_file_location("fv_tela_update", ROOT / "runtime" / "fv_tela" / "update.py")
        _update_module = _tela_update_import.module_from_spec(_update_spec)
        _update_spec.loader.exec_module(_update_module)
        self.tela_update_btn = _update_module.add_button(self, ROOT)
        self.tela_update_btn.hide()
        engine_row = QHBoxLayout(); engine_row.addWidget(self.check_tela); engine_row.addWidget(self.tela_update_btn); engine_row.addStretch()
        form.addRow("Generation engine:", engine_row)
        self.tela_controls = QGroupBox("Tela native settings", gen)
        tf = QFormLayout(self.tela_controls)
        self.combo_tela_scheduler = QComboBox(gen); self.combo_tela_scheduler.addItems(["Native", "Simple", "Beta", "Custom"])
        self.edit_tela_knots = QLineEdit(gen); self.edit_tela_knots.setPlaceholderText("1,...,0 (Custom only)")
        self.check_tela_spark = QCheckBox("Enable Spark", gen); self.check_tela_spark.setChecked(True)
        self.combo_tela_cache = QComboBox(gen); self.combo_tela_cache.addItems(["off", "reuse"])
        self.check_tela_pika = QCheckBox("Auto-select Pika Ref2VA if Turbo LoRA is empty", gen); self.check_tela_pika.setChecked(True)
        self.edit_tela_checkpoint = QLineEdit(gen); self.edit_tela_checkpoint.setPlaceholderText("Auto: installed native Ref2VA checkpoint")
        tr = QHBoxLayout(); tr.addWidget(self.edit_tela_checkpoint, 1)
        tb = QPushButton("Browse...", gen); tb.clicked.connect(lambda: self._browse_music_model(self.edit_tela_checkpoint, "Tela Ref2VA checkpoint")); tr.addWidget(tb)
        tc = QPushButton("Clear", gen); tc.clicked.connect(self.edit_tela_checkpoint.clear); tr.addWidget(tc)
        self.check_tela_experimental = QCheckBox("Allow experimental checkpoints", gen)
        tf.addRow("Ref2VA checkpoint:", tr); tf.addRow(self.check_tela_experimental)
        tf.addRow("Tela scheduler:", self.combo_tela_scheduler); tf.addRow("Custom knots:", self.edit_tela_knots)
        tf.addRow(self.check_tela_spark); tf.addRow("Step cache:", self.combo_tela_cache); tf.addRow(self.check_tela_pika)
        self.label_tela_snapshot = QLabel("Tela uses the shared steps, CFG, shifts and LoRA controls below.", gen); self.label_tela_snapshot.setWordWrap(True)
        tf.addRow(self.label_tela_snapshot); form.addRow(self.tela_controls)
        self.combo_resolution = QComboBox(gen); self.combo_resolution.addItems(list(RESOLUTION_PRESETS.keys())); self.combo_resolution.setCurrentText("832 × 480")
        self.combo_aspect = QComboBox(gen); self.combo_aspect.addItems(["16:9", "9:16", "1:1"])
        form.addRow("Resolution:", self.combo_resolution); form.addRow("Aspect ratio:", self.combo_aspect)

        max_row = QHBoxLayout()
        self.slider_frames = QSlider(Qt.Horizontal, gen); self.slider_frames.setRange(0, len(MUSIC_FRAME_GRID) - 1); self.slider_frames.setValue(len(MUSIC_FRAME_GRID) - 1)
        self.label_frames = QLabel(gen)
        max_row.addWidget(self.slider_frames, 1); max_row.addWidget(self.label_frames)
        form.addRow("Maximum generated shot length:", max_row)
        self.slider_frames.setToolTip(
            "Sets the maximum MiniMax Ref2VA generation length used by the planner. The director may use shorter valid frame counts. "
            "Generated clips can include extra material at the beginning/end and are trimmed during final assembly."
        )
        self.spin_head = QDoubleSpinBox(gen); self.spin_head.setRange(0.0, 2.0); self.spin_head.setSingleStep(0.05); self.spin_head.setValue(0.35); self.spin_head.setSuffix(" s")
        self.spin_tail = QDoubleSpinBox(gen); self.spin_tail.setRange(0.0, 2.0); self.spin_tail.setSingleStep(0.05); self.spin_tail.setValue(0.45); self.spin_tail.setSuffix(" s")
        self.spin_snap = QDoubleSpinBox(gen); self.spin_snap.setRange(0.0, 3.0); self.spin_snap.setSingleStep(0.05); self.spin_snap.setValue(1.25); self.spin_snap.setSuffix(" s")
        form.addRow("Extra context before edit:", self.spin_head)
        form.addRow("Extra context after edit:", self.spin_tail)
        form.addRow("Phrase-boundary snap tolerance:", self.spin_snap)
        self.spin_steps = QSpinBox(gen); self.spin_steps.setRange(1, 100); self.spin_steps.setValue(10)
        self.spin_cfg = QDoubleSpinBox(gen); self.spin_cfg.setRange(0.0, 20.0); self.spin_cfg.setValue(1.0); self.spin_cfg.setDecimals(2)
        self.spin_shift = QDoubleSpinBox(gen); self.spin_shift.setRange(0.0, 30.0); self.spin_shift.setValue(12.0); self.spin_shift.setDecimals(2)
        self.spin_audio_shift = QDoubleSpinBox(gen); self.spin_audio_shift.setRange(0.0, 20.0); self.spin_audio_shift.setValue(3.0); self.spin_audio_shift.setDecimals(2)
        form.addRow("Steps:", self.spin_steps); form.addRow("CFG:", self.spin_cfg); form.addRow("Shift:", self.spin_shift); form.addRow("Audio shift:", self.spin_audio_shift)
        self.combo_sampler = QComboBox(gen); self.combo_sampler.addItems(["Default", "euler", "euler_ancestral", "heun", "dpmpp_2m"]); self.combo_sampler.setEditable(True)
        self.combo_scheduler = QComboBox(gen); self.combo_scheduler.addItems(["Default", "beta", "simple", "normal", "karras", "sgm_uniform"]); self.combo_scheduler.setEditable(True)
        form.addRow("Comfy sampler:", self.combo_sampler); form.addRow("Comfy scheduler:", self.combo_scheduler)
        self._music_model_buttons = []
        for key, label in (("ref2va_model", "Ref2VA checkpoint"), ("text_encoder_model", "Text encoder"), ("video_vae_model", "Video VAE"), ("audio_vae_model", "Audio VAE")):
            row = QHBoxLayout(); edit = QLineEdit(gen); edit.setPlaceholderText("Default model if empty")
            setattr(self, "edit_" + key, edit)
            browse = QPushButton("Browse...", gen); clear = QPushButton("Clear", gen)
            self._music_model_buttons.extend([browse, clear])
            browse.clicked.connect(lambda checked=False, e=edit, l=label: self._browse_music_model(e, l))
            clear.clicked.connect(edit.clear)
            row.addWidget(edit, 1); row.addWidget(browse); row.addWidget(clear); form.addRow(label + ":", row)
        self.combo_ref_size = QComboBox(gen); self.combo_ref_size.addItems(["match", "max"]); form.addRow("Reference image size:", self.combo_ref_size)
        lora_row = QHBoxLayout()
        self.edit_turbo_lora = QLineEdit(gen)
        self.edit_turbo_lora.setPlaceholderText("Optional speed / Turbo LoRA (.safetensors)")
        self.btn_turbo_lora = QPushButton("Browse...", gen)
        self.spin_turbo_lora = QDoubleSpinBox(gen); self.spin_turbo_lora.setRange(-4.0, 4.0); self.spin_turbo_lora.setSingleStep(0.05); self.spin_turbo_lora.setDecimals(2); self.spin_turbo_lora.setValue(1.0)
        self.spin_turbo_lora.setToolTip("Strength for the selected MiniMax LoRA. 1.0 = normal strength.")
        lora_row.addWidget(self.edit_turbo_lora, 1); lora_row.addWidget(self.btn_turbo_lora); lora_row.addWidget(QLabel("Strength:", gen)); lora_row.addWidget(self.spin_turbo_lora)
        form.addRow("Turbo / speed LoRA:", lora_row)
        self.btn_turbo_lora.clicked.connect(self._browse_turbo_lora)

        extra_note = QLabel("Two optional MiniMax H3 LoRAs can be stacked on top of the existing Turbo / 4-step LoRA. More LoRAs can be added below. Strength 0 disables an extra slot.", gen)
        extra_note.setWordWrap(True)
        form.addRow(extra_note)

        extra1_row = QHBoxLayout()
        self.edit_extra_lora1 = QLineEdit(gen); self.edit_extra_lora1.setPlaceholderText("Optional extra MiniMax H3 LoRA 1 (.safetensors)")
        self.btn_extra_lora1 = QPushButton("Browse...", gen)
        self.btn_clear_extra_lora1 = QPushButton("Clear", gen)
        self.spin_extra_lora1 = QDoubleSpinBox(gen); self.spin_extra_lora1.setRange(-10.0, 10.0); self.spin_extra_lora1.setSingleStep(0.05); self.spin_extra_lora1.setDecimals(2); self.spin_extra_lora1.setValue(1.0)
        self.spin_extra_lora1.setToolTip("LoRA strength. 1.0 = trained strength; 0 disables this slot; negative values are allowed for compatible LoRAs.")
        extra1_row.addWidget(self.edit_extra_lora1, 1); extra1_row.addWidget(self.btn_extra_lora1); extra1_row.addWidget(self.btn_clear_extra_lora1); extra1_row.addWidget(QLabel("Strength:", gen)); extra1_row.addWidget(self.spin_extra_lora1)
        form.addRow("Extra LoRA 1:", extra1_row)
        self.btn_extra_lora1.clicked.connect(lambda: self._browse_extra_lora(1))
        self.btn_clear_extra_lora1.clicked.connect(self.edit_extra_lora1.clear)

        extra2_row = QHBoxLayout()
        self.edit_extra_lora2 = QLineEdit(gen); self.edit_extra_lora2.setPlaceholderText("Optional extra MiniMax H3 LoRA 2 (.safetensors)")
        self.btn_extra_lora2 = QPushButton("Browse...", gen)
        self.btn_clear_extra_lora2 = QPushButton("Clear", gen)
        self.spin_extra_lora2 = QDoubleSpinBox(gen); self.spin_extra_lora2.setRange(-10.0, 10.0); self.spin_extra_lora2.setSingleStep(0.05); self.spin_extra_lora2.setDecimals(2); self.spin_extra_lora2.setValue(1.0)
        self.spin_extra_lora2.setToolTip("LoRA strength. 1.0 = trained strength; 0 disables this slot; negative values are allowed for compatible LoRAs.")
        extra2_row.addWidget(self.edit_extra_lora2, 1); extra2_row.addWidget(self.btn_extra_lora2); extra2_row.addWidget(self.btn_clear_extra_lora2); extra2_row.addWidget(QLabel("Strength:", gen)); extra2_row.addWidget(self.spin_extra_lora2)
        form.addRow("Extra LoRA 2:", extra2_row)
        self.btn_extra_lora2.clicked.connect(lambda: self._browse_extra_lora(2))
        self.btn_clear_extra_lora2.clicked.connect(self.edit_extra_lora2.clear)

        self.check_hybrid_model = QCheckBox("Use hybrid model", gen)
        self.edit_additional_loras = QPlainTextEdit(gen)
        self.edit_additional_loras.setPlaceholderText("Optional extra LoRAs: one path | strength per line")
        self.edit_additional_loras.setMaximumHeight(100)
        form.addRow("More LoRAs:", self.edit_additional_loras)
        self.check_hybrid_model.setToolTip("Use one hybrid MiniMax H3 diffusion checkpoint for these Ref2VA music clips instead of the normal Ref2VA checkpoint. This choice is remembered after restart.")
        hybrid_row = QHBoxLayout()
        self.edit_hybrid_model = QLineEdit(gen); self.edit_hybrid_model.setPlaceholderText("Hybrid MiniMax H3 checkpoint (.safetensors)")
        self.btn_hybrid_model = QPushButton("Browse...", gen)
        hybrid_row.addWidget(self.edit_hybrid_model, 1); hybrid_row.addWidget(self.btn_hybrid_model)
        form.addRow(self.check_hybrid_model)
        form.addRow("Hybrid checkpoint:", hybrid_row)
        self.btn_hybrid_model.clicked.connect(self._browse_hybrid_model)
        self.check_hybrid_model.toggled.connect(self._sync_hybrid_model_controls)
        self._sync_hybrid_model_controls(False)
        self.check_vram_manager = QCheckBox("Enable VRAM Manager protection", gen); self.check_vram_manager.setChecked(True)
        self.check_vram_manager.setToolTip("Master switch. Off = never use VRAM Manager. On = use the setting below to choose automatic bypass or always-on protection.")
        self.check_vram_auto_bypass = QCheckBox("Automatic bypass when job fits", gen); self.check_vram_auto_bypass.setChecked(True)
        self.check_vram_auto_bypass.setToolTip("On = MiniMax decides per stage/job whether native loading is safe. Off = VRAM Manager stays active for every job.")
        self.check_sage = QCheckBox("SageAttention", gen)
        self.check_sla = QCheckBox("SLA Attention", gen); self.check_sla.setChecked(True)
        self.check_spectrum = QCheckBox("Spectrum Forecasting", gen); self.check_spectrum.setChecked(True)
        self.check_sol = QCheckBox("SOL Attention", gen)
        flags = QHBoxLayout(); flags.addWidget(self.check_vram_manager); flags.addWidget(self.check_vram_auto_bypass); flags.addWidget(self.check_sage); flags.addWidget(self.check_sla); flags.addWidget(self.check_spectrum); flags.addWidget(self.check_sol); flags.addStretch(1)
        form.addRow("Acceleration / VRAM:", flags)

        post = QGroupBox("Final video upscale / restoration", body)
        post_lay = QVBoxLayout(post)
        self.check_lanczos_x2_upsampling = QCheckBox("Use Lanczos x2 upsampling", post)
        self.check_lanczos_x2_upsampling.setToolTip("Upsamples the assembled final music video to 2x width and 2x height with FFmpeg Lanczos scaling.")
        post_lay.addWidget(self.check_lanczos_x2_upsampling)

        lay.addWidget(gen)
        lay.addWidget(post)
        explanation = QLabel(
            "Timing rule: the song timeline is authoritative. MiniMax valid frame counts determine how much source footage is generated, "
            "then FFmpeg trims each source clip to its exact edit slot. Small timing mismatches are repaired during assembly instead of aborting.",
            body,
        ); explanation.setWordWrap(True); lay.addWidget(explanation)

        queue_box = QGroupBox("Generation queue", body)
        queue_layout = QVBoxLayout(queue_box)
        self.check_framevision_queue = QCheckBox("Use FrameVision queue", queue_box)
        self.check_framevision_queue.setChecked(True)
        self.check_framevision_queue.setToolTip(
            "Send MiniMax Music Clip shots and final assembly to the shared FrameVision queue. "
            "The queue is enabled by default when Music Clip Creator opens."
        )
        queue_layout.addWidget(self.check_framevision_queue)
        warning = QLabel(
            "If you turn off the queue, generation will start immediately, even when VRAM is full. Use with caution.",
            queue_box,
        )
        warning.setWordWrap(True)
        warning.setStyleSheet("color: #ffad42; font-weight: 600;")
        queue_layout.addWidget(warning)
        self.check_framevision_queue.toggled.connect(self._framevision_queue_toggled)
        lay.addWidget(queue_box)
        lay.addStretch(1)
        self.slider_frames.valueChanged.connect(self._update_frame_label)
        self._update_frame_label()
        self.check_tela.toggled.connect(self._sync_music_engine_controls)
        self._sync_music_engine_controls(self.check_tela.isChecked())

    # ---- state conversion ----
    def _commit_selected_shot_prompt(self) -> None:
        """Commit the visible Director editor text into the selected shot immediately."""
        if not hasattr(self, "shot_prompt_editor") or not hasattr(self, "shot_table"):
            return
        shot = self._selected_director_shot()
        if shot is None:
            return
        text = self.shot_prompt_editor.toPlainText()
        if shot.prompt != text:
            shot.prompt = text
        row = next((r for r, s in enumerate(self.project.shots) if s.index == shot.index), -1)
        if row >= 0:
            item = self.shot_table.item(row, 9)
            if item is not None and item.text() != text:
                self.shot_table.blockSignals(True)
                item.setText(text)
                self.shot_table.blockSignals(False)

    def _pull_ui(self) -> None:
        self._pull_advanced_refs()
        # The Director prompt editor is authoritative. Commit it before ANY save,
        # queue, generation, restart autosave, or project-state snapshot.
        self._commit_selected_shot_prompt()
        self.project.audio_path = self.edit_audio.text().strip()
        self.project.output_dir = self.edit_output.text().strip() or str(OUTPUT_ROOT)
        self.project.title = self.edit_title.text().strip()
        self.project.main_idea = self.edit_idea.toPlainText().strip()
        self.project.style_theme = self.edit_style.text().strip()
        self.project.characters_subjects = self.edit_subjects.toPlainText().strip()
        self.project.locations_world = self.edit_world.text().strip()
        self.project.camera_choreography = self.edit_camera.text().strip()
        self.project.qwen_director = self.check_qwen_director.isChecked()
        self.project.auto_fill_locations = bool(getattr(self, "check_auto_fill_locations", None) and self.check_auto_fill_locations.isChecked())
        self.project.auto_fill_camera = bool(getattr(self, "check_auto_fill_camera", None) and self.check_auto_fill_camera.isChecked())
        self.project.beat_sensitivity = self.spin_sensitivity.value()
        self.project.dance_timing = self.check_dance_timing.isChecked()
        self.project.instrumental_dance_action = self.check_instrumental_dance_action.isChecked()
        self.project.random_seed_per_clip = self.check_random_seed_per_clip.isChecked()
        self.project.whisper_timing_enabled = self.check_whisper_timing.isChecked()
        self.project.visible_lyric_subtitles = self.check_visible_lyric_subtitles.isChecked()
        self.project.resolution = self.combo_resolution.currentText()
        self.project.aspect = self.combo_aspect.currentText()
        self.project.max_frames = MUSIC_FRAME_GRID[self.slider_frames.value()]
        self.project.head_padding = self.spin_head.value()
        self.project.tail_padding = self.spin_tail.value()
        self.project.phrase_snap_tolerance = self.spin_snap.value()
        self.project.steps = self.spin_steps.value()
        self.project.use_tela = self.check_tela.isChecked()
        if hasattr(self, "combo_tela_scheduler"):
            self.project.tela_settings_snapshot = {**(self.project.tela_settings_snapshot or {}),
                "music_local_controls": True, "scheduler": self.combo_tela_scheduler.currentText(),
                "custom_knots": self.edit_tela_knots.text().strip(), "spark": self.check_tela_spark.isChecked(),
                "cache": self.combo_tela_cache.currentText(), "auto_pika": self.check_tela_pika.isChecked(),
                "ref_checkpoint": self.edit_tela_checkpoint.text().strip(),
                "experimental_checkpoint": self.check_tela_experimental.isChecked()}
        self.project.sampler = self.combo_sampler.currentText().strip() or "Default"
        self.project.scheduler = self.combo_scheduler.currentText().strip() or "Default"
        self.project.sol_attention = self.check_sol.isChecked()
        for key in ("ref2va_model", "text_encoder_model", "video_vae_model", "audio_vae_model"):
            setattr(self.project, key, getattr(self, "edit_" + key).text().strip())
        self.project.additional_loras = self.edit_additional_loras.toPlainText().strip()
        self.project.cfg = self.spin_cfg.value()
        self.project.shift = self.spin_shift.value()
        self.project.audio_shift = self.spin_audio_shift.value()
        self.project.ref_image_size = self.combo_ref_size.currentText()
        self.project.remove_reference_backgrounds = bool(getattr(self, "check_remove_ref_backgrounds", None) and self.check_remove_ref_backgrounds.isChecked())
        self.project.turbo_lora_path = self.edit_turbo_lora.text().strip()
        self.project.turbo_lora_strength = self.spin_turbo_lora.value()
        self.project.extra_lora1_path = self.edit_extra_lora1.text().strip()
        self.project.extra_lora1_strength = self.spin_extra_lora1.value()
        self.project.extra_lora2_path = self.edit_extra_lora2.text().strip()
        self.project.extra_lora2_strength = self.spin_extra_lora2.value()
        self.project.use_hybrid_model = self.check_hybrid_model.isChecked()
        self.project.hybrid_model_path = self.edit_hybrid_model.text().strip()
        self.project.vram_manager_enabled = self.check_vram_manager.isChecked()
        self.project.vram_auto_bypass = self.check_vram_auto_bypass.isChecked()
        self.project.sage_attention = self.check_sage.isChecked()
        self.project.sla_attention = self.check_sla.isChecked()
        self.project.spectrum = self.check_spectrum.isChecked()
        self.project.fixed_cast_prompt_mode = bool(self.check_fixed_cast_prompt.isChecked())
        self.project.help_avoid_duplicates = bool(self.check_help_avoid_duplicates.isChecked())
        self.project.single_character_reference_per_clip = bool(self.check_single_character_ref.isChecked())
        self.project.randomize_reference_characters = bool(self.check_randomize_ref_characters.isChecked())
        self.project.unlimited_random_references = bool(self.check_unlimited_random_refs.isChecked())
        self.project.use_framevision_queue = bool(self.check_framevision_queue.isChecked())
        self.project.use_lanczos_x2_upsampling = bool(getattr(self, "check_lanczos_x2_upsampling", None) and self.check_lanczos_x2_upsampling.isChecked())
        self.project.references = self._refs_from_table()

    def _sync_ui_from_project(self) -> None:
        self._sync_advanced_refs()
        p = self.project
        self.edit_audio.setText(p.audio_path); self.edit_output.setText(p.output_dir or str(OUTPUT_ROOT)); self.edit_title.setText(p.title)
        self.edit_idea.setPlainText(p.main_idea); self.edit_style.setText(p.style_theme); self.edit_subjects.setPlainText(p.characters_subjects); self.edit_world.setText(p.locations_world); self.edit_camera.setText(p.camera_choreography)
        self.check_qwen_director.setChecked(p.qwen_director)
        if getattr(self, "check_auto_fill_locations", None) is not None:
            self.check_auto_fill_locations.setChecked(bool(getattr(p, "auto_fill_locations", False)))
        if getattr(self, "check_auto_fill_camera", None) is not None:
            self.check_auto_fill_camera.setChecked(bool(getattr(p, "auto_fill_camera", False)))
        self.spin_sensitivity.setValue(p.beat_sensitivity)
        self.check_dance_timing.setChecked(bool(p.dance_timing))
        self.check_instrumental_dance_action.setChecked(bool(p.instrumental_dance_action))
        self.check_random_seed_per_clip.blockSignals(True)
        self.check_random_seed_per_clip.setChecked(bool(p.random_seed_per_clip))
        self.check_random_seed_per_clip.blockSignals(False)
        self.check_whisper_timing.setChecked(bool(getattr(p, "whisper_timing_enabled", True)))
        self.check_visible_lyric_subtitles.setChecked(bool(getattr(p, "visible_lyric_subtitles", False)))
        self.combo_resolution.setCurrentText(p.resolution if p.resolution in RESOLUTION_PRESETS else "832 × 480")
        self.combo_aspect.setCurrentText(p.aspect if p.aspect in ("16:9", "9:16", "1:1") else "16:9")
        nearest_idx = min(range(len(MUSIC_FRAME_GRID)), key=lambda i: abs(MUSIC_FRAME_GRID[i] - int(p.max_frames or MUSIC_FRAME_DEFAULT_MAX)))
        self.slider_frames.setValue(nearest_idx)
        self.spin_head.setValue(p.head_padding); self.spin_tail.setValue(p.tail_padding); self.spin_snap.setValue(p.phrase_snap_tolerance)
        self.check_tela.setChecked(bool(p.use_tela))
        self.combo_sampler.setCurrentText(p.sampler); self.combo_scheduler.setCurrentText(p.scheduler)
        self.check_sol.setChecked(bool(p.sol_attention))
        for key in ("ref2va_model", "text_encoder_model", "video_vae_model", "audio_vae_model"):
            getattr(self, "edit_" + key).setText(getattr(p, key))
        self.edit_additional_loras.setPlainText(p.additional_loras)
        cfg = p.tela_settings_snapshot or {}
        self.combo_tela_scheduler.setCurrentText(cfg.get("scheduler", "Native"))
        self.edit_tela_knots.setText(str(cfg.get("custom_knots", "")))
        self.check_tela_spark.setChecked(bool(cfg.get("spark", True)))
        self.combo_tela_cache.setCurrentText(cfg.get("cache", "off"))
        self.check_tela_pika.setChecked(bool(cfg.get("auto_pika", True)))
        self.edit_tela_checkpoint.setText(str(cfg.get("ref_checkpoint", "")) if cfg.get("music_local_controls") else "")
        self.check_tela_experimental.setChecked(bool(cfg.get("experimental_checkpoint", False)))
        self._show_music_tela_snapshot()
        self.spin_steps.setValue(p.steps); self.spin_cfg.setValue(p.cfg); self.spin_shift.setValue(p.shift); self.spin_audio_shift.setValue(p.audio_shift)
        self.combo_ref_size.setCurrentText(p.ref_image_size if p.ref_image_size in ("match", "max") else "match")
        self.edit_turbo_lora.setText(p.turbo_lora_path or "")
        self.spin_turbo_lora.setValue(float(p.turbo_lora_strength if p.turbo_lora_strength is not None else 1.0))
        self.edit_extra_lora1.setText(str(getattr(p, "extra_lora1_path", "") or ""))
        self.spin_extra_lora1.setValue(float(getattr(p, "extra_lora1_strength", 1.0)))
        self.edit_extra_lora2.setText(str(getattr(p, "extra_lora2_path", "") or ""))
        self.spin_extra_lora2.setValue(float(getattr(p, "extra_lora2_strength", 1.0)))
        self.check_hybrid_model.setChecked(bool(getattr(p, "use_hybrid_model", False)))
        self.edit_hybrid_model.setText(str(getattr(p, "hybrid_model_path", "") or ""))
        self.check_vram_manager.setChecked(bool(p.vram_manager_enabled)); self.check_vram_auto_bypass.setChecked(bool(p.vram_auto_bypass)); self.check_sage.setChecked(p.sage_attention); self.check_sla.setChecked(bool(getattr(p, "sla_attention", True))); self.check_spectrum.setChecked(p.spectrum)
        self.check_fixed_cast_prompt.setChecked(bool(getattr(p, "fixed_cast_prompt_mode", False)))
        self.check_help_avoid_duplicates.setChecked(bool(getattr(p, "help_avoid_duplicates", False)))
        self.check_single_character_ref.setChecked(bool(getattr(p, "single_character_reference_per_clip", False)))
        self.check_randomize_ref_characters.setChecked(bool(getattr(p, "randomize_reference_characters", False)))
        self.check_unlimited_random_refs.setChecked(bool(getattr(p, "unlimited_random_references", False)))
        self._update_unlimited_random_ref_controls()
        if getattr(self, "check_remove_ref_backgrounds", None) is not None:
            self.check_remove_ref_backgrounds.setChecked(bool(getattr(p, "remove_reference_backgrounds", True)))
        self.check_framevision_queue.setChecked(bool(getattr(p, "use_framevision_queue", True)))
        if getattr(self, "check_lanczos_x2_upsampling", None) is not None:
            self.check_lanczos_x2_upsampling.setChecked(bool(getattr(p, "use_lanczos_x2_upsampling", False)))
        self._populate_refs(); self._populate_analysis(); self._populate_shots(); self._populate_review(); self._update_frame_label()

    def _project_dict(self) -> Dict[str, Any]:
        self._pull_ui()
        return asdict(self.project)

    @staticmethod
    def _project_from_dict(data: Dict[str, Any]) -> MusicProject:
        p = MusicProject()
        simple_fields = [k for k in p.__dataclass_fields__ if k not in ("references", "lyrics", "analysis", "shots")]
        for key in simple_fields:
            if key in data:
                setattr(p, key, data[key])
        p.references = [ReferenceAsset(**{k: v for k, v in x.items() if k in ReferenceAsset.__dataclass_fields__}) for x in data.get("references", []) if isinstance(x, dict)]
        p.lyrics = [LyricSegment(**{k: v for k, v in x.items() if k in LyricSegment.__dataclass_fields__}) for x in data.get("lyrics", []) if isinstance(x, dict)]
        a = data.get("analysis") if isinstance(data.get("analysis"), dict) else {}
        p.analysis = AnalysisResult(
            duration=float(a.get("duration", 0.0) or 0.0),
            beats=[Beat(**x) for x in a.get("beats", []) if isinstance(x, dict)],
            sections=[Section(**x) for x in a.get("sections", []) if isinstance(x, dict)],
        )
        p.shots = [MusicShot(**{k: v for k, v in x.items() if k in MusicShot.__dataclass_fields__}) for x in data.get("shots", []) if isinstance(x, dict)]
        return p

    def _ensure_project_output_folder(self, reset_generated_state: bool = True) -> Path:
        """Bind output to the current title+track pair so unrelated projects never share clips."""
        title = self.edit_title.text().strip() if hasattr(self, "edit_title") else self.project.title
        audio = self.edit_audio.text().strip() if hasattr(self, "edit_audio") else self.project.audio_path
        identity = _music_project_identity(title, audio)
        if not identity:
            return Path(self.project.output_dir or OUTPUT_ROOT)

        previous_identity = str(self.project.output_identity or "")
        if previous_identity and previous_identity != identity:
            # A different title/track pair is a different persistent job. Never carry
            # the previous job's stable ID into the new folder.
            self.project.project_id = ""
            self.project.created_at = ""
            self.project.updated_at = ""
            self.project_path = ""

        if self.project.output_identity == identity and self.project.output_dir:
            return Path(self.project.output_dir)

        label = _safe_stem(title or (Path(audio).stem if audio else "music_project")) or "music_project"
        track_label = _safe_stem(Path(audio).stem) if audio else ""
        if track_label and track_label.casefold() != label.casefold():
            label = f"{label}__{track_label}"

        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        base = OUTPUT_ROOT / label
        candidate = base
        serial = 2
        marker_name = PROJECT_MARKER_NAME
        while candidate.exists():
            marker = candidate / marker_name
            try:
                if marker.is_file():
                    data = json.loads(_read_text_tolerant(marker))
                    if str(data.get("identity") or "") == identity:
                        break
                elif not any(candidate.iterdir()):
                    break
            except Exception:
                pass
            candidate = Path(str(base) + f"_{serial}")
            serial += 1

        old_identity = previous_identity
        candidate.mkdir(parents=True, exist_ok=True)
        # Reuse the persistent ID when re-entering an existing job folder. Otherwise
        # allocate it exactly once when the new job folder is first bound.
        if not self.project.project_id:
            try:
                existing_manifest = candidate / PROJECT_MANIFEST_NAME
                existing_marker = candidate / PROJECT_MARKER_NAME
                existing = {}
                if existing_manifest.is_file():
                    existing = json.loads(_read_text_tolerant(existing_manifest))
                elif existing_marker.is_file():
                    existing = json.loads(_read_text_tolerant(existing_marker))
                self.project.project_id = str(existing.get("project_id") or "")
                self.project.created_at = str(existing.get("created_at") or "")
            except Exception:
                pass
        if not self.project.project_id:
            self.project.project_id = uuid.uuid4().hex
        if not self.project.created_at:
            self.project.created_at = _utc_now_iso()

        self.project.output_identity = identity
        self.project.output_dir = str(candidate)
        if hasattr(self, "edit_output"):
            self.edit_output.setText(str(candidate))

        if reset_generated_state and old_identity and old_identity != identity:
            for shot in self.project.shots:
                shot.output_path = ""
                if shot.status == "Generated":
                    shot.status = "Planned"
        self.project_path = str(candidate / PROJECT_MANIFEST_NAME)
        _persist_project_manifest(self.project, snapshot_assets=True)
        return candidate

    # ---- project file operations ----
    def _new_project(self) -> None:
        # Keep user generation preferences when starting a new project. Project-specific
        # material (song, creative brief, references, analysis and shots) is cleared.
        self._pull_ui()
        old = self.project
        self.project = MusicProject(output_dir=str(OUTPUT_ROOT))
        for name in (
            'use_tela', 'tela_settings_snapshot', 'sampler', 'scheduler', 'sol_attention', 'ref2va_model', 'text_encoder_model', 'video_vae_model', 'audio_vae_model', 'additional_loras',
            "resolution", "aspect", "max_frames", "head_padding", "tail_padding",
            "phrase_snap_tolerance", "steps", "cfg", "shift", "audio_shift",
            "ref_image_size", "remove_reference_backgrounds", "turbo_lora_path", "turbo_lora_strength",
            "extra_lora1_path", "extra_lora1_strength", "extra_lora2_path", "extra_lora2_strength",
            "use_hybrid_model", "hybrid_model_path",
            "vram_manager_enabled", "vram_auto_bypass", "vram_residency_engine",
            "vram_runtime_free_gb", "vram_text_headroom_gb", "vram_diffusion_headroom_gb",
            "vram_offload_chunk_mb", "vram_max_resident_weights_gb", "vram_block_check_interval",
            "vram_async_streams", "vram_video_vae_reserve_gb", "vram_audio_vae_reserve_gb",
            "vram_residency_fill", "vram_residency_target_free_gb", "vram_residency_warmup_blocks",
            "vram_residency_refill_interval", "sage_attention", "sla_attention", "spectrum", "qwen_director", "beat_sensitivity", "whisper_timing_enabled", "visible_lyric_subtitles", "dance_timing", "random_seed_per_clip", "instrumental_dance_action",
            "randomize_reference_characters", "unlimited_random_references", "fixed_cast_prompt_mode", "help_avoid_duplicates", "single_character_reference_per_clip",
        ):
            setattr(self.project, name, getattr(old, name))
        self.project.project_id = ""
        self.project.created_at = ""
        self.project.updated_at = ""
        self.project_path = ""
        # A deliberate New Project must not be immediately replaced by a stale
        # assistant handoff on the next 1-second poll.  Mark the current handoff
        # snapshot as already seen; a genuinely new assistant update will have a
        # newer mtime and will still import normally.
        try:
            self._assistant_handoff_mtime_ns = (
                ASSISTANT_HANDOFF_PATH.stat().st_mtime_ns
                if ASSISTANT_HANDOFF_PATH.is_file() else 0
            )
        except Exception:
            pass
        _cleanup_music_clip_temp_artifacts()
        self._sync_ui_from_project()
        self.status.setText("New project.")
        self._save_settings()
        self._write_autosave(force=True)

    def _browse_audio(self) -> None:
        path, _ = self._pick_file("song", "Select master song", self.edit_audio.text(), "Audio (*.wav *.mp3 *.flac *.m4a *.aac *.ogg);;All files (*.*)")
        if path:
            self.edit_audio.setText(path)
            if not self.edit_title.text().strip(): self.edit_title.setText(Path(path).stem)
            # A newly selected track invalidates the old project's output binding.
            # Do not create the replacement folder yet: the user may still rename the
            # project before Analyze/Create plan. That avoids leaving empty test folders.
            self.project.audio_path = path
            self.project.title = self.edit_title.text().strip()
            self.project.output_identity = ""
            self.project.output_dir = str(OUTPUT_ROOT)
            self.project.project_id = ""
            self.project.created_at = ""
            self.project.updated_at = ""
            self.project_path = ""
            self.edit_output.setText(str(OUTPUT_ROOT))
            for shot in self.project.shots:
                shot.output_path = ""
                if shot.status == "Generated":
                    shot.status = "Planned"
            dur = probe_duration(path)
            self.label_duration.setText(f"Duration: {_fmt_time(dur)} ({dur:.2f} s)" if dur else "Duration: unknown")

    def _browse_output(self) -> None:
        path = self._pick_directory("output", "Select project output folder", self.edit_output.text().strip() or str(OUTPUT_ROOT))
        if path: self.edit_output.setText(path)

    def _save_project(self, force_as: bool = False) -> None:
        """Compatibility entry point: project saving is automatic and job-folder scoped."""
        self._pull_ui()
        out_dir = self._ensure_project_output_folder(reset_generated_state=False)
        manifest = _persist_project_manifest(self.project, snapshot_assets=True)
        if manifest is not None:
            self.project_path = str(manifest)
            self.status.setText(f"Project autosaved: {manifest.parent.name}")
        self._save_settings()
        self._write_autosave(force=True)

    def _open_project(self) -> None:
        start_dir = self.project.output_dir if self.project.output_dir and Path(self.project.output_dir).is_dir() else str(OUTPUT_ROOT)
        folder = self._pick_directory("project", "Load MiniMax music job folder", start_dir)
        if not folder:
            return
        try:
            project, manifest = _load_project_manifest(Path(folder))
            self.project = project
            self.project.use_framevision_queue = True
            self.project_path = str(manifest)
            self._sync_ui_from_project()
            self.status.setText(f"Loaded project {self.project.project_id[:8]}: {manifest.parent.name}")
            # Refresh the manifest so restored/fallback asset paths and generated clip paths
            # are immediately authoritative for future restarts and reassembly.
            _persist_project_manifest(self.project, snapshot_assets=True)
            self._write_autosave(force=True)
        except Exception as exc:
            QMessageBox.critical(self, "Load project failed", str(exc))

    # ---- refs ----
    def _unlimited_random_refs_enabled(self) -> bool:
        return bool(
            getattr(self, "check_randomize_ref_characters", None)
            and self.check_randomize_ref_characters.isChecked()
            and getattr(self, "check_unlimited_random_refs", None)
            and self.check_unlimited_random_refs.isChecked()
        )

    def _update_unlimited_random_ref_controls(self, *_args) -> None:
        random_on = bool(getattr(self, "check_randomize_ref_characters", None) and self.check_randomize_ref_characters.isChecked())
        unlimited_on = bool(random_on and getattr(self, "check_unlimited_random_refs", None) and self.check_unlimited_random_refs.isChecked())
        if getattr(self, "check_single_character_ref", None) is not None:
            self.check_single_character_ref.setEnabled(random_on and not self.check_fixed_cast_prompt.isChecked())
        if getattr(self, "check_unlimited_random_refs", None) is not None:
            self.check_unlimited_random_refs.setVisible(random_on)
        if getattr(self, "btn_add_ref_folder", None) is not None:
            self.btn_add_ref_folder.setVisible(unlimited_on)

    @staticmethod
    def _supported_reference_image(path: str | Path) -> bool:
        return Path(path).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

    def _append_reference_paths(self, paths: Sequence[str]) -> None:
        current = self._refs_from_table()
        unlimited = self._unlimited_random_refs_enabled()
        existing = {os.path.normcase(os.path.abspath(r.path)) for r in current if r.path}
        added = 0
        for path in paths:
            if not unlimited and len(current) >= 9:
                break
            if not self._supported_reference_image(path):
                continue
            norm = os.path.normcase(os.path.abspath(path))
            if norm in existing:
                continue
            current.append(ReferenceAsset(name=Path(path).stem, kind="Character", path=str(path), description=_read_subject_description(path)))
            existing.add(norm)
            added += 1
        self.project.references = current
        self._populate_refs()
        if paths and not unlimited and len(current) >= 9:
            self.status.setText("Reference pool is limited to 9. Enable Randomize reference characters and Unlimited random refs to load more.")
        elif added:
            self.status.setText(f"Added {added} reference image{'s' if added != 1 else ''}.")
        if added: self._write_autosave()

    def _add_reference(self) -> None:
        paths, _ = self._pick_files("reference_images", "Add MiniMax reference images", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp);;All files (*.*)")
        if not paths:
            return
        self._append_reference_paths(paths)

    def _add_reference_folder(self) -> None:
        if not self._unlimited_random_refs_enabled():
            return
        folder = self._pick_directory("reference_folder", "Add random reference folder", self._folder_history.get("reference_images", ""))
        if not folder:
            return
        root = Path(folder)
        paths = [str(p) for p in sorted(root.iterdir(), key=lambda x: x.name.lower()) if p.is_file() and self._supported_reference_image(p)]
        if not paths:
            QMessageBox.information(self, "No reference images", "That folder contains no supported image files.")
            return
        self._append_reference_paths(paths)

    def _remove_reference(self) -> None:
        rows = sorted({i.row() for i in self.refs_table.selectedIndexes()}, reverse=True)
        for row in rows: self.refs_table.removeRow(row)
        self.project.references = self._refs_from_table()
        self._write_autosave()

    def _clear_reference_list(self):
        if self.refs_table.rowCount() and QMessageBox.question(self, "Clear reference list", "Remove all references from this project? Original images and saved descriptions are kept.", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            self.project.references = []
            self._populate_refs()
            self.status.setText("References cleared. Rebuild the shot prompts before generating.")
            self._write_autosave()

    def _reload_reference_descriptions(self):
        self.project.references = self._refs_from_table()
        for ref in self.project.references:
            saved = _read_saved_subject_description(ref.path)
            if saved is not None:
                ref.description = saved
        self._populate_refs()
        self.status.setText("Saved descriptions reloaded. Rebuild prompts to apply.")

    def _save_reference_row(self, button):
        for row in range(self.refs_table.rowCount()):
            if self.refs_table.cellWidget(row, 6) is button:
                try:
                    path = self.refs_table.item(row, 5).text()
                    if not Path(path).is_file():
                        raise ValueError("Reference image does not exist.")
                    desc = self.refs_table.item(row, 3).text().strip()
                    _save_subject_description(path, desc)
                    self.project.references = self._refs_from_table()
                    self.status.setText(f"Saved subject description: {Path(path).with_suffix('.json')}")
                except (OSError, ValueError) as exc:
                    QMessageBox.warning(self, "Could not save subject description", str(exc))
                return

    def _reference_role_changed(self, combo, role):
        source = next((r for r in range(self.refs_table.rowCount()) if self.refs_table.cellWidget(r, 2) is combo), -1)
        selected = {i.row() for i in self.refs_table.selectedIndexes()}
        if source in selected:
            for row in selected - {source}:
                widget = self.refs_table.cellWidget(row, 2)
                if isinstance(widget, QComboBox):
                    widget.blockSignals(True)
                    widget.setCurrentText(role)
                    widget.blockSignals(False)
        self.project.references = self._refs_from_table()

    def _populate_refs(self) -> None:
        self.refs_table.blockSignals(True); self.refs_table.setRowCount(0)
        for ref in self.project.references:
            row = self.refs_table.rowCount(); self.refs_table.insertRow(row); self.refs_table.setRowHeight(row, 92)
            use = QTableWidgetItem(""); use.setFlags(use.flags() | Qt.ItemIsUserCheckable); use.setCheckState(Qt.Checked if ref.enabled else Qt.Unchecked); self.refs_table.setItem(row, 0, use)
            preview = QLabel(self.refs_table); preview.setAlignment(Qt.AlignCenter); preview.setMinimumSize(112, 78); preview.setMaximumSize(112, 78)
            pix = QPixmap(ref.path) if ref.path and Path(ref.path).is_file() else QPixmap()
            if not pix.isNull():
                preview.setPixmap(pix.scaled(108, 74, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                preview.setToolTip(ref.path)
            else:
                preview.setText("No preview")
                preview.setToolTip("Missing or unreadable reference: " + str(ref.path))
            self.refs_table.setCellWidget(row, 1, preview)
            role_combo = QComboBox(self.refs_table)
            role_combo.addItems(list(REFERENCE_TYPES))
            role_combo.setCurrentText(_normalise_reference_kind(ref.kind))
            role_combo.setToolTip(
                "Character = reusable person/identity. Background / Location = recurring environment. Object / Prop = reusable item. "
                "Style / Mood = visual treatment. Picture / Composition anchor = use the image itself as framing/keyframe/shot-planning guidance."
            )
            self.refs_table.setCellWidget(row, 2, role_combo)
            role_combo.currentTextChanged.connect(lambda role, combo=role_combo: self._reference_role_changed(combo, role))
            desc_item = QTableWidgetItem(ref.description)
            desc_item.setToolTip(ref.description or "For characters: describe the individual appearance/identity traits that should stay distinct from other refs.")
            self.refs_table.setItem(row, 3, desc_item)
            name_item = QTableWidgetItem(ref.name); name_item.setToolTip(ref.name)
            path_item = QTableWidgetItem(ref.path); path_item.setToolTip(ref.path)
            self.refs_table.setItem(row, 4, name_item); self.refs_table.setItem(row, 5, path_item)
            save_button = QPushButton("Save", self.refs_table)
            save_button.setToolTip("Save description beside the image for reuse in other projects.")
            save_button.clicked.connect(lambda checked=False, button=save_button: self._save_reference_row(button))
            self.refs_table.setCellWidget(row, 6, save_button)
        self.refs_table.blockSignals(False)

    def _refs_from_table(self) -> List[ReferenceAsset]:
        refs: List[ReferenceAsset] = []
        for row in range(self.refs_table.rowCount()):
            def txt(col): return self.refs_table.item(row, col).text().strip() if self.refs_table.item(row, col) else ""
            role_widget = self.refs_table.cellWidget(row, 2)
            kind = _normalise_reference_kind(role_widget.currentText() if isinstance(role_widget, QComboBox) else txt(2))
            refs.append(ReferenceAsset(name=txt(4) or Path(txt(5)).stem, kind=kind, path=txt(5), description=txt(3), enabled=bool(self.refs_table.item(row,0) and self.refs_table.item(row,0).checkState() == Qt.Checked)))
        return refs

    # ---- one-click video clip workflow ----
    def create_video_clip(self) -> None:
        """Run the user-facing Music Clip workflow and enqueue the complete video.

        The standalone host routes its fixed bottom Generate button here while the
        Music Clip Creator tab is selected. Analysis/transcription/planning happen
        first; normal MiniMax queue jobs are then created for the physical shots,
        followed by one final trim/assembly queue job.
        """
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(self, "Music Clip Creator busy", "Wait for the current analysis or Whisper task to finish first.")
            return

        audio = self.edit_audio.text().strip()
        if not audio or not Path(audio).is_file():
            path, _ = self._pick_file(
                "song", "Select master song for the video clip", self.edit_audio.text(),
                "Audio (*.wav *.mp3 *.flac *.m4a *.aac *.ogg);;All files (*.*)"
            )
            if not path:
                return
            self.edit_audio.setText(path)
            if not self.edit_title.text().strip():
                self.edit_title.setText(Path(path).stem)
            audio = path

        self._pull_ui()
        self.project.audio_path = audio
        # Assistant-launched runs must use FrameVision's shared queue whenever possible
        # so the main app knows about every shot and the final assembly job.
        if bool(getattr(self, "_assistant_run", False)) and getattr(self, "check_framevision_queue", None) is not None:
            if not self.check_framevision_queue.isChecked():
                self.check_framevision_queue.setChecked(True)
        if self.project.use_hybrid_model:
            hybrid = Path(str(self.project.hybrid_model_path or "").strip())
            if not hybrid.is_file():
                self._notify_hybrid_fallback(str(hybrid))
        self._ensure_project_output_folder(reset_generated_state=True)
        self._write_assistant_handoff()
        self._one_click_active = True
        self._emit_music_clip_event("progress", message="Analyzing the song and its structure...")
        # Show the stage that is actually running; the user can still inspect/change tabs.
        self.tabs.setCurrentIndex(2)
        self._set_busy("Video clip: analyzing track structure...")
        self._run_worker(_analysis_task, self._one_click_analysis_done, audio, int(self.project.beat_sensitivity))

    def _one_click_start_worker_when_idle(self, fn, success, *args) -> None:
        # FunctionWorker emits its success signal immediately before QThread emits
        # finished. Wait for that tiny handoff window so chained one-click stages do
        # not trip the normal "A job is already running" protection.
        if self.worker is not None and self.worker.isRunning():
            QTimer.singleShot(60, lambda: self._one_click_start_worker_when_idle(fn, success, *args))
            return
        self._run_worker(fn, success, *args)

    def _one_click_analysis_done(self, result: AnalysisResult) -> None:
        self.project.analysis = result
        self._emit_music_clip_event("progress", message="Song analysis finished. Preparing timing and shot plan...")
        self._populate_analysis()
        self._write_autosave(force=True)

        if not bool(self.check_whisper_timing.isChecked()):
            self._one_click_build_plan_and_queue()
            return

        if _whisper_cpp_ready():
            self._emit_music_clip_event("progress", message="Transcribing lyrics for clip timing...")
            self._set_busy("Video clip: transcribing lyrics with Whisper.cpp...")
            self._one_click_start_worker_when_idle(_whisper_task, self._one_click_whisper_done, self.project.audio_path)
            return

        answer = QMessageBox.question(
            self,
            "Whisper.cpp not installed",
            "Lyric-aware timing is enabled, but portable Whisper.cpp Small is not installed yet.\n\n"
            "Download it now to presets/bin/whisper?\n\n"
            "Choose No to continue this video with beat/energy timing only.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._set_busy("Video clip: downloading portable Whisper.cpp Small...")
            self._one_click_start_worker_when_idle(_download_whisper_cpp_task, self._one_click_whisper_downloaded)
        else:
            # Do not accidentally reuse lyrics from an older song/session.
            self.project.lyrics = []
            self._populate_analysis()
            self._one_click_build_plan_and_queue()

    def _one_click_whisper_downloaded(self, _path: str) -> None:
        self._update_whisper_buttons()
        self._set_busy("Video clip: transcribing lyrics with Whisper.cpp...")
        self._one_click_start_worker_when_idle(_whisper_task, self._one_click_whisper_done, self.project.audio_path)

    def _one_click_whisper_done(self, lyrics: List[LyricSegment]) -> None:
        self.project.lyrics = list(lyrics or [])
        self._populate_analysis()
        self._write_autosave(force=True)
        self._one_click_build_plan_and_queue()

    def _one_click_build_plan_and_queue(self) -> None:
        self._emit_music_clip_event("progress", message="Building the locked MiniMax timing plan...")
        self.tabs.setCurrentIndex(3)
        self._pull_ui()
        self._ensure_project_output_folder(reset_generated_state=True)
        if self.project.analysis.duration <= 0:
            self.project.analysis.duration = probe_duration(self.project.audio_path)
        try:
            draft = deepcopy(self.project) if self.project.qwen_director else self.project
            draft.shots = build_shot_plan(draft)
            draft.reference_random_seed = self._next_job_seed() if self.project.randomize_reference_characters else -1
        except Exception as exc:
            self._one_click_active = False
            self._set_ready("Video clip timing plan failed.")
            QMessageBox.critical(self, "Video clip planning failed", str(exc))
            return

        if not draft.shots:
            self._one_click_active = False
            self._set_ready("No shots were created.")
            QMessageBox.warning(self, "No shots", "The Director did not create any shots for this track.")
            return

        self._emit_music_clip_event("progress", message="MiniMax timing is locked. The Music Director is planning the complete video...")
        self._set_busy("Music Director: creating whole-video concept and clip directions...")
        self._start_director(draft, one_click=True)

    def _one_click_music_director_done(self, result: Dict[str, Any]) -> None:
        if not self._accept_director(result):
            return
        used_llm = _apply_music_director_result(self.project, result)
        for shot in self.project.shots:
            shot.reference_names = _assign_music_shot_references(self.project, shot)
            shot.prompt = build_default_prompt(self.project, shot)
        self._populate_shots()
        self._populate_review()
        self._write_autosave(force=True)
        self._write_assistant_handoff()
        if used_llm:
            self._emit_music_clip_event("progress", message="Music Director finished. Building the MiniMax H3 generation queue...")
        else:
            warning = str((result or {}).get("warning") or "local LLM unavailable")
            self._emit_music_clip_event("progress", message=f"Music Director fallback used: {warning}. Building the MiniMax queue with deterministic prompts.")
        # FunctionWorker emits succeeded immediately before the QThread reports
        # finished. Queue/direct-generation startup must wait for that handoff.
        QTimer.singleShot(80, self._one_click_finish_plan_and_queue)

    def _one_click_finish_plan_and_queue(self) -> None:
        self.tabs.setCurrentIndex(4)
        self._sync_existing_generated_outputs()
        missing = [
            shot.index for shot in self.project.shots
            if not shot.output_path or not Path(shot.output_path).is_file() or shot.status == "Failed"
        ]

        if self._queue_mode_active():
            if not self._queue_ready():
                self._one_click_active = False
                self._set_ready("FrameVision queue unavailable. Generation stopped.")
                return
            if missing:
                self._queue_shots(missing)
            out_dir = Path(self.project.output_dir or OUTPUT_ROOT / _safe_stem(self.project.audio_path)).resolve()
            final_path = out_dir / f"{_safe_stem(self.project.title or self.project.audio_path)}_minimax_music_video.mp4"
            # Never enqueue assembly ahead of unfinished clip jobs.  This used to
            # be protected only for assistant/Telegram runs; normal GUI one-click
            # runs queued assembly immediately, which is unsafe on queue backends
            # that do not guarantee strict child-job ordering.  Use the same
            # output-ready gate for every one-click run.
            self._assistant_queue_assembly_when_ready = bool(missing)
            self._assistant_assembly_queued = False
            if not missing:
                self._queue_assembly()
                self._assistant_assembly_queued = True
            self._assistant_start_output_monitor(str(final_path))
            self._emit_music_clip_event(
                "progress",
                message=(f"Queued {len(missing)} clip{'s' if len(missing) != 1 else ''}. I will send each clip here as soon as it finishes, then assemble the final video." if missing else "All clips already exist. Final assembly is queued."),
                total=len(missing),
            )
            self._one_click_active = False
            self._set_ready(
                (f"Video clip queued: {len(missing)} shot{'s' if len(missing) != 1 else ''}; final assembly will queue after the clips finish."
                 if bool(getattr(self, "_assistant_run", False)) else
                 f"Video clip queued: {len(missing)} shot{'s' if len(missing) != 1 else ''} + final trim/assembly.")
                if missing else "All shot files already exist; final trim/assembly queued."
            )
            return

        self._one_click_active = False
        if missing:
            # A normal GUI "Create a video clip" run is a complete workflow, not
            # generation-only.  Arm final assembly for both GUI and assistant runs.
            self._one_click_assemble_after_generation = True
            self._generate_indices(missing)
        else:
            self._one_click_assemble_after_generation = False
            self._assemble()

    # ---- analysis ----
    def _require_audio(self) -> Optional[str]:
        path = self.edit_audio.text().strip()
        if not path or not Path(path).is_file(): QMessageBox.warning(self, "Song missing", "Select a readable master song first."); return None
        return path

    def _set_busy(self, text: str) -> None:
        self.progress.setRange(0, 0); self.status.setText(text)

    def _set_ready(self, text: str = "Ready.") -> None:
        self.progress.setRange(0, 1); self.progress.setValue(0); self.status.setText(text)

    def _run_worker(self, fn, success, *args) -> None:
        if self.worker is not None and self.worker.isRunning(): QMessageBox.information(self, "Busy", "A job is already running."); return
        self.worker = FunctionWorker(fn, *args); self.worker.progress.connect(self._worker_progress); self.worker.succeeded.connect(success); self.worker.failed.connect(self._worker_failed); self.worker.finished.connect(lambda: self.progress.setRange(0,1)); self.worker.start()

    def _worker_progress(self, text: str) -> None:
        marker = "__MINIMAX_SHOT_DONE__|"
        fail_marker = "__MINIMAX_SHOT_FAILED__|"
        fallback_marker = "__MINIMAX_HYBRID_FALLBACK__|"
        if text.startswith(fallback_marker):
            self._notify_hybrid_fallback(text[len(fallback_marker):].strip())
            return
        if text.startswith(marker):
            parts = text.split("|", 2)
            if len(parts) == 3:
                try:
                    index = int(parts[1]); output_path = parts[2]
                    for shot in self.project.shots:
                        if shot.index == index:
                            shot.output_path = output_path; shot.status = "Generated"; break
                    self._populate_review(select_index=index)
                    self.status.setText(f"Shot {index} finished. Continuing with the remaining shots...")
                    norm_path = str(Path(output_path).resolve()) if output_path else ""
                    if norm_path and norm_path not in self._assistant_emitted_clip_paths:
                        self._assistant_emitted_clip_paths.add(norm_path)
                        self._emit_music_clip_event("clip_done", shot_index=index, path=norm_path)
                    return
                except Exception:
                    pass
        elif text.startswith(fail_marker):
            parts = text.split("|", 2)
            if len(parts) >= 2:
                try:
                    index = int(parts[1])
                    for shot in self.project.shots:
                        if shot.index == index:
                            shot.status = "Failed"; break
                    self._populate_review(select_index=index)
                    self.status.setText(f"Shot {index} failed. Continuing with the remaining shots...")
                    log_path = parts[2] if len(parts) >= 3 else ""
                    self._emit_music_clip_event("clip_failed", shot_index=index, log_path=log_path)
                    return
                except Exception:
                    pass
        self.status.setText(text)

    def _worker_failed(self, message: str) -> None:
        if getattr(self, "_qwen_pending", None):
            self._qwen_pending = None
            self._one_click_active = False
            self._set_director_busy(False)
        # Never let a failed/cancelled one-click generation leave an armed
        # assembly flag that can fire on a later unrelated job.
        self._one_click_assemble_after_generation = False
        if hasattr(self, "btn_stop_generation"):
            self.btn_stop_generation.setEnabled(False)
        self._set_ready("Failed.")
        self._emit_music_clip_event("failed", message=str(message or "MiniMax Music Clip Creator failed."))
        if self.isVisible():
            QMessageBox.critical(self, "MiniMax Music Clip Creator", message)

    def _start_analysis(self) -> None:
        audio = self._require_audio()
        if not audio: return
        self._pull_ui(); self._ensure_project_output_folder(reset_generated_state=True); self._set_busy("Analyzing track..."); self._run_worker(_analysis_task, self._analysis_done, audio, self.spin_sensitivity.value())

    def _analysis_done(self, result: AnalysisResult) -> None:
        self.project.analysis = result; self._populate_analysis(); self._set_ready("Music analysis complete.")

    def _update_whisper_buttons(self) -> None:
        ready = _whisper_cpp_ready()
        if hasattr(self, "btn_whisper"):
            self.btn_whisper.setEnabled(ready)
            self.btn_whisper.setToolTip(
                "Transcribe the selected song with the portable multilingual Whisper.cpp Small model."
                if ready else "Download Whisper.cpp Small first."
            )
        if hasattr(self, "btn_download_whisper"):
            self.btn_download_whisper.setText("Whisper.cpp Small installed" if ready else "Download Whisper.cpp Small")
            self.btn_download_whisper.setEnabled(not ready)

    def _download_whisper_cpp(self) -> None:
        if _whisper_cpp_ready():
            self._update_whisper_buttons()
            return
        self._set_busy("Downloading Whisper.cpp Small multilingual...")
        self._run_worker(_download_whisper_cpp_task, self._whisper_download_done)

    def _whisper_download_done(self, _path: str) -> None:
        self._update_whisper_buttons()
        self._set_ready("Whisper.cpp Small multilingual installed in presets/bin/whisper.")

    def _start_whisper(self) -> None:
        if not _whisper_cpp_ready():
            QMessageBox.information(self, "Whisper.cpp not installed", "Use the Download Whisper.cpp Small button first. It will be stored in presets/bin/whisper.")
            return
        audio = self._require_audio()
        if not audio: return
        self._set_busy("Transcribing lyrics with standalone Whisper.cpp..."); self._run_worker(_whisper_task, self._whisper_done, audio)

    def _whisper_done(self, lyrics: List[LyricSegment]) -> None:
        self.project.lyrics = lyrics; self._populate_analysis(); self._set_ready(f"Whisper.cpp produced {len(lyrics)} cleaned lyric phrases for safe shot timing." if lyrics else "Whisper.cpp found no lyric phrases; instrumental planning will be used.")

    def _clear_lyrics(self) -> None:
        self.project.lyrics = []; self._populate_analysis(); self.status.setText("Lyrics cleared. Planner will use instrumental timing.")

    def _populate_analysis(self) -> None:
        a = self.project.analysis
        dur = a.duration or (probe_duration(self.project.audio_path) if self.project.audio_path else 0.0)
        self.label_duration.setText(f"Duration: {_fmt_time(dur)} ({dur:.2f} s)" if dur else "Duration: not analyzed")
        mode = "Whisper lyric timing" if (self.project.whisper_timing_enabled and self.project.lyrics) else ("Lyrics loaded / default timing" if self.project.lyrics else "Instrumental/default timing")
        if self.project.dance_timing:
            mode = "Dance / beat-priority timing"
        self.analysis_summary.setText(f"{mode} • {len(a.beats)} beat candidates • {len(a.sections)} energy sections • {len(self.project.lyrics)} cleaned Whisper phrases")
        self.lyrics_table.setRowCount(0)
        for seg in self.project.lyrics:
            r = self.lyrics_table.rowCount(); self.lyrics_table.insertRow(r); self.lyrics_table.setItem(r,0,QTableWidgetItem(_fmt_time(seg.start))); self.lyrics_table.setItem(r,1,QTableWidgetItem(_fmt_time(seg.end))); self.lyrics_table.setItem(r,2,QTableWidgetItem(seg.text))

    # ---- director ----
    def _create_plan(self) -> None:
        audio = self._require_audio()
        if not audio:
            return
        self._pull_ui()
        self._ensure_project_output_folder(reset_generated_state=True)
        if self.project.analysis.duration <= 0:
            self.project.analysis.duration = probe_duration(audio)
        try:
            draft = deepcopy(self.project) if self.project.qwen_director else self.project
            draft.shots = build_shot_plan(draft)
            draft.reference_random_seed = self._next_job_seed() if self.project.randomize_reference_characters else -1
        except Exception as exc:
            QMessageBox.critical(self, "Planning failed", str(exc))
            return
        self._set_busy("Music Director: creating whole-video concept and clip directions...")
        self._start_director(draft)

    def _set_director_busy(self, busy):
        for widget in (self.tabs, self.btn_create_video_clip, self.btn_generate_selected,
                       self.btn_generate_all, self.btn_assemble):
            widget.setEnabled(not busy)

    def _start_director(self, draft, one_click=False):
        if draft.qwen_director:
            if not one_click and self.worker is not None and self.worker.isRunning():
                QMessageBox.information(self, "Busy", "A job is already running.")
                return
            self._qwen_pending = (self.project, draft)
            self._set_director_busy(True)
            self._set_busy("Qwen4 · Planning scenes and choreography…")
        if one_click:
            self._one_click_start_worker_when_idle(_music_director_safe_task, self._one_click_music_director_done, draft)
        else:
            self._run_worker(_music_director_safe_task, self._music_director_done, draft)

    def _accept_director(self, result):
        pending = getattr(self, "_qwen_pending", None)
        if pending:
            self._qwen_pending = None
            self._set_director_busy(False)
            original, draft = pending
            if original is not self.project or not draft.shots or len(result.get("shots", [])) != len(draft.shots):
                self._one_click_active = False
                self._worker_failed("Project changed or incomplete Qwen4 plan. No prompts applied.")
                return False
            self.project.shots = draft.shots
            self.project.reference_random_seed = draft.reference_random_seed
        return True

    def _music_director_done(self, result: Dict[str, Any]) -> None:
        if not self._accept_director(result):
            return
        used_llm = _apply_music_director_result(self.project, result)
        for shot in self.project.shots:
            shot.reference_names = _assign_music_shot_references(self.project, shot)
            shot.prompt = build_default_prompt(self.project, shot)
        self._populate_shots()
        self._populate_review()
        self._write_autosave(force=True)
        if used_llm:
            concept = str((result or {}).get("concept_summary") or "").strip()
            suffix = f" Director concept: {concept}" if concept else ""
            director = "Qwen4" if self.project.qwen_director else "Planner"
            self._set_ready(f"Created {len(self.project.shots)} {director}-directed MiniMax shots.{suffix}")
        else:
            warning = str((result or {}).get("warning") or "local LLM unavailable")
            self._set_ready(f"Created {len(self.project.shots)} MiniMax shots with deterministic fallback. Music Director: {warning}.")

    def _rebuild_prompts(self) -> None:
        self._pull_ui()
        if self.project.qwen_director:
            if not self.project.shots:
                self._set_ready("Create a shot plan first to lock the song timing.")
                return
            self._start_director(deepcopy(self.project))
            return
        self.project.reference_random_seed = self._next_job_seed() if self.project.randomize_reference_characters else -1
        for shot in self.project.shots:
            shot.reference_names = _assign_music_shot_references(self.project, shot)
            shot.prompt = build_default_prompt(self.project, shot)
        self._populate_shots()
        self.status.setText("MiniMax-H3 prompts rebuilt from the locked Music Director plan; no new LLM plan was requested.")

    def _populate_shots(self) -> None:
        selected_index = None
        rows = sorted({i.row() for i in self.shot_table.selectedIndexes()})
        if rows and 0 <= rows[0] < len(self.project.shots):
            selected_index = self.project.shots[rows[0]].index
        self.shot_table.blockSignals(True); self.shot_table.setRowCount(0)
        select_row = -1
        for shot in self.project.shots:
            r = self.shot_table.rowCount(); self.shot_table.insertRow(r)
            values = [
                str(shot.index), f"{_fmt_time(shot.edit_start)} – {_fmt_time(shot.edit_end)}", f"{shot.edit_duration:.2f}s",
                str(shot.frames), f"{shot.generation_duration:.2f}s", shot.section, shot.lyrics,
                ", ".join(_fmt_time(x) for x in shot.internal_cuts), ", ".join(shot.reference_names), shot.prompt,
            ]
            for c, value in enumerate(values):
                item = QTableWidgetItem(value)
                if c not in (8, 9): item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.shot_table.setItem(r, c, item)
            self.shot_table.setRowHeight(r, 72)
            if selected_index == shot.index:
                select_row = r
        self.shot_table.blockSignals(False)
        if select_row >= 0:
            self.shot_table.selectRow(select_row)
        self._show_selected_shot_prompt()

    def _shot_table_item_changed(self, item: QTableWidgetItem) -> None:
        row = item.row()
        if not (0 <= row < len(self.project.shots)): return
        shot = self.project.shots[row]
        if item.column() == 8:
            allowed = {r.name for r in self._refs_from_table()}
            shot.reference_names = [x.strip() for x in item.text().split(",") if x.strip() in allowed][:9]
        elif item.column() == 9:
            shot.prompt = item.text().strip()
            if row in {i.row() for i in self.shot_table.selectedIndexes()}:
                self.shot_prompt_editor.blockSignals(True)
                self.shot_prompt_editor.setPlainText(shot.prompt)
                self.shot_prompt_editor.blockSignals(False)

    def _selected_director_shot(self) -> Optional[MusicShot]:
        rows = sorted({i.row() for i in self.shot_table.selectedIndexes()})
        if not rows or not (0 <= rows[0] < len(self.project.shots)):
            return None
        return self.project.shots[rows[0]]

    def _show_selected_shot_prompt(self) -> None:
        shot = self._selected_director_shot()
        self.shot_prompt_editor.blockSignals(True)
        if shot is None:
            self.shot_prompt_editor.clear()
            self.shot_prompt_editor.setPlaceholderText("Select a shot above to view or edit its complete MiniMax-H3 Ref2VA prompt.")
        else:
            self.shot_prompt_editor.setPlainText(shot.prompt or "")
        self.shot_prompt_editor.blockSignals(False)

    def _selected_shot_prompt_changed(self) -> None:
        self._commit_selected_shot_prompt()

    def _random_seed_mode_changed(self, checked: bool) -> None:
        self.project.random_seed_per_clip = bool(checked)
        self._update_job_seed_label()

    def _next_job_seed(self) -> int:
        return random.SystemRandom().randint(0, 2_147_483_647)

    def _ensure_job_seed(self) -> int:
        try:
            current = int(self.project.job_seed)
        except Exception:
            current = -1
        if current < 0:
            current = self._next_job_seed()
            self.project.job_seed = current
        return current

    def _prepare_generation_seeds(self, shot_indices: Sequence[int]) -> int:
        if self.project.random_seed_per_clip:
            _assign_random_clip_seeds(self.project.shots)
            return -1
        base_seed = self._ensure_job_seed()
        target_set = {int(x) for x in shot_indices}
        for shot in self.project.shots:
            if shot.seed < 0:
                # Default behavior: one random seed is chosen once for the full job
                # and reused for every shot unless the user manually overrides a row.
                shot.seed = base_seed
            elif shot.index in target_set and shot.seed >= 0:
                # Explicit per-shot retry seed override; keep it as entered.
                pass
        return base_seed

    def _review_table_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != 5:
            return
        row = item.row()
        if not (0 <= row < len(self.project.shots)):
            return
        shot = self.project.shots[row]
        text = (item.text() or "").strip()
        try:
            value = int(text) if text else -1
        except Exception:
            self.review_table.blockSignals(True)
            item.setText(str(shot.seed))
            self.review_table.blockSignals(False)
            QMessageBox.warning(self, "Invalid seed", "Seed must be an integer. Use -1 to reset to the current seed mode.")
            return
        if value < -1:
            self.review_table.blockSignals(True)
            item.setText(str(shot.seed))
            self.review_table.blockSignals(False)
            QMessageBox.warning(self, "Invalid seed", "Seed must be -1 or a non-negative integer.")
            return
        shot.seed = value
        if value >= 0:
            self.status.setText(f"Shot {shot.index} seed override set to {value}.")
        else:
            self.status.setText(f"Shot {shot.index} will receive a new random seed before generation." if self.project.random_seed_per_clip else f"Shot {shot.index} will follow the job seed.")
        self._update_job_seed_label()
        self._write_autosave(force=True)

    def _update_job_seed_label(self) -> None:
        if self.project.random_seed_per_clip:
            self.label_job_seed.setText("Random seed for every clip: ON (1–99,000,000). Saved seeds stay fixed; enter -1 for a new seed before generation.")
            return
        base = getattr(self.project, "job_seed", -1)
        if base is None or int(base) < 0:
            text = "Job seed: auto (first generation locks one random seed for the whole job). Edit a shot's Seed value below to override it for retries."
        else:
            overrides = sum(1 for s in self.project.shots if int(getattr(s, "seed", -1)) >= 0 and int(getattr(s, "seed", -1)) != int(base))
            if overrides:
                text = f"Job seed: {int(base)} ({overrides} shot override{'s' if overrides != 1 else ''}). Enter -1 in a shot row to follow the job seed again."
            else:
                text = f"Job seed: {int(base)}. All shots use this seed unless you enter a different value in the Seed column for a retry."
        self.label_job_seed.setText(text)

    # ---- generation / assembly ----
    def _sync_existing_generated_outputs(self) -> int:
        """Reconcile saved shot state with raw clips already present on disk."""
        if not self.project.shots:
            return 0
        out_dir = Path(self.project.output_dir or OUTPUT_ROOT / _safe_stem(self.project.audio_path)).resolve()
        raw_dir = out_dir / "raw_clips"
        found = 0
        for shot in self.project.shots:
            expected = raw_dir / f"shot_{shot.index:03d}.mp4"
            current = Path(shot.output_path) if shot.output_path else None
            if current is not None and current.is_file():
                if shot.status != "Generated":
                    shot.status = "Generated"
                found += 1
                continue
            if shot.status == "Queued" and current is not None:
                continue
            if expected.is_file():
                shot.output_path = str(expected)
                shot.status = "Generated"
                found += 1
            elif shot.status == "Generated":
                shot.output_path = ""
                shot.status = "Planned"
        return found

    def _populate_review(self, select_index: Optional[int] = None) -> None:
        self._sync_existing_generated_outputs()
        current_index = select_index
        if current_index is None:
            rows = sorted({i.row() for i in self.review_table.selectedIndexes()})
            if rows and 0 <= rows[0] < len(self.project.shots): current_index = self.project.shots[rows[0]].index
        self.review_table.blockSignals(True); self.review_table.setRowCount(0)
        select_row = -1
        for shot in self.project.shots:
            r = self.review_table.rowCount(); self.review_table.insertRow(r)
            vals = [str(shot.index), shot.status, str(shot.frames), f"{_fmt_time(shot.edit_start)}–{_fmt_time(shot.edit_end)}", shot.output_path, str(shot.seed)]
            for c, value in enumerate(vals):
                item = QTableWidgetItem(value)
                if c != 5:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.review_table.setItem(r, c, item)
            if current_index == shot.index: select_row = r
        self.review_table.blockSignals(False)
        self._update_job_seed_label()
        if select_row >= 0:
            self.review_table.selectRow(select_row)
        self._show_selected_clip_preview()

    def _selected_review_shot(self) -> Optional[MusicShot]:
        rows = sorted({i.row() for i in self.review_table.selectedIndexes()})
        if not rows or not (0 <= rows[0] < len(self.project.shots)): return None
        return self.project.shots[rows[0]]

    def _video_thumbnail(self, video_path: str) -> Optional[QPixmap]:
        path = Path(video_path)
        if not path.is_file(): return None
        ffmpeg = ffmpeg_path()
        if not ffmpeg: return None
        preview_dir = OUTPUT_ROOT / "_preview_cache"; preview_dir.mkdir(parents=True, exist_ok=True)
        key = f"{path.stem}_{int(path.stat().st_mtime_ns)}.jpg"
        thumb = preview_dir / key
        if not thumb.is_file():
            subprocess.run([ffmpeg, "-y", "-ss", "0.5", "-i", str(path), "-frames:v", "1", "-vf", "scale=640:-2", str(thumb)], capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if not thumb.is_file(): return None
        pix = QPixmap(str(thumb))
        return None if pix.isNull() else pix

    def _show_selected_clip_preview(self) -> None:
        if not hasattr(self, "review_preview"): return
        shot = self._selected_review_shot()
        if not shot:
            self.review_preview.setPixmap(QPixmap()); self.review_preview.setText("Select a generated shot to preview it."); return
        if not shot.output_path or not Path(shot.output_path).is_file():
            self.review_preview.setPixmap(QPixmap()); self.review_preview.setText(f"Shot {shot.index}: {shot.status or 'Not generated yet'}"); return
        pix = self._video_thumbnail(shot.output_path)
        if pix is None:
            self.review_preview.setPixmap(QPixmap()); self.review_preview.setText(f"Shot {shot.index} generated. Use Play selected clip to review it."); return
        self.review_preview.setText("")
        self.review_preview.setPixmap(pix.scaled(640, 260, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.review_preview.setToolTip(shot.output_path)

    def _play_selected_clip(self) -> None:
        shot = self._selected_review_shot()
        if not shot or not shot.output_path or not Path(shot.output_path).is_file():
            QMessageBox.information(self, "No clip", "Select a generated shot first."); return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(shot.output_path).resolve())))

    def _open_selected_clip_folder(self) -> None:
        shot = self._selected_review_shot()
        if not shot or not shot.output_path or not Path(shot.output_path).is_file():
            QMessageBox.information(self, "No clip", "Select a generated shot first."); return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(shot.output_path).resolve().parent)))

    def _framevision_queue_toggled(self, enabled: bool) -> None:
        self.project.use_framevision_queue = bool(enabled)
        if enabled:
            try:
                self._ensure_framevision_queue_adapter()
                self.status.setText("FrameVision queue enabled. New Music Clip jobs will be added to the shared queue.")
            except Exception as exc:
                self.status.setText("FrameVision queue unavailable. Direct generation is disabled.")
                QMessageBox.warning(self, "FrameVision queue unavailable", str(exc))
        else:
            self.status.setText("Direct generation enabled. Music Clip jobs will run immediately in this helper.")
        try:
            self._save_settings()
            self._write_autosave(force=True)
        except Exception:
            pass

    def _ensure_framevision_queue_adapter(self):
        """Resolve FrameVision's shared queue from inside this helper.

        Hosts may still inject an adapter, but the normal FrameVision helper does not
        need its importer/host patched just to use the queue.
        """
        if callable(self.queue_adapter):
            return self.queue_adapter
        try:
            from helpers.queue_adapter import enqueue_minimax_h3_job
        except Exception:
            try:
                from queue_adapter import enqueue_minimax_h3_job
            except Exception as exc:
                raise RuntimeError(f"FrameVision queue adapter is unavailable: {exc}") from exc

        def _submit(spec: Dict[str, Any]):
            qid = enqueue_minimax_h3_job(spec)
            if not qid:
                raise RuntimeError("FrameVision queue did not accept the MiniMax Music Clip job.")
            return qid

        self.queue_adapter = _submit
        return self.queue_adapter

    def _queue_mode_active(self) -> bool:
        return self.check_framevision_queue.isChecked()

    def _queue_ready(self) -> bool:
        # Adapter failures must never silently select direct generation.
        try:
            self._ensure_framevision_queue_adapter()
            return True
        except Exception as exc:
            self.status.setText("FrameVision queue unavailable. Generation stopped.")
            QMessageBox.warning(self, "FrameVision queue unavailable", str(exc))
            return False

    def _prepare_shot_queue_job(self, shot: MusicShot) -> Dict[str, Any]:
        # A retry/recreate must use what is visible in Director right now, not a
        # regenerated project-Idea prompt and not a stale autosave copy.
        self._commit_selected_shot_prompt()
        if self.project.use_tela:
            _tela_snapshot(self.project)
        if not self.project.use_tela and not MINIMAX_PY.is_file():
            raise RuntimeError(f"MiniMax environment Python not found: {MINIMAX_PY}")
        if not self.project.use_tela and not GENERATE_REF.is_file():
            raise RuntimeError("MiniMax Ref2VA launcher not found: helpers/generate_ref.py")
        if not Path(self.project.audio_path).is_file():
            raise RuntimeError("The project song file is missing.")
        self._ensure_project_output_folder(reset_generated_state=True)
        out_dir = Path(self.project.output_dir or OUTPUT_ROOT / _safe_stem(self.project.audio_path)).resolve()
        raw_dir = out_dir / "raw_clips"
        audio_dir = out_dir / "audio_chunks"
        raw_dir.mkdir(parents=True, exist_ok=True)
        audio_dir.mkdir(parents=True, exist_ok=True)
        audio_chunk = audio_dir / (f"shot_{shot.index:03d}_{uuid.uuid4().hex}.wav" if self.project.use_tela else f"shot_{shot.index:03d}.wav")
        _extract_audio_slice(self.project.audio_path, audio_chunk, shot.generation_start, shot.frames / FPS)
        out_path, used_retry_name = _recreate_output_path(raw_dir, shot.index)
        if self.project.use_tela and (shot.status == "Queued" or out_path.with_suffix(".generation.json").exists()):
            out_path = raw_dir / f"shot_{shot.index:03d}_retry_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.mp4"
            used_retry_name = True
        if used_retry_name:
            self.status.setText(
                f"Shot {shot.index}: recreation uses a new output file {out_path.name} so the existing clip can stay open."
            )
        refs_by_name = {r.name: r for r in self.project.references if r.enabled and Path(r.path).is_file()}
        selected_names = [n for n in shot.reference_names if n in refs_by_name]
        if not selected_names:
            selected_names = [n for n in auto_assign_references(self.project, shot) if n in refs_by_name]
        if not selected_names and refs_by_name:
            selected_names = [next(iter(refs_by_name))]
        selected = [refs_by_name[n] for n in selected_names[:9]]
        selected, ref_cleanup_notes = ([], []) if _generation_reference_mode(self.project) else _prepare_music_generation_references(self.project, selected, out_dir)
        for note in ref_cleanup_notes:
            self.status.setText(f"Shot {shot.index}: {note}")
        if _generation_reference_mode(self.project):
            selected = []
        generation_prompt = build_generation_prompt(self.project, shot, selected)
        generation_prompt, reference_args = _music_reference_payload(self.project, generation_prompt, selected, shot)
        shot.generation_prompt = generation_prompt

        # Persist the exact text handed to MiniMax for audit/debugging. This makes it
        # impossible to confuse the Director editor, autosave state, and actual queue prompt.
        prompt_sidecar = raw_dir / f"shot_{shot.index:03d}_prompt.txt"
        prompt_sidecar.write_text(generation_prompt, encoding="utf-8")
        _persist_project_manifest(self.project, snapshot_assets=False)

        width, height = RESOLUTION_PRESETS[self.project.resolution][self.project.aspect]
        actual_steps = int(self.project.steps)
        if self.project.use_tela:
            native, launch_env, actual_steps = _music_tela_command(self.project, shot, width, height, generation_prompt, selected, audio_chunk, out_path)
            queue_dir = out_dir / "_queue"
            queue_dir.mkdir(parents=True, exist_ok=True)
            snapshot = queue_dir / f"tela_shot_{shot.index:03d}_{uuid.uuid4().hex}.json"
            keys = ("TELA_MODELS", "COMFYUI_MODELS", "TELA_CACHE", "TELA_OUTPUT_DIR", "TELA_OVERWRITE", "NO_COLOR", "PATH")
            snapshot.write_text(json.dumps({"command": native, "env": {k: launch_env[k] for k in keys if k in launch_env}, "output": str(out_path)}, ensure_ascii=False, indent=2), encoding="utf-8")
            args = ["helpers/minimax_music_clip.py", "--queue-tela-shot", str(snapshot)]
        else:
            args = [
                "helpers/generate_ref.py",
                "--prompt", generation_prompt,
                "--width", str(width), "--height", str(height),
                "--frames", str(shot.frames), "--steps", str(self.project.steps),
                "--cfg", str(self.project.cfg), "--seed", str(shot.seed),
                "--shift", str(self.project.shift), "--audio-shift", str(self.project.audio_shift),
                "--ref-image-size", self.project.ref_image_size,
                "--ref-audio", str(audio_chunk),
                "--lock-source-audio-index", "1",
                "--output", str(out_path),
            ]
            hybrid_override: Optional[Path] = None
            if self.project.use_hybrid_model:
                hybrid = Path(str(self.project.hybrid_model_path or "").strip())
                if hybrid.is_file():
                    hybrid_override = hybrid.resolve()
                else:
                    hybrid_override = _find_music_hybrid_checkpoint()
                    if hybrid_override is None:
                        self._notify_hybrid_fallback(str(hybrid))
            else:
                hybrid_override = _find_music_hybrid_checkpoint()
            hybrid_override = _music_explicit_checkpoint(self.project) or hybrid_override
            if hybrid_override is not None:
                args += ["--ref2va-checkpoint", str(hybrid_override)]
            if self.project.vram_manager_enabled:
                args += ["--vram-manager-auto" if self.project.vram_auto_bypass else "--vram-manager"]
                args += [
                    "--vram-residency-engine", str(self.project.vram_residency_engine or "static"),
                    "--vram-runtime-free-gb", str(float(self.project.vram_runtime_free_gb)),
                    "--vram-text-headroom-gb", str(float(self.project.vram_text_headroom_gb)),
                    "--vram-diffusion-headroom-gb", str(float(self.project.vram_diffusion_headroom_gb)),
                    "--vram-offload-chunk-mb", str(int(self.project.vram_offload_chunk_mb)),
                    "--vram-max-resident-weights-gb", str(float(self.project.vram_max_resident_weights_gb)),
                    "--vram-block-check-interval", str(int(self.project.vram_block_check_interval)),
                    "--vram-async-streams", str(int(self.project.vram_async_streams)),
                    "--vram-video-vae-reserve-gb", str(float(self.project.vram_video_vae_reserve_gb)),
                    "--vram-audio-vae-reserve-gb", str(float(self.project.vram_audio_vae_reserve_gb)),
                    "--vram-residency-target-free-gb", str(float(self.project.vram_residency_target_free_gb)),
                    "--vram-residency-warmup-blocks", str(int(self.project.vram_residency_warmup_blocks)),
                    "--vram-residency-refill-interval", str(int(self.project.vram_residency_refill_interval)),
                ]
                args += ["--vram-residency-fill" if self.project.vram_residency_fill else "--no-vram-residency-fill"]
            if self.project.sage_attention:
                args += ["--sage-attention"]
            _append_music_engine_options(args, self.project)
            turbo_lora = str(self.project.turbo_lora_path or "").strip()
            turbo_path = Path(turbo_lora) if turbo_lora else None
            if turbo_path is None or not turbo_path.is_file():
                detected_turbo = _find_music_turbo_lora()
                if detected_turbo is not None:
                    turbo_path = detected_turbo
                    self.project.turbo_lora_path = str(detected_turbo)
                    self.edit_turbo_lora.setText(str(detected_turbo))
                elif turbo_lora:
                    raise RuntimeError(f"Turbo LoRA not found: {turbo_lora}")
            if turbo_path is not None and turbo_path.is_file():
                args += ["--lora", str(turbo_path.resolve()), "--lora-strength", str(float(self.project.turbo_lora_strength))]
            _append_optional_music_loras(args, self.project)
            _append_more_music_loras(args, self.project)
            args += reference_args
        out_path.with_suffix(".generation.json").write_text(json.dumps({"backend": "Tela" if self.project.use_tela else "Comfy", "command": native if self.project.use_tela else args}, ensure_ascii=False, indent=2), encoding="utf-8")
        shot.output_path = str(out_path)
        shot.status = "Queued"
        return {
            "args": args,
            "output": str(out_path),
            "label": f"Music Clip Shot {shot.index}: {(self.project.title or _safe_stem(self.project.audio_path))}",
            "frames": int(shot.frames),
            "steps": actual_steps,
            "music_generation_backend": "Tela" if self.project.use_tela else "Comfy",
            "seed": int(shot.seed),
            "resolution": f"{width} × {height}",
            "prompt": generation_prompt,
            "music_prompt_file": str(prompt_sidecar),
            "music_clip_job": True,
            "music_shot_index": int(shot.index),
            # Comfy retry is owned by the worker; Tela wrapper retries internally.
            # Both keep the retry inside the same queue item.
            "music_retry_once": not self.project.use_tela,
            "music_project_output": str(out_dir),
            "music_recreated_to_new_name": bool(used_retry_name),
            "assistant_origin": str(getattr(self, "_assistant_origin", "desktop_ui") or "desktop_ui"),
            "assistant_reply_target": str(getattr(self, "_assistant_origin", "desktop_ui") or "desktop_ui"),
            "telegram_chat_id": (str(getattr(self, "_assistant_remote_chat_id", "") or "")
                                 if str(getattr(self, "_assistant_origin", "") or "") == "telegram" else ""),
        }

    def _queue_shots(self, indices: Sequence[int]) -> None:
        if not self._queue_mode_active() or not self._queue_ready():
            return
        self._pull_ui()
        if self.project.use_tela:
            try:
                _tela_snapshot(self.project)
                self._show_music_tela_snapshot()
            except Exception as exc:
                QMessageBox.critical(self, "Tela settings", str(exc)); return
        self._prepare_generation_seeds(list(indices))
        by_index = {s.index: s for s in self.project.shots}
        queued = 0
        try:
            for index in indices:
                shot = by_index.get(int(index))
                if shot is None:
                    continue
                spec = self._prepare_shot_queue_job(shot)
                self.queue_adapter(spec)
                queued += 1
            self._populate_review(select_index=(int(indices[0]) if len(indices) == 1 else None))
            self._write_autosave(force=True)
            self.status.setText(f"Added {queued} Music Clip shot{'s' if queued != 1 else ''} to the MiniMax queue.")
        except Exception as exc:
            QMessageBox.critical(self, "Could not queue Music Clip shot", str(exc))

    def _queue_assembly(self) -> None:
        if not self._queue_mode_active() or not self._queue_ready():
            return
        self._pull_ui()
        self._sync_existing_generated_outputs()
        out_dir = Path(self.project.output_dir or OUTPUT_ROOT / _safe_stem(self.project.audio_path)).resolve()
        raw_dir = out_dir / "raw_clips"
        for shot in self.project.shots:
            expected = raw_dir / f"shot_{shot.index:03d}.mp4"
            if not shot.output_path:
                shot.output_path = str(expected)
        queue_dir = out_dir / "_queue"
        queue_dir.mkdir(parents=True, exist_ok=True)
        snapshot = queue_dir / f"assembly_project_{int(time.time() * 1000)}.json"
        snapshot.write_text(json.dumps(asdict(self.project), ensure_ascii=False, indent=2), encoding="utf-8")
        final = out_dir / f"{_safe_stem(self.project.title or self.project.audio_path)}_minimax_music_video.mp4"
        spec = {
            "args": ["helpers/minimax_music_clip.py", "--queue-assemble", str(snapshot)],
            "output": str(final),
            "label": f"Assemble Music Video: {(self.project.title or _safe_stem(self.project.audio_path))}",
            "frames": 0,
            "steps": 0,
            "seed": -1,
            "resolution": "Music assembly",
            "prompt": "Assemble trimmed Music Clip shots and mux the original master song.",
            "music_assembly": True,
            "music_project_output": str(out_dir),
            "assistant_origin": str(getattr(self, "_assistant_origin", "desktop_ui") or "desktop_ui"),
            "assistant_reply_target": str(getattr(self, "_assistant_origin", "desktop_ui") or "desktop_ui"),
            "telegram_chat_id": (str(getattr(self, "_assistant_remote_chat_id", "") or "")
                                 if str(getattr(self, "_assistant_origin", "") or "") == "telegram" else ""),
        }
        self.queue_adapter(spec)
        self.status.setText("Added final Music Clip assembly to the MiniMax queue.")

    def external_queue_updated(self, job: Optional[Dict[str, Any]] = None) -> None:
        """Called by the standalone host when its queue changes or a Music Clip job ends."""
        changed = self._sync_existing_generated_outputs()
        if changed or (job and (job.get("music_shot_index") or job.get("music_assembly"))):
            self._populate_review(select_index=(int(job.get("music_shot_index")) if job and job.get("music_shot_index") else None))
            self._write_autosave(force=True)
        if job and job.get("music_shot_index"):
            try:
                index = int(job.get("music_shot_index"))
            except Exception:
                index = 0
            output = str(job.get("output") or job.get("output_path") or "").strip()
            if output and Path(output).is_file():
                norm_path = str(Path(output).resolve())
                if norm_path not in self._assistant_emitted_clip_paths:
                    self._assistant_emitted_clip_paths.add(norm_path)
                    self._emit_music_clip_event("clip_done", shot_index=index, path=norm_path)
            else:
                status = str(job.get("status") or job.get("stage") or "").strip().lower()
                if status in {"failed", "error"}:
                    self._emit_music_clip_event("clip_failed", shot_index=index, message=str(job.get("error") or job.get("message") or "Queue job failed."))
        if job and job.get("music_assembly"):
            final = str(job.get("output") or job.get("output_path") or "").strip()
            if final and Path(final).is_file():
                self._emit_music_clip_event("final_done", path=str(Path(final).resolve()))

    def _generate_selected(self) -> None:
        rows = sorted({i.row() for i in self.review_table.selectedIndexes()})
        if not rows: QMessageBox.information(self, "Select shot", "Select a shot row first."); return
        indices = [self.project.shots[rows[0]].index]
        if self._queue_mode_active():
            self._queue_shots(indices)
            return
        self._generate_indices(indices)

    def _generate_all(self) -> None:
        self._sync_existing_generated_outputs()
        indices = [s.index for s in self.project.shots if not s.output_path or not Path(s.output_path).is_file() or s.status == "Failed"]
        if not indices: self.status.setText("All planned shots already have outputs."); return
        if self._queue_mode_active():
            self._queue_shots(indices)
            return
        self._generate_indices(indices)

    def _generate_indices(self, indices: List[int]) -> None:
        if not self.project.shots: QMessageBox.warning(self, "No plan", "Create a shot plan first."); return
        _GENERATION_CANCEL.clear()
        self.btn_stop_generation.setEnabled(True)
        self._pull_ui()
        self._ensure_project_output_folder(reset_generated_state=True)
        if self.project.use_tela:
            try:
                _tela_snapshot(self.project)
                self._show_music_tela_snapshot()
            except Exception as exc:
                self.btn_stop_generation.setEnabled(False)
                QMessageBox.critical(self, "Tela settings", str(exc)); return
        base_seed = self._prepare_generation_seeds(indices)
        selected_index = indices[0] if len(indices) == 1 else None
        self._populate_review(select_index=selected_index)
        seed_description = "individual clip seeds" if self.project.random_seed_per_clip else f"job seed {base_seed}"
        self._set_busy(f"Starting MiniMax Ref2VA generation... {seed_description}")
        self._write_autosave(force=True)
        self._run_worker(_generation_task, self._generation_done, self.project, indices)

    def _stop_generation(self) -> None:
        if self.worker is None or not self.worker.isRunning():
            self.btn_stop_generation.setEnabled(False)
            return
        _GENERATION_CANCEL.set()
        self.btn_stop_generation.setEnabled(False)
        self.status.setText("Stopping MiniMax generation...")
        _terminate_generation_process_tree()

    def _generation_done(self, results: List[Dict[str, Any]]) -> None:
        by_index = {s.index: s for s in self.project.shots}
        failures = []
        cancelled = False
        for result in results:
            shot = by_index.get(int(result.get("index", -1)))
            if not shot: continue
            if result.get("ok"):
                shot.output_path = str(result.get("output_path") or ""); shot.status = "Generated"
                if result.get("seed") is not None:
                    try:
                        shot.seed = int(result.get("seed"))
                    except Exception:
                        pass
            elif result.get("cancelled"):
                shot.status = "Planned"
                cancelled = True
            else:
                shot.status = "Failed"; failures.append(f"Shot {shot.index}: {result.get('message','failed')}")
        self.btn_stop_generation.setEnabled(False)
        self._populate_review()
        if cancelled or _GENERATION_CANCEL.is_set():
            self._one_click_assemble_after_generation = False
            self._set_ready("Generation stopped. Finished clips were kept; unfinished clips remain planned.")
        else:
            self._set_ready("Generation finished." if not failures else f"Generation finished with {len(failures)} failed shot(s).")
        self._write_assistant_handoff()
        if failures:
            self._one_click_assemble_after_generation = False
            self._emit_music_clip_event("error", message=f"Music Clip generation finished with {len(failures)} failed shot(s); final assembly was not started.")
            if self.isVisible():
                QMessageBox.warning(self, "Some shots failed", "\n\n".join(failures[:5]))
        elif bool(getattr(self, "_one_click_assemble_after_generation", False)) and not cancelled and not _GENERATION_CANCEL.is_set():
            self._one_click_assemble_after_generation = False
            self._emit_music_clip_event("progress", message="All clips are ready. Assembling the final music video...")
            # FunctionWorker emits succeeded before its QThread has fully stopped.
            # Calling _assemble() immediately here can therefore hit _run_worker()'s
            # "Busy" guard and silently leave a one-click job unassembled.  Wait
            # until the generation worker is genuinely idle before starting assembly.
            self._one_click_assemble_when_idle()

    def _one_click_assemble_when_idle(self) -> None:
        worker = getattr(self, "worker", None)
        if worker is not None and worker.isRunning():
            QTimer.singleShot(60, self._one_click_assemble_when_idle)
            return
        if _GENERATION_CANCEL.is_set():
            return
        self._assemble()

    def _assemble(self) -> None:
        if not self.project.shots: QMessageBox.warning(self, "No plan", "Create and generate the shot plan first."); return
        if self._queue_mode_active():
            self._queue_assembly()
            return
        self._pull_ui(); self._set_busy("Assembling final music video..."); self._run_worker(_assembly_task, self._assembly_done, self.project)

    def _assembly_done(self, path: str) -> None:
        self._set_ready(f"Final video saved: {path}")
        try:
            final_path = str(Path(path).resolve())
        except Exception:
            final_path = str(path or "")
        self._write_assistant_handoff()
        self._emit_music_clip_event("final_done", path=final_path)
        if self.isVisible():
            QMessageBox.information(self, "Finished", f"Final music video saved:\n{path}")

    def _open_output_folder(self) -> None:
        self._pull_ui()
        path = self._ensure_project_output_folder(reset_generated_state=False)
        path.mkdir(parents=True, exist_ok=True); QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))

    def _sync_music_engine_controls(self, enabled):
        enabled = bool(enabled)
        for name in ("combo_sampler", "combo_scheduler", "combo_ref_size", "edit_ref2va_model", "edit_text_encoder_model", "edit_video_vae_model", "edit_audio_vae_model", "check_hybrid_model", "check_vram_manager", "check_vram_auto_bypass", "check_sage", "check_sla", "check_spectrum", "check_sol"):
            getattr(self, name).setEnabled(not enabled)
        for button in getattr(self, "_music_model_buttons", []):
            button.setEnabled(not enabled)
        self.tela_controls.setVisible(enabled)
        self.tela_update_btn.setVisible(enabled)
        self._sync_hybrid_model_controls(self.check_hybrid_model.isChecked())

    def _sync_hybrid_model_controls(self, enabled: bool) -> None:
        enabled = bool(enabled) and not bool(getattr(self, "check_tela", None) and self.check_tela.isChecked())
        self.edit_hybrid_model.setEnabled(enabled)
        self.btn_hybrid_model.setEnabled(enabled)

    def _browse_hybrid_model(self) -> None:
        start = self.edit_hybrid_model.text().strip() or str(ROOT / "models" / "minimax_h3")
        path, _ = self._pick_file("hybrid_checkpoint", "Select hybrid MiniMax H3 checkpoint", start, "SafeTensors (*.safetensors);;All files (*.*)")
        if path:
            self.edit_hybrid_model.setText(path)
            self._pull_ui(); self._save_settings()

    def _show_music_tela_snapshot(self):
        self.label_tela_snapshot.setText("Tela uses Steps, CFG, Shift, Audio shift and LoRA controls below. Native sampler: Euler. Comfy attention controls do not apply.")

    def _browse_music_model(self, edit, label):
        path, _ = self._pick_file("model_" + label, "Select " + label, edit.text() or str(ROOT / "models" / "minimax_h3"), "SafeTensors (*.safetensors);;All files (*.*)")
        if path:
            edit.setText(path)

    def _browse_turbo_lora(self) -> None:
        start = self.edit_turbo_lora.text().strip()
        if start and Path(start).is_file():
            start = str(Path(start).parent)
        if not start:
            start = str(ROOT / "models" / "minimax_h3" / "loras")
        path, _ = self._pick_file("turbo_lora", "Select MiniMax Turbo / speed LoRA", start, "LoRA files (*.safetensors *.pt *.bin);;All files (*.*)")
        if path:
            self.edit_turbo_lora.setText(path)

    def _browse_extra_lora(self, slot: int) -> None:
        edit = self.edit_extra_lora1 if int(slot) == 1 else self.edit_extra_lora2
        start = edit.text().strip()
        if start and Path(start).is_file():
            start = str(Path(start).parent)
        if not start:
            start = str(ROOT / "models" / "minimax_h3" / "loras")
        path, _ = self._pick_file(f"extra_lora_{int(slot)}", f"Select MiniMax Extra LoRA {int(slot)}", start, "LoRA files (*.safetensors *.pt *.bin);;All files (*.*)")
        if path:
            edit.setText(path)
            self._pull_ui(); self._save_settings()

    # ---- working-session autosave ----
    def _autosave_payload(self, pull_ui: bool = True) -> Dict[str, Any]:
        """Return the complete recoverable working state.

        ``pull_ui`` must be False while *loading* a saved session. The widgets still
        contain their construction defaults at that point; pulling them would overwrite
        the just-restored project (idea text, references, LoRA, steps, etc.).
        """
        if pull_ui:
            self._pull_ui()
        return {
            "version": 2,
            "project_path": str(self.project_path or ""),
            "project": asdict(self.project),
        }

    def _load_autosave(self) -> bool:
        for source in (AUTOSAVE_PATH, AUTOSAVE_BACKUP_PATH):
            if not source.is_file(): continue
            try:
                data = json.loads(_read_text_tolerant(source))
                if not isinstance(data, dict): raise ValueError("Invalid session object")
                project_data = data.get("project", data)
                if not isinstance(project_data, dict) or not any(k in project_data for k in ("audio_path", "references", "shots")):
                    raise ValueError("Invalid project payload")
                project = self._project_from_dict(project_data)
                self.project = project
                self.project_path = str(data.get("project_path") or "")
                self._autosave_last_text = json.dumps(self._autosave_payload(pull_ui=False), ensure_ascii=False, sort_keys=True)
                self._autosave_primary_valid = source == AUTOSAVE_PATH
                if source == AUTOSAVE_BACKUP_PATH:
                    self.status.setText("Recovered previous Music Clip session from backup.")
                return True
            except Exception as exc:
                print(f"[music clip] Cannot restore {source}: {exc}", file=sys.stderr)
        self._autosave_primary_valid = False
        return False

    def _write_autosave(self, force: bool = False) -> None:
        if not self._autosave_ready: return
        try:
            self._commit_selected_shot_prompt()
            payload = self._autosave_payload()
            compare_text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
            if not force and compare_text == self._autosave_last_text:
                return
            AUTOSAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
            if AUTOSAVE_PATH.is_file():
                if self._autosave_primary_valid:
                    if compare_text != self._autosave_last_text:
                        backup_tmp = AUTOSAVE_BACKUP_PATH.with_name(AUTOSAVE_BACKUP_PATH.name + "." + uuid.uuid4().hex + ".tmp")
                        shutil.copyfile(AUTOSAVE_PATH, backup_tmp)
                        os.replace(backup_tmp, AUTOSAVE_BACKUP_PATH)
                else:
                    preserved = AUTOSAVE_PATH.with_name(AUTOSAVE_PATH.name + ".unrestored-" + uuid.uuid4().hex)
                    shutil.copyfile(AUTOSAVE_PATH, preserved)
            tmp = AUTOSAVE_PATH.with_name(AUTOSAVE_PATH.name + "." + uuid.uuid4().hex + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(str(tmp), str(AUTOSAVE_PATH))
            self._autosave_last_text = compare_text
            self._autosave_primary_valid = True
            # Once a real job folder exists, that folder owns a complete project manifest.
            # This makes Save / Save As unnecessary and lets Load Project reconstruct old jobs.
            _persist_project_manifest(self.project, snapshot_assets=True)
            # Generation preferences also survive deliberate New Project/session resets.
            self._save_settings()
        except Exception as exc:
            print(f"[music clip] Session autosave failed: {exc}", file=sys.stderr)
            self.status.setToolTip(f"Session autosave failed: {exc}")

    def _start_autosave(self) -> None:
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(1500)
        self._autosave_timer.timeout.connect(self._write_autosave)
        self._autosave_timer.start()
        # Create presets/setsave/minimax_music_clip.json immediately, even before
        # the first edit, so the persistence location is predictable.
        self._write_autosave(force=True)
        app = QApplication.instance()
        if app is not None:
            try:
                app.aboutToQuit.connect(lambda: self._write_autosave(force=True))
            except Exception:
                pass

    # ---- settings ----
    def _update_frame_label(self) -> None:
        frames = MUSIC_FRAME_GRID[self.slider_frames.value()]
        self.label_frames.setText(f"{frames} frames (~{frames / FPS:.2f} s)")

    def _load_settings(self) -> None:
        try:
            if SETTINGS_PATH.is_file():
                data = json.loads(_read_text_tolerant(SETTINGS_PATH))
                for key in ('use_tela', 'tela_settings_snapshot', 'sampler', 'scheduler', 'sol_attention', 'ref2va_model', 'text_encoder_model', 'video_vae_model', 'audio_vae_model', 'additional_loras'):
                    if key in data:
                        setattr(self.project, key, data[key])
                for key in ("dance_timing", "random_seed_per_clip", "instrumental_dance_action"):
                    setattr(self.project, key, bool(data.get(key, getattr(self.project, key))))
                self.project.output_dir = str(data.get("output_dir") or self.project.output_dir)
                self.project.resolution = str(data.get("resolution") or self.project.resolution)
                self.project.aspect = str(data.get("aspect") or self.project.aspect)
                self.project.max_frames = int(data.get("max_frames") or self.project.max_frames)
                self.project.steps = int(data.get("steps") or self.project.steps)
                for key in ("cfg", "shift", "audio_shift"):
                    if key in data:
                        setattr(self.project, key, float(data[key]))
                self.project.turbo_lora_path = str(data.get("turbo_lora_path") or self.project.turbo_lora_path)
                self.project.turbo_lora_strength = float(data.get("turbo_lora_strength", self.project.turbo_lora_strength))
                self.project.extra_lora1_path = str(data.get("extra_lora1_path") or self.project.extra_lora1_path)
                self.project.extra_lora1_strength = float(data.get("extra_lora1_strength", self.project.extra_lora1_strength))
                self.project.extra_lora2_path = str(data.get("extra_lora2_path") or self.project.extra_lora2_path)
                self.project.extra_lora2_strength = float(data.get("extra_lora2_strength", self.project.extra_lora2_strength))
                # Migration: older Music Clip Creator builds stored one vram_auto flag.
                if "vram_manager_enabled" in data:
                    self.project.vram_manager_enabled = bool(data.get("vram_manager_enabled"))
                    self.project.vram_auto_bypass = bool(data.get("vram_auto_bypass", True))
                elif "vram_auto" in data:
                    # Old checked state meant --vram-manager-auto; old unchecked state meant no manager.
                    self.project.vram_manager_enabled = bool(data.get("vram_auto"))
                    self.project.vram_auto_bypass = True
                for key in (
                    "vram_residency_engine", "vram_runtime_free_gb", "vram_text_headroom_gb",
                    "vram_diffusion_headroom_gb", "vram_offload_chunk_mb", "vram_max_resident_weights_gb",
                    "vram_block_check_interval", "vram_async_streams", "vram_video_vae_reserve_gb",
                    "vram_audio_vae_reserve_gb", "vram_residency_fill", "vram_residency_target_free_gb",
                    "vram_residency_warmup_blocks", "vram_residency_refill_interval",
                ):
                    if key in data:
                        setattr(self.project, key, data[key])
                self.project.use_hybrid_model = bool(data.get("use_hybrid_model", self.project.use_hybrid_model))
                self.project.hybrid_model_path = str(data.get("hybrid_model_path") or self.project.hybrid_model_path)
                self.project.sage_attention = bool(data.get("sage_attention", self.project.sage_attention))
                self.project.sla_attention = bool(data.get("sla_attention", getattr(self.project, "sla_attention", True)))
                self.project.spectrum = bool(data.get("spectrum", self.project.spectrum))
                self.project.fixed_cast_prompt_mode = bool(data.get("fixed_cast_prompt_mode", self.project.fixed_cast_prompt_mode))
                self.project.help_avoid_duplicates = bool(data.get("help_avoid_duplicates", self.project.help_avoid_duplicates))
                self.project.single_character_reference_per_clip = bool(data.get("single_character_reference_per_clip", self.project.single_character_reference_per_clip))
                self.project.unlimited_random_references = bool(data.get("unlimited_random_references", False))
                self.project.randomize_reference_characters = bool(data.get("randomize_reference_characters", self.project.randomize_reference_characters))
                self.project.qwen_director = bool(data.get("qwen_director", False))
                self.project.auto_fill_locations = bool(data.get("auto_fill_locations", getattr(self.project, "auto_fill_locations", False)))
                self.project.auto_fill_camera = bool(data.get("auto_fill_camera", getattr(self.project, "auto_fill_camera", False)))
                self.project.use_framevision_queue = bool(data.get("use_framevision_queue", getattr(self.project, "use_framevision_queue", True)))
                self.project.use_lanczos_x2_upsampling = bool(data.get("use_lanczos_x2_upsampling", getattr(self.project, "use_lanczos_x2_upsampling", False)))
        except Exception:
            pass

    def _save_settings(self) -> None:
        try:
            SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "output_dir": self.project.output_dir, "resolution": self.project.resolution, "aspect": self.project.aspect,
                "max_frames": self.project.max_frames, "steps": self.project.steps,
                "cfg": self.project.cfg, "shift": self.project.shift, "audio_shift": self.project.audio_shift,
                "use_tela": self.project.use_tela,
                "tela_settings_snapshot": self.project.tela_settings_snapshot,
                "sampler": self.project.sampler,
                "scheduler": self.project.scheduler,
                "sol_attention": self.project.sol_attention,
                "ref2va_model": self.project.ref2va_model,
                "text_encoder_model": self.project.text_encoder_model,
                "video_vae_model": self.project.video_vae_model,
                "audio_vae_model": self.project.audio_vae_model,
                "additional_loras": self.project.additional_loras,
                "dance_timing": self.project.dance_timing,
                "random_seed_per_clip": self.project.random_seed_per_clip,
                "instrumental_dance_action": self.project.instrumental_dance_action,
                "vram_manager_enabled": self.project.vram_manager_enabled, "vram_auto_bypass": self.project.vram_auto_bypass,
                "vram_residency_engine": self.project.vram_residency_engine,
                "vram_runtime_free_gb": self.project.vram_runtime_free_gb,
                "vram_text_headroom_gb": self.project.vram_text_headroom_gb,
                "vram_diffusion_headroom_gb": self.project.vram_diffusion_headroom_gb,
                "vram_offload_chunk_mb": self.project.vram_offload_chunk_mb,
                "vram_max_resident_weights_gb": self.project.vram_max_resident_weights_gb,
                "vram_block_check_interval": self.project.vram_block_check_interval,
                "vram_async_streams": self.project.vram_async_streams,
                "vram_video_vae_reserve_gb": self.project.vram_video_vae_reserve_gb,
                "vram_audio_vae_reserve_gb": self.project.vram_audio_vae_reserve_gb,
                "vram_residency_fill": self.project.vram_residency_fill,
                "vram_residency_target_free_gb": self.project.vram_residency_target_free_gb,
                "vram_residency_warmup_blocks": self.project.vram_residency_warmup_blocks,
                "vram_residency_refill_interval": self.project.vram_residency_refill_interval,
                "turbo_lora_path": self.project.turbo_lora_path, "turbo_lora_strength": self.project.turbo_lora_strength,
                "extra_lora1_path": self.project.extra_lora1_path, "extra_lora1_strength": self.project.extra_lora1_strength,
                "extra_lora2_path": self.project.extra_lora2_path, "extra_lora2_strength": self.project.extra_lora2_strength,
                "use_hybrid_model": self.project.use_hybrid_model, "hybrid_model_path": self.project.hybrid_model_path,
                "sage_attention": self.project.sage_attention, "sla_attention": self.project.sla_attention, "spectrum": self.project.spectrum,
                "fixed_cast_prompt_mode": self.project.fixed_cast_prompt_mode,
                "help_avoid_duplicates": self.project.help_avoid_duplicates,
                "single_character_reference_per_clip": self.project.single_character_reference_per_clip,
                "unlimited_random_references": self.project.unlimited_random_references,
                "randomize_reference_characters": self.project.randomize_reference_characters,
                "qwen_director": self.project.qwen_director,
                "auto_fill_locations": bool(getattr(self.project, "auto_fill_locations", False)),
                "auto_fill_camera": bool(getattr(self.project, "auto_fill_camera", False)),
                "use_framevision_queue": bool(getattr(self.project, "use_framevision_queue", True)),
                "use_lanczos_x2_upsampling": bool(getattr(self.project, "use_lanczos_x2_upsampling", False)),
            }
            SETTINGS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass


class MiniMaxMusicClipWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MiniMax H3 Music Clip Creator")
        self.resize(1500, 900)
        self.setCentralWidget(MiniMaxMusicClipWidget(self))


def install_minimax_music_clip_tool(parent: QWidget, container: QWidget, queue_adapter=None) -> MiniMaxMusicClipWidget:
    """Small integration hook for FrameVision/standalone hosts."""
    widget = MiniMaxMusicClipWidget(container, queue_adapter=queue_adapter)
    layout = container.layout()
    if layout is None:
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(widget)
    return widget


def _queue_cli_main(argv: Sequence[str]) -> Optional[int]:
    if "--queue-tela-shot" in argv:
        try:
            pos = list(argv).index("--queue-tela-shot")
            data = json.loads(_read_text_tolerant(argv[pos + 1]))
            cmd = data["command"]
            env = os.environ.copy(); env.update(data["env"])
            print("Tela command: " + subprocess.list2cmdline(cmd), flush=True)
            output = Path(data["output"])
            if output.exists():
                raise RuntimeError(f"Tela output already exists: {output}")
            for attempt in (1, 2):
                cp = subprocess.run(cmd, cwd=str(Path(cmd[0]).parent), env=env)
                if cp.returncode == 0 and output.is_file() and output.stat().st_size > 0:
                    break
                if output.exists():
                    output.unlink()
                if attempt == 2:
                    return cp.returncode or 2
                print("Tela shot failed; retrying once with the same saved seed.", flush=True)
            print(f"Saved: {output}", flush=True)
            return 0
        except Exception as exc:
            print(f"Tela music shot failed: {exc}", file=sys.stderr, flush=True)
            return 2
    if "--queue-assemble" not in argv:
        return None
    try:
        pos = list(argv).index("--queue-assemble")
        project_path = Path(argv[pos + 1]).resolve()
        data = json.loads(_read_text_tolerant(project_path))
        project = MiniMaxMusicClipWidget._project_from_dict(data)
        result = _assembly_task(lambda text: print(text, flush=True), project)
        print(f"Saved final music video: {result}", flush=True)
        return 0
    except Exception as exc:
        print(f"Music Clip assembly failed: {exc}", file=sys.stderr, flush=True)
        return 2


def main() -> int:
    cli_rc = _queue_cli_main(sys.argv[1:])
    if cli_rc is not None:
        return cli_rc
    app = QApplication.instance() or QApplication(sys.argv)
    win = MiniMaxMusicClipWindow(); win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
