from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import queue
import wave
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QListWidget,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QDoubleSpinBox,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)


# -----------------------------------------------------------------------------
# Paths / constants
# -----------------------------------------------------------------------------

HELPER_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = HELPER_DIR.parent
AUDIOCPP_DIR = PROJECT_ROOT / "presets" / "bin" / "audio"
AUDIOCPP_EXE = AUDIOCPP_DIR / "audiocpp_cli.exe"
ARIA2_EXE = PROJECT_ROOT / "presets" / "bin" / "aria2c.exe"
MODEL_DIR = PROJECT_ROOT / "models" / "yue2"
SETTINGS_PATH = PROJECT_ROOT / "presets" / "setsave" / "yue2.json"
PRESETS_PATH = PROJECT_ROOT / "presets" / "setsave" / "yue2_presets.json"
LOG_DIR = PROJECT_ROOT / "logs"
OUTPUT_DIR = PROJECT_ROOT / "output" / "yue2"
TEMP_DIR = PROJECT_ROOT / "temp"
SHEETSAGE_ENV = PROJECT_ROOT / "environments" / ".yue2_sheetsage2"
SHEETSAGE_MODEL_DIR = MODEL_DIR / "SheetSage2"
SHEETSAGE_PYTHON = SHEETSAGE_ENV / "Scripts" / "python.exe" if os.name == "nt" else SHEETSAGE_ENV / "bin" / "python"
SHEETSAGE_INFER = SHEETSAGE_MODEL_DIR / "infer.py"

GITHUB_REPO = "0xShug0/audio.cpp"
GITHUB_API = f"https://api.github.com/repos/{GITHUB_REPO}"
HF_MODEL_PAGE = "https://huggingface.co/audio-cpp/Yue2-3B-GGUF"

DEFAULT_LYRICS = """[Verse]\nSoft morning light is touching the window.\nI hear the city waking below.\n\n[Chorus]\nStay with the rhythm let it carry us home.\nSing with the sunrise we are never alone."""
DEFAULT_STYLE = "English, indie pop, bright acoustic guitar, soft drums, warm lead vocal, polished demo mix"

DEFAULTS = {
    "use_framevision_queue": False,
    "model_gguf": "",
    "vae_gguf": "",
    "threads": 8,
    "steps": 32,
    "seed": -1,
    "duration_seconds": 180,
    "instrumental_generate": False,
    "instrumental_cover": False,
    "instrumental_score": False,
    "backend": "cuda",
    "output_dir": str(OUTPUT_DIR),
    "output_format": "wav",
    "last_abc": "",
    "cover_source_audio": "",
    "last_style": DEFAULT_STYLE,
    "last_lyrics": DEFAULT_LYRICS,
    "log_cli": True,
    "cfg_auto": True,
    "cfg_scale": 1.01,
    "abc_temperature": 0.7,
    "abc_top_p": 0.9,
    "abc_top_k": 30,
    "abc_repetition_penalty": 1.005,
    "abc_penalty_window": 100,
    "abc_min_tokens": 32,
    "abc_max_tokens": 4096,
    "semantic_temperature": 1.0,
    "semantic_top_p": 0.95,
    "semantic_top_k": 100,
    "semantic_repetition_penalty": 1.2,
    "semantic_penalty_window": 50,
    "semantic_min_tokens": 200,
    "semantic_max_tokens": 9000,
    "weight_type": "native",
    "model_weight_type": "native",
    "vae_weight_type": "native",
    "model_weight_context_mb": 6144,
    "vae_weight_context_mb": 1536,
    "ar_prefill_graph_arena_mb": 4096,
    "ar_decode_graph_arena_mb": 1536,
    "nar_graph_arena_mb": 6144,
    "vae_graph_arena_mb": 1536,
}


# -----------------------------------------------------------------------------
# Small helpers
# -----------------------------------------------------------------------------

# YuE2 semantic audio runs at roughly 50 semantic tokens per second.  The
# duration-enabled Gradio implementations use the semantic token budget as the
# duration controller, then trim the decoded audio to the requested sample
# count.  Keep a small overshoot margin so EOS / boundary effects do not leave
# the rendered WAV short of the requested duration.
YUE2_SEMANTIC_TOKENS_PER_SECOND = 50.0
YUE2_DURATION_OVERSHOOT = 1.08
YUE2_MAX_DURATION_SECONDS = 360


def _duration_token_budget(seconds: int) -> int:
    seconds = max(1, min(YUE2_MAX_DURATION_SECONDS, int(seconds)))
    tokens = int(round(seconds * YUE2_SEMANTIC_TOKENS_PER_SECOND * YUE2_DURATION_OVERSHOOT))
    return max(1, min(24576, tokens))


def _trim_wav_with_wave(path: Path, seconds: int) -> tuple[bool, str]:
    """Trim a PCM WAV to an exact frame count using only the stdlib."""
    temp = path.with_suffix(path.suffix + ".duration_tmp.wav")
    try:
        with wave.open(str(path), "rb") as src:
            channels = src.getnchannels()
            sampwidth = src.getsampwidth()
            framerate = src.getframerate()
            comptype = src.getcomptype()
            compname = src.getcompname()
            available = src.getnframes()
            wanted = int(round(float(seconds) * framerate))
            if wanted <= 0:
                return False, "invalid target duration"
            if available < wanted:
                return False, f"render is short ({available / framerate:.3f}s < {seconds}s)"
            frames = src.readframes(wanted)
        with wave.open(str(temp), "wb") as dst:
            dst.setnchannels(channels)
            dst.setsampwidth(sampwidth)
            dst.setframerate(framerate)
            dst.setcomptype(comptype, compname)
            dst.writeframes(frames)
        os.replace(temp, path)
        return True, f"{seconds}.000s at {framerate} Hz"
    except Exception as exc:
        try:
            temp.unlink(missing_ok=True)
        except Exception:
            pass
        return False, str(exc)


def _find_ffmpeg() -> Optional[Path]:
    found = shutil.which("ffmpeg")
    if found:
        return Path(found)
    candidates = (
        PROJECT_ROOT / "presets" / "bin" / "ffmpeg.exe",
        PROJECT_ROOT / "presets" / "bin" / "ffmpeg" / "ffmpeg.exe",
        PROJECT_ROOT / "tools" / "ffmpeg" / "ffmpeg.exe",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _trim_wav_exact(path: Path, seconds: int) -> tuple[bool, str]:
    """Trim the generated WAV to exactly the requested duration."""
    ok, detail = _trim_wav_with_wave(path, seconds)
    if ok:
        return True, detail

    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        return False, f"stdlib WAV trim failed ({detail}); ffmpeg was not found"

    temp = path.with_suffix(path.suffix + ".duration_tmp.wav")
    try:
        result = subprocess.run(
            [
                str(ffmpeg), "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(path),
                "-t", f"{float(seconds):.6f}",
                "-c:a", "pcm_s16le",
                str(temp),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode != 0 or not temp.is_file():
            temp.unlink(missing_ok=True)
            return False, (result.stderr or "ffmpeg trim failed").strip()
        os.replace(temp, path)
        return True, f"{seconds}.000s (ffmpeg)"
    except Exception as exc:
        try:
            temp.unlink(missing_ok=True)
        except Exception:
            pass
        return False, str(exc)


def _convert_wav_to_mp3_320(path: Path) -> tuple[bool, str, Optional[Path]]:
    """Convert a generated WAV to constant-bitrate 320 kbps MP3 using FFmpeg.

    The WAV is removed only after FFmpeg reports success and the MP3 exists.
    """
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        return False, "ffmpeg was not found", None
    mp3_path = path.with_suffix(".mp3")
    temp = mp3_path.with_suffix(".tmp.mp3")
    try:
        if temp.exists():
            temp.unlink()
        result = subprocess.run(
            [
                str(ffmpeg), "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(path), "-map_metadata", "0", "-vn",
                "-c:a", "libmp3lame", "-b:a", "320k",
                str(temp),
            ],
            capture_output=True, text=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if result.returncode != 0 or not temp.is_file():
            if temp.exists():
                temp.unlink()
            return False, (result.stderr or "ffmpeg MP3 conversion failed").strip(), None
        os.replace(temp, mp3_path)
        path.unlink()
        return True, "MP3 320 kbps", mp3_path
    except Exception as exc:
        try:
            if temp.exists():
                temp.unlink()
        except Exception:
            pass
        return False, str(exc), None


def _ensure_dirs() -> None:
    for path in (AUDIOCPP_DIR, MODEL_DIR, SETTINGS_PATH.parent, LOG_DIR, OUTPUT_DIR, TEMP_DIR, SHEETSAGE_ENV.parent):
        path.mkdir(parents=True, exist_ok=True)


def _read_json(path: Path, fallback: dict[str, Any]) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            merged = dict(fallback)
            merged.update(data)
            return merged
    except Exception:
        pass
    return dict(fallback)


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _safe_filename(text: str) -> str:
    cleaned = "".join(c if c.isalnum() or c in "-_" else "_" for c in text.strip())
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    return cleaned[:64] or "yue2"


def _find_first(patterns: Iterable[str], root: Path) -> Optional[Path]:
    candidates: list[Path] = []
    for pattern in patterns:
        candidates.extend(root.rglob(pattern))
    files = [p for p in candidates if p.is_file()]
    if not files:
        return None
    files.sort(key=lambda p: (len(str(p)), str(p).lower()))
    return files[0]


def _auto_model_defaults() -> tuple[str, str]:
    model = _find_first(("*q4_0*.gguf", "*q8_0*.gguf", "*bf16*.gguf"), MODEL_DIR)
    vae = _find_first(("*vae*f16*.gguf", "*vae*f32*.gguf"), MODEL_DIR)
    return (str(model) if model else "", str(vae) if vae else "")


def _headers(*, artifact_download: bool = False) -> dict[str, str]:
    headers = {
        "User-Agent": "FrameVision-YuE2-Helper/1.1",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    # GitHub Actions artifact archive endpoints require authentication even for
    # public repositories. Honour an existing token without ever requiring one.
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token and artifact_download:
        headers["Authorization"] = f"Bearer {token.strip()}"
    return headers


def _url_json(url: str, timeout: int = 30) -> Any:
    request = urllib.request.Request(url, headers=_headers())
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _download(
    url: str,
    destination: Path,
    progress_cb=None,
    timeout: int = 120,
    *,
    artifact_download: bool = False,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    control = partial.with_name(partial.name + ".aria2")
    # Authenticated Actions endpoints stay on urllib; never expose tokens in argv.
    if ARIA2_EXE.is_file() and not artifact_download:
        args = [str(ARIA2_EXE), "--no-conf=true", "--continue=true", "--max-connection-per-server=8",
                "--split=8", "--min-split-size=4M", "--max-tries=3", "--retry-wait=3",
                "--connect-timeout=20", "--timeout=60", "--allow-overwrite=true",
                "--auto-file-renaming=false", "--summary-interval=3", "--console-log-level=warn",
                "--dir=" + str(destination.parent), "--out=" + partial.name, url]
        try:
            with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace",
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
                for line in proc.stdout:
                    if progress_cb and line.strip():
                        progress_cb(line.strip())
                code = proc.wait()
            if code == 0 and partial.is_file() and not control.exists():
                os.replace(partial, destination)
                return
            if progress_cb: progress_cb(f"aria2 exit {code}; using built-in downloader")
        except OSError as exc:
            if progress_cb: progress_cb(f"aria2 unavailable: {exc}; using built-in downloader")
    partial.unlink(missing_ok=True)
    control.unlink(missing_ok=True)
    request = urllib.request.Request(url, headers=_headers(artifact_download=artifact_download))
    with urllib.request.urlopen(request, timeout=timeout) as response, partial.open("wb") as out:
        total = int(response.headers.get("Content-Length", "0") or 0)
        done = 0
        last = 0.0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk: break
            out.write(chunk)
            done += len(chunk)
            if progress_cb and time.monotonic() - last >= 3:
                progress_cb(f"Downloaded {done / 1048576:.0f} MiB" + (f" / {total / 1048576:.0f} MiB" if total else ""))
                last = time.monotonic()
        if total and done != total:
            raise IOError(f"Incomplete download: {done}/{total} bytes")
    os.replace(partial, destination)


def _nightly_link_url(run_id: int, artifact_name: str) -> str:
    # nightly.link mirrors public GitHub Actions artifacts without requiring the
    # user to sign in to GitHub. Artifact names in the Actions API do not carry
    # the .zip suffix, while nightly.link expects it.
    safe_name = urllib.parse.quote(artifact_name.rstrip('/'), safe='._-')
    if not safe_name.lower().endswith('.zip'):
        safe_name += '.zip'
    return f"https://nightly.link/{GITHUB_REPO}/actions/runs/{run_id}/{safe_name}"


def _flatten_copy(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    # GitHub action/release zips may contain files directly or one/more wrapper dirs.
    for path in source.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(source)
        parts = list(rel.parts)
        # Strip wrapper folders until a runtime-looking level is reached.
        while len(parts) > 1 and parts[0].lower() in {"bin", "release", "audio", "audiocpp", "artifact"}:
            parts.pop(0)
        target = destination.joinpath(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def _runtime_has_yue2(exe: Path) -> tuple[bool, str]:
    if not exe.exists():
        return False, "audiocpp_cli.exe is missing"
    commands = [
        [str(exe), "--list-loaders", "--json"],
        [str(exe), "--help"],
    ]
    combined = ""
    for command in commands:
        try:
            proc = subprocess.run(
                command,
                cwd=str(exe.parent),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=25,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            combined += "\n" + (proc.stdout or "")
            if "yue2" in combined.lower():
                return True, "YuE2 loader detected"
        except Exception as exc:
            combined += f"\n{exc}"
    return False, "Downloaded audio.cpp build does not advertise the YuE2 loader"


class SafeComboBox(QComboBox):
    def wheelEvent(self, event):  # noqa: N802
        event.ignore()


class SafeSpinBox(QSpinBox):
    def wheelEvent(self, event):  # noqa: N802
        event.ignore()


class SafeDoubleSpinBox(QDoubleSpinBox):
    def wheelEvent(self, event):  # noqa: N802
        event.ignore()



def _find_uv() -> Optional[Path]:
    candidates = [
        PROJECT_ROOT / "presets" / "bin" / "uv.exe",
        PROJECT_ROOT / "presets" / "bin" / "uv" / "uv.exe",
        PROJECT_ROOT / "uv.exe",
    ]
    found = shutil.which("uv")
    if found:
        candidates.insert(0, Path(found))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _sheetsage_ready() -> bool:
    return SHEETSAGE_PYTHON.is_file() and SHEETSAGE_INFER.is_file()


def _sheetsage_hf_env() -> dict[str, str]:
    """Run SheetSage2 public-model downloads without using the user's HF login.

    SheetSage2 and its MERT parent are public repositories.  An expired token in
    the user's global Hugging Face cache must therefore not be allowed to break
    transcription.  Disabling implicit-token use keeps the user's login intact
    for other applications while these subprocesses access public files
    anonymously.
    """
    env = os.environ.copy()
    for key in (
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
    ):
        env.pop(key, None)
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    return env


class SheetSageInstallThread(QThread):
    message = Signal(str)
    finished_ok = Signal(bool, str)

    def _run(self, args: list[str], cwd: Optional[Path] = None) -> None:
        self.message.emit("[SheetSage2] " + " ".join(map(str, args)))
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = subprocess.Popen(
            [str(x) for x in args], cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", creationflags=flags,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                self.message.emit(line)
        code = proc.wait()
        if code != 0:
            raise RuntimeError(f"Command failed with exit code {code}: {' '.join(map(str, args))}")

    def run(self) -> None:
        try:
            SHEETSAGE_ENV.parent.mkdir(parents=True, exist_ok=True)
            SHEETSAGE_MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
            uv = _find_uv()
            if not SHEETSAGE_PYTHON.is_file():
                if uv:
                    self.message.emit("[SheetSage2] Creating isolated Python 3.11 environment with UV and seeded packaging tools...")
                    self._run([str(uv), "venv", str(SHEETSAGE_ENV), "--python", "3.11", "--seed"])
                elif os.name == "nt" and shutil.which("py"):
                    self.message.emit("[SheetSage2] UV not found; using Windows Python launcher for Python 3.11...")
                    self._run(["py", "-3.11", "-m", "venv", str(SHEETSAGE_ENV)])
                else:
                    raise RuntimeError(
                        "Python 3.11 is required for SheetSage2. Install UV or Python 3.11, then retry."
                    )
            py = str(SHEETSAGE_PYTHON)

            # A UV-created environment can exist without an importable pip module when
            # it was previously created without --seed. Repair such environments through
            # uv pip, which does not depend on pip already being installed inside the venv.
            if uv:
                self.message.emit("[SheetSage2] Bootstrapping packaging tools with UV...")
                self._run([str(uv), "pip", "install", "--python", py, "--upgrade", "pip", "wheel", "setuptools"])
                self._run([str(uv), "pip", "install", "--python", py, "huggingface-hub==0.36.0", "hf_transfer"])
            else:
                try:
                    self._run([py, "-m", "ensurepip", "--upgrade"])
                except Exception:
                    pass
                self._run([py, "-m", "pip", "install", "--upgrade", "pip", "wheel", "setuptools"])
                self._run([py, "-m", "pip", "install", "huggingface-hub==0.36.0", "hf_transfer"])
            if not SHEETSAGE_INFER.is_file():
                self.message.emit("[SheetSage2] Downloading official m-a-p/SheetSage2 model snapshot...")
                code = (
                    "from huggingface_hub import snapshot_download; "
                    f"snapshot_download('m-a-p/SheetSage2', local_dir=r'{str(SHEETSAGE_MODEL_DIR)}')"
                )
                env = _sheetsage_hf_env()
                env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
                self.message.emit("[SheetSage2] Hugging Face public downloads: anonymous mode (saved login ignored).")
                flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                proc = subprocess.Popen([py, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, encoding="utf-8", errors="replace", env=env, creationflags=flags)
                assert proc.stdout is not None
                for line in proc.stdout:
                    if line.strip(): self.message.emit(line.rstrip())
                if proc.wait() != 0:
                    raise RuntimeError("SheetSage2 model download failed")
            self.message.emit("[SheetSage2] Installing the official CUDA 12.6 PyTorch stack...")
            req = SHEETSAGE_MODEL_DIR / "requirements.txt"
            if not req.is_file():
                raise RuntimeError(f"Missing SheetSage2 requirements file: {req}")
            if uv:
                self._run([str(uv), "pip", "install", "--python", py, "torch==2.8.0", "torchaudio==2.8.0", "--index-url", "https://download.pytorch.org/whl/cu126"])
                self._run([str(uv), "pip", "install", "--python", py, "-r", str(req)])
            else:
                self._run([py, "-m", "pip", "install", "torch==2.8.0", "torchaudio==2.8.0", "--index-url", "https://download.pytorch.org/whl/cu126"])
                self._run([py, "-m", "pip", "install", "-r", str(req)])
            if not _sheetsage_ready():
                raise RuntimeError("SheetSage2 installation finished but infer.py or the isolated Python environment is missing")
            self.finished_ok.emit(True, "SheetSage2 is installed and ready for audio-to-ABC transcription.")
        except Exception as exc:
            self.finished_ok.emit(False, str(exc))


class SheetSageTranscribeThread(QThread):
    message = Signal(str)
    finished_ok = Signal(bool, str, str)

    def __init__(self, source_audio: str, output_dir: str, parent=None):
        super().__init__(parent)
        self.source_audio = source_audio
        self.output_dir = output_dir

    def run(self) -> None:
        try:
            if not _sheetsage_ready():
                raise RuntimeError("SheetSage2 is not installed yet")
            source = Path(self.source_audio)
            if not source.is_file():
                raise RuntimeError(f"Source audio not found: {source}")
            out = Path(self.output_dir)
            if out.exists():
                shutil.rmtree(out, ignore_errors=True)
            out.mkdir(parents=True, exist_ok=True)
            args = [str(SHEETSAGE_PYTHON), str(SHEETSAGE_INFER), str(source), "--output", str(out), "--melody-only"]
            env = _sheetsage_hf_env()
            env["PYTHONUTF8"] = "1"
            self.message.emit("[SheetSage2] Hugging Face public downloads: anonymous mode (saved login ignored).")
            ffmpeg = _find_ffmpeg()
            if ffmpeg:
                env["PATH"] = str(ffmpeg.parent) + os.pathsep + env.get("PATH", "")
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            self.message.emit("[SheetSage2] Transcribing source audio to melody-only ABC...")
            proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding="utf-8", errors="replace", env=env, creationflags=flags)
            assert proc.stdout is not None
            for line in proc.stdout:
                line=line.rstrip()
                if line: self.message.emit(line)
            code=proc.wait()
            score = out / "score.abc"
            if code != 0 or not score.is_file():
                raise RuntimeError(f"SheetSage2 transcription failed (exit code {code}); no usable score.abc was produced")
            abc = score.read_text(encoding="utf-8", errors="replace")
            if not abc.strip():
                raise RuntimeError("SheetSage2 produced an empty ABC score")
            self.finished_ok.emit(True, str(score), abc)
        except Exception as exc:
            self.finished_ok.emit(False, str(exc), "")


class RuntimeInstallerThread(QThread):
    message = Signal(str)
    finished_ok = Signal(bool, str)

    def run(self) -> None:
        try:
            _ensure_dirs()
            ok, why = _runtime_has_yue2(AUDIOCPP_EXE)
            if ok:
                self.finished_ok.emit(True, why)
                return

            self.message.emit("[INSTALL] YuE2-capable audio.cpp runtime not found. Searching downloads...")

            if self._try_releases():
                self.finished_ok.emit(True, "Installed YuE2-capable official audio.cpp CUDA runtime.")
                return
            # Fall back to successful development artifacts if releases fail validation.
            if self._try_dev_actions():
                self.finished_ok.emit(True, "Installed YuE2-capable audio.cpp CUDA runtime from dev artifacts.")
                return

            raise RuntimeError(
                "No working YuE2 dev Windows CUDA artifact could be downloaded. "
                "Official releases and development artifacts were attempted. Open the Logs tab "
                "for the exact GitHub/nightly.link download failure."
            )
        except Exception as exc:
            self.finished_ok.emit(False, str(exc))

    def _try_releases(self) -> bool:
        try:
            releases = _url_json(f"{GITHUB_API}/releases?per_page=5")
            for release in releases[:3]:
                if release.get("draft") or release.get("prerelease"): continue
                assets = [a for a in release.get("assets", []) if str(a.get("name", "")).lower().endswith(".zip")]
                pairs = self._artifact_pairs(assets, "browser_download_url")
                for label, runtime, cuda in pairs:
                    if "portable" in str(runtime.get("name", "")).lower(): cuda = None
                    self.message.emit(f"[INSTALL] Trying official {release.get('tag_name')} CUDA {label}")
                    if self._install_pair(runtime, cuda, f"release_{release.get('id')}_{label}"): return True
        except Exception as exc:
            self.message.emit(f"[INSTALL] Official release lookup/install failed: {exc}")
        return False

    def _try_dev_actions(self) -> bool:
        # The YuE2 model card points at the dev Release workflow. Querying workflow
        # metadata is public; only the archive endpoint itself may require auth.
        urls = [
            f"{GITHUB_API}/actions/workflows/release.yml/runs?branch=dev&status=success&per_page=10",
            f"{GITHUB_API}/actions/runs?branch=dev&status=success&per_page=20",
        ]
        runs: list[dict[str, Any]] = []
        for url in urls:
            try:
                payload = _url_json(url)
                runs = payload.get("workflow_runs", []) if isinstance(payload, dict) else []
                if runs:
                    break
            except Exception as exc:
                self.message.emit(f"[INSTALL] Could not query dev workflow runs: {exc}")

        if not runs:
            self.message.emit("[INSTALL] No successful dev workflow runs were returned by GitHub.")
            return False

        seen_asset_ids: set[tuple[Any, Any]] = set()
        for run in runs:
            run_id = run.get("id")
            if not run_id:
                continue
            try:
                artifacts_payload = _url_json(f"{GITHUB_API}/actions/runs/{run_id}/artifacts?per_page=100")
                artifacts = artifacts_payload.get("artifacts", [])
            except Exception as exc:
                self.message.emit(f"[INSTALL] Could not inspect dev run {run_id}: {exc}")
                continue

            pairs = self._artifact_pairs(artifacts, url_key="archive_download_url")
            if not pairs:
                self.message.emit(f"[INSTALL] Dev run {run_id} has no Windows CUDA artifact pair.")
                continue

            for label, runtime_asset, cuda_asset in pairs:
                key = (runtime_asset.get("id") or runtime_asset.get("name"),
                       cuda_asset.get("id") if cuda_asset else None)
                if key in seen_asset_ids:
                    continue
                seen_asset_ids.add(key)
                self.message.emit(f"[INSTALL] Trying dev run {run_id} CUDA {label}...")
                if self._install_pair(runtime_asset, cuda_asset, f"dev_{run_id}_{label}", run_id=int(run_id)):
                    return True
        return False

    @staticmethod
    def _artifact_pairs(assets: list[dict[str, Any]], url_key: str) -> list[tuple[str, dict[str, Any], Optional[dict[str, Any]]]]:
        # Match each concrete CUDA version exactly. The old implementation treated
        # cuda12.4 as both "12.4" and "12", causing identical multi-GB downloads.
        def cuda_version(name: str) -> str:
            m = re.search(r"cuda(?:rt)?[-_]?([0-9]+(?:\.[0-9]+)?)", name.lower())
            return m.group(1) if m else ""

        runtimes: dict[str, list[dict[str, Any]]] = {}
        cudarts: dict[str, list[dict[str, Any]]] = {}
        broad_runtime: list[dict[str, Any]] = []

        for asset in assets:
            if not asset.get(url_key):
                continue
            name = str(asset.get("name", ""))
            low = name.lower()
            if "windows" not in low or "cuda" not in low:
                continue
            version = cuda_version(low)
            is_cudart = "cudart" in low or "cuda-runtime" in low
            if is_cudart:
                cudarts.setdefault(version, []).append(asset)
            else:
                runtimes.setdefault(version, []).append(asset)
                broad_runtime.append(asset)

        # RTX 3090 / SM86: prefer the CUDA 12.x artifact, then other variants.
        def version_rank(v: str) -> tuple[int, tuple[int, ...]]:
            parts = tuple(int(x) for x in v.split('.') if x.isdigit()) if v else ()
            if v.startswith("12.4"):
                return (0, parts)
            if v.startswith("12"):
                return (1, parts)
            if v.startswith("13"):
                return (2, parts)
            return (3, parts)

        pairs: list[tuple[str, dict[str, Any], Optional[dict[str, Any]]]] = []
        seen: set[Any] = set()
        for version in sorted(runtimes, key=version_rank):
            for runtime in runtimes[version]:
                rid = runtime.get("id") or runtime.get("name")
                if rid in seen:
                    continue
                seen.add(rid)
                cuda = (cudarts.get(version) or [None])[0]
                pairs.append((version or "auto", runtime, cuda))

        if not pairs:
            for runtime in broad_runtime:
                rid = runtime.get("id") or runtime.get("name")
                if rid not in seen:
                    seen.add(rid)
                    pairs.append((cuda_version(str(runtime.get("name", ""))) or "auto", runtime, None))
        return pairs

    def _install_pair(
        self,
        runtime_asset: dict[str, Any],
        cuda_asset: Optional[dict[str, Any]],
        stamp: str,
        *,
        run_id: Optional[int] = None,
    ) -> bool:
        work = TEMP_DIR / f"yue2_audio_cpp_{_safe_filename(stamp)}_{int(time.time())}"
        stage = work / "stage"
        work.mkdir(parents=True, exist_ok=True)
        stage.mkdir(parents=True, exist_ok=True)
        try:
            assets = [runtime_asset] + ([cuda_asset] if cuda_asset else [])
            for index, asset in enumerate(assets):
                if not asset:
                    continue
                name = str(asset.get("name") or f"bundle_{index}.zip")
                url = str(asset.get("archive_download_url") or asset.get("browser_download_url") or "")
                if not url:
                    return False
                archive = work / (name if name.lower().endswith(".zip") else name + ".zip")
                self.message.emit(f"[INSTALL] Downloading {name}")
                downloaded = False
                github_error = None
                try:
                    if run_id and not (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")):
                        raise RuntimeError("No GitHub artifact token; using public mirror")
                    _download(url, archive, self.message.emit, artifact_download=bool(run_id))
                    downloaded = True
                except urllib.error.HTTPError as exc:
                    github_error = f"HTTP {exc.code}"
                except Exception as exc:
                    github_error = str(exc)

                # Public GitHub Actions artifacts commonly return 401 from the API
                # archive endpoint without a token. Fall back to nightly.link, which
                # exposes public-repository artifacts without a GitHub login.
                if not downloaded and run_id:
                    mirror = _nightly_link_url(run_id, name)
                    self.message.emit(
                        f"[INSTALL] GitHub artifact download unavailable ({github_error}); "
                        f"trying public mirror..."
                    )
                    try:
                        _download(mirror, archive, self.message.emit)
                        downloaded = True
                    except urllib.error.HTTPError as exc:
                        self.message.emit(f"[INSTALL] Public mirror rejected ({exc.code}) for {name}")
                    except Exception as exc:
                        self.message.emit(f"[INSTALL] Public mirror failed for {name}: {exc}")

                if not downloaded:
                    self.message.emit(f"[INSTALL] Could not download {name}; skipping this dev artifact.")
                    return False
                try:
                    with zipfile.ZipFile(archive, "r") as zf:
                        zf.extractall(stage)
                except zipfile.BadZipFile:
                    self.message.emit(f"[INSTALL] {name} was not a valid ZIP archive")
                    return False
                finally:
                    try:
                        archive.unlink(missing_ok=True)
                    except Exception:
                        pass

            found_exe = _find_first(("audiocpp_cli.exe",), stage)
            if not found_exe:
                self.message.emit("[INSTALL] Bundle did not contain audiocpp_cli.exe")
                return False

            candidate = work / "candidate"
            _flatten_copy(stage, candidate)
            actual_exe = _find_first(("audiocpp_cli.exe",), candidate)
            if not actual_exe: return False
            if actual_exe != candidate / AUDIOCPP_EXE.name:
                flat = work / "flat"
                shutil.copytree(actual_exe.parent, flat)
                for dll in candidate.rglob("*.dll"):
                    if not (flat / dll.name).exists(): shutil.copy2(dll, flat / dll.name)
                candidate = flat
            ok, reason = _runtime_has_yue2(candidate / AUDIOCPP_EXE.name)
            self.message.emit(f"[INSTALL] Validation: {reason}")
            if not ok: return False
            # Rename within installation volume; never delete the live runtime first.
            backup = AUDIOCPP_DIR.with_name("audio_backup_" + work.name)
            if AUDIOCPP_DIR.exists(): AUDIOCPP_DIR.rename(backup)
            try:
                candidate.rename(AUDIOCPP_DIR)
            except Exception:
                if backup.exists(): backup.rename(AUDIOCPP_DIR)
                raise
            shutil.rmtree(backup, ignore_errors=True)
            return True
        except Exception as exc:
            self.message.emit(f"[INSTALL] Candidate failed: {exc}")
            return False
        finally:
            shutil.rmtree(work, ignore_errors=True)


class GenerationProcess(QProcess):
    line = Signal(str)
    completed = Signal(bool, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProcessChannelMode(QProcess.MergedChannels)
        self.readyReadStandardOutput.connect(self._read_output)
        self.finished.connect(self._finished)
        self.errorOccurred.connect(self._error)
        self._target = ""

    def start_command(self, program: str, args: list[str], target: str) -> None:
        self._target = target
        self.setWorkingDirectory(str(AUDIOCPP_DIR))
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PATH", str(AUDIOCPP_DIR) + os.pathsep + env.value("PATH"))
        self.setProcessEnvironment(env)
        self.start(program, args)

    def _read_output(self) -> None:
        data = bytes(self.readAllStandardOutput()).decode("utf-8", errors="replace")
        for line in data.replace("\r", "\n").splitlines():
            if line.strip():
                self.line.emit(line.rstrip())

    def _finished(self, exit_code: int, _status) -> None:
        self._read_output()
        self.completed.emit(exit_code == 0, self._target)

    def _error(self, error) -> None:
        self.line.emit(f"[PROCESS] QProcess error: {error}")
        if error == QProcess.ProcessError.FailedToStart:
            self.completed.emit(False, self._target)



class Yue2PresetManager(QDialog):
    """Portable JSON-backed manager for lyrics and hierarchical genre presets."""

    def __init__(self, owner: "YuE2Window", kind: str):
        super().__init__(owner)
        self.owner = owner
        self.kind = kind
        self.setWindowTitle("Lyrics Manager" if kind == "lyrics" else "Genre Manager")
        self.resize(940, 620)
        self.setMinimumSize(680, 420)
        self.entries = owner._load_presets()[kind]
        self.current_key = None
        self._loading = False
        root = QVBoxLayout(self)
        info = QLabel("Select a title to view, edit, or reuse its lyrics." if kind == "lyrics" else
                      "Choose a genre and subgenre. Saving captures the active tab's style and generation settings.")
        info.setWordWrap(True)
        root.addWidget(info)
        main = QHBoxLayout()
        root.addLayout(main, 1)
        left = QVBoxLayout()
        main.addLayout(left, 1)
        left.addWidget(QLabel("Saved lyrics" if kind == "lyrics" else "Genres / Subgenres"))
        self.items = QListWidget()
        left.addWidget(self.items, 1)
        right = QVBoxLayout()
        main.addLayout(right, 3)
        form = QFormLayout()
        right.addLayout(form)
        self.title = QLineEdit()
        form.addRow("Title" if kind == "lyrics" else "Genre", self.title)
        self.subgenre = None
        if kind == "genres":
            self.subgenre = QLineEdit()
            self.subgenre.setPlaceholderText("e.g. Deep House")
            form.addRow("Subgenre", self.subgenre)
        self.content = QPlainTextEdit()
        self.content.setPlaceholderText("Paste or edit lyrics here..." if kind == "lyrics" else "Enter the YuE2 style / genre description...")
        right.addWidget(QLabel("Lyrics" if kind == "lyrics" else "Style description"))
        right.addWidget(self.content, 1)
        self.steps = self.seed = self.duration = self.instrumental = None
        if kind == "genres":
            options = QHBoxLayout()
            right.addLayout(options)
            self.steps = SafeSpinBox(); self.steps.setRange(1, 100)
            self.seed = SafeSpinBox(); self.seed.setRange(-1, 2147483647); self.seed.setSpecialValueText("Random (-1)")
            self.duration = SafeSpinBox(); self.duration.setRange(1, YUE2_MAX_DURATION_SECONDS); self.duration.setSuffix(" s")
            for label, widget in (("Steps", self.steps), ("Seed", self.seed), ("Duration", self.duration)):
                options.addWidget(QLabel(label)); options.addWidget(widget)
            self.instrumental = QCheckBox("Instrumental")
            right.addWidget(self.instrumental)
        buttons = QHBoxLayout()
        root.addLayout(buttons)
        new_btn = QPushButton("New")
        new_btn.clicked.connect(self.new_entry)
        capture_btn = QPushButton("Capture current lyrics" if kind == "lyrics" else "Capture current settings")
        capture_btn.clicked.connect(self.capture)
        save_btn = QPushButton("Save preset")
        save_btn.clicked.connect(self.save_entry)
        delete_btn = QPushButton("Delete")
        delete_btn.clicked.connect(self.delete_entry)
        apply_btn = QPushButton("Use in active tab")
        apply_btn.clicked.connect(self.apply_entry)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        for b in (new_btn, capture_btn, save_btn, delete_btn, apply_btn, close_btn):
            buttons.addWidget(b)
        self.items.currentRowChanged.connect(self.select_entry)
        self.refresh()
        self.new_entry()

    def _key(self, entry):
        if self.kind == "lyrics":
            return entry.get("title", "").casefold()
        return (entry.get("genre", "").casefold(), entry.get("subgenre", "").casefold())

    def _values(self):
        if self.kind == "lyrics":
            return {"title": self.title.text().strip(), "lyrics": self.content.toPlainText()}
        return {"genre": self.title.text().strip(), "subgenre": self.subgenre.text().strip(),
                "style": self.content.toPlainText(), "steps": self.steps.value(),
                "seed": self.seed.value(), "duration_seconds": self.duration.value(),
                "instrumental": self.instrumental.isChecked()}

    def _edited(self):
        if self.current_key is None:
            return False
        original = next((e for e in self.entries if self._key(e) == self.current_key), None)
        return original is not None and self._values() != original

    def _confirm_discard(self):
        return not self._edited() or QMessageBox.question(
            self, "Unsaved changes", "Discard changes to this preset?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes

    def refresh(self, key=None):
        self._loading = True
        self.entries.sort(key=lambda e: self._key(e))
        self.items.clear()
        for e in self.entries:
            self.items.addItem(e["title"] if self.kind == "lyrics" else
                               e["genre"] + ("  /  " + e["subgenre"] if e.get("subgenre") else ""))
        self._loading = False
        if key is not None:
            for i, e in enumerate(self.entries):
                if self._key(e) == key:
                    self.items.setCurrentRow(i)
                    break

    def select_entry(self, row):
        if self._loading or row < 0 or row >= len(self.entries):
            return
        if not self._confirm_discard():
            self._loading = True
            old = next((i for i, e in enumerate(self.entries) if self._key(e) == self.current_key), -1)
            self.items.setCurrentRow(old)
            self._loading = False
            return
        entry = self.entries[row]
        self.current_key = self._key(entry)
        self.title.setText(entry["title"] if self.kind == "lyrics" else entry["genre"])
        self.content.setPlainText(entry["lyrics"] if self.kind == "lyrics" else entry["style"])
        if self.kind == "genres":
            self.subgenre.setText(entry.get("subgenre", ""))
            self.steps.setValue(int(entry.get("steps", 32)))
            self.seed.setValue(int(entry.get("seed", -1)))
            self.duration.setValue(int(entry.get("duration_seconds", 180)))
            self.instrumental.setChecked(bool(entry.get("instrumental", False)))

    def new_entry(self):
        if not self._confirm_discard():
            return
        self._loading = True
        self.items.clearSelection()
        self.items.setCurrentRow(-1)
        self._loading = False
        self.current_key = None
        self.title.clear(); self.content.clear()
        if self.kind == "genres":
            self.subgenre.clear()
        self.capture()
        self.title.setFocus()

    def capture(self):
        source = self.owner._active_song_widgets()
        self.content.setPlainText(source["lyrics"].toPlainText() if self.kind == "lyrics"
                                  else source["style"].toPlainText())
        if self.kind == "genres":
            self.steps.setValue(source["steps"].value())
            self.seed.setValue(source["seed"].value())
            self.duration.setValue(source["duration"].value())
            self.instrumental.setChecked(source["instrumental"].isChecked())

    def _persist(self):
        return self.owner._save_presets(self.kind, self.entries)

    def save_entry(self):
        entry = self._values()
        if not entry["title" if self.kind == "lyrics" else "genre"]:
            QMessageBox.warning(self, "Missing name", "Enter a title or genre name first.")
            return
        key = self._key(entry)
        if key != self.current_key and any(self._key(e) == key for e in self.entries):
            QMessageBox.warning(self, "Already exists", "A preset with this name already exists.")
            return
        old_entries = [dict(e) for e in self.entries]
        if self.current_key is not None:
            self.entries = [e for e in self.entries if self._key(e) != self.current_key]
        self.entries.append(entry)
        if not self._persist():
            self.entries = old_entries
            return
        self.current_key = None
        self.refresh(key)

    def delete_entry(self):
        if self.current_key is None:
            return
        if QMessageBox.question(self, "Delete preset", "Permanently delete this preset?",
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        old = list(self.entries)
        self.entries = [e for e in self.entries if self._key(e) != self.current_key]
        if not self._persist():
            self.entries = old
            return
        self.current_key = None
        self.refresh()
        self.new_entry()

    def apply_entry(self):
        entry = self._values()
        if not self.content.toPlainText().strip():
            QMessageBox.warning(self, "Empty preset", "Enter or select content to use.")
            return
        target = self.owner._active_song_widgets()
        if self.kind == "lyrics":
            target["lyrics"].setPlainText(entry["lyrics"])
        else:
            target["style"].setPlainText(entry["style"])
            target["steps"].setValue(entry["steps"])
            target["seed"].setValue(entry["seed"])
            target["duration"].setValue(entry["duration_seconds"])
            target["instrumental"].setChecked(entry["instrumental"])
        self.accept()

    def closeEvent(self, event):
        if self._confirm_discard():
            event.accept()
        else:
            event.ignore()


class YuE2Window(QMainWindow):
    """Standalone-friendly YuE2 helper. FrameVision can instantiate YuE2Window directly."""

    def __init__(self, parent=None, embedded=False):
        super().__init__(parent)
        self._embedded_in_framevision = bool(embedded)
        _ensure_dirs()
        self.settings = _read_json(SETTINGS_PATH, DEFAULTS)
        auto_model, auto_vae = _auto_model_defaults() if not (self.settings.get("model_gguf") and self.settings.get("vae_gguf")) else ("", "")
        if not self.settings.get("model_gguf") and auto_model:
            self.settings["model_gguf"] = auto_model
        if not self.settings.get("vae_gguf") and auto_vae:
            self.settings["vae_gguf"] = auto_vae

        self.setWindowTitle("YuE2 Music Generator — audio.cpp")
        self.resize(1040, 820)
        self._log_file = LOG_DIR / f"yue2_{_timestamp()}.log"
        self._installer: Optional[RuntimeInstallerThread] = None
        self._sheetsage_installer: Optional[SheetSageInstallThread] = None
        self._sheetsage_transcriber: Optional[SheetSageTranscribeThread] = None
        self._pending_cover_after_transcribe = False
        self._pending_duration_target: Optional[tuple[str, int]] = None
        self._process = GenerationProcess(self)
        self._process.line.connect(self.log)
        self._process.completed.connect(self._generation_done)

        self._loading_settings = True
        self._build_ui()
        try:
            self._load_settings_to_ui()
        finally:
            self._loading_settings = False
        self._background_result = queue.Queue()
        self._background_busy = False
        self._runtime_ok = None
        self._runtime_reason = "Checking runtime"
        self._background_timer = QTimer(self)
        self._background_timer.setInterval(100)
        self._background_timer.timeout.connect(self._poll_background)
        self._refresh_runtime_status()
        self.log(f"[YuE2] Helper started | project={PROJECT_ROOT}")
        self.log(f"[YuE2] Log file: {self._log_file}")

        # Requirement: if /presets/bin/audio/audiocpp_cli.exe is missing, bootstrap it.

        # Fancy banner: shared working QLabel style and per-tab default palette.
        try:
            from helpers.fancy_banner import install_fancy_banner
        except ModuleNotFoundError:
            from fancy_banner import install_fancy_banner
        install_fancy_banner(self, 'Create Music with Yue2', 'sound')
        

    # ------------------------------ UI ---------------------------------

    def _build_ui(self) -> None:
        central = QWidget(self)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(10, 10, 10, 10)

        header = QFrame()
        header_layout = QHBoxLayout(header)
        self.runtime_status = QLabel("audio.cpp: checking...")
        self.runtime_status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.install_button = QPushButton("Install / Repair audio.cpp")
        self.install_button.clicked.connect(self.install_runtime)
        header_layout.addWidget(self.runtime_status, 1)
        header_layout.addWidget(self.install_button)
        outer.addWidget(header)

        self.tabs = QTabWidget()
        outer.addWidget(self.tabs, 1)

        self.tabs.addTab(self._build_generate_tab(), "Create Song")
        self.tabs.addTab(self._build_cover_tab(), "Cover / Melody")
        self.tabs.addTab(self._build_score_tab(), "Score / ABC")
        self.tabs.addTab(self._build_settings_tab(), "Settings")
        self.tabs.addTab(self._build_log_tab(), "Logs")

        footer = QHBoxLayout()
        footer.addWidget(QLabel("Presets:"))
        lyrics_manager = QPushButton("Lyrics Manager")
        lyrics_manager.clicked.connect(lambda: Yue2PresetManager(self, "lyrics").exec())
        genre_manager = QPushButton("Genre Manager")
        genre_manager.clicked.connect(lambda: Yue2PresetManager(self, "genres").exec())
        footer.addWidget(lyrics_manager)
        footer.addWidget(genre_manager)
        footer.addStretch(1)
        # The actions belong to the fixed footer, not the scrolling song pages.
        # Reparent the original buttons so their signals and generation logic stay intact.
        self._footer_generation_buttons = (self.gen_button, self.cover_button, self.score_button)
        for button in self._footer_generation_buttons:
            old_layout = button.parentWidget().layout() if button.parentWidget() else None
            if old_layout is not None:
                old_layout.removeWidget(button)
            footer.addWidget(button)
        self.tabs.currentChanged.connect(self._update_footer_generation_buttons)
        self._update_footer_generation_buttons(self.tabs.currentIndex())
        outer.addLayout(footer)
        self.setCentralWidget(central)

    def _update_footer_generation_buttons(self, tab_index: int) -> None:
        # Only the active generation mode has an action; Settings and Logs do not.
        for index, button in enumerate(self._footer_generation_buttons):
            button.setVisible(tab_index == index)

    def _active_song_widgets(self):
        # Non-song tabs use the direct generation editor as a sensible default.
        prefix = {1: "cover", 2: "score"}.get(self.tabs.currentIndex(), "gen")
        return {key: getattr(self, prefix + "_" + key) for key in
                ("lyrics", "style", "steps", "seed", "duration", "instrumental")}

    def _load_presets(self):
        data = _read_json(PRESETS_PATH, {"lyrics": [], "genres": []})
        return {kind: [item for item in data.get(kind, []) if isinstance(item, dict)]
                if isinstance(data.get(kind), list) else [] for kind in ("lyrics", "genres")}

    def _save_presets(self, kind, entries):
        data = self._load_presets()
        data[kind] = entries
        try:
            _write_json_atomic(PRESETS_PATH, data)
            return True
        except Exception as exc:
            QMessageBox.critical(self, "Preset save failed", f"Could not save {PRESETS_PATH}:\n{exc}")
            return False

    @staticmethod
    def _scroll_tab(content: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(content)
        return scroll

    def _common_song_widgets(self, prefix: str) -> tuple[QPlainTextEdit, QPlainTextEdit, SafeSpinBox, SafeSpinBox, SafeSpinBox, QLineEdit]:
        lyrics = QPlainTextEdit()
        lyrics.setPlaceholderText("Use section tags such as [Verse] [Chorus] [Bridge]...")
        lyrics.setMinimumHeight(260)

        style = QPlainTextEdit()
        style.setPlaceholderText(
            "YuE2 style descriptors only — e.g. English, drum and bass, energetic, 174 BPM, "
            "crisp breakbeats, deep sub-bass, reese bass, atmospheric synths, powerful female vocal"
        )
        style.setToolTip(
            "YuE2's Style input is conditioning text, not an instruction prompt. Use a compact, "
            "comma-separated description of language, genre, vocal character, tempo, instruments, "
            "groove and production. Do not write instructions such as 'create a cover' or 'transform this song'."
        )
        style.setMaximumHeight(110)

        steps = SafeSpinBox()
        steps.setRange(1, 100)
        steps.setValue(int(self.settings.get("steps", 32)))

        seed = SafeSpinBox()
        seed.setRange(-1, 2_147_483_647)
        seed.setSpecialValueText("Random (-1)")
        seed.setValue(int(self.settings.get("seed", -1)))

        duration = SafeSpinBox()
        duration.setRange(1, YUE2_MAX_DURATION_SECONDS)
        duration.setSuffix(" s")
        duration.setSingleStep(5)
        duration.setValue(int(self.settings.get("duration_seconds", 180)))
        duration.setToolTip(
            "Target output duration. The helper converts seconds to a forced YuE2 semantic-token "
            "budget with overshoot and trims the rendered WAV to the exact requested sample length."
        )

        name = QLineEdit()
        name.setPlaceholderText(f"{prefix}_YYYYMMDD_HHMMSS.wav")
        return lyrics, style, steps, seed, duration, name

    def _make_instrumental_checkbox(self, lyrics_widget: QPlainTextEdit, settings_key: str) -> QCheckBox:
        check = QCheckBox("Instrumental — no vocals / no singing")
        check.setChecked(bool(self.settings.get(settings_key, False)))
        check.setToolTip(
            "YuE2/audio.cpp still requires a non-empty lyrics channel for instrumental music. "
            "Leave this box enabled and optionally enter bracketed instrumental directions such as "
            "[slow orchestral buildup with strings and drums]. If left empty the helper supplies safe "
            "instrumental tags automatically."
        )

        def _apply(enabled: bool) -> None:
            # Keep the field editable in instrumental mode because YuE2's intended workflow
            # uses bracketed performance/arrangement directions in the lyrics channel.
            lyrics_widget.setEnabled(True)
            if enabled:
                lyrics_widget.setPlaceholderText(
                    "Optional instrumental directions, e.g. [steady buildup of staccato strings and ethnic drums]"
                )
            else:
                lyrics_widget.setPlaceholderText("Use section tags such as [Verse] [Chorus] [Bridge]...")

        check.toggled.connect(_apply)
        _apply(check.isChecked())
        return check

    def _build_generate_tab(self) -> QScrollArea:
        page = QWidget()
        layout = QVBoxLayout(page)

        box = QGroupBox("Direct song generation / full planning")
        form = QFormLayout(box)
        self.gen_lyrics, self.gen_style, self.gen_steps, self.gen_seed, self.gen_duration, self.gen_name = self._common_song_widgets("yue2")
        self.gen_instrumental = self._make_instrumental_checkbox(self.gen_lyrics, "instrumental_generate")
        self.gen_mode = SafeComboBox()
        self.gen_mode.addItem("Direct generation — fastest / no planner", "off")
        self.gen_mode.addItem("Full planning — YuE2 plans before generation", "full")
        form.addRow("Mode", self.gen_mode)
        form.addRow("Instrumental", self.gen_instrumental)
        form.addRow("Lyrics", self.gen_lyrics)
        form.addRow("Style", self.gen_style)
        form.addRow("NAR ODE steps", self.gen_steps)
        form.addRow("Seed", self.gen_seed)
        form.addRow("Duration", self.gen_duration)
        form.addRow("Output name", self.gen_name)
        layout.addWidget(box)

        self.gen_button = QPushButton("Generate Song")
        self.gen_button.clicked.connect(lambda: self._run_mode("generate"))
        layout.addStretch(1)
        return self._scroll_tab(page)

    def _build_cover_tab(self) -> QScrollArea:
        page = QWidget()
        layout = QVBoxLayout(page)
        info = QLabel(
            "YuE2 cover workflow: load the original song, transcribe it with SheetSage2 into a chord-free melody score, "
            "review/edit that ABC, then generate with cot=melody. YuE2 itself does not take reference audio directly."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        source_box = QGroupBox("1. Source recording → melody score")
        source_form = QFormLayout(source_box)
        self.cover_audio = QLineEdit()
        self.cover_audio.setPlaceholderText("Original song or audio reference (.wav .mp3 .flac .m4a .aac .ogg)")
        audio_row = QWidget(); audio_layout = QHBoxLayout(audio_row); audio_layout.setContentsMargins(0,0,0,0)
        audio_layout.addWidget(self.cover_audio, 1)
        audio_browse = QPushButton("Browse...")
        audio_browse.clicked.connect(self._browse_cover_audio)
        audio_layout.addWidget(audio_browse)
        source_form.addRow("Source audio", audio_row)

        self.sheetsage_status = QLabel()
        self.sheetsage_status.setWordWrap(True)
        self.sheetsage_install_button = QPushButton("Install / Repair SheetSage2")
        self.sheetsage_install_button.clicked.connect(self.install_sheetsage2)
        ss_row = QWidget(); ss_layout = QHBoxLayout(ss_row); ss_layout.setContentsMargins(0,0,0,0)
        ss_layout.addWidget(self.sheetsage_status, 1); ss_layout.addWidget(self.sheetsage_install_button)
        source_form.addRow("Transcriber", ss_row)

        transcribe_row = QHBoxLayout()
        self.cover_transcribe_button = QPushButton("Transcribe Audio to ABC")
        self.cover_transcribe_button.clicked.connect(lambda: self._start_cover_transcription(False))
        transcribe_row.addStretch(1); transcribe_row.addWidget(self.cover_transcribe_button)
        source_form.addRow("", transcribe_row)
        layout.addWidget(source_box)

        score_box = QGroupBox("2. Review / edit melody ABC")
        score_layout = QVBoxLayout(score_box)
        self.cover_abc = QLineEdit()
        abc_row = QWidget(); abc_layout = QHBoxLayout(abc_row); abc_layout.setContentsMargins(0,0,0,0)
        abc_layout.addWidget(self.cover_abc, 1)
        browse = QPushButton("Load ABC..."); browse.clicked.connect(lambda: self._browse_abc_into_editor(self.cover_abc, self.cover_abc_editor))
        save = QPushButton("Save ABC..."); save.clicked.connect(lambda: self._save_abc_editor(self.cover_abc_editor, self.cover_abc))
        abc_layout.addWidget(browse); abc_layout.addWidget(save)
        score_layout.addWidget(abc_row)
        self.cover_abc_editor = QPlainTextEdit()
        self.cover_abc_editor.setPlaceholderText("SheetSage2 melody-only ABC appears here. Review or edit it before creating the cover.")
        self.cover_abc_editor.setMinimumHeight(230)
        score_layout.addWidget(self.cover_abc_editor)
        layout.addWidget(score_box)

        box = QGroupBox("3. Generate cover from the melody score")
        form = QFormLayout(box)
        self.cover_lyrics, self.cover_style, self.cover_steps, self.cover_seed, self.cover_duration, self.cover_name = self._common_song_widgets("yue2_cover")
        self.cover_instrumental = self._make_instrumental_checkbox(self.cover_lyrics, "instrumental_cover")
        form.addRow("Instrumental", self.cover_instrumental)
        form.addRow("Lyrics", self.cover_lyrics)
        form.addRow("Target style", self.cover_style)
        form.addRow("NAR ODE steps", self.cover_steps)
        form.addRow("Seed", self.cover_seed)
        form.addRow("Duration", self.cover_duration)
        form.addRow("Output name", self.cover_name)
        layout.addWidget(box)

        self.cover_button = QPushButton("Create Cover")
        self.cover_button.setToolTip("If source audio is loaded but no ABC has been created yet, this automatically transcribes the audio first and then starts YuE2 cover generation.")
        self.cover_button.clicked.connect(lambda: self._run_mode("cover"))
        layout.addStretch(1)
        self._refresh_sheetsage_status()
        return self._scroll_tab(page)

    def _build_score_tab(self) -> QScrollArea:
        page = QWidget()
        layout = QVBoxLayout(page)
        info = QLabel(
            "Full score conditioning uses cot=full. Load a complete ABC score, inspect or edit it here, then render a new YuE2 recording from that score."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        abc_box = QGroupBox("Editable ABC score")
        abc_v = QVBoxLayout(abc_box)
        self.score_abc = QLineEdit()
        abc_row = QWidget(); abc_layout = QHBoxLayout(abc_row); abc_layout.setContentsMargins(0,0,0,0)
        abc_layout.addWidget(self.score_abc, 1)
        browse = QPushButton("Load ABC..."); browse.clicked.connect(lambda: self._browse_abc_into_editor(self.score_abc, self.score_abc_editor))
        save = QPushButton("Save ABC..."); save.clicked.connect(lambda: self._save_abc_editor(self.score_abc_editor, self.score_abc))
        abc_layout.addWidget(browse); abc_layout.addWidget(save)
        abc_v.addWidget(abc_row)
        self.score_abc_editor = QPlainTextEdit()
        self.score_abc_editor.setPlaceholderText("Load a full YuE2-compatible ABC score here. Chord symbols are preserved in cot=full mode.")
        self.score_abc_editor.setMinimumHeight(230)
        abc_v.addWidget(self.score_abc_editor)
        layout.addWidget(abc_box)

        box = QGroupBox("Full score-conditioned generation")
        form = QFormLayout(box)
        self.score_lyrics, self.score_style, self.score_steps, self.score_seed, self.score_duration, self.score_name = self._common_song_widgets("yue2_score")
        self.score_instrumental = self._make_instrumental_checkbox(self.score_lyrics, "instrumental_score")
        form.addRow("Instrumental", self.score_instrumental)
        form.addRow("Lyrics", self.score_lyrics)
        form.addRow("Style", self.score_style)
        form.addRow("NAR ODE steps", self.score_steps)
        form.addRow("Seed", self.score_seed)
        form.addRow("Duration", self.score_duration)
        form.addRow("Output name", self.score_name)
        layout.addWidget(box)

        self.score_button = QPushButton("Generate From Score")
        self.score_button.clicked.connect(lambda: self._run_mode("score"))
        layout.addStretch(1)
        return self._scroll_tab(page)

    def _build_settings_tab(self) -> QScrollArea:
        page = QWidget()
        layout = QVBoxLayout(page)

        model_box = QGroupBox("YuE2 GGUF files")
        form = QFormLayout(model_box)
        self.model_edit = QLineEdit()
        self.vae_edit = QLineEdit()
        form.addRow("Main GGUF", self._file_picker_row(self.model_edit, "GGUF model", "GGUF files (*.gguf)"))
        form.addRow("VAE GGUF", self._file_picker_row(self.vae_edit, "YuE2 VAE", "GGUF files (*.gguf)"))
        hint = QLabel(f"Default model folder: {MODEL_DIR}")
        hint.setWordWrap(True)
        form.addRow("", hint)
        layout.addWidget(model_box)

        runtime_box = QGroupBox("Runtime")
        form = QFormLayout(runtime_box)
        self.backend_combo = SafeComboBox()
        self.backend_combo.addItems(["cuda", "cpu", "vulkan"])
        self.threads_spin = SafeSpinBox()
        self.threads_spin.setRange(1, 128)
        self.output_edit = QLineEdit()
        self.output_format_combo = SafeComboBox()
        self.output_format_combo.addItem("WAV (lossless)", "wav")
        self.output_format_combo.addItem("MP3 320 kbps", "mp3_320")
        self.output_format_combo.setToolTip(
            "YuE2 renders WAV internally. When MP3 320 kbps is selected, the finished WAV is converted "
            "with FFmpeg/libmp3lame at 320 kbps and the temporary WAV is removed after a successful conversion."
        )
        self.cli_log_check = QCheckBox("Pass --log to audio.cpp")
        form.addRow("Backend", self.backend_combo)
        form.addRow("CPU threads", self.threads_spin)
        form.addRow("Output folder", self._folder_picker_row(self.output_edit))
        form.addRow("Save audio as", self.output_format_combo)
        form.addRow("CLI logging", self.cli_log_check)
        layout.addWidget(runtime_box)

        gen_box = QGroupBox("YuE2 generation")
        gen_form = QFormLayout(gen_box)
        self.cfg_auto_check = QCheckBox("Use YuE2 mode default (1.01 direct / 1.0 planned)")
        self.cfg_scale_spin = SafeDoubleSpinBox()
        self.cfg_scale_spin.setRange(0.0, 20.0)
        self.cfg_scale_spin.setDecimals(3)
        self.cfg_scale_spin.setSingleStep(0.01)
        cfg_row = QWidget()
        cfg_layout = QHBoxLayout(cfg_row)
        cfg_layout.setContentsMargins(0, 0, 0, 0)
        cfg_layout.addWidget(self.cfg_auto_check)
        cfg_layout.addWidget(self.cfg_scale_spin)
        gen_form.addRow("Semantic CFG scale", cfg_row)
        ode_note = QLabel("NAR ODE steps are set per generation tab. audio.cpp/YuE2 default is 32; lower values are faster.")
        ode_note.setWordWrap(True)
        gen_form.addRow("", ode_note)
        layout.addWidget(gen_box)

        self.queue_check = QCheckBox("Use FrameVision Queue for generation")
        self.queue_check.setToolTip("When enabled, Generate submits a YuE2 job to FrameVision's shared queue instead of starting it immediately. Jobs run in the FrameVision worker.")
        self.queue_check.setToolTip("Default: Off\nSubmit to FrameVision worker when embedded; standalone generation remains unchanged.")
        self.queue_check.setVisible(self._embedded_in_framevision)
        self.queue_check.toggled.connect(lambda _checked: self.save_settings(quiet=True) if not getattr(self, "_loading_settings", False) else None)
        layout.addWidget(self.queue_check)

        semantic_box = QGroupBox("Semantic music-token sampling")
        semantic_form = QFormLayout(semantic_box)
        self.semantic_temperature_spin = SafeDoubleSpinBox(); self.semantic_temperature_spin.setRange(0.0, 5.0); self.semantic_temperature_spin.setDecimals(3); self.semantic_temperature_spin.setSingleStep(0.05)
        self.semantic_top_p_spin = SafeDoubleSpinBox(); self.semantic_top_p_spin.setRange(0.0, 1.0); self.semantic_top_p_spin.setDecimals(3); self.semantic_top_p_spin.setSingleStep(0.01)
        self.semantic_top_k_spin = SafeSpinBox(); self.semantic_top_k_spin.setRange(1, 100000)
        self.semantic_rep_spin = SafeDoubleSpinBox(); self.semantic_rep_spin.setRange(0.001, 10.0); self.semantic_rep_spin.setDecimals(4); self.semantic_rep_spin.setSingleStep(0.01)
        self.semantic_window_spin = SafeSpinBox(); self.semantic_window_spin.setRange(1, 100000)
        self.semantic_min_tokens_spin = SafeSpinBox(); self.semantic_min_tokens_spin.setRange(0, 24576)
        self.semantic_max_tokens_spin = SafeSpinBox(); self.semantic_max_tokens_spin.setRange(1, 24576)
        # Defaults are references, not forced values: saved user settings always take precedence.
        _default_tooltips = {
            "semantic_temperature_spin": ("semantic_temperature", "Controls randomness of music-token sampling; higher is more exploratory."),
            "semantic_top_p_spin": ("semantic_top_p", "Nucleus sampling threshold for music tokens."),
            "semantic_top_k_spin": ("semantic_top_k", "Limits the number of candidate music tokens."),
            "semantic_rep_spin": ("semantic_repetition_penalty", "Discourages repeating previously generated music tokens."),
            "semantic_window_spin": ("semantic_penalty_window", "Number of recent tokens considered for repetition penalties."),
            "semantic_min_tokens_spin": ("semantic_min_tokens", "Minimum tokens for advanced/manual use; duration may override this."),
            "semantic_max_tokens_spin": ("semantic_max_tokens", "Maximum tokens for advanced/manual use; duration may override this."),
            "abc_temperature_spin": ("abc_temperature", "Randomness in symbolic ABC planning."),
            "abc_top_p_spin": ("abc_top_p", "Nucleus sampling threshold for ABC planning."),
            "abc_top_k_spin": ("abc_top_k", "Maximum number of candidate tokens for ABC planning."),
            "abc_rep_spin": ("abc_repetition_penalty", "Repetition penalty during ABC planning."),
            "abc_window_spin": ("abc_penalty_window", "Recent token window for ABC repetition penalty."),
            "abc_min_tokens_spin": ("abc_min_tokens", "Minimum ABC planning token count."),
            "abc_max_tokens_spin": ("abc_max_tokens", "Maximum ABC planning token count."),
            "weight_type_combo": ("weight_type", "Shared precision override; native uses the GGUF precision."),
            "model_weight_type_combo": ("model_weight_type", "Main model precision; native follows the selected GGUF."),
            "vae_weight_type_combo": ("vae_weight_type", "VAE precision; native follows the selected GGUF."),
            "model_weight_context_spin": ("model_weight_context_mb", "Memory reserved for main model weights (MiB)."),
            "vae_weight_context_spin": ("vae_weight_context_mb", "Memory reserved for VAE weights (MiB)."),
            "ar_prefill_arena_spin": ("ar_prefill_graph_arena_mb", "Autoregressive prefill workspace (MiB)."),
            "ar_decode_arena_spin": ("ar_decode_graph_arena_mb", "Autoregressive decode workspace (MiB)."),
            "nar_arena_spin": ("nar_graph_arena_mb", "Non-autoregressive workspace (MiB)."),
            "vae_arena_spin": ("vae_graph_arena_mb", "VAE workspace (MiB)."),
        }
        for _attr, (_key, _explanation) in _default_tooltips.items():
            # Widgets later in this method receive their tooltip after creation.
            _widget = getattr(self, _attr, None)
            if _widget is not None:
                _widget.setToolTip(f"Default: {DEFAULTS[_key]}\n{_explanation}")
        semantic_form.addRow("Temperature", self.semantic_temperature_spin)
        semantic_form.addRow("Top P", self.semantic_top_p_spin)
        semantic_form.addRow("Top K", self.semantic_top_k_spin)
        semantic_form.addRow("Repetition penalty", self.semantic_rep_spin)
        semantic_form.addRow("Penalty window", self.semantic_window_spin)
        semantic_form.addRow("Minimum tokens", self.semantic_min_tokens_spin)
        semantic_form.addRow("Maximum tokens", self.semantic_max_tokens_spin)
        semantic_hint = QLabel("When a song is generated, the Duration control overrides semantic min/max tokens for that run. The helper forces enough semantic tokens (with overshoot) and trims the decoded WAV to the exact requested duration. Manual token values remain saved here for advanced/reference use.")
        semantic_hint.setWordWrap(True)
        semantic_form.addRow("", semantic_hint)
        layout.addWidget(semantic_box)

        abc_box = QGroupBox("ABC planner sampling")
        abc_form = QFormLayout(abc_box)
        self.abc_temperature_spin = SafeDoubleSpinBox(); self.abc_temperature_spin.setRange(0.0, 5.0); self.abc_temperature_spin.setDecimals(3); self.abc_temperature_spin.setSingleStep(0.05)
        self.abc_top_p_spin = SafeDoubleSpinBox(); self.abc_top_p_spin.setRange(0.0, 1.0); self.abc_top_p_spin.setDecimals(3); self.abc_top_p_spin.setSingleStep(0.01)
        self.abc_top_k_spin = SafeSpinBox(); self.abc_top_k_spin.setRange(1, 100000)
        self.abc_rep_spin = SafeDoubleSpinBox(); self.abc_rep_spin.setRange(0.001, 10.0); self.abc_rep_spin.setDecimals(4); self.abc_rep_spin.setSingleStep(0.001)
        self.abc_window_spin = SafeSpinBox(); self.abc_window_spin.setRange(1, 100000)
        self.abc_min_tokens_spin = SafeSpinBox(); self.abc_min_tokens_spin.setRange(0, 24576)
        self.abc_max_tokens_spin = SafeSpinBox(); self.abc_max_tokens_spin.setRange(1, 24576)
        abc_form.addRow("Temperature", self.abc_temperature_spin)
        abc_form.addRow("Top P", self.abc_top_p_spin)
        abc_form.addRow("Top K", self.abc_top_k_spin)
        abc_form.addRow("Repetition penalty", self.abc_rep_spin)
        abc_form.addRow("Penalty window", self.abc_window_spin)
        abc_form.addRow("Minimum tokens", self.abc_min_tokens_spin)
        abc_form.addRow("Maximum tokens", self.abc_max_tokens_spin)
        abc_hint = QLabel("These controls affect YuE2 symbolic ABC planning and are mainly relevant to Full Planning / Melody / Score modes.")
        abc_hint.setWordWrap(True)
        abc_form.addRow("", abc_hint)
        layout.addWidget(abc_box)

        advanced_runtime_box = QGroupBox("Advanced YuE2 runtime / memory")
        advanced_runtime_form = QFormLayout(advanced_runtime_box)
        self.weight_type_combo = SafeComboBox(); self.weight_type_combo.addItems(["native", "f32", "f16", "bf16", "q8_0", "q4_0", "q4_k"])
        self.model_weight_type_combo = SafeComboBox(); self.model_weight_type_combo.addItems(["native", "f32", "f16", "bf16", "q8_0", "q4_0", "q4_k"])
        self.vae_weight_type_combo = SafeComboBox(); self.vae_weight_type_combo.addItems(["native", "f32", "f16", "bf16", "q8_0", "q4_0", "q4_k"])
        self.model_weight_context_spin = SafeSpinBox(); self.model_weight_context_spin.setRange(1, 65536)
        self.vae_weight_context_spin = SafeSpinBox(); self.vae_weight_context_spin.setRange(1, 65536)
        self.ar_prefill_arena_spin = SafeSpinBox(); self.ar_prefill_arena_spin.setRange(1, 65536)
        self.ar_decode_arena_spin = SafeSpinBox(); self.ar_decode_arena_spin.setRange(1, 65536)
        self.nar_arena_spin = SafeSpinBox(); self.nar_arena_spin.setRange(1, 65536)
        self.vae_arena_spin = SafeSpinBox(); self.vae_arena_spin.setRange(1, 65536)
        for _attr, (_key, _explanation) in _default_tooltips.items():
            _widget = getattr(self, _attr, None)
            if _widget is not None:
                _widget.setToolTip(f"Default: {DEFAULTS[_key]}\n{_explanation}")
        advanced_runtime_form.addRow("Shared weight type", self.weight_type_combo)
        advanced_runtime_form.addRow("Main model weight type", self.model_weight_type_combo)
        advanced_runtime_form.addRow("VAE weight type", self.vae_weight_type_combo)
        advanced_runtime_form.addRow("Main weight context (MiB)", self.model_weight_context_spin)
        advanced_runtime_form.addRow("VAE weight context (MiB)", self.vae_weight_context_spin)
        advanced_runtime_form.addRow("AR prefill graph arena (MiB)", self.ar_prefill_arena_spin)
        advanced_runtime_form.addRow("AR decode graph arena (MiB)", self.ar_decode_arena_spin)
        advanced_runtime_form.addRow("NAR graph arena (MiB)", self.nar_arena_spin)
        advanced_runtime_form.addRow("VAE graph arena (MiB)", self.vae_arena_spin)
        runtime_hint = QLabel("These are official audio.cpp YuE2 session options. Leave weight types on native to use the precision stored in the selected GGUF files. Change memory arenas only when tuning runtime memory behaviour or troubleshooting allocation failures.")
        runtime_hint.setWordWrap(True)
        advanced_runtime_form.addRow("", runtime_hint)
        layout.addWidget(advanced_runtime_box)

        install_box = QGroupBox("audio.cpp runtime")
        install_layout = QVBoxLayout(install_box)
        self.runtime_path_label = QLabel(str(AUDIOCPP_EXE))
        self.runtime_path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.runtime_path_label.setWordWrap(True)
        install_layout.addWidget(self.runtime_path_label)
        install_note = QLabel(
            "The helper prefers a CUDA 12.4 Windows build because current audio.cpp CI explicitly includes SM86. "
            "Downloaded ZIP files are deleted after extraction. Candidates are validated for the YuE2 loader before they are accepted."
        )
        install_note.setWordWrap(True)
        install_layout.addWidget(install_note)
        buttons = QHBoxLayout()
        repair = QPushButton("Install / Repair audio.cpp")
        repair.clicked.connect(self.install_runtime)
        open_runtime = QPushButton("Open Runtime Folder")
        open_runtime.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(AUDIOCPP_DIR))))
        buttons.addWidget(repair)
        buttons.addWidget(open_runtime)
        buttons.addStretch(1)
        install_layout.addLayout(buttons)
        layout.addWidget(install_box)

        save_row = QHBoxLayout()
        save_row.addStretch(1)
        save = QPushButton("Save Settings")
        save.clicked.connect(self.save_settings)
        save_row.addWidget(save)
        layout.addLayout(save_row)
        layout.addStretch(1)
        return self._scroll_tab(page)

    def _build_log_tab(self) -> QScrollArea:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.document().setMaximumBlockCount(2000)
        self.log_view.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.log_view.setMinimumHeight(520)
        layout.addWidget(self.log_view, 1)
        row = QHBoxLayout()
        open_logs = QPushButton("Open Logs Folder")
        open_logs.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(LOG_DIR))))
        clear = QPushButton("Clear View")
        clear.clicked.connect(self.log_view.clear)
        row.addWidget(open_logs)
        row.addWidget(clear)
        row.addStretch(1)
        layout.addLayout(row)
        return self._scroll_tab(page)

    def _file_picker_row(self, edit: QLineEdit, caption: str, filter_text: str) -> QWidget:
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(edit, 1)
        button = QPushButton("Browse...")
        button.clicked.connect(lambda: self._browse_file(edit, caption, filter_text))
        row.addWidget(button)
        return holder

    def _folder_picker_row(self, edit: QLineEdit) -> QWidget:
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(edit, 1)
        button = QPushButton("Browse...")
        button.clicked.connect(lambda: self._browse_folder(edit))
        row.addWidget(button)
        return holder

    # --------------------------- settings -------------------------------

    def _load_settings_to_ui(self) -> None:
        self.queue_check.setChecked(bool(self.settings.get("use_framevision_queue", False)))
        self.model_edit.setText(str(self.settings.get("model_gguf", "")))
        self.vae_edit.setText(str(self.settings.get("vae_gguf", "")))
        backend = str(self.settings.get("backend", "cuda"))
        idx = self.backend_combo.findText(backend)
        self.backend_combo.setCurrentIndex(max(0, idx))
        self.threads_spin.setValue(int(self.settings.get("threads", 8)))
        self.output_edit.setText(str(self.settings.get("output_dir", OUTPUT_DIR)))
        output_format = str(self.settings.get("output_format", "wav"))
        idx = self.output_format_combo.findData(output_format)
        self.output_format_combo.setCurrentIndex(max(0, idx))
        self.cli_log_check.setChecked(bool(self.settings.get("log_cli", True)))
        self.cfg_auto_check.setChecked(bool(self.settings.get("cfg_auto", True)))
        self.cfg_scale_spin.setValue(float(self.settings.get("cfg_scale", 1.01)))
        self.abc_temperature_spin.setValue(float(self.settings.get("abc_temperature", 0.7)))
        self.abc_top_p_spin.setValue(float(self.settings.get("abc_top_p", 0.9)))
        self.abc_top_k_spin.setValue(int(self.settings.get("abc_top_k", 30)))
        self.abc_rep_spin.setValue(float(self.settings.get("abc_repetition_penalty", 1.005)))
        self.abc_window_spin.setValue(int(self.settings.get("abc_penalty_window", 100)))
        self.abc_min_tokens_spin.setValue(int(self.settings.get("abc_min_tokens", 32)))
        self.abc_max_tokens_spin.setValue(int(self.settings.get("abc_max_tokens", 4096)))
        self.semantic_temperature_spin.setValue(float(self.settings.get("semantic_temperature", 1.0)))
        self.semantic_top_p_spin.setValue(float(self.settings.get("semantic_top_p", 0.95)))
        self.semantic_top_k_spin.setValue(int(self.settings.get("semantic_top_k", 100)))
        self.semantic_rep_spin.setValue(float(self.settings.get("semantic_repetition_penalty", 1.2)))
        self.semantic_window_spin.setValue(int(self.settings.get("semantic_penalty_window", 50)))
        self.semantic_min_tokens_spin.setValue(int(self.settings.get("semantic_min_tokens", 200)))
        self.semantic_max_tokens_spin.setValue(int(self.settings.get("semantic_max_tokens", 9000)))
        for combo, key in ((self.weight_type_combo, "weight_type"), (self.model_weight_type_combo, "model_weight_type"), (self.vae_weight_type_combo, "vae_weight_type")):
            value = str(self.settings.get(key, "native"))
            idx = combo.findText(value)
            combo.setCurrentIndex(max(0, idx))
        self.model_weight_context_spin.setValue(int(self.settings.get("model_weight_context_mb", 6144)))
        self.vae_weight_context_spin.setValue(int(self.settings.get("vae_weight_context_mb", 1536)))
        self.ar_prefill_arena_spin.setValue(int(self.settings.get("ar_prefill_graph_arena_mb", 4096)))
        self.ar_decode_arena_spin.setValue(int(self.settings.get("ar_decode_graph_arena_mb", 1536)))
        self.nar_arena_spin.setValue(int(self.settings.get("nar_graph_arena_mb", 6144)))
        self.vae_arena_spin.setValue(int(self.settings.get("vae_graph_arena_mb", 1536)))

        lyrics = str(self.settings.get("last_lyrics", DEFAULT_LYRICS))
        style = str(self.settings.get("last_style", DEFAULT_STYLE))
        abc = str(self.settings.get("last_abc", ""))
        for widget in (self.gen_lyrics, self.cover_lyrics, self.score_lyrics):
            widget.setPlainText(lyrics)
        for widget in (self.gen_style, self.cover_style, self.score_style):
            widget.setPlainText(style)
        self.cover_audio.setText(str(self.settings.get("cover_source_audio", "")))
        self.cover_abc.setText(abc)
        self.score_abc.setText(abc)
        if abc and Path(abc).is_file():
            try:
                abc_text = Path(abc).read_text(encoding="utf-8", errors="replace")
                self.cover_abc_editor.setPlainText(abc_text)
                self.score_abc_editor.setPlainText(abc_text)
            except Exception:
                pass
        self._refresh_sheetsage_status()

    def save_settings(self, quiet: bool = False) -> None:
        if getattr(self, "_loading_settings", False):
            return
        source_lyrics = self.gen_lyrics.toPlainText().strip()
        source_style = self.gen_style.toPlainText().strip()
        self.settings.update({
            "model_gguf": self.model_edit.text().strip(),
            "vae_gguf": self.vae_edit.text().strip(),
            "threads": self.threads_spin.value(),
            "steps": self.gen_steps.value(),
            "seed": self.gen_seed.value(),
            "duration_seconds": self.gen_duration.value(),
            "instrumental_generate": self.gen_instrumental.isChecked(),
            "instrumental_cover": self.cover_instrumental.isChecked(),
            "instrumental_score": self.score_instrumental.isChecked(),
            "backend": self.backend_combo.currentText(),
            "output_dir": self.output_edit.text().strip() or str(OUTPUT_DIR),
            "output_format": self.output_format_combo.currentData() or "wav",
            "last_abc": self.cover_abc.text().strip() or self.score_abc.text().strip(),
            "cover_source_audio": self.cover_audio.text().strip(),
            "use_framevision_queue": bool(self.queue_check.isChecked()),
            "last_style": source_style,
            "last_lyrics": source_lyrics,
            "log_cli": self.cli_log_check.isChecked(),
            "cfg_auto": self.cfg_auto_check.isChecked(),
            "cfg_scale": self.cfg_scale_spin.value(),
            "abc_temperature": self.abc_temperature_spin.value(),
            "abc_top_p": self.abc_top_p_spin.value(),
            "abc_top_k": self.abc_top_k_spin.value(),
            "abc_repetition_penalty": self.abc_rep_spin.value(),
            "abc_penalty_window": self.abc_window_spin.value(),
            "abc_min_tokens": self.abc_min_tokens_spin.value(),
            "abc_max_tokens": self.abc_max_tokens_spin.value(),
            "semantic_temperature": self.semantic_temperature_spin.value(),
            "semantic_top_p": self.semantic_top_p_spin.value(),
            "semantic_top_k": self.semantic_top_k_spin.value(),
            "semantic_repetition_penalty": self.semantic_rep_spin.value(),
            "semantic_penalty_window": self.semantic_window_spin.value(),
            "semantic_min_tokens": self.semantic_min_tokens_spin.value(),
            "semantic_max_tokens": self.semantic_max_tokens_spin.value(),
            "weight_type": self.weight_type_combo.currentText(),
            "model_weight_type": self.model_weight_type_combo.currentText(),
            "vae_weight_type": self.vae_weight_type_combo.currentText(),
            "model_weight_context_mb": self.model_weight_context_spin.value(),
            "vae_weight_context_mb": self.vae_weight_context_spin.value(),
            "ar_prefill_graph_arena_mb": self.ar_prefill_arena_spin.value(),
            "ar_decode_graph_arena_mb": self.ar_decode_arena_spin.value(),
            "nar_graph_arena_mb": self.nar_arena_spin.value(),
            "vae_graph_arena_mb": self.vae_arena_spin.value(),
        })
        try:
            _write_json_atomic(SETTINGS_PATH, self.settings)
            self.log(f"[SETTINGS] Saved: {SETTINGS_PATH}")
            if not quiet:
                QMessageBox.information(self, "YuE2", "Settings saved.")
        except Exception as exc:
            self.log(f"[SETTINGS] Save failed: {exc}")
            if not quiet:
                QMessageBox.critical(self, "YuE2", f"Could not save settings:\n{exc}")

    # --------------------------- logging --------------------------------

    def log(self, message: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
        if hasattr(self, "log_view"):
            self.log_view.appendPlainText(line)
            bar = self.log_view.verticalScrollBar()
            bar.setValue(bar.maximum())
        try:
            self._log_file.parent.mkdir(parents=True, exist_ok=True)
            with self._log_file.open("a", encoding="utf-8", errors="replace") as handle:
                handle.write(line + "\n")
        except Exception:
            pass

    # --------------------------- runtime --------------------------------

    def _background(self, operation, callback):
        if self._background_busy: return False
        self._background_busy = True
        self._background_callback = callback
        results = self._background_result
        def run():
            try: results.put((True, operation()))
            except Exception as exc: results.put((False, str(exc)))
        threading.Thread(target=run, daemon=True).start()
        self._background_timer.start()
        return True

    def _poll_background(self):
        try: ok, value = self._background_result.get_nowait()
        except queue.Empty: return
        self._background_timer.stop()
        self._background_busy = False
        callback = self._background_callback
        self._background_callback = None
        callback(ok, value)

    def _refresh_runtime_status(self, mode=None):
        self._runtime_ok = None
        self._set_generation_enabled(False)
        self.install_button.setEnabled(False)
        self.runtime_status.setText("audio.cpp: checking...")
        self._background(lambda: _runtime_has_yue2(AUDIOCPP_EXE),
                         lambda ok, value: self._runtime_checked(ok, value, mode))

    def _runtime_checked(self, success, value, mode):
        ok, reason = value if success else (False, str(value))
        self._runtime_ok, self._runtime_reason = ok, reason
        self.install_button.setEnabled(True)
        self._set_generation_enabled(True)
        self.runtime_status.setText(f"audio.cpp: READY — {AUDIOCPP_EXE}" if ok else f"audio.cpp: {reason}")
        self.runtime_status.setStyleSheet("color: #58d68d;" if ok else "color: #f5b041;")
        if mode is not None: self._run_mode(mode, checked=True)
        elif not AUDIOCPP_EXE.exists() and not getattr(self, "_auto_install_attempted", False):
            self._auto_install_attempted = True
            self.install_runtime()

    def install_runtime(self) -> None:
        if self._background_busy or self._process.state() != QProcess.NotRunning or (self._installer and self._installer.isRunning()):
            return
        self._set_generation_enabled(False)
        self.install_button.setEnabled(False)
        self.install_button.setText("Installing...")
        self._installer = RuntimeInstallerThread(self)
        self._installer.message.connect(self.log)
        self._installer.finished_ok.connect(self._install_done)
        self._installer.start()

    def _install_done(self, ok: bool, message: str) -> None:
        self.log(f"[INSTALL] {message}")
        self.install_button.setEnabled(True)
        self.install_button.setText("Install / Repair audio.cpp")
        self._refresh_runtime_status()
        if not ok:
            QMessageBox.warning(
                self,
                "YuE2 audio.cpp installation",
                message
                + "\n\nThe helper did not accept a build without verified YuE2 support. "
                  "You can install a YuE2-capable dev CUDA build manually into:\n"
                + str(AUDIOCPP_DIR),
            )

    # --------------------------- browsing -------------------------------

    def _browse_file(self, edit: QLineEdit, caption: str, filter_text: str) -> None:
        start = edit.text().strip() or str(MODEL_DIR)
        filename, _ = QFileDialog.getOpenFileName(self, caption, start, filter_text)
        if filename:
            edit.setText(filename)

    def _browse_folder(self, edit: QLineEdit) -> None:
        start = edit.text().strip() or str(OUTPUT_DIR)
        folder = QFileDialog.getExistingDirectory(self, "Select output folder", start)
        if folder:
            edit.setText(folder)

    def _browse_abc(self, edit: QLineEdit) -> None:
        start = edit.text().strip() or str(MODEL_DIR)
        filename, _ = QFileDialog.getOpenFileName(self, "Select ABC notation file", start, "ABC notation (*.abc);;All files (*.*)")
        if filename:
            edit.setText(filename)

    def _browse_cover_audio(self) -> None:
        start = self.cover_audio.text().strip() or str(PROJECT_ROOT)
        filename, _ = QFileDialog.getOpenFileName(
            self, "Select source song for YuE2 cover", start,
            "Audio (*.wav *.mp3 *.flac *.m4a *.aac *.ogg *.wma);;All files (*.*)"
        )
        if filename:
            self.cover_audio.setText(filename)
            self.settings["cover_source_audio"] = filename

    def _browse_abc_into_editor(self, edit: QLineEdit, editor: QPlainTextEdit) -> None:
        self._browse_abc(edit)
        filename = edit.text().strip()
        if filename and Path(filename).is_file():
            try:
                editor.setPlainText(Path(filename).read_text(encoding="utf-8", errors="replace"))
            except Exception as exc:
                QMessageBox.warning(self, "YuE2 ABC", f"Could not read ABC file:\n{exc}")

    def _save_abc_editor(self, editor: QPlainTextEdit, edit: QLineEdit) -> None:
        text = editor.toPlainText().strip()
        if not text:
            QMessageBox.warning(self, "YuE2 ABC", "There is no ABC text to save.")
            return
        start = edit.text().strip() or str(OUTPUT_DIR / "score.abc")
        filename, _ = QFileDialog.getSaveFileName(self, "Save ABC notation", start, "ABC notation (*.abc);;All files (*.*)")
        if not filename:
            return
        if not filename.lower().endswith(".abc"):
            filename += ".abc"
        try:
            path = Path(filename)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text + "\n", encoding="utf-8")
            edit.setText(str(path))
            self.log(f"[ABC] Saved edited score: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "YuE2 ABC", f"Could not save ABC file:\n{exc}")

    def _materialize_editor_abc(self, mode: str) -> str:
        if mode == "cover":
            editor, edit = self.cover_abc_editor, self.cover_abc
        else:
            editor, edit = self.score_abc_editor, self.score_abc
        text = editor.toPlainText().strip()
        if not text:
            return edit.text().strip()
        work = TEMP_DIR / f"yue2_{mode}_working.abc"
        work.parent.mkdir(parents=True, exist_ok=True)
        work.write_text(text + "\n", encoding="utf-8")
        return str(work)

    def _refresh_sheetsage_status(self) -> None:
        if not hasattr(self, "sheetsage_status"):
            return
        if _sheetsage_ready():
            self.sheetsage_status.setText(f"READY — {SHEETSAGE_MODEL_DIR}")
            self.sheetsage_status.setStyleSheet("color: #58d68d;")
            self.sheetsage_install_button.setText("Repair SheetSage2")
        else:
            self.sheetsage_status.setText("NOT INSTALLED — required only for audio-to-cover transcription")
            self.sheetsage_status.setStyleSheet("color: #f5b041;")
            self.sheetsage_install_button.setText("Install SheetSage2")

    def install_sheetsage2(self) -> None:
        if self._sheetsage_installer and self._sheetsage_installer.isRunning():
            return
        self.sheetsage_install_button.setEnabled(False)
        self.sheetsage_install_button.setText("Installing...")
        self.cover_transcribe_button.setEnabled(False)
        self._sheetsage_installer = SheetSageInstallThread(self)
        self._sheetsage_installer.message.connect(self.log)
        self._sheetsage_installer.finished_ok.connect(self._sheetsage_install_done)
        self._sheetsage_installer.start()

    def _sheetsage_install_done(self, ok: bool, message: str) -> None:
        self.log(f"[SheetSage2] {message}")
        self.sheetsage_install_button.setEnabled(True)
        self.cover_transcribe_button.setEnabled(True)
        self._refresh_sheetsage_status()
        if ok:
            if self._pending_cover_after_transcribe and self.cover_audio.text().strip():
                QTimer.singleShot(0, lambda: self._start_cover_transcription(True))
            else:
                QMessageBox.information(self, "SheetSage2", message)
        else:
            self._pending_cover_after_transcribe = False
            QMessageBox.warning(self, "SheetSage2 installation", message)

    def _start_cover_transcription(self, auto_generate: bool = False) -> None:
        if self._sheetsage_transcriber and self._sheetsage_transcriber.isRunning():
            return
        source = self.cover_audio.text().strip()
        if not source or not Path(source).is_file():
            QMessageBox.warning(self, "YuE2 cover", "Choose the original audio/song first.")
            return
        if not _sheetsage_ready():
            self._pending_cover_after_transcribe = bool(auto_generate)
            self.install_sheetsage2()
            QMessageBox.information(self, "YuE2 cover", "SheetSage2 is required for audio covers. Its isolated installer has started; the cover transcription will continue automatically when installation finishes.")
            return
        self._pending_cover_after_transcribe = bool(auto_generate)
        out_dir = TEMP_DIR / "yue2_cover_transcription"
        self.cover_transcribe_button.setEnabled(False)
        self.cover_button.setEnabled(False)
        self.sheetsage_status.setText("Transcribing source audio...")
        self.sheetsage_status.setStyleSheet("color: #5dade2;")
        self._sheetsage_transcriber = SheetSageTranscribeThread(source, str(out_dir), self)
        self._sheetsage_transcriber.message.connect(self.log)
        self._sheetsage_transcriber.finished_ok.connect(self._cover_transcription_done)
        self._sheetsage_transcriber.start()

    def _cover_transcription_done(self, ok: bool, detail: str, abc: str) -> None:
        self.cover_transcribe_button.setEnabled(True)
        self.cover_button.setEnabled(True)
        self._refresh_sheetsage_status()
        if not ok:
            self.log(f"[SheetSage2] ERROR: {detail}")
            QMessageBox.critical(self, "YuE2 cover transcription", detail)
            self._pending_cover_after_transcribe = False
            return
        self.cover_abc.setText(detail)
        self.cover_abc_editor.setPlainText(abc)
        self.settings["last_abc"] = detail
        self.settings["cover_source_audio"] = self.cover_audio.text().strip()
        try:
            _write_json_atomic(SETTINGS_PATH, self.settings)
        except Exception:
            pass
        self.log(f"[SheetSage2] Melody-only cover score ready: {detail}")
        if self._pending_cover_after_transcribe:
            self._pending_cover_after_transcribe = False
            QTimer.singleShot(0, lambda: self._run_mode("cover"))

    # -------------------------- generation ------------------------------

    def _run_mode(self, mode: str, checked=False) -> None:
        if self._background_busy or (self._installer and self._installer.isRunning()): return
        if self._process.state() != QProcess.NotRunning:
            QMessageBox.information(self, "YuE2", "A YuE2 generation is already running.")
            return

        if not checked:
            self._refresh_runtime_status(mode)
            return
        ok, reason = self._runtime_ok, self._runtime_reason
        if not ok:
            self.log(f"[RUN] Runtime unavailable: {reason}")
            self.install_runtime()
            QMessageBox.warning(self, "YuE2", "A YuE2-capable audio.cpp runtime is required. Installation/repair has started.")
            return

        model = Path(self.model_edit.text().strip())
        vae = Path(self.vae_edit.text().strip())
        if not model.is_file():
            QMessageBox.warning(self, "YuE2", f"Select a valid YuE2 main GGUF file.\n\nDefault folder:\n{MODEL_DIR}")
            self.tabs.setCurrentIndex(3)
            return
        if not vae.is_file():
            QMessageBox.warning(self, "YuE2", f"Select a valid YuE2 VAE GGUF file.\n\nDefault folder:\n{MODEL_DIR}")
            self.tabs.setCurrentIndex(3)
            return
        if model.parent != vae.parent:
            self.log("[RUN] Warning: main GGUF and VAE are in different directories. YuE2 sidecars are resolved from the main model directory.")

        if mode == "generate":
            lyrics = self.gen_lyrics.toPlainText().strip()
            style = self.gen_style.toPlainText().strip()
            steps = self.gen_steps.value()
            seed = self.gen_seed.value()
            duration_seconds = self.gen_duration.value()
            cot = str(self.gen_mode.currentData())
            abc_file = ""
            requested_name = self.gen_name.text().strip()
            instrumental = self.gen_instrumental.isChecked()
            label = "yue2"
        elif mode == "cover":
            lyrics = self.cover_lyrics.toPlainText().strip()
            style = self.cover_style.toPlainText().strip()
            steps = self.cover_steps.value()
            seed = self.cover_seed.value()
            duration_seconds = self.cover_duration.value()
            cot = "melody"
            # Intended YuE2 cover workflow: source recording -> SheetSage2 melody-only ABC -> cot=melody.
            # If the user loaded source audio but has not transcribed it yet, Create Cover performs that stage first.
            if self.cover_audio.text().strip() and not self.cover_abc_editor.toPlainText().strip() and not self.cover_abc.text().strip():
                self._start_cover_transcription(True)
                return
            abc_file = self._materialize_editor_abc("cover")
            requested_name = self.cover_name.text().strip()
            instrumental = self.cover_instrumental.isChecked()
            label = "yue2_cover"
        else:
            lyrics = self.score_lyrics.toPlainText().strip()
            style = self.score_style.toPlainText().strip()
            steps = self.score_steps.value()
            seed = self.score_seed.value()
            duration_seconds = self.score_duration.value()
            cot = "full"
            abc_file = self._materialize_editor_abc("score")
            requested_name = self.score_name.text().strip()
            instrumental = self.score_instrumental.isChecked()
            label = "yue2_score"

        if not lyrics and not instrumental:
            QMessageBox.warning(self, "YuE2", "Lyrics cannot be empty. For instrumental music enable Instrumental mode; the helper will then supply YuE2-compatible bracketed instrumental directions automatically.")
            return
        if instrumental:
            # audio.cpp/YuE2 rejects an empty --lyrics value even for instrumental output.
            # The intended YuE2 workflow uses bracketed musical directions in the lyrics
            # channel, so preserve user-entered directions or provide safe defaults.
            if not lyrics:
                lyrics = "[Instrumental]\n[No vocals]"
            style_lower = style.lower()
            instrumental_tags = []
            if "instrumental" not in style_lower:
                instrumental_tags.append("instrumental")
            if "no vocals" not in style_lower:
                instrumental_tags.append("no vocals")
            if "no singing" not in style_lower:
                instrumental_tags.append("no singing")
            if instrumental_tags:
                style = (style.rstrip(" ,") + ", " + ", ".join(instrumental_tags)).strip(", ")
        if not style:
            QMessageBox.warning(self, "YuE2", "Style cannot be empty.")
            return
        if instrumental:
            self.log("[RUN] Instrumental mode enabled: sending YuE2-compatible bracketed instrumental directions plus no-vocal style guidance.")
        if abc_file and not Path(abc_file).is_file():
            QMessageBox.warning(self, "YuE2", "The selected ABC file does not exist.")
            return
        if mode in {"cover", "score"} and not abc_file:
            QMessageBox.warning(self, "YuE2", "This mode requires an ABC file.")
            return

        output_dir = Path(self.output_edit.text().strip() or OUTPUT_DIR)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_format = self.output_format_combo.currentData() or "wav"
        if requested_name:
            requested_path = Path(requested_name)
            # audio.cpp always renders WAV first; accept either .wav or .mp3 in the name field
            # without creating names such as song.mp3.wav.
            stem_name = requested_path.stem if requested_path.suffix.lower() in {".wav", ".mp3"} else requested_name
            output_name = stem_name + ".wav"
        else:
            output_name = f"{label}_{_timestamp()}.wav"
        output_path = output_dir / output_name

        if self.semantic_max_tokens_spin.value() < self.semantic_min_tokens_spin.value():
            QMessageBox.warning(self, "YuE2", "Semantic maximum tokens must be greater than or equal to minimum tokens.")
            return
        if self.abc_max_tokens_spin.value() < self.abc_min_tokens_spin.value():
            QMessageBox.warning(self, "YuE2", "ABC maximum tokens must be greater than or equal to minimum tokens.")
            return

        actual_seed = seed
        if seed < 0:
            actual_seed = int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF

        # audio.cpp Yue2 takes the package root as --model and the chosen GGUF
        # files through yue2.model_gguf / yue2.vae_gguf session options.
        args = [
            "--task", "gen",
            "--family", "yue2",
            "--model", str(model.parent),
            "--backend", self.backend_combo.currentText(),
            "--threads", str(self.threads_spin.value()),
            "--lyrics", lyrics,
            "--request-option", f"style={style}",
            "--request-option", f"cot={cot}",
            "--request-option", f"num_inference_steps={steps}",
            "--seed", str(actual_seed),
            "--session-option", f"yue2.model_gguf={model.name}",
            "--session-option", f"yue2.vae_gguf={vae.name}",
            "--session-option", f"yue2.weight_type={self.weight_type_combo.currentText()}",
            "--session-option", f"yue2.model_weight_type={self.model_weight_type_combo.currentText()}",
            "--session-option", f"yue2.vae_weight_type={self.vae_weight_type_combo.currentText()}",
            "--session-option", f"yue2.model_weight_context_mb={self.model_weight_context_spin.value()}",
            "--session-option", f"yue2.vae_weight_context_mb={self.vae_weight_context_spin.value()}",
            "--session-option", f"yue2.ar_prefill_graph_arena_mb={self.ar_prefill_arena_spin.value()}",
            "--session-option", f"yue2.ar_decode_graph_arena_mb={self.ar_decode_arena_spin.value()}",
            "--session-option", f"yue2.nar_graph_arena_mb={self.nar_arena_spin.value()}",
            "--session-option", f"yue2.vae_graph_arena_mb={self.vae_arena_spin.value()}",
            "--out", str(output_path),
        ]
        if abc_file:
            args.extend(["--request-option", f"abc_file={abc_file}"])

        # Official YuE2 request options from audio.cpp dev docs. Keep these as
        # explicit request options so the GUI exactly reflects the runtime API.
        if not self.cfg_auto_check.isChecked():
            args.extend(["--request-option", f"cfg_scale={self.cfg_scale_spin.value():.6g}"])
        # Duration controller: YuE2 is ~50 semantic tokens/second.  Force the
        # semantic stage to run slightly beyond the requested duration, then
        # sample-trim the final WAV in _generation_done().
        duration_tokens = _duration_token_budget(duration_seconds)
        self.log(
            f"[RUN] target duration={duration_seconds}s -> forced semantic token budget={duration_tokens} "
            f"(50 tok/s + {int((YUE2_DURATION_OVERSHOOT - 1.0) * 100)}% overshoot)"
        )

        advanced = {
            "abc_temperature": self.abc_temperature_spin.value(),
            "abc_top_p": self.abc_top_p_spin.value(),
            "abc_top_k": self.abc_top_k_spin.value(),
            "abc_repetition_penalty": self.abc_rep_spin.value(),
            "abc_penalty_window": self.abc_window_spin.value(),
            "abc_min_tokens": self.abc_min_tokens_spin.value(),
            "abc_max_tokens": self.abc_max_tokens_spin.value(),
            "semantic_temperature": self.semantic_temperature_spin.value(),
            "semantic_top_p": self.semantic_top_p_spin.value(),
            "semantic_top_k": self.semantic_top_k_spin.value(),
            "semantic_repetition_penalty": self.semantic_rep_spin.value(),
            "semantic_penalty_window": self.semantic_window_spin.value(),
            "semantic_min_tokens": duration_tokens,
            "semantic_max_tokens": duration_tokens,
        }
        for key, value in advanced.items():
            if isinstance(value, float):
                value = f"{value:.6g}"
            args.extend(["--request-option", f"{key}={value}"])

        if self.cli_log_check.isChecked():
            args.append("--log")

        self.settings.update({
            "use_framevision_queue": bool(self.queue_check.isChecked()),
            "model_gguf": str(model),
            "vae_gguf": str(vae),
            "threads": self.threads_spin.value(),
            "steps": steps,
            "seed": seed,
            "duration_seconds": duration_seconds,
            "backend": self.backend_combo.currentText(),
            "output_dir": str(output_dir),
            "output_format": output_format,
            "last_abc": abc_file,
            "cover_source_audio": self.cover_audio.text().strip(),
            "last_style": style,
            "last_lyrics": lyrics,
            "log_cli": self.cli_log_check.isChecked(),
            "cfg_auto": self.cfg_auto_check.isChecked(),
            "cfg_scale": self.cfg_scale_spin.value(),
            "abc_temperature": self.abc_temperature_spin.value(),
            "abc_top_p": self.abc_top_p_spin.value(),
            "abc_top_k": self.abc_top_k_spin.value(),
            "abc_repetition_penalty": self.abc_rep_spin.value(),
            "abc_penalty_window": self.abc_window_spin.value(),
            "abc_min_tokens": self.abc_min_tokens_spin.value(),
            "abc_max_tokens": self.abc_max_tokens_spin.value(),
            "semantic_temperature": self.semantic_temperature_spin.value(),
            "semantic_top_p": self.semantic_top_p_spin.value(),
            "semantic_top_k": self.semantic_top_k_spin.value(),
            "semantic_repetition_penalty": self.semantic_rep_spin.value(),
            "semantic_penalty_window": self.semantic_window_spin.value(),
            "semantic_min_tokens": self.semantic_min_tokens_spin.value(),
            "semantic_max_tokens": self.semantic_max_tokens_spin.value(),
            "weight_type": self.weight_type_combo.currentText(),
            "model_weight_type": self.model_weight_type_combo.currentText(),
            "vae_weight_type": self.vae_weight_type_combo.currentText(),
            "model_weight_context_mb": self.model_weight_context_spin.value(),
            "vae_weight_context_mb": self.vae_weight_context_spin.value(),
            "ar_prefill_graph_arena_mb": self.ar_prefill_arena_spin.value(),
            "ar_decode_graph_arena_mb": self.ar_decode_arena_spin.value(),
            "nar_graph_arena_mb": self.nar_arena_spin.value(),
            "vae_graph_arena_mb": self.vae_arena_spin.value(),
        })
        _write_json_atomic(SETTINGS_PATH, self.settings)

        self.log(f"[RUN] mode={mode} cot={cot} backend={self.backend_combo.currentText()} ode_steps={steps} seed={actual_seed}")
        self.log(f"[RUN] style={style}")
        # Keep the exact lyrics available for reproducibility without losing line breaks in the log.
        self.log(f"[RUN] lyrics={lyrics!r}")
        style_l = style.lstrip().lower()
        if style_l.startswith(("create ", "make ", "generate ", "transform ", "turn this ", "create a cover", "make a cover")):
            self.log(
                "[RUN] WARNING: Style looks like an instruction prompt. YuE2 expects compact style descriptors "
                "(language, genre, voice, tempo, instruments, groove/production), not commands such as "
                "'create a cover' or 'transform this song'."
            )
        self.log(
            f"[RUN] semantic temp={self.semantic_temperature_spin.value()} top_p={self.semantic_top_p_spin.value()} "
            f"top_k={self.semantic_top_k_spin.value()} rep={self.semantic_rep_spin.value()} "
            f"tokens={duration_tokens}..{duration_tokens} (duration managed)"
        )
        if cot != "off":
            self.log(
                f"[RUN] abc temp={self.abc_temperature_spin.value()} top_p={self.abc_top_p_spin.value()} "
                f"top_k={self.abc_top_k_spin.value()} rep={self.abc_rep_spin.value()} "
                f"tokens={self.abc_min_tokens_spin.value()}..{self.abc_max_tokens_spin.value()}"
            )
        self.log(f"[RUN] model={model}")
        self.log(f"[RUN] vae={vae}")
        if abc_file:
            self.log(f"[RUN] abc={abc_file}")
            try:
                abc_lines = Path(abc_file).read_text(encoding="utf-8", errors="replace").splitlines()
                header = {}
                for line in abc_lines:
                    stripped = line.strip()
                    if len(stripped) >= 2 and stripped[1:2] == ":" and stripped[:1] in {"M", "L", "Q", "K"}:
                        header[stripped[0]] = stripped[2:].strip()
                    if all(k in header for k in ("M", "L", "Q", "K")):
                        break
                self.log(
                    "[RUN] abc header: "
                    f"meter={header.get('M', '?')} note_length={header.get('L', '?')} "
                    f"tempo={header.get('Q', '?')} key={header.get('K', '?')}"
                )
            except Exception as exc:
                self.log(f"[RUN] abc header read failed: {exc}")
        final_output_path = output_path.with_suffix(".mp3") if output_format == "mp3_320" else output_path
        self.log(f"[RUN] output={output_path}")
        self.log(f"[RUN] save_format={'MP3 320 kbps' if output_format == 'mp3_320' else 'WAV (lossless)'} final_output={final_output_path}")
        if self._embedded_in_framevision and self.queue_check.isChecked():
            try:
                try:
                    from helpers.queue_adapter import enqueue_tool_job
                except ImportError:
                    from queue_adapter import enqueue_tool_job
                enqueue_tool_job(
                    job_type="yue2_generate", input_path=str(abc_file or ""),
                    out_dir=str(output_dir.resolve()),
                    args={
                        "label": f"YuE2 {mode}: {output_path.stem} (seed {actual_seed})",
                        "engine": "yue2", "queue_family": "yue2",
                        "executable": str(AUDIOCPP_EXE), "cli_args": args,
                        "cwd": str(PROJECT_ROOT), "outfile": str(output_path),
                        "duration_seconds": int(duration_seconds), "output_format": output_format,
                        "log_file": str(LOG_DIR / f"yue2_queue_{_timestamp()}.log"),
                    }, priority=620,
                )
                self.log(f"[QUEUE] Added YuE2 {mode} to FrameVision queue: {output_path}")
            except Exception as exc:
                self.log(f"[QUEUE] Failed: {exc!r}")
                QMessageBox.warning(self, "FrameVision Queue", f"Could not add YuE2 job to the FrameVision queue.\n\n{exc}")
            return
        self._pending_duration_target = (str(output_path), int(duration_seconds), output_format)
        self._set_generation_enabled(False)
        self._process.start_command(str(AUDIOCPP_EXE), args, str(output_path))

    def _set_generation_enabled(self, enabled: bool) -> None:
        self.gen_button.setEnabled(enabled)
        self.cover_button.setEnabled(enabled)
        self.score_button.setEnabled(enabled)

    def _generation_done(self, ok: bool, target: str) -> None:
        self._set_generation_enabled(True)
        if ok and Path(target).is_file():
            requested_duration = None
            output_format = "wav"
            if self._pending_duration_target and self._pending_duration_target[0] == target:
                requested_duration = self._pending_duration_target[1]
                if len(self._pending_duration_target) >= 3:
                    output_format = self._pending_duration_target[2]
            self._pending_duration_target = None

            self._set_generation_enabled(False)
            self.install_button.setEnabled(False)
            def postprocess():
                trim = _trim_wav_exact(Path(target), requested_duration) if requested_duration is not None else None
                mp3 = _convert_wav_to_mp3_320(Path(target)) if output_format == "mp3_320" else None
                return trim, mp3
            self._background(postprocess, lambda success, value: self._postprocess_done(success, value, target))
        elif ok:
            self.log(f"[DONE] Process returned success but output was not found: {target}")
            QMessageBox.warning(self, "YuE2", "audio.cpp returned success but the expected WAV file was not found. Check the Logs tab.")
        else:
            self._pending_duration_target = None
            self.log("[ERROR] YuE2 generation failed. See log output above.")
            QMessageBox.critical(self, "YuE2", "Generation failed. Check the Logs tab and the saved log file.")

    def _postprocess_done(self, success, value, target):
        self._set_generation_enabled(True)
        self.install_button.setEnabled(True)
        final_target = Path(target)
        warnings = []
        if success:
            trim, mp3 = value
            if trim:
                self.log(f"[DURATION] {trim[1]}")
                if not trim[0]: warnings.append("Duration trimming failed: " + trim[1])
            if mp3:
                self.log(f"[OUTPUT] {mp3[1]}")
                if mp3[0] and mp3[2]: final_target = mp3[2]
                else: warnings.append("MP3 conversion failed: " + mp3[1])
        else: warnings.append(str(value))
        self.log(f"[DONE] YuE2 generation finished: {final_target}")
        if warnings: QMessageBox.warning(self, "YuE2", "\n".join(warnings))
        QMessageBox.information(self, "YuE2", f"Generation complete:\n{final_target}")

    def closeEvent(self, event):  # noqa: N802
        try:
            self.save_settings(quiet=True)
        except Exception:
            pass
        if self._process.state() != QProcess.NotRunning:
            self._process.kill()
            self._process.waitForFinished(3000)
        super().closeEvent(event)


# Friendly aliases for FrameVision import patterns.
Yue2Window = YuE2Window
Yue2Helper = YuE2Window


class Yue2Pane(QWidget):
    """Embeddable YuE2 QWidget for FrameVision / composite helper tabs."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._window = YuE2Window(embedded=True)
        try:
            central = self._window.takeCentralWidget()
        except Exception:
            central = self._window.centralWidget()
        if central is None:
            central = QWidget()
        try:
            central.setParent(self)
        except Exception:
            pass

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(central, 1)

    def closeEvent(self, event):  # noqa: N802
        try:
            self._window.closeEvent(event)
            if event.isAccepted():
                return
        except Exception:
            pass
        super().closeEvent(event)


def create_pane(parent=None) -> QWidget:
    """Factory for embedding YuE2 without opening a separate top-level window."""
    return Yue2Pane(parent)


def create_window(parent=None) -> YuE2Window:
    return YuE2Window(parent)


if __name__ == "__main__":
    app = QApplication.instance() or QApplication(sys.argv)
    window = YuE2Window()
    window.show()
    sys.exit(app.exec())
