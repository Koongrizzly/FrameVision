from __future__ import annotations

import hashlib
import json
import tempfile
import math
import os
import shutil
import subprocess
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from runtime.paths import ROOT

BIN_DIR = ROOT / "presets" / "bin"
TOOLS = ("ffmpeg.exe", "ffprobe.exe", "ffplay.exe")
DOWNLOAD_URL = "https://github.com/GyanD/codexffmpeg/releases/download/8.0.1/ffmpeg-8.0.1-essentials_build.zip"
PACKAGE_REVISION = "gyan-8.0.1-essentials-nvenc13-r1"
DOWNLOAD_SHA256 = "e2aaeaa0fdbc397d4794828086424d4aaa2102cef1fb6874f6ffd29c0b88b673"
STATE_FILE = ROOT / "presets" / "setsave" / "ffmpeg_bundle.json"
DOWNLOAD_NAME = ".ffmpeg-8.0.1-essentials.zip"
USER_AGENT = "MiniMax-H3-Standalone/1.0"


def tool_path(name: str) -> Path:
    name = Path(name).name.lower()
    if name not in TOOLS:
        raise ValueError(f"Unsupported FFmpeg tool: {name}")
    return BIN_DIR / name


def missing_tools() -> list[str]:
    return [name for name in TOOLS if not (BIN_DIR / name).is_file() or (BIN_DIR / name).stat().st_size == 0]


def tools_ready() -> bool:
    return not missing_tools()


def verify_tools(run_version_check: bool = True, folder=None) -> tuple[bool, list[str]]:
    folder = BIN_DIR if folder is None else folder
    missing = [name for name in TOOLS if not (folder / name).is_file() or (folder / name).stat().st_size == 0]
    if missing:
        return False, [f"Missing {name}" for name in missing]
    if not run_version_check:
        return True, []
    errors: list[str] = []
    for name in TOOLS:
        exe = folder / name
        try:
            p = subprocess.run(
                [str(exe), "-version"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8,
                check=False,
            )
            if p.returncode != 0:
                errors.append(f"{name} returned exit code {p.returncode}")
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    return not errors, errors


def _worker_count() -> int:
    try:
        value = int(os.environ.get("MINIMAX_H3_DOWNLOAD_WORKERS", "8"))
    except Exception:
        value = 8
    return max(2, min(16, value))


def _probe(url: str) -> tuple[int | None, bool]:
    headers = {"User-Agent": USER_AGENT}
    total = None
    ranges = False
    try:
        r = requests.head(url, allow_redirects=True, headers=headers, timeout=30)
        r.raise_for_status()
        if r.headers.get("Content-Length"):
            total = int(r.headers["Content-Length"])
        ranges = "bytes" in (r.headers.get("Accept-Ranges") or "").lower()
    except Exception:
        pass

    if total is None or not ranges:
        try:
            with requests.get(
                url,
                headers={**headers, "Range": "bytes=0-0"},
                stream=True,
                allow_redirects=True,
                timeout=(30, 120),
            ) as r:
                r.raise_for_status()
                if r.status_code == 206:
                    ranges = True
                    content_range = r.headers.get("Content-Range") or ""
                    if "/" in content_range:
                        total = int(content_range.rsplit("/", 1)[1])
                elif total is None and r.headers.get("Content-Length"):
                    total = int(r.headers["Content-Length"])
        except Exception:
            pass
    return total, ranges


def _single_download(url: str, archive: Path, progress, total: int | None = None) -> None:
    part = archive.with_suffix(archive.suffix + ".part")
    headers = {"User-Agent": USER_AGENT}
    start = part.stat().st_size if part.exists() else 0
    if start:
        headers["Range"] = f"bytes={start}-"

    with requests.get(url, headers=headers, stream=True, allow_redirects=True, timeout=(30, 120)) as r:
        if start and r.status_code == 200:
            start = 0
            part.unlink(missing_ok=True)
        r.raise_for_status()

        mode = "ab" if start and r.status_code == 206 else "wb"
        if r.headers.get("Content-Range"):
            try:
                total = int(r.headers["Content-Range"].rsplit("/", 1)[1])
            except Exception:
                pass
        elif total is None and r.headers.get("Content-Length"):
            total = int(r.headers["Content-Length"]) + (start if mode == "ab" else 0)

        done = start if mode == "ab" else 0
        started = last = time.time()
        with open(part, mode) as dst:
            for block in r.iter_content(chunk_size=2 * 1024 * 1024):
                if not block:
                    continue
                dst.write(block)
                done += len(block)
                now = time.time()
                if now - last >= 1:
                    speed = done / max(0.001, now - started) / (1024 ** 2)
                    if total:
                        progress(f"Downloading FFmpeg: {done * 100 / total:.1f}% | {speed:.1f} MiB/s")
                    else:
                        progress(f"Downloading FFmpeg: {done / (1024 ** 2):.0f} MiB | {speed:.1f} MiB/s")
                    last = now

    os.replace(part, archive)


def _parallel_download(url: str, archive: Path, total: int, progress) -> None:
    workers = _worker_count()
    part_dir = archive.parent / ".ffmpeg-download-parts"
    shutil.rmtree(part_dir, ignore_errors=True)
    part_dir.mkdir(parents=True, exist_ok=True)

    chunk_size = int(math.ceil(total / workers))
    spans: list[tuple[int, int, int]] = []
    for i in range(workers):
        start = i * chunk_size
        end = min(total - 1, start + chunk_size - 1)
        if start <= end:
            spans.append((i, start, end))
    workers = len(spans)

    state = {
        "bytes": [0] * workers,
        "done": [False] * workers,
    }
    lock = threading.Lock()

    def fetch(slot: int, start: int, end: int) -> None:
        target = part_dir / f"{slot:02d}.part"
        expected = end - start + 1
        downloaded = 0

        for attempt in range(1, 6):
            try:
                existing = target.stat().st_size if target.exists() else 0
                if existing > expected:
                    target.unlink(missing_ok=True)
                    existing = 0
                downloaded = existing
                with lock:
                    state["bytes"][slot] = existing
                if existing >= expected:
                    with lock:
                        state["done"][slot] = True
                    return

                headers = {
                    "User-Agent": USER_AGENT,
                    "Range": f"bytes={start + existing}-{end}",
                }
                with requests.get(
                    url,
                    headers=headers,
                    stream=True,
                    allow_redirects=True,
                    timeout=(30, 120),
                ) as r:
                    r.raise_for_status()
                    if r.status_code != 206:
                        raise RuntimeError(f"range request returned HTTP {r.status_code}")
                    with open(target, "ab") as dst:
                        for block in r.iter_content(chunk_size=2 * 1024 * 1024):
                            if not block:
                                continue
                            dst.write(block)
                            downloaded += len(block)
                            with lock:
                                state["bytes"][slot] = downloaded

                if downloaded != expected:
                    raise RuntimeError(f"incomplete range {slot + 1}")

                with lock:
                    state["done"][slot] = True
                return
            except Exception:
                if attempt >= 5:
                    raise
                time.sleep(attempt)

    started = last = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, slot, start, end) for slot, start, end in spans]
        while True:
            if all(f.done() for f in futures):
                break
            now = time.time()
            if now - last >= 1:
                with lock:
                    done_bytes = sum(state["bytes"])
                    complete = sum(1 for x in state["done"] if x)
                speed = done_bytes / max(0.001, now - started) / (1024 ** 2)
                active = workers - complete
                progress(
                    f"Downloading FFmpeg: {done_bytes * 100 / total:.1f}% | "
                    f"{speed:.1f} MiB/s | {active} active"
                )
                last = now
            time.sleep(0.2)

        for future in futures:
            future.result()

    with open(archive, "wb") as dst:
        for slot, _start, _end in spans:
            with open(part_dir / f"{slot:02d}.part", "rb") as src:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)

    if archive.stat().st_size != total:
        raise RuntimeError(
            f"FFmpeg download size mismatch: {archive.stat().st_size} bytes, expected {total}"
        )

    shutil.rmtree(part_dir, ignore_errors=True)


def _download_archive(archive: Path, progress) -> None:
    total, ranges = _probe(DOWNLOAD_URL)
    try:
        if total and ranges and total >= 32 * 1024 * 1024:
            _parallel_download(DOWNLOAD_URL, archive, total, progress)
        else:
            _single_download(DOWNLOAD_URL, archive, progress, total)
    except Exception as exc:
        # A mirror/CDN can occasionally advertise range support but reject
        # parallel requests. Retry cleanly with one stream rather than failing
        # the first-start setup.
        progress(f"Retrying FFmpeg download...")
        shutil.rmtree(archive.parent / ".ffmpeg-download-parts", ignore_errors=True)
        archive.unlink(missing_ok=True)
        _single_download(DOWNLOAD_URL, archive, progress, total)


def bundle_state():
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _fingerprint():
    return {name: [(BIN_DIR / name).stat().st_size, (BIN_DIR / name).stat().st_mtime_ns] for name in TOOLS}


def bundle_current():
    try:
        state = bundle_state()
        return tools_ready() and state.get("revision") == PACKAGE_REVISION and state.get("files") == _fingerprint()
    except OSError:
        return False


def nvenc_test(folder):
    try:
        result = subprocess.run([str(folder / "ffmpeg.exe"), "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=size=128x128:rate=24", "-frames:v", "3", "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True, text=True, errors="replace", timeout=25, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return {"ok": result.returncode == 0, "detail": (result.stderr.strip()[-1500:] or ("H264 NVENC encode passed" if result.returncode == 0 else f"Exit {result.returncode}"))}
    except Exception as exc:
        return {"ok": False, "detail": str(exc)}


def _save_state(nvenc):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps({"revision": PACKAGE_REVISION, "files": _fingerprint(), "nvenc": nvenc}, indent=2), encoding="utf-8")
    os.replace(tmp, STATE_FILE)


def nvenc_status_text():
    if not bundle_current():
        return "Compatibility update pending; NVENC not tested for this bundle."
    test = bundle_state().get("nvenc", {})
    return "H264 NVENC: " + ("passed installation test" if test.get("ok") else "unavailable at installation test: " + str(test.get("detail", "unknown"))[:350])


def ensure_ffmpeg_tools(progress=print, *, migrate=False, force=False) -> tuple[bool, str]:
    """Worker callers only repair missing tools; startup/manual installer may migrate."""
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    if not force and tools_ready() and (not migrate or bundle_current()):
        ok, errors = verify_tools(True)
        if ok:
            return True, f"FFmpeg tools ready in {BIN_DIR}"
    # Lock serializes installers; Windows also refuses replacement of running EXEs.
    lock = BIN_DIR / ".ffmpeg-install.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError:
        return False, "FFmpeg installation lock exists; another installer may be active."
    try:
        with tempfile.TemporaryDirectory(prefix=".ffmpeg-stage-", dir=BIN_DIR) as work:
            stage = Path(work)
            archive = stage / DOWNLOAD_NAME
            progress("Downloading compatible FFmpeg 8.0.1 bundle...")
            _download_archive(archive, progress)
            with archive.open("rb") as src:
                digest = hashlib.file_digest(src, "sha256").hexdigest()
            if digest != DOWNLOAD_SHA256:
                raise RuntimeError("FFmpeg archive SHA-256 mismatch; existing binaries untouched")
            progress("Extracting verified FFmpeg tools...")
            with zipfile.ZipFile(archive) as zf:
                for name in TOOLS:
                    matches = [n for n in zf.namelist() if n.lower().endswith("/bin/" + name)]
                    if len(matches) != 1:
                        raise RuntimeError(f"Expected exactly one {name} in archive")
                    with zf.open(matches[0]) as src, (stage / name).open("wb") as dst:
                        shutil.copyfileobj(src, dst)
            ok, errors = verify_tools(True, stage)
            if not ok:
                raise RuntimeError("Staged verification failed: " + "; ".join(errors))
            test = nvenc_test(stage)
            progress("NVENC: " + test["detail"])
            # Preserve a working hardware encoder if the candidate regresses it.
            if not test["ok"] and tools_ready() and nvenc_test(BIN_DIR)["ok"]:
                raise RuntimeError("Candidate NVENC test failed but existing encoder works; retaining original bundle")
            backup = Path(tempfile.mkdtemp(prefix="ffmpeg-", dir=_backup_root()))
            for name in TOOLS:
                if (BIN_DIR / name).exists():
                    shutil.copy2(BIN_DIR / name, backup / name)
            replaced = []
            try:
                for name in TOOLS:
                    os.replace(stage / name, BIN_DIR / name)
                    replaced.append(name)
                ok, errors = verify_tools(True)
                if not ok:
                    raise RuntimeError("Installed verification failed: " + "; ".join(errors))
                _save_state(test)
            except Exception:
                for name in reversed(replaced):
                    old = backup / name
                    if old.exists():
                        shutil.copy2(old, BIN_DIR / name)
                    else:
                        (BIN_DIR / name).unlink(missing_ok=True)
                raise
            progress(f"FFmpeg verified; previous binaries backed up in {backup}")
            return True, f"FFmpeg tools installed and verified in {BIN_DIR}"
    except Exception as exc:
        return False, str(exc)
    finally:
        lock.unlink(missing_ok=True)


def _backup_root():
    path = ROOT / "backups" / "ffmpeg_bundle"
    path.mkdir(parents=True, exist_ok=True)
    return path
