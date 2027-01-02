from __future__ import annotations
import os
import urllib.request, urllib.error, sys, io, json, time, shutil, zipfile, argparse, urllib.request, glob
from pathlib import Path
from typing import Optional, Any, List
import subprocess, hashlib, datetime, re
# --- begin: FFmpeg & RIFE installers (minimal) ---
import zipfile as _zipfile
import urllib.request as _url
from pathlib import Path as _P

def _fv_dl(_urlsrc: str, _dst: _P) -> bool:
    try:
        print("[externals] download:", _urlsrc)
        _dst.parent.mkdir(parents=True, exist_ok=True)
        with _url.urlopen(_urlsrc, timeout=180) as r, open(_dst, "wb") as f:
            f.write(r.read())
        return True
    except Exception as e:
        print("[externals] download failed:", e, "@", _urlsrc)
        try: _dst.unlink()
        except Exception: pass
        return False

def ensure_ffmpeg_bins():
    # Root: parent of this script (…/scripts/download_externals.py -> project root)
    root = (globals().get("ROOT") or _P(__file__).resolve().parent.parent)
    bin_dir = root / "presets" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    targets = ["ffmpeg.exe", "ffplay.exe", "ffprobe.exe"]

    cache = root / ".dl_cache"
    cache.mkdir(parents=True, exist_ok=True)

    # Keep this as "latest" if you prefer always-up-to-date builds.
    # Note: the installer records the exact build info (ffmpeg -version + sha256) into presets/setsave/
    url = "https://github.com/BtbN/FFmpeg-Builds/releases/latest/download/ffmpeg-master-latest-win64-gpl.zip"
    zpath = cache / Path(url).name

    # Install bins if missing
    if not all((bin_dir / t).exists() for t in targets):
        if not zpath.exists() and not _fv_dl(url, zpath):
            print("[externals] FFmpeg ZIP fetch failed; skipping")
            return
        with _zipfile.ZipFile(zpath, "r") as z:
            names = z.namelist()
            for w in targets:
                cand = [n for n in names if n.lower().endswith("/" + w) or n.lower().endswith("\\" + w) or n.lower().endswith(w)]
                if cand:
                    with z.open(cand[0]) as src, open(bin_dir / w, "wb") as out:
                        out.write(src.read())
        print("[externals] ffmpeg bins installed to", bin_dir)
    else:
        print("[externals] ffmpeg bins already present")

    # Keep machine-specific build details separate from release licences
    _fv_record_ffmpeg_build(root=root, bin_dir=bin_dir, ffmpeg_url=url, zip_path=zpath if zpath.exists() else None)

def ensure_rife_pack():
    root = (globals().get("ROOT") or _P(__file__).resolve().parent.parent)
    target = root / "models" / "rife-ncnn-vulkan"
    want_dirs = {"rife", "rife-anime", "rife-HD", "rife-UHD", "rife-v4.6", "rife-v4"}
    want_files = {"rife-ncnn-vulkan.exe", "vcomp140.dll", "LICENSE", "README.md"}
    if (target / "rife-ncnn-vulkan.exe").exists():
        print("[externals] RIFE pack already present")
        return
    cache = root / ".dl_cache"
    cache.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-windows.zip"
    zpath = cache / "rife-ncnn-vulkan-20221029-windows.zip"
    if not zpath.exists() and not _fv_dl(url, zpath):
        print("[externals] RIFE ZIP fetch failed; skipping")
        return
    target.mkdir(parents=True, exist_ok=True)
    with _zipfile.ZipFile(zpath, "r") as z:
        for name in z.namelist():
            norm = name.replace("\\", "/")
            base = norm.split("/")[-1]
            parts = norm.split("/")
            # copy wanted top-level files
            if base in want_files and not norm.endswith("/"):
                out = target / base
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as src, open(out, "wb") as f:
                    f.write(src.read())
            # copy everything under wanted dirs
            for d in list(want_dirs):
                if f"/{d}/" in "/" + norm and not norm.endswith("/"):
                    idx = parts.index(d)
                    sub = "/".join(parts[idx:])
                    out = target / sub
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(name) as src, open(out, "wb") as f:
                        f.write(src.read())
                    break
    print("[externals] RIFE pack installed to", target)

def _fv_sha256(p: _P) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def _fv_record_ffmpeg_build(root: _P, bin_dir: _P, ffmpeg_url: str, zip_path: Optional[_P] = None) -> None:
    """Record the local build without changing release licence files."""
    try:
        ffmpeg_exe = bin_dir / "ffmpeg.exe"
        if not ffmpeg_exe.exists():
            return

        save_dir = root / "presets" / "setsave"
        save_dir.mkdir(parents=True, exist_ok=True)
        build_info_path = save_dir / "ffmpeg_build_info.txt"

        # Capture "ffmpeg -version" output
        try:
            cp = subprocess.run(
                [str(ffmpeg_exe), "-version"],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=20,
                creationflags=(subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0),
            )
            out = (cp.stdout or "") + ("\n" + cp.stderr if cp.stderr else "")
        except Exception as e:
            out = f"[error] failed to run ffmpeg -version: {e}\n"

        # Write build info log (always overwrite with latest info)
        stamp = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        header = f"Captured at (UTC): {stamp}\nFFmpeg URL: {ffmpeg_url}\n"
        if zip_path and zip_path.exists():
            header += f"ZIP SHA256: {_fv_sha256(zip_path)}\nZIP Path: {zip_path}\n"
        header += f"ffmpeg.exe SHA256: {_fv_sha256(ffmpeg_exe)}\n\n"
        build_info_path.write_text(header + out, encoding="utf-8", errors="replace")

        print("[externals] FFmpeg build details:", build_info_path)
    except Exception as e:
        print("[externals] (warn) failed recording FFmpeg build info:", e)

# --- end: FFmpeg & RIFE installers (minimal) ---

try:
    from huggingface_hub import snapshot_download
except Exception:
    snapshot_download = None

ROOT     = Path(__file__).resolve().parents[1]
MODELS   = ROOT / "models"
EXTERNAL = ROOT / "externals"
CACHE    = ROOT / ".dl_cache"
HF_CACHE = ROOT / ".hf_cache"
URLS_DIR = ROOT / ".urls"
for p in (MODELS, EXTERNAL, CACHE, HF_CACHE, URLS_DIR):
    p.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(HF_CACHE))
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

def log(m: str): print(f"[externals] {m}", flush=True)

# --------------------------- HTTP helpers ---------------------------
def http_json(url: str, retries: int = 3, timeout: int = 30) -> Any:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    last = None
    for i in range(retries):
        try:
            headers = {"User-Agent": "Mozilla/5.0"}
            if token:
                headers["Authorization"] = f"Bearer {token}"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except Exception as e:
            last = e; time.sleep(1.5*(i+1))
    raise RuntimeError(f"GET {url} failed: {last}")

def http_fetch(url: str, out: Path, retries: int = 3, timeout: int = 240) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for i in range(retries):
        try:
            headers = {"User-Agent": "Mozilla/5.0"}
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r, open(out, "wb") as f:
                shutil.copyfileobj(r, f)
            # validate ZIP signature
            with open(out, "rb") as f:
                sig = f.read(4)
            if sig != b"PK\x03\x04":
                raise RuntimeError("not a zip (bad signature)")
            return out
        except Exception as e:
            last = e; time.sleep(1.5*(i+1))
    raise RuntimeError(f"download failed: {last} @ {url}")

# --------------------------- ZIP helpers ---------------------------
def extract_to_temp(zip_path: Path) -> Path:
    tmp = CACHE / f"__unpack_{zip_path.stem}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(tmp)
    # If single top-level dir, descend
    entries = [p for p in tmp.iterdir()]
    src = entries[0] if len(entries)==1 and entries[0].is_dir() else tmp
    return src  # caller removes only the per-archive extraction directory

def copy_models_anywhere(from_dir: Path, to_dir: Path) -> tuple[int,int]:
    """Copy ANY *.bin/*.param under from_dir to to_dir.
    Returns (added, skipped_existing).
    """
    to_dir.mkdir(parents=True, exist_ok=True)
    added = 0; skipped = 0

    # Prefer structured copy from directories named models*
    did_structured = False
    for d in from_dir.rglob("*"):
        if d.is_dir() and d.name.lower().startswith("models"):
            did_structured = True
            for root,_,files in os.walk(d):
                rel = Path(root).relative_to(d)
                out = to_dir / rel
                out.mkdir(parents=True, exist_ok=True)
                for f in files:
                    if f.lower().endswith(".bin") or f.lower().endswith(".param"):
                        src = Path(root)/f
                        dst = out/f
                        if dst.exists():
                            skipped += 1
                        else:
                            shutil.copy2(src, dst); added += 1

    # Fallback: gather all loose *.bin/*.param anywhere
    if not did_structured:
        for p in from_dir.rglob("*"):
            if p.is_file() and (p.suffix.lower() in (".bin",".param")):
                dst = to_dir / p.name
                if dst.exists():
                    skipped += 1
                else:
                    shutil.copy2(p, dst); added += 1
    return added, skipped

def merge_upscale_tools(from_dir: Path, family: str) -> None:
    out = MODELS / family
    out.mkdir(parents=True, exist_ok=True)
    for item in from_dir.iterdir():
        tgt = out / item.name
        if item.is_dir():
            shutil.copytree(item, tgt, dirs_exist_ok=True)
        else:
            try: shutil.copy2(item, tgt)
            except Exception: pass

def present_any_models(folder: Path) -> bool:
    return any(folder.rglob("*.bin")) or any(folder.rglob("*.param"))

# --------------------------- Source picking ---------------------------
def pick_github_asset(owner: str, repo: str, name_contains: str="windows.zip") -> Optional[str]:
    endpoints = [f"https://api.github.com/repos/{owner}/{repo}/releases/latest",
                 f"https://api.github.com/repos/{owner}/{repo}/releases"]
    for url in endpoints:
        try:
            data = http_json(url)
            rels = data if isinstance(data, list) else [data]
            for rel in rels:
                for asset in rel.get("assets", []):
                    name = (asset.get("name") or "").lower()
                    if name_contains in name:
                        return asset.get("browser_download_url")
        except Exception:
            continue
    return None


def _pick_github_asset_match(owner: str, repo: str, matcher, label: str) -> tuple[Optional[str], Optional[str]]:
    """Return (download_url, asset_name) for the newest matching GitHub release asset."""
    endpoints = [
        f"https://api.github.com/repos/{owner}/{repo}/releases/latest",
        f"https://api.github.com/repos/{owner}/{repo}/releases",
    ]
    for url in endpoints:
        try:
            data = http_json(url)
            rels = data if isinstance(data, list) else [data]
            for rel in rels:
                assets = rel.get("assets", []) or []
                for asset in assets:
                    name = str(asset.get("name") or "")
                    if matcher(name.lower()):
                        return asset.get("browser_download_url"), name
        except Exception as e:
            log(f"{label}: GitHub release lookup failed at {url}: {e}")
            continue
    return None, None


def _zip_has_member(zip_path: Path, member_name: str) -> bool:
    try:
        needle = member_name.lower().replace("\\", "/")
        with zipfile.ZipFile(zip_path, "r") as zf:
            return any(n.lower().replace("\\", "/").endswith("/" + needle) or n.lower().replace("\\", "/") == needle for n in zf.namelist())
    except Exception:
        return False


def _safe_extract_zip_overwrite(zip_path: Path, target_dir: Path, strip_single_root: bool = False) -> int:
    """Extract zip into target_dir, overwriting existing files and blocking path traversal."""
    target_dir.mkdir(parents=True, exist_ok=True)
    target_root = target_dir.resolve()
    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        prefix = ""
        if strip_single_root:
            roots = {n.replace("\\", "/").split("/", 1)[0] for n in names if n and not n.endswith("/")}
            if len(roots) == 1:
                prefix = next(iter(roots)) + "/"
        for raw in names:
            norm = raw.replace("\\", "/")
            if not norm or norm.endswith("/"):
                continue
            rel = norm[len(prefix):] if prefix and norm.startswith(prefix) else norm
            if not rel:
                continue
            out = (target_dir / rel).resolve()
            if not out.is_relative_to(target_root):
                raise RuntimeError(f"unsafe zip path blocked: {raw}")
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(raw) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted += 1
    return extracted


def _download_extract_latest_github_zip(
    owner: str,
    repo: str,
    matcher,
    label: str,
    target_dir: Path,
    cache_prefix: str,
    required_member: str | None = None,
    manual_url: Optional[str] = None,
    strip_single_root: bool = False,
) -> bool:
    """Download selected newest GitHub release ZIP, extract to target_dir, then delete the ZIP."""
    url = manual_url
    asset_name = Path(manual_url.split("?", 1)[0]).name if manual_url else None
    if not url:
        url, asset_name = _pick_github_asset_match(owner, repo, matcher, label)
    if not url:
        log(f"{label}: no matching GitHub release asset found; skipping")
        return False

    CACHE.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", asset_name or Path(url.split("?", 1)[0]).name or "download.zip")
    zpath = CACHE / f"{cache_prefix}-{safe_name}"
    try:
        log(f"{label}: downloading {asset_name or url}")
        http_fetch(url, zpath, timeout=600)
        if required_member and not _zip_has_member(zpath, required_member):
            raise RuntimeError(f"required file not found in zip: {required_member}")
        count = _safe_extract_zip_overwrite(zpath, target_dir, strip_single_root=strip_single_root)
        log(f"{label}: extracted {count} file(s) to {target_dir}")
        return True
    except Exception as e:
        log(f"{label}: install failed: {e}")
        return False
    finally:
        try:
            if zpath.exists():
                zpath.unlink()
                log(f"{label}: removed downloaded zip {zpath.name}")
        except Exception as e:
            log(f"{label}: could not remove downloaded zip: {e}")


def ensure_sd_cli_cuda(manual_url: Optional[str] = None) -> None:
    """Install newest stable-diffusion.cpp Windows CUDA 12 sd-cli build into presets/bin."""
    bin_dir = ROOT / "presets" / "bin"
    ok = _download_extract_latest_github_zip(
        "leejet",
        "stable-diffusion.cpp",
        lambda n: n.endswith(".zip") and "bin-win-cuda12-x64" in n and n.startswith("sd-") and "cudart" not in n,
        "stable-diffusion.cpp sd-cli CUDA12",
        bin_dir,
        "sd-cli-cuda12",
        required_member="sd-cli.exe",
        manual_url=manual_url,
        strip_single_root=True,
    )
    if ok:
        log("stable-diffusion.cpp sd-cli CUDA12 ready")


def ensure_llamacpp_cuda(manual_url: Optional[str] = None, cudart_url: Optional[str] = None) -> None:
    """Install newest llama.cpp Windows x64 CUDA 12 build + CUDA 12.x DLL pack into presets/bin/llama."""
    llama_dir = ROOT / "presets" / "bin" / "llama"

    # Main executable package, for example: llama-b####-bin-win-cuda-12.4-x64.zip
    main_ok = _download_extract_latest_github_zip(
        "ggml-org",
        "llama.cpp",
        lambda n: n.endswith(".zip") and n.startswith("llama-") and "bin-win-cuda" in n and "x64" in n and "vulkan" not in n and "cudart" not in n,
        "llama.cpp CUDA12",
        llama_dir,
        "llamacpp-cuda12",
        required_member="llama-cli.exe",
        manual_url=manual_url,
        strip_single_root=True,
    )

    # Runtime DLL package, for example: cudart-llama-bin-win-cuda-12.4-x64.zip
    dll_ok = _download_extract_latest_github_zip(
        "ggml-org",
        "llama.cpp",
        lambda n: n.endswith(".zip") and n.startswith("cudart-llama-") and "bin-win-cuda" in n and "x64" in n,
        "llama.cpp CUDA DLLs",
        llama_dir,
        "llamacpp-cudart",
        required_member=None,
        manual_url=cudart_url,
        strip_single_root=True,
    )

    if main_ok:
        if dll_ok:
            log("llama.cpp CUDA12 ready")
        else:
            log("llama.cpp main CUDA12 package installed, but CUDA DLL pack was not found/downloaded")




def _download_plain_file(url: str, out: Path, retries: int = 3, timeout: int = 240) -> bool:
    """Download a normal file (not ZIP-validated), overwriting partial files safely."""
    out.parent.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    last = None
    for i in range(retries):
        tmp = out.with_suffix(out.suffix + ".part")
        try:
            headers = {"User-Agent": "FrameVision external downloader"}
            if token and "github" in url.lower():
                headers["Authorization"] = f"Bearer {token}"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            os.replace(tmp, out)
            return True
        except Exception as e:
            last = e
            try:
                tmp.unlink()
            except Exception:
                pass
            time.sleep(1.5 * (i + 1))
    log(f"download failed: {last} @ {url}")
    return False



def _node_version(exe: Path) -> Optional[str]:
    """Accept an existing Node runtime only if it actually starts."""
    if not exe.is_file():
        return None
    try:
        result = subprocess.run(
            [str(exe), "--version"], capture_output=True, text=True,
            errors="replace", timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        version = result.stdout.strip()
        if result.returncode == 0 and re.fullmatch(r"v\d+\.\d+\.\d+", version):
            return version
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def ensure_node_js():
    """Install only the missing portable Windows x64 Node.js LTS runtime."""
    import tempfile
    bin_dir = ROOT / "presets" / "bin"
    dest = bin_dir / "node.exe"
    candidates = [dest, bin_dir / "node" / "node.exe"]
    for var, suffix in (("ProgramFiles", "nodejs/node.exe"),
                        ("ProgramFiles(x86)", "nodejs/node.exe"),
                        ("LOCALAPPDATA", "Programs/nodejs/node.exe")):
        if os.environ.get(var):
            candidates.append(Path(os.environ[var]) / suffix)
    system = shutil.which("node")
    if system:
        candidates.append(Path(system))
    for exe in dict.fromkeys(candidates):
        version = _node_version(exe)
        if version:
            log(f"Node.js: keeping {version} at {exe}")
            return

    # Official release index: choose the latest stable LTS with a Windows x64 binary.
    # Do not use http_json here: its GitHub token must not be sent to nodejs.org.
    def official_get(url):
        request = urllib.request.Request(url, headers={"User-Agent": "FrameVision external downloader"})
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.read()

    base = "https://nodejs.org/dist/"
    releases = json.loads(official_get(base + "index.json"))
    versions = [
        item["version"] for item in releases
        if item.get("lts") and re.fullmatch(r"v\d+\.\d+\.\d+", item.get("version", ""))
        and "win-x64-exe" in item.get("files", [])
    ]
    if not versions:
        raise RuntimeError("No Windows x64 LTS release found in official Node.js index")
    version = max(versions, key=lambda v: tuple(map(int, v[1:].split("."))))
    asset = "win-x64/node.exe"
    release = base + version + "/"
    checksums = official_get(release + "SHASUMS256.txt").decode("utf-8")
    expected = None
    for line in checksums.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("*") == asset and re.fullmatch(r"[a-fA-F0-9]{64}", parts[0]):
            expected = parts[0].lower()
            break
    if not expected:
        raise RuntimeError("Node.js executable checksum missing from official release")

    bin_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fv-node-", dir=bin_dir) as tmp:
        staged = Path(tmp) / "node.exe"
        log(f"Node.js: downloading {version} (Windows x64 LTS)")
        if not _download_plain_file(release + asset, staged):
            raise RuntimeError("Node.js download failed")
        if _fv_sha256(staged).lower() != expected:
            raise RuntimeError("Node.js SHA-256 verification failed")
        if _node_version(staged) != version:
            raise RuntimeError("Downloaded Node.js failed its version check")
        # Replace an unusable local copy only after verifying the new executable.
        os.replace(staged, dest)
    log(f"Node.js: installed {version} at {dest}")


def pull_video_timeline_transitions() -> None:
    """
    Download FrameVision Video Timeline Editor transition PNG files into:
        assets/transitions

    Source:
        Koongrizzly/FrameVision-Video-Timeline-Editor/assets/transitions
    """
    repo_api = "https://api.github.com/repos/Koongrizzly/FrameVision-Video-Timeline-Editor/contents/assets/transitions?ref=main"
    dest_root = ROOT / "assets" / "transitions"
    dest_root.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    skipped = 0
    failed = 0

    def _walk(api_url: str, rel_dir: Path) -> None:
        nonlocal downloaded, skipped, failed
        try:
            data = http_json(api_url, retries=3, timeout=30)
        except Exception as e:
            log(f"timeline transitions: GitHub listing failed: {e}")
            failed += 1
            return

        if isinstance(data, dict):
            data = [data]
        if not isinstance(data, list):
            log("timeline transitions: unexpected GitHub API response; skipping")
            failed += 1
            return

        for item in data:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "")
            typ = str(item.get("type") or "").lower()

            if typ == "dir":
                child_url = item.get("url")
                if child_url:
                    _walk(str(child_url), rel_dir / name)
                continue

            if typ != "file" or not name.lower().endswith(".png"):
                continue

            url = item.get("download_url")
            if not url:
                failed += 1
                log(f"timeline transitions: missing download_url for {name}")
                continue

            out = dest_root / rel_dir / name
            expected_size = item.get("size")
            try:
                if out.exists() and out.is_file():
                    if expected_size is None or int(out.stat().st_size) == int(expected_size):
                        skipped += 1
                        continue
            except Exception:
                pass

            log(f"timeline transitions: fetching {rel_dir / name}")
            if _download_plain_file(str(url), out, retries=3, timeout=240):
                downloaded += 1
            else:
                failed += 1

    _walk(repo_api, Path(""))
    log(f"timeline transitions ready: {downloaded} downloaded, {skipped} kept, {failed} failed -> {dest_root}")

def _download_to_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent":"framevision-installer"})
    with urllib.request.urlopen(req, timeout=90) as r, open(dest, "wb") as f:
        f.write(r.read())
def first_line(path: Path) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    return s
    except Exception:
        pass
    return None

def url_overrides_for(family: str, cli_url: Optional[str]) -> List[str]:
    urls: List[str] = []
    # CLI has top priority
    if cli_url:
        urls.append(cli_url)
    # ENV vars
    env = os.environ.get(f"{family.upper()}_ZIP_URL")
    if env:
        urls.append(env)
    # .urls/<family>.txt
    cfg = first_line(URLS_DIR / f"{family}.txt")
    if cfg:
        urls.append(cfg)
    return urls

# --------------------------- Families ---------------------------
def pull_qwen2_vl_2b(base: Path) -> None:
    """Deprecated: replaced by pull_qwen3_vl_2b. No action taken."""
    log("Qwen2 downloader is deprecated; using Qwen3 instead.")
    return None

def pull_qwen3_vl_2b(base: Path) -> None:
    """
    Download Huihui-Qwen3-VL-2B-Instruct-abliterated into:
        models/describe/default/qwen3vl2b

    This keeps the old FrameVision folder name/path so existing Qwen3-VL users do
    not need code changes.

    If the destination already contains the old original Qwen files, it is cleared
    first. The Huihui build is detected by either:
        - added_tokens.json
        - chat_template.jinja
    """
    repo_id = "huihui-ai/Huihui-Qwen3-VL-2B-Instruct-abliterated"
    dest = base / "describe" / "default" / "qwen3vl2b"
    marker_files = ("added_tokens.json", "chat_template.jinja")

    log(f"pulling {repo_id} -> {dest}")

    try:
        dest.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

    # If this folder already has files but none of the Huihui marker files, treat it
    # as the old original Qwen folder and clear it before downloading the replacement.
    try:
        has_marker = any((dest / name).exists() for name in marker_files)
        has_any_existing = dest.exists() and any(dest.iterdir())
        if has_any_existing and not has_marker:
            log("Qwen3-VL folder looks like the old original build; clearing it before downloading Huihui replacement.")
            for item in list(dest.iterdir()):
                try:
                    if item.is_dir():
                        shutil.rmtree(item, ignore_errors=True)
                    else:
                        item.unlink()
                except Exception as e:
                    log(f"Qwen3 cleanup warning: could not remove {item}: {e}")
    except Exception as e:
        log(f"Qwen3 cleanup check warning: {e}")

    used = None

    # Try Python API first if available.
    try:
        if snapshot_download is not None:
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(dest),
                allow_patterns=[
                    "*.json", "*.jinja", "*.safetensors", "*.bin", "*.model",
                    "*.txt", "*.tiktoken", "*.py", "LICENSE*", "*.md"
                ],
                ignore_patterns=["**/raw/**", "**/.git/**"],
            )
            used = "hub"
    except Exception as e:
        log(f"Qwen3 snapshot_download failed ({e}); will try huggingface-cli.")

    if used is None:
        # Fallback to huggingface-cli / hf.
        import shutil as _sh, subprocess as _sp
        cli = _sh.which("huggingface-cli") or _sh.which("hf")
        if not cli:
            log("huggingface-cli not found; skipping Qwen3-VL-2B fetch.")
            return

        cmd = [cli, "download", repo_id, "--local-dir", str(dest)]
        try:
            _sp.run(cmd, check=True)
        except Exception as e:
            log(f"huggingface-cli download failed: {e}")
            return

    log("Huihui Qwen3-VL-2B ready.")

def install_family(owner: str, repo: str, family: str, fixed_candidates: list[str] | None = None, manual_url: Optional[str]=None) -> bool:
    # 0) Try local zips
    local = find_local_zip_candidates(family)
    for z in local:
        log(f"{family}: using local zip {z.name}")
        try:
            src = extract_to_temp(z); added, skipped = copy_models_anywhere(src, MODELS / family)
            merge_upscale_tools(src, family); shutil.rmtree(CACHE / f"__unpack_{z.stem}", ignore_errors=True)
            if present_any_models(MODELS / family):
                log(f"{family}: installed from local zip {z.name} (added {added}, kept {skipped})")
                return True
        except Exception as e:
            log(f"{family}: local zip failed: {e}")

    # 1) Try overrides (CLI/ENV/.urls)
    urls = url_overrides_for(family, manual_url)

    # 2) Fixed candidates + API pick
    fixed_candidates = fixed_candidates or []
    urls.extend(fixed_candidates)
    pick = pick_github_asset(owner, repo, "windows.zip")
    if pick: urls.append(pick)

    if not urls:
        log(f"{family}: no candidate assets found; set {family.upper()}_ZIP_URL, create .urls/{family}.txt, or drop a zip into .dl_cache/.")
        return False

    last = None
    for u in urls:
        log(f"{family}: trying {u}")
        try:
            z = http_fetch(u, CACHE / f"{family}-{Path(u).name}")
            src = extract_to_temp(z)
            added, skipped = copy_models_anywhere(src, MODELS / family)
            merge_upscale_tools(src, family)
            shutil.rmtree(CACHE / f"__unpack_{z.stem}", ignore_errors=True)
            if present_any_models(MODELS / family):
                log(f"{family}: installed ({added} added, {skipped} existing) from {u}")
                return True
            else:
                last = RuntimeError("no models found after extraction")
        except Exception as e:
            last = e; continue
    log(f"WARNING: {family} install failed. Last error: {last}")
    return False

def find_local_zip_candidates(family: str) -> list[Path]:
    patterns = [
        CACHE / f"{family}-*.zip",
        CACHE / f"*{family}*.zip",
        ROOT / ".cache" / f"{family}-*.zip",
        ROOT / ".cache" / f"*{family}*.zip",
        ROOT / "manual_models" / f"{family}.zip",
        ROOT / "manual_models" / f"*{family}*.zip",
        ROOT / "models" / f"{family}.zip",
    ]
    found = []
    for pat in patterns:
        for p in glob.glob(str(pat)):
            try:
                pth = Path(p)
                with open(pth, "rb") as fh:
                    if fh.read(4) == b"PK\x03\x04":
                        found.append(pth)
            except Exception:
                continue
    return found

def pull_realesrgan(manual_url: Optional[str]=None) -> bool:
    return install_family(
        "xinntao", "Real-ESRGAN",
        "realesrgan",
        fixed_candidates=[
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip"
        ],
        manual_url=manual_url
    ) or install_family("xinntao", "Real-ESRGAN-ncnn-vulkan", "realesrgan", manual_url=manual_url)

def pull_waifu2x(manual_url: Optional[str]=None) -> bool:
    return install_family("nihui","waifu2x-ncnn-vulkan","waifu2x",
        fixed_candidates=[
            "https://github.com/nihui/waifu2x-ncnn-vulkan/releases/download/20220728/waifu2x-ncnn-vulkan-20220728-windows.zip",
            "https://sourceforge.net/projects/waifu2x-ncnn-vulkan.mirror/files/20220728/waifu2x-ncnn-vulkan-20220728-windows.zip/download"
        ],
        manual_url=manual_url)



def pull_realesr_general_v3(param_url: Optional[str]=None, bin_url: Optional[str]=None) -> bool:
    """
    Download NCNN models for:
      - realesr-general-x4v3.param/bin
      - realesr-general-wdn-x4v3.param/bin
    Sources checked in order:
      1) CLI overrides (param_url/bin_url) — for non-WDN
      2) Environment (REALS_GENERAL_PARAM_URL / REALS_GENERAL_BIN_URL)
      3) .urls overrides (.urls/realesr-general.param.txt and .urls/realesr-general.bin.txt)
      4) Best-effort mirrors (Hugging Face resolve paths)
    """
    ROOT = Path(__file__).resolve().parents[1]
    MODELS = ROOT / "models" / "realesrgan"
    URLS   = ROOT / ".urls"
    MODELS.mkdir(parents=True, exist_ok=True)
    URLS.mkdir(parents=True, exist_ok=True)

    pairs = [
        ("realesr-general-x4v3.param", "realesr-general-x4v3.bin"),
        ("realesr-general-wdn-x4v3.param", "realesr-general-wdn-x4v3.bin"),
    ]

    # Build candidate lists
    cand_param = []
    cand_bin = []

    # 1) CLI overrides for non-WDN (param_url/bin_url)
    if param_url: cand_param.append(param_url)
    if bin_url:   cand_bin.append(bin_url)

    # 2) Environment
    env_p = os.environ.get("REALS_GENERAL_PARAM_URL")
    env_b = os.environ.get("REALS_GENERAL_BIN_URL")
    if env_p: cand_param.append(env_p)
    if env_b: cand_bin.append(env_b)

    # 3) .urls overrides (single-line)
    fp = first_line(URLS / "realesr-general.param.txt")
    fb = first_line(URLS / "realesr-general.bin.txt")
    if fp: cand_param.append(fp)
    if fb: cand_bin.append(fb)

    # 4) Best-effort mirrors for both normal & WDN
    for name in ["realesr-general-x4v3.param", "realesr-general-wdn-x4v3.param"]:
        cand_param.append(f"https://huggingface.co/nihui/realesrgan-ncnn-vulkan/resolve/main/models/{name}")
    for name in ["realesr-general-x4v3.bin", "realesr-general-wdn-x4v3.bin"]:
        cand_bin.append(f"https://huggingface.co/nihui/realesrgan-ncnn-vulkan/resolve/main/models/{name}")

    # Attempt downloads
    missing = []
    for pa, bi in pairs:
        dest_pa = MODELS / pa
        dest_bi = MODELS / bi
        if not dest_pa.exists():
            tried = [u for u in cand_param if u.lower().endswith(pa)]
            ok = False
            for u in tried:
                try:
                    log(f"realesr-general: fetching {u}")
                    _download_to_file(u, dest_pa)
                    ok = True
                    break
                except Exception:
                    continue
            if not ok:
                missing.append(pa)
        if not dest_bi.exists():
            tried = [u for u in cand_bin if u.lower().endswith(bi)]
            ok = False
            for u in tried:
                try:
                    log(f"realesr-general: fetching {u}")
                    _download_to_file(u, dest_bi)
                    ok = True
                    break
                except Exception:
                    continue
            if not ok:
                missing.append(bi)

    if missing:
        log(f"WARNING: realesr-general not fully installed. Missing: {missing}. Supply direct links via .urls or CLI.")
    else:
        log("realesr-general-x4v3: installed")
    return not missing


def pull_upscayl(manual_url: Optional[str]=None) -> bool:
    """
    Fetch Upscayl portable ZIP into .dl_cache, extract it, and copy all models (*.param/*.bin)
    under any resources/models subfolder into models/upscayl. Also mirrors the extracted tree
    to models/upscayl so the GUI app is available if desired.
    """
    return install_family(
        "upscayl", "upscayl",
        "upscayl",
        fixed_candidates=[],
        manual_url=manual_url
    )


# --- FrameVision: Upscayl v2.15.0 portable ZIP fetch to models/upscayl (no cache kept) ---
def pull_upscayl_v215(manual_url: str | None = None) -> None:
    """Download Upscayl portable ZIP and extract to models/upscayl.
    Removes the zip afterwards. Also copies model files (resources/models/*.param|.bin)
    into models/upscayl for Real-ESRGAN integration.
    """
    try:
        ROOT = Path(__file__).resolve().parents[1]
    except Exception:
        ROOT = Path('.').resolve()
    EXTS = ROOT / 'models' / 'upscayl'
    MODELS = ROOT / 'models' / 'upscayl'
    EXTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    url = manual_url or 'https://github.com/upscayl/upscayl/releases/download/v2.15.0/upscayl-2.15.0-win.zip'
    zip_path = ROOT / '.dl_cache' / 'upscayl-portable.zip'
    try:
        log(f'upscayl: downloading {url}')
    except Exception:
        print('[externals] upscayl: downloading', url)
    _download_to_file(url, zip_path)

    # Extract to models/upscayl
    added = 0
    import zipfile as _zf
    with _zf.ZipFile(zip_path, 'r') as zf:
        for name in zf.namelist():
            norm = name.replace('\\','/')
            target = EXTS / norm.split('/', 1)[-1] if '/' in norm else EXTS / norm
            if not target.resolve().is_relative_to(EXTS.resolve()):
                raise ValueError(f"Unsafe Upscayl path: {name}")
            if name.endswith('/'):
                target.mkdir(parents=True, exist_ok=True); continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as srcf, open(target, 'wb') as dstf:
                dstf.write(srcf.read())
            added += 1
            if '/resources/models/' in norm.lower() and (norm.lower().endswith('.param') or norm.lower().endswith('.bin')):
                from shutil import copy2
                copy2(target, MODELS / Path(norm).name)
    # Remove zip
    try: zip_path.unlink()
    except Exception: pass
    try:
        log(f'upscayl: installed ({added} files extracted) to {EXTS}')
    except Exception:
        print(f'[externals] upscayl: installed ({added} files) -> {EXTS}')
# --- end FrameVision block ---
# --------------------------- CLI ---------------------------

# --- begin: Background remover models (MODNet, BiRefNet) ----------------------------------------
def pull_bg_models(dest_folder: str | None = None, pro: bool = False, extra_urls: list[str] | None = None, manual_url: str | None = None) -> None:
    """
    Download background-removal models into root \\models\\ (default subfolder: 'bg').
      - Always fetches: MODNet (ONNX) — good portrait matting.
      - With --all or --bg-pro: also fetches BiRefNet (ONNX) — large, high-quality general SOD.
    Also accepts overrides via:
      - CLI: --bg-url (can be repeated)
      - ENV: BG_URL (single URL)   [handled via url_overrides_for("bg", manual_url)]
      - .urls/bg.txt (first non-empty line)
    If a downloaded file is a .zip, it is extracted to the destination and the .zip removed.
    """
    import os, shutil, zipfile
    root = (globals().get("ROOT") or Path(__file__).resolve().parent.parent)
    models_root = root / "models"

    # Destination under models/
    sub = (dest_folder or ".").strip("\\/")
    if sub in (".", ""):
        sub = ""
    dest = models_root / sub if sub else models_root
    dest.mkdir(parents=True, exist_ok=True)

    # Default model URLs
    urls: list[str] = []
    # CLI/ENV/.urls overrides have priority
    urls.extend(url_overrides_for("bg", manual_url))

    # Built-in defaults (safe mirrors)
    # MODNet ONNX (portrait matting) — ~100MB
    
    # Primary: DavG25 (correct path includes /models/)
    urls.append("https://huggingface.co/DavG25/modnet-pretrained-models/resolve/main/models/modnet_photographic_portrait_matting.onnx")
    # Fallback 1: gradio/Modnet
    urls.append("https://huggingface.co/gradio/Modnet/resolve/main/modnet.onnx")
    # Fallback 2: onnx-community/modnet-webnn
    urls.append("https://huggingface.co/onnx-community/modnet-webnn/resolve/main/onnx/model.onnx")

    # BiRefNet ONNX (large) — included for --all/normal repair, and also when --bg-pro is used
    if pro:
        urls.append("https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/BiRefNet-COD-epoch_125.onnx")

    # Extra URLs from CLI
    if extra_urls:
        urls.extend([u for u in extra_urls if isinstance(u, str) and u.strip()])

    # De-duplicate while preserving order
    seen = set()
    unique_urls = []
    for u in urls:
        key = u.split("?")[0]
        if key not in seen:
            seen.add(key); unique_urls.append(u)

    added = 0; skipped = 0; failed = 0
    for url in unique_urls:
        # Resolve filename
        base = url.split("?")[0].rstrip("/").split("/")[-1] or "download.bin"
        out = dest / base
        # Skip existing non-zip file
        if out.exists() and not out.suffix.lower() == ".zip":
            print(f"[bg] skip (exists): {out.name}")
            skipped += 1
            continue

        # Download to cache first
        cache_dir = (globals().get("CACHE") or (root / ".dl_cache"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = cache_dir / base
        try:
            ok = _fv_dl(url, tmp)
            if not ok:
                print(f"[bg] fail: {url}")
                failed += 1
                continue
        except Exception as e:
            print(f"[bg] error downloading {url}: {e}")
            failed += 1
            continue

        # If zip -> extract to destination, then delete zip
        if tmp.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(tmp, "r") as z:
                    z.extractall(dest)
                try: tmp.unlink()
                except Exception: pass
                print(f"[bg] extracted zip -> {dest}")
                added += 1
            except Exception as e:
                print(f"[bg] zip error for {tmp.name}: {e}")
                failed += 1
        else:
            # Normal file: move into dest (overwrite only if --bg-pro explicitly asked for a replacement)
            if out.exists():
                # keep existing; place as versioned copy
                out_ver = dest / f"{tmp.stem}_new{tmp.suffix}"
                shutil.move(str(tmp), str(out_ver))
                print(f"[bg] kept existing {out.name}; saved new as {out_ver.name}")
                skipped += 1
            else:
                shutil.move(str(tmp), str(out))
                print(f"[bg] saved {out.name}")
                added += 1

    print(f"[bg] done: {added} added, {skipped} skipped, {failed} failed; dest={dest}")
# --- end: Background remover models --------------------------------------------------------------


# Keep the release and its two official SHA-256 values together. The lib
# archive is the SDK, not the command-line runtime needed by FrameVision.
_AUDIO_RELEASE = "v0.9.10-preview"
_AUDIO_PARTS = (
    ("bin", "cc7571c5a2181002818d93a47e98d3aa3a99fa69b6f0ac956e8a6ccaa843872d"),
    ("cudart", "435e6c7b094a3339ba8feedbbed533b62b7108847439b2ff5e011127fff0f55e"),
)


def ensure_audio_cpp():
    """Use YuE2's downloader and loader probe without starting its GUI or fetching weights."""
    import tempfile
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from helpers import yue2
    dest = ROOT / "presets" / "bin" / "audio"
    cli = "audiocpp_cli.exe"
    log("audio.cpp: checking YuE2 support...")
    if yue2._runtime_has_yue2(dest / cli)[0]:
        log("audio.cpp: keeping working YuE2 runtime")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fv-audio-", dir=dest.parent) as tmp:
        work = Path(tmp)
        stage = work / "stage"
        for kind, expected in _AUDIO_PARTS:
            name = f"audio-{_AUDIO_RELEASE}-{kind}-windows-x64-cuda12.4.zip"
            url = f"https://github.com/0xShug0/audio.cpp/releases/download/{_AUDIO_RELEASE}/{name}"
            archive = work / name
            log(f"audio.cpp: downloading {name}")
            yue2._download(url, archive, lambda msg: log(f"audio.cpp: {msg}"))
            digest = hashlib.sha256()
            with archive.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise RuntimeError(f"SHA-256 mismatch for {name}")
            _safe_extract_zip_overwrite(archive, stage, strip_single_root=True)
            archive.unlink()
        exe = yue2._find_first((cli,), stage)
        if not exe:
            raise RuntimeError(f"{cli} missing from release")
        # Accommodate separate wrapper directories for the CLI and CUDA DLLs.
        for dll in list(stage.rglob("*.dll")):
            target = exe.parent / dll.name
            if not target.exists():
                shutil.copy2(dll, target)
        ok, reason = yue2._runtime_has_yue2(exe)
        if not ok:
            raise RuntimeError(reason)
        backup = None
        if dest.exists():
            backup = dest.with_name("audio_backup_" + work.name.lstrip("."))
            dest.rename(backup)
        try:
            exe.parent.rename(dest)
        except Exception:
            if backup is not None:
                backup.rename(dest)
            raise
        if backup is not None:
            if any(backup.iterdir()):
                log(f"audio.cpp: previous folder saved at {backup}")
            else:
                backup.rmdir()
        log(f"audio.cpp: installed {_AUDIO_RELEASE}, CUDA 12.4, YuE2 loader verified")


def install_upscale_bundle(args):
    """Run only the selected legacy families, even if a mirror is unavailable."""
    failures = []

    def attempt(label, func):
        log(f"Upscale bundle: {label}")
        try:
            if func() is not False:
                return
        except Exception as exc:
            log(f"{label}: {exc}")
        failures.append(label)

    def upscayl():
        try:
            pull_upscayl_v215(args.upscayl_v215_url)
            if present_any_models(MODELS / "upscayl"):
                return True
        except Exception as exc:
            log(f"Upscayl portable: {exc}. Trying alternate source.")
        return pull_upscayl(args.upscayl_url)

    attempt("RealESRGAN", lambda: pull_realesrgan(args.realesrgan_url))
    attempt("RealESR-General", pull_realesr_general_v3)
    attempt("Waifu2x", lambda: pull_waifu2x(args.waifu2x_url))
    attempt("Upscayl", upscayl)
    attempt("RealSR, UltraSharp, SRMD and RealESRGAN extras",
            lambda: _run_embedded_downloadbg() == 0)
    if failures:
        log("[WARN] Incomplete upscale bundle: " + ", ".join(failures))
        return 1
    log("Open source upscale bundle installed.")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--upscayl-v215-only', action='store_true')
    ap.add_argument('--transitions-only', action='store_true', help='Download Video Timeline Editor transition PNG files into assets/transitions')
    ap.add_argument('--sdcli-only', action='store_true', help='Download latest stable-diffusion.cpp CUDA12 sd-cli into presets/bin')
    ap.add_argument('--sdcli-url', type=str, help='Manual stable-diffusion.cpp CUDA12 ZIP URL override')
    ap.add_argument('--llamacpp-only', action='store_true', help='Download latest llama.cpp Windows CUDA12 build into presets/bin/llama')
    ap.add_argument('--llamacpp-url', type=str, help='Manual llama.cpp CUDA12 ZIP URL override')
    ap.add_argument('--llamacpp-cudart-url', type=str, help='Manual llama.cpp CUDA DLL ZIP URL override')
    ap.add_argument('--upscayl-v215-url', type=str)
    ap.add_argument("--upscayl-only", action="store_true")
    ap.add_argument("--upscayl-url", type=str)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--describe-only", action="store_true")
    ap.add_argument("--realesrgan-only", action="store_true")
    ap.add_argument("--waifu2x-only", action="store_true")
    ap.add_argument("--lapsrn-only", action="store_true")
    # URL overrides
    ap.add_argument("--realesrgan-url", type=str)
    ap.add_argument("--waifu2x-url", type=str)

    # Background remover models
    ap.add_argument("--bg-only", action="store_true", help="Download background-removal models (MODNet ONNX; unzip if needed) into models/bg")
    ap.add_argument("--bg-pro", action="store_true", help="Also fetch BiRefNet ONNX (~900MB)")
    ap.add_argument("--bg-url", action="append", help="Additional BG model URL(s); repeatable. Zips are extracted; zips deleted.")
    ap.add_argument("--bg-dest", type=str, default="bg", help="Destination subfolder under models/ (default: bg)")

    ap.add_argument("--audio-only", action="store_true", help="Install only the audio.cpp CUDA runtime")
    ap.add_argument("--upscale-bundle", action="store_true", help="Only the optional open source upscalers")
    args = ap.parse_args(argv)
    if args.upscale_bundle:
        return install_upscale_bundle(args)
    if args.audio_only:
        try:
            ensure_audio_cpp()
        except Exception as exc:
            log(f"[ERROR] audio.cpp: {exc}")
            return 1
        return 0

    # If no specific flags, behave like --all
    do_all = args.all or not any([
        args.describe_only, args.realesrgan_only, args.waifu2x_only, args.lapsrn_only, args.upscayl_only, args.upscayl_v215_only,
        args.bg_only, args.bg_pro, args.sdcli_only, args.llamacpp_only, args.transitions_only
    ])

    if do_all:
        resolver = ROOT / "presets" / "extra_env" / "resolve_powershell.cmd"
        if os.name == "nt":
            subprocess.run([os.environ.get("ComSpec", "cmd.exe"), "/d", "/c",
                            "resolve_powershell.cmd", "--ensure"], cwd=resolver.parent, check=True)
        try:
            ensure_node_js()
        except Exception as exc:
            log(f"[WARN] Node.js: {exc}. Retry core setup when available.")
        try:
            ensure_audio_cpp()
        except Exception as exc:
            log(f"[WARN] audio.cpp: {exc}. Retry with --audio-only or the YuE2 installer.")

    if do_all or args.transitions_only:
        try:
            pull_video_timeline_transitions()
        except Exception as e:
            log(f"timeline transitions error: {e}")

    if do_all or args.describe_only:
        try: pull_qwen3_vl_2b(MODELS)
        except Exception as e: log(f"Qwen error: {e}")

    if args.realesrgan_only:
        pull_realesrgan(args.realesrgan_url)
        try:
            pull_realesr_general_v3()
        except Exception as e:
            log(f"realesr-general extra models error: {e}")
    if args.waifu2x_only:
        pull_waifu2x(args.waifu2x_url)

    if args.upscayl_v215_only:
        pull_upscayl_v215(args.upscayl_v215_url)

    if args.upscayl_only:
        pull_upscayl(args.upscayl_url)

    # Background remover models
    if do_all or args.bg_only or args.bg_pro:
        try:
            # --all should repair/install every bundled external model except Whisper.
            # --bg-only remains the small/default BG install unless --bg-pro is also passed.
            pull_bg_models(dest_folder=args.bg_dest, pro=(do_all or args.bg_pro), extra_urls=args.bg_url)
        except Exception as e:
            print("[externals] BG models error:", e)

    # Stable-diffusion.cpp sd-cli + llama.cpp CUDA builds (overwrite-safe; zips removed after extraction)
    if do_all or args.sdcli_only:
        try:
            if (not args.sdcli_only and not args.sdcli_url
                    and os.environ.get("FV_SETUP_SDCLI_READY") == "1"
                    and (ROOT / "presets" / "bin" / "sd-cli.exe").is_file()):
                log("sd-cli already installed by setup, keeping selected backend")
            else:
                ensure_sd_cli_cuda(args.sdcli_url)
        except Exception as e:
            log(f"stable-diffusion.cpp sd-cli error: {e}")

    if do_all or args.llamacpp_only:
        try:
            ensure_llamacpp_cuda(args.llamacpp_url, args.llamacpp_cudart_url)
        except Exception as e:
            log(f"llama.cpp error: {e}")

    # FFmpeg & RIFE (minimal) — safe to skip if offline
    try:
        ensure_ffmpeg_bins()
        ensure_rife_pack()
    except Exception as __e:
        print("[externals] optional installers error:", __e)

# The embedded supplements belong exclusively to --upscale-bundle.
_DOWNLOADBG_EMBEDDED_SOURCE = '\n#!/usr/bin/env python3\n\n"""\ndownloadbg.py — v3.10\n- Pre-check destination folders BEFORE any download (prevents re-fetching huge files)\n- Reconciliation FIRST: move scripts/models -> project root models/, then clean\n- Adds --force to re-download even if destination already has the file\n- UltraSharp NCNN (Hugging Face) + SRMD (GitHub) upscaler downloads to models/realesrgan\n- Default = ALL models when no flags passed (except Faster-Whisper)\n- Faster-Whisper "medium" model downloader is opt-in via --fw-medium (downloads to models/faster_whisper/medium)\n"""\nimport argparse, hashlib, os, sys, urllib.request, urllib.error, pathlib, shutil, time, math, zipfile, io\n\nVERSION = "v3.10"\n\n# ------------------------------\n# Model registries\n# ------------------------------\n# NOTE:\n# - Zip-based packages live in MODELS and are referenced by --only / --realsr.\n# - File-based extras (UltraSharp / SRMD / RealESRGAN extras / Faster-Whisper) are handled by dedicated functions below.\n\n# Zip-based packages (downloaded into --dest, optionally extracted)\nMODELS = {\n    # RealSR 2x/4x package (nihui/realsr-ncnn-vulkan) — Windows build\n    # The GitHub release page lists this asset as ~61 MB. \n    "realsr_ncnn_zip": {\n        "filename": "realsr-ncnn-vulkan-20220728-windows.zip",\n        "url": "https://github.com/nihui/realsr-ncnn-vulkan/releases/download/20220728/realsr-ncnn-vulkan-20220728-windows.zip",\n        "sha256": None,          # optional; leave None to skip hash check\n        "size_hint": "≈61 MB",\n        # Extract under models/ so the app can keep everything self-contained.\n        "extract_to": "models/realsr_ncnn_vulkan",\n        # Presence check (best-effort; different zips sometimes vary slightly)\n        "exists_path": [\n            "models/realsr_ncnn_vulkan/realsr-ncnn-vulkan.exe",\n            "models/realsr_ncnn_vulkan/realsr-ncnn-vulkan",\n        ],\n    },\n}\n\n# UltraSharp NCNN model files (Kim2091/UltraSharp on Hugging Face) \nULTRASHARP_BASE = "https://huggingface.co/Kim2091/UltraSharp/resolve/main/NCNN"\nULTRASHARP_FILES = [\n    "4x-UltraSharp-fp16.bin",\n    "4x-UltraSharp-fp16.param",\n    "4x-UltraSharp-fp32.bin",\n    "4x-UltraSharp-fp32.param",\n]\n\n\n# ------------------------------\n# Paths and helpers\n# ------------------------------\n\ndef _get_project_root() -> pathlib.Path:\n    this = pathlib.Path(__file__).resolve()\n    scripts_dir = this.parent\n    return scripts_dir.parent if scripts_dir.name.lower() == "scripts" else scripts_dir\n\nROOT = _get_project_root()\nROOT_MODELS = ROOT / "models"\nROOT_REALESRGAN = ROOT_MODELS / "realesrgan"\nROOT_FWHISPER = ROOT_MODELS / "faster_whisper"\nROOT_FWHISPER_MEDIUM = ROOT_FWHISPER / "medium"\nSCRIPTS_MODELS = pathlib.Path(__file__).resolve().parent / "models"\n\ndef _human(n_bytes: int) -> str:\n    units = ["B","KB","MB","GB","TB"]\n    f = float(n_bytes)\n    for u in units:\n        if f < 1024 or u == units[-1]:\n            return f"{f:,.1f} {u}" if u != "B" else f"{int(f)} {u}"\n        f /= 1024\n\ndef _eta_str(seconds: float) -> str:\n    if not math.isfinite(seconds) or seconds <= 0:\n        return "--:--"\n    m, s = divmod(int(seconds), 60)\n    h, m = divmod(m, 60)\n    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"\n\ndef sha256sum(path):\n    h = hashlib.sha256()\n    with open(path, "rb") as f:\n        for chunk in iter(lambda: f.read(1024*1024), b""):\n            h.update(chunk)\n    return h.hexdigest()\n\ndef _build_request(url: str, token: str | None):\n    headers = {\n        "User-Agent": f"downloadbg/{VERSION} (python-urllib)",\n        "Accept": "*/*",\n    }\n    if token and "huggingface.co" in url:\n        headers["Authorization"] = f"Bearer {token.strip()}"\n    return urllib.request.Request(url, headers=headers)\n\ndef _print_progress(prefix: str, downloaded: int, total: int | None, t0: float):\n    width = 100\n    try:\n        width = max(40, min((shutil.get_terminal_size().columns or 80), 140))\n    except Exception:\n        pass\n    elapsed = max(1e-6, time.time() - t0)\n    speed = downloaded / elapsed  # bytes/sec\n    if total:\n        pct = downloaded / total\n        eta = (total - downloaded) / max(1e-6, speed)\n        bar_w = max(10, min(30, width - 60))\n        filled = int(bar_w * pct)\n        bar = "#" * filled + "-" * (bar_w - filled)\n        line = f"{prefix} |{bar}| {pct*100:5.1f}%  { _human(downloaded) } / { _human(total) }  { _human(speed) }/s  ETA { _eta_str(eta) }"\n    else:\n        line = f"{prefix} { _human(downloaded) }  { _human(speed) }/s"\n    sys.stdout.write("\\x1b[2K\\r" + line[:width])\n    sys.stdout.flush()\n\ndef _fetch_single(url, dest_path, expected_sha256=None, token: str | None = None):\n    req = _build_request(url, token)\n    tmp = str(dest_path) + ".part"\n    try:\n        with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:\n            total = r.headers.get("Content-Length")\n            total = int(total) if total is not None else None\n            downloaded = 0\n            t0 = time.time()\n            last = 0.0\n            _print_progress("[dl  ]", 0, total, t0)\n            while True:\n                chunk = r.read(1024 * 1024)  # 1 MB\n                if not chunk:\n                    break\n                f.write(chunk)\n                downloaded += len(chunk)\n                now = time.time()\n                if now - last >= 0.25 or (total and downloaded >= total):\n                    last = now\n                    _print_progress("[dl  ]", downloaded, total, t0)\n            _print_progress("[dl  ]", downloaded, total, t0)\n            sys.stdout.write("\\n"); sys.stdout.flush()\n    except Exception:\n        try:\n            if os.path.exists(tmp):\n                os.remove(tmp)\n        except Exception:\n            pass\n        raise\n\n    os.replace(tmp, dest_path)\n    if expected_sha256:\n        got = sha256sum(dest_path)\n        if got.lower() != expected_sha256.lower():\n            raise RuntimeError(f"SHA256 mismatch for {dest_path.name}: {got} != {expected_sha256}")\n\ndef fetch_with_fallback(url_or_list, dest_path, expected_sha256=None, token: str | None = None):\n    urls = url_or_list if isinstance(url_or_list, (list, tuple)) else [url_or_list]\n    last_err = None\n    for i, url in enumerate(urls, 1):\n        try:\n            print(f"[try ] {dest_path.name}  mirror {i}/{len(urls)}")\n            _fetch_single(url, dest_path, expected_sha256, token=token)\n            return\n        except urllib.error.HTTPError as e:\n            last_err = e\n            print(f"[warn] {dest_path.name} from mirror {i}: HTTP {e.code} {e.reason}")\n            if e.code in (401, 403) and "huggingface.co" in url:\n                print("      Requires HF token and license acceptance. Set HF_TOKEN or pass --hf-token.")\n        except Exception as e:\n            last_err = e\n            print(f"[warn] {dest_path.name} from mirror {i}: {e}")\n    if last_err:\n        raise last_err\n\ndef move_all_to(temp_dest: pathlib.Path, final_root: pathlib.Path) -> int:\n    final_root.mkdir(parents=True, exist_ok=True)\n    try:\n        # Safety: if the temp folder is the same as the final folder, there\'s nothing to move.\n        if temp_dest.resolve() == final_root.resolve():\n            # This prevents accidental deletion when source == destination.\n            return 0\n    except Exception:\n        # If resolve() fails for any reason, continue without the guard (best-effort).\n        pass\n    moved = 0\n    for p in temp_dest.glob("*"):\n        if not p.is_file():\n            continue\n        target = final_root / p.name\n        try:\n            if target.exists():\n                try:\n                    target.unlink()\n                except Exception:\n                    os.chmod(target, 0o666)\n                    target.unlink()\n            shutil.move(str(p), str(target))\n            moved += 1\n        except Exception as e:\n            print(f"[warn] Move failed for {p.name}: {e}")\n    return moved\n\ndef cleanup_model_root_zips() -> int:\n    root = ROOT_MODELS\n    if not root.exists():\n        return 0\n    deleted = 0\n    for z in root.glob("*.zip"):\n        try:\n            z.unlink()\n            deleted += 1\n        except Exception as e:\n            print(f"[warn] Could not delete {z.name}: {e}")\n    return deleted\n\ndef reconcile_scripts_models() -> None:\n    legacy = SCRIPTS_MODELS\n    if not legacy.exists():\n        return\n    ROOT_MODELS.mkdir(parents=True, exist_ok=True)\n\n    for p in list(legacy.glob("*")):\n        try:\n            if p.is_dir():\n                dest = ROOT_MODELS / p.name\n                if not dest.exists():\n                    shutil.move(str(p), str(dest))\n                    print(f"[move] {p} -> {dest}")\n                else:\n                    print(f"[skip] {dest} already present")\n                continue\n            if p.suffix.lower() == ".zip":\n                dest = ROOT_MODELS / p.name\n                if not dest.exists():\n                    shutil.move(str(p), str(dest))\n                    print(f"[move] {p} -> {dest}")\n                else:\n                    print(f"[skip] {dest} already present")\n            else:\n                dest = ROOT_MODELS / p.name\n                if not dest.exists():\n                    shutil.move(str(p), str(dest))\n                    print(f"[move] {p} -> {dest}")\n                else:\n                    print(f"[skip] {dest} already present")\n        except Exception as e:\n            print(f"[warn] Could not reconcile {p}: {e}")\n    try:\n        shutil.rmtree(legacy)\n        print(f"[clean] Deleted folder {legacy}")\n    except Exception as e:\n        print(f"[warn] Could not delete {legacy}: {e}")\n\ndef download_ultrasharp_ncnn(temp_dest: pathlib.Path, token: str | None = None) -> tuple[int,int]:\n    temp_dest.mkdir(parents=True, exist_ok=True)\n    ROOT_REALESRGAN.mkdir(parents=True, exist_ok=True)\n    # If ALL files already exist in final folder, skip\n    all_present = all((ROOT_REALESRGAN / f).exists() for f in ULTRASHARP_FILES)\n    if all_present:\n        print(f"[skip] UltraSharp NCNN already present in {ROOT_REALESRGAN}")\n        return (0,0)\n    downloaded = 0\n    for fname in ULTRASHARP_FILES:\n        final_path = ROOT_REALESRGAN / fname\n        if final_path.exists():\n            print(f"[skip] {fname} already exists in {ROOT_REALESRGAN}")\n            continue\n        out = temp_dest / fname\n        if out.exists():\n            print(f"[skip] {out.name} already exists in {temp_dest}")\n        else:\n            url = f"{ULTRASHARP_BASE}/{fname}?download=true"\n            try:\n                print(f"[get ] {fname} (UltraSharp NCNN)")\n                fetch_with_fallback(url, out, expected_sha256=None, token=token)\n                print(f"[ ok ] Saved to {out}")\n                downloaded += 1\n            except Exception as e:\n                print(f"[fail] {fname}: {e}")\n    moved = move_all_to(temp_dest, ROOT_REALESRGAN)\n    if moved:\n        print(f"[move] UltraSharp -> {ROOT_REALESRGAN} ({moved} file(s))")\n    return (downloaded, moved)\n\ndef download_srmd_models(temp_dest: pathlib.Path) -> tuple[int,int]:\n    temp_dest.mkdir(parents=True, exist_ok=True)\n    ROOT_REALESRGAN.mkdir(parents=True, exist_ok=True)\n    zip_name = "srmd-ncnn-vulkan-master.zip"\n    zip_path = temp_dest / zip_name\n    repo_zip_url = "https://github.com/nihui/srmd-ncnn-vulkan/archive/refs/heads/master.zip"\n    try:\n        print(f"[get ] SRMD models (GitHub archive)")\n        fetch_with_fallback(repo_zip_url, zip_path, expected_sha256=None, token=None)\n        print(f"[ ok ] Saved to {zip_path}")\n    except Exception as e:\n        print(f"[fail] SRMD archive: {e}")\n        return (0,0)\n\n    extracted = 0\n    try:\n        with zipfile.ZipFile(zip_path, \'r\') as zf:\n            members = zf.namelist()\n            sub_prefix = "srmd-ncnn-vulkan-master/models/models-srmd/"\n            select = [m for m in members if m.startswith(sub_prefix) and (m.endswith(".bin") or m.endswith(".param")) and not m.endswith("/") ]\n            if not select:\n                print(f"[warn] SRMD archive: no files found in {sub_prefix}")\n            for m in select:\n                fname = os.path.basename(m)\n                final_path = ROOT_REALESRGAN / fname\n                if final_path.exists():\n                    print(f"[skip] {fname} already exists in {ROOT_REALESRGAN}")\n                    continue\n                data = zf.read(m)\n                out = temp_dest / fname\n                with open(out, "wb") as f:\n                    f.write(data)\n                extracted += 1\n        try:\n            zip_path.unlink()\n        except Exception:\n            pass\n    except Exception as e:\n        print(f"[fail] Extract SRMD archive: {e}")\n        return (0,0)\n\n    moved = move_all_to(temp_dest, ROOT_REALESRGAN)\n    if moved:\n        print(f"[move] SRMD -> {ROOT_REALESRGAN} ({moved} file(s))")\n    return (extracted, moved)\n\n# RealESRGAN extra models (Remacri + RealeSR-general-v3)\nREALESR_REM_BASE = "https://huggingface.co/tumuyan2/realsr-models/resolve/main/models-ESRGAN-Remacri"\nREALESR_GEN_BASE = "https://huggingface.co/tumuyan2/realsr-models/resolve/main/models-RealeSR-general-v3"\n\nREALESR_EXTRA_FILES = {\n    "realesr-remacri_x4.bin": f"{REALESR_REM_BASE}/x4.bin?download=true",\n    "realesr-remacri_x4.param": f"{REALESR_REM_BASE}/x4.param?download=true",\n    "realesr-general-v3_x4.bin": f"{REALESR_GEN_BASE}/x4.bin?download=true",\n    "realesr-general-v3_x4.param": f"{REALESR_GEN_BASE}/x4.param?download=true",\n}\n\ndef download_realesr_extra_models(temp_dest: pathlib.Path, token: str | None = None, force: bool = False) -> tuple[int,int]:\n    """\n    Download extra RealESRGAN NCNN models:\n    - realesr-remacri_x4\n    - realesr-general-v3_x4\n\n    Files are fetched from tumuyan2/realsr-models on HuggingFace\n    into a temporary folder and renamed to the expected NCNN filenames\n    before being moved into models/realesrgan.\n    """\n    temp_dest.mkdir(parents=True, exist_ok=True)\n    ROOT_REALESRGAN.mkdir(parents=True, exist_ok=True)\n\n    downloaded = 0\n    for final_name, url in REALESR_EXTRA_FILES.items():\n        final_path = ROOT_REALESRGAN / final_name\n        if final_path.exists() and not force:\n            print(f"[skip] {final_name} already exists in {ROOT_REALESRGAN}")\n            continue\n        out = temp_dest / final_name\n        if out.exists() and not force:\n            print(f"[skip] {out.name} already exists in {temp_dest}")\n        else:\n            try:\n                print(f"[get ] {final_name} (RealESRGAN extra)")\n                fetch_with_fallback(url, out, expected_sha256=None, token=token)\n                print(f"[ ok ] Saved to {out}")\n                downloaded += 1\n            except Exception as e:\n                print(f"[fail] {final_name}: {e}")\n\n    moved = move_all_to(temp_dest, ROOT_REALESRGAN)\n    if moved:\n        print(f"[move] RealESRGAN extras -> {ROOT_REALESRGAN} ({moved} file(s))")\n    return (downloaded, moved)\n\n\n# Faster-Whisper "medium" model (Systran/faster-whisper-medium)\nFWHISPER_MEDIUM_BASE = "https://huggingface.co/Systran/faster-whisper-medium/resolve/main"\nFWHISPER_MEDIUM_FILES = [\n    "config.json",\n    "model.bin",\n    "tokenizer.json",\n    "vocabulary.txt",\n]\n\ndef download_fasterwhisper_medium(temp_dest: pathlib.Path, token: str | None = None, force: bool = False) -> tuple[int,int]:\n    """\n    Download the Faster-Whisper \'medium\' CTranslate2 model from HuggingFace into\n    models/faster_whisper/medium.\n\n    - Uses temp_dest as temporary holder then moves into ROOT_FWHISPER_MEDIUM.\n    - Skips download if all expected files already exist (unless force=True).\n    """\n    temp_dest.mkdir(parents=True, exist_ok=True)\n    ROOT_FWHISPER_MEDIUM.mkdir(parents=True, exist_ok=True)\n\n    # Skip if all target files already exist in final folder\n    if not force and all((ROOT_FWHISPER_MEDIUM / f).exists() for f in FWHISPER_MEDIUM_FILES):\n        print(f"[skip] Faster-Whisper medium already present in {ROOT_FWHISPER_MEDIUM}")\n        return (0,0)\n\n    downloaded = 0\n    for fname in FWHISPER_MEDIUM_FILES:\n        final_path = ROOT_FWHISPER_MEDIUM / fname\n        if final_path.exists() and not force:\n            print(f"[skip] {fname} already exists in {ROOT_FWHISPER_MEDIUM}")\n            continue\n        out = temp_dest / fname\n        if out.exists() and not force:\n            print(f"[skip] {out.name} already exists in {temp_dest}")\n        else:\n            url = f"{FWHISPER_MEDIUM_BASE}/{fname}?download=true"\n            try:\n                print(f"[get ] {fname} (Faster-Whisper medium)")\n                fetch_with_fallback(url, out, expected_sha256=None, token=token)\n                print(f"[ ok ] Saved to {out}")\n                downloaded += 1\n            except Exception as e:\n                print(f"[fail] {fname}: {e}")\n\n    moved = move_all_to(temp_dest, ROOT_FWHISPER_MEDIUM)\n    if moved:\n        print(f"[move] Faster-Whisper medium -> {ROOT_FWHISPER_MEDIUM} ({moved} file(s))")\n    return (downloaded, moved)\n\n# ------------------------------\n# Main\n# ------------------------------\n\ndef main():\n    import shutil as _shutil\n    ap = argparse.ArgumentParser()\n    ap.add_argument("--dest", default="scripts/_tmp_downloads", help="Temporary download folder for zips/files (safe to delete)")\n    ap.add_argument("--realsr", action="store_true", help="Include RealSR 2x/4x (realsr-ncnn-vulkan) zip")\n    ap.add_argument("--ultrasharp", action="store_true", help="Download UltraSharp NCNN files to models/realesrgan")\n    ap.add_argument("--srmd", action="store_true", help="Download SRMD models (nihui) to models/realesrgan")\n    ap.add_argument("--fw-medium", action="store_true", help="Download Faster-Whisper medium model (≈1.6 GB) to models/faster_whisper/medium")\n    ap.add_argument("--all", action="store_true", help="Download ALL supported models (includes UltraSharp+SRMD+RealESRGAN extras; excludes Faster-Whisper unless --fw-medium)")\n    only_choices = list(MODELS.keys()) if isinstance(globals().get("MODELS"), dict) else None\n    ap.add_argument("--only", nargs="+", choices=only_choices, help="Download only these model keys (space-separated)")\n    ap.add_argument("--hf-token", default=None, help="Hugging Face access token (overrides HF_TOKEN/HUGGINGFACE_TOKEN env vars)")\n    ap.add_argument("--ignore-errors", action="store_true", help="Return success even if some downloads fail")\n    ap.add_argument("--force", action="store_true", help="Re-download files even if they seem present already")\n    args = ap.parse_args()\n\n    print(f"[downloadbg] {VERSION}")\n\n    # An optional model install must not move or delete unrelated user files.\n\n    dest = pathlib.Path(args.dest)\n    dest.mkdir(parents=True, exist_ok=True)\n\n    token = args.hf_token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")\n\n    any_fail = False\n\n    # 2) Determine selection for zip-based tools (e.g., RealSR package)\n    all_keys = list(MODELS.keys())\n    selected_default_all = False\n    if args.only:\n        to_get = args.only\n        reason = "--only"\n    elif args.all or (not args.realsr and not args.ultrasharp and not args.srmd and not args.fw_medium):\n        # Default: all supported downloads when no flags are passed\n        to_get = all_keys\n        reason = "--all(default)"\n        selected_default_all = True\n    else:\n        to_get = []\n        reason = "flags"\n        if args.realsr:\n            to_get.append("realsr_ncnn_zip")\n\n    # Ensure realsr is included when explicitly requested\n    if args.realsr and "realsr_ncnn_zip" not in to_get:\n        to_get.append("realsr_ncnn_zip")\n        reason += "+realsr"\n    for key in to_get:\n        m = MODELS.get(key) if isinstance(MODELS, dict) else None\n        if not m:\n            any_fail = True\n            print(f"[fail] Unknown model key: {key}")\n            continue\n        out = dest / m["filename"]\n\n        # Skip logic (unless --force)\n        if not args.force:\n            # temp dest present\n            if out.exists():\n                print(f"[skip] {out.name} already exists in {dest}")\n                continue            # extracted path present (e.g., RealSR extracted folder)\n            exists_path = m.get("exists_path")\n            if exists_path:\n                candidates = exists_path if isinstance(exists_path, (list, tuple)) else [exists_path]\n                exists_found = False\n                for c in candidates:\n                    if not c:\n                        continue\n                    exists_path_p = (ROOT / c) if not pathlib.Path(c).is_absolute() else pathlib.Path(c)\n                    if exists_path_p.exists():\n                        print(f"[skip] {exists_path_p} already present")\n                        exists_found = True\n                        break\n                if exists_found:\n                    continue\n\n        # If we arrive here, proceed with fetching\n        print(f"[get ] {out.name}  {m[\'size_hint\']}")\n        try:\n            fetch_with_fallback(m["url"], out, m["sha256"], token=token)\n        except Exception as e:\n            any_fail = True\n            print(f"[fail] {out.name}: {e}")\n            continue\n        print(f"[ ok ] Saved to {out}")\n\n        # Unzip & delete, if applicable\n        if m.get("extract_to") and out.suffix.lower() == ".zip":\n            try:\n                target_root = (ROOT / m["extract_to"]) if not pathlib.Path(m["extract_to"]).is_absolute() else pathlib.Path(m["extract_to"])\n                _ = 0\n                with zipfile.ZipFile(out, \'r\') as zf:\n                    members = zf.namelist()\n                    print(f"[unzip] {out.name} -> {target_root.resolve()} ({len(members)} entries)")\n                    zf.extractall(target_root)\n                try:\n                    out.unlink()\n                    print(f"[clean] Deleted zip {out.name} after extraction")\n                except Exception as e:\n                    print(f"[warn] Could not delete zip {out.name}: {e}")\n            except Exception as e:\n                any_fail = True\n                print(f"[fail] Extract {out.name}: {e}")\n\n    # 5) Upscaler extras (UltraSharp + SRMD + RealESRGAN extras)\n    include_ultrasharp = args.ultrasharp or selected_default_all or args.all\n    include_srmd = args.srmd or selected_default_all or args.all\n    include_realesr_extras = selected_default_all or args.all or args.ultrasharp or args.srmd\n    realesr_tmp = dest / "_tmp_realesrgan"\n    try:\n        if include_ultrasharp:\n            dl, mv = download_ultrasharp_ncnn(realesr_tmp, token=token)\n            if dl == 0 and mv == 0:\n                print("[info] UltraSharp NCNN done (nothing to do)")\n        if include_srmd:\n            ex, mv = download_srmd_models(realesr_tmp)\n            if ex == 0 and mv == 0:\n                print("[info] SRMD models done (nothing to do)")\n        if include_realesr_extras:\n            dl2, mv2 = download_realesr_extra_models(realesr_tmp, token=token, force=args.force)\n            if dl2 == 0 and mv2 == 0:\n                print("[info] RealESRGAN extras (Remacri + RealeSR-general-v3) done (nothing to do)")\n    finally:\n        try:\n            if realesr_tmp.exists():\n                import shutil as _shutil2\n                _shutil2.rmtree(realesr_tmp)\n        except Exception:\n            pass\n\n    # 6) Faster-Whisper medium model\n    include_fw_medium = args.fw_medium\n    fw_tmp = dest / "_tmp_fasterwhisper"\n    try:\n        if include_fw_medium:\n            dl, mv = download_fasterwhisper_medium(fw_tmp, token=token, force=args.force)\n            if dl == 0 and mv == 0:\n                print("[info] Faster-Whisper medium done (nothing to do)")\n    finally:\n        try:\n            if fw_tmp.exists():\n                import shutil as _shutil3\n                _shutil3.rmtree(fw_tmp)\n        except Exception:\n            pass\n\n    if any_fail and not args.ignore_errors:\n        print("[done] Completed with errors.", file=sys.stderr)\n        return 1\n\n    parts = [str(ROOT_MODELS.resolve()), str(ROOT_REALESRGAN.resolve())]\n    if include_fw_medium:\n        parts.append(str(ROOT_FWHISPER_MEDIUM.resolve()))\n        print("[done] Models ready in " + ", ".join(parts))\n    else:\n        print("[done] Models ready in " + ", ".join(parts) + " (Faster-Whisper skipped; use --fw-medium to download)")\n    return 0\n\nif __name__ == "__main__":\n    sys.exit(main())\n'

def _run_embedded_downloadbg() -> int:
    import sys as _sys
    failures = []
    def report(*parts, **kwargs):
        print(*parts, **kwargs)
        if parts and str(parts[0]).startswith(("[fail]", "[warn] SRMD archive:")):
            failures.append(str(parts[0]))
    _ns = {
        "print": report,
        "__name__": "_framevision_embedded_downloadbg",
        "__file__": __file__,
        "__package__": None,
    }
    exec(_DOWNLOADBG_EMBEDDED_SOURCE, _ns)
    _main = _ns.get("main")
    if not callable(_main):
        print("[externals] embedded downloadbg has no main(); skipping")
        return 0
    _old_argv = list(_sys.argv)
    try:
        # Download remaining upscaler packs/extras by default, but keep Whisper opt-in only.
        # Embedded downloadbg.py treats no extra args as all supported downloads except Faster-Whisper.
        import tempfile
        with tempfile.TemporaryDirectory(dir=CACHE, prefix="upscale-") as work:
            _sys.argv = [str(__file__), "--dest", work]
            rc = _main()
        return int(rc or bool(failures))
    finally:
        _sys.argv = _old_argv


if __name__ == "__main__":
    # Send progress and tracebacks through the same stream for the PowerShell log.
    import sys
    if "--all" in sys.argv and not sys.stdout.isatty():
        sys.stderr = sys.stdout
    raise SystemExit(main())
