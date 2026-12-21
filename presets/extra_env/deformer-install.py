"""FrameVision standalone DeFormer installer. Run with an existing Python 3.10+."""
from __future__ import annotations

import argparse
import datetime as dt
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models" / "deformer-meta"
REPO = MODELS / "DeFormer"
ENV = ROOT / "environments" / ".deformer"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
CONDA_PYTHON = ENV / ("python.exe" if os.name == "nt" else "bin/python")
REPO_URL = "https://github.com/facebookresearch/DeFormer"
HF_URL = "https://huggingface.co/facebook/DeFormer"
LICENSE_URL = "https://creativecommons.org/licenses/by-nc/4.0/"
CHECKPOINTS = ("deformer_m.pt", "deformer_s.pt", "deformer_paper.pt", "deformer_paper_adv.pt")
LOG = ROOT / "logs" / ("deformer_install_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S") + ".log")

def report(message):
    print(message, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(str(message) + "\n")

def find_tool(name):
    explicit = os.environ.get("FV_" + name.upper())
    if explicit and Path(explicit).is_file():
        return str(Path(explicit).resolve())
    names = (name + ".exe", name + ".bat", name) if os.name == "nt" else (name,)
    bases = [ROOT, ROOT / "presets", ROOT / "presets/bin", ROOT / "runtime",
             ROOT / "environments", ROOT / "tools"]
    for base in bases:
        for folder in (base, base / name, base / name / "bin", base / name / "Scripts",
                       base / name / "condabin"):
            for fn in names:
                if (folder / fn).is_file():
                    return str(folder / fn)
    # Search bundled utilities, not the vast models or venv trees.
    for base in (ROOT / "presets", ROOT / "runtime", ROOT / "tools"):
        if base.is_dir():
            for fn in names:
                for p in base.rglob(fn):
                    if p.is_file():
                        return str(p)
    for fn in names:
        found = shutil.which(fn)
        if found:
            return found
    if name == "conda":
        for base in (Path.home(), Path(os.environ.get("LOCALAPPDATA", str(Path.home()))),
                     Path(os.environ.get("PROGRAMDATA", str(Path.home())))):
            for folder in ("miniconda3", "anaconda3", "miniforge3", "mambaforge"):
                for sub in ("Scripts", "condabin", "bin"):
                    for fn in names:
                        p = base / folder / sub / fn
                        if p.is_file():
                            return str(p)
    return None

def run(args, *, interactive=False):
    args = [str(x) for x in args]
    # Prefer conda.exe; support .bat launchers when necessary.
    if os.name == "nt" and args[0].lower().endswith((".bat", ".cmd")):
        args = [os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", subprocess.list2cmdline(args)]
    report("Running: " + subprocess.list2cmdline(args[:1]) + " " +
           ("[interactive model download]" if interactive else subprocess.list2cmdline(args[1:])))
    if interactive:
        subprocess.run(args, cwd=ROOT, check=True)
        return
    with subprocess.Popen(args, cwd=ROOT, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                          errors="replace", bufsize=1) as proc:
        for line in proc.stdout:
            report(line.rstrip())
        if proc.wait():
            raise RuntimeError(f"Command failed (exit {proc.returncode}). See {LOG}")

def download_repo():
    if (REPO / "pyproject.toml").is_file() and (REPO / "deformer").is_dir():
        report("Keeping existing upstream repository: " + str(REPO))
    else:
        if REPO.exists():
            raise RuntimeError(f"Incomplete repository at {REPO}. Rename it and rerun.")
        report("Downloading official DeFormer repository...")
        with tempfile.TemporaryDirectory(dir=MODELS) as tmp:
            tmp = Path(tmp)
            archive = tmp / "repo.zip"
            request = urllib.request.Request(REPO_URL + "/archive/refs/heads/main.zip",
                                             headers={"User-Agent": "FrameVision-DeFormer/0.1"})
            with urllib.request.urlopen(request, timeout=120) as response, archive.open("wb") as out:
                shutil.copyfileobj(response, out)
            with zipfile.ZipFile(archive) as z:
                for member in z.infolist():
                    target = (tmp / member.filename).resolve()
                    if not target.is_relative_to(tmp.resolve()):
                        raise RuntimeError("Unsafe path in repository archive.")
                z.extractall(tmp)
            candidates = [p for p in tmp.iterdir() if p.is_dir() and (p / "pyproject.toml").is_file()]
            if len(candidates) != 1 or not (candidates[0] / "LICENSE").is_file():
                raise RuntimeError("Upstream archive did not contain expected package and license.")
            shutil.move(str(candidates[0]), str(REPO))
    if not (REPO / "LICENSE").is_file():
        raise RuntimeError("Official LICENSE missing from upstream repository.")
    shutil.copy2(REPO / "LICENSE", MODELS / "LICENSE")
    (MODELS / "MODEL_LICENSE_NOTICE.txt").write_text(
        "DeFormer — Meta FAIR / Or Tal and Yossi Adi\n"
        "Model weights and upstream code: CC BY-NC 4.0 (non-commercial use).\n"
        f"License: {LICENSE_URL}\nModel card: {HF_URL}\nCode: {REPO_URL}\n"
        "Keep this notice and the original LICENSE with the downloaded model.\n",
        encoding="utf-8")

DOWNLOAD_CODE = r"""
import getpass, hashlib, os, pathlib, sys
from huggingface_hub import hf_hub_download, get_token
from huggingface_hub.utils import HfHubHTTPError
root = pathlib.Path(sys.argv[1])
log = pathlib.Path(sys.argv[2])
files = sys.argv[3:]
def status(message):
    print(message, flush=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(message + "\n")
repo = "facebook/DeFormer"
token = os.getenv("HF_TOKEN") or get_token()
if not token:
    print("Accept the model access form at https://huggingface.co/facebook/DeFormer")
    token = getpass.getpass("Hugging Face read token (not saved; Enter to try anonymous): ").strip() or None
try:
    checksums = pathlib.Path(hf_hub_download(repo, "checksums.sha256", local_dir=root, token=token))
    expected = {}
    for line in checksums.read_text().splitlines():
        bits = line.split(maxsplit=1)
        if len(bits) == 2:
            expected[pathlib.Path(bits[1].lstrip("* ")).name] = bits[0].lower()
    hf_hub_download(repo, "README.md", local_dir=root, token=token)
    for filename in files:
        status("Downloading/verifying " + filename)
        path = pathlib.Path(hf_hub_download(repo, filename, local_dir=root, token=token))
        h = hashlib.sha256()
        with path.open("rb") as f:
            for data in iter(lambda: f.read(1024 * 1024), b""):
                h.update(data)
        if expected.get(filename) != h.hexdigest():
            raise RuntimeError("SHA256 missing/mismatched for " + filename + ". Remove damaged checkpoint and rerun.")
        status("Verified: " + str(path))
except HfHubHTTPError as exc:
    status("Hugging Face download failed; confirm gated access and a valid read token. HTTP: " + str(getattr(exc.response, "status_code", "unknown")))
    sys.exit(1)
"""

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=CHECKPOINTS, default=["deformer_m.pt"])
    parser.add_argument("--skip-weights", action="store_true", help="Install code/environment only; copy official weights later.")
    parser.add_argument("--accept-license", action="store_true", help="Confirm you have read and accept the CC BY-NC 4.0 license.")
    args = parser.parse_args()
    report("FrameVision DeFormer installer 0.1")
    report(f"Root: {ROOT}")
    report(f"Code and weights: CC BY-NC 4.0. Non-commercial use only.\n{LICENSE_URL}\n{HF_URL}")
    if not args.accept_license and input("Accept the license for non-commercial use? [y/N] ").strip().lower() not in ("y", "yes"):
        report("Cancelled before installing.")
        return 0
    for folder in (MODELS, ENV.parent, ROOT / "presets/setsave", ROOT / "output/audio/deformer"):
        folder.mkdir(parents=True, exist_ok=True)
    os.environ["UV_CACHE_DIR"] = str(MODELS / "uv-cache")
    os.environ["UV_PYTHON_INSTALL_DIR"] = str(MODELS / "python")
    os.environ["CONDA_PKGS_DIRS"] = str(MODELS / "conda-cache")
    os.environ["PIP_CACHE_DIR"] = str(MODELS / "pip-cache")
    # Keep model and Hugging Face download caches inside FrameVision; preserve existing HF login lookup.
    os.environ["HF_HUB_CACHE"] = str(MODELS / "hub-cache")
    os.environ["HF_XET_CACHE"] = str(MODELS / "xet-cache")
    os.environ["PYTHONUTF8"] = "1"
    uv, conda = find_tool("uv"), find_tool("conda")
    existing = next((p for p in (PYTHON, CONDA_PYTHON) if p.is_file()), None)
    if existing is None:
        if ENV.exists() and any(ENV.iterdir()):
            raise RuntimeError(f"Existing incomplete environment: {ENV}. Rename it before retrying.")
        if uv:
            report("Using UV: " + uv)
            try:
                run([uv, "venv", "--managed-python", "--python", "3.12", "--seed", str(ENV)])
            except RuntimeError:
                if not conda or (ENV.exists() and any(ENV.iterdir())):
                    raise
                report("UV could not create environment; trying Conda.")
                run([conda, "create", "-y", "--prefix", ENV, "python=3.12", "pip"])
        elif conda:
            report("Using Conda: " + conda)
            run([conda, "create", "-y", "--prefix", ENV, "python=3.12", "pip"])
        else:
            raise RuntimeError("No UV or Conda found. Use FrameVision's bundled UV or set FV_UV/FV_CONDA to its executable.")
    python = next((p for p in (PYTHON, CONDA_PYTHON) if p.is_file()), None)
    if not python:
        raise RuntimeError("Environment Python not found.")
    # Conda prefix DLLs must be available on Windows even without conda activate.
    if os.name == "nt":
        os.environ["PATH"] = os.pathsep.join([str(ENV), str(ENV / "Library/bin"), str(ENV / "Scripts"), os.environ.get("PATH", "")])
    download_repo()
    pip = [uv, "pip", "install", "--no-cache", "--python", python] if uv else [python, "-m", "pip", "install", "--no-cache-dir"]
    # Matched Ampere-compatible wheels; upstream requires >=2.6. Tested by upstream on newer H100 stack.
    run([*pip, "--index-url", "https://download.pytorch.org/whl/cu128", "torch==2.8.0", "torchaudio==2.8.0"])
    run([*pip, str(REPO), "huggingface_hub>=0.27,<2", "PySide6==6.8.3"])
    run([python, "-c", "import torch, torchaudio, soundfile, numpy; from deformer import Separator, load_model, read_audio, write_audio; from PySide6 import QtWidgets, QtMultimedia; assert torch.cuda.is_available(), 'CUDA not available'; print(torch.__version__, torch.cuda.get_device_name(0)); print(torch.ones(1, device='cuda'))"])
    if not args.skip_weights:
        run([python, "-c", DOWNLOAD_CODE, MODELS, LOG, *args.models], interactive=True)
        report("Official model downloads passed SHA-256 verification.")
    else:
        report("Skipped weights; obtain the official checkpoints and keep LICENSE with them.")
    # No settings file is overwritten; helper creates it on first launch.
    report("Installation completed. Launch helpers/deformer-meta.bat or run helpers/deformer-meta.py using the new environment.")
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        report("Cancelled.")
        sys.exit(130)
    except Exception as exc:
        report(f"INSTALL FAILED: {exc}")
        sys.exit(1)
