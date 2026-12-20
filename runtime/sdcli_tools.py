"""Shared Windows sd-cli bundle installer; standard library only.

No work occurs on import. Model installers call ensure_sdcli at installation time.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
import zipfile

API = 'https://api.github.com/repos/leejet/stable-diffusion.cpp'
RECEIPT = 'sd-cli-build.json'


def request_json(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'FrameVision-sdcli', 'Accept': 'application/vnd.github+json'})
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.load(response)


def run(exe, *args):
    result = subprocess.run([str(exe), *args], capture_output=True, timeout=30,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    text = (result.stdout + result.stderr).decode('utf-8', 'replace')
    if result.returncode:
        raise RuntimeError(f'{Path(exe).name} failed ({result.returncode}): {text[-1200:]}')
    return text


def cuda_ceiling():
    """Driver-supported CUDA maximum, not the installed toolkit or GPU model."""
    exe = shutil.which('nvidia-smi')
    if not exe:
        return None
    text = run(exe)
    match = re.search(r'CUDA\s+(?:UMD\s+)?Version\s*:\s*(\d+)\.(\d+)', text, re.I)
    if not match:
        raise RuntimeError('NVIDIA driver did not report a CUDA version. Existing sd-cli left intact.')
    return tuple(map(int, match.groups()))


def choose_assets(release, ceiling):
    candidates = []
    assets = release.get('assets', [])
    if ceiling is None:
        cpu = [a for a in assets if re.search(r'-bin-win-(?:noavx|cpu)-x64\.zip$', a['name'].lower())]
        if not cpu:
            raise RuntimeError('No NVIDIA driver detected and latest release has no portable Windows CPU bundle. Existing sd-cli left intact.')
        return None, [cpu[0]]
    for asset in assets:
        name = asset['name'].lower()
        match = re.search(r'-bin-win-cuda(\d+)(?:\.(\d+))?-x64\.zip$', name)
        if not match or not name.startswith('sd-'):
            continue
        version = (int(match[1]), int(match[2] or 0))
        if version <= ceiling:
            candidates.append((version, asset))
    if not candidates:
        raise RuntimeError(f'Latest sd-cli release has no Windows x64 CUDA bundle supported by driver CUDA {ceiling[0]}.{ceiling[1]}. Existing files left intact.')
    version, selected = max(candidates, key=lambda item: item[0])
    companions = []
    for asset in assets:
        match = re.fullmatch(r'cudart-sd-bin-win-cu(\d+)(?:\.(\d+))?-x64\.zip', asset['name'].lower())
        if match and (int(match[1]), int(match[2] or 0)) == version:
            companions.append(asset)
    return version, [selected, *companions]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def release_number(tag):
    match = re.match(r'^master-(\d+)-', str(tag))
    return int(match[1]) if match else None


def _download(asset, dest):
    url = asset['browser_download_url']
    if not url.startswith('https://github.com/leejet/stable-diffusion.cpp/releases/download/'):
        raise RuntimeError('Unexpected sd-cli asset URL')
    req = urllib.request.Request(url, headers={'User-Agent': 'FrameVision-sdcli'})
    with urllib.request.urlopen(req, timeout=120) as source, dest.open('wb') as target:
        shutil.copyfileobj(source, target, 1024 * 1024)
    if dest.stat().st_size != asset['size']:
        raise RuntimeError('Incomplete sd-cli asset download')
    digest = asset.get('digest')
    if digest and digest.startswith('sha256:') and sha256(dest) != digest[7:]:
        raise RuntimeError('sd-cli archive SHA256 mismatch')


def _extract(archive, target):
    with zipfile.ZipFile(archive) as source:
        for entry in source.infolist():
            if entry.is_dir():
                continue
            name = Path(entry.filename.replace('\\', '/')).name
            if not name or ':' in name or name in ('.', '..'):
                raise RuntimeError('Invalid sd-cli archive entry')
            dest = target / name
            with source.open(entry) as inp, dest.open('wb') as out:
                shutil.copyfileobj(inp, out)


@contextlib.contextmanager
def install_lock(folder):
    import msvcrt
    with (folder / '.sd-cli-install.lock').open('a+b') as handle:
        handle.seek(0)
        handle.write(b'0')
        handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError('Another shared sd-cli installation is running') from exc
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def _publish(stage, folder):
    """Retain replaced files; restore them if publishing fails (including locked DLLs)."""
    backup = folder / '.sdcli-backups' / (time.strftime('%Y%m%d_%H%M%S') + '_' + str(time.time_ns()))
    backup.mkdir(parents=True)
    moved = []
    installed = []
    try:
        for source in sorted(stage.iterdir()):
            dest = folder / source.name
            if dest.exists():
                os.replace(dest, backup / source.name)
                moved.append(source.name)
            os.replace(source, dest)
            installed.append(source.name)
    except Exception:
        for name in reversed(installed):
            os.replace(folder / name, stage / name)
        for name in reversed(moved):
            os.replace(backup / name, folder / name)
        raise
    return backup


def assert_idle():
    # Do not stop a process or replace files beneath a running generator/server.
    text = run('tasklist', '/FO', 'CSV', '/NH')
    if re.search(r'^"(?:sd-cli|sd|sd-server)\.exe"', text, re.I | re.M):
        raise RuntimeError('sd-cli/sd-server is running. Finish generation and close it before updating shared binaries.')


def verify_cuda_runtime(stage, ceiling):
    """Check actual toolkit minor version too; archive names often say only cuda12."""
    import ctypes
    dlls = list(stage.glob('cudart*.dll'))
    if len(dlls) != 1:
        raise RuntimeError('Expected exactly one CUDA runtime DLL in the selected bundle')
    with os.add_dll_directory(str(stage)):
        library = ctypes.CDLL(str(dlls[0]))
        try:
            value = ctypes.c_int()
            query = library.cudaRuntimeGetVersion
            query.argtypes = [ctypes.POINTER(ctypes.c_int)]
            query.restype = ctypes.c_int
            if query(ctypes.byref(value)):
                raise RuntimeError('Cannot identify downloaded CUDA runtime version')
            version = (value.value // 1000, (value.value % 1000) // 10)
            if version > ceiling:
                raise RuntimeError(f'Downloaded CUDA runtime {version} exceeds driver support {ceiling}. Existing files retained.')
            return version
        finally:
            # Release before moving staged DLLs on Windows.
            import _ctypes
            _ctypes.FreeLibrary(library._handle)


def ensure_sdcli(root, *, log=print, required_flags=()):
    """Install latest official compatible CUDA bundle into root/presets/bin.

    Never downloads model weights, starts inference, or modifies private legacy bundles.
    """
    if os.name != 'nt':
        raise RuntimeError('Shared FrameVision sd-cli installation currently supports Windows x64 only')
    root = Path(root).resolve()
    folder = root / 'presets' / 'bin'
    folder.mkdir(parents=True, exist_ok=True)
    with install_lock(folder):
        ceiling = cuda_ceiling()
        release = request_json(API + '/releases/latest')
        if release.get('draft') or release.get('prerelease'):
            raise RuntimeError('Expected an official non-prerelease sd-cli release')
        cuda, assets = choose_assets(release, ceiling)
        tag = release['tag_name']
        exe = folder / 'sd-cli.exe'
        receipt_path = folder / RECEIPT
        try:
            receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            receipt = {}
        if exe.is_file():
            text = run(exe, '--version')
            hash_ok = receipt.get('sha256') == sha256(exe)
            existing_tag = receipt.get('release', '') if hash_ok else ''
            commit_ahead = False
            match = re.search(r'commit\s+([0-9a-f]{7,40})', text, re.I)
            # Resolve untracked installations from their embedded commit, rather than downgrade blindly.
            if not existing_tag and match:
                commit = match[1].lower()
                tags = request_json(API + '/tags?per_page=100')
                existing_tag = next((t['name'] for t in tags if t['commit']['sha'].startswith(commit)), '')
                if not existing_tag:
                    comparison = request_json(API + '/compare/' + tag + '...' + commit)
                    status = comparison.get('status')
                    if status == 'ahead':
                        existing_tag = 'commit-' + commit
                        commit_ahead = True
                    elif status == 'identical':
                        existing_tag = tag
                    elif status == 'behind':
                        existing_tag = 'older-commit-' + commit
            current, wanted = release_number(existing_tag), release_number(tag)
            newer = commit_ahead or (current is not None and wanted is not None and current > wanted)
            matching = existing_tag == tag
            complete = hash_ok and receipt.get('cuda') == (list(cuda) if cuda else None) and bool(receipt.get('files')) and all((folder / name).is_file() for name in receipt.get('files', []))
            if newer or (matching and complete):
                help_text = run(exe, '--help')
                if all(flag in help_text for flag in required_flags):
                    log(f'[sd-cli] Keeping {existing_tag}: {exe}')
                    return exe
            if not existing_tag:
                raise RuntimeError('Cannot identify installed sd-cli release from commit or receipt; refusing an unverified replacement. Existing files left intact.')
        log(f'[sd-cli] Latest {tag}; selected backend: {"CUDA " + str(cuda) if cuda else "CPU"}; driver CUDA maximum: {ceiling}')
        with tempfile.TemporaryDirectory(prefix='.sdcli-stage-', dir=folder) as temp:
            stage = Path(temp) / 'bundle'
            stage.mkdir()
            for index, asset in enumerate(assets):
                archive = Path(temp) / f'{index}.zip'
                _download(asset, archive)
                _extract(archive, stage)
            staged_exe = stage / 'sd-cli.exe'
            if not staged_exe.exists() and (stage / 'sd.exe').exists():
                shutil.copy2(stage / 'sd.exe', staged_exe)
            text = run(staged_exe, '--version')
            help_text = run(staged_exe, '--help')
            if not all(flag in help_text for flag in ('--diffusion-model', *required_flags)):
                raise RuntimeError('Downloaded sd-cli lacks required CLI options; existing installation retained')
            if cuda and not any(stage.glob('cudart*.dll')):
                raise RuntimeError('Selected CUDA bundle has no matching cudart DLL; existing installation retained')
            runtime_cuda = verify_cuda_runtime(stage, ceiling) if cuda else None
            files = sorted(p.name for p in stage.iterdir())
            record = dict(release=tag, cuda=list(cuda) if cuda else None, driver_cuda=list(ceiling) if ceiling else None, version=text.strip(),
                          runtime_cuda=list(runtime_cuda) if runtime_cuda else None,
                          sha256=sha256(staged_exe), assets=[a['name'] for a in assets], files=files,
                          installed_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
            (stage / RECEIPT).write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
            assert_idle()
            backup = _publish(stage, folder)
            log(f'[sd-cli] Installed {tag}; replaced files retained in {backup}')
        return exe


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    ensure_sdcli(args.root)
