# -*- coding: utf-8 -*-
"""FrameVision optional CPU speech recognition via standalone Sherpa-ONNX.
No pip, ONNX imports, additional Python environments, or listening sockets.
"""
from pathlib import Path
import subprocess
import os
import time
import threading
import urllib.request
import shutil
import wave
import json
import tarfile
import tempfile
import re
import platform
from array import array
from PySide6 import QtCore

VERSION = 'v2.0.4'
ARCHIVE = f'sherpa-onnx-{VERSION}-win-x64-shared-MT-Release-no-tts.tar.bz2'
RUNTIME_URL = f'https://github.com/k2-fsa/sherpa-onnx/releases/download/{VERSION}/{ARCHIVE}'
EXE = 'sherpa-onnx-offline.exe'
REPO = 'https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/ed5d745623472f97cfc2e6c2916ee248798fc5a8/'
FILES = ('encoder.int8.onnx', 'decoder.int8.onnx', 'joiner.int8.onnx', 'tokens.txt')
_LOCK = threading.Lock()
_READY = set()


def ffmpeg(root):
    p = Path(root) / 'presets' / 'bin' / ('ffmpeg.exe' if os.name == 'nt' else 'ffmpeg')
    return str(p) if p.is_file() else (shutil.which('ffmpeg') or str(p))


def run_command(args, timeout=300, **kwargs):
    return subprocess.run(args, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=timeout, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), **kwargs)


def log(root, text):
    try:
        p = Path(root) / 'logs' / 'voice_recognition.log'
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('a', encoding='utf-8') as f:
            f.write(time.strftime('%Y-%m-%d %H:%M:%S') + ' ' + str(text) + '\n')
    except OSError:
        pass


def download(url, dest, status, label):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(dest.name + '.part')
    status(label)
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'FrameVision-Voice/2'})
        with urllib.request.urlopen(req, timeout=60) as response, temp.open('wb') as out:
            total = int(response.headers.get('Content-Length') or 0)
            count = 0
            last = -1
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                out.write(block)
                count += len(block)
                if total:
                    bucket = min(20, count * 20 // total)
                    if bucket != last:
                        status(f'{label} {bucket * 5}%')
                        last = bucket
            if not count or (total and count != total):
                raise RuntimeError('Incomplete download: ' + dest.name)
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)


def native_env(folder):
    # Do not let another FrameVision environment's ONNX/VC libraries win DLL lookup.
    env = os.environ.copy()
    windows = Path(env.get('SystemRoot', r'C:\Windows'))
    env['PATH'] = os.pathsep.join(map(str, (folder, windows / 'System32', windows)))
    return env


def native_run(exe, args, timeout=180):
    return run_command([str(exe), *args], timeout, cwd=str(exe.parent), env=native_env(exe.parent))


def check_runtime(exe):
    # Some CLI help builds return a non-zero status; require the actual help text.
    try:
        result = native_run(exe, ['--help'], 30)
        output = result.stdout + result.stderr
    except subprocess.CalledProcessError as exc:
        if exc.returncode not in (1, 2):
            raise
        output = (exc.stdout or b'') + (exc.stderr or b'')
    if b'--encoder' not in output or b'--tokens' not in output:
        raise RuntimeError('Standalone Sherpa executable did not return valid ASR help.')


def extract_runtime(archive, target):
    """Extract only the offline CLI and DLLs, never execute archive scripts."""
    seen = {}
    with tarfile.open(archive, 'r:bz2') as tf:
        for member in tf:
            name = Path(member.name.replace('\\', '/')).name
            if not member.isfile() or not (name.lower() == EXE or name.lower().endswith('.dll')):
                continue
            # Flatten only ordinary filenames; don't trust archive directory paths.
            if not re.fullmatch(r'[A-Za-z0-9_.-]+', name):
                raise RuntimeError('Unexpected runtime filename: ' + name)
            if name.lower() in seen:
                # Identically named DLLs in bin/lib are commonly duplicates.
                if seen[name.lower()] != member.size:
                    raise RuntimeError('Conflicting runtime binaries: ' + name)
                continue
            seen[name.lower()] = member.size
            with tf.extractfile(member) as src, (target / name).open('wb') as out:
                shutil.copyfileobj(src, out)
    if not (target / EXE).is_file():
        raise RuntimeError('Offline CLI missing from Sherpa release archive.')


def runtime(root, status):
    if os.name != 'nt' or platform.machine().lower() not in ('amd64', 'x86_64'):
        raise RuntimeError('This standalone voice package requires Windows x64.')
    base = Path(root).resolve() / 'runtime' / 'sherpa_onnx'
    folder = base / VERSION
    exe = folder / EXE
    if str(exe) in _READY and exe.is_file():
        return exe
    if exe.is_file():
        status('Checking standalone voice tools…')
        check_runtime(exe)
    else:
        status('Installing voice tools…')
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='install-', dir=base) as tmp:
            stage = Path(tmp) / 'native'
            stage.mkdir()
            archive = Path(tmp) / ARCHIVE
            download(RUNTIME_URL, archive, status, 'Downloading standalone Sherpa')
            status('Extracting standalone voice tools…')
            extract_runtime(archive, stage)
            status('Checking standalone voice tools…')
            check_runtime(stage / EXE)
            if folder.exists():
                raise RuntimeError(f'Incomplete runtime folder exists: {folder}. Rename it and retry.')
            stage.rename(folder)
        log(root, f'Installed native Sherpa {VERSION} (Windows x64, no TTS)')
    _READY.add(str(exe))
    return exe


def model_folder(root, status):
    folder = Path(root).resolve() / 'models' / 'stt' / 'parakeet'
    folder.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest = folder / name
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        download(REPO + name, dest, status, 'Downloading Parakeet: ' + name)
    return folder


def parse_results(stdout, expected):
    results = []
    for line in stdout.decode('utf-8-sig', 'replace').splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and isinstance(value.get('text'), str):
            results.append(value['text'].strip())
    if len(results) != expected:
        raise RuntimeError(f'Sherpa returned {len(results)} of {expected} expected JSON results.')
    text = ' '.join(x for x in results if x).strip()
    if not text:
        raise RuntimeError('No speech recognized.')
    return text


def transcribe(root, path, status):
    root = Path(root).resolve()
    exe = runtime(root, status)  # Verify the executable BEFORE downloading models.
    folder = model_folder(root, status)
    status('Transcribing voice message…')
    start = time.monotonic()
    pcm = run_command([ffmpeg(root), '-nostdin', '-v', 'error', '-i', str(Path(path).resolve()),
                       '-t', '61', '-ac', '1', '-ar', '16000', '-f', 's16le', 'pipe:1'], 90).stdout
    samples = array('h'); samples.frombytes(pcm)
    if len(samples) > 60 * 16000:
        raise RuntimeError('Voice recordings are limited to 60 seconds; please send shorter messages.')
    peak = max((abs(x) for x in samples), default=0)
    if len(samples) < 1600 or peak < 17:
        raise RuntimeError('No audible speech detected.')
    if peak < 3277:
        gain = min(10.0, 16384 / peak)
        samples = array('h', (int(x * gain) for x in samples))
    temp = root / 'temp' / 'llm_stt'
    temp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='native-', dir=temp) as td:
        paths = []
        pos = 0
        while pos < len(samples):
            end = min(pos + 15 * 16000, len(samples))
            if end < len(samples):
                cuts = range(pos + 12 * 16000, min(pos + 18 * 16000, len(samples) - 1600), 1600)
                end = min(cuts, key=lambda x: sum(v*v for v in samples[x:x+1600]), default=end)
            wav = Path(td) / f'{len(paths):02d}.wav'
            with wave.open(str(wav), 'wb') as out:
                out.setnchannels(1); out.setsampwidth(2); out.setframerate(16000)
                out.writeframes(samples[pos:end].tobytes())
            paths.append(wav)
            pos = end
        args = [f'--encoder={folder / FILES[0]}', f'--decoder={folder / FILES[1]}',
                f'--joiner={folder / FILES[2]}', f'--tokens={folder / FILES[3]}',
                '--model-type=nemo_transducer', '--feat-dim=128', '--num-threads=8',
                '--provider=cpu', '--decoding-method=greedy_search', '--debug=false',
                *map(str, paths)]
        result = native_run(exe, args, 180)
        diagnostics = result.stderr.decode('utf-8', 'replace')
        for line in diagnostics.splitlines():
            if any(x in line.lower() for x in ('recognizer created in', 'elapsed seconds:', 'real time factor', 'first run rtf')):
                log(root, line.strip())
        text = parse_results(result.stdout, len(paths))
    elapsed = time.monotonic() - start
    log(root, f'Native CLI CPU transcription: {len(samples)/16000:.2f}s audio in {elapsed:.3f}s (includes model loading)')
    return text, elapsed


class RecognitionThread(QtCore.QThread):
    status = QtCore.Signal(str)
    result = QtCore.Signal(str, float)
    failed = QtCore.Signal(str)

    def __init__(self, root, path, parent=None):
        super().__init__(parent)
        self.root, self.path = root, Path(path)

    def run(self):
        try:
            with _LOCK:
                text, elapsed = transcribe(self.root, self.path, self.status.emit)
            self.result.emit(text, elapsed)
        except Exception as exc:
            message = str(exc)
            if isinstance(exc, subprocess.CalledProcessError):
                message += ': ' + (exc.stderr or exc.stdout or b'').decode('utf-8', 'replace')[-1500:]
            log(self.root, 'Error: ' + message)
            self.failed.emit(message)
