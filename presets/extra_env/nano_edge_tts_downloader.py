"""FrameVision first-use Nano Edge installer. Never changes Python packages."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
import urllib.request
import traceback
from nano_edge_utf8 import prepare_runtime

REPO = 'drmhse/nano-edge-tts-standalone'
REVISION = 'ad9bbdbd80e1e017f9c0a86856b62144594f5569'
FILES = ['LICENSE', 'onnx_tts.py', 'nano_frontend.py', 'config.json', 'voices.safetensors']
FILES += ['frontend/' + name for name in ('espeak-gb.tsv.gz', 'espeak-us.tsv.gz', 'g2p.LICENSE', 'g2p.safetensors', 'lexicon-gb.tsv.gz', 'lexicon-us.tsv.gz', 'tagger.json', 'tagger.safetensors', 'tokenizer.json')]
FILES += ['onnx/' + name + suffix for name in ('decoder.onnx', 'text_encoder.onnx', 'text_frames.onnx', 'tagger.onnx', 'g2p_dec.onnx', 'g2p_enc.onnx') for suffix in ('', '.data')]


def fetch_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'FrameVision-NanoEdge/1.0'}), timeout=60) as response:
        return json.load(response)


def file_hash(path, algorithm):
    h = hashlib.new(algorithm)
    if algorithm == 'sha1':
        h.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def valid_file(path, job):
    _, _, expected, algorithm, digest = job
    return path.is_file() and path.stat().st_size == expected and file_hash(path, algorithm) == digest


def job_url(job):
    return f'https://huggingface.co/{REPO}/resolve/{REVISION}/{job[0]}?download=true'


def part_path(job):
    return job[1].with_name(job[1].name + '.part')


def control_path(job):
    return Path(str(part_path(job)) + '.aria2')


def promote(job):
    tmp = part_path(job)
    if not valid_file(tmp, job):
        return False
    tmp.replace(job[1])
    control_path(job).unlink(missing_ok=True)
    return True


def download_jobs(root, folder, jobs, total_files):
    portable = root / 'presets' / 'extra_env' / 'aria2' / 'aria2c.exe'
    aria = str(portable) if portable.is_file() else shutil.which('aria2c')
    jobs = [job for job in jobs if not promote(job)]
    if not jobs:
        return
    if aria:
        print(f'Using aria2c: {len(jobs)} files, up to 8 simultaneous downloads.', flush=True)
        manifest = folder / '.nano_downloads.txt'
        # A Python partial without an aria2 control file is not known to be contiguous.
        # Restart it rather than trusting its size as a resume offset.
        for job in jobs:
            if not control_path(job).exists():
                part_path(job).unlink(missing_ok=True)
        manifest.write_text(''.join(f'{job_url(j)}\n  dir={j[1].parent}\n  out={part_path(j).name}\n' for j in jobs), encoding='utf-8')
        cmd = [aria, '--no-conf=true', '--input-file='+str(manifest),
               '--max-concurrent-downloads=8', '--max-connection-per-server=4',
               '--split=4', '--min-split-size=4M', '--continue=true',
               '--file-allocation=none', '--max-tries=8', '--retry-wait=2',
               '--connect-timeout=20', '--timeout=30', '--lowest-speed-limit=1K',
               '--auto-file-renaming=false', '--allow-overwrite=true',
               '--summary-interval=2', '--download-result=hide', '--show-console-readout=true',
               '--console-log-level=warn', '--stop-with-process='+str(os.getpid()),
               '--enable-color=false']
        try:
            result = subprocess.run(cmd, check=False)
            if result.returncode:
                print(f'aria2c returned {result.returncode}; checking files before fallback.', flush=True)
        except OSError as exc:
            print(f'aria2c unavailable: {exc}', flush=True)
        finally:
            manifest.unlink(missing_ok=True)
        jobs = [job for job in jobs if not promote(job)]
    if not jobs:
        print(f'{total_files}/{total_files} files verified.', flush=True)
        return
    print(f'Python fallback: {len(jobs)} files, up to 8 simultaneous downloads.', flush=True)
    lock = threading.Lock()
    progress = {j[0]: 0 for j in jobs}
    total_bytes = sum(j[2] for j in jobs)
    completed = total_files - len(jobs)
    last_time = time.monotonic()
    last_bytes = 0
    def report(name, count, done=False):
        nonlocal last_time, last_bytes, completed
        with lock:
            progress[name] = count
            if done:
                completed += 1
            now = time.monotonic()
            if done or now-last_time >= 1:
                n = sum(progress.values())
                speed = max(0, n-last_bytes)/max(now-last_time, 0.001)
                print(f'[{completed}/{total_files}] {n/1e6:.2f}/{total_bytes/1e6:.2f} MB remaining batch | {speed/1e6:.2f} MB/s | {name}', flush=True)
                last_time, last_bytes = now, n
    def fetch(job):
        name, path, expected, _, _ = job
        tmp = part_path(job)
        # aria2 partials can be sparse; Python must not append to them.
        control_path(job).unlink(missing_ok=True)
        for attempt in range(1, 5):
            try:
                report(name, 0)
                req = urllib.request.Request(job_url(job), headers={'User-Agent':'FrameVision-NanoEdge/2.0'})
                with urllib.request.urlopen(req, timeout=30) as r, tmp.open('wb') as f:
                    count = 0
                    while True:
                        block = r.read(64 * 1024)
                        if not block:
                            break
                        f.write(block)
                        count += len(block)
                        if count > expected:
                            raise RuntimeError('Download exceeded expected size')
                        report(name, count)
                if not promote(job):
                    raise RuntimeError('Checksum or size mismatch')
                report(name, expected, True)
                return
            except Exception as exc:
                print(f'{name}: attempt {attempt}/4 failed: {exc}', flush=True)
                if attempt == 4:
                    raise
                time.sleep(2 * attempt)
    failures = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(fetch, j): j[0] for j in jobs}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                failures.append(f'{futures[future]}: {exc}')
    if failures:
        raise RuntimeError('Failed downloads: ' + '; '.join(failures))


def install(root):
    import numpy as np
    import onnxruntime as ort
    from safetensors.numpy import load_file
    print(f'Python {sys.version.split()[0]} / ONNX Runtime {ort.__version__}', flush=True)
    if 'CPUExecutionProvider' not in ort.get_available_providers():
        raise RuntimeError('ONNX Runtime CPUExecutionProvider unavailable')
    folder = root / 'models' / 'tts' / 'nano_edge'
    folder.mkdir(parents=True, exist_ok=True)
    entries = {}
    for sub in ('', '/frontend', '/onnx'):
        items = fetch_json(f'https://huggingface.co/api/models/{REPO}/tree/{REVISION}{sub}')
        entries.update({item['path']: item for item in items if item.get('type') == 'file'})
    marker = folder / 'installed.json'
    marker.unlink(missing_ok=True)
    sizes = {}
    jobs = []
    for name in FILES:
        info = entries[name]
        expected = info['size']
        lfs = info.get('lfs') or {}
        algorithm = 'sha256' if lfs.get('oid') else 'sha1'
        digest = lfs.get('oid') or info.get('oid')
        if not digest:
            raise RuntimeError(f'Missing checksum for {name}')
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        sizes[name] = expected
        job = (name, path, expected, algorithm, digest)
        if not valid_file(path, job):
            jobs.append(job)
    print(f'{len(FILES)-len(jobs)}/{len(FILES)} files already verified; {len(jobs)} remaining.', flush=True)
    if jobs:
        download_jobs(root, folder, jobs, len(FILES))
    print('Testing local CPU synthesis…', flush=True)
    runtime = prepare_runtime(folder)
    spec = importlib.util.spec_from_file_location('fv_nano_onnx', runtime / 'onnx_tts.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    engine = mod.OnnxTTS(folder=str(runtime), threads=4)
    audio = np.asarray(engine('Hello, the answer is forty-two.', voice='af_heart'))
    if audio.size < 2400 or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 0.0001:
        raise RuntimeError('Speech test returned invalid or silent audio')
    tmp_marker = marker.with_suffix('.tmp')
    tmp_marker.write_text(json.dumps({'revision': REVISION, 'files': sizes}, indent=2), encoding='utf-8')
    tmp_marker.replace(marker)
    print(f'Nano Edge TTS ready ({sum(sizes.values()) / 1e6:.1f} MB)', flush=True)


if __name__ == '__main__':
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    try:
        install(args.root.resolve())
    except Exception as exc:
        traceback.print_exc()
        print(f'Installation failed: {type(exc).__name__}: {exc}\nNo Python packages were changed.', file=sys.stderr, flush=True)
        sys.exit(1)
