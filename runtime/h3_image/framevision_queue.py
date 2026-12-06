"""FrameVision-only H3 image queue entry point; no GrizzlyMax queue dependency."""
import argparse
import inspect
import json
import random
import re
import threading
import time
import uuid
import os
import shutil
from pathlib import Path
from .engine import ROOT, H3Error, Server, ensure_backend, generate


def load_request(path, root):
    root = Path(root).resolve()
    if root != Path(ROOT).resolve():
        raise H3Error('Queue root does not match the H3 runtime installation.')
    d = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(d, dict):
        raise H3Error('Invalid image request JSON.')
    if d.get('mode') not in ('Generate', 'Edit') or not str(d.get('prompt', '')).strip():
        raise H3Error('Invalid image mode or empty prompt.')
    refs = d.get('references', []) if d['mode'] == 'Edit' else []
    if not isinstance(refs, list) or len(refs) > 16 or (d['mode'] == 'Edit' and not refs) or any(not Path(x).is_file() for x in refs):
        raise H3Error('Check reference images (maximum 16).')
    d['references'] = refs
    models = d.get('models', {})
    if not all(models.get(k) and Path(models[k]).is_file() for k in ('diffusion', 'encoder', 'vae')):
        raise H3Error('Missing diffusion, encoder or VAE checkpoint.')
    if not all(d.get(k) and Path(d[k]).is_file() for k in ('backend_python', 'backend_main')):
        raise H3Error('MiniMax H3 Image inference environment is missing.')
    for key in ('width', 'height', 'steps', 'seed'):
        d[key] = int(d[key])
    if d['width'] <= 0 or d['height'] <= 0 or d['steps'] <= 0:
        raise H3Error('Invalid image dimensions or steps.')
    if d['seed'] < 0:
        d['seed'] = random.randrange(2**32)
    prefix = ''.join(c if c.isalnum() or c in '_-' else '_' for c in str(d.get('filename_prefix', '')))[:80] or 'H3_Image'
    folder = Path(d.get('output_dir') or root / 'output' / ('edits' if d['mode'] == 'Edit' else 'images')).resolve()
    d['job_id'] = uuid.uuid4().hex
    d['output'] = str(folder / f'{prefix}_{time.strftime("%Y%m%d_%H%M%S")}_{d["seed"]}_{d["job_id"][:8]}.png')
    return d


# ComfyUI's tqdm output uses carriage returns as well as newlines. Relay only
# real sampling counters, not model-loading percentages or invented progress.
_SAMPLING = re.compile(r"(?P<pct>\d{1,3})%\|[^\r\n]*?\|\s*(?P<cur>\d+)\s*/\s*(?P<tot>\d+)(?=\s|\[|$)")
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def _relay_sampling(path, finished, sampling, expected_steps):
    offset = 0
    remainder = b''
    last = None
    def consume(final=False):
        nonlocal offset, remainder, last
        try:
            with path.open('rb') as f:
                f.seek(offset)
                data = f.read(65536)
                offset = f.tell()
        except OSError:
            return
        if not data and not final:
            return
        chunks = re.split(rb'[\r\n]', remainder + data)
        remainder = chunks.pop() if not final else b''
        if final and chunks and not chunks[-1]:
            chunks.pop()
        for raw in chunks:
            if not sampling.is_set():
                continue
            line = _ANSI.sub('', raw.decode('utf-8', errors='replace'))
            for m in _SAMPLING.finditer(line):
                cur, total = int(m['cur']), int(m['tot'])
                if total != expected_steps or not 0 <= cur <= total:
                    continue
                if (cur, total) == last:
                    continue
                last = (cur, total)
                print(f'MiniMax H3 Image — Sampling step {cur}/{total}', flush=True)
        # Avoid accumulating an unbounded line if the backend prints binary data.
        remainder = remainder[-8192:]
    while not finished.is_set():
        consume()
        finished.wait(0.35)
    consume(final=True)


def run(d):
    relay_stop = threading.Event()
    sampling = threading.Event()
    relay = None
    def log(text):
        nonlocal relay
        if text.startswith('Starting backend:') and relay is None:
            path = Path(text.split(':', 1)[1].strip().strip('"'))
            if path.name.startswith('h3_image_backend_') and path.suffix == '.log':
                relay = threading.Thread(target=_relay_sampling, args=(path, relay_stop, sampling, d['steps']), daemon=True)
                relay.start()
        if text.startswith('Generating image'):
            sampling.set()
        print(text, flush=True)
        if text.startswith('Preparing image engine'): print('IMAGE_STAGE Preparing image engine', flush=True)
        elif text.startswith('Generating image'): print('IMAGE_STAGE Generating image', flush=True)
    server=Server(log); stop=threading.Event()
    target=Path(d['output']); target.parent.mkdir(parents=True,exist_ok=True)
    # Temporary output staging on the destination volume, followed by atomic publish.
    stage=target.parent / ('.h3_image_'+uuid.uuid4().hex)
    stage.mkdir(exist_ok=False)
    try:
        ensure_backend(server,d['backend_python'],d['backend_main'],d['backend_url'],d['lowvram'],log,stop,selected=d['models'])
        paths=generate(d['backend_url'],None,d['prompt'],d['seed'],d['width'],d['height'],{k:Path(v).name for k,v in d['models'].items()},d['references'],stage,'queued',log,stop,d.get('smart_framing',True),steps=d['steps'], **({'enhanced_details': d.get('enhanced_details', False) and d['mode']=='Generate', 'detail_influence': d.get('detail_influence', 0.25)} if {'enhanced_details', 'detail_influence'}.issubset(inspect.signature(generate).parameters) else {}))
        if len(paths)!=1: raise H3Error('Expected one image output.')
        # SaveImage is PNG; reject unexpected output instead of mislabeling.
        if paths[0].suffix.lower() != '.png': raise H3Error('Expected PNG from SaveImage.')
        os.replace(paths[0],target)
        log('Saved: '+str(target))
    finally:
        try:
            print('IMAGE_STAGE Releasing image backend', flush=True)
            server.stop()
            if server.proc:
                try: server.proc.wait(timeout=20)
                except Exception: server.proc.kill(); server.proc.wait(timeout=10)
        finally:
            relay_stop.set()
            if relay is not None:
                relay.join(timeout=2)
            shutil.rmtree(stage,ignore_errors=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue-request', required=True)
    parser.add_argument('--root', required=True)
    args = parser.parse_args()
    try:
        run(load_request(args.queue_request, args.root))
    except Exception as exc:
        print('ERROR: ' + str(exc), flush=True)
        raise
