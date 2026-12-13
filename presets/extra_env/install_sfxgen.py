"""FrameVision SFXGen installer, portable Python + curl, no pip dependencies."""
import argparse
import json
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION = 'v0.2.7'
HOME = ROOT / 'models' / 'sfxgen'
ENGINE = HOME / 'engine' / VERSION
CACHE = HOME / 'downloads'
OUTPUT = ROOT / 'output' / 'audio' / 'sfxgen'
LOGS = ROOT / 'logs' / 'sfxgen'
BASE = f'https://github.com/betweentwomidnights/sa3.cpp/releases/download/{VERSION}'
ASSET = f'sa3-{VERSION}-windows-x64-standalone.zip'
REPO = 'thepatch/stable-audio-3-small-sfx-GGUF'
TEXT_REPO = 'thepatch/t5gemma-b-b-ul2-GGUF'
FILES = (
    (REPO, 'stable-audio-3-small-sfx-dit-0.5B-v1.0-Q5_K_M.gguf'),
    (REPO, 'stable-audio-3-small-sfx-same-s-v1.0-F32.gguf'),
    (REPO, 'stable-audio-3-small-sfx-conditioner-v1.0-F32.gguf'),
    (TEXT_REPO, 't5gemma-b-b-ul2-encoder-0.3B-v1.0-F16.gguf'),
    (TEXT_REPO, 't5gemma-b-b-ul2-v1.0-vocab.gguf'),
)


def note(message):
    print(message, flush=True)
    with (LOGS / 'install.log').open('a', encoding='utf-8') as f:
        f.write(str(message) + '\n')


def gguf(path):
    try:
        with path.open('rb') as f:
            return f.read(4) == b'GGUF' and path.stat().st_size > 32
    except OSError:
        return False


def verified_engine(path):
    try:
        raw = (path / '.verified').read_bytes()
        marker = raw.decode('utf-16' if raw.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig').strip()
        return (path / 'sa3-generate.exe').is_file() and bool(re.fullmatch(r'[0-9a-fA-F]{64}', marker))
    except (OSError, UnicodeError):
        return False


def move_missing(source, dest):
    if source.resolve() == dest.resolve() or dest.exists() or not source.exists():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    # shutil.move uses rename on the same drive, or copy then remove on another drive.
    shutil.move(str(source), str(dest))
    note(f'Moved {source} -> {dest}')
    return True


def legacy_folders(custom=''):
    candidates = [ROOT, ROOT/'runtime'/'sfxgen', ROOT/'runtime'/'SFXGen', ROOT/'runtime'/'fv_sfxgen', ROOT/'runtime'/'VFX sound creation']
    # Locate standalone folders nested one level under runtime, but migrate only exact SFXGen assets.
    rt = ROOT/'runtime'
    if rt.is_dir():
        candidates.extend(p for p in rt.iterdir() if p.is_dir() and ((p/'runtime'/VERSION/'sa3-generate.exe').is_file() or (p/'models'/FILES[0][1]).is_file()))
    if custom.strip(): candidates.insert(0, Path(custom.strip().strip('"')).expanduser())
    else:
        try:
            saved = json.loads((ROOT/'presets'/'setsave'/'sfx_gen.json').read_text(encoding='utf-8')).get('base')
            if isinstance(saved, str) and saved.strip(): candidates.append(Path(saved).expanduser())
        except (OSError, ValueError, AttributeError): pass
    result=[]
    for p in candidates:
        p=p.resolve()
        if p not in result: result.append(p)
    return result


def migrate(folders):
    # Never remove a legacy folder, and never overwrite a canonical model or engine.
    for old in folders:
        for candidate in (old/'runtime'/VERSION, old/VERSION):
            if verified_engine(candidate): move_missing(candidate, ENGINE)
        for _, name in FILES:
            for source in (old/'models'/name, old/name):
                if gguf(source): move_missing(source, HOME/name)
        for name in (ASSET, ASSET+'.part'):
            move_missing(old/'downloads'/name, CACHE/name)
        sums=old/'downloads'/'SHA256SUMS'
        try:
            if ASSET in sums.read_text(encoding='utf-8-sig'): move_missing(sums,CACHE/'SHA256SUMS')
        except (OSError,UnicodeError): pass
        for _, name in FILES:
            move_missing(old/'models'/(name+'.part'), HOME/(name+'.part'))


def download(url, dest, resume=True):
    curl=shutil.which('curl.exe')
    if not curl: raise RuntimeError('curl.exe not found (included with recent Windows 10).')
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial=dest.with_name(dest.name+'.part')
    if not resume: partial.unlink(missing_ok=True)
    note(f'Download: {url}')
    args=[curl,'-fL','--retry','3','--output',str(partial)]
    if resume: args+=['--continue-at','-']
    result=subprocess.run(args+[url])
    if result.returncode: raise RuntimeError(f'Download failed (curl {result.returncode}); partial retained: {partial}')
    partial.replace(dest)


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def install_engine():
    if verified_engine(ENGINE):
        note(f'Reusing existing verified engine: {ENGINE}'); return
    archive=CACHE/ASSET; sums=CACHE/'SHA256SUMS'
    download(BASE+'/SHA256SUMS',sums,resume=False)
    expected=None
    for line in sums.read_text(encoding='utf-8-sig').splitlines():
        m=re.fullmatch(r'([a-fA-F0-9]{64})\s+\*?'+re.escape(ASSET),line.strip())
        if m: expected=m.group(1).lower(); break
    if not expected: raise RuntimeError('Release checksum missing.')
    if not archive.is_file(): download(BASE+'/'+ASSET,archive)
    note('Verifying standalone engine archive...')
    if sha256(archive)!=expected:
        archive.unlink(); raise RuntimeError('Archive checksum mismatch. Run installer again.')
    ENGINE.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='stage-',dir=CACHE))
    backup=None
    try:
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                target=(stage/item.filename).resolve()
                if not target.is_relative_to(stage.resolve()): raise RuntimeError('Unsafe archive entry: '+item.filename)
            z.extractall(stage)
        if not (stage/'sa3-generate.exe').is_file(): raise RuntimeError('Unexpected engine ZIP layout.')
        (stage/'.verified').write_text(expected+'\n',encoding='ascii')
        if ENGINE.exists():
            backup=ENGINE.with_name(ENGINE.name+'.backup-'+datetime.now().strftime('%Y%m%d%H%M%S%f'))
            ENGINE.rename(backup)
        try: stage.rename(ENGINE)
        except Exception:
            if backup and not ENGINE.exists(): backup.rename(ENGINE)
            raise
        if backup: note(f'Previous unverified engine preserved: {backup}')
        archive.unlink()
    finally:
        if stage.exists(): shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description='Install or repair SFXGen for FrameVision (non-interactive).')
    parser.add_argument('--legacy-dir', default='', help='Optional old standalone SFXGen folder to migrate')
    args = parser.parse_args()
    if sys.platform!='win32' or struct.calcsize('P')!=8: raise RuntimeError('64-bit Windows with 64-bit portable Python required.')
    for p in (HOME,CACHE,OUTPUT,LOGS): p.mkdir(parents=True,exist_ok=True)
    note('\n=== SFXGen install '+datetime.now().isoformat(timespec='seconds')+' ===')
    if sys.platform!='win32' or struct.calcsize('P')!=8: raise RuntimeError('64-bit Windows with 64-bit portable Python required.')
    note(f'Engine and models: {HOME}\nOutputs: {OUTPUT}\nLicense: https://huggingface.co/{REPO}')
    note('The model uses the Stability AI Community License. Review the license linked above.')
    migrate(legacy_folders(args.legacy_dir))
    install_engine()
    for repo,name in FILES:
        path=HOME/name
        if path.exists() and not gguf(path):
            backup=path.with_name(path.name+'.invalid-'+datetime.now().strftime('%Y%m%d%H%M%S%f')); path.rename(backup); note(f'Invalid model preserved: {backup}')
        if not path.exists(): download(f'https://huggingface.co/{repo}/resolve/main/{name}',path)
        if not gguf(path): raise RuntimeError('Invalid GGUF: '+str(path))
        note('Ready: '+name)
    probe=LOGS/'install_test.wav'; probe.unlink(missing_ok=True)
    env=dict(os.environ,SA3_DEVICE='cuda')
    args=[str(ENGINE/'sa3-generate.exe'),'--model','small-sfx','--encoding','q5_k_m','--ae-encoding','f32','--t5-encoding','f16','--models-dir',str(HOME),'--prompt','a short wooden door closing','--duration','2','--seed','42','--out',str(probe)]
    note('Testing CUDA sound generation...')
    with subprocess.Popen(args,cwd=ENGINE,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace') as p:
        for line in p.stdout: note(line.rstrip())
        code=p.wait()
    if code or not probe.is_file() or probe.stat().st_size<=44: raise RuntimeError('CUDA generation test failed. See logs/sfxgen/install.log.')
    note('Installation complete. Open helpers/sfx_gen.py with the FrameVision GUI Python.')
    return 0

if __name__=='__main__':
    try: sys.exit(main())
    except KeyboardInterrupt: print('\nCancelled. Existing completed downloads are retained.'); sys.exit(1)
    except Exception as e:
        try: note('ERROR: '+str(e))
        except OSError: print('ERROR:',e)
        sys.exit(1)
