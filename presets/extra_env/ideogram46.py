"""FrameVision Ideogram 4.6 installer. Standard library only, no new venv."""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys, tempfile, time, urllib.request, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
RELEASE = 'master-1221-9e2415c'
REPO = 'https://huggingface.co/leejet/Ideogram-4.6-dev-GGUF/resolve/main/'
ASSETS = ('sd-master-9e2415c-bin-win-cuda12-x64.zip', 'cudart-sd-bin-win-cu12-x64.zip')
MODELS = {'Q4_K_M': ('ideogram_4.6-Q4_K_M.gguf', 5_800_000_000), 'Q8_0': ('ideogram_4.6-Q8_0.gguf', 10_000_000_000)}
SHARED = {'qwen3-vl-8b-instruct-q4_k_m.gguf': 1024**3, 'flux2-vae.safetensors': 50*1024**2}

def paths(root):
    return root/'models'/'ideogram4_gguf', root/'runtime'/'fv_sdcpp'/'ideogram46'

def valid(path, minimum, magic=None):
    try:
        if path.stat().st_size < minimum: return False
        if magic:
            with path.open('rb') as f: return f.read(len(magic)) == magic
        return path.is_file()
    except OSError: return False

def shared_ok(folder):
    return all(valid(folder/n,s,b'GGUF' if n.endswith('.gguf') else None) for n,s in SHARED.items())

def model_ok(folder, quant):
    name, size = MODELS[quant]
    return valid(folder/name,size,b'GGUF')

def runtime_ok(folder):
    try:
        return (folder/'release.txt').read_text().strip()==RELEASE and (folder/'sd-cli.exe').is_file() and any(folder.glob('cudart*.dll')) and probe(folder)
    except OSError: return False

def probe(folder):
    try:
        p=subprocess.run([str(folder/'sd-cli.exe'),'--help'],cwd=folder,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=30,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        return b'--diffusion-model' in p.stdout and b'--llm' in p.stdout
    except (OSError,subprocess.TimeoutExpired): return False

def log(msg):
    print(msg,flush=True)
    p=ROOT/'logs'/'ideogram46_install.log'; p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',encoding='utf-8') as f: f.write(time.strftime('%Y-%m-%d %H:%M:%S ')+str(msg)+'\n')

def download(url, dest, minimum, magic=None):
    if valid(dest,minimum,magic):
        log(f'[skip] {dest.name}'); return
    dest.parent.mkdir(parents=True,exist_ok=True)
    part=dest.with_suffix(dest.suffix+'.part')
    headers={'User-Agent':'FrameVision-Ideogram46/1.0','Accept-Encoding':'identity'}
    for attempt in range(3):
        try:
            offset=part.stat().st_size if part.exists() else 0
            req=urllib.request.Request(url,headers={**headers,**({'Range':f'bytes={offset}-'} if offset else {})})
            with urllib.request.urlopen(req,timeout=120) as r:
                resume=offset and r.status==206
                if resume and not r.headers.get('Content-Range','').startswith(f'bytes {offset}-'): raise RuntimeError('Invalid resume response')
                done=offset if resume else 0
                total=done+int(r.headers.get('Content-Length') or 0)
                last=0
                with part.open('ab' if resume else 'wb') as f:
                    while True:
                        b=r.read(4*1024**2)
                        if not b: break
                        f.write(b); done+=len(b)
                        if time.monotonic()-last>2:
                            log(f'{dest.name}: {done/1e9:.2f} / {total/1e9:.2f} GB'); last=time.monotonic()
                if total and done!=total: raise RuntimeError('Incomplete download')
            if not valid(part,minimum,magic):
                part.unlink(missing_ok=True); raise RuntimeError('File validation failed')
            os.replace(part,dest); return
        except Exception as e:
            log(f'Download attempt {attempt+1}: {e}')
            if getattr(e,'code',None)==416: part.unlink(missing_ok=True)
            if attempt==2 or getattr(e,'code',None) in (401,403,404): raise
            time.sleep(2)

def install_runtime(folder):
    if runtime_ok(folder): log('[skip] compatible CUDA runtime'); return
    folder.parent.mkdir(parents=True,exist_ok=True)
    cache=folder.parent/'ideogram46_downloads'; cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent,prefix='ideogram46_stage_') as td:
        stage=Path(td)/'runtime'; stage.mkdir()
        for asset in ASSETS:
            archive=cache/asset
            download(f'https://github.com/leejet/stable-diffusion.cpp/releases/download/{RELEASE}/{asset}',archive,10*1024**2,b'PK')
            with zipfile.ZipFile(archive) as z:
                for info in z.infolist():
                    if info.is_dir(): continue
                    name=Path(info.filename.replace('\\','/')).name
                    if not name or ':' in name or name in ('.','..'): raise RuntimeError('Invalid ZIP entry')
                    with z.open(info) as src,(stage/name).open('wb') as dst: shutil.copyfileobj(src,dst)
        if not probe(stage): raise RuntimeError('New sd-cli cannot start; check NVIDIA driver and CUDA DLLs')
        (stage/'release.txt').write_text(RELEASE)
        if not runtime_ok(stage): raise RuntimeError('CUDA runtime validation failed')
        backup=folder.with_name(folder.name+'.backup')
        if backup.exists(): shutil.rmtree(backup)
        if folder.exists(): folder.rename(backup)
        try: stage.rename(folder)
        except Exception:
            if backup.exists(): backup.rename(folder)
            raise
        if backup.exists(): shutil.rmtree(backup)
    shutil.rmtree(cache,ignore_errors=True)

def install(quants):
    folder, runtime=paths(ROOT)
    if not shared_ok(folder):
        legacy=Path(__file__).with_name('ideogram4_gguf_install.py')
        if not legacy.is_file(): raise RuntimeError(f'Missing legacy installer: {legacy}')
        # Only shared weights: never let the old installer overwrite shared sd-cli.
        log('Calling legacy installer for missing shared weights.')
        subprocess.run([sys.executable,'-u',str(legacy),'--component','runtime','--skip-sd-cli'],cwd=ROOT,check=True)
    if not shared_ok(folder): raise RuntimeError('Shared encoder/VAE verification failed')
    install_runtime(runtime)
    for q in quants:
        name,size=MODELS[q]; download(REPO+name,folder/name,size,b'GGUF')
    if not all(model_ok(folder,q) for q in quants): raise RuntimeError('Model verification failed')
    log('Ideogram 4.6 installation verified (files and executable startup).')

def choose():
    from PySide6 import QtWidgets
    app=QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    d=QtWidgets.QDialog(); d.setWindowTitle('Ideogram 4.6 — Verify Install'); l=QtWidgets.QVBoxLayout(d)
    l.addWidget(QtWidgets.QLabel('Select one or both models. Existing valid files are reused.\nNon-commercial model license applies.'))
    checks=[]
    for q,label in [('Q4_K_M','Q4_K_M — 5.81 GB'),('Q8_0','Q8_0 — 10.1 GB')]:
        c=QtWidgets.QCheckBox(label); c.setChecked(model_ok(paths(ROOT)[0],q)); l.addWidget(c); checks.append((q,c))
    if not any(c.isChecked() for q,c in checks): checks[0][1].setChecked(True)
    b=QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok|QtWidgets.QDialogButtonBox.StandardButton.Cancel); b.accepted.connect(d.accept); b.rejected.connect(d.reject); l.addWidget(b)
    return [q for q,c in checks if c.isChecked()] if d.exec() else []

def main():
    p=argparse.ArgumentParser(); p.add_argument('--quant',nargs='+',choices=MODELS); a=p.parse_args()
    try:
        quants=a.quant or choose()
        if not quants: return 0
        # Windows kernel lock releases automatically even when the process crashes.
        lock=ROOT/'runtime'/'fv_sdcpp'/'ideogram46.install.lock'; lock.parent.mkdir(parents=True,exist_ok=True)
        with lock.open('a+b') as f:
            if os.name=='nt':
                import msvcrt
                f.seek(0); f.write(b'0'); f.flush(); f.seek(0)
                try: msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
                except OSError: raise RuntimeError('Another Ideogram 4.6 installation is running')
            install(list(dict.fromkeys(quants)))
        return 0
    except Exception as e: log(f'[ERROR] {e}'); return 1
if __name__=='__main__': raise SystemExit(main())
