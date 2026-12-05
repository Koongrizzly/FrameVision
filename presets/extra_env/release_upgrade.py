"""One-time v2.6 installer migration. Runs before the GUI or worker starts."""
from pathlib import Path, PurePosixPath
from datetime import date
import ctypes, hashlib, json, os, re, shutil, stat, subprocess, sys, tempfile, urllib.request, zipfile

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / 'presets' / 'setsave'
FLAG = STATE / 'install_date.txt'
PENDING = STATE / 'v26_upgrade_pending.json'
CUTOFF = date(2026, 12, 5)
LOG = ROOT / 'logs' / 'release_upgrade.log'
API = 'https://api.github.com/repos/Koongrizzly/FrameVision'
SKIP = {'.git', '.github', '.venv', '.env', 'environments', 'models', 'output', 'logs', 'jobs', 'work', 'temp', 'bin', 'vendor', '__pycache__', 'accel_pkgs', '.fv26-update' }
EXACT = {'config.json', 'presets.json', 'presets/info/update_state.json', '.installed_gpu', '.installed_core', '.installed_cpu'}


def log(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open('a', encoding='utf-8') as f:
        f.write(f'{date.today().isoformat()} {msg}\n')


def message(text, flags=0x40):
    return ctypes.windll.user32.MessageBoxW(None, text, 'FrameVision v2.6', flags | 0x10000)


def atomic_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(value)
        os.replace(name, path)
    finally:
        if os.path.exists(name): os.unlink(name)


def installed():
    try: return date.fromisoformat(FLAG.read_text(encoding='utf-8').strip()) >= CUTOFF
    except (OSError, ValueError): return False


def skip(rel):
    p = rel.lower().split('/')
    if p[0] in SKIP or rel.lower() in EXACT or '__pycache__' in p: return True
    if p[0].startswith(('.installed', '.fv26-update-', '.fv26-recovery-')) or p[0].endswith('_venv'): return True
    if p[:2] in [['presets','setsave'], ['presets','bin']]: return True
    if p[0] == 'tools' and p[:2] != ['tools','vram_lab']: return True
    if p[:2] == ['presets','extra_env'] and len(p)>2 and p[2] in {'_miniforge','seedvr2_src','miniconda'}: return True
    return False


def safe_destination(rel):
    p = PurePosixPath(rel)
    if not p.parts or p.is_absolute() or any(x in ('.','..') or ':' in x or '\\' in x or x.endswith((' ','.')) or re.fullmatch(r'(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?', x) for x in p.parts):
        raise ValueError(f'Unsafe archive path: {rel}')
    dst = ROOT.joinpath(*p.parts)
    for item in [dst, *dst.parents]:
        if item == ROOT: break
        if item.exists() or item.is_symlink():
            info = item.lstat()
            if item.is_symlink() or getattr(info,'st_file_attributes',0) & getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',0):
                raise ValueError(f'Linked update destination: {item}')
    return dst


def request(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent':'FrameVision-v2.6-updater','Accept':'application/vnd.github+json'}), timeout=90)


def download(path):
    # Match the existing FrameVision updater: official default branch, pinned to one commit.
    with request(API) as r: branch = json.load(r)['default_branch']
    from urllib.parse import quote
    with request(API + '/commits/' + quote(branch, safe='')) as r: sha = json.load(r)['sha']
    if not re.fullmatch(r'[0-9a-f]{40}', sha): raise ValueError('Invalid GitHub commit SHA')
    log('Downloading official repository commit ' + sha)
    with request('https://codeload.github.com/Koongrizzly/FrameVision/zip/' + sha) as r, path.open('wb') as f:
        shutil.copyfileobj(r, f, 1024*1024)
    return sha


def apply_archive(path, work, sha):
    staged = work / 'staged'; backup = work / 'backup'
    staged.mkdir(); backup.mkdir()
    files = {}; seen = set()
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if info.is_dir(): continue
            parts = info.filename.split('/',1)
            if len(parts)!=2: raise ValueError('Invalid repository archive')
            rel = parts[1]
            if skip(rel): continue
            dst = safe_destination(rel)
            if rel.casefold() in seen or stat.S_ISLNK(info.external_attr >> 16): raise ValueError('Duplicate or linked archive entry: '+rel)
            seen.add(rel.casefold())
            src = staged / rel
            src.parent.mkdir(parents=True,exist_ok=True)
            with z.open(info) as inp, src.open('wb') as out: shutil.copyfileobj(inp,out)
            files[rel] = (src,dst)
    required = {'start.bat','install_menu.bat','framevision_run.py','presets/extra_env/release_upgrade.py'}
    if not required <= files.keys(): raise ValueError('The published repository does not yet contain the complete v2.6 migration.')
    installer = files['install_menu.bat'][0].read_bytes()
    if b'--full-upgrade' not in installer or b'install_date.txt' not in installer: raise ValueError('The published installer does not support the v2.6 migration yet.')
    # Snapshot all files before any replacement. Keep start.bat last.
    order = sorted(files, key=lambda x: (x=='start.bat',x))
    for rel in order:
        src,dst=files[rel]
        if dst.exists():
            b=backup/rel; b.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(dst,b)
    changed=[]
    try:
        for rel in order:
            src,dst=files[rel]; dst.parent.mkdir(parents=True,exist_ok=True)
            # Same-volume atomic replacement (staging directory is under ROOT).
            os.replace(src,dst); changed.append(rel)
        atomic_text(PENDING,json.dumps({'commit':sha,'version':'2.6'}))
    except BaseException:
        rollback_failed = False
        for rel in reversed(changed):
            src,dst=files[rel]; b=backup/rel
            try:
                if b.exists(): os.replace(b,dst)
                else: dst.unlink(missing_ok=True)
            except OSError as e:
                rollback_failed = True
                log('Rollback failed: '+str(e))
        if rollback_failed:
            recovery = ROOT / ('.fv26-recovery-' + work.name.rsplit('-', 1)[-1])
            shutil.copytree(backup, recovery, dirs_exist_ok=True)
            log('Remaining backups saved to '+str(recovery))
        raise
    log(f'Updated {len(changed)} shipped files; full install pending')


def active_processes():
    import psutil
    targets = {os.path.normcase(os.path.realpath(ROOT / x)) for x in ('framevision_run.py','framevision_worker.py','worker/framevision_worker.py','helpers/worker.py','scripts/framevision_worker.py')}
    for p in psutil.process_iter():
        try:
            args=p.cmdline()
            if any('install_menu.bat' in a.lower() for a in args) and os.path.normcase(os.path.realpath(p.cwd())) == os.path.normcase(os.path.realpath(ROOT)): return True
            for a in args[1:]:
                if os.path.basename(a).lower() not in ('framevision_run.py','framevision_worker.py','worker.py'): continue
                if os.path.normcase(os.path.realpath(a if os.path.isabs(a) else os.path.join(p.cwd(),a))) in targets: return True
        except (psutil.NoSuchProcess,psutil.AccessDenied,psutil.ZombieProcess): continue
    return False


def open_installer():
    subprocess.Popen([os.environ.get('COMSPEC','cmd.exe'),'/d','/c','install_menu.bat','--full-upgrade'],cwd=ROOT,creationflags=subprocess.CREATE_NEW_CONSOLE, close_fds=True)


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--stamp':
        atomic_text(FLAG,date.today().isoformat()+'\n'); PENDING.unlink(missing_ok=True); log('Full install date recorded'); return 0
    if installed() and not PENDING.exists(): return 0
    pending=PENDING.exists()
    prompt=('FrameVision v2.6 files are installed. Complete the full installation now?' if pending else 'FrameVision v2.6 was released, update now?\n\nThe latest app files will be downloaded and the full CUDA installation will run. Your settings, models and projects will be kept.')
    if message(prompt,0x24 | 0x100)!=6: return 0 if not pending else 20
    try:
        if active_processes():
            message('Close FrameVision and its worker for this installation first. Finish any running jobs before closing the worker, then start FrameVision again.',0x30); return 20
        if not pending:
            with tempfile.TemporaryDirectory(prefix='.fv26-update-',dir=ROOT) as td:
                work=Path(td); archive=work/'repo.zip'; sha=download(archive); apply_archive(archive,work,sha)
        open_installer()
        return 20
    except Exception as e:
        log('Upgrade failed: '+repr(e)); message('Update could not be completed. See logs/release_upgrade.log.\n\n'+str(e),0x10); return 20

def guarded_main():
    if len(sys.argv)>1 and sys.argv[1]=='--stamp': return main()
    if installed() and not PENDING.exists(): return 0
    # Prevent concurrent upgrade prompts/downloads in the same installation.
    kernel=ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateMutexW.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_wchar_p]
    kernel.CreateMutexW.restype=ctypes.c_void_p
    kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    name='Local\\FrameVision-v26-'+hashlib.sha256(os.path.normcase(str(ROOT)).encode()).hexdigest()
    handle=kernel.CreateMutexW(None,False,name)
    if not handle: raise ctypes.WinError(ctypes.get_last_error())
    already=ctypes.get_last_error()==183
    try: return 20 if already else main()
    finally: kernel.CloseHandle(handle)

if __name__=='__main__': sys.exit(guarded_main())
