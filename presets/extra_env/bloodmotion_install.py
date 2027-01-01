"""FrameVision optional BloodMotion installer. Uses the FrameVision interpreter."""
import hashlib, logging, os, re, shutil, subprocess, sys, tempfile, urllib.request, zipfile
from pathlib import Path
from datetime import datetime

ROOT=Path(__file__).resolve().parents[2]
BIN=ROOT/'presets/bin'
ENGINE=BIN/'bloodmotion'
CHAT=ROOT/'helpers/llm_chat_tab.py'
SAVE=ROOT/'presets/setsave'
LOG=ROOT/'logs'
VERSION='0.5.0'
def chat_patch():
    if not CHAT.exists():return None,None
    old=CHAT.read_bytes()
    if b'FV_BLOODMOTION_BEGIN' not in old:return old,old
    pattern=rb'(?ms)^        # FV_BLOODMOTION_BEGIN\r?\n.*?^        # FV_BLOODMOTION_END\r?\n'
    if old.count(b'FV_BLOODMOTION_BEGIN')!=1 or old.count(b'FV_BLOODMOTION_END')!=1:
        raise RuntimeError('Unexpected integration markers. Chat was not changed.')
    new,count=re.subn(pattern,b'',old)
    if count!=1: raise RuntimeError('Unrecognized integration markers. Chat was not changed.')
    compile(new,str(CHAT),'exec')
    return old,new

def commit(old,new):
    if old==new: return
    backup=SAVE/'bloodmotion_backups'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    backup.mkdir(parents=True)
    (backup/CHAT.name).write_bytes(old)
    if CHAT.read_bytes()!=old: raise RuntimeError('Chat file changed during install. Close FrameVision and rerun.')
    tmp=CHAT.with_suffix('.bloodmotion.tmp')
    tmp.write_bytes(new)
    os.replace(tmp,CHAT)
    logging.info('Chat backup saved in %s',backup)

def run(exe,args,cwd):
    logging.info('%s %s',exe,' '.join(args))
    p=subprocess.run([str(exe)]+args,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=150)
    logging.info(p.stdout.decode('utf8','replace')[-3500:])
    if p.returncode: raise RuntimeError('BloodMotion failed with exit '+str(p.returncode))

def verify(exe,work):
    run(exe,['--version'],work)
    scene=work/'test';scene.mkdir(exist_ok=True)
    (scene/'index.html').write_text('<!doctype html><html><head><style>body{margin:0;background:#163858}#root{width:320px;height:180px;position:relative}</style></head><body><div id="root" data-composition-id="main" data-start="0" data-duration="1" data-width="320" data-height="180"></div></body></html>',encoding='utf8')
    result=work/'check.mp4'
    if result.exists(): result.unlink()
    run(exe,['render','test/','--quality','draft','-o',result.name],work)
    if result.stat().st_size<100 or b'ftyp' not in result.read_bytes()[:64]: raise ValueError('Draft MP4 verification failed')
    logging.info('Native test render passed.')

def install():
    old,new=chat_patch()
    if '--remove-button' in sys.argv:
        commit(old,new);logging.info('Removed the BloodMotion button. Projects and runtime retained.');return
    helper=ROOT/'helpers/bloodmotion.py'
    for source in (helper,helper.with_name('bloodmotion_model.py'),helper.with_name('production_tab.py')):
        compile(source.read_bytes(),str(source),'exec')
    if not (ROOT/'assets/skills/bloodmotion.md').is_file(): raise RuntimeError('Missing BloodMotion skill file.')
    for d in (BIN,SAVE,ROOT/'output/bloodmotion'): d.mkdir(exist_ok=True,parents=True)
    os.environ['PATH']=str(BIN)+os.pathsep+os.environ.get('PATH','')
    with tempfile.TemporaryDirectory(dir=BIN,prefix='fv-bm-') as tmp:
        work=Path(tmp)
        exe=ENGINE/'bloodmotion.exe'
        ok=False
        if exe.is_file():
            try: verify(exe,work);ok=True
            except Exception as e: logging.warning('Existing engine failed: %s',e)
        if not ok:
            name='bloodmotion-'+VERSION+'-windows-x86_64.zip'
            url='https://github.com/bikinmotion/bloodmotion/releases/download/v'+VERSION+'/'
            for fn in ['SHA256SUMS',name]:
                logging.info('Downloading %s',fn)
                with urllib.request.urlopen(url+fn,timeout=240) as r,(work/fn).open('wb') as f: shutil.copyfileobj(r,f)
            lines=(work/'SHA256SUMS').read_text().splitlines()
            expected=next((x.split()[0] for x in lines if len(x.split())==2 and x.split()[1].lstrip('*')==name),'')
            digest=hashlib.sha256()
            with (work/name).open('rb') as f:
                for chunk in iter(lambda:f.read(1048576),b''):digest.update(chunk)
            if digest.hexdigest()!=expected.lower(): raise ValueError('SHA-256 mismatch')
            logging.info('SHA-256 verified.')
            with zipfile.ZipFile(work/name) as z:z.extractall(work/'pkg')
            source=work/'pkg/bloodmotion'
            verify(source/'bloodmotion.exe',work)
            previous=BIN/('bloodmotion.backup-'+datetime.now().strftime('%Y%m%d%H%M%S%f'))
            if ENGINE.exists():ENGINE.rename(previous)
            try:source.rename(ENGINE)
            except Exception:
                if previous.exists():previous.rename(ENGINE)
                raise
    commit(old,new)
    logging.info('Ready. Restart FrameVision and open Production > BloodMotion.')
if __name__=='__main__':
    LOG.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',handlers=[logging.FileHandler(LOG/'bloodmotion_install.log',encoding='utf8'),logging.StreamHandler(sys.stdout)])
    try:install()
    except Exception:logging.exception('Installation failed');sys.exit(1)
