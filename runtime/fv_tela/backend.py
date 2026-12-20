"""Native Tela adapter and installer; uses only the existing Python stdlib."""
import math, os, sys, json, pathlib, urllib.request, zipfile, shutil, tempfile, subprocess, re, secrets, datetime, time
from contextlib import contextmanager
ROOT = pathlib.Path(__file__).resolve().parents[2]
HOME = ROOT/'runtime/fv_tela'; ENGINE = ROOT/'models/tela'; BIN = ENGINE/'bin'; MODELS = ENGINE/'models'; SHARED_MODELS = ROOT/'models/minimax_h3'
# Pin FrameVision to the documented CLI release; update explicitly via installer.
INSTALL_VERSION = 'v0.5.20'
SETTINGS = ROOT/'presets/setsave/tela_settings.json'; OUTPUT = ROOT/'output/video/minimax'; LOGS = ROOT/'logs'
FILES = [('sfumato-ai/MiniMax-H3-INT4','dit/minimax-h3-fl2va-int4.safetensors','diffusion_models/minimax-h3-fl2va-int4.safetensors'),('sfumato-ai/MiniMax-H3-INT4','text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors','text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors'),('Comfy-Org/MiniMax-H3','vae/minimax_h3_video_vae_int8_convrot.safetensors','vae/minimax_h3_video_vae_int8_convrot.safetensors'),('Comfy-Org/MiniMax-H3','vae/minimax_h3_audio_vae_fp32.safetensors','vae/minimax_h3_audio_vae_fp32.safetensors')]
DEFAULT = dict(prompt='', width=832,height=480,frames=124,steps=25,seed=-1,cfg=1.0,shift='12/3',quant='w4a8',spark=True,window=141,overlap=39,budget='auto',audio='generate',checkpoint=str(MODELS/FILES[0][2]),first='',last='',lora='',lora_mode='auto',lora_strength=1.0,output=str(OUTPUT),folders={},ffmpeg_dir='',cache='off',crf=16)
REF_FILE=('sfumato-ai/MiniMax-H3-INT4','dit/minimax-h3-ref2va-int4.safetensors','diffusion_models/minimax-h3-ref2va-int4.safetensors')
DEFAULT.update(mode="Text2VA", ref_checkpoint=str(MODELS/REF_FILE[2]), references=[], ref_cache="off", ref_lora="", auto_quant=True, experimental_checkpoint=False)
DEFAULT.update(scheduler='Native', custom_knots='', spark_advanced=False, spark_topk=20.0, spark_warmup=20.0, spark_min_rows=12288, text_quant='auto', vae_encode='int8', vae_decode='int8')

def beta_cdf(x):
    # Symmetric Beta(0.6, 0.6). Substitute t=u**(1/0.6) to remove endpoint singularity.
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    if x > .5: return 1-beta_cdf(1-x)
    a=.6; end=x**a; n=512; h=end/n
    def f(u): return (1-u**(1/a))**(a-1)/a
    integral=h/3*(f(0)+f(end)+sum((4 if i%2 else 2)*f(i*h) for i in range(1,n)))
    return integral/math.exp(2*math.lgamma(a)-math.lgamma(2*a))

def beta_ppf(p):
    if p<=0: return 0.0
    if p>=1: return 1.0
    lo,hi=0.,1.
    for _ in range(36):
        mid=(lo+hi)/2
        if beta_cdf(mid)<p: lo=mid
        else: hi=mid
    return (lo+hi)/2

def schedule_knots(s):
    mode=s.get('scheduler','Native'); steps=int(s['steps'])
    if mode=='Native': return None
    if mode=='Custom':
        try: vals=[float(v.strip()) for v in s['custom_knots'].split(',')]
        except ValueError: raise ValueError('Custom knots must be comma-separated numbers.')
    elif mode in ('Simple','Beta'):
        shift=float(s['shift'].split('/')[0]); vals=[]
        # Comfy discrete-flow grid: 1000 entries, raw t=(index+1)/1000.
        for i in range(steps):
            idx=999-int(i*1000/steps) if mode=='Simple' else round(beta_ppf(1-i/steps)*999)
            t=(idx+1)/1000
            sigma=shift*t/(1+(shift-1)*t)
            if not vals or sigma<vals[-1]: vals.append(sigma)
        vals.append(0.)
    else: raise ValueError('Unknown scheduler.')
    if len(vals)<2 or vals[0]!=1 or vals[-1]!=0 or any(not math.isfinite(v) or not 0<=v<=1 for v in vals) or any(a<=b for a,b in zip(vals,vals[1:])):
        raise ValueError('Knots must strictly descend from 1 to 0.')
    if len(vals)!=steps+1: raise ValueError(f'Schedule has {len(vals)-1} steps; choose matching sampling steps.')
    return ','.join(f'{v:.10g}' for v in vals)

def load():
    try: return {**DEFAULT,**json.loads(SETTINGS.read_text(encoding='utf8'))}
    except (OSError,ValueError,TypeError): return DEFAULT.copy()
def save(s):
    SETTINGS.parent.mkdir(parents=True,exist_ok=True); p=SETTINGS.with_suffix('.tmp'); p.write_text(json.dumps(s,indent=2),encoding='utf8'); os.replace(p,SETTINGS)
def migrate_legacy():
    # Keep every existing file. Move the entire distribution including relative DLLs/assets.
    legacy = HOME/'bin'
    if legacy.is_dir():
        ENGINE.mkdir(parents=True, exist_ok=True)
        complete = bool(list(legacy.rglob('tela.exe')))
        target = BIN if complete and not BIN.exists() else ENGINE/('legacy-bin-'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        print('Migrating '+str(legacy)+' -> '+str(target),flush=True)
        shutil.move(str(legacy), str(target))
        marker=HOME/'version.txt'
        if marker.is_file():
            target_marker=ENGINE/'version.txt' if target==BIN and not (ENGINE/'version.txt').exists() else target/'legacy-version.txt'
            shutil.move(str(marker),str(target_marker))
    for legacy_name in ('bin.previous',):
        previous=HOME/legacy_name
        if previous.is_dir():
            ENGINE.mkdir(parents=True,exist_ok=True)
            shutil.move(str(previous),str(ENGINE/('legacy-'+legacy_name+'-'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))))
    if (HOME/'cache').is_dir():
        ENGINE.mkdir(parents=True,exist_ok=True)
        target=ENGINE/'cache'
        if target.exists(): target=ENGINE/('legacy-cache-'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        print('Migrating cache -> '+str(target),flush=True)
        shutil.move(str(HOME/'cache'),str(target))

@contextmanager
def installation_lock():
    # OS releases the lock even after a crash. Never stage a second install concurrently.
    ENGINE.mkdir(parents=True,exist_ok=True)
    with (ENGINE/'.install.lock').open('a+b') as f:
        f.seek(0,2)
        if f.tell()==0: f.write(b'0'); f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            try: msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as exc: raise RuntimeError('Another Tela install is running.') from exc
            try: yield
            finally:
                f.seek(0); msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError as exc: raise RuntimeError('Another Tela install is running.') from exc
            try: yield
            finally: fcntl.flock(f,fcntl.LOCK_UN)

def exe():
    p=next(iter(BIN.rglob('tela.exe')),None)
    if not p: raise FileNotFoundError('Install Tela first.')
    return p
def env(settings=None):
    s=load() if settings is None else settings
    e=os.environ.copy()
    paths=[]
    selected=s.get('ffmpeg_dir','').strip()
    if selected:
        folder=pathlib.Path(selected)
        candidates=[folder,folder/'bin']
        match=next((p for p in candidates if all((p/n).is_file() for n in ('ffmpeg.exe','ffprobe.exe'))),None)
        if match is None: raise ValueError('Selected FFmpeg folder must contain ffmpeg.exe and ffprobe.exe (or a bin subfolder).')
        paths.append(str(match.resolve()))
    paths.extend([str(ROOT/'presets/bin'),str(ROOT/'presets/bin/ffmpeg/bin'),str(BIN)])
    try: paths.insert(0,str(exe().parent))
    except FileNotFoundError: pass
    for name in ('ffmpeg.exe','ffprobe.exe'):
        paths.extend(str(p.parent) for p in (ROOT/'presets/bin').rglob(name))
    inherited=[x for x in e.get('PATH','').split(os.pathsep) if x and not any(t in x.replace('\\','/').lower() for t in ('/environments/','/miniconda','/anaconda','/conda/'))]
    e.update(TELA_MODELS=str(MODELS),COMFYUI_MODELS='off',TELA_CACHE=str(ENGINE/'cache'),TELA_OUTPUT_DIR=str(OUTPUT),NO_COLOR='1',TELA_OVERWRITE='0',PATH=os.pathsep.join(list(dict.fromkeys(paths+inherited))))
    return e
def request(url): return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'FrameVision-Tela/1','Accept':'application/json' if 'api.github.com' in url else '*/*'}),timeout=60)
def download(url,p):
    p.parent.mkdir(parents=True,exist_ok=True); part=p.with_name(p.name+'.part'); aria=shutil.which('aria2c',path=env({})['PATH'])
    if aria:
        subprocess.run([aria,'--continue=true','--auto-file-renaming=false','--allow-overwrite=true','--max-connection-per-server=4','--split=4','--file-allocation=none','--dir='+str(p.parent),'--out='+part.name,url],check=True)
    else:
        with request(url) as r,part.open('wb') as f:
            total=int(r.headers.get('Content-Length') or 0); count=0; last=0.0
            while True:
                block=r.read(1024*1024)
                if not block: break
                f.write(block); count+=len(block)
                if time.monotonic()-last>=2:
                    print(f'Download {p.name}: {count/1048576:.0f} MiB' + (f' / {total/1048576:.0f} MiB ({count/total:.0%})' if total else ''),flush=True); last=time.monotonic()
            if total and count!=total: raise RuntimeError('Incomplete download: '+p.name)
    os.replace(part,p)
def valid_model(p):
    try:
        with p.open('rb') as f:
            n=int.from_bytes(f.read(8),'little'); assert 0<n<100_000_000; h=json.loads(f.read(n)); end=max(v['data_offsets'][1] for k,v in h.items() if k!='__metadata__'); return p.stat().st_size>=8+n+end
    except (OSError,ValueError,KeyError,TypeError,AssertionError): return False
def install(models=True, run_doctor=True, latest=False):
    ENGINE.mkdir(parents=True,exist_ok=True); LOGS.mkdir(exist_ok=True)
    migrate_legacy()
    url='https://api.github.com/repos/sfumato-ai/tela/releases/'+('latest' if latest else 'tags/'+INSTALL_VERSION)
    with request(url) as r: release=json.load(r)
    asset=next((a for name in ('tela-windows-x86_64-cu128.zip','tela-windows-x86_64.zip') for a in release['assets'] if a['name']==name),None)
    if not asset: raise RuntimeError('No supported Windows CUDA 12.8 archive in selected release.')
    tag=release['tag_name']; marker=ENGINE/'version.txt'
    if not (marker.exists() and marker.read_text().strip()==tag and list(BIN.rglob('tela.exe'))):
        # Do not replace the executable used by a queued/running Tela job.
        for state in ('pending','running'):
            for jp in (ROOT/'jobs'/state).glob('*.json'):
                try: job=json.loads(jp.read_text(encoding='utf8')); a=job.get('args') or {}
                except (OSError,ValueError,TypeError): continue
                if a.get('native_tela') or a.get('engine')=='minimax_h3_tela':
                    raise RuntimeError('Finish or cancel queued Tela jobs before updating the engine.')
        print('Downloading Tela '+tag+' ('+asset['name']+') to '+str(ENGINE),flush=True)
        with tempfile.TemporaryDirectory(dir=ENGINE) as t:
            t=pathlib.Path(t); archive=t/'tela.zip'; download(asset['browser_download_url'],archive)
            if archive.stat().st_size!=asset['size']: raise RuntimeError('Release archive size mismatch')
            import hashlib
            digest=asset.get('digest') or ''
            if digest.startswith('sha256:'):
                with archive.open('rb') as f:
                    h=hashlib.sha256()
                    for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
                    if h.hexdigest()!=digest[7:]: raise RuntimeError('Release checksum mismatch')
            stage=t/'stage'; stage.mkdir()
            with zipfile.ZipFile(archive) as z:
                for n in z.namelist():
                    if not (stage/n).resolve().is_relative_to(stage.resolve()): raise RuntimeError('Unsafe archive path')
                z.extractall(stage)
            if not list(stage.rglob('tela.exe')): raise RuntimeError('Archive contains no tela.exe')
            old=ENGINE/'bin.previous'
            if old.exists(): shutil.rmtree(old)
            if BIN.exists(): BIN.rename(old)
            try: stage.rename(BIN)
            except Exception:
                if old.exists(): old.rename(BIN)
                raise
            marker.write_text(tag)
    if models:
        for repo,remote,local in needed_models('Text2VA',native_checkpoint('Text2VA'),native_text()):
            p=MODELS/local
            # Reuse case-insensitive existing names on Windows; never overwrite existing invalid weights silently.
            if valid_model(p): print('Reusing',p,flush=True); continue
            if p.exists(): raise RuntimeError(f'Existing incomplete or invalid model: {p}. Move it aside before retrying.')
            print('Downloading',local,flush=True); download('https://huggingface.co/'+repo+'/resolve/main/'+remote,p)
            if not valid_model(p): raise RuntimeError(f'Invalid safetensors: {p}')
    print('Installed',tag,flush=True)
    if run_doctor: subprocess.run([str(exe()),'doctor'],cwd=exe().parent,env=env({}),check=True)
def install_ref():
    repo,remote,local=REF_FILE
    p=MODELS/local
    if ensure_local_model(local): print('Already installed:',p,flush=True); return
    if p.exists(): raise RuntimeError('Invalid existing model; move it aside: '+str(p))
    download('https://huggingface.co/'+repo+'/resolve/main/'+remote,p)
    if not valid_model(p): raise RuntimeError('Invalid downloaded model: '+str(p))
    print('Ref2VA installed:',p,flush=True)

# Filename hints are not a guarantee of native loader compatibility.
# Only published native/INT8 baselines are marked documented.
def checkpoint_info(path):
    n=pathlib.Path(path).name.lower()
    if n=='minimaxh3_hybrid_sparseref15_prunedpartialint8v10.safetensors':
        return 'int8', 'FrameVision-tested Hybrid INT8', True
    if n in ('minimax-h3-fl2va-int4.safetensors','minimax-h3-ref2va-int4.safetensors'):
        return 'w4a8', 'Documented Sfumato INT4', True
    if n in ('minimax_h3_fl2va_pruned_int8_convrot.safetensors','minimax_h3_ref2va_pruned_int8_convrot.safetensors','minimax-h3_singularity_ref2va_pruned_v1.3_int8.safetensors'):
        return 'int8', 'Documented INT8 baseline', True
    if 'hybrid' in n or ('w4a8' in n and 'int8' in n):
        return 'int8', 'Experimental mixed INT4/INT8 layout', False
    if 'nvfp4' in n: return 'nvfp4', 'Blackwell only', False
    if any(x in n for x in ('w4a8','w4a4','int4')):
        return 'w4a8', 'Experimental 4-bit checkpoint layout', False
    if 'int8' in n or 'w8a8' in n:
        return 'int8', 'Experimental INT8 checkpoint layout', False
    if 'bf16' in n or 'fp16' in n:
        return 'bf16', 'Experimental floating-point checkpoint', False
    return None, 'Unknown checkpoint format', False

def checkpoint_quant(s, path):
    hint, label, documented = checkpoint_info(path)
    q = hint if s.get('auto_quant', True) and hint else s['quant']
    if q not in ('w4a8','w4a4','int8','bf16','nvfp4','nvfp4a8'):
        raise ValueError('Select a supported DiT quantization.')
    if not documented and not s.get('experimental_checkpoint',False):
        raise ValueError(label + '. Enable Allow experimental checkpoints to test this file; native compatibility is not guaranteed.')
    return q

def checkpoint_candidates(folders):
    found = {}
    for folder in folders:
        p = pathlib.Path(folder)
        if not p.is_dir(): continue
        for f in p.glob('*.safetensors'):
            n=f.name.lower()
            if any(x in n for x in ('lora','vae','encoder','image','adapter')): continue
            if not any(x in n for x in ('minimax','fl2va','ref2va','h3')): continue
            found[str(f.resolve()).casefold()] = f.resolve()
    return sorted(found.values(),key=lambda p:(p.name.lower(),str(p).lower()))

def command(s):
    s={**DEFAULT,**s}
    mode=s['mode']
    mods=[str(pathlib.Path(p).resolve()) for p in s.get('refmods', [])]
    if mods and mode!='Ref2VA':
        raise ValueError('RefMods require a Ref2VA checkpoint.')
    for path in mods:
        if pathlib.Path(path).suffix.lower()!='.safetensors' or not pathlib.Path(path).is_file():
            raise ValueError('Missing or invalid RefMod: '+path)
    if mode=='Ref2VA':
        s['checkpoint']=s['ref_checkpoint']; s['lora']=s['ref_lora']; s['first']=s['last']=''
        if not s['references'] and not mods: raise ValueError('Add at least one reference or RefMod.')
        for path in s['references']:
            if not pathlib.Path(path).is_file(): raise ValueError('Missing reference: '+path)
    elif mode=='Text2VA': s['first']=s['last']=''
    elif mode=='FL2VA':
        if not (s['first'] or s['last']): raise ValueError('Select a first or last frame.')
    else: raise ValueError('Unknown generation mode.')

    if not s['prompt'].strip(): raise ValueError('Enter a prompt.')
    if any(int(s[k])%32 for k in ('width','height')): raise ValueError('Dimensions must be multiples of 32.')
    if s['window'] and not 0<=s['overlap']<s['window']: raise ValueError('Overlap must be smaller than window.')
    for k in ('checkpoint','first','last','lora'):
        if s[k] and not pathlib.Path(s[k]).is_file(): raise ValueError('Missing '+k+': '+s[k])
    if not s['checkpoint']: raise ValueError('Select a checkpoint.')
    cp=pathlib.Path(s['checkpoint']).resolve()
    if not valid_model(cp): raise ValueError('Invalid or incomplete safetensors checkpoint: '+str(cp))
    n=cp.name.lower()
    if ('ref2va' in n and mode!='Ref2VA') or ('fl2va' in n and mode=='Ref2VA') or 'h3-image' in n or 'h3_image' in n:
        raise ValueError('Checkpoint does not match the selected video generation mode: '+cp.name)
    s['checkpoint']=str(cp)
    s['quant']=checkpoint_quant(s,cp)
    text=s['text_quant']; enc=s['vae_encode']; dec=s['vae_decode']
    if text not in ('auto','w4a8','int8','int4','nvfp4a8') or enc not in ('int8','fp16') or dec not in ('int8','int8:bf16','int4'): raise ValueError('Invalid codec precision.')
    names={'w4a8':'qwen3vl_32b_minimax_h3_int4.safetensors','int4':'qwen3vl_32b_minimax_h3_int4.safetensors','int8':'qwen3vl_32b_minimax_h3_int8_convrot.safetensors','nvfp4a8':'qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors'}
    if text=='auto':
        if not any((MODELS/'text_encoders'/n).is_file() for n in names.values()): raise ValueError('No supported text encoder in '+str(MODELS/'text_encoders'))
    elif not (MODELS/'text_encoders'/names[text]).is_file(): raise ValueError('Missing selected text encoder: '+str(MODELS/'text_encoders'/names[text]))
    for _,_,local in FILES[2:]:
        if not (MODELS/local).is_file(): raise ValueError('Missing required model: '+local)
    try: v,aud=map(float,s['shift'].split('/')); assert all(math.isfinite(x) and x>0 for x in (v,aud))
    except (ValueError,AssertionError): raise ValueError('Shift must be positive video/audio values, e.g. 12/3.')
    knots=schedule_knots(s)
    seed=secrets.randbelow(2**31) if int(s['seed'])<0 else int(s['seed']); folder=pathlib.Path(s['output']); folder.mkdir(parents=True,exist_ok=True)
    word=re.sub(r'[^a-zA-Z0-9_-]','',s['prompt'].split()[0])[:40] or 'video'; stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out=pathlib.Path(s['output_file']) if s.get('output_file') else folder/f'minimaxh3_{word}_{seed}_{stamp}_.mp4'
    a=[str(exe()),'render','--checkpoint',s['checkpoint'],'--models',str(MODELS),'--quant','dit='+s['quant'],'--quant','vae-video-dec='+dec,'--quant','vae-video-enc='+enc,'--quant','text='+text,'--size',f"{s['width']}x{s['height']}",'--frames',str(s['frames']),'--steps',str(s['steps']),'--sampler',s.get('sampler','euler'),'--cfg',str(s['cfg']),'--shift',s['shift'],'--seed',str(seed),'--spark','on' if s['spark'] else 'off','--audio',s['audio'],'--vram-budget',s['budget'],'--step-cache',s['cache'],'--crf',str(s['crf']),'--preview','off','--lora','none','--prompt',s['prompt'],'-o',str(out)]
    if knots:
        i=a.index('--steps'); del a[i:i+2]; a+=['--knots',knots]
    if s['spark'] and s['spark_advanced']:
        top=float(s['spark_topk']); warm=float(s['spark_warmup']); rows=int(s['spark_min_rows'])
        if not 0<top<=100 or not 0<=warm<=100 or rows<1: raise ValueError('Invalid Spark tuning.')
        a+=['--spark-topk',str(top/100),'--spark-warmup',str(warm/100),'--spark-min-rows',str(rows)]
    if s['lora']:
        lora_mode=s.get('lora_mode','auto').lower()
        if lora_mode not in ('auto','branch','fold'): raise ValueError('Invalid LoRA application mode.')
        # Auto deliberately uses the non-destructive branch path, even for unknown checkpoints.
        if lora_mode=='auto': lora_mode='branch'
        if lora_mode=='fold' and any(t in pathlib.Path(s['checkpoint']).name.lower() for t in ('int4','w4a4','w4a8','nvfp4')):
            raise ValueError('Fold is incompatible with pre-quantized 4-bit checkpoints. Select Auto or Branch.')
        strength=float(s.get('lora_strength',1.0))
        if not -2.0<=strength<=2.0: raise ValueError('LoRA strength must be between -2 and 2.')
        a+=['--lora',f"{s['lora']}:{strength:g}:{lora_mode}"]
    for path,strength in s.get('extra_loras',[]):
        if not pathlib.Path(path).is_file() or not -2<=float(strength)<=2: raise ValueError('Invalid additional LoRA: '+str(path))
        a+=['--lora',f'{path}:{float(strength):g}:branch']
    if s['window'] and s['frames']>s['window']: a+=['--window-frames',str(s['window']),'--window-overlap',str(s['overlap']),'--window-blend','auto']
    for k in ('first','last'):
        if s[k]: a+=['--'+k+'-frame',s[k]]
    if mode=="Ref2VA":
        sizes=s.get("reference_sizes",{})
        for path in s["references"]: a.extend(["--ref",path+(":"+sizes[path] if path in sizes else "")])
        for path in mods: a.extend(["--refmod",path])
        a.extend(["--ref-cache",s["ref_cache"]])
    if mode == "Ref2VA" and (a.count("--ref") != len(s["references"]) or a.count("--refmod") != len(mods)):
        raise RuntimeError("Ref2VA command is missing references or RefMods; render blocked.")
    return a,out,seed
def ensure_local_model(local):
    """Reuse a canonical model or hardlink an identically named existing file.
    Never copy large models and never replace a user's existing invalid file.
    Normalized dash/underscore aliasing is restricted to the known audio VAE.
    """
    dest=MODELS/local
    if valid_model(dest): return True
    if dest.exists(): return False
    n=dest.name.casefold()
    audio=n=='minimax_h3_audio_vae_fp32.safetensors'
    # Prefer the dedicated Tela tree, including earlier layouts. Shared files
    # are read-only sources for hardlinks, never installation destinations.
    folders=[]
    for base in (MODELS, ENGINE, ENGINE/'minimax_h3', MODELS/'minimax_h3', SHARED_MODELS):
        folders.extend([base, *(base/sub for sub in ('vae','video_vae','audio_vae','text_encoders','diffusion_models','dit'))])
    folders=list(dict.fromkeys(folders))
    for folder in folders:
        if not folder.is_dir(): continue
        for candidate in folder.glob('*.safetensors'):
            cn=candidate.name.casefold()
            if cn!=n and not (audio and cn.replace('-','_')==n): continue
            if candidate==dest or not valid_model(candidate): continue
            try:
                dest.parent.mkdir(parents=True,exist_ok=True)
                os.link(candidate,dest)
                print('Reusing existing model without copying: '+str(candidate),flush=True)
                return True
            except OSError:
                if valid_model(dest): return True
    return False

def native_checkpoint(mode):
    names = (REF_FILE[2], 'diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors', 'diffusion_models/minimax-h3_singularity_ref2va_pruned_v1.3_int8.safetensors') if mode=='Ref2VA' else (FILES[0][2], 'diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors')
    return next((str(MODELS/n) for n in names if ensure_local_model(n)), str(MODELS/names[0]))

def native_text():
    for q,name in [('w4a8',FILES[1][2]),('int8','text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors')]:
        if ensure_local_model(name): return q
    return 'w4a8'

def needed_models(mode, checkpoint, text='auto'):
    items=list(FILES[2:])
    if text=='auto': text=native_text()
    if text=='int8': items.append(('Comfy-Org/MiniMax-H3','text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors','text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors'))
    else: items.append(FILES[1])
    cp=pathlib.Path(checkpoint)
    if not valid_model(cp):
        default=REF_FILE if mode=='Ref2VA' else FILES[0]
        if cp.resolve()!= (MODELS/default[2]).resolve(): raise ValueError('Selected checkpoint is missing or incomplete: '+str(cp))
        items.append(default)
    return [item for item in items if not ensure_local_model(item[2])]

def prepare(mode, checkpoint, text='auto'):
    migrate_legacy()
    try: exe()
    except FileNotFoundError: install(False,run_doctor=False)
    for repo,remote,local in needed_models(mode,checkpoint,text):
        p=MODELS/local
        if p.exists(): raise RuntimeError('Existing invalid model; move it aside: '+str(p))
        print('Downloading '+local,flush=True)
        download('https://huggingface.co/'+repo+'/resolve/main/'+remote,p)
        if not valid_model(p): raise RuntimeError('Invalid downloaded model: '+str(p))
    subprocess.run([str(exe()),'doctor'],cwd=exe().parent,env=env({}),check=True)
    print('Tela ready.',flush=True)

def logged_install(args):
    LOGS.mkdir(parents=True,exist_ok=True)
    log=LOGS/('tela_install_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.log')
    print('Installation log: '+str(log),flush=True)
    with log.open('w',encoding='utf8') as f:
        proc=subprocess.Popen([sys.executable,'-u',str(__file__),*args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace')
        try:
            for line in proc.stdout:
                f.write(line); f.flush()
                try: print(line,end='',flush=True)
                except UnicodeEncodeError: print(line.encode('ascii','replace').decode(),end='',flush=True)
            return proc.wait()
        except KeyboardInterrupt:
            if os.name=='nt': subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            else: proc.terminate()
            return 130

def ensure_shared_engine():
    # Model installs reuse an existing engine without querying GitHub or replacing it.
    try:
        executable = exe()
    except FileNotFoundError:
        install(models=False, run_doctor=False)
        executable = exe()
    else:
        print('Reusing Tela engine:', executable, flush=True)
    subprocess.run([str(executable), 'doctor'], cwd=executable.parent, env=env({}), check=True)


def install_minimax_models():
    ensure_shared_engine()
    for repo, remote, local in needed_models('Text2VA', native_checkpoint('Text2VA'), native_text()):
        install_model_file(repo, remote, MODELS/local)


def install_model_file(repo, remote, target):
    if valid_model(target):
        print('Reusing', target, flush=True)
        return
    if target.exists():
        raise RuntimeError('Existing incomplete or invalid model; move it aside: '+str(target))
    print('Downloading', target.name, flush=True)
    download('https://huggingface.co/'+repo+'/resolve/main/'+remote, target)
    if not valid_model(target):
        raise RuntimeError('Invalid downloaded model: '+str(target))


def install_seedvr2_int8():
    ensure_shared_engine()
    folder = ROOT/'models/seedvr2'
    install_model_file('Comfy-Org/SeedVR2', 'diffusion_models/seedvr2_7b_int8_convrot.safetensors', folder/'seedvr2_7b_int8_convrot.safetensors')
    install_model_file('numz/SeedVR2_comfyUI', 'ema_vae_fp16.safetensors', folder/'ema_vae_fp16.safetensors')
    print('SeedVR2 Tela 7B INT8 ready.', flush=True)


if __name__=='__main__':
    if '--install-log' in sys.argv:
        sys.exit(logged_install([x for x in sys.argv[1:] if x!='--install-log']))
    try:
        with installation_lock():
            migrate_legacy()
            if '--prepare' in sys.argv:
                i=sys.argv.index('--prepare'); prepare(*sys.argv[i+1:i+4])
            elif '--seedvr2-int8' in sys.argv: install_seedvr2_int8()
            elif '--minimax-models' in sys.argv: install_minimax_models()
            elif '--ref-only' in sys.argv: install_ref()
            else: install('--runtime-only' not in sys.argv,latest='--latest' in sys.argv)
    except Exception as e: print('ERROR:',e,flush=True); sys.exit(1)

# Standalone SeedVR2; do not invoke MiniMax model preparation or download weights.
def seedvr2_command(input_path, output_path, *, model=0, quant='int8', scale=2,
                    color='lab', batch=0, overlap=2, tile=0, tile_overlap=64,
                    budget='auto', noise=1., seed=-1):
    if not input_path or not output_path:
        raise ValueError('Select an input and output file.')
    src=pathlib.Path(input_path).resolve(); dst=pathlib.Path(output_path).resolve()
    if not src.is_file(): raise ValueError('Input file missing: '+str(src))
    if src==dst: raise ValueError('Input and output must be different files.')
    images={'.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff'}
    videos={'.mp4','.mov','.mkv','.avi','.webm','.m4v'}
    if src.suffix.lower() not in images|videos: raise ValueError('Unsupported input format.')
    if dst.suffix.lower()!=('.png' if src.suffix.lower() in images else '.mp4'):
        raise ValueError('Tela SeedVR2 outputs PNG images or MP4 videos. Choose the appropriate output filename.')
    names=('seedvr2_7b_int8_convrot.safetensors','seedvr2_7b_fp16.safetensors','seedvr2_ema_3b_bf16.safetensors')
    folder=ROOT/'models/seedvr2'
    cp=folder/names[model]; vae=folder/'ema_vae_fp16.safetensors'
    for p in (cp,vae):
        if not valid_model(p): raise ValueError('Missing or incomplete SeedVR2 checkpoint: '+str(p))
    if model==0 and quant!='int8': raise ValueError('Select INT8 for the prequantized ConvRot checkpoint.')
    if quant not in ('int8','bf16') or color not in ('lab','wavelet','adain','off'): raise ValueError('Invalid quantization or color mode.')
    if scale not in (1,2,3,4) or (batch and (batch-1)%4): raise ValueError('Invalid scale or temporal batch.')
    if tile and tile_overlap>=tile: raise ValueError('Tile overlap must be smaller than tile size.')
    if batch and batch>1 and overlap>=batch: raise ValueError('Temporal overlap must be smaller than batch size.')
    seed=secrets.randbelow(2**31) if seed<0 else seed
    # Paths relative to the explicit FrameVision-root working directory avoid Windows drive-colon ambiguity.
    spec=f'./{cp.relative_to(ROOT).as_posix()}:x{scale}:vae=./{vae.relative_to(ROOT).as_posix()}:quant={quant}:color-fix={color}:batch={batch}:overlap={overlap}:tile={tile}:tile-overlap={tile_overlap}:noise={noise:g}:seed={seed}'
    args=['render','-i',str(src),'--upscaler',spec,'-o',str(dst)]
    if budget!='auto': args.extend(['--vram-budget',budget])
    return str(exe()),args
