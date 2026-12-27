"""Shared queue metrics. Importing this module never starts the worker."""
import re, os, json, shutil, subprocess, sqlite3, hashlib, time
from pathlib import Path
from contextlib import closing
from statistics import median
try:
    from PIL import Image
except ImportError:
    Image = None
if __package__:
    from . import queue_system as qs
else:
    import queue_system as qs
BASE = Path(__file__).resolve().parents[1]
def _worker_app_root():
    return BASE
IMAGE_EXTS = {".png",".jpg",".jpeg",".bmp",".webp",".tif",".tiff",".gif"}
VIDEO_EXTS = {".mp4",".mov",".mkv",".avi",".webm",".m4v"}
def _queue_output_video_metadata(path):
    """Bounded header-only probe, once per reported successful video output."""
    try:
        exe = getattr(_queue_output_video_metadata, 'exe', None)
        if not exe:
            name = 'ffprobe.exe' if os.name == 'nt' else 'ffprobe'
            exe = next((str(x) for x in (_worker_app_root()/'presets'/'bin'/name, _worker_app_root()/'bin'/name) if x.is_file()), None) or shutil.which(name)
            if not exe: return {}
            _queue_output_video_metadata.exe = exe
        raw = subprocess.check_output([exe, '-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames,avg_frame_rate,duration:format=duration','-of','json',str(path)], stderr=subprocess.DEVNULL, timeout=5, creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        obj = json.loads(raw); streams = obj.get('streams') or []
        if not streams: return {}
        v = streams[0]
        def positive(x):
            try:
                n = float(x); return n if 0 < n < 1e9 else 0
            except (TypeError,ValueError,OverflowError): return 0
        fps = 0
        try:
            n, den = str(v.get('avg_frame_rate')).split('/'); fps = positive(float(n)/float(den))
        except (ValueError,ZeroDivisionError,TypeError): pass
        duration = positive(v.get('duration')) or positive((obj.get('format') or {}).get('duration'))
        frames = int(positive(v.get('nb_frames')))
        return {'fps':fps,'duration':duration,'frames':frames,'estimated_frames':round(duration*fps) if not frames and duration and fps else 0,'width':int(positive(v.get('width'))),'height':int(positive(v.get('height')))}
    except (OSError,ValueError,TypeError,subprocess.SubprocessError): return {}


def _queue_reported_outputs(job):
    """Resolve explicit output paths only, never scan output directories."""
    a = job.get('args') or {}
    def paths(value):
        if isinstance(value, (list, tuple)):
            for v in value: yield from paths(v)
        elif isinstance(value, dict):
            for k in ('path','file','filename','output','out_path','output_path'):
                if k in value: yield from paths(value[k])
        elif isinstance(value, (str, Path)) and str(value).strip():
            yield str(value).strip().strip('"')
    def resolve(values):
        found = {}
        for value in values:
            for raw in paths(value):
                try:
                    p = Path(raw)
                    if p.suffix.lower() not in VIDEO_EXTS | IMAGE_EXTS | {'.wav','.mp3','.flac','.ogg','.m4a','.opus'}: continue
                    candidates = [p] if p.is_absolute() else [Path(a.get('cwd') or job.get('cwd') or BASE)/p, BASE/p]
                    if not p.is_absolute() and p.name == str(p):
                        for root in (job.get('out_dir'), a.get('out_dir')):
                            if root: candidates.append(Path(root)/p)
                    for candidate in candidates:
                        if candidate.is_file():
                            candidate = candidate.resolve()
                            found[os.path.normcase(str(candidate))] = str(candidate)
                            break
                except (OSError, ValueError, TypeError): continue
        return list(found.values())
    reported = [job.get(k) for k in ('files','produced','output','output_path','out_path','output_file')]
    intended = [a.get(k) for k in ('outfile','out_file','output_path','output_file','output','out_path','save_path')]
    existing = resolve(reported)
    if existing: return existing
    return resolve(intended)


def _queue_audio_duration(path):
    try:
        if Path(path).suffix.lower() == '.wav':
            import wave
            try:
                with wave.open(str(path), 'rb') as f: return f.getnframes()/f.getframerate()
            except (wave.Error, EOFError): pass
        name = 'ffprobe.exe' if os.name == 'nt' else 'ffprobe'
        exe = next((str(x) for x in (_worker_app_root()/'presets'/'bin'/name, _worker_app_root()/'bin'/name) if x.is_file()), None) or shutil.which(name)
        if not exe: return 0
        raw = subprocess.check_output([exe,'-v','error','-select_streams','a:0','-show_entries','stream=duration:format=duration','-of','json',str(path)], stderr=subprocess.DEVNULL, timeout=5, creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        obj = json.loads(raw); streams = obj.get('streams') or []
        if not streams: return 0
        for value in (streams[0].get('duration'), (obj.get('format') or {}).get('duration')):
            try:
                n = float(value)
                if 0 < n < 1e9: return n
            except (ValueError,TypeError): pass
    except Exception: pass
    return 0


def _queue_image_pixel_metadata(job):
    """Read image headers once, before committing the terminal manifest."""
    try:
        queue_image_request = qs.queue_image_request
        family, requested, _ = queue_image_request(job)
        if not family: return
        paths = [x for x in _queue_reported_outputs(job) if Path(x).suffix.lower() in IMAGE_EXTS]
        pixels = known = 0
        for path in paths:
            try:
                if Image is None: continue
                with Image.open(path) as im:
                    w,h = im.size
                if w>0 and h>0:
                    pixels += w*h
                    known += 1
            except Exception: continue
        job['image_pixel_stats'] = {'pixels':pixels,'count':len(paths),'known':known,'complete':bool(paths and known == len(paths) and (not requested or requested == len(paths)))}
    except Exception as exc:
        print('[worker] image pixel metadata skipped:', exc)


_VIDEO_FIELDS = ('video_frames','video_frames_known','video_seconds','video_duration_known',
                 'output_videos','output_frames','estimated_output_frames','output_frames_known',
                 'output_frames_estimated','output_seconds','output_duration_known')


def _video_family(job):
    a = job.get('args') or {}
    kind = str(job.get('type') or '').strip().lower()
    engine = str(a.get('engine') or '').strip().lower()
    if a.get('music_assembly'): return 'Music Clip assembly'
    if a.get('minimax_taomate'): return 'MiniMax H3'
    for key in (kind, engine):
        if key in ('minimax_h3_generate','minimax_h3'): return 'MiniMax H3'
        if key.startswith('ltx23'): return 'LTX 2.3'
        if key.startswith('ltx25'): return 'LTX 2.5'
        if key.startswith('wan22'): return 'Wan 2.2 Turbo' if 'turbo' in key else 'Wan 2.2'
        if key in ('wan21_hiar','hiar','hiar_generate'): return 'Wan 2.1 HiAR'
    model = a.get('model_label') or a.get('model') or job.get('model')
    # Avoid classifying a job by a source filename or words in a prompt.
    tags = [kind,engine,model,job.get('label'),a.get('label')]
    cmd = a.get('cmd') or a.get('ffmpeg_cmd') or job.get('cmd')
    if isinstance(cmd,(list,tuple)):
        tags.extend(x for x in cmd if str(x).lower().endswith(('.py','.exe','.safetensors')))
    for tag in tags:
        key = str(tag or '').lower().replace('_','').replace('-','').replace(' ','')
        for token, name in (('seedvr2','SeedVR2'),('relayvsr','RelayVSR'),('taomate','TaoMate RefVSR'),
                            ('hypir','HYPIR'),('rife','RIFE')):
            if token in key: return name
    if isinstance(model,str) and model.strip():
        return model.strip().replace(chr(92),'/').split('/')[-1] or 'Video processing'
    return (engine or kind or 'video processing').replace('_',' ').capitalize()


def _video_profile(job, family):
    """Use generation settings only. Never infer precision from encoders or VAEs."""
    a = job.get('args') or {}
    cmd = a.get('cmd') or a.get('ffmpeg_cmd') or []
    cmd = list(map(str,cmd)) if isinstance(cmd,(tuple,list)) else []
    tao = bool(a.get('minimax_taomate'))
    shot = '--queue-tela-shot' in cmd
    if tao or shot:
        # These wrappers keep the original Tela command in a small JSON spec.
        try:
            path = Path(cmd[cmd.index('--queue-tela-shot')+1] if shot else cmd[-1])
            if not path.is_absolute(): path = Path(a.get('cwd') or BASE)/path
            if path.suffix.lower()=='.json' and path.is_file() and path.stat().st_size <= 2097152:
                native = json.loads(path.read_text(encoding='utf-8-sig')).get('command')
                if isinstance(native,list): cmd = list(map(str,native))
        except (IndexError, ValueError, OSError, AttributeError):
            pass
    flags = {}
    dit = ''
    for i,token in enumerate(cmd):
        if not token.startswith('--'): continue
        key,sep,value = token.partition('=')
        if not sep: value = cmd[i+1] if i+1<len(cmd) else ''
        if key=='--quant' and value.lower().startswith('dit='):
            dit = value[4:]
        flags[key] = value

    backend = str(a.get('music_generation_backend') or a.get('backend') or a.get('seedvr2_backend') or '').lower()
    exe = cmd[0].replace(chr(92),'/').split('/')[-1].lower() if cmd else ''
    if tao or shot or a.get('native_tela') or backend=='tela' or exe in ('tela','tela.exe'):
        backend = 'Tela'
    elif backend in ('comfy','comfyui') or (family=='MiniMax H3' and
            (a.get('native_tela') is False or any(t.endswith(('generate_ref.py','generate.py')) for t in cmd[:4]))):
        backend = 'ComfyUI'
    elif backend=='community':
        backend = 'Community'
    else:
        backend = ''

    def precision(raw):
        name = str(raw or '').replace(chr(92),'/').split('/')[-1].upper()
        m = re.search(r'(?<![A-Z0-9])(W[48]A[48]|INT[48]|BF16|FP16|FP8|NVFP4)(?![A-Z0-9])',name)
        if not m: return ''
        q = m[1]
        return f'INT{q[1]} ({q})' if q.startswith('W') else q

    ref = a.get('music_clip_job') or str(a.get('mode'))=='2' or 'RefMod' in str(a.get('mode_name'))
    checkpoint = flags.get('--ref2va-checkpoint' if ref else '--fl2va-checkpoint')
    quant = next((q for q in map(precision, (dit, a.get('dit_quant'), flags.get('--checkpoint'),
                  checkpoint, a.get('checkpoint'), a.get('model_label'), a.get('model'), a.get('quant'))) if q),'')
    parts = [backend or 'Backend unknown', quant or 'Quant unknown']
    if backend=='Tela' and family=='MiniMax H3':
        spark = str(flags.get('--spark',a.get('tela_spark',a.get('spark','')))).lower()
        parts.append('Spark ' + ('ON' if spark in ('1','on','true') else 'OFF' if spark in ('0','off','false') else '?'))
    if tao:
        scale = re.search(r'_taomate_([234])x[.]',str(a.get('outfile','')),re.I)
        parts.append('TaoMate' + (' ×'+scale[1] if scale else ''))
    if family!='MiniMax H3' and not backend and not quant:
        return None
    def number(v):
        return int(v) if re.fullmatch(r'[0-9]{1,6}',str(v)) else 0
    size = re.search(r'(\d{2,5})\s*[x×X,]\s*(\d{2,5})',str(a.get('resolution','')))
    w,h = (map(int,size.groups()) if size else (number(a.get('width')),number(a.get('height'))))
    steps = number(a.get('steps') or flags.get('--steps'))
    res = f'{w}×{h}' if w and h else 'Resolution unknown'
    if tao:
        if scale and w and h:
            factor = int(scale[1])
            res = f'{w//factor}×{h//factor} → {res}'
        else: res += ' output'
    count = f'{steps-2}+2' if tao and steps>2 else str(steps)
    return ' · '.join(parts), res + (' · '+count+' steps' if steps else ' · Steps unknown')


def _video_children(stats):
    # Only leaf buckets are persisted. Build subtotals on expansion.
    profiles = stats.get('profiles',{})
    if not profiles: return stats.get('sizes',{})
    rows = {}
    remaining = {k:v for k,v in stats.items() if isinstance(v,(int,float))}
    for name,sizes in profiles.items():
        total = {}
        for values in sizes.values():
            merge(total,values)
            for k,v in values.items(): remaining[k] = remaining.get(k,0)-v
        rows[name] = dict(total,sizes=sizes)
    if remaining['jobs']>0:
        rows['Older jobs (settings unknown)'] = remaining
    return rows


def _unclassified(data):
    remaining = dict(jobs=data.get('video_jobs',0), **{k:data.get(k,0) for k in _VIDEO_FIELDS})
    for stats in data.get('video_models',{}).values():
        for k in remaining:
            remaining[k] -= stats.get(k,0)
    return remaining if remaining['jobs'] > 0 else {}


def other_tool(job):
    """Classify the queue request before looking at any generated files."""
    args = job.get("args")
    args = args if isinstance(args, dict) else {}
    kind = str(job.get("type") or job.get("tool") or "").strip().lower()
    engine = str(args.get("engine") or job.get("engine") or job.get("backend") or "").lower()
    if kind in ("planner_generate", "planner_pipeline", "planner"):
        return "Planner"
    if args.get("music_assembly") or job.get("music_assembly"):
        return "Music Clip assembly"
    if any(x in (kind + " " + engine) for x in ("assembly", "assemble")):
        return "Assembly"
    if kind in ("planner_lock",) or (kind == "tools_ffmpeg" and args.get("done_flag")):
        return "Queue lock"
    if qs.queue_image_request(job)[0] or qs.queue_music_request(job)[0]:
        return ""
    # Preserve the existing model benchmarks for generation and video enhancement.
    if kind.startswith(("minimax_h3", "ltx", "wan2", "hiar", "hunyuan", "seedvr",
                        "upscale_video", "rife", "relayvsr", "interp", "happywan")):
        return ""
    if kind == "tools_ffmpeg":
        family = _video_family(job)
        if family in ("MiniMax H3","LTX 2.3","LTX 2.5","Wan 2.2","Wan 2.2 Turbo",
                      "Wan 2.1 HiAR","SeedVR2","RelayVSR","TaoMate RefVSR","HYPIR","RIFE"):
            return ""
        if not engine or engine in ("ffmpeg", "tools_ffmpeg"):
            return "FFmpeg"
        kind = engine
    return (kind or "Other").replace("_", " ").strip().capitalize()[:80]


def _other_counts(outcome, seconds):
    return dict(jobs=1, processing_seconds=seconds, **{outcome:1})


def _other_report(stats):
    return [f"{stats.get(k, 0):,}" for k in ("jobs", "completed", "failed", "cancelled")] + [
        _duration(stats.get("processing_seconds",0))], []


def measure(job, code=0):
    _QUEUE_SESSION = {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "completed": 0, "failed": 0, "cancelled": 0,
                  "render_seconds": 0, "video_frames": 0, "video_seconds": 0.0,
                  "images": 0, "video_jobs": 0, "video_frames_known": 0, "video_duration_known": 0,
                  "output_videos": 0, "output_frames": 0, "estimated_output_frames": 0, "output_frames_known": 0, "output_frames_estimated": 0, "output_seconds": 0.0, "output_duration_known": 0}


    del _QUEUE_SESSION["started_at"]
    a = job.get('args') or {}
    cancelled = int(code) == 130 or bool(job.get('cancelled') or job.get('cancel_requested'))
    key = 'cancelled' if cancelled else ('completed' if int(code) == 0 else 'failed')
    _QUEUE_SESSION[key] += 1
    _QUEUE_SESSION['render_seconds'] += max(0, int(job.get('duration_sec') or 0))
    tool = other_tool(job)
    if tool:
        _QUEUE_SESSION['other_tools'] = {tool:_other_counts(key, _QUEUE_SESSION['render_seconds'])}
        return key, _QUEUE_SESSION
    if key == 'completed':
        outputs = _queue_reported_outputs(job)
        extensions = {Path(str(x)).suffix.lower() for x in outputs if x}
        if qs.queue_music_request(job)[0]:
            family = 'ACE Music Flash' if job.get('type') == 'ace_music_flash_generate' else 'YuE2'
            stats = _QUEUE_SESSION.setdefault('music', {}).setdefault(family, {'jobs':0,'tracks':0,'seconds':0.0,'known':0,'processing_seconds':0,'covered_jobs':0})
            stats['jobs'] += 1
            stats['processing_seconds'] += max(0,int(job.get('duration_sec') or 0))
            audio = [x for x in outputs if Path(x).suffix.lower() in {'.wav','.mp3','.flac','.ogg','.m4a','.opus'}]
            stats['tracks'] += len(audio)
            durations = [_queue_audio_duration(x) for x in audio]
            stats['seconds'] += sum(durations)
            stats['known'] += sum(x > 0 for x in durations)
            elapsed = float(job.get('duration_sec') or 0)
            startup = job.get('ace_startup_sec')
            timed = isinstance(startup,(int,float)) and 0 <= startup < elapsed
            if timed:
                stats.update(timed_jobs=1, startup=startup)
            if durations and all(x > 0 for x in durations) and elapsed > 0:
                stats.update(covered_jobs=1, full_time=elapsed, full_audio=sum(durations))
                if timed:
                    stats.update(net_time=elapsed-startup, net_audio=sum(durations), net_jobs=1)

        try:
            queue_image_request = qs.queue_image_request
            image_family, _, _ = queue_image_request(job)
            if image_family:
                stats = _QUEUE_SESSION.setdefault('image_models', {}).setdefault(image_family, {'jobs':0,'images':0,'processing_seconds':0,'covered_jobs':0})
                stats['jobs'] += 1
                stats['processing_seconds'] += max(0,int(job.get('duration_sec') or 0))
                count = int((job.get('image_pixel_stats') or {}).get('count') or len({x for x in outputs if Path(x).suffix.lower() in IMAGE_EXTS}))
                stats['images'] += count
                if count: stats['covered_jobs'] += 1
                meta = job.get('image_pixel_stats') or {}
                if meta.get('complete'):
                    stats['pixels'] = stats.get('pixels',0) + meta['pixels']
                    stats['pixel_images'] = stats.get('pixel_images',0) + meta['known']
                    stats['pixel_jobs'] = stats.get('pixel_jobs',0) + 1
                    stats['pixel_processing_seconds'] = stats.get('pixel_processing_seconds',0) + max(0,int(job.get('duration_sec') or 0))
        except Exception as exc:
            print('[worker] image statistics skipped:', exc)
        if extensions & IMAGE_EXTS:
            _QUEUE_SESSION['images'] += len({str(x) for x in outputs if x and Path(str(x)).suffix.lower() in IMAGE_EXTS})
        if extensions & VIDEO_EXTS or str(job.get('type')) == 'minimax_h3_generate' or any(Path(str(a.get(k) or '')).suffix.lower() in VIDEO_EXTS for k in ('outfile','out_file','output_path','output_file')):
            _QUEUE_SESSION['video_jobs'] += 1
            queue_video_request = qs.queue_video_request
            frames, fps = queue_video_request(job)
            if frames:
                _QUEUE_SESSION['video_frames'] += int(frames)
                _QUEUE_SESSION['video_frames_known'] += 1
                if fps:
                    _QUEUE_SESSION['video_seconds'] += frames/fps
                    _QUEUE_SESSION['video_duration_known'] += 1
            if not extensions & VIDEO_EXTS:
                print('[worker] queue statistics: no accessible video output for job', job.get('id'), '| declared:', repr(job.get('produced') or a.get('outfile') or a.get('out_file')), flush=True)
            for output in dict.fromkeys(str(x) for x in outputs if x and Path(str(x)).suffix.lower() in VIDEO_EXTS):
                if not Path(output).is_file(): continue
                _QUEUE_SESSION['output_videos'] += 1
                meta = _queue_output_video_metadata(output)
                if not meta: print('[worker] queue statistics: ffprobe metadata unavailable:', output, flush=True)
                if meta.get('frames'):
                    _QUEUE_SESSION['output_frames'] += meta['frames']
                    _QUEUE_SESSION['output_frames_known'] += 1
                elif meta.get('estimated_frames'):
                    _QUEUE_SESSION['estimated_output_frames'] += meta['estimated_frames']
                    _QUEUE_SESSION['output_frames_estimated'] += 1
                if meta.get('duration'):
                    _QUEUE_SESSION['output_seconds'] += meta['duration']
                    _QUEUE_SESSION['output_duration_known'] += 1
            stats = {k:_QUEUE_SESSION[k] for k in _VIDEO_FIELDS}
            elapsed = max(0.0,float(job.get('duration_sec') or 0))
            stats.update(jobs=1, processing_seconds=elapsed, timed_jobs=int(elapsed>0))
            if elapsed and stats['output_videos'] and stats['output_duration_known']==stats['output_videos']:
                stats.update(covered_jobs=1, full_time=elapsed, full_video=stats['output_seconds'])
            family = _video_family(job)
            _QUEUE_SESSION['video_models'] = {family:stats}
            try:
                profile = _video_profile(job,family)
                if profile:
                    group, size = profile
                    stats['profiles'] = {group:{size:stats.copy()}}
            except Exception as exc:
                print('[worker] video settings unavailable:',exc)
    return key, _QUEUE_SESSION

def merge(total, delta):
    for k,v in delta.items():
        if isinstance(v,dict):
            merge(total.setdefault(k,{}),v)
        else:
            total[k] = total.get(k,0) + v

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,default=str).encode()).hexdigest()

def identity(job):
    return digest([job.get('id'),job.get('started_at'),job.get('finished_at')]) if job.get('id') else digest(job)

def database(base):
    return Path(base)/'presets'/'setsave'/'queue_benchmarks.sqlite3'

def connect(base):
    path = database(base)
    path.parent.mkdir(parents=True,exist_ok=True)
    db = sqlite3.connect(path,timeout=5)
    db.executescript("""
    CREATE TABLE IF NOT EXISTS seen(id TEXT PRIMARY KEY);
    CREATE TABLE IF NOT EXISTS other_grouped(id TEXT PRIMARY KEY);
    CREATE TABLE IF NOT EXISTS video_grouped(id TEXT PRIMARY KEY);
    CREATE TABLE IF NOT EXISTS summary(id INTEGER PRIMARY KEY, data TEXT);
    CREATE TABLE IF NOT EXISTS samples(k TEXT PRIMARY KEY, data TEXT, revision INTEGER);
    CREATE INDEX IF NOT EXISTS updated ON samples(revision);
    """)
    return db

def groups(job,delta):
    if not delta.get('completed') or delta.get('other_tools'): return
    key,n,_,seconds = qs.benchmark_details((None,job))
    stamp = str(job.get('finished_at') or job.get('started_at') or '')
    a = job.get('args') or {}
    if job.get('type') == 'ace_music_flash_generate':
        startup = job.get('ace_startup_sec')
        if not isinstance(startup,(int,float)) or startup < 0:
            # Old wall-clock timings are usable only as a rough all-in estimate.
            if key and n and seconds>0: yield ('legacy',key),(stamp,n,seconds)
            return
        cfg = json.dumps(a.get('config') or {},sort_keys=True)
        yield ('start',cfg,bool(job.get('ace_cold'))), (stamp,1,startup)
        seconds -= startup
    if not key or not n or seconds <= 0: return
    if key[0]=='image':
        meta = job.get('image_pixel_stats') or {}
        if meta:
            pixels = meta.get('pixels',0)
            if not meta.get('complete') or meta.get('count')!=n or abs(pixels/(key[3]*key[4]*n)-1)>.1: return
            yield ('pixels',qs._image_pixel_key(key),n), (stamp,pixels,seconds)
    yield key,(stamp,n,seconds)

def record(base,job,delta,db=None):
    if db is None:
        with closing(connect(base)) as conn:
            return record(base,job,delta,conn)
    entries = list(groups(job,delta))
    with db:
        if not db.execute('INSERT OR IGNORE INTO seen VALUES (?)',(identity(job),)).rowcount: return False
        row = db.execute('SELECT data FROM summary WHERE id=1').fetchone()
        state = json.loads(row[0]) if row else dict(revision=0,totals={},epoch=0)
        state['revision'] += 1
        merge(state['totals'],delta)
        if delta.get('other_tools'):
            db.execute('INSERT OR IGNORE INTO other_grouped VALUES (?)',(identity(job),))
        if delta.get('video_models'):
            db.execute('INSERT OR IGNORE INTO video_grouped VALUES (?)',(identity(job),))
        for group,item in entries:
            k = digest(group)
            prev = db.execute('SELECT data FROM samples WHERE k=?',(k,)).fetchone()
            values = json.loads(prev[0]) if prev else []
            values.append(list(item))
            values.sort(key=lambda x:x[0])
            db.execute('INSERT OR REPLACE INTO samples VALUES(?,?,?)',(k,json.dumps(values[-32:],allow_nan=False),state['revision']))
        db.execute('INSERT OR REPLACE INTO summary VALUES(1,?)',(json.dumps(state,allow_nan=False),))
    return True

def reset(base):
    with closing(connect(base)) as db, db:
        db.execute('DELETE FROM samples')
        # Retain hashes so recovery cannot silently restore deliberately reset measurements.
        db.execute('INSERT OR REPLACE INTO summary VALUES(1,?)',(json.dumps(dict(epoch=time.time_ns(),revision=0,totals={})),))

def _historical_code(job, failed_folder):
    """Terminal folder is authoritative for old manifests (often still 'running')."""
    status = str(job.get('status') or '').strip().lower().rstrip('.')
    if (any(job.get(k) for k in ('cancelled','canceled','cancel_requested'))
            or status in ('cancelled','canceled','aborted','cancel requested',
                          'cancelled by user','canceled by user')
            or str(job.get('exit_code')) == '130'):
        return 130
    return 1 if failed_folder or status in ('failed','error') else 0


def _restore_video_groups(db, candidates):
    # The old seen table has no reset epoch. Never reassign excluded jobs.
    if not candidates: return 0
    with db:
        db.execute('BEGIN IMMEDIATE')
        state = json.loads(db.execute('SELECT data FROM summary WHERE id=1').fetchone()[0])
        pending = _unclassified(state['totals'])
        if state['epoch'] or not pending or len(candidates)!=pending['jobs']: return 0
        combined = {}
        for models in candidates.values():
            for stats in models.values(): merge(combined,stats)
        if any(abs(combined.get(k,0)-v)>1e-5 for k,v in pending.items()): return 0
        for ident,models in candidates.items():
            db.execute('INSERT INTO video_grouped VALUES (?)',(ident,))
            merge(state['totals'].setdefault('video_models',{}),models)
        state['revision'] += 1
        db.execute('UPDATE summary SET data=? WHERE id=1',(json.dumps(state,allow_nan=False),))
    return len(candidates)


def recover(base,done,failed=None):
    added = duplicate = skipped = 0
    outcomes = {'completed':0, 'failed':0, 'cancelled':0}
    done = Path(done)
    failed = Path(failed) if failed is not None else done.parent/'failed'
    with closing(connect(base)) as db:
        saved = db.execute('SELECT data FROM summary WHERE id=1').fetchone()
        state = json.loads(saved[0]) if saved else {}
        rebuild = not state.get('epoch') and bool(_unclassified(state.get('totals',{})))
        candidates = {}
        other = {}
        for root, is_failed in ((done, False), (failed, True)):
            for folder in (root, root/'old_jobs'):
                for path in folder.glob('*.json'):
                    if path.name.startswith('_') or path.name.lower().endswith(('.progress.json','.meta.json')): continue
                    try:
                        job = json.loads(path.read_text(encoding='utf-8-sig'))
                        if not isinstance(job,dict) or not job.get('type') or not job.get('id'):
                            skipped += 1
                            continue
                        # Preserve the existing identity scheme, including times, to
                        # avoid counting already imported jobs or reset records again.
                        ident = identity(job)
                        known = db.execute('SELECT 1 FROM seen WHERE id=?',(ident,)).fetchone()
                        code = _historical_code(job, is_failed)
                        tool = other_tool(job)
                        if known:
                            duplicate += 1
                            if tool and (state.get("epoch") or db.execute(
                                    "SELECT 1 FROM other_grouped WHERE id=?", (ident,)).fetchone()):
                                continue
                            if tool:
                                # Backfill the breakdown only. This execution already contributed
                                # to the overall elapsed time and completion counts.
                                try:
                                    seconds = max(0, int(float(job.get("duration_sec") or job.get("elapsed_sec") or 0)))
                                except (TypeError, ValueError, OverflowError):
                                    seconds = 0
                                outcome = "cancelled" if code == 130 else "failed" if code else "completed"
                                other[ident] = {tool:_other_counts(outcome, seconds)}
                                continue
                            if not rebuild or code or ident in candidates or db.execute(
                                    'SELECT 1 FROM video_grouped WHERE id=?',(ident,)).fetchone():
                                continue
                            manifest = str(job).lower()
                            if not any(ext in manifest for ext in VIDEO_EXTS) and job['type']!='minimax_h3_generate':
                                continue
                        try:
                            elapsed = float(job.get('duration_sec') or job.get('elapsed_sec') or 0)
                            if not elapsed:
                                from datetime import datetime
                                elapsed = (datetime.fromisoformat(job['finished_at'])-datetime.fromisoformat(job['started_at'])).total_seconds()
                        except (KeyError,ValueError,TypeError,OverflowError):
                            elapsed = 0
                        if not 0 < elapsed < 1e9:
                            if code == 0 and not tool:
                                skipped += 1
                                continue
                            elapsed = 0   # A failed/cancelled outcome still counts.
                        job['duration_sec'] = elapsed
                        if known:
                            models = measure(job,code)[1].get('video_models')
                            if models: candidates[ident] = models
                            continue
                        if code == 0 and not (job.get('image_pixel_stats') or {}).get('complete'):
                            previous = job.get('image_pixel_stats')
                            _queue_image_pixel_metadata(job)
                            if not (job.get('image_pixel_stats') or {}).get('count'):
                                if previous: job['image_pixel_stats']=previous
                                else: job.pop('image_pixel_stats',None)
                        key,delta = measure(job,code)
                        if record(base,job,delta,db):
                            added += 1
                            outcomes[key] += 1
                        else: duplicate += 1
                    except sqlite3.Error: raise
                    except Exception: skipped += 1
        restored = _restore_video_groups(db,candidates)
        grouped = 0
        if other:
            with db:
                db.execute("BEGIN IMMEDIATE")
                state = json.loads(db.execute("SELECT data FROM summary WHERE id=1").fetchone()[0])
                if not state.get("epoch"):
                    for ident, tools in other.items():
                        if db.execute("INSERT OR IGNORE INTO other_grouped VALUES (?)",(ident,)).rowcount:
                            merge(state["totals"].setdefault("other_tools",{}),tools)
                            grouped += 1
                    state["revision"] += int(bool(grouped))
                    db.execute("UPDATE summary SET data=? WHERE id=1",(json.dumps(state,allow_nan=False),))
    return (f"{added} imported ({outcomes['completed']} done, {outcomes['failed']} failed, "
            f"{outcomes['cancelled']} cancelled) · {duplicate} already recorded · {skipped} skipped · {restored} older video jobs grouped · {grouped} other jobs grouped")


class History:
    def __init__(self):
        self.cache = {}
        self.revision = self.epoch = 0
        self.totals = {}
        self.resident = None

    def load(self,base):
        self.resident = None
        try:
            marker = Path(base)/'runtime/fv_ace_music/queue_resident.json'
            owner=json.loads(marker.read_text(encoding='utf-8'))
            if owner.get('ready'): self.resident=json.dumps(owner.get('config') or {},sort_keys=True)
        except (OSError,ValueError,AttributeError): pass
        path = database(base)
        if not path.exists(): return
        with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=.1)) as db:
            db.execute('BEGIN')
            row=db.execute('SELECT data FROM summary WHERE id=1').fetchone()
            if not row: return
            state=json.loads(row[0])
            if self.epoch != state['epoch'] or self.revision > state['revision']:
                self.cache.clear()
                self.revision=0
            for k,raw in db.execute('SELECT k,data FROM samples WHERE revision>?',(self.revision,)):
                self.cache[k]=[(n,s) for _,n,s in json.loads(raw)]
            self.totals=state['totals']
            self.epoch,self.revision=state['epoch'],state['revision']

    def lookup(self,key,n):
        pixels = self.cache.get(digest(('pixels',qs._image_pixel_key(key),n)),[]) if key[0]=='image' else []
        return self.cache.get(digest(key),[]),pixels

    def legacy(self,key):
        return self.cache.get(digest(('legacy',key)),[])

    def startup(self,config,cold):
        values=self.cache.get(digest(('start',config,cold)),[])
        return median(s for _,s in values) if values else None

def _duration(seconds):
    sec = max(0, round(seconds or 0))
    h, rem = divmod(sec,3600)
    m, sec = divmod(rem,60)
    if h: return f'{h}h {m:02d}m {sec:02d}s'
    if m: return f'{m}m {sec:02d}s'
    return f'{sec}s'


def _music_speed(stats):
    if stats.get('full_time') and stats.get('full_audio'):
        return f"{stats['full_audio']/stats['full_time']:.2f}×"
    if (stats.get('seconds') and stats.get('processing_seconds')
            and stats.get('covered_jobs') == stats.get('jobs')):
        return f"{stats['seconds']/stats['processing_seconds']:.2f}×"
    return '—'


def _image_report(stats):
    jobs, count, elapsed = (stats.get(k,0) for k in ('jobs','images','processing_seconds'))
    pixels, known, pixel_time = (stats.get(k,0) for k in ('pixels','pixel_images','pixel_processing_seconds'))
    detail = [f"Jobs with detected images: {stats.get('covered_jobs',0):,}/{jobs:,}"]
    if count and elapsed and stats.get('covered_jobs') == jobs:
        detail.append(f"Average: {elapsed/count:.1f}s/image · {3600*count/elapsed:.1f} images/hour")
    speed = '—'
    if pixels and known:
        mp = pixels/1e6
        avg = mp/known
        detail.append(f"Total: {mp:,.2f} million pixels · Average: {avg:.2f} MP")
        detail.append(qs._image_resolution_equivalent(avg).capitalize())
        detail.append(f"Measured dimensions: {known:,}/{count:,} images · {stats.get('pixel_jobs',0):,}/{jobs:,} complete jobs")
        if pixel_time:
            r = mp/pixel_time
            speed = f'{r*60:.2f} MP/min'
            detail.append(f"Pixel throughput: {speed} · {1/r:.1f}s/MP")
            detail.append(f"Equivalent times: 720p {0.9216/r:.1f}s · Full HD {2.0736/r:.1f}s · 4K UHD {8.2944/r:.1f}s")
            detail.append("Equivalent times assume linear pixel scaling; measured performance can vary.")
    elif count:
        detail.append('Pixel dimensions unavailable')
    return [f'{jobs:,}',f'{count:,}',_duration(elapsed),speed], detail


def _music_report(stats):
    jobs, tracks, actual, elapsed = (stats.get(k,0) for k in ('jobs','tracks','seconds','processing_seconds'))
    known = stats.get('known',0)
    detail = [f"Actual audio duration: {_duration(actual)} ({known:,}/{tracks:,} files measured)" if known else 'Audio duration unavailable',
              f"Jobs with measured output: {stats.get('covered_jobs',0):,}/{jobs:,}"]
    speed = _music_speed(stats)
    if speed != '—':
        detail.append(f"Speed including startup: {speed} real time")
    if stats.get('timed_jobs'):
        detail.append(f"Startup / readiness: {_duration(stats.get('startup',0))} across {stats['timed_jobs']:,} jobs")
    if stats.get('net_time'):
        detail.append(f"Excluding startup: {stats['net_audio']/stats['net_time']:.2f}× real time ({stats.get('net_jobs',0):,} timed jobs)")
    return [f'{jobs:,}',f'{tracks:,}',_duration(actual) if known else '—',_duration(elapsed),speed],detail


def _video_rows(data):
    models = dict(data.get('video_models') or {})
    old = _unclassified(data)
    if old: models['Older jobs (model unknown)'] = old
    return models


def _video_report(d):
    jobs, files = d['jobs'], d['output_videos']
    confirmed, estimated = d['output_frames'], d['estimated_output_frames']
    frames = f'{confirmed+estimated:,}' if confirmed or estimated else '—'
    if estimated: frames = '≈' + frames
    length = _duration(d['output_seconds']) if d['output_duration_known'] else '—'
    elapsed = d.get('processing_seconds',0)
    processing = _duration(elapsed) if elapsed else '—'
    speed = '—'
    lines = [f"Requested frames: {d['video_frames']:,} ({d['video_frames_known']:,}/{jobs:,} jobs)" if d['video_frames_known'] else 'Requested frames unavailable',
             f"Output frames: {confirmed:,} confirmed + {estimated:,} estimated" if confirmed or estimated else 'Output frame count unavailable',
             f"Measured length: {length} ({d['output_duration_known']:,}/{files:,} detected files)"]
    if d['video_duration_known']:
        lines.append(f"Requested length: {_duration(d['video_seconds'])} ({d['video_duration_known']:,}/{jobs:,} jobs)")
    if d.get('timed_jobs'):
        lines.append(f"Average processing: {_duration(elapsed/d['timed_jobs'])} per job ({d['timed_jobs']:,}/{jobs:,} timed)")
    if d.get('full_time'):
        rate = 60*d['full_video']/d['full_time']
        speed = f'{rate:.2f} s/min'
        lines.append(f"Output per processing minute: {rate:.2f} seconds ({d['covered_jobs']:,}/{jobs:,} jobs measured)")
    if 'processing_seconds' not in d:
        lines.append('Older totals have no model or processing time. Recover history can match intact records.')
    return [f'{jobs:,}',frames,length,processing,speed], lines


def _overview(d):
    music = list((d.get('music') or {}).values())
    tracks = sum(x.get('tracks',0) for x in music)
    known = sum(x.get('known',0) for x in music)
    music_jobs = sum(x.get('jobs',0) for x in music)
    duration = sum(x.get('seconds',0) for x in music)
    video = _duration(d['output_seconds']) if d.get('output_duration_known') else 'duration unknown'
    music_duration = _duration(duration) + (' measured' if known < tracks else '') if known else 'duration unknown'
    return (
        f"Completed: {d.get('completed',0):,}  |  Failed: {d.get('failed',0):,}  |  Cancelled: {d.get('cancelled',0):,}",
        _duration(d.get('render_seconds',0)),
        f"{d.get('images',0):,} reported images",
        f"{d.get('video_jobs',0):,} video jobs · {video}" if d.get('video_jobs') else 'No recorded videos',
        f"{tracks:,} detected track{'s' if tracks != 1 else ''} · {music_duration} · {music_jobs:,} job{'s' if music_jobs != 1 else ''}" if music_jobs else 'No recognized music jobs',
    )


def install(owner,box):
    from PySide6.QtCore import QObject, Signal, Slot, QRunnable, QThreadPool, QFileSystemWatcher, Qt
    from PySide6.QtWidgets import (QHBoxLayout, QVBoxLayout, QPushButton, QComboBox, QMessageBox, QLabel,
                                   QGroupBox, QTabWidget, QTreeWidget, QTreeWidgetItem, QHeaderView, QWidget, QSizePolicy)
    base = Path(owner.BASE).resolve()
    done = Path(owner.JOBS_DIRS['done'])
    failed = Path(owner.JOBS_DIRS.get('failed',done.parent/'failed'))
    session = base/'presets/setsave/queue_worker_session.json'
    owner._bench_history = history = History()
    line = QHBoxLayout()
    mode = QComboBox()
    mode.addItems(['Current session','Lifetime benchmarks'])
    line.addWidget(mode)
    restore = QPushButton('Recover history')
    restore.setToolTip('Import finished, failed, cancelled and archived jobs once. Reads successful output headers when available. Older video jobs are grouped only if their measurements match the saved totals.')
    clear = QPushButton('Reset benchmarks…')
    line.addWidget(restore)
    line.addWidget(clear)
    clear.setToolTip("Explicitly resets lifetime benchmarks and ETA samples. Clearing queue history does not reset them.")
    box.addLayout(line)
    note = QLabel()
    note.setWordWrap(True)
    note.hide()
    box.addWidget(note)
    # The host adds its legacy label after install() returns. Hide it explicitly;
    # all reporting now lives in this compact view.
    owner._session_label.hide()
    headline = QLabel()
    headline.setWordWrap(True)
    headline.setTextFormat(Qt.TextFormat.PlainText)
    font = headline.font()
    font.setBold(True)
    headline.setFont(font)
    box.addWidget(headline)

    scope = QLabel()
    scope.setWordWrap(True)
    scope.setTextFormat(Qt.TextFormat.PlainText)
    box.addWidget(scope)

    cards = QHBoxLayout()
    totals = []
    for name in ('Images','Video','Music','Other'):
        group = QGroupBox(name)
        column = QVBoxLayout(group)
        label = QLabel('—')
        label.setWordWrap(True)
        label.setTextFormat(Qt.TextFormat.PlainText)
        column.addWidget(label)
        group.setToolTip({
            'Images':'Detected image outputs. Missing files reduce the recorded count.',
            'Video':'Completed video jobs and measured output duration. Older totals may include processing jobs.',
            'Music':'Recognized music jobs and actual measured audio duration.',
            'Other':'Planner, assembly and utility runs, including failures and cancellations.',
        }[name])
        cards.addWidget(group,1)
        totals.append(label)
    box.addLayout(cards)

    tabs = QTabWidget()
    tabs.setSizePolicy(QSizePolicy.Policy.Preferred,QSizePolicy.Policy.Maximum)
    box.addWidget(tabs)
    def tree(headers):
        widget = QTreeWidget()
        widget.setColumnCount(len(headers))
        widget.setHeaderLabels(headers)
        widget.setRootIsDecorated(True)
        widget.setAlternatingRowColors(True)
        widget.setUniformRowHeights(True)
        row_height = widget.fontMetrics().height()+8
        widget.setMinimumHeight(max(145,row_height*5))
        widget.setMaximumHeight(max(230,row_height*8))
        widget.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        widget.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        header = widget.header()
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(max(70,widget.fontMetrics().horizontalAdvance("000,000")+16))
        header.setSectionResizeMode(0,QHeaderView.ResizeMode.Stretch)
        for i in range(1,len(headers)):
            header.setSectionResizeMode(i,QHeaderView.ResizeMode.ResizeToContents)
        widget.setToolTip("Expand a model using its arrow to show measurements. Scroll for more models.")
        return widget

    images = tree(['Model','Jobs','Images','Processing','Pixel speed'])
    songs = tree(['Model','Jobs','Tracks','Audio length','Processing','Speed'])
    videos = tree(['Model','Jobs','Frames','Video length','Processing','Speed'])
    tabs.addTab(images,'Images')
    tabs.addTab(videos,'Video')
    tabs.addTab(songs,'Music')
    other = tree(['Tool','Jobs','Done','Failed','Cancelled','Processing'])
    other.setRootIsDecorated(False)
    other.setToolTip("Each finished queue run counts once. See Production statistics for individual runs.")
    tabs.addTab(other,'Other')

    def fill(widget,models,formatter):
        expanded = {widget.topLevelItem(i).text(0) for i in range(widget.topLevelItemCount())
                    if widget.topLevelItem(i).isExpanded()}
        scroll = widget.verticalScrollBar().value()
        widget.setUpdatesEnabled(False)
        try:
            widget.clear()
            for name, stats in sorted(models.items(), key=lambda item: item[0].casefold()):
                columns, detail = formatter(stats)
                row = QTreeWidgetItem([str(name)] + columns)
                row.setFlags(row.flags() & ~Qt.ItemFlag.ItemIsEditable)
                row.setToolTip(0,f"{name} · Expand to view measurements" if detail else str(name))
                widget.addTopLevelItem(row)
                for text in detail:
                    child = QTreeWidgetItem(row,[text])
                    child.setFirstColumnSpanned(True)
                    child.setToolTip(0,text)
                    child.setFlags(child.flags() & ~Qt.ItemFlag.ItemIsEditable)
                row.setExpanded(name in expanded)
            if not models:
                widget.addTopLevelItem(QTreeWidgetItem(['No recorded jobs' if widget is other else 'No recorded models']))
            widget.verticalScrollBar().setValue(scroll)
        finally:
            widget.setUpdatesEnabled(True)

    # Keep only visible video branches in Qt. Reuse unchanged views on unrelated jobs.
    video_state = {'models':None}
    opened = set()
    def video_item(parent,path,stats):
        columns,_ = _video_report(stats)
        item = QTreeWidgetItem(parent,[path[-1]]+columns)
        item.setToolTip(0,path[-1]+' · Expand to view measurements')
        item.setChildIndicatorPolicy(QTreeWidgetItem.ChildIndicatorPolicy.ShowIndicator)
        item.video_path = path
        item.video_stats = stats
        if path in opened: item.setExpanded(True)

    def expand_video(item):
        if not hasattr(item,'video_path'): return
        opened.add(item.video_path)
        if item.childCount(): return
        stats = item.video_stats
        for name,sub in sorted(_video_children(stats).items(),key=lambda x:x[0].casefold()):
            video_item(item,item.video_path+(name,),sub)
        for text in _video_report(stats)[1]:
            child = QTreeWidgetItem(item,[text])
            child.setFirstColumnSpanned(True)
            child.setToolTip(0,text)

    def collapse_video(item):
        if hasattr(item,'video_path'):
            opened.discard(item.video_path)
            item.takeChildren()

    videos.itemExpanded.connect(expand_video)
    videos.itemCollapsed.connect(collapse_video)

    def fill_videos(models):
        if models == video_state['models']: return
        scroll = videos.verticalScrollBar().value()
        videos.setUpdatesEnabled(False)
        try:
            videos.clear()
            for name,stats in sorted(models.items(),key=lambda x:x[0].casefold()):
                video_item(videos,(name,),stats)
            if not models: videos.addTopLevelItem(QTreeWidgetItem(['No recorded video jobs']))
            videos.verticalScrollBar().setValue(scroll)
            video_state['models'] = models
        finally:
            videos.setUpdatesEnabled(True)

    watcher = QFileSystemWatcher(owner)

    class Completion(QObject):
        result = Signal(str)

    class Import(QRunnable):
        def __init__(self):
            super().__init__()
            self.signals = Completion()
        def run(self):
            try: msg = recover(base,done,failed)
            except Exception as exc: msg = f'Recovery interrupted. Safe to retry. {exc}'
            self.signals.result.emit(msg)

    class Panel(QObject):
        current = None
        shown = None
        def display(self,*_):
            lifetime = bool(mode.currentIndex())
            data = (history.totals if lifetime else self.current) or {}
            key = (lifetime,data)
            if self.shown == key:
                return
            self.shown = key
            outcomes, processing, image_text, video_text, music_text = _overview(data)
            headline.setText(outcomes)
            if not data:
                scope.setText("No benchmarks yet. Recover history or finish a job." if lifetime else "Waiting for worker statistics…")
            else:
                prefix = "Lifetime benchmarks" if lifetime else f"Worker session since {data.get('started_at','?')}"
                scope.setText(f"{prefix}  ·  Processing: {processing}")
            tools = data.get("other_tools") or {}
            runs = sum(v["jobs"] for v in tools.values())
            seconds = sum(v.get("processing_seconds",0) for v in tools.values())
            other_text = f"{runs:,} job{'s' if runs!=1 else ''} · {_duration(seconds)}"
            fill(other,tools,_other_report)
            for label, message in zip(totals,(image_text,video_text,music_text,other_text)):
                label.setText(message)
            image_models = data.get('image_models') or {}
            music_models = data.get('music') or {}
            fill(images,image_models,_image_report)
            fill(songs,music_models,_music_report)
            fill_videos(_video_rows(data))
            # Keep the host label meaningful for compatibility with callers,
            # while the original long text is no longer visible.
            owner._session_label.setText(outcomes)

        def refresh(self,*_):
            try:
                if session.exists() and str(session) not in watcher.files(): watcher.addPath(str(session))
                self.current=json.loads(session.read_text(encoding='utf-8'))
            except (OSError,ValueError): pass
            try: history.load(base)
            except Exception as exc:
                note.setText(f'Benchmark refresh failed. {exc}')
                note.show()
            self.display()
            owner._workload_buckets = None
            if hasattr(owner,'_queue_monitor') and hasattr(owner,'counts') and getattr(owner,'_ui_active',True):
                owner._update_counts_label()

        def start(self):
            restore.setEnabled(False)
            clear.setEnabled(False)
            note.setText('Reading finished jobs and reported output headers…')
            note.show()
            task = Import()
            task.signals.result.connect(self.finish)
            QThreadPool.globalInstance().start(task)

        @Slot(str)
        def finish(self,msg):
            restore.setEnabled(True)
            clear.setEnabled(True)
            note.setText(msg)
            mode.setCurrentIndex(1)
            self.refresh()

        def clear(self):
            if QMessageBox.question(owner,'Reset benchmarks?',
                'Clear lifetime benchmark averages and ETA samples? Recorded jobs will stay excluded from future imports. Current session, production totals and media are unchanged.',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes: return
            try: reset(base)
            except Exception as exc:
                QMessageBox.warning(owner,'Reset failed',str(exc))
                return
            note.hide()
            mode.setCurrentIndex(1)
            self.refresh()

    panel = owner._benchmark_panel = Panel(owner)
    restore.clicked.connect(panel.start)
    clear.clicked.connect(panel.clear)
    mode.currentIndexChanged.connect(panel.display)
    watcher.fileChanged.connect(panel.refresh)
