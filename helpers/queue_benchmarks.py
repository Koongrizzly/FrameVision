"""Shared queue metrics. Importing this module never starts the worker."""
import os, json, shutil, subprocess, sqlite3, hashlib, time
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
    CREATE TABLE IF NOT EXISTS summary(id INTEGER PRIMARY KEY, data TEXT);
    CREATE TABLE IF NOT EXISTS samples(k TEXT PRIMARY KEY, data TEXT, revision INTEGER);
    CREATE INDEX IF NOT EXISTS updated ON samples(revision);
    """)
    return db

def groups(job,delta):
    if not delta.get('completed'): return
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

def recover(base,done):
    added = duplicate = skipped = 0
    with closing(connect(base)) as db:
        for folder in (Path(done),Path(done)/'old_jobs'):
            for path in folder.glob('*.json'):
                if path.name.startswith('_') or path.name.lower().endswith(('.progress.json','.meta.json')): continue
                try:
                    job = json.loads(path.read_text(encoding='utf-8-sig'))
                    if not job.get('type') or not job.get('id') or job.get('cancelled') or job.get('cancel_requested') or str(job.get('status')).lower() in ('failed','cancelled','canceled','aborted','error'):
                        skipped += 1
                        continue
                    if not job.get('duration_sec'):
                        from datetime import datetime
                        job['duration_sec'] = job.get('elapsed_sec') or (datetime.fromisoformat(job['finished_at'])-datetime.fromisoformat(job['started_at'])).total_seconds()
                    if not 0 < float(job['duration_sec']) < 1e9:
                        skipped += 1
                        continue
                    if db.execute('SELECT 1 FROM seen WHERE id=?',(identity(job),)).fetchone():
                        duplicate += 1
                        continue
                    if not job.get('image_pixel_stats',{}).get('complete'):
                        previous = job.get('image_pixel_stats')
                        _queue_image_pixel_metadata(job)
                        if not job.get('image_pixel_stats',{}).get('count'):
                            if previous: job['image_pixel_stats']=previous
                            else: job.pop('image_pixel_stats',None)
                    _,delta = measure(job)
                    if record(base,job,delta,db): added += 1
                    else: duplicate += 1
                except sqlite3.Error: raise
                except Exception: skipped += 1
    return f'{added} imported · {duplicate} already recorded · {skipped} skipped'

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

def install(owner,box):
    from PySide6.QtCore import QObject, Signal, Slot, QRunnable, QThreadPool, QFileSystemWatcher
    from PySide6.QtWidgets import QHBoxLayout, QPushButton, QComboBox, QMessageBox, QLabel
    base = Path(owner.BASE).resolve()
    done = Path(owner.JOBS_DIRS['done'])
    session = base/'presets/setsave/queue_worker_session.json'
    owner._bench_history = history = History()
    line = QHBoxLayout()
    mode = QComboBox()
    mode.addItems(['Current session','Lifetime benchmarks'])
    line.addWidget(mode)
    restore = QPushButton('Recover history')
    restore.setToolTip('Import finished and archived jobs once. Reads reported media headers where available. Repeat imports skip known jobs.')
    clear = QPushButton('Reset benchmarks…')
    line.addWidget(restore)
    line.addWidget(clear)
    box.addLayout(line)
    note = QLabel()
    note.setWordWrap(True)
    note.hide()
    box.addWidget(note)
    watcher = QFileSystemWatcher(owner)

    class Completion(QObject):
        result = Signal(str)

    class Import(QRunnable):
        def __init__(self):
            super().__init__()
            self.signals = Completion()
        def run(self):
            try: msg = recover(base,done)
            except Exception as exc: msg = f'Recovery interrupted. Safe to retry. {exc}'
            self.signals.result.emit(msg)

    class Panel(QObject):
        current = None
        def display(self,*_):
            if mode.currentIndex():
                data = history.totals
                text = ('Lifetime benchmarks\n'+qs.queue_session_text(data).partition('\n')[2]) if data else 'No benchmarks yet. Recover history or finish a job.'
            else:
                text = qs.queue_session_text(self.current) if self.current else 'Waiting for worker statistics…'
            if owner._session_label.text()!=text: owner._session_label.setText(text)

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
