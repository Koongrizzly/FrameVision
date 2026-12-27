"""Local production ledger. Read-only queue observer; no model/output scans."""
from pathlib import Path
from datetime import datetime, timedelta
from collections import Counter, defaultdict
import json, sqlite3, threading, math, re, logging
from PySide6 import QtCore, QtGui, QtWidgets as W
if __package__:
    from .queue_benchmarks import other_tool, _historical_code
else:
    from queue_benchmarks import other_tool, _historical_code
ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / 'presets' / 'setsave' / 'production_stats.sqlite3'
LOG = logging.getLogger(__name__)
VIDEO = ('minimax_h3', 'ltx25', 'ltx23', 'wan22', 'hunyuan', 'hiar', 'happywan', 'ltx2')
IMAGE = ('txt2img','sdxl','zimage','qwen2511','qwen2512','qwen_image','firered','krea2','ideogram','boogu','mage','hidream','flux_klein','chroma','lens_turbo','minimax_h3_image','h3_image')
MUSIC = ('ace_music_flash_generate','ace_step','acestep','yue','heartmula','musicgen')
PROCESS = ('auto_music_sync','musicclip_render','music_clip_render','assemble','upscale','seedvr','relayvsr','rife','interp','convert','resize','crop','mux','ffmpeg','audio_mix','sound_mixer','trim','beatsync')
IMAGE_EXT = {'.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff'}
AUDIO_EXT = {'.wav','.mp3','.flac','.ogg','.m4a','.opus'}

def number(v):
    try:
        x=float(v)
        return x if math.isfinite(x) and x >= 0 else None
    except (ValueError,TypeError,OverflowError): return None

def dt(v):
    try:
        if isinstance(v,(int,float)): return datetime.fromtimestamp(v)
        d=datetime.fromisoformat(str(v).replace('Z','+00:00'))
        return d.astimezone().replace(tzinfo=None) if d.tzinfo else d
    except (ValueError,TypeError,OverflowError,OSError): return None

def clean(v):
    return str(v or '').strip()[:180]

def extract(job, folder, fallback):
    a=job.get('args') or {}; a=a if isinstance(a,dict) else {}
    spec=job.get('spec') or a.get('spec') or {}; spec=spec if isinstance(spec,dict) else {}
    values=(job,a,spec)
    def get(*keys):
        for k in keys:
            for d in values:
                if d.get(k) is not None and d.get(k)!='': return d[k]
    jid=clean(job.get('id'))
    if not jid: return None
    code=_historical_code(job, folder=='failed')
    status='cancelled' if code==130 else 'failed' if code else 'done'
    finish=dt(job.get('finished_at')) or dt(job.get('completed_at')) or fallback
    start=dt(job.get('started_at'))
    elapsed=number(get('duration_sec','elapsed_sec'))
    if elapsed is None and start: elapsed=max(0,(finish-start).total_seconds())
    typ=clean(job.get('type') or job.get('tool') or 'Unknown')
    engine=clean(get('engine','backend','inference_engine'))
    checkpoint=clean(get('checkpoint','checkpoint_path','model_path','model','diffusion_model'))
    # Windows path basename, also works when reading on Linux.
    checkpoint=re.split(r'[/\\]',checkpoint)[-1]
    identity=(typ+' '+engine).lower()
    tool=other_tool(job)
    if tool in ('Planner','Assembly','Music Clip assembly'):
        category='Other / unclassified'
        typ=tool
    elif any(x in identity for x in PROCESS): category='Media processing'
    elif any(x in identity for x in IMAGE): category='AI image'
    elif any(x in identity for x in MUSIC): category='AI music'
    elif any(x in identity for x in VIDEO): category='AI video'
    else: category='Other / unclassified'
    if category in ('Other / unclassified','Media processing') and tool:
        typ=tool
    files=job.get('files') or []
    if isinstance(files,str): files=[files]
    if not isinstance(files,(list,tuple)): files=[]
    files={str(f).lower() for f in files if isinstance(f,str) and f}
    if not files and isinstance(job.get('produced'),str): files={job['produced'].lower()}
    images=sum(Path(f).suffix in IMAGE_EXT for f in files) if status=='done' and category=='AI image' else 0
    tracks=sum(Path(f).suffix in AUDIO_EXT for f in files) if status=='done' and category=='AI music' else 0
    frames=number(get('frames','num_frames','frame_count','video_frames')) if status=='done' and category=='AI video' else None
    fps=number(get('fps','frame_rate'))
    seconds=frames/fps if frames is not None and fps else None
    # Reused IDs on a later execution are distinct; repeated observations are not.
    if start: jid += '@'+start.isoformat(timespec='seconds')
    return (jid,finish.isoformat(timespec='seconds'),status,category,typ,engine or 'Not reported',checkpoint or 'Not reported',elapsed,images,tracks,frames,seconds)

SCHEMA='''CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, finished TEXT, status TEXT, category TEXT, tool TEXT, engine TEXT, checkpoint TEXT, elapsed REAL, images INTEGER, tracks INTEGER, frames REAL, video_seconds REAL)'''

def connect():
    DB.parent.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(DB,timeout=10)
    c.execute(SCHEMA)
    return c

def collect(folders, include_archive=False):
    rows=[]
    for key in ('done','failed','cancelled','canceled'):
        folder=folders.get(key)
        if not folder: continue
        from itertools import chain
        live=Path(folder).glob('*.json')
        archived=(Path(folder)/'old_jobs').glob('*.json') if include_archive else ()
        for path in chain(live,archived):
            if path.name.startswith('_') or path.name.endswith(('.progress.json','.meta.json')): continue
            try:
                job=json.loads(path.read_text(encoding='utf-8-sig'))
                if not isinstance(job,dict): continue
                if key in ('cancelled','canceled'): job['status']='cancelled'
                row=extract(job,key,datetime.fromtimestamp(path.stat().st_mtime))
                if row: rows.append(row)
            except (OSError,ValueError,TypeError): continue
    with connect() as c:
        # One record per queue job ID; the archive survives removal of queue manifests.
        c.executemany("INSERT OR IGNORE INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",rows)
        # Reclassify retained assembly manifests that used MiniMax's queue type.
        c.executemany("UPDATE jobs SET tool=?, category=?, frames=NULL, video_seconds=NULL WHERE id=? AND tool<>?",
                      [(r[4],r[3],r[0],r[4]) for r in rows if r[4] in ("Planner","Assembly","Music Clip assembly")])
        c.commit()

def report(period):
    now=datetime.now(); day=now.replace(hour=0,minute=0,second=0,microsecond=0)
    start={'Today':day,'This week':day-timedelta(days=day.weekday()),'This month':day.replace(day=1),'This year':day.replace(month=1,day=1)}.get(period)
    with connect() as c:
        c.row_factory=sqlite3.Row
        rows=[dict(r) for r in c.execute('SELECT * FROM jobs WHERE finished >= ? ORDER BY finished', (start.isoformat() if start else '',))]
    for row in rows:
        kind=row["tool"].lower()
        if kind in ("planner","planner_generate","planner_pipeline"):
            row.update(tool="Planner", category="Other / unclassified")
        elif "assembl" in kind:
            row.update(tool="Music Clip assembly" if "music" in kind else "Assembly",category="Other / unclassified")
    return rows

def duration(sec):
    if sec is None: return 'Not reported'
    sec=int(sec); h,rest=divmod(sec,3600); m,s=divmod(rest,60)
    return f'{h:,}h {m:02d}m' if h else f'{m}m {s:02d}s'

class Collector(QtCore.QObject):
    ready=QtCore.Signal(str)
    def __init__(self,root):
        super().__init__(root); self.root=root; self.busy=False; self.again=False; self.error=''
        self.archive_checked=False
        self.folders={k:ROOT/'jobs'/k for k in ('done','failed','cancelled','canceled')}
        self.watcher=QtCore.QFileSystemWatcher(self)
        self.watcher.directoryChanged.connect(self.schedule)
        self.timer=QtCore.QTimer(self); self.timer.setSingleShot(True); self.timer.setInterval(500); self.timer.timeout.connect(self.run)
        self.ready.connect(self.finished)
        self.schedule()
    def schedule(self,*_):
        if self.busy: self.again=True
        else: self.timer.start()
    def run(self):
        if self.busy: self.again=True; return
        self.busy=True
        for path in [ROOT/'jobs',*self.folders.values()]:
            if path.is_dir() and str(path) not in self.watcher.directories(): self.watcher.addPath(str(path))
        def task():
            error=''
            try:
                collect(self.folders, include_archive=not self.archive_checked)
                self.archive_checked=True
            except Exception as exc: error=str(exc); LOG.exception('Production statistics collection failed')
            try: self.ready.emit(error)
            except RuntimeError: pass
        threading.Thread(target=task,daemon=True,name='FV production statistics').start()
    def finished(self,error):
        self.busy=False; self.error=error
        if self.again: self.again=False; self.schedule()

class ActivityChart(W.QWidget):
    """Small theme-aware stacked daily chart, drawn only when Qt repaints it."""
    def __init__(self):
        super().__init__(); self.days=[]; self.setMinimumHeight(190)
    def set_days(self, days):
        self.days=days[-30:]; self.update()
    def paintEvent(self,event):
        p=QtGui.QPainter(self); p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        pal=self.palette(); fg=pal.color(QtGui.QPalette.ColorRole.WindowText)
        colors=[QtGui.QColor('#42a6df'),QtGui.QColor('#55bf8c'),QtGui.QColor('#a58bd8'),QtGui.QColor('#cda45c')]
        p.setPen(fg)
        if not self.days:
            p.drawText(self.rect(),QtCore.Qt.AlignmentFlag.AlignCenter,'No completed jobs in this period'); p.end(); return
        x0=32; y0=22; bottom=self.height()-30; w=max(1,self.width()-x0-12); h=max(1,bottom-y0)
        peak=max(1,max(sum(v) for _,v in self.days)); step=w/len(self.days)
        p.drawText(2,y0+4,str(peak)); p.drawText(2,bottom,'0'); p.drawLine(x0,bottom,self.width()-10,bottom)
        for i,(day,values) in enumerate(self.days):
            y=float(bottom); x=x0+i*step+step*.15
            for value,color in zip(values,colors):
                height=h*value/peak
                if height>0: p.fillRect(QtCore.QRectF(x,y-height,max(1.,step*.7),height),color)
                y-=height
            if len(self.days)<=7 or i in (0,len(self.days)-1) or i%7==0:
                p.drawText(QtCore.QRectF(x0+i*step,bottom+3,max(step,42),22),QtCore.Qt.AlignmentFlag.AlignLeft,day[5:])
        p.end()

class Dashboard(W.QDialog):
    def __init__(self,root,collector):
        super().__init__(root); self.collector=collector; self.setWindowTitle('FrameVision — Production statistics'); self.resize(1000,760)
        layout=W.QVBoxLayout(self); top=W.QHBoxLayout(); layout.addLayout(top)
        self.period=W.QComboBox(); self.period.addItems(['Today','This week','This month','This year','Lifetime']); self.period.setCurrentText('Lifetime'); top.addWidget(self.period)
        refresh=W.QPushButton('Refresh'); refresh.clicked.connect(collector.schedule); top.addWidget(refresh); top.addStretch(1)
        full=W.QPushButton('Maximize / restore'); full.clicked.connect(lambda:self.showNormal() if self.isMaximized() else self.showMaximized()); top.addWidget(full)
        scroll=W.QScrollArea(); scroll.setWidgetResizable(True); scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOn); layout.addWidget(scroll,1)
        content=W.QWidget(); scroll.setWidget(content); body=W.QVBoxLayout(content)
        self.note=W.QLabel(); self.note.setWordWrap(True); body.addWidget(self.note)
        self.cards={}; grid=W.QGridLayout(); body.addLayout(grid)
        for i,name in enumerate(('Successful jobs','Failed jobs','Cancelled jobs','Processing time','AI image jobs','Reported images','AI video jobs','Requested AI frames','Requested AI video length','AI music jobs','Reported music tracks','Media processing jobs','Planner jobs','Assembly jobs','Other tools')):
            box=W.QGroupBox(name); v=W.QVBoxLayout(box); label=W.QLabel('—'); f=label.font(); f.setPointSize(max(16,f.pointSize()+7)); f.setBold(True); label.setFont(f); v.addWidget(label); grid.addWidget(box,i//3,i%3); self.cards[name]=label
        self.other=W.QTableWidget(0,5)
        self.other.setHorizontalHeaderLabels(['Finished','Tool','Status','Processing time','Job ID'])
        self.other.setMinimumHeight(220)
        body.addWidget(W.QLabel('Other and media processing jobs · newest first'))
        body.addWidget(self.other)
        self.chart=ActivityChart(); body.addWidget(W.QLabel('Daily activity — last 30 recorded days')); body.addWidget(self.chart); body.addWidget(W.QLabel('Blue: AI image   Green: AI video   Purple: AI music   Gold: other / processing'))
        self.activity=W.QTableWidget(0,5); self.activity.setHorizontalHeaderLabels(['Date','AI images','AI video','AI music','Other / processing']); self.activity.setMinimumHeight(220); body.addWidget(W.QLabel('Production activity (successful jobs)')); body.addWidget(self.activity)
        self.models=W.QTableWidget(0,5); self.models.setHorizontalHeaderLabels(['Tool','Backend','Checkpoint','Jobs','Processing time']); self.models.setMinimumHeight(240); body.addWidget(W.QLabel('Model and backend usage (successful jobs)')); body.addWidget(self.models)
        for t in (self.other,self.activity,self.models):
            t.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers); t.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch); t.setAlternatingRowColors(True)
        close=W.QPushButton('Close'); close.clicked.connect(self.accept); layout.addWidget(close)
        self.period.currentTextChanged.connect(self.refresh); collector.ready.connect(self.refresh); self.refresh(); collector.schedule()
    def fill(self,table,rows):
        table.setSortingEnabled(False); table.setRowCount(len(rows))
        for i,row in enumerate(rows):
            for j,value in enumerate(row):
                item=W.QTableWidgetItem(); item.setData(QtCore.Qt.ItemDataRole.DisplayRole,value); table.setItem(i,j,item)
        table.setSortingEnabled(True)
    def refresh(self,*_):
        try: rows=report(self.period.currentText())
        except Exception as exc: self.note.setText(str(exc)); return
        done=[r for r in rows if r['status']=='done']; counts=Counter(r['category'] for r in done)
        def total(key):
            known=[r[key] for r in done if r[key] is not None]; return sum(known) if known else None
        elapsed=[r['elapsed'] for r in rows if r['elapsed'] is not None]
        vals=(len(done),sum(r['status']=='failed' for r in rows),sum(r['status']=='cancelled' for r in rows),duration(sum(elapsed) if elapsed else None),counts['AI image'],total('images') or 0,counts['AI video'],total('frames'),duration(total('video_seconds')),counts['AI music'],total('tracks') or 0,counts['Media processing'])
        planner=sum(r['tool']=='Planner' for r in done)
        assembly=sum(r['tool'] in ('Assembly','Music Clip assembly') for r in done)
        vals += (planner,assembly,counts['Other / unclassified']-planner-assembly)
        self.fill(self.other,[(r['finished'].replace('T',' '),r['tool'],r['status'].capitalize(),
                               duration(r['elapsed']),r['id'].split('@')[0]) for r in reversed(rows)
                              if r['category'] in ('Other / unclassified','Media processing')])
        self.other.sortItems(0,QtCore.Qt.SortOrder.DescendingOrder)
        for (name,label),value in zip(self.cards.items(),vals): label.setText('Not reported' if value is None else f'{int(value):,}' if isinstance(value,(int,float)) else str(value))
        self.note.setText('Tool totals count successful runs. The job log includes failures and cancellations. Counts are reported outputs; video frames and length are requested, not measured. Processing time is elapsed job time, not measured GPU utilization. Unrecognized jobs are not counted as AI generation.'+ ('\nCollection error: '+self.collector.error if self.collector.error else ''))
        days=defaultdict(Counter); models=defaultdict(list)
        for r in done:
            days[r['finished'][:10]][r['category']]+=1; models[(r['tool'],r['engine'],r['checkpoint'])].append(r)
        self.chart.set_days([(d,[c['AI image'],c['AI video'],c['AI music'],c['Media processing']+c['Other / unclassified']]) for d,c in sorted(days.items())])
        self.fill(self.activity,[(d,c['AI image'],c['AI video'],c['AI music'],c['Media processing']+c['Other / unclassified']) for d,c in sorted(days.items(),reverse=True)])
        self.fill(self.models,[(*k,len(v),duration(sum(x['elapsed'] or 0 for x in v))) for k,v in sorted(models.items(),key=lambda kv:-len(kv[1]))])

def ensure_collector(root):
    """Keep one application-owned collector, shared by both queue interfaces."""
    if getattr(root, '_fv_production_collector', None) is None:
        root._fv_production_collector = Collector(root)
    return root._fv_production_collector


def create_button(root, parent=None):
    collector = ensure_collector(root)
    button = W.QPushButton('Production statistics…', parent)
    button.setObjectName('fvProductionStatsButton')
    button.setToolTip('Open persistent production statistics and model usage.')
    button.clicked.connect(lambda: Dashboard(root, collector).exec())
    return button


def install(root, content):
    # Retain the old helper API for compatibility with external callers.
    if content.findChild(W.QPushButton, 'fvProductionStatsButton') is not None:
        return
    content.layout().insertWidget(1, create_button(root, content))
