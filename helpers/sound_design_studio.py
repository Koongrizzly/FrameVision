"""FrameVision non-destructive audio arrangement and FFmpeg rendering."""
import sys, json, copy, math, tempfile, subprocess, shutil, os, array
from pathlib import Path
from PySide6.QtCore import Qt, QProcess, QUrl, QTimer, QRectF, Signal
from PySide6.QtGui import QPainter, QColor, QPen
from PySide6.QtWidgets import (QApplication,QWidget,QVBoxLayout,QHBoxLayout,QGridLayout,QLabel,QPushButton,QFileDialog,QMessageBox,QTableWidget,QTableWidgetItem,QHeaderView,QDoubleSpinBox,QComboBox,QCheckBox,QScrollArea,QSlider,QAbstractItemView,QGroupBox,QInputDialog)
from PySide6.QtMultimedia import QMediaPlayer,QAudioOutput
class QuietDouble(QDoubleSpinBox):
    def wheelEvent(self,e): e.ignore()

ROOT=Path(__file__).resolve().parent.parent
SAVE=ROOT/'presets'/'setsave'/'sound_design_studio.json'
OUT=ROOT/'output'/'audio'/'sound_design'

def binary(name):
    for p in (ROOT/'presets'/'bin'/(name+'.exe'),ROOT/'presets'/'bin'/name,ROOT/'presets'/'bin'/'bin'/(name+'.exe')):
        if p.is_file(): return str(p)
    return shutil.which(name)

def probe(path):
    exe=binary('ffprobe')
    if not exe: raise RuntimeError('ffprobe not found in presets/bin')
    kwargs={'creationflags':0x08000000} if sys.platform=='win32' else {}
    result=subprocess.run([exe,'-v','error','-select_streams','a:0','-show_entries','stream=duration:format=duration','-of','json',str(path)],capture_output=True,text=True,timeout=15,**kwargs)
    data=json.loads(result.stdout or '{}'); streams=data.get('streams',[])
    if not streams: raise ValueError('No audio stream: '+str(path))
    for val in (streams[0].get('duration'),data.get('format',{}).get('duration')):
        try:
            d=float(val)
            if math.isfinite(d) and d>0: return d
        except (ValueError,TypeError): pass
    raise ValueError('Unknown audio duration: '+str(path))

def new_clip(path,duration):
    return dict(path=str(path),duration=duration,start=0.,trim=0.,length=duration,gain=0.,pan=0.,speed=1.,pitch=0.,fadein=0.,fadeout=0.,bass=0.,treble=0.,echo=False,reverb=False,chorus=False,distort=False,denoise=False,compress=False,normalize=False,mute=False,solo=False)

def n(x): return f'{float(x):.6f}'
def clip_seconds(c): return c['length']/c['speed']
def render_args(clips,target,limit=True):
    active=[c for c in clips if not c['mute'] and (not any(x['solo'] and not x['mute'] for x in clips) or c['solo'])]
    if not active: raise ValueError('No audible clips.')
    args=['-hide_banner','-nostdin','-y']; filters=[]; labels=[]
    for i,c in enumerate(active):
        if not Path(c['path']).is_file(): raise ValueError('Missing source: '+c['path'])
        args+=['-i',c['path']]; duration=clip_seconds(c); pitch=2**(c['pitch']/12)
        f=[f"atrim=start={n(c['trim'])}:duration={n(c['length'])}",'asetpts=PTS-STARTPTS','aformat=sample_rates=48000:channel_layouts=stereo']
        if pitch!=1: f += [f'asetrate={round(48000*pitch)}','aresample=48000']
        tempo=c['speed']/pitch
        while tempo<.5: f.append('atempo=0.5'); tempo/=.5
        while tempo>2: f.append('atempo=2'); tempo/=2
        f.append('atempo='+n(tempo))
        if c.get('denoise'): f.append('afftdn=nf=-25')
        if c.get('distort'): f+=['volume=12dB','asoftclip=type=tanh','volume=-9dB']
        if c.get('chorus'): f.append('chorus=0.6:0.8:35|45:0.4|0.3:0.25|0.3:2|2.3')
        if c['bass']: f.append('bass=g='+n(c['bass']))
        if c['treble']: f.append('treble=g='+n(c['treble']))
        if c['compress']: f.append('acompressor=threshold=0.125:ratio=4:attack=10:release=100')
        if c['normalize']: f.append('dynaudnorm=f=150:g=7')
        f+=['volume='+n(c['gain'])+'dB',f"pan=stereo|c0={n(min(1,1-c['pan']))}*c0|c1={n(min(1,1+c['pan']))}*c1"]
        if c['fadein']: f.append('afade=t=in:d='+n(min(duration,c['fadein'])))
        if c['fadeout']: f.append('afade=t=out:st='+n(max(0,duration-c['fadeout']))+':d='+n(min(duration,c['fadeout'])))
        if c.get('reverb'): f.append('aecho=0.85:0.75:43|71|113|173|251|347:0.32|0.25|0.18|0.12|0.08|0.04')
        if c['echo']: f.append('aecho=0.8:0.7:180|360:0.35|0.18')
        f.append(f"adelay={round(c['start']*1000)}:all=1")
        label=f'[a{i}]'; filters.append(f'[{i}:a:0]'+','.join(f)+label); labels.append(label)
    filters.append(''.join(labels)+f'amix=inputs={len(labels)}:duration=longest:normalize=0'+(',alimiter=limit=0.95:level=0' if limit else '')+'[mix]')
    codec={'.wav':['-c:a','pcm_s16le'],'.mp3':['-c:a','libmp3lame','-b:a','320k'],'.flac':['-c:a','flac'],'.ogg':['-c:a','libvorbis','-q:a','6']}[Path(target).suffix.lower()]
    return args+['-filter_complex',';'.join(filters),'-map','[mix]','-vn','-ar','48000']+codec+[str(target)]

class Timeline(QWidget):
    selected=Signal(int); moved=Signal(int,float); seek=Signal(float)
    def __init__(self,studio):
        super().__init__(); self.studio=studio; self.drag=None; self.offset=0; self.preview_position=0; self.setMinimumHeight(190)
    def span(self): return max(5,max((c['start']+clip_seconds(c)+(.36 if c['echo'] else 0) for c in self.studio.clips),default=0)*1.1)
    def scale(self): return max(1,self.width()-160)/self.span()
    def refresh(self): self.setMinimumHeight(max(190,36+len(self.studio.clips)*43)); self.update()
    def paintEvent(self,e):
        p=QPainter(self); p.fillRect(self.rect(),QColor('#18212b')); scale=self.scale(); step=max(.1,10**math.floor(math.log10(80/scale))); step=step*math.ceil(80/(scale*step)); t=0
        while 150+t*scale<self.width():
            x=int(150+t*scale); p.setPen(QColor('#344454')); p.drawLine(x,24,x,self.height()); p.setPen(QColor('#b9c9d6')); p.drawText(x+3,17,f'{t:g}s'); t+=step
        for i,c in enumerate(self.studio.clips):
            y=30+i*43; p.setPen(QColor('#cbd5df')); p.drawText(5,y+22,Path(c['path']).name[:21]); x=150+c['start']*scale; w=max(3,clip_seconds(c)*scale); rect=QRectF(x,y,w,35); p.fillRect(rect,QColor('#357d85' if i==self.studio.row() else '#34566e')); p.setPen(QColor('#99e5df' if not c['mute'] else '#78838b'))
            peaks=self.studio.peaks.get(c['path'],[])
            if peaks:
                lo=int(c['trim']/c['duration']*len(peaks)); hi=max(lo+1,int((c['trim']+c['length'])/c['duration']*len(peaks))); view=peaks[lo:hi]
                for j,a in enumerate(view):
                    xx=int(x+j*w/max(1,len(view))); h=int(a*15); p.drawLine(xx,y+17-h,xx,y+17+h)
            p.drawRect(rect)
        p.setPen(QPen(QColor('#ffdb81'),2)); x=int(150+self.preview_position*scale); p.drawLine(x,23,x,self.height())
    def mousePressEvent(self,e):
        x,y=e.position().x(),e.position().y(); i=int((y-30)//43)
        if y<30: self.seek.emit(max(0,(x-150)/self.scale())); return
        if 0<=i<len(self.studio.clips):
            self.selected.emit(i); c=self.studio.clips[i]; start=150+c['start']*self.scale()
            if start<=x<=start+clip_seconds(c)*self.scale(): self.drag=i; self.offset=x-start
    def mouseReleaseEvent(self,e):
        if self.drag is not None:
            start=max(0,(e.position().x()-150-self.offset)/self.scale()); i=self.drag; self.drag=None
            if abs(start-self.studio.clips[i]['start'])>.005:self.moved.emit(i,start)

class SoundDesignStudio(QWidget):
    def __init__(self,parent=None):
        super().__init__(parent); self.setWindowTitle('FrameVision | Sound Design Studio'); self.clips=[]; self.history=[]; self.future=[]; self.peaks={}; self.project=None; self.busy=False; self.loading=False; self.preview_valid=False; self.temp=tempfile.TemporaryDirectory(prefix='fv_audio_'); self.target=None; self.mode=None; self.batch=[]; self.batch_done=0; self.batch_failed=[]; self.batch_total=0; self.setAcceptDrops(True)
        self.proc=QProcess(self); self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels); self.proc.readyReadStandardOutput.connect(self.read_log); self.proc.finished.connect(self.finished); self.proc.errorOccurred.connect(self.error)
        self.player=QMediaPlayer(self); self.audio=QAudioOutput(self); self.player.setAudioOutput(self.audio); self.audio.setVolume(.75)
        self.player.positionChanged.connect(self.position); self.player.durationChanged.connect(lambda d:self.seek.setRange(0,d)); self.player.errorOccurred.connect(lambda *_:self.status.setText(self.player.errorString()))
        outer=QVBoxLayout(self); title=QLabel('Sound Design Studio  /  Arrange • Process • Export'); title.setStyleSheet('font-size:24px;font-weight:bold;color:#65c9c4'); outer.addWidget(title)
        bar=QHBoxLayout(); outer.addLayout(bar)
        for label,fn in [('New',self.new),('Open project',self.open_project),('Save project',self.save_project),('Undo',self.undo),('Redo',self.redo),('Import audio / video',self.add),('Import SFX',lambda:self.add(ROOT/'output'/'audio'/'sfxgen'))]: bar.addWidget(self.button(label,fn))
        self.scroll=QScrollArea(); self.scroll.setWidgetResizable(True); self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn); outer.addWidget(self.scroll,1); body=QWidget(); self.scroll.setWidget(body); l=QVBoxLayout(body)
        self.table=QTableWidget(0,6); self.table.setHorizontalHeaderLabels(['Source','Start (s)','Trim (s)','Length (s)','Gain (dB)','State']); self.table.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeMode.Stretch); self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows); self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection); self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers); self.table.setMinimumHeight(165); self.table.itemSelectionChanged.connect(self.load_controls); l.addWidget(self.table)
        row=QHBoxLayout(); l.addLayout(row)
        for label,fn in [('Duplicate',self.duplicate),('Split at playhead',self.split),('Remove',self.remove),('Move up',lambda:self.reorder(-1)),('Move down',lambda:self.reorder(1))]: row.addWidget(self.button(label,fn))
        row.addWidget(QLabel('Timeline zoom')); self.zoom=QSlider(Qt.Orientation.Horizontal); self.zoom.setRange(100,400); self.zoom.setValue(100); row.addWidget(self.zoom)
        self.timeline=Timeline(self); self.timeline.selected.connect(self.table.selectRow); self.timeline.moved.connect(self.move); self.timeline.seek.connect(self.timeline_seek); self.timeline_scroll=QScrollArea(); self.timeline_scroll.setWidgetResizable(True); self.timeline_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded); self.timeline_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff); self.timeline_scroll.setWidget(self.timeline); self.zoom.valueChanged.connect(self.resize_timeline); l.addWidget(self.timeline_scroll)
        group=QGroupBox('Selected clip • non-destructive settings'); grid=QGridLayout(group); self.controls={}
        specs=[('start','Timeline start (s)',0,86400,.1),('trim','Source in (s)',0,86400,.1),('length','Source length (s)',.001,86400,.1),('gain','Gain (dB)',-60,24,1),('pan','Pan L/R',-1,1,.1),('speed','Tempo multiplier',.25,4,.05),('pitch','Pitch (semitones)',-12,12,1),('fadein','Fade in (s)',0,86400,.1),('fadeout','Fade out (s)',0,86400,.1),('bass','Bass (dB)',-20,20,1),('treble','Treble (dB)',-20,20,1)]
        for i,(key,label,lo,hi,step) in enumerate(specs):
            w=QuietDouble(); w.setDecimals(3); w.setRange(lo,hi); w.setSingleStep(step); w.editingFinished.connect(self.apply_controls); self.controls[key]=w; grid.addWidget(QLabel(label),i//3,(i%3)*2); grid.addWidget(w,i//3,(i%3)*2+1)
        for i,(key,label) in enumerate([('echo','Echo'),('reverb','Room / reverb-like'),('chorus','Chorus'),('distort','Soft distortion'),('denoise','Noise reduction'),('compress','Compressor'),('normalize','Dynamic normalization'),('mute','Mute'),('solo','Solo')]):
            w=QCheckBox(label); w.toggled.connect(self.apply_controls); self.controls[key]=w; grid.addWidget(w,4+i//3,(i%3)*2,1,2)
        self.clip_group=group; l.addWidget(group); l.addStretch()
        transport=QHBoxLayout(); outer.addLayout(transport); transport.addWidget(self.button('Render preview',self.preview)); transport.addWidget(self.button('Play / Pause',self.play)); transport.addWidget(self.button('Stop',self.player.stop)); self.loop=QCheckBox('Loop'); self.loop.toggled.connect(lambda v:self.player.setLoops(-1 if v else 1)); transport.addWidget(self.loop); self.seek=QSlider(Qt.Orientation.Horizontal); self.seek.sliderMoved.connect(self.player.setPosition); transport.addWidget(self.seek,1); self.clock=QLabel('0.00 s'); transport.addWidget(self.clock); self.volume=QSlider(Qt.Orientation.Horizontal); self.volume.setRange(0,100); self.volume.setValue(75); self.volume.setMaximumWidth(110); self.volume.valueChanged.connect(lambda v:self.audio.setVolume(v/100)); transport.addWidget(QLabel('Volume')); transport.addWidget(self.volume)
        bottom=QHBoxLayout(); outer.addLayout(bottom); self.status=QLabel('Import audio, arrange clips, then render a preview.'); self.status.setWordWrap(True); bottom.addWidget(self.status,1); self.limit=QCheckBox('Master limiter'); self.limit.setChecked(True); self.limit.toggled.connect(self.invalidate); bottom.addWidget(self.limit); bottom.addWidget(self.button('Export mix',self.export)); bottom.addWidget(self.button('Export selected',lambda:self.export(True))); bottom.addWidget(self.button('Batch process folder',self.batch_process)); self.cancel=self.button('Cancel render',self.cancel_render); self.cancel.setEnabled(False); bottom.addWidget(self.cancel)
        self.timer=QTimer(self); self.timer.setInterval(60000); self.timer.timeout.connect(self.autosave); self.timer.start(); self.restore(); self.refresh()
    def button(self,text,fn):
        b=QPushButton(text); b.clicked.connect(lambda checked=False:fn()); return b
    def row(self): return self.table.currentRow()
    def checkpoint(self): self.history.append(copy.deepcopy(self.clips)); self.history=self.history[-50:]; self.future.clear(); self.invalidate()
    def invalidate(self,*_): self.preview_valid=False; self.player.stop(); self.player.setSource(QUrl()); self.status.setText('Mix changed — render a new preview.')
    def refresh(self,index=None):
        if index is None:index=self.row()
        self.loading=True; self.table.setRowCount(len(self.clips))
        for i,c in enumerate(self.clips):
            for j,v in enumerate([Path(c['path']).name,f"{c['start']:.3f}",f"{c['trim']:.3f}",f"{c['length']:.3f}",f"{c['gain']:.1f}",'Muted' if c['mute'] else 'Solo' if c['solo'] else 'Active']):
                item=QTableWidgetItem(v); item.setToolTip(c['path']); self.table.setItem(i,j,item)
        if self.clips:self.table.selectRow(max(0,min(index,len(self.clips)-1)))
        self.loading=False; self.load_controls(); self.timeline.refresh(); self.resize_timeline()
    def resize_timeline(self,*_):
        if not hasattr(self,'timeline_scroll'):return
        self.timeline.setMinimumWidth(max(500,round(max(500,self.timeline_scroll.viewport().width())*self.zoom.value()/100)))
        self.timeline_scroll.setFixedHeight(max(215,self.timeline.minimumHeight()+25)); self.timeline.update()
    def resizeEvent(self,e):
        super().resizeEvent(e)
        if hasattr(self,'timeline_scroll'):QTimer.singleShot(0,self.resize_timeline)
    def load_controls(self):
        if self.loading:return
        self.loading=True; i=self.row(); valid=0<=i<len(self.clips); self.clip_group.setEnabled(valid)
        if valid:
            c=self.clips[i]
            for k,w in self.controls.items():
                if isinstance(w,QCheckBox):w.setChecked(c[k])
                else:w.setValue(c[k])
        self.loading=False; self.timeline.update()
    def apply_controls(self,*_):
        i=self.row()
        if self.loading or self.busy or not 0<=i<len(self.clips):return
        c=self.clips[i]; d=dict(c)
        for k,w in self.controls.items():d[k]=w.isChecked() if isinstance(w,QCheckBox) else w.value()
        d['trim']=min(d['trim'],max(0,d['duration']-.001)); d['length']=min(d['length'],d['duration']-d['trim'])
        if d!=c:self.checkpoint(); self.clips[i]=d; self.refresh(i)
    def add(self,folder=None):
        if self.busy:return
        files,_=QFileDialog.getOpenFileNames(self,'Import audio or video',str(folder or OUT),'Media (*.wav *.mp3 *.flac *.ogg *.m4a *.aac *.opus *.mp4 *.mkv *.mov *.webm *.avi);;All files (*)')
        self.import_files(files)
    def dragEnterEvent(self,e):
        if not self.busy and e.mimeData().hasUrls():e.acceptProposedAction()
    def dropEvent(self,e):
        if not self.busy:
            self.import_files([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile() and Path(u.toLocalFile()).is_file()]); e.acceptProposedAction()
    def import_files(self,files):
        if not files or self.busy or self.batch:return
        self.checkpoint(); errors=[]
        for f in files:
            try:
                c=new_clip(f,probe(f)); self.clips.append(c); self.load_peaks(f)
            except Exception as e:errors.append(str(e))
        self.refresh(len(self.clips)-1)
        if errors:QMessageBox.warning(self,'Import', '\n'.join(errors))
    def load_peaks(self,f):
        if f in self.peaks:return
        self.peaks[f]=[]
        exe=binary('ffmpeg')
        if not exe or not Path(f).is_file():return
        # Lightweight overview at 4 kHz; source audio is never modified.
        try:
            kwargs={'creationflags':0x08000000} if sys.platform=='win32' else {}
            result=subprocess.run([exe,'-v','error','-nostdin','-i',f,'-map','0:a:0','-vn','-t','3600','-ac','1','-ar','4000','-f','s16le','pipe:1'],capture_output=True,timeout=30,**kwargs)
            if result.returncode:return
            samples=array.array('h'); samples.frombytes(result.stdout[:len(result.stdout)//2*2])
            if sys.byteorder!='little':samples.byteswap()
            stride=max(1,math.ceil(len(samples)/600))
            self.peaks[f]=[min(1,max(abs(x) for x in samples[i:i+stride])/32768) for i in range(0,len(samples),stride)]
        except (OSError,ValueError,subprocess.TimeoutExpired):pass
    def move(self,i,start):
        if not self.busy:self.checkpoint(); self.clips[i]['start']=round(start,3); self.refresh(i)
    def duplicate(self):
        i=self.row()
        if not self.busy and 0<=i<len(self.clips):self.checkpoint(); c=dict(self.clips[i]); c['start']+=clip_seconds(c); self.clips.insert(i+1,c); self.refresh(i+1)
    def split(self):
        i=self.row()
        if self.busy or not 0<=i<len(self.clips):return
        c=self.clips[i]; offset=(self.timeline.preview_position-c['start'])*c['speed']
        if not .001<offset<c['length']-.001: self.status.setText('Click timeline ruler inside selected clip first.'); return
        self.checkpoint(); d=dict(c); d['trim']+=offset; d['length']-=offset; d['start']+=offset/c['speed']; d['fadein']=0; c['length']=offset; c['fadeout']=0; self.clips.insert(i+1,d); self.refresh(i+1)
    def remove(self):
        i=self.row()
        if not self.busy and 0<=i<len(self.clips):self.checkpoint(); self.clips.pop(i); self.refresh()
    def reorder(self,delta):
        i=self.row(); j=i+delta
        if not self.busy and 0<=i<len(self.clips) and 0<=j<len(self.clips):self.checkpoint(); self.clips[i],self.clips[j]=self.clips[j],self.clips[i]; self.refresh(j)
    def undo(self):
        if self.history and not self.busy:self.future.append(copy.deepcopy(self.clips)); self.clips=self.history.pop(); self.invalidate(); self.refresh()
    def redo(self):
        if self.future and not self.busy:self.history.append(copy.deepcopy(self.clips)); self.clips=self.future.pop(); self.invalidate(); self.refresh()
    def new(self):
        if not self.busy and QMessageBox.question(self,'New project','Clear arrangement? Source files remain unchanged.')==QMessageBox.StandardButton.Yes:self.checkpoint(); self.clips=[]; self.project=None; self.refresh()
    def data(self):return {'version':1,'clips':self.clips,'limiter':self.limit.isChecked()}
    def write(self,path):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(self.data(),indent=2),encoding='utf-8'); tmp.replace(path)
    def autosave(self):
        try:self.write(SAVE)
        except OSError as e:self.status.setText(str(e))
    def read(self,path):
        data=json.loads(Path(path).read_text(encoding='utf-8')); clips=[]
        for raw in data['clips']:
            duration=float(raw['duration'])
            if not math.isfinite(duration) or duration<=0:raise ValueError('Invalid source duration in project')
            c=new_clip(str(raw['path']),duration)
            bounds={'start':(0,86400),'trim':(0,max(0,duration-.001)),'length':(.001,duration),'gain':(-60,24),'pan':(-1,1),'speed':(.25,4),'pitch':(-12,12),'fadein':(0,86400),'fadeout':(0,86400),'bass':(-20,20),'treble':(-20,20)}
            for k,(lo,hi) in bounds.items():
                v=float(raw.get(k,c[k]))
                if not math.isfinite(v):raise ValueError('Invalid '+k+' in project')
                c[k]=min(hi,max(lo,v))
            c['length']=min(c['length'],duration-c['trim'])
            for k in ('echo','reverb','chorus','distort','denoise','compress','normalize','mute','solo'):c[k]=bool(raw.get(k,c[k]))
            clips.append(c)
        self.clips=clips; self.limit.setChecked(bool(data.get('limiter',True))); self.history.clear(); self.future.clear(); self.invalidate()
        for c in clips:self.load_peaks(c['path'])
    def restore(self):
        if SAVE.exists():
            try:self.read(SAVE)
            except Exception as e:self.status.setText('Autosave not loaded: '+str(e))
    def open_project(self):
        if self.busy:return
        p,_=QFileDialog.getOpenFileName(self,'Open project',str(OUT),'Sound project (*.json)')
        if p:
            try:self.read(p); self.project=Path(p); self.refresh()
            except Exception as e:QMessageBox.warning(self,'Open project',str(e))
    def save_project(self):
        OUT.mkdir(parents=True,exist_ok=True); p,_=QFileDialog.getSaveFileName(self,'Save project',str(self.project or OUT/'project.json'),'Sound project (*.json)')
        if p:
            try:self.write(p); self.project=Path(p); self.status.setText('Project saved: '+p)
            except OSError as e:QMessageBox.warning(self,'Save',str(e))
    def position(self,ms):
        if not self.seek.isSliderDown():self.seek.setValue(ms)
        self.timeline.preview_position=ms/1000; self.timeline.update(); self.clock.setText(f'{ms/1000:.2f} s')
    def timeline_seek(self,t):
        if self.preview_valid:self.player.setPosition(round(t*1000))
        else:self.timeline.preview_position=t; self.timeline.update(); self.clock.setText(f'{t:.2f} s')
    def play(self):
        if self.busy:return
        if not self.preview_valid:self.preview(); return
        if self.player.playbackState()==QMediaPlayer.PlaybackState.PlayingState:self.player.pause()
        else:self.player.play()
    def preview(self):
        if self.busy or self.batch:return
        self.player.stop(); self.player.setSource(QUrl()); self.preview_valid=False; self.render(self.clips,Path(self.temp.name)/'preview.wav','preview')
    def export(self,selected=False):
        if self.busy or self.batch:return
        clips=self.clips
        if selected:
            i=self.row()
            if not 0<=i<len(clips):return
            clips=[dict(clips[i],start=0,mute=False,solo=False)]
        OUT.mkdir(parents=True,exist_ok=True); p,f=QFileDialog.getSaveFileName(self,'Export audio',str(OUT/'mix.wav'),'WAV (*.wav);;MP3 (*.mp3);;FLAC (*.flac);;OGG (*.ogg)')
        if p:
            dest=Path(p)
            if dest.suffix.lower() not in ('.wav','.mp3','.flac','.ogg'):dest=dest.with_suffix({'MP3 (*.mp3)':'.mp3','FLAC (*.flac)':'.flac','OGG (*.ogg)':'.ogg'}.get(f,'.wav'))
            if any(dest.resolve()==Path(c['path']).resolve() for c in self.clips):QMessageBox.warning(self,'Export','Cannot overwrite a source audio file.'); return
            if dest.exists() and QMessageBox.question(self,'Overwrite',str(dest)+' exists. Replace?')!=QMessageBox.StandardButton.Yes:return
            self.render(clips,dest,'export')
    def batch_process(self):
        if self.busy or self.batch:return
        i=self.row()
        if not 0<=i<len(self.clips):QMessageBox.information(self,'Batch processing','Select a clip with the effects you want to apply to every file.');return
        source=QFileDialog.getExistingDirectory(self,'Batch input folder',str(OUT))
        if not source:return
        dest=QFileDialog.getExistingDirectory(self,'Batch output folder',str(OUT))
        if not dest:return
        if Path(source).resolve()==Path(dest).resolve():QMessageBox.warning(self,'Batch','Choose a different output folder to protect your original files.');return
        ext,ok=QInputDialog.getItem(self,'Batch format','Output format',['wav','mp3','flac','ogg'],0,False)
        if not ok:return
        files=sorted(p for p in Path(source).iterdir() if p.is_file() and p.suffix.lower() in ('.wav','.mp3','.flac','.ogg','.m4a','.aac','.opus'))
        if not files:QMessageBox.information(self,'Batch','No supported audio files found.');return
        self.batch_template=dict(self.clips[i]); self.batch=[]; reserved=set()
        for f in files:
            target=Path(dest)/(f.stem+'_processed.'+ext); k=2
            while target.exists() or target in reserved:target=Path(dest)/(f.stem+f'_processed_{k}.'+ext); k+=1
            reserved.add(target); self.batch.append((f,target))
        self.batch_total=len(self.batch); self.batch_done=0; self.batch_failed=[]; self.next_batch()
    def next_batch(self):
        if not self.batch:
            self.busy=False; self.scroll.setEnabled(True); self.cancel.setEnabled(False); self.status.setText(f'Batch complete: {self.batch_done} saved, {len(self.batch_failed)} failed.')
            if self.batch_failed:QMessageBox.warning(self,'Batch errors','\n'.join(self.batch_failed)[:4000])
            return
        source,target=self.batch.pop(0)
        try:
            duration=probe(source); c=dict(self.batch_template,path=str(source),duration=duration,trim=0.,length=duration,start=0.,mute=False,solo=False)
        except Exception as e:self.batch_failed.append(str(e)); QTimer.singleShot(0,self.next_batch);return
        self.render([c],target,'batch')
    def render(self,clips,dest,mode):
        exe=binary('ffmpeg')
        if not exe:
            self.batch.clear(); QMessageBox.warning(self,'FFmpeg','FFmpeg not found in presets/bin');return
        self.target=dest; self.mode=mode; self.log=''; self.cancelled=False; self.stage=None
        try:
            fd,path=tempfile.mkstemp(prefix='.fv_audio_',suffix=dest.suffix,dir=dest.parent); os.close(fd); self.stage=Path(path)
            args=render_args(clips,self.stage,self.limit.isChecked())
        except Exception as e:
            if self.stage is not None:self.stage.unlink(missing_ok=True)
            if mode=='batch':self.batch_failed.append(str(e)); QTimer.singleShot(0,self.next_batch)
            else:QMessageBox.warning(self,'Render',str(e))
            return
        self.busy=True; self.cancel.setEnabled(True); self.scroll.setEnabled(False); self.status.setText(f'Batch {self.batch_done+len(self.batch_failed)+1}/{self.batch_total}: {dest.name}' if mode=='batch' else 'Rendering audio…'); self.proc.start(exe,args)
    def read_log(self):self.log=(self.log+bytes(self.proc.readAllStandardOutput()).decode(errors='replace'))[-16000:]
    def error(self,e):
        if e==QProcess.ProcessError.FailedToStart and self.busy:self.log=self.proc.errorString(); self.finished(-1,QProcess.ExitStatus.CrashExit)
    def cancel_render(self):
        if self.busy:self.cancelled=True; self.batch.clear(); self.proc.kill()
    def finished(self,code,exit_status):
        if not self.busy:return
        self.read_log(); self.busy=False; self.cancel.setEnabled(False); self.scroll.setEnabled(True)
        try:
            if self.cancelled:self.stage.unlink(missing_ok=True); self.status.setText('Render cancelled.');return
            if code!=0 or not self.stage.exists():raise RuntimeError(self.log[-2500:] or 'FFmpeg render failed')
            self.stage.replace(self.target)
            if self.mode=='preview':self.preview_valid=True; self.player.setSource(QUrl.fromLocalFile(str(self.target))); self.player.play(); self.status.setText('Preview ready.')
            elif self.mode=='batch':self.batch_done+=1; QTimer.singleShot(0,self.next_batch)
            else:self.status.setText('Exported: '+str(self.target))
        except Exception as e:
            self.stage.unlink(missing_ok=True)
            if self.mode=='batch':self.batch_failed.append(self.target.name+': '+str(e)); QTimer.singleShot(0,self.next_batch)
            else:QMessageBox.warning(self,'Render',str(e)); self.status.setText('Render failed.')
    def closeEvent(self,e):
        if self.busy:
            if QMessageBox.question(self,'Rendering','Cancel render and close?')!=QMessageBox.StandardButton.Yes:e.ignore();return
            self.cancel_render(); self.proc.waitForFinished(3000)
        self.player.stop(); self.player.setSource(QUrl()); self.autosave(); self.temp.cleanup(); super().closeEvent(e)

if __name__=='__main__':
    app=QApplication(sys.argv[:1]); app.setStyle('Fusion'); app.setStyleSheet('QWidget {font-size:14px;} QPushButton {padding:6px 10px;} QGroupBox {font-weight:bold;margin-top:12px;padding-top:12px;}'); w=SoundDesignStudio(); w.showMaximized();
    if len(sys.argv)>1:QTimer.singleShot(0,lambda:w.import_files(sys.argv[1:]))
    sys.exit(app.exec())
