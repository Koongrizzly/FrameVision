"""FrameVision Audio Studio — portable FFmpeg mixer, no extra dependencies."""
import os, sys, json, math, shutil, tempfile, subprocess, array, uuid
from pathlib import Path
from PySide6.QtCore import Qt, QTimer, QProcess, QUrl
from PySide6.QtGui import QPainter, QPen, QColor
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QLabel, QPushButton, QLineEdit, QComboBox, QCheckBox, QDoubleSpinBox, QSpinBox, QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView, QFileDialog, QMessageBox, QTabWidget, QScrollArea, QSlider)
try:
    from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
except ImportError:
    QMediaPlayer = QAudioOutput = None
try:
    from helpers.framevision_app import ROOT, OUT_VIDEOS
except Exception:
    ROOT = Path(__file__).resolve().parent.parent
    OUT_VIDEOS = ROOT / 'output' / 'video'
ROOT = Path(ROOT)
SETTINGS = ROOT / 'presets' / 'setsave' / 'audiotool.json'
AUDIO_FILTER = 'Audio/media (*.wav *.mp3 *.flac *.m4a *.aac *.ogg *.opus *.wma *.aiff *.mp4 *.mkv *.mov *.webm);;All files (*)'


def load_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return default


def save_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)


def binary(name, override=''):
    exe = name + ('.exe' if os.name == 'nt' else '')
    for p in (override, os.environ.get('FRAMEVISION_' + name.upper()), ROOT/'presets'/'bin'/exe, ROOT/'bin'/exe, shutil.which(name)):
        if p and Path(p).is_file(): return str(p)
    return name


def probe(path, ffprobe):
    raw = subprocess.check_output([ffprobe, '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)], timeout=15, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    data = json.loads(raw)
    streams = data.get('streams', [])
    def duration(s):
        try:
            v = float(s.get('duration', 0)); return v if math.isfinite(v) and v > 0 else 0
        except (ValueError, TypeError): return 0
    audio = next((s for s in streams if s.get('codec_type') == 'audio'), None)
    video = next((s for s in streams if s.get('codec_type') == 'video' and not s.get('disposition', {}).get('attached_pic')), None)
    d = duration(data.get('format', {}))
    return dict(audio=audio is not None, video=video is not None, duration=d, audio_duration=duration(audio or {}) or d, video_duration=duration(video or {}) or d)


def track(path, role='Music'):
    return dict(path=str(path), role=role, gain=25 if role=='Music' else 100, start=0., end=0., delay=0., fadein=0., fadeout=0., loop=False, mute=False, solo=False)


def build_mix(ff, tracks, source, source_gain, source_role, duration, duck, normalize, limiter, rate, output, codec, bitrate, playlist=False, crossfade=3., master_fade=0., duck_threshold=.025, duck_ratio=8., duck_release=500., repeat_playlist=False, master_fadein=0.):
    """Compile a finite FFmpeg graph. Source is optional video; tracks carry probed lengths."""
    if duration <= 0: raise ValueError('Output duration must be positive.')
    cmd = [ff, '-hide_banner', '-nostdin', '-y']; parts=[]; labels=[]; music=[]; voices=[]
    if source: cmd += ['-i', str(source)]
    active = [t for t in tracks if not t['mute'] and (not any(x['solo'] and not x['mute'] for x in tracks) or t['solo'])]
    solo = any(t['solo'] and not t['mute'] for t in tracks)
    def add_label(label, role):
        labels.append(label)
        if role=='Music': music.append(label)
        if role=='Voice': voices.append(label)
    base = f'aresample={rate},aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS'
    if source and source_gain > 0 and not solo:
        parts.append(f'[0:a:0]{base},volume={source_gain/100}[original]'); add_label('original',source_role)
    seq=[]; seq_lengths=[]
    for n,t in enumerate(active):
        idx=n+int(bool(source)); cmd += ['-i',t['path']]
        start=float(t['start']); end=float(t['end']) or float(t['length']); length=end-start
        if length<=0 or end>float(t['length'])+.05: raise ValueError('Invalid trim: '+Path(t['path']).name)
        delay=0 if playlist else float(t['delay']); available=max(.001,duration-delay)
        looping=bool(t['loop']) and not playlist
        playlen=available if looping else length
        chain=[base, f'atrim=start={start:.6f}:end={end:.6f}', 'asetpts=PTS-STARTPTS']
        if looping:
            chain += [f'aloop=loop=-1:size={max(1,round(length*rate))}', f'atrim=duration={playlen:.6f}', 'asetpts=N/SR/TB']
        chain += [f'volume={float(t["gain"])/100:.6f}']
        fi=min(playlen,float(t['fadein'])); fo=min(playlen,float(t['fadeout']))
        if fi: chain.append(f'afade=t=in:d={fi:.6f}')
        if fo: chain.append(f'afade=t=out:st={playlen-fo:.6f}:d={fo:.6f}')
        if delay: chain.append(f'adelay={round(delay*1000)}:all=1')
        lab=f't{n}'; parts.append(f'[{idx}:a:0]'+','.join(chain)+f'[{lab}]')
        if playlist: seq.append(lab); seq_lengths.append(length)
        else: add_label(lab,t['role'])
    if seq:
        prev=seq[0]; total=seq_lengths[0]
        for j,nxt in enumerate(seq[1:],1):
            fade=min(crossfade,total/2,seq_lengths[j]/2); out=f'xf{j}'
            if fade>0: parts.append(f'[{prev}][{nxt}]acrossfade=d={fade:.6f}:c1=tri:c2=tri[{out}]')
            else: parts.append(f'[{prev}][{nxt}]concat=n=2:v=0:a=1[{out}]')
            prev=out; total+=seq_lengths[j]-fade
        if repeat_playlist and total<duration:
            parts.append(f'[{prev}]aloop=loop=-1:size={max(1,round(total*rate))},atrim=duration={duration:.6f},asetpts=N/SR/TB[playlistloop]'); prev='playlistloop'
        add_label(prev,'Music')
    def mix(ls, out):
        if len(ls)==1: parts.append(f'[{ls[0]}]anull[{out}]')
        else: parts.append(''.join(f'[{x}]' for x in ls)+f'amix=inputs={len(ls)}:duration=longest:normalize=0:dropout_transition=0[{out}]')
        return out
    if duck and music and voices:
        m=mix(music,'musicbus'); v=mix(voices,'voicebus')
        parts.append(f'[{v}]apad,atrim=duration={duration:.6f},asplit=2[voicekey][voicefinal]')
        parts.append(f'[{m}][voicekey]sidechaincompress=threshold={duck_threshold}:ratio={duck_ratio}:attack=20:release={duck_release}[ducked]')
        labels=[x for x in labels if x not in music+voices]+['ducked','voicefinal']
    if not labels: raise ValueError('No audible tracks selected.')
    final=mix(labels,'mixout'); chain=[f'apad',f'atrim=duration={duration:.6f}']
    if master_fadein: chain.append(f'afade=t=in:d={min(duration,master_fadein):.6f}')
    if master_fade:
        d=min(duration,master_fade); chain.append(f'afade=t=out:st={duration-d:.6f}:d={d:.6f}')
    if normalize: chain += ['loudnorm=I=-16:TP=-1.5:LRA=11',f'aresample={rate}']
    if limiter: chain.append('alimiter=limit=0.841395:level=false:latency=true')
    parts.append(f'[{final}]'+','.join(chain)+'[final]')
    cmd += ['-filter_complex',';'.join(parts)]
    if source and codec in ('mp4','mkv','mov','webm'):
        cmd += ['-map','0:v:0','-map','[final]']
        cmd += ['-c:v','libvpx-vp9','-crf','30','-b:v','0'] if codec=='webm' else ['-c:v','copy']
        cmd += ['-c:a','libopus' if codec=='webm' else 'aac','-b:a',str(bitrate)+'k']
    else:
        cmd += ['-map','[final]','-vn','-c:a',{'wav':'pcm_s16le','flac':'flac','mp3':'libmp3lame','m4a':'aac','opus':'libopus'}[codec]]
        if codec not in ('wav','flac'): cmd += ['-b:a',str(bitrate)+'k']
    return cmd+['-ar',str(rate),'-t',f'{duration:.6f}',str(output)]


class Waveform(QWidget):
    def __init__(self):
        super().__init__(); self.peaks=[]; self.setMinimumHeight(90)
    def paintEvent(self,event):
        p=QPainter(self); w=self.width(); h=self.height(); p.fillRect(self.rect(),self.palette().base())
        p.setPen(QPen(self.palette().mid().color())); p.drawLine(0,h//2,w,h//2)
        p.setPen(QPen(QColor('#65b8cf'),1))
        for i,(lo,hi) in enumerate(self.peaks):
            x=int(i*w/max(1,len(self.peaks))); p.drawLine(x,int(h/2-hi*h*.45),x,int(h/2-lo*h*.45))
        if not self.peaks: p.setPen(self.palette().text().color()); p.drawText(self.rect(),Qt.AlignCenter,'Select a track to inspect its waveform')
    def set_samples(self,raw):
        samples=array.array('h'); samples.frombytes(raw[:len(raw)//2*2]); step=max(1,len(samples)//1000)
        self.peaks=[(min(samples[i:i+step])/32768,max(samples[i:i+step])/32768) for i in range(0,len(samples),step)]; self.update()


class AudioStudio(QWidget):
    def __init__(self,pane):
        super().__init__(pane); self.pane=pane; self.cfg=load_json(SETTINGS,{}); self.tracks=[]; self.cache={}; self.wave_cache={}; self.loading=False; self.proc=None; self.waveproc=None; self.preview_file=None; self.temp=tempfile.TemporaryDirectory(prefix='fv_audio_'); self.pending=''; self.last_dir=self.cfg.get('last_dir','')
        self.player=QMediaPlayer(self) if QMediaPlayer else None
        if self.player:
            self.audio_output=QAudioOutput(self); self.player.setAudioOutput(self.audio_output)
        root=QVBoxLayout(self); self.tabs=QTabWidget(); root.addWidget(self.tabs,1)
        self.mix=self.page('Mixer'); self.playlist=self.page('Playlist'); self.tools=self.page('Audio tools'); self.settings=self.page('Settings')
        self.make_mixer(); self.make_playlist(); self.make_tools(); self.make_settings()
        bottom=QHBoxLayout(); self.status=QLabel('Ready'); self.status.setWordWrap(True); root.addWidget(self.status)
        self.preview=QPushButton('Preview mix'); self.listen=QPushButton('Play / pause'); self.stop=QPushButton('Stop'); self.export=QPushButton('Export mix'); self.cancel=QPushButton('Cancel processing'); self.cancel.setEnabled(False)
        for b in (self.preview,self.listen,self.stop,self.cancel,self.export): bottom.addWidget(b)
        root.addLayout(bottom); self.seek=QSlider(Qt.Horizontal); self.seek.setRange(0,0); root.addWidget(self.seek); self.clock=QLabel('00:00 / 00:00'); root.addWidget(self.clock)
        self.preview.clicked.connect(lambda:self.render(True)); self.export.clicked.connect(lambda:self.render(False)); self.listen.clicked.connect(self.toggle_play); self.stop.clicked.connect(self.stop_play); self.cancel.clicked.connect(self.cancel_job)
        if self.player:
            self.player.durationChanged.connect(lambda d:self.seek.setRange(0,d)); self.player.positionChanged.connect(self.position); self.seek.sliderMoved.connect(self.player.setPosition); self.player.errorOccurred.connect(lambda *_:self.status.setText(self.player.errorString()))
        else: self.listen.setEnabled(False); self.preview.setEnabled(False); self.status.setText('Qt multimedia unavailable; export remains available.')
        self.mode.currentTextChanged.connect(self.sync_mode); self.duration_mode.currentTextChanged.connect(self.sync_mode); self.tabs.currentChanged.connect(self.tab_changed); self.restore(self.cfg.get('project',{})); self.timer=QTimer(self); self.timer.setSingleShot(True); self.timer.setInterval(400); self.timer.timeout.connect(self.persist)
        for w in self.findChildren(QWidget):
            if isinstance(w,(QComboBox,QSpinBox,QDoubleSpinBox,QSlider)): w.installEventFilter(self)
            if isinstance(w,(QSpinBox,QDoubleSpinBox)): w.valueChanged.connect(self.changed)
            elif isinstance(w,QComboBox): w.currentIndexChanged.connect(self.changed)
            elif isinstance(w,QCheckBox): w.toggled.connect(self.changed)
            elif isinstance(w,QLineEdit): w.textChanged.connect(self.changed)
        self.sync_mode(); self.destroyed.connect(lambda *_:self.temp.cleanup())
    def eventFilter(self,obj,event):
        from PySide6.QtCore import QEvent
        if event.type()==QEvent.Wheel and isinstance(obj,(QComboBox,QSpinBox,QDoubleSpinBox,QSlider)): event.ignore(); return True
        return super().eventFilter(obj,event)
    def page(self,name):
        scroll=QScrollArea(); scroll.setWidgetResizable(True); scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded); body=QWidget(); lay=QVBoxLayout(body); scroll.setWidget(body); self.tabs.addTab(scroll,name); return lay
    def spin(self,lo,hi,val,dec=2,suffix=''):
        s=QDoubleSpinBox(); s.setRange(lo,hi); s.setDecimals(dec); s.setValue(val); s.setSuffix(suffix); return s
    def combo(self,items):
        c=QComboBox(); c.addItems(items); return c
    def button(self,text,fn):
        b=QPushButton(text); b.clicked.connect(fn); return b
    def row(self,*widgets):
        r=QHBoxLayout(); [r.addWidget(w) for w in widgets]; return r
    def make_mixer(self):
        self.source=QLineEdit(); self.source.setPlaceholderText('Optional video source'); self.mode=self.combo(['Audio only','Video + audio']); self.original=QCheckBox('Keep original audio'); self.original.setChecked(True); self.orig_gain=self.spin(0,300,100,0,' %'); self.orig_role=self.combo(['Voice','Music','Effects']); self.mix.addLayout(self.row(QLabel('Output'),self.mode)); self.mix.addLayout(self.row(self.source,self.button('Browse video',self.pick_source),self.button('Use FrameVision source',self.use_source))); self.mix.addLayout(self.row(self.original,QLabel('Original volume'),self.orig_gain,self.orig_role))
        self.table=QTableWidget(0,5); self.table.setHorizontalHeaderLabels(['Track','Role','Volume','Start at','State']); self.table.horizontalHeader().setSectionResizeMode(0,QHeaderView.Stretch); self.table.setSelectionBehavior(QAbstractItemView.SelectRows); self.table.setSelectionMode(QAbstractItemView.SingleSelection); self.table.setEditTriggers(QAbstractItemView.NoEditTriggers); self.table.setMinimumHeight(180); self.mix.addWidget(self.table,1); self.table.currentCellChanged.connect(self.select_track)
        self.mix.addLayout(self.row(self.button('Add music',lambda:self.add('Music')),self.button('Add voice',lambda:self.add('Voice')),self.button('Add effects',lambda:self.add('Effects')),self.button('Remove',self.remove),self.button('Up',lambda:self.move(-1)),self.button('Down',lambda:self.move(1))))
        self.waveform_widget=Waveform(); self.mix.addWidget(self.waveform_widget); self.mix.addLayout(self.row(self.button('Listen to selected track',self.play_selected),self.button('Clear tracks',self.clear_tracks)))
        grp=QGroupBox('Selected track'); self.editor=grp; form=QFormLayout(grp); self.role=self.combo(['Music','Voice','Effects']); self.gain=self.spin(0,300,100,0,' %'); self.start=self.spin(0,86400,0,3,' s'); self.end=self.spin(0,86400,0,3,' s'); self.end.setSpecialValueText('Until end'); self.delay=self.spin(0,86400,0,3,' s'); self.fi=self.spin(0,86400,0,2,' s'); self.fo=self.spin(0,86400,0,2,' s'); self.loop=QCheckBox('Repeat to fill output'); self.mute=QCheckBox('Mute'); self.solo=QCheckBox('Solo'); self.track_length=QLabel('');
        for name,w in [('Duration',self.track_length),('Role',self.role),('Volume',self.gain),('Trim from',self.start),('Trim to',self.end),('Start at',self.delay),('Fade in',self.fi),('Fade out',self.fo)]: form.addRow(name,w)
        form.addRow(self.loop); form.addRow(self.row(self.mute,self.solo)); self.mix.addWidget(grp); self.editor.setEnabled(False)
        self.edits={'role':self.role,'gain':self.gain,'start':self.start,'end':self.end,'delay':self.delay,'fadein':self.fi,'fadeout':self.fo,'loop':self.loop,'mute':self.mute,'solo':self.solo}
        for w in self.edits.values():
            sig=w.currentTextChanged if isinstance(w,QComboBox) else w.toggled if isinstance(w,QCheckBox) else w.valueChanged; sig.connect(self.edit_track)
        self.duck=QCheckBox('Automatically lower music under voice'); self.duck.setToolTip('Amplitude-based sidechain compression; choose Voice for dialogue tracks.'); self.mix.addWidget(self.duck); self.preset=self.combo(['Custom','Cinematic dialogue','Podcast','Documentary','Music video','Ambient background']); self.mix.addLayout(self.row(QLabel('Quick preset'),self.preset,self.button('Apply preset',self.apply_preset)))
        self.duration_mode=self.combo(['Match source video','Longest track','Voice duration','Custom duration']); self.duration_mode.setCurrentText('Longest track'); self.custom_duration=self.spin(.01,86400,60,2,' s'); self.mix.addLayout(self.row(QLabel('Duration'),self.duration_mode,self.custom_duration)); self.mix.addStretch()
    def make_playlist(self):
        description=QLabel('Sequential soundtrack • uses the same tracks and order as Mixer. All tracks become music in playlist mode. Track delays and individual looping are ignored.'); description.setWordWrap(True); self.playlist.addWidget(description); self.playlist_enable=QCheckBox('Use playlist mode for preview and export'); self.playlist.addWidget(self.playlist_enable); self.crossfade=self.spin(0,60,3,2,' s'); self.repeat_playlist=QCheckBox('Repeat complete playlist to fill output'); self.playlist.addLayout(self.row(QLabel('Crossfade'),self.crossfade)); self.playlist.addWidget(self.repeat_playlist); self.playlist_table=QTableWidget(0,2); self.playlist_table.setHorizontalHeaderLabels(['Track','Trimmed duration']); self.playlist_table.horizontalHeader().setSectionResizeMode(0,QHeaderView.Stretch); self.playlist_table.setEditTriggers(QAbstractItemView.NoEditTriggers); self.playlist_table.setSelectionBehavior(QAbstractItemView.SelectRows); self.playlist.addWidget(self.playlist_table); self.playlist.addLayout(self.row(self.button('Add tracks',lambda:self.add('Music')),self.button('Move up',lambda:self.playlist_move(-1)),self.button('Move down',lambda:self.playlist_move(1)),self.button('Remove',self.playlist_remove))); self.playlist.addWidget(QLabel('Crossfades are time-based, not beat matching.')); self.playlist.addStretch()
    def make_tools(self):
        self.tool_input=QLineEdit(); self.tool_input.setPlaceholderText('Audio or video file'); self.tools.addLayout(self.row(self.tool_input,self.button('Browse',self.pick_tool))); self.operation=self.combo(['Convert / extract audio','Trim audio','Normalize loudness','Voice enhancement','Remove leading/trailing silence','Change speed','Loop audio']); self.tools.addLayout(self.row(QLabel('Operation'),self.operation)); self.tool_start=self.spin(0,86400,0,3,' s'); self.tool_end=self.spin(0,86400,0,3,' s'); self.tool_speed=self.spin(.5,2,1,2,' x'); self.tool_repeat=QSpinBox(); self.tool_repeat.setRange(1,100); self.tool_repeat.setValue(2); f=QFormLayout(); f.addRow('Trim start',self.tool_start); f.addRow('Trim end (0 = end)',self.tool_end); f.addRow('Speed',self.tool_speed); f.addRow('Repeat count',self.tool_repeat); self.tools.addLayout(f); self.tools.addWidget(self.button('Process audio file',self.run_tool)); self.tools.addStretch()
    def make_settings(self):
        self.afmt=self.combo(['wav','mp3','flac','m4a','opus']); self.vfmt=self.combo(['mp4','mkv','mov','webm']); self.rate=self.combo(['48000','44100']); self.bitrate=self.combo(['320','256','192','128']); self.norm=QCheckBox('Normalize final mix to -16 LUFS'); self.limiter=QCheckBox('Peak limiter (-1.5 dBFS)'); self.limiter.setChecked(True); self.master_fade=self.spin(0,120,0,2,' s'); self.master_fadein=self.spin(0,120,0,2,' s'); self.threshold=self.spin(.001,1,.025,3); self.ratio=self.spin(1,20,8,1); self.release=self.spin(20,3000,500,0,' ms'); self.ff=QLineEdit(self.cfg.get('ffmpeg','')); self.fp=QLineEdit(self.cfg.get('ffprobe','')); self.outdir=QLineEdit(self.cfg.get('output_dir','')); f=QFormLayout()
        for n,w in [('Audio format',self.afmt),('Video format',self.vfmt),('Sample rate',self.rate),('Bitrate (kbps)',self.bitrate),('Final fade-in',self.master_fadein),('Final fade-out',self.master_fade),('Ducking threshold',self.threshold),('Ducking ratio',self.ratio),('Ducking release',self.release),('FFmpeg override',self.ff),('FFprobe override',self.fp),('Output folder (optional)',self.outdir)]: f.addRow(n,w)
        f.addRow(self.norm); f.addRow(self.limiter); self.settings.addLayout(f); self.settings.addLayout(self.row(self.button('Save project',self.save_project),self.button('Open project',self.open_project))); description=QLabel('MP4/MKV/MOV copy video without re-encoding when compatible. WebM encodes VP9. Audio preview uses the same mix graph.'); description.setWordWrap(True); self.settings.addWidget(description); self.settings.addStretch()
    def ffmpeg(self): return binary('ffmpeg',self.ff.text())
    def ffprobe(self): return binary('ffprobe',self.fp.text())
    def info(self,path):
        p=Path(path); key=(str(p),p.stat().st_mtime_ns,p.stat().st_size,self.ffprobe())
        if key not in self.cache: self.cache[key]=probe(p,self.ffprobe())
        return self.cache[key]
    def warn(self,e): QMessageBox.warning(self,'Audio Studio',str(e))
    def choose(self,multiple=False,video=False):
        filt='Video (*.mp4 *.mkv *.mov *.webm *.avi *.m4v);;All files (*)' if video else AUDIO_FILTER
        result=(QFileDialog.getOpenFileNames if multiple else QFileDialog.getOpenFileName)(self,'Select media',self.last_dir,filt)[0]
        if result: self.last_dir=str(Path(result[0] if multiple else result).parent); self.changed()
        return result
    def pick_source(self):
        p=self.choose(video=True)
        if p: self.source.setText(p); self.mode.setCurrentText('Video + audio'); self.duration_mode.setCurrentText('Match source video')
    def use_source(self):
        try:
            p=self.pane._ensure_input()
            if p: self.source.setText(str(p)); self.mode.setCurrentText('Video + audio'); self.duration_mode.setCurrentText('Match source video')
        except Exception as e: self.warn(e)
    def pick_tool(self):
        p=self.choose()
        if p: self.tool_input.setText(p)
    def add(self,role):
        for p in self.choose(True): self.tracks.append(track(p,role))
        self.refresh(len(self.tracks)-1); self.changed()
    def remove(self):
        i=self.table.currentRow()
        if 0<=i<len(self.tracks): self.tracks.pop(i); self.refresh(min(i,len(self.tracks)-1)); self.changed()
    def clear_tracks(self):
        if self.tracks and QMessageBox.question(self,'Clear tracks','Remove all tracks from this mix?')==QMessageBox.Yes: self.tracks=[]; self.refresh(); self.changed()
    def move(self,offset):
        i=self.table.currentRow(); j=i+offset
        if 0<=i<len(self.tracks) and 0<=j<len(self.tracks): self.tracks[i],self.tracks[j]=self.tracks[j],self.tracks[i]; self.refresh(j); self.changed()
    def playlist_move(self,offset):
        i=self.playlist_table.currentRow()
        if i>=0: self.table.selectRow(i); self.move(offset)
    def playlist_remove(self):
        i=self.playlist_table.currentRow()
        if i>=0: self.table.selectRow(i); self.remove()
    def refresh(self,i=-1):
        self.loading=True; self.table.setRowCount(len(self.tracks)); self.playlist_table.setRowCount(len(self.tracks))
        for j,t in enumerate(self.tracks): self.update_row(j)
        self.loading=False
        if 0<=i<len(self.tracks): self.table.selectRow(i); self.playlist_table.selectRow(i); self.select_track(i,0)
        else: self.table.clearSelection(); self.editor.setEnabled(False); self.waveform_widget.peaks=[]; self.waveform_widget.update()
    def update_row(self,j):
        t=self.tracks[j]; name=Path(t['path']).name
        for k,v in enumerate([name,t['role'],f"{t['gain']:.0f}%",f"{t['delay']:.2f} s",'Muted' if t['mute'] else 'Solo' if t['solo'] else 'Loop' if t['loop'] else 'Active']):
            item=QTableWidgetItem(str(v)); item.setToolTip(t['path']); self.table.setItem(j,k,item)
        self.playlist_table.setItem(j,0,QTableWidgetItem(name)); self.playlist_table.setItem(j,1,QTableWidgetItem(f"{t['end']-t['start']:.2f} s" if t['end'] else 'Until end'))
    def select_track(self,row,*_):
        if self.loading or not 0<=row<len(self.tracks): return
        self.loading=True; t=self.tracks[row]; self.editor.setEnabled(True)
        for k,w in self.edits.items():
            if isinstance(w,QComboBox): w.setCurrentText(t[k])
            elif isinstance(w,QCheckBox): w.setChecked(t[k])
            else: w.setValue(t[k])
        self.loading=False; self.track_length.setText('Inspecting…'); self.load_wave(t['path'])
    def edit_track(self,*_):
        i=self.table.currentRow()
        if self.loading or not 0<=i<len(self.tracks): return
        t=self.tracks[i]
        for k,w in self.edits.items(): t[k]=w.currentText() if isinstance(w,QComboBox) else w.isChecked() if isinstance(w,QCheckBox) else w.value()
        self.update_row(i); self.changed()
    def load_wave(self,path):
        if self.waveproc:
            old=self.waveproc; self.waveproc=None; old.kill()
        self.waveform_widget.peaks=[]; self.waveform_widget.update()
        try: d=self.info(path)['audio_duration']; self.track_length.setText(f'{d:.3f} seconds'); key=(path,Path(path).stat().st_mtime_ns)
        except Exception as e: self.track_length.setText(str(e)); return
        if key in self.wave_cache: self.waveform_widget.peaks=self.wave_cache[key]; self.waveform_widget.update(); return
        p=QProcess(self); self.waveproc=p
        def done(code,*_):
            if self.waveproc is p:
                self.waveproc=None
                if code==0:
                    self.waveform_widget.set_samples(bytes(p.readAllStandardOutput())); self.wave_cache[key]=self.waveform_widget.peaks
                    if len(self.wave_cache)>24: self.wave_cache.pop(next(iter(self.wave_cache)))
            p.deleteLater()
        p.finished.connect(done); p.errorOccurred.connect(lambda *_: self.track_length.setText('Waveform unavailable') if self.waveproc is p else None)
        p.start(self.ffmpeg(),['-v','error','-i',path,'-map','0:a:0','-vn','-ac','1','-ar','1000','-t','7200','-f','s16le','pipe:1'])
    def apply_preset(self):
        name=self.preset.currentText(); values={'Cinematic dialogue':(25,True),'Podcast':(15,True),'Documentary':(20,True),'Music video':(100,False),'Ambient background':(10,False)}
        if name not in values: return
        gain,duck=values[name]; self.duck.setChecked(duck); self.orig_gain.setValue(0 if name=='Music video' else 100)
        for t in self.tracks: t['gain']=gain if t['role']=='Music' else 100
        self.refresh(self.table.currentRow()); self.changed()
    def sync_mode(self,*_):
        video=self.mode.currentText()=='Video + audio'
        self.duration_mode.setEnabled(not video)
        if video: self.duration_mode.setCurrentText('Match source video')
        elif self.duration_mode.currentText()=='Match source video': self.duration_mode.setCurrentText('Longest track')
        self.custom_duration.setEnabled(not video and self.duration_mode.currentText()=='Custom duration')
        for w in (self.source,self.original,self.orig_gain,self.orig_role): w.setEnabled(video)
    def tab_changed(self,*_):
        self.changed()
    def project(self):
        widgets=['source','mode','original','orig_gain','orig_role','duck','duration_mode','custom_duration','playlist_enable','crossfade','repeat_playlist','afmt','vfmt','rate','bitrate','norm','limiter','master_fade','master_fadein','threshold','ratio','release']
        data={'tracks':self.tracks}
        for k in widgets:
            w=getattr(self,k); data[k]=w.text() if isinstance(w,QLineEdit) else w.currentText() if isinstance(w,QComboBox) else w.isChecked() if isinstance(w,QCheckBox) else w.value()
        return data
    def restore(self,data):
        self.loading=True
        for k,v in data.items():
            if k=='tracks': continue
            w=getattr(self,k,None)
            if isinstance(w,QLineEdit): w.setText(str(v))
            elif isinstance(w,QComboBox): w.setCurrentText(str(v))
            elif isinstance(w,QCheckBox): w.setChecked(bool(v))
            elif isinstance(w,(QSpinBox,QDoubleSpinBox)): w.setValue(v)
        self.tracks=[dict(track(t['path'],t.get('role','Music')),**t) for t in data.get('tracks',[]) if isinstance(t,dict) and 'path' in t]; self.loading=False; self.sync_mode(); self.refresh(0 if self.tracks else -1)
    def changed(self,*_):
        if not self.loading and hasattr(self,'timer'): self.timer.start()
    def persist(self):
        try: save_json(SETTINGS,dict(project=self.project(),last_dir=self.last_dir,ffmpeg=self.ff.text(),ffprobe=self.fp.text(),output_dir=self.outdir.text()))
        except Exception as e: self.status.setText('Could not save settings: '+str(e))
    def save_project(self):
        p=QFileDialog.getSaveFileName(self,'Save audio project',self.last_dir,'Audio project (*.json)')[0]
        if p:
            try: save_json(Path(p).with_suffix('.json'),self.project())
            except Exception as e: self.warn(e)
    def open_project(self):
        p=QFileDialog.getOpenFileName(self,'Open audio project',self.last_dir,'Audio project (*.json)')[0]
        if p:
            try:
                data=json.loads(Path(p).read_text(encoding='utf-8')); self.restore(data); self.changed()
            except Exception as e: self.warn(e)
    def output(self,stem,ext,video=False):
        folder=Path(self.outdir.text()) if self.outdir.text().strip() else Path(OUT_VIDEOS) if video else ROOT/'output'/'audio'/'audiostudio'; folder.mkdir(parents=True,exist_ok=True)
        p=folder/f'{stem}.{ext}'; i=2
        while p.exists(): p=folder/f'{stem}_{i}.{ext}'; i+=1
        return p
    def render(self,preview):
        if self.proc: return
        try:
            video=self.mode.currentText()=='Video + audio'; source=self.source.text().strip() if video else None
            if video and not source: raise ValueError('Choose a video source first.')
            si=self.info(source) if source else {}; gain=self.orig_gain.value() if self.original.isChecked() and si.get('audio') else 0
            if source and not si.get('video'): raise ValueError('Source does not contain video.')
            ts=[]; solo=any(t['solo'] and not t['mute'] for t in self.tracks)
            for t in self.tracks:
                if t['mute'] or (solo and not t['solo']): continue
                info=self.info(t['path']); length=info['audio_duration']
                if not info['audio'] or length<=0: raise ValueError('No usable audio: '+t['path'])
                if t['start'] >= length or (t['end'] and (t['end']<=t['start'] or t['end']>length+.05)): raise ValueError('Invalid trim: '+t['path'])
                ts.append(dict(t,length=length))
            seq=self.playlist_enable.isChecked(); lengths=[(t['end'] or t['length'])-t['start'] for t in ts]; longest=max([0]+[l+t['delay'] for l,t in zip(lengths,ts)]+([si.get('audio_duration',0)] if gain and not solo else [])); voices=max([0]+[l+t['delay'] for l,t in zip(lengths,ts) if t['role']=='Voice']+([si.get('audio_duration',0)] if gain and not solo and self.orig_role.currentText()=='Voice' else []))
            if seq and lengths:
                total=lengths[0]
                for l in lengths[1:]: total+=l-min(self.crossfade.value(),total/2,l/2)
                longest=max(total,si.get('audio_duration',0) if gain and not solo else 0)
            mode=self.duration_mode.currentText(); duration=si.get('video_duration',0) if video else self.custom_duration.value() if mode=='Custom duration' else voices if mode=='Voice duration' else longest
            if not video and mode=='Match source video': raise ValueError('Choose a duration mode for audio-only export.')
            if duration<=0: raise ValueError('No usable output duration. Add a track or select Custom duration.')
            ext='wav' if preview else self.vfmt.currentText() if video else self.afmt.currentText(); out=Path(self.temp.name)/f'preview_{uuid.uuid4().hex}.wav' if preview else self.output((Path(source).stem if source else 'audio_mix')+'_withaudio' if video else 'audio_mix',ext,video)
            cmd=build_mix(self.ffmpeg(),ts,source,gain,self.orig_role.currentText(),duration,self.duck.isChecked(),self.norm.isChecked(),self.limiter.isChecked(),int(self.rate.currentText()),out,ext,int(self.bitrate.currentText()),seq,self.crossfade.value(),self.master_fade.value(),self.threshold.value(),self.ratio.value(),self.release.value(),self.repeat_playlist.isChecked(),self.master_fadein.value())
            self.persist()
            if video and not preview and callable(getattr(self.pane,'_run',None)):
                self.pane._run(cmd,out); self.status.setText('Video export submitted to FrameVision: '+str(out)); return
            self.start_job(cmd,out,'preview' if preview else 'export')
        except Exception as e: self.warn(e)
    def start_job(self,cmd,out,kind):
        if self.proc: return
        self.stop_play(); self.pending=kind; self.job_out=Path(out); self.cancelled=False; self.err=''; p=QProcess(self); self.proc=p; self.cancel.setEnabled(True); self.preview.setEnabled(False); self.export.setEnabled(False); self.status.setText('Processing '+kind+'…')
        def read():
            self.err=(self.err+bytes(p.readAllStandardError()).decode('utf-8','replace'))[-12000:]
        def done(code,*_):
            if self.proc is not p: return
            read(); self.proc=None; self.cancel.setEnabled(False); self.preview.setEnabled(bool(self.player)); self.export.setEnabled(True)
            if code==0 and not self.cancelled and self.job_out.exists():
                self.status.setText('Ready: '+str(self.job_out))
                if kind=='preview':
                    previous=self.preview_file; self.preview_file=self.job_out; self.play_path(self.job_out)
                    if previous:
                        try: previous.unlink()
                        except OSError: pass
            else:
                try: self.job_out.unlink(missing_ok=True)
                except OSError: pass
                self.status.setText('Cancelled' if self.cancelled else 'FFmpeg failed: '+self.err[-1800:])
            p.deleteLater()
        p.readyReadStandardError.connect(read); p.finished.connect(done); p.errorOccurred.connect(lambda e: done(-1) if e==QProcess.FailedToStart else None); p.start(cmd[0],[str(x) for x in cmd[1:]])
    def cancel_job(self):
        if self.proc: self.cancelled=True; self.proc.kill()
    def play_path(self,path):
        if self.player: self.player.stop(); self.player.setSource(QUrl.fromLocalFile(str(Path(path).resolve()))); self.player.play()
    def play_selected(self):
        i=self.table.currentRow()
        if 0<=i<len(self.tracks): self.play_path(self.tracks[i]['path'])
    def toggle_play(self):
        if not self.player: return
        if self.player.playbackState()==QMediaPlayer.PlayingState: self.player.pause()
        else: self.player.play()
    def stop_play(self):
        if self.player: self.player.stop()
    def position(self,ms):
        if not self.seek.isSliderDown(): self.seek.setValue(ms)
        def fmt(n): n=max(0,n//1000); return f'{n//60:02}:{n%60:02}'
        self.clock.setText(fmt(ms)+' / '+fmt(self.player.duration()))
    def run_tool(self):
        if self.proc: return
        try:
            p=self.tool_input.text().strip(); info=self.info(p)
            if not info['audio']: raise ValueError('No audio stream.')
            op=self.operation.currentIndex(); ext=self.afmt.currentText(); out=self.output(Path(p).stem+'_audio',ext); cmd=[self.ffmpeg(),'-hide_banner','-nostdin','-y']; filters=[]
            if op==6: cmd+=['-stream_loop',str(self.tool_repeat.value()-1)]
            cmd+=['-i',p,'-map','0:a:0','-vn']
            if op==1:
                start=self.tool_start.value(); end=self.tool_end.value()
                if start>=info['audio_duration'] or (end and end<=start): raise ValueError('Invalid trim range.')
                cmd+=['-ss',str(start)]
                if end: cmd+=['-t',str(end-start)]
            elif op==2: filters=['loudnorm=I=-16:TP=-1.5:LRA=11']
            elif op==3: filters=['highpass=f=80','afftdn=nf=-25','acompressor=threshold=0.125:ratio=3','alimiter=limit=0.84:level=false']
            elif op==4: filters=['silenceremove=start_periods=1:start_duration=0.1:start_threshold=-45dB','areverse','silenceremove=start_periods=1:start_duration=0.1:start_threshold=-45dB','areverse']
            elif op==5: filters=[f'atempo={self.tool_speed.value()}']
            if filters: cmd+=['-af',','.join(filters)]
            cmd+=['-c:a',{'wav':'pcm_s16le','flac':'flac','mp3':'libmp3lame','m4a':'aac','opus':'libopus'}[ext],'-ar',self.rate.currentText()]
            if ext not in ('wav','flac'): cmd+=['-b:a',self.bitrate.currentText()+'k']
            self.start_job(cmd+[str(out)],out,'audio tool')
        except Exception as e: self.warn(e)


def install_audio_tool(pane, sec_audio):
    studio=AudioStudio(pane); lay=QVBoxLayout(); lay.setContentsMargins(0,0,0,0); lay.addWidget(studio); sec_audio.setContentLayout(lay)
    pane.audio_studio=studio; pane.audio_list=studio.table; pane.waveform_widget=studio.waveform_widget
    return studio
