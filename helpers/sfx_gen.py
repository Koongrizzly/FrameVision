"""Portable Stable Audio 3 SFX front end. Requires PySide6 (including QtMultimedia)."""
import json, random, sys, time, wave, re, shutil, struct
from pathlib import Path
from datetime import datetime
from PySide6.QtCore import Qt, QProcess, QProcessEnvironment, QTimer, QUrl, Signal, QSignalBlocker
from PySide6.QtGui import QPainter, QColor, QPen, QDesktopServices
from PySide6.QtWidgets import (QApplication,QWidget,QVBoxLayout,QHBoxLayout,QGridLayout,QLabel,QPushButton,QPlainTextEdit,QLineEdit,QDoubleSpinBox,QSpinBox,QCheckBox,QComboBox,QListWidget,QListWidgetItem,QSlider,QFileDialog,QMessageBox,QScrollArea,QGroupBox,QAbstractSpinBox)
from PySide6.QtMultimedia import QMediaPlayer,QAudioOutput
ROOT=Path(__file__).resolve().parent.parent
SETTINGS=ROOT/'presets'/'setsave'/'sfx_gen.json'
PRESETS={
 'Cinematic / impact':'Deep cinematic impact with a sharp transient and a long low-frequency decay.',
 'Cinematic / riser':'Tension-building airy riser with a clean abrupt ending.',
 'Nature / rain':'Steady gentle rainfall on leaves, natural stereo ambience, no music.',
 'Nature / ocean':'Gentle ocean waves rolling onto a sandy beach.',
 'Urban / traffic':'Distant city traffic and street ambience, no intelligible speech.',
 'Foley / footsteps':'Distinct footsteps on hard concrete, dry isolated recording.',
 'Foley / door':'Wooden door opening then closing, close microphone.',
 'Vehicles / engine':'Gasoline engine accelerating and shifting gears, isolated.',
 'Sci-fi / machinery':'Futuristic mechanical device powering up, clean isolated effect.',
 'Horror / ambience':'Unsettling low rumble and distant metallic creaks.',
 'Electronic / UI':'Crisp subtle digital interface confirmation click.',
 'Electronic / glitch':'Short glitchy digital texture with a clean ending.',
 'Musical / stinger':'Short energetic synth stab and punchy impact, no vocals.',
 'Industrial / motor':'Heavy industrial electric motor starting and stopping.',
 'Cartoon / pop':'Playful exaggerated elastic pop, isolated.',
 'Gaming / reward':'Short bright electronic reward chime, no background music.',
 'Nature / thunder':'A distant thunderclap rolling into a natural decay, no music.',
 'Nature / forest':'Gentle woodland ambience, birds and rustling leaves.',
 'Foley / glass':'Single glass object shattering on a hard floor.',
 'Foley / fabric':'Close recording of a jacket rustling during movement.',
 'Vehicles / brakes':'Car slowing down with a brief tire squeal.',
 'Urban / construction':'Distant construction machinery and metallic clanks.',
 'Animals / dog':'A single natural dog bark in a quiet outdoor space.',
 'Water / splash':'A heavy object falling into water, splash and ripples.',
 'Cinematic / whoosh':'Fast wide sweeping air movement, isolated clean tail.',
 'Household / kitchen':'Ceramic dishes clinking gently on a countertop.'}
CUSTOM=ROOT/'presets'/'setsave'/'sfx_presets.json'

def read_settings():
    try:
        d=json.loads(SETTINGS.read_text(encoding='utf-8')); return d if isinstance(d,dict) else {}
    except (OSError,ValueError): return {}

def locate(base):
    for home in (ROOT/'models'/'sfxgen', base/'models'/'sfxgen', base/'models'):
        exe=home/'engine'/'v0.2.7'/'sa3-generate.exe'
        if exe.is_file(): return exe,home
    return base/'runtime'/'v0.2.7'/'sa3-generate.exe',base/'models'

class QuietSpin(QSpinBox):
    def wheelEvent(self,e): e.ignore()
class QuietDouble(QDoubleSpinBox):
    def wheelEvent(self,e): e.ignore()
class QuietCombo(QComboBox):
    def wheelEvent(self,e): e.ignore()

class Waveform(QWidget):
    seek=Signal(float)
    def __init__(self):
        super().__init__(); self.peaks=[]; self.pos=0.; self.setMinimumHeight(100); self.setToolTip('Click to seek in the audio preview.')
    def load(self,path):
        self.peaks=[]; self.pos=0; self.info="WAV audio"
        try:
            with path.open('rb') as f:
                if f.read(4)!=b'RIFF': raise ValueError('Not RIFF')
                f.read(4)
                if f.read(4)!=b'WAVE': raise ValueError('Not WAV')
                fmt=None; data=None
                while True:
                    header=f.read(8)
                    if len(header)!=8: break
                    tag,size=struct.unpack('<4sI',header); offset=f.tell()
                    if tag==b'fmt ': fmt=f.read(min(size,64))
                    elif tag==b'data': data=(offset,size)
                    if fmt and data: break
                    f.seek(offset+size+(size%2))
                if not fmt or not data: raise ValueError('Missing WAV chunks')
                kind,ch,rate,_,align,bits=struct.unpack_from('<HHIIHH',fmt)
                if kind==65534 and len(fmt)>=40: kind=struct.unpack_from('<H',fmt,24)[0]
                width=bits//8
                if not align or not width or kind not in (1,3): raise ValueError('Unsupported WAV format')
                self.info=f'{data[1]/align/rate:.2f} s  |  {rate:,} Hz  |  {ch} ch  |  {bits}-bit'+(' float' if kind==3 else '')
                frames=data[1]//align; stride=max(1,(frames+599)//600)
                f.seek(data[0])
                for i in range(600):
                    raw=f.read(min(stride,max(0,frames-i*stride))*align)
                    if not raw: break
                    if kind==3 and width in (4,8): peak=max(abs(x[0]) for x in struct.iter_unpack('<f' if width==4 else '<d',raw))
                    elif kind==1 and width==1: peak=max(abs(x-128) for x in raw)/128
                    elif kind==1 and width in (2,4): peak=max(abs(x[0]) for x in struct.iter_unpack('<h' if width==2 else '<i',raw))/(2**(width*8-1))
                    elif kind==1 and width==3: peak=max(abs(int.from_bytes(raw[i:i+3],'little',signed=True)) for i in range(0,len(raw),3))/8388608
                    else: break
                    self.peaks.append(min(1,peak))
        except (OSError,ValueError,EOFError,ZeroDivisionError,struct.error): pass
        self.update()
    def paintEvent(self,e):
        p=QPainter(self); w=self.width(); h=self.height(); p.fillRect(self.rect(),QColor('#141c25')); p.setPen(QColor('#344453')); p.drawLine(0,h//2,w,h//2)
        if self.peaks:
            for i,a in enumerate(self.peaks):
                x=int(i*w/len(self.peaks)); y=max(1,int(a*(h/2-5))); p.setPen(QPen(QColor('#77d5cc' if i/len(self.peaks)<=self.pos else '#468e93'),max(1,w//len(self.peaks)))); p.drawLine(x,h//2-y,x,h//2+y)
        else:
            p.setPen(QColor('#8b9aaa')); p.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,'Waveform unavailable / select a WAV')
        p.setPen(QPen(QColor('#ffffff'),1)); p.drawLine(int(self.pos*w),0,int(self.pos*w),h)
    def mousePressEvent(self,e): self.seek.emit(max(0,min(1,e.position().x()/max(1,self.width()))))

class SFXGen(QWidget):
    def __init__(self,parent=None):
        super().__init__(parent); self.setWindowTitle('SFXGen | AI Sound Effects'); self.resize(1100,850)
        self.cfg=read_settings(); self.presets=dict(PRESETS);
        try:
            custom=json.loads(CUSTOM.read_text(encoding='utf-8'))
            if isinstance(custom,dict):self.presets.update({k:v for k,v in custom.items() if isinstance(k,str) and isinstance(v,str)})
        except (OSError,ValueError,TypeError): pass
        self.pending=[]; self.current=None; self.cancelled=False; self.started=0; self.logfile=None; self.selected=None; self.failed=0; self.completed=0
        self.proc=QProcess(self); self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels); self.proc.readyReadStandardOutput.connect(self.read_log); self.proc.finished.connect(self.finished); self.proc.errorOccurred.connect(self.process_error)
        self.audio=QAudioOutput(self); self.player=QMediaPlayer(self); self.player.setAudioOutput(self.audio); self.player.positionChanged.connect(self.position); self.player.durationChanged.connect(self.duration_changed); self.player.errorOccurred.connect(lambda *_: self.preview_info.setText('Preview error: '+self.player.errorString())); self.player.mediaStatusChanged.connect(self.media_status)
        outer=QVBoxLayout(self); outer.setContentsMargins(14,14,14,10)
        title=QLabel('SFXGen  /  AI Sound Effects'); title.setStyleSheet('font-size:24px;font-weight:700;color:#65c9c4'); outer.addWidget(title); outer.addWidget(QLabel('Stable Audio 3 Small-SFX  •  Local CUDA  •  WAV output'))
        scroll=QScrollArea(); scroll.setWidgetResizable(True); scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff); scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn); outer.addWidget(scroll,1)
        body=QWidget(); scroll.setWidget(body); layout=QVBoxLayout(body)
        paths=QGroupBox('Portable installation'); pg=QGridLayout(paths); self.base=QLineEdit(str(self.cfg.get('base',self.default_base()))); self.base.editingFinished.connect(self.refresh_status); self.base.editingFinished.connect(self.refresh_library); pg.addWidget(QLabel('SFXGen folder'),0,0); pg.addWidget(self.base,0,1); pg.addWidget(self.btn('Browse',self.choose_base),0,2)
        self.out=QLineEdit(str(self.cfg.get('output',''))); self.out.setPlaceholderText('Default: output/audio/sfxgen'); self.out.editingFinished.connect(self.refresh_library); pg.addWidget(QLabel('Output folder'),1,0); pg.addWidget(self.out,1,1); pg.addWidget(self.btn('Browse',self.choose_output),1,2); self.install_status=QLabel(); pg.addWidget(self.install_status,2,0,1,3); layout.addWidget(paths)
        gen=QGroupBox('Create sound'); gl=QVBoxLayout(gen); row=QHBoxLayout(); self.preset=QuietCombo(); self.preset.addItems(['Choose a prompt preset…']+list(self.presets)); self.preset.currentTextChanged.connect(lambda t:self.prompt.setPlainText(self.presets[t]) if t in self.presets else None); row.addWidget(self.preset,1); row.addWidget(self.btn('Clear prompt',lambda:self.prompt.clear())); row.addWidget(self.btn('Save preset',self.save_preset)); row.addWidget(self.btn('Delete preset',self.delete_preset)); row.addWidget(self.btn('Import',self.import_presets)); row.addWidget(self.btn('Export',self.export_presets)); gl.addLayout(row)
        self.prompt=QPlainTextEdit(str(self.cfg.get('prompt',''))); self.prompt.setPlaceholderText('Describe the sound, material, action, environment and desired timing…'); self.prompt.setMinimumHeight(100); gl.addWidget(self.prompt)
        grid=QGridLayout(); self.seconds=QuietDouble(); self.seconds.setRange(1,120); self.seconds.setDecimals(1); self.seconds.setSingleStep(.5); self.seconds.setSuffix(' s'); self.seconds.setValue(float(self.cfg.get('duration',4))); self.seconds.setToolTip('Requested duration. Longer sounds require more memory and time.'); self.seed=QuietSpin(); self.seed.setRange(1,2147483647); self.seed.setValue(int(self.cfg.get('seed',42))); self.random=QCheckBox('Random seed'); self.random.setChecked(bool(self.cfg.get('random',True))); self.random.toggled.connect(self.seed.setDisabled); self.seed.setDisabled(self.random.isChecked()); self.count=QuietSpin(); self.count.setRange(1,20); self.count.setValue(int(self.cfg.get('count',1))); self.count.setToolTip('Generate variations sequentially; fixed seed mode increments the seed for each variation.'); self.name=QLineEdit(str(self.cfg.get('name','sfx'))); self.name.setPlaceholderText('Filename prefix');
        for i,(label,widget) in enumerate([('Duration',self.seconds),('Seed',self.seed),('Variations',self.count),('Filename prefix',self.name)]): grid.addWidget(QLabel(label),i//2,(i%2)*2); grid.addWidget(widget,i//2,(i%2)*2+1)
        grid.addWidget(self.random,2,0,1,2); self.autoplay=QCheckBox('Auto-preview new sound'); self.autoplay.setChecked(bool(self.cfg.get('autoplay',False))); grid.addWidget(self.autoplay,2,2,1,2); gl.addLayout(grid); layout.addWidget(gen)
        lib=QGroupBox('Sound library & preview'); ll=QVBoxLayout(lib); r=QHBoxLayout(); self.search=QLineEdit(); self.search.setPlaceholderText('Filter WAV files…'); self.search.textChanged.connect(self.refresh_library); r.addWidget(self.search,1); r.addWidget(self.btn('Refresh',self.refresh_library)); r.addWidget(self.btn('Open folder',self.open_folder)); ll.addLayout(r); self.library=QListWidget(); self.library.setMinimumHeight(150); self.library.currentItemChanged.connect(self.select_sound); self.library.itemDoubleClicked.connect(lambda _:self.player.play()); ll.addWidget(self.library); self.preview_info=QLabel('Select a sound to preview'); self.preview_info.setWordWrap(True); ll.addWidget(self.preview_info); self.wave=Waveform(); self.wave.seek.connect(lambda x:self.player.setPosition(int(x*self.player.duration()))); ll.addWidget(self.wave)
        self.slider=QSlider(Qt.Orientation.Horizontal); self.slider.sliderMoved.connect(self.player.setPosition); ll.addWidget(self.slider); r=QHBoxLayout(); self.clock=QLabel('0:00 / 0:00'); r.addWidget(self.btn('Play / Pause',self.toggle_play)); r.addWidget(self.btn('Stop',self.player.stop)); self.loop=QCheckBox('Loop'); self.loop.toggled.connect(lambda b:self.player.setLoops(-1 if b else 1)); r.addWidget(self.loop); r.addWidget(self.clock); r.addStretch(); r.addWidget(QLabel('Volume')); self.volume=QSlider(Qt.Orientation.Horizontal); self.volume.setRange(0,100); self.volume.setValue(int(self.cfg.get('volume',75))); self.volume.setMaximumWidth(130); self.volume.valueChanged.connect(lambda v:self.audio.setVolume(v/100)); self.audio.setVolume(self.volume.value()/100); r.addWidget(self.volume); ll.addLayout(r)
        r=QHBoxLayout(); r.addWidget(self.btn('Reuse settings',self.reuse)); r.addWidget(self.btn('Save copy as…',self.export)); r.addWidget(self.btn('Rename',self.rename)); r.addWidget(self.btn('Delete',self.delete)); r.addWidget(self.btn('Send to Sound Studio',self.open_studio)); ll.addLayout(r); layout.addWidget(lib)
        log=QGroupBox('Generation log'); l=QVBoxLayout(log); self.logs=QPlainTextEdit(); self.logs.setReadOnly(True); self.logs.document().setMaximumBlockCount(1200); self.logs.setMinimumHeight(120); l.addWidget(self.logs); layout.addWidget(log); layout.addStretch()
        bottom=QHBoxLayout(); self.status=QLabel('Ready'); self.status.setWordWrap(True); bottom.addWidget(self.status,1); self.generate=self.btn('Generate sound',self.start); self.generate.setMinimumWidth(160); self.generate.setStyleSheet('font-weight:bold;padding:10px;background:#237e78;color:white;border-radius:5px'); bottom.addWidget(self.generate); self.cancel=self.btn('Cancel',self.stop); self.cancel.setEnabled(False); bottom.addWidget(self.cancel); outer.addLayout(bottom)
        self.timer=QTimer(self); self.timer.setInterval(500); self.timer.timeout.connect(self.tick); self.refresh_status(); self.refresh_library()
    def store_presets(self):
        CUSTOM.parent.mkdir(parents=True,exist_ok=True)
        CUSTOM.write_text(json.dumps(self.presets,indent=2,ensure_ascii=False),encoding='utf-8')
        with QSignalBlocker(self.preset):
            self.preset.clear(); self.preset.addItems(['Choose a prompt preset…']+list(self.presets))
    def save_preset(self):
        from PySide6.QtWidgets import QInputDialog
        name,ok=QInputDialog.getText(self,'Save prompt preset','Preset name:')
        if ok and name.strip() and self.prompt.toPlainText().strip():
            if name in self.presets and QMessageBox.question(self,'Replace preset',name+' already exists. Replace?')!=QMessageBox.StandardButton.Yes: return
            self.presets[name]=self.prompt.toPlainText(); self.store_presets()
    def delete_preset(self):
        name=self.preset.currentText()
        if name in PRESETS or name not in self.presets:
            QMessageBox.information(self,'Preset','Only custom presets can be deleted.'); return
        if QMessageBox.question(self,'Delete preset',name+'?')==QMessageBox.StandardButton.Yes:
            del self.presets[name]; self.store_presets()
    def import_presets(self):
        path,_=QFileDialog.getOpenFileName(self,'Import presets','','JSON (*.json)')
        if not path: return
        try:
            data=json.loads(Path(path).read_text(encoding='utf-8'))
            if not isinstance(data,dict) or not all(isinstance(k,str) and isinstance(v,str) for k,v in data.items()): raise ValueError('Expected a JSON object of preset names and prompts')
            for k,v in data.items():
                if k not in self.presets: self.presets[k]=v
                elif self.presets[k]!=v:
                    n=2
                    while f'{k} ({n})' in self.presets: n+=1
                    self.presets[f'{k} ({n})']=v
            self.store_presets()
        except (OSError,ValueError) as e: QMessageBox.warning(self,'Import',str(e))
    def export_presets(self):
        path,_=QFileDialog.getSaveFileName(self,'Export presets','sfx_presets.json','JSON (*.json)')
        if path:
            try: Path(path).write_text(json.dumps(self.presets,indent=2),encoding='utf-8')
            except OSError as e: QMessageBox.warning(self,'Export',str(e))
    def btn(self,text,fn):
        b=QPushButton(text); b.clicked.connect(fn); return b
    def default_base(self):
        for p in (ROOT,ROOT/'runtime'/'sfxgen',ROOT/'runtime'/'SFXGen',ROOT.parent/'SFXGen'):
            if locate(p)[0].is_file(): return p
        return ROOT
    def base_path(self): return Path(self.base.text().strip()).expanduser().resolve()
    def output_path(self): return Path(self.out.text().strip()).expanduser().resolve() if self.out.text().strip() else ROOT/'output'/'audio'/'sfxgen'
    def choose_base(self):
        if not self.generate.isEnabled(): return
        p=QFileDialog.getExistingDirectory(self,'Select installed SFXGen folder',str(self.base_path()));
        if p: self.base.setText(p); self.refresh_status(); self.refresh_library()
    def choose_output(self):
        if not self.generate.isEnabled(): return
        p=QFileDialog.getExistingDirectory(self,'Select output folder',str(self.output_path()));
        if p: self.out.setText(p); self.refresh_library(); self.save()
    def refresh_status(self):
        exe,models=locate(self.base_path()); ok=exe.is_file() and models.is_dir(); self.install_status.setText('Engine found: '+str(exe) if ok else 'Engine not found. Install Stable Audio 3 Small-SFX from FrameVision Optional Installs, or select a legacy SFXGen folder.'); self.save()
    def save(self):
        if not hasattr(self,'volume'): return
        d=dict(base=self.base.text(),output=self.out.text(),prompt=self.prompt.toPlainText(),duration=self.seconds.value(),seed=self.seed.value(),random=self.random.isChecked(),count=self.count.value(),name=self.name.text(),autoplay=self.autoplay.isChecked(),volume=self.volume.value())
        try: SETTINGS.parent.mkdir(parents=True,exist_ok=True); tmp=SETTINGS.with_suffix('.tmp'); tmp.write_text(json.dumps(d,indent=2),encoding='utf-8'); tmp.replace(SETTINGS)
        except OSError as e: self.status.setText('Settings could not be saved: '+str(e))
    def refresh_library(self,preferred=None):
        if not isinstance(preferred,Path): preferred=self.selected
        try: files=sorted(self.output_path().glob('*.wav'),key=lambda p:p.stat().st_mtime,reverse=True)
        except OSError: files=[]
        with QSignalBlocker(self.library):
            self.library.clear(); match=None
            for p in files:
                if self.search.text().lower() not in p.name.lower(): continue
                if self.current and p==self.current['path']: continue
                item=QListWidgetItem(p.name); item.setData(Qt.ItemDataRole.UserRole,str(p)); self.library.addItem(item)
                if p==preferred: match=item
            if match: self.library.setCurrentItem(match)
        if match and self.selected!=preferred: self.select_sound(match,None)
        elif self.selected and not self.selected.is_file(): self.release_audio()
        self.save()
    def select_sound(self,item,previous=None):
        if not item: return
        p=Path(item.data(Qt.ItemDataRole.UserRole)); self.player.stop(); self.selected=p; self.player.setSource(QUrl.fromLocalFile(str(p))); self.wave.load(p)
        self.preview_info.setText(p.name+'  |  '+self.wave.info)
    def toggle_play(self):
        if self.selected:
            if self.player.playbackState()==QMediaPlayer.PlaybackState.PlayingState: self.player.pause()
            else: self.player.play()
    def media_status(self,s):
        if s==QMediaPlayer.MediaStatus.EndOfMedia and not self.loop.isChecked(): self.player.setPosition(0)
    def duration_changed(self,d): self.slider.setRange(0,d); self.position(self.player.position())
    def position(self,p):
        if not self.slider.isSliderDown(): self.slider.setValue(p)
        d=self.player.duration(); self.wave.pos=p/max(1,d); self.wave.update(); fmt=lambda x:f'{x//60000}:{(x//1000)%60:02d}'; self.clock.setText(fmt(p)+' / '+fmt(d))
    def open_studio(self):
        if not self.selected or not self.selected.is_file():
            QMessageBox.information(self,'Sound Design Studio','Select a generated sound first.'); return
        self.player.pause()
        parent=self.parentWidget()
        while parent is not None:
            transfer=getattr(parent,'import_into_sound_studio',None)
            if callable(transfer):
                transfer(str(self.selected)); return
            parent=parent.parentWidget()
        path=ROOT/'helpers'/'sound_design_studio.py'
        if not path.is_file():
            QMessageBox.warning(self,'Sound Design Studio','Studio helper not found.'); return
        ok,_=QProcess.startDetached(sys.executable,[str(path),str(self.selected)],str(ROOT))
        if not ok: QMessageBox.warning(self,'Sound Design Studio','Could not open studio.')
    def open_folder(self):
        try: self.output_path().mkdir(parents=True,exist_ok=True); QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output_path())))
        except OSError as e: QMessageBox.warning(self,'Output folder',str(e))
    def sidecar(self,p): return p.with_suffix('.json')
    def reuse(self):
        if not self.selected: return
        try: d=json.loads(self.sidecar(self.selected).read_text(encoding='utf-8')); self.prompt.setPlainText(d['prompt']); self.seconds.setValue(d['duration']); self.seed.setValue(d['seed']); self.random.setChecked(False)
        except (OSError,ValueError,KeyError,TypeError): QMessageBox.information(self,'Reuse settings','No generation metadata for this WAV.')
    def export(self):
        if not self.selected: return
        dest,_=QFileDialog.getSaveFileName(self,'Save WAV copy',str(self.selected),'WAV audio (*.wav)')
        if dest:
            try:
                target=Path(dest); target=target if target.suffix.lower()=='.wav' else target.with_suffix('.wav'); shutil.copy2(self.selected,target)
            except OSError as e: QMessageBox.warning(self,'Export',str(e))
    def release_audio(self): self.player.stop(); self.player.setSource(QUrl()); self.selected=None; self.wave.peaks=[]; self.wave.update(); self.preview_info.setText('Select a sound to preview')
    def rename(self):
        from PySide6.QtWidgets import QInputDialog
        if not self.selected: return
        p=self.selected; name,ok=QInputDialog.getText(self,'Rename sound','New filename (without extension):',text=p.stem)
        if not ok: return
        name=self.safe_name(name); dest=p.with_name(name+'.wav'); oldmeta=self.sidecar(p); newmeta=self.sidecar(dest)
        if dest==p: return
        if dest.exists() or newmeta.exists(): QMessageBox.warning(self,'Rename','Filename already exists.'); return
        self.release_audio()
        try:
            p.rename(dest)
            if oldmeta.exists(): oldmeta.rename(newmeta)
        except OSError as e: QMessageBox.warning(self,'Rename',str(e))
        self.refresh_library(dest)
    def delete(self):
        if not self.selected: return
        p=self.selected
        if QMessageBox.question(self,'Delete sound','Permanently delete '+p.name+'?')!=QMessageBox.StandardButton.Yes: return
        self.release_audio()
        try: p.unlink(); self.sidecar(p).unlink(missing_ok=True)
        except OSError as e: QMessageBox.warning(self,'Delete',str(e))
        self.refresh_library()
    @staticmethod
    def safe_name(s): return re.sub(r'[^a-zA-Z0-9_-]+','_',s).strip('_')[:64] or 'sfx'
    def start(self):
        if self.current or self.pending or not self.generate.isEnabled(): return
        exe,models=locate(self.base_path()); prompt=self.prompt.toPlainText().strip()
        required=['stable-audio-3-small-sfx-dit-0.5B-v1.0-Q5_K_M.gguf','stable-audio-3-small-sfx-same-s-v1.0-F32.gguf','stable-audio-3-small-sfx-conditioner-v1.0-F32.gguf','t5gemma-b-b-ul2-encoder-0.3B-v1.0-F16.gguf','t5gemma-b-b-ul2-v1.0-vocab.gguf']
        if not exe.is_file() or any(not (models/f).is_file() for f in required): QMessageBox.warning(self,'Installation incomplete','Select the working SFXGen installation with the engine and all five models.'); return
        if not prompt: QMessageBox.warning(self,'Prompt required','Describe the sound first.'); return
        try: out=self.output_path(); out.mkdir(parents=True,exist_ok=True); logs=ROOT/'logs'/'sfxgen'; logs.mkdir(parents=True,exist_ok=True)
        except OSError as e: QMessageBox.warning(self,'Folder error',str(e)); return
        self.save(); self.completed=0; self.failed=0; self.cancelled=False; self.total=self.count.value(); self.logs.clear(); self.generate.setEnabled(False); self.cancel.setEnabled(True); self.base.setEnabled(False); self.out.setEnabled(False)
        for i in range(self.total):
            seed=random.randint(1,2147483646) if self.random.isChecked() else (self.seed.value()-1+i)%2147483647+1
            stem=f'{self.safe_name(self.name.text())}_{datetime.now():%Y%m%d_%H%M%S_%f}_{seed}'; self.pending.append(dict(path=out/(stem+'.wav'),log=logs/(stem+'.log'),exe=exe,models=models,prompt=prompt,duration=self.seconds.value(),seed=seed))
        self.next_job()
    def next_job(self):
        if self.cancelled or not self.pending: self.finish_batch(); return
        self.current=self.pending.pop(0); j=self.current; self.started=time.monotonic(); self.timer.start()
        args=['--model','small-sfx','--encoding','q5_k_m','--ae-encoding','f32','--t5-encoding','f16','--models-dir',str(j['models']),'--prompt',j['prompt'].replace('"',"'"),'--duration',str(j['duration']),'--seed',str(j['seed']),'--out',str(j['path'])]
        try: self.logfile=j['log'].open('w',encoding='utf-8'); self.logfile.write(json.dumps(args,ensure_ascii=False)+'\n'); self.logfile.flush()
        except OSError as e: self.logfile=None; self.logs.appendPlainText('Cannot open log: '+str(e))
        env=QProcessEnvironment.systemEnvironment(); env.insert('SA3_DEVICE','cuda'); self.proc.setProcessEnvironment(env); self.proc.setWorkingDirectory(str(j['exe'].parent)); self.proc.start(str(j['exe']),args); self.tick()
    def tick(self): self.status.setText(f'Generating {self.completed+self.failed+1}/{self.total}  •  {time.monotonic()-self.started:.1f} s elapsed')
    def read_log(self):
        s=bytes(self.proc.readAllStandardOutput()).decode('utf-8',errors='replace');
        if s:
            self.logs.appendPlainText(s.rstrip());
            if self.logfile:
                try: self.logfile.write(s); self.logfile.flush()
                except OSError: pass
    def process_error(self,e):
        if e==QProcess.ProcessError.FailedToStart and self.current: self.logs.appendPlainText(self.proc.errorString()); self.finished(-1,QProcess.ExitStatus.CrashExit)
    def finished(self,code,exit_status):
        if not self.current: return
        self.read_log(); self.timer.stop(); j=self.current; self.current=None
        if self.logfile: self.logfile.close(); self.logfile=None
        p=j['path']; success=not self.cancelled and code==0 and exit_status==QProcess.ExitStatus.NormalExit and p.is_file() and p.stat().st_size>44
        if success:
            self.completed+=1
            try: self.sidecar(p).write_text(json.dumps({k:j[k] for k in ('prompt','duration','seed')},indent=2),encoding='utf-8')
            except OSError as e: self.logs.appendPlainText('Metadata error: '+str(e))
            self.search.clear(); self.refresh_library(p)
            if self.autoplay.isChecked(): self.player.play()
        else:
            self.failed+=1; self.logs.appendPlainText('Cancelled or failed: '+str(j['log']))
            try: p.unlink(missing_ok=True)
            except OSError: pass
        QTimer.singleShot(0,self.next_job)
    def stop(self):
        self.cancelled=True; self.pending.clear(); self.cancel.setEnabled(False)
        if self.proc.state()!=QProcess.ProcessState.NotRunning: self.proc.kill()
        elif not self.current: self.finish_batch()
    def finish_batch(self):
        self.timer.stop(); self.generate.setEnabled(True); self.cancel.setEnabled(False); self.base.setEnabled(True); self.out.setEnabled(True); self.status.setText(('Cancelled' if self.cancelled else 'Finished')+f' • {self.completed} saved, {self.failed} failed/interrupted'); self.refresh_library()
    def closeEvent(self,e):
        if not self.generate.isEnabled():
            if QMessageBox.question(self,'Generation running','Cancel generation and close?')!=QMessageBox.StandardButton.Yes: e.ignore(); return
            self.stop(); self.proc.waitForFinished(3000)
        self.player.stop(); self.save(); super().closeEvent(e)

if __name__=='__main__':
    app=QApplication(sys.argv); app.setStyle('Fusion'); app.setStyleSheet('QWidget {font-size:14px;} QGroupBox {font-weight:bold;margin-top:12px;padding-top:12px;} QPushButton {padding:6px 12px;} QLineEdit,QPlainTextEdit,QSpinBox,QDoubleSpinBox,QComboBox {padding:5px;}'); w=SFXGen(); w.showMaximized(); sys.exit(app.exec())
