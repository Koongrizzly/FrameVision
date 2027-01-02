"""FrameVision BloodMotion. Production pane and directly launchable helper."""
from pathlib import Path
from datetime import datetime
import json, logging, os, re, time
from logging.handlers import RotatingFileHandler
from html.parser import HTMLParser
from PySide6 import QtCore as C, QtWidgets as W, QtGui as G

ROOT=Path(__file__).resolve().parents[1]
import sys
if __name__=='__main__':sys.path.insert(0,str(ROOT))
from helpers.bloodmotion_model import Session,Task,defaults,PREF,resolve,first
BIN=ROOT/'presets/bin'
ENGINE=BIN/'bloodmotion/bloodmotion.exe'
OUTPUT=ROOT/'output/bloodmotion'
SETTINGS=ROOT/'presets/setsave/bloodmotion.json'
from helpers.bloodmotion_director import skill_sections
LOG=ROOT/'logs/bloodmotion.log'
for folder in (LOG.parent,OUTPUT,SETTINGS.parent):folder.mkdir(parents=True,exist_ok=True)
logger=logging.getLogger('fv.bloodmotion')
if not logger.handlers:
    h=RotatingFileHandler(LOG,maxBytes=3000000,backupCount=3,encoding='utf8')
    h.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
    logger.addHandler(h);logger.setLevel(logging.INFO);logger.propagate=False

def write(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    os.replace(temp,path)

class Scene(HTMLParser):
    def __init__(self):
        super().__init__()
        self.root=None
    def handle_starttag(self,tag,attrs):
        if tag in ('iframe','object','embed','script','base','link','audio','video','form','foreignobject'):
            raise ValueError('This helper uses self-contained CSS and SVG. Remove '+tag+'.')
        attr=dict(attrs)
        for k,v in attrs:
            if k.startswith('on') or (k in ('src','href','xlink:href') and not (v or '').startswith('#')) or k=='http-equiv':
                raise ValueError('External or active HTML detected. Use inline SVG and CSS.')
        if tag=='div' and 'data-composition-id' in attr:
            if self.root is not None: raise ValueError('Use one composition.')
            self.root=attr

def prepare(html,w,h,seconds):
    m=re.search(r'<html\b.*?</html\s*>',html.split('</think>')[-1],re.I|re.S)
    if not m:raise ValueError('Incomplete HTML. Try a shorter scene or raise Max reply tokens in Settings.')
    s='<!doctype html>\n'+m.group()
    if re.search(r'@import|url\(\s*(?![\x22\x27]?#)',s,re.I): raise ValueError('Use only inline artwork.')
    parser=Scene();parser.feed(s);parser.close()
    r=parser.root
    if not r:raise ValueError('Missing composition div. Use Revise to add the composition metadata.')
    ow,oh=int(r['data-width']),int(r['data-height'])
    if min(ow,oh)<=0:raise ValueError('Invalid canvas.')
    s,n=re.subn(r'''(?i)\bdata-duration\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)''',f'data-duration="{seconds}"',s,count=1)
    if not n:raise ValueError('Missing data-duration.')
    if (ow,oh)!=(w,h):
        scale=min(w/ow,h/oh)
        s=re.sub(r'\sdata-composition-id\s*=\s*(?:"[^"]*"|\x27[^\x27]*\x27|[^\s>]+)','',s,count=1,flags=re.I)
        wrapper=f'<div data-composition-id="main" data-start="0" data-width="{w}" data-height="{h}" data-duration="{seconds}" style="width:{w}px;height:{h}px;position:relative;overflow:hidden"><div style="width:{ow}px;height:{oh}px;position:absolute;left:{(w-ow*scale)/2}px;top:{(h-oh*scale)/2}px;transform-origin:0 0;transform:scale({scale})">'
        s,n=re.subn(r'(<body\b[^>]*>)',lambda m:m.group()+wrapper,s,count=1,flags=re.I)
        if not n:raise ValueError('Missing body tag.')
        s=re.sub('</body>',r'</div></div></body>',s,flags=re.I)
    return s

class MotionWindow(W.QWidget):
    def __init__(self,parent=None,*legacy):
        super().__init__(parent,C.Qt.Window if legacy else C.Qt.Widget)
        self.job=None;self.process=None;self.session=Session();self.cfg=defaults()
        self.owner=parent.window() if parent else None
        self.setProperty('_fv_skip_restore',True);self.setProperty('_fv_skip_snapshot',True)
        self.stats={}
        self.last=None;self.previous='';self.player=None;self.busy=False
        self.setWindowTitle('FrameVision  /  BloodMotion')
        self.resize(1060,730)
        frame=W.QVBoxLayout(self)
        frame.setContentsMargins(0,0,0,0)
        self.scroll=W.QScrollArea(self)
        self.scroll.setFrameShape(W.QFrame.NoFrame)
        self.scroll.setWidgetResizable(True)
        self.scroll.setVerticalScrollBarPolicy(C.Qt.ScrollBarAlwaysOn)
        self.scroll.setHorizontalScrollBarPolicy(C.Qt.ScrollBarAsNeeded)
        self.body=W.QWidget()
        self.body.setObjectName('bloodmotion_content')
        frame.addWidget(self.scroll)
        outer=W.QVBoxLayout(self.body)
        outer.setSizeConstraint(W.QLayout.SetMinimumSize)
        self.rows=[]

        def row(parent):
            box=W.QHBoxLayout()
            parent.addLayout(box)
            self.rows.append(box)
            return box
        def button(box,label,fn):
            b=W.QPushButton(label);box.addWidget(b);b.clicked.connect(lambda checked=False:fn());return b
        top=row(outer)
        self.model=W.QLabel('Idle');self.model.setMinimumWidth(55);top.addWidget(self.model,1)
        button(top,'Open project',self.open_project)
        button(top,'Save project',self.save)
        button(top,'Output folder',lambda:self.show_path(OUTPUT))
        modelrow=row(outer)
        self.backend=W.QComboBox();self.backend.addItems(['Magnitude','llama.cpp']);self.backend.setCurrentText(self.cfg['backend'])
        modelrow.addWidget(self.backend)
        self.path=W.QLineEdit(str(self.cfg['path']));self.path.setPlaceholderText('Choose a GGUF model');modelrow.addWidget(self.path,1)
        self.path.setCursorPosition(len(self.path.text()))
        self.pick=button(modelrow,'Browse',self.choose)
        modelrow=row(outer)
        self.tune=button(modelrow,'Settings',self.options)
        self.loadbtn=button(modelrow,'Load',lambda:self.start_task('load'))
        self.unloadbtn=button(modelrow,'Unload',lambda:self.start_task('unload'))
        self.recoverbtn=button(modelrow,'Recover…',self.recover_model)
        self.recoverbtn.setToolTip('Check a stuck model, expired lock or busy Magnitude port')
        self.alert=W.QWidget()
        box=W.QVBoxLayout(self.alert)
        box.setContentsMargins(0,0,0,0)
        self.reason=W.QLabel()
        self.reason.setTextFormat(C.Qt.PlainText)
        self.reason.setWordWrap(True)
        box.addWidget(self.reason)
        self.retry_recovery=button(box,'Recover model…',self.recover_model)
        outer.addWidget(self.alert)
        self.alert.hide()
        from helpers.bloodmotion_director import DirectorPanel
        self.workflows=W.QTabBar()
        self.workflows.addTab('Animation Studio')
        self.workflows.addTab('Animation Director')
        outer.addWidget(self.workflows)
        self.director=DirectorPanel(self)
        outer.addWidget(self.director,1)
        self.director.hide()
        split=self.split=W.QSplitter();outer.addWidget(split,1)
        split.setChildrenCollapsible(False)
        pane=self.editor=W.QWidget();split.addWidget(pane);left=W.QVBoxLayout(pane)
        left.addWidget(W.QLabel('Describe a scene or request a change'))
        self.prompt=W.QPlainTextEdit();self.prompt.setPlaceholderText('A tiny sailboat races a storm toward a lighthouse. Lightning reveals the cliffs just before the beam finds the boat.')
        left.addWidget(self.prompt,1)
        opts=row(left)
        self.resolution=W.QComboBox();self.resolution.setEditable(True);self.resolution.addItems(['1280x720','1920x1080','1080x1920','1080x1080','2560x1440','3840x2160'])
        opts.addWidget(self.resolution)
        self.seconds=W.QSpinBox();self.seconds.setRange(1,600);self.seconds.setValue(8);self.seconds.setSuffix(' s');opts.addWidget(self.seconds)
        self.fps=W.QComboBox();self.fps.addItems(['24','25','30','50','60']);opts.addWidget(self.fps);opts.addWidget(W.QLabel('fps'))
        actions=row(left)
        self.new=button(actions,'Create scene',lambda:self.generate(False))
        self.revise=button(actions,'Revise',lambda:self.generate(True))
        button(actions,'Undo',self.undo)
        self.auto=W.QCheckBox('Render a draft after generation');self.auto.setChecked(True);left.addWidget(self.auto)
        left.addWidget(W.QLabel('Export'))
        export=row(left)
        self.format=W.QComboBox();self.format.addItems(['MP4','WebM','GIF','PNG sequence']);export.addWidget(self.format)
        self.quality=W.QComboBox();self.quality.addItems(['High','Standard','Draft']);export.addWidget(self.quality)
        self.render_btn=button(export,'Render',lambda:self.render(False))
        self.stop_btn=button(left,'Stop',self.stop);self.stop_btn.setEnabled(False)
        side=self.viewer=W.QWidget();split.addWidget(side);right=W.QVBoxLayout(side)
        self.tabs=W.QTabWidget();right.addWidget(self.tabs,1)
        self.preview=W.QLabel('Your first draft will appear here.');self.preview.setAlignment(C.Qt.AlignCenter)
        self.tabs.addTab(self.preview,'Preview')
        try:
            from PySide6.QtMultimedia import QMediaPlayer
            from PySide6.QtMultimediaWidgets import QVideoWidget
            self.video=QVideoWidget();self.player=QMediaPlayer(self)
            self.player.setVideoOutput(self.video);self.tabs.removeTab(0);self.tabs.addTab(self.video,'Preview')
            self.player.errorOccurred.connect(lambda *a:self.note('Preview unavailable. Use Open result to play the file.'))
        except Exception:logger.info('Using external playback.')
        self.source=W.QPlainTextEdit();self.source.setPlaceholderText('Generated HTML appears here. You can also paste or import a self-contained HTML scene.')
        self.tabs.addTab(self.source,'HTML source')
        self.log=W.QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumBlockCount(400);self.tabs.addTab(self.log,'Log')
        controls=row(right)
        self.draft=button(controls,'Render draft',lambda:self.render(True))
        button(controls,'Replay',self.replay)
        button(controls,'Open result',lambda:self.show_path(self.last or OUTPUT))
        button(controls,'Log file',lambda:self.show_path(LOG))
        for layout in (left,right):
            layout.setSizeConstraint(W.QLayout.SetMinimumSize)
        self.preview.setWordWrap(True)
        self._watched=[self.backend,self.seconds,self.fps,self.resolution,self.format,self.quality]
        for field in self._watched:
            field.setFocusPolicy(C.Qt.StrongFocus)
            field.installEventFilter(self)
        self.scroll.setWidget(self.body)
        self.reflow=C.QTimer(self)
        self.reflow.setSingleShot(True)
        self.reflow.timeout.connect(self._layout_content)
        self.scroll.viewport().installEventFilter(self)
        self.reflow.start(0)
        self.summary=W.QLabel();self.summary.setWordWrap(True);outer.addWidget(self.summary)
        self.status=W.QLabel();self.status.setWordWrap(True);outer.addWidget(self.status)
        self.workflows.currentChanged.connect(self.switch_workflow)
        self.timer=C.QTimer(self);self.timer.timeout.connect(self.tick);self.timer.start(600)
        self.tick()
        if self.owner:self.owner.installEventFilter(self)
        if SETTINGS.is_file():
            try:self.restore(json.loads(SETTINGS.read_text(encoding='utf8')))
            except Exception as e:logger.warning('Settings: %s',e)
        if (OUTPUT/'latest.json').is_file():
            try:
                last=json.loads((OUTPUT/'latest.json').read_text(encoding='utf8'))
                self.source.setPlainText(last['html']);self.prompt.setPlainText(last['prompt'])
                self.tabs.setCurrentIndex(1)
            except Exception:logger.exception('Restoring previous scene')
        self.note('Ready. Choose a GGUF or use the selected model.' if ENGINE.exists() else 'Run presets/extra_env/Install_BloodMotion.cmd.')
    def switch_workflow(self,index):
        if index:self.pause_preview()
        for w in (self.split,self.summary,self.status):
            w.setVisible(not index)
        for i in range(1,self.rows[0].count()):
            self.rows[0].itemAt(i).widget().setVisible(not index)
        self.director.setVisible(bool(index))
        self.reflow.start(0)
    def eventFilter(self,obj,event):
        if event.type()==C.QEvent.Wheel and obj in self._watched:
            event.ignore()
            return True
        if event.type() in (C.QEvent.Resize,C.QEvent.Show) and hasattr(self,'reflow') and obj is self.scroll.viewport():
            self.reflow.start(0)
        if event.type()==C.QEvent.Close and self.busy and obj is self.owner:
            event.ignore()
            W.QMessageBox.information(self.owner,'BloodMotion','BloodMotion is working. Stop the job or wait for it to finish before closing.')
            self.note('Wait for the active job or use Stop before closing FrameVision.')
            return True
        return super().eventFilter(obj,event)
    def show_path(self,path):
        G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(str(path)))
    def scroll_to_recovery(self):
        if self.alert.isVisible():self.scroll.ensureWidgetVisible(self.retry_recovery,10,35)
    def recover_model(self):
        if self.busy:return
        if self.session.alive():
            shared=self.session.shared
            action='Disconnect' if shared else 'Unload'
            detail='The shared server will keep running until you explicitly stop it.' if shared else 'This stops your current BloodMotion model.'
            if W.QMessageBox.question(self,'Model recovery',action+' before checking? '+detail,
                    W.QMessageBox.Yes|W.QMessageBox.No,W.QMessageBox.No)==W.QMessageBox.Yes:
                self.start_task('unload',recover=True)
            return
        from helpers.bloodmotion_recovery import Recovery
        dialog=Recovery(self)
        dialog.start()
        dialog.exec()
        result=dialog.report.toPlainText().strip()
        dialog.deleteLater()
        if result:
            self.log.appendPlainText(result)
            self.alert.hide()
            self.note('Recovery report saved in the Log tab.')
        self.tick()
    def note(self,msg):
        if re.search(r'port 10100|recover_bloodmotion|reserved by|model lock|magnitude is running|magnitude is still stopping|shared magnitude session ended',str(msg),re.I):
            self.reason.setText(str(msg)[:350])
            self.alert.show()
            C.QTimer.singleShot(0,self.scroll_to_recovery)

        if hasattr(self,'director') and self.workflows.currentIndex() and not self.director.job and not self.director.queue_active:
            self.director.status.setText(str(msg))
        logger.info('%s',msg);self.log.appendPlainText(str(msg));self.status.setText(str(msg)[:350])
    def values(self):
        return dict(size=self.resolution.currentText(),seconds=self.seconds.value(),fps=self.fps.currentText(),format=self.format.currentText(),quality=self.quality.currentText(),auto=self.auto.isChecked())
    def project(self):
        return dict(self.values(),prompt=self.prompt.toPlainText(),html=self.source.toPlainText())
    def restore(self,d):
        for k in ('size','fps','quality','format'):
            if k in d:getattr(self,'resolution' if k=='size' else k).setCurrentText(str(d[k]))
        self.seconds.setValue(int(d.get('seconds',8)));self.auto.setChecked(bool(d.get('auto',True)))
        if 'html' in d:self.source.setPlainText(d['html']);self.prompt.setPlainText(d.get('prompt',''))
    def save(self):
        name,_=W.QFileDialog.getSaveFileName(self,'Save project',str(OUTPUT/'scene.json'),'Project (*.json)')
        if name:
            try:write(Path(name),self.project());self.note('Saved '+name)
            except Exception as e:self.note(e)
    def open_project(self):
        if self.busy:return
        name,_=W.QFileDialog.getOpenFileName(self,'Open animation',str(OUTPUT),'Animation (*.json *.html *.htm)')
        if name:
            try:
                p=Path(name);s=p.read_text(encoding='utf-8-sig');self.previous=self.source.toPlainText()
                if p.suffix.lower()=='.json':self.restore(json.loads(s))
                else:
                    parser=Scene();parser.feed(s);r=parser.root
                    if r:
                        self.resolution.setCurrentText(r['data-width']+'x'+r['data-height'])
                        self.seconds.setValue(round(float(r['data-duration'])))
                    self.source.setPlainText(s)
                self.stats={};self.summary.clear();self.tabs.setCurrentIndex(1);self.note('Loaded '+name)
            except Exception as e:self.note(e)
    def undo(self):
        if not self.busy and self.previous:
            old=self.source.toPlainText();self.source.setPlainText(self.previous);self.previous=old;self.tabs.setCurrentIndex(1)
    def changeEvent(self,event):
        super().changeEvent(event)
        if event.type() in (C.QEvent.FontChange,C.QEvent.StyleChange) and hasattr(self,'reflow'):
            self.reflow.start(0)

    def _layout_content(self):
        # Size to the active FrameVision theme. The outer viewport scrolls
        # before either splitter pane can compress its controls.
        width=self.scroll.viewport().width()
        if width<2:return
        margins=self.body.layout().contentsMargins()
        available=width-margins.left()-margins.right()
        line=self.prompt.fontMetrics().lineSpacing()
        self.prompt.setMinimumHeight(max(136,6*line+20))
        self.tabs.setMinimumHeight(max(284,13*line+36))
        for field in self._watched+[self.path]+self.body.findChildren(W.QPushButton):
            field.setMinimumHeight(field.sizeHint().height())
        widths=[]
        for box in self.rows:
            fields=[box.itemAt(i).widget() for i in range(box.count())]
            need=sum(max(w.minimumSizeHint().width(),w.minimumWidth()) for w in fields)
            widths.append(need+max(0,box.spacing())*(len(fields)-1)+8)
        left=max(355,max(widths[3:6])+28)
        right=max(455,widths[6]+28)
        wide=available>=max(840,left+right+self.split.handleWidth())
        direction=C.Qt.Horizontal if wide else C.Qt.Vertical
        changed=self.split.orientation()!=direction
        if changed:self.split.setOrientation(direction)
        for i,box in enumerate(self.rows):
            limit=available if i<3 else available-24
            stack=widths[i]>limit and (i<3 or not wide)
            box.setDirection(W.QBoxLayout.TopToBottom if stack else W.QBoxLayout.LeftToRight)
        for pane in (self.editor,self.viewer):
            layout=pane.layout()
            layout.invalidate()
            layout.activate()
            pane.setMinimumSize(layout.minimumSize())
        if changed or not getattr(self,'initial_sizes',False):
            self.split.setSizes([left,available-left] if wide else
                                [self.editor.minimumHeight(),self.viewer.minimumHeight()])
            self.initial_sizes=True
        self.split.updateGeometry()
        self.body.layout().invalidate()
        self.body.layout().activate()

    def choose(self):
        path=resolve(self.path.text() or self.cfg['folder'])
        if not path.is_dir():path=path.parent
        name,_=W.QFileDialog.getOpenFileName(self,'Select model',str(path),'GGUF (*.gguf)')
        if name:self.path.setText(first(name))
    def options(self):
        dlg=W.QDialog(self);dlg.setWindowTitle('BloodMotion model settings')
        form=W.QFormLayout(dlg)
        runner=W.QLineEdit(self.cfg['runner']);runner.setMinimumWidth(300)
        line=W.QHBoxLayout();line.addWidget(runner)
        browse=W.QPushButton('Browse');line.addWidget(browse)
        browse.clicked.connect(lambda:runner.setText(W.QFileDialog.getOpenFileName(dlg,'Select llama-server',str(BIN),'Server (llama-server.exe)')[0] or runner.text()))
        form.addRow('llama.cpp server',line)
        ctx=W.QSpinBox();ctx.setRange(1024,1048576);ctx.setSingleStep(1024);ctx.setValue(int(self.cfg['context']))
        tokens=W.QSpinBox();tokens.setRange(256,131072);tokens.setSingleStep(1024);tokens.setValue(int(self.cfg['tokens']))
        form.addRow('Context',ctx);form.addRow('Max reply tokens',tokens)
        buttons=W.QDialogButtonBox(W.QDialogButtonBox.Ok|W.QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept);buttons.rejected.connect(dlg.reject);form.addRow(buttons)
        if dlg.exec():
            self.cfg.update(runner=runner.text(),context=ctx.value(),tokens=tokens.value())
            self.save_config()
    def save_config(self):
        self.cfg.update(path=first(self.path.text().strip().strip('"')),backend=self.backend.currentText())
        write(PREF,self.cfg)
    def tick(self):
        alive=self.session.alive()
        self.model.setText(('Shared' if self.session.shared else 'Loaded') if alive else 'Idle')
        self.unloadbtn.setText('Disconnect' if self.session.shared else 'Unload')
        self.unloadbtn.setToolTip('Leave Magnitude running for other clients' if self.session.shared else 'Unload this model')
        for b in (self.recoverbtn,self.retry_recovery):b.setEnabled(not self.busy)
        self.model.setToolTip(self.session.model)
        for widget in [self.backend,self.path,self.pick,self.tune,self.loadbtn]:
            widget.setEnabled(not self.busy and not alive)
        # Director is queue-owned. The Studio keeps its manual model controls.
        if self.workflows.currentIndex():
            self.loadbtn.setEnabled(False)
            self.loadbtn.setToolTip('The queue worker loads the Director model when its job starts.')
        else:
            self.loadbtn.setToolTip('Load the model for Animation Studio.')
        self.unloadbtn.setEnabled(not self.busy and alive)
        if self.busy and self.workflows.currentIndex() and not self.director.job:
            self.director.status.setText(f'{self.activity}   {int(time.monotonic()-self.started)} s')
        if self.busy:self.status.setText(f'{self.activity}   {int(time.monotonic()-self.started)} s')
    def set_busy(self,flag,activity=''):
        self.workflows.setEnabled(not flag)
        self.director.stop.setEnabled(flag)
        self.director.form.setEnabled(not flag)
        self.busy=flag;self.activity=activity;self.started=time.monotonic()
        for b in (self.new,self.revise,self.render_btn,self.draft,self.prompt,self.resolution,self.seconds,self.fps,self.format,self.quality):b.setEnabled(not flag)
        self.source.setReadOnly(flag);self.stop_btn.setEnabled(flag)
        self.tick()
        if flag:self.note(activity)
    def start_task(self,mode,messages=None,recover=False):
        if self.busy:return
        try:
            self.save_config()
            self.cancelled=False
            if messages:self.stats={};self.summary.clear()
            self.job=Task(self.session,dict(self.cfg),mode,messages,self)
            self.job.recover=recover
            self.job.shared=self.session.shared
            self.job.stage.connect(self.stage_changed)
            self.job.finished.connect(self.finished_job)
            activity='Unloading' if mode=='unload' else ('Writing animation' if self.session.alive() else 'Loading model')
            self.set_busy(True,activity);self.job.start()
        except Exception as exc:self.fail(str(exc))
    def stage_changed(self,text):
        text=text.replace('Checking ACE / GPU availability','Checking GPU availability')
        self.activity=text;self.started=time.monotonic();self.note(text)
    def timings(self):
        stats=self.stats
        labels=[f'{k} {stats[k]:.1f}s' for k in ('Load','Generation','Render') if k in stats]
        if stats.get('tokens') and stats.get('Generation'):
            labels.append(f"{stats['tokens']} tokens · {stats['tokens']/stats['Generation']:.1f} tok/s")
        if stats.get('fps'):labels.append(f"{stats['fps']:.1f} render fps")
        total=sum(stats.get(k,0) for k in ('Load','Generation','Render'))
        if len(labels)>1:labels.append(f'Active time {total:.1f}s')
        text='   |   '.join(labels)
        self.summary.setText(text);self.log.appendPlainText(text);logger.info(text)
    def dims(self):
        w,h=map(int,re.split('[xX×]',self.resolution.currentText()))
        if any(n%2 or not 64<=n<=7680 for n in (w,h)):raise ValueError('Use even dimensions between 64 and 7680.')
        return w,h,self.seconds.value()
    def generate(self,rev):
        if self.busy:return
        try:
            prompt=self.prompt.toPlainText().strip();source=self.source.toPlainText()
            if not prompt:raise ValueError('Describe your animation or the change you want.')
            if rev and not source:raise ValueError('Create or open a scene first.')
            w,h,d=self.dims()
            msg=f'Canvas {w}x{h}, duration {d} seconds. '+prompt
            if rev:msg+='\nRevise this source:\n'+source
            messages=[dict(role='system',content=skill_sections('Animation source')),dict(role='user',content=msg+'\n/no_think')]
            self.start_task('generate',messages)
        except Exception as e:self.fail(str(e))
    def finished_job(self):
        job=self.job;self.job=None;job.deleteLater()
        self.set_busy(False)
        if self.cancelled:self.note('Cancelled.');return
        if job.error:self.fail(job.error);return
        self.alert.hide()
        result=job.result
        if 'load' in result:self.stats={'Load':result['load']}
        if 'content' in result:
            self.stats.update(Generation=result['generation'],tokens=result['tokens'])
            self.timings()
            self.generated(result)
        else:
            if 'load' in result:self.timings()
            message='Disconnected. Magnitude is still running. Use Recover to check it.' if job.shared else 'Model unloaded.'
            self.note(message if job.mode=='unload' else 'Ready · '+self.session.model)
            if job.recover:C.QTimer.singleShot(0,self.recover_model)
    def generated(self,data):
        if self.cancelled:return
        self.set_busy(False)
        try:
            raw=str(data.get('content','') if isinstance(data,dict) else data)
            self.previous=self.source.toPlainText()
            self.source.setPlainText(raw.split('</think>')[-1])
            self.tabs.setCurrentIndex(1)
            html=prepare(raw,*self.dims())
            self.source.setPlainText('<!doctype html>\n'+re.search(r'<html\b.*?</html\s*>',raw.split('</think>')[-1],re.I|re.S).group())
            write(OUTPUT/'latest.json',self.project())
            self.note('Scene created. Edit the source or request a revision.')
            if self.auto.isChecked():self.render(True)
        except Exception as e:self.fail(str(e))
    def fail(self,msg):
        self.set_busy(False);self.note(str(msg));self.tabs.setCurrentIndex(2)
    def stop(self):
        if self.process:
            self.cancelled=True
            if os.name=='nt':
                C.QProcess.startDetached('taskkill.exe',['/PID',str(self.process.processId()),'/T','/F'])
            else:self.process.kill()
        elif self.job and self.job.isRunning():
            self.cancelled=True;self.job.requestInterruption();self.activity='Stopping'
            if self.job.loading and self.session.runtime:self.session.runtime.cancelled.set()
        else:self.fail('Cancelled.')
    def render(self,draft):
        if self.busy:return
        try:
            if not ENGINE.is_file():raise ValueError('Run presets/extra_env/Install_BloodMotion.cmd to repair the renderer.')
            html=prepare(self.source.toPlainText(),*self.dims())
            fmt='mp4' if draft else ['mp4','webm','gif','png-sequence'][self.format.currentIndex()]
            q='draft' if draft else self.quality.currentText().lower()
            if fmt!='mp4' and q=='draft':raise ValueError('Choose High or Standard for this format.')
            if q!='draft' and not (BIN/'ffmpeg.exe').exists() and not (ROOT/'bin/ffmpeg.exe').exists():raise ValueError('FFmpeg is missing in presets/bin. Draft MP4 still works.')
            self.dest=OUTPUT/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            scene=self.dest/'scene';scene.mkdir(parents=True)
            (scene/'index.html').write_text(html,encoding='utf8')
            write(self.dest/'project.json',self.project());write(SETTINGS,self.values())
            name='frames' if fmt=='png-sequence' else 'film.'+fmt
            self.target=self.dest/name
            args=['render','scene/','--fps',self.fps.currentText(),'-o',name]
            if fmt!='mp4':args+=['--format',fmt]
            if q!='standard':args+=['--quality',q]
            self.cancelled=False;self.set_busy(True,'Rendering '+q+' '+fmt)
            p=self.process=C.QProcess(self);p.setWorkingDirectory(str(self.dest))
            env=C.QProcessEnvironment.systemEnvironment()
            env.insert('PATH',os.pathsep.join([str(BIN),str(ROOT/'bin'),env.value('PATH')]))
            p.setProcessEnvironment(env);p.setProcessChannelMode(C.QProcess.MergedChannels)
            p.readyReadStandardOutput.connect(self.read_log)
            p.finished.connect(self.render_done)
            p.errorOccurred.connect(self.process_error)
            logger.info('Run %s %s in %s',ENGINE,args,self.dest)
            p.start(str(ENGINE),args)
        except Exception as e:self.fail(str(e))
    def process_error(self,error):
        if error==C.QProcess.FailedToStart and self.process:
            p=self.process;self.process=None;self.fail(p.errorString());p.deleteLater()
    def read_log(self):
        if self.process:
            s=bytes(self.process.readAllStandardOutput()).decode('utf8','replace').strip()
            if s:logger.info('%s',s);self.log.appendPlainText(s)
    def render_done(self,code,status):
        self.read_log();p=self.process;self.process=None;p.deleteLater()
        elapsed=time.monotonic()-self.started
        self.set_busy(False)
        if self.cancelled:self.fail('Render stopped.');return
        is_png=self.target.name=='frames'
        if code or (not any(self.dest.rglob('*.png')) if is_png else not self.target.is_file() or not self.target.stat().st_size):
            self.fail(f'Render failed (exit {code}). See logs/bloodmotion.log');return
        self.last=self.dest if is_png else self.target
        self.stats.update(Render=elapsed,fps=self.seconds.value()*int(self.fps.currentText())/max(elapsed,.001))
        self.timings()
        try:write(self.dest/'timings.json',self.stats)
        except OSError:logger.exception('Timing file')
        self.note(f'Saved in {elapsed:.1f} s  ·  {self.last}')
        self.replay()
    def replay(self):
        if not self.last:return
        if self.player and self.last.suffix in ('.mp4','.webm'):
            self.tabs.setCurrentIndex(0);self.player.setSource(C.QUrl.fromLocalFile(str(self.last)));self.player.setPosition(0);self.player.play()
        else:self.show_path(self.last)
    def pause_preview(self):
        if self.player:self.player.pause()
    def closeEvent(self,event):
        if self.busy:
            event.ignore();self.note('Stop the active operation before closing.');return
        if self.player:self.player.stop()
        try:self.director.remember()
        except Exception:logger.exception("Director preferences")
        try:self.session.stop();self.save_config()
        except Exception:logger.exception('Closing local session')
        try:
            write(SETTINGS,self.values())
            if self.source.toPlainText().strip():write(OUTPUT/'latest.json',self.project())
        except Exception:logger.exception('Saving settings')
        super().closeEvent(event)

if __name__=='__main__':
    app=W.QApplication(sys.argv)
    window=MotionWindow()
    window.show()
    sys.exit(app.exec())
