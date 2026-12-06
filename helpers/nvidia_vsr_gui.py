import sys,os,datetime,subprocess
from pathlib import Path
_APP_ROOT = Path(__file__).resolve().parents[1]
if str(_APP_ROOT) not in sys.path: sys.path.insert(0,str(_APP_ROOT))
from PySide6.QtCore import Qt,QProcess,QTimer
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,QTabWidget,QScrollArea,QLabel,QLineEdit,QPushButton,QFileDialog,QComboBox,QDoubleSpinBox,QTextEdit,QProgressBar,QMessageBox,QGroupBox,QFormLayout,QCheckBox)
from runtime.fv_nvidea_vsr.core import ROOT,CONFIG,load,save,repo,python_env,find_exe,run_capture

class NoWheelCombo(QComboBox):
    def wheelEvent(self,event):event.ignore()
class NoWheelSpin(QDoubleSpinBox):
    def wheelEvent(self,event):event.ignore()
class Window(QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent);self.setWindowTitle('Upscale video with VSR');self.resize(870,690)
        if parent is not None:self.setWindowFlags(Qt.WindowType.Widget)
        self.settings=load();self.process=None;self.task='';self.logfile=None
        tabs=QTabWidget();self.setCentralWidget(tabs)
        tabs.addTab(self.make_work(),'Upscaler');tabs.addTab(self.make_advanced(),'Advanced / Install / Logs')
        self.tabs=tabs;self.update_status();self.append('Ready. Upscaling runs through the FrameVision Queue.')
        self.engine_changed()
    def scroll(self):
        area=QScrollArea();area.setWidgetResizable(True);area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff);area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        inner=QWidget();lay=QVBoxLayout(inner);lay.setContentsMargins(18,18,18,18);lay.setSpacing(14)
        area.setWidget(inner);return area,lay
    def line_row(self,label,key,directory=False):
        row=QHBoxLayout(); edit=QLineEdit(self.settings.get(key,''));button=QPushButton('Browse…')
        def browse():
            if directory:
                path=QFileDialog.getSaveFileName(self,'Save output',str(ROOT/'output'/'upscale'/'upscaled.mp4'),'MP4 video (*.mp4)')[0]
            else:path=QFileDialog.getOpenFileName(self,'Choose source video',str(ROOT),'Video (*.mp4 *.mov *.mkv *.webm *.avi)')[0]
            if path:
                edit.setText(path)
                if key=='input':self.update_dimensions()
        button.clicked.connect(browse);row.addWidget(edit,1);row.addWidget(button)
        edit.editingFinished.connect(self.save_settings)
        setattr(self,key+'_edit',edit)
        return label,row
    def make_work(self):
        area,layout=self.scroll()
        title=QLabel('Upscale video with VSR');title.setStyleSheet('font-size:22px;font-weight:700');layout.addWidget(title)
        self.engine=NoWheelCombo();self.engine.addItems(['NVIDIA VSR (fast)','RelayVSR (more detail)']);self.engine.setCurrentIndex(1 if self.settings.get('engine')=='relayvsr' else 0);layout.addWidget(self.engine)
        self.engine_info=QLabel();self.engine_info.setWordWrap(True);layout.addWidget(self.engine_info)
        box=QGroupBox('Source and output');form=QFormLayout(box)
        for label,key,directory in [('Input video','input',False),('Output MP4','output',True)]:
            caption,row=self.line_row(label,key,directory);form.addRow(caption,row)
        layout.addWidget(box)
        options=QGroupBox('Upscale options');f=QFormLayout(options)
        self.res=NoWheelCombo();self.res.addItems(['1×','2×','3×','4×']);self.res.setCurrentIndex(max(0,min(3,int(self.settings.get('scale',2))-1)));f.addRow('Output scale:',self.res)
        self.dimensions_label=QLabel('Select an input video to calculate the output resolution.');self.dimensions_label.setWordWrap(True);f.addRow('Output dimensions:',self.dimensions_label)
        self.quality=NoWheelCombo();self.quality.addItems(['BICUBIC','LOW','MEDIUM','HIGH','ULTRA','STREAMING_MEDIUM','STREAMING_ULTRA']);self.quality.setCurrentText(self.settings['quality']);f.addRow('NVIDIA quality:',self.quality);self.quality.setToolTip('Higher quality can improve edges and compression artifacts without reconstructing substantial new detail.')
        self.strength=NoWheelSpin();self.strength.setRange(0,1);self.strength.setDecimals(2);self.strength.setSingleStep(.05);self.strength.setValue(float(self.settings['strength']));f.addRow('AI strength:',self.strength);self.strength.setToolTip('0 = minimum AI influence; 1 = maximum. NVIDIA VSR only.')
        self.residency=NoWheelCombo();self.residency.addItems(['static','dynamic']);self.residency.setCurrentText(self.settings.get('residency','static'));f.addRow('RelayVRAM residency:',self.residency);self.residency.setToolTip('Static is the default; dynamic enables native ComfyUI dynamic VRAM management.')
        self.encoder=NoWheelCombo();self.encoder.addItems(['auto','libx264','h264_nvenc']);self.encoder.setCurrentText(self.settings.get('encoder','auto'));f.addRow('Relay output encoder:',self.encoder)
        self.unblur=QCheckBox('Second pass: NVIDIA deblur');self.unblur.setChecked(bool(self.settings.get('unblur_enabled',False)));self.unblur.setToolTip('Optional same-resolution DEBLUR_ULTRA pass at strength 0.5. Adds processing time.');f.addRow('Cleanup:',self.unblur);self.unblur.toggled.connect(self.save_settings)
        self.options_form=f
        layout.addWidget(options)
        self.res.currentTextChanged.connect(self.update_dimensions);self.res.currentTextChanged.connect(self.save_settings);self.quality.currentTextChanged.connect(self.save_settings);self.strength.valueChanged.connect(self.save_settings)
        info=QLabel('Original audio is retained when compatible with MP4. Leave output blank for a unique filename in output/upscale/. Progress and cancellation are handled by the FrameVision Queue.');info.setWordWrap(True);layout.addWidget(info)
        row=QHBoxLayout();self.start=QPushButton('Add to Queue');self.stop=QPushButton('Cancel diagnostics');self.stop.setEnabled(False);self.stop.hide()
        row.addWidget(self.start);row.addWidget(self.stop);self.start.clicked.connect(self.start_job);self.stop.clicked.connect(self.cancel);layout.addLayout(row)
        self.work_state=QLabel('Idle');layout.addWidget(self.work_state)
        self.work_progress=QProgressBar();self.work_progress.setRange(0,100);self.work_progress.setValue(0);layout.addWidget(self.work_progress)
        self.input_edit.editingFinished.connect(self.update_dimensions)
        self.engine.currentIndexChanged.connect(self.engine_changed);self.residency.currentTextChanged.connect(self.save_settings);self.encoder.currentTextChanged.connect(self.save_settings)
        self.update_dimensions()
        layout.addStretch();return area
    def make_advanced(self):
        area,layout=self.scroll()
        heading=QLabel('Installation, diagnostics and logs');heading.setStyleSheet('font-size:22px;font-weight:700');layout.addWidget(heading)
        self.status=QLabel();self.status.setWordWrap(True);layout.addWidget(self.status)
        row=QHBoxLayout();self.install=QPushButton('Install / Repair selected backend');self.verify=QPushButton('Verify dependencies');row.addWidget(self.install);row.addWidget(self.verify);layout.addLayout(row)
        self.install.clicked.connect(self.start_install);self.verify.clicked.connect(self.verify_setup)
        self.sdk_note=QLabel('NVIDIA proprietary VFX SDK/models: the installer handles the public Python sample and its pip requirements. SDK runtime/models may require acceptance or downloads through NVIDIA. Check official SDK instructions if model loading fails.');self.sdk_note.setWordWrap(True);layout.addWidget(self.sdk_note)
        sdk=QPushButton('Open official NVIDIA VFX SDK documentation');sdk.clicked.connect(lambda:__import__('webbrowser').open('https://docs.nvidia.com/maxine/vfx/latest/'));layout.addWidget(sdk)
        binbox=QGroupBox('Tools');f=QFormLayout(binbox)
        self.ffmpeg=QLineEdit(self.settings.get('ffmpeg',''));self.ffprobe=QLineEdit(self.settings.get('ffprobe',''))
        f.addRow('FFmpeg override (optional):',self.ffmpeg);f.addRow('FFprobe override (optional):',self.ffprobe)
        self.ffmpeg.editingFinished.connect(self.save_settings);self.ffprobe.editingFinished.connect(self.save_settings)
        layout.addWidget(binbox)
        self.progress=QProgressBar();self.progress.setRange(0,100);self.progress.setValue(0);layout.addWidget(self.progress)
        self.progress_label=QLabel('No task running');layout.addWidget(self.progress_label)
        row=QHBoxLayout();clear=QPushButton('Clear displayed log');open_logs=QPushButton('Open logs folder');row.addWidget(clear);row.addWidget(open_logs);layout.addLayout(row)
        self.logs=QTextEdit();self.logs.setReadOnly(True);self.logs.document().setMaximumBlockCount(2000);self.logs.setMinimumHeight(270);layout.addWidget(self.logs)
        cancel=QPushButton('Cancel diagnostics / install');cancel.clicked.connect(self.cancel);layout.addWidget(cancel)
        clear.clicked.connect(self.logs.clear);open_logs.clicked.connect(lambda:os.startfile(ROOT/'logs') if os.name=='nt' else None)
        return area
    def update_dimensions(self, *_):
        if not hasattr(self,'dimensions_label'):return
        source=Path(self.input_edit.text().strip())
        if not source.is_file():
            self.dimensions_label.setText('Select an existing input video to calculate output size.')
            return
        ffprobe=find_exe('ffprobe',self.ffprobe.text() if hasattr(self,'ffprobe') else self.settings.get('ffprobe',''))
        if not ffprobe:
            self.dimensions_label.setText('Install ffprobe.exe in presets/bin/ to detect video dimensions.')
            return
        try:
            result=run_capture([ffprobe,'-v','error','-select_streams','v:0','-show_entries','stream=width,height','-of','csv=p=0:s=x',str(source)])
            width,height=(int(x) for x in result.strip().splitlines()[0].split('x'))
            scale=int(self.res.currentText().rstrip("×") or "2")
            self.dimensions_label.setText(f'{width} × {height}  →  {width*scale} × {height*scale}  ({scale}×)')
        except (ValueError,IndexError,OSError) as exc:
            self.dimensions_label.setText(f'Cannot detect dimensions: {exc}')

    def save_settings(self):
        if not hasattr(self,'res') or not hasattr(self,'ffmpeg'):return
        d={'input':self.input_edit.text(),'output':self.output_edit.text(),'scale':int(self.res.currentText().rstrip("×") or "2"),'quality':self.quality.currentText(),'strength':self.strength.value(),'ffmpeg':self.ffmpeg.text(),'ffprobe':self.ffprobe.text(),'engine':self.engine_key(),'residency':self.residency.currentText(),'encoder':self.encoder.currentText(),'unblur_enabled':self.unblur.isChecked()}
        self.settings.update(d);save(self.settings)
    def append(self,message):
        message=message.rstrip('\r\n');self.logs.append(message)
        if self.logfile:
            with open(self.logfile,'a',encoding='utf-8',errors='replace') as f:f.write(message+'\n')
        if 'STAGE ' in message:
            import re
            m=re.search(r'STAGE (\d+)/(\d+)',message)
            if m:self.progress.setValue(int(100*(int(m.group(1))-1)/int(m.group(2))))
        if 'VSR_STAGE:' in message:self.progress_label.setText(message)
    def engine_key(self):
        return 'relayvsr' if self.engine.currentIndex()==1 else 'nvidia_vsr'
    def relay_python(self):
        return ROOT/'environments/relayvsr/Scripts/python.exe'
    def engine_changed(self, *_):
        relay=self.engine_key()=='relayvsr'
        self.engine_info.setText('RelayVSR reconstructs finer detail while generally preserving character identity. Slower and more GPU/RAM intensive. Uses the X4 INT8 model for all output scales.' if relay else 'NVIDIA VSR is very fast and conservative: it preserves existing faces and detail, with adjustable AI influence. Best for already sharp footage.')
        self.engine.setToolTip(self.engine_info.text())
        old=self.res.currentText();self.res.blockSignals(True);self.res.clear();self.res.addItems(['1×','2×','3×','4×'] if relay else ['1×','2×','3×']);self.res.setCurrentText(old if old in [self.res.itemText(i) for i in range(self.res.count())] else '2×');self.res.blockSignals(False)
        for field in (self.quality,self.strength,self.unblur,self.residency,self.encoder):
            visible=relay if field in (self.residency,self.encoder) else not relay
            field.setVisible(visible);label=self.options_form.labelForField(field)
            if label:label.setVisible(visible)
        self.update_dimensions();self.save_settings()
        if hasattr(self,'status'):self.update_status()
    def update_status(self):
        if self.engine_key()=='relayvsr':
            base=ROOT/'models/relayvsr/native'
            items=[('Relay Python',self.relay_python()),('Native ComfyUI',base/'native_comfy/comfy/ldm/wan/model_vsr.py'),('X4 INT8 model',base/'diffusion_models/relayvsr_x4_int8_convrot.safetensors'),('X4 VAE',base/'vae/relayvsr_flash_vae_x4_fp32.safetensors')]
        else:items=[('Sample repo',repo()/'video_super_resolution.py'),('Python environment',python_env())]
        self.status.setText('\n'.join(f'{label}: {"Found" if path.is_file() and (path.suffix != ".safetensors" or path.stat().st_size>=50_000_000) else "Missing / incomplete"} — {path}' for label,path in items))
    def run_process(self,task,cmd,cwd=None):
        if self.process and self.process.state()!=QProcess.NotRunning:return
        self.task=task;self.logfile=ROOT/'logs'/(task+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'.log')
        self.process=QProcess(self);self.process.setProcessChannelMode(QProcess.MergedChannels)
        if cwd:self.process.setWorkingDirectory(str(cwd))
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(lambda e:self.append('Process error: '+self.process.errorString()))
        self.process.start(str(cmd[0]),[str(x) for x in cmd[1:]])
        self.start.setEnabled(False);self.install.setEnabled(False);self.stop.setEnabled(True)
        self.progress.setRange(0,0);self.work_progress.setRange(0,0);self.work_state.setText(task+' running…');self.progress_label.setText(task+' running…')
        self.append('Starting '+task)
    def read_output(self):
        text=bytes(self.process.readAllStandardOutput()).decode('utf-8',errors='replace')
        for line in text.splitlines():self.append(line)
    def finished(self,code,status):
        self.read_output();success=code==0 and status==QProcess.NormalExit
        self.append(f'{self.task} {"finished" if success else "failed/cancelled"} (exit code {code})')
        self.progress.setRange(0,100);self.progress.setValue(100 if success else 0)
        self.work_progress.setRange(0,100);self.work_progress.setValue(100 if success else 0)
        self.progress_label.setText('Finished' if success else 'Failed or cancelled — see log')
        self.work_state.setText(self.progress_label.text());self.start.setEnabled(True);self.install.setEnabled(True);self.stop.setEnabled(False);self.update_status()
        if not success:QMessageBox.warning(self,'Task not completed','Check the Advanced tab logs for the exact error.')
    def start_install(self):
        self.tabs.setCurrentIndex(1)
        script=ROOT/'presets/extra_env'/ (self.engine_key()+'_installer.py')
        if not script.is_file():QMessageBox.warning(self,'Installer missing',f'Expected installer: {script}');return
        self.run_process('install',[sys.executable,'-u',script]+(['--models','4'] if self.engine_key()=='relayvsr' else []),ROOT)
    def verify_setup(self):
        self.update_status()
        if self.engine_key()=='relayvsr':
            if not self.relay_python().is_file():QMessageBox.information(self,'Verify','RelayVSR environment not installed.');return
            self.run_process('verify',[self.relay_python(),'-u',ROOT/'runtime/fv_relayvsr/native_inference.py','--verify-imports'],ROOT);return
        if not python_env().is_file():QMessageBox.information(self,'Verify','Environment not installed. Use Install / Repair.');return
        self.tabs.setCurrentIndex(1)
        self.run_process('verify',[python_env(),'-c','import torch,av,nvvfx; print("Dependencies import OK; CUDA:",torch.cuda.is_available(),flush=True)'],ROOT)
    def start_job(self):
        from uuid import uuid4
        self.save_settings();source=Path(self.settings['input']).expanduser().resolve()
        if not source.is_file():QMessageBox.warning(self,'Missing source','Select an existing video file.');return
        relay=self.engine_key()=='relayvsr';scale=int(self.res.currentText().rstrip('×'))
        out=self.output_edit.text().strip()
        outpath=Path(out).expanduser().resolve() if out else ROOT/'output/upscale'/f'{source.stem}_{self.engine_key()}_{scale}x_{uuid4().hex[:8]}.mp4'
        if outpath==source or outpath.suffix.lower()!='.mp4' or outpath.exists():QMessageBox.warning(self,'Output invalid','Choose a new MP4 output, different from the source. Existing files are never overwritten.');return
        ffmpeg=find_exe('ffmpeg',self.settings['ffmpeg']);ffprobe=find_exe('ffprobe',self.settings['ffprobe'])
        if relay:ffmpeg=str(ROOT/'presets/bin/ffmpeg.exe');ffprobe=str(ROOT/'presets/bin/ffprobe.exe')
        if not ffmpeg or not ffprobe or not Path(ffmpeg).is_file() or not Path(ffprobe).is_file():QMessageBox.warning(self,'FFmpeg missing','Install FFmpeg and FFprobe in presets/bin/.');return
        if relay:
            base=ROOT/'models/relayvsr/native'
            required=[self.relay_python(),base/'native_comfy/comfy/ldm/wan/model_vsr.py',base/'native_comfy/main.py',base/'diffusion_models/relayvsr_x4_int8_convrot.safetensors',base/'vae/relayvsr_flash_vae_x4_fp32.safetensors',ROOT/'runtime/fv_relayvsr/native_inference.py',ROOT/'runtime/fv_relayvsr/runner.py']
            cmd=[sys.executable,'-u',ROOT/'runtime/fv_relayvsr/runner.py','--input',source,'--output',outpath,'--scale',str(scale),'--ffmpeg',ffmpeg,'--ffprobe',ffprobe,'--native','--residency-engine',self.residency.currentText(),'--encoder',self.encoder.currentText()]
        else:
            required=[python_env(),repo()/'video_super_resolution.py',ROOT/'runtime/fv_nvidea_vsr/runner.py']
            cmd=[sys.executable,'-u',ROOT/'runtime/fv_nvidea_vsr/runner.py','--input',source,'--output',outpath,'--scale',str(scale),'--quality',self.quality.currentText(),'--strength',str(self.strength.value()),'--ffmpeg',ffmpeg,'--ffprobe',ffprobe]
            if self.unblur.isChecked():cmd+=['--cleanup','DEBLUR_ULTRA','--cleanup-strength','0.5']
        missing=[str(x) for x in required if not x.is_file() or (relay and x.suffix=='.safetensors' and x.stat().st_size<50_000_000)]
        if missing:
            if QMessageBox.question(self,'Backend not installed','Missing:\n'+'\n'.join(missing)+'\n\nOpen installation options?')==QMessageBox.Yes:self.tabs.setCurrentIndex(1)
            return
        try:
            from helpers.queue_adapter import enqueue_tool_job
            label=f'{"RelayVSR" if relay else "NVIDIA VSR"} — {scale}x'
            args={'label':label,'engine':self.engine_key(),'cmd':[str(x) for x in cmd],'cwd':str(ROOT),'outfile':str(outpath),'out_file':str(outpath),'factor':scale,'runner':'direct_command'}
            outpath.parent.mkdir(parents=True,exist_ok=True)
            result=enqueue_tool_job('tools_ffmpeg',str(source),str(outpath.parent),args,priority=550)
            if not result:raise RuntimeError('Queue did not confirm submission.')
            self.work_state.setText('Added to FrameVision Queue — '+outpath.name)
            self.append('Queued: '+str(outpath))
        except Exception as exc:QMessageBox.warning(self,'Queue submission failed',str(exc))
    def cancel(self):
        if self.process and self.process.state()!=QProcess.NotRunning:
            self.append('Cancellation requested')
            # Kill child process tree on Windows to avoid orphaned GPU workers.
            if os.name=='nt':subprocess.run(['taskkill','/PID',str(self.process.processId()),'/T','/F'],capture_output=True)
            else:self.process.kill()
    def closeEvent(self,event):
        if self.process and self.process.state()!=QProcess.NotRunning:
            QMessageBox.warning(self,'Task running','Cancel or finish the task before closing.');event.ignore();return
        self.save_settings();event.accept()
if __name__=='__main__':
    app=QApplication(sys.argv)
    app.setStyleSheet('QPushButton { padding: 8px; } QGroupBox { font-weight: bold; margin-top: 10px; padding-top: 8px; } QLineEdit,QComboBox,QDoubleSpinBox { min-height: 26px; }')
    w=Window();w.showMaximized();sys.exit(app.exec())
