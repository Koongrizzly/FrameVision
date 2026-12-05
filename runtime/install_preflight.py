"""Optional-component preflight for the GrizzlyMax Validate install action.

Keep application installs isolated; models are discovered rather than forcibly migrated.
"""
from __future__ import annotations
import json
import subprocess
from runtime.ffmpeg_tools import bundle_current, tools_ready
from pathlib import Path
from helpers.shared_whisper import shared_python, ct2_medium, cpp_medium
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QComboBox, QFileDialog, QMessageBox, QScrollArea, QWidget, QFormLayout, QDialogButtonBox)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'presets' / 'setsave' / 'install_preflight_paths.json'
BEAT = ROOT / 'BeatSyncFX'

def paths():
    try:
        value = json.loads(CONFIG.read_text(encoding='utf-8'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}

def save_path(key, value):
    saved = paths(); saved[key] = str(value)
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(saved, indent=2), encoding='utf-8')

def beat_python():
    for candidate in (BEAT/'environments/beatsyncfx/Scripts/python.exe', BEAT/'environments/beatsyncfx/python.exe'):
        if candidate.is_file(): return candidate
    return None

def prompt_llama_runner():
    """Use the Prompt Builder's own preference location and bundled runner folder."""
    config = ROOT / 'presets/setsave/minimax_h3_prompt_builder_llm.json'
    try:
        data = json.loads(config.read_text(encoding='utf-8'))
        runner = Path(str(data.get('llama_runner', '')))
        if runner.is_file() and runner.name.lower() == 'llama-server.exe':
            return runner
    except (OSError, ValueError, TypeError):
        pass
    bundle = ROOT / 'presets/bin/llama'
    if bundle.is_dir():
        runner = bundle / 'llama-server.exe'
        if runner.is_file():
            return runner
        for runner in bundle.rglob('llama-server.exe'):
            if runner.is_file():
                return runner
    return None

def save_prompt_llama_runner(runner):
    """Configure the consuming Prompt Builder, not only the installer preflight."""
    config = ROOT / 'presets/setsave/minimax_h3_prompt_builder_llm.json'
    try:
        data = json.loads(config.read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            data = {}
    except (OSError, ValueError):
        data = {}
    data['llama_runner'] = str(Path(runner).resolve())
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')

def nvidia_vsr_ready():
    """Check the portable NVIDIA VSR installation, without importing its SDK."""
    return (ROOT/'environments/maxine_vfx/Scripts/python.exe').is_file() and (ROOT/'models/nvidia_vsr/nvidia-vfx-python-samples/video_super_resolution.py').is_file()


def relayvsr_installed_scales():
    """Native ComfyUI INT8 checkpoints and Flash VAEs; avoid false positives from old bbaudio bundles."""
    base = ROOT/'models/relayvsr/native'
    models = {2: ('relayvsr_x2_lightx2v_int8_convrot.safetensors', 'relayvsr_flash_vae_x2_fp32.safetensors'),
              4: ('relayvsr_x4_int8_convrot.safetensors', 'relayvsr_flash_vae_x4_fp32.safetensors')}
    found = []
    for scale, (wan, flash) in models.items():
        if all(path.is_file() and path.stat().st_size > 50_000_000 for path in
               (base/'diffusion_models'/wan, base/'vae'/flash)):
            found.append(scale)
    return found


def relayvsr_ready():
    comfy = ROOT/'models/relayvsr/native/native_comfy/comfy/ldm/wan/model_vsr.py'
    py = ROOT/'environments/relayvsr/Scripts/python.exe'
    return comfy.is_file() and py.is_file() and 4 in relayvsr_installed_scales()


def media_state(owner=None):
    overrides = paths()
    binroot = ROOT/'presets/bin'
    ffroot = Path(overrides.get('ffmpeg', str(binroot)))
    ff_ok = tools_ready() and bundle_current()
    cpp_folder = ROOT/'presets/bin/whisper'
    cpp_exe = Path(overrides.get('whisper_cpp_exe', str(cpp_folder/'whisper-cli.exe')))
    cpp_model = Path(overrides.get('whisper_cpp_model', str(cpp_folder/'ggml-small.bin')))
    if not cpp_exe.is_file() and not overrides.get('whisper_cpp_exe') and cpp_folder.is_dir():
        cpp_exe = next(cpp_folder.rglob('whisper-cli.exe'), cpp_exe)
    cpp_ok = cpp_exe.is_file() and (cpp_model.is_file() or bool(cpp_medium()))
    music_ok = cpp_ok or ((cpp_folder/'ggml-small.bin').is_file() and any(cpp_folder.rglob('whisper-cli.exe')))
    medium = ct2_medium()
    beat_medium = bool(medium)
    beat_env = beat_python()
    llama = prompt_llama_runner()
    whisper_shared_ok = cpp_ok or music_ok
    return [
        dict(key='h3_image', title='MiniMax H3 Image', ok=image_ready(owner), action='Install / configure', note='Engine and models'),
        dict(key='grizzly', title='GrizzlyMax environment', ok=(ROOT/'environments/.minimax_h3_int4/python.exe').is_file() or (ROOT/'environments/.minimax_h3_int4/Scripts/python.exe').is_file(), action='Install', note='Portable Python environment'),
        dict(key='ffmpeg', title='FFmpeg bundle', ok=ff_ok, action='Download', note=('Installed to presets/bin/' if ff_ok else 'Not installed or needs updating in presets/bin/')),
        dict(key='shared_cpp_whisper', title='Shared Whisper.cpp — Prompt Builder + Music Clip Creator', ok=whisper_shared_ok, action='Install', note='Shared speech recognition'),
        dict(key='prompt_llama', title='Prompt Builder — llama.cpp GGUF backend', ok=bool(llama), action='Install', note='Optional local GGUF backend'),
        dict(key='beat', title='BeatSyncFX environment', ok=bool(beat_env and (BEAT/'helpers/gui.py').is_file()), action='Install', note='Portable Python environment'),
        dict(key='beat_whisper', title='Shared Faster-Whisper Medium', ok=beat_medium and bool(shared_python()), action='Install Medium', note='Shared Medium model'),
        dict(key='nvidia_vsr', title='NVIDIA VSR (Maxine)', ok=nvidia_vsr_ready(), action='Install', note='NVIDIA SDK assets may be required'),
        dict(key='relayvsr', title='RelayVSR (native ComfyUI INT8)', ok=relayvsr_ready(), action='Install', note='Installed models: '+(', '.join('X'+str(x) for x in relayvsr_installed_scales()) or 'none')),
    ]

def _cmd_for(key, action=None):
    if key in ('nvidia_vsr', 'relayvsr'):
        py = ROOT/'environments/.minimax_h3_int4/python.exe'
        if not py.is_file(): py = ROOT/'environments/.minimax_h3_int4/Scripts/python.exe'
        if not py.is_file(): return None, None
        if key == 'nvidia_vsr':
            script = ROOT/'presets/extra_env/nvidia_vsr_installer.py'
            return ([str(py), str(script)], ROOT) if script.is_file() else (None, None)
        script = ROOT/'presets/extra_env/relayvsr_installer.py'
        model_choice = '4'  # X4 is the only model needed for X2 and X4 output.
        return ([str(py), str(script), '--models', model_choice], ROOT) if script.is_file() else (None, None)
    if key == 'grizzly': return ['cmd.exe','/c',str(ROOT/'install.bat')], ROOT
    if key == 'beat': return ['cmd.exe','/c',str(BEAT/'setup_windows.bat')], BEAT
    if key == 'ffmpeg':
        py = ROOT/'environments/.minimax_h3_int4/python.exe'
        if not py.is_file(): py = ROOT/'environments/.minimax_h3_int4/Scripts/python.exe'
        if not py.is_file(): return None, None
        return [str(py), '-m', 'runtime.ensure_ffmpeg', '--force'], ROOT
    if key == 'shared_cpp_whisper':
        script = ROOT/'presets/extra_env/install_shared_whisper_cpp.bat'
        if script.is_file(): return ['cmd.exe', '/c', str(script)], ROOT
        return None, None
    if key == 'prompt_llama':
        py = ROOT/'environments/.minimax_h3_int4/python.exe'
        if not py.is_file(): py = ROOT/'environments/.minimax_h3_int4/Scripts/python.exe'
        if not py.is_file(): return None, None
        return [str(py), str(ROOT/'presets/extra_env/install_prompt_llama.py')], ROOT
    if key == 'beat_whisper':
        script = ROOT/'presets/extra_env/setup_shared_whisper_medium.bat'
        if script.is_file(): return ['cmd.exe','/c',str(script)], ROOT
        return None, None
    return None, None

def image_ready(owner=None):
    try:
        from helpers.h3_image_gui import read_settings, embedded_settings, DEFAULT
        from runtime.h3_image.engine import installed_models
        from runtime.h3_image.queue_worker import shared_encoder
        d=embedded_settings(read_settings()); groups=installed_models()
        if not all(Path(DEFAULT[k]).is_file() for k in ('backend_python','backend_main')): return False
        for k in ('diffusion','vae'):
            desired=d.get(k) or ''
            if desired and not Path(desired).is_file() and not any(Path(p).name == Path(desired).name for p in groups[k]): return False
            if not desired and not groups[k]: return False
        if d.get('reuse_h3_encoder',True):
            shared_encoder(owner.text_encoder_model.path() if hasattr(owner, 'text_encoder_model') else ''); return True
        desired=d.get('encoder') or ''
        return bool(Path(desired).is_file() or (not desired and groups['encoder']) or (desired and any(Path(p).name==Path(desired).name for p in groups['encoder'])))
    except Exception: return False


def configure_image(parent):
    from helpers.h3_image_gui import read_settings, embedded_settings, write_settings, DEFAULT
    d=embedded_settings(read_settings()); dialog=QDialog(parent); dialog.setWindowTitle('MiniMax H3 Image installation')
    from runtime.h3_image.engine import installed_models
    groups=installed_models()
    layout=QVBoxLayout(dialog); form=QFormLayout(); layout.addLayout(form)
    selections={}
    options={
        'backend':[('Install / repair backend','install'),('Skip','none')],
        'diffusion':[('Download W4A8','w4a8'),('Download INT8','int8'),('Select my own','locate'),('Skip','none')],
        'encoder':[('Use MiniMax H3 text encoder (recommended)','reuse'),('Download NVFP4','nvfp4'),('Download INT8','int8'),('Select my own','locate'),('Skip','none')],
        'vae':[('Download Image VAE','download'),('Select my own','locate'),('Skip','none')],
    }
    for key,items in options.items():
        combo=QComboBox(); selections[key]=combo
        for label,value in items: combo.addItem(label,value)
        if key=='backend' and all(Path(DEFAULT[k]).is_file() for k in ('backend_python','backend_main')): combo.setCurrentIndex(combo.findData('none'))
        if key in ('diffusion','vae') and (Path(d.get(key) or '').is_file() or groups[key]): combo.setCurrentIndex(combo.findData('none'))
        if key=='encoder' and not d.get('reuse_h3_encoder',True) and Path(d.get(key) or '').is_file(): combo.setCurrentIndex(combo.findData('none'))
        form.addRow({'backend':'Environment','diffusion':'Diffusion','encoder':'Text encoder','vae':'Image VAE'}[key],combo)
    buttons=QDialogButtonBox(QDialogButtonBox.Ok|QDialogButtonBox.Cancel); buttons.accepted.connect(dialog.accept); buttons.rejected.connect(dialog.reject); layout.addWidget(buttons)
    if dialog.exec()!=QDialog.Accepted: return
    choices={k:v.currentData() for k,v in selections.items()}
    owner=parent.parent()
    if choices['backend']=='install' and any(j.get('job_type')=='h3_image' and j.get('state')=='running' for j in getattr(owner,'queue_jobs',[])):
        QMessageBox.warning(parent,'Image backend in use','Finish or cancel the running image job before repairing its backend.'); return
    for key in ('diffusion','encoder','vae'):
        if choices[key]=='locate':
            path,_=QFileDialog.getOpenFileName(parent,'Select '+key+' checkpoint',str(ROOT/'models'),'Safetensors (*.safetensors)')
            if not path: return
            d[key]=path
    if choices['encoder']!='none': d['reuse_h3_encoder']=choices['encoder']=='reuse'
    if choices['encoder']=='reuse':
        try:
            from runtime.h3_image.queue_worker import shared_encoder
            owner=parent.parent()
            shared_encoder(owner.text_encoder_model.path() if hasattr(owner,'text_encoder_model') else '')
        except Exception as exc:
            QMessageBox.warning(parent,'Shared text encoder',str(exc)+'\nInstall the H3 video text encoder before generating images.')
    # Explicit downloads set the selected path, so a previous checkpoint cannot silently win.
    files={'w4a8':'diffusion_models/minimax_h3_image_pruned_w4a8.safetensors','int8':'diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors','nvfp4':'text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors'}
    base=ROOT/'models/minimax_h3_image'
    if choices['diffusion'] in ('w4a8','int8'): d['diffusion']=str(base/files[choices['diffusion']])
    if choices['encoder'] in ('nvfp4','int8'): d['encoder']=str(base/(files['nvfp4'] if choices['encoder']=='nvfp4' else 'text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors'))
    if choices['vae']=='download': d['vae']=str(base/'vae/minimax_h3_image_vae_fp16.safetensors')
    for key in ('backend_python','backend_main','backend_url'): d[key]=DEFAULT[key]
    write_settings(d)
    args=['--no-auto-vae']
    if choices['backend']=='install': args+=['--backend']
    if choices['diffusion'] in ('w4a8','int8'): args+=['--models',choices['diffusion']]
    if choices['encoder'] in ('nvfp4','int8'): args+=['--encoder',choices['encoder']]
    if choices['vae']=='download': args+=['--vae']
    if len(args)>1:
        script=ROOT/'presets/install_h3_image.bat'
        if not script.is_file(): QMessageBox.warning(parent,'Installer missing',str(script)); return
        try: subprocess.Popen(['cmd.exe','/d','/c','call',str(script),*args],cwd=str(ROOT),creationflags=getattr(subprocess,'CREATE_NEW_CONSOLE',0))
        except OSError as exc: QMessageBox.warning(parent,'Installer error',str(exc))
        else: QMessageBox.information(parent,'Installer launched','Check the installation window, then Recheck. Refresh checkpoints in Images Settings when finished.')


class PreflightDialog(QDialog):
    def __init__(self,parent=None):
        super().__init__(parent)
        self.setWindowTitle('GrizzlyMax — Validate installation')
        self.resize(780, 600)
        self.setMinimumWidth(600)
        outer = QVBoxLayout(self)
        intro=QLabel('Select an action for each component. H3 video checkpoints are in Settings.')
        intro.setWordWrap(True);outer.addWidget(intro)
        scroll=QScrollArea();scroll.setWidgetResizable(True);outer.addWidget(scroll,1)
        content=QWidget();self.rows=QVBoxLayout(content);scroll.setWidget(content)
        self.controls={}
        self.refresh()
        actions=QHBoxLayout();outer.addLayout(actions)
        refresh=QPushButton('Recheck');refresh.clicked.connect(self.refresh);actions.addWidget(refresh)
        install=QPushButton('Run selected actions');install.clicked.connect(self.install_selected);actions.addWidget(install)
        close=QPushButton('Close');close.clicked.connect(self.accept);actions.addWidget(close)

    def refresh(self):
        while self.rows.count():
            item=self.rows.takeAt(0); w=item.widget()
            if w: w.deleteLater()
        self.controls={}
        for record in media_state(self.parent()):
            line=QWidget();h=QHBoxLayout(line);h.setContentsMargins(2,4,2,4)
            label=QLabel(('[OK] ' if record['ok'] else '[MISSING] ')+record['title']+'\n'+record['note'])
            label.setWordWrap(True);h.addWidget(label,1)
            select=QComboBox()
            if record['key'] == 'h3_image':
                choices=[('Skip / no action', 'none'), ('Install / configure', 'image_setup')]
            elif record['key'] == 'relayvsr':
                choices = ([('Installed X4 INT8 — no action', 'none'),
                            ('Repair X4 INT8', 'relay_4'),
                            ('Verify installation', 'relay_verify')]
                           if record['ok'] else
                           [('Install X4 INT8 (X2/X4 output)', 'relay_4'), ('Skip', 'none')])
            elif record['key'] == 'nvidia_vsr':
                choices = ([('Installed — no action', 'none'), ('Repair / reinstall', 'repair')]
                           if record['ok'] else [('Install', 'install'), ('Skip', 'none')])
            elif record['ok']:
                choices=[('Installed — no action', 'none'), ('Locate / change path', 'locate'), ('Repair / reinstall', 'repair')]
            else:
                choices=[(record['action'], 'install'), ('Locate existing', 'locate'), ('Skip', 'none')]
            for label_text, action_id in choices:
                select.addItem(label_text, userData=action_id)
            select.setMinimumWidth(175)
            self.controls[record['key']]=(record,select)
            h.addWidget(select);self.rows.addWidget(line)
        self.rows.addStretch(1)

    def locate(self,key):
        if key=='ffmpeg':
            path=QFileDialog.getExistingDirectory(self,'Choose folder containing ffmpeg.exe + ffprobe.exe + ffplay.exe',str(ROOT/'presets/bin'))
            if path and all((Path(path)/name).is_file() for name in ('ffmpeg.exe','ffprobe.exe','ffplay.exe')):
                save_path('ffmpeg',path);return True
            if path: QMessageBox.warning(self,'Invalid FFmpeg folder','All three FFmpeg executables must be present.')
            return False
        if key == 'shared_cpp_whisper':
            exe,_=QFileDialog.getOpenFileName(self,'Locate whisper-cli.exe',str(ROOT/'presets/bin/whisper'),'Executables (*.exe)')
            if not exe:return False
            model,_=QFileDialog.getOpenFileName(self,'Locate GGML/GGUF Whisper model',str(Path(exe).parent),'Whisper models (*.bin *.gguf)')
            if not model:return False
            save_path('whisper_cpp_exe',exe);save_path('whisper_cpp_model',model);return True
        if key=='prompt_llama':
            exe,_=QFileDialog.getOpenFileName(self,'Locate existing llama-server.exe',str(ROOT/'presets/bin/llama'),'llama-server (llama-server.exe);;Executables (*.exe)')
            if not exe: return False
            if Path(exe).name.lower() != 'llama-server.exe' or not Path(exe).is_file():
                QMessageBox.warning(self,'Invalid llama.cpp executable','Select an existing llama-server.exe file.')
                return False
            save_prompt_llama_runner(exe)
            return True
        if key=='beat_whisper':
            folder=QFileDialog.getExistingDirectory(self,'Locate Faster-Whisper Medium model (model.bin + config.json)',str(ROOT/'models/whisper'))
            if folder and (Path(folder)/'model.bin').is_file() and (Path(folder)/'config.json').is_file():
                save_path('beat_whisper_medium',folder);return True
            if folder: QMessageBox.warning(self,'Invalid model folder','Expected model.bin and config.json.')
            return False
        QMessageBox.information(self,'Environment path','Application environments must use their portable install folders. Use Install or Repair for this component.')
        return False

    def install_selected(self):
        chosen=[(r,s.currentData()) for r,s in self.controls.values()]
        requested=[r['title'] + (' — ' + action.replace('relay_', 'X').upper() if action.startswith('relay_') else '') for r, action in chosen if action in ('install', 'repair', 'relay_2', 'relay_4', 'relay_both')]
        if requested:
            prompt='Start the following selected installation actions?\n\n' + '\n'.join('• '+x for x in requested)
            if QMessageBox.question(self, 'Confirm installation actions', prompt, QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
        launched=[]
        for record,choice in chosen:
            key=record['key']
            if choice == 'image_setup':
                configure_image(self)
                continue
            if key == 'relayvsr' and choice == 'relay_verify':
                owner = self.parent()
                verify = getattr(owner, '_relay_verify', None)
                if callable(verify):
                    owner._run_preflight_vsr_action(self, verify)
                else:
                    QMessageBox.warning(self, 'RelayVSR', 'Verification is unavailable in this GUI version.')
                continue
            if record['ok'] and ((key == 'relayvsr' and choice == 'relay_4') or
                                 (key == 'nvidia_vsr' and choice == 'repair')):
                owner = self.parent()
                repair = getattr(owner, '_relay_install' if key == 'relayvsr' else '_vsr_install', None)
                if callable(repair):
                    owner._run_preflight_vsr_action(self, repair)
                    continue
            if choice == 'locate':
                self.locate(key)
                continue
            if choice not in ('install', 'repair', 'relay_2', 'relay_4', 'relay_both'): continue
            if key == 'ffmpeg' and hasattr(self.parent(), '_ensure_ffmpeg_async'):
                owner = self.parent()
                if any(j.get('state') == 'running' for j in owner.queue_jobs):
                    QMessageBox.warning(self, 'FFmpeg in use', 'Finish or cancel the active job before updating FFmpeg.')
                    continue
                self.accept()
                owner._ensure_ffmpeg_async(force=True)
                continue
            command,cwd=_cmd_for(key, choice)
            if not command:
                QMessageBox.warning(self,'Installer unavailable',f'Installer for {record["title"]} cannot run yet. Install GrizzlyMax/BeatSyncFX core environment first, then validate again.')
                continue
            try:
                subprocess.Popen(command, cwd=str(cwd), creationflags=getattr(subprocess, 'CREATE_NEW_CONSOLE', 0))
                launched.append(record['title'])
            except OSError as exc: QMessageBox.warning(self,'Installer error',f'{record["title"]}: {exc}')
        self.refresh()
        if launched:
            QMessageBox.information(self,'Installers launched','Installation windows opened for:\n'+ '\n'.join(launched)+'\n\nCheck each installer window for success or errors, then click Recheck.\nWhisper.cpp diagnostics: logs/install_shared_whisper_cpp.log')
