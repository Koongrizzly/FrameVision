"""FrameVision setup. Run with the isolated interpreter from install_menu.bat."""
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / 'presets' / 'bin'


def find_powershell():
    shell = shutil.which('powershell.exe') or shutil.which('pwsh.exe')
    portable = BIN / 'PowerShell' / 'pwsh.exe'
    if not shell and portable.is_file():
        shell = str(portable)
    return shell


def find_node():
    candidates = [BIN/'node.exe', BIN/'node/node.exe']
    for var, suffix in (("ProgramFiles", "nodejs/node.exe"),
                        ("ProgramFiles(x86)", "nodejs/node.exe"),
                        ("LOCALAPPDATA", "Programs/nodejs/node.exe")):
        if os.environ.get(var):
            candidates.append(Path(os.environ[var]) / suffix)
    system = shutil.which("node")
    if system:
        candidates.append(Path(system))
    for exe in dict.fromkeys(candidates):
        try:
            if not exe.is_file():
                continue
            result = subprocess.run([str(exe), "--version"], capture_output=True,
                                    text=True, errors="replace", timeout=10,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if result.returncode == 0 and re.fullmatch(r"v\d+\.\d+\.\d+", result.stdout.strip()):
                return str(exe)
        except (OSError, subprocess.TimeoutExpired):
            pass
    return None


def check():
    missing = []
    def report(name, value, needed=False):
        print(f'{name:20} {value or "Not found"}')
        if needed and not value:
            missing.append(name)

    def probe(*cmd):
        try:
            p = subprocess.run(cmd, capture_output=True, timeout=12, text=True,
                               errors='replace', creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if p.returncode == 0:
                return p.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass

    print('FVSTEP 1 3 Checking this computer')
    report('Location', ROOT)
    report('Free space', f'{shutil.disk_usage(ROOT).free / 2**30:.1f} GiB on the installation drive')
    report('Setup Python',sys.version.split()[0])
    report('Git',shutil.which('git'), True)
    report('Conda (optional)',shutil.which('conda'))
    report('NVIDIA GPU',probe('nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'), True)
    print('FVSTEP 2 3 Checking FrameVision and its environment')
    report('Application', 'Present' if (ROOT/'framevision_run.py').is_file() else None, True)
    py = ROOT/'.venv/Scripts/python.exe'
    report('App Python',probe(str(py),'-B','-c','import sys; print(sys.version.split()[0])'),True)
    if py.is_file():
        for pkg in ('PySide6','torch','torchvision','torchaudio','psutil','transformers'):
            report(pkg,probe(str(py),'-B','-c',f'from importlib.metadata import version;print(version("{pkg}"))'),True)
    print('FVSTEP 3 3 Checking portable tools')
    for exe in ('aria2c','ffmpeg','ffplay','ffprobe','sd-cli','llama/llama-server'):
        report(exe,'Present' if (BIN/(exe+'.exe')).is_file() else None,True)
    audio = BIN/'audio/audiocpp_cli.exe'
    report('audio.cpp (YuE2)', 'Present' if audio.is_file() else None, True)
    report('JavaScript (Node)',find_node())
    report('PowerShell', find_powershell())
    print('Review: '+', '.join(missing) if missing else 'All listed essentials detected.')
    return 0


if __name__ == '__main__' and '--check' in sys.argv:
    sys.exit(check())

from PySide6.QtCore import Qt, QProcess, QProcessEnvironment, QTimer, QLockFile, QVariantAnimation
from PySide6.QtGui import QPainter, QColor, QPixmap, QLinearGradient
from PySide6.QtWidgets import (QApplication, QWidget, QLabel, QPushButton, QVBoxLayout,
                               QHBoxLayout, QProgressBar, QPlainTextEdit, QMessageBox, QFrame)

STYLE = """
QWidget {color:#ebf6f7; font: 10pt "Segoe UI"; }
QMessageBox, QMessageBox QLabel, QMessageBox QDialogButtonBox {
    background-color:#081b25; color:#f4fafb;
}
QMessageBox QPushButton {color:#ffffff;background-color:#143747;border:2px solid #477182;min-width:65px}
QMessageBox QPushButton:hover, QMessageBox QPushButton:focus {border-color:#54e2c6;background-color:#155054}
QFrame#panel {background:rgba(4,17,25,235);border:1px solid #285057;border-radius:18px}
QLabel#brand {color:#62ead5;font:bold 10pt "Segoe UI";letter-spacing:2px}
QLabel#title {font:bold 23pt "Segoe UI"}
QLabel#hint {color:#bdd1d8}
QPushButton {background:#102e3b;border:1px solid #335361;border-radius:9px;padding:10px 15px}
QPushButton:hover {background:#174655;border-color:#56e3cd}
QPushButton:disabled {background:#0e2028;color:#899fa8;border-color:#203942}
QPushButton#primary:enabled {background:#54e2c6;color:#052320;font-weight:bold}
QPushButton#primary:hover {background:#90f4dd}
QProgressBar {background:#203c46;border:0;border-radius:4px}
QProgressBar::chunk {background:#50dfc4;border-radius:4px}
QPlainTextEdit {background:#031017;color:#c4e0e5;font:10pt Consolas;border:1px solid #26424b;padding:6px;border-radius:7px}
"""


from PySide6.QtCore import QThread
from PySide6.QtWidgets import QDialog, QTreeWidget, QTreeWidgetItem

# The setup environment and the application environment are independent.
# Probe package metadata in the latter without loading CUDA or the model weights.
def inventory():
    rows = {}
    models = ROOT / 'models'
    def add(group,name,detail,found=True,optional=False):
        rows[name] = (group,str(detail),found,optional)

    def exists(path):
        try:
            return path.is_file() and path.stat().st_size > 0
        except OSError:
            return False

    def files(group,name,folder,names,optional=False):
        missing = [item for item in names if not exists(folder/item)]
        if not missing:
            detail = ', '.join(names)
        elif len(missing)==len(names):
            detail = str(folder.relative_to(ROOT)) if folder!=ROOT else names[0]
        else:
            detail = 'Missing ' + ', '.join(missing)
        add(group,name,detail,not missing,optional)

    def probe(*args):
        try:
            result = subprocess.run(args,cwd=ROOT,capture_output=True,timeout=10,
                                    encoding='utf-8',errors='replace',
                                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if result.returncode==0:
                return result.stdout.strip()
        except (OSError,subprocess.TimeoutExpired):
            pass
        return ''

    sysgroup='System and application'
    add(sysgroup,'Setup Python',sys.version.split()[0])
    git=shutil.which('git') or next((p for p in (
        Path(os.getenv('ProgramFiles','C:/Program Files'))/'Git/cmd/git.exe',
        Path(os.getenv('LOCALAPPDATA',''))/'Programs/Git/cmd/git.exe') if exists(p)),None)
    add(sysgroup,'Git',git or 'Git for Windows',bool(git))
    shell = find_powershell()
    add(sysgroup, 'PowerShell', shell or 'Portable Windows x64 runtime', bool(shell), True)
    node=find_node()
    add(sysgroup,'Node.js',node or 'JavaScript runtime',bool(node),True)
    conda=shutil.which('conda')
    add(sysgroup,'Conda',conda or 'Additional environments',bool(conda),True)
    driver=probe('nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader')
    add(sysgroup,'NVIDIA driver',driver or 'nvidia-smi unavailable',True if driver else None)
    files(sysgroup,'FrameVision',ROOT,['framevision_run.py'])
    py=ROOT/'.venv/Scripts/python.exe'
    packages=('PySide6','torch','torchvision','torchaudio','transformers','diffusers',
              'accelerate','safetensors','huggingface-hub','onnxruntime','faster-whisper',
              'pillow','numpy','psutil','mutagen','pygame','pymunk','miniaudio','PyQt5',
              'PyQtWebEngine','pyqtgraph','python-mpv','tokenizers','piexif','protobuf','tqdm','pyyaml','packaging')
    version,versions='',{}
    if exists(py):
        raw=probe(str(py),'-B','-c',"""import sys,json,importlib.metadata as md
items={}
for name in sys.argv[1:]:
    try: items[name]=md.version(name)
    except md.PackageNotFoundError: pass
print(json.dumps([sys.version.split()[0],items]))""",*packages)
        try:
            version,versions=json.loads(raw.splitlines()[-1])
        except (IndexError,ValueError,TypeError):
            pass
    add(sysgroup,'App Python',version or ('Probe failed' if exists(py) else '.venv'),
        True if version else (None if exists(py) else False))
    for name in packages:
        v=versions.get(name)
        title={'torch':'PyTorch','faster-whisper':'Faster-Whisper library'}.get(name,name)
        section='AI runtime' if name in ('torch','faster-whisper','transformers') else 'Python packages'
        add(section,title,v or ('Version unavailable' if not version else 'Not in .venv'),
            bool(v) if version or not exists(py) else None)
        if name=='torch':
            cuda=re.search(r'\+cu(\d+)(\d)\b',v or '')
            add('AI runtime','CUDA build of PyTorch',
                '.'.join(cuda.groups()) if cuda else ('CPU build' if '+cpu' in (v or '') else 'No CUDA tag detected'),
                True if cuda else (False if not exists(py) or '+cpu' in (v or '') else None))

    tools='Portable tools'
    files(tools,'aria2',BIN,['aria2c.exe'])
    files(tools,'FFmpeg bundle',BIN,['ffmpeg.exe','ffprobe.exe','ffplay.exe'])
    files(tools,'stable-diffusion.cpp',BIN,['sd-cli.exe'])
    files(tools,'llama.cpp',BIN/'llama',['llama-cli.exe','llama-server.exe'])
    files(tools,'audio.cpp',BIN/'audio',['audiocpp_cli.exe'])
    group='Models and assets'
    q=models/'describe/default/qwen3vl2b'
    weight_ok=any(exists(q/n) for n in ('model.safetensors','pytorch_model.bin'))
    for index in ('model.safetensors.index.json','pytorch_model.bin.index.json'):
        if exists(q/index):
            try:
                shards=set(json.loads((q/index).read_text(encoding='utf-8'))['weight_map'].values())
                weight_ok=bool(shards) and all(exists(q/n) for n in shards)
            except (ValueError,KeyError,AttributeError,TypeError,OSError):
                weight_ok=False
            break
    qcheck={'config':exists(q/'config.json'),'tokenizer':exists(q/'tokenizer.json'),'weights':weight_ok}
    absent=[k for k,v in qcheck.items() if not v]
    add(group,'Qwen3-VL 2B','Image descriptions' if not absent else 'Missing '+', '.join(absent),not absent)
    rife=models/'rife-ncnn-vulkan'
    sets=[p.parent.name for p in rife.glob('rife*/flownet.param') if exists(p) and exists(p.with_suffix('.bin'))]
    exe=exists(rife/'rife-ncnn-vulkan.exe')
    add(group,'RIFE interpolation',('Missing executable' if not exe else
        (', '.join(sorted(sets)) if sets else 'Missing model files')),exe and bool(sets))
    for title,patterns in [('MODNet',['modnet*.onnx']),('BiRefNet',['BiRefNet*.onnx'])]:
        bg=next((p for pat in patterns for p in (models/'bg').glob(pat) if exists(p)),None)
        generic=title=='MODNet' and not bg and exists(models/'bg/model.onnx')
        add(group,title,bg.name if bg else ('Unidentified model.onnx' if generic else 'Background removal'),
            None if generic else bool(bg))
    count=sum(1 for p in (ROOT/'assets/transitions').rglob('*.png') if exists(p))
    add(group,'Timeline transitions',f'{count} PNG files',bool(count))
    files('Optional models','Whisper Medium weights',models/'faster_whisper/medium',
          ['config.json','model.bin','tokenizer.json','vocabulary.txt'],True)
    order=['AI runtime','Models and assets','Optional models','Portable tools',sysgroup,'Python packages']
    return dict(sorted(rows.items(),key=lambda pair:order.index(pair[1][0])))


class Scan(QThread):
    def run(self):
        self.rows={}
        self.failure=''
        try:
            self.rows=inventory()
        except Exception as exc:
            self.failure=str(exc)


def overview_rows(before,after):
    for name,(group,detail,found,optional) in after.items():
        prev=before.get(name)
        if found is None:
            state='Unknown'
        elif not found:
            state='Optional' if optional and not detail.startswith('Missing ') else 'Missing'
        elif not prev or prev[2] is None:
            state='Present'
        elif prev[2] is False:
            state='New'
        elif prev[1]!=detail:
            state='Changed'
        else:
            state='Already present'
        # The library ships with setup. Individual tools can supply their own weights.
        if name=='Whisper Medium weights' and state=='Optional':
            continue
        if name=='Faster-Whisper library' and found:
            detail += '  ·  Some models download their own version of Whisper.'
        yield group,name,state,detail


class Overview(QDialog):
    def __init__(self,parent):
        super().__init__(parent)
        self.setWindowTitle('FrameVision  •  Installation overview')
        self.resize(860,640)
        self.setStyleSheet("""
            QDialog {background:#081b25}
            QTreeWidget {background:#06141e; border:1px solid #335361; border-radius:6px; outline:none}
            QTreeWidget::item {padding:5px}
            QTreeWidget::item:selected {background:#154355}
            QHeaderView::section {background:#143747; color:#e4f6fb; border:0; padding:8px; font-weight:bold}
        """)
        layout=QVBoxLayout(self)
        layout.setContentsMargins(20,18,20,18)
        layout.setSpacing(12)
        layout.addWidget(QLabel({'check':'System check','cuda':'Full install','core':'Repair'}[parent.mode]
                                 +'   /   Overview',objectName='title'))
        layout.addWidget(QLabel(str(ROOT),objectName='hint'))
        tree=QTreeWidget()
        tree.setColumnCount(3)
        tree.setHeaderLabels(['Component','Status','Version or details'])
        tree.setRootIsDecorated(False)
        tree.setWordWrap(True)
        tree.setIndentation(0)
        tree.setItemsExpandable(False)
        tree.setColumnWidth(0,max(235,tree.fontMetrics().horizontalAdvance('CUDA build of PyTorch')+40))
        tree.setColumnWidth(1,max(150,tree.fontMetrics().horizontalAdvance('Already present')+34))
        tree.setTextElideMode(Qt.ElideRight)
        colors={'New':'#56eed0','Changed':'#84d2ff','Missing':'#ffc470',
                'Optional':'#afbdce','Unknown':'#d8b6ff'}
        self.tree=tree
        lines=[self.windowTitle(),str(ROOT),parent.mode,parent.title.text()]
        groups={}
        counts={}
        for group,name,state,detail in overview_rows(parent.before,parent.after):
            if group not in groups:
                node=QTreeWidgetItem(tree,[group])
                node.setFirstColumnSpanned(True)
                node.setExpanded(True)
                node.setBackground(0,QColor('#123139'))
                node.setForeground(0,QColor('#68e8d2'))
                groups[group]=node
                lines.append('\n'+group)
            item=QTreeWidgetItem(groups[group],[name,state,detail])
            item.setForeground(1,QColor(colors.get(state,'#a9e5d4')))
            item.setToolTip(2,detail)
            lines.append(f'{name}  |  {state}  |  {detail}')
            counts[state]=counts.get(state,0)+1
        summary='    ·    '.join(f'{k}  {v}' for k,v in counts.items())
        layout.addWidget(QLabel(summary,wordWrap=True))
        layout.addWidget(tree,1)
        note='Based on files and package metadata. No GPU or model inference test.'
        if parent.before:
            note+=' New means missing before setup and present afterward.'
        layout.addWidget(QLabel(note,objectName='hint',wordWrap=True))
        buttons=QHBoxLayout()
        copy=QPushButton('Copy overview')
        copy.clicked.connect(lambda: QApplication.clipboard().setText('\n'.join(lines+[note])))
        buttons.addWidget(copy)
        buttons.addStretch()
        close=QPushButton('Close',objectName='primary')
        close.clicked.connect(self.accept)
        buttons.addWidget(close)
        layout.addLayout(buttons)


class SetupConfirmation(QDialog):
    def __init__(self,parent,mode):
        super().__init__(parent)
        installed=any((ROOT/name).is_file() for name in
                      ('.installed_core','.installed_cpu','.installed_gpu','presets/setsave/install_date.txt'))
        repair=mode=='core'
        if repair:
            title, action='Repair FrameVision', 'Start repair'
            message='Setup will update the core software and check the tools and starter models. Repair skips the NVIDIA packages.'
            if not installed:
                message+=' For a first installation, go back and choose Full install.'
        elif installed:
            title, action='Reinstall FrameVision', 'Reinstall'
            message='Setup will reinstall the NVIDIA packages and check the tools and starter models in this folder.'
        else:
            title, action='Welcome to FrameVision', 'Install FrameVision'
            message='Setup will download the tools and starter models for working with images, video and audio, including support for your NVIDIA graphics card.'
        self.setWindowTitle(title)
        self.setStyleSheet("""
            QDialog {background:#081b25;}
            QLabel {background:transparent; color:#e4eff3;}
            QLabel#heading {font:bold 17pt "Segoe UI"; color:#ffffff;}
            QLabel#destination {background:#031219; color:#78ead6; padding:10px; border-radius:6px;}
            QLabel#notice {color:#ffd18d;}
        """)
        width=min(round(self.fontMetrics().averageCharWidth()*79),int(self.screen().availableGeometry().width()*.9))
        self.setFixedWidth(width)
        layout=QVBoxLayout(self)
        layout.setContentsMargins(23,21,23,21)
        layout.setSpacing(13)

        def label(text,kind=''):
            item=QLabel(objectName=kind)
            item.setTextFormat(Qt.PlainText)
            item.setWordWrap(True)
            item.setText(text)
            item.setFixedWidth(width-46)
            layout.addWidget(item)
            return item

        label(title,'heading')
        label(message)
        label('Installation folder\n'+str(ROOT),'destination').setTextInteractionFlags(Qt.TextSelectableByMouse)
        if not repair:
            info='About 15 GB on disk'
            try:
                space=shutil.disk_usage(ROOT).free/1e9
            except OSError:
                space=None
            if space is not None:
                info+=f'   ·   {space:.1f} GB free on this drive'
            label(info)
            if space is not None and space<15 and not installed:
                label('Space may be tight. Downloads and extraction can require extra room.','notice')
        if installed:
            label('If this copy is open, finish any running jobs and close FrameVision and its background worker first.')
        label('Setup may download several GB and install Git if needed. You can add more AI models later from Optional installs.')
        # Match pull_qwen3_vl_2b in download_externals.py.
        folder=ROOT/'models/describe/default/qwen3vl2b'
        try:
            replace=(folder.is_dir() and any(folder.iterdir()) and
                     not any((folder/f).exists() for f in ('added_tokens.json','chat_template.jinja')))
        except OSError:
            replace=True
        if replace:
            label('Setup may clear the folder below before downloading the model that describes images. '
                  'Back up any files you want to keep first.\nmodels/describe/default/qwen3vl2b','notice')
        buttons=QHBoxLayout()
        back=QPushButton('Back')
        back.clicked.connect(self.reject)
        back.setDefault(True)
        buttons.addWidget(back)
        buttons.addStretch()
        self.confirm=QPushButton(action,objectName='primary')
        self.confirm.setAutoDefault(False)
        self.confirm.clicked.connect(self.accept)
        buttons.addWidget(self.confirm)
        layout.addLayout(buttons)
        back.setFocus()


class Setup(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('FrameVision  •  Setup')
        self.resize(960,650)
        self.setMinimumSize(700,500)
        self.setWindowIcon(QApplication.windowIcon())
        self.setStyleSheet(STYLE)
        self.pics = [p for p in (ROOT/'presets/startup').glob('*') if p.suffix.lower() in ('.jpg','.jpeg')]
        random.shuffle(self.pics)
        self.pic = self.old = QPixmap()
        self.alpha = 1.
        self.fade = QVariantAnimation(self)
        self.fade.setStartValue(0.)
        self.fade.setEndValue(1.)
        self.fade.setDuration(950)
        self.fade.valueChanged.connect(self.blend)
        self.rotate()
        self.slides = QTimer(self)
        self.slides.timeout.connect(self.rotate)
        self.slides.start(18000)
        self.job = None
        self.clock = QTimer(self)
        self.clock.timeout.connect(self.tick)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(30,26,30,26)
        outer.addStretch(1)
        panel = QFrame(objectName='panel')
        outer.addWidget(panel)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(25,21,25,22)
        layout.setSpacing(12)
        top = QHBoxLayout()
        top.addWidget(QLabel('FRAMEVISION   /   SETUP',objectName='brand'))
        top.addStretch()
        self.elapsed = QLabel('')
        top.addWidget(self.elapsed)
        layout.addLayout(top)
        self.title = QLabel('Set up FrameVision',objectName='title')
        self.title.setWordWrap(True)
        layout.addWidget(self.title)
        self.hint = QLabel('Check this computer, repair an existing installation or install the full NVIDIA version.',objectName='hint')
        self.hint.setWordWrap(True)
        self.hint.setTextFormat(Qt.PlainText)
        layout.addWidget(self.hint)
        self.bar = QProgressBar()
        self.bar.setFixedHeight(8)
        self.bar.setTextVisible(False)
        layout.addWidget(self.bar)
        self.bar.hide()
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(2000)
        self.log.setMinimumHeight(90)
        self.log.setMaximumHeight(220)
        layout.addWidget(self.log)
        self.log.hide()
        choices = QHBoxLayout()
        layout.addLayout(choices)
        self.buttons = []
        for mode, name in [('check','Check system'),('core','Repair'),('cuda','Full install')]:
            button = QPushButton(name)
            if mode=='cuda':
                button.setObjectName('primary')
            button.clicked.connect(lambda _, m=mode:self.begin(m))
            choices.addWidget(button,1)
            self.buttons.append(button)
        self.details = QPushButton('Show log')
        self.details.clicked.connect(lambda:self.showlog(self.log.isHidden()))
        self.launch = QPushButton('Start FrameVision')
        self.launch.clicked.connect(self.open_app)
        self.launch.hide()
        self.details.hide()
        self.overview=QPushButton('Overview')
        self.overview.clicked.connect(self.open_overview)
        self.overview.hide()
        actions=QHBoxLayout()
        for b in (self.details,self.overview,self.launch):
            actions.addWidget(b,1)
        layout.addLayout(actions)

    def open_overview(self):
        Overview(self).exec()

    def scan(self,callback):
        self.job=Scan(self)
        self.job.finished.connect(callback)
        self.job.start()

    def scanned(self):
        worker=self.job
        self.job=None
        if worker.failure:
            self.log.appendPlainText('Inventory scan failed: '+worker.failure)
        worker.deleteLater()
        return worker.rows

    def before_install(self):
        self.before=self.scanned()
        self.start_job()

    def blend(self,x):
        self.alpha=x
        self.update()

    def rotate(self):
        for _ in range(len(self.pics)):
            path=self.pics.pop(0)
            pix=QPixmap(str(path))
            if not pix.isNull():
                self.pics.append(path)
                self.old,self.pic=self.pic,pix
                if not self.old.isNull() and len(self.pics)>1:
                    self.fade.start()
                return

    def paintEvent(self,event):
        p=QPainter(self)
        gradient=QLinearGradient(0,0,self.width(),self.height())
        gradient.setColorAt(0,QColor('#155064'))
        gradient.setColorAt(1,QColor('#050a17'))
        p.fillRect(self.rect(),gradient)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        for pix,opacity in ((self.old,1.),(self.pic,self.alpha)):
            if pix.isNull() or (pix is self.old and self.alpha>=1):
                continue
            p.setOpacity(opacity)
            factor=max(self.width()/pix.width(),self.height()/pix.height())
            w,h=round(pix.width()*factor),round(pix.height()*factor)
            p.drawPixmap((self.width()-w)//2,(self.height()-h)//2,w,h,pix)
        p.end()

    def showlog(self,show):
        self.log.setVisible(show)
        self.details.setText('Hide log' if show else 'Show log')

    def tick(self):
        seconds=int(time.monotonic()-self.started)
        self.elapsed.setText(f'{seconds//60:02}:{seconds%60:02}')

    def begin(self,mode):
        if self.job:
            return
        if mode!='check' and SetupConfirmation(self,mode).exec()!=QDialog.Accepted:
            return
        self.overview.hide()
        self.before={}
        self.after={}
        self.mode=mode
        self.started=time.monotonic()
        self.tick()
        self.clock.start(1000)
        self.launch.hide()
        self.details.show()
        self.log.clear()
        self.showlog(mode=='check')
        self.title.setText('Preparing…')
        self.hint.setText('Reading local installation details…')
        self.bar.show()
        self.bar.setRange(0,0)
        self.pending=''
        self.warnings=False
        for button in self.buttons:
            button.setEnabled(False)
        if mode=='check':
            self.start_job()
        else:
            self.scan(self.before_install)

    def start_job(self):
        mode=self.mode
        proc=self.job=QProcess(self)
        proc.setWorkingDirectory(str(ROOT))
        proc.setProcessChannelMode(QProcess.MergedChannels)
        env=QProcessEnvironment.systemEnvironment()
        env.insert('PYTHONIOENCODING','utf-8')
        proc.setProcessEnvironment(env)
        proc.readyReadStandardOutput.connect(self.read)
        proc.finished.connect(self.done)
        proc.errorOccurred.connect(self.error)
        if mode=='check':
            proc.start(sys.executable,['-u',str(Path(__file__).resolve()),'--check'])
        else:
            proc.start(os.environ.get('COMSPEC','cmd.exe'),['/d','/c','install_menu.bat','--gui-'+mode])

    def error(self,err):
        if err==QProcess.FailedToStart:
            self.log.appendPlainText(self.job.errorString())
            self.done(-1,QProcess.CrashExit)

    def read(self,flush=False):
        data=self.pending+bytes(self.job.readAllStandardOutput()).decode('utf-8','replace')
        lines=data.replace('\r','\n').split('\n')
        self.pending='' if flush else lines.pop()
        for line in lines:
            line=re.sub(r'\x1b\[[0-9;]*m','',line).strip()
            if not line:
                continue
            self.log.appendPlainText(re.sub(r'^FVSTEP (\d+) (\d+) ', r'Step \1/\2  ',line))
            if line.startswith('FVSTEP '):
                _,i,n,stage=line.split(' ',3)
                self.title.setText(stage)
                self.bar.setRange(0,int(n))
                self.bar.setValue(int(i)-1)
                self.hint.setText(f'Step {i} of {n}')
            else:
                if re.search(r'\[(warn(ing)?|fail|error)\]|\berror:|^warning:',line,re.I):
                    self.warnings=True
                self.hint.setText(f'Step {self.bar.value()+1} of {self.bar.maximum()}   ·   {line[:85]}' if self.bar.maximum() else line[:85])

    def done(self,code,status):
        self.read(True)
        self.check_summary=self.log.toPlainText().splitlines()[-1] if self.log.toPlainText() else ''
        self.job.deleteLater()
        self.outcome=(code,status)
        self.hint.setText('Preparing installation overview…')
        self.scan(self.after_install)

    def after_install(self):
        self.after=self.scanned()
        self.clock.stop()
        code,status=self.outcome
        self.overview.setVisible(bool(self.after))
        for b in self.buttons:
            b.setEnabled(True)
        if status==QProcess.NormalExit and code==0 and self.bar.maximum() and self.bar.value()==self.bar.maximum()-1:
            self.bar.setValue(self.bar.maximum())
            if self.mode=='check':
                self.title.setText('Check complete')
                self.hint.setText(self.check_summary)
                self.log.verticalScrollBar().setValue(0)
            else:
                missing=sum(found is False and not optional for _,_,found,optional in self.after.values())
                self.title.setText('Finished with warnings' if self.warnings or missing else 'Setup finished')
                self.hint.setText(('Open Overview to see installed components.' if not missing else
                                  f'Overview lists {missing} missing component(s). See the log for details.')
                                  if self.after else 'Overview unavailable. See the log for details.')
                self.showlog(self.warnings)
                self.launch.show()
        else:
            self.bar.hide()
            self.title.setText('Setup stopped')
            self.hint.setText(f'Exit code {code}. See the output below and logs/install.log.')
            self.showlog(True)

    def open_app(self):
        subprocess.Popen([os.environ.get('COMSPEC','cmd.exe'),'/d','/c','start.bat'],cwd=ROOT)
        self.close()

    def closeEvent(self,event):
        if self.job:
            event.ignore()
            QMessageBox.information(self,'Setup running','Wait for the current operation to finish before closing setup.')


if __name__=='__main__':
    app=QApplication(sys.argv)
    lock=QLockFile(str(ROOT/'logs/installer_gui.lock'))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        QMessageBox.warning(None,'FrameVision','Another setup window is open or the setup lock is unavailable.')
        sys.exit(0)
    win=Setup()
    win.show()
    sys.exit(app.exec())
