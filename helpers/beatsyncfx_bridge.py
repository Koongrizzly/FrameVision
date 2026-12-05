"""FrameVision host adapter. No dependency installs or queue worker changes."""
import copy
import json
import sys
import uuid
from pathlib import Path
from PySide6.QtCore import QObject, QEvent, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QMessageBox, QSizePolicy, QMainWindow,
                               QPushButton, QToolBar, QWidget, QVBoxLayout, QLabel)

class _FullscreenWindow(QMainWindow):
    """Temporary presentation window; never owns the editor permanently."""
    def __init__(self, host):
        super().__init__(host.main, Qt.WindowType.Window)
        self.host = host
        self.setWindowTitle('BeatSyncFX — Fullscreen')
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.escape = QShortcut(QKeySequence('Esc'), self)
        self.escape.setContext(Qt.ShortcutContext.WindowShortcut)
        self.escape.activated.connect(host.leave_fullscreen)

    def closeEvent(self, event):
        event.ignore()
        self.host.leave_fullscreen()


class Host(QObject):
    def __init__(self, main, root):
        super().__init__(main)
        self.main = main
        self.root = Path(root).resolve()
        self.editor = None
        self._fullscreen = None
        self._dock_parent = None
        self._dock_layout = None
        self._dock_index = 0
        self._dock_min_height = 850
        self._placeholder = None
        self._fullscreen_button = None
        self._switching = False
        main.installEventFilter(self)

    def install_fullscreen_control(self):
        # Host-only toolbar: do not modify the portable editor or its settings.
        toolbar = QToolBar('FrameVision display', self.editor)
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        self._fullscreen_button = QPushButton('⛶ Fullscreen', toolbar)
        self._fullscreen_button.setToolTip('Open BeatSyncFX fullscreen. Press Escape to return to Production.')
        self._fullscreen_button.clicked.connect(self.toggle_fullscreen)
        toolbar.addWidget(self._fullscreen_button)
        self.editor.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)

    def toggle_fullscreen(self):
        if self._fullscreen is not None:
            self.leave_fullscreen()
        else:
            self.enter_fullscreen()

    def enter_fullscreen(self):
        if self._switching or self._fullscreen is not None or self.editor is None:
            return
        editor = self.editor
        parent = editor.parentWidget()
        layout = parent.layout() if parent is not None else None
        if layout is None or layout.indexOf(editor) < 0:
            return
        self._switching = True
        try:
            self._dock_parent = parent
            self._dock_layout = layout
            self._dock_index = layout.indexOf(editor)
            self._dock_min_height = editor.minimumHeight()
            shell = _FullscreenWindow(self)
            self._fullscreen = shell
            placeholder = QWidget(parent)
            pl = QVBoxLayout(placeholder)
            pl.addWidget(QLabel('BeatSyncFX is open in fullscreen.', placeholder))
            back = QPushButton('Return BeatSyncFX to Production', placeholder)
            back.clicked.connect(self.leave_fullscreen)
            pl.addWidget(back)
            self._placeholder = placeholder
            layout.removeWidget(editor)
            layout.insertWidget(self._dock_index, placeholder)
            editor.setMinimumHeight(0)
            editor.setParent(shell, Qt.WindowType.Widget)
            shell.setCentralWidget(editor)
            self._fullscreen_button.setText('Exit fullscreen (Esc)')
            # Open on the screen containing FrameVision, not always the primary screen.
            screen = self.main.screen()
            if screen is not None:
                shell.setGeometry(screen.geometry())
                shell.winId()
                if shell.windowHandle() is not None:
                    shell.windowHandle().setScreen(screen)
            shell.showFullScreen()
            editor.show()
            shell.raise_()
            shell.activateWindow()
            editor.setFocus()
        except Exception:
            self._switching = False
            self.leave_fullscreen()
            raise
        finally:
            self._switching = False

    def leave_fullscreen(self, activate=True):
        if self._switching or self._fullscreen is None:
            return
        self._switching = True
        shell = self._fullscreen
        try:
            editor = self.editor
            if shell.centralWidget() is editor:
                shell.takeCentralWidget()
            editor.setParent(self._dock_parent, Qt.WindowType.Widget)
            editor.setMinimumHeight(self._dock_min_height)
            if self._placeholder is not None:
                self._dock_layout.removeWidget(self._placeholder)
                self._placeholder.hide()
                self._placeholder.deleteLater()
                self._placeholder = None
            self._dock_layout.insertWidget(self._dock_index, editor)
            self._fullscreen_button.setText('⛶ Fullscreen')
            editor.show()
            self._dock_parent.updateGeometry()
            shell.hide()
            shell.deleteLater()
            self._fullscreen = None
            if activate:
                self.main.raise_()
                self.main.activateWindow()
                editor.setFocus()
        finally:
            self._switching = False

    def current_video(self):
        return getattr(self.main, 'current_path', None)

    def eventFilter(self, watched, event):
        if watched is self.main and event.type() == QEvent.Type.Close and self.editor:
            if self.editor.host_busy():
                event.ignore()
                QMessageBox.information(self.main, 'BeatSyncFX busy', 'Finish BeatSyncFX analysis or transcription before closing FrameVision.')
                return True
            self.leave_fullscreen(activate=False)
        return super().eventFilter(watched, event)

    def enqueue(self, project, ffmpeg, ffprobe):
        from helpers.queue_adapter import enqueue_tool_job
        data = copy.deepcopy(project)
        def absolute(obj, key):
            if obj.get(key):
                obj[key] = str(Path(obj[key]).resolve(strict=True))
        for key in ('video', 'audio'):
            absolute(data, key)
        for layer in data.get('media_layers', []):
            absolute(layer, 'path')
        for event in data.get('events', []):
            absolute(event, 'planar_image')
            if event.get('style') == 'Image / GIF':
                absolute(event, 'text')
        token = uuid.uuid4().hex
        out_dir = self.root / 'output' / 'beatsyncfx'
        out_dir.mkdir(parents=True, exist_ok=True)
        output = out_dir / (Path(data['video']).stem + '_beatsync_' + token[:12] + '.mp4')
        snapshot = self.root / 'presets' / 'setsave' / 'beatsyncfx_queue' / (token + '.json')
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
        python = Path(sys.executable)
        if python.name.lower() == 'pythonw.exe' and python.with_name('python.exe').is_file():
            python = python.with_name('python.exe')
        cmd = [str(python), '-u', '-m', 'BeatSyncFX_FV.helpers.queue_render', str(snapshot), str(Path(ffmpeg).resolve(strict=True)), str(output), str(Path(ffprobe).resolve(strict=True))]
        try:
            jid = enqueue_tool_job('tools_ffmpeg', data['video'], str(out_dir), {'ffmpeg_cmd': cmd, 'cwd': str(self.root), 'outfile': str(output), 'engine': 'beatsyncfx', 'label': 'BeatSyncFX: ' + Path(data['video']).name}, priority=600)
        except Exception:
            snapshot.unlink(missing_ok=True)
            raise
        return jid, output


def create_widget(main, parent, root):
    from BeatSyncFX_FV.helpers.gui import MainWindow
    host = Host(main, root)
    try:
        editor = MainWindow(parent=parent, host=host)
        editor.setWindowFlags(Qt.WindowType.Widget)
        editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        editor.setMinimumHeight(850)
        for prop in ('_fv_skip_snapshot', '_fv_skip_restore', '_fv_own_settings'):
            editor.setProperty(prop, True)
        host.editor = editor
        host.install_fullscreen_control()
        editor._framevision_host = host
        QApplication.instance().aboutToQuit.connect(editor.host_shutdown)
        return editor
    except Exception:
        main.removeEventFilter(host)
        host.deleteLater()
        raise
