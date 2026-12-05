"""Reusable Dreamverse launcher widget and standalone window."""
from __future__ import annotations

import re
import sys
import time
import subprocess

from PySide6.QtCore import QProcess, QProcessEnvironment, QUrl, QTimer, Qt
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget, QComboBox, QFileDialog,
)

from runtime.codex_bridge import MAILBOX, atomic_json, read_json
from runtime.dreamverse.install import HARNESS, environment
from runtime.dreamverse.launch import SETTINGS, load_settings, prepare
from runtime.dreamverse.queue import PROJECTS
from runtime.paths import ROOT


class DreamverseWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        config = load_settings()
        self.local_process = QProcess(self)
        self.backend = QComboBox()
        self.backend.addItems(["Online / external API", "Local GGUF"])
        self.backend.setCurrentIndex(1 if config["backend"] == "local" else 0)
        self.gguf = QLineEdit(config["gguf_model"])
        self.projector = QLineEdit(config["mmproj"])
        self.context = QSpinBox()
        self.context.setRange(4096, 131072)
        self.context.setValue(config["gguf_context"])
        self.layers = QSpinBox()
        self.layers.setRange(0, 999)
        self.layers.setValue(config["gpu_layers"])
        self.device = QLineEdit(config["device"])
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(lambda _: self.status.setText(self.process.errorString()))
        self.mode = ""
        self.buffer = ""
        self.url = QUrl()
        self.secret = ""

        self.endpoint = QLineEdit(config["endpoint"])
        self.endpoint.setPlaceholderText("http://127.0.0.1:1234/v1")
        self.model = QLineEdit(config["model"])
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.vision = QCheckBox("Director model accepts images")
        self.vision.setChecked(config["vision"])
        self.timeout = QSpinBox()
        self.timeout.setRange(1, 300)
        self.timeout.setValue(config["timeout"])
        self.status = QLabel("Dreamverse is stopped.")
        self.status.setWordWrap(True)
        self.log = QPlainTextEdit(readOnly=True)
        self.log.document().setMaximumBlockCount(500)

        form = QFormLayout()
        form.addRow("Director backend", self.backend)
        for label, field in (("GGUF model", self.gguf), ("Multimodal projector", self.projector)):
            row = QHBoxLayout()
            row.addWidget(field)
            browse = QPushButton("Browse")
            browse.clicked.connect(lambda _checked=False, target=field: self.browse_gguf(target))
            row.addWidget(browse)
            form.addRow(label, row)
        form.addRow("Local context length", self.context)
        form.addRow("GPU layers (0 for CPU)", self.layers)
        form.addRow("Device names (optional)", self.device)
        form.addRow("Director API base URL", self.endpoint)
        form.addRow("Director model ID", self.model)
        form.addRow("API key (this session)", self.key)
        form.addRow("Connection test timeout (seconds)", self.timeout)
        form.addRow(self.vision)
        controls = QHBoxLayout()
        for label, handler in (
            ("Install / Repair", self.install), ("List Director Models", self.test_director),
            ("Open GrizzlyMax", self.open_grizzlymax), ("Start", self.start),
            ("Open in Browser", self.open_browser), ("Stop", self.stop),
        ):
            button = QPushButton(label)
            button.clicked.connect(handler)
            controls.addWidget(button)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addLayout(controls)
        layout.addWidget(self.status)
        self.final_exports = QComboBox()
        self.final_exports.setMinimumContentsLength(25)
        self.final_path = QLabel()
        self.final_path.setWordWrap(True)
        self.final_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.final_exports.currentIndexChanged.connect(self.show_final_path)
        layout.addWidget(self.final_exports)
        layout.addWidget(self.final_path)
        final_controls = QHBoxLayout()
        for label, handler in (("Open Output Folder", self.open_final_folder), ("Play Final Video", self.play_final)):
            button = QPushButton(label)
            button.clicked.connect(handler)
            final_controls.addWidget(button)
        layout.addLayout(final_controls)
        self.export_timer = QTimer(self)
        self.export_timer.setInterval(3000)
        self.export_timer.timeout.connect(self.refresh_exports)
        self.export_timer.start()
        self.export_signature = None
        self.refresh_exports()
        layout.addWidget(self.log, 1)
        self.backend.currentIndexChanged.connect(self.sync_backend_fields)
        self.sync_backend_fields()
        self.saved_values = self.config_values()
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(400)
        self.save_timer.timeout.connect(self.autosave)
        for field in (self.endpoint, self.model, self.gguf, self.projector, self.device):
            field.textChanged.connect(self.schedule_save)
        for field in (self.context, self.layers, self.timeout):
            field.valueChanged.connect(self.schedule_save)
        self.backend.currentIndexChanged.connect(self.schedule_save)
        self.vision.toggled.connect(self.schedule_save)
        QApplication.instance().aboutToQuit.connect(self.stop)

    def sync_backend_fields(self):
        local = self.backend.currentIndex() == 1
        for field in (self.endpoint, self.model, self.key, self.vision):
            field.setEnabled(not local)
        for field in (self.gguf, self.projector, self.context, self.layers, self.device):
            field.setEnabled(local)

    def refresh_exports(self):
        paths = sorted(PROJECTS.glob("*/Dreamverse_*.mp4.json"),
                       key=lambda path: path.stat().st_mtime, reverse=True)
        signature = tuple(str(path) for path in paths)
        if signature == self.export_signature:
            return
        self.export_signature = signature
        selected = self.final_exports.currentData()
        self.final_exports.clear()
        for receipt in paths:
            video = receipt.with_suffix("")
            self.final_exports.addItem(f"{video.parent.name} / {video.name}", str(video))
        index = self.final_exports.findData(selected)
        if index >= 0:
            self.final_exports.setCurrentIndex(index)
        self.show_final_path()

    def show_final_path(self, *_args):
        self.final_path.setText(self.final_exports.currentData() or "No completed final export yet.")

    def final_video(self):
        from pathlib import Path
        value = self.final_exports.currentData()
        if not value or not Path(value).is_file():
            self.status.setText("The selected final export is missing.")
            return None
        return Path(value)

    def open_final_folder(self):
        video = self.final_video()
        if video:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(video.parent)))

    def play_final(self):
        video = self.final_video()
        if video:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(video)))

    def run(self, mode, program, args, cwd, env):
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.status.setText("Stop the active process first.")
            return
        self.mode = mode
        self.secret = env.get("DV_DEEPSEEK_API_KEY", "") if env.get("DV_DEEPSEEK_API_KEY") != "none" else ""
        self.buffer = ""
        self.url = QUrl()
        process_env = QProcessEnvironment()
        for key, value in env.items():
            process_env.insert(key, value)
        self.process.setProcessEnvironment(process_env)
        self.process.setWorkingDirectory(str(cwd))
        self.status.setText(f"{mode} in progress…")
        self.process.start(str(program), args)

    def install(self):
        python = ROOT / "environments/.minimax_h3_int4/python.exe"
        self.run("Install / Repair", python, ["-u", "-m", "runtime.dreamverse.install"], ROOT, environment())

    def config_values(self):
        return dict(endpoint=self.endpoint.text().strip(), model=self.model.text().strip(),
                    vision=self.vision.isChecked(), timeout=self.timeout.value(),
                    backend="local" if self.backend.currentIndex() == 1 else "api",
                    gguf_model=self.gguf.text().strip(), mmproj=self.projector.text().strip(),
                    gguf_context=self.context.value(), gpu_layers=self.layers.value(),
                    device=self.device.text().strip())

    def schedule_save(self, *_args):
        self.save_timer.start()

    def save_config(self):
        self.save_timer.stop()
        values = self.config_values()
        changed = {key: value for key, value in values.items() if self.saved_values.get(key) != value}
        if changed:
            config = load_settings()
            config.update(changed)
            atomic_json(SETTINGS, config)
            self.saved_values = values

    def autosave(self):
        try:
            self.save_config()
        except (OSError, ValueError) as exc:
            self.status.setText("Could not save Dreamverse settings: " + str(exc))

    def test_director(self):
        try:
            self.save_config()
            env = environment()
            env["DV_DEEPSEEK_API_KEY"] = self.key.text() or env.get("DV_DEEPSEEK_API_KEY", "")
            python = ROOT / "environments/.minimax_h3_int4/python.exe"
            self.run("Director model lookup", python, ["-u", "-m", "runtime.dreamverse.launch"], ROOT, env)
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))

    def start(self):
        try:
            self.save_config()
            config = load_settings()
            if config["backend"] == "local":
                if not (ROOT / config["gguf_model"]).is_file():
                    raise ValueError("Select an existing GGUF model.")
                if self.local_process.state() == QProcess.ProcessState.NotRunning:
                    self.local_process.setWorkingDirectory(str(ROOT))
                    env = QProcessEnvironment.systemEnvironment()
                    env.insert("PYTHONPATH", str(ROOT))
                    self.local_process.setProcessEnvironment(env)
                    self.local_process.start(str(ROOT / "environments/.minimax_h3_int4/python.exe"),
                                             ["-u", "-m", "runtime.dreamverse.local_llm"])
                    if not self.local_process.waitForStarted(3000):
                        raise RuntimeError("Could not start the local director gateway.")
            node, args, env = prepare(self.key.text())
            self.run("Dreamverse", node, args, HARNESS, env)
        except (OSError, ValueError, RuntimeError) as exc:
            self.status.setText(str(exc))

    def browse_gguf(self, field):
        value, _ = QFileDialog.getOpenFileName(self, "Select GGUF", str(ROOT / "models/LLM"), "GGUF (*.gguf)")
        if value:
            from pathlib import Path
            path = Path(value)
            field.setText(path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path))

    def open_grizzlymax(self):
        try:
            session = MAILBOX / "session.json"
            if session.is_file() and time.time() - float(read_json(session)["heartbeat"]) < 15:
                self.status.setText("GrizzlyMax is already connected.")
                return
            python = ROOT / "environments/.minimax_h3_int4/pythonw.exe"
            started, _ = QProcess.startDetached(str(python), [str(ROOT / "helpers/minimax_h3_gui.py")], str(ROOT))
            self.status.setText("Starting GrizzlyMax…" if started else "Could not start GrizzlyMax.")
        except (OSError, ValueError, KeyError) as exc:
            self.status.setText(str(exc))

    def read_output(self):
        self.buffer += bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            match = re.search(r"dsh web:\s+(http://(?:127\.0\.0\.1|localhost):[0-9]+/\S*)", line)
            if match:
                self.url = QUrl(match.group(1))
                self.status.setText("Dreamverse is ready. Open in Browser to enter the workspace.")
                continue
            key = self.secret
            self.log.appendPlainText(line.rstrip().replace(key, "[redacted]") if key else line.rstrip())

    def open_browser(self):
        if self.url.isEmpty():
            self.status.setText("Start Dreamverse and wait for it to become ready.")
        else:
            QDesktopServices.openUrl(self.url)

    def stop(self):
        for field in (self.context, self.layers, self.timeout):
            field.interpretText()
        self.autosave()
        if self.local_process.state() != QProcess.ProcessState.NotRunning:
            subprocess.run(["taskkill", "/PID", str(self.local_process.processId()), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=subprocess.CREATE_NO_WINDOW)
            self.local_process.waitForFinished(1500)
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.terminate()
            if not self.process.waitForFinished(1500):
                self.process.kill()
                self.process.waitForFinished(1500)

    def finished(self, code, _status):
        self.read_output()
        self.url = QUrl()
        self.status.setText(f"{self.mode} exited with code {code}.")

    def closeEvent(self, event):
        self.stop()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    widget = DreamverseWidget()
    widget.setWindowTitle("GrizzlyMax Dreamverse")
    widget.resize(750, 520)
    widget.show()
    sys.exit(app.exec())
