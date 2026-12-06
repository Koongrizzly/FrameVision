# helpers/sysmon.py — System monitor with versions, sizes, uptimes, tools check + UI tweaks
from __future__ import annotations
import os, shutil, subprocess, platform, re, time, glob, json, stat, threading, queue
from typing import Optional, List, Tuple, Dict, Any

from PySide6.QtCore import Qt, QTimer, QSettings, QUrl
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QCheckBox,
    QPushButton, QSizePolicy, QToolButton, QFrame, QStyle, QScrollArea
)
from PySide6.QtGui import QDesktopServices

# Temperature formatter respects config['temp_units']
def _format_temp(celsius_val: int | None) -> str:
    if celsius_val is None:
        return ""
    try:
        from helpers.framevision_app import config
        units = (config.get('temp_units','C') or 'C').upper()
    except Exception:
        units = 'C'
    try:
        c = float(celsius_val)
    except Exception:
        return f"{celsius_val}°C"
    if units == 'F':
        f = int(round((c * 9/5) + 32))
        return f"{f}°F"
    return f"{int(round(c))}°C"


try:
    import psutil  # type: ignore
except Exception:
    psutil = None

_pynvml = None
try:
    import pynvml  # type: ignore
    _pynvml = pynvml
except Exception:
    _pynvml = None

# Optional cpuinfo (nicer CPU brand)
_cpuinfo = None
try:
    import cpuinfo  # type: ignore
    _cpuinfo = cpuinfo
except Exception:
    _cpuinfo = None

ORG="FrameVision"; APP="FrameVision"
ROOT = os.path.dirname(os.path.dirname(__file__))
K_SYSMON_ENABLED = "sysmon_enabled"
K_SYSMON_LOW     = "sysmon_low_impact"
K_HUD_ENABLED    = "hud_enabled"
K_FIRST_RUN_TS   = "first_run_epoch"
DDR_MANAGER_REL_PATH = os.path.join("tools", "vram_lab", "ddrmanager.py")
DDR_MANAGER_SETTINGS_REL_PATH = os.path.join("presets", "setsave", "ddr_manager.json")

def _fmt_pair_gib(a_bytes: float, b_bytes: float) -> str:
    a = a_bytes / (1024**3)
    b = b_bytes / (1024**3)
    return f"{a:.1f}/{b:.0f} GiB"

def _fmt_dur(secs: float) -> str:
    try: s = int(max(0, secs))
    except Exception: return "—"
    d, rem = divmod(s, 86400)
    h, rem = divmod(rem, 3600)
    m, s   = divmod(rem, 60)
    parts = []
    if d: parts.append(f"{d}d")
    if h or d: parts.append(f"{h}h")
    if m or h or d: parts.append(f"{m:02d}m")
    parts.append(f"{s:02d}s")
    return " ".join(parts)

def _disk_free_total(path: str) -> Tuple[int,int]:
    try:
        if psutil:
            du = psutil.disk_usage(path)
            return int(du.free), int(du.total)
        s = os.statvfs(path)
        free = s.f_bavail * s.f_frsize
        total = s.f_blocks * s.f_frsize
        return int(free), int(total)
    except Exception:
        return (0, 0)

def _get_cpu_percent() -> float:
    try:
        if psutil:
            return float(psutil.cpu_percent(interval=None))
    except Exception:
        pass
    return 0.0

def _get_ram_used_total() -> Tuple[int,int]:
    try:
        if psutil:
            vm = psutil.virtual_memory()
            return int(vm.used), int(vm.total)
    except Exception:
        pass
    return (0, 0)

def _read_gpu_info() -> List[Dict]:
    gpus: List[Dict] = []
    if _pynvml:
        try:
            _pynvml.nvmlInit()
            count = _pynvml.nvmlDeviceGetCount()
            for i in range(count):
                h = _pynvml.nvmlDeviceGetHandleByIndex(i)
                mem = _pynvml.nvmlDeviceGetMemoryInfo(h)
                try: util = _pynvml.nvmlDeviceGetUtilizationRates(h).gpu
                except Exception: util = None
                try: temp = _pynvml.nvmlDeviceGetTemperature(h, _pynvml.NVML_TEMPERATURE_GPU)
                except Exception: temp = None
                try: name = _pynvml.nvmlDeviceGetName(h).decode('utf-8','ignore')
                except Exception: name = f"GPU {i}"
                gpus.append({"index": i, "name": name, "used": int(mem.used), "total": int(mem.total),
                             "util": int(util) if util is not None else None,
                             "temp": int(temp) if temp is not None else None})
            _pynvml.nvmlShutdown()
            if gpus: return gpus
        except Exception:
            pass
    try:
        out = subprocess.check_output([
            "nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,name",
            "--format=csv,noheader,nounits"
        ], stderr=subprocess.DEVNULL, text=True, timeout=1.5)
        for i, line in enumerate(out.strip().splitlines()):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                used = int(float(parts[0]) * 1024**2)
                total = int(float(parts[1]) * 1024**2)
                util = int(parts[2]) if parts[2].isdigit() else None
                temp = int(parts[3]) if parts[3].isdigit() else None
                name = parts[4] if len(parts) > 4 else f"GPU {i}"
                gpus.append({"index": i, "name": name, "used": used, "total": total, "util": util, "temp": temp})
    except Exception:
        pass
    return gpus

# ---- CPU static info (brand + core counts) ----------------------------------
def _read_cpu_brand() -> str:
    # Try python-cpuinfo
    if _cpuinfo:
        try:
            info = _cpuinfo.get_cpu_info()
            name = info.get("brand_raw") or info.get("brand") or ""
            if name: return name
        except Exception:
            pass
    # OS-specific fallbacks
    try:
        sys = platform.system().lower()
        if "windows" in sys:
            try:
                out = subprocess.check_output(["wmic", "cpu", "get", "name"], text=True, timeout=1.5)
                lines = [l.strip() for l in out.splitlines() if l.strip() and "name" not in l.lower()]
                if lines: return lines[0]
            except Exception: pass
        elif "darwin" in sys or "mac" in sys:
            try:
                out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=1.0)
                if out.strip(): return out.strip()
            except Exception: pass
        else:  # Linux
            try:
                with open("/proc/cpuinfo","r",encoding="utf-8",errors="ignore") as f:
                    for line in f:
                        if "model name" in line:
                            return line.split(":",1)[1].strip()
            except Exception: pass
    except Exception:
        pass
    # Python platform fallback
    name = platform.processor() or platform.uname().processor or ""
    return name or "CPU"

def _core_counts() -> Tuple[int,int]:
    try:
        phys = psutil.cpu_count(logical=False) if psutil else None
        logi = psutil.cpu_count(logical=True) if psutil else None
        return int(phys or 0), int(logi or 0)
    except Exception:
        return (0, 0)

# ---- Versions line ----------------------------------------------------------
def _versions_line() -> str:
    from importlib.metadata import version
    def pkg(name):
        try: return version(name)
        except Exception: return "N/A"
    torch_v = pkg("torch")
    m = re.search(r"\+cu(\d+)", torch_v)
    cuda = f"{m[1][:-1]}.{m[1][-1]}" if m else "N/A"
    return (f"Python: {platform.python_version()}  •  CUDA (Torch): {cuda}  •  Torch: {torch_v}  •  "
            f"TVision: {pkg('torchvision')}  •  Transformers: {pkg('transformers')}  •  PySide6: {pkg('PySide6')}")


def _environment_inventory():
    def valid(path):
        return os.path.isfile(os.path.join(path, "pyvenv.cfg")) and any(
            os.path.isfile(os.path.join(path, *parts)) for parts in
            [("Scripts", "python.exe"), ("bin", "python"), ("Scripts", "python")])
    main = os.path.join(ROOT, ".venv")
    if not valid(main):
        main = os.path.join(ROOT, ".env")
    main_ok = valid(main)
    seen = {os.path.normcase(os.path.realpath(main))} if main_ok else set()
    names = []
    base = os.path.join(ROOT, "environments")
    try:
        for entry in sorted(os.scandir(base), key=lambda e: e.name.lower()):
            if not entry.is_dir() or not valid(entry.path): continue
            key = os.path.normcase(os.path.realpath(entry.path))
            if key not in seen:
                seen.add(key)
                names.append(entry.name)
    except OSError:
        pass
    return int(main_ok), names


def _core_inventory(stop=None):
    bin_dir = os.path.join(ROOT, "presets", "bin")
    def locate(name, dirs, allow_path=False):
        for directory in dirs:
            for ext in (".exe", ""):
                path = os.path.join(directory, name + ext)
                if os.path.isfile(path): return path
        return shutil.which(name) if allow_path else None
    ff_dirs = [bin_dir, os.path.join(ROOT, "bin"), ROOT, os.path.join(ROOT, "externals", "ffmpeg")]
    ff = locate("ffmpeg", ff_dirs, True)
    fp = locate("ffprobe", ff_dirs, True)
    components = [
        ("FFmpeg bundle", ff, "-version"),
        ("sd-cli", locate("sd-cli", [bin_dir]), "--version"),
        ("llama.cpp", locate("llama-server", [os.path.join(bin_dir, "llama"), bin_dir]), "--version"),
        ("audio.cpp", locate("audiocpp_cli", [os.path.join(bin_dir, "audio")]), "--version"),
    ]
    rows = []
    details = []
    for name, path, flag in components:
        if stop is not None and stop.is_set():
            break
        if not path:
            rows.append(f"{name} ❌")
            continue
        ver = ""
        try:
            proc = subprocess.run([path, flag], cwd=os.path.dirname(path), capture_output=True,
                                  text=True, errors="replace", timeout=3,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if proc.returncode == 0:
                for line in (proc.stdout + "\n" + proc.stderr).splitlines():
                    line = line.strip()
                    if re.search(r"(?i)\bversion\b|^v?\d+\.\d+", line) and len(line) <= 180:
                        ver = line
                        break
                if name == "FFmpeg bundle" and ver:
                    ver = re.sub(r"^ffmpeg version\s+", "", ver, flags=re.I).split(" Copyright")[0].strip()
        except (OSError, subprocess.SubprocessError):
            pass
        status = "✅" if name != "FFmpeg bundle" or fp else "⚠ FFprobe missing"
        rows.append(f"{name} {status}" + (f" ({ver})" if ver else ""))
        details.append(f"{name}: {path}")
    if fp: details.append(f"FFprobe: {fp}")
    return "  •  ".join(rows), "\n".join(details)


class EnvVersionsWorker:
    def __init__(self):
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def run(self):
        try:
            main, names = _environment_inventory()
            if self._stop.is_set():
                return None
            tools, details = _core_inventory(self._stop)
            return None if self._stop.is_set() else (main, names, tools, details)
        except Exception:
            return None


# ---- HUD visibility helpers --------------------------------------------------
def _apply_hud_visibility(enable: bool):
    app = QApplication.instance()
    if not app: return
    try:
        from PySide6.QtWidgets import QLabel
        for w in app.allWidgets():
            try:
                if isinstance(w, QLabel):
                    t = (w.text() or "")
                    if "GPU" in t and "DDR" in t and "CPU" in t:
                        if enable: w.show()
                        else: w.hide()
            except Exception:
                continue
    except Exception:
        pass

def _load_hud_setting_and_apply():
    s = QSettings(ORG, APP)
    enable = s.value(K_HUD_ENABLED, True)
    if isinstance(enable, bool):
        en = enable
    else:
        try:
            en = str(enable).strip().lower() in ("1","true","yes","on")
        except Exception:
            en = True
    _apply_hud_visibility(bool(en))

def _bool_from_value(value, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    try:
        text = str(value).strip().lower()
        if text in ("1", "true", "yes", "on", "enabled"):
            return True
        if text in ("0", "false", "no", "off", "disabled"):
            return False
    except Exception:
        pass
    return bool(default)

def _ddr_manager_module_path() -> str:
    return os.path.join(ROOT, DDR_MANAGER_REL_PATH)

def _ddr_manager_settings_path() -> str:
    return os.path.join(ROOT, DDR_MANAGER_SETTINGS_REL_PATH)

def _ddr_manager_available() -> bool:
    try:
        return os.path.isfile(_ddr_manager_module_path())
    except Exception:
        return False

def _load_ddr_manager_enabled(default: bool = True) -> bool:
    # DDR Manager is intentionally stored in a portable JSON file, not QSettings.
    # The backend file will be tools/vram_lab/ddrmanager.py once added.
    path = _ddr_manager_settings_path()
    try:
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return _bool_from_value(data.get("enabled", default), default)
    except Exception:
        pass
    return bool(default)

def _save_ddr_manager_enabled(enabled: bool) -> None:
    path = _ddr_manager_settings_path()
    data = {
        "enabled": bool(enabled),
        "module": DDR_MANAGER_REL_PATH.replace(os.sep, "/"),
        "note": "FrameVision DDR RAM Manager toggle. Backend will be tools/vram_lab/ddrmanager.py.",
    }
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass

def _apply_ddr_manager_env(enabled: bool) -> None:
    try:
        os.environ["FRAMEVISION_DDR_MANAGER_ENABLED"] = "1" if enabled else "0"
        os.environ["FRAMEVISION_DDR_MANAGER_MODULE"] = _ddr_manager_module_path()
    except Exception:
        pass

def _ddr_manager_status_line(enabled: bool) -> str:
    rel = DDR_MANAGER_REL_PATH.replace(os.sep, "\\")
    if enabled:
        if _ddr_manager_available():
            return (
                "DDR RAM Manager is ON. FrameVision can use the shared DDR/pagefile manager "
                "to avoid unsafe heavy-model loading routes. Keep Windows page file enabled and set to automatic."
            )
        return (
            f"DDR RAM Manager is ON. Backend target: {rel}. "
            "Keep Windows page file enabled and set to automatic for large models."
        )
    return "DDR RAM Manager is OFF. Heavy models will not use the shared DDR/pagefile safety manager."

# ----------------------------------------------------------------------------

def _path_key(path: str) -> str:
    try:
        return os.path.normcase(os.path.abspath(os.path.realpath(path)))
    except Exception:
        try:
            return os.path.normcase(os.path.abspath(path))
        except Exception:
            return str(path or "")


def _path_is_inside(path: str, parent: str) -> bool:
    """True when path is parent itself or a child of parent."""
    try:
        p = _path_key(path)
        base = _path_key(parent)
        if not p or not base:
            return False
        return p == base or p.startswith(base.rstrip(os.sep) + os.sep)
    except Exception:
        return False


def _unique_existing_dirs(paths: List[str]) -> List[str]:
    """Return existing directories with nested duplicates removed."""
    good: List[str] = []
    for p in (paths or []):
        try:
            if p and os.path.isdir(p):
                good.append(os.path.abspath(p))
        except Exception:
            continue
    good.sort(key=lambda x: len(_path_key(x)))
    out: List[str] = []
    for p in good:
        try:
            if any(_path_is_inside(p, existing) for existing in out):
                continue
            out.append(p)
        except Exception:
            continue
    return out


def _default_env_roots() -> List[str]:
    # Current FrameVision convention is /environments/.<env_name>.
    # Keep the old root-level .venv/.env fallbacks so older installs still count correctly.
    return _unique_existing_dirs([
        os.path.join(ROOT, "environments"),
        os.path.join(ROOT, ".venv"),
        os.path.join(ROOT, ".env"),
    ])


def _is_reparse_or_link(entry) -> bool:
    """Skip symlinks/junctions while sizing so linked model folders are not double-counted."""
    try:
        if entry.is_symlink():
            return True
    except Exception:
        pass
    try:
        attrs = getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0)
        return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))
    except Exception:
        return False


class DirSizerWorker:
    def __init__(self, targets: Dict[str, Any]):
        super().__init__()
        self.targets = targets
        self._stop = threading.Event()
    def stop(self): self._stop.set()

    def _dir_size(self, path: str, excludes: Optional[List[str]] = None) -> int:
        if not path:
            return 0
        try:
            if not os.path.isdir(path):
                return 0
        except Exception:
            return 0

        exclude_keys = []
        for p in (excludes or []):
            try:
                if p and os.path.isdir(p):
                    exclude_keys.append(_path_key(p))
            except Exception:
                continue

        def _excluded(p: str) -> bool:
            if not exclude_keys:
                return False
            try:
                k = _path_key(p)
                return any(k == ex or k.startswith(ex.rstrip(os.sep) + os.sep) for ex in exclude_keys)
            except Exception:
                return False

        total = 0
        stack = [path]
        while stack:
            if self._stop.is_set():
                break
            root = stack.pop()
            if _excluded(root):
                continue
            try:
                with os.scandir(root) as it:
                    for entry in it:
                        if self._stop.is_set():
                            break
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                if not _is_reparse_or_link(entry) and not _excluded(entry.path):
                                    stack.append(entry.path)
                            elif entry.is_file(follow_symlinks=False):
                                if not _is_reparse_or_link(entry):
                                    total += int(entry.stat(follow_symlinks=False).st_size)
                        except Exception:
                            continue
            except Exception:
                continue
        return int(total)

    def _target_size(self, target: Any) -> int:
        try:
            if isinstance(target, dict):
                mode = target.get("mode")
                if mode == "dir_excluding":
                    return self._dir_size(str(target.get("path") or ""), list(target.get("exclude") or []))
                if mode == "aggregate":
                    total = 0
                    for p in _unique_existing_dirs(list(target.get("paths") or [])):
                        if self._stop.is_set():
                            break
                        total += self._dir_size(p)
                    return int(total)
                return self._dir_size(str(target.get("path") or ""))
            if isinstance(target, (list, tuple)):
                total = 0
                for p in _unique_existing_dirs([str(x) for x in target]):
                    if self._stop.is_set():
                        break
                    total += self._dir_size(p)
                return int(total)
            return self._dir_size(str(target or ""))
        except Exception:
            return 0

    def run(self):
        out: Dict[str, int] = {}
        for key, target in (self.targets or {}).items():
            if str(key).startswith("_"):
                continue
            if self._stop.is_set():
                return None
            out[key] = self._target_size(target)

        # Derive the root folder total from the already-scanned buckets instead of
        # doing another expensive full recursive scan. This keeps Models/Output/Envs
        # separate while making the total FrameVision folder size accurate.
        try:
            total = int(out.get("app", 0))
            root = str((self.targets or {}).get("_root") or ROOT)
            models_path = str((self.targets or {}).get("_models_path") or "")
            output_path = str((self.targets or {}).get("_output_path") or "")
            env_paths = list((self.targets or {}).get("_env_paths") or [])

            if models_path and _path_is_inside(models_path, root):
                total += int(out.get("models", 0))
            if output_path and _path_is_inside(output_path, root) and not (models_path and _path_is_inside(output_path, models_path)):
                total += int(out.get("output", 0))
            # /environments, .venv and .env are excluded from app files, so add them back.
            # They are not added if someone has placed them under the models/output folder.
            for env_path in env_paths:
                if not env_path or not _path_is_inside(str(env_path), root):
                    continue
                if models_path and _path_is_inside(str(env_path), models_path):
                    continue
                if output_path and _path_is_inside(str(env_path), output_path):
                    continue
            total += int(out.get("envs", 0))
            out["framevision_total"] = int(total)
        except Exception:
            out["framevision_total"] = int(out.get("app", 0))

        return out if not self._stop.is_set() else None

class CollapsibleSection(QWidget):
    def __init__(self, title: str, parent: QWidget | None = None, expanded: bool = False):
        super().__init__(parent)
        self._toggle = QToolButton(text=title, checkable=True, checked=expanded)
        self._toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self._toggle.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._toggle.clicked.connect(self._on_toggled)

        self._content = QFrame()
        self._content.setFrameShape(QFrame.NoFrame)
        self._content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self._content.setVisible(expanded)
        self._content.setAttribute(Qt.WA_StyledBackground, True)
        self._content.setStyleSheet("background: palette(window);")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0,0,0,0); lay.setSpacing(4)
        lay.addWidget(self._toggle)
        lay.addWidget(self._content)

    def _on_toggled(self, checked: bool):
        self._toggle.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)
        self._content.setVisible(checked)
        self._content.adjustSize()
        self.adjustSize()

    def setContentLayout(self, layout: QVBoxLayout):
        self._content.setLayout(layout)

def _settings_paths() -> Dict[str, Any]:
    s = QSettings(ORG, APP)
    models = s.value("models_dir", "", str) or os.path.join(ROOT, "models")
    output = s.value("output_dir", "", str) or os.path.join(ROOT, "output")
    env_roots = _default_env_roots()

    # "App files" should not include the heavy buckets shown separately below.
    # The old display used ROOT recursively for "App folder", so it also counted
    # /models, /output and env folders and made the numbers look wrong.
    app_excludes = _unique_existing_dirs([models, output] + env_roots)

    return {
        "app": {"mode": "dir_excluding", "path": ROOT, "exclude": app_excludes},
        "envs": {"mode": "aggregate", "paths": env_roots},
        "models": models,
        "output": output,
        "_root": ROOT,
        "_models_path": models,
        "_output_path": output,
        "_env_paths": env_roots,
    }

def _format_sizes_block(sizes: Dict[str,int]) -> List[str]:
    def line(key, label):
        b = sizes.get(key, 0); g = b/(1024**3)
        return f"{label}: {g:.1f} GiB"
    return [
        line("framevision_total", "FrameVision folder"),
        line("app", "App files"),
        line("envs", "Envs"),
        line("models", "Models"),
        line("output", "Output"),
    ]

class SysMonPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("SysMonPanel")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet("#SysMonPanel { background: palette(window); }")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        s = QSettings(ORG, APP)
        self.enabled = bool(s.value(K_SYSMON_ENABLED, False))
        self.low_impact = bool(s.value(K_SYSMON_LOW, True))
        self.hud_enabled = bool(s.value(K_HUD_ENABLED, True))
        self.ddr_manager_enabled = _load_ddr_manager_enabled(True)
        _apply_ddr_manager_env(self.ddr_manager_enabled)

        # First-run timestamp
        first = s.value(K_FIRST_RUN_TS, None)
        now = time.time()
        if first is None:
            s.setValue(K_FIRST_RUN_TS, now)
            self.first_run_ts = now
        else:
            try:
                self.first_run_ts = float(first)
            except Exception:
                self.first_run_ts = now

        self.session_start_ts = now

        self.toggle = QCheckBox("System monitor")
        self.toggle.setChecked(self.enabled)
        self.toggle.setToolTip("<b>System monitor</b><br/>Enable the live system monitor in this panel.")
        self.toggle.toggled.connect(self._on_toggle)

        self.low = QCheckBox("Low-impact refresh")
        self.low.setChecked(self.low_impact)
        self.low.setToolTip("<b>Low-impact refresh</b><br/>Refresh every ≈2.5s to reduce overhead.")
        self.low.toggled.connect(self._on_low)

        self.hud = QCheckBox("HUD on/off")
        self.hud.setChecked(self.hud_enabled)
        self.hud.setToolTip("<b>HUD on/off</b><br/>Show or hide the usage HUD above the tabs.")
        self.hud.toggled.connect(self._on_hud)

        self.ddr_manager = QCheckBox("DDR RAM Manager")
        self.ddr_manager.setChecked(self.ddr_manager_enabled)
        self.ddr_manager.setToolTip(
            "<b>DDR RAM Manager</b><br/>"
            "Experimental. "
        )
        self.ddr_manager.toggled.connect(self._on_ddr_manager)
        self.ddr_manager.setToolTip(_ddr_manager_status_line(self.ddr_manager_enabled) +
                                    "\nKeep Windows page file enabled and set to automatic.")

        top = QHBoxLayout(); top.setContentsMargins(0,0,0,0); top.setSpacing(12)
        top.addWidget(self.toggle); top.addWidget(self.low); top.addWidget(self.hud); top.addWidget(self.ddr_manager); top.addStretch(1)

        # --- Static CPU info (brand + cores) ---
        brand = _read_cpu_brand()
        phys, logi = _core_counts()
        cpu_info_line = f"CPU: {brand}  —  Cores: {phys or '?'} physical / {logi or '?'} threads"

        self.lbl_cpu_info = QLabel(cpu_info_line); self.lbl_cpu_info.setWordWrap(True)
        # Live numbers
        self.lbl_cpu = QLabel("CPU load: — %"); self.lbl_cpu.setTextFormat(Qt.PlainText)
        self.lbl_ram = QLabel("DDR: —/— GiB");   self.lbl_ram.setTextFormat(Qt.PlainText)

        self.gpu_box = QVBoxLayout(); self.gpu_box.setSpacing(2); self.gpu_box.setContentsMargins(0,0,0,0)
        self.lbl_gpu_load = QLabel("GPU load: — %"); self.lbl_gpu_load.setTextFormat(Qt.PlainText)

        # Versions + key libs on one line
        self.lbl_versions = QLabel(_versions_line())
        self.lbl_versions.setTextFormat(Qt.PlainText)

        self.lbl_versions.setWordWrap(True)
        self.lbl_env_count = QLabel("Environments: —")
        self.lbl_env_count.setWordWrap(True)
        self.lbl_tools = QLabel("Core components: —")
        self.lbl_tools.setTextFormat(Qt.PlainText)
        self.lbl_tools.setWordWrap(True)
        self.lbl_tools.setToolTip("Executable presence and reported version, not an inference test.")

        # Uptime lines
        self.lbl_uptime_session = QLabel("Time online (this session): —")
        self.lbl_uptime_total = QLabel("Time online (since first run): —")
        self.lbl_startups = QLabel("Total app startups: —")
        self.lbl_startups.setToolTip("Recorded application sessions, including restarts, since this counter was introduced.")
        self.lbl_eggs = QLabel("Total Easter eggs unlocked: —")
        self.lbl_eggs.setToolTip("Unlocked Easter eggs out of the current available catalogue.")

        self.lbl_disk = QLabel("Available space on installation disk: —/— GiB free"); self.lbl_disk.setTextFormat(Qt.PlainText)

        self.lbl_sizes = QLabel("Folder sizes: —"); self.lbl_sizes.setWordWrap(True)
        self.lbl_sizes.setToolTip("FrameVision folder = full app root total. App files excludes Models, Output, /environments, .venv and .env. Envs includes /environments plus old .venv/.env folders.")

        self.btn_rescan = QPushButton("Rescan")
        self.btn_rescan.setIcon(self.style().standardIcon(QStyle.SP_BrowserReload))
        self.btn_rescan.setToolTip("<b>Rescan</b><br/>Recalculate folder sizes and refresh tools check & disk space.")
        self.btn_rescan.setMinimumWidth(100); self.btn_rescan.setMinimumHeight(22)
        self.btn_rescan.setAutoDefault(False); self.btn_rescan.setFlat(False)
        self.btn_rescan.clicked.connect(self._kick_dir_scan)
        self.btn_rescan.clicked.connect(self._refresh_disk)
        self.btn_rescan.clicked.connect(self._kick_env_probe)

        # Reset session timer button
        self.btn_reset = QPushButton("Reset session timer")
        self.btn_reset.setToolTip("Reset the 'Time online (this session)' counter to 0.")
        self.btn_reset.setMinimumHeight(22)
        self.btn_reset.clicked.connect(self._reset_session_timer)

        # Bug report button
        self.btn_bug = QPushButton("Bug report")
        try:
            self.btn_bug.setIcon(self.style().standardIcon(QStyle.SP_MessageBoxWarning))
        except Exception:
            pass
        self.btn_bug.setToolTip("<b>Bug report</b><br/>Open a window to gather logs and type a report.")
        self.btn_bug.setMinimumWidth(120); self.btn_bug.setMinimumHeight(22)
        self.btn_bug.setAutoDefault(False); self.btn_bug.setFlat(False)
        def _open_bug():
            try:
                from helpers.bug_reporter import open_bug_reporter
                open_bug_reporter(self)
            except Exception as e:
                try:
                    from PySide6.QtWidgets import QMessageBox
                    QMessageBox.information(self, "Bug report", f"Bug reporter not available:\n{e}")
                except Exception:
                    pass
        self.btn_bug.clicked.connect(_open_bug)

        # Social links row buttons
        self.btn_gh = QPushButton("GitHub", self)
        try: self.btn_gh.setIcon(self.style().standardIcon(QStyle.SP_DirLinkIcon))
        except Exception: pass
        self.btn_gh.setToolTip("Open project GitHub (Koongrizzly)")
        self.btn_gh.setMinimumWidth(120); self.btn_gh.setMinimumHeight(24)
        self.btn_gh.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("https://github.com/Koongrizzly")))

        row2 = QHBoxLayout(); row2.setContentsMargins(0,0,0,0); row2.setSpacing(8)
        row2.addWidget(self.btn_gh); row2.addStretch(1)
        row2.addWidget(self.btn_rescan); row2.addWidget(self.btn_reset); row2.addWidget(self.btn_bug)

        v = QVBoxLayout(self); v.setContentsMargins(8,8,8,8); v.setSpacing(6)
        v.addLayout(top)
        v.addWidget(self.lbl_cpu_info)
        v.addWidget(self.lbl_cpu)
        v.addWidget(self.lbl_ram)
        self.gpu_container = QWidget(); self.gpu_container.setLayout(self.gpu_box)
        v.addWidget(self.gpu_container)
        v.addWidget(self.lbl_gpu_load)
        v.addWidget(self.lbl_versions)
        v.addWidget(self.lbl_env_count)
        v.addWidget(self.lbl_tools)
        v.addWidget(self.lbl_uptime_session)
        v.addWidget(self.lbl_uptime_total)
        v.addWidget(self.lbl_startups)
        v.addWidget(self.lbl_eggs)
        v.addWidget(self.lbl_disk)
        v.addWidget(self.lbl_sizes)
        v.addLayout(row2)

        self.seconds_timer = QTimer(self)
        self.seconds_timer.setInterval(1000)
        self.seconds_timer.timeout.connect(self._tick_seconds)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self._apply_interval()

        self._dir_thread = None
        self._dir_worker = None
        self._env_thread = None
        self._env_worker = None
        self._last_sizes = {}
        self._env_loaded = False
        self._closing = False
        self._results = queue.Queue()
        self._result_timer = QTimer(self)
        self._result_timer.setInterval(200)
        self._result_timer.timeout.connect(self._collect_results)

        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._finish_inventory_on_exit)
        QTimer.singleShot(0, _load_hud_setting_and_apply)

    def showEvent(self, event):
        super().showEvent(event)
        self._refresh_usage_counts()
        if not self._closing and self.enabled:
            self._activate_visible_monitor()

    def hideEvent(self, event):
        self.timer.stop()
        self.seconds_timer.stop()
        super().hideEvent(event)

    def _activate_visible_monitor(self):
        if self._closing or not self.isVisible():
            return
        self.timer.start()
        self.seconds_timer.start()
        self._refresh_disk()
        self._tick_seconds()
        if not self._last_sizes:
            self._kick_dir_scan()
        if not self._env_loaded:
            self._kick_env_probe()

    def _finish_inventory_on_exit(self):
        self._closing = True
        self.timer.stop()
        self.seconds_timer.stop()
        self._result_timer.stop()
        if self._dir_worker is not None:
            self._dir_worker.stop()
        if self._env_worker is not None:
            self._env_worker.stop()
        # Jobs contain no Qt objects or GUI callbacks. A blocked filesystem
        # operation must not hold up application exit or destroy a live QThread.
        # Daemon threads can finish independently; no new work is scheduled.

    @staticmethod
    def _run_inventory_job(worker, kind, results):
        try:
            result = worker.run()
        except Exception:
            result = None
        results.put((kind, result))

    def _apply_interval(self):
        self.timer.setInterval(2500 if self.low_impact else  1000)

    def _on_low(self, b: bool):
        self.low_impact = bool(b)
        QSettings(ORG, APP).setValue(K_SYSMON_LOW, self.low_impact)
        self._apply_interval()

    def _on_toggle(self, b: bool):
        self.enabled = bool(b)
        QSettings(ORG, APP).setValue(K_SYSMON_ENABLED, self.enabled)
        if self.enabled:
            self.session_start_ts = time.time()
            self._activate_visible_monitor()
        else:
            self.timer.stop()
            self.seconds_timer.stop()
            if self._dir_worker is not None:
                self._dir_worker.stop()

    def _on_hud(self, b: bool):
        self.hud_enabled = bool(b)
        QSettings(ORG, APP).setValue(K_HUD_ENABLED, self.hud_enabled)
        _apply_hud_visibility(self.hud_enabled)

    def _on_ddr_manager(self, b: bool):
        self.ddr_manager_enabled = bool(b)
        _save_ddr_manager_enabled(self.ddr_manager_enabled)
        _apply_ddr_manager_env(self.ddr_manager_enabled)
        try:
            self.ddr_manager.setToolTip(_ddr_manager_status_line(self.ddr_manager_enabled) + "\nKeep Windows page file enabled and set to automatic.")
        except Exception:
            pass

    def _kick_dir_scan(self):
        if self._closing or self._dir_thread is not None:
            return
        self._dir_worker = DirSizerWorker(_settings_paths())
        self.lbl_sizes.setText("Folder sizes: scanning…")
        self._dir_thread = threading.Thread(
            target=SysMonPanel._run_inventory_job,
            args=(self._dir_worker, "dir", self._results),
            name="FV-SysMon-Directory", daemon=True)
        self._dir_thread.start()
        self.btn_rescan.setEnabled(False)
        self._result_timer.start()

    def _kick_env_probe(self):
        if self._closing or self._env_thread is not None:
            return
        self._env_worker = EnvVersionsWorker()
        self._env_thread = threading.Thread(
            target=SysMonPanel._run_inventory_job,
            args=(self._env_worker, "env", self._results),
            name="FV-SysMon-Inventory", daemon=True)
        self._env_thread.start()
        self.btn_rescan.setEnabled(False)
        self._result_timer.start()

    def _collect_results(self):
        if self._closing:
            return
        while True:
            try:
                kind, result = self._results.get_nowait()
            except queue.Empty:
                break
            if kind == "dir":
                self._dir_thread = None
                self._dir_worker = None
                if result is not None:
                    self._on_sizes_ready(result)
                else:
                    self.lbl_sizes.setText("Folder sizes: scan cancelled or unavailable")
            elif kind == "env":
                self._env_thread = None
                self._env_worker = None
                self._env_loaded = result is not None
                self._on_env_probe_ready(result)
        if self._dir_thread is None and self._env_thread is None:
            self._result_timer.stop()
            self.btn_rescan.setEnabled(True)

    def _on_env_probe_ready(self, result):
        if result is None:
            self.lbl_tools.setText("Core components: scan unavailable")
            return
        main, names, tools, details = result
        self.lbl_env_count.setText(f"FrameVision: {main} main + {len(names)} model-specific environments installed")
        self.lbl_env_count.setToolTip("Detected virtual environments under environments/ (presence only):\n" + "\n".join(names))
        self.lbl_tools.setText(tools)
        self.lbl_tools.setToolTip("Executable presence and reported version, not an inference test.\n" + details)

    def _on_sizes_ready(self, sizes: Dict[str,int]):
        self._last_sizes = sizes or {}
        self.lbl_sizes.setText(" • ".join(_format_sizes_block(self._last_sizes)))

    def _refresh_disk(self):
        free_d, total_d = _disk_free_total(ROOT)
        self.lbl_disk.setText(f"Available space on installation disk: {_fmt_pair_gib(free_d, total_d)} free")

    def _reset_session_timer(self):
        self.session_start_ts = time.time()
        self.lbl_uptime_session.setText("Time online (this session): 0m")

    def _refresh_usage_counts(self):
        try:
            from helpers.settings_more import get_total_startups, get_easter_egg_counts
            count = get_total_startups()
            unlocked, total = get_easter_egg_counts()
            self.lbl_startups.setText(f"Total app startups: {count} time(s)")
            self.lbl_eggs.setText(f"Total Easter eggs unlocked: {unlocked}/{total}")
        except Exception:
            self.lbl_startups.setText("Total app startups: unavailable")
            self.lbl_eggs.setText("Total Easter eggs unlocked: unavailable")

    def _tick_seconds(self):
        if not self.enabled: return
        self._refresh_usage_counts()
        now = time.time()
        try: self.lbl_uptime_session.setText(f"Time online (this session): {_fmt_dur(now - self.session_start_ts)}")
        except Exception: pass
        try: self.lbl_uptime_total.setText(f"Time online (since first run): {_fmt_dur(now - self.first_run_ts)}")
        except Exception: pass

    def _tick(self):
        if not self.enabled: return
        cpu = _get_cpu_percent(); self.lbl_cpu.setText(f"CPU load: {cpu:.0f}%")
        used, total = _get_ram_used_total(); self.lbl_ram.setText(f"DDR: {used/(1024**3):.1f}/{total/(1024**3):.0f} GiB")
        while self.gpu_box.count():
            it = self.gpu_box.takeAt(0); w = it.widget()
            if w: w.deleteLater()
        gpus = _read_gpu_info()
        if gpus:
            for g in gpus:
                used = g.get("used",0); total = g.get("total",0)
                util = g.get("util", None); temp = g.get("temp", None); name = g.get("name", "GPU")
                txt = f"{name}: VRAM {used/(1024**3):.1f}/{total/(1024**3):.0f} GiB"
                extras = []
                if util is not None: extras.append(f"{util}%")
                if temp is not None: extras.append(_format_temp(temp))
                if extras: txt += "  (" + ", ".join(extras) + ")"
                lab = QLabel(txt); lab.setTextFormat(Qt.PlainText)
                self.gpu_box.addWidget(lab)
        else:
            self.gpu_box.addWidget(QLabel("GPU: N/A"))
        try:
            utils = [g.get("util") for g in (gpus or []) if isinstance(g, dict)]
            util_val = None
            for u in utils:
                if isinstance(u, (int, float)):
                    util_val = max(util_val if util_val is not None else 0, int(u))
            self.lbl_gpu_load.setText("GPU load: — %" if util_val is None else f"GPU load: {util_val}%")
        except Exception:
            self.lbl_gpu_load.setText("GPU load: — %")

        # Disk
        self._refresh_disk()

        # Uptimes
        now = time.time()

        self._tick_seconds()
# ---------- Settings installer ----------
def _find_settings_content() -> Optional[QWidget]:
    app = QApplication.instance()
    if not app: return None
    for w in app.allWidgets():
        try:
            if w.objectName() == "FvSettingsContent":
                return w
        except Exception: continue
    try:
        from PySide6.QtWidgets import QTabWidget
        for tl in app.topLevelWidgets():
            for tw in tl.findChildren(QTabWidget):
                for i in range(tw.count()):
                    try:
                        if tw.tabText(i).strip().lower() == "settings":
                            page = tw.widget(i)
                            sa = page.findChild(QScrollArea)
                            if sa and sa.widget(): return sa.widget()
                            return page
                    except Exception: continue
    except Exception: pass
    return None

def auto_install_sysmon_settings(retries: int = 14, delay_ms: int = 350, *, content: Optional[QWidget] = None):
    # Settings can supply its finished content directly; legacy callers may discover it.
    if content is None:
        content = _find_settings_content()
    lay = content.layout() if content is not None else None
    if not isinstance(lay, QVBoxLayout) or content.objectName() != "FvSettingsContent":
        if retries > 0:
            QTimer.singleShot(delay_ms, lambda: auto_install_sysmon_settings(retries-1, delay_ms))
        return
    # Check the actual layout, not a stale flag left by a previous rebuild.
    for i in range(lay.count()):
        widget = lay.itemAt(i).widget()
        if widget is not None and widget.findChild(SysMonPanel) is not None:
            return
    section = CollapsibleSection("System monitor", content, expanded=False)
    section.setObjectName("FvSystemMonitorSection")
    try:
        inner = QVBoxLayout(); inner.setContentsMargins(8,8,8,8); inner.setSpacing(6)
        inner.addWidget(SysMonPanel(section))
        section.setContentLayout(inner)
        lay.insertWidget(1, section)
    except Exception:
        section.setParent(None)
        section.deleteLater()
        raise
    content._fv_sysmon_wired_v14 = True
    QTimer.singleShot(0, _load_hud_setting_and_apply)
