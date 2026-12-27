from __future__ import annotations
import os
import shutil
import time

import json
from pathlib import Path
from typing import Optional, Any, Union
import subprocess
from functools import lru_cache

from PySide6.QtCore import QUrl, Qt, QTimer, Signal, QEvent, QFileSystemWatcher
from helpers.queue_system import measure, record, install_probe
from PySide6.QtGui import QAction, QColor, QDesktopServices, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QWidget, QPushButton, QLabel, QToolButton, QProgressBar,
    QHBoxLayout, QVBoxLayout, QSizePolicy, QMenu, QStyle, QFrame
)






class QueuePauseButton(QPushButton):
    """Show an unobtrusive one-second reminder only while visibly paused."""
    def __init__(self):
        super().__init__("Pause queue")
        self._paused = False
        self._normal_style = None
        self._pulse = QTimer(self)
        self._pulse.setInterval(1000)
        self._pulse.timeout.connect(self._alternate)

    def set_paused(self, paused):
        self._paused = bool(paused)
        self.setText("Resume queue" if paused else "Pause queue")
        self.setToolTip("Queue paused. Click to resume." if paused else
                        "Finish the current job, then wait. Persists across restarts.")
        self._sync_pulse()

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_pulse()

    def hideEvent(self, event):
        self._stop_pulse()
        super().hideEvent(event)

    def _sync_pulse(self):
        if not self._paused or not self.isVisible():
            self._stop_pulse()
        elif not self._pulse.isActive():
            self._pulse.start()
            self._alternate()

    def _stop_pulse(self):
        self._pulse.stop()
        self._restore_style()

    def _restore_style(self):
        if self._normal_style is not None:
            original, self._normal_style = self._normal_style, None
            self.setStyleSheet(original)

    def _alternate(self):
        if self._normal_style is not None or not self._pulse.isActive():
            self._restore_style()
            return
        palette = self.palette()
        accent = palette.highlight().color()
        # Premium themes use dark selection fills and a brighter matching link.
        if accent.lightness() < 90 and palette.link().color().lightness() > 100:
            accent = palette.link().color()
        def linear(c):
            return c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4
        luminance = sum(weight * linear(c) for weight, c in
                        zip((.2126, .7152, .0722), accent.getRgbF()[:3]))
        ink = "#000000" if luminance > .179 else "#ffffff"
        self._normal_style = self.styleSheet()
        self.setStyleSheet(self._normal_style +
            f"\nQPushButton {{ background: {accent.name()}; color: {ink}; border-color: {accent.name()}; }}")


# ---- Thumbnail helpers (video preview, rounded pixmaps, cache) --------------
VIDEO_EXTS = {'.mp4','.mov','.avi','.mkv','.webm','.m4v','.mpg','.mpeg'}

# Finished rows are performance-sensitive because they can pile up.
# Keep them lightweight: no ffmpeg thumbnail extraction and no repeated output-folder scans
# while the user is trying to play video in the main player.
FINISHED_ROWS_USE_STATIC_ICON = True


def _bin_dir() -> Path:
    try:
        return Path.cwd() / "presets" / "bin"
    except Exception:
        return Path("presets") / "bin"

def _ffmpeg_candidates() -> list[Path]:
    names = ["ffmpeg.exe","ffmpeg","mmpeg.exe","mmpeg"]
    out = []
    b = _bin_dir()
    try:
        for n in names:
            p = b / n
            if p.exists() and p.is_file():
                out.append(p)
    except Exception:
        pass
    return out

def _rounded_with_border(pm: QPixmap, radius: int = 8) -> QPixmap:
    try:
        if pm.isNull():
            return pm
        w, h = pm.width(), pm.height()
        out = QPixmap(w, h)
        out.fill(Qt.transparent)
        from PySide6.QtGui import QPainterPath
        from PySide6.QtCore import QRectF
        p = QPainter(out)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        path = QPainterPath()
        rect = QRectF(0.5, 0.5, w-1.0, h-1.0)
        path.addRoundedRect(rect, radius, radius)
        p.setClipPath(path)
        p.drawPixmap(0, 0, pm)
        pen = QPen(QColor(0,0,0,40))
        pen.setWidthF(1.0)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(rect, radius, radius)
        p.end()
        return out
    except Exception:
        return pm

@lru_cache(maxsize=128)
def _cached_scaled_rounded_pixmap(path_str: str, w: int, h: int, mtime_key: float, radius: int = 8) -> QPixmap:
    try:
        pm = QPixmap(path_str)
        if pm.isNull():
            return QPixmap()
        pm = pm.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        return _rounded_with_border(pm, radius)
    except Exception:
        return QPixmap()

def _ensure_video_preview(video_path: Path, thumbs_dir: Path, scale_width: int = 256, suffix: str = "_preview") -> Path | None:
    try:
        thumbs_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    try:
        out_png = thumbs_dir / f"{video_path.stem}{suffix}.png"
        # Up-to-date?
        try:
            if out_png.exists() and out_png.stat().st_mtime >= video_path.stat().st_mtime:
                return out_png
        except Exception:
            pass
        # Find ffmpeg-like binary in presets/bin
        ffmpegs = _ffmpeg_candidates()
        if not ffmpegs:
            return out_png if out_png.exists() else None
        exe = str(ffmpegs[0])
        cmd = [
            exe, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video_path),
            "-frames:v", "1",
            "-vf", f"thumbnail,scale={scale_width}:-1",
            str(out_png)
        ]
        try:
            import subprocess as _sp
            _sp.run(cmd, check=False, stdout=_sp.DEVNULL, stderr=_sp.DEVNULL, timeout=15)
        except Exception:
            pass
        return out_png if out_png.exists() else None
    except Exception:
        return None

# ---- Queue Autoplay (Play last result) --------------------------------------
from PySide6.QtCore import QObject, QTimer
from PySide6.QtWidgets import QCheckBox

def _source_paths(data: dict) -> set[Path]:
    """Collect known input paths, including MiniMax continuation/glue sources."""
    args = data.get("args") if isinstance(data.get("args"), dict) else {}
    paths = set()

    def add(value):
        if isinstance(value, (list, tuple)):
            for item in value:
                add(item)
        elif isinstance(value, (str, Path)) and value:
            try:
                p = Path(value).expanduser()
                paths.add(p.resolve())
                if not p.is_absolute() and args.get("cwd"):
                    paths.add((Path(args["cwd"]) / p).resolve())
            except (OSError, ValueError, TypeError, RuntimeError):
                pass

    keys = ("input", "infile", "input_path", "in_path", "source", "source_path",
            "src", "input_file", "input_files", "inputs", "manual_continue_video",
            "resolved_continue_source", "continue_video", "continue_source",
            "glue_source", "reference_images", "ref_images", "reference_image",
            "ltx_temp_video_frame_paths", "start_image", "end_image",
            "start_video", "end_video", "audio_path", "image_path", "video_path")
    for record in (data, args):
        for key in keys:
            add(record.get(key))
        for key in ("cmd", "ffmpeg_cmd"):
            cmd = record.get(key)
            if isinstance(cmd, (list, tuple)):
                flags = {"-i", "--input", "--input-file", "--input-video", "--input-image",
                         "--continue-video", "--glue-source", "--end-video", "--start-video",
                         "--reference-image", "--audio", "--image", "--video"}
                for i, token in enumerate(cmd):
                    flag, sep, value = str(token).partition("=")
                    if flag.lower() in flags:
                        add(value if sep else (cmd[i + 1] if i + 1 < len(cmd) else None))
    return paths


def resolve_job_output(data: dict, job_path: Path, *, explicit_only=False) -> Optional[Path]:
    """Resolve media; never guess from a folder for failed jobs or deletion."""
    d = data or {}
    args = d.get("args") if isinstance(d.get("args"), dict) else {}
    explicit_only = explicit_only or Path(job_path).parent.name.lower() == "failed"
    sources = _source_paths(d)
    src = d.get("input") or args.get("infile") or args.get("input")
    try:
        src_path = Path(src).expanduser() if src else None
    except (TypeError, ValueError):
        src_path = None

    def _is_source(p: Path) -> bool:
        try:
            if p.resolve() in sources:
                return True
            # Also protect existing aliases/hard links to an input.
            for source in sources if explicit_only else ():
                try:
                    if p.samefile(source):
                        return True
                except OSError:
                    pass
            return False
        except (OSError, ValueError, RuntimeError):
            return True

    # Fast path for worker-recorded outputs (including non-standard extensions).
    try:
        produced_val = d.get("produced")
        if isinstance(produced_val, str):
            p = Path(produced_val).expanduser()
            if p.is_file() and not _is_source(p):
                return p
    except Exception:
        pass

    # Helper to normalize a value into a Path (respect out_dir when relative)
    def _as_path(val) -> Optional[Path]:
        if not val:
            return None
        try:
            p = Path(str(val)).expanduser()
            if not p.is_absolute():
                out_dir = d.get("out_dir") or args.get("out_dir")
                if out_dir:
                    p = Path(out_dir).expanduser() / p
            return p
        except Exception:
            return None

    # Media extensions we care about
    media_exts = {
        '.mp4','.mov','.mkv','.avi','.webm',
        '.mp3','.wav','.flac','.m4a','.aac','.ogg',
        '.gif','.png','.jpg','.jpeg','.bmp','.tif','.tiff'
    }

    def _valid_file(p: Optional[Path]) -> Optional[Path]:
        try:
            if not p:
                return None
            p = p.expanduser()
            if not p.exists() or not p.is_file():
                return None
            if p.suffix.lower() not in media_exts:
                return None
            if _is_source(p):
                return None
            return p
        except Exception:
            return None

    # 0) Prefer explicit single-file fields in common schemas
    single_keys = ("produced", "outfile", "out_file", "output", "result")
    if not explicit_only:
        single_keys += ("file", "path")
    for k in single_keys:
        p = _valid_file(_as_path((d.get(k) if k in d else args.get(k))))
        if p:
            return p

    # 0b) Prefer list fields if present
    list_keys = ("outputs","produced_files","results","files","artifacts","saved")
    for k in list_keys:
        seq = d.get(k) or (args.get(k) if not explicit_only or k != "files" else None)
        if isinstance(seq, (list, tuple)):
            for item in seq:
                p = _valid_file(_as_path(item))
                if p:
                    return p

    if explicit_only:
        return None

    # 1) If explicit outfile exists but is a directory, look inside that
    out = args.get("outfile") or d.get("outfile")
    out_path = _as_path(out)
    if out_path and out_path.is_dir():
        out_dir = out_path
    else:
        out_dir = _as_path(d.get("out_dir") or args.get("out_dir"))

    # 2) Scoring-based selection inside out_dir instead of always picking the newest
    if out_dir and out_dir.is_dir():
        # Reference stems to match against
        ref_stems = set()
        try:
            if src_path:
                ref_stems.add(src_path.stem)
        except Exception:
            pass
        try:
            if out_path and out_path.is_file():
                ref_stems.add(out_path.stem)
        except Exception:
            pass
        for ref_key in ("label","title","outname","name","basename"):
            v = (args.get(ref_key) if isinstance(args, dict) else None) or d.get(ref_key)
            if v:
                try:
                    ref_stems.add(Path(str(v)).stem)
                except Exception:
                    pass
        for id_key in ("job_id","id","jobid"):
            v = (args.get(id_key) if isinstance(args, dict) else None) or d.get(id_key)
            if v:
                try:
                    ref_stems.add(str(v))
                except Exception:
                    pass

        # Reference times
        def _as_epoch(val):
            if val is None:
                return None
            try:
                return float(val)
            except Exception:
                pass
            import datetime as _dt
            for fmt in ("%Y-%m-%d %H:%M:%S",):
                try:
                    return _dt.datetime.strptime(str(val), fmt).timestamp()
                except Exception:
                    continue
            try:
                return _dt.datetime.fromisoformat(str(val)).timestamp()
            except Exception:
                return None

        started = _as_epoch(d.get("started_at"))
        finished = _as_epoch(d.get("finished_at"))
        # Fall back to JSON mtime if finished is unknown
        if finished is None:
            try:
                finished = Path(job_path).stat().st_mtime
            except Exception:
                finished = None

        candidates = []
        for p in out_dir.iterdir():
            try:
                if not p.is_file():
                    continue
                if p.suffix.lower() not in media_exts:
                    continue
                if _is_source(p):
                    continue
                st = p.stat()
                mtime = st.st_mtime

                # Scoring
                score = 0.0

                # Strong match: exactly matches declared outfile
                if out_path and out_path.is_file():
                    if p.resolve() == out_path.resolve():
                        score += 100.0

                # Name similarity
                try:
                    for rs in ref_stems:
                        if not rs:
                            continue
                        if p.stem == rs:
                            score += 50.0
                        elif rs in p.stem:
                            score += 30.0
                except Exception:
                    pass

                # Time proximity (prefer files finished near the job's finish time)
                ref_time = finished or started
                if ref_time is not None:
                    try:
                        minutes = abs(mtime - ref_time) / 60.0
                        # up to +10 when within 0–1 min, tapering to 0 by 10 min
                        time_score = max(0.0, 10.0 - min(10.0, minutes))
                        score += time_score
                    except Exception:
                        pass

                # As a very weak tie-breaker, prefer larger (likely final) files
                try:
                    size_mb = st.st_size / (1024 * 1024.0)
                    score += min(2.0, size_mb / 512.0)  # +2 at 1GB, tiny otherwise
                except Exception:
                    pass

                candidates.append((score, mtime, p))
            except Exception:
                continue

        if candidates:
            # sort by score desc, then by mtime desc
            candidates.sort(key=lambda t: (t[0], t[1]), reverse=True)
            best = candidates[0][2]
            return best

    return None


class _AutoPlayLastController(QObject):
    def __init__(self, host_widget, checkbox: QCheckBox, done_dir: Path):
        super().__init__(host_widget)
        self.host = host_widget
        self.chk = checkbox
        self.done_dir = Path(done_dir) if done_dir else None
        self.seen: set[str] = set()
        try:
            if self.done_dir and self.done_dir.exists():
                self.seen = {str(p) for p in self.done_dir.glob("*.json")}
        except Exception:
            self.seen = set()
        self._dirty = True
        self._last_scan = 0.0
        self._pending = None
        self._invalid = {}
        self.watch = QFileSystemWatcher(self)
        self.watch.directoryChanged.connect(self._directory_changed)
        self.poll = QTimer(self)
        self.poll.setInterval(3000)
        self.poll.timeout.connect(self._tick)
        self.open_timer = QTimer(self)
        self.open_timer.setSingleShot(True)
        self.open_timer.setInterval(2000)
        self.open_timer.timeout.connect(self._open_pending)
        self.chk.toggled.connect(self._set_enabled)
        self._set_enabled(self.chk.isChecked())
        install_probe(self)

    def _directory_changed(self, *_):
        self._dirty = True

    def _set_enabled(self, enabled):
        if enabled:
            self._dirty = True
            self._ensure_watch()
            self.poll.start()
        else:
            self.poll.stop()
            self.open_timer.stop()
            self._pending = None
            paths = self.watch.directories()
            if paths:
                self.watch.removePaths(paths)

    def _ensure_watch(self):
        if self.done_dir and str(self.done_dir) not in self.watch.directories():
            if self.done_dir.is_dir():
                self.watch.addPath(str(self.done_dir))

    @measure("autoplay_tick")
    def _tick(self):
        if not self.chk.isChecked() or not self.done_dir:
            return
        # Watcher notifications are hints, not a guarantee (Windows rename/replace).
        # Reconcile periodically even if no notification arrives.
        now = time.monotonic()
        if not self._dirty and now - self._last_scan < (30 if self.watch.directories() else 3):
            return
        self._dirty = False
        self._last_scan = now
        self._ensure_watch()
        try:
            latest = None
            latest_ts = -1
            current = set()
            record("autoplay_directory_scans")
            with os.scandir(self.done_dir) as entries:
                for entry in entries:
                    name = entry.name
                    if not name.endswith(".json") or name.startswith("_") or name.endswith((".progress.json", ".meta.json")):
                        continue
                    try:
                        if not entry.is_file():
                            continue
                        current.add(str(Path(entry.path)))
                        ts = entry.stat().st_mtime_ns
                        if ts > latest_ts:
                            latest = Path(entry.path)
                            latest_ts = ts
                    except OSError:
                        continue
            self.seen.intersection_update(current)
            self._invalid = {k: v for k, v in self._invalid.items() if k in current}
            if latest is None or str(latest) in self.seen:
                return
            failed_stamp, failures = self._invalid.get(str(latest), (None, 0))
            if failed_stamp == latest_ts and failures >= 3:
                return
            self._pending = (latest, latest_ts)
            self.open_timer.start()
        except OSError:
            self._dirty = True

    def _open_pending(self):
        pending = self._pending
        self._pending = None
        if pending is not None and self.chk.isChecked():
            job, stamp = pending
            if self._open_job(job):
                self.seen.add(str(job))
                self._invalid.pop(str(job), None)
            else:
                # Retry temporary locks or partial writes, but bound retries for unchanged bad JSON.
                previous, count = self._invalid.get(str(job), (None, 0))
                self._invalid[str(job)] = (stamp, count + 1 if previous == stamp else 1)
                self._dirty = True

    @measure("autoplay_open")
    def _open_job(self, job_json: Path):
        try:
            try:
                record("autoplay_manifest_reads")
                d = json.loads(job_json.read_text(encoding="utf-8"))
                if not isinstance(d, dict):
                    return False
            except (OSError, ValueError):
                return False
            media, multi_audio = prepare_queue_output(d, job_json)
            if not (media and Path(media).exists()):
                return True
            path_obj = Path(media)

            # Prefer internal player on the real app host
            hosts = [self.host, getattr(self.host, "main", None), self.host.window() if hasattr(self.host, "window") else None]
            for h in hosts:
                if not h:
                    continue
                # Direct attributes used throughout the app
                for attr in ("video", "player"):
                    try:
                        v = getattr(h, attr, None)
                        if v and hasattr(v, "open"):
                            # Multi-track (audio) autoplay: open each file sequentially.
                            if multi_audio:
                                for i, p in enumerate(multi_audio):
                                    try:
                                        QTimer.singleShot(40 * i, lambda pp=p, player=v: player.open(pp) if self.chk.isChecked() else None)
                                    except Exception:
                                        try:
                                            v.open(p)
                                        except Exception:
                                            pass
                            else:
                                v.open(path_obj)
                            # VideoPane.open already updates HUD and probes media metadata.
                            return True
                    except Exception:
                        pass
            # If we couldn't find an internal player, do nothing to avoid launching external apps.
        except Exception:
            pass
        return True



def prepare_queue_output(d, job_json):
    args = d.get("args") if isinstance(d.get("args"), dict) else {}
    if bool(d.get("assistant_chat_only") or args.get("assistant_chat_only")):
        return None, ()

    # Prefer multi-output playback for audio jobs (Ace Step can generate multiple tracks).
    # Backwards compatible: if only one file is detected, we fall back to single-file open.
    audio_exts = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg"}

    def _norm_paths(seq):
        out = []
        if not isinstance(seq, (list, tuple)):
            return out
        args = d.get("args") if isinstance(d.get("args"), dict) else {}
        out_dir = d.get("out_dir") or args.get("out_dir")
        for item in seq:
            try:
                p = Path(str(item)).expanduser()
                if out_dir and not p.is_absolute():
                    p = Path(str(out_dir)).expanduser() / p
                if p.exists() and p.is_file():
                    out.append(p)
            except Exception:
                continue
        return out

    files = []
    try:
        args = d.get("args") if isinstance(d.get("args"), dict) else {}
        seq = d.get("files") or args.get("files")
        files = _norm_paths(seq)
    except Exception:
        files = []

    # If we have multiple audio outputs, open them one-by-one so the music player
    # can auto-build a playlist.
    multi_audio = [p for p in files if p.suffix.lower() in audio_exts]
    if len(multi_audio) >= 2:
        # Stable ordering: filename first (track_01, track_02, ...)
        try:
            multi_audio = sorted(multi_audio, key=lambda p: (p.name.lower(), str(p).lower()))
        except Exception:
            pass
    else:
        multi_audio = []

    media = resolve_job_output(d, job_json)
    return media, multi_audio


class _SharedAutoPlayController(QObject):
    def __init__(self, host_widget, checkbox, monitor):
        super().__init__(host_widget)
        self.host = host_widget
        self.chk = checkbox
        self.monitor = monitor
        self.seen = None
        self._last_done_rows = None
        self.pending = None
        self.open_timer = QTimer(self)
        self.open_timer.setSingleShot(True)
        self.open_timer.setInterval(2000)
        self.open_timer.timeout.connect(self._open_pending)
        monitor.changed.connect(self._changed)
        checkbox.toggled.connect(self._enabled)
        self._enabled(checkbox.isChecked())
        install_probe(self)

    def _enabled(self, enabled):
        self.open_timer.stop()
        self.pending = None
        self._last_done_rows = None
        self.monitor.set_interest(autoplay=enabled)

    @measure("autoplay_snapshot_gui")
    def _changed(self, result):
        if 'done' not in result: return
        rows = result['done']
        if rows is self._last_done_rows:
            return
        self._last_done_rows = rows
        if self.seen is None:
            self.seen = set(rows)
            return
        self.seen.intersection_update(rows)
        if self.pending and self.pending[0] not in rows:
            self.open_timer.stop()
            self.pending = None
        if not self.chk.isChecked() or not rows: return
        latest = max(rows, key=lambda p: rows[p][0][0])
        if latest in self.seen:
            self.open_timer.stop()
            self.pending = None
            return
        stamp, data, media, audio, retry = rows[latest]
        if data is None or retry:
            # Never open an older queued result while the newest is incomplete.
            self.open_timer.stop()
            self.pending = None
            return
        if not media:
            self.open_timer.stop()
            self.pending = None
            self.seen.update(p for p,r in rows.items() if r[0][0] <= stamp[0])
            return
        if self.pending and self.pending[0] == latest and self.pending[1] == stamp: return
        self.pending = (latest, stamp, media, audio)
        self.open_timer.start()

    @measure('autoplay_open')
    def _open_pending(self):
        pending, self.pending = self.pending, None
        if not pending or not self.chk.isChecked(): return
        job, stamp, path_obj, multi_audio = pending
        row = self.monitor.snapshot.get('done', {}).get(job)
        if not row or row[0] != stamp or row[4]:
            return
        # A newer completion may have arrived during the two-second delay.
        path_obj, multi_audio = row[2], row[3]
        self.seen.update(p for p,r in self.monitor.snapshot.get("done", {}).items() if r[0][0] <= stamp[0])
        if not path_obj: return
        try:
            # Prefer internal player on the real app host
            hosts = [self.host, getattr(self.host, "main", None), self.host.window() if hasattr(self.host, "window") else None]
            for h in hosts:
                if not h:
                    continue
                # Direct attributes used throughout the app
                for attr in ("video", "player"):
                    try:
                        v = getattr(h, attr, None)
                        if v and hasattr(v, "open"):
                            # Multi-track (audio) autoplay: open each file sequentially.
                            if multi_audio:
                                for i, p in enumerate(multi_audio):
                                    try:
                                        QTimer.singleShot(40 * i, lambda pp=p, player=v: player.open(pp) if self.chk.isChecked() else None)
                                    except Exception:
                                        try:
                                            v.open(p)
                                        except Exception:
                                            pass
                            else:
                                v.open(path_obj)
                            # VideoPane.open already updates HUD and probes media metadata.
                            return True
                    except Exception:
                        pass
            # If we couldn't find an internal player, do nothing to avoid launching external apps.
        except Exception:
            pass


def install_queue_toggle_play_last(pane_widget, grid_layout, config: dict, save_config_callable, done_dir: Path):
    """Add 'Play last result' toggle to the Queue header and run an autoplay controller.

    Call this from QueuePane (framevision_app) after building the header grid.
    """
    try:
        cb = QCheckBox("Play last result")
        cb.setToolTip("Auto-open the newest Finished item in the internal player (waits 2s).")
        cb.setChecked(bool(config.get("queue_play_last", False)))

        cb_pause = QCheckBox("Pause refresh when playing")
        cb_pause.setToolTip("When enabled, queue auto-refresh pauses while the internal video player is playing (prevents stutter).")
        cb_pause.setChecked(bool(config.get("queue_pause_refresh_while_playing", True)))

        def _on_pause_toggle(v):
            try:
                config["queue_pause_refresh_while_playing"] = bool(v)
                if callable(save_config_callable):
                    save_config_callable()
            except Exception:
                pass
            # Best-effort: apply immediately
            try:
                if not bool(v):
                    try:
                        pane_widget.start_auto()
                    except Exception:
                        pass
                pane_widget.request_refresh()
            except Exception:
                pass

        cb_pause.stateChanged.connect(_on_pause_toggle)

        cb_override_llm = QCheckBox("Override safety check")
        cb_override_llm.setToolTip("Warning: disabling the safety check allows an LLM to stay loaded while queue jobs run. Only use this if you have enough VRAM, otherwise jobs may be very slow or crash.")
        cb_override_llm.setChecked(bool(config.get("queue_override_llm_safety_check", False)))

        def _on_override_llm_toggle(v):
            try:
                config["queue_override_llm_safety_check"] = bool(v)
                if callable(save_config_callable):
                    save_config_callable()
            except Exception:
                pass
            try:
                pane_widget.request_refresh()
            except Exception:
                pass

        cb_override_llm.stateChanged.connect(_on_override_llm_toggle)

        def _on_toggle(v):
            try:
                config["queue_play_last"] = bool(v)
                if callable(save_config_callable):
                    save_config_callable()
            except Exception:
                pass

        cb.toggled.connect(_on_toggle)

        # Place it right below the counters row: use rowCount() so we don't depend on hardcoded indices.
        try:
            row = int(grid_layout.rowCount())
        except Exception:
            row = 4
        if row < 1:
            row = 4

        # Put the toggles on one line (next to "Play last result")
        row_widget = None
        try:
            row_widget = QWidget()
            h = QHBoxLayout(row_widget)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(12)
            h.addWidget(cb)
            h.addWidget(cb_pause)
            h.addWidget(cb_override_llm)
            h.addStretch(1)
        except Exception:
            row_widget = None

        try:
            if row_widget is not None:
                grid_layout.addWidget(row_widget, row, 0, 1, 3, Qt.AlignLeft)
            else:
                grid_layout.addWidget(cb, row, 0, 1, 1, Qt.AlignLeft)
                grid_layout.addWidget(cb_pause, row, 1, 1, 1, Qt.AlignLeft)
                grid_layout.addWidget(cb_override_llm, row, 3, 1, 1, Qt.AlignLeft)
        except Exception:
            try:
                if row_widget is not None:
                    grid_layout.addWidget(row_widget, row, 0, 1, 3)
                else:
                    grid_layout.addWidget(cb, row, 0, 1, 1)
                    grid_layout.addWidget(cb_pause, row, 1, 1, 1)
                    grid_layout.addWidget(cb_override_llm, row, 3, 1, 1)
            except Exception:
                pass

        # Start controller that polls done_dir and plays via internal player
        monitor = getattr(pane_widget, "_queue_monitor", None)
        ctl = _SharedAutoPlayController(pane_widget, cb, monitor) if monitor else _AutoPlayLastController(pane_widget, cb, done_dir)
        # Keep a reference on the pane to avoid GC
        try:
            setattr(pane_widget, "_autoplay_last_ctl", ctl)
        except Exception:
            pass

    except Exception:
        pass


class JobRowWidget(QWidget):
    queueOrderChanged = Signal()

    def _themed_icon(self, theme_names: list[str], fallback_std) -> QIcon:
        try:
            for name in theme_names:
                ic = QIcon.fromTheme(name)
                if ic and not ic.isNull():
                    return ic
        except Exception:
            pass
        try:
            return self.style().standardIcon(fallback_std)
        except Exception:
            return QIcon()

    def _refresh_icons(self) -> None:
        try:
            self.btn_play.setIcon(self._themed_icon([
                'media-playback-start','playback-start','media-playback-start-symbolic','media-start'
            ], QStyle.SP_MediaPlay))
            self.btn_open.setIcon(self._themed_icon([
                'folder-open','document-open-folder','folder-open-symbolic'
            ], QStyle.SP_DirOpenIcon))
            # Trash fallback if theme doesn't provide delete
            self.btn_del.setIcon(self._themed_icon([
                'edit-delete','user-trash','user-trash-symbolic','edit-delete-symbolic'
            ], QStyle.SP_TrashIcon))
        except Exception:
            pass

    """
    Professional job row widget with:
      - Icon buttons (Open/Play/Delete)
      - Left status color strip (running/done/failed/queued)
      - Bold/monospace title + smaller subtitle (input, model, timing)
      - Context menu (Open, Play, Delete, View JSON)

    Signals:
      - playRequested(str path): ask the app to play media in its internal player
      - openRequested(str path): ask the app to open a folder/file internally
    """

    playRequested = Signal(str)
    openRequested = Signal(str)

    
    def _notify_recent(self, p) -> None:
        # Best-effort: find any widget exposing _add_recent and call it.
        try:
            from pathlib import Path as _P
            from PySide6.QtWidgets import QApplication
            path = _P(p) if p else None
            if not path or not path.exists():
                return
            app = QApplication.instance()
            if not app:
                return
            for w in app.allWidgets():
                try:
                    fn = getattr(w, "_add_recent", None)
                    if callable(fn):
                        fn(path)
                        return
                except Exception:
                    continue
        except Exception:
            pass

    def _maybe_notify_recent_initial(self) -> None:
        # If this row is already 'done' when created, push it to Recents once.
        try:
            if getattr(self, "_recent_notified", False):
                return
            status = (self._status_from_fs() or self.status).lower()
            if status == "done":
                p = self._resolve_output_file()
                if p and p.exists():
                    self._notify_recent(p)
                    self._recent_notified = True
        except Exception:
            pass
    @measure("job_row_construction")
    def __init__(self, job_path: Path, status: str, parent: Optional[QWidget] = None, snapshot_row=None, monitor=None):
        super().__init__(parent)
        self.setObjectName("JobRowWidget")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.job_path = Path(job_path)
        self.status = status
        self.data: dict[str, Any] = {}
        self._monitor = monitor
        self._snapshot_row = snapshot_row
        self._load_json_safely()
        self._resolved_output_cache = None
        self._resolved_output_stamp = None

        # --- Left status strip ---
        self.status_strip = QFrame(self)
        self.status_strip.setObjectName("StatusStrip")
        self.status_strip.setFixedWidth(6)
        self.status_strip.setFrameShape(QFrame.NoFrame)

        # --- Thumbnail (left) ---
        self.thumb = QLabel()
        self.thumb.setFixedSize(48, 48)
        self.thumb.setScaledContents(True)
        self._set_thumbnail()


        # --- Title (bold/monospace) ---
        self.title = QLabel(self._title_text())
        self.title.setTextInteractionFlags(Qt.TextSelectableByMouse)
        f = QFont()
        f.setBold(True)
        self.title.setFont(f)
        self.title.setStyleSheet("font-family: Consolas, 'Courier New', monospace;")
        self.title.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        # --- Subtitle (smaller/secondary color) ---
        self.subtitle = QLabel(self._subtitle_text())
        self.subtitle.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.subtitle.setStyleSheet("color: palette(text); font-size: 11px;")
        self.subtitle.setWordWrap(False)
        self.subtitle.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)


        # --- Time info (started / done / duration) ---
        self.timeinfo = QLabel(self._time_text())
        self.timeinfo.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.timeinfo.setStyleSheet("color: palette(text); font-size: 11px;")
        self.timeinfo.setWordWrap(False)
        self.timeinfo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        try:
            self.timeinfo.setVisible(bool(self.timeinfo.text().strip()))
        except Exception:
            pass

        # --- Progress bar ---
        self.bar = QProgressBar()
        self.bar.setMinimumHeight(8)
        self.bar.setTextVisible(False)
        self.bar.setObjectName("JobProgress")

        # --- Buttons (icons, no text) ---
        self.btn_play = QToolButton()
        self.btn_play.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        self.btn_play.setToolTip("Play output media")
        self.btn_play.setAutoRaise(True)
        self.btn_play.clicked.connect(self._play_output)

        self.btn_open = QToolButton()
        self.btn_open.setIcon(self.style().standardIcon(QStyle.SP_DirOpenIcon))
        self.btn_open.setToolTip("Open output folder")
        self.btn_open.setAutoRaise(True)
        self.btn_open.clicked.connect(self._open_folder)

        self.btn_del = QToolButton()
        trash_icon = self.style().standardIcon(QStyle.SP_TrashIcon) or self.style().standardIcon(QStyle.SP_DialogCloseButton)
        self.btn_del.setIcon(trash_icon)
        self.btn_del.setToolTip("Remove failed job (keep all media)" if status == "failed" else "Delete recorded output and remove from queue")
        self.btn_del.setAutoRaise(True)
        self.btn_del.clicked.connect(self._delete_job)

        # Apply theme-aware icons now
        self._refresh_icons()

        for b in (self.btn_play, self.btn_open, self.btn_del):
            b.setFixedSize(28, 24)

        # --- Layouts ---
        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)
        text_col.addWidget(self.title)
        text_col.addWidget(self.subtitle)
        text_col.addWidget(self.timeinfo)
        text_col.addWidget(self.bar)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(2)
        actions.addWidget(self.btn_play)
        actions.addWidget(self.btn_open)
        actions.addWidget(self.btn_del)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(8)
        top.addWidget(self.status_strip, 0)
        top.addLayout(actions, 0)
        top.addWidget(self.thumb, 0)
        top.addLayout(text_col, 1)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(4)
        lay.addLayout(top)

        # --- Styling (hover/card feel) ---
        self.setStyleSheet(
            """
            #JobRowWidget {
                border: 1px solid rgba(0,0,0,20%);
                border-radius: 8px;
                background: palette(base);
            }
            #JobRowWidget:hover {
                background: rgba(0,0,0,4%);
            }
            #StatusStrip {
                border-top-left-radius: 8px;
                border-bottom-left-radius: 8px;
            }
            #JobProgress {
                border: 1px solid rgba(0,0,0,15%);
                border-radius: 4px;
            }
            """
        )

        # Initial state
        self._update_progressbar()
        self._update_button_visibility()
        self._apply_status_style()

        # Running rows are refreshed exclusively by QueuePane's shared monitor.
        # Enable custom context menu
        self.setContextMenuPolicy(Qt.DefaultContextMenu)

    def changeEvent(self, event) -> None:
        try:
            if event.type() in (QEvent.PaletteChange, QEvent.ApplicationPaletteChange, QEvent.StyleChange):
                self._refresh_icons()
        except Exception:
            pass
        try:
            super().changeEvent(event)
        except Exception:
            pass

    # ---------- Public ----------

    def refresh_elapsed(self) -> None:
        """Cheap clock update; called only by the visible QueuePane."""
        value = self._time_text()
        if self.timeinfo.text() != value:
            self.timeinfo.setText(value)
            self.timeinfo.setVisible(bool(value.strip()))

    def refresh(self) -> None:
        """Re-read JSON and update UI state. Called externally by QueuePane.

        Note: Queue refresh happens on the GUI thread. Thumbnail work (and especially ffmpeg preview generation)
        can hitch video playback, so we only refresh the thumbnail when the job JSON or status actually changes.
        """
        # Monitor-backed rows use the cached file stamp, not GUI-side stat/read calls.
        self._load_json_safely()
        if self._monitor is not None:
            _job_mtime = self._snapshot_row[0] if self._snapshot_row else None
        else:
            try:
                _job_mtime = self.job_path.stat().st_mtime
            except OSError:
                _job_mtime = None

        # Update text + progress every time (cheap).
        self.title.setText(self._title_text())
        self.subtitle.setText(self._subtitle_text())
        try:
            self.timeinfo.setText(self._time_text())
            self.timeinfo.setVisible(bool(self.timeinfo.text().strip()))
        except Exception:
            pass

        self._update_progressbar()
        if getattr(self, "_last_refresh_status", None) != self.status:
            self._update_button_visibility()
            self._apply_status_style()
            self._last_refresh_status = self.status

        # Decide if thumbnail needs refresh.
        try:
            cur_status = (self._status_from_fs() or self.status or "").lower()
        except Exception:
            cur_status = (self.status or "").lower()

        need_thumb = True
        try:
            pm = self.thumb.pixmap() if hasattr(self, "thumb") else None
            if pm is not None and (not pm.isNull()):
                # If the job JSON mtime and status are unchanged, keep existing thumbnail.
                prev = getattr(self, "_thumb_stamp", None)
                if prev == (_job_mtime, cur_status) or (prev and prev[1] == cur_status and cur_status in ("running", "pending", "queued")):
                    need_thumb = False
        except Exception:
            need_thumb = True

        if need_thumb:
            try:
                self._set_thumbnail()
            finally:
                try:
                    self._thumb_stamp = (_job_mtime, cur_status)
                except Exception:
                    pass

    # ---------- Context menu ----------
    def _find_queue_pane(self):
        """Find the QueuePane parent (used to pause refresh while menus are open)."""
        try:
            w = self.parent()
            while w is not None:
                if hasattr(w, "_enter_context_menu") and hasattr(w, "_exit_context_menu"):
                    return w
                try:
                    w = w.parent()
                except Exception:
                    break
        except Exception:
            pass
        return None

    def contextMenuEvent(self, event) -> None:
        """Context menu varies by job state.

        Running:
          - Cancel job
          - Move back to pending
          - Show info

        Pending:
          - Move up / Move to top
          - Move down / Move to bottom
          - Delete job

        Done/Failed:
          - Open output folder
          - Play output media
          - Done: delete recorded output + remove from queue
          - Failed: remove job only (keep all media)
          - View job JSON
        """
        status = (self._status_from_fs() or self.status).lower()
        menu = QMenu(self)

        # --- Running menu ---
        if status == "running":
            act_cancel = QAction(self.style().standardIcon(QStyle.SP_BrowserStop), "Cancel job", self)
            act_to_pending = QAction(self.style().standardIcon(QStyle.SP_ArrowLeft), "Move back to pending", self)
            act_to_stale = QAction(self.style().standardIcon(QStyle.SP_TrashIcon), "Move stuck job to stale", self)
            act_info = QAction(self.style().standardIcon(QStyle.SP_FileIcon), "Show info", self)

            act_cancel.triggered.connect(self._cancel_job)
            act_to_pending.triggered.connect(lambda: self._move_job_to("pending"))
            act_to_stale.triggered.connect(lambda: self._move_job_to("stale"))
            act_info.triggered.connect(self._view_json)

            menu.addAction(act_cancel)
            menu.addAction(act_to_pending)
            menu.addAction(act_to_stale)
            menu.addSeparator()
            menu.addAction(act_info)
            self._add_phase3_actions(menu, status)

            host = self._find_queue_pane()
            try:
                if host is not None:
                    host._enter_context_menu()
            except Exception:
                pass
            try:
                menu.exec(event.globalPos())
            finally:
                try:
                    if host is not None:
                        host._exit_context_menu()
                except Exception:
                    pass
            return

        # --- Pending menu ---
        if status == "pending":
            # NOTE: do not rebuild the queue synchronously from within a context menu action.
            # We only adjust on-disk order (mtime swap) and then emit queueOrderChanged;
            # QueuePane will debounce refresh safely.
            try:
                from PySide6.QtCore import QTimer
                _defer = lambda fn: QTimer.singleShot(0, fn)
            except Exception:
                _defer = lambda fn: fn()

            act_up = QAction(self.style().standardIcon(QStyle.SP_ArrowUp), "Move up", self)
            act_top = QAction(self.style().standardIcon(QStyle.SP_MediaSkipBackward), "Move to top", self)
            act_down = QAction(self.style().standardIcon(QStyle.SP_ArrowDown), "Move down", self)
            act_bottom = QAction(self.style().standardIcon(QStyle.SP_MediaSkipForward), "Move to bottom", self)
            act_info = QAction(self.style().standardIcon(QStyle.SP_MessageBoxInformation), "Show info", self)
            act_del = QAction(self.style().standardIcon(QStyle.SP_TrashIcon), "Delete job", self)

            act_up.triggered.connect(lambda: _defer(self._pending_move_up))
            act_top.triggered.connect(lambda: _defer(self._pending_move_top))
            act_down.triggered.connect(lambda: _defer(self._pending_move_down))
            act_bottom.triggered.connect(lambda: _defer(self._pending_move_bottom))
            act_info.triggered.connect(lambda: _defer(self._view_json))
            act_del.triggered.connect(lambda: _defer(self._remove_record_only))

            menu.addAction(act_up)
            menu.addAction(act_top)
            menu.addSeparator()
            menu.addAction(act_down)
            menu.addAction(act_bottom)
            menu.addSeparator()
            menu.addAction(act_info)
            menu.addAction(act_del)
            self._add_phase3_actions(menu, status)

            host = self._find_queue_pane()
            try:
                if host is not None:
                    host._enter_context_menu()
            except Exception:
                pass
            try:
                menu.exec(event.globalPos())
            finally:
                try:
                    if host is not None:
                        host._exit_context_menu()
                except Exception:
                    pass
            return

# --- Default (done/failed/other) ---
        act_open = QAction(self.style().standardIcon(QStyle.SP_DirOpenIcon), "Open output folder", self)
        act_play = QAction(self.style().standardIcon(QStyle.SP_MediaPlay), "Play output media", self)
        act_del = QAction(self.style().standardIcon(QStyle.SP_TrashIcon), "Remove failed job (keep all media)" if status == "failed" else "Delete recorded output + remove from queue", self)
        act_view = QAction(self.style().standardIcon(QStyle.SP_FileIcon), "View job JSON", self)

        act_open.triggered.connect(self._open_folder)
        act_play.triggered.connect(self._play_output)
        act_del.triggered.connect(self._delete_job)
        act_view.triggered.connect(self._view_json)

        term = status in ("done", "failed")

        menu.addAction(act_open).setEnabled(term)
        menu.addAction(act_play).setEnabled(term)
        menu.addSeparator()
        menu.addAction(act_del).setEnabled(term)
        menu.addSeparator()
        menu.addAction(act_view).setEnabled(True)
        if term:
            act_record = menu.addAction("Remove from history (keep media)")
            act_record.triggered.connect(lambda: QTimer.singleShot(0, self._remove_record_only))
        if status == "failed":
            act_retry = menu.addAction("Retry job")
            act_retry.triggered.connect(lambda: QTimer.singleShot(0, self._retry_record))

        self._add_phase3_actions(menu, status)
        host = self._find_queue_pane()
        try:
            if host is not None:
                host._enter_context_menu()
        except Exception:
            pass
        try:
            menu.exec(event.globalPos())
        finally:
            try:
                if host is not None:
                    host._exit_context_menu()
            except Exception:
                pass
    def _add_phase3_actions(self, menu, status):
        from helpers.queue_system import can_duplicate_job, queue_prompt
        prompt = queue_prompt(self.data or {})
        if prompt:
            from PySide6.QtWidgets import QApplication
            menu.addAction('Copy prompt').triggered.connect(lambda: QApplication.clipboard().setText(prompt))
        if status in ('pending','done') and can_duplicate_job(self.data):
            menu.addSeparator()
            label = 'Run again (new output)' if status == 'done' else 'Duplicate job'
            menu.addAction(label).triggered.connect(lambda: self._duplicate_phase3(False))
            if can_duplicate_job(self.data, True):
                menu.addAction('Run with new seed' if status == 'done' else 'Duplicate with new seed').triggered.connect(lambda: self._duplicate_phase3(True))

    def _duplicate_phase3(self, new_seed):
        from helpers.queue_system import QueueSystem
        from PySide6.QtWidgets import QMessageBox
        try:
            path = Path(self.job_path)
            QueueSystem(path.parent.parent.parent).duplicate_job(path, new_seed)
            self._notify_queue_order_changed()
        except Exception as exc:
            QMessageBox.warning(self, 'Duplicate job', str(exc))

    # ---------- Queue operations (running/pending) ----------
    def _fallback_base_root(self) -> Path:
        try:
            here = Path(__file__).resolve()
            parent = here.parent
            if parent.name.lower() == "helpers":
                return parent.parent
            return parent
        except Exception:
            return Path('.').resolve()

    def _notify_queue_order_changed(self) -> None:
        """Notify the QueuePane that pending job ordering changed.

        IMPORTANT: Do not call parent .refresh() here (can crash Qt if invoked from context menu).
        QueuePane should connect to queueOrderChanged and debounce via request_refresh().
        """
        try:
            self.queueOrderChanged.emit()
        except Exception:
            pass


    def _jobs_dirs_safe(self):
        """Resolve jobs directories with a hard fallback."""
        try:
            from helpers.queue_adapter import jobs_dirs  # type: ignore
            return jobs_dirs()
        except Exception:
            base = self._fallback_base_root()
            d = {k: base / 'jobs' / k for k in ('pending','running','done','failed','stale')}
            for p in d.values():
                try:
                    p.mkdir(parents=True, exist_ok=True)
                except Exception:
                    pass
            return d

    def _move_job_to(self, target_status: str):
        try:
            target_status = str(target_status or '').lower().strip()
            if not target_status:
                return
            d = self._jobs_dirs_safe()
            dst_dir = d.get(target_status)
            if not dst_dir:
                return
            dst_dir = Path(dst_dir)
            dst_dir.mkdir(parents=True, exist_ok=True)

            src = Path(self.job_path)
            if not src.exists():
                return
            if target_status == "pending":
                from helpers.queue_system import request_planner_stop
                if request_planner_stop(src, "pending"):
                    return
            dst = dst_dir / src.name
            try:
                if dst.exists():
                    # Avoid collisions by renaming
                    dst = dst_dir / f"{src.stem}_{int(time.time())}.json"
            except Exception:
                pass

            if target_status == "stale":
                try:
                    txt = src.read_text(encoding="utf-8", errors="replace")
                    data = json.loads(txt) if txt.strip() else {}
                    if isinstance(data, dict):
                        data["status"] = "stale"
                        data["stale_recovered_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                        data["stale_reason"] = "moved-from-queue-ui"
                        src.write_text(json.dumps(data, indent=2), encoding="utf-8")
                except Exception:
                    pass
            shutil.move(str(src), str(dst))
            try:
                for side in (src.with_suffix(src.suffix + ".cancel"), src.with_suffix(".progress.json"), src.with_suffix(src.suffix + ".progress.json")):
                    if side.exists():
                        side.unlink()
            except Exception:
                pass
            self.job_path = Path(dst)
            self.status = target_status
            self.refresh()
        except Exception:
            pass

    def _cancel_job(self):
        """Best-effort cancel: write a cancel marker and set JSON flag."""
        try:
            jp = Path(self.job_path)
            if not jp.exists():
                return
            # marker file pattern: <job>.cancel
            try:
                marker = jp.with_suffix(jp.suffix + ".cancel")
                marker.write_text("cancel", encoding="utf-8")
            except Exception:
                pass

            # Update JSON flag
            try:
                txt = jp.read_text(encoding="utf-8")
                data = json.loads(txt) if txt else {}
                if data.get("type") in ("planner_generate", "planner", "planner_pipeline"):
                    return
                data["cancel_requested"] = True
                jp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            except Exception:
                pass
        except Exception:
            pass

    # ----- Pending reordering -----
    def _pending_jobs_sorted(self):
        try:
            d = self._jobs_dirs_safe()
            pdir = Path(d.get("pending"))
            items = [p for p in pdir.glob("*.json") if p.is_file()]
            # Oldest first (natural FIFO). Secondary key for stability.
            items.sort(key=lambda p: (
                p.stat().st_mtime if p.exists() else 0.0,
                p.name
            ))
            return items
        except Exception:
            return []

    def _pending_index_of(self, items: list[Path], cur: Path) -> int:
        if not items:
            return -1
        try:
            cur_res = cur.resolve()
        except Exception:
            cur_res = cur

        for i, p in enumerate(items):
            if p == cur or p == cur_res:
                return i

        # Fallback: match by filename
        for i, p in enumerate(items):
            if p.name == cur.name:
                return i

        return -1

    def _set_mtime(self, p: Path, ts: float):
        try:
            os.utime(str(p), (ts, ts))
        except Exception:
            pass

    def _pending_swap_with(self, offset: int):
        try:
            items = self._pending_jobs_sorted()
            cur = Path(self.job_path)
            i = self._pending_index_of(items, cur)
            if i < 0:
                return

            j = i + int(offset)
            if j < 0 or j >= len(items):
                return

            a = items[i]
            b = items[j]

            ta = a.stat().st_mtime if a.exists() else time.time()
            tb = b.stat().st_mtime if b.exists() else time.time()

            # Swap timestamps to reorder
            self._set_mtime(a, tb)
            self._set_mtime(b, ta)

            self._notify_queue_order_changed()
        except Exception:
            pass

    def _pending_move_up(self):
        self._pending_swap_with(-1)

    def _pending_move_down(self):
        self._pending_swap_with(+1)

    def _pending_move_top(self):
        try:
            items = self._pending_jobs_sorted()
            cur = Path(self.job_path)
            i = self._pending_index_of(items, cur)
            if i < 0 or not items:
                return

            first = items[0]
            first_ts = first.stat().st_mtime if first.exists() else time.time()
            # Push current slightly before the first item
            self._set_mtime(cur, first_ts - 10.0)

            self._notify_queue_order_changed()
        except Exception:
            pass

    def _pending_move_bottom(self):
        try:
            items = self._pending_jobs_sorted()
            cur = Path(self.job_path)
            i = self._pending_index_of(items, cur)
            if i < 0 or not items:
                return

            last = items[-1]
            last_ts = last.stat().st_mtime if last.exists() else time.time()
            # Push current slightly after the last item
            self._set_mtime(cur, last_ts + 10.0)

            self._notify_queue_order_changed()
        except Exception:
            pass

    def _load_json_safely(self) -> None:
        if self._monitor is not None:
            row = self._monitor.snapshot.get(self.status, {}).get(self.job_path)
            if row is not None and row[1] is not None:
                if not self._snapshot_row or row[1] is not self._snapshot_row[1] or not self.data:
                    import copy
                    self.data = copy.deepcopy(row[1])
                self._snapshot_row = row
            elif self._snapshot_row is not None and not self.data:
                import copy
                self.data = copy.deepcopy(self._snapshot_row[1] or {})
            return
        try:
            txt = Path(self.job_path).read_text(encoding="utf-8")
            self.data = json.loads(txt)
        except Exception:
            self.data = {}

    def _status_from_fs(self) -> str:
        try:
            return self.job_path.parent.name.lower()
        except Exception:
            return self.status

    def _shorten_basename(self, name: str, max_chars: int = 42) -> str:
        """Return a shortened file name keeping the extension, using middle ellipsis."""
        try:
            if not name:
                return ""
            if len(name) <= max_chars:
                return name
            p = Path(name)
            stem = p.stem
            ext = p.suffix or ""
            avail = max(3, max_chars - len(ext) - 3)
            left = max(1, avail // 2)
            right = max(1, avail - left)
            if len(stem) > avail:
                stem = f"{stem[:left]}...{stem[-right:]}"
            return f"{stem}{ext}"
        except Exception:
            if len(name) <= max_chars:
                return name
            half = max_chars // 2
            return name[:half] + "..." + name[-(max_chars - half - 3):]

    def _shorten_finished_display(self, name: str, limit: int = 16, space_before_ext: bool = True) -> str:
        """
        Finished-row name style: first `limit` chars of the stem, then '...' and the extension.
        Example: 'a_very_long_photo_name.jpg' -> 'a_very_long_ph... .jpg'
        """
        try:
            if not name:
                return ""
            p = Path(name)
            stem, ext = p.stem, p.suffix or ""
            if len(stem) <= limit:
                return stem + ext
            sep = " " if space_before_ext else ""
            return f"{stem[:limit]}...{sep}{ext}"
        except Exception:
            # naive fallback
            dot = name.rfind(".")
            if dot > 0:
                stem = name[:dot]; ext = name[dot:]
            else:
                stem, ext = name, ""
            sep = " " if space_before_ext else ""
            if len(stem) <= limit:
                return stem + ext
            return stem[:limit] + "..." + sep + ext


    def _thumbs_dir(self) -> Path:
        # Root: ./output/last results/queue
        try:
            return Path.cwd() / "output" / "last results" / "queue"
        except Exception:
            return Path("output") / "last results" / "queue"

    def _find_thumbnail_for_job(self) -> Optional[Path]:
        # Prefer explicit thumbnail path in job data if present
        d = self.data or {}
        args = d.get("args") if isinstance(d.get("args"), dict) else {}
        thumb = d.get("thumbnail") or args.get("thumbnail")
        if thumb:
            p = Path(str(thumb)).expanduser()
            if p.exists():
                return p

        # Derive from output stem
        stem = None
        try:
            outp = self._resolve_output_file()
            stem = outp.stem if outp else None
        except Exception:
            stem = None

        td = self._thumbs_dir()
        if not stem or not td.exists():
            return None

        try:
            candidates = []
            for ext in (".png", ".jpg", ".jpeg", ".webp"):
                candidates.extend(td.glob(stem + "*" + ext))
            if not candidates:
                return None
            # pick most recent
            best = max(candidates, key=lambda p: p.stat().st_mtime)
            return best
        except Exception:
            return None

    
    
    
    def _find_source_thumbnail_for_job(self) -> Optional[Path]:
        # Source (input-based) thumbnail for this job.
        # Priority:
        #   1) explicit fields in job/args: source_thumbnail/src_thumbnail/input_thumbnail/source_thumb/thumb_input
        #   2) derive from INPUT file stem and search thumbs dir
        d = self.data or {}
        args = d.get("args") if isinstance(d.get("args"), dict) else {}

        # 1) explicit keys
        for key in ("source_thumbnail","src_thumbnail","input_thumbnail","source_thumb","thumb_input"):
            try:
                val = d.get(key) or (args.get(key) if isinstance(args, dict) else None)
                if val:
                    pth = Path(str(val)).expanduser()
                    if pth.exists():
                        return pth
            except Exception:
                pass

        # 2) derive from INPUT stem
        stem = None
        try:
            inp = self._resolve_input_file()
            stem = inp.stem if inp else None
        except Exception:
            stem = None
        if not stem:
            return None
        td = self._thumbs_dir()
        try:
            candidates = []
            for ext in (".png", ".jpg", ".jpeg", ".webp"):
                candidates.extend(td.glob(stem + "*" + ext))
            if not candidates:
                return None
            best = max(candidates, key=lambda p: p.stat().st_mtime)
            return best
        except Exception:
            return None



    def _job_category(self) -> str:
        """Return a coarse job category for icon rendering (never raises)."""
        try:
            d = self.data or {}
        except Exception:
            d = {}
        try:
            jt = str(d.get("job_type") or d.get("type") or "").lower()
        except Exception:
            jt = ""
        try:
            args = d.get("args") if isinstance(d.get("args"), dict) else {}
        except Exception:
            args = {}
        engine = str(args.get("engine") or d.get("engine") or "").lower()
        model = str(
            args.get("model")
            or args.get("model_name")
            or d.get("model")
            or d.get("model_name")
            or ""
        ).lower()
        label = str(args.get("label") or d.get("label") or "").lower()

        # Specific tools first
        if "rife" in jt:
            return "rife"
        if "wan22" in jt or "wan 2.2" in label or "wan2.2" in label:
            return "wan"
        if jt.startswith("ace_") or "ace" in jt or "ace" in label:
            return "ace"
        if jt.startswith("upscale_") or "upscale" in jt:
            return "upscale"

        # Txt2img family → SDXL vs Z-image
        if jt.startswith("txt2img"):
            if (
                engine == "zimage"
                or "zimage" in engine
                or "z-image" in engine
                or "zimage" in model
                or "z-image" in model
            ):
                return "zimage"
            return "sdxl"

        # Fallback by engine hints
        if "zimage" in engine or "z-image" in engine:
            return "zimage"
        if "rife" in engine:
            return "rife"
        if "wan" in engine:
            return "wan"
        if "ace" in engine:
            return "ace"
        if "upscale" in engine:
            return "upscale"

        return "other"

    def _make_status_icon_pixmap(self, w: int, h: int, status: str):
        """Lightweight colored icon for pending/running jobs."""
        from PySide6.QtGui import QPainter, QPainterPath, QPen, QColor, QPixmap
        from PySide6.QtCore import Qt

        try:
            w = int(w or 0)
            h = int(h or 0)
        except Exception:
            w = h = 32
        if w <= 0 or h <= 0:
            w = h = 32

        cat = self._job_category()

        pm = QPixmap(w, h)
        try:
            pm.fill(Qt.transparent)
        except Exception:
            return pm

        p = QPainter(pm)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        except Exception:
            try:
                p.setRenderHint(QPainter.Antialiasing, True)
            except Exception:
                pass

        # Base colors per tool/model
        if cat == "sdxl":
            base = QColor("#8b5cf6")  # violet
        elif cat == "zimage":
            base = QColor("#f59e0b")  # orange
        elif cat == "rife":
            base = QColor("#22c55e")  # green lightning
        elif cat == "ace":
            base = QColor("#6abfd4")  # Ace/audio blue
        elif cat == "wan":
            base = QColor("#ef4444")  # WAN red
        elif cat == "upscale":
            base = QColor("#3b82f6")  # Upscale blue
        else:
            base = QColor("#facc15")  # Other tools: yellow

        # Rounded background
        try:
            p.setPen(Qt.NoPen)
            p.setBrush(base)
            r = float(min(w, h))
            margin = max(2.0, r / 8.0)
            rect = pm.rect().adjusted(int(margin), int(margin), int(-margin), int(-margin))
            p.drawRoundedRect(rect, 6.0, 6.0)
        except Exception:
            pass

        # Foreground glyph color
        fg = QColor(255, 255, 255)
        try:
            pen = QPen(fg, max(2, int(min(w, h) / 10)))
            p.setPen(pen)
        except Exception:
            pass

        try:
            rect = pm.rect().adjusted(int(w * 0.2), int(h * 0.2), int(-w * 0.2), int(-h * 0.2))
            cx, cy = rect.center().x(), rect.center().y()
            rw, rh = rect.width(), rect.height()
        except Exception:
            rect = pm.rect()
            cx = rect.center().x()
            cy = rect.center().y()
            rw = rect.width()
            rh = rect.height()

        # Simple glyphs per category
        try:
            path = QPainterPath()
            if cat == "rife":
                # Lightning bolt
                path.moveTo(rect.left() + rw * 0.35, rect.top() + rh * 0.15)
                path.lineTo(rect.left() + rw * 0.6, rect.top() + rh * 0.45)
                path.lineTo(rect.left() + rw * 0.45, rect.top() + rh * 0.45)
                path.lineTo(rect.left() + rw * 0.7, rect.bottom() - rh * 0.15)
                path.closeSubpath()
                p.fillPath(path, fg)
            elif cat == "ace":
                # Three waveform bars
                for i, height in enumerate((0.4, 0.8, 0.6)):
                    x = rect.left() + rw * (0.25 + 0.25 * i)
                    top = cy - rh * height * 0.5
                    bottom = cy + rh * height * 0.5
                    p.drawLine(int(x), int(top), int(x), int(bottom))
            elif cat == "wan":
                # Film strip: inner rect + perforations
                inner = rect.adjusted(int(rw * 0.18), int(rh * 0.18), int(-rw * 0.18), int(-rh * 0.18))
                p.drawRect(inner)
                dots = 3
                step = inner.width() / float(dots + 1)
                for row in (inner.top() + rh * 0.08, inner.bottom() - rh * 0.08):
                    for i in range(dots):
                        x = inner.left() + step * (i + 1)
                        p.drawPoint(int(x), int(row))
            elif cat == "upscale":
                # Diagonal arrow up-right
                path.moveTo(rect.left() + rw * 0.25, rect.bottom() - rh * 0.25)
                path.lineTo(rect.right() - rw * 0.25, rect.top() + rh * 0.25)
                path.lineTo(rect.right() - rw * 0.45, rect.top() + rh * 0.25)
                path.lineTo(rect.right() - rw * 0.25, rect.top() + rh * 0.45)
                path.closeSubpath()
                p.fillPath(path, fg)
            else:
                # SDXL / Z-image / other: simple play or tool-ish glyph
                if cat in ("sdxl", "zimage"):
                    path.moveTo(rect.left() + rw * 0.3, cy - rh * 0.28)
                    path.lineTo(rect.right() - rw * 0.25, cy)
                    path.lineTo(rect.left() + rw * 0.3, cy + rh * 0.28)
                    path.closeSubpath()
                    p.fillPath(path, fg)
                else:
                    # "Tool": horizontal bar
                    path.moveTo(rect.left() + rw * 0.25, cy)
                    path.lineTo(rect.right() - rw * 0.25, cy)
                    p.drawPath(path)
        except Exception:
            pass

        try:
            p.end()
        except Exception:
            pass
        return pm
    def _set_thumbnail(self) -> None:
        """Render a thumbnail for this row.")"""
        try:
            w, h = self.thumb.width(), self.thumb.height()
            status = (self._status_from_fs() or self.status).lower()
            # Lightweight icons for pending/running to avoid heavy previews
            if status in ("running", "pending", "queued"):
                try:
                    pm = self._make_status_icon_pixmap(w, h, status)
                except Exception:
                    pm = None
                if pm is not None:
                    try:
                        self.thumb.setPixmap(pm)
                    except Exception:
                        pass
                return

            # Critical performance guard: finished/failed rows are not live.
            # Do not resolve output media just to create thumbnails, and never spawn ffmpeg
            # from queue rows. Video thumbnails here can fight the main video player.
            if FINISHED_ROWS_USE_STATIC_ICON and status in ("done", "failed"):
                try:
                    pm = self._make_status_icon_pixmap(w, h, status)
                except Exception:
                    pm = None
                if pm is not None:
                    try:
                        self.thumb.setPixmap(pm)
                    except Exception:
                        pass
                return


            def _show_from_path(path: Path, is_input: bool = False) -> bool:
                try:
                    if not path or not path.exists():
                        return False
                    suf = path.suffix.lower()
                    if suf in VIDEO_EXTS:
                        thumbs = self._thumbs_dir()
                        suffix = "_preview_input" if is_input else "_preview"
                        prev = _ensure_video_preview(path, thumbs, 256, suffix)
                        if prev and prev.exists():
                            mt = prev.stat().st_mtime
                            pm = _cached_scaled_rounded_pixmap(str(prev), w, h, mt, 8)
                            if not pm.isNull():
                                self.thumb.setPixmap(pm)
                                self.thumb.setToolTip(str(prev))
                                return True
                        return False
                    if suf in (".png",".jpg",".jpeg",".webp",".bmp",".gif",".tif",".tiff"):
                        mt = path.stat().st_mtime
                        pm = _cached_scaled_rounded_pixmap(str(path), w, h, mt, 8)
                        if not pm.isNull():
                            self.thumb.setPixmap(pm)
                            self.thumb.setToolTip(str(path))
                            return True
                except Exception:
                    return False
                return False

            if status in ("running","queued","pending"):
                # 1) Prefer source (input-based) job thumbnail
                try:
                    sp = self._find_source_thumbnail_for_job()
                    if sp and sp.exists():
                        mt = sp.stat().st_mtime
                        pm = _cached_scaled_rounded_pixmap(str(sp), w, h, mt, 8)
                        if not pm.isNull():
                            self.thumb.setPixmap(pm)
                            self.thumb.setToolTip(str(sp))
                            return
                except Exception:
                    pass

                # 2) Next, any explicit/derived generic thumbnail
                try:
                    pth = self._find_thumbnail_for_job()
                    if pth and pth.exists():
                        mt = pth.stat().st_mtime
                        pm = _cached_scaled_rounded_pixmap(str(pth), w, h, mt, 8)
                        if not pm.isNull():
                            self.thumb.setPixmap(pm)
                            self.thumb.setToolTip(str(pth))
                            return
                except Exception:
                    pass

                # 3) Then, show preview directly from INPUT
                inp = self._resolve_input_file()
                if _show_from_path(inp, is_input=True):
                    return

                # 4) Fallback to OUTPUT if preview already exists
                outp = self._resolve_output_file()
                if _show_from_path(outp, is_input=False):
                    return

            else:
                # Finished/failed
                outp = self._resolve_output_file()
                if _show_from_path(outp, is_input=False):
                    return
                # Fallbacks
                try:
                    pth = self._find_thumbnail_for_job()
                    if pth and pth.exists():
                        mt = pth.stat().st_mtime
                        pm = _cached_scaled_rounded_pixmap(str(pth), w, h, mt, 8)
                        if not pm.isNull():
                            self.thumb.setPixmap(pm)
                            self.thumb.setToolTip(str(pth))
                            return
                except Exception:
                    pass
                inp = self._resolve_input_file()
                if _show_from_path(inp, is_input=True):
                    return

            # Final fallback: clear
            self.thumb.clear()
        except Exception:
            try:
                self.thumb.clear()
            except Exception:
                pass

    def _title_text(self) -> str:
        d = self.data or {}
        status = (self._status_from_fs() or self.status).lower()

        raw_args = d.get("args")
        args = raw_args if isinstance(raw_args, dict) else {}

        # When finished: first line shows OUTPUT filename + model
        if status in ("done",):
            try:
                outp = self._resolve_output_file()
            except Exception:
                outp = None
            out_name = self._shorten_finished_display(outp.name, 16, True) if outp else None

            model = d.get("model") or d.get("model_name") or args.get("model") or args.get("ai_model")
            if out_name and model:
                return f"{out_name}  |  {model}"
            if out_name:
                return str(out_name)

        # Fallback for running/pending/failed
        title = d.get("title")
        if not title:
            # Prefer explicit label fields
            title = args.get("label") or d.get("label")

        # Heuristic: tools_ffmpeg job running HunyuanVideo CLI
        if not title:
            try:
                cmd = args.get("ffmpeg_cmd") or args.get("cmd")
                if isinstance(cmd, (list, tuple)):
                    joined = " ".join([str(x) for x in cmd]).lower()
                else:
                    joined = str(cmd or "").lower()
                if "hunyuan15" in joined or "hunyuanvideo" in joined:
                    title = "HunyuanVideo 1.5"
            except Exception:
                pass

        # Back-compat: some legacy tools jobs stored a human label in "input"
        if not title:
            try:
                inp = d.get("input")
                if isinstance(inp, str) and inp.strip():
                    title = inp.strip()
            except Exception:
                pass

        if not title:
            title = self.job_path.stem
        return str(title)

    def _subtitle_text(self) -> str:
        d = self.data or {}
        args = d.get("args") if isinstance(d.get("args"), dict) else {}
        status = (self._status_from_fs() or self.status).lower()
        parts = []
        # Read only the existing job snapshot; never probe media or logs here.
        cmd = args.get("cmd") or args.get("ffmpeg_cmd")
        flags = {}
        if isinstance(cmd, (list, tuple)):
            for i, token in enumerate(cmd):
                if not isinstance(token, str) or not token.startswith("--"):
                    continue
                key, sep, value = token.partition("=")
                key = key[2:].replace("-", "_")
                if key in ("width", "height", "frames", "num_frames", "num_output_frames", "frame_count", "resolution", "fps", "steps", "sampler"):
                    flags[key] = value if sep else (cmd[i + 1] if i + 1 < len(cmd) else None)
        def positive(*keys):
            for source in (args, d, flags):
                for key in keys:
                    try:
                        value = source.get(key)
                        if isinstance(value, bool):
                            continue
                        n = float(value)
                        if 0 < n < 1e9:
                            return n
                    except (TypeError, ValueError, OverflowError):
                        pass
            return None

        wait_msg = str(d.get("waiting_reason") or "").strip()
        if wait_msg:
            parts.append(wait_msg)
        res = self._extract_resolution(d, {**flags, **{k: v for k, v in args.items() if v is not None and v != ""}})
        if res:
            parts.append(res)
        frames = positive("frames", "num_frames", "num_output_frames", "frame_count", "total_frames", "nb_frames")
        if frames:
            parts.append(f"{int(frames)} frames")
        elif positive("frames_est"):
            parts.append(f"~{int(positive('frames_est'))} frames")
        fps = positive("fps", "output_fps")
        if fps:
            parts.append(f"{fps:g} fps")
            if frames:
                parts.append(f"{frames / fps:.2f} s clip")
        steps = positive("steps", "num_inference_steps")
        if steps:
            parts.append(f"{int(steps)} steps")
        if args.get("native_tela"):
            parts.append("Tela")
        sampler = args.get("sampler") or flags.get("sampler")
        if isinstance(sampler, str) and sampler.strip() and not sampler.startswith("--"):
            parts.append(sampler.strip())
        model = d.get("model") or d.get("model_name") or args.get("model") or args.get("ai_model") or args.get("model_label") or args.get("model_path")
        if not model and str(args.get("engine") or d.get("backend") or d.get("engine") or "").lower() == "zimage":
            model = "Z-Image-Turbo"
        if model:
            parts.append(str(model).replace("\\", "/").rsplit("/", 1)[-1])
        if status == "done":
            try:
                render_seconds = float(d.get("duration_sec") or 0)
                if frames and render_seconds > 0:
                    parts.append(f"{frames / render_seconds:.2f} frames/s render")
            except (TypeError, ValueError, OverflowError):
                pass
        else:
            src = d.get("input") or args.get("infile") or args.get("input")
            if src:
                base = str(src).replace("\\", "/").rsplit("/", 1)[-1]
                # Internal prompt markers are not useful source filenames.
                if not base.startswith(".minimax_h3_job_"):
                    parts.append(self._shorten_basename(base))
        return "  |  ".join(parts)

    def _time_text(self) -> str:
        """Return a dedicated timing line (started / done / duration)."""
        d = self.data or {}
        status = (self._status_from_fs() or self.status).lower()

        started = d.get("started_at")
        finished = d.get("finished_at")
        elapsed_sec = d.get("duration_sec") or self._compute_elapsed(d)

        frag = []
        try:
            if started:
                frag.append(f"Started {self._fmt_clock(started)}")
        except Exception:
            pass

        if status == "running":
            try:
                if elapsed_sec is not None:
                    frag.append(f"Elapsed {self._fmt_dur(elapsed_sec)}")
            except Exception:
                pass
        elif status in ("done", "failed"):
            try:
                if finished:
                    frag.append(f"Done {self._fmt_clock(finished)}" if status == "done" else f"Finished {self._fmt_clock(finished)}")
            except Exception:
                pass
            try:
                if elapsed_sec is not None:
                    frag.append(f"Duration {self._fmt_dur(elapsed_sec)}")
            except Exception:
                pass

        elif status in ("queued", "pending"):
            # Some jobs use started_at as "queued time"
            try:
                if started:
                    frag = [f"Queued since {self._fmt_clock(started)}"]
            except Exception:
                pass

        if status == 'running':
            stage = str(d.get('stage') or '')
            if stage.startswith('Tela:'):
                frag.append(stage)
        return " • ".join([x for x in frag if x])

    def _compute_elapsed(self, d: dict) -> Optional[int]:
        try:
            started = self._as_epoch(d.get("started_at"))
            finished = self._as_epoch(d.get("finished_at"))
            if started and finished:
                return max(0, int(finished - started))
            if started and (self._status_from_fs() or self.status).lower() == "running":
                return max(0, int(self._now_epoch() - started))
        except Exception:
            pass
        return None

    def _as_epoch(self, v: Union[str, float, int, None]) -> Optional[float]:
        if v is None:
            return None
        try:
            return float(v)
        except Exception:
            pass
        try:
            import datetime as _dt
            try:
                return _dt.datetime.fromisoformat(str(v)).timestamp()
            except Exception:
                return _dt.datetime.strptime(str(v), "%Y-%m-%d %H:%M:%S").timestamp()
        except Exception:
            return None

    def _now_epoch(self) -> float:
        import time as _t
        return _t.time()

    def _fmt_clock(self, v: Union[str, float, int]) -> str:
        ts = self._as_epoch(v)
        if ts is None:
            return str(v)
        from datetime import datetime
        dt = datetime.fromtimestamp(ts)
        return dt.strftime("%H:%M:%S")

    def _fmt_dur(self, seconds: Union[int, float]) -> str:
        try:
            s = int(seconds)
            h, rem = divmod(s, 3600)
            m, s = divmod(rem, 60)
            if h:
                return f"{h:d}:{m:02d}:{s:02d}"
            return f"{m:d}:{s:02d}"
        except Exception:
            return str(seconds)

    def _extract_resolution(self, d: dict, args: dict) -> Optional[str]:
        import re
        def pair(w, h):
            try:
                w, h = int(w), int(h)
                if 0 < w <= 65536 and 0 < h <= 65536:
                    return f"{w}×{h}"
            except (TypeError, ValueError, OverflowError):
                pass
            return None
        for source in (args, d):
            res = source.get("resolution")
            if isinstance(res, dict):
                value = pair(res.get("width", res.get("w")), res.get("height", res.get("h")))
            elif isinstance(res, (list, tuple)) and len(res) == 2:
                value = pair(*res)
            elif isinstance(res, str):
                match = re.fullmatch(r"\s*(\d+)\s*[xX×*,]\s*(\d+)\s*", res)
                value = pair(*match.groups()) if match else None
                if not value and re.fullmatch(r"\d{3,4}[pP]", res.strip()):
                    value = res.strip()
            else:
                value = None
            if value:
                return value
            for wk, hk in (("out_w", "out_h"), ("output_width", "output_height"), ("width", "height"), ("w", "h"), ("in_w", "in_h"), ("src_w", "src_h")):
                value = pair(source.get(wk), source.get(hk))
                if value:
                    return value
        scale = args.get("scale") or d.get("scale")
        return f"scale x{scale}" if scale else None

    def _status_color(self, status: str) -> str:
        s = (status or "").lower()
        if s == "running":
            return "#2f80ed"
        if s == "done":
            return "#27ae60"
        if s == "failed":
            return "#e74c3c"
        if s in ("queued", "pending"):
            return "#f2c94c"
        return "rgba(0,0,0,25%)"

    def _apply_status_style(self) -> None:
        status = self._status_from_fs() or self.status
        color = self._status_color(status)
        self.status_strip.setStyleSheet(f"background: {color};")

    def _hypir_video_frame_progress(self):
        if self._monitor is not None:
            row = self._snapshot_row
            return row[5][0] if row and len(row) > 5 else None
        # No filesystem polling from standalone cards either.
        return None

    def _seedvr2_video_frame_progress(self):
        if self._monitor is not None:
            row = self._snapshot_row
            return row[5][1] if row and len(row) > 5 else None
        return None

    def _real_progress_eta(self, done: int, total: int) -> str:
        """Estimate remaining time from recent *real frame* progress only.

        Samples begin when completed frames are observable, so extraction,
        model loading and warm-up do not get counted as per-frame processing.
        A rolling window also lets the estimate adapt if throughput changes.
        """
        try:
            if done <= 0 or total <= done:
                if total > 0 and done >= total:
                    return ""
                return ""
            now = time.time()
            samples = getattr(self, "_real_progress_samples", None)
            if not isinstance(samples, list):
                samples = []
            # Reset if this is a new/restarted job or progress moved backwards.
            if samples and done < samples[-1][1]:
                samples = []
            if not samples or done != samples[-1][1]:
                samples.append((now, int(done)))
            # Keep up to ~2 minutes, but preserve enough frame delta for a stable ETA.
            cutoff = now - 120.0
            while len(samples) > 2 and samples[1][0] < cutoff:
                samples.pop(0)
            self._real_progress_samples = samples
            if len(samples) < 2:
                return ""
            first_t, first_d = samples[0]
            last_t, last_d = samples[-1]
            dt = float(last_t - first_t)
            dd = int(last_d - first_d)
            # Avoid displaying wild estimates from only a moment of data.
            if dt < 8.0 or dd <= 0:
                return ""
            rate = float(dd) / dt
            if rate <= 0:
                return ""
            remain = max(0.0, float(total - done) / rate)
            if remain <= 0:
                return ""
            return f" • ETA ~{self._fmt_dur(remain)}"
        except Exception:
            return ""

    def _update_progressbar(self) -> None:
        status = self._status_from_fs() or self.status
        d = self.data or {}

        # HYPIR video has nested per-tile progress bars. Never use those as the
        # Queue card's overall percentage; use completed video frames instead.
        hypir_frames = self._hypir_video_frame_progress() if status == "running" else None
        if hypir_frames is not None:
            done, total = hypir_frames
            if total > 0:
                pct = max(0.0, min(99.0, (float(done) * 100.0) / float(total)))
                eta = self._real_progress_eta(done, total)
                self.bar.setRange(0, 100)
                self.bar.setValue(int(pct))
                self.bar.setTextVisible(True)
                self.bar.setFormat(f"{done}/{total}  ({pct:.1f}%){eta}")
            else:
                # FFmpeg is still extracting the source frame sequence.  An
                # indeterminate bar is more truthful than the nested tqdm 99%.
                self.bar.setRange(0, 0)
                self.bar.setTextVisible(True)
                self.bar.setFormat("Preparing frames...")
            return

        # SeedVR2 also has nested phase progress bars that repeatedly reach
        # 100%.  The runner sidecar reports whole-video completed frames.
        seed_frames = self._seedvr2_video_frame_progress() if status == "running" else None
        if seed_frames is not None:
            done, total = seed_frames
            if total > 0:
                pct = max(0.0, min(99.0, (float(done) * 100.0) / float(total)))
                eta = self._real_progress_eta(done, total)
                self.bar.setRange(0, 100)
                self.bar.setValue(int(pct))
                self.bar.setTextVisible(True)
                self.bar.setFormat(f"{done}/{total}  ({pct:.1f}%){eta}")
            else:
                self.bar.setRange(0, 0)
                self.bar.setTextVisible(True)
                self.bar.setFormat("Preparing SeedVR2...")
            return

        # Generic progress for all non-HYPIR/SeedVR2 jobs.
        metrics = d.get("metrics") if isinstance(d.get("metrics"), dict) else {}
        pct = next((v for v in (d.get("pct"), d.get("progress"), d.get("percent"),
                                metrics.get("progress")) if v is not None), None)
        try:
            if pct is not None:
                pct = float(pct)
        except Exception:
            pct = None

        if status == "running":
            if isinstance(pct, (int, float)) and 0.0 <= pct <= 100.0:
                self.bar.setRange(0, 100)
                self.bar.setValue(int(pct))
                self.bar.setTextVisible(True)
                # Generic percentages may be synthetic; only display an explicit
                # backend-reported tqdm remaining time, not elapsed/pct guesses.
                import re
                msg = str(d.get('progress_text') or '')
                m = re.search(r'(\d{1,3})%\|[^\n]*?\[\s*\d+(?::\d+){1,2}\s*<\s*(\d+(?::\d+){1,2})\s*,', msg)
                self.bar.setFormat('%p%' + (' • stage ETA ~' + m.group(2) if m and int(m.group(1)) == int(pct) and pct < 100 else ''))
            else:
                self.bar.setRange(0, 0)
                self.bar.setTextVisible(False)
        elif status == "done":
            self.bar.setRange(0, 100)
            self.bar.setValue(100)
            self.bar.setTextVisible(True)
            self.bar.setFormat("100%")
        elif status == "failed":
            self.bar.setRange(0, 100)
            self.bar.setValue(100)
            self.bar.setTextVisible(True)
            self.bar.setFormat("Failed")
        else:
            self.bar.setRange(0, 100)
            self.bar.setValue(0)
            self.bar.setTextVisible(False)

    def _update_button_visibility(self) -> None:
        status = (self._status_from_fs() or self.status).lower()
        term = status in ("done", "failed")
        self.btn_open.setVisible(term)
        self.btn_play.setVisible(term)
        self.btn_del.setVisible(term)
        self.btn_del.setToolTip("Remove failed job (keep all media)" if status == "failed" else "Delete recorded output and remove from queue")

    # ---------- Internal player helpers ----------
    def _set_current_path_if_any(self, scope, path_str: str) -> None:
        try:
            for attr in ("current_path", "current_video"):
                if hasattr(scope, attr):
                    try:
                        setattr(scope, attr, Path(path_str))
                    except Exception:
                        pass
        except Exception:
            pass

    def _try_internal_player(self, path_str: str) -> bool:
        """
        Try to play via app's internal player, similar to the RIFE tab:
        prefer <main>.video.open(path) if available; otherwise look for video/player on parent/window.
        Returns True if handled.
        """
        try:
            hosts = [self, self.parent(), self.window()]
            for h in hosts:
                if not h:
                    continue
                # direct attributes on host
                for attr in ("video", "player"):
                    v = getattr(h, attr, None)
                    if v is not None and hasattr(v, "open"):
                        try:
                            v.open(path_str)
                            self._set_current_path_if_any(h, path_str)
                            return True
                        except Exception:
                            pass
                # look for a 'main' object on the host
                m = getattr(h, "main", None)
                if m is not None:
                    for attr in ("video", "player"):
                        v = getattr(m, attr, None)
                        if v is not None and hasattr(v, "open"):
                            try:
                                v.open(path_str)
                                self._set_current_path_if_any(m, path_str)
                                return True
                            except Exception:
                                pass
        except Exception:
            pass
        return False

    # ---------- Actions ----------
    def _open_folder(self) -> None:
        d = self.data or {}
        args = d.get("args") if isinstance(d.get("args"), dict) else {}
        path = args.get("outfile") or d.get("out_dir")
        if path:
            p = Path(path).expanduser()
            folder = p if p.is_dir() else p.parent
            if folder.exists():
                # Prefer internal handler if connected
                try:
                    if self.receivers(self.openRequested) > 0:
                        self.openRequested.emit(str(folder))
                        return
                except Exception:
                    pass
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    
    
    
    def _resolve_input_file(self) -> Optional[Path]:
        d = self.data or {}
        args = d.get("args") if isinstance(d.get("args"), dict) else {}
        try:
            src = d.get("input") or args.get("infile") or args.get("input") or args.get("source") or d.get("source")
            if src:
                p = Path(str(src)).expanduser()
                if p.exists() and p.is_file():
                    return p
        except Exception:
            pass
        # Try a few common alt keys
        for k in ("file","path","src","media","input_path","in_path","source_path","filepath","filename"):
            try:
                v = (args.get(k) if isinstance(args, dict) else None) or d.get(k)
                if v:
                    p = Path(str(v)).expanduser()
                    if p.exists() and p.is_file():
                        return p
            except Exception:
                pass
        return None

    @measure("row_output_resolution")
    def _resolve_output_file(self, *, allow_discovery=False) -> Optional[Path]:
        if self._monitor is not None and self.status in ('done', 'failed'):
            self._load_json_safely()
            cached = self._snapshot_row[2] if self._snapshot_row else None
            if not allow_discovery or (cached and cached.is_file()):
                return cached
            # Explicit user actions can recover media moved since the snapshot.
            return resolve_job_output(self.data, self.job_path)
        st = None
        try:
            st = self.job_path.stat().st_mtime_ns
        except OSError:
            pass
        terminal = (self._status_from_fs() or self.status or "").lower() in ("done", "failed")
        if terminal and st is not None and self._resolved_output_stamp == st:
            cached = self._resolved_output_cache
            if cached and Path(cached).is_file():
                return Path(cached)
        result = resolve_job_output(self.data, self.job_path)
        if terminal:
            self._resolved_output_cache = str(result) if result else None
            self._resolved_output_stamp = st
        return result

    def _play_output(self) -> None:
            try:
                p = self._resolve_output_file(allow_discovery=True)
                if p and p.exists():
                    path_str = str(p)
                    # 1) Try internal player like RIFE tab (main.video.open / *.player.open)
                    if self._try_internal_player(path_str):
                        return
                    # 2) If signal is connected, let app handle it
                    try:
                        if self.receivers(self.playRequested) > 0:
                            self.playRequested.emit(path_str)
                            return
                    except Exception:
                        pass
                    # 3) Fallback to OS default player
                    QDesktopServices.openUrl(QUrl.fromLocalFile(path_str))
            except Exception:
                pass
    
    def _view_json(self) -> None:
        try:
            if self.job_path and Path(self.job_path).exists():
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.job_path)))
        except Exception:
            pass

    def _remove_record_only(self):
        path = Path(self.job_path)
        if path.parent.name not in ("pending", "done", "failed"):
            return
        try:
            path.unlink()
        except OSError:
            return
        self._notify_queue_order_changed()

    def _retry_record(self):
        from PySide6.QtWidgets import QMessageBox
        from helpers.queue_system import QueueSystem
        path = Path(self.job_path)
        if path.parent.name != "failed" or not path.is_file():
            return
        if QMessageBox.question(self, "Retry job", "Retry with the original settings and output path? A partial output may be overwritten.", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        qs = QueueSystem(path.parent.parent.parent)
        if not qs.retry_failed_paths([path]):
            QMessageBox.warning(self, "Retry job", "Could not requeue this job. Check for a conflicting job record.")
        self._notify_queue_order_changed()

    def _delete_job(self) -> None:
        # Trust the queue directory, not cached status/output data. A failed
        # job must NEVER delete media, even if a partial output is recorded.
        jp = Path(self.job_path)
        status = jp.parent.name.lower()
        if status not in ("pending", "done", "failed") or jp.suffix.lower() != ".json" or not jp.is_file():
            return

        if status == "done" and str(self.status).lower() == "done":
            # Never use the playback resolver's folder-discovery fallback for
            # destructive operations. Read the actual current record instead.
            try:
                data = json.loads(jp.read_text(encoding="utf-8"))
                out_file = resolve_job_output(data, jp, explicit_only=True)
                if out_file is not None and out_file.is_file():
                    out_file.unlink()
            except Exception:
                pass

        # Remove only the job record and its own cancel/progress sidecars.
        try:
            jp.unlink()
        except OSError:
            return
        for side in (jp.with_suffix(jp.suffix + ".cancel"), jp.with_suffix(".progress.json"),
                     jp.with_suffix(jp.suffix + ".progress.json")):
            try:
                side.unlink(missing_ok=True)
            except OSError:
                pass
        self._notify_queue_order_changed()

        # Hide/remove this row from UI
        try:
            self.setDisabled(True)
            self.setVisible(False)
            self.deleteLater()
        except Exception:
            pass
