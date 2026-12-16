
from __future__ import annotations
import os, sys, subprocess, time
import json
import threading
import uuid
from queue import SimpleQueue, Empty
from functools import wraps
from pathlib import Path
from datetime import datetime
from typing import Tuple

class QueueSystem:
    def __init__(self, base: Path | str):
        self.base = Path(base)
        self.jobs = {
            "pending": self.base / "jobs" / "pending",
            "running": self.base / "jobs" / "running",
            "done":    self.base / "jobs" / "done",
            "failed":  self.base / "jobs" / "failed",
        }
        self.logs = self.base / "logs"
        for p in list(self.jobs.values()) + [self.logs]:
            p.mkdir(parents=True, exist_ok=True)

    @property
    def heartbeat_path(self)->Path:
        return self.logs / "worker_heartbeat.txt"

    def heartbeat_recent(self, max_age: float = 5.0) -> bool:
        try:
            if self.heartbeat_path.exists():
                return (time.time() - self.heartbeat_path.stat().st_mtime) < max_age
        except Exception:
            pass
        return False

    @property
    def pause_path(self):
        return self.base / "presets" / "setsave" / "queue_processing_paused.flag"

    def is_paused(self):
        return self.pause_path.is_file()

    def set_paused(self, paused):
        if paused:
            self.pause_path.parent.mkdir(parents=True, exist_ok=True)
            self.pause_path.touch()
        else:
            self.pause_path.unlink(missing_ok=True)

    def job_paths(self, status):
        return [p for p in self.jobs[status].glob("*.json")
                if p.is_file() and not p.name.startswith("_")
                and not p.name.endswith((".progress.json", ".meta.json"))]

    def clear_pending_paths(self, paths):
        count = 0
        for p in paths:
            if p.parent != self.jobs["pending"]:
                continue
            try:
                p.unlink()
                count += 1
            except OSError:
                pass
        return count

    def retry_failed_paths(self, paths):
        # Preserve original IDs and command arguments, including continuation links.
        # Do not retry into a conflicting active/finished job name.
        count = 0
        for p in paths:
            if p.parent != self.jobs["failed"]:
                continue
            target = self.jobs["pending"] / p.name
            tmp = target.with_name("_retry_" + uuid.uuid4().hex + ".tmp")
            try:
                if any((self.jobs[k] / p.name).exists() for k in ("pending", "running", "done")):
                    continue
                data = json.loads(p.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or not data.get("type"):
                    continue
                for key in ("started_at", "finished_at", "ended_at", "completed_at", "duration_sec",
                            "elapsed_sec", "eta_sec", "pct", "progress", "percent", "error", "warning",
                            "exit_code", "worker_pid", "running_worker_pid", "framevision_worker_pid",
                            "active_pid", "pid", "process_pid", "child_pid", "active_cmd", "cancel_requested",
                            "cancelled", "canceled", "stage", "state", "progress_text", "status_text",
                            "last_message", "produced", "files", "waiting_reason", "waiting_for", "waiting_since",
                            "resolved_continue_source"):
                    data.pop(key, None)
                data["status"] = "pending"
                tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                # Preserve original queue order relative to other retries.
                stamp = p.stat().st_mtime
                os.utime(tmp, (stamp, stamp))
                if target.exists():
                    continue
                tmp.rename(target)
                try:
                    p.unlink()
                except OSError:
                    # Pending record is already committed; do not delete it.
                    pass
                count += 1
            except (OSError, ValueError, TypeError):
                pass
            finally:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
        return count

    def duplicate_job(self, source, new_seed=False):
        """Publish a standalone generation with a fresh ID and output path."""
        import secrets
        source = Path(source)
        if source.parent not in (self.jobs['pending'], self.jobs['done']):
            raise ValueError('This job is no longer pending or finished.')
        d = json.loads(source.read_text(encoding='utf-8'))
        if not can_duplicate_job(d, new_seed):
            raise ValueError('This job format cannot be safely duplicated.')
        a = d['args']; uid = uuid.uuid4().hex
        old = str(a.get('outfile') or a.get('out_file'))
        op = Path(old)
        new = str(op.with_name(op.stem[:100] + '_copy_' + uid[:12] + op.suffix))
        if Path(new).exists():
            raise ValueError('New output path already exists.')
        seed = secrets.randbelow(2147483647) if new_seed else None
        if new_seed and str(seed) == str(a.get('seed')):
            seed = (seed + 1) % 2147483647
        for key in ('cmd', 'ffmpeg_cmd'):
            if key not in a:
                continue
            cmd = list(a[key])
            for i, token in enumerate(cmd):
                if token == old:
                    cmd[i] = new
                elif token.startswith('--') and token.partition('=')[2] == old:
                    cmd[i] = token.partition('=')[0] + '=' + new
                if new_seed:
                    if token == '--seed' and i+1 < len(cmd):
                        cmd[i+1] = str(seed)
                    elif token.startswith('--seed='):
                        cmd[i] = '--seed=' + str(seed)
            a[key] = cmd
        for key in ('outfile', 'out_file', 'output_path', 'save_path', 'output'):
            if key in a or key == 'outfile':
                if key == 'outfile' or str(a.get(key)) == old:
                    a[key] = new
        if new_seed:
            a['seed'] = seed
        if 'minimax_source_job_id' in a:
            a['minimax_source_job_id'] = uid
        for key in ('log_file', 'music_retry_attempt', 'music_retry_seed'):
            a.pop(key, None)
        # Construct a fresh envelope rather than copying stale runtime fields.
        copy = {k: d[k] for k in ('type', 'input', 'out_dir', 'priority', 'title', 'label') if k in d}
        copy.update(id=uid, args=a, status='pending', created_at=datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        target = self.jobs['pending'] / (uid + '.json')
        tmp = target.with_suffix('.tmp')
        try:
            tmp.write_text(json.dumps(copy, ensure_ascii=False, indent=2), encoding='utf-8')
            tmp.rename(target)
        finally:
            tmp.unlink(missing_ok=True)
        return target

    # --- Worker ---
    def start_worker(self):
        py = sys.executable or "python"
        # Prefer pythonw.exe to avoid a console window on Windows
        if os.name == "nt" and sys.executable:
            try:
                pyw = Path(sys.executable).with_name("pythonw.exe")
                if pyw.exists():
                    py = str(pyw)
            except Exception:
                pass
        worker = self.base / "helpers" / "worker.py"
        if os.name == "nt":
            CREATE_NO_WINDOW = 0x08000000
            DETACHED_PROCESS = 0x00000008
            CREATE_NEW_PROCESS_GROUP = 0x00000200
            subprocess.Popen([py, str(worker)], creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW, close_fds=True)
        else:
            subprocess.Popen([py, str(worker)], start_new_session=True, close_fds=True)

    # --- Ops ---
    def remove_failed(self) -> int:
        count = 0
        for p in list(self.jobs["failed"].glob("*.json")):
            try:
                p.unlink(); count += 1
            except Exception:
                pass
        return count

    def clear_finished_failed(self) -> Tuple[int,int]:
        c1=c2=0
        for p in list(self.jobs["done"].glob("*.json")):
            try: p.unlink(); c1 += 1
            except Exception: pass
        for p in list(self.jobs["failed"].glob("*.json")):
            try: p.unlink(); c2 += 1
            except Exception: pass
        return c1, c2

    def recover_running_to_pending(self) -> int:
        moved = 0
        for p in sorted(self.jobs["running"].glob("*.json")):
            target = self.jobs["pending"] / p.name
            try:
                p.replace(target); moved += 1
            except Exception:
                pass
        return moved

    def mark_running_failed(self) -> int:
        moved = 0
        for p in sorted(self.jobs["running"].glob("*.json")):
            target = self.jobs["failed"] / p.name
            try:
                p.replace(target); moved += 1
            except Exception:
                pass
        return moved

    def cancel_pending(self, name: str):
        p = self.jobs["pending"] / name
        if p.exists():
            p.unlink()

    def cancel_running_by_jobid(self, jid: str):
        cancel = self.jobs["running"] / f"{jid}.cancel"
        cancel.write_text("cancel", encoding="utf-8")

    def nudge_pending(self, name: str, delta: int):
        p = self.jobs["pending"] / name
        if not p.exists():
            return
        try:
            st = p.stat().st_mtime
            os.utime(p, (st+delta, st+delta))
        except Exception:
            pass

def _autostart_if_enabled():
    try:
        # Skip if we're in the worker process
        if os.environ.get('FRAMEVISION_WORKER') == '1':
            return
        s = QSettings('FrameVision','FrameVision')
        enabled = s.value('worker/auto_start', None)
        if enabled is None:
            # Backward-compat: respect old rife toggle, default ON
            enabled = s.value('rife/auto_start_worker', 1)
        enabled = int(enabled) if enabled is not None else 1
        if enabled:
            qs = QueueSystem(Path('.'))
            try:
                alive = qs.heartbeat_recent(5.0)
            except Exception:
                alive = False
            if not alive:
                # Start quietly
                qs.start_worker()
    except Exception:
        pass

# Trigger autostart as soon as this module is imported (GUI loads this early)
try:
    _autostart_if_enabled()
except Exception:
    pass

# Opt-in aggregated diagnostics (consolidated from Stage 1 queue_perf.py).
ENABLED = os.environ.get('FRAMEVISION_QUEUE_PERF', '').lower() in ('1', 'true', 'yes')
_stats = {}
_lock = threading.Lock()


def record(name, elapsed_ms=None):
    if not ENABLED:
        return
    with _lock:
        row = _stats.setdefault(name, [0, 0.0, 0.0, 0])
        row[0] += 1
        if elapsed_ms is not None:
            row[3] += 1
            row[1] += elapsed_ms
            row[2] = max(row[2], elapsed_ms)


def measure(name):
    def decorate(fn):
        if not ENABLED:
            return fn
        @wraps(fn)
        def wrapped(*args, **kwargs):
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                record(name, (time.perf_counter() - start) * 1000)
        return wrapped
    return decorate


def install_probe(owner):
    if not ENABLED:
        return
    from PySide6.QtCore import QTimer, Qt
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is None or getattr(app, '_fv_queue_perf_timer', None) is not None:
        return
    timer = QTimer(app)
    app._fv_queue_perf_timer = timer
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.setInterval(20)
    previous = time.monotonic()
    report_at = previous + 30

    def tick():
        nonlocal previous, report_at
        now = time.monotonic()
        gap = (now - previous) * 1000
        late = max(0, gap - 20)
        record('gui_timer_late', late)
        if late >= 16.7:
            record('gui_late_16ms')
        if late >= 33.3:
            record('gui_late_33ms')
        if late >= 100:
            record('gui_late_100ms')
        previous = now
        if now >= report_at:
            with _lock:
                summary = ' | '.join(
                    f'{name}: n={n}, avg={total/timed:.2f}ms, max={peak:.2f}ms'
                    if timed else f'{name}: n={n}'
                    for name, (n, total, peak, timed) in sorted(_stats.items()))
                _stats.clear()
            report_at = now + 30
            line = '[queue-perf 30s] ' + summary
            # Optional diagnostics are stored under the application root /logs/.
            # Do not perform even this small file write on the GUI thread.
            def append_log(message):
                try:
                    log = Path(__file__).resolve().parent.parent / 'logs' / 'queue_perf.log'
                    log.parent.mkdir(parents=True, exist_ok=True)
                    with log.open('a', encoding='utf-8') as f:
                        f.write(time.strftime('%Y-%m-%d %H:%M:%S') + ' ' + message + '\n')
                except OSError:
                    pass
            try:
                threading.Thread(target=append_log, args=(line,), daemon=True).start()
            except RuntimeError:
                pass
    timer.timeout.connect(tick)
    timer.start()
    owner._queue_perf_timer = timer


# GUI-side queue snapshot service. The scanning thread uses only Python and
# filesystem operations. It hands results back through a mailbox, never Qt.
def hypir_video_frame_progress(data):
    """Return (done_frames, total_frames) for a running queued HYPIR video.

    HYPIR emits several nested tqdm bars (VAE encode / generator / VAE
    decode).  The generic worker progress parser can interpret each inner
    bar reaching 100% as the *whole queue job* reaching 100%, which makes
    the Queue card bounce toward 99% every few seconds.

    A queued HYPIR video already stores its temporary work directory in
    args.cleanup_dir.  Once extraction has finished, work/in contains the
    complete source frame sequence and work/out contains completed HYPIR
    frames.  Counting those files gives the real video progress.
    """
    try:
        d = data or {}
        args = d.get("args") if isinstance(d.get("args"), dict) else {}
        engine = str(args.get("engine") or d.get("engine") or "").strip().lower()
        label = str(args.get("label") or d.get("label") or "").lower()
        cleanup = str(args.get("cleanup_dir") or d.get("cleanup_dir") or "").strip()
        if engine != "hypir" and "hypir" not in label:
            return None
        if not cleanup:
            return None

        work = Path(cleanup)
        in_dir = work / "in"
        out_dir = work / "out"
        if not in_dir.is_dir() or not out_dir.is_dir():
            return None

        # Only trust frame-based progress after HYPIR has begun producing
        # output frames.  While FFmpeg is still extracting the input, the
        # input directory is growing and therefore is not yet a valid total.
        done = 0
        try:
            with os.scandir(out_dir) as it:
                for ent in it:
                    if ent.is_file() and ent.name.lower().endswith(".png") and ent.name.lower().startswith("f_"):
                        done += 1
        except Exception:
            return None
        if done <= 0:
            return (0, 0)

        total = 0
        try:
            with os.scandir(in_dir) as it:
                for ent in it:
                    if ent.is_file() and ent.name.lower().endswith(".png") and ent.name.lower().startswith("f_"):
                        total += 1
        except Exception:
            return None
        if total <= 0:
            return None
        if done > total:
            done = total
        return (done, total)
    except Exception:
        return None


def seedvr2_video_frame_progress(data):
    """Return (done_frames, total_frames) from SeedVR2 runner sidecar.

    SeedVR2's internal phases each emit their own 0..100 progress bars, so
    the generic queue parser cannot treat those percentages as whole-video
    progress.  FrameVision's SeedVR2 runner writes a small live sidecar next
    to the requested output containing completed chunk/frame counts.
    """
    try:
        d = data or {}
        args = d.get("args") if isinstance(d.get("args"), dict) else {}
        engine = str(args.get("engine") or d.get("engine") or d.get("type") or "").strip().lower()
        label = str(args.get("label") or args.get("name") or d.get("label") or d.get("name") or "").lower()
        if engine != "seedvr2" and "seedvr2" not in label:
            return None
        out = str(args.get("output") or args.get("outfile") or d.get("output") or d.get("outfile") or "").strip()
        if not out:
            return None
        side = Path(out + ".seedvr2.progress.json")
        if not side.is_file():
            return (0, 0)
        try:
            import json
            info = json.loads(side.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            return (0, 0)
        done = int(info.get("done_frames") or 0)
        total = int(info.get("total_frames") or 0)
        if total <= 0:
            return (0, 0)
        done = max(0, min(done, total))
        return (done, total)
    except Exception:
        return None

def running_frame_progress(data):
    """Filesystem-backed progress; called only by the background scanner."""
    return (hypir_video_frame_progress(data), seedvr2_video_frame_progress(data))


class QueueSnapshotScanner:
    """Single-consumer cache; one scan at a time, owned by the monitor."""

    def __init__(self, folders, resolver):
        self.folders = {k: Path(v) for k, v in folders.items()
                        if k in ('pending', 'running', 'done', 'failed')}
        self.resolver = resolver
        self.attempts = {}
        self.retry_needed = False
        self.buckets = {}
        self.ordered = {}

    @staticmethod
    def _stamp(st):
        return (st.st_mtime_ns, st.st_size, st.st_ctime_ns)

    @staticmethod
    def display_order(status, rows):
        """Keep the existing eligibility and order rules off the GUI thread."""
        ranked = []
        for path, row in rows.items():
            d = row[1]
            if not isinstance(d, dict) or not d.get('type'):
                continue
            kind = str(d.get('type') or '').strip()
            args = d.get('args') if isinstance(d.get('args'), dict) else {}
            if not (d.get('input') or d.get('frames') or kind.startswith('tools_') or kind == 'txt2img'
                    or args.get('ffmpeg_cmd') or args.get('cmd') or args.get('command')
                    or args.get('outfile') or d.get('out_dir') or args.get('out_dir') or d.get('produced')):
                continue
            stamp = row[0][0] / 1e9
            if status != 'pending':
                value = d.get('started_at' if status == 'running' else 'finished_at')
                for fmt in ('%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M:%S.%f'):
                    try:
                        stamp = datetime.strptime(value, fmt).timestamp() or stamp
                        break
                    except (ValueError, TypeError, OverflowError, OSError):
                        pass
            ranked.append((stamp, str(path), path))
        ranked.sort(reverse=status != 'pending')
        return tuple(path for _, _, path in ranked)

    def _archive_excess(self, status, rows, keep, cancel=None):
        """Archive only stable, parsed terminal manifests; never touch output media."""
        if keep is None or status not in ('done', 'failed'):
            return
        excess = max(0, len(rows) - keep)
        if not excess:
            return
        folder = self.folders[status]
        archive = folder / 'old_jobs'
        moved = 0
        for path, row in sorted(rows.items(), key=lambda item: (item[1][0][0], str(item[0])))[:min(excess, 100)]:
            if cancel is not None and cancel.is_set():
                break
            if row[1] is None or row[4]:
                continue
            try:
                if self._stamp(path.stat()) != row[0]:
                    continue
                archive.mkdir(parents=True, exist_ok=True)
                dest = archive / path.name
                if dest.exists():
                    dest = archive / f'{path.stem}_{uuid.uuid4().hex}{path.suffix}'
                path.rename(dest)
            except OSError:
                continue
            del rows[path]
            moved += 1
        if moved:
            if len(rows) > keep:
                self.retry_needed = True
            try:
                logs = folder.parent.parent / 'logs'
                logs.mkdir(parents=True, exist_ok=True)
                with (logs / 'queue_cleanup.log').open('a', encoding='utf-8') as f:
                    f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} Archived {moved} {status} manifests; {len(rows)} remain. Media untouched.\n')
            except OSError:
                pass

    def scan(self, full=True, retention=None, cancel=None):
        start = time.perf_counter()
        self.retry_needed = False
        result = {}
        for status, folder in self.folders.items():
            if not full and status != 'done' and not (retention and status == 'failed'):
                continue
            previous = self.buckets.get(status, {})
            rows = {}
            scan_ok = True
            try:
                with os.scandir(folder) as entries:
                    for entry in entries:
                        name = entry.name
                        if (not name.endswith('.json') or name.startswith('_')
                                or name.endswith(('.progress.json', '.meta.json'))):
                            continue
                        try:
                            if not entry.is_file():
                                continue
                            p = Path(entry.path)
                            stamp = self._stamp(entry.stat())
                        except OSError:
                            continue
                        old = previous.get(p)
                        # Row shape: (file stamp, parsed manifest, output, audio paths,
                        # retry pending). Reuse the same tuple when nothing changed.
                        if old is not None and old[0] == stamp and not old[4]:
                            if status == 'running' and old[1] is not None:
                                progress = running_frame_progress(old[1])
                                rows[p] = old if len(old) > 5 and old[5] == progress else old[:5] + (progress,)
                            else:
                                rows[p] = old
                            continue
                        prior_stamp, attempts = self.attempts.get(p, (None, 0))
                        if prior_stamp != stamp:
                            attempts = 0
                        attempts += 1
                        d = None
                        if old is not None and old[0] == stamp and old[1] is not None:
                            # A terminal output may become available slightly after the
                            # manifest. Retry resolution without rereading valid JSON.
                            d = old[1]
                        else:
                            record('monitor_manifest_reads')
                            try:
                                obj = json.loads(p.read_text(encoding='utf-8'))
                                if isinstance(obj, dict) and self._stamp(p.stat()) == stamp:
                                    d = obj
                            except (OSError, ValueError):
                                pass
                        media, audio = None, ()
                        wants_retry = d is None
                        if d is not None and status in ('done', 'failed'):
                            args = d.get('args') if isinstance(d.get('args'), dict) else {}
                            if not (d.get('assistant_chat_only') or args.get('assistant_chat_only')):
                                try:
                                    media, audio = self.resolver(d, p)
                                    audio = tuple(audio or ())
                                    if not media and audio:
                                        media = audio[0]
                                except Exception:
                                    media, audio = None, ()
                                # Only completed jobs need a delayed-media retry;
                                # a failed job commonly has no output at all.
                                wants_retry = status == 'done' and not media
                        retry = bool(wants_retry and attempts < 3)
                        if retry:
                            self.attempts[p] = (stamp, attempts)
                            self.retry_needed = True
                        else:
                            self.attempts.pop(p, None)
                        rows[p] = (stamp, d, media, audio, retry)
                        if status == 'running' and d is not None:
                            rows[p] += (running_frame_progress(d),)
            except FileNotFoundError:
                # A removed/recreated directory must not leave ghost rows.
                rows = {}
            except OSError:
                scan_ok = False
                # Preserve the last successful bucket on transient access errors.
                rows = previous.copy()
                self.retry_needed = True
            if scan_ok and retention and status in retention:
                self._archive_excess(status, rows, retention[status], cancel)
            previous = self.buckets.get(status)
            if previous is not None and len(previous) == len(rows) and all(previous.get(p) is r for p, r in rows.items()):
                record("monitor_unchanged_sections")
                rows = previous
            else:
                self.ordered[status] = self.display_order(status, rows)
                record("monitor_changed_sections")
            self.buckets[status] = rows
            self.attempts = {p: v for p, v in self.attempts.items()
                             if p.parent != folder or p in rows}
            result[status] = rows
        record('monitor_scans', (time.perf_counter() - start) * 1000)
        return result


def create_queue_monitor(owner, folders, resolver):
    """One GUI-owned coordinator for list snapshots and completion detection."""
    from PySide6.QtCore import QObject, Signal, QTimer, QFileSystemWatcher
    from PySide6.QtWidgets import QApplication
    folders = {k: Path(v) for k, v in folders.items()
               if k in ('pending', 'running', 'done', 'failed')}

    class Monitor(QObject):
        changed = Signal(object)

        def __init__(self):
            super().__init__(owner)
            self.snapshot = {}
            self.ordered = {}
            self.visible = False
            self.autoplay = False
            self.retention = None
            self.cleanup_cancel = threading.Event()
            self.initialized = False
            self.busy = False
            self.pending = False
            self.closed = False
            self.scanner = QueueSnapshotScanner(folders, resolver)
            self.mailbox = SimpleQueue()
            self.watch = QFileSystemWatcher(self)
            self.watch.directoryChanged.connect(self.hint)
            self.debounce = QTimer(self)
            self.debounce.setSingleShot(True)
            self.debounce.setInterval(180)
            self.debounce.timeout.connect(self.request)
            self.reconcile = QTimer(self)
            self.reconcile.setInterval(3000)
            self.reconcile.timeout.connect(self.request)
            self.retry = QTimer(self)
            self.retry.setSingleShot(True)
            self.retry.setInterval(1000)
            self.retry.timeout.connect(self.request)
            self.collect = QTimer(self)
            self.collect.setInterval(50)
            self.collect.timeout.connect(self._collect)
            app = QApplication.instance()
            if app is not None:
                app.aboutToQuit.connect(self.shutdown)

        def _sync_watch(self):
            wanted = [str(v) for k, v in folders.items()
                      if self.visible or (k == 'done' and self.autoplay) or (self.retention and k in ('done', 'failed'))]
            current = self.watch.directories()
            remove = [p for p in current if p not in wanted]
            add = [p for p in wanted if p not in current]
            if remove:
                self.watch.removePaths(remove)
            if add:
                self.watch.addPaths(add)
            if wanted:
                # Watch notifications are hints. Reconcile more often if a watch
                # could not be installed or when showing live progress.
                interval = 3000 if self.visible or not all(p in self.watch.directories() for p in wanted) else 30000
                if self.reconcile.interval() != interval:
                    self.reconcile.setInterval(interval)
                if not self.reconcile.isActive():
                    self.reconcile.start()
            else:
                self.reconcile.stop()
                self.debounce.stop()
                self.retry.stop()
                self.pending = False

        def set_interest(self, visible=None, autoplay=None):
            if self.closed:
                return
            if visible is not None:
                self.visible = bool(visible)
            if autoplay is not None:
                self.autoplay = bool(autoplay)
            self._sync_watch()
            if self.visible or self.autoplay or self.retention:
                self.request()

        def set_retention(self, enabled, done_keep, failed_keep):
            self.cleanup_cancel.set()
            self.cleanup_cancel = threading.Event()
            self.retention = {'done': int(done_keep), 'failed': int(failed_keep)} if enabled else None
            self._sync_watch()
            self.request()

        def hint(self, *_):
            if not self.closed and (self.visible or self.autoplay or self.retention):
                if not self.debounce.isActive():
                    self.debounce.start()

        def request(self, *_):
            if self.closed:
                return
            self._sync_watch()
            # Always allow the initial done snapshot, even with autoplay off.
            if self.initialized and not (self.visible or self.autoplay or self.retention):
                return
            if self.busy:
                self.pending = True
                return
            self.busy = True
            full = self.visible
            scanner, mailbox = self.scanner, self.mailbox
            retention, cancel = self.retention, self.cleanup_cancel
            # Capture only pure Python objects. No QObject, widgets or Qt signals
            # are touched by this thread, even if the application is closing.
            def run():
                try:
                    result = scanner.scan(full, retention, cancel)
                    mailbox.put((result, scanner.retry_needed, {k: scanner.ordered[k] for k in result}))
                except Exception:
                    record('monitor_scan_errors')
                    mailbox.put(({}, True, {}))
            try:
                threading.Thread(target=run, name='FVQueueScan', daemon=True).start()
                self.collect.start()
            except Exception:
                self.busy = False
                self.collect.stop()
                if self.visible or self.autoplay or self.retention:
                    self.retry.start()

        @measure("monitor_collect_gui")
        def _collect(self):
            try:
                result, retry_needed, ordered = self.mailbox.get_nowait()
            except Empty:
                return
            self.collect.stop()
            self.busy = False
            if self.closed:
                return
            self.snapshot.update(result)
            self.ordered.update(ordered)
            self.initialized = self.initialized or 'done' in result
            self.changed.emit(result)
            if self.pending:
                self.pending = False
                self.request()
            elif retry_needed and (self.visible or self.autoplay or self.retention):
                self.retry.start()

        def shutdown(self, *_):
            self.closed = True
            self.cleanup_cancel.set()
            self.pending = False
            self.debounce.stop()
            self.reconcile.stop()
            self.retry.stop()
            self.collect.stop()
            paths = self.watch.directories()
            if paths:
                self.watch.removePaths(paths)

    return Monitor()


def queue_video_request(d):
    """Requested metadata only; no filesystem access or guessed FPS."""
    d = d or {}
    a = d.get('args') or {}
    if not isinstance(a, dict): a = {}
    flags = {}
    for cmd in (a.get('cmd'), a.get('ffmpeg_cmd'), a.get('command')):
        if isinstance(cmd, (list, tuple)):
            for i, t in enumerate(cmd):
                if isinstance(t, str) and t.startswith('--'):
                    k, sep, v = t.lstrip('-').partition('=')
                    flags[k.replace('-', '_')] = v if sep else (cmd[i+1] if i+1 < len(cmd) else None)
    def number(*keys):
        for source in (a, d, flags):
            for k in keys:
                try:
                    v = source.get(k)
                    if isinstance(v, bool): continue
                    if isinstance(v, str) and '/' in v:
                        n, den = v.split('/', 1); v = float(n)/float(den)
                    n = float(v)
                    if 0 < n < 1e9: return n
                except (TypeError, ValueError, OverflowError, ZeroDivisionError): pass
        return 0
    return number('frames','num_frames','num_output_frames','frame_count','total_frames','nb_frames'), number('fps','output_fps','sample_fps','frame_rate','framerate','video_fps','target_fps','output_frame_rate','video_frame_rate')


def queue_music_request(d):
    a = d.get('args') or {}
    if not isinstance(a, dict): return None, 0, None
    t = str(d.get('type') or '').lower()
    if t not in ('ace_music_flash_generate', 'yue2_generate', 'yue2'): return None, 0, None
    if t == 'ace_music_flash_generate' and a.get('action') in ('load','benchmark','plan'): return None, 0, None
    family = 'ACE Music Flash' if t == 'ace_music_flash_generate' else 'YuE2'
    try: seconds = float(a.get('duration_seconds') if family == 'YuE2' else a.get('duration'))
    except (ValueError, TypeError): seconds = 0
    if not 0 < seconds <= 600: seconds = 0
    cli = a.get('cli_args') or []
    flags = []
    if family == 'YuE2' and isinstance(cli, (list, tuple)):
        for i, token in enumerate(cli[:-1]):
            value = str(cli[i+1])
            if token in ('--model','--backend','--threads') or (token == '--session-option' and value.startswith('yue2.')) or (token == '--request-option' and value.startswith(('num_inference_steps=','cfg_scale='))):
                flags.append((token,value))
    if family == 'ACE Music Flash':
        options = a.get('options') or {}
        flags.append(('action', str(a.get('action') or 'song')))
        flags.append(('config', json.dumps(a.get('config') or {}, sort_keys=True)))
        for k in ('steps','num_inference_steps','batch_size','num_samples','precision','model','backend','cfg_scale'):
            if isinstance(options,dict) and k in options: flags.append((k,str(options[k])))
    signature = (family, tuple(flags), str(a.get('audio_format') or a.get('output_format') or ''), bool(a.get('score')), bool(a.get('keep_warm', True)))
    return family, seconds, signature


# Explicit generation dispatch aliases; media processing is never inferred from an image suffix alone.
_IMAGE_FAMILIES = {
    'Ideogram 4.6': ('ideogram46_generate','ideogram46','ideogram46_gguf'),
    'Ideogram 4': ('ideogram4_generate','ideogram4','ideogram4_gguf'),
    'Krea 2': ('krea2_generate','krea2','krea2_gguf'),
    'Qwen 2511 INT4': ('qwen2511_int4_image_edit','qwen2511_int4_edit','qwen2511_nunchaku_int4'),
    'Qwen 2511': ('qwen2511_image_edit','qwen2511_edit','qwen2511'),
    'Flux Klein': ('flux_klein_image_edit','flux_klein_edit','flux_klein','klein_image_edit'),
    'FireRed': ('firered_image_edit','firered_edit','firered'),
    'Lens Turbo': ('lens_turbo_u4','lens_turbo','lens'),
    'Chroma': ('chroma_generate','chroma','spark_chroma'),
    'Boogu': ('boogu_generate','boogu','boogu_image'),
    'Mage': ('mage_generate','mage','mage_image'),
    'Mage Edit': ('mage_edit_generate','mage_edit','mage_flow_edit'),
    'HiDream': ('hidream_generate','hidream','hidream_bf16'),
    'MiniMax Image': ('minimax_h3_image','minimax_h3_image_generate','h3_image','minimax_image_generate','minimax_image'),
}
_IMAGE_TYPES = {alias: family for family, aliases in _IMAGE_FAMILIES.items() for alias in aliases}


def queue_image_request(d):
    """Return family, requested count (0 if unknown), conservative timing key."""
    a = d.get('args') or {}
    if not isinstance(a, dict): return None, 0, None
    t = str(d.get('type') or '').lower()
    engine = str(a.get('engine') or d.get('engine') or '').lower()
    family = _IMAGE_TYPES.get(t)
    if t in ('txt2img','txt2img_qwen'):
        family = {'zimage':'Z-Image','z-image':'Z-Image','zimage_gguf':'Z-Image GGUF','sdxl':'SDXL','sd15':'SD 1.5','qwen2512':'Qwen 2512','qwen_2512':'Qwen 2512','qwenimage2512':'Qwen 2512','qwen-image-2512':'Qwen 2512'}.get(engine, engine or ('Qwen Image' if t == 'txt2img_qwen' else 'Text to image'))
    if t == 'tools_ffmpeg':
        family = _IMAGE_TYPES.get(engine)
    if not family: return None, 0, None
    settings = a.get('settings') if isinstance(a.get('settings'),dict) else {}
    request = a.get('request') if isinstance(a.get('request'),dict) else {}
    request_settings = request.get('settings') if isinstance(request.get('settings'),dict) else {}
    def get(*keys):
        for source in (a, settings, request, request_settings):
            for k in keys:
                if source.get(k) not in (None,''): return source[k]
    def positive(v):
        try:
            n = int(v)
            return n if 0 < n <= 100000 else 0
        except (ValueError,TypeError,OverflowError): return 0
    cmd = a.get('cmd') or a.get('ffmpeg_cmd') or a.get('command') or d.get('cmd') or []
    flags = []
    flag_names = {'-W','-H','-b','--width','--height','--steps','--sampling-steps','--batch-count','--batch-size','--model','-m','--diffusion-model','--llm','--vae','--clip-l','--clip-g','--t5xxl','--cfg-scale','--sampling-method','--scheduler','--shift','--lora','--lora-dir','--backend','--offload','--clip-on-cpu','--vae-on-cpu','--diffusion-fa','--flash-attn','--type','--quant','--mode','--strength'}
    if isinstance(cmd,(list,tuple)):
        for i, token in enumerate(cmd):
            if not isinstance(token,str): continue
            k, sep, v = token.partition('=')
            if k in flag_names:
                flags.append((k,v if sep else (str(cmd[i+1]) if i+1<len(cmd) and not str(cmd[i+1]).startswith('-') else '')))
    f = dict(flags)
    count_value = get('batch','num_images','image_count','batch_size','num_images_per_prompt','batch_count')
    count = positive(count_value if count_value is not None else f.get('--batch-count',f.get('-b',f.get('--batch-size',1))))
    # Known dispatchers default to one image; do not pretend malformed counts are known.
    if positive(get('batch_size')) and positive(get('batch_count')): count = positive(get('batch_size')) * positive(get('batch_count'))
    w = positive(get('width','w') or f.get('-W') or f.get('--width'))
    h = positive(get('height','h') or f.get('-H') or f.get('--height'))
    res = get('resolution')
    if not (w and h) and res:
        import re
        m = re.fullmatch(r'\s*(\d+)\s*[x×]\s*(\d+)\s*',str(res))
        if m: w,h = map(int,m.groups())
    steps = positive(get('steps','num_inference_steps','sampling_steps') or f.get('--steps') or f.get('--sampling-steps'))
    refs = get('reference_images','refs','ref_images','references','reference_paths')
    ref_count = len(refs) if isinstance(refs,(list,tuple)) else int(bool(refs or d.get('input') or get('input_image','init_image','init_img','input_path','source')))
    if isinstance(cmd,(list,tuple)): ref_count = max(ref_count, sum(x.split('=',1)[0] in ('-r','--ref-image','--reference-image') for x in cmd if isinstance(x,str)))
    mode = str(get('mode','task') or ('edit' if ref_count or 'edit' in t else 'generate')).lower()
    keys = ('engine','backend','inference_engine','model','ai_model','model_key','model_path','model_gguf','checkpoint','checkpoint_path','diffusion_model','gguf_diffusion_file','gguf_llm_file','gguf_vae_file','quant','quantization','repo_id','sd_cli_path','sdcli_path','env_python','helper_script','llm_model','vae_file','lora_file','native_tela','sampler','scheduler','cfg','cfg_scale','shift','offload','lora','loras','lora_path','lora_scale','strength','denoise','precision','dtype','use_sage','sage_attention','flash_attention','keep_original_aspect')
    import json
    config = tuple((k,json.dumps(get(k),sort_keys=True,default=str)) for k in keys if get(k) is not None)
    # Keep configuration identity independent of resolution for pixel-based fallback.
    identity = any(get(k) for k in ('model','ai_model','model_key','model_path','model_gguf','checkpoint','checkpoint_path','gguf_diffusion_file','diffusion_model','quant','quantization','repo_id')) or any(k in f for k in ('--model','-m','--diffusion-model'))
    if family == 'Ideogram 4.6' and not identity: identity = True  # fixed Q4 default in dispatcher
    key = ('image',family,t,w,h,steps,mode,ref_count,config,tuple(flags),str(cmd[0]) if isinstance(cmd,(list,tuple)) and cmd else '') if w and h and steps and count and identity else None
    return family,count,key


def _image_pixel_key(key):
    # Strip dimensions only; retain steps, mode, refs, checkpoint and runtime flags.
    return key[:3] + key[5:9] + (tuple((k,v) for k,v in key[9] if k not in ('-W','-H','--width','--height')), key[10])


def _image_resolution_equivalent(mp):
    sizes = ((0.40992,'480p'),(0.9216,'720p'),(2.0736,'1080p'),(3.6864,'1440p'),(8.2944,'4K UHD'),(16.777216,'4096 × 4096'),(33.1776,'8K UHD'))
    if mp < sizes[0][0]/2: return 'below 480p'
    if mp > sizes[-1][0]*1.4: return 'above 8K UHD'
    return 'roughly ' + min(sizes,key=lambda x: abs(__import__('math').log(mp/x[0])))[1] + ' pixel count'


def queue_session_text(d):
    sec = int(d.get('render_seconds',0)); h, rem = divmod(sec,3600); m, ss = divmod(rem,60)
    lines = [f"Worker session since {d.get('started_at','?')}", f"Completed: {d.get('completed',0):,}  |  Failed: {d.get('failed',0):,}  |  Cancelled: {d.get('cancelled',0):,}", f"Processing time: {h}h {m:02d}m {ss:02d}s  |  Images reported: {d.get('images',0):,}"]
    if d.get('video_jobs'):
        lines.append(f"Completed video jobs: {d.get('video_jobs',0):,}  |  Cumulative requested frames: {d.get('video_frames',0):,}")
        lines.append('Video duration: ' + (f"{d.get('output_seconds',0):.1f}s (actual output)" if d.get('output_duration_known') else (f"{d.get('video_seconds',0):.1f}s (requested)" if d.get('video_duration_known') else 'Unknown')))
        lines.append('Output frames: ' + (f"{d.get('output_frames',0):,} confirmed + {d.get('estimated_output_frames',0):,} estimated" if d.get('output_frames_known') or d.get('output_frames_estimated') else 'Unknown'))
        if d.get('output_duration_known'): lines.append(f"Duration coverage: {d['output_duration_known']}/{d.get('output_videos',0)} detected files")
        if d.get('output_duration_known') and d.get('render_seconds'): lines.append(f"Output seconds per processing minute: {60*d['output_seconds']/d['render_seconds']:.2f} (all jobs)")
    for name, stats in sorted((d.get('image_models') or {}).items()):
        elapsed = stats.get('processing_seconds',0); images = stats.get('images',0)
        lines.append(f"{name}: {stats.get('jobs',0)} image jobs | {images} detected images | {elapsed/60:.2f} min processing")
        if images and elapsed and stats.get('covered_jobs') == stats.get('jobs'):
            lines.append(f"Image generation: {elapsed/images:.1f}s/image | {3600*images/elapsed:.1f} images/hour")
        pixels = stats.get('pixels',0)
        pixel_images = stats.get('pixel_images',0)
        pixel_sec = stats.get('pixel_processing_seconds',0)
        if pixels and pixel_images:
            mp = pixels/1e6
            avg = mp/pixel_images
            lines.append(f"Output: {mp:.2f} MP (million pixels) | Average: {avg:.2f} MP ({_image_resolution_equivalent(avg)})")
            lines.append(f"Pixel coverage: {pixel_images}/{images} images | {stats.get('pixel_jobs',0)}/{stats.get('jobs',0)} complete jobs")
            if pixel_sec:
                rate = mp/pixel_sec
                lines.append(f"Pixel speed: {rate*60:.2f} MP/min | {1/rate:.1f}s/MP")
                lines.append(f"Equivalent speed (approx.): 720p {0.9216/rate:.1f}s | 1080p {2.0736/rate:.1f}s | 4K UHD {8.2944/rate:.1f}s per image")
        elif images:
            lines.append('Pixel dimensions unavailable')
    for name, stats in (d.get('music') or {}).items():
        actual = stats.get('seconds',0); elapsed = stats.get('processing_seconds',0)
        lines.append(f"{name}: {stats.get('jobs',0)} completed jobs | {stats.get('tracks',0)} tracks detected | {elapsed/60:.2f} min processing")
        lines.append(f"Music duration: {actual/60:.2f} min (actual; {stats.get('known',0)}/{stats.get('tracks',0)} files)" if stats.get('known') else 'Music duration: Unknown')
        if stats.get('timed_jobs'):
            lines.append(f"ACE startup / readiness: {stats['startup']:.1f}s total across {stats['timed_jobs']} jobs")
        if stats.get('net_time'):
            lines.append(f"Excluding startup: {stats['net_audio']/stats['net_time']:.2f}x real time ({stats['net_jobs']} timed jobs)")
        if stats.get('full_time'):
            lines.append(f"Including startup: {stats['full_audio']/stats['full_time']:.2f}x real time ({stats['covered_jobs']} measured jobs)")
        elif actual and elapsed and stats.get('covered_jobs') == stats.get('jobs'):
            lines.append(f"Music generation speed: {actual/elapsed:.2f}x real time")
    return '\n'.join(lines)


def benchmark_details(row):
    d = row[1] or {}
    a = d.get('args') or {}
    if not isinstance(a, dict): a = {}
    frames, fps = queue_video_request(d)
    family, music_seconds, music_key = queue_music_request(d)
    if family: return music_key, music_seconds, 0, float(d.get('duration_sec') or 0)
    image_family, image_count, image_key = queue_image_request(d)
    if image_family: return image_key, image_count, 0, float(d.get('duration_sec') or 0)
    res = a.get('resolution') or (a.get('width'), a.get('height'))
    model = a.get('model_label') or a.get('model') or d.get('model')
    steps = a.get('steps')
    key = None
    if (d.get('type') == 'minimax_h3_generate' or a.get('engine') == 'minimax_h3') and frames and steps and res and res != (None,None):
        cmd = a.get('cmd') or []
        # Keep checkpoint and acceleration options separate when present.
        flags = []
        if isinstance(cmd, (list, tuple)):
            for i, t in enumerate(cmd):
                if isinstance(t, str) and t.startswith('--') and any(x in t.split('=')[0].lower() for x in ('model','checkpoint','lora','quant','sage','spectrum','shift','sampler','scheduler','spark','sla','sol','cfg')):
                    flags.append((t, str(cmd[i+1]) if '=' not in t and i+1<len(cmd) and not str(cmd[i+1]).startswith('--') else ''))
        key = (str(res).lower().replace(' ', '').replace('×','x'), str(steps), str(model or ''), bool(a.get('native_tela')), str(a.get('mode') or a.get('mode_name') or ''), tuple(flags), str(a.get("checkpoint") or a.get("checkpoint_path") or ""), bool(a.get('lanczos_scale_2x')), bool(a.get('glue_results')))
    try: sec = float(d.get('duration_sec') or 0)
    except (ValueError,TypeError): sec = 0
    return key, frames, fps, sec

def queue_workload_text(pending_rows, done_rows, running_rows=None, history=None):
    """Use cached manifests only. Never infer rendered frames from sampling percent."""
    from statistics import median
    from datetime import datetime
    details = benchmark_details
    running_rows = running_rows or {}
    if not pending_rows and not running_rows: return '0 frames remaining'
    samples = {}
    pixel_samples = {}
    for row in (done_rows.values() if history is None else ()):
        key, f, _, sec = details(row)
        if key and sec > 0 and f and not row[1].get('cancelled') and not row[1].get('cancel_requested'):
            if key[0] == 'image':
                meta = row[1].get('image_pixel_stats') or {}
                # Old manifests may support exact estimates, but never invent measured pixels.
                if meta and (not meta.get('complete') or meta.get('count') != f): continue
                if not meta or abs(meta.get('pixels',0)/(key[3]*key[4]*f)-1) <= 0.1:
                    samples.setdefault(key, []).append((f,sec))
                if meta.get('complete') and meta.get('pixels',0)>0 and abs(meta['pixels']/(key[3]*key[4]*f)-1)<=0.1:
                    pixel_samples.setdefault((_image_pixel_key(key),f), []).append((meta['pixels'],sec))
            else: samples.setdefault(key, []).append((f,sec))
    total = known = matched = 0
    music_count = music_known = other_count = 0
    image_jobs = image_total = image_unknown = 0
    music_total = 0.0
    image_pixels = 0
    image_pixel_unknown = 0
    eta = 0.0
    preliminary = False
    # A terminal record can briefly coexist with its running record.
    done_runs = {(str(r[1].get('id')), r[1].get('started_at')) for r in done_rows.values() if r[1].get('id') and r[1].get('started_at')}
    active = [(row, True) for row in running_rows.values() if (str(row[1].get('id')), row[1].get('started_at')) not in done_runs] + [(row, False) for row in pending_rows.values()]
    ace_config = getattr(history,'resident',None)
    for row, running in active:
        key, f, fps, _ = details(row)
        family, _, _ = queue_music_request(row[1])
        if family:
            music_count += 1
            if f: music_total += f; music_known += 1
        elif queue_image_request(row[1])[0]:
            image_jobs += 1
            if f: image_total += int(f)
            else: image_unknown += 1
            if key and f: image_pixels += key[3]*key[4]*f
            else: image_pixel_unknown += 1
        elif f: total += f; known += 1
        else: other_count += 1
        candidates = samples.get(key, []) if key and f else []
        nearby_saved = []
        if history is not None and key and f:
            candidates, nearby_saved = history.lookup(key, f)
        args = row[1].get('args') or {}
        is_ace = row[1].get('type') == 'ace_music_flash_generate'
        config = json.dumps(args.get('config') or {}, sort_keys=True) if is_ace else None
        cold = config != ace_config
        ace_config = config if is_ace and args.get('keep_warm',True) and (family or args.get('action')=='load') else None
        legacy = False
        if not candidates and history is not None and family == 'ACE Music Flash' and key and f:
            candidates = history.legacy(key)
            legacy = preliminary = True
        exact = [sec for n,sec in candidates if n == f]
        if exact:
            estimate = median(exact)
            preliminary |= len(exact) < 2
        elif candidates and not (key and key[0] == 'image'):
            estimate = median([sec*f/n for n,sec in candidates])
            preliminary = True
        elif key and key[0] == 'image' and f:
            target = key[3]*key[4]*f
            # Avoid extreme extrapolation and batch-size changes; nearest pixel sizes first.
            nearby = [(p,sec) for p,sec in (nearby_saved or pixel_samples.get((_image_pixel_key(key),f),[])) if 0.25 <= target/p <= 4]
            if not nearby: continue
            nearby.sort(key=lambda x: abs(__import__('math').log(target/x[0])))
            estimate = median([sec*target/p for p,sec in nearby[:8]])
            preliminary = True
        else: continue
        if history is not None and family == 'ACE Music Flash' and not legacy:
            extra = history.startup(config, cold)
            if extra is None:
                preliminary = True
                if cold:
                    old = [sec for n,sec in history.legacy(key) if n==f]
                    if old: estimate = max(estimate,median(old))
                    else: continue
            else: estimate += extra
        if running:
            d = row[1]
            try: elapsed = max(0, datetime.now().timestamp()-datetime.fromisoformat(str(d.get('started_at'))).timestamp())
            except (ValueError,TypeError,OverflowError): elapsed = float(d.get('elapsed_sec') or 0)
            if elapsed >= estimate: continue  # Overrun: don't promise zero seconds.
            estimate -= elapsed
        eta += estimate; matched += 1
    count = len(active)
    if not count: return '0 frames remaining'
    parts = []
    if known: parts.append(f'{int(total):,} frames remaining' + (' (known)' if other_count else ''))
    if music_count:
        parts.append(f'{music_count} music jobs' + (f' ({int(music_total)//60}m {int(music_total)%60:02d}s requested' + (', partial)' if music_known < music_count else ')') if music_known else ''))
    if image_jobs:
        parts.append(f'{image_total:,} image' + ('s' if image_total != 1 else '') + ' remaining' + (f' (+ {image_unknown} jobs unknown)' if image_unknown else '') if image_total else f'{image_jobs} image jobs (count unknown)')
        if image_pixels: parts.append(f'{image_pixels/2073600:.1f} Full HD image equivalents' + (' (known)' if image_pixel_unknown else ''))
    if other_count: parts.append(f'{other_count} other jobs (workload unknown)')
    if matched:
        mins, secs = divmod(max(1, round(eta)),60)
        label = f'{mins}m {secs:02d}s' if mins else f'{secs}s'
        suffix = f' ({matched}/{count} jobs' + (', preliminary)' if preliminary else ')') if matched < count else (' (preliminary)' if preliminary else '')
        parts.append('ETA ~'+label+suffix)
    else: parts.append('ETA unknown')
    return ' | '.join(parts)


def can_duplicate_job(d, new_seed=False):
    """Only verified standalone formats; never clone batch/continuation jobs."""
    if not isinstance(d, dict): return False
    a = d.get('args')
    if not isinstance(a, dict): return False
    kind = d.get('type')
    if kind not in ('minimax_h3_generate', 'ideogram46_generate', 'ideogram4_generate', 'krea2_generate'):
        return False
    if any(a.get(k) for k in ('continue_last_result','continue_from_job_id','manual_continue_video','glue_results','music_clip_job','music_assembly','music_project_output','music_prompt_file')):
        return False
    old = a.get('outfile') or a.get('out_file')
    if not isinstance(old, str) or Path(old).suffix.lower() not in ('.mp4','.mkv','.mov','.webm','.png','.jpg','.jpeg','.webp'):
        return False
    for k in ('outfile','out_file','output_path','save_path','output'):
        if a.get(k) and a[k] != old: return False
    if kind == 'krea2_generate' and str(a.get('batch',1)) != '1': return False
    commands = [a[k] for k in ('cmd','ffmpeg_cmd') if k in a]
    if kind in ('minimax_h3_generate','krea2_generate') and not commands: return False
    for cmd in commands:
        if not isinstance(cmd,(list,tuple)) or not all(isinstance(t,str) for t in cmd): return False
        if any(t in ('--continue-video','--glue-source') or t.startswith(('--continue-video=','--glue-source=')) for t in cmd): return False
        # A known output path must be present in every executable command.
        out_flags = ('-o','--output','--output-path','--output_path','--output-file','--output_file','--out','--out-file','--out_file','--outfile','--save-path','--save_path','--output-video','--output_video','--output-image','--output_image')
        matches = [i for i,t in enumerate(cmd) if (t == old and i > 0 and cmd[i-1] in out_flags) or (t.partition('=')[0] in out_flags and t.partition('=')[2] == old)]
        if len(matches) != 1 or sum(t == old or (t.startswith('--') and t.partition('=')[2] == old) for t in cmd) != 1: return False
        if new_seed:
            if sum((t == '--seed' and i+1 < len(cmd) and not cmd[i+1].startswith('--')) or t.startswith('--seed=') for i,t in enumerate(cmd)) != 1: return False
    return not new_seed or a.get('seed') is not None or bool(commands)


def queue_prompt(d):
    a = d.get('args') or {}
    if not isinstance(a,dict): return ''
    for v in (a.get('prompt'), d.get('prompt'), a.get('positive_prompt')):
        if isinstance(v,str) and v.strip(): return v
    cmd = a.get('cmd') or a.get('ffmpeg_cmd') or []
    if isinstance(cmd,(list,tuple)):
        for i,t in enumerate(cmd):
            if t in ('--prompt','-p') and i+1 < len(cmd): return str(cmd[i+1])
            if isinstance(t,str) and t.startswith('--prompt='): return t.split('=',1)[1]
    return ''


def queue_notification_path(base):
    return Path(base) / 'presets' / 'setsave' / 'queue_notifications.json'


def play_queue_notification(path='', kind='complete'):
    import winsound
    if path and Path(path).is_file() and Path(path).suffix.lower() == '.wav':
        winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
    else:
        winsound.PlaySound('SystemHand' if kind == 'failure' else 'SystemAsterisk', winsound.SND_ALIAS | winsound.SND_ASYNC)
