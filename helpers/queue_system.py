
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
