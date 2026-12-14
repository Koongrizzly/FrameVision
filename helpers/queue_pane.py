from __future__ import annotations

# Extracted from framevision_app.py to reduce coupling between the Queue and other app systems.
# QueuePane is designed to be passive: MainWindow controls playback hooks and calls set_playback_active().

import json
import shutil
import time
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl, QFileSystemWatcher, QSize
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QListWidget, QListWidgetItem, QScrollArea, QSizePolicy, QMessageBox
)

# Collapsible sections used by the Queue tab (same widget as the Tools tab).
try:
    from helpers.tools_tab import CollapsibleSection as ToolsCollapsibleSection
except Exception:
    try:
        from tools_tab import CollapsibleSection as ToolsCollapsibleSection  # type: ignore
    except Exception:
        ToolsCollapsibleSection = None  # type: ignore

try:
    from helpers import state_persist
except Exception:
    state_persist = None

try:
    from helpers.worker_led import WorkerStatusWidget
except Exception:
    from worker_led import WorkerStatusWidget  # type: ignore

class QueuePane(QWidget):
    """
    Queue tab with vertical-only scrolling, responsive header (3 rows), worker LED, and live counters.
    """

    # --- Queue list limits ---

    MAX_PENDING_SHOW = 199

    # Finished queue records are kept intentionally tiny. Old finished JSONs
    # have caused global app/video-player slowdowns when they pile up.
    MAX_DONE_KEEP    = 10

    MAX_DONE_SHOW    = 10

    MAX_FAILED_KEEP  = 50

    MAX_FAILED_SHOW  = 50


    def __init__(self, main, ctx=None, parent=None):
        super().__init__(parent); self.main = main
        self.ctx = ctx or {}
        # Resolve dependencies from ctx or MainWindow to keep QueuePane passive
        try:
            _ctx = self.ctx if isinstance(self.ctx, dict) else {}
        except Exception:
            _ctx = {}
        self.config = _ctx.get("config", getattr(main, "config", {}))
        self.save_config = _ctx.get("save_config", getattr(main, "save_config", None))
        self.BASE = _ctx.get("BASE", getattr(main, "BASE", None))
        self.JOBS_DIRS = _ctx.get("JOBS_DIRS", getattr(main, "JOBS_DIRS", None))
        if self.BASE is None:
            self.BASE = Path.cwd()
        if not isinstance(self.JOBS_DIRS, dict) or not self.JOBS_DIRS:
            self.JOBS_DIRS = {
                "pending": self.BASE / "jobs" / "pending",
                "running": self.BASE / "jobs" / "running",
                "done": self.BASE / "jobs" / "done",
                "failed": self.BASE / "jobs" / "failed",
            }
        if not isinstance(self.config, dict):
            self.config = {}
        if not callable(self.save_config):
            try:
                self.save_config = lambda *a, **k: None
            except Exception:
                pass

        from PySide6.QtCore import QUrl, QFileSystemWatcher

        # Timers (keep internal refresh cadence intact)
        self.auto_timer = QTimer(self); self.auto_timer.setInterval(7500); self.auto_timer.timeout.connect(self.request_refresh)
        self.watch_timer = QTimer(self); self.watch_timer.setInterval(1300); self.watch_timer.timeout.connect(self.request_refresh)
        self.worker_timer = QTimer(self); self.worker_timer.setInterval(4500); self.worker_timer.timeout.connect(self._update_worker_led)

        # Optional safeguard: pause queue refreshing while video is playing.
        # MainWindow owns the QMediaPlayer signal and calls set_playback_active().
        self._q_refresh_paused_for_playback = False
        self._playback_active = False
        # Only refresh when the Queue tab is active/visible (prevents background refresh stutter).
        self._ui_active = False


        # Queue system and paths
        try:
            from helpers.queue_system import QueueSystem
        except Exception:
            from queue_system import QueueSystem
        self.qs = QueueSystem(self.BASE)

        # Startup safety cleanup: finished jobs are convenience history, not live queue state.
        # Keep only the latest few job JSONs so old finished records cannot slow down playback.
        try:
            self._startup_cleanup_finished_jobs(keep=int(getattr(self, "MAX_DONE_KEEP", 10)))
        except Exception:
            pass

        # Root layout and scroll container
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        # Fancy banner at the top of the Queue tab
        self.queue_banner = QLabel('Advanced Queue System')
        self.queue_banner.setObjectName('queueBanner')
        self.queue_banner.setAlignment(Qt.AlignCenter)
        self.queue_banner.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.queue_banner.setFixedHeight(45)
        self.queue_banner.setStyleSheet(
            "#queueBanner {"
            " font-size: 15px;"
            " font-weight: 600;"
            " padding: 8px 17px;"
            " border-radius: 12px;"
            " margin: 0 0 6px 0;"
            " color: #1a2500;"
            " background: qlineargradient("
            "   x1:0, y1:0, x2:1, y2:0,"
            "   stop:0 #d4ff66,"
            "   stop:0.5 #a9ff28,"
            "   stop:1 #7acb1f"
            " );"
            " letter-spacing: 0.5px;"
            "}"
        )
        root.addWidget(self.queue_banner)
        root.addSpacing(4)
        topw = QWidget()
        topw.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        grid = QGridLayout(topw)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)

        # Header layout: compact + balanced after hiding some legacy buttons.
        # Columns: [left controls] [left controls] [stretch spacer] [right status]
        try:
            grid.setColumnStretch(0, 0)
            grid.setColumnStretch(1, 0)
            grid.setColumnStretch(2, 1)
            grid.setColumnStretch(3, 0)
        except Exception:
            pass

        # Compact two-row toolbar; legacy actions remain callable.
        self.btn_refresh = QPushButton("Refresh", self)
        self.btn_reset_running = QPushButton("Move to Pending", self)
        self.btn_delete_sel = QPushButton("Delete Selected", self)
        for button in (self.btn_refresh, self.btn_reset_running, self.btn_delete_sel):
            button.hide()
        self.btn_pause_queue = QPushButton("Pause queue")
        self.btn_pause_queue.setToolTip("Finish the current job, then wait. Persists across restarts.")
        self.btn_mark_running_failed = QPushButton("Cancel running")
        self.btn_clear_pending = QPushButton("Clear pending")
        self.btn_retry_failed = QPushButton("Retry failed")
        self.btn_remove_done = QPushButton("Clear Finished")
        self.btn_remove_failed = QPushButton("Clear Failed")
        self.btn_clear_pending.setToolTip("Remove all pending job records, including hidden rows. Running jobs and media are untouched.")
        self.btn_retry_failed.setToolTip("Requeue active failed records using their original settings and output paths.")
        self.worker_status = WorkerStatusWidget()
        self.lbl_worker = self.worker_status.label
        for col in range(3):
            grid.setColumnStretch(col, 1)
        for row, buttons in enumerate(((self.btn_pause_queue, self.btn_mark_running_failed, self.btn_clear_pending),
                                       (self.btn_retry_failed, self.btn_remove_done, self.btn_remove_failed))):
            for col, button in enumerate(buttons):
                grid.addWidget(button, row, col)
        grid.addWidget(self.worker_status, 0, 3, 1, 1, Qt.AlignRight)
        from PySide6.QtWidgets import QMenu
        self.btn_queue_more = QPushButton("More…")
        more = QMenu(self.btn_queue_more)
        more.addAction("Refresh now", self.refresh)
        more.addAction("Cancel running and clear pending", self._cancel_everything)
        self.btn_queue_more.setMenu(more)
        grid.addWidget(self.btn_queue_more, 1, 3, 1, 1, Qt.AlignRight)
        self.btn_pause_queue.clicked.connect(self._toggle_queue_pause)
        self.btn_clear_pending.clicked.connect(self._clear_all_pending)
        self.btn_retry_failed.clicked.connect(self._retry_all_failed)
        self._sync_pause_button()

        # Legacy re-order buttons (kept for compatibility but hidden)
        self.btn_move_up = QPushButton("Move Upwards")
        self.btn_move_down = QPushButton("Move Down")
        self.btn_move_up.setVisible(False); self.btn_move_up.setEnabled(False)
        self.btn_move_down.setVisible(False); self.btn_move_down.setEnabled(False)

        # Row 3: Counters (left) · last refresh timestamp (right)
        self.counts = QLabel("Running 0 | Pending 0 | Done 0 | Failed 0")
        self.counts.setWordWrap(True)
        self.counts.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        counts_policy = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        counts_policy.setHeightForWidth(True)
        self.counts.setSizePolicy(counts_policy)
        # Reserve two readable lines even when the parent compresses the header.
        self.counts.setMinimumHeight(2 * self.counts.fontMetrics().lineSpacing() + 8)
        self.last_updated = QLabel("--:--")
        self.last_updated.setToolTip("Last queue update (not a live clock)")
        grid.addWidget(self.counts, 2, 0, 1, 3)
        grid.addWidget(self.last_updated, 2, 3, 1, 1, Qt.AlignRight)

        __import__("helpers.queue_widgets", fromlist=["install_queue_toggle_play_last"]).install_queue_toggle_play_last(
            self, grid, self.config, self.save_config, self.JOBS_DIRS["done"]
        )
        root.addWidget(topw)

        # Scroll area with sections
        sc = QScrollArea(); sc.setWidgetResizable(True); sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); sc.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        content = QWidget(); v = QVBoxLayout(content); v.setContentsMargins(0,0,0,0); v.setSpacing(8)

        self._install_phase3_sections(v)

        # Lists (5-row viewport, vertical only)
        self.lst_running = QListWidget(); self._apply_policies(self.lst_running)
        try:
            _h3 = 56*3 + 8
            self.lst_running.setMinimumHeight(_h3)
            self.lst_running.setMaximumHeight(_h3)
        except Exception:
            pass
        self.lst_pending = QListWidget(); self._apply_policies(self.lst_pending)
        self.lst_done = QListWidget(); self._apply_policies(self.lst_done)
        self.lst_failed = QListWidget(); self._apply_policies(self.lst_failed)

        sec_running = ToolsCollapsibleSection("Running", expanded=True)
        lay_sec_running = QVBoxLayout(); lay_sec_running.setContentsMargins(0,0,0,0); lay_sec_running.setSpacing(6)
        lay_sec_running.addWidget(self.lst_running)
        try:
            sec_running.setContentLayout(lay_sec_running)
        except Exception:
            # Fallback if API differs
            sec_running.content = QWidget(); sec_running.content.setLayout(lay_sec_running)
        v.addWidget(sec_running)
        sec_pending = ToolsCollapsibleSection("Pending", expanded=False)
        lay_sec_pending = QVBoxLayout(); lay_sec_pending.setContentsMargins(0,0,0,0); lay_sec_pending.setSpacing(6)
        lay_sec_pending.addWidget(self.lst_pending)
        try:
            sec_pending.setContentLayout(lay_sec_pending)
        except Exception:
            # Fallback if API differs
            sec_pending.content = QWidget(); sec_pending.content.setLayout(lay_sec_pending)
        v.addWidget(sec_pending)
        sec_done = ToolsCollapsibleSection("Finished", expanded=False)
        lay_sec_done = QVBoxLayout(); lay_sec_done.setContentsMargins(0,0,0,0); lay_sec_done.setSpacing(6)
        lay_sec_done.addWidget(self.lst_done)
        try:
            sec_done.setContentLayout(lay_sec_done)
        except Exception:
            # Fallback if API differs
            sec_done.content = QWidget(); sec_done.content.setLayout(lay_sec_done)
        v.addWidget(sec_done)
        sec_failed = ToolsCollapsibleSection("Failed", expanded=False)
        lay_sec_failed = QVBoxLayout(); lay_sec_failed.setContentsMargins(0,0,0,0); lay_sec_failed.setSpacing(6)
        lay_sec_failed.addWidget(self.lst_failed)
        try:
            sec_failed.setContentLayout(lay_sec_failed)
        except Exception:
            # Fallback if API differs
            sec_failed.content = QWidget(); sec_failed.content.setLayout(lay_sec_failed)
        v.addWidget(sec_failed)
        sc.setWidget(content); root.addWidget(sc)

        # File-system watcher for live counters + inserts (debounced <=5 Hz)
        self._fsw = QFileSystemWatcher(self)
        for k in ("pending","running","done","failed"):
            self._fsw.addPath(str(self.JOBS_DIRS[k]))
        self._debounce = QTimer(self); self._debounce.setInterval(180); self._debounce.setSingleShot(True)
        self._fsw.directoryChanged.connect(lambda _:
            (self._debounce.start() if (bool(getattr(self,'_ui_active',False)) and (not self._debounce.isActive())) else None)
        )
        self._debounce.timeout.connect(self._on_queue_changed)

        # Wire actions
        self.btn_refresh.clicked.connect(self.refresh)
        self.btn_remove_done.clicked.connect(self.clear_done)
        self.btn_remove_failed.clicked.connect(self.clear_failed)
        self.btn_move_up.clicked.connect(self.move_up)
        self.btn_move_down.clicked.connect(self.move_down)
        self.btn_delete_sel.clicked.connect(self.delete_selected)
        self.btn_reset_running.clicked.connect(self.recover_running_to_pending)
        self.btn_mark_running_failed.clicked.connect(self.cancel_running_jobs)

        # First refresh (no background timers until the tab is actually visible)
        try:
            self._ui_active = False
        except Exception:
            pass
        try:
            self._context_menu_open = False
        except Exception:
            pass
        self.refresh()
        # timers start in showEvent / start_auto() when the Queue tab becomes visible

    def _startup_cleanup_finished_jobs(self, keep: int = 10):
        """Delete old finished queue JSON records at startup, keeping newest N.

        This deletes only job metadata from jobs/done. It never deletes generated
        output media. Pending/running/failed queues are intentionally untouched.
        """
        try:
            keep = max(0, int(keep))
        except Exception:
            keep = 10
        done_dir = None
        try:
            done_dir = self.JOBS_DIRS.get("done") if isinstance(self.JOBS_DIRS, dict) else None
        except Exception:
            done_dir = None
        if done_dir is None:
            try:
                done_dir = Path(self.BASE) / "jobs" / "done"
            except Exception:
                return
        try:
            done_dir = Path(done_dir)
        except Exception:
            return
        if not done_dir.exists():
            return

        records = []
        try:
            for p in done_dir.glob("*.json"):
                try:
                    if not self._is_main_job_json(p):
                        continue
                    records.append((p.stat().st_mtime, p))
                except Exception:
                    continue
        except Exception:
            records = []

        if len(records) <= keep:
            try:
                self._last_startup_cleanup_msg = f"Queue startup cleanup: kept {len(records)} finished jobs, deleted 0 old finished job records. Output files untouched."
            except Exception:
                pass
            return

        try:
            records.sort(key=lambda item: item[0], reverse=True)
        except Exception:
            pass
        victims = [p for _ts, p in records[keep:]]
        deleted = 0
        for p in victims:
            try:
                p.unlink()
                deleted += 1
            except Exception:
                pass

        msg = f"Queue startup cleanup: kept {min(keep, len(records))} finished jobs, deleted {deleted} old finished job records. Output files untouched."
        try:
            self._last_startup_cleanup_msg = msg
        except Exception:
            pass
        try:
            print(msg)
        except Exception:
            pass
        try:
            logs_dir = Path(self.BASE) / "logs"
            logs_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with (logs_dir / "queue_startup_cleanup.log").open("a", encoding="utf-8") as f:
                f.write(f"[{stamp}] {msg}\n")
        except Exception:
            pass

    def _install_phase3_sections(self, layout):
        from PySide6.QtWidgets import QCheckBox, QFileDialog
        from helpers.queue_system import queue_notification_path, play_queue_notification
        self._notify_path = queue_notification_path(self.BASE)
        try:
            self._notify_settings = json.loads(self._notify_path.read_text(encoding='utf-8'))
            if not isinstance(self._notify_settings, dict): self._notify_settings = {}
        except (OSError, ValueError): self._notify_settings = {}
        section = ToolsCollapsibleSection('Notification settings', expanded=False)
        body = QVBoxLayout()
        self._notify_complete = QCheckBox('Play sound when queue finishes')
        self._notify_failure = QCheckBox('Play sound when a job fails')
        self._notify_complete.setChecked(bool(self._notify_settings.get('complete')))
        self._notify_failure.setChecked(bool(self._notify_settings.get('failure')))
        body.addWidget(self._notify_complete); body.addWidget(self._notify_failure)
        # Migrate the old shared custom sound to completion only.
        self._notify_settings.setdefault('complete_sound', self._notify_settings.get('sound') or '')
        self._notify_settings.setdefault('failure_sound', '')
        labels = {}
        def update_labels():
            for kind, label in labels.items():
                sound = str(self._notify_settings.get(kind + '_sound') or '')
                label.setText(Path(sound).name if sound else ('Default completion chime' if kind == 'complete' else 'Default error sound'))
                label.setToolTip(sound)
        def save(*_):
            self._notify_settings.update(complete=self._notify_complete.isChecked(), failure=self._notify_failure.isChecked())
            update_labels()
            try:
                self._notify_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self._notify_path.with_suffix('.tmp')
                tmp.write_text(json.dumps(self._notify_settings, indent=2), encoding='utf-8'); tmp.replace(self._notify_path)
            except OSError as exc:
                QMessageBox.warning(self, 'Queue notifications', str(exc))
        def pick(kind):
            name, _ = QFileDialog.getOpenFileName(self, 'Choose notification sound', str(self._notify_settings.get(kind + '_sound') or self.BASE), 'WAV audio (*.wav)')
            if name:
                self._notify_settings[kind + '_sound'] = name; save()
        def reset(kind):
            self._notify_settings[kind + '_sound'] = ''; save()
        def preview(kind):
            try: play_queue_notification(self._notify_settings.get(kind + '_sound',''), kind)
            except Exception as exc: QMessageBox.warning(self, 'Notification sound', str(exc))
        for kind, title in (('complete', 'Queue finished sound'), ('failure', 'Job failed sound')):
            body.addWidget(QLabel(title))
            row = QHBoxLayout()
            label = QLabel(); label.setWordWrap(True); labels[kind] = label
            row.addWidget(label, 1)
            choose = QPushButton('Choose WAV'); default = QPushButton('Default'); test = QPushButton('Test')
            row.addWidget(choose); row.addWidget(default); row.addWidget(test); body.addLayout(row)
            choose.clicked.connect(lambda checked=False, k=kind: pick(k))
            default.clicked.connect(lambda checked=False, k=kind: reset(k))
            test.clicked.connect(lambda checked=False, k=kind: preview(k))
        self._notify_complete.toggled.connect(save); self._notify_failure.toggled.connect(save)
        update_labels()
        section.setContentLayout(body); layout.addWidget(section)
        stats = ToolsCollapsibleSection('Session statistics', expanded=False)
        box = QVBoxLayout(); self._session_label = QLabel('Waiting for worker statistics…'); self._session_label.setWordWrap(True)
        box.addWidget(self._session_label)
        refresh = QPushButton('Refresh statistics'); refresh.clicked.connect(self._refresh_session_stats)
        box.addWidget(refresh); stats.setContentLayout(box); layout.addWidget(stats)
        self._refresh_session_stats()

    def _refresh_session_stats(self):
        if not hasattr(self, '_session_label'): return
        try:
            d = json.loads((Path(self.BASE)/'presets'/'setsave'/'queue_worker_session.json').read_text(encoding='utf-8'))
            sec = int(d.get('render_seconds',0)); h, rem = divmod(sec,3600); m, ss = divmod(rem,60)
            text = (f"Worker session since {d.get('started_at','?')}\n"
                    f"Completed: {d.get('completed',0):,}  |  Failed: {d.get('failed',0):,}  |  Cancelled: {d.get('cancelled',0):,}\n"
                    f"Processing time: {h}h {m:02d}m {ss:02d}s  |  Images reported: {d.get('images',0):,}\n"
                    f"Completed video jobs: {d.get('video_jobs',0):,}  |  Cumulative requested frames: {d.get('video_frames',0):,}\n"
                    f"Video duration: {format(d.get('output_seconds',0),'.1f')+'s (actual output)' if d.get('output_duration_known') else (format(d.get('video_seconds',0),'.1f')+'s (requested)' if d.get('video_duration_known') else 'Unknown')}\n"
                    "Output frames: " + (f"{d.get('output_frames',0):,} confirmed + {d.get('estimated_output_frames',0):,} estimated" if d.get('output_frames_known') or d.get('output_frames_estimated') else 'Unknown'))
            if d.get('output_duration_known'):
                text += f"\nDuration coverage: {d.get('output_duration_known',0)}/{d.get('output_videos',0)} detected files"
            elif d.get('video_duration_known'):
                text += f"\nDuration coverage: {d.get('video_duration_known',0)}/{d.get('video_jobs',0)} jobs (requested)"
            if d.get('output_duration_known') and d.get('render_seconds',0):
                text += f"\nOutput seconds per processing minute: {60*d['output_seconds']/d['render_seconds']:.2f} (all jobs)"
        except (OSError, ValueError, TypeError): text = 'Waiting for updated worker statistics. Restart the worker after installing.'
        if self._session_label.text() != text: self._session_label.setText(text)

    def _apply_policies(self, w: QListWidget):
        try:
            w.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            w.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            min_h = 56 * 5 + 8  # ~5 rows
            w.setMinimumHeight(min_h)
            w.setMaximumHeight(16777215)
        except Exception:
            pass


    def _is_main_job_json(self, p: Path) -> bool:
        name = p.name
        if not name.endswith(".json"):
            return False
        if name.endswith(".progress.json") or name.endswith(".json.progress") or name.endswith(".meta.json") or name.startswith("_"):
            return False
        return True


    def _populate(self, folder: Path, widget: QListWidget, status: str):
        from helpers.queue_widgets import JobRowWidget
        def _safe_job_row(_p: Path, _status: str):
            try:
                return JobRowWidget(str(_p), _status)
            except Exception as e:
                # Fallback row to avoid "invisible jobs" when JobRowWidget cannot render a job.
                try:
                    from PySide6.QtWidgets import QWidget, QHBoxLayout, QLabel
                    fb = QWidget()
                    lay = QHBoxLayout(fb)
                    lay.setContentsMargins(8, 6, 8, 6)
                    lay.addWidget(QLabel(_p.name))
                    lay.addStretch(1)
                    lay.addWidget(QLabel(f"[row error] {type(e).__name__}"))
                    return fb
                except Exception:
                    return QWidget()
        # In-place diff to minimize flicker
        try:
            from PySide6.QtCore import QUrl, Qt
        except Exception:
            pass
        existing_keys = {}
        try:
            for i in range(widget.count()):
                it = widget.item(i)
                key = it.data(Qt.UserRole) if 'Qt' in globals() else None
                w = widget.itemWidget(it) if key is None else None
                if not key and w is not None:
                    key = getattr(w, 'path', None) or getattr(w, 'job_path', None) or getattr(w, 'json_path', None)
                if key:
                    existing_keys[str(key)] = i
        except Exception:
            existing_keys = {}
        
        # Build desired file list first (path + sort key)
        files = []
        workload_rows = {}
        try:
            # IMPORTANT: reading/parsing hundreds of JSONs on every refresh will hitch video playback.
            # For Done/Failed buckets we preselect the newest candidates by mtime and only parse that subset.
            paths = []
            try:
                for p in folder.glob('*.json'):
                    name = p.name
                    if (name.endswith('.progress.json') or name.endswith('.json.progress') or name.endswith('.progress')
                        or name.endswith('.meta.json') or name.startswith('_')):
                        continue
                    paths.append(p)
            except Exception:
                paths = []

            if status in ("done", "failed"):
                try:
                    show_n = int(getattr(self, "MAX_DONE_SHOW", 20))
                except Exception:
                    show_n = 20
                pre_n = max(50, show_n * 3)
                try:
                    paths.sort(key=lambda _p: _p.stat().st_mtime, reverse=True)
                except Exception:
                    pass
                paths = paths[:pre_n]

            for p in paths:
                name = p.name
                try:
                    d = json.loads(p.read_text(encoding='utf-8') or '{}')
                    if not isinstance(d, dict) or (not d.get('type')):
                        continue
                    # Some jobs (e.g., tools jobs, planner lock, lightweight helpers) may not have 'input' or 'frames'.
                    # Only skip "truly empty" jobs that have no actionable args and no output intent.
                    try:
                        _t = str(d.get('type') or '').strip()
                        _args = d.get('args') if isinstance(d.get('args'), dict) else {}
                        _has_payload = bool(d.get('input') or d.get('frames'))
                        _looks_like_tools = _t.startswith('tools_') or _t in ('tools_ffmpeg',)
                        _has_cmd = bool(_args.get('ffmpeg_cmd') or _args.get('cmd') or _args.get('command'))
                        _has_out = bool(_args.get('outfile') or d.get('out_dir') or _args.get('out_dir') or d.get('produced'))
                        if (not _has_payload) and (not _looks_like_tools) and (not _has_cmd) and (not _has_out) and (_t != 'txt2img'):
                            continue
                    except Exception:
                        continue
                except Exception:
                    continue
                sort_ts = p.stat().st_mtime
                try:
                    from datetime import datetime
                    def _parse(s):
                        if not s: return None
                        for fmt in ("%Y-%m-%d %H:%M:%S","%Y-%m-%d %H:%M:%S.%f"):
                            try:
                                return datetime.strptime(s, fmt).timestamp()
                            except Exception:
                                pass
                        return None
                    if status == "pending":
                        # For pending jobs, always sort by file mtime so manual reordering (mtime swaps) is reflected.
                        pass
                    elif status == "running":
                        sort_ts = _parse(d.get("started_at")) or sort_ts
                    elif status in ("done","failed"):
                        sort_ts = _parse(d.get("finished_at")) or sort_ts
                except Exception:
                    pass
                files.append((sort_ts, p))
                if status in ("pending", "running", "done"):
                    workload_rows[p] = (None, d)
        except Exception:
            files = []

        
        if status in ("pending", "running", "done"):
            if not hasattr(self, "_workload_rows"): self._workload_rows = {}
            self._workload_rows[status] = workload_rows

        # Apply per-status limits (keep vs show) and stable ordering (newest first)
        max_keep = None
        max_show = None
        if status == "pending":
            max_show = getattr(self, "MAX_PENDING_SHOW", 199)
        elif status == "done":
            max_keep = getattr(self, "MAX_DONE_KEEP", 50)
            max_show = getattr(self, "MAX_DONE_SHOW", 50)
        elif status == "failed":
            max_keep = getattr(self, "MAX_FAILED_KEEP", 50)
            max_show = getattr(self, "MAX_FAILED_SHOW", 50)

        if files:
            try:
                files_sorted = sorted(files, key=lambda t_p: t_p[0], reverse=(status != "pending"))
            except Exception:
                files_sorted = list(files)
        else:
            files_sorted = []

        # For finished/failed queues, prune/move extra JSON files on disk.
        # When "Auto clean-up queue" is enabled, we *move* old job JSONs to:
        #   (root)\jobs\done\old_jobs
        # and we start doing so slightly before hitting the max, to keep the UI fast.
        if max_keep is not None and status in ("done", "failed"):
            try:
                auto_cleanup = bool(self.config.get("queue_auto_cleanup", False))
            except Exception:
                auto_cleanup = False

            if auto_cleanup and not (status == "done" and int(max_keep or 0) <= 10):
                try:
                    # Start cleanup slightly before hitting the max.
                    # Done: allow up to (max_keep - 2) then remove a batch of 10 so we drop to ~38-39.
                    # Failed: keep gentler cleanup so errors remain visible.
                    if status == "done":
                        trigger_at = max(1, int(max_keep) - 25)  # e.g. 50 -> start at 48
                        max_per_refresh = 5
                    else:
                        trigger_at = max(1, int(max_keep) - 5)  # e.g. 50 -> start at 49
                        max_per_refresh = 3
                except Exception:
                    trigger_at = max_keep
                    max_per_refresh = 3

                moved = 0
                # Only kick in when we reach the trigger threshold.
                if files_sorted and (len(files_sorted) >= int(trigger_at)):
                    try:
                        import shutil as _shutil
                        import time as _time
                        old_dir = (self.BASE / "jobs" / "done" / "old_jobs")
                        old_dir.mkdir(parents=True, exist_ok=True)

                        # Move the oldest jobs first (files_sorted is newest-first).
                        while files_sorted and moved < int(max_per_refresh):
                            victim = files_sorted[-1][1]
                            if victim is None:
                                break
                            try:
                                dest = old_dir / victim.name
                                if dest.exists():
                                    dest = old_dir / f"{victim.stem}_{int(_time.time())}{victim.suffix}"
                                _shutil.move(str(victim), str(dest))
                                files_sorted.pop(-1)
                                moved += 1
                            except Exception:
                                break
                    except Exception:
                        pass

            else:
                # Legacy behavior: hard-delete beyond max_keep
                if len(files_sorted) > max_keep:
                    try:
                        for _ts, p in files_sorted[max_keep:]:
                            try:
                                p.unlink()
                            except Exception:
                                pass
                    except Exception:
                        pass

        if max_show is not None and len(files_sorted) > max_show:
            files = files_sorted[:max_show]
        else:
            files = files_sorted


        # --- Pending safety rebuild ---
        # Qt/PySide can hard-crash (access violation) if we reorder QListWidgetItems that have
        # setItemWidget() row widgets attached. Pending order changes (move up/down) require
        # re-sorting, so for pending we rebuild the list from scratch in a widget-safe way.
        if str(status).lower() == "pending":
            try:
                from PySide6.QtCore import Qt
            except Exception:
                Qt = None  # type: ignore

            # 1) Clear existing items safely: detach row widgets before removing items.
            try:
                i = widget.count() - 1
                while i >= 0:
                    it_old = widget.item(i)
                    try:
                        w_old = widget.itemWidget(it_old)
                    except Exception:
                        w_old = None
                    if w_old is not None:
                        try:
                            widget.removeItemWidget(it_old)
                        except Exception:
                            pass
                        try:
                            w_old.setParent(None)
                        except Exception:
                            pass
                        try:
                            w_old.deleteLater()
                        except Exception:
                            pass
                    try:
                        widget.takeItem(i)
                    except Exception:
                        # Worst-case fallback
                        try:
                            widget.clear()
                        except Exception:
                            pass
                        break
                    i -= 1
            except Exception:
                try:
                    widget.clear()
                except Exception:
                    pass

            # 2) Rebuild in the desired order.
            for _idx, (_ts, p) in enumerate(files):
                it = QListWidgetItem("")
                w = _safe_job_row(p, status)
                try:
                    hint = w.sizeHint()
                    if hint.height() < 56:
                        hint.setHeight(56)
                    it.setSizeHint(hint)
                except Exception:
                    try:
                        it.setSizeHint(w.sizeHint())
                    except Exception:
                        pass

                try:
                    widget.addItem(it)
                except Exception:
                    # fallback
                    try:
                        widget.insertItem(_idx, it)
                    except Exception:
                        pass

                try:
                    widget.setItemWidget(it, w)
                except Exception:
                    pass

                try:
                    if Qt is not None:
                        it.setData(Qt.UserRole, str(p))
                except Exception:
                    pass

                # Wire pending order change → safe refresh (debounced, queued).
                try:
                    if hasattr(w, "queueOrderChanged"):
                        from PySide6.QtCore import QTimer
                        w.queueOrderChanged.connect(lambda *a: QTimer.singleShot(0, self.request_refresh))
                except Exception:
                    pass

            return

        # Remove stale items not in target set (in-place, from bottom)
        try:
            from PySide6.QtCore import QUrl, Qt
            target = {str(p) for _, p in files}
            i = widget.count() - 1
            while i >= 0:
                it = widget.item(i)
                key = None
                try:
                    key = it.data(Qt.UserRole)
                except Exception:
                    key = None
                if key is None:
                    w = widget.itemWidget(it)
                    key = getattr(w, 'path', None) if w is not None else None
                if (key is None) or (str(key) not in target):
                    widget.takeItem(i)
                i -= 1
        except Exception:
            pass

        
        # Add or refresh rows (preserve order by newest first) — and **reposition** to keep newest on top live.
        for idx, (_ts, p) in enumerate(files):
            try:
                from PySide6.QtCore import QUrl, Qt
            except Exception:
                pass

            found = False
            found_item = None
            found_widget = None
            found_row = None

            # Locate existing row for this path (if any)
            try:
                for _i in range(widget.count()):
                    _it = widget.item(_i)
                    _key = _it.data(Qt.UserRole)
                    if _key is None:
                        _w = widget.itemWidget(_it)
                        _key = getattr(_w, 'path', None) if _w is not None else None
                    if str(_key) == str(p):
                        found = True
                        found_item = _it
                        found_widget = widget.itemWidget(_it)
                        found_row = _i
                        break
            except Exception:
                found = False

            if found:
                # Refresh existing row's contents only for live/mutable queues.
                # Done/Failed rows are immutable; refreshing them repeatedly re-reads JSON,
                # re-resolves output media, may scan output folders, and can generate thumbnails.
                # That work happens on the GUI thread and was a major source of video-player stutter
                # when the finished queue grew.
                if str(status).lower() in ("running", "pending", "queued"):
                    try:
                        if hasattr(found_widget, 'refresh'):
                            found_widget.refresh()
                    except Exception:
                        pass
                # Reposition item if order changed
                try:
                    if found_row is not None and found_row != idx:
                        it_take = widget.takeItem(found_row)
                        # Reinsert at the correct index and reattach the widget
                        widget.insertItem(idx, it_take)
                        if found_widget is not None:
                            widget.setItemWidget(it_take, found_widget)
                        try:
                            it_take.setData(Qt.UserRole, str(p))
                        except Exception:
                            pass
                except Exception:
                    pass
                continue

            # If not found, create a new row and insert at the correct position
            it = QListWidgetItem("")
            w = _safe_job_row(p, status)
            try:
                hint = w.sizeHint()
                if hint.height() < 56:
                    from PySide6.QtCore import QUrl, QSize
                    hint.setHeight(56)
                it.setSizeHint(hint)
            except Exception:
                it.setSizeHint(w.sizeHint())
            try:
                widget.insertItem(idx, it)
            except Exception:
                widget.addItem(it)  # fallback
            widget.setItemWidget(it, w)
            try:
                from PySide6.QtCore import QUrl, Qt
                it.setData(Qt.UserRole, str(p))
            except Exception:
                pass


    def set_playback_active(self, playing: bool):
        """Called by MainWindow when the internal video player starts/stops.

        QueuePane never reaches into the media player directly; it only pauses/resumes
        its own timers based on this flag (if enabled in config).
        """
        try:
            self._playback_active = bool(playing)
        except Exception:
            self._playback_active = False

        try:
            try:
                _pause_on_play = bool(self.config.get("queue_pause_refresh_while_playing", True))
            except Exception:
                _pause_on_play = True

            if not _pause_on_play:
                # Safeguard disabled: ensure we are not stuck paused from a previous session.
                if bool(getattr(self, "_q_refresh_paused_for_playback", False)):
                    self._q_refresh_paused_for_playback = False
                    self.start_auto()
                return

            if self._playback_active:
                self._q_refresh_paused_for_playback = True
                if bool(getattr(self, '_ui_active', False)):
                    self.stop_auto()
            else:
                if bool(getattr(self, "_q_refresh_paused_for_playback", False)):
                    self._q_refresh_paused_for_playback = False
                    if bool(getattr(self, '_ui_active', False)):
                        self.start_auto()
        except Exception:
            pass

    def _is_video_playing(self) -> bool:
        """Best-effort check of the internal player state.

        This is a safety net: if signal wiring breaks after a VideoPane rebuild,
        we still avoid queue refresh while the user is watching a video.
        """
        try:
            from PySide6.QtMultimedia import QMediaPlayer as _QMP
            v = getattr(self.main, "video", None)
            p = getattr(v, "player", None) if v is not None else None
            if p is None:
                return False
            return (p.playbackState() == _QMP.PlayingState)
        except Exception:
            return False

    def _enter_context_menu(self):
        """Called by row widgets before opening a right-click menu."""
        try:
            self._context_menu_open = True
        except Exception:
            pass
        # Stop timers immediately; rebuilds during menu.exec() can close the menu.
        try:
            self.auto_timer.stop()
        except Exception:
            pass
        try:
            self.watch_timer.stop()
        except Exception:
            pass
        try:
            self.worker_timer.stop()
        except Exception:
            pass

    def _exit_context_menu(self):
        """Called by row widgets after a right-click menu closes."""
        try:
            self._context_menu_open = False
        except Exception:
            pass
        # Resume only if we are visible and not paused for playback.
        try:
            if bool(getattr(self, "_ui_active", False)) and (not bool(getattr(self, "_q_refresh_paused_for_playback", False))):
                self.start_auto()
        except Exception:
            pass

    def showEvent(self, e):
        try:
            super().showEvent(e)
        except Exception:
            pass
        # Queue tab became visible: enable auto refresh.
        try:
            self._ui_active = True
        except Exception:
            pass
        try:
            self.start_auto()
        except Exception:
            try:
                self.request_refresh()
            except Exception:
                pass

    def hideEvent(self, e):
        # Queue tab hidden: stop background activity.
        try:
            self._ui_active = False
        except Exception:
            pass
        try:
            self.stop_auto()
        except Exception:
            pass
        try:
            super().hideEvent(e)
        except Exception:
            pass


    def request_refresh(self):
        try:
            # If the Queue tab isn't active, ignore background filesystem/timer signals.
            if not bool(getattr(self, '_ui_active', False)):
                return
            # Pause refresh while a right-click context menu is open (prevents menu closing / selection jumps).
            if bool(getattr(self, '_context_menu_open', False)):
                return
            # Optional safeguard: pause queue refresh while video is playing (prevents playback stutter).
            try:
                _pause_on_play = bool(self.config.get("queue_pause_refresh_while_playing", True))
            except Exception:
                _pause_on_play = True

            if _pause_on_play:
                # If video is currently playing, keep the queue refresh paused.
                # (This is robust against VideoPane rebuilding the QMediaPlayer instance.)
                playing_now = bool(getattr(self, '_playback_active', False))
                try:
                    if hasattr(self, '_is_video_playing'):
                        playing_now = playing_now or bool(self._is_video_playing())
                except Exception:
                    pass

                if playing_now:
                    try:
                        if not bool(getattr(self, "_q_refresh_paused_for_playback", False)):
                            self._q_refresh_paused_for_playback = True
                            self.stop_auto()
                    except Exception:
                        pass
                    return

                # If we were paused due to playback but the player isn't playing now, unpause.
                if bool(getattr(self, "_q_refresh_paused_for_playback", False)):
                    try:
                        self._q_refresh_paused_for_playback = False
                        self.start_auto()
                    except Exception:
                        pass
            else:
                # Safeguard disabled: ensure we are not stuck in a paused state.
                if bool(getattr(self, "_q_refresh_paused_for_playback", False)):
                    try:
                        self._q_refresh_paused_for_playback = False
                        self.start_auto()
                    except Exception:
                        pass


            # Debounce/coalesce refresh calls

            if not hasattr(self, '_refresh_coalesce'):

                from PySide6.QtCore import QUrl, QTimer

                self._refresh_coalesce = QTimer(self)

                self._refresh_coalesce.setSingleShot(True)

                self._refresh_coalesce.setInterval(350)

                self._refresh_coalesce.timeout.connect(self._do_refresh)

            try:
                if not self._refresh_coalesce.isActive():
                    self._refresh_coalesce.start()
            except Exception:
                self._refresh_coalesce.start()

        except Exception:

            # Fallback: direct refresh

            self.refresh()


    def _do_refresh(self):

        try:

            self.refresh()

        except Exception:

            pass
    def refresh(self):
        # Avoid UI hitches: block repaints while we rebuild lists.
        try:
            if bool(getattr(self, "_context_menu_open", False)):
                return
        except Exception:
            pass

        try:
            _pause_on_play = bool(self.config.get("queue_pause_refresh_while_playing", True))
        except Exception:
            _pause_on_play = True

        if _pause_on_play:
            try:
                playing_now = bool(getattr(self, "_playback_active", False))
                try:
                    if hasattr(self, "_is_video_playing"):
                        playing_now = playing_now or bool(self._is_video_playing())
                except Exception:
                    pass
                if playing_now:
                    return
            except Exception:
                pass

        try:
            self.setUpdatesEnabled(False)
            for _lst in (getattr(self, "lst_running", None), getattr(self, "lst_pending", None),
                         getattr(self, "lst_done", None), getattr(self, "lst_failed", None)):
                try:
                    if _lst is not None:
                        _lst.setUpdatesEnabled(False)
                except Exception:
                    pass

            self._populate(self.JOBS_DIRS['running'], self.lst_running, 'running')
            self._populate(self.JOBS_DIRS['pending'], self.lst_pending, 'pending')
            self._populate(self.JOBS_DIRS['done'], self.lst_done, 'done')
            self._populate(self.JOBS_DIRS['failed'], self.lst_failed, 'failed')
            self._update_counts_label()
            self._refresh_session_stats()
            self._update_worker_led()
            try:
                from datetime import datetime as _dt
                if hasattr(self, 'last_updated'):
                    self.last_updated.setText(_dt.now().strftime("%H:%M"))
            except Exception:
                pass
        finally:
            try:
                for _lst in (getattr(self, "lst_running", None), getattr(self, "lst_pending", None),
                             getattr(self, "lst_done", None), getattr(self, "lst_failed", None)):
                    try:
                        if _lst is not None:
                            _lst.setUpdatesEnabled(True)
                    except Exception:
                        pass
                self.setUpdatesEnabled(True)
            except Exception:
                pass

    def _update_counts_label(self):
        try:
            r = sum(1 for pth in self.JOBS_DIRS["running"].glob("*.json") if self._is_main_job_json(pth))
            p = sum(1 for pth in self.JOBS_DIRS["pending"].glob("*.json") if self._is_main_job_json(pth))
            d = sum(1 for pth in self.JOBS_DIRS["done"].glob("*.json") if self._is_main_job_json(pth))
            f = sum(1 for pth in self.JOBS_DIRS["failed"].glob("*.json") if self._is_main_job_json(pth))
            done_show = getattr(self, "MAX_DONE_SHOW", 20)
            done_txt = f"Done {d}" if d <= done_show else f"Done {d} (showing {done_show})"
            self.counts.setText(f"Running {r} | Pending {p} | {done_txt} | Failed {f}")
            from helpers.queue_system import queue_workload_text
            rows = getattr(self, "_workload_rows", {})
            workload = queue_workload_text(rows.get("pending", {}), rows.get("done", {}), rows.get("running", {}))
            if workload: self.counts.setText(self.counts.text() + " | " + workload)
        except Exception:
            self.counts.setText("Running ? | Pending ? | Done ? | Failed ?")

    def _watch_tick(self):
        try:
            self.request_refresh()
        except Exception:
            pass

    def _on_queue_changed(self):
        # Use debounced refresh to avoid thrash
        self.request_refresh()

    # --- Queue actions (filesystem-based; minimal and safe) ---
    def _selected_job_path(self):
        # Return (bucket, Path) for the currently selected row; None if nothing selected
        try_lists = [
            ("running", self.lst_running),
            ("pending", self.lst_pending),
            ("done", self.lst_done),
            ("failed", self.lst_failed),
        ]
        for bucket, lst in try_lists:
            it = lst.currentItem()
            if it is None:
                continue
            try:
                w = lst.itemWidget(it)
                p = Path(getattr(w, "path", "") or getattr(w, "job_path", ""))
                if p and p.exists():
                    return bucket, p
            except Exception:
                pass
        return None, None

    def clear_done(self):
        try:
            for p in list(self.JOBS_DIRS["done"].glob("*.json")):
                try: p.unlink()
                except Exception: pass
        except Exception:
            pass
        self.refresh()

    def clear_failed(self):
        try:
            try:
                self.qs.remove_failed()
            except Exception:
                for p in list(self.JOBS_DIRS["failed"].glob("*.json")):
                    try: p.unlink()
                    except Exception: pass
        except Exception:
            pass
        self.refresh()

    def clear_done_failed(self):
        try:
            try:
                self.qs.clear_finished_failed()
            except Exception:
                for p in list(self.JOBS_DIRS["done"].glob("*.json")):
                    try: p.unlink()
                    except Exception: pass
                for p in list(self.JOBS_DIRS["failed"].glob("*.json")):
                    try: p.unlink()
                    except Exception: pass
        except Exception:
            pass
        self.refresh()

    def delete_selected(self):
        bucket, p = self._selected_job_path()
        if not p:
            return
        try:
            p.unlink()
        except Exception:
            pass
        self.refresh()

    def move_up(self):
        bucket, p = self._selected_job_path()
        if bucket != "pending" or not p:
            return
        try:
            now = time.time()
            os.utime(p, (now, now + 60))
        except Exception:
            pass
        self.refresh()

    def move_down(self):
        bucket, p = self._selected_job_path()
        if bucket != "pending" or not p:
            return
        try:
            now = time.time()
            os.utime(p, (now, now - 60))
        except Exception:
            pass
        self.refresh()

    def recover_running_to_pending(self):
        bucket, p = self._selected_job_path()
        if bucket != "running" or not p:
            return
        try:
            dest = self.JOBS_DIRS["pending"] / p.name
            try:
                d = json.loads(p.read_text(encoding="utf-8") or "{}")
                for k in ("started_at","finished_at","ended_at","duration_sec","error"):
                    if k in d: d.pop(k, None)
                p.write_text(json.dumps(d, ensure_ascii=False, indent=2))
            except Exception:
                pass
            import shutil as _shutil
            _shutil.move(str(p), str(dest))
            try:
                self.qs.nudge_pending()
            except Exception:
                pass
        except Exception:
            pass
        self.refresh()


    def cancel_running_jobs(self):
        """Cancel selected running job(s) (or all running jobs if none selected).

        This mirrors the Running-row right-click 'Cancel job' action:
          - Write <job>.json.cancel marker
          - Set job['cancel_requested'] = True

        The worker is responsible for killing the underlying process and moving the job to failed.
        """
        try:
            from pathlib import Path
            from PySide6.QtCore import Qt
        except Exception:
            Path = None
            Qt = None

        paths = []
        # Prefer selected items in the Running list
        try:
            if Qt is not None:
                for it in self.lst_running.selectedItems():
                    k = it.data(Qt.UserRole)
                    if k:
                        paths.append(Path(str(k)))
        except Exception:
            paths = []

        # Fallback: cancel all running jobs
        if not paths:
            try:
                paths = [p for p in self.JOBS_DIRS["running"].glob("*.json")
                         if getattr(self, "_is_main_job_json", lambda x: True)(p)]
            except Exception:
                paths = []

        for p in paths:
            try:
                if not p or (not p.exists()):
                    continue
            except Exception:
                continue

            # Marker file: <job>.json.cancel
            try:
                marker = p.with_suffix(p.suffix + ".cancel")
                marker.write_text("cancel", encoding="utf-8")
            except Exception:
                pass

            # JSON flag: cancel_requested = True
            try:
                d = {}
                try:
                    d = json.loads(p.read_text(encoding="utf-8") or "{}")
                except Exception:
                    d = {}
                d["cancel_requested"] = True
                try:
                    p.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
                except Exception:
                    p.write_text(json.dumps(d, ensure_ascii=False, indent=2))
            except Exception:
                pass

        self.refresh()


    def mark_running_failed(self):
        bucket, p = self._selected_job_path()
        if bucket != "running" or not p:
            return
        try:
            d = {}
            try:
                d = json.loads(p.read_text(encoding="utf-8") or "{}")
            except Exception:
                d = {}
            try:
                from datetime import datetime
                d["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            except Exception:
                pass
            d["error"] = d.get("error") or "Manually marked as failed"
            p.write_text(json.dumps(d, ensure_ascii=False, indent=2))
            import shutil as _shutil
            dest = self.JOBS_DIRS["failed"] / p.name
            _shutil.move(str(p), str(dest))
        except Exception:
            pass
        self.refresh()

    def _sync_pause_button(self):
        paused = self.qs.is_paused()
        self.btn_pause_queue.setText("Resume queue" if paused else "Pause queue")
        self.btn_pause_queue.setToolTip("Queue paused: no new jobs will start. Click to resume." if paused else
                                       "Finish the current job, then wait. Persists across restarts.")

    def _toggle_queue_pause(self):
        try:
            self.qs.set_paused(not self.qs.is_paused())
            self._sync_pause_button()
        except OSError as exc:
            QMessageBox.warning(self, "Queue pause", str(exc))

    def _clear_all_pending(self):
        self._bulk_clear(False)

    def _cancel_everything(self):
        self._bulk_clear(True)

    def _bulk_clear(self, cancel_running):
        paths = self.qs.job_paths("pending")
        running = self.qs.job_paths("running") if cancel_running else []
        if not paths and not running:
            return
        detail = f"Remove {len(paths)} pending job(s)? Generated media will not be deleted."
        if cancel_running:
            detail += " All running jobs will also receive a cancellation request. The queue will remain paused."
        else:
            detail += " The current running job will not be cancelled."
        if QMessageBox.question(self, "Clear queue", detail, QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            if cancel_running:
                self.qs.set_paused(True)
                self._sync_pause_button()
            count = self.qs.clear_pending_paths(paths)
            if cancel_running:
                for path in self.qs.job_paths("running"):
                    try:
                        path.with_suffix(path.suffix + ".cancel").write_text("cancel", encoding="utf-8")
                    except OSError:
                        pass
            if count != len(paths):
                QMessageBox.information(self, "Clear queue", f"Removed {count} of {len(paths)} pending records. Some may already have started or been removed.")
        except OSError as exc:
            QMessageBox.warning(self, "Clear queue", str(exc))
        self.refresh()

    def _retry_all_failed(self):
        paths = self.qs.job_paths("failed")
        if not paths:
            return
        if QMessageBox.question(self, "Retry failed", f"Retry {len(paths)} failed job(s) with their original settings and output paths? Existing partial outputs may be overwritten. Archived jobs are excluded.", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        count = self.qs.retry_failed_paths(paths)
        if count != len(paths):
            QMessageBox.information(self, "Retry failed", f"Requeued {count} of {len(paths)} jobs. Other records could not be read or had conflicting names.")
        self.refresh()

    def _update_worker_led(self):
        self._sync_pause_button()
        try:
            try:
                running_count = sum(1 for pth in self.JOBS_DIRS["running"].glob("*.json")
                                    if getattr(self, "_is_main_job_json", lambda p: True)(pth))
            except Exception:
                running_count = 0

            import time
            hb = globals().get('HEARTBEAT_PATH', self.BASE / 'logs' / 'worker_heartbeat.txt')
            age = None
            if hb.exists():
                try:
                    age = time.time() - hb.stat().st_mtime
                except Exception:
                    age = None

            if running_count > 0:
                self.worker_status.set_state("running", f"{running_count} active job(s)")
            elif age is not None and age < 12.0:
                self.worker_status.set_state("idle", f"Heartbeat {int(age)}s ago")
            elif age is not None:
                self.worker_status.set_state("stopped", f"No heartbeat for {int(age)}s")
            else:
                self.worker_status.set_state("stopped", "No heartbeat file")
        except Exception as e:
            try:
                self.worker_status.set_state("error", str(e))
            except Exception:
                pass
    def stop_auto(self):
        try:
            self.auto_timer.stop()
        except Exception:
            pass
        try:
            self.watch_timer.stop()
        except Exception:
            pass
        try:
            self.worker_timer.stop()
        except Exception:
            pass

    def start_auto(self):
        # Start/Restart timers safely and schedule a debounced refresh
        try:
            self._ui_active = True
        except Exception:
            pass

        # Respect context-menu + playback pause flags
        try:
            if bool(getattr(self, '_context_menu_open', False)):
                return
        except Exception:
            pass
        try:
            if bool(getattr(self, '_q_refresh_paused_for_playback', False)):
                return
        except Exception:
            pass

        try:
            self.auto_timer.start()
        except Exception:
            pass
        try:
            self.watch_timer.start()
        except Exception:
            pass
        try:
            self.worker_timer.start()
        except Exception:
            pass
        try:
            self.request_refresh()
        except Exception:
            try:
                self.refresh()
            except Exception:
                pass


    def closeEvent(self, e):
        try:
            state_persist.save_all(self)
        except Exception:
            pass
        try:
            self.stop_auto()
        except Exception:
            pass
        try:
            super().closeEvent(e)
        except Exception:
            pass

