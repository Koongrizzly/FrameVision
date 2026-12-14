from __future__ import annotations

# Extracted from framevision_app.py to reduce coupling between the Queue and other app systems.
# QueuePane is designed to be passive: MainWindow controls playback hooks and calls set_playback_active().

import json
import os
from bisect import bisect_left
from collections import deque
import shutil
import time
from datetime import datetime
from pathlib import Path
from helpers.queue_system import measure, record

from PySide6.QtCore import Qt, QTimer, QUrl, QFileSystemWatcher, QSize
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QListWidget, QListWidgetItem, QScrollArea, QSizePolicy, QMessageBox, QSpinBox, QCheckBox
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

    # Display caps are independent of optional archive retention.
    MAX_DONE_SHOW = 25
    MAX_FAILED_SHOW = 50
    MAX_DONE_KEEP = 500
    MAX_FAILED_KEEP = 500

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

        self._history_path = Path(self.BASE) / 'presets' / 'setsave' / 'queue_history.json'
        self._history = self._load_history_settings()
        self.MAX_DONE_SHOW = self._history['done_show']
        self.MAX_FAILED_SHOW = self._history['failed_show']
        self.MAX_DONE_KEEP = self._history['done_keep']
        self.MAX_FAILED_KEEP = self._history['failed_keep']

        from helpers.queue_system import create_queue_monitor
        from helpers.queue_widgets import prepare_queue_output
        self._queue_monitor = create_queue_monitor(self, self.JOBS_DIRS, prepare_queue_output)
        self._queue_monitor.changed.connect(self._monitor_changed)
        self._last_applied_snapshot = {}
        self._force_snapshot = True
        self._row_plans = {}
        self._row_selection = {}
        self._row_batch_timer = QTimer(self)
        self._row_batch_timer.setSingleShot(True)
        self._row_batch_timer.setInterval(16)
        self._row_batch_timer.timeout.connect(self._apply_row_batch)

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
        history_section = ToolsCollapsibleSection("History settings", expanded=False)
        history_layout = QVBoxLayout()
        self._history_cleanup = QCheckBox("Automatically archive old queue records")
        self._history_cleanup.setChecked(self._history['auto_cleanup'])
        self._history_cleanup.setToolTip("Archive excess job JSONs in jobs/done/old_jobs or jobs/failed/old_jobs. Generated media is never deleted.")
        history_layout.addWidget(self._history_cleanup)
        self._history_spins = {}
        for key, label, maximum in (
            ('done_show', 'Finished results shown', 500),
            ('failed_show', 'Failed results shown', 500),
            ('done_keep', 'Finished records retained before archiving', 100000),
            ('failed_keep', 'Failed records retained before archiving', 100000),
        ):
            line = QHBoxLayout()
            line.addWidget(QLabel(label))
            spin = QSpinBox(); spin.setRange(1, maximum)
            spin.setValue(self._history[key]); spin.setKeyboardTracking(False)
            line.addWidget(spin); line.addStretch(1)
            history_layout.addLayout(line)
            self._history_spins[key] = spin
            spin.valueChanged.connect(self._history_changed)
        self._history_cleanup.toggled.connect(self._history_changed)
        history_section.setContentLayout(history_layout)

        # Scroll area with sections
        sc = QScrollArea(); sc.setWidgetResizable(True); sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); sc.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        content = QWidget(); v = QVBoxLayout(content); v.setContentsMargins(0,0,0,0); v.setSpacing(8)
        v.addWidget(history_section)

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

        # Wire actions
        self.btn_refresh.clicked.connect(self.refresh)
        self.btn_remove_done.clicked.connect(self.clear_done)
        self.btn_remove_failed.clicked.connect(self.clear_failed)
        self.btn_move_up.clicked.connect(self.move_up)
        self.btn_move_down.clicked.connect(self.move_down)
        self.btn_delete_sel.clicked.connect(self.delete_selected)
        self.btn_reset_running.clicked.connect(self.recover_running_to_pending)
        self.btn_mark_running_failed.clicked.connect(self.cancel_running_jobs)

        # First baseline snapshot (no list construction until visible)
        try:
            self._ui_active = False
        except Exception:
            pass
        try:
            self._context_menu_open = False
        except Exception:
            pass
        self._queue_monitor.set_retention(self._history['auto_cleanup'], self.MAX_DONE_KEEP, self.MAX_FAILED_KEEP)
        self.refresh()

        # Fancy banner: shared working QLabel style and per-tab default palette.
        try:
            from helpers.fancy_banner import install_fancy_banner
        except ModuleNotFoundError:
            from fancy_banner import install_fancy_banner
        install_fancy_banner(self, 'Advanced Queue System', 'queue')
        
        # timers start in showEvent / start_auto() when the Queue tab becomes visible

    def _load_history_settings(self):
        defaults = {'auto_cleanup': False, 'done_show': 25, 'failed_show': 50,
                    'done_keep': 500, 'failed_keep': 500}
        try:
            saved = json.loads(self._history_path.read_text(encoding='utf-8'))
            if isinstance(saved, dict):
                defaults['auto_cleanup'] = saved.get('auto_cleanup') is True
                for key in ('done_show', 'failed_show', 'done_keep', 'failed_keep'):
                    try:
                        defaults[key] = max(1, min(500 if key.endswith('show') else 100000, int(saved[key])))
                    except (KeyError, ValueError, TypeError, OverflowError):
                        pass
        except (OSError, ValueError):
            pass
        return defaults

    def _history_changed(self, *_):
        values = {key: spin.value() for key, spin in self._history_spins.items()}
        values['auto_cleanup'] = self._history_cleanup.isChecked()
        try:
            self._history_path.parent.mkdir(parents=True, exist_ok=True)
            temp = self._history_path.with_suffix('.tmp')
            temp.write_text(json.dumps(values, indent=2), encoding='utf-8')
            temp.replace(self._history_path)
        except OSError as exc:
            QMessageBox.warning(self, 'Queue history settings', f'Could not save settings: {exc}')
            return
        self._history = values
        self.MAX_DONE_SHOW = values['done_show']
        self.MAX_FAILED_SHOW = values['failed_show']
        self.MAX_DONE_KEEP = values['done_keep']
        self.MAX_FAILED_KEEP = values['failed_keep']
        self._force_snapshot = True
        self._queue_monitor.set_retention(values['auto_cleanup'], self.MAX_DONE_KEEP, self.MAX_FAILED_KEEP)
        self.refresh()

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


    @measure("queue_populate")
    def _populate(self, folder: Path, widget: QListWidget, status: str):
        rows = self._queue_monitor.snapshot.get(status, {})
        paths = self._queue_monitor.ordered.get(status, ())
        max_show = {'pending': self.MAX_PENDING_SHOW, 'done': self.MAX_DONE_SHOW,
                    'failed': self.MAX_FAILED_SHOW}.get(status)
        if max_show is not None:
            paths = paths[:max_show]
        self._plan_rows(widget, status, paths, rows)

    @staticmethod
    def _retained_row_keys(current, desired):
        """Longest ordered subsequence: keep the largest safe set of live widgets.

        Never move/reinsert a QListWidgetItem that owns an index widget: Qt may
        delete that widget on removal. Moved rows are recreated instead.
        """
        positions = {key: i for i, key in enumerate(desired)}
        tails, tail_keys, previous = [], [], {}
        for key in current:
            if key not in positions:
                continue
            pos = positions[key]
            i = bisect_left(tails, pos)
            previous[key] = tail_keys[i - 1] if i else None
            if i == len(tails):
                tails.append(pos)
                tail_keys.append(key)
            else:
                tails[i] = pos
                tail_keys[i] = key
        kept = set()
        key = tail_keys[-1] if tail_keys else None
        while key is not None:
            kept.add(key)
            key = previous[key]
        return kept

    @measure("queue_plan_rows")
    def _plan_rows(self, widget, status, paths, rows):
        desired = [str(p) for p in paths]
        desired_set = set(desired)
        current = {}
        for i in range(widget.count()):
            item = widget.item(i)
            key = item.data(Qt.UserRole)
            # All Stage 3 rows have a unique path role. Safely remove an
            # unexpected legacy/duplicate item rather than reattaching it.
            if key is None or str(key) in current:
                key = ("legacy", i)
            else:
                key = str(key)
            current[key] = item
        kept = self._retained_row_keys(current, desired)
        tasks = deque()
        for key, item in reversed(list(current.items())):
            if key not in kept:
                tasks.append(("remove", item, key))
        for idx, p in enumerate(paths):
            key = str(p)
            if key not in kept:
                tasks.append(("insert", idx, p))
            else:
                row_widget = widget.itemWidget(current[key])
                if row_widget is not None and getattr(row_widget, "_snapshot_row", None) is not rows.get(p):
                    if hasattr(row_widget, "refresh"):
                        tasks.append(("refresh", current[key], p))
                    else:
                        # Retry a fallback row only after its manifest changes.
                        tasks.append(("replace", current[key], p))
        restore = self._row_selection.get(status)
        if restore and restore[0] not in desired_set:
            self._row_selection.pop(status, None)
        if tasks:
            self._row_plans[status] = (widget, tasks, desired_set)
        else:
            self._row_plans.pop(status, None)

    def _row_updates_allowed(self):
        if not self._ui_active or getattr(self, "_context_menu_open", False):
            return False
        if self.config.get("queue_pause_refresh_while_playing", True):
            if self._playback_active or self._is_video_playing():
                return False
        return True

    def _new_row(self, widget, status, index, p):
        from helpers.queue_widgets import JobRowWidget
        snapshot_row = self._queue_monitor.snapshot.get(status, {}).get(p)
        try:
            w = JobRowWidget(str(p), status, snapshot_row=snapshot_row,
                             monitor=self._queue_monitor)
        except Exception as exc:
            w = QWidget()
            w.job_path = p
            w._snapshot_row = snapshot_row
            lay = QHBoxLayout(w)
            lay.setContentsMargins(8, 6, 8, 6)
            lay.addWidget(QLabel(p.name))
            lay.addStretch(1)
            lay.addWidget(QLabel(f"[row error] {type(exc).__name__}"))
        it = QListWidgetItem("")
        it.setData(Qt.UserRole, str(p))
        hint = w.sizeHint()
        hint.setHeight(max(56, hint.height()))
        it.setSizeHint(hint)
        widget.insertItem(index, it)
        widget.setItemWidget(it, w)
        if status == "pending" and hasattr(w, "queueOrderChanged"):
            w.queueOrderChanged.connect(self.request_refresh)
        record("queue_rows_created")
        restore = self._row_selection.get(status)
        if restore and restore[0] == str(p):
            if widget.currentItem() is restore[1]:
                widget.setCurrentItem(it)
                if not restore[2]:
                    it.setSelected(False)
            self._row_selection.pop(status, None)
        return it

    def _remove_row(self, widget, status, item, key, desired):
        index = widget.row(item)
        if index < 0:
            return
        selected = widget.currentItem() is item and key in desired
        was_selected = item.isSelected() if selected else False
        restore = self._row_selection.get(status)
        update_restore = restore and widget.currentItem() is restore[1]
        w = widget.itemWidget(item)
        if w is not None:
            # Qt owns the index widget; removeItemWidget schedules its deletion.
            # Never reparent or reuse it after removal. Stop live callbacks now.
            timer = getattr(w, "timer", None)
            if timer is not None:
                timer.stop()
            widget.removeItemWidget(item)
        widget.takeItem(index)
        if selected:
            self._row_selection[status] = (key, widget.currentItem(), was_selected)
        elif update_restore:
            self._row_selection[status] = (restore[0], widget.currentItem(), restore[2])
        record("queue_rows_removed")

    @measure("queue_row_batch")
    def _apply_row_batch(self):
        if not self._row_updates_allowed():
            return
        start = time.perf_counter()
        # Round-robin sections, at most one expensive create/refresh per tick.
        # Removals can be grouped, but even those have a small time/count budget.
        for _ in range(4):
            if not self._row_plans:
                break
            status = next(iter(self._row_plans))
            widget, tasks, desired = self._row_plans.pop(status)
            action, arg, value = tasks.popleft()
            if tasks:
                self._row_plans[status] = (widget, tasks, desired)
            try:
                if action == "remove":
                    self._remove_row(widget, status, arg, value, desired)
                elif action == "insert":
                    self._new_row(widget, status, arg, value)
                elif action == "refresh":
                    w = widget.itemWidget(arg)
                    if w is not None:
                        w.refresh()
                        record("queue_rows_refreshed")
                elif action == "replace":
                    index = widget.row(arg)
                    if index >= 0:
                        self._remove_row(widget, status, arg, str(value), desired)
                        self._new_row(widget, status, index, value)
            except Exception:
                # Recover from an unexpected row failure using a fresh plan,
                # rather than replaying operations against invalid Qt items.
                record("queue_row_batch_errors")
                self._row_plans.pop(status, None)
                self._last_applied_snapshot.pop(status, None)
                self.request_refresh()
            if action != "remove" or time.perf_counter() - start >= 0.005:
                break
        if self._row_plans and self._row_updates_allowed():
            self._row_batch_timer.start()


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
            runtime = getattr(v, "_music_runtime", None)
            players = (getattr(v, "player", None),
                       getattr(runtime, "_deck_a", None),
                       getattr(runtime, "_deck_b", None))
            for player in players:
                if player is None:
                    continue
                try:
                    if player.playbackState() == _QMP.PlayingState:
                        return True
                except (AttributeError, RuntimeError):
                    continue
            return False
        except Exception:
            return False

    def _enter_context_menu(self):
        """Called by row widgets before opening a right-click menu."""
        try:
            self._context_menu_open = True
        except Exception:
            pass
        self._row_batch_timer.stop()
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
        self._force_snapshot = True
        monitor = getattr(self, "_queue_monitor", None)
        if monitor is not None:
            monitor.set_interest(visible=True)
        try:
            self.start_auto()
        except Exception:
            try:
                self.request_refresh()
            except Exception:
                pass

    def hideEvent(self, e):
        # Queue tab hidden: stop background activity.
        monitor = getattr(self, "_queue_monitor", None)
        if monitor is not None:
            monitor.set_interest(visible=False)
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

            self._queue_monitor.request()

        except Exception:

            pass
    def refresh(self):
        self._row_batch_timer.stop()
        self._row_plans.clear()
        self._force_snapshot = True
        self._queue_monitor.request()

    @measure("queue_snapshot_gui")
    def _monitor_changed(self, result):
        if not self._row_updates_allowed() or not all(k in result for k in ('running','pending','done','failed')):
            return
        # Scanner reuses unchanged bucket objects, so the GUI need not sort or
        # fingerprint the entire retained history on every reconciliation.
        signatures = {k: result[k] for k in ('running','pending','done','failed')}
        changed = [k for k, sig in signatures.items()
                   if self._force_snapshot or sig is not self._last_applied_snapshot.get(k)]
        if changed and self._apply_snapshot(changed):
            self._last_applied_snapshot.update(signatures)
            self._force_snapshot = False
        elif not changed and self._row_plans and self._row_updates_allowed():
            if not self._row_batch_timer.isActive():
                self._row_batch_timer.start()
        if self._row_updates_allowed():
            # Keep elapsed clocks moving even when the manifest is unchanged.
            # No disk reads, progress parsing or rebuilding in this path.
            for i in range(self.lst_running.count()):
                widget = self.lst_running.itemWidget(self.lst_running.item(i))
                if widget is not None and hasattr(widget, "refresh_elapsed"):
                    try:
                        widget.refresh_elapsed()
                    except (RuntimeError, ValueError, OverflowError, OSError):
                        pass

    @measure("queue_refresh")
    def _apply_snapshot(self, changed):
        if not self._row_updates_allowed():
            return False
        # Only plan changed sections. No widget construction in this callback.
        for status in changed:
            self._populate(self.JOBS_DIRS[status], getattr(self, "lst_" + status), status)
        self._update_counts_label()
        running_count = len(self._queue_monitor.snapshot.get('running', {}))
        previous_running = getattr(self, '_session_running_count', running_count)
        self._session_running_count = running_count
        if any(k in changed for k in ('done', 'failed')) or running_count < previous_running:
            self._refresh_session_stats()
        self._update_worker_led()
        if hasattr(self, 'last_updated'):
            self.last_updated.setText(datetime.now().strftime("%H:%M"))
        if self._row_plans and not self._row_batch_timer.isActive():
            self._row_batch_timer.start()
        return True

    def _update_counts_label(self):
        try:
            r = len(self._queue_monitor.snapshot.get("running", {}))
            p = len(self._queue_monitor.snapshot.get("pending", {}))
            d = len(self._queue_monitor.snapshot.get("done", {}))
            f = len(self._queue_monitor.snapshot.get("failed", {}))
            done_show = getattr(self, "MAX_DONE_SHOW", 20)
            done_txt = f"Done {d}" if d <= done_show else f"Done {d} (showing {done_show})"
            failed_txt = f"Failed {f}" if f <= self.MAX_FAILED_SHOW else f"Failed {f} (showing {self.MAX_FAILED_SHOW})"
            self.counts.setText(f"Running {r} | Pending {p} | {done_txt} | {failed_txt}")
            pending_rows = self._queue_monitor.snapshot.get("pending", {})
            done_rows = self._queue_monitor.snapshot.get("done", {})
            running_rows = self._queue_monitor.snapshot.get("running", {})
            if getattr(self, "_workload_buckets", None) is None or any(a is not b for a,b in zip(self._workload_buckets, (pending_rows, done_rows, running_rows))):
                self._workload_buckets = (pending_rows, done_rows, running_rows)
                from helpers.queue_system import queue_workload_text
                self._workload_text = queue_workload_text(pending_rows, done_rows, running_rows)
            if self._workload_text:
                self.counts.setText(self.counts.text() + " | " + self._workload_text)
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
                raw = it.data(Qt.UserRole) or getattr(w, "path", "") or getattr(w, "job_path", "")
                if not raw:
                    continue
                p = Path(raw)
                if p.is_file():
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

    @measure("queue_worker_led")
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
        if not self._row_updates_allowed():
            return
        try:
            try:
                running_count = len(self._queue_monitor.snapshot.get("running", {}))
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
        self._row_batch_timer.stop()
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
        self._force_snapshot = True
        try:
            if not self._ui_active:
                return
        except Exception:
            return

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
            pass  # central monitor owns refresh cadence
        except Exception:
            pass
        try:
            pass  # central monitor owns refresh cadence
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
            self._queue_monitor.shutdown()
        except Exception:
            pass
        try:
            super().closeEvent(e)
        except Exception:
            pass

