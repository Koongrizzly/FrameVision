"""Opt-in, aggregated Stage 1 queue timings; no timers or I/O when disabled."""
from __future__ import annotations
import os
import time
from functools import wraps

ENABLED = os.environ.get('FRAMEVISION_QUEUE_PERF', '').lower() in ('1', 'true', 'yes')
_stats = {}


def record(name, elapsed_ms=None):
    if not ENABLED:
        return
    row = _stats.setdefault(name, [0, 0.0, 0.0])
    row[0] += 1
    if elapsed_ms is not None:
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
    timer = QTimer(owner)
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.setInterval(100)
    previous = time.monotonic()
    report_at = previous + 30

    def tick():
        nonlocal previous, report_at
        now = time.monotonic()
        record('gui_timer_late', max(0, (now - previous) * 1000 - 100))
        previous = now
        if now >= report_at:
            summary = ' | '.join(f'{name}: n={n}, avg={total/n:.2f}ms, max={peak:.2f}ms' for name, (n, total, peak) in sorted(_stats.items()))
            _stats.clear()
            report_at = now + 30
            print('[queue-perf 30s] ' + summary, flush=True)
    timer.timeout.connect(tick)
    timer.start()
    owner._queue_perf_timer = timer
