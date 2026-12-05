"""Low-frequency, in-process diagnostics and workload-based segment control."""
import ctypes
import json
import os
import threading
import time
from pathlib import Path

GIB = 1024 ** 3


class WindowsCounters:
    """Persistent PDH query. Adapter GPU values are system-wide, not CUDA-only."""
    def __init__(self):
        self.dll = None
        self.query = ctypes.c_void_p()
        self.handles = {}
        if os.name != 'nt':
            return
        try:
            dll = ctypes.WinDLL('pdh')
            dll.PdhOpenQueryW.argtypes = [ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
            dll.PdhAddEnglishCounterW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
            dll.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
            dll.PdhCloseQuery.argtypes = [ctypes.c_void_p]
            dll.PdhGetFormattedCounterArrayW.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
            if dll.PdhOpenQueryW(None, 0, ctypes.byref(self.query)):
                return
            self.dll = dll
            for key, path in {
                'pages_input_sec': r'\Memory\Pages Input/sec',
                'pages_output_sec': r'\Memory\Pages Output/sec',
                'shared_gpu_bytes': r'\GPU Adapter Memory(*)\Shared Usage',
                'dedicated_gpu_bytes': r'\GPU Adapter Memory(*)\Dedicated Usage',
            }.items():
                handle = ctypes.c_void_p()
                if not dll.PdhAddEnglishCounterW(self.query, path, 0, ctypes.byref(handle)):
                    self.handles[key] = handle
            dll.PdhCollectQueryData(self.query)
        except (OSError, AttributeError):
            self.close()

    def sample(self):
        if self.dll is None:
            return {}
        class Value(ctypes.Structure):
            _fields_ = [('status', ctypes.c_uint32), ('number', ctypes.c_double)]
        class Item(ctypes.Structure):
            _fields_ = [('name', ctypes.c_wchar_p), ('value', Value)]
        self.dll.PdhCollectQueryData(self.query)
        result = {}
        for key, handle in self.handles.items():
            size, count = ctypes.c_uint32(), ctypes.c_uint32()
            self.dll.PdhGetFormattedCounterArrayW(handle, 0x200, ctypes.byref(size), ctypes.byref(count), None)
            if not size.value:
                continue
            data = ctypes.create_string_buffer(size.value)
            if not self.dll.PdhGetFormattedCounterArrayW(handle, 0x200, ctypes.byref(size), ctypes.byref(count), data):
                values = ctypes.cast(data, ctypes.POINTER(Item))
                valid = [values[i].value.number for i in range(count.value) if values[i].value.status in (0, 1)]
                if valid:
                    result[key] = sum(valid)
        return result

    def close(self):
        if self.dll is not None:
            self.dll.PdhCloseQuery(self.query)
            self.dll = None


def memory_snapshot():
    import psutil
    vm = psutil.virtual_memory()
    process_memory = psutil.Process().memory_info()
    result = {'available_bytes': vm.available, 'total_bytes': vm.total,
              'rss_bytes': process_memory.rss,
              'private_bytes': getattr(process_memory, 'private', process_memory.vms)}
    if os.name == 'nt':
        class PerformanceInfo(ctypes.Structure):
            _fields_ = [('cb', ctypes.c_uint32)] + [(key, ctypes.c_size_t) for key in (
                'CommitTotal', 'CommitLimit', 'CommitPeak', 'PhysicalTotal', 'PhysicalAvailable',
                'SystemCache', 'KernelTotal', 'KernelPaged', 'KernelNonpaged', 'PageSize')] + [
                ('HandleCount', ctypes.c_uint32), ('ProcessCount', ctypes.c_uint32), ('ThreadCount', ctypes.c_uint32)]
        info = PerformanceInfo()
        info.cb = ctypes.sizeof(info)
        if ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info), info.cb):
            result.update(commit_bytes=info.CommitTotal * info.PageSize,
                          commit_limit_bytes=info.CommitLimit * info.PageSize)
    return result


class ResourceMonitor:
    def __init__(self, pressure_callback=None):
        self.stop_event = threading.Event()
        self.samples = []
        self.pressure_callback = pressure_callback
        self.pressure_reason = None
        self.pressure_streak = 0
        self.thread = threading.Thread(target=self._run, name='relay-resource-monitor', daemon=True)

    def _run(self):
        pdh = WindowsCounters()
        try:
            while not self.stop_event.wait(1):
                try:
                    self.record({**memory_snapshot(), **pdh.sample()})
                except (OSError, RuntimeError):
                    pass
        finally:
            pdh.close()

    def record(self, sample):
        self.samples.append(sample)
        # Intervene at the edge only: three seconds of substantial page-ins
        # while physical headroom is almost gone, never a utilization % cap.
        thrashing = (sample.get('available_bytes', GIB) < 256 * 1024**2
                     and sample.get('pages_input_sec', 0) * 4096 > 64 * 1024**2)
        self.pressure_streak = self.pressure_streak + 1 if thrashing else 0
        if self.pressure_streak >= 3 and self.pressure_reason is None:
            self.pressure_reason = 'sustained paging with less than 256 MiB physical headroom'
            if self.pressure_callback is not None:
                self.pressure_callback()

    def start(self):
        self.thread.start()

    def finish(self):
        self.stop_event.set()
        self.thread.join()
        if not self.samples:
            return memory_snapshot()
        result = {}
        for key in set().union(*(s.keys() for s in self.samples)):
            values = [s[key] for s in self.samples if key in s]
            result[('min_' if key == 'available_bytes' else 'peak_') + key] = min(values) if key == 'available_bytes' else max(values)
        paging = [s.get('pages_input_sec', 0) * 4096 for s in self.samples]
        result['sustained_pagein_bytes_sec'] = sum(paging) / len(paging)
        shared = [s['shared_gpu_bytes'] for s in self.samples if 'shared_gpu_bytes' in s]
        if shared:
            result['shared_growth_bytes'] = max(0, max(shared) - shared[0])
        result['samples'] = len(self.samples)
        if self.pressure_reason:
            result['pressure_reason'] = self.pressure_reason
        return result


class AdaptiveSegments:
    """Keep VRAM-based starting targets, with a byte budget and hysteresis."""
    def __init__(self, initial, width, height, ceiling=640):
        self.limit = initial
        self.ceiling = ceiling
        self.bytes_per_frame = width * height * 3 * 4 * 3  # source, decode/import temporaries, conditioning
        self.good = 0
        self.best_fps = 0.0
        self.best_limit = initial
        self.slow = 0
        self.growth_cooldown = 0

    def observe(self, frames, seconds, resources, failed=False):
        fps = frames / max(seconds, 0.001)
        available = resources.get('min_available_bytes', resources.get('available_bytes', 0))
        pagein = resources.get('sustained_pagein_bytes_sec', 0)
        shared_growth = resources.get('shared_growth_bytes', 0)
        # Do not treat isolated paging or a high RAM percentage as a failure.
        thrashing = bool(resources.get('pressure_reason')) or (
            pagein > 64 * 1024**2 and available < max(GIB, 8 * self.bytes_per_frame))
        spill = shared_growth > GIB and fps < self.best_fps * 0.75
        old = self.limit
        if failed or thrashing or spill:
            self.limit = max(24, (int(self.limit * 0.75) // 8) * 8)
            self.good = 0
            self.best_limit = self.limit
            self.best_fps = 0.0
            self.growth_cooldown = 4
            reason = 'retry after memory/backend failure' if failed else 'sustained paging/spill with pressure'
        else:
            self.growth_cooldown = max(0, self.growth_cooldown-1)
            self.good += 1
            reason = 'hold: hysteresis / stable throughput'
            self.slow = self.slow + 1 if (
                frames >= self.limit * 0.9 and self.limit > self.best_limit
                and fps < self.best_fps * 0.85) else 0
            if self.slow >= 2:
                self.limit = self.best_limit
                self.good = self.slow = 0
                self.growth_cooldown = 4
                reason = 'decrease: two slower larger segments; return to measured faster size'
            elif self.good >= 2 and not self.growth_cooldown and fps >= self.best_fps * 0.9:
                candidate = min(self.ceiling, ((self.limit + max(16, self.limit // 8)) // 8) * 8)
                extra = (candidate - self.limit) * self.bytes_per_frame
                if available > extra + max(GIB, 8 * self.bytes_per_frame):
                    self.limit = candidate
                    reason = 'increase: two stable segments and measured RAM headroom'
                    self.good = 0
            if frames >= old * 0.9 and fps > self.best_fps:
                self.best_fps = fps
                self.best_limit = old
        return {'old': old, 'next': self.limit, 'reason': reason, 'fps': fps}


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')
    os.replace(temporary, path)
