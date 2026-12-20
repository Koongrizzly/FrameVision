"""External Comfy node: native RelayFlash recurrence, bounded output and one encode.

No weights or vendored source are patched. The decoder's existing output_buffer /
HostWriter interface supplies completed frames to a small producer/consumer queue.
"""
import functools
import ctypes
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

import numpy as np
from PIL import Image
import torch
import comfy.model_management as mm
import comfy.model_prefetch
import folder_paths
import nodes

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from runtime.fv_relayvsr.resources import ResourceMonitor, atomic_json


@functools.lru_cache(maxsize=16)
def encoder_for_size(width, height):
    """Probe actual encoder support, including resolution, rather than GPU names."""
    ffmpeg = ROOT / 'presets/bin/ffmpeg.exe'
    try:
        cp = subprocess.run([str(ffmpeg), '-hide_banner', '-loglevel', 'error',
            '-f', 'lavfi', '-i', f'color=size={width}x{height}:rate=24',
            '-frames:v', '1', '-c:v', 'h264_nvenc', '-f', 'null', '-'],
            capture_output=True, timeout=30, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError,subprocess.TimeoutExpired) as exc:
        print(f'[RELAY-PERF] NVENC probe failed; CPU encoding fallback: {exc}',flush=True)
        return 'libx264'
    if cp.returncode:
        reason = cp.stderr.decode('utf-8', errors='replace').splitlines()
        print(f'[RELAY-PERF] NVENC unavailable at {width}x{height}; CPU encoding fallback: '
              + (reason[0][:240] if reason else str(cp.returncode)), flush=True)
    return 'h264_nvenc' if cp.returncode == 0 else 'libx264'


def convert_frame(frame, width, height, resize):
    """Match native Lanczos's RGB8 quantization; never build a segment-sized list."""
    begin = time.perf_counter()
    array = frame[0].movedim(0, -1).numpy()
    array = np.clip(255.0 * array, 0, 255).astype(np.uint8)
    converted = time.perf_counter() - begin
    begin = time.perf_counter()
    if resize:
        array = np.array(Image.fromarray(array).resize((width, height), Image.Resampling.LANCZOS))
        # Preserve the native ImageScaleBy -> SaveVideo float32 round-trip.
        array = ((array.astype(np.float32) / 255.0) * 255.0).clip(0, 255).astype(np.uint8)
    return np.ascontiguousarray(array), converted, time.perf_counter() - begin


class FrameDestination:
    def __init__(self, sink, frame):
        self.sink, self.frame = sink, frame

    def copy_(self, source, **_kwargs):
        self.sink.accept(self.frame, source)
        return self


class FrameSink:
    def __init__(self, shape, dtype, scale, fps, output, keep_begin, keep_end, buffer_frames=2, encoder='auto', post_workers=2):
        if shape[0] != 1 or shape[1] != 3:
            raise ValueError('Streaming RelayVSR expects one RGB video')
        self.shape, self.dtype, self.device = shape, dtype, torch.device('cpu')
        self.width, self.height = shape[-1] * scale // 4, shape[-2] * scale // 4
        self.resize = scale != 4
        self.post_workers = post_workers
        self.keep_begin, self.keep_end = keep_begin, keep_end
        self.queue = queue.Queue(maxsize=buffer_frames)
        self.error = None
        self.next_frame = self.written = 0
        self.stats = {'tensor_assembly_seconds': 0.0, 'frame_conversion_seconds': 0.0,
                      'resizing_seconds': 0.0, 'encoder_backpressure_seconds': 0.0,
                      'encoding_finalize_seconds': 0.0, 'buffer_frames': buffer_frames,
                      'post_workers': post_workers,
                      'full_x4_segment_allocated': False}
        self.output = Path(output)
        self.stderr = self.output.with_suffix('.encoder.log').open('wb')
        encoder = encoder_for_size(self.width, self.height) if encoder == 'auto' else encoder
        self.stats['encoder'] = encoder
        codec = (['-c:v', encoder, '-preset', 'p4', '-rc', 'vbr', '-cq', '14', '-b:v', '0']
                 if encoder == 'h264_nvenc' else ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18'])
        command = [str(ROOT / 'presets/bin/ffmpeg.exe'), '-hide_banner', '-loglevel', 'error', '-y',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s:v', f'{self.width}x{self.height}',
            '-r', str(fps), '-i', 'pipe:0', '-an', *codec,
            '-vf', 'scale=out_color_matrix=bt709:out_range=tv',
            '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709',
            '-color_trc', 'iec61966-2-1', '-movflags', '+faststart', str(output)]
        try:
            self.encoder_started = time.perf_counter()
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=self.stderr, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except BaseException:
            self.stderr.close()
            raise
        self.worker = threading.Thread(target=self._encode, name='relay-frame-encoder', daemon=True)
        try:
            self.worker.start()
        except BaseException:
            self.process.kill()
            self.process.wait()
            self.process.stdin.close()
            self.stderr.close()
            raise

    def __getitem__(self, index):
        if len(index) != 3 or not isinstance(index[2], int):
            raise ValueError('Unsupported native decoder output-buffer indexing')
        return FrameDestination(self, index[2])

    def element_size(self):
        return torch.empty((), dtype=self.dtype).element_size()

    def _encode(self):
        pending = deque()
        pool = None
        def write_ready():
            pixels, conversion, resizing = pending.popleft().result()
            self.stats['frame_conversion_seconds'] += conversion
            self.stats['resizing_seconds'] += resizing
            begin = time.perf_counter()
            self.process.stdin.write(memoryview(pixels).cast('B'))
            self.stats['encoder_backpressure_seconds'] += time.perf_counter() - begin
            self.written += 1
        try:
            pool = ThreadPoolExecutor(max_workers=self.post_workers, thread_name_prefix='relay-frame-convert')
            while True:
                frame = self.queue.get()
                try:
                    if frame is None:
                        break
                    pending.append(pool.submit(convert_frame, frame, self.width, self.height, self.resize))
                    del frame
                    if len(pending) >= self.post_workers:
                        # Drain in submission order even if a later frame
                        # finishes resizing first. No segment-wide future list.
                        write_ready()
                finally:
                    self.queue.task_done()
            while pending:
                write_ready()
            begin = time.perf_counter()
            self.process.stdin.close()
            rc = self.process.wait(timeout=300)
            self.stats['encoding_finalize_seconds'] = time.perf_counter() - begin
            self.stats['encoding_wall_seconds_including_frame_supply'] = time.perf_counter() - self.encoder_started
            if os.name == 'nt':
                # Our Popen handle remains valid after wait; no monitoring child.
                try:
                    creation, exited, kernel, user = (ctypes.c_uint64() for _ in range(4))
                    if ctypes.windll.kernel32.GetProcessTimes(ctypes.c_void_p(int(self.process._handle)),
                            ctypes.byref(creation), ctypes.byref(exited), ctypes.byref(kernel), ctypes.byref(user)):
                        self.stats['encoding_cpu_seconds'] = (kernel.value + user.value) / 10_000_000
                except (OSError,AttributeError,ValueError):
                    pass  # Optional telemetry must not turn a valid encode into failure.
            if rc:
                raise RuntimeError(f'Encoder exited with code {rc}; see {self.output.with_suffix(".encoder.log")}')
        except BaseException as exc:
            self.error = exc
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)

    def _put(self, item):
        while True:
            if self.error is not None:
                raise RuntimeError(f'Stream encoder failed: {self.error}') from self.error
            try:
                self.queue.put(item, timeout=0.1)
                return
            except queue.Full:
                mm.throw_exception_if_processing_interrupted()

    def accept(self, index, frame):
        if index != self.next_frame:
            raise RuntimeError(f'Nonsequential decoder output: {index}, expected {self.next_frame}')
        self.next_frame += 1
        if not self.keep_begin <= index < self.keep_end:
            return
        begin = time.perf_counter()
        # HostWriter reuses its two pinned buffers. Own exactly one frame here;
        # producer backpressure bounds all further copies independently of N.
        owned = torch.from_numpy(frame.numpy().copy())
        self.stats['tensor_assembly_seconds'] += time.perf_counter() - begin
        self._put(owned)

    def finish(self):
        try:
            self._put(None)
            self.worker.join()
            if self.error:
                raise RuntimeError(str(self.error)) from self.error
            if self.next_frame != self.shape[2] or self.written != self.keep_end - self.keep_begin:
                raise RuntimeError(f'Frame count mismatch: decoded={self.next_frame}, written={self.written}')
            self.stats['frames_written'] = self.written
            return self.stats
        finally:
            self.abort()

    def abort(self):
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()
        # Wake a worker waiting for a producer after a decode error. Drain first
        # so this cannot block behind an abandoned full queue.
        while True:
            try:
                self.queue.get_nowait()
                self.queue.task_done()
            except queue.Empty:
                break
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass
        self.worker.join()
        if not self.process.stdin.closed:
            self.process.stdin.close()
        self.stderr.close()


class GrizzlyRelaySampler(nodes.KSampler):
    """Time the unchanged native sampler and measure its own resource peak."""
    def sample(self, model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, denoise=1.0):
        device = mm.get_torch_device()
        if device.type != 'cuda':
            raise RuntimeError('RelayVSR Wan inference must run on CUDA')
        torch.cuda.reset_peak_memory_stats(device)
        monitor = ResourceMonitor(pressure_callback=lambda: mm.interrupt_current_processing(True))
        monitor.start()
        started = time.perf_counter()
        try:
            result = super().sample(model, seed, steps, cfg, sampler_name, scheduler,
                                    positive, negative, latent_image, denoise)
            torch.cuda.synchronize(device)
            metrics = {'wan_restoration_seconds': time.perf_counter() - started,
                       'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device),
                       'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(device)}
        except BaseException as exc:
            if monitor.pressure_reason:
                raise MemoryError(monitor.pressure_reason) from exc
            raise
        finally:
            resources = monitor.finish()
            if monitor.pressure_reason:
                mm.interrupt_current_processing(False)
        metrics['resources'] = resources
        print('[RELAY-PERF] WAN ' + json.dumps(metrics), flush=True)
        latent = dict(result[0])
        latent['_grizzly_wan_metrics'] = metrics
        return (latent,)


class GrizzlyRelayStream:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'vae': ('VAE',), 'samples': ('LATENT',), 'images': ('IMAGE',),
            'scale': ('INT', {'default': 2, 'min': 1, 'max': 4}),
            'fps_num': ('INT', {'default': 24, 'min': 1}), 'fps_den': ('INT', {'default': 1, 'min': 1}),
            'keep_begin': ('INT', {'default': 0, 'min': 0}), 'keep_end': ('INT', {'default': 1, 'min': 1}),
            'buffer_frames': ('INT', {'default': 2, 'min': 1, 'max': 8}),
            'post_workers': ('INT', {'default': 2, 'min': 1, 'max': 4}),
            'filename_prefix': ('STRING', {'default': 'relay_stream'}),
            'encoder': (['auto', 'libx264', 'h264_nvenc'],)}}
    RETURN_TYPES = ()
    FUNCTION = 'execute'
    OUTPUT_NODE = True
    CATEGORY = 'GrizzlyMax/RelayVSR'

    def execute(self, vae, samples, images, scale, fps_num, fps_den, keep_begin, keep_end,
                buffer_frames, filename_prefix, encoder, post_workers=2):
        from fractions import Fraction
        vae.throw_exception_if_invalid()
        if vae.device.type != 'cuda':
            raise RuntimeError('RelayVSR inference must run on CUDA')
        decoder = vae.first_stage_model
        if type(decoder).__name__ != 'RelayFlash' or getattr(decoder, 'upscale_factor', None) != 4:
            raise RuntimeError('Expected native heavy-model X4 RelayFlash decoder')
        count, height, width = images.shape[:3]
        if not 0 <= keep_begin < keep_end <= count:
            raise ValueError('Invalid overlap/keep frame range')
        if Path(filename_prefix).name != filename_prefix:
            raise ValueError('Output prefix must be a local filename')
        output = Path(folder_paths.get_output_directory()) / (filename_prefix + '.mp4')
        if output.exists():
            raise FileExistsError(output)
        monitor = ResourceMonitor(pressure_callback=lambda: mm.interrupt_current_processing(True))
        sink = None
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(vae.device)
        monitor.start()
        try:
            with torch.no_grad(), mm.cuda_device_context(vae.device):
                memory = vae.memory_used_decode(samples['samples'].shape, vae.vae_dtype)
                with comfy.model_prefetch.pause_malloc_graph():
                    mm.load_models_gpu([vae.patcher], memory_required=memory, force_full_load=vae.disable_offload)
                latent = samples['samples'].to(device=vae.device, dtype=vae.vae_dtype)
                shape = decoder.decode_output_shape(latent.shape, lq_images=images)
                sink = FrameSink(shape, vae.vae_output_dtype(), scale, Fraction(fps_num, fps_den),
                    output, keep_begin, keep_end, buffer_frames, encoder, post_workers)
                decode_begin = time.perf_counter()
                # Native decode owns all keyframe windows, history and detail=1.
                # Only its output storage changes. It still uses native HostWriter.
                decoder.decode(latent, lq_images=images, output_buffer=sink, detail=1.0)
                torch.cuda.synchronize(vae.device)
                decode_seconds = time.perf_counter() - decode_begin
                del latent
                stats = sink.finish()
                sink = None
                stats.update(flash_pipeline_seconds=decode_seconds,
                    elapsed_seconds=time.perf_counter() - started,
                    peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(vae.device),
                    peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(vae.device),
                    inference_frames=count, width=width*scale, height=height*scale,
                    fps_num=fps_num, fps_den=fps_den)
        except BaseException as exc:
            if monitor.pressure_reason:
                raise MemoryError(monitor.pressure_reason) from exc
            raise
        finally:
            if sink is not None:
                sink.abort()
            resources = monitor.finish()
            if monitor.pressure_reason:
                mm.interrupt_current_processing(False)
        stats['resources'] = resources
        wan = samples.get('_grizzly_wan_metrics', {})
        stats['wan_restoration_seconds'] = wan.get('wan_restoration_seconds')
        stats['wan_metrics'] = wan
        atomic_json(output.with_suffix('.metrics.json'), stats)
        print('[RELAY-PERF] STREAM ' + json.dumps(stats), flush=True)
        return {'ui': {'videos': [{'filename': output.name, 'subfolder': '', 'type': 'output'}]}}


class GrizzlyRelayLegacy(GrizzlyRelayStream):
    """Diagnostic only: measure the former whole-segment native output path."""
    def execute(self, vae, samples, images, scale, fps_num, fps_den, keep_begin, keep_end,
                buffer_frames, filename_prefix, encoder, post_workers=2):
        from comfy_extras.nodes_video import CreateVideo
        from comfy_api.latest import Types
        if vae.device.type != 'cuda':
            raise RuntimeError('RelayVSR legacy diagnostic inference must run on CUDA')
        output = Path(folder_paths.get_output_directory()) / (filename_prefix+'.mp4')
        monitor = ResourceMonitor(pressure_callback=lambda: mm.interrupt_current_processing(True))
        monitor.start()
        started = time.perf_counter()
        try:
            decoded = vae.decode(samples['samples'],vae_options={'lq_images':images,'detail':1.0})
            decoded = decoded.reshape(-1,*decoded.shape[-3:])
            torch.cuda.synchronize(vae.device)
            decode_seconds = time.perf_counter()-started
            begin = time.perf_counter()
            resized = nodes.ImageScaleBy().upscale(decoded,'lanczos',scale/4.0)[0] if scale!=4 else decoded
            resize_seconds = time.perf_counter()-begin
            begin = time.perf_counter()
            video = CreateVideo.execute(resized,fps_num/fps_den).args[0]
            video.save_to(str(output),format=Types.VideoContainer('mp4'),codec=Types.VideoCodec('h264'))
            encode_seconds = time.perf_counter()-begin
        except BaseException as exc:
            if monitor.pressure_reason:
                raise MemoryError(monitor.pressure_reason) from exc
            raise
        finally:
            resources = monitor.finish()
            if monitor.pressure_reason:
                mm.interrupt_current_processing(False)
        stats = {'legacy_output':True,'full_tensor_decode_seconds':decode_seconds,
                 'resizing_seconds':resize_seconds,'conversion_and_encoding_seconds':encode_seconds,
                 'elapsed_seconds':time.perf_counter()-started,'resources':resources,
                 'wan_metrics':samples.get('_grizzly_wan_metrics',{})}
        atomic_json(output.with_suffix('.metrics.json'),stats)
        print('[RELAY-PERF] LEGACY '+json.dumps(stats),flush=True)
        return {'ui':{'videos':[{'filename':output.name,'subfolder':'','type':'output'}]}}


NODE_CLASS_MAPPINGS = {'GrizzlyRelayStream': GrizzlyRelayStream, 'GrizzlyRelaySampler': GrizzlyRelaySampler,
                      'GrizzlyRelayLegacy':GrizzlyRelayLegacy}
