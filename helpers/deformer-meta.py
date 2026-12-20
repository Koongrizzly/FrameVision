"""Standalone DeFormer GUI, bounded-memory inference and worker for FrameVision, version 0.4."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/deformer-meta"
ENV = ROOT / "environments/.deformer"
SETTINGS = ROOT / "presets/setsave/deformer.json"
OUTPUT = ROOT / "output/audio/deformer"
LOGS = ROOT / "logs"
STEMS = [
    ("drums", "Drums"), ("bass", "Bass"), ("vocals", "Vocals"),
    ("piano", "Piano"), ("ac_guitar", "Acoustic guitar"), ("e_guitar", "Electric guitar"),
    ("wind", "Wind instruments"), ("pitched_perc", "Pitched percussion"),
    ("keys", "Synths / keys"), ("sitar", "Sitar"), ("sfx", "Sound effects"), ("strings", "Strings"),
]
MODELS = [
    ("DeFormer-M (recommended)", "deformer_m.pt"),
    ("DeFormer-S (small)", "deformer_s.pt"),
    ("DeFormer Paper ADV", "deformer_paper_adv.pt"),
    ("DeFormer Paper", "deformer_paper.pt"),
]
PROFILE_CHOICES = (("Auto", "auto"), ("8 GB", "8"), ("12 GB", "12"), ("16 GB", "16"), ("24 GB", "24"))
DEFAULTS = {"input": "", "output": str(OUTPUT), "model": "deformer_m.pt",
            "model_folder": str(MODEL), "manual_checkpoint": "", "vram_profile": "auto",
            "last_result": "", "stem_folder": "", "last_log": "",
            "hide_silent": False, "remove_silent": False, "waveform_expanded": False}


def env_python():
    return next((p for p in (ENV / "Scripts/python.exe", ENV / "python.exe", ENV / "bin/python") if p.is_file()), None)

def runtime_env():
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PATH"] = os.pathsep.join([str(ENV), str(ENV / "Library/bin"), str(ENV / "Scripts"), env.get("PATH", "")])
    return env

def stamp():
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")

def read_settings():
    try:
        data = json.loads(SETTINGS.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {**DEFAULTS, **data}
    except (OSError, ValueError):
        pass
    return DEFAULTS.copy()

def save_settings(settings):
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    temp = SETTINGS.with_suffix(".json.tmp")
    temp.write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, SETTINGS)

ANALYSIS_NAME = "stem_analysis.json"
WAVE_BINS = 8192

def atomic_json(path, obj):
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex[:8] + ".tmp")
    try:
        tmp.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)

def read_analysis(folder):
    try:
        data = json.loads((folder / ANALYSIS_NAME).read_text(encoding="utf-8"))
        if data.get("version") == 1 and isinstance(data.get("stems"), dict):
            return data["stems"]
    except (OSError, ValueError, AttributeError):
        pass
    return {}

def proven_removed(entry):
    return (isinstance(entry, dict) and entry.get("silent") is True
            and entry.get("removed") is True and isinstance(entry.get("frames"), int)
            and entry["frames"] > 0 and isinstance(entry.get("rate"), int) and entry["rate"] > 0)

def result_complete(folder):
    if not folder.is_dir() or (folder / ".incomplete").exists():
        return False
    entries = read_analysis(folder)
    return all((folder / (key + ".wav")).is_file() or proven_removed(entries.get(key)) for key, _ in STEMS)

def file_signature(path):
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

def analysis_for_view(folder):
    # Old waveform caches must not hide a stem that was replaced on disk.
    data = read_analysis(folder)
    valid = {}
    for key, _ in STEMS:
        entry = data.get(key)
        if not isinstance(entry, dict):
            continue
        path = folder / (key + ".wav")
        if path.is_file():
            try:
                if entry.get("file") != file_signature(path):
                    continue
            except OSError:
                continue
        elif not proven_removed(entry):
            continue
        if not isinstance(entry.get("peaks"), list) or not isinstance(entry.get("frames"), int) or not isinstance(entry.get("rate"), int) or entry["rate"] <= 0 or entry["frames"] <= 0:
            continue
        valid[key] = entry
    return valid

def analyze_samples(frames, rate, get_blocks):
    """Fixed time bins with exact-zero detection, bounded temporary arrays."""
    import numpy as np
    if frames <= 0 or rate <= 0:
        raise RuntimeError("Cannot analyze an empty or invalid audio stem.")
    hop = max(1, (frames + WAVE_BINS - 1) // WAVE_BINS)
    block_frames = hop * max(1, 65536 // hop)
    peaks = []
    silent = True
    consumed = 0
    for block in get_blocks(block_frames):
        if not len(block):
            continue
        consumed += len(block)
        if np.any(block != 0):  # exact, not a threshold: NaN/Inf are NOT silence
            silent = False
        peak = np.max(np.abs(block), axis=1)
        # Non-finite samples must not produce an invalid JSON file or trigger deletion.
        peak = np.nan_to_num(peak, nan=0.0, posinf=1.0, neginf=1.0)
        if len(peak) % hop:
            peak = np.pad(peak, (0, hop - len(peak) % hop))
        peaks.extend(np.max(peak.reshape(-1, hop), axis=1).astype(float).tolist())
    if consumed != frames:
        raise RuntimeError(f"Audio changed during waveform analysis ({consumed} != {frames} samples).")
    # Keep a small, bounded cache; silence is decided before any rounding.
    return {"frames": int(frames), "rate": int(rate), "hop": int(hop),
            "peaks": [float(f"{v:.7g}") for v in peaks], "peak": float(max(peaks, default=0.0)),
            "silent": bool(silent), "removed": False}

def analyze_tensor(tensor, rate):
    data = tensor.detach().cpu().numpy().T
    return analyze_samples(data.shape[0], rate,
                           lambda block: (data[i:i+block] for i in range(0, len(data), block)))

def analyze_file(path):
    import soundfile as sf
    before = file_signature(path)
    with sf.SoundFile(str(path), mode="r") as f:
        # float64 avoids incorrectly rounding a tiny FLOAT/DOUBLE sample to zero.
        def blocks(size):
            while True:
                data = f.read(size, dtype="float64", always_2d=True)
                if not len(data):
                    break
                yield data
        entry = analyze_samples(len(f), f.samplerate, blocks)
    if file_signature(path) != before:
        raise RuntimeError(f"Stem changed while being analyzed: {path.name}")
    entry["file"] = before
    return entry

def analyze_result(folder, remove_silent=False):
    """Analyze existing result on a separate worker; deletion requires explicit opt-in."""
    if not result_complete(folder):
        raise RuntimeError("Incomplete DeFormer result; cannot analyze.")
    prior = read_analysis(folder)
    entries = {}
    print("WINDOW_TOTAL 12", flush=True)
    for i, (key, name) in enumerate(STEMS, 1):
        path = folder / (key + ".wav")
        if path.is_file():
            print(f"Analyzing {name}...", flush=True)
            entries[key] = analyze_file(path)
        elif proven_removed(prior.get(key)):
            entries[key] = prior[key]
        else:
            raise RuntimeError(f"Missing unverified stem: {path.name}")
        print(f"WINDOW_DONE {i}", flush=True)
    # Keep a valid manifest even if interrupted during deletion. Journal each
    # proven-zero removal before unlinking, and never unlink changed/symlinked files.
    manifest = folder / ANALYSIS_NAME
    atomic_json(manifest, {"version": 1, "stems": entries})
    if remove_silent:
        for key, name in STEMS:
            path = folder / (key + ".wav")
            entry = entries[key]
            if entry["silent"] is not True or not path.is_file() or path.is_symlink():
                continue
            if file_signature(path) != entry.get("file"):
                print(f"Skipped changed file {name}.", flush=True)
                continue
            entry["removed"] = True
            atomic_json(manifest, {"version": 1, "stems": entries})
            try:
                # Check once more after the journal write.
                if path.is_symlink() or file_signature(path) != entry.get("file"):
                    raise RuntimeError("File changed after scan.")
                path.unlink()
                print(f"Removed exact-zero stem: {path.name}", flush=True)
            except (OSError, RuntimeError) as exc:
                entry["removed"] = False
                atomic_json(manifest, {"version": 1, "stems": entries})
                print(f"Could not remove {path.name}: {exc}", flush=True)
    print("Waveform analysis finished.", flush=True)

def ffmpeg_path():
    for path in (ROOT / "presets/bin/ffmpeg.exe", ROOT / "presets/bin/ffmpeg",
                 ROOT / "presets/bin/ffmpeg/bin/ffmpeg.exe"):
        if path.is_file():
            return str(path)
    return shutil.which("ffmpeg")

# ==========================================================
# Built-in bounded-memory DeFormer inference (worker only)
# ==========================================================
import ctypes
from types import MethodType

GIB = 1024 ** 3
MIN_CPU_FREE_GIB = 4.0
QUERY_TILE = 128
# (attention rows, independent decoder slots, pointwise MLP token tile).
PROFILE_TUNING = {8: (2, 1, 2048), 12: (4, 1, 4096),
                  16: (8, 2, 8192), 24: (16, 4, 16384)}

def profile_plan(profile, free_bytes, total_bytes):
    """Ceiling is a maximum, never a request to allocate the entire budget."""
    if profile not in ("auto", "8", "12", "16", "24"):
        raise ValueError(f"Unknown VRAM profile: {profile}")
    reserve = int((0.75 if profile == "auto" else 0.5) * GIB)
    nominal = total_bytes if profile == "auto" else min(total_bytes, int(profile) * GIB)
    budget = max(0, min(nominal - reserve, free_bytes - reserve))
    # Downshift compute batch sizes when other software occupies dedicated VRAM.
    actual = budget / GIB
    tier = 24 if actual >= 17 else 16 if actual >= 11 else 12 if actual >= 7.5 else 8
    if profile != "auto":
        tier = min(tier, int(profile))
    rows, slots, tokens = PROFILE_TUNING[tier]
    return budget, reserve, tier, rows, slots, tokens


def windows_memory():
    """Available physical RAM and commit headroom, in bytes (Windows only)."""
    if os.name != "nt":
        return None

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    ms = MEMORYSTATUSEX()
    ms.dwLength = ctypes.sizeof(ms)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
        return None
    return ms.ullAvailPhys, ms.ullAvailPageFile


class MemoryGuard:
    def __init__(self, torch, profile='auto'):
        self.torch = torch
        self.profile = profile
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; CPU fallback is disabled.")
        torch.cuda.set_device(0)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("This safety backend requires native CUDA BF16 support.")
        free, total = torch.cuda.mem_get_info(0)
        (self.budget, self.reserve, self.tier, self.attention_rows,
         self.decode_slots, self.mlp_tokens) = profile_plan(profile, free, total)
        if self.budget < 3 * GIB:
            raise RuntimeError("Not enough free dedicated GPU memory. Finish other GPU jobs and retry.")
        torch.cuda.set_per_process_memory_fraction(self.budget / total, 0)
        torch.backends.cudnn.benchmark = False
        print(f"VRAM profile: {profile}; effective tuning: {self.tier} GB; "
              f"requested reserve: {self.reserve / GIB:.2f} GiB; "
              f"attention rows: {self.attention_rows}; decoder batch: {self.decode_slots}.", flush=True)
        print(f"Safety allocator ceiling: {self.budget / GIB:.2f} GiB; "
              f"GPU free at startup: {free / GIB:.2f}/{total / GIB:.2f} GiB. "
              "PyTorch allocations only; not a whole-driver memory limit.", flush=True)
        print(f"PyTorch {torch.__version__}; CUDA {torch.version.cuda}; cuDNN {torch.backends.cudnn.version()}", flush=True)
        self.check("Before loading model")

    def check(self, stage, *, log=True, extra_cpu=0):
        torch = self.torch
        free, total = torch.cuda.mem_get_info(0)
        reserved = torch.cuda.memory_reserved(0)
        allocated = torch.cuda.memory_allocated(0)
        # Reclaim idle CUDA cache if physical free memory is getting too low.
        if free < self.reserve:
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(0)
            reserved = torch.cuda.memory_reserved(0)
            allocated = torch.cuda.memory_allocated(0)
        cpu = windows_memory()
        if log:
            line = (f"[memory] {stage} | CUDA allocated {allocated / GIB:.2f} GiB; "
                    f"reserved {reserved / GIB:.2f} GiB; driver free {free / GIB:.2f} GiB")
            if cpu:
                line += f"; RAM free {cpu[0] / GIB:.2f} GiB; commit available {cpu[1] / GIB:.2f} GiB"
            print(line, flush=True)
        if free < self.reserve:
            raise RuntimeError(f"Safety stop: GPU free memory below {self.reserve / GIB:.2f} GiB; no automatic retry.")
        if cpu and min(cpu) < MIN_CPU_FREE_GIB * GIB + extra_cpu:
            raise RuntimeError("Safety stop: insufficient available RAM or commit headroom.")
        if allocated > self.budget:
            raise RuntimeError("Safety stop: PyTorch allocation ceiling exceeded.")


def configure_model(model, guard):
    """Attach chunked inference methods to this model instance only."""
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from deformer.model.layers import JointAttention, ResidualAttention, ResidualMLP
    from deformer.model.blocks import PerSlotReadout

    # Make the backend deterministic: no implicit dense SDPA fallback.
    # Some Windows wheels do not ship FlashAttention; try efficient attention
    # too, then fall back to bounded query tiles with the math backend.
    attention_rows = guard.attention_rows
    mlp_tokens = guard.mlp_tokens
    decode_slots = guard.decode_slots
    fused_backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
    unavailable = set()

    def attention(self, x, ids):
        B, L, C = x.shape
        if B > attention_rows:
            raise RuntimeError("Safety invariant: attention row limit exceeded.")
        q, k, v = self.qkv(x).view(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        cos, sin = self.rope(ids)
        q = self.rope.rotate(self.q_norm(q), cos, sin).to(torch.bfloat16).contiguous()
        k = self.rope.rotate(self.k_norm(k), cos, sin).to(torch.bfloat16).contiguous()
        v = v.to(torch.bfloat16).contiguous()
        # Full key/value sequence is retained: row partitioning does not change attention.
        key = (B, self.num_heads, L, self.head_dim)
        out = None
        if key not in unavailable:
            try:
                with sdpa_kernel(fused_backends):
                    out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
            except RuntimeError as exc:
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    raise
                message = str(exc).lower()
                if not any(t in message for t in ("no available kernel", "no viable backend",
                        "no suitable kernel", "no kernel found", "not compiled", "not supported")):
                    raise
                unavailable.add(key)
                print(f"[attention] Fused kernel unavailable for {key}; using exact bounded math tiles.", flush=True)
        if out is None:
            out = torch.empty_like(q)
            # Each query attends to ALL keys. No local-window approximation.
            with sdpa_kernel(SDPBackend.MATH):
                for start in range(0, L, QUERY_TILE):
                    end = min(start + QUERY_TILE, L)
                    out[:, :, start:end, :] = F.scaled_dot_product_attention(
                        q[:, :, start:end, :], k, v, dropout_p=0.0)
        return self.out(out.transpose(1, 2).reshape(B, L, C))

    def wrap_rows(original):
        def forward(self, x):
            if x.shape[0] <= attention_rows:
                return original(x)
            first = original(x[:attention_rows])
            out = first.new_empty(x.shape)
            out[:attention_rows].copy_(first)
            del first
            for i in range(attention_rows, x.shape[0], attention_rows):
                end = min(i + attention_rows, x.shape[0])
                out[i:end].copy_(original(x[i:end]))
            return out
        return forward

    def wrap_mlp(original):
        def forward(self, x):
            shape = x.shape
            flat = x.reshape(-1, shape[-1])
            if flat.shape[0] <= mlp_tokens:
                return original(x)
            first = original(flat[:mlp_tokens])
            out = first.new_empty(flat.shape)
            out[:mlp_tokens].copy_(first)
            del first
            for i in range(mlp_tokens, flat.shape[0], mlp_tokens):
                end = min(i + mlp_tokens, flat.shape[0])
                out[i:end].copy_(original(flat[i:end]))
            return out.reshape(shape)
        return forward

    counts = [0, 0, 0]
    for module in model.modules():
        if isinstance(module, JointAttention):
            module.forward = MethodType(attention, module)
            counts[0] += 1
        elif isinstance(module, ResidualAttention):
            module.forward = MethodType(wrap_rows(module.forward), module)
            counts[1] += 1
        elif isinstance(module, ResidualMLP):
            module.forward = MethodType(wrap_mlp(module.forward), module)
            counts[2] += 1
    if not all(counts):
        raise RuntimeError("Unexpected DeFormer module structure; refusing unsafe inference.")
    if not isinstance(model.upsamplers[-1], PerSlotReadout) or len(model.upsamplers[-1].slots) != model.n_slots:
        raise RuntimeError("Unexpected decoder structure; refusing unsafe inference.")

    for index, block in enumerate(model.bottleneck.blocks, 1):
        block.register_forward_pre_hook(
            lambda _module, _args, i=index: guard.check(f"De-Mix block {i}/{len(model.bottleneck.blocks)}")
        )

    window = 0
    def safe_forward(self, mix, additivity_mask=None):
        nonlocal window
        if additivity_mask is not None or mix.shape[0] != 1 or mix.shape[-1] != self.cfg.segment_samples:
            raise RuntimeError("Safety adapter supports one native inference window only.")
        window += 1
        # Reuse cached allocations between windows. MemoryGuard can release
        # cached blocks when actual driver free VRAM falls below the reserve.
        guard.check(f"Window {window}: STFT/encoder")
        length = mix.shape[-1]
        spec = self._stft(F.pad(mix, (0, self.cfg.stft_padding())))
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=True):
            latent, levels = self._encode(spec)
            del spec
            guard.check(f"Window {window}: bottleneck")
            slots = self.bottleneck(latent)
            del latent
            waves = []
            for start_slot in range(0, self.n_slots, decode_slots):
                end_slot = min(start_slot + decode_slots, self.n_slots)
                count = end_slot - start_slot
                guard.check(f"Window {window}: decode {start_slot+1}-{end_slot}/{self.n_slots}")
                # All slots in the group have independent decoder paths.
                # Shared weights and repeated encoder skips are unchanged.
                x = slots[:, start_slot:end_slot].permute(0, 1, 4, 2, 3).flatten(0, 1).contiguous()
                for fusion, upsample, (skip, sizes, sizes_in) in zip(
                        self.fusions, self.upsamplers, reversed(levels)):
                    x = fusion(x, skip.repeat_interleave(count, dim=0) if count > 1 else skip)
                    if isinstance(upsample, PerSlotReadout):
                        # Each slot has a distinct final upsampler. Read out
                        # individually, immediately offloading its waveform.
                        for local, slot in enumerate(range(start_slot, end_slot)):
                            spec_slot = upsample.slots[slot](x[local:local+1], sizes, sizes_in)
                            with torch.autocast("cuda", enabled=False):
                                wave = self._istft(spec_slot, 1)[..., :length].float().cpu()
                            del spec_slot
                            if not torch.isfinite(wave).all():
                                raise RuntimeError(f"Non-finite samples in {self.cfg.sources[slot]}; stopping.")
                            waves.append(wave)
                    else:
                        x = upsample(x, sizes, sizes_in)
                del x
            del slots, levels
        result = torch.cat(waves, dim=1)
        guard.check(f"Window {window}: completed")
        print(f"WINDOW_DONE {window}", flush=True)
        return result

    model.forward = MethodType(safe_forward, model)
    print(f"Safe inference active: {counts[0]} attention layers, {counts[2]} tiled MLPs, "
          f"{attention_rows} attention rows, {QUERY_TILE} query tile, {decode_slots} decoder slot(s) per group.", flush=True)
    return model


def separate_worker(source, checkpoint, dest, full_song=False, profile="auto", remove_silent=False):
    # This subprocess owns its environment. Do not inherit a disabled or
    # asynchronous allocator from unrelated FrameVision models.
    os.environ.pop("PYTORCH_NO_CUDA_MEMORY_CACHING", None)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "backend:native"
    os.environ["PYTORCH_ALLOC_CONF"] = "backend:native"
    import torch
    from deformer import Separator, load_model, read_audio, write_audio
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. No CPU fallback is enabled.")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    dest.mkdir(parents=True, exist_ok=False)
    marker = dest / ".incomplete"
    marker.touch()
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    guard = MemoryGuard(torch, profile)
    print("Mode:", "Full song" if full_song else "Safety test — first 4 seconds only", flush=True)
    normalized = dest / "_source_44100.wav"
    begin = dt.datetime.now()
    try:
        # ffmpeg guarantees stereo 44.1 kHz from common audio/video formats.
        ffmpeg = ffmpeg_path()
        if ffmpeg:
            print("Preparing stereo 44.1 kHz audio...", flush=True)
            subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                            "-i", str(source), "-vn",
                            *([] if full_song else ["-t", "4"]),
                            "-ac", "2", "-ar", "44100", "-c:a", "pcm_f32le",
                            str(normalized)], check=True)
            import soundfile as sf
            info = sf.info(str(normalized))
            guard.check("Normalized audio on disk", extra_cpu=info.frames * 4 * (2 * 12 * 2 + 8))
            wav, sr = read_audio(str(normalized))
        else:
            print("FFmpeg not found; trying upstream audio reader.", flush=True)
            import soundfile as sf
            info = sf.info(str(source))
            if info.samplerate != 44100 or info.channels != 2:
                raise RuntimeError("Without FFmpeg, use stereo 44.1 kHz audio.")
            frames = info.frames if full_song else min(info.frames, info.samplerate * 4)
            guard.check("Input audio on disk", extra_cpu=frames * 4 * (2 * 12 * 2 + 8))
            data, sr = sf.read(str(source), frames=frames, dtype="float32", always_2d=True)
            wav = torch.from_numpy(data.T.copy())
            # Upstream accepts stereo. Do not silently misinterpret multichannel input.
            if sr != 44100 or wav.ndim != 2 or wav.shape[0] != 2:
                raise RuntimeError("Without FFmpeg, use stereo 44.1 kHz audio.")
        if not full_song:
            wav = wav[..., :sr * 4].contiguous()
        if wav.shape[-1] == 0:
            raise RuntimeError("The input audio is empty.")
        # Upstream overlap-add keeps all output waveforms on CPU. Allow room
        # for accumulation plus normalization before allocating those arrays.
        guard.check("Audio ready", extra_cpu=wav.shape[-1] * 4 * (2 * 12 * 2 + 8))
        print("Loading", checkpoint.name, flush=True)
        model = load_model(str(checkpoint), device="cuda")
        configure_model(model, guard)
        separator = Separator(model, overlap=0.5, batch_size=1)
        guard.check("Model loaded")
        torch.cuda.reset_peak_memory_stats()
        count = len(separator._window_starts(max(wav.shape[-1], model.cfg.segment_samples)))
        print(f"WINDOW_TOTAL {count}", flush=True)
        print("Separating all 12 stems using bounded attention and sequential decoding.", flush=True)
        with torch.inference_mode():
            tracks = separator.separate(wav, sr)
        expected = {key for key, _ in STEMS}
        if set(tracks) != expected:
            raise RuntimeError(f"Unexpected stems returned: {list(tracks)}")
        entries = {}
        for key, _ in STEMS:
            entry = analyze_tensor(tracks[key], sr)
            path = dest / (key + ".wav")
            if remove_silent and entry["silent"]:
                entry["removed"] = True
                print("Omitted exact-zero stem:", path.name, flush=True)
            else:
                write_audio(str(path), tracks[key], sr)
                entry["file"] = file_signature(path)
                print("Saved", path.name, flush=True)
            entries[key] = entry
        atomic_json(dest / ANALYSIS_NAME, {"version": 1, "stems": entries})
        elapsed = (dt.datetime.now() - begin).total_seconds()
        summary = {"source": str(source), "checkpoint": checkpoint.name, "sample_rate": int(sr),
                   "seconds": elapsed, "safe_inference": True, "test_only": not full_song, "vram_profile": profile, "allocator_ceiling_gib": round(guard.budget / GIB, 3), "decoder_batch": guard.decode_slots, "peak_cuda_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3)}
        summary["silent_stems"] = [key for key, value in entries.items() if value["silent"]]
        summary["omitted_silent_stems"] = [key for key, value in entries.items() if value["removed"]]
        (dest / "separation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        marker.unlink()
        print(f"Finished in {elapsed:.1f} seconds. Peak allocated CUDA: {summary['peak_cuda_gib']} GiB", flush=True)
    finally:
        normalized.unlink(missing_ok=True)

def mix_worker(folder, mix_file, gains):
    import numpy as np
    import soundfile as sf
    from contextlib import ExitStack
    if not result_complete(folder):
        raise RuntimeError("Incomplete result: one or more non-silent source files are missing.")
    selected = [(folder / (key + ".wav"), float(gains.get(key, 0))) for key, _ in STEMS
                if float(gains.get(key, 0)) > 0 and (folder / (key + ".wav")).is_file()]
    if not selected:
        raise RuntimeError("Enable at least one stem above 0%.")
    # Two passes, avoiding loading an entire song into memory; attenuate only if clipping.
    def blocks(stack):
        files = [(stack.enter_context(sf.SoundFile(str(path))), gain) for path, gain in selected]
        signature = (files[0][0].samplerate, files[0][0].channels, len(files[0][0]))
        if any((f.samplerate, f.channels, len(f)) != signature for f, _ in files):
            raise RuntimeError("Stem lengths, channels or sample rates do not match.")
        def chunks():
            while True:
                data = [f.read(65536, dtype="float32", always_2d=True) * gain for f, gain in files]
                if not len(data[0]):
                    break
                yield np.sum(data, axis=0, dtype=np.float32)
        return signature, chunks()
    peak = 0.0
    with ExitStack() as stack:
        _, chunks = blocks(stack)
        for data in chunks:
            peak = max(peak, float(np.max(np.abs(data))))
    scale = min(1.0, 0.999 / peak) if peak else 1.0
    temporary = mix_file.with_name("." + mix_file.stem + "_" + uuid.uuid4().hex[:8] + ".partial.wav")
    try:
        with ExitStack() as stack:
            (rate, channels, _), chunks = blocks(stack)
            with sf.SoundFile(str(temporary), mode="w", format="WAV", subtype="PCM_24", samplerate=rate, channels=channels) as out:
                for data in chunks:
                    out.write(data * scale)
        os.replace(temporary, mix_file)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Mix saved: {mix_file} (peak scaling {scale:.3f})", flush=True)

def worker_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["separate", "mix", "analyze"], required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--gains")
    parser.add_argument("--profile", default="auto", choices=["auto", "8", "12", "16", "24"])
    parser.add_argument("--full-song", action="store_true", help="Opt in to processing the entire input; default is first 4 seconds.")
    parser.add_argument("--remove-silent", action="store_true", help="Omit or remove only exact-zero stems.")
    parser.add_argument("--diagnostic-log", type=Path)
    args = parser.parse_args()
    # Independent worker-side log: the GUI may stop responding before it can
    # consume stdout. Flush diagnostics to disk at each flush call.
    if args.diagnostic_log:
        class Tee:
            def __init__(self, stream, file):
                self.stream, self.file = stream, file
            def write(self, text):
                self.file.write(text)
                return self.stream.write(text)
            def flush(self):
                self.file.flush()
                try:
                    os.fsync(self.file.fileno())
                except OSError:
                    pass
                self.stream.flush()
            def __getattr__(self, key):
                return getattr(self.stream, key)
        args.diagnostic_log.parent.mkdir(parents=True, exist_ok=True)
        diagnostic = args.diagnostic_log.open("a", encoding="utf-8", buffering=1)
        sys.stdout = Tee(sys.stdout, diagnostic)
        sys.stderr = Tee(sys.stderr, diagnostic)
    try:
        if args.worker == "separate":
            separate_worker(args.source, args.checkpoint, args.dest, args.full_song, args.profile, args.remove_silent)
        elif args.worker == "analyze":
            analyze_result(args.dest, args.remove_silent)
        else:
            mix_worker(args.folder, args.dest, json.loads(args.gains))
    except Exception:
        traceback.print_exc()
        return 1
    return 0

def gui_main():
    from PySide6.QtCore import Qt, QProcess, QProcessEnvironment, QUrl, Signal, QRectF, QPointF
    from PySide6.QtGui import QDesktopServices, QTextCursor, QPainter, QPainterPath, QColor, QPen, QPalette, QPixmap
    from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
    from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QGridLayout, QLabel, QPushButton, QLineEdit, QComboBox, QCheckBox, QSlider,
        QFileDialog, QMessageBox, QScrollArea, QPlainTextEdit, QProgressBar, QGroupBox, QTabWidget)

    class NoWheelCombo(QComboBox):
        def wheelEvent(self, event):
            event.ignore()

    class NoWheelSlider(QSlider):
        def wheelEvent(self, event):
            event.ignore()

    class WaveformCanvas(QWidget):
        seekRequested = Signal(str, int)
        viewChanged = Signal(float, float)
        LEFT = 184
        TOP = 29
        ROW = 40
        COLORS = ("#4e9dc8", "#9277cf", "#4ba983", "#c89b48", "#5d9bb4", "#cd785e",
                  "#7ba54c", "#b48755", "#668ada", "#be76a8", "#7d8d9f", "#5ea9a4")

        def __init__(self):
            super().__init__()
            self.entries = {}
            self.visible_rows = []
            self.playable = set()
            self.zoom = 1.0
            self.start = 0.0
            self.duration = 0
            self.position = 0
            self.drag_origin = None
            self._cache = None
            self.setMinimumHeight(72)
            self.setMouseTracking(True)
            self.setToolTip("Click a stem to preview at that time. Scroll to zoom; right/middle drag or Shift+wheel to pan.")

        def set_data(self, entries, hidden, playable, reset=False):
            self.entries = entries
            self.playable = playable
            self.visible_rows = [(key, name, i) for i, (key, name) in enumerate(STEMS)
                                 if key in entries and key not in hidden]
            self.duration = max((round(e["frames"] * 1000 / e["rate"]) for e in entries.values()), default=0)
            if reset:
                self.position = 0
                self.zoom, self.start = 1.0, 0.0
                self.viewChanged.emit(self.zoom, self.start)
            height = max(72, self.TOP + self.ROW * len(self.visible_rows) + 2)
            self.setMinimumHeight(height)
            self.setMaximumHeight(height)
            self._cache = None
            self.update()

        @staticmethod
        def time_label(ms):
            seconds = int(max(0, ms) / 1000)
            return f"{seconds//60}:{seconds%60:02d}"

        def set_position(self, pos):
            self.position = int(pos)
            self.update()

        def set_view(self, zoom, start):
            self.zoom = min(32.0, max(1.0, float(zoom)))
            self.start = min(max(0.0, float(start)), 1.0 - 1.0/self.zoom)
            self.viewChanged.emit(self.zoom, self.start)
            self._cache = None
            self.update()

        def zoom_at(self, factor, anchor=0.5):
            z = min(32.0, max(1.0, self.zoom * factor))
            center = self.start + anchor / self.zoom
            self.set_view(z, center - anchor / z)

        def set_pan(self, value):
            self.set_view(self.zoom, (value / 1000.0) * (1.0 - 1.0/self.zoom))

        def paintEvent(self, event):
            if self._cache is None or self._cache.size() != self.size():
                self._cache = QPixmap(self.size())
                static = QPainter(self._cache)
                try:
                    self.draw_static(static)
                finally:
                    static.end()
            p = QPainter(self)
            p.drawPixmap(0, 0, self._cache)
            if self.duration and self.visible_rows:
                fraction = self.position/self.duration
                if self.start <= fraction <= self.start+1/self.zoom:
                    plot = max(1, self.width()-self.LEFT-8)
                    x = self.LEFT + (fraction-self.start)*self.zoom*plot
                    p.setPen(QPen(self.palette().color(QPalette.ColorRole.Highlight), 2))
                    p.drawLine(QPointF(x, self.TOP), QPointF(x, self.height()))

        def draw_static(self, p):
            pal = self.palette()
            bg = pal.color(QPalette.ColorRole.Base)
            alt = pal.color(QPalette.ColorRole.AlternateBase)
            fg = pal.color(QPalette.ColorRole.Text)
            mid = pal.color(QPalette.ColorRole.Mid)
            p.fillRect(self.rect(), bg)
            plot = max(1, self.width() - self.LEFT - 8)
            if not self.visible_rows:
                p.setPen(fg)
                p.drawText(QRectF(8, 0, self.width()-16, self.height()),
                           Qt.AlignmentFlag.AlignCenter, "No visible waveform data")
                return
            # One shared time ruler and a single view range for all stems.
            p.setPen(mid)
            p.drawLine(self.LEFT, self.TOP-2, self.LEFT+plot, self.TOP-2)
            for i in range(6):
                fraction = self.start + (i/5) / self.zoom
                x = self.LEFT + i*plot/5
                t = self.time_label(fraction*self.duration)
                p.setPen(fg)
                p.drawText(QRectF(x-24, 0, 48, 23), Qt.AlignmentFlag.AlignCenter, t)
                p.setPen(mid)
                p.drawLine(QPointF(x, self.TOP-7), QPointF(x, self.TOP-2))
            for row, (key, name, idx) in enumerate(self.visible_rows):
                entry = self.entries[key]
                y = self.TOP + row*self.ROW
                if row % 2:
                    p.fillRect(QRectF(0, y, self.width(), self.ROW), alt)
                p.setPen(fg)
                text = name + (" (removed)" if key not in self.playable else " (silent)" if entry.get("silent") else "")
                p.drawText(QRectF(6, y, self.LEFT-10, self.ROW), Qt.AlignmentFlag.AlignVCenter, text)
                cy = y+self.ROW/2
                p.setPen(mid)
                p.drawLine(QPointF(self.LEFT, cy), QPointF(self.LEFT+plot, cy))
                peaks = entry.get("peaks", [])
                if not peaks or entry.get("silent"):
                    continue
                hop = max(1, int(entry.get("hop", 1)))
                rate = entry["rate"]
                # Scale time by sample rate, not by bin count, so final partial
                # bins and stems with different lengths remain aligned.
                bins_per_view = self.duration / 1000 * rate / hop / self.zoom
                start_bin = self.start * self.duration / 1000 * rate / hop
                # Per-stem peak normalization for spotting soft instruments.
                scale = float(entry.get("peak", 0)) or 1.0
                path = QPainterPath()
                for px in range(plot):
                    left = int(start_bin + px/plot*bins_per_view)
                    right = max(left+1, int(start_bin+(px+1)/plot*bins_per_view)+1)
                    if left >= len(peaks):
                        break
                    amplitude = min(1.0, max(peaks[left:min(right, len(peaks))], default=0.0)/scale)
                    if amplitude:
                        length = amplitude*(self.ROW/2-3)
                        x = self.LEFT + px
                        path.moveTo(x, cy-length)
                        path.lineTo(x, cy+length)
                p.setPen(QPen(QColor(self.COLORS[idx]), 1))
                p.drawPath(path)

        def wheelEvent(self, event):
            if not self.visible_rows:
                event.ignore()
                return
            delta = event.angleDelta().y() or event.angleDelta().x()
            if not delta:
                event.ignore()
                return
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.set_view(self.zoom, self.start - delta/120 * 0.1/self.zoom)
            else:
                plot = max(1, self.width()-self.LEFT-8)
                anchor = min(1.0, max(0.0, (event.position().x()-self.LEFT)/plot))
                self.zoom_at(1.25**(delta/120), anchor)
            event.accept()

        def mousePressEvent(self, event):
            if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
                self.drag_origin = (event.position().x(), self.start)
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return
            if event.button() == Qt.MouseButton.LeftButton:
                row = int((event.position().y()-self.TOP)//self.ROW)
                if self.duration and 0 <= row < len(self.visible_rows) and event.position().x() >= self.LEFT:
                    key = self.visible_rows[row][0]
                    if key in self.playable:
                        plot = max(1, self.width()-self.LEFT-8)
                        fraction = min(1.0, max(0.0, self.start+(event.position().x()-self.LEFT)/plot/self.zoom))
                        self.seekRequested.emit(key, int(fraction*self.duration))
                        event.accept()
                        return
            super().mousePressEvent(event)

        def mouseMoveEvent(self, event):
            if self.drag_origin is not None:
                x, start = self.drag_origin
                plot = max(1, self.width()-self.LEFT-8)
                self.set_view(self.zoom, start-(event.position().x()-x)/plot/self.zoom)
                event.accept()
                return
            super().mouseMoveEvent(event)

        def mouseReleaseEvent(self, event):
            if self.drag_origin is not None:
                self.drag_origin = None
                self.unsetCursor()
                event.accept()
                return
            super().mouseReleaseEvent(event)

    class Window(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("FrameVision • DeFormer Meta — standalone 0.4")
            self.settings = read_settings()
            self.result = None
            self.pending = None
            self.job_kind = ""
            self.log_path = None
            self.cancel_requested = False
            self.wave_data = {}
            self.pending_seek = None
            self.player = QMediaPlayer(self)
            self.audio = QAudioOutput(self)
            self.player.setAudioOutput(self.audio)
            self.audio.setVolume(0.8)
            self.player.errorOccurred.connect(lambda *_: self.status.setText("Playback error: " + self.player.errorString()))
            self.player.positionChanged.connect(self.update_position)
            self.player.durationChanged.connect(self.update_duration)
            self.player.mediaStatusChanged.connect(self.apply_pending_seek)
            self.process = QProcess(self)
            self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
            self.process.readyReadStandardOutput.connect(self.read_log)
            self.process.finished.connect(self.finished)
            self.process.errorOccurred.connect(self.process_error)

            central = QWidget()
            outer = QVBoxLayout(central)
            self.setCentralWidget(central)
            header = QLabel("DeFormer — 12-stem music separation")
            header.setStyleSheet("font-size: 22px; font-weight: bold;")
            outer.addWidget(header)
            notice = QLabel('Meta FAIR • Non-commercial use only — <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a> • <a href="https://huggingface.co/facebook/DeFormer">Model access</a>')
            notice.setOpenExternalLinks(True)
            outer.addWidget(notice)
            self.tabs = QTabWidget()
            outer.addWidget(self.tabs, 1)
            def scroll_tab(name):
                scroll = QScrollArea()
                scroll.setWidgetResizable(True)
                scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
                pane = QWidget()
                layout = QVBoxLayout(pane)
                scroll.setWidget(pane)
                self.tabs.addTab(scroll, name)
                return layout
            layout = scroll_tab("Separation")
            settings_layout = scroll_tab("Settings")

            input_group = QGroupBox("Separation")
            g = QGridLayout(input_group)
            self.source = QLineEdit(str(self.settings["input"]))
            browse_in = QPushButton("Browse…")
            browse_in.clicked.connect(self.browse_source)
            g.addWidget(QLabel("Input audio / video"), 0, 0)
            g.addWidget(self.source, 0, 1)
            g.addWidget(browse_in, 0, 2)
            self.active_summary = QLabel()
            self.active_summary.setWordWrap(True)
            g.addWidget(self.active_summary, 1, 0, 1, 3)
            self.test_only = QCheckBox("Safety test — first 4 seconds only (one native window)")
            self.test_only.setChecked(True)
            self.test_only.setToolTip("Start with one native four-second window. Disable only after a stable test.")
            g.addWidget(self.test_only, 2, 0, 1, 3)
            layout.addWidget(input_group)

            performance = QGroupBox("Performance")
            pg = QGridLayout(performance)
            self.profile = NoWheelCombo()
            for label, key in PROFILE_CHOICES:
                self.profile.addItem(label, key)
            idx = self.profile.findData(self.settings["vram_profile"])
            self.profile.setCurrentIndex(max(0, idx))
            pg.addWidget(QLabel("VRAM profile"), 0, 0)
            pg.addWidget(self.profile, 0, 1, 1, 2)
            self.profile_description = QLabel()
            self.profile_description.setWordWrap(True)
            pg.addWidget(self.profile_description, 1, 0, 1, 3)
            settings_layout.addWidget(performance)

            paths = QGroupBox("Models, folders and output")
            paths_grid = QGridLayout(paths)
            paths_grid.setColumnStretch(1, 1)
            self.model_directory = QLineEdit(str(self.settings["model_folder"]))
            self.manual_checkpoint = QLineEdit(str(self.settings["manual_checkpoint"]))
            self.manual_checkpoint.setPlaceholderText("Optional override — leave empty for selected model")
            self.destination = QLineEdit(str(self.settings["output"]))
            self.stem_folder = QLineEdit(str(self.settings["stem_folder"] or self.settings["last_result"]))
            self.model = NoWheelCombo()
            for label, fn in MODELS:
                self.model.addItem(label, fn)
            idx = self.model.findData(self.settings["model"])
            self.model.setCurrentIndex(max(0, idx))
            def path_row(row, label, widget, slot):
                button = QPushButton("Browse…")
                button.clicked.connect(slot)
                paths_grid.addWidget(QLabel(label), row, 0)
                paths_grid.addWidget(widget, row, 1)
                paths_grid.addWidget(button, row, 2)
            path_row(0, "Model folder", self.model_directory, self.browse_model_folder)
            paths_grid.addWidget(QLabel("Model"), 1, 0)
            paths_grid.addWidget(self.model, 1, 1, 1, 2)
            path_row(2, "Manual checkpoint", self.manual_checkpoint, self.browse_checkpoint)
            clear_checkpoint = QPushButton("Use selected model")
            clear_checkpoint.clicked.connect(self.clear_checkpoint)
            paths_grid.addWidget(clear_checkpoint, 3, 1, 1, 2)
            path_row(4, "Default output folder", self.destination, self.browse_output)
            path_row(5, "Existing stems folder", self.stem_folder, self.browse_stems)
            load = QPushButton("Load existing stems")
            load.clicked.connect(self.load_existing)
            paths_grid.addWidget(load, 6, 1, 1, 2)
            settings_layout.addWidget(paths)

            stem_options = QGroupBox("Silent stems")
            stem_options_layout = QVBoxLayout(stem_options)
            self.hide_silent = QCheckBox("Hide 100% silent stems in mixer and waveforms")
            self.hide_silent.setChecked(bool(self.settings["hide_silent"]))
            self.remove_silent = QCheckBox("Do not save 100% silent WAV stems in new separations")
            self.remove_silent.setChecked(bool(self.settings["remove_silent"]))
            self.remove_silent.setToolTip("Only exactly zero-valued samples qualify. Quiet or nearly silent audio is kept.")
            self.remove_existing_button = QPushButton("Remove 100% silent files from loaded result…")
            self.remove_existing_button.clicked.connect(self.remove_existing_silent)
            self.remove_existing_button.setEnabled(False)
            stem_options_layout.addWidget(self.hide_silent)
            stem_options_layout.addWidget(self.remove_silent)
            stem_options_layout.addWidget(self.remove_existing_button)
            settings_layout.addWidget(stem_options)

            install_group = QGroupBox("Installation")
            install_layout = QHBoxLayout(install_group)
            self.install_button = QPushButton("Repair / Install DeFormer")
            self.install_button.clicked.connect(self.repair_install)
            install_layout.addWidget(self.install_button)
            install_layout.addStretch()
            settings_layout.addWidget(install_group)

            mixer = QGroupBox("Stem preview / mix export")
            mix = QGridLayout(mixer)
            self.folder_label = QLabel("No separated stems loaded.")
            self.folder_label.setWordWrap(True)
            mix.addWidget(self.folder_label, 0, 0, 1, 4)
            mix.addWidget(QLabel("Include"), 1, 0)
            mix.addWidget(QLabel("Instrument"), 1, 1)
            mix.addWidget(QLabel("Mix volume"), 1, 2)
            mix.addWidget(QLabel("Preview (single stem)"), 1, 3)
            self.controls = {}
            self.preview_buttons = []
            self.row_widgets = {}
            self.stem_buttons = {}
            for row, (key, name) in enumerate(STEMS, 2):
                check = QCheckBox()
                check.setChecked(True)
                volume = NoWheelSlider(Qt.Orientation.Horizontal)
                volume.setRange(0, 150)
                volume.setValue(100)
                value = QLabel("100%")
                volume.valueChanged.connect(lambda n, label=value: label.setText(f"{n}%"))
                vbox = QHBoxLayout()
                vbox.addWidget(volume, 1)
                vbox.addWidget(value)
                button = QPushButton("Play")
                button.clicked.connect(lambda _, k=key: self.preview(k))
                button.setEnabled(False)
                self.preview_buttons.append(button)
                self.controls[key] = (check, volume)
                mix.addWidget(check, row, 0)
                name_label = QLabel(name)
                mix.addWidget(name_label, row, 1)
                mix.addLayout(vbox, row, 2)
                mix.addWidget(button, row, 3)
                self.row_widgets[key] = (check, name_label, volume, value, button)
                self.stem_buttons[key] = button
            self.seek = NoWheelSlider(Qt.Orientation.Horizontal)
            self.seek.setRange(0, 0)
            self.seek.sliderMoved.connect(self.player.setPosition)
            self.position = QLabel("00:00 / 00:00")
            stop = QPushButton("Stop preview")
            stop.clicked.connect(self.player.stop)
            pause = QPushButton("Play / pause")
            pause.clicked.connect(self.toggle_play)
            mix.addWidget(self.seek, 14, 0, 1, 3)
            mix.addWidget(self.position, 14, 3)
            mix.addWidget(pause, 15, 2)
            mix.addWidget(stop, 15, 3)
            reset = QPushButton("Reset mix")
            reset.clicked.connect(self.reset_mix)
            self.export_button = QPushButton("Export mix (WAV)")
            self.export_button.clicked.connect(self.export_mix)
            self.export_button.setEnabled(False)
            mix.addWidget(reset, 16, 0, 1, 2)
            mix.addWidget(self.export_button, 16, 2, 1, 2)
            layout.addWidget(mixer)
            self.wave_toggle = QPushButton(("▾" if self.settings["waveform_expanded"] else "▸") + " Stem waveforms")
            self.wave_toggle.setCheckable(True)
            self.wave_toggle.setChecked(bool(self.settings["waveform_expanded"]))
            layout.addWidget(self.wave_toggle)
            self.wave_panel = QWidget()
            wave_layout = QVBoxLayout(self.wave_panel)
            wave_layout.setContentsMargins(0, 0, 0, 0)
            wave_controls = QHBoxLayout()
            self.wave_load = QPushButton("Load / refresh waveforms")
            self.wave_load.clicked.connect(self.load_waveforms)
            self.wave_load.setEnabled(False)
            zoom_out = QPushButton("−")
            zoom_in = QPushButton("+")
            zoom_fit = QPushButton("Fit")
            self.wave_zoom = QLabel("1.0×")
            self.waveform = WaveformCanvas()
            zoom_out.clicked.connect(lambda: self.waveform.zoom_at(1/1.5))
            zoom_in.clicked.connect(lambda: self.waveform.zoom_at(1.5))
            zoom_fit.clicked.connect(lambda: self.waveform.set_view(1, 0))
            wave_controls.addWidget(self.wave_load)
            wave_controls.addStretch()
            wave_controls.addWidget(QLabel("Zoom"))
            wave_controls.addWidget(zoom_out)
            wave_controls.addWidget(self.wave_zoom)
            wave_controls.addWidget(zoom_in)
            wave_controls.addWidget(zoom_fit)
            wave_layout.addLayout(wave_controls)
            self.wave_status = QLabel("Load a separation result to view its waveforms.")
            self.wave_status.setWordWrap(True)
            wave_layout.addWidget(self.wave_status)
            wave_layout.addWidget(self.waveform)
            self.wave_pan = NoWheelSlider(Qt.Orientation.Horizontal)
            self.wave_pan.setRange(0, 1000)
            self.wave_pan.setEnabled(False)
            self.wave_pan.valueChanged.connect(self.waveform.set_pan)
            wave_layout.addWidget(self.wave_pan)
            self.waveform.viewChanged.connect(self.update_wave_view)
            self.waveform.seekRequested.connect(self.preview_at)
            self.wave_panel.setVisible(self.wave_toggle.isChecked())
            layout.addWidget(self.wave_panel)
            self.log = QPlainTextEdit()
            self.log.setReadOnly(True)
            self.log.setMaximumBlockCount(3000)
            self.log.setMinimumHeight(245)
            log_group = QGroupBox("Job log")
            log_layout = QVBoxLayout(log_group)
            log_row = QHBoxLayout()
            self.log_location = QLabel(str(LOGS))
            self.log_location.setWordWrap(True)
            log_folder = QPushButton("Open logs folder")
            log_folder.clicked.connect(self.open_logs)
            log_row.addWidget(self.log_location, 1)
            log_row.addWidget(log_folder)
            log_layout.addLayout(log_row)
            log_layout.addWidget(self.log, 1)
            settings_layout.addWidget(log_group, 1)
            layout.addStretch()
            self.status = QLabel("Ready")
            self.progress = QProgressBar()
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.progress.setTextVisible(False)
            outer.addWidget(self.status)
            outer.addWidget(self.progress)
            actions = QHBoxLayout()
            self.start = QPushButton("Separate 12 stems")
            self.start.clicked.connect(self.start_separation)
            self.cancel = QPushButton("Cancel job")
            self.cancel.clicked.connect(self.cancel_job)
            self.cancel.setEnabled(False)
            folder = QPushButton("Open output folder")
            folder.clicked.connect(self.open_output)
            actions.addWidget(folder)
            actions.addStretch()
            actions.addWidget(self.cancel)
            actions.addWidget(self.start)
            outer.addLayout(actions)
            self._busy = False
            self.source.editingFinished.connect(self.persist)
            self.destination.editingFinished.connect(self.persist)
            self.stem_folder.editingFinished.connect(self.persist)
            self.model_directory.editingFinished.connect(self.refresh_model_choices)
            self.manual_checkpoint.editingFinished.connect(self.update_settings_summary)
            self.model.currentIndexChanged.connect(self.update_settings_summary)
            self.profile.currentIndexChanged.connect(self.update_settings_summary)
            self.hide_silent.toggled.connect(self.silent_visibility_changed)
            self.remove_silent.toggled.connect(self.persist)
            self.wave_toggle.toggled.connect(self.toggle_waveforms)
            self.refresh_model_choices()
            self.restore_log()
            last = Path(self.settings["last_result"]) if self.settings["last_result"] else None
            if last and result_complete(last):
                self.set_result(last, remember_folder=False)
            self.persist()

        def persist(self, *_):
            self.settings.update(input=self.source.text(), output=self.destination.text(),
                                 model=self.model.currentData(), vram_profile=self.profile.currentData(),
                                 model_folder=self.model_directory.text(),
                                 manual_checkpoint=self.manual_checkpoint.text(),
                                 stem_folder=self.stem_folder.text(),
                                 hide_silent=self.hide_silent.isChecked(),
                                 remove_silent=self.remove_silent.isChecked(),
                                 waveform_expanded=self.wave_toggle.isChecked())
            try:
                save_settings(self.settings)
            except OSError as exc:
                self.status.setText("Couldn't save settings: " + str(exc))

        def browse_source(self):
            path, _ = QFileDialog.getOpenFileName(self, "Select audio or video", self.source.text() or str(ROOT),
                "Media (*.wav *.flac *.mp3 *.m4a *.aac *.ogg *.opus *.mp4 *.mkv *.webm *.mov);;All files (*)")
            if path:
                self.source.setText(path)
                self.persist()

        def model_root(self):
            return Path(self.model_directory.text().strip() or str(MODEL)).expanduser().resolve()

        def selected_checkpoint(self):
            manual = self.manual_checkpoint.text().strip()
            if manual:
                return Path(manual).expanduser().resolve()
            return self.model_root() / self.model.currentData()

        def refresh_model_choices(self, *_):
            selected = self.model.currentData() or self.settings["model"]
            self.model.blockSignals(True)
            self.model.clear()
            for label, fn in MODELS:
                self.model.addItem(label + ("" if (self.model_root() / fn).is_file() else " (not installed)"), fn)
            self.model.setCurrentIndex(max(0, self.model.findData(selected)))
            self.model.blockSignals(False)
            self.update_settings_summary()

        def update_settings_summary(self, *_):
            profile = self.profile.currentData()
            if profile == "auto":
                desc = "Auto: reserve approximately 0.75 GiB of presently free VRAM."
            else:
                desc = f"{profile} GB profile: up to {int(profile)-0.5:.1f} GiB allocator ceiling; reserve approximately 0.5 GiB."
            self.profile_description.setText(desc + " Batching adapts to actual free VRAM. Driver allocations are outside this ceiling.")
            checkpoint = self.selected_checkpoint()
            self.active_summary.setText(f"Model: {checkpoint.name}  •  VRAM: {self.profile.currentText()}"
                                        + ("" if checkpoint.is_file() else "  •  Checkpoint missing"))
            self.persist()

        def browse_model_folder(self):
            path = QFileDialog.getExistingDirectory(self, "Select model folder", str(self.model_root()))
            if path:
                self.model_directory.setText(path)
                self.refresh_model_choices()

        def browse_checkpoint(self):
            path, _ = QFileDialog.getOpenFileName(self, "Select a trusted DeFormer checkpoint",
                self.manual_checkpoint.text() or str(self.model_root()), "Official DeFormer checkpoint (*.pt *.pth);;All files (*)")
            if path:
                self.manual_checkpoint.setText(path)
                self.update_settings_summary()

        def clear_checkpoint(self):
            self.manual_checkpoint.clear()
            self.update_settings_summary()

        def browse_output(self):
            path = QFileDialog.getExistingDirectory(self, "Select output folder", self.destination.text() or str(OUTPUT))
            if path:
                self.destination.setText(path)
                self.persist()

        def browse_stems(self):
            path = QFileDialog.getExistingDirectory(self, "Folder containing all 12 WAV stems",
                self.stem_folder.text() or str(self.result or OUTPUT))
            if path:
                self.stem_folder.setText(path)
                self.persist()

        def load_existing(self):
            if self._busy:
                QMessageBox.information(self, "Job active", "Wait for the current job before loading a different result.")
                return
            path = self.stem_folder.text().strip()
            if not path:
                self.browse_stems()
                path = self.stem_folder.text().strip()
            if not path:
                return
            folder = Path(path).expanduser().resolve()
            if not result_complete(folder):
                QMessageBox.warning(self, "Missing stems", "Select a complete DeFormer result folder.")
                return
            self.set_result(folder)
            self.tabs.setCurrentIndex(0)

        def open_logs(self):
            try:
                LOGS.mkdir(parents=True, exist_ok=True)
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(LOGS)))
            except OSError as exc:
                QMessageBox.warning(self, "Logs", str(exc))

        def restore_log(self):
            previous = self.settings.get("last_log")
            if not previous:
                return
            try:
                path = Path(previous).resolve()
                if not path.is_relative_to(LOGS.resolve()) or not path.is_file():
                    return
                with path.open("rb") as f:
                    f.seek(max(0, path.stat().st_size - 256 * 1024))
                    tail = f.read().decode("utf-8", errors="replace")
                self.log.setPlainText(tail)
                self.log.moveCursor(QTextCursor.MoveOperation.End)
                self.log_location.setText(str(path))
            except OSError:
                pass

        def repair_install(self):
            if self._busy:
                QMessageBox.information(self, "Job active", "Finish or cancel the current job before installing.")
                return
            bat = ROOT / "presets/extra_env/deformer-install.bat"
            py = ROOT / "presets/extra_env/deformer-install.py"
            if not bat.is_file() and not py.is_file():
                QMessageBox.warning(self, "Installer missing", "The DeFormer installer was not found in presets/extra_env.")
                return
            selected = self.model.currentData()
            if QMessageBox.question(self, "Repair / Install DeFormer",
                f"Launch the existing installer for {selected} in the standard models/deformer-meta folder "
                "and close the helper so its environment files can be repaired? "
                "Custom checkpoint and model-folder settings will not be overwritten.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
            self.persist()
            args = ["--models", selected]
            try:
                if os.name == "nt" and bat.is_file():
                    subprocess.Popen([os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", "call", str(bat), *args],
                                     cwd=str(ROOT), creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
                elif py.is_file():
                    subprocess.Popen([sys.executable, str(py), *args], cwd=str(ROOT),
                                     **({"creationflags": getattr(subprocess, "CREATE_NEW_CONSOLE", 0)} if os.name == "nt" else {}))
                else:
                    raise RuntimeError("The Windows batch launcher requires Windows.")
            except (OSError, RuntimeError) as exc:
                QMessageBox.warning(self, "Installer", str(exc))
                return
            self.close()

        def update_wave_view(self, zoom, start):
            self.wave_zoom.setText(f"{zoom:.1f}×")
            self.wave_pan.blockSignals(True)
            self.wave_pan.setEnabled(zoom > 1)
            self.wave_pan.setValue(round(1000 * start/(1-1/zoom)) if zoom > 1 else 0)
            self.wave_pan.blockSignals(False)

        def toggle_waveforms(self, expanded):
            self.wave_panel.setVisible(expanded)
            self.wave_toggle.setText(("▾" if expanded else "▸") + " Stem waveforms")
            self.persist()
            if expanded and self.result and len(self.wave_data) != len(STEMS) and not self._busy:
                self.load_waveforms()

        def silent_visibility_changed(self, *_):
            self.persist()
            self.apply_stem_visibility()
            if self.hide_silent.isChecked() and self.result and len(self.wave_data) != len(STEMS) and not self._busy:
                self.load_waveforms()

        def load_waveforms(self):
            if not self.result or self._busy:
                return
            self.pending = self.result
            self.launch("analyze", ["--dest", str(self.pending)])

        def remove_existing_silent(self):
            if not self.result or self._busy:
                return
            if QMessageBox.question(self, "Remove silent stems from disk",
                "Scan every sample of the loaded result, then permanently delete only WAV files "
                "whose entire audio content is exactly zero? Quiet audio will be retained. "
                "The waveform manifest will identify removed stems.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
            self.player.stop()
            self.player.setSource(QUrl())
            self.pending_seek = None
            self.pending = self.result
            self.launch("analyze", ["--dest", str(self.pending), "--remove-silent"])

        def apply_stem_visibility(self, reset=False):
            hidden = {key for key, entry in self.wave_data.items()
                      if self.hide_silent.isChecked() and entry.get("silent") is True}
            playable = {key for key, _ in STEMS if self.result and (self.result / (key + ".wav")).is_file()}
            for key, widgets in self.row_widgets.items():
                entry = self.wave_data.get(key, {})
                for widget in widgets:
                    widget.setVisible(key not in hidden)
                check, label, volume, value, button = widgets
                check.setEnabled(key in playable)
                volume.setEnabled(key in playable)
                button.setEnabled(key in playable)
                if key not in playable and self.result:
                    check.setChecked(False)
                label.setText(dict(STEMS)[key] + (" (removed)" if key not in playable and entry.get("removed")
                              else " (silent)" if entry.get("silent") else ""))
            self.waveform.set_data(self.wave_data, hidden, playable, reset)
            count = len(self.wave_data)
            removed = sum(1 for k, e in self.wave_data.items() if k not in playable and proven_removed(e))
            if self.result:
                self.wave_status.setText(f"{count}/12 waveforms cached · {len(hidden)} hidden · {removed} removed. "
                                         "Waveforms normalized per stem. Click to preview; wheel zoom, Shift+wheel or right/middle drag to pan.")
            else:
                self.wave_status.setText("Load a separation result to view its waveforms.")
            self.export_button.setEnabled(bool(playable) and not self._busy)

        def set_result(self, path, remember_folder=True):
            old = self.result
            self.player.stop()
            self.player.setSource(QUrl())
            self.pending_seek = None
            self.result = path
            self.folder_label.setText(str(path))
            self.settings["last_result"] = str(path)
            if remember_folder:
                self.stem_folder.setText(str(path))
            self.wave_data = analysis_for_view(path)
            if old != path:
                for key, (check, _) in self.controls.items():
                    check.setChecked((path / (key + ".wav")).is_file())
            self.apply_stem_visibility(reset=(old != path))
            self.wave_load.setEnabled(not self._busy)
            self.remove_existing_button.setEnabled(not self._busy)
            self.persist()
            if not self._busy and len(self.wave_data) != len(STEMS) and (
                    self.wave_toggle.isChecked() or self.hide_silent.isChecked()):
                self.load_waveforms()

        def reset_mix(self):
            for key, (check, slider) in self.controls.items():
                check.setChecked(bool(self.result and (self.result / (key + ".wav")).is_file()))
                slider.setValue(100)

        def preview_at(self, key, position):
            self.preview(key, position)

        def preview(self, key, position=0):
            if self.result:
                path = self.result / (key + ".wav")
                if not path.is_file():
                    return
                check, slider = self.controls[key]
                self.audio.setVolume(min(1.0, slider.value()/100))
                url = QUrl.fromLocalFile(str(path))
                self.waveform.set_position(position)
                if self.player.source() == url and self.player.duration() > 0:
                    self.pending_seek = None
                    self.player.setPosition(min(int(position), self.player.duration()))
                else:
                    self.player.stop()
                    self.pending_seek = (url, int(position))
                    self.player.setSource(url)
                self.player.play()

        def apply_pending_seek(self, *_):
            if not self.pending_seek:
                return
            url, pos = self.pending_seek
            if self.player.source() == url and self.player.duration() > 0:
                self.pending_seek = None
                self.player.setPosition(min(pos, self.player.duration()))

        def toggle_play(self):
            if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
                self.player.pause()
            elif not self.player.source().isEmpty():
                self.player.play()

        def update_position(self, pos):
            if not self.seek.isSliderDown():
                self.seek.setValue(pos)
            def fmt(ms):
                return f"{ms//60000:02d}:{ms//1000%60:02d}"
            self.position.setText(fmt(pos) + " / " + fmt(self.player.duration()))
            if hasattr(self, "waveform"):
                self.waveform.set_position(pos)

        def update_duration(self, duration):
            self.seek.setRange(0, duration)
            self.update_position(self.player.position())
            self.apply_pending_seek()

        def open_output(self):
            path = self.result or Path(self.destination.text() or str(OUTPUT))
            try:
                path.mkdir(parents=True, exist_ok=True)
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))
            except OSError as exc:
                QMessageBox.warning(self, "Output folder", str(exc))

        def start_separation(self):
            source = Path(self.source.text()).expanduser()
            checkpoint = self.selected_checkpoint()
            if not source.is_file():
                QMessageBox.warning(self, "Input", "Select an existing audio or video file.")
                return
            if not checkpoint.is_file():
                QMessageBox.warning(self, "Missing checkpoint", "Check the model folder / manual checkpoint in Settings, or use Repair / Install DeFormer.")
                self.tabs.setCurrentIndex(1)
                return
            if os.name == "nt":
                answer = QMessageBox.question(self, "GPU memory safety",
                    "Before launching, set CUDA - Sysmem Fallback Policy to Prefer No Sysmem Fallback "
                    "for this DeFormer Python executable in NVIDIA's program settings, then restart this helper.\n\n"
                    "Close other GPU render jobs. The safety cap covers PyTorch allocations, not all driver allocations. "
                    "An unresponsive driver is still possible.\n\n"
                    "Have you completed these precautions and are you ready to run?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No)
                if answer != QMessageBox.StandardButton.Yes:
                    return
            parent = Path(self.destination.text() or str(OUTPUT)).expanduser().resolve()
            self.pending = parent / (source.stem[:65] + "_" + checkpoint.stem[:50] +
                                     ("_TEST4s_" if self.test_only.isChecked() else "_") + stamp() + "_" + uuid.uuid4().hex[:6])
            self.persist()
            self.launch("separate", ["--source", str(source.resolve()), "--checkpoint", str(checkpoint),
                                      "--dest", str(self.pending), "--profile", self.profile.currentData(),
                                      *([] if self.test_only.isChecked() else ["--full-song"]),
                                      *(["--remove-silent"] if self.remove_silent.isChecked() else [])])

        def export_mix(self):
            if not self.result:
                return
            gains = {key: slider.value()/100 if check.isChecked() and (self.result / (key + ".wav")).is_file() else 0
                     for key, (check, slider) in self.controls.items()}
            if not any(gains.values()):
                QMessageBox.warning(self, "Empty mix", "Enable at least one stem with nonzero volume.")
                return
            path, _ = QFileDialog.getSaveFileName(self, "Export mix", str(self.result / ("mix_" + stamp() + ".wav")), "WAV (*.wav)")
            if not path:
                return
            path = Path(path)
            if path.suffix.lower() != ".wav":
                path = path.with_suffix(".wav")
            if any(path.resolve() == (self.result / (key + ".wav")).resolve() for key, _ in STEMS):
                QMessageBox.warning(self, "Export mix", "Choose a filename different from the source stems.")
                return
            if self.result and path.exists() and QMessageBox.question(self, "Replace file?", str(path)) != QMessageBox.StandardButton.Yes:
                return
            self.pending = path.resolve()
            self.launch("mix", ["--folder", str(self.result), "--dest", str(self.pending), "--gains", json.dumps(gains)])

        def launch(self, kind, args):
            if self._busy:
                return
            python = env_python()
            if not python:
                QMessageBox.warning(self, "DeFormer not installed", "Run presets/extra_env/deformer-install.bat first.")
                return
            LOGS.mkdir(parents=True, exist_ok=True)
            self.log_path = LOGS / (f"deformer_{kind}_{stamp()}_{uuid.uuid4().hex[:4]}.log")
            self.log.clear()
            self.log_location.setText(str(self.log_path))
            self.settings["last_log"] = str(self.log_path)
            self.persist()
            self.progress_buffer = ""
            self.job_kind = kind
            self.cancel_requested = False
            self._busy = True
            self.start.setEnabled(False)
            self.install_button.setEnabled(False)
            self.wave_load.setEnabled(False)
            self.remove_existing_button.setEnabled(False)
            self.export_button.setEnabled(False)
            self.cancel.setEnabled(True)
            self.progress.setRange(0, 0)
            self.progress.setTextVisible(False)
            self.status.setText({"separate": "Separating…", "mix": "Exporting mix…",
                                 "analyze": "Analyzing waveforms…"}.get(kind, "Working…"))
            env = QProcessEnvironment()
            for k, v in runtime_env().items():
                env.insert(k, v)
            self.process.setProcessEnvironment(env)
            self.process.setWorkingDirectory(str(ROOT))
            self.process.setProgram(str(python))
            if kind == "separate":
                diag = self.log_path.with_name(self.log_path.stem + "_memory.log")
                args = [*args, "--diagnostic-log", str(diag)]
                self.append_log(f"Independent worker diagnostic: {diag}\n")
            self.process.setArguments(["-u", str(Path(__file__).resolve()), "--worker", kind, *args])
            self.append_log(f"Starting {kind}. Log: {self.log_path}\n")
            self.process.start()

        def append_log(self, text):
            cursor = self.log.textCursor()
            cursor.movePosition(QTextCursor.MoveOperation.End)
            cursor.insertText(text)
            self.log.setTextCursor(cursor)
            self.log.ensureCursorVisible()
            if self.log_path:
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(text)

        def read_log(self):
            text = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
            if text:
                self.append_log(text)
                self.progress_buffer += text
                lines = self.progress_buffer.split("\n")
                self.progress_buffer = lines.pop()
                for line in lines:
                    clean = line.strip()
                    if clean.startswith("WINDOW_TOTAL "):
                        self.progress.setRange(0, int(clean.split()[-1]))
                        self.progress.setValue(0)
                        self.progress.setTextVisible(True)
                    elif clean.startswith("WINDOW_DONE "):
                        self.progress.setValue(int(clean.split()[-1]))

        def process_error(self, error):
            if error == QProcess.ProcessError.FailedToStart:
                self.append_log("Could not launch worker: " + self.process.errorString() + "\n")
                self.end_busy("Failed to start worker.")

        def cancel_job(self):
            if self._busy:
                self.cancel_requested = True
                self.status.setText("Cancelling…")
                self.stop_worker_tree()

        def stop_worker_tree(self):
            # Kill only this helper's process tree (including FFmpeg, if active).
            pid = self.process.processId()
            if os.name == "nt" and pid:
                try:
                    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=3)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            if self.process.state() != QProcess.ProcessState.NotRunning:
                self.process.kill()

        def end_busy(self, message):
            self._busy = False
            self.progress.setRange(0, 1)
            self.progress.setTextVisible(False)
            self.progress.setValue(1 if message.startswith("Finished") else 0)
            self.start.setEnabled(True)
            self.install_button.setEnabled(True)
            self.cancel.setEnabled(False)
            self.wave_load.setEnabled(self.result is not None)
            self.remove_existing_button.setEnabled(self.result is not None)
            if self.result:
                self.wave_data = analysis_for_view(self.result)
                self.apply_stem_visibility()
            else:
                self.export_button.setEnabled(False)
            self.status.setText(message)

        def finished(self, code, exit_status):
            self.read_log()
            if self.cancel_requested:
                message = "Cancelled. Incomplete files, if any, were left in the job folder."
            elif code == 0 and exit_status == QProcess.ExitStatus.NormalExit:
                if self.job_kind == "separate" and result_complete(self.pending):
                    self.set_result(self.pending)
                    removed = sum(1 for e in self.wave_data.values() if proven_removed(e))
                    message = f"Finished — {12-removed} WAV stems saved, {removed} exact-zero stems omitted." if removed else "Finished — all 12 stems saved."
                elif self.job_kind == "analyze" and result_complete(self.pending):
                    self.set_result(self.pending)
                    message = "Finished — waveform analysis updated."
                elif self.job_kind == "mix" and self.pending.is_file():
                    message = "Finished — mix saved."
                else:
                    message = "Failed — expected output missing."
            else:
                message = "Failed — see job log."
            self.append_log(message + "\n")
            self.end_busy(message)

        def closeEvent(self, event):
            if self._busy:
                if QMessageBox.question(self, "Cancel active job?", "Closing will stop the current job. Continue?") != QMessageBox.StandardButton.Yes:
                    event.ignore()
                    return
                self.cancel_requested = True
                self.stop_worker_tree()
                self.process.waitForFinished(3000)
                if self.process.state() != QProcess.ProcessState.NotRunning:
                    event.ignore()
                    return
            self.player.stop()
            self.persist()
            event.accept()

    app = QApplication.instance() or QApplication(sys.argv)
    window = Window()
    window.showMaximized()
    return app.exec()

if __name__ == "__main__":
    if "--worker" in sys.argv:
        sys.exit(worker_main())
    sys.exit(gui_main())
