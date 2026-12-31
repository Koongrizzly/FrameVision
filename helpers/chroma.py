"""
FrameVision SPARK.Chroma image generator.

Run UI from FrameVision's normal Python:
    python helpers/chroma.py

Use .images_models if available, otherwise substitute .chroma in these examples:
    conda layout:  environments/.images_models/python.exe helpers/chroma.py --generate --prompt "..."
    venv layout:   environments/.images_models/Scripts/python.exe helpers/chroma.py --generate --prompt "..."

Download/repair model:
    environments/.images_models/python.exe helpers/chroma.py --download-only
"""

from __future__ import annotations


# --- FrameVision media-explorer results opener ------------------------------
def _fv_open_results_in_media_explorer(widget, folder, preset="images") -> bool:
    """Open/scan a results folder in FrameVision Media Explorer when embedded.

    Falls back to the operating-system file explorer when the main FrameVision
    helper is not available (for standalone tool runs).
    """
    try:
        from pathlib import Path as _Path
        _folder = _Path(folder).expanduser()
        try:
            _folder.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        _folder_s = str(_folder)
    except Exception:
        return False

    def _try_main(_mw) -> bool:
        try:
            if _mw is not None and hasattr(_mw, "open_media_explorer_folder"):
                try:
                    _mw.open_media_explorer_folder(_folder_s, preset=preset, include_subfolders=False)
                    return True
                except TypeError:
                    kwargs = {"include_subfolders": False}
                    if preset == "images":
                        kwargs.update({"want_images": True, "want_videos": False, "want_audio": False})
                    elif preset == "videos":
                        kwargs.update({"want_images": False, "want_videos": True, "want_audio": False})
                    elif preset == "audio":
                        kwargs.update({"want_images": False, "want_videos": False, "want_audio": True})
                    _mw.open_media_explorer_folder(_folder_s, **kwargs)
                    return True
        except Exception:
            pass
        return False

    try:
        _w = widget
        while _w is not None:
            if _try_main(_w):
                return True
            try:
                _w = _w.parent()
            except Exception:
                break
    except Exception:
        pass

    try:
        from PySide6.QtWidgets import QApplication as _QApplication
        _app = _QApplication.instance()
        if _app is not None:
            for _w in _app.topLevelWidgets():
                if _try_main(_w):
                    return True
    except Exception:
        pass

    try:
        from PySide6.QtGui import QDesktopServices as _QDesktopServices
        from PySide6.QtCore import QUrl as _QUrl
        _QDesktopServices.openUrl(_QUrl.fromLocalFile(_folder_s))
        return True
    except Exception:
        pass

    try:
        import os as _os, sys as _sys, subprocess as _subprocess
        if _os.name == "nt":
            _os.startfile(_folder_s)  # type: ignore[attr-defined]
        elif _sys.platform == "darwin":
            _subprocess.Popen(["open", _folder_s])
        else:
            _subprocess.Popen(["xdg-open", _folder_s])
        return True
    except Exception:
        return False
# ---------------------------------------------------------------------------

import argparse
import gc
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from threading import RLock

MODEL_REPO = "SG161222/SPARK.Chroma_v1"
MODEL_SUBDIR = Path("models") / "chroma" / "SPARK.Chroma_v1"
OUTPUT_SUBDIR = Path("output") / "images" / "chroma"
SHARED_ENV_SUBDIR = Path("environments") / ".images_models"
DEDICATED_ENV_SUBDIR = Path("environments") / ".chroma"
SETTINGS_SUBDIR = Path("presets") / "setsave" / "chroma.json"

ALLOW_PATTERNS = [
    "model_index.json",
    "scheduler/*",
    "text_encoder/*",
    "tokenizer/*",
    "transformer/*",
    "vae/*",
]

REQUIRED_FILES = [
    Path("model_index.json"),
    Path("scheduler") / "scheduler_config.json",
    Path("text_encoder") / "model.safetensors.index.json",
    Path("tokenizer") / "tokenizer_config.json",
    Path("transformer") / "diffusion_pytorch_model.safetensors.index.json",
    Path("vae") / "diffusion_pytorch_model.safetensors",
]

DEFAULT_NEGATIVE = (
    "low quality, ugly, unfinished, out of focus, deformed, disfigured, "
    "blurry, smudged, flat colors, text, watermark"
)

PIPELINE = None
PIPELINE_MODE = None
PIPELINE_LOCK = RLock()


def framevision_root() -> Path:
    return Path(__file__).resolve().parents[1]


def model_dir() -> Path:
    return framevision_root() / MODEL_SUBDIR


def output_dir() -> Path:
    return framevision_root() / OUTPUT_SUBDIR


def settings_path() -> Path:
    return framevision_root() / SETTINGS_SUBDIR


def python_candidates_for_env(env_dir: Path) -> list[Path]:
    return [
        env_dir / "python.exe",              # Windows conda prefix
        env_dir / "Scripts" / "python.exe",  # Windows venv
        env_dir / "bin" / "python",          # Linux/macOS conda or venv
    ]


def shared_env_dir() -> Path:
    return framevision_root() / SHARED_ENV_SUBDIR


def dedicated_env_dir() -> Path:
    return framevision_root() / DEDICATED_ENV_SUBDIR


def first_existing_python(env_dir: Path) -> Path | None:
    for py in python_candidates_for_env(env_dir):
        if py.exists():
            return py
    return None


def _chroma_runtime() -> tuple[Path, Path]:
    # Match chroma_install.py and keep generation isolated from the app Python.
    for directory in (shared_env_dir(), dedicated_env_dir()):
        py = first_existing_python(directory)
        if py is not None:
            return directory, py
    directory = dedicated_env_dir()
    candidates = python_candidates_for_env(directory)
    return directory, candidates[0] if os.name == "nt" else candidates[-1]


def env_python() -> Path:
    return _chroma_runtime()[1]


def env_name() -> str:
    return _chroma_runtime()[0].name


def model_ready() -> bool:
    base = model_dir()
    return all((base / rel).exists() for rel in REQUIRED_FILES)


def download_model() -> str:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    base = model_dir()
    base.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=MODEL_REPO,
        local_dir=str(base),
        allow_patterns=ALLOW_PATTERNS,
        local_dir_use_symlinks=False,
    )

    if not model_ready():
        missing = [str(rel) for rel in REQUIRED_FILES if not (base / rel).exists()]
        raise RuntimeError("Download finished, but required files are missing: " + ", ".join(missing))

    return f"Model ready at {base}"


FLASH_FILE = "Chroma1-Flash_LoRA_rank64.safetensors"
FLASH_SHA = "f5a10001d6d6ea14d1399f09065de5d6dc28d1bc005120d8508062142e690aff"
PIPELINE_ADAPTER = None


def lora_dir():
    return model_dir() / "loras"


def download_flash():
    import hashlib
    import tempfile
    from urllib.request import urlopen, Request
    folder = lora_dir()
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / FLASH_FILE
    url = "https://huggingface.co/darian23/Chroma1-Flash-LoRA/resolve/main/" + FLASH_FILE
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        partial = Path(temp) / "flash.part"
        request = Request(url, headers={"User-Agent": "FrameVision-Chroma/1.0"})
        with urlopen(request, timeout=90) as response, partial.open("wb") as stream:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                stream.write(block)
                digest.update(block)
                print(f"[flash] {stream.tell() // 1000000} / 469 MB", flush=True)
        if digest.hexdigest() != FLASH_SHA:
            raise RuntimeError("Flash Rank 64 checksum mismatch. Please retry the download.")
        os.replace(partial, target)
    print(f"[chroma] Verified {target}", flush=True)


def _lora_targets(transformer):
    # Map original Chroma fused projections to their Diffusers linear layers.
    layers = {k: m.weight for k, m in transformer.named_modules()
              if getattr(getattr(m, "weight", None), "ndim", 0) in (1, 2)}
    targets = {}
    def register(key, names):
        if all(n in layers for n in names):
            weights = [layers[n] for n in names]
            targets[key] = targets[key.replace(".", "_")] = weights
    for name in layers:
        register(name, [name])
    for key, name in (("img_in", "x_embedder"), ("txt_in", "context_embedder"),
                      ("final_layer.linear", "proj_out")):
        register(key, [name])
    for i, block in enumerate(transformer.transformer_blocks):
        prefix = f"transformer_blocks.{i}."
        for side, qkv, out, ff in (
            ("img", ["to_q", "to_k", "to_v"], "to_out.0", "ff"),
            ("txt", ["add_q_proj", "add_k_proj", "add_v_proj"], "to_add_out", "ff_context"),
        ):
            base = f"double_blocks.{i}.{side}_"
            register(base+"attn.qkv", [prefix+"attn."+n for n in qkv])
            for short, orig in (("q", "query_norm"), ("k", "key_norm")):
                norm = "norm_" + ("" if side == "img" else "added_") + short
                register(base + "attn.norm." + orig + ".scale", [prefix+"attn."+norm])
            register(base+"attn.proj", [prefix+"attn."+out])
            register(base+"mlp.0", [prefix+ff+".net.0.proj"])
            register(base+"mlp.2", [prefix+ff+".net.2"])
    for i, block in enumerate(transformer.single_transformer_blocks):
        prefix = f"single_transformer_blocks.{i}."
        register(f"single_blocks.{i}.linear1", [prefix+n for n in
                 ("attn.to_q", "attn.to_k", "attn.to_v", "proj_mlp")])
        for short, orig in (("q", "query_norm"), ("k", "key_norm")):
            register(f"single_blocks.{i}.norm.{orig}.scale", [prefix+"attn.norm_"+short])
        register(f"single_blocks.{i}.linear2", [prefix+"proj_out"])
    for i in range(5):
        for j, part in enumerate(("in_layer", "out_layer"), 1):
            base = f"distilled_guidance_layer.layers.{i}."
            for suffix in (part, "0" if j == 1 else "2", f"linear{j}"):
                register(base + suffix, [base + f"linear_{j}"])
    return targets


def _select_memory(pipe, requested, torch):
    if requested == "offload":
        return requested
    # Reserve room beyond parameters for the context, activations and decoding.
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0]
    modules = [pipe.transformer, pipe.vae]
    if requested == "gpu":
        modules.append(pipe.text_encoder)
    size = sum(t.numel() * t.element_size() for m in modules
               for t in (*m.parameters(), *m.buffers()))
    gib = 1024 ** 3
    reserve = (3 if requested == "balanced" else 2) * gib
    print(f"[Chroma] {requested}: {free/gib:.1f} GiB free, {size/gib:.1f} GiB weights + {reserve/gib:g} GiB reserve", flush=True)
    if free < size + reserve:
        if requested == "gpu":
            raise RuntimeError("Insufficient free VRAM for Full GPU. Choose Balanced or CPU offload.")
        print("[Chroma] Low free VRAM, using model CPU offload", flush=True)
        return "offload"
    return requested


def _balanced_pipeline(pipe, pipeline_class, torch):
    from accelerate import cpu_offload
    device = torch.device("cuda", torch.cuda.current_device())

    class BalancedChroma(pipeline_class):
        @property
        def _execution_device(self):
            return device

    # Reuse the already loaded modules without a second copy of the weights.
    balanced = BalancedChroma(**pipe.components)
    balanced.transformer.to(device)
    cpu_offload(balanced.text_encoder, execution_device=device)
    vae = balanced.vae
    decode = vae.decode

    def decode_on_demand(*args, **kwargs):
        try:
            vae.to(device)
            return decode(*args, **kwargs)
        finally:
            vae.to("cpu")

    vae.decode = decode_on_demand
    print("[Chroma] Balanced: CUDA transformer, streamed T5, on-demand VAE", flush=True)
    return balanced


def _startup_progress():
    # The generation lock serializes setup, including the diagnostic timer.
    if _watch_startup:
        import faulthandler
        faulthandler.dump_traceback_later(90, file=sys.stderr)


_watch_startup = False


def _cuda_merge_chunk(torch, chunk, up, down, scale):
    # Complete the transfer before updating CPU weights. OOM can then retry
    # this chunk on CPU without applying any projection twice.
    base = chunk.to("cuda").float()
    update = torch.addmm(base, up.to("cuda").float(), down.to("cuda"), alpha=scale)
    return update.to(dtype=chunk.dtype).cpu()


def apply_chroma_lora(transformer, path, strength, gpu_merge=False):
    # Merge into this process's fresh in-memory weights before CPU offload.
    import torch
    from safetensors.torch import load_file
    import math
    if path.suffix.lower() != ".safetensors" or not path.is_file():
        raise ValueError(f"Missing or unsupported Chroma LoRA: {path}")
    if not math.isfinite(strength):
        raise ValueError("Invalid LoRA strength")
    weights = load_file(str(path), device="cpu")
    targets = _lora_targets(transformer)
    def lookup(base):
        name = base
        for prefix in ("base_model.model.", "model.diffusion_model.", "diffusion_model.",
                       "transformer.", "lora_unet_", "lora_transformer_", "lora_diffusion_model_"):
            name = name.removeprefix(prefix)
        return targets.get(name)

    adjustments = []
    biases = {id(m.weight): m.bias for _, m in transformer.named_modules()
              if getattr(m, "bias", None) is not None and hasattr(m, "weight")}
    pairs = []
    used = set()
    for key, a in weights.items():
        for down, up in ((".lora_down.weight", ".lora_up.weight"),
                         (".lora_A.weight", ".lora_B.weight"),
                         (".lora.down.weight", ".lora.up.weight"),
                         (".lora_A.default.weight", ".lora_B.default.weight")):
            if key.endswith(down):
                break
        else:
            continue
        base = key[:-len(down)]
        group = lookup(base)
        b = weights.get(base + up)
        if not group or b is None or any(w.ndim != 2 for w in group):
            continue
        if (a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]
                or sum(w.shape[0] for w in group) != b.shape[0]
                or any(w.shape[1] != a.shape[1] for w in group)):
            raise ValueError(f"Chroma LoRA shape mismatch: {key}")
        alpha = weights.get(base+".alpha")
        scale = strength if alpha is None else strength * float(alpha.item()) / a.shape[0]
        used.update((key, base+up, base+".alpha"))
        pairs.append((group, a, b, scale))
    # Extracted ComfyUI LoRAs can include additive bias and weight deltas.
    for key, delta in weights.items():
        if not key.endswith((".diff_b", ".diff")):
            continue
        group = lookup(key.rsplit(".", 1)[0])
        if not group:
            continue
        if key.endswith(".diff_b"):
            group = [biases.get(id(w)) for w in group]
        if (any(t is None or t.shape[1:] != delta.shape[1:] for t in group)
                or sum(t.shape[0] for t in group) != delta.shape[0]):
            raise ValueError(f"Chroma delta shape mismatch: {key}")
        adjustments.append((group, delta))
        used.add(key)
    missing = sorted(set(weights)-used)
    if not pairs or missing:
        raise ValueError(f"Unsupported Chroma LoRA tensors ({len(missing)}): {missing[:4]}")
    started = time.monotonic()
    use_gpu = gpu_merge and torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 1536 * 1024**2
    print("[Chroma] LoRA merge on " + ("CUDA (chunked)" if use_gpu else "CPU"), flush=True)
    with torch.no_grad():
        for group, delta in adjustments:
            start = 0
            for tensor in group:
                end = start + tensor.shape[0]
                tensor.add_(delta[start:end], alpha=strength)
                start = end
        for idx, (group, a, b, scale) in enumerate(pairs):
            _startup_progress()
            if idx % 20 == 0:
                print(f"[Chroma] Merging LoRA projection {idx+1} of {len(pairs)}", flush=True)
            start = 0
            down = a.float()
            for w in group:
                for offset in range(0, w.shape[0], 1024):
                    chunk = w[offset:offset+1024]
                    end = start + chunk.shape[0]
                    if use_gpu:
                        try:
                            result = _cuda_merge_chunk(torch, chunk, b[start:end], down, scale)
                        except torch.cuda.OutOfMemoryError:
                            use_gpu = False
                            print("[Chroma] Low VRAM, completing LoRA merge on CPU", flush=True)
                        if not use_gpu:
                            torch.cuda.empty_cache()
                    if not use_gpu:
                        result = torch.addmm(chunk.float(), b[start:end].float(), down, alpha=scale)
                    chunk.copy_(result)
                    del result
                    start = end
    if gpu_merge and torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[Chroma] LoRA merge took {time.monotonic()-started:.1f}s", flush=True)
    print(f"[chroma] Applied {path.name} at {strength:g} ({len(pairs)} projections)", flush=True)


def load_pipeline(offload_cpu=True, lora_path="", lora_strength=1.0, memory_mode=None, gpu_merge=True):
    mode = memory_mode or ("offload" if offload_cpu else "gpu")
    global PIPELINE_ADAPTER
    adapter = (lora_path, lora_strength, Path(lora_path).stat().st_mtime_ns) if lora_path else None
    global PIPELINE, PIPELINE_MODE

    if PIPELINE is not None and PIPELINE_MODE == mode and PIPELINE_ADAPTER == adapter:
        print("[Chroma] Warm pipeline reused", flush=True)
        return PIPELINE

    if PIPELINE is not None:
        print("[Chroma] Reloading for changed LoRA or offload settings", flush=True)
        unload_pipeline()

    _startup_progress()
    print("[Chroma] Checking local model files...", flush=True)
    if not model_ready():
        raise RuntimeError(
            "SPARK.Chroma model files are missing. Run the Chroma optional installer first, "
            "or run this helper with --download-only from the image environment."
        )

    import torch
    _startup_progress()
    print("[Chroma] Importing Diffusers...", flush=True)
    from diffusers import ChromaPipeline

    _startup_progress()
    print("[Chroma] Checking CUDA...", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Stopping instead of running SPARK.Chroma on CPU.")

    dtype = torch.bfloat16
    _startup_progress()
    print(f"[Chroma] Loading local weights from {model_dir()}...", flush=True)
    pipe = ChromaPipeline.from_pretrained(str(model_dir()), torch_dtype=dtype, local_files_only=True)
    _startup_progress()
    print("[Chroma] Pipeline loaded", flush=True)
    placement = _select_memory(pipe, mode, torch)
    if lora_path and lora_strength:
        print(f"[Chroma] Reading LoRA {lora_path}...", flush=True)
        apply_chroma_lora(pipe.transformer, Path(lora_path), lora_strength, gpu_merge)
    # Diffusers may expose these optional optimizations only on the VAE.
    vae = getattr(pipe, "vae", None)
    for feature in ("slicing", "tiling"):
        for target, method in ((vae, f"enable_{feature}"), (pipe, f"enable_vae_{feature}")):
            enable = getattr(target, method, None)
            if not callable(enable):
                continue
            try:
                enable()
            except (AttributeError, NotImplementedError, TypeError) as exc:
                print(f"[chroma] {method} unavailable: {exc}", flush=True)
                continue
            print(f"[chroma] VAE {feature} enabled via {method}", flush=True)
            break
        else:
            print(f"[chroma] VAE {feature} unavailable, continuing without it", flush=True)

    _startup_progress()
    if placement == "balanced":
        pipe = _balanced_pipeline(pipe, ChromaPipeline, torch)
    elif placement == "offload":
        pipe.enable_model_cpu_offload()
        print("[Chroma] Model CPU offload enabled", flush=True)
    else:
        pipe = pipe.to("cuda")
        print("[Chroma] Full GPU enabled", flush=True)

    PIPELINE_ADAPTER = adapter
    PIPELINE = pipe
    PIPELINE_MODE = mode
    return PIPELINE


def unload_pipeline() -> str:
    global PIPELINE, PIPELINE_MODE

    with PIPELINE_LOCK:
        if PIPELINE is None:
            return "Model is not loaded."
        del PIPELINE
        PIPELINE = None
        PIPELINE_MODE = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    return "Model unloaded."


def safe_filename(text: str, limit: int = 80) -> str:
    keep = []
    for ch in text.lower().strip():
        if ch.isalnum():
            keep.append(ch)
        elif ch in " _-":
            keep.append("_")
    name = "".join(keep).strip("_")
    while "__" in name:
        name = name.replace("__", "_")
    return (name[:limit].strip("_") or "chroma")


def generate_image(
    *,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    guidance_scale: float,
    seed: int,
    max_sequence_length: int,
    output: str | None = None,
    lora_path: str = "",
    lora_strength: float = 1.0,
    offload_cpu: bool = True,
    memory_mode=None,
    gpu_merge=True,
) -> Path:
    prompt = (prompt or "").strip()
    if not prompt:
        raise ValueError("Prompt is required.")

    out_dir = output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    if seed < 0:
        seed = random.randint(0, 2_147_483_647)

    started = time.time()
    print(f"[chroma] prompt={prompt}", flush=True)
    print(f"[chroma] size={width}x{height} steps={steps} guidance={guidance_scale} seed={seed}", flush=True)

    import faulthandler
    import contextlib
    @contextlib.contextmanager
    def trace_startup():
        global _watch_startup
        armed = False
        try:
            if sys.stderr is not None:
                try:
                    faulthandler.dump_traceback_later(90, file=sys.stderr)
                    armed = _watch_startup = True
                except (RuntimeError, ValueError, OSError, AttributeError):
                    pass
            yield
        finally:
            if armed:
                _watch_startup = False
                faulthandler.cancel_dump_traceback_later()

    with PIPELINE_LOCK:
        with trace_startup():
            print("[Chroma] Loading PyTorch runtime...", flush=True)
            import torch
            print(f"[Chroma] PyTorch ready after {time.time()-started:.1f}s", flush=True)
            pipe = load_pipeline(offload_cpu, lora_path, lora_strength, memory_mode, gpu_merge)
        generator = torch.Generator("cpu").manual_seed(int(seed))

        print(f"[Chroma] Starting inference after {time.time()-started:.1f}s", flush=True)
        result = pipe(
            prompt=prompt,
            negative_prompt=(negative_prompt or "").strip() or None,
            width=int(width),
            height=int(height),
            num_inference_steps=int(steps),
            guidance_scale=float(guidance_scale),
            generator=generator,
            max_sequence_length=int(max_sequence_length),
            num_images_per_prompt=1,
        )
        image = result.images[0]

    if output:
        out_path = Path(output)
        if not out_path.is_absolute():
            out_path = framevision_root() / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"chroma_{stamp}_seed{seed}_{safe_filename(prompt, 54)}.png"

    image.save(out_path)
    elapsed = time.time() - started
    print(f"[chroma] saved={out_path}", flush=True)
    print(f"[chroma] elapsed={elapsed:.2f}s", flush=True)
    print("CHROMA_RESULT_JSON=" + json.dumps({"ok": True, "output": str(out_path), "seed": seed, "elapsed": elapsed}), flush=True)
    return out_path


def save_settings(data: dict) -> None:
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_settings() -> dict:
    path = settings_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FrameVision SPARK.Chroma helper")
    parser.add_argument("--download-only", action="store_true", help="Download/repair the model and exit")
    parser.add_argument("--download-flash", action="store_true")
    parser.add_argument("--lora", default="")
    parser.add_argument("--lora-strength", type=float, default=1.0)
    parser.add_argument("--generate", action="store_true", help="Generate one image and exit")
    parser.add_argument("--prompt", default="", help="Prompt")
    parser.add_argument("--negative", default=DEFAULT_NEGATIVE, help="Negative prompt")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--guidance", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--max-sequence-length", type=int, default=512)
    parser.add_argument("--output", default="", help="Optional output file path")
    parser.add_argument("--offload-cpu", dest="offload_cpu", action="store_true", default=None)
    parser.add_argument("--no-offload-cpu", dest="offload_cpu", action="store_false")
    parser.add_argument("--memory-mode", choices=("balanced", "offload", "gpu"))
    parser.add_argument("--no-gpu-merge", action="store_true")
    return parser.parse_args(argv)


def _generate_from_args(args):
    return generate_image(
            prompt=args.prompt, lora_path=args.lora, lora_strength=args.lora_strength,
            negative_prompt=args.negative,
            width=args.width,
            height=args.height,
            steps=args.steps,
            guidance_scale=args.guidance,
            seed=args.seed,
            max_sequence_length=args.max_sequence_length,
            output=args.output or None,
            memory_mode=args.memory_mode, gpu_merge=not args.no_gpu_merge,
            offload_cpu=(True if args.offload_cpu is None else bool(args.offload_cpu)),
        )


def _serve_queue():
    """Read only between jobs. Keep the queue pipe separate from library stdin."""
    import traceback
    import threading
    # Nothing has consumed stdin yet. Give libraries a nonblocking EOF instead
    # of access to the private request stream, including via the Windows CRT.
    fd = sys.stdin.fileno()
    commands = os.fdopen(os.dup(fd), "rb")
    with open(os.devnull, "rb") as empty:
        os.dup2(empty.fileno(), fd)

    if os.name == "nt":
        # Exit even during inference if the parent worker is force-closed.
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        owner = kernel.OpenProcess(0x00100000, False, os.getppid())
        if owner:
            def watch_owner():
                if kernel.WaitForSingleObject(owner, 0xFFFFFFFF) == 0:
                    os._exit(0)
            threading.Thread(target=watch_owner, daemon=True).start()

    print("[Chroma] Warm queue v2 ready", flush=True)
    for line in commands:
        request = json.loads(line)
        token = request["token"]
        try:
            args = parse_args(request["argv"])
            if not args.generate or args.download_only or args.download_flash:
                raise ValueError("Chroma queue accepts generation requests only")
            output = _generate_from_args(args)
            reply = {"output": str(output)}
        except (Exception, SystemExit) as exc:
            traceback.print_exc()
            reply = {"error": str(exc) or type(exc).__name__}
        print("\nFV_CHROMA_" + token + "=" + json.dumps(reply), flush=True)
        if "error" in reply:
            return 1
    return 0


def run_cli(args: argparse.Namespace) -> int:
    if args.download_flash:
        download_flash()
        return 0
    if args.download_only:
        print(download_model(), flush=True)
        return 0

    if args.generate:
        _generate_from_args(args)
        return 0

    return run_ui()


def run_ui() -> int:
    if ChromaWindow is None:
        print("Chroma UI requires FrameVision's PySide6 environment.", flush=True)
        return 2
    if str(framevision_root()) not in sys.path:
        sys.path.insert(0, str(framevision_root()))
    app = _QApplication.instance() or _QApplication(sys.argv)
    win = ChromaWindow()
    win.show()
    return app.exec()


# Each non-square preset is available in both orientations.
CHROMA_SIZES = (
    (512, 512), (768, 768), (1024, 1024), (1280, 1280), (1536, 1536),
    (1024, 576), (1280, 720), (1536, 864),
    (1024, 768), (1280, 960), (1536, 1152),
    (1152, 768), (1344, 896), (1536, 1024),
    (1280, 1024), (1280, 800), (1344, 768), (1216, 832),
)


try:
    from math import gcd
    from PySide6.QtWidgets import QGroupBox, QGridLayout, QComboBox, QButtonGroup
    from PySide6.QtCore import QTimer, QFileSystemWatcher
    from PySide6.QtWidgets import QFileDialog
    from PySide6.QtCore import Qt as _Qt, QThread as _QThread, Signal as _Signal
    from PySide6.QtGui import QPixmap as _QPixmap
    from PySide6.QtWidgets import (
        QApplication as _QApplication,
        QCheckBox as _QCheckBox,
        QDoubleSpinBox as _QDoubleSpinBox,
        QHBoxLayout as _QHBoxLayout,
        QLabel as _QLabel,
        QLineEdit as _QLineEdit,
        QMessageBox as _QMessageBox,
        QPushButton as _QPushButton,
        QPlainTextEdit as _QPlainTextEdit,
        QScrollArea as _QScrollArea,
        QSpinBox as _QSpinBox,
        QTextEdit as _QTextEdit,
        QVBoxLayout as _QVBoxLayout,
        QWidget as _QWidget,
    )

    class ChromaProcessThread(_QThread):
        line = _Signal(str)
        finished_ok = _Signal(str)
        failed = _Signal(str)

        def __init__(self, cmd: list[str], parent=None):
            super().__init__(parent)
            self.cmd = cmd
            self.output_path = ""

        def run(self):
            try:
                env = os.environ.copy()
                env.setdefault("PYTHONUNBUFFERED", "1")
                proc = subprocess.Popen(
                    self.cmd,
                    cwd=str(framevision_root()),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                )
                assert proc.stdout is not None
                line = ""
                for raw in proc.stdout:
                    line = raw.rstrip()
                    self.line.emit(line)
                    if line.startswith("CHROMA_RESULT_JSON="):
                        try:
                            payload = json.loads(line.split("=", 1)[1])
                            self.output_path = payload.get("output", "")
                        except Exception:
                            pass
                code = proc.wait()
                if code == 0:
                    self.finished_ok.emit(self.output_path)
                else:
                    self.failed.emit(f"Process failed with exit code {code}\n{line if line else ''}")
            except Exception as exc:
                self.failed.emit(str(exc))

    class ChromaWindow(_QWidget):
        def __init__(self, embedded: bool = False):
            super().__init__()
            self._embedded_in_framevision = bool(embedded)
            self.worker = None
            self.setWindowTitle("FrameVision SPARK.Chroma")
            self.resize(980, 760)
            self.settings = load_settings()

            self.prompt = _QTextEdit()
            self.prompt.setMinimumHeight(98)
            self.prompt.setMaximumHeight(180)
            self.prompt.setPlaceholderText("Prompt")
            self.prompt.setPlainText(self.settings.get("prompt", "a cinematic neon robot walking through a rainy alley, reflections, detailed, 35mm"))

            self.negative = _QTextEdit()
            self.negative.setPlaceholderText("Negative prompt")
            self.negative.setPlainText(self.settings.get("negative", DEFAULT_NEGATIVE))
            self.negative.setFixedHeight(80)

            self.width = _QSpinBox(); self.width.setRange(512, 1536); self.width.setSingleStep(64); self.width.setValue(int(self.settings.get("width", 1024)))
            self.height = _QSpinBox(); self.height.setRange(512, 1536); self.height.setSingleStep(64); self.height.setValue(int(self.settings.get("height", 1024)))
            self.steps = _QSpinBox(); self.steps.setRange(8, 60); self.steps.setValue(int(self.settings.get("steps", 35)))
            self.guidance = _QDoubleSpinBox(); self.guidance.setRange(1.0, 8.0); self.guidance.setSingleStep(0.1); self.guidance.setValue(float(self.settings.get("guidance", 3.0)))
            self.seed = _QSpinBox(); self.seed.setRange(-1, 2_147_483_647); self.seed.setValue(int(self.settings.get("seed", -1)))
            self.max_seq = _QSpinBox(); self.max_seq.setRange(128, 512); self.max_seq.setSingleStep(64); self.max_seq.setValue(int(self.settings.get("max_sequence_length", 512)))
            self.memory_mode = QComboBox()
            self.memory_mode.addItem("Balanced (auto)", "balanced")
            self.memory_mode.addItem("Model CPU offload", "offload")
            self.memory_mode.addItem("Full GPU", "gpu")
            index = self.memory_mode.findData(self.settings.get("memory_mode", "balanced"))
            self.memory_mode.setCurrentIndex(max(0, index))
            self.gpu_merge = _QCheckBox("GPU LoRA merge")
            self.gpu_merge.setChecked(bool(self.settings.get("gpu_merge", True)))
            self.gpu_merge.setToolTip("Use CUDA for small blocks during LoRA loading. Disable for CPU merging. Takes effect on the next model load.")
            self.use_queue = _QCheckBox("Use FrameVision queue")
            self.use_queue.setChecked(bool(self.settings.get("use_queue", False)))

            self.status = _QLabel(self.status_text())
            self.status.setWordWrap(True)
            self.output_path = _QLineEdit(); self.output_path.setReadOnly(True)
            self.preview = _QLabel("Preview appears here after generation")
            self.preview.setAlignment(_Qt.AlignCenter)
            self.preview.setMinimumHeight(260)
            self.preview.setStyleSheet("border: 1px solid #555; padding: 8px;")
            self.log = _QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(2000)

            self.generate_btn = _QPushButton("Generate Chroma image")
            self.download_btn = _QPushButton("Download / repair model")
            self.open_btn = _QPushButton("View results")

            # Tooltips for the controls that remain visible while queue mode is enabled.
            self.prompt.setToolTip("Describe the image Chroma should create. This prompt is saved with the queued job.")
            self.negative.setToolTip("Optional negative prompt. Use this to tell Chroma what to avoid.")
            self.width.setToolTip("Output image width. Larger sizes use more VRAM and take longer.")
            self.height.setToolTip("Output image height. Larger sizes use more VRAM and take longer.")
            self.steps.setToolTip("Inference steps. Higher values can improve detail but increase render time.")
            self.guidance.setToolTip("Prompt guidance strength. Chroma usually works well around the default value.")
            self.seed.setToolTip("Use -1 for a random seed, or set a fixed seed to repeat a result.")
            self.max_seq.setToolTip("Maximum text sequence length for long prompts.")
            self.memory_mode.setToolTip("Balanced keeps the transformer on CUDA if space permits. Model CPU offload moves whole components as needed. Full GPU requires room for all weights.")
            self.use_queue.setToolTip("When enabled, Chroma jobs are sent to the main FrameVision queue and preview/logs are hidden here.")
            self.generate_btn.setToolTip("Generate now, or add the current Chroma settings to the FrameVision queue when Use FrameVision queue is enabled.")
            self.download_btn.setToolTip("Download or repair the Chroma model files using the isolated image-model environment.")
            self.open_btn.setToolTip("Open the Chroma output folder in FrameVision Media Explorer.")
            self.output_path.setToolTip("Shows the latest direct output path, or the queued job file when using the queue.")
            self.status.setToolTip(f"{env_python()}\n{model_dir()}\n{output_dir()}")

            canvas = QGroupBox("Image size")
            grid = QGridLayout(canvas)
            self.shapes = QButtonGroup(self)
            self._rectangle = (1344, 768)
            self._square = 1024
            self._resizing = False
            for i, label in enumerate(("Landscape", "Square  1:1", "Portrait")):
                btn = _QPushButton(label)
                btn.setCheckable(True)
                self.shapes.addButton(btn, i)
                btn.clicked.connect(lambda checked=False, n=i: self._orient(n))
                grid.addWidget(btn, 0, i)
                grid.setColumnStretch(i, 1)
            self.presets = QComboBox()
            self.presets.addItem("Custom")
            for w, h in CHROMA_SIZES:
                self.presets.addItem(self._size_label(w, h))
            self.presets.activated.connect(self._choose_preset)
            grid.addWidget(self.presets, 1, 0, 1, 2)
            self.size_info = _QLabel()
            self.size_info.setAlignment(_Qt.AlignCenter)
            grid.addWidget(self.size_info, 1, 2)
            for col, field, title in ((0, self.width, "Width"), (1, self.height, "Height")):
                field.setPrefix(title + "  ")
                field.setSuffix(" px")
                field.setKeyboardTracking(False)
                field.valueChanged.connect(self._sync_size)
                grid.addWidget(field, 2, col)
            swap = _QPushButton("Swap dimensions")
            swap.clicked.connect(lambda: self._set_size(self.height.value(), self.width.value()))
            grid.addWidget(swap, 2, 2)
            self._sync_size()
            self._save_size_enabled = True

            adapters = QGroupBox("Chroma LoRA")
            row = QGridLayout(adapters)
            self.lora = QComboBox()
            self.lora.setMinimumContentsLength(12)
            self.lora.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            self.lora_strength = _QDoubleSpinBox()
            self.lora_strength.setRange(-2, 2)
            self.lora_strength.setSingleStep(.05)
            self.lora_strength.setValue(float(self.settings.get("lora_strength", 1.0)))
            browse = _QPushButton("Browse…")
            browse.clicked.connect(self._browse_lora)
            refresh = _QPushButton("Refresh")
            refresh.clicked.connect(lambda: self._refresh_loras())
            row.addWidget(self.lora, 0, 0)
            row.addWidget(browse, 0, 1)
            row.addWidget(refresh, 0, 2)
            row.addWidget(_QLabel("Strength"), 0, 3)
            row.addWidget(self.lora_strength, 0, 4)
            row.setColumnStretch(0, 1)
            self.flash_label = _QLabel("Speedup LoRA  ·  469 MB")
            self.flash_btn = _QPushButton("Download Flash Rank 64")
            self.flash_btn.setToolTip(str(lora_dir() / FLASH_FILE))
            self.flash_btn.clicked.connect(self._download_flash)
            self.flash_running = False
            row.addWidget(self.flash_label, 1, 0, 1, 2)
            row.addWidget(self.flash_btn, 1, 2, 1, 3)
            saved_lora = self.settings.get("lora_path", "")
            if saved_lora and not Path(saved_lora).is_file() and Path(saved_lora).name == FLASH_FILE:
                saved_lora = str(lora_dir() / FLASH_FILE)
            self._refresh_loras(saved_lora)
            self.lora.currentIndexChanged.connect(self._remember_lora)
            self.lora_strength.valueChanged.connect(self._remember_lora)
            self.lora_watch = QFileSystemWatcher(self)
            self.lora_watch.directoryChanged.connect(lambda *_: self._refresh_loras())
            self._watch_loras()

            self.keep_warm = _QCheckBox("Keep Chroma warm in queue")
            self.keep_warm.setChecked(self.settings.get("keep_warm", True))
            self.keep_warm.setToolTip("Reuse the pipeline between queued images. Uncheck to release it when idle. Another queue engine or LLM Chat startup also releases it.")
            self.keep_warm.toggled.connect(self._save_warm_preference)
            controls = QGroupBox("Generation")
            params = QGridLayout(controls)
            self.seed.setSpecialValueText("Random")
            reset = _QPushButton("Random seed")
            reset.clicked.connect(lambda: self.seed.setValue(-1))
            for i, (name, field) in enumerate((("Steps", self.steps), ("Guidance", self.guidance),
                                               ("Seed", self.seed), ("Max tokens", self.max_seq))):
                row, col = divmod(i, 2)
                params.addWidget(_QLabel(name), row, col * 2)
                params.addWidget(field, row, col * 2 + 1)
                params.setColumnStretch(col * 2 + 1, 1)
            params.addWidget(reset, 2, 0, 1, 2)
            params.addWidget(self.gpu_merge, 2, 2, 1, 2)
            params.addWidget(_QLabel("Memory"), 3, 0)
            params.addWidget(self.memory_mode, 3, 1)
            params.addWidget(self.keep_warm, 3, 2, 1, 2)
            self.memory_mode.currentIndexChanged.connect(self._save_memory)
            self.gpu_merge.toggled.connect(self._save_memory)

            buttons = _QHBoxLayout()
            buttons.addWidget(self.use_queue)
            buttons.addStretch(1)
            buttons.addWidget(self.generate_btn)
            try:
                from helpers.batch import add_image_batch_button
            except ImportError:
                from batch import add_image_batch_button
            self.prompt_batch_button = add_image_batch_button(buttons, self, self._submit_prompt_batch, title="Chroma batch", ready=lambda: self.generate_btn.isEnabled())
            self.notice = _QLabel()
            self.notice.setAlignment(_Qt.AlignCenter)
            self.notice.hide()
            self.notice_timer = QTimer(self)
            self.notice_timer.setSingleShot(True)
            self.notice_timer.timeout.connect(self.notice.hide)
            buttons.addWidget(self.open_btn)

            self.bottom_bar = _QWidget(self)
            self.bottom_bar.setLayout(buttons)

            layout = _QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)

            # Chroma may be embedded inside TXT2IMG as a full engine page.
            # Give Chroma its own scroll area so parent pages do not need to scroll
            # or clip the Chroma controls/log/preview.
            scroll = _QScrollArea(self)
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(_Qt.ScrollBarAsNeeded)
            scroll.setVerticalScrollBarPolicy(_Qt.ScrollBarAsNeeded)
            content = _QWidget()
            content_layout = _QVBoxLayout(content)
            content_layout.setContentsMargins(8, 6, 8, 6)
            content_layout.setSpacing(6)
            scroll.setWidget(content)
            layout.addWidget(scroll, 1)

            self.preview_label = _QLabel("Preview")
            self.log_label = _QLabel("Log")

            content_layout.addWidget(_QLabel("Prompt"))
            content_layout.addWidget(self.prompt)
            content_layout.addWidget(_QLabel("Negative prompt"))
            content_layout.addWidget(self.negative)
            content_layout.addWidget(canvas)
            content_layout.addWidget(adapters)
            content_layout.addWidget(controls)
            state = _QHBoxLayout()
            state.addWidget(self.status, 1)
            state.addWidget(self.download_btn)
            content_layout.addLayout(state)
            content_layout.addWidget(_QLabel("Output"))
            content_layout.addWidget(self.output_path)
            content_layout.addWidget(self.preview_label)
            content_layout.addWidget(self.preview)
            content_layout.addWidget(self.log_label)
            content_layout.addWidget(self.log)
            layout.addWidget(self.notice)
            layout.addWidget(self.bottom_bar, 0)

            self.generate_btn.clicked.connect(self.generate)
            self.download_btn.clicked.connect(self.download)
            self.open_btn.clicked.connect(self.view_results)
            self.use_queue.toggled.connect(self._queue_mode_changed)
            self._queue_mode_changed(self.use_queue.isChecked())

            # Fancy banner: shared working QLabel style and per-tab default palette.
            try:
                from helpers.fancy_banner import install_fancy_banner
            except ModuleNotFoundError:
                from fancy_banner import install_fancy_banner
            install_fancy_banner(self, 'Create Images with Chroma', 'images')
            

        @staticmethod
        def _size_label(w, h):
            d = gcd(w, h)
            return f"{w} × {h}   ·   {w//d}:{h//d}"

        def _sync_size(self, *_):
            if self._resizing:
                return
            w, h = self.width.value(), self.height.value()
            shape = 1 if w == h else (0 if w > h else 2)
            self.shapes.button(shape).setChecked(True)
            pair = (max(w, h), min(w, h))
            if shape == 1:
                self._square = w
            else:
                self._rectangle = pair
            for i, (x, y) in enumerate(CHROMA_SIZES, 1):
                if shape == 2:
                    x, y = y, x
                self.presets.setItemText(i, self._size_label(x, y))
            self.presets.setCurrentIndex(CHROMA_SIZES.index(pair) + 1 if pair in CHROMA_SIZES else 0)
            d = gcd(w, h)
            self.size_info.setText(f"{w//d}:{h//d}  ·  {w*h/1e6:.2f} MP")

            if getattr(self, "_save_size_enabled", False):
                try:
                    saved = load_settings()
                    saved.update(width=w, height=h)
                    save_settings(saved)
                except OSError as exc:
                    self.append_log(f"Could not save image size: {exc}")

        def _set_size(self, w, h):
            self._resizing = True
            try:
                self.width.setValue(w)
                self.height.setValue(h)
            finally:
                self._resizing = False
            self._sync_size()

        def _orient(self, shape):
            if shape == 1:
                self._set_size(self._square, self._square)
            else:
                w, h = self._rectangle
                if shape == 2:
                    w, h = h, w
                self._set_size(w, h)

        def _choose_preset(self, index):
            if not index:
                self._sync_size()
                self.width.setFocus()
                self.width.selectAll()
                return
            w, h = CHROMA_SIZES[index - 1]
            if self.shapes.checkedId() == 2:
                w, h = h, w
            self._set_size(w, h)

        def _watch_loras(self):
            folder = lora_dir()
            if model_dir().is_dir():
                try:
                    folder.mkdir(exist_ok=True)
                except OSError:
                    return
            if folder.is_dir() and str(folder) not in self.lora_watch.directories():
                self.lora_watch.addPath(str(folder))

        def _refresh_loras(self, selected=None):
            selected = selected if selected is not None else self.lora.currentData()
            folder = lora_dir()
            paths = sorted((p for p in folder.glob("*.safetensors") if p.is_file()),
                           key=lambda p: p.name.casefold())
            if selected and Path(selected) not in paths:
                paths.append(Path(selected))
            self.lora.blockSignals(True)
            self.lora.clear()
            self.lora.addItem("None", "")
            for path in paths:
                label = "Flash Rank 64" if path.name == FLASH_FILE else path.stem
                if not path.is_file():
                    label += " (missing)"
                self.lora.addItem(label, str(path))
                self.lora.setItemData(self.lora.count()-1, str(path), _Qt.ToolTipRole)
                if selected and path == Path(selected):
                    self.lora.setCurrentIndex(self.lora.count()-1)
            self.lora.blockSignals(False)
            self.lora_strength.setEnabled(bool(self.lora.currentData()))
            self.lora.setToolTip(self.lora.currentData() or str(folder))
            show = not (folder / FLASH_FILE).is_file()
            self.flash_btn.setVisible(show)
            self.flash_label.setVisible(show)

        def _remember_lora(self, *_):
            path = self.lora.currentData() or ""
            self.lora_strength.setEnabled(bool(path))
            self.lora.setToolTip(path or str(lora_dir()))
            try:
                data = load_settings()
                data.update(lora_path=path, lora_strength=self.lora_strength.value())
                save_settings(data)
            except OSError as exc:
                self.append_log(str(exc))

        def _browse_lora(self):
            path, _ = QFileDialog.getOpenFileName(self, "Load Chroma LoRA", str(lora_dir()),
                                                 "LoRA (*.safetensors)")
            if path:
                self._refresh_loras(path)
                self._remember_lora()

        def _download_flash(self):
            py = env_python()
            if not py.is_file():
                _QMessageBox.warning(self, "Missing environment", "Run the Chroma optional install first.")
                return
            self.flash_running = True
            self.flash_label.setText("Connecting…")
            self.run_process([str(py), str(Path(__file__).resolve()), "--download-flash"])

        def _end_flash(self):
            self.flash_running = False
            self.flash_label.setText("Speedup LoRA  ·  469 MB")
            self._refresh_loras()
            self._watch_loras()

        def _show_queued(self, path, data):
            self.output_path.setText(str(path))
            self.notice.setText(f"Queued  ·  {data['width']} × {data['height']}  ·  {data['steps']} steps")
            self.notice.show()
            self.notice_timer.start(3000)

        def status_text(self) -> str:
            py = env_python()
            runtime = env_name() if py.is_file() else "Environment missing"
            return f"{runtime}  ·  Model {'ready' if model_ready() else 'missing'}"

        def collect_settings(self) -> dict:
            return {
                "prompt": self.prompt.toPlainText(),
                "negative": self.negative.toPlainText(),
                "width": self.width.value(),
                "height": self.height.value(),
                "steps": self.steps.value(),
                "guidance": self.guidance.value(),
                "seed": self.seed.value(),
                "max_sequence_length": self.max_seq.value(),
                "offload_cpu": self.memory_mode.currentData() != "gpu",
                "memory_mode": self.memory_mode.currentData(),
                "gpu_merge": self.gpu_merge.isChecked(),
                "lora_path": self.lora.currentData() or "",
                "lora_strength": self.lora_strength.value(),
                "keep_warm": self.keep_warm.isChecked(),
                "use_queue": bool(self.use_queue.isChecked()),
            }

        def _save_memory(self, *_):
            try:
                data = load_settings()
                data.update(memory_mode=self.memory_mode.currentData(),
                            offload_cpu=self.memory_mode.currentData() != "gpu",
                            gpu_merge=self.gpu_merge.isChecked())
                save_settings(data)
            except OSError as exc:
                self.append_log(str(exc))

        def _save_warm_preference(self, enabled):
            try:
                data = load_settings()
                data["keep_warm"] = bool(enabled)
                save_settings(data)
            except OSError as exc:
                self.append_log(str(exc))

        def _queue_mode_changed(self, checked: bool) -> None:
            checked = bool(checked)
            self.generate_btn.setText("Add to queue" if checked else "Generate Chroma image")
            for widget in (self.preview_label, self.preview, self.log_label, self.log):
                try:
                    widget.setVisible(not checked)
                except Exception:
                    pass
            try:
                data = self.collect_settings()
                save_settings(data)
            except Exception:
                pass

        def set_busy(self, busy: bool) -> None:
            self.generate_btn.setEnabled(not busy)
            self.flash_btn.setEnabled(not busy)
            self.download_btn.setEnabled(not busy)

        def append_log(self, text: str) -> None:
            if text.startswith("[flash] "):
                self.flash_label.setText(text[8:])
                return
            self.log.appendPlainText(text)

        def run_process(self, cmd: list[str]) -> None:
            self.set_busy(True)
            self.log.clear()
            self.append_log("Running: " + " ".join(cmd))
            self.worker = ChromaProcessThread(cmd, self)
            self.worker.line.connect(self.append_log)
            self.worker.finished_ok.connect(self.process_finished)
            self.worker.failed.connect(self.process_failed)
            self.worker.start()

        def download(self) -> None:
            py = env_python()
            if not py.exists():
                _QMessageBox.warning(self, "Missing environment", "Run the Chroma optional install first.")
                return
            self.run_process([str(py), str(Path(__file__).resolve()), "--download-only"])

        def _submit_prompt_batch(self, prompt, source, index, total):
            if not env_python().exists():
                raise RuntimeError("Run the Chroma optional install first.")
            data = self.collect_settings()
            data["prompt"] = prompt
            data["use_queue"] = True
            from helpers.queue_adapter import enqueue_chroma_generate
            job_path = enqueue_chroma_generate(data)
            if not job_path: return False
            self._show_queued(job_path, data)
            return True

        def generate(self) -> None:
            py = env_python()
            if not py.exists():
                _QMessageBox.warning(self, "Missing environment", "Run the Chroma optional install first.")
                return
            data = self.collect_settings()
            save_settings(data)

            if bool(data.get("use_queue", False)):
                try:
                    from helpers.queue_adapter import enqueue_chroma_generate
                    job_path = enqueue_chroma_generate(data)
                    if not job_path:
                        raise RuntimeError("The queue did not return a job path.")
                    self._show_queued(job_path, data)
                except Exception as exc:
                    _QMessageBox.critical(self, "Queue failed", "Could not add Chroma to the FrameVision queue:\n" + str(exc))
                return

            cmd = [
                str(py), str(Path(__file__).resolve()), "--generate",
                "--prompt", data["prompt"],
                "--negative", data["negative"],
                "--width", str(data["width"]),
                "--height", str(data["height"]),
                "--steps", str(data["steps"]),
                "--guidance", str(data["guidance"]),
                "--seed", str(data["seed"]),
                "--max-sequence-length", str(data["max_sequence_length"]),
                "--offload-cpu" if bool(data.get("offload_cpu", True)) else "--no-offload-cpu",
            ]
            cmd.extend(["--memory-mode", data["memory_mode"]])
            if not data["gpu_merge"]:
                cmd.append("--no-gpu-merge")
            if data["lora_path"]:
                cmd.extend(["--lora", data["lora_path"], "--lora-strength", str(data["lora_strength"])])
            self.run_process(cmd)

        def process_finished(self, path: str) -> None:
            if self.flash_running:
                self._end_flash()
            self.set_busy(False)
            self.status.setText(self.status_text())
            if path:
                self.output_path.setText(path)
                pix = _QPixmap(path)
                if not pix.isNull():
                    self.preview.setPixmap(pix.scaled(self.preview.size(), _Qt.KeepAspectRatio, _Qt.SmoothTransformation))
            self._watch_loras()
            self.append_log("Done.")

        def process_failed(self, msg: str) -> None:
            if self.flash_running:
                self._end_flash()
            self.set_busy(False)
            self.status.setText(self.status_text())
            self.append_log("ERROR: " + msg)
            _QMessageBox.critical(self, "Chroma failed", msg)

        def view_results(self) -> None:
            _fv_open_results_in_media_explorer(self, output_dir(), preset="images")

        def open_output_folder(self) -> None:
            out = output_dir()
            out.mkdir(parents=True, exist_ok=True)
            if sys.platform.startswith("win"):
                os.startfile(str(out))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(out)])
            else:
                subprocess.Popen(["xdg-open", str(out)])

except Exception:
    ChromaWindow = None  # type: ignore

def main() -> int:
    if sys.argv[1:] == ["--serve-queue"]:
        return _serve_queue()
    args = parse_args()
    return run_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
