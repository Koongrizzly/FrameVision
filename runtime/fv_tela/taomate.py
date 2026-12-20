"""FrameVision TaoMate-RefVSR bridge. Does not modify the shared Tela backend."""
import datetime
import importlib.util
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import uuid

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "models" / "taomate_refvsr"
OUTPUT = ROOT / "output" / "upscaled"
MIN_VERSION = (0, 5, 24)
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
REPO = "TaoLiveAIGC/TaoMate-RefVSR"
BASE = "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
TEXTS = {"int8": "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
         "int4": "text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors"}

def shared():
    path = Path(__file__).with_name("backend.py")
    spec = importlib.util.spec_from_file_location("fv_taomate_shared", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def check_engine(b):
    executable = b.exe()
    marker = b.ENGINE / "version.txt"
    m = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", marker.read_text(encoding="utf-8-sig").strip()) if marker.is_file() else None
    if not m or tuple(map(int, m.groups())) < MIN_VERSION:
        raise RuntimeError("TaoMate needs Tela v0.5.24 or newer. Update Tela first in FrameVision.")
    return executable

# Match the shared Tela checkpoint classifications; only the runtime can
# establish whether the TaoMate adapter is compatible with a specific model.
QUANTS = ("int8", "w4a8", "w4a4", "bf16", "nvfp4", "nvfp4a8")
DEFAULT_INT4 = "minimax-h3-ref2va-int4.safetensors"

def checkpoints():
    b = shared()
    folders = []
    for base in (b.MODELS, b.SHARED_MODELS, b.ENGINE, b.ENGINE / "minimax_h3",
                 b.MODELS / "minimax_h3"):
        folders.extend((base, base / "diffusion_models", base / "dit"))
    candidates = b.checkpoint_candidates(list(dict.fromkeys(folders)))
    # Exclude clearly different model families from automatic discovery only.
    # Browse remains available for renamed or custom checkpoints.
    paths = [p for p in candidates if "fl2va" not in p.name.lower()]
    def priority(p):
        name = p.name.lower()
        return (0 if name == DEFAULT_INT4 else 1 if name == Path(BASE).name
                else 2 if "ref2va" in name else 3 if "hybrid" in name
                or "sparseref" in name else 4, str(p).lower())
    return sorted(set(paths), key=priority)

def resolve_quant(checkpoint, requested="auto", backend=None):
    b = backend if backend is not None else shared()
    requested = str(requested).strip().lower()
    if requested == "auto":
        hint, _, _ = b.checkpoint_info(checkpoint)
        if hint not in QUANTS:
            raise ValueError("Cannot infer DiT precision for this filename. Select the matching precision manually; Tela will check compatibility.")
        return hint
    if requested not in QUANTS:
        raise ValueError("Unsupported DiT precision: " + requested)
    # Explicit selection is a true override, not a filename-based veto.
    return requested

def probe(source, env):
    import shutil
    exe = shutil.which("ffprobe", path=env["PATH"])
    if not exe:
        raise RuntimeError("FFprobe missing. Check presets/bin or Tela FFmpeg settings.")
    kwargs = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {}
    p = subprocess.run([exe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,nb_frames,avg_frame_rate,duration:format=duration",
                        "-of", "json", str(source)], capture_output=True, text=True, timeout=15, **kwargs)
    if p.returncode:
        raise ValueError("Cannot read input video: " + p.stderr.strip())
    data = json.loads(p.stdout)
    stream = data["streams"][0]
    width, height = int(stream["width"]), int(stream["height"])
    frames = stream.get("nb_frames")
    if not str(frames).isdigit():
        try:
            n, d = map(int, stream["avg_frame_rate"].split("/"))
            frames = round(float(stream.get("duration") or data["format"]["duration"]) * n / d)
        except (ValueError, KeyError, ZeroDivisionError, TypeError):
            frames = None
    return width, height, int(frames) if frames else None

def output_path(source, folder, seed):
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(folder).resolve() / f"{Path(source).stem[:100]}_taomate_{seed}_{stamp}_{uuid.uuid4().hex[:6]}.mp4"

def build(source, settings):
    b = shared()
    executable = check_engine(b)
    source = Path(source).resolve()
    if not source.is_file() or source.suffix.lower() not in VIDEO_EXTS:
        raise ValueError("Select an existing video.")
    checkpoint = str(settings.get("checkpoint", "")).strip()
    if not checkpoint:
        raise ValueError("Select a MiniMax H3 video checkpoint.")
    cp = Path(checkpoint).resolve()
    if not cp.is_file():
        raise ValueError("Checkpoint file not found: " + str(cp))
    if cp.suffix.lower() != ".safetensors":
        raise ValueError("Select a .safetensors checkpoint: " + cp.name)
    try:
        valid = b.valid_model(cp)
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        valid = False
    if not valid:
        raise ValueError("Invalid or incomplete safetensors file: " + str(cp))
    quant = resolve_quant(cp, settings.get("quant", "auto"), b)
    for name in ("adapter.safetensors", "upsampler.safetensors"):
        if not b.valid_model(WEIGHTS / name):
            raise ValueError("Missing or incomplete TaoMate weights. Run its Optional Install first: " + name)
    text = settings["text_quant"]
    if text == "auto":
        text = next((q for q, local in TEXTS.items() if b.ensure_local_model(local)), None)
    if text not in TEXTS or not b.ensure_local_model(TEXTS[text]):
        raise ValueError("Required MiniMax H3 text encoder missing. Install the matching Tela encoder first.")
    for _, _, local in b.FILES[2:]:
        if not b.ensure_local_model(local):
            raise ValueError("Required H3 VAE missing: " + local)
    refs = [Path(p).resolve() for p in settings.get("references", [])]
    if len(refs) > 4 or any(not p.is_file() or p.suffix.lower() not in IMAGE_EXTS for p in refs):
        raise ValueError("Choose up to four existing reference images.")
    mods = settings.get("refmods", [])
    if mods:
        if refs:
            raise ValueError("Choose either reference images / RefPack images or experimental RefMods, not both.")
        if len(mods) > 4:
            raise ValueError("Choose up to four visual RefMods for this test.")
        # Load by explicit sibling path so an embedded GUI, shared MiniMax
        # wrapper, and direct invocation all resolve the same helper.
        spec = importlib.util.spec_from_file_location("fv_taomate_refs", Path(__file__).with_name("taomate_refs.py"))
        ref_tools = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref_tools)
        mods = [ref_tools.visual_refmod(p) for p in mods]
    steps = int(settings["steps"])
    denoise = float(settings["denoise"])
    if steps not in (1, 2) or not 0 < denoise <= 1:
        raise ValueError("Use one or two steps and denoise above zero, up to 1.")
    budget = settings["budget"]
    if budget not in ("auto", "6gb", "8gb", "12gb", "16gb", "20gb", "24gb"):
        raise ValueError("Invalid VRAM budget.")
    env = b.env()
    env["TELA_OVERWRITE"] = "0"
    w, h, frames = probe(source, env)
    size = settings.get("size", "2x")
    if size == "2x":
        target = "x2"
        ow, oh = w*2, h*2
    else:
        match = re.fullmatch(r"(\d+)x(\d+)", size)
        if not match:
            raise ValueError("Use 2x or a resolution such as 2048x1152.")
        ow, oh = map(int, match.groups())
        if min(ow, oh) < 128 or max(ow, oh) > 4096 or ow % 2 or oh % 2:
            raise ValueError("Custom dimensions must be even and between 128 and 4096.")
        if abs((ow/oh)/(w/h)-1) > 0.02:
            raise ValueError("Custom resolution must preserve the input aspect ratio (within 2%).")
        target = f"size={ow}x{oh}"
    seed = int(settings["seed"])
    if seed < 0:
        seed = secrets.randbelow(2**31)
    folder = Path(settings["output"]).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    out = output_path(source, folder, seed)
    rel = lambda p: "./" + p.relative_to(ROOT).as_posix()
    args = [str(executable), "render", "--checkpoint", str(cp), "--models", str(b.MODELS),
            "--quant", "dit="+quant, "--quant", "text="+text, "--lora", "none",
            # Branch mode also supports prequantized INT4 and mixed checkpoints.
            "--lora", rel(WEIGHTS/"adapter.safetensors")+":1.0:branch",
            "--latent-upscaler", rel(WEIGHTS/"upsampler.safetensors")+f":{target}:denoise={denoise:g}:steps={steps}",
            "--canvas", str(source), "--spark", "on" if settings["spark"] else "off",
            "--seed", str(seed), "--vram-budget", budget, "--prompt", settings["prompt"].strip() or
            "Restore fine details while preserving the original subjects, motion, composition and lighting.",
            "-o", str(out)]
    for ref in refs:
        args += ["--ref", str(ref)+":0.92mp"]
    for mod in mods:
        args += ["--refmod", str(mod)]
    return {"cmd": args, "cwd": str(ROOT), "env": {k: env[k] for k in
            ("PATH", "TELA_MODELS", "COMFYUI_MODELS", "TELA_CACHE", "TELA_OUTPUT_DIR", "NO_COLOR", "TELA_OVERWRITE")},
            "input": str(source), "output": str(out), "outfile": str(out), "out_dir": str(folder),
            "name": "TaoMate-RefVSR (Tela)", "label": "TaoMate-RefVSR (Tela)",
            "category": "upscale", "engine": "tool", "width": ow, "height": oh,
            "frames": frames, "num_frames": frames, "seed": seed, "dit_quant": quant}
