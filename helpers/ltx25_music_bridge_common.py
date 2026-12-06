"""Shared Music Clip Creator adapter for native LTX 2.5 backends.

The existing Music Clip Creator planning/review/assembly contract lives in
``clip2ltx_cli.py``.  This adapter deliberately reuses that mature planner and
assembly code, but replaces only the final LTX generation command builder.
That keeps scene plans, audio chunks, resolution/aspect settings, trimming,
review/recreate, queue behavior and final assembly identical to the existing
LTX workflow while the actual clip renderer is LTX 2.5.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

BRIDGE_PATCH_VERSION = "2026-12-06-native-msr-route-v6"

HERE = Path(__file__).resolve().parent
APP_ROOT = HERE.parent if HERE.name.lower() == "helpers" else HERE
BASE_PATH = HERE / "clip2ltx_cli.py"
LTX25_HELPER = HERE / "ltx25_helper.py"
LTX25_CONVROT_WORKER = HERE / "ltx25_convrot_worker.py"
LTX25_MSR_PIPELINE = HERE / "ltx25_msr_pipeline.py"

FP16_ENV = APP_ROOT / "environments" / "ltx25" / "Scripts" / "python.exe"
CONVROT_ENV = APP_ROOT / "environments" / "ltx25_convrot" / "Scripts" / "python.exe"
FP16_MODELS = APP_ROOT / "models" / "ltx-2.5"
CONVROT_MODELS = APP_ROOT / "models" / "ltx_2_5_convrot"
MSR_MODEL = FP16_MODELS / "msr" / "LTX-2.5-Licon-MSR-V1.safetensors"


def _load_base(tag: str):
    if not BASE_PATH.is_file():
        raise FileNotFoundError(f"Music Clip Creator base bridge is missing: {BASE_PATH}")
    name = f"_framevision_ltx25_{tag}_base_{abs(hash(str(BASE_PATH)))}"
    spec = importlib.util.spec_from_file_location(name, str(BASE_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load bridge module spec: {BASE_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    return mod


def _paths(mode: str) -> dict[str, Path]:
    if mode == "convrot":
        root = CONVROT_MODELS
        return {
            "transformer": root / "diffusion_models" / "ltx-2.5-22b-distilled-transformer-w4a8_convrot.safetensors",
            "text_encoder": root / "text_encoders" / "gemma4-12b-with-proj-ltx-2.5-w4a8_convrot.safetensors",
            "video_vae": root / "vae" / "ltx-2.5-video-vae-bf16.safetensors",
            "audio_vae": root / "vae" / "ltx-2.5-audio-vae-bf16.safetensors",
            "upsampler": root / "latent_upscale_models" / "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        }
    root = FP16_MODELS
    return {
        "transformer": root / "diffusion_models" / "ltx-2.5-22b-distilled-transformer-bf16.safetensors",
        "text_encoder": root / "text_encoders" / "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
        "video_vae": root / "vae" / "ltx-2.5-video-vae-bf16.safetensors",
        "audio_vae": root / "vae" / "ltx-2.5-audio-vae-bf16.safetensors",
        "upsampler": root / "latent_upscale_models" / "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
    }


def install_status(mode: str) -> dict[str, Any]:
    paths = _paths(mode)
    env_python = CONVROT_ENV if mode == "convrot" else FP16_ENV
    helper = LTX25_CONVROT_WORKER if mode == "convrot" else LTX25_HELPER
    missing = []
    if not BASE_PATH.is_file():
        missing.append(str(BASE_PATH))
    if not env_python.is_file():
        missing.append(str(env_python))
    if not helper.is_file():
        missing.append(str(helper))
    for p in paths.values():
        if not p.is_file():
            missing.append(str(p))
    if mode == "convrot":
        comfy = CONVROT_MODELS / "ComfyUI" / "comfy" / "sd.py"
        if not comfy.is_file():
            missing.append(str(comfy))
    return {
        "ok": not missing,
        "mode": mode,
        "missing": missing,
        "message": "LTX 2.5 backend ready." if not missing else "Missing: " + " | ".join(missing),
    }


def _option(cmd: list[str], *names: str, default: str = "") -> str:
    for i, token in enumerate(cmd):
        if token in names and i + 1 < len(cmd):
            return str(cmd[i + 1])
    return default


def _images_from_command(cmd: list[str]) -> list[dict[str, Any]]:
    """Recover ordinary first-frame I2V conditioning from the inherited LTX command.

    The current FrameVision LTX 2.3 VRAMLab builder emits separate
    ``--i2v-image`` / ``--i2v-image-frame`` / ``--i2v-image-strength`` flags.
    Older routes used ``--image PATH FRAME STRENGTH [CRF]``.  Accept both so
    the LTX 2.5 adapter does not silently turn an I2V Music Clip job into T2V.
    """
    images: list[dict[str, Any]] = []

    # Current VRAMLab command format.
    i2v_path = _option(cmd, "--i2v-image", default="").strip()
    if i2v_path:
        frame_idx = _safe_int(_option(cmd, "--i2v-image-frame", default="0"), 0)
        strength = _safe_float(_option(cmd, "--i2v-image-strength", default="1.0"), 1.0)
        try:
            p = Path(i2v_path).expanduser()
            if p.is_file():
                images.append({
                    "path": str(p.resolve()),
                    "frame_idx": int(frame_idx),
                    "strength": float(strength),
                })
        except Exception:
            pass

    # Older ImageConditioningAction format.
    i = 0
    while i < len(cmd):
        if cmd[i] != "--image":
            i += 1
            continue
        if i + 3 >= len(cmd):
            break
        path = str(cmd[i + 1])
        try:
            frame_idx = int(float(cmd[i + 2]))
        except Exception:
            frame_idx = 0
        try:
            strength = float(cmd[i + 3])
        except Exception:
            strength = 1.0
        try:
            p = Path(path).expanduser()
            if p.is_file():
                resolved = str(p.resolve())
                if not any(os.path.normcase(str(x.get("path", ""))) == os.path.normcase(resolved) for x in images):
                    images.append({
                        "path": resolved,
                        "frame_idx": frame_idx,
                        "strength": strength,
                    })
        except Exception:
            pass
        # Old LTX 2.3 ImageConditioningAction sometimes has a fourth CRF value.
        i += 4
        if i < len(cmd) and not str(cmd[i]).startswith("--"):
            try:
                float(cmd[i])
                i += 1
            except Exception:
                pass
    return images


def _iter_objects(value: Any, depth: int = 0, seen: set[int] | None = None):
    if depth > 5:
        return
    if seen is None:
        seen = set()
    try:
        oid = id(value)
        if oid in seen:
            return
        seen.add(oid)
    except Exception:
        pass
    yield value
    if isinstance(value, dict):
        for v in value.values():
            yield from _iter_objects(v, depth + 1, seen)
    elif isinstance(value, (list, tuple, set)):
        for v in value:
            yield from _iter_objects(v, depth + 1, seen)
    elif hasattr(value, "__dict__"):
        try:
            yield from _iter_objects(vars(value), depth + 1, seen)
        except Exception:
            pass


def _find_named_value(values: Iterable[Any], names: Iterable[str]) -> Any:
    wanted = {str(n) for n in names}
    for root in values:
        for obj in _iter_objects(root):
            if isinstance(obj, dict):
                for key in wanted:
                    if key in obj and obj[key] not in (None, "", [], ()):
                        return obj[key]
    return None


def _image_paths(value: Any) -> list[str]:
    raw = value if isinstance(value, (list, tuple)) else [value]
    result = []
    seen = set()
    for item in raw:
        if isinstance(item, dict):
            item = item.get("path") or item.get("image") or item.get("source") or ""
        try:
            p = Path(str(item or "").strip().strip('"')).expanduser()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
                rp = str(p.resolve())
                key = os.path.normcase(rp)
                if key not in seen:
                    seen.add(key)
                    result.append(rp)
        except Exception:
            pass
    return result


def _extract_sources_from_json(obj: Any) -> tuple[list[str], str]:
    refs: list[str] = []
    background = ""
    seen = set()

    def walk(value: Any, key_hint: str = ""):
        nonlocal background
        if isinstance(value, dict):
            path_value = value.get("path") or value.get("source_path") or value.get("source") or value.get("file")
            role = str(value.get("role") or value.get("label") or value.get("type") or key_hint or "").lower()
            if path_value:
                paths = _image_paths(path_value)
                for p in paths:
                    if "background" in role or role in {"bg", "scene"}:
                        if not background:
                            background = p
                    elif p not in seen:
                        seen.add(p)
                        refs.append(p)
            for k, v in value.items():
                if str(k) in {"path", "source_path", "source", "file"}:
                    continue
                walk(v, str(k))
        elif isinstance(value, (list, tuple)):
            for v in value:
                walk(v, key_hint)
        elif isinstance(value, str):
            paths = _image_paths(value)
            for p in paths:
                low = key_hint.lower()
                if "background" in low or low == "bg":
                    if not background:
                        background = p
                elif p not in seen:
                    seen.add(p)
                    refs.append(p)

    walk(obj)
    return refs[:4], background


def _sources_from_reference_video(cmd: list[str]) -> tuple[list[str], str]:
    ref_video = _option(cmd, "--video-conditioning", default="")
    if not ref_video:
        return [], ""
    try:
        rp = Path(ref_video).expanduser().resolve()
        folder = rp.parent
    except Exception:
        return [], ""
    candidates = []
    for pattern in ("*.json", "**/*.json"):
        try:
            candidates.extend(folder.glob(pattern))
        except Exception:
            pass
    try:
        candidates = sorted({p.resolve() for p in candidates if p.is_file()}, key=lambda p: abs(p.stat().st_mtime - rp.stat().st_mtime))
    except Exception:
        pass
    for meta in candidates[:12]:
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
            refs, bg = _extract_sources_from_json(data)
            if refs:
                return refs, bg
        except Exception:
            continue
    return [], ""


def _msr_sources(cmd: list[str], call_args: tuple[Any, ...], call_kwargs: dict[str, Any]) -> tuple[list[str], str]:
    # First prefer the exact per-shot metadata created by the existing MSR builder.
    refs, bg = _sources_from_reference_video(cmd)
    if refs:
        return refs[:4], bg
    roots: list[Any] = list(call_args) + [call_kwargs]
    refs = _image_paths(_find_named_value(roots, ("msr_reference_paths", "msr_refs", "reference_paths")))[:4]
    backgrounds = _image_paths(_find_named_value(roots, ("msr_background_paths", "msr_background", "background_paths")))
    return refs, (backgrounds[0] if backgrounds else "")


def _safe_int(text: str, default: int) -> int:
    try:
        return int(float(text))
    except Exception:
        return int(default)


def _safe_float(text: str, default: float) -> float:
    try:
        return float(text)
    except Exception:
        return float(default)



def _install_ltx25_timing_compat(base) -> None:
    """Install LTX 2.5-only frame-grid and video-stream timing fixes.

    ``base`` is the private clip2ltx_cli module instance loaded by the LTX 2.5
    bridge.  Nothing here modifies the normal LTX 2.3 module/import path.
    """
    if getattr(base, "_ltx25_timing_compat_installed", False):
        return

    original_timing = getattr(base, "_ltx_generation_timing_plan", None)
    if callable(original_timing):
        def timing_plan(shot, fps):
            result = dict(original_timing(shot, fps) or {})
            requested = max(1, _safe_int(str(result.get("requested_generation_frames", 1)), 1))
            # LTX 2.5 temporal sizes are 8n+1. Round UP so a timeline slot such
            # as 237/238 frames gets 241 real generated frames and can be trimmed.
            legal = 1 if requested <= 1 else int(math.ceil((requested - 1) / 8.0)) * 8 + 1
            result["requested_generation_frames"] = int(legal)
            target_fps = max(1, _safe_int(str(result.get("target_fps", fps or 24)), int(fps or 24)))
            result["requested_generation_duration"] = round(float(legal) / float(target_fps), 6)
            result["ltx25_frame_grid_adjusted"] = bool(legal != requested)
            result["ltx25_original_requested_frames"] = int(requested)
            return result
        setattr(base, "_ltx_generation_timing_plan", timing_plan)

    def probe_video_frames(root: Path, media_path: Path) -> int:
        src = Path(media_path)
        if not src.is_file():
            return 0
        ffprobe = base._find_media_binary(root, "FV_FFPROBE", "ffprobe")
        commands = [
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames", "-of", "default=noprint_wrappers=1:nokey=1", str(src)],
            [ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames", "-of", "default=noprint_wrappers=1:nokey=1", str(src)],
        ]
        for cmd in commands:
            try:
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", timeout=120)
                if proc.returncode == 0:
                    text = str(proc.stdout or "").strip()
                    if text and text.upper() != "N/A":
                        value = int(float(text.splitlines()[0].strip()))
                        if value > 0:
                            return value
            except Exception:
                pass
        return 0

    original_retime = getattr(base, "_retime_ltx_clip_to_duration", None)
    if callable(original_retime):
        def retime_ltx25(*, root, src, dst, fps, planned_duration, planned_frames, log_path):
            actual_frames = probe_video_frames(root, src)
            # If frame count is unavailable, preserve the mature inherited path.
            if actual_frames <= 0:
                return original_retime(root=root, src=src, dst=dst, fps=fps, planned_duration=planned_duration, planned_frames=planned_frames, log_path=log_path)
            actual = float(actual_frames) / float(max(1, int(fps)))
            planned = max(0.001, float(planned_duration))
            speed = max(0.001, actual / planned)
            if actual < planned - float(getattr(base, "DURATION_TOLERANCE_SECONDS", 0.05)):
                return {
                    "ok": False, "status": "needs_regeneration", "actual_duration": round(actual, 6),
                    "actual_video_frames": int(actual_frames), "planned_duration": round(planned, 6),
                    "speed_factor": round(speed, 8), "returncode": 0,
                    "message": getattr(base, "LTX_SHORT_RAW_REGEN_MESSAGE", "Short LTX video stream; regenerate shot."),
                    "raw_output_shorter_than_planned": True, "short_raw_padded_to_planned": False,
                    "freeze_last_frame_padding_applied": False, "retime_skipped_to_avoid_slow_motion": True,
                    "recommended_action": "regenerate shot", "assembly_should_stop_cleanly": True,
                }
            ffmpeg = base._find_media_binary(root, "FV_FFMPEG", "ffmpeg")
            dst = Path(dst); src = Path(src); log_path = Path(log_path)
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                if dst.exists(): dst.unlink()
            except Exception:
                pass
            vf = f"setpts=(PTS-STARTPTS)/{speed:.10f},fps={int(fps)},trim=duration={planned:.10f},setpts=PTS-STARTPTS,format=yuv420p"
            cmd = [ffmpeg, "-y", "-hide_banner", "-i", str(src), "-map", "0:v:0", "-vf", vf,
                   "-frames:v", str(max(1, int(planned_frames))), "-r", str(int(fps)), "-an",
                   "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(dst)]
            try:
                with log_path.open("a", encoding="utf-8", errors="replace") as lf:
                    lf.write("\n[retime] LTX 2.5 video-frame-locked retime\n")
                    lf.write(f"Input: {src}\nOutput: {dst}\nactual_video_frames={actual_frames} actual_video={actual:.6f} planned={planned:.6f} fps={fps} frames={planned_frames} speed_factor={speed:.8f}\n")
                    lf.write("Command:\n" + " ".join(str(x) for x in cmd) + "\n\n"); lf.flush()
                    proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", timeout=1800)
                    lf.write(f"\n[retime] ffmpeg exit code: {proc.returncode}\n")
            except Exception as exc:
                return {"ok": False, "actual_duration": actual, "actual_video_frames": actual_frames, "speed_factor": speed, "message": str(exc)}
            ok = bool(proc.returncode == 0 and dst.is_file() and dst.stat().st_size >= 1024)
            got_frames = probe_video_frames(root, dst) if ok else 0
            if ok and got_frames != max(1, int(planned_frames)):
                ok = False
            return {
                "ok": ok, "actual_duration": actual, "actual_video_frames": int(actual_frames),
                "speed_factor": speed, "retimed_duration": (float(got_frames) / float(max(1, int(fps)))) if got_frames else 0.0,
                "retimed_video_frames": int(got_frames), "returncode": int(proc.returncode),
                "message": "ok" if ok else f"LTX 2.5 exact-frame check failed: wanted {planned_frames}, got {got_frames}. Regenerate this shot.",
            }
        setattr(base, "_retime_ltx_clip_to_duration", retime_ltx25)

    setattr(base, "_ltx25_timing_compat_installed", True)


def _write_job(mode: str, old_cmd: list[str], call_args: tuple[Any, ...], call_kwargs: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    paths = _paths(mode)
    prompt = _option(old_cmd, "--prompt", default="").strip()
    output = _option(old_cmd, "--output-path", "--output", default="").strip()
    audio = _option(old_cmd, "--audio-path", default="").strip()
    width = _safe_int(_option(old_cmd, "--width", default="832"), 832)
    height = _safe_int(_option(old_cmd, "--height", default="512"), 512)
    frames = _safe_int(_option(old_cmd, "--num-frames", "--frames", default="241"), 241)
    fps = _safe_float(_option(old_cmd, "--frame-rate", "--fps", default="24"), 24.0)
    seed = _safe_int(_option(old_cmd, "--seed", default="-1"), -1)
    if seed < 0:
        seed = random.randint(0, 2147483647)
    if not output:
        raise RuntimeError("LTX 2.5 adapter could not determine the per-shot output path from the existing workflow.")
    if not prompt:
        raise RuntimeError("LTX 2.5 adapter could not determine the per-shot video prompt from the existing workflow.")
    if not audio:
        audio_value = _find_named_value(list(call_args) + [call_kwargs], ("audio_path", "audio_chunk_path", "audio_file"))
        if audio_value:
            audio = str(audio_value)
    if audio:
        try:
            audio = str(Path(audio).expanduser().resolve())
        except Exception:
            pass

    # The existing 2.3 planner has already resolved 480p/720p + landscape/portrait
    # into exact width/height values. Reusing those values is what makes every
    # Music Clip Creator resolution/aspect setting carry across to 2.5.
    images = _images_from_command(old_cmd)

    # Safety fallback: the inherited builder is normally called with
    # start_image_path as a keyword argument.  If command parsing ever changes
    # again, preserve that already-resolved per-shot start image instead of
    # silently creating a text-to-video job.
    if not images:
        roots: list[Any] = list(call_args) + [call_kwargs]
        start_value = _find_named_value(
            roots,
            ("start_image_path", "current_start_image_path", "image_path"),
        )
        start_paths = _image_paths(start_value)
        if start_paths:
            images = [{
                "path": start_paths[0],
                "frame_idx": 0,
                "strength": 1.0,
            }]

    job = {
        "cmd": "generate",
        "model_type": "W4A8 ConvRot (recommended)" if mode == "convrot" else "Full FP16 / BF16",
        "prompt": prompt,
        "workflow": "two_phase",
        "audio_path": audio,
        "seed": seed,
        "width": width,
        "height": height,
        "frames": frames,
        "fps": fps,
        "output": str(Path(output).expanduser()),
        "images": images,
        "paths": {k: str(v) for k, v in paths.items()},
        "offload": "cpu",
        "quantization": "none" if mode == "convrot" else "fp8-cast",
        "max_batch_size": 1,
        "use_sage_attention": False,
        "use_int8_transformer": False,
        "int8_transformer_bundle": "",
        "use_int8_text_encoder": False,
        "int8_text_encoder_bundle": "",
        "enhance_prompt": False,
        "defer_trim": True,
        "cache_prompt_embeddings": True,
    }
    payload_dir = APP_ROOT / "temp" / "musicclip_ltx25_jobs"
    payload_dir.mkdir(parents=True, exist_ok=True)
    payload_path = payload_dir / f"musicclip_ltx25_{mode}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{seed}.json"
    payload_path.write_text(json.dumps(job, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload_path, job


def _convrot_msr_command(old_cmd: list[str], call_args: tuple[Any, ...], call_kwargs: dict[str, Any]) -> list[str]:
    if not CONVROT_ENV.is_file():
        raise RuntimeError(f"LTX 2.5 ConvRot environment Python is missing: {CONVROT_ENV}")
    if not LTX25_CONVROT_WORKER.is_file():
        raise RuntimeError(f"LTX 2.5 ConvRot worker is missing: {LTX25_CONVROT_WORKER}")
    if not MSR_MODEL.is_file():
        raise RuntimeError(
            f"LTX 2.5 MSR model is missing: {MSR_MODEL}. "
            "Run the LTX 2.5 MSR installer first."
        )

    refs, background = _msr_sources(old_cmd, call_args, call_kwargs)
    if not refs:
        raise RuntimeError(
            "LTX 2.5 ConvRot MSR was selected, but the adapter could not recover "
            "the individual reference images from this shot."
        )

    payload_path, job = _write_job("convrot", old_cmd, call_args, call_kwargs)
    roots: list[Any] = list(call_args) + [call_kwargs]
    requested_ref_frames = _safe_int(
        str(_find_named_value(roots, ("msr_reference_frames",)) or 33), 33
    )
    ref_frames = 25 if requested_ref_frames <= 28 else 33
    strength = _safe_float(
        str(_find_named_value(roots, ("msr_strength", "msr_reference_strength")) or 1.0),
        1.0,
    )

    job.update({
        "msr_enabled": True,
        "msr_lora_path": str(MSR_MODEL),
        "msr_strength_model": 1.0,
        "msr_reference_strength": strength,
        "msr_reference_frames": ref_frames,
        "msr_tile_size": 256,
        "msr_tile_overlap": 64,
        "msr_refs": refs[:4],
        "msr_background": background,
    })
    payload_path.write_text(
        json.dumps(job, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return [
        str(CONVROT_ENV),
        str(LTX25_CONVROT_WORKER),
        "--msr-enabled",
        "--job",
        str(payload_path),
    ]


def _msr_command(old_cmd: list[str], call_args: tuple[Any, ...], call_kwargs: dict[str, Any]) -> list[str]:
    if not FP16_ENV.is_file():
        raise RuntimeError(f"LTX 2.5 FP16 environment Python is missing: {FP16_ENV}")
    if not LTX25_MSR_PIPELINE.is_file():
        raise RuntimeError(f"LTX 2.5 MSR pipeline helper is missing: {LTX25_MSR_PIPELINE}")
    if not MSR_MODEL.is_file():
        raise RuntimeError(f"LTX 2.5 MSR model is missing: {MSR_MODEL}. Run the LTX 2.5 MSR installer first.")
    refs, background = _msr_sources(old_cmd, call_args, call_kwargs)
    if not refs:
        raise RuntimeError(
            "LTX 2.5 MSR was selected, but the adapter could not recover the individual reference images "
            "from this shot. Keep the normal MSR reference lists populated and recreate the director plan."
        )
    p = _paths("fp16")
    prompt = _option(old_cmd, "--prompt", default="").strip()
    output = _option(old_cmd, "--output-path", "--output", default="").strip()
    audio = _option(old_cmd, "--audio-path", default="").strip()
    width = _safe_int(_option(old_cmd, "--width", default="832"), 832)
    height = _safe_int(_option(old_cmd, "--height", default="512"), 512)
    frames = _safe_int(_option(old_cmd, "--num-frames", "--frames", default="241"), 241)
    fps = _safe_float(_option(old_cmd, "--frame-rate", "--fps", default="24"), 24.0)
    seed = _safe_int(_option(old_cmd, "--seed", default="-1"), -1)
    roots: list[Any] = list(call_args) + [call_kwargs]
    requested_ref_frames = _safe_int(str(_find_named_value(roots, ("msr_reference_frames",)) or 33), 33)
    ref_frames = 25 if requested_ref_frames <= 28 else 33
    strength = _safe_float(str(_find_named_value(roots, ("msr_strength", "msr_reference_strength")) or 1.0), 1.0)

    cmd = [
        str(FP16_ENV), str(LTX25_MSR_PIPELINE),
        "--transformer-path", str(p["transformer"]),
        "--text-encoder-path", str(p["text_encoder"]),
        "--video-vae-path", str(p["video_vae"]),
        "--audio-vae-path", str(p["audio_vae"]),
        "--spatial-upsampler-path", str(p["upsampler"]),
        "--offload", "cpu",
        "--quantization", "fp8-cast",
        "--height", str(height), "--width", str(width),
        "--num-frames", str(frames), "--frame-rate", str(fps),
        "--seed", str(seed), "--prompt", prompt,
        "--output-path", output,
        "--msr-enabled",
        "--msr-lora-path", str(MSR_MODEL),
        "--msr-reference-strength", str(strength),
        "--msr-reference-frames", str(ref_frames),
        "--msr-tile-size", "256", "--msr-tile-overlap", "64",
    ]
    if audio:
        cmd += ["--audio-path", str(Path(audio).expanduser().resolve())]
    else:
        raise RuntimeError("LTX 2.5 MSR Music Clip Creator requires the shot audio chunk, but no --audio-path was present.")
    for idx, ref in enumerate(refs[:4], 1):
        cmd += [f"--msr-ref-{idx}", ref]
    if background:
        cmd += ["--msr-background", background]
    for image in _images_from_command(old_cmd):
        # Keep optional matching end-frame/start-frame conditions alongside MSR.
        cmd += ["--image", image["path"], str(image["frame_idx"]), str(image["strength"])]
    return cmd


def install_generation_patch(base, mode: str):
    _install_ltx25_timing_compat(base)
    original = getattr(base, "_ltx23_build_vramlab_direct_args", None)
    if not callable(original):
        raise RuntimeError("clip2ltx_cli.py does not expose _ltx23_build_vramlab_direct_args; cannot safely replace only the renderer.")

    # The inherited 2.3 builder is only an argument template; never launch it.
    base._ltx25_command_template_only = True

    def build(*args, **kwargs):
        if kwargs.get("msr_enabled", False):
            if not MSR_MODEL.is_file():
                raise FileNotFoundError(f"LTX 2.5 MSR model is missing: {MSR_MODEL}")
            kwargs = dict(kwargs, lora_file=str(MSR_MODEL))
        old_cmd = [str(x) for x in list(original(*args, **kwargs) or [])]
        # The known-working LTX 2.3 Music Clip route marks MSR at this layer with
        # msr_enabled/--msr-enabled.  --video-conditioning only appears deeper in
        # the old IC-LoRA workflow, so using it as the primary detector causes a
        # valid MSR shot to be mistaken for ordinary I2V before that deeper route.
        is_msr = bool(
            kwargs.get("msr_enabled", False)
            or "--msr-enabled" in old_cmd
            or "--video-conditioning" in old_cmd
            or any("msr" in str(x).lower() and "pipeline" in str(x).lower() for x in old_cmd)
        )
        if is_msr:
            if mode == "convrot":
                msr_cmd = _convrot_msr_command(old_cmd, args, kwargs)
            else:
                msr_cmd = _msr_command(old_cmd, args, kwargs)
            # clip2ltx_cli.py intentionally refuses an MSR job unless the final
            # backend command carries this marker. Keep the invariant here even
            # if _msr_command is edited later.
            if "--msr-enabled" not in msr_cmd:
                insert_at = 2 if len(msr_cmd) >= 2 else len(msr_cmd)
                msr_cmd.insert(insert_at, "--msr-enabled")
            return msr_cmd

        payload_path, job = _write_job(mode, old_cmd, args, kwargs)
        if mode == "convrot":
            return [str(CONVROT_ENV), str(LTX25_CONVROT_WORKER), "--job", str(payload_path)]
        return [str(FP16_ENV), str(LTX25_HELPER), "--queue-job", str(payload_path)]

    setattr(base, "_ltx23_build_vramlab_direct_args", build)
    return build


def install_settings_patch(base, mode: str):
    original = getattr(base, "_ltx23_vramlab_ui_settings", None)
    if not callable(original):
        return

    def settings(*args, **kwargs):
        try:
            out = original(*args, **kwargs)
            result = dict(out) if isinstance(out, dict) else {}
        except Exception:
            result = {}
        p = _paths(mode)
        # Keep the old bridge's key names populated with valid 2.5 paths.  The
        # command builder itself is replaced, but this avoids preflight rejecting
        # the new selection merely because an old 2.3 checkpoint path is absent.
        result.update({
            "checkpoint_path": str(p["transformer"]),
            "transformer_path": str(p["transformer"]),
            "text_encoder_path": str(p["text_encoder"]),
            "video_vae_path": str(p["video_vae"]),
            "audio_vae_path": str(p["audio_vae"]),
            "spatial_upsampler_path": str(p["upsampler"]),
            "quantization": "none" if mode == "convrot" else "fp8-cast",
            "offload": "cpu",
        })
        return result

    setattr(base, "_ltx23_vramlab_ui_settings", settings)


def _force_inherited_runner_backend(payload: Any) -> Any:
    """Route LTX 2.5 through the inherited runner's replaceable VRAMLab builder.

    clip2ltx_cli.py only invokes _ltx23_build_vramlab_direct_args when its internal
    backend value normalizes to ``vramlab``.  The public/director-plan backend is
    still ltx25_fp16/ltx25_convrot; this copy changes only the compatibility value
    passed into the borrowed LTX 2.3 runner.
    """
    if not isinstance(payload, dict):
        return payload
    routed = dict(payload)
    routed["ltx_backend"] = "vramlab"
    routed["ltx_generation_backend"] = "vramlab"
    return routed


def _install_runner_route_patch(base) -> None:
    original_single = getattr(base, "run_single_ltx_shot_test", None)
    if callable(original_single) and not getattr(original_single, "_ltx25_route_wrapper", False):
        def single(payload: dict) -> dict:
            routed = _force_inherited_runner_backend(payload)
            return original_single(routed)
        single._ltx25_route_wrapper = True
        setattr(base, "run_single_ltx_shot_test", single)

    original_all = getattr(base, "run_all_ltx_director_shots", None)
    if callable(original_all) and not getattr(original_all, "_ltx25_route_wrapper", False):
        def all_shots(payload: dict) -> dict:
            return original_all(_force_inherited_runner_backend(payload))
        all_shots._ltx25_route_wrapper = True
        setattr(base, "run_all_ltx_director_shots", all_shots)


def export_base_api(namespace: dict[str, Any], base) -> None:
    _install_runner_route_patch(base)
    for name in (
        "export_musicclip_scene_plan", "create_prompt_plan", "create_ltx_shot_plan",
        "create_ltx_director_plan", "apply_ltx_start_end_duration_safety_to_plan",
        "generate_ltx_start_image_for_shot", "load_ltx_review_state",
        "run_single_ltx_shot_test", "run_all_ltx_director_shots", "assemble_ltx_music_video",
    ):
        fn = getattr(base, name, None)
        if callable(fn):
            namespace[name] = fn
