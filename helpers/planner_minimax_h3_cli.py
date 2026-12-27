"""Planner H3 launcher. Snapshot the saved GUI render options once per clip batch."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRESETS = ROOT / "presets" / "setsave"


def read_settings():
    settings = PRESETS / "minimax_h3_gui_last.json"
    slots = PRESETS / "minimax_h3_loras.json"
    try:
        d = json.loads(settings.read_text(encoding="utf-8-sig"))
        if slots.is_file():
            state = json.loads(slots.read_text(encoding="utf-8-sig"))
            d["loras"] = state.get("loras", [])
            if isinstance(state.get("groups"), dict):
                d["lora_groups"] = state["groups"]
        for key in ("inference_engine", "steps", "sampler", "scheduler", "cfg", "shift", "audio_shift"):
            if key not in d:
                raise ValueError(f"Missing {key}")
        if d["inference_engine"] not in (0, 1) or int(d["steps"]) < 1:
            raise ValueError("Invalid engine or steps")
        if "lora_groups" not in d:
            # Legacy single-list settings have no reliable file-to-mode mapping.
            key = "ref2va" if d.get("mode") == 2 else "fl2va"
            d["lora_groups"] = {key: d.get("loras", [])}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise RuntimeError(f"Open MiniMax H3 and save your generation settings first. {exc}") from exc
    if d.get("use_hybrid_model"):
        hybrid = find_hybrid(d)
        if not hybrid:
            raise ValueError("Hybrid is enabled. Select a valid hybrid file in MiniMax H3.")
        d["fl2va_model"] = d["ref2va_model"] = hybrid
    return d


def find_hybrid(d):
    """Return an explicit hybrid override first, otherwise auto-discover one."""
    explicit = (d.get("hybrid_model") or "").strip()
    if explicit:
        candidate = Path(explicit).expanduser()
        if candidate.is_file():
            if candidate.suffix.lower() == ".safetensors":
                return str(candidate.resolve())
            return ""
        if candidate.is_dir():
            matches = sorted(
                (p for p in candidate.rglob("*.safetensors") if "hybrid" in p.name.lower()),
                key=lambda p: (len(p.parts), p.name.lower(), str(p).lower()),
            )
            if matches:
                return str(matches[0].resolve())
            return ""

    roots = []

    # Custom diffusion locations already entered by the user are valid search roots.
    for raw in ((d.get("fl2va_model") or ""), (d.get("ref2va_model") or "")):
        if not raw:
            continue
        candidate = Path(raw).expanduser()
        if candidate.is_file():
            if candidate.suffix.lower() == ".safetensors" and "hybrid" in candidate.name.lower():
                return str(candidate.resolve())
            candidate = candidate.parent
        if candidate.is_dir() and candidate not in roots:
            roots.append(candidate)

    default_root = ROOT / "models" / "minimax_h3"
    diffusion_root = default_root / "diffusion_models"
    for candidate in (diffusion_root, default_root):
        if candidate.is_dir() and candidate not in roots:
            roots.append(candidate)

    matches = []
    seen = set()
    for root in roots:
        try:
            for path in root.rglob("*.safetensors"):
                if "hybrid" not in path.name.lower():
                    continue
                key = str(path.resolve()).lower()
                if key not in seen:
                    seen.add(key)
                    matches.append(path)
        except (OSError, PermissionError):
            continue

    if not matches:
        return ""

    # Prefer diffusion_models and shallow paths, then use alphabetical order so selection
    # stays deterministic if the user has more than one hybrid checkpoint installed.
    def sort_key(path):
        try:
            rel = path.resolve().relative_to(diffusion_root.resolve())
            return (0, len(rel.parts), path.name.lower(), str(path).lower())
        except Exception:
            try:
                rel = path.resolve().relative_to(default_root.resolve())
                return (1, len(rel.parts), path.name.lower(), str(path).lower())
            except Exception:
                return (2, len(path.parts), path.name.lower(), str(path).lower())

    matches.sort(key=sort_key)
    return str(matches[0].resolve())


def tela_command(d, shot, mode, cp, out):
    if shot.frames > 719 or (shot.frames-5) % 17:
        raise ValueError("Tela supports up to 719 frames per shot. Reduce Planner clip length or select Comfy / Python.")
    if d["sampler"] != "euler" or d["scheduler"].lower() not in ("native", "simple", "beta"):
        raise ValueError("Choose Euler with Native, Simple or Beta in MiniMax H3 for Tela.")
    path = ROOT / "runtime" / "fv_tela" / "backend.py"
    if not path.is_file():
        raise FileNotFoundError(f"Install Tela in FrameVision first. Missing {path}")
    spec = importlib.util.spec_from_file_location("framevision_tela_backend", path)
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    if cp and Path(cp).is_dir():
        matches = [str(x) for x in B.checkpoint_candidates([cp]) if B.checkpoint_info(x)[0]
                   and ("fl2va" if mode == "Ref2VA" else "ref2va") not in x.name.lower()]
        if len(matches) != 1:
            raise ValueError("Select an exact checkpoint file in MiniMax H3 instead of a folder.")
        cp = matches[0]
    cp = str(Path(cp).resolve()) if cp else B.native_checkpoint(mode)
    hint = B.checkpoint_info(cp)[0]
    if not hint or hint in ("nvfp4", "nvfp4a8"):
        raise ValueError(f"Unsupported Tela checkpoint: {cp}")
    text = B.native_text()
    if d.get("text_encoder_model"):
        chosen = Path(d["text_encoder_model"]).resolve()
        for q, name in (("w4a8", B.FILES[1][2]), ("int8", "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors")):
            if chosen.name.casefold() == Path(name).name.casefold() and B.valid_model(chosen):
                text = q
                B.ensure_local_model(name)
    if B.needed_models(mode, cp, text):
        raise ValueError("Tela models missing. Complete setup in MiniMax H3 first.")
    loras = [(str(Path(p).resolve()), strength) for p, strength in d["active_loras"]]
    path, strength = loras[0] if loras else ("", 1.0)
    cfg = dict(mode=mode, checkpoint=cp, ref_checkpoint=cp, prompt=shot.prompt,
               width=shot.width, height=shot.height, frames=shot.frames, steps=d["steps"],
               seed=shot.seed, cfg=d["cfg"], shift=f"{d['shift']:g}/{d['audio_shift']:g}",
               scheduler=d["scheduler"].title(), sampler=d["sampler"], quant=hint,
               experimental_checkpoint=True, text_quant=text, first=str(Path(shot.first_frame).resolve()) if shot.first_frame else "", last=str(Path(shot.last_frame).resolve()) if getattr(shot, "last_frame", "") else "",
               references=[str(Path(ref).resolve()) for ref in shot.ref_image], refmods=[], lora=path, ref_lora=path,
               lora_strength=strength, extra_loras=loras[1:], window=0, cache="reuse",
               output=str(out.parent), output_file=str(out), spark=d.get("tela_spark", True))
    cmd, actual, seed = B.command(cfg)
    if Path(actual).resolve() != out or (shot.seed >= 0 and seed != shot.seed):
        raise RuntimeError("Unexpected Tela output path or seed")
    env = B.env(cfg)
    env["TELA_OUTPUT_DIR"] = str(out.parent)
    return cmd, env, cp


def python_command(d, shot, mode, cp, out):
    py = ROOT / "environments" / ".minimax_h3_int4" / "python.exe"
    script = HERE / ("generate_ref.py" if mode == "Ref2VA" else "generate.py")
    if not py.is_file() or not script.is_file():
        raise FileNotFoundError("Install the MiniMax H3 Python backend first.")
    cmd = [str(py), str(script), "--prompt", shot.prompt, "--output", str(out)]
    for key in ("width", "height", "frames", "seed"):
        cmd += ["--"+key, str(getattr(shot, key))]
    for key in ("steps", "cfg", "shift", "audio_shift", "sampler", "scheduler"):
        cmd += ["--"+key.replace("_", "-"), str(d[key])]
    if cp:
        cmd += ["--ref2va-checkpoint" if mode == "Ref2VA" else "--fl2va-checkpoint", cp]
    for key in ("text_encoder", "video_vae", "audio_vae"):
        if d.get(key+"_model"):
            cmd += ["--"+key.replace("_", "-"), d[key+"_model"]]
    for path, strength in d["active_loras"]:
        cmd += ["--lora", path, "--lora-strength", str(strength)]
    if shot.continue_video:
        cmd += ["--continue-video", shot.continue_video, "--continue-context-frames", str(d.get("continue_context_frames", 39))]
        if d.get("continue_audio_memory"):
            cmd.append("--continue-audio-memory")
    if shot.first_frame:
        cmd += ["--first-frame", shot.first_frame]
    if getattr(shot, "last_frame", ""):
        cmd += ["--last-frame", shot.last_frame]
    if shot.ref_image:
        cmd += ["--ref-image-size", d.get("ref_size", "match")]
        for ref in shot.ref_image:
            cmd += ["--ref-image", ref]
    if shot.frames > 719:
        cmd.append("--experimental-long-duration")
    for key in ("spectrum", "sage_attention", "sol_attention", "sla_attention", "extended_logging", "tile_debugging"):
        if d.get(key+"_enabled", d.get(key, False)):
            cmd.append("--"+key.replace("_", "-"))
    if not d.get("comfy_kitchen_enabled", True):
        cmd.append("--disable-comfy-kitchen")
    if d.get("vram_manager_enabled"):
        cmd.append("--vram-manager-auto" if d.get("vram_manager_auto_bypass") else "--vram-manager")
        for key in ("residency_engine runtime_free_gb text_headroom_gb diffusion_headroom_gb offload_chunk_mb "
                    "max_resident_weights_gb block_check_interval async_streams video_vae_reserve_gb audio_vae_reserve_gb "
                    "residency_target_free_gb residency_warmup_blocks residency_refill_interval").split():
            if "vram_"+key in d:
                cmd += ["--vram-"+key.replace("_", "-"), str(d["vram_"+key])]
        cmd.append("--vram-residency-fill" if d.get("vram_residency_fill") else "--no-vram-residency-fill")
    for key in ("video_vae_tile_size", "video_vae_tile_overlap"):
        if "vram_"+key in d:
            cmd += ["--"+key.replace("_", "-"), str(d["vram_"+key])]
    return cmd, dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8"), cp


def _run_tela(cmd, env, out, log):
    """Match the native GUI queue and Music Clip Creator launch context."""
    cwd = Path(cmd[0]).resolve().parent
    folder = out.parent.parent / "logs" if out.parent.name.lower() == "clips" else out.parent / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    trace = folder / (out.stem + ".tela.log")
    log(f"[minimax-h3] Tela log: {trace}")
    with trace.open("a", encoding="utf-8", errors="replace") as stream:
        from datetime import datetime
        stream.write(f"\n--- {datetime.now().isoformat(timespec='seconds')} ---\nCWD: {cwd}\n")
        for key in ("TELA_MODELS", "TELA_CACHE", "TELA_OUTPUT_DIR", "TELA_OVERWRITE"):
            stream.write(f"{key}={env.get(key, '')}\n")
        stream.write("Command: " + subprocess.list2cmdline(cmd) + "\n")
        if out.exists():
            stream.write("Output already exists. No render started.\n")
            raise FileExistsError(f"Tela output already exists. Use Resume or Recreate.\n{out}")
        stream.flush()
        start = stream.tell()
        try:
            result = subprocess.run(cmd, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                                    stdout=stream, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            stream.write(f"Launch failed: {exc}\n")
            raise RuntimeError(f"Could not launch Tela: {exc}\nLog: {trace}") from exc
        size = out.stat().st_size if out.is_file() else 0
        stream.write(f"\nExit {result.returncode} | Output bytes: {size}\n")
    if result.returncode == 0 and size >= 1024:
        return
    with trace.open("rb") as stream:
        stream.seek(max(start, trace.stat().st_size - 32768))
        lines = [line.strip() for line in stream.read().decode("utf-8", "replace").splitlines() if line.strip()]
    lines = lines[:-1]  # Omit our exit summary, including when Tela emitted no output.
    errors = [line for line in lines if any(word in line.lower() for word in
              ("error", "failed", "invalid", "cannot", "missing", "unknown", "fatal", "unsupported"))]
    detail = "\n".join((errors or lines)[-3:])[-800:] or "Tela emitted no diagnostic text."
    raise RuntimeError(f"Tela failed to produce {out.name} (exit {result.returncode})\n{detail}\nLog: {trace}")


def render(d, shot, log=print):
    out = Path(shot.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    native = d["inference_engine"] == 1
    if native and shot.continue_video:
        raise ValueError("Tela requires a first frame for continuation.")
    if native and shot.frames == 480:
        shot.frames = 481
    mode = "Ref2VA" if shot.ref_image else ("FL2VA" if shot.first_frame or getattr(shot, "last_frame", "") or shot.continue_video else "Text2VA")
    # Resolve at render time from the batch snapshot. A single project can
    # alternate between reference shots and first-frame continuations.
    group = "ref2va" if mode == "Ref2VA" else "fl2va"
    if "lora_groups" in d:
        rows = d["lora_groups"].get(group, [])
        d = dict(d, active_loras=[(row["path"], float(row.get("strength", 1)))
                                  for row in rows if row.get("path") and float(row.get("strength", 1)) != 0])
    for path, _ in d["active_loras"]:
        if not Path(path).is_file():
            raise ValueError(f"Missing MiniMax {group} LoRA: {path}")
    if native and not d["active_loras"] and int(d["steps"]) <= 8:
        log(f"[minimax-h3] WARNING: {mode} has no active LoRA at {d['steps']} steps. Check MiniMax H3 LoRA settings before using a base checkpoint.")
    cp = d.get("ref2va_model" if shot.ref_image else "fl2va_model") or ""
    cmd, env, cp = (tela_command if native else python_command)(d, shot, mode, cp, out)
    engine = "Tela" if native else "Comfy / Python"
    adapters = ", ".join(f"{Path(p).name}@{v:g}" for p,v in d["active_loras"]) or "none"
    log(f"[minimax-h3] {out.name} | {engine} {mode} | {shot.width}x{shot.height}, {shot.frames} frames "
        f"| {Path(cp).name if cp else 'backend default'} | steps={d['steps']} {d['sampler']}/{d['scheduler']} "
        f"CFG={d['cfg']} shift={d['shift']}/{d['audio_shift']} "
        f"Spark={d.get('tela_spark', True) if native else 'N/A'} refs={len(shot.ref_image)} LoRAs={adapters}")
    if native:
        return _run_tela(cmd, env, out, log)
    result = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if result.returncode not in (0, 3) or not out.is_file() or out.stat().st_size < 1024:
        raise RuntimeError(f"{engine} failed to produce {out.name} (exit {result.returncode})")


def main():
    parser = argparse.ArgumentParser()
    for name in ("prompt", "output", "width", "height", "frames"):
        parser.add_argument("--"+name, required=True, type=str if name in ("prompt","output") else int)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--ref-image", action="append", default=[])
    parser.add_argument("--first-frame", default="")
    parser.add_argument("--last-frame", default="")
    parser.add_argument("--continue-video", default="")
    render(read_settings(), parser.parse_args())


if __name__ == "__main__":
    main()
