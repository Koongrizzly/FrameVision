"""Portable MiniCPM GGUF configuration. Independent of the former Omni/AWQ runtime."""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

REPO = "bartowski/MiniCPM-o-5_5-GGUF"
MIN_BUILD = 13816
QUANTS = {
    "Q3_K_M": ("MiniCPM-o-5_5-Q3_K_M.gguf", "16.85 GB"),
    "Q4_K_M": ("MiniCPM-o-5_5-Q4_K_M.gguf", "21.14 GB"),
}
PROJECTOR = "mmproj-MiniCPM-o-5_5-f16.gguf"
DEFAULTS = {
    "quant": "Q3_K_M", "gpu_layers": -1, "context": 4096,
    "projector_gpu": True, "camera": "", "screen": "", "interval": 1.0,
    "image_size": 512, "voice": False, "voice_name": "",
    "system": "You are a concise, helpful local visual assistant. Describe only what you can actually see.",
    "watch_rule": "", "cooldown": 5,
}

def paths(root):
    root = Path(root).resolve()
    return dict(root=root, bin=root/"presets"/"bin", models=root/"models"/"minicpm",
                settings=root/"presets"/"setsave"/"minicpm_cpp.json",
                manifest=root/"presets"/"setsave"/"minicpm_cpp_files.json",
                logs=root/"logs", output=root/"output"/"minicpm")

def read_json(path, fallback):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else fallback
    except (OSError, ValueError):
        return fallback

def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)

def load_settings(p):
    cfg = dict(DEFAULTS, **read_json(p["settings"], {}))
    if cfg["quant"] not in QUANTS: cfg["quant"] = "Q3_K_M"
    for key, lo, hi in (("gpu_layers",-1,999),("context",1024,32768),("image_size",256,1024),("cooldown",0,120),("interval",0.5,30)):
        try: cfg[key] = max(lo, min(hi, float(cfg[key]))) if key=="interval" else max(lo,min(hi,int(cfg[key])))
        except (ValueError,TypeError): cfg[key] = DEFAULTS[key]
    return cfg

def filenames(quant):
    return [QUANTS[quant][0], PROJECTOR]

def is_gguf(path):
    try:
        with path.open("rb") as f: return f.read(4) == b"GGUF"
    except OSError: return False

def file_ready(p, name):
    path = p["models"]/name
    info = read_json(p["manifest"], {}).get(name, {})
    try:
        # The installer writes a receipt after checking the exact upstream size and hash.
        return (path.is_file() and is_gguf(path) and
                isinstance(info,dict) and path.stat().st_size == int(info.get("size", -1)))
    except (OSError, ValueError, TypeError): return False

def models_ready(p, quant):
    return all(file_ready(p, f) for f in filenames(quant))

def server_candidates(p):
    """Only reuse FrameVision's bin tree, never a system PATH install."""
    base = p["bin"]
    if not base.is_dir(): return []
    matches = []
    # Prefer the same shared location and conventional server entry point.
    for name in ("llama-server.exe", "llama-server", "llama.exe", "llama"):
        direct=base/name
        if direct.is_file(): matches.append(direct)
        for f in sorted(base.rglob(name)):
            if f != direct and f.is_file() and not any(x.startswith(".") or "backup" in x.lower() for x in f.relative_to(base).parts[:-1]):
                matches.append(f)
    return list(dict.fromkeys(matches))

def server_prefix(exe):
    return ["serve"] if exe.name.lower() in ("llama.exe","llama") else []

def subprocess_env(exe):
    env = os.environ.copy()
    # Do not let another app's llama/ggml DLLs take precedence.
    env["PATH"] = str(exe.parent) + os.pathsep + env.get("PATH", "")
    return env

def probe(exe, args, timeout=15):
    return subprocess.run([str(exe), *server_prefix(exe), *args], cwd=str(exe.parent),
        env=subprocess_env(exe), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", timeout=timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

def compatible(exe, require_cuda=False):
    try:
        result=probe(exe,["--version"])
        out=result.stdout
        m=re.search(r"(?im)\b(?:version\s*:\s*|build\s*[:=]?\s*|\bb)(\d{4,})\b",out)
        sem=re.search(r"(?i)\b(?:llama(?:\.cpp)?\s+v?|version\s*:\s*v?)(\d+)\.(\d+)\.(\d+)\b",out)
        version_ok=(m and int(m.group(1))>=MIN_BUILD) or (sem and tuple(map(int,sem.groups())) >= (1,3,0))
        if result.returncode or not version_ok:
            return False, (out.strip()[-300:] or "Version could not be determined")
        help_=probe(exe,["--help"])
        if "--mmproj" not in help_.stdout or "--gpu-layers" not in help_.stdout:
            return False, "Missing multimodal server options"
        if require_cuda:
            devices=probe(exe,["--list-devices"])
            if devices.returncode or not re.search(r"(?im)^\s*CUDA\d+\s*:",devices.stdout):
                return False, "No usable CUDA device reported: "+devices.stdout.strip()[-250:]
        return True, out.strip()[-200:]
    except (OSError,subprocess.SubprocessError) as e:
        return False,str(e)

def stored_server(p):
    """Use only the installer-verified executable, resolved relative to bin."""
    manifest=read_json(p["manifest"],{})
    name=manifest.get("_server","")
    if not name or not isinstance(name,str): return None
    try:
        exe=(p["bin"]/name).resolve()
        exe.relative_to(p["bin"].resolve())
        return exe if exe.is_file() else None
    except (OSError,ValueError):
        return None

def engine_args(p, cfg, port):
    exe=stored_server(p)
    if not exe: raise RuntimeError("Run Download / verify to locate a compatible llama.cpp server.")
    quant=cfg["quant"]
    args=server_prefix(exe)+["-m",str(p["models"]/QUANTS[quant][0]),
        "--mmproj",str(p["models"]/PROJECTOR), "--host","127.0.0.1",
        "--port",str(port), "--alias","minicpm", "--ctx-size",str(cfg["context"]),
        "--parallel","1", "--batch-size","512","--ubatch-size","256",
        "--gpu-layers","auto" if cfg["gpu_layers"]<0 else str(cfg["gpu_layers"])]
    if not cfg["projector_gpu"]: args.append("--no-mmproj-offload")
    return args

def payload(system, text, frame=None, history=(), watch=False, cooldown=False):
    """Only the current image is sent. No accumulated image context."""
    messages=[{"role":"system","content":system}]
    if not watch:
        for u,a in list(history)[-3:]:
            messages += [{"role":"user","content":str(u)[:1500]},
                         {"role":"assistant","content":str(a)[:1500]}]
    content=[{"type":"text","text":text}]
    if frame: content.append({"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+frame}})
    messages.append({"role":"user","content":content if frame else text})
    return {"model":"minicpm","messages":messages,"stream":False,
            "temperature":0.0 if watch else 0.6,"max_tokens":64 if watch else 384}

def watch_prompt(rule):
    return ("Evaluate only the current image against the following watch condition. "
            "Return exactly NO_EVENT if it is not clearly true or you are unsure. "
            "If clearly true, return EVENT: followed by a short notification. "
            "Do not invent observations, do not report anything else.\nCondition: "+rule)
