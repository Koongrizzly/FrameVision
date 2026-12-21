"""Headless adapters for the Agent. Reuse FrameVision's existing queue contracts."""
import json
import os
import re
import sys
import uuid
from pathlib import Path

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}

def settings(root, name):
    try:
        data = json.loads((Path(root)/"presets/setsave"/name).read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}

def resolve(root, path):
    return Path(root)/str(path)

def require(paths, label):
    missing = [str(x) for x in paths if not Path(x).is_file()]
    if missing:
        raise FileNotFoundError(label + " is not installed or configured. Check Optional Installs. Missing: " + ", ".join(missing))

def scale_from_text(text):
    m = re.search(r"(?<!\w)(?:[x×]\s*([1-4])|([1-4])\s*[x×])(?!\w)", str(text), re.I)
    return int(m.group(1) or m.group(2)) if m else 0

def music_engine(root, text=""):
    low = str(text).lower()
    if re.search(r"\byue\s*2\b", low):
        return "yue2"
    if re.search(r"\b(?:ace[ -]?step|ace15)\b", low) and "flash" not in low:
        return "ace_step_15"
    if "flash" in low:
        return "ace_music_flash"
    root = Path(root)
    d = settings(root, "ace_music.json")
    models = resolve(root, d.get("models") or "models/ace_music_v1_flash")
    if (root/"runtime/fv_ace_music/acemusic.exe").is_file() and models.is_dir() and any(p.is_file() and p.stat().st_size > 1000000 for p in models.rglob("*") if p.suffix.lower() in (".safetensors", ".gguf", ".bin", ".pt", ".onnx")):
        return "ace_music_flash"
    return "ace_step_15"

LABELS = {"ace_music_flash":"ACE Music V1 Flash", "ace_step_15":"ACE-Step 1.5", "yue2":"YuE2", "relayvsr":"RelayVSR", "seedvr2":"SeedVR2 7B (Tela)"}

def queue_music(root, state, flags):
    from helpers.queue_adapter import enqueue_tool_job
    root = Path(root)
    engine = state["music_engine"]
    seed = int(state.get("seed") or 0)
    preset = state.get("preset") or {}
    caption = str(preset.get("caption") or preset.get("prompt") or state.get("caption") or state.get("subgenre") or state.get("genre") or "").strip()
    if not caption:
        raise ValueError("Missing music description.")
    instrumental = state.get("lyrics_mode") == "instrumental"
    lyrics = "" if instrumental else str(state.get("lyrics") or "").strip()
    duration = int(state.get("duration") or 60)
    genre = str(state.get("subgenre") or state.get("genre") or "")
    if engine == "ace_music_flash":
        d = settings(root, "ace_music.json")
        models = resolve(root, d.get("models") or "models/ace_music_v1_flash")
        require([root/"runtime/fv_ace_music/acemusic.exe"], LABELS[engine])
        if not models.is_dir() or not any(p.is_file() for p in models.rglob("*")):
            raise FileNotFoundError("Flash model folder is missing or empty: " + str(models))
        if not 15 <= duration <= 600:
            raise ValueError("ACE Flash duration must be 15–600 seconds.")
        config = {k:d[k] for k in ("target","dit","decoder","drafter","lora","scale","precision","depth","staged","low_vram","decoder_half","split_vocab") if k in d}
        config["models"] = str(models)
        options = dict(caption=caption, lyrics=lyrics, seed=seed, duration=duration, abc=False, streaming=bool(d.get("streaming",False)))
        for k in ("bpm","keyscale","timesignature","language","sampler","steps"):
            v = d.get(k)
            if v: options[k]=v
        for k in ("cfg_scale","redo","score_batch"):
            v=d.get(k,-1)
            if isinstance(v,(int,float)) and v>=0: options[k]=v
        for stage in ("plan","music","abc"):
            sample={k:d[stage+"_"+k] for k in ("temperature","top_p","top_k","penalty","window") if isinstance(d.get(stage+"_"+k),(int,float)) and d[stage+"_"+k]>=0}
            if sample: options.setdefault("sampling",{})[stage]=sample
        bpm=state.get("bpm") or preset.get("bpm")
        try:
            if int(bpm)>0: options["bpm"]=int(bpm)
        except (ValueError,TypeError): pass
        for key in ("keyscale","timesignature","language"):
            value=preset.get(key) or (preset.get("vocal_language") if key=="language" else None)
            if value and str(value).lower() not in ("auto","none","0"): options[key]=value
        out=resolve(root,d.get("output") or "output/audio/ace_music")
        fmt=str(d.get("format") or "flac").lower()
        if fmt not in ("flac","mp3","wav"): fmt="flac"
        args=dict(config=config,options=options,output=str(out),action="song",keep_warm=bool(d.get("keep_warm",True)),audio_format=fmt,save_metadata=bool(d.get("save_metadata",True)),output_genre=genre,prompt=caption,lyrics=lyrics,duration=duration,seed=seed,score=False,request_id=uuid.uuid4().hex,label="ACE Flash: "+caption[:80],engine=engine,queue_family=engine,**flags)
        kind="ace_music_flash_generate"
        expected=""
    elif engine == "yue2":
        from helpers import yue2
        d={**yue2.DEFAULTS,**settings(root,"yue2.json")}
        model_default,vae_default=yue2._auto_model_defaults()
        model=resolve(root,d.get("model_gguf") or model_default)
        vae=resolve(root,d.get("vae_gguf") or vae_default)
        if not model.is_file() and model_default: model=Path(model_default)
        if not vae.is_file() and vae_default: vae=Path(vae_default)
        exe=root/"presets/bin/audio/audiocpp_cli.exe"
        require([exe,model,vae],LABELS[engine])
        if model.parent != vae.parent:
            raise ValueError("YuE2 main and VAE checkpoints must be in the same model package.")
        if state.get("bpm"):
            caption+=f", {state['bpm']} BPM"
        if instrumental:
            lyrics="[Instrumental]\n[No vocals]"
            caption+=", instrumental, no vocals, no singing"
        if not lyrics: raise ValueError("YuE2 requires lyrics or instrumental directions.")
        out=resolve(root,d.get("output_dir") or "output/yue2")
        fmt=d.get("output_format","wav")
        stem=re.sub(r"[^\w -]","_",str(state.get("title") or "YuE2")).strip()[:60] or "YuE2"
        file=out/(stem+"_"+uuid.uuid4().hex[:8]+".wav")
        cmd=["--task","gen","--family","yue2","--model",str(model.parent),"--backend",str(d["backend"]),"--threads",str(d["threads"]),"--lyrics",lyrics,"--request-option","style="+caption,"--request-option","cot="+str(d.get("gen_mode") or "off"),"--request-option","num_inference_steps="+str(d["steps"]),"--seed",str(seed),"--session-option","yue2.model_gguf="+model.name,"--session-option","yue2.vae_gguf="+vae.name,"--out",str(file)]
        for k in ("weight_type","model_weight_type","vae_weight_type","model_weight_context_mb","vae_weight_context_mb","ar_prefill_graph_arena_mb","ar_decode_graph_arena_mb","nar_graph_arena_mb","vae_graph_arena_mb"):
            cmd+=["--session-option",f"yue2.{k}={d[k]}"]
        for k,v in d.items():
            if k.startswith(("abc_","semantic_")) and isinstance(v,(int,float)):
                cmd+=["--request-option",f"{k}={v}"]
        if not d.get("cfg_auto",True): cmd+=["--request-option",f"cfg_scale={d['cfg_scale']}"]
        if d.get("log_cli"): cmd+=["--log"]
        args=dict(label=f"YuE2: {stem}",engine=engine,queue_family=engine,executable=str(exe),cli_args=cmd,cwd=str(root),outfile=str(file),output_format=fmt,log_file=str(root/"logs"/(file.stem+".log")),prompt=caption,**flags)
        expected=str(file.with_suffix(".mp3") if fmt=="mp3_320" else file)
        kind="yue2_generate"
    else:
        raise ValueError("Unsupported music backend: "+engine)
    out.mkdir(parents=True,exist_ok=True)
    job=enqueue_tool_job(kind,"",str(out),args,priority=620)
    if not job: raise RuntimeError("Queue did not confirm submission.")
    state["_media_queue_id"]=str(job)
    state["_media_expected"]=expected
    state["_media_caption"]=caption
    return True,str(job),str(out)

def queue_upscale(root, source, engine, scale, flags, request=""):
    from helpers.queue_adapter import enqueue_seedvr2, enqueue_tool_job
    root=Path(root); source=Path(source).resolve()
    if not source.is_file(): raise FileNotFoundError(str(source))
    video=source.suffix.lower() in VIDEO_SUFFIXES
    if scale not in (2,3,4): raise ValueError("Choose x2, x3 or x4.")
    out=root/"output"/"upscaled"/engine/(source.stem+"_"+engine+f"_{scale}x_"+uuid.uuid4().hex[:8]+(".mp4" if video else ".png"))
    out.parent.mkdir(parents=True,exist_ok=True)
    if engine=="seedvr2":
        from runtime.fv_tela import backend as B
        d={**settings(root,"seedvr2_settings.json"),**settings(root,"seedvr2_settings_late.json")}
        fp16=(root/"models/seedvr2/seedvr2_7b_fp16.safetensors").is_file()
        int8=(root/"models/seedvr2/seedvr2_7b_int8_convrot.safetensors").is_file()
        model=1 if fp16 and ("fp16" in request.lower() or "bf16" in request.lower() or not int8 or d.get("tela_model")==1) else 0
        q="bf16" if model==1 else "int8"
        program,args=B.seedvr2_command(str(source),str(out),model=model,quant=q,scale=scale,color=d.get("tela_color","lab"),batch=int(d.get("tela_batch",0)),overlap=int(d.get("tela_overlap",2)),tile=int(d.get("tela_tile",0)),tile_overlap=int(d.get("tela_tile_overlap",64)),budget=d.get("tela_budget","auto"),noise=float(d.get("tela_noise",1)),seed=-1)
        env=B.env()
        j=dict(name=LABELS[engine],label=LABELS[engine],category="upscale",engine=engine,seedvr2_backend="tela",input=str(source),output=str(out),outfile=str(out),out_dir=str(out.parent),cmd=[program,*args],cwd=str(root),env={k:env[k] for k in ("PATH","TELA_MODELS","COMFYUI_MODELS","TELA_CACHE","TELA_OUTPUT_DIR","NO_COLOR","TELA_OVERWRITE")},**flags)
        job=enqueue_seedvr2(j)
    elif engine=="relayvsr" and video:
        d=settings(root,"fv_vsr.json"); base=root/"models/relayvsr/native"
        ffmpeg=root/"presets/bin/ffmpeg.exe"; ffprobe=root/"presets/bin/ffprobe.exe"; runner=root/"runtime/fv_relayvsr/runner.py"
        require([root/"environments/relayvsr/Scripts/python.exe",base/"native_comfy/comfy/ldm/wan/model_vsr.py",base/"native_comfy/main.py",base/"diffusion_models/relayvsr_x4_int8_convrot.safetensors",base/"vae/relayvsr_flash_vae_x4_fp32.safetensors",runner,root/"runtime/fv_relayvsr/native_inference.py",ffmpeg,ffprobe],"RelayVSR")
        cmd=[sys.executable,"-u",str(runner),"--input",str(source),"--output",str(out),"--scale",str(scale),"--ffmpeg",str(ffmpeg),"--ffprobe",str(ffprobe),"--native","--residency-engine",d.get("residency","static"),"--encoder",d.get("encoder","auto")]
        job=enqueue_tool_job("tools_ffmpeg",str(source),str(out.parent),dict(label=f"RelayVSR — {scale}x",engine=engine,cmd=cmd,cwd=str(root),outfile=str(out),out_file=str(out),factor=scale,runner="direct_command",**flags),priority=550)
    else:
        raise ValueError("RelayVSR is for video only.")
    if not job: raise RuntimeError("Queue did not confirm submission.")
    return str(out),str(job)

def h3_image_request(root, prompt, width, height, seed, refs=(), output_dir="", flags=None):
    from helpers.h3_image_gui import read_settings
    from runtime.h3_image.engine import installed_models
    from helpers.queue_adapter import enqueue_h3_image_request
    root=Path(root); d=read_settings(); groups=installed_models()
    if len(refs)>16: raise ValueError("MiniMax H3 Image accepts up to 16 reference images.")
    models={}
    for k in ("diffusion","encoder","vae"):
        chosen=d.get(k)
        if k=="encoder" and d.get("reuse_h3_encoder"):
            chosen=settings(root,"minimax_h3_gui_last.json").get("text_encoder_model") or chosen
        if not chosen or not resolve(root,chosen).is_file():
            chosen=next(iter(groups.get(k,[])),"")
        if not chosen: raise FileNotFoundError("Missing MiniMax H3 Image "+k+" checkpoint.")
        models[k]=str(resolve(root,chosen))
    require([d["backend_python"],d["backend_main"],*models.values(),*refs],"MiniMax H3 Image")
    out=resolve(root,output_dir or d["edit_output_dir" if refs else "output_dir"])
    prefix="H3_Chat_"+uuid.uuid4().hex[:12]
    req=dict(mode="Edit" if refs else "Generate",prompt=prompt,width=int(width),height=int(height),seed=int(seed),steps=int(d["steps"]),references=list(refs),output_dir=str(out),filename_prefix=prefix,lowvram=bool(d["lowvram"]),smart_framing=bool(d.get("smart_framing",True)),backend_python=d["backend_python"],backend_main=d["backend_main"],backend_url=d["backend_url"],models=models,enhanced_details=bool(d.get("enhanced_details",False) and not refs),detail_influence=float(d.get("detail_influence",.25)))
    req.update(flags or {})
    job=enqueue_h3_image_request(req,root=str(root))
    if not job: raise RuntimeError("Queue did not confirm submission.")
    return str(job),str(out),prefix
