"""Translate saved panel settings into existing queue-adapter arguments."""
from pathlib import Path
import json,uuid
from helpers import queue_adapter as q
from helpers.fv_assistant_router import FrameVisionAssistantRouter
from runtime.fv_agent_tasks import require

PANELS={'zimage_gguf':'txt2img','chroma':'chroma','krea2':'krea2','lens':'lens_turbo_u4_ui'}
LABELS={'zimage_gguf':'Z-Image GGUF','chroma':'Chroma','krea2':'Krea 2 GGUF','lens':'Lens Turbo U4'}

def settings(local,panel):
    name='presets/setsave/'+panel+'.json'
    if not local.path(name):return {}
    data=json.loads(local.read(name,16*1024*1024))
    require(isinstance(data,dict),'Invalid '+name)
    return data

def panel(local,key):
    root=local.root
    router=FrameVisionAssistantRouter(root=root)
    cfg=router._model_cfg(key)
    require(cfg and cfg.get('folder'),'Missing registry entry for '+key)
    model=root/cfg['folder']
    d=settings(local,PANELS[key])
    if key=='zimage_gguf' and d.get('engine') and 'zimage' not in str(d['engine']).lower().replace('-','').replace('_',''):
        d={} # A shared panel can contain another engine's last settings.
    def file(p):
        p=root/str(p or '').strip('"')
        require(p.is_file() and p.stat().st_size>0,'Missing file '+str(p))
        return str(p)
    if key in ('lens','chroma'):
        envs=('.lens','.lens_turbo_u4','.images_models','.image_models') if key=='lens' else ('.images_models','.chroma')
        require(any(q._fv_first_existing_python(root/'environments'/e) for e in envs),'Missing environment for '+key)
        file('helpers/'+PANELS[key]+'.py')
        require(model.is_dir() and any(p.is_file() and p.stat().st_size and p.suffix.lower() in ('.safetensors','.bin','.pt','.gguf') for p in model.rglob('*')),'No weights detected in '+str(model))
        if key=='chroma' and d.get('lora_path'):d['lora_path']=file(d['lora_path'])
    elif key=='zimage_gguf':
        for k,default in [('gguf_model_path',router._find_best_zimage_diffusion_gguf(model)),
                          ('gguf_instruct_path',router._find_best_zimage_instruct_gguf(model)),
                          ('gguf_vae_path',model/(cfg.get('required_vae') or 'ae.safetensors')),
                          ('sd_cli_path',next((p for p in [model/'sd-cli.exe',model/'bin/sd-cli.exe',router._find_sd_cli()] if p.is_file()),None))]:
            require(d.get(k) or default,'Missing '+k)
            d[k]=file(d.get(k) or default)
    else:
        for k,default in [('model',router._find_best_krea2_diffusion_gguf(model)),('llm',router._find_best_krea2_llm_gguf(model)),
                          ('vae',router._find_krea2_vae(model,cfg)),('sdcli',router._find_sd_cli())]:
            require(d.get(k) or default,'Missing Krea '+k)
            d[k]=file(d.get(k) or default)
        if 'turbo' not in Path(d['model']).name.lower():
            d.setdefault('steps',cfg.get('base_steps',30));d.setdefault('cfg',cfg.get('base_cfg',3))
    d.setdefault('steps',cfg.get('default_steps',8))
    d.setdefault({'chroma':'guidance','zimage_gguf':'cfg_scale'}.get(key,'cfg'),cfg.get('default_cfg',1))
    return d,cfg

def enqueue(local,key,args,seed):
    d,cfg=panel(local,key)
    require(not set(args)-{'mode','prompt','width','height','steps','cfg','guidance','seed'},'Unsupported image option')
    require('guidance' not in args or key in ('chroma','krea2'),'Guidance not supported by '+key)
    def take(names):return {k:d[k] for k in names.split() if k in d}
    w=args.get('width',d.get('width',d.get('custom_width',1024)))
    h=args.get('height',d.get('height',d.get('custom_height',1024)))
    require(type(w)==type(h)==int and 64<=min(w,h)<=max(w,h)<=8192,'Invalid dimensions')
    base=dict(prompt=args['prompt'],negative=d.get('negative',''),width=w,height=h,seed=seed,steps=args.get('steps',d['steps']))
    if key=='chroma':
        base.update(take('max_sequence_length offload_cpu memory_mode gpu_merge lora_path lora_strength keep_warm'))
        base['guidance']=args.get('guidance',args.get('cfg',d['guidance']))
        return q.enqueue_chroma_generate(base)
    if key=='lens':
        base.update(take('aspect_ratio base_resolution use_custom_resolution custom_width custom_height offload keep_model_loaded'))
        if 'width' in args:base.update(use_custom_resolution=True,base_resolution=0,custom_width=w,custom_height=h)
        base.update(images=1,offline=True,cfg=args.get('cfg',d['cfg']),repo_id=d.get('model_repo') or cfg.get('repo_id'))
        return q.enqueue_lens_turbo_u4(dict(params=base,prompt=args['prompt']))
    if key=='zimage_gguf':
        base.update(take('gguf_model_path gguf_instruct_path gguf_vae_path sd_cli_path sampler flow_shift offload_cpu threads gpu_index format vae_device vae_tiling'))
        base.update(engine=key,cfg_scale=args.get('cfg',d['cfg_scale']),batch=1,seed_policy='fixed',
                    output=str(local.root/'output/images'),filename_template='z_img_'+uuid.uuid4().hex[:12]+'_{idx:03d}.png')
        return q.enqueue_txt2img(base)
    base.update(take('model llm vae sdcli flow_shift sampler scheduler diffusion_fa offload vae_tiling disable_metadata verbose backend params_backend'))
    base.update(cfg=args.get('cfg',d['cfg']),guidance=args.get('guidance',d.get('guidance',cfg.get('default_guidance',3.5))),
                out_file=str(local.root/'output/images/krea2'/('krea2_'+uuid.uuid4().hex+'.png')),output_dir=str(local.root/'output/images/krea2'))
    loras=[(local.root/d[k],d.get(k+'_strength',1)) for k in ('lora1','lora2','lora3','lora4') if d.get(k)]
    if loras:
        import shlex
        require(all(p.is_file() and p.parent==loras[0][0].parent for p,_ in loras),'Check saved Krea LoRA files and folder')
        base['prompt']+=' '+''.join(f'<lora:{p.stem}:{float(v):g}>' for p,v in loras)
        base['extra_args']='--lora-model-dir '+shlex.quote(str(loras[0][0].parent))
    return q.enqueue_krea2_generate(base)

def legacy_settings(local,key):
    if key=='flux_klein':
        panel='klein_settings' if local.path('presets/setsave/klein_settings.json') else 'klain_settings'
        return settings(local,panel).get('run',{})
    d=settings(local,'hidream_ui')
    return {**d,**d.get('model_settings',{}).get(d.get('model_key'),{})}

def legacy_enqueue(local,key,args,images,size,seed,d):
    from helpers.fv_image_editors import legacy
    require(not set(args)-{'mode','prompt','width','height','steps','cfg','seed'},'Unsupported legacy sampler option')
    router=legacy(local,key)
    router._write_pending_job=lambda job:False # Only the existing adapter may submit.
    cfg=router._model_cfg(key)
    w,h=size or (d.get('width',1024),d.get('height',1024))
    w,h=args.get('width',w),args.get('height',h)
    require(type(w)==type(h)==int and 64<=min(w,h)<=max(w,h)<=8192,'Invalid dimensions')
    if key=='flux_klein':
        cfg.update(default_steps=args.get('steps',d.get('steps',cfg.get('default_steps',4))),
                   default_cfg=args.get('cfg',d.get('cfg_scale',cfg.get('default_cfg',1))))
        ok=router._enqueue_flux_klein(args['prompt'],cfg,w,h,seed,ref_images=list(images))
    else:
        selected=router._find_hidream_model_key(local.root/cfg['folder'])
        require(d.get('model_key',selected)==selected,'Saved HiDream variant differs from the Agent adapter')
        ok=router._enqueue_hidream(args['prompt'],cfg,w,h,seed,refs=list(images),mode='edit' if images else 'create')
    require(ok,'Legacy adapter rejected the job')
