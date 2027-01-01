"""Image capabilities exposed by desktop FrameVision. The host owns all paths."""
from pathlib import Path
import json, uuid, threading
from runtime.fv_agent_tasks import require, ordinary

EDITORS={'h3_image':'MiniMax H3 Image','ideogram46':'Ideogram 4.6',
         'flux_klein':'Flux Klein','hidream':'HiDream'}
ALIASES={'h3_image':r'\b(?:mini[ -]?max(?:[ -]?h3)?(?:[ -]?image)?|h3[ -]?image)\b',
         'flux_klein':r'\b(?:flux[ -]?)?klein\b','hidream':r'\bhi[ -]?dream\b'}

def references(images):
    from PySide6.QtGui import QImageReader
    first=None
    for name in images:
        p=Path(name)
        require(p.is_absolute() and not p.as_posix().startswith('//'),'Only local images are supported')
        for item in (*reversed(p.parents),p):ordinary(item)
        size=QImageReader(str(p)).size()
        require(p.is_file() and size.isValid(),'Invalid reference image')
        if first is None:first=(size.width(),size.height())
    return first

def h3(local):
    from helpers.h3_image_gui import read_settings
    from runtime.h3_image.engine import installed_models
    root=local.root
    d=dict(read_settings())
    def file(name):
        p=root/str(name or '')
        require(p.is_file() and p.stat().st_size,'Missing '+str(p))
        return str(p)
    file('.venv/Scripts/python.exe')
    if Path(str(d.get('diffusion'))).name.lower()=='minimax-h3-image-int4.safetensors':
        from runtime.h3_image import queue_worker as native
        models=native.tela_models(d)
        native.tela_exe(d)
        for k in ('diffusion','encoder','vae'):
            require(native.valid_model(models.get(k,'')),'Missing or incomplete Tela '+k)
        return d,models,True
    file('runtime/h3_image/framevision_queue.py')
    for k in ('backend_python','backend_main'):d[k]=file(d.get(k))
    from urllib.parse import urlparse
    url=urlparse(d.get('backend_url',''))
    require(url.scheme=='http' and url.hostname in ('localhost','127.0.0.1','::1'),'Local MiniMax Image backend required')
    groups=installed_models()
    models={}
    for k in ('diffusion','encoder','vae'):
        chosen=d.get(k)
        if k=='encoder' and d.get('reuse_h3_encoder'):
            chosen=local.data('presets/setsave/minimax_h3_gui_last.json').get('text_encoder_model') or chosen
        if not chosen:
            available=[x for x in groups.get(k,[]) if Path(x).name.lower()!='minimax-h3-image-int4.safetensors']
            require(len(available)==1,'Select MiniMax Image '+k+' in Images settings')
            chosen=available[0]
        models[k]=file(chosen)
    return d,models,False

def legacy(local,key):
    from helpers.fv_assistant_router import FrameVisionAssistantRouter
    router=FrameVisionAssistantRouter(root=local.root,state_path=local.root/'temp'/('edit_'+uuid.uuid4().hex+'.json'))
    cfg=router._model_cfg(key)
    require(cfg,'No editor configuration for '+EDITORS[key])
    ok,msg=router._validate_model_install(key,cfg)
    require(ok,msg)
    return router

def queue(local,key,args,images,size,seed):
    from helpers import queue_adapter
    require(not set(args)-{'mode','prompt','width','height','steps','seed'},'Unsupported editor option')
    if key!='h3_image':
        require(images and 'seed' not in args and 'steps' not in args,'This editor requires attached images and automatic sampling settings')
        router=legacy(local,key)
        w,h=size
        if 'width' in args:
            w,h=args['width'],args['height']
            require(type(w)==type(h)==int and w>0 and h>0,'Invalid dimensions')
            ok,msg,w,h=router._validate_size(w,h,key)
            require(ok,msg)
        if local.stop():raise InterruptedError('Stopped')
        result=router._queue_image_edit(args['prompt'],key,list(images),w,h)
        require(result.queued,result.message)
        return result.message
    require(len(images)<=16,'MiniMax H3 Image accepts up to 16 references')
    d,models,native=h3(local)
    w,h=size or (d['width'],d['height'])
    if 'width' in args:w,h=args['width'],args['height']
    elif native:w,h=[max(256,round(v/32)*32) for v in (w,h)]
    require(type(w)==type(h)==int and 256<=min(w,h)<=max(w,h)<=8192,'MiniMax Image size must be 256–8192 per side')
    steps=args.get('steps',d['steps'])
    require(type(steps)==int and 1<=steps<=100,'Steps must be 1–100')
    d.update(prompt=args['prompt'],mode='Edit' if images else 'Generate',references=list(images),
             width=w,height=h,seed=seed,steps=steps,models=models,filename_prefix='H3_Chat')
    if images:d.update(enhanced_details=False,output_dir=d['edit_output_dir'])
    if local.stop():raise InterruptedError('Stopped')
    if native:
        from runtime.h3_image.queue_worker import make_job
        snapshot=make_job(d,models)['settings']
        jid=snapshot['job_id']
        folder=local.root/'temp/h3_image_queue'
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/(jid+'.json')).open('x',encoding='utf8') as f:json.dump(snapshot,f)
        job=queue_adapter.enqueue_external(dict(cmd=[str(local.root/'.venv/Scripts/python.exe'),
            '-m','helpers.fv_image_editors',jid],cwd=str(local.root),out_dir=d['output_dir'],
            engine='h3_image',label='MiniMax Image Tela '+d['mode'],prompt=d['prompt'],
            outfile=snapshot['output'],reference_images=list(images)))
    else:
        job=queue_adapter.enqueue_h3_image_request(d,root=str(local.root))
    require(job,'Queue did not confirm submission')
    return f"Queued · MiniMax H3 Image · {d['mode']} · {w} × {h} · seed {seed}\n{Path(job).name}"

if __name__=='__main__':
    import sys
    from runtime.h3_image.queue_worker import run_tela
    jid=uuid.UUID(sys.argv[1]).hex
    path=Path(__file__).resolve().parents[1]/'temp/h3_image_queue'/(jid+'.json')
    d=json.loads(path.read_text(encoding='utf8'))
    require(d['job_id']==jid,'Wrong image job')
    run_tela(d,print,threading.Event())
