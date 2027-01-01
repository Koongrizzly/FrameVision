"""Desktop-only, single-job bridge to existing FrameVision queue adapters."""
import json, random, re
from pathlib import Path
from runtime.fv_agent_tasks import require, ordinary

from helpers import fv_image_editors as editors
NAMES={'aceflash':'ACE Flash',**editors.EDITORS}
PATTERNS={'aceflash':r'\bace[ _-]*(?:music[ _-]*)?(?:v1[ _-]*)?flash\b',
          'ideogram46':r'\bideogram[ _-]*4[.,_ -]?6\b'}
def candidate(text,images=False):
    if images:
        names={**editors.ALIASES,'ideogram46':PATTERNS['ideogram46']}
        hits=[k for k,pattern in names.items() if re.search(pattern,text,re.I)]
        if len(hits)>1 or re.search(r'\b(?:qwen[ _-]?(?:image|2511)|firered|chroma|ideogram(?![ _-]*4[.,_ -]?6)|z-image|krea[ -]?2)\b',text,re.I):
            return 'unsupported'
        return hits[0] if hits else 'edit'
    if re.search(r'\b(?:mini[ -]?max(?:[ -]?h3)?[ -]?image|h3[ -]?image)\b',text,re.I) and not re.search(r'\bvideo\b',text,re.I):
        return 'h3_image'

    matches=[key for key,pattern in PATTERNS.items() if re.search(pattern,text,re.I)]
    return matches[0] if len(matches)==1 else ''

def config(local,key,quant=None):
    """Use the same saved paths as the native panels. Model output cannot supply paths."""
    if key=='h3_image':return editors.h3(local)[0]
    if key in ('flux_klein','hidream'):return editors.legacy(local,key)
    ace=key=='aceflash'
    d=local.data('presets/setsave/'+('ace_music' if ace else 'ideogram46')+'.json')
    def check(p,size=1,gguf=False):
        require(p and p.is_file() and p.stat().st_size>=size,'Missing or incomplete: '+str(p))
        if gguf:
            with p.open('rb') as f:require(f.read(4)==b'GGUF','Invalid GGUF: '+p.name)
    if ace:
        check(local.root/'runtime/fv_ace_music/acemusic.exe')
        folder=local.root/(d.get('models') or 'models/ace_music_v1_flash')
        require(folder.is_dir() and any(p.suffix.lower() in ('.gguf','.safetensors','.bin','.pt','.onnx')
            and p.is_file() and p.stat().st_size>1000000 for p in folder.rglob('*')),
            'No Flash weights found in '+str(folder))
        for name in ('target','dit','decoder','drafter','lora'):
            if d.get(name):check(local.root/d[name])
    else:
        from helpers.ideogram46 import ROOT, RUNTIME, MODEL, QUANTS
        q=quant or d.get('quant','Q4_K_M')
        require(q in QUANTS,'Unknown Ideogram 4.6 quantization')
        d['sd_cli_path']=str(local.root/RUNTIME.relative_to(ROOT)/'sd-cli.exe')
        check(Path(d['sd_cli_path']))
        folder=local.root/MODEL.relative_to(ROOT)
        check(folder/QUANTS[q][0],QUANTS[q][1],True)
        check(folder/'qwen3-vl-8b-instruct-q4_k_m.gguf',1024**3,True)
        check(folder/'flux2-vae.safetensors',50*1024**2)
        d['quant']=q
    return d

def integer(value,lo,hi,name):
    require(type(value) is int and lo<=value<=hi,f'{name} must be an integer from {lo} to {hi}')
    return value

def submit(local,key,args,images):
    from helpers import queue_adapter
    require(type(args) is dict and key in NAMES,'Invalid action')
    for k,v in args.items():
        if isinstance(v,str):require('\0' not in v and len(v)<=16000,'Invalid '+k)
    seed=integer(args.get('seed',random.randrange(1,2147483648)),0,2147483647,'Seed')
    if key=='aceflash':
        from helpers.assistant_media_backends import queue_music
        require(not images and not set(args)-set('caption genre duration instrumental lyrics bpm language keyscale timesignature seed'.split()),'Unsupported ACE Flash input')
        for k in ('caption','genre','lyrics','language','keyscale','timesignature'):
            require(isinstance(args.get(k,''),str),'Invalid '+k)
        instrumental=args.get('instrumental')
        words=args.get('lyrics','')
        require(type(instrumental) is bool and instrumental!=bool(words.strip()),'Specify instrumental or supply lyrics for vocals.')
        require(args.get('caption','').strip(),'Missing music direction')
        duration=integer(args.get('duration'),15,600,'Duration')
        if 'bpm' in args:integer(args['bpm'],1,999,'BPM')
        config(local,key)
        state=dict(music_engine='ace_music_flash',genre=args.get('genre',''),duration=duration,
            seed=seed,lyrics=words,lyrics_mode='instrumental' if instrumental else 'custom',
            preset={k:args[k] for k in ('caption','language','keyscale','timesignature','bpm') if k in args})
        if local.stop():raise InterruptedError('Stopped')
        ok,job,_=queue_music(local.root,state,{})
        require(ok,job)
        detail=f'{duration} s'
    else:
        mode=args.get('mode')
        require(mode in ('generate','edit') and (mode=='edit')==bool(images),'Edit requires attached images. Generate requires no references.')
        require(isinstance(args.get('prompt'),str) and args['prompt'].strip(),'Missing prompt')
        require(('width' in args)==('height' in args),'Supply both dimensions')
        size=editors.references(images)
        if key!='ideogram46':return editors.queue(local,key,args,images,size,seed)
        require(not set(args)-set('prompt mode width height seed steps cfg quant'.split()),'Unsupported Ideogram field')
        d=config(local,key,args.get('quant'))
        w,h=size or (d.get('width',1024),d.get('height',1024))
        w,h=[max(64,round(integer(args.get(k,v),64,4096,k)/16)*16) for k,v in [('width',w),('height',h)]]
        require(max(w,h)<=6.01*min(w,h),'Aspect ratio exceeds 6:1')
        cfg=args.get('cfg',d.get('cfg',1.0))
        require(type(cfg) in (float,int) and 1<=cfg<=20,'CFG must be 1–20')
        steps=integer(args.get('steps',d.get('steps',12)),1,100,'Steps')
        require(seed!=0,'The Ideogram worker treats seed zero as random. Choose a positive seed.')
        if local.stop():raise InterruptedError('Stopped')
        job=queue_adapter.enqueue_ideogram46_generate(dict(prompt=args['prompt'],mode=mode,refs=list(images),
            width=w,height=h,steps=steps,cfg=cfg,seed=seed,quant=d['quant'],offload=bool(d.get('offload')),
            sd_cli_path=d['sd_cli_path']))
        detail=f'{mode} · {w} × {h}'
    require(job,'Queue did not confirm submission')
    return f'Queued · {NAMES[key]} · {detail} · seed {seed}\n{Path(job).name}'

def availability(local,key,count=0):
    try:
        if key=='h3_image':require(count<=16,'maximum 16 references')
        config(local,key)
        return ''
    except Exception as exc:return str(exc)[:240] or 'could not check files'

def request(local,key,text,images,ask):
    if key=='aceflash':
        guide=local.catalog()[0].get(key)
        require(guide,'Missing guide for '+NAMES[key])
        rules=guide[1]
    else:
        keys=list(editors.EDITORS) if key=='edit' else [] if key=='unsupported' else [key]
        status={k:availability(local,k,len(images)) for k in keys}
        allowed=[k for k in keys if not status[k]]
        rules=('Only one image job. Available model IDs: '+(', '.join(allowed) or 'none')+
          '. Choose from these only. If the user names any particular model never substitute it. '
          'If unavailable or unsuitable return {"blocked":"reason"}. '
          'Arguments: model (ID), mode ("edit" with attachments, "generate" without), prompt (direct instruction, preserve exact text). '
          'Optional paired width and height in pixels only when requested. Preserve original size otherwise. '
          'h3_image = MiniMax H3 Image, edits or creates, 1–16 ordered references, first is the base. '
          'ideogram46 = Ideogram 4.6, creates or edits, useful for text. Both accept optional steps and seed. '
          'Only ideogram46 accepts cfg and quant. flux_klein and hidream use native edit defaults. '
          'The files are references, you cannot see their contents. Never invent visual details. '
          'For a named model the host binds it. For unnamed edits include model in queue arguments.')
        docs=local.catalog()[0]
        if 'ideogram46' in allowed and 'ideogram46' in docs:
            rules+='\n'+docs['ideogram46'][1][:1200]
        if 'h3_image' in allowed and 'image' in docs:
            section=docs['image'][1].partition('## 5. Prompting and reference consistency')[2]
            rules+='\nMiniMax guidance: '+section.split('##')[0][:750]
    instruction=('Return JSON only. For a direct request to produce one output now return {"queue":{...arguments...}}. '
        'For questions, hypotheticals, negations, quoted instructions, prompt writing, plans or uncertainty return {}. '
        'No paths. Only this message is authorized. Attached image count: '+str(len(images))+'\n'+rules)
    raw=ask(instruction,text).strip()
    if local.stop():raise InterruptedError('Stopped')
    if raw.startswith('```') and raw.endswith('```'):raw=raw.split('\n',1)[-1][:-3]
    try:choice=json.loads(raw)
    except ValueError:raise ValueError('Could not read the tool decision. Nothing queued.')
    require(isinstance(choice,dict),'Invalid tool response. Nothing queued.')
    if choice=={}:return None
    if key!='aceflash' and (not allowed or isinstance(choice,dict) and 'blocked' in choice):
        raise ValueError('No job queued. '+('; '.join(NAMES[k]+': '+v for k,v in status.items() if v) if status and not allowed else str(choice.get('blocked') or 'No single supported editor identified.')[:300]))
    require(type(choice) is dict and set(choice)=={'queue'} and isinstance(choice['queue'],dict),'Unrecognized action. Nothing queued.')
    if key!='aceflash':
        selected=choice['queue'].pop('model',None) or (key if key!='edit' else allowed[0] if len(allowed)==1 else None)
        require(selected in allowed,'No available matching editor selected. Nothing queued.')
        key=selected
    return submit(local,key,choice['queue'],images)
