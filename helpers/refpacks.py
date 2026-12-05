"""GrizzlyMax native H3 reference packs, v1. No additional model dependencies."""
from pathlib import Path
import json, re, hashlib, os, uuid

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / 'assets' / 'refpacks'
ROLES = {'Character':'characters','Outfit':'outfits','Location':'locations','Item':'items','Motion':'motion','Audio':'audio'}
# Experimental aggregate RefPack limit; individual pack and raw input limits stay unchanged.
LIMITS = {'image':32,'video':3,'audio':3}
FORMAT = 'grizzlymax-h3-refpack-v1'

def header(path):
    # Read only the safetensors header in the GUI; no torch imports.
    with open(path,'rb') as f:
        n = int.from_bytes(f.read(8),'little')
        if not 0 < n <= 16*1024*1024: raise ValueError('Invalid pack header')
        data = json.loads(f.read(n))
    meta = data.get('__metadata__',{})
    if meta.get('format') != FORMAT: raise ValueError(f'Unsupported native RefPack format: {path}')
    entries = json.loads(meta['entries'])
    role = meta['role']
    if role not in ROLES or not entries or len(entries)>9: raise ValueError('Invalid pack entries or role')
    expected = 'video' if role=='Motion' else 'audio' if role=='Audio' else 'image'
    if any(e.get('kind') != expected for e in entries): raise ValueError('Pack role/media mismatch')
    return meta, entries

def expand(paths):
    result=[]
    for p in paths:
        p=Path(p).resolve()
        if p.suffix.lower()=='.json':
            d=json.loads(p.read_text(encoding='utf-8'))
            if d.get('format')!='grizzlymax-h3-bundle-v1': raise ValueError('Not a native RefPack bundle')
            for name in d['packs']:
                child=(p.parent/name).resolve()
                if child.suffix.lower()!='.safetensors': raise ValueError('Nested bundles are not supported')
                result.append(child)
        else: result.append(p)
    if len(result)>15 or len(set(result))!=len(result): raise ValueError('Too many packs or duplicate pack selection')
    return result

def save_bundle(path, paths):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    resolved=expand(paths)
    if not resolved: raise ValueError('Select at least one pack')
    for x in resolved: header(x)
    p.write_text(json.dumps({'format':'grizzlymax-h3-bundle-v1','packs':[os.path.relpath(x,p.parent) for x in resolved]},indent=2),encoding='utf-8')

def plan(paths, prompt, auto_outfit=True, raw=False, raw_images=0, raw_videos=0, raw_audios=0):
    # Native worker inserts packs before ordinary references. All media have independent numbering.
    counts={k:0 for k in LIMITS}; roles={}; mapping=[]; lines=[]; subjects=[]; outfits=[]; definitions=[]
    for p in expand(paths):
        meta, entries=header(p); role=meta['role']; alias='Subject' if role=='Character' else role
        idx=roles.get(alias,0)+1; roles[alias]=idx; markers=[]
        for e in entries:
            kind=e['kind']; counts[kind]+=1
            markers.append(f"<{dict(image='Picture',video='Video',audio='Audio')[kind]} {counts[kind]}>")
        label=f'{alias} {idx}'; mapping.append((p,meta,entries,label,markers))
        joined=', '.join(markers)
        definitions.extend(f'{marker}: {role.lower()} reference {idx}.' for marker in markers)
        if alias=='Subject':
            subjects.append(idx); lines.append(f'<Subject {idx}> is the character shown in {joined}. Preserve identity and facial features.')
        elif alias=='Outfit': outfits.append(markers); lines.append(f'{joined} shows outfit {idx}; use its clothing only.')
        elif alias=='Location': lines.append(f'{joined} shows location {idx}; preserve its environment and layout.')
        elif alias=='Motion': lines.append(f'{joined} is motion reference {idx}; follow its movement, not its identity or outfit.')
        else: lines.append(f'{joined} is {role.lower()} reference {idx}.')
    for k,n in zip(LIMITS,(raw_images,raw_videos,raw_audios)):
        if counts[k]+n>LIMITS[k]: raise ValueError(f'Combined {k} references exceed {LIMITS[k]}: {counts[k]+n} total ({counts[k]} in RefPacks + {n} ordinary references).')
    if not mapping: raise ValueError('Select at least one RefPack')
    if raw:
        compiled=prompt
    else:
        aliases={label.lower(): (f'<{label}>' if label.startswith('Subject ') else ', '.join(markers)) for _,_,_,label,markers in mapping}
        def sub(m):
            key=f'{m.group(1).title()} {int(m.group(2))}'.lower()
            if key not in aliases: raise ValueError(f'Prompt refers to missing {key}')
            return aliases[key]
        # Audio n is also a native marker; leave it for native slot validation below.
        scene=re.sub(r'(?i)<?\b(Subject|Outfit|Location|Item|Motion)\s+(\d+)\b>?',sub,prompt)
        scene=re.sub(r'(?i)<?\b(Audio|Picture|Video)\s+(\d+)\b>?',lambda m:f'<{m.group(1).title()} {int(m.group(2))}>',scene)
        if auto_outfit and len(subjects)==1 and len(outfits)==1:
            lines.append(f'<Subject 1> wears the outfit shown in {", ".join(outfits[0])}.')
        compiled='[REFERENCES]\n'+'\n'.join(definitions)+'\n[SUBJECTS]\n'+'\n'.join(lines)+'\n[SCENE DESCRIPTION]\n'+scene
    # Ordinary videos can introduce audio slots; phase one disallows them alongside packs.
    for tag,num in re.findall(r'(?i)<(Picture|Video|Audio|Subject)\s+(\d+)>',compiled):
        limit={'picture':counts['image']+raw_images,'video':counts['video']+raw_videos,'audio':counts['audio']+raw_audios,'subject':len(subjects)}[tag.lower()]
        if not 1<=int(num)<=limit: raise ValueError(f'Prompt refers to missing <{tag} {num}>')
    return mapping, compiled, counts

def fingerprint(path):
    # Full checkpoint digest, cached per process for repeated comparisons.
    p=Path(path); st=p.stat(); key=(str(p.resolve()),st.st_size,st.st_mtime_ns)
    if key not in _HASHES:
        with p.open('rb') as f: _HASHES[key]=hashlib.file_digest(f,'sha256').hexdigest()
    return _HASHES[key]
_HASHES={}

def load_into(mapping, video_vae, audio_vae, ref_items, ref_blocks, target_frames):
    from safetensors.torch import load_file
    for p,meta,entries,label,markers in mapping:
        vae=audio_vae if meta['role']=='Audio' else video_vae
        if meta['vae_sha256']!=fingerprint(vae): raise ValueError(f'{p.name}: VAE differs from pack creation; recreate with the selected VAE')
        tensors=load_file(str(p),device='cpu')
        for i,e in enumerate(entries):
            kind=e['kind']; z=tensors[f'{i}.latent']; prefix=f'{i}.'
            if kind=='audio':
                ref_items.append({'type':'audio'}); ref_blocks.append({'kind':'audio','ref_audio_t':z.shape[-1],'audio_latent':z})
            else:
                pixels=tensors[prefix+'pixels'].float()
                block={'kind':kind,'latent_h':e['height']//16,'latent_w':e['width']//16,'latent':z}
                item={'type':kind,'data':pixels}
                if kind=='video':
                    if e['frames']>target_frames: raise ValueError(f'{p.name}: motion reference is longer than target; choose a shorter pack')
                    block.update(latent_t=z.shape[2],ref_audio_t=0,audio_latent=None)
                    item['timestamps']=e['timestamps']
                ref_items.append(item); ref_blocks.append(block)
        print(f'[REFPACK] Cache hit: {p.name} | {label} -> {", ".join(markers)}',flush=True)

def create(args):
    import torch, math
    from safetensors.torch import save_file
    from runtime.sample_worker_ref import (load_image, resize, load_audio, encode_audio,
        load_vae, _encode_visual_reference, comfy, CANVAS_MULTIPLE, FPS, _flush_models)
    from runtime.vram_manager import VRAMManager, VRAMManagerConfig
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    role=args.role; kind='video' if role=='Motion' else 'audio' if role=='Audio' else 'image'
    if not 1<=len(args.input)<= (9 if kind=='image' else 1): raise ValueError('Invalid number of inputs')
    manager=VRAMManager(comfy,VRAMManagerConfig(managed_stages=('reference',)),verbose=False)
    manager.install(); manager.set_stage('reference')
    vae=load_vae(Path(args.vae)); entries=[]; tensors={}
    for i,path in enumerate(args.input):
        if kind=='audio':
            audio=load_audio(path)
            if audio['waveform'].shape[-1]>audio['sample_rate']*30: raise ValueError('Audio pack limit is 30 seconds')
            z,_=encode_audio(vae,audio); e={'kind':kind}
        else:
            if kind=='video':
                import av
                with av.open(str(path)) as container:
                    rate=container.streams.video[0].average_rate
                    if rate is None or abs(float(rate)-24)>0.01: raise ValueError('Motion input must be 24 fps; convert first with the existing video tools')
                # Resize frame-by-frame to bound CPU memory even for high-res sources.
                import numpy as np
                from PIL import Image
                frames=[]
                with av.open(str(path)) as container:
                    for frame in container.decode(video=0):
                        im=frame.to_image().convert('RGB'); w,h=im.size
                        scale=min(1,args.edge/min(h,w),1920/max(h,w))
                        tw=max(CANVAS_MULTIPLE,round(w*scale/CANVAS_MULTIPLE)*CANVAS_MULTIPLE); th=max(CANVAS_MULTIPLE,round(h*scale/CANVAS_MULTIPLE)*CANVAS_MULTIPLE)
                        im=im.resize((tw,th),resample=Image.Resampling.LANCZOS)
                        frames.append(torch.from_numpy(np.asarray(im).astype(np.float32)/255.0))
                        if len(frames)>=args.frames: break
                if not frames: raise ValueError('No motion frames decoded')
                pixels=torch.stack(frames); del frames
            else: pixels=load_image(path)
            if kind=='video':
                n=min(len(pixels),args.frames)
                if n<5: raise ValueError('Motion needs at least 5 frames')
                n=5+17*((n-5)//17); pixels=pixels[:n]
            h,w=pixels.shape[1:3]; scale=min(1,args.edge/min(h,w), 1920/max(h,w))
            tw=max(CANVAS_MULTIPLE,round(w*scale/CANVAS_MULTIPLE)*CANVAS_MULTIPLE); th=max(CANVAS_MULTIPLE,round(h*scale/CANVAS_MULTIPLE)*CANVAS_MULTIPLE)
            pixels=resize(pixels,tw,th); z=_encode_visual_reference(vae,pixels,manager,label=f'RefPack {i+1}')
            e={'kind':kind,'height':th,'width':tw}
            if kind=='video':
                ids=list(range(0,len(pixels),FPS//2)); e.update(frames=len(pixels),timestamps=[j/FPS for j in ids]); pixels=pixels[ids]
            tensors[f'{i}.pixels']=pixels.clamp(0,1).float().cpu().contiguous()
        tensors[f'{i}.latent']=z.detach().cpu().contiguous(); entries.append(e)
    dest=Path(args.output); dest.parent.mkdir(parents=True,exist_ok=True)
    temp=dest.with_name(dest.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        save_file(tensors,str(temp),metadata={'format':FORMAT,'role':role,'entries':json.dumps(entries),'vae_sha256':fingerprint(args.vae)})
        os.replace(temp,dest)
    finally: temp.unlink(missing_ok=True)
    print(f'[REFPACK] Saved {dest}',flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--role',choices=ROLES,required=True); p.add_argument('--input',action='append',required=True); p.add_argument('--vae',required=True); p.add_argument('--output',required=True); p.add_argument('--edge',type=int,choices=(384,512,768,1024),default=512); p.add_argument('--frames',type=int,choices=(56,90,124,243),default=90)
    create(p.parse_args())
