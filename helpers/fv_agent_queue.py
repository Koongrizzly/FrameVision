"""FrameVision queue receipts. Never interpret model text as evidence of a job."""
import hashlib, json, os, re, tempfile, time
from pathlib import Path
from helpers.job_helper import agent_staging
from runtime.fv_agent_tasks import require, ordinary

def folder(root,*names,create=False):
    p=Path(root)
    for name in names:
        p=p/name
        if create:p.mkdir(exist_ok=True)
        ordinary(p)
        require(p.is_dir(),"Invalid queue folder")
    return p

STATES=('done','failed','stale','running','pending')
def owner(sid):
    return hashlib.sha256(str(sid).encode()).hexdigest()[:24]

def read_job(path):
    require(ordinary(path).st_size<16*1024*1024,'Invalid queue file size')
    data=json.loads(path.read_text(encoding='utf-8-sig'))
    require(isinstance(data,dict) and data.get('id') and data.get('type'),'Invalid job file')
    return data

def locate(root,name,jid,session):
    for state in STATES:
        try:
            path=folder(root,'jobs',state)/name
            data=read_job(path)
            if data['id']==jid and data.get('agent_session')==session:return state,data
        except (OSError,ValueError,TypeError):continue
    return 'unverified',{}

def receipt(local,sid,calls,submit,progress):
    root=local.root
    base=folder(root,'jobs',create=True)
    pending=folder(root,'jobs','pending',create=True)
    session=owner(sid)
    rows=[]
    released=False
    with tempfile.TemporaryDirectory(dir=base,prefix='.prepare-') as tmp:
        staged=[]
        for i,(key,args,images) in enumerate(calls):
            if local.stop():raise InterruptedError('Stopped before submission')
            progress(f'Checking {i+1}/{len(calls)} · {key}')
            dest=Path(tmp)/str(i)
            token=agent_staging.set(dest)
            try:
                submit(local,key,args,images)
                files=list(dest.glob('*.json'))
                require(len(files)==1,'Adapter did not produce exactly one job')
                path=files[0]
                data=read_job(path)
                require(path.name==f"{data['id']}_{data['type']}.json",'Unexpected job filename')
                if key=='aceflash':
                    opts=data['args']['options']
                    for field,target in [('steps','steps'),('cfg','cfg_scale')]:
                        if field in args:opts[target]=args[field]
                if key=='hidream':
                    from helpers.fv_agent_images import legacy_settings
                    saved=legacy_settings(local,key)
                    options=data['args']['settings']
                    for name in ('steps','guidance_scale','shift','scheduler','timesteps'):
                        if name in saved:options[name]=saved[name]
                    if 'steps' in args:options['steps']=args['steps']
                    if 'cfg' in args:options['guidance_scale']=args['cfg']
                if key=='krea2':
                    params=data['args']
                    for flag,label in [('--cfg-scale','cfg'),('--guidance','guidance')]:
                        if flag in params['cmd']:params[label]=float(params['cmd'][params['cmd'].index(flag)+1])
                if key=='h3_image' and 'steps' not in data['args']:
                    # Display native Tela values from the actual host snapshot.
                    cmd=data['args'].get('cmd',[])
                    if 'helpers.fv_image_editors' in cmd and re.fullmatch('[a-f0-9]{32}',cmd[-1]):
                        snap=json.loads((root/'temp/h3_image_queue'/(cmd[-1]+'.json')).read_text(encoding='utf8'))
                        data['args'].update(steps=snap['steps'],seed=snap['seed'])
                data.update(agent_session=session,agent_tool=key)
                path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
                staged.append((key,path,data['id']))
            except Exception as exc:
                raise ValueError(f'{key} blocked before release. {exc}') from exc
            finally:agent_staging.reset(token)
        require(len({x[2] for x in staged})==len(staged),'Duplicate queue IDs')
        if local.stop():raise InterruptedError('Stopped before submission')
        for key,path,jid in staged:
            if local.stop():
                rows.append('Stopped. Remaining jobs were not sent.')
                break
            try:
                target=pending/path.name
                require(not target.exists(),'Queue filename in use')
                if os.name=='nt':path.rename(target)
                else:os.link(path,target);path.unlink()
                released=True
            except (OSError,ValueError) as exc:
                rows.append(f'{key} · submission stopped · {exc}')
                break
            state,data=locate(root,path.name,jid,session)
            payload=data.get('args',{})
            values=payload.get('options',payload.get('settings',payload))
            meta=''.join(' · '+k+' '+str(values[k]) for k in ('steps','cfg','cfg_scale','guidance','guidance_scale','seed') if k in values)
            rows.append(f'{key} · {jid} · {state}'+meta)
            if not data:
                rows.append('Could not verify the last handoff. Check Queue before retrying.')
                break
    return 'FrameVision queue · submission report\n'+'\n'.join(rows),released

def status_request(text):
    s=text.strip().lower()
    return s in ('/queue','queue','status','queue status','show my jobs','check progress','show results','are they done','are they done?') or bool(re.search(r'\b(job results|queue status|worker status|what.s in (?:the )?queue|jobs? (?:waiting|pending|finished)|is (?:the )?worker|job status|queue progress|show (?:me )?(?:the )?queue|what.s (?:in the queue|queued)|are .*jobs (?:done|running|finished)|check (?:the |my )?(?:jobs|queue|worker)|wachtrij|toon de taken)\b',s))

def status(local,sid):
    root=local.root
    session=owner(sid)
    rows=[]; counts=[]; seen=set()
    for state in STATES:
        try:
            directory=folder(root,'jobs',state)
            paths=list(directory.glob('*.json'))
            counts.append(f'{state} {len(paths)}')
            for path in paths:
                try:
                    data=read_job(path)
                    if data.get('agent_session')!=session or data['id'] in seen:continue
                    seen.add(data['id'])
                    line=f"{data.get('agent_tool','job')} · {data['id']} · {state}"
                    if state=='running' and isinstance(data.get('progress'),(float,int)):line+=f" · progress {data['progress']}"
                    if state=='done':
                        outputs=data.get('files',[])
                        outputs=list(outputs) if isinstance(outputs,list) else []
                        outputs.append(data.get('produced'))
                        valid=[]
                        for value in outputs:
                            if not isinstance(value,str) or not value:continue
                            p=Path(value)
                            if p.is_absolute() and not p.as_posix().startswith('//') and p.is_file() and p.stat().st_size:
                                valid.append(str(p))
                        line+=' · '+(', '.join(dict.fromkeys(valid)) or 'no output file verified')
                    if state=='failed':line+=' · '+str(data.get('error') or 'see worker log')[:200]
                    rows.append((path.stat().st_mtime,line))
                except (ValueError,OSError,TypeError):continue
        except FileNotFoundError:counts.append(f'{state} 0')
        except (ValueError,OSError):counts.append(f'{state} unknown')
    hb=local.path('logs/worker_heartbeat.txt')
    try:beat=f'Last heartbeat {max(0,int(time.time()-hb.stat().st_mtime))} s ago' if hb else 'No heartbeat file found'
    except OSError:beat='Heartbeat unknown'
    paused=local.path('presets/setsave/queue_processing_paused.flag')
    return '\n'.join(['FrameVision queue · file counts across all jobs',' · '.join(counts),beat+(' · processing paused' if paused else ''),
        'This chat · latest 50',*([x[1] for x in sorted(rows,reverse=True)[:50]] or ['No matching job files found.'])])
