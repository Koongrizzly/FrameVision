"""Private, local inference session owned by the BloodMotion tool."""
import json, os, re, socket, subprocess, time, urllib.error, urllib.request, uuid
from contextlib import contextmanager, nullcontext
from datetime import datetime
from pathlib import Path
from PySide6 import QtCore as C

ROOT=Path(__file__).resolve().parents[1]
PREF=ROOT/'presets/setsave/bloodmotion_model.json'
LOCK=ROOT/'temp/runtime/gpu_locks/llm.lock'
SERVERLOG=ROOT/'logs/bloodmotion_llama.log'

def read(p):
    try:
        data=json.loads(p.read_text(encoding='utf-8-sig'))
        return data if isinstance(data,dict) else {}
    except (OSError,ValueError):return {}

def resolve(value):
    p=Path(str(value).strip().strip('"'))
    return p if p.is_absolute() else ROOT/p

def first(path):
    return re.sub(r'-\d{5}-of-(\d{5})\.gguf$',r'-00001-of-\1.gguf',str(path),flags=re.I)

def defaults():
    base=read(PREF.with_name('llama_chat_ui.json'))
    cfg=dict(path=base.get('model_path') or '',backend='Magnitude' if base.get('magnitude_enabled') else 'llama.cpp',
             runner=base.get('runner_path') or '',context=base.get('ctx_size') or 16384,
             tokens=base.get('max_tokens') or 4096,folder=base.get('model_root') or 'models')
    cfg.update(read(PREF))
    if cfg['path']:cfg['path']=first(resolve(cfg['path']))
    exe=resolve(cfg['runner'])
    if exe.is_dir() and cfg['runner']:exe=exe/'llama-server.exe'
    candidates=[exe,exe.with_name('llama-server.exe'),ROOT/'presets/bin/llama/llama-server.exe',ROOT/'presets/bin/llama-server.exe']
    cfg['runner']=str(next((x for x in candidates if x.is_file() and 'server' in x.name.lower()),''))
    return cfg

def process_alive(pid):
    """False only for a confirmed exited PID. Unknown status preserves the lock."""
    if type(pid) is not int or not 0<pid<2**32:return None
    if os.name=='nt':
        import ctypes as ct
        from ctypes import wintypes as wt
        kernel=ct.WinDLL('kernel32',use_last_error=True)
        kernel.OpenProcess.argtypes=[wt.DWORD,wt.BOOL,wt.DWORD]
        kernel.OpenProcess.restype=wt.HANDLE
        kernel.WaitForSingleObject.argtypes=[wt.HANDLE,wt.DWORD]
        kernel.WaitForSingleObject.restype=wt.DWORD
        kernel.CloseHandle.argtypes=[wt.HANDLE]
        handle=kernel.OpenProcess(0x00100000,False,pid)
        if not handle:return False if ct.get_last_error()==87 else None
        try:return {0:False,258:True}.get(kernel.WaitForSingleObject(handle,0))
        finally:kernel.CloseHandle(handle)
    try:os.kill(pid,0);return True
    except ProcessLookupError:return False
    except (OSError,OverflowError):return None

def lock_info():
    try:
        raw=LOCK.read_bytes()
    except FileNotFoundError:return None
    try:record=json.loads(raw.decode('utf-8-sig'))
    except (UnicodeError,ValueError):record={}
    if not isinstance(record,dict):record={}
    pid=record.get('pid')
    state=process_alive(pid)
    if state is False and record.get('kind')=='llm':
        # Server locks use real process IDs. Do not remove pending reservations,
        # unreadable records or a replacement written during the check.
        time.sleep(.12)
        try:
            if LOCK.read_bytes()!=raw or process_alive(pid) is not False:
                raise RuntimeError('Model state changed. Retry after startup finishes.')
            backup=ROOT/'logs'/('bloodmotion_expired_'+str(pid)+'_'+uuid.uuid4().hex[:8]+'.json')
            backup.parent.mkdir(parents=True,exist_ok=True)
            backup.write_bytes(raw)
            if LOCK.read_bytes()!=raw:raise RuntimeError('Model lock changed. Please retry.')
            LOCK.unlink()
        except FileNotFoundError:return None
        import logging
        logging.getLogger('fv.bloodmotion').info('Retired stale model lock for exited PID %s. Saved %s',pid,backup)
        return None
    if state is not True:
        raise RuntimeError(f'Cannot verify the FrameVision model lock (PID {pid}). Left unchanged. Run Recover_BloodMotion.cmd.')
    return record

def verify_available():
    record=lock_info()
    if not record:return
    tool='another BloodMotion session' if record.get('bloodmotion_owner') else 'another FrameVision session (check LLM Chat)'
    name=record.get('model') or 'model'
    raise RuntimeError(f'{name} is reserved by {tool}, PID {record["pid"]}. Unload it there. If that window has closed, run presets/extra_env/Recover_BloodMotion.cmd.')

def attach_magnitude(mag,path,notify,check):
    """Match the selected GGUF using the existing adapter's read-only inventory."""
    import logging
    log=logging.getLogger('fv.bloodmotion')
    notify('Checking the existing Magnitude service on port 10100')
    check()
    try:
        api=mag.api_models()
    except Exception as exc:
        raise RuntimeError(f'Port 10100 did not return a valid Magnitude model list ({exc}). Run presets/extra_env/Recover_BloodMotion.cmd to identify the listener.') from exc
    check()
    ids=[row['id'] for row in api if row['id'].startswith('local:')]
    if not ids:raise RuntimeError('No local Magnitude models advertised on port 10100. Run presets/extra_env/Recover_BloodMotion.cmd with FrameVision closed.')
    paths=[str(p) for p in path.parent.glob('*.gguf') if p.is_file()]
    inventory=[];details={}
    def match():
        mapping=mag.match_models(paths,api,inventory,details)
        found={v for k,v in mapping.items() if mag.canonical(k)==mag.canonical(path) and v in ids}
        return next(iter(found)) if len(found)==1 else None
    ident=match()
    if not ident and mag.find_cli():
        probe=mag.Runtime(ROOT,notify)
        probe.cli=mag.find_cli()
        try:
            check()
            try:inventory=probe.cli_json(['models','list'],timeout=20)
            except Exception as e:log.warning('Existing Magnitude inventory: %s',e)
            ident=match()
            if not ident:
                candidates=sorted(ids,key=lambda i:mag.stem_key(path) not in mag.stem_key(i))
                for mid in candidates[:6]:
                    check()
                    try:details[mid]=probe.cli_json(['models','show',mid],timeout=8)
                    except Exception as exc:log.warning('Model details: %s',exc)
                ident=match()
        finally:
            # This probe never starts a server. It owns only its inspection commands.
            probe.stop()
    check()
    if not ident:
        raise RuntimeError(f'Magnitude is running but could not verify {path.name}. No model was switched. Close FrameVision and use presets/extra_env/Recover_BloodMotion.cmd.')
    notify('Connected to existing Magnitude · '+ident+' · Unload disconnects only. Use Recover_BloodMotion.cmd to stop the server.')
    return ident

def running_queue_jobs():
    """Real job records only; progress and other queue sidecars are not jobs."""
    for path in (ROOT/'jobs/running').glob('*.json'):
        if path.name.startswith('_') or path.name.endswith(('.progress.json','.meta.json','.json.progress')):
            continue
        if path.is_file():
            yield path

def owned_queue_reservation(path):
    if not path:
        return False
    p=Path(path).resolve()
    if p.parent != (ROOT/'jobs/running').resolve() or p.suffix.lower()!='.json':
        return False
    record=read(p)
    return (record.get('type')=='bloodmotion_director' and record.get('worker_pid')==os.getpid()
            and str(record.get('status','')).lower()=='running'
            and all(other.resolve()==p for other in running_queue_jobs()))

@contextmanager
def worker_startup_handoff(path):
    """The dispatching worker already performed its between-jobs GPU handoff.

    Magnitude may call the same startup handshake internally. Scope its bypass
    to this verified BloodMotion worker reservation; never change the UI process,
    the real lock claim, or subsequent jobs.
    """
    if not owned_queue_reservation(path):
        raise RuntimeError('BloodMotion queue reservation is missing or not owned by this worker.')
    from helpers import fv_gpu_handoff as handoff
    original=handoff.startup_handoff
    import sys
    aliases=[]
    def reserved(root,*args,**kwargs):
        if Path(root).resolve()!=ROOT.resolve() or not owned_queue_reservation(path):
            raise RuntimeError('BloodMotion lost its exclusive queue reservation.')
        return nullcontext()
    handoff.startup_handoff=reserved
    # Cover adapters that imported the helper by name before this job.
    for name in ('helpers.magnitude_backend','magnitude_backend','fv_gpu_handoff'):
        module=sys.modules.get(name)
        if module is not None and getattr(module,'startup_handoff',None) is original:
            aliases.append(module);module.startup_handoff=reserved
    try:
        yield
    finally:
        handoff.startup_handoff=original
        for module in aliases:
            if getattr(module,'startup_handoff',None) is reserved:module.startup_handoff=original
        # The adapter might have been imported during the scoped reservation.
        for name in ('helpers.magnitude_backend','magnitude_backend','fv_gpu_handoff'):
            module=sys.modules.get(name)
            if module is not None and getattr(module,'startup_handoff',None) is reserved:
                module.startup_handoff=original

class Session:
    def __init__(self,queue_job=None):
        self.queue_job=Path(queue_job).resolve() if queue_job else None
        self.shared=False
        self.runtime=self.proc=None
        self.url=self.ident=self.model=''
        self.owner=uuid.uuid4().hex
        import atexit
        atexit.register(self.stop)
    def alive(self):
        if self.shared:return bool(self.url)
        return bool(self.url and ((self.proc and self.proc.poll() is None) or (self.runtime and self.runtime.alive())))
    def claim(self,pid,path,runner):
        LOCK.parent.mkdir(parents=True,exist_ok=True)
        data=dict(kind='llm',pid=int(pid),model=Path(path).name,model_path=str(path),runner=str(runner),
                  started_at=datetime.now().isoformat(timespec='seconds'),vram_heavy=True,bloodmotion_owner=self.owner,bloodmotion_host_pid=os.getpid())
        with LOCK.open('x',encoding='utf8') as f:json.dump(data,f)
    def release(self):
        lock=read(LOCK)
        if lock.get('bloodmotion_owner')==self.owner:
            LOCK.unlink(missing_ok=True)
    def stop(self):
        if self.shared:
            self.shared=False
            self.url=self.ident=self.model=''
            self.release()
            return
        if self.runtime:
            self.runtime.stop()
            if self.runtime.alive():raise RuntimeError('Magnitude is still stopping.')
            self.runtime=None
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:self.proc.wait(4)
            except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait(4)
        self.proc=None
        self.release()
        self.url=self.ident=self.model=''
    def load(self,cfg,notify,check):
        if self.queue_job:
            with worker_startup_handoff(self.queue_job):
                return self._load(cfg,notify,check)
        return self._load(cfg,notify,check)
    def _load(self,cfg,notify,check):
        if self.alive():return
        self.stop()
        path=resolve(first(cfg['path']))
        if not path.is_file() or path.suffix.lower()!='.gguf':raise ValueError('Choose a local GGUF model first.')
        with path.open('rb') as f:
            if f.read(4)!=b'GGUF':raise ValueError('Invalid GGUF model.')
        shard=re.search(r'-00001-of-(\d{5})\.gguf$',path.name,re.I)
        if shard:
            for i in range(2,int(shard[1])+1):
                file=path.with_name(path.name.replace('-00001-of-',f'-{i:05d}-of-'))
                if not file.is_file():raise ValueError('Missing model shard '+file.name)
        verify_available()
        if self.queue_job:
            if not owned_queue_reservation(self.queue_job):
                raise RuntimeError('BloodMotion does not own the active queue job.')
        elif any(running_queue_jobs()):
            raise RuntimeError('Wait for the running queue job before loading a model.')
        check()
        if cfg['backend']=='Magnitude':
            from helpers import magnitude_backend as mag
            for _ in range(12):
                if not mag.port_open():break
                check();time.sleep(.2)
            if mag.port_open():
                if self.queue_job:
                    raise RuntimeError('Magnitude port 10100 is already in use. Unload the other model/server before retrying this queued job. BloodMotion will not take over a shared server.')
                ident=attach_magnitude(mag,path,notify,check)
                verify_available()
                self.claim(os.getpid(),path,'BloodMotion shared Magnitude client')
                self.shared=True
                self.ident=ident
                self.url=mag.BASE
                self.model=str(path)
                return
            rt=self.runtime=mag.Runtime(ROOT,notify,self.claim,self.release)
            rt.ensure_installed(False);check()
            rt.start(str(path),scan_only=False);check()
            files=[str(p) for p in path.parent.glob('*.gguf') if p.is_file()]
            ids=rt.scan([str(path.parent)],files);check()
            self.ident=next((v for k,v in ids.items() if mag.canonical(k)==mag.canonical(path)),'')
            if not self.ident:raise RuntimeError('Magnitude did not recognize '+path.name)
            rt.load(self.ident,cfg['context']);check()
            self.url=mag.BASE
        else:
            from helpers import fv_gpu_handoff as handoff
            exe=resolve(cfg['runner'])
            if not exe.is_file() or 'server' not in exe.name.lower():raise ValueError('Choose llama-server.exe under Model settings.')
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
            url=f'http://127.0.0.1:{port}'
            args=[str(exe),'-m',str(path),'--host','127.0.0.1','--port',str(port),'-c',str(cfg['context']),'-np','1','--jinja','--alias','bloodmotion']
            notify('Starting llama.cpp')
            with handoff.startup_handoff(ROOT,check),SERVERLOG.open('ab') as out:
                check()
                self.proc=subprocess.Popen(args,cwd=exe.parent,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                self.claim(self.proc.pid,path,exe)
                handoff.ensure_llm_lock(ROOT,self.proc.pid)
            deadline=time.monotonic()+600
            while True:
                check()
                if self.proc.poll() is not None:raise RuntimeError('llama.cpp stopped. See '+str(SERVERLOG))
                if time.monotonic()>deadline:raise TimeoutError('Model load timed out.')
                try:
                    with urllib.request.urlopen(url+'/health',timeout=1) as r:
                        if r.status==200:break
                except OSError:pass
                time.sleep(.25)
            self.url=url;self.ident='bloodmotion'
        self.model=str(path)

    def complete(self,messages,tokens,check):
        payload=dict(model=self.ident,messages=messages,temperature=.55,top_p=.9,max_tokens=tokens,
                     stream=True,stream_options={'include_usage':True})
        if self.shared:
            from helpers import magnitude_backend as mag
            try:
                if not any(x['id']==self.ident for x in mag.api_models()):raise ValueError('Selected model disappeared.')
            except Exception as exc:
                self.stop()
                raise RuntimeError('Shared Magnitude session ended. Click Load again.') from exc
        if self.runtime or self.shared:payload.update(reasoning_effort='none')
        else:
            payload.update(chat_template_kwargs=dict(enable_thinking=False))
            if re.search('qwen[ ._-]*4',self.model,re.I):payload.update(reasoning_effort='off',reasoning_format='deepseek')
        req=urllib.request.Request(self.url+'/v1/chat/completions',data=json.dumps(payload).encode(),
                                   headers={'Content-Type':'application/json','Accept':'text/event-stream'})
        parts=[];usage={}
        try:
            with urllib.request.urlopen(req,timeout=900) as r:
                for line in r:
                    check()
                    text=line.decode('utf8','replace').strip()
                    if not text.startswith('data:'):continue
                    text=text[5:].strip()
                    if text=='[DONE]':break
                    if not text:continue
                    obj=json.loads(text)
                    if obj.get('error'):raise ValueError(str(obj['error'])[:500])
                    usage=obj.get('usage') or usage
                    for choice in obj.get('choices') or []:
                        delta=choice.get('delta') or choice.get('message') or {}
                        if isinstance(delta.get('content'),str):parts.append(delta['content'])
        except urllib.error.HTTPError as e:raise RuntimeError(f'Model HTTP {e.code} '+e.read(500).decode(errors='replace')) from e
        check()
        if not parts:raise ValueError('Model returned no scene. Check the context and output limits.')
        return ''.join(parts),usage.get('completion_tokens')

class Task(C.QThread):
    stage=C.Signal(str)
    def __init__(self,session,cfg,mode,messages,parent):
        super().__init__(parent)
        self.session,self.cfg,self.mode,self.messages=session,cfg,mode,messages
        self.error='';self.result={};self.loading=False
    def check(self):
        if self.isInterruptionRequested():raise InterruptedError('Cancelled.')
    def run(self):
        try:
            if self.mode=='unload':self.session.stop();return
            self.loading=not self.session.alive()
            start=time.monotonic()
            if self.loading:
                self.session.load(self.cfg,self.stage.emit,self.check)
                self.check()
                self.result['load']=time.monotonic()-start
                self.loading=False
            if self.messages:
                self.stage.emit('Writing animation')
                start=time.monotonic()
                text,count=self.session.complete(self.messages,self.cfg['tokens'],self.check)
                self.result.update(content=text,tokens=count,generation=time.monotonic()-start)
        except Exception as e:
            self.error=str(e) or type(e).__name__
            if self.loading:
                try:self.session.stop()
                except Exception as cleanup:self.error+=' / '+str(cleanup)
