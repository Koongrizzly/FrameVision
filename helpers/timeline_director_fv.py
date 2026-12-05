"""FrameVision bridge for GrizzlyMax's Timeline Director (no private queue)."""
from pathlib import Path
from datetime import datetime
import copy, json, os, re, subprocess, time, uuid, hashlib
from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFileDialog, QMessageBox
from helpers.minimax_timeline import TimelineTab

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / 'output' / 'timeline'
PYTHON = ROOT / 'environments' / '.minimax_h3_int4' / 'python.exe'
SETTINGS = ROOT / 'presets' / 'setsave' / 'minimax_h3_gui_last.json'
BRIDGE_SETTINGS = ROOT / 'presets' / 'setsave' / 'timeline_director_fv.json'

def ffmpeg_tool_path(name):
    return ROOT / 'presets' / 'bin' / name

def ffmpeg_tools_ready():
    return all(ffmpeg_tool_path(n).is_file() for n in ('ffmpeg.exe', 'ffprobe.exe'))

RESOLUTIONS = {'576 × 320':(576,320), '736 × 384':(736,384), '832 × 448':(832,448), '960 × 544':(960,544), '1024 × 576':(1024,576), '1152 × 640':(1152,640), '1280 × 720':(1280,704), '1280 × 704':(1280,704), '1344 × 768':(1344,768), '1600 × 896':(1600,896), '1920 × 1088':(1920,1088), '1920 × 1080':(1920,1088)}
WIDE = {'Low — 896 × 384':(896,384), 'Medium — 1344 × 576':(1344,576), 'High — 1792 × 768':(1792,768)}

def read_settings(path):
    try:
        d = json.loads(Path(path).read_text(encoding='utf-8-sig'))
        return d if isinstance(d,dict) else {}
    except (OSError,ValueError):
        return {}

def require_file(path, label):
    p = Path(str(path or ''))
    if not p.is_absolute(): p = ROOT / p
    if not p.is_file(): raise ValueError(f'{label} not found: {p}')
    return str(p.resolve())

def dimensions(s):
    aspect = s.get('aspect','16:9')
    if aspect == '21:9':
        return WIDE[s.get('widescreen_quality','Medium — 1344 × 576')]
    label = str(s.get('resolution','832 × 448')).replace('x','×')
    label = re.sub(r'\s*×\s*',' × ',label)
    if label not in RESOLUTIONS: raise ValueError(f'Unsupported H3 resolution: {label}')
    w,h = RESOLUTIONS[label]
    if aspect == '9:16': return h,w
    if aspect == '1:1': return h,h
    if aspect != '16:9': raise ValueError(f'Unsupported aspect: {aspect}')
    return w,h

def has_dialogue(prompt, subject):
    token = rf'<\s*Subject\s+{subject}\s*>'
    speech = r'(?:says?|speaks?|asks?|answers?|replies?|responds?|shouts?|yells?|whispers?|murmurs?|mumbles?|calls?|screams?|announces?|tells?|sings?)'
    return bool(re.search(rf'{token}[^\n]{{0,90}}\b{speech}\b|{token}\s*[:\-]\s*[\"\'‘’“”]',prompt,re.I))

VRAM_FLAGS = {'vram_residency_engine':'static','vram_runtime_free_gb':0.5,'vram_text_headroom_gb':1.0,'vram_diffusion_headroom_gb':1.0,'vram_offload_chunk_mb':512,'vram_max_resident_weights_gb':0.0,'vram_block_check_interval':1,'vram_async_streams':2,'vram_video_vae_reserve_gb':2.0,'vram_audio_vae_reserve_gb':1.0,'vram_residency_target_free_gb':0.5,'vram_residency_warmup_blocks':2,'vram_residency_refill_interval':1}

def build_job(spec, baseline, project, predecessors, anchor_extractor):
    """Build the same CLI contract as the supplied GrizzlyMax parent."""
    s = copy.deepcopy(baseline)
    s.update(copy.deepcopy(spec.get('settings') or {}))
    s.update({k:v for k,v in (spec.get('timeline_hq_override') or {}).items() if k in ('aspect','resolution','widescreen_quality')})
    idx = int(spec.get('timeline_index',0)); name = str(spec.get('name') or f'Clip {idx+1}')
    prompt = str(spec.get('compiled_prompt') or '').strip()
    if not prompt: raise ValueError(f'{name}: enter a prompt.')
    frames = int(spec.get('frames') or 243)
    if frames < 90 or frames > 2385 or (frames-22)%17: raise ValueError(f'{name}: invalid H3 frame count {frames}.')
    w,h = dimensions(s); steps=int(s.get('steps',15)); seed=int(s.get('seed',-1))
    if not 1<=steps<=100: raise ValueError('Invalid step count.')
    cont = spec.get('generation_mode') == 'continue'
    refs = bool(spec.get('use_reference_images'))
    anchor = bool(spec.get('match_next_first_frame'))
    if refs and (cont or anchor): raise ValueError(f'{name}: Ref2VA cannot be combined with FL2VA continuation or anchor.')
    mode = 2 if refs else 1 if cont or anchor else 0
    manual=''; dep=''; args=[]; reference_paths=[]; voice_paths=[]; voice_subjects=[]; last_frame=''
    if cont:
        if idx==0: raise ValueError('The first clip cannot continue.')
        if idx-1 in predecessors and not spec.get('timeline_single_regeneration'):
            dep=predecessors[idx-1]
        else:
            manual=require_file(spec.get('timeline_previous_output'),'Previous timeline clip')
        for key,flag in [('timeline_previous_trim_in','--continue-trim-in'),('timeline_previous_trim_out','--continue-trim-out')]:
            if spec.get(key) is not None: args += [flag,str(float(spec[key]))]
        if s.get('latent_continuation'):
            args += ['--latent-continuation']
            if s.get('combine_frames_latent'): args += ['--combine-frames-latent']
        if manual and s.get('continue_audio_memory'): args += ['--continue-audio-memory']
    if anchor:
        if not spec.get('timeline_single_regeneration'): raise ValueError('Use Generate Selected for next-frame bridge.')
        p=anchor_extractor(require_file(spec.get('timeline_next_output'),'Next timeline clip'),spec.get('id'),spec.get('timeline_next_trim_in') or 0)
        if not p: raise ValueError('Next-frame extraction failed.')
        last_frame=p; args += ['--last-frame',p]
    if refs:
        entries=[x for x in (spec.get('timeline_reference_images') or spec.get('reference_images') or []) if isinstance(x,dict) and x.get('path')]
        if not entries: raise ValueError(f'{name}: no reference images.')
        if s.get('refmods'): raise ValueError('Clear RefMods in the generation settings before using ordinary Timeline references.')
        args += ['--ref-image-size',str(s.get('ref_size','match'))]
        voices=[]
        for i,x in enumerate(entries,1):
            reference_paths.append(require_file(x['path'],'Reference image')); args += ['--ref-image',reference_paths[-1]]
            if x.get('voice_sample') and has_dialogue(prompt,i): voices.append((i,x['voice_sample']))
        if len(voices)>3: raise ValueError('Maximum three voice references.')
        for i,path in voices:
            voice_paths.append(require_file(path,'Voice reference')); voice_subjects.append(i); args += ['--ref-audio',voice_paths[-1]]
            if i<=9: args += ['--ref-audio-subject',str(i)]
    refmod_test=mode==0 and bool(s.get('t2va_use_refmods'))
    if refmod_test:
        if not s.get('refmods'): raise ValueError('T2VA RefMod mode requires saved RefMods.')
        for p in s['refmods']: args += ['--refmod',require_file(p,'RefMod')]
        if s.get('refmod_qwen_vision'): args += ['--refmod-qwen-vision']
        args += ['--t2va-refmods']
    conditioned=mode==2 or refmod_test
    script='helpers/generate_ref.py' if conditioned else 'helpers/generate.py'
    require_file(ROOT/script,'H3 generation script')
    args=[script,'--width',str(w),'--height',str(h),'--frames',str(frames),'--steps',str(steps),'--cfg',str(s.get('cfg',1.0)),'--shift',str(s.get('shift',12)),'--audio-shift',str(s.get('audio_shift',3)),'--seed',str(seed),'--sampler',str(s.get('sampler','euler')),'--scheduler',str(s.get('scheduler','simple')),'--prompt',prompt]+args
    if frames>719: args+=['--experimental-long-duration']
    if s.get('use_hybrid_model'):
        model=require_file(s.get('hybrid_model'),'Hybrid checkpoint')
        args+=['--ref2va-checkpoint' if conditioned else '--fl2va-checkpoint',model]
    else:
        model=str(s.get('ref2va_model' if conditioned else 'fl2va_model') or '')
        for k,f in [('fl2va_model','--fl2va-checkpoint'),('ref2va_model','--ref2va-checkpoint')]:
            if s.get(k): args += [f,require_file(s[k],k)]
    for k,f in [('text_encoder_model','--text-encoder'),('video_vae_model','--video-vae'),('audio_vae_model','--audio-vae')]:
        if s.get(k): args += [f,require_file(s[k],k)]
    for lora in s.get('loras') or []:
        if lora.get('path') and float(lora.get('strength',0)) != 0:
            args += ['--lora',require_file(lora['path'],'LoRA'),'--lora-strength',str(float(lora['strength']))]
    if s.get('vram_manager_enabled'):
        args += ['--vram-manager-auto' if s.get('vram_manager_auto_bypass') else '--vram-manager']
        for k,v in VRAM_FLAGS.items(): args += ['--'+k.replace('_','-'),str(s.get(k,v))]
        args += ['--vram-residency-fill' if s.get('vram_residency_fill') else '--no-vram-residency-fill']
    for k,f in [('spectrum_enabled','--spectrum'),('sage_attention_enabled','--sage-attention'),('sol_attention_enabled','--sol-attention'),('sla_attention_enabled','--sla-attention'),('extended_logging','--extended-logging'),('tile_debugging','--tile-debugging')]:
        if s.get(k): args += [f]
    tile=int(s.get('vram_video_vae_tile_size',256)); overlap=int(s.get('vram_video_vae_tile_overlap',64))
    if not 0<=overlap<tile: raise ValueError('Invalid video VAE tiling.')
    args += ['--video-vae-tile-size',str(tile),'--video-vae-tile-overlap',str(overlap)]
    jid=uuid.uuid4().hex; folder=Path(project.get('project_folder') or s.get('output_folder') or DEFAULT_OUTPUT_DIR)
    if not folder.is_absolute(): folder=ROOT/folder
    if spec.get('timeline_hq_override'): folder=folder/'hq_restart'
    folder.mkdir(parents=True,exist_ok=True)
    safe=re.sub(r'[^A-Za-z0-9._-]+','_',name).strip('_.') or 'clip'
    output=str(folder/f'timeline_{idx+1:03d}_{safe}_{jid[:10]}.mp4'); args+=['--output',output]
    # Keep a complete immutable snapshot for project information and replay.
    s.update(mode=mode,prompt=prompt,frames=frames,glue_results=False,generation_vsr_enabled=False,lock_source_audio=False,continue_video=manual,continue_last_result=bool(dep),refpacks=[],ref_images=reference_paths,ref_videos=[],ref_audios=voice_paths,ref_audio_subjects=voice_subjects,first='',last=last_frame)
    return dict(id=jid,output=output,args=args,prompt=prompt,seed=seed,steps=steps,frames=frames,resolution=f'{w} × {h}',mode=mode,mode_name=('Timeline T2VA','Timeline FL2VA','Timeline Ref2VA')[mode],model_label=Path(model).name if model else 'Default H3 checkpoint',settings=s,continue_last_result=bool(dep),continue_from_job_id=dep,manual_continue_video=manual,continue_context_frames=int(s.get('continue_context_frames') or 90),continue_audio_memory=bool(dep and s.get('continue_audio_memory')),timeline_project_id=str(project.get('project_id','')),timeline_clip_id=str(spec.get('id','')),timeline_alternate_candidate=bool(spec.get('timeline_alternate_candidate')),timeline_alternate_candidate_id=spec.get('timeline_alternate_candidate_id'),timeline_preserve_trim_on_replacement=bool(spec.get('timeline_preserve_trim_on_replacement')),timeline_hq_override=spec.get('timeline_hq_override'))

class TimelineDirectorPane(QWidget):
    def __init__(self, app_window):
        super().__init__(app_window)
        self.app_window=app_window
        self.setObjectName('tab_timeline_director')
        self._job_cache={}; self._known_jobs={}; self._missing_counts={}; self._syncing=False; self._queue_busy=False
        self.queue_jobs=[]
        layout=QVBoxLayout(self); layout.setContentsMargins(0,0,0,0); layout.setSpacing(2)
        self.status=QLabel('Timeline Director uses FrameVision Queue.')
        self.status.setWordWrap(True)
        self.settings_button=QPushButton('H3 settings…')
        self.settings_button.clicked.connect(self.choose_settings)
        header=QHBoxLayout(); header.setContentsMargins(0,0,0,0)
        header.addWidget(self.settings_button); header.addWidget(self.status,1)
        layout.addLayout(header)
        self.timeline_widget=TimelineTab(self,settings_provider=self.settings_dict,queue_timeline_callback=self._queue_timeline_jobs,queue_vsr_callback=self._enqueue_timeline_vsr,assemble_timeline_callback=self._assemble_timeline_project,preview_result_callback=self._preview_timeline_result,open_output_callback=self._open_timeline_output_folder,frame_values=list(range(90,2386,17)))
        layout.addWidget(self.timeline_widget,1)
        self.timer=QTimer(self); self.timer.setInterval(2000); self.timer.timeout.connect(self.sync); self.timer.start()
        QTimer.singleShot(0,self.sync)

        # Fancy banner: shared working QLabel style and per-tab default palette.
        try:
            from helpers.fancy_banner import install_fancy_banner
        except ModuleNotFoundError:
            from fancy_banner import install_fancy_banner
        install_fancy_banner(self, 'Timeline Director', 'production')
        

    def choose_settings(self):
        if read_settings(BRIDGE_SETTINGS).get('preset'):
            answer=QMessageBox.question(self,'H3 settings','Return to current Generation settings? Choose No to select another preset.')
            if answer==QMessageBox.StandardButton.Yes:
                BRIDGE_SETTINGS.unlink(missing_ok=True); self.status.setText('Using current Generation settings.'); return
        path,_=QFileDialog.getOpenFileName(self,'Select saved MiniMax H3 generation settings',str(SETTINGS.parent),'JSON (*.json)')
        if not path: return
        d=read_settings(path)
        if not d or not {'resolution','steps','sampler'}.issubset(d):
            QMessageBox.warning(self,'Timeline settings','Choose a MiniMax generation settings JSON.'); return
        BRIDGE_SETTINGS.parent.mkdir(parents=True,exist_ok=True)
        BRIDGE_SETTINGS.write_text(json.dumps({'preset':path},indent=2),encoding='utf-8')
        self.status.setText('Using settings: '+Path(path).name+' — use current Generation settings to update existing clips.')

    def settings_dict(self):
        chosen=read_settings(BRIDGE_SETTINGS).get('preset')
        if chosen:
            return read_settings(chosen)
        # Prefer the currently loaded FrameVision H3 generation GUI, without
        # instantiating a second parent or touching its settings.
        for w in self.app_window.findChildren(QWidget):
            if w is self or w is getattr(self,'timeline_widget',None): continue
            if not all(hasattr(w,k) for k in ('fl2va_model','ref2va_model','text_encoder_model','settings_dict')): continue
            try:
                d=w.settings_dict()
                if isinstance(d,dict) and 'resolution' in d: return copy.deepcopy(d)
            except Exception: pass
        return read_settings(SETTINGS)

    def append_log(self, text):
        print('[Timeline Director]',str(text).strip(),flush=True)

    def _ensure_ffmpeg_async(self):
        self.status.setText('Install FFmpeg/FFprobe in presets/bin before using this action.')

    def _queue_timeline_jobs(self,specs):
        if self._queue_busy: return False
        self._queue_busy=True
        count=0
        try:
            require_file(PYTHON,'MiniMax H3 environment')
            baseline=self.settings_dict()
            if not baseline and not all({'resolution','steps','sampler'}.issubset(s.get('settings') or {}) for s in specs if s.get('generation_mode') not in ('source','loaded')):
                raise ValueError('Open MiniMax Generation and save its settings, or choose a saved H3 settings preset first.')
            jobs=[]; predecessors={}
            for spec in sorted(specs,key=lambda s:int(s.get('timeline_index',0))):
                if spec.get('generation_mode') in ('source','loaded'):
                    require_file(spec.get('start_source_video') or spec.get('output'),'Loaded clip'); continue
                job=build_job(spec,baseline,self.timeline_widget.project,predecessors,self._extract_timeline_first_frame)
                predecessors[int(spec.get('timeline_index',0))]=job['id']; jobs.append(job)
            for job in jobs:
                self._enqueue_generation(job)
                self.timeline_widget.mark_queued(job['timeline_clip_id'],job['id'],job['output'],job)
                count+=1
            self.timeline_widget._autosave_project()
            self.status.setText(f'Queued {count} Timeline clip(s).')
            return bool(count)
        except Exception as exc:
            QMessageBox.warning(self,'Timeline Director',f'{count} clip(s) already queued.\n{exc}')
            if count: self.timeline_widget._autosave_project()
            return False
        finally: self._queue_busy=False

    def _enqueue_generation(self,job):
        from helpers.queue_adapter import enqueue_tool_job
        out=Path(job['output']); marker=out.parent/f'.timeline_{job["id"]}.txt'; marker.write_text(job['prompt'],encoding='utf-8')
        args={k:copy.deepcopy(v) for k,v in job.items() if k not in ('id','args','output')}
        args.update(label='Timeline Director: '+job['prompt'].replace('\n',' ')[:80],engine='minimax_h3',cmd=[str(PYTHON)]+job['args'],cwd=str(ROOT),outfile=str(out),out_file=str(out),minimax_source_job_id=job['id'],clean_python_env=True,runner='minimax_h3_exact_command',env={'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8'})
        result=enqueue_tool_job('minimax_h3_generate',str(marker),str(out.parent),args,priority=550)
        if not result: raise RuntimeError('FrameVision did not accept the queue job.')
        self._known_jobs[job['id']]={**job,'state':'pending'}

    def sync(self):
        if self._syncing: return
        self._syncing=True
        try:
            # Queue filenames may change as jobs move between states.  Cache
            # parsed JSON by path+mtime, never rewrite the shared queue files.
            records={}; old=self._job_cache; fresh={}
            for state in ('pending','running','done','failed'):
                folder=ROOT/'jobs'/state
                for p in folder.glob('*.json'):
                    if p.name.startswith('_') or p.name.endswith('.progress.json'): continue
                    try:
                        stamp=p.stat().st_mtime_ns
                        d=old[p][1] if p in old and old[p][0]==stamp else read_settings(p)
                        if not d: continue
                        fresh[p]=(stamp,d)
                        a=d.get('args') or {}
                        jid=str(a.get('timeline_source_job_id') or a.get('minimax_source_job_id') or '')
                        if not jid or not a.get('timeline_project_id'): continue
                        output=d.get('produced') or a.get('outfile') or a.get('out_file') or ''
                        if isinstance(output,list): output=output[0] if output else ''
                        status=str(d.get('status') or '').lower()
                        mapped='finished' if state=='done' else state
                        if status in ('cancelled','canceled'): mapped='cancelled'
                        record={**a,**{k:v for k,v in d.items() if k!='args'},'id':jid,'state':mapped,'output':str(output)}
                        if mapped=='finished' and not Path(str(output)).is_file(): record.update(state='failed',error='Expected output missing')
                        records[jid]=record
                    except (OSError,ValueError,TypeError): continue
            self._job_cache=fresh
            self._known_jobs.update(records)
            # Missing pending/running entries may have been cancelled and deleted.
            # Allow multiple scans for atomic queue-file moves before marking them.
            for jid, record in self._known_jobs.items():
                if jid in records:
                    self._missing_counts.pop(jid,None)
                elif record.get('state') in ('pending','running'):
                    self._missing_counts[jid]=self._missing_counts.get(jid,0)+1
                    if self._missing_counts[jid]>=3:
                        record.update(state='cancelled',error='Queue entry no longer exists')
            self.queue_jobs=list(self._known_jobs.values())
            self.timeline_widget.sync_queue_jobs(self.queue_jobs)
            project=self.timeline_widget.project
            applied=set(project.get('fv_applied_vsr_jobs') or [])
            for jid, record in records.items():
                if record.get('job_type') in ('nvidia_vsr','relayvsr') and record.get('state')=='finished' and record.get('timeline_project_id')==project.get('project_id') and jid not in applied:
                    if self.timeline_widget.vsr_job_completed(record):
                        applied.add(jid)
                        project['fv_applied_vsr_jobs']=sorted(applied)
                        self.timeline_widget._autosave_project()
        except Exception as exc: self.append_log(f'Queue sync: {exc}')
        finally: self._syncing=False

    def _preview_timeline_result(self,output,job_id=None,trim_in=None,trim_out=None,volume_percent=100,speed_multiplier=1.0,soundtrack_preview=None):
        path=Path(str(output or ''))
        if not path.is_file(): return False
        # Use the original soundtrack-aware proxy builder. Force a full
        # interval proxy when trim/speed/gain changes need to be respected.
        data=copy.deepcopy(soundtrack_preview or {})
        changed=bool(trim_in or trim_out is not None or float(volume_percent or 0)!=100 or float(speed_multiplier or 1)!=1)
        if changed:
            duration=self._probe_clip_duration(path) or 0
            data.setdefault('timeline_duration',duration)
            data['force_proxy']=True
        proxy=self._timeline_soundtrack_preview_path(path,trim_in,trim_out,volume_percent,speed_multiplier,data)
        if proxy is None and (changed or data.get('clips') or data.get('volume_sections')):
            self.status.setText('Preview proxy unavailable; showing original clip.')
        self.app_window.video.open(proxy or path)
        if not self.app_window.video.isVisible():
            self.status.setText("Preview loaded into media player; exit fullscreen to view it.")
        return True

    def closeEvent(self,event):
        self.timer.stop(); self.timeline_widget._autosave_timer.stop(); self.timeline_widget._autosave_project()
        super().closeEvent(event)

    def _probe_clip_duration(self, output_path, frames=None):
        """Return finished clip duration in seconds. Prefer media metadata, fall back to frames/24."""
        path = Path(output_path or "")
        if path.is_file():
            # Never use PATH or another bundled copy: this standalone app owns one toolset in presets\bin.
            exe = ffmpeg_tool_path("ffprobe.exe")
            if exe.is_file():
                try:
                    out = subprocess.check_output(
                        [str(exe), "-v", "error", "-show_entries", "format=duration",
                         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                        text=True, stderr=subprocess.DEVNULL, timeout=4.0
                    ).strip()
                    value = float(out)
                    if value > 0:
                        return value
                except Exception:
                    pass
        try:
            f = int(frames or 0)
            if f > 0:
                return f / 24.0
        except Exception:
            pass
        return None


    def _extract_timeline_first_frame(self, video_path, clip_id, trim_in_seconds=0.0):
        video = Path(str(video_path or ""))
        if not video.is_file():
            return ""
        if not ffmpeg_tools_ready():
            self._ensure_ffmpeg_async()
            QMessageBox.information(
                self,
                "Timeline bridge",
                "FFmpeg is not ready yet. Install or repair FFmpeg in presets/bin and try Generate Selected again.",
            )
            return ""
        bridge_dir = ROOT / "jobs" / "timeline_bridge_frames"
        bridge_dir.mkdir(parents=True, exist_ok=True)
        out = bridge_dir / f"{uuid.uuid4().hex}_next_first.png"
        try:
            if out.is_file():
                out.unlink()
        except Exception:
            pass
        try:
            trim_in = max(0.0, float(trim_in_seconds or 0.0))
        except Exception:
            trim_in = 0.0
        cmd = [
            str(ffmpeg_tool_path("ffmpeg.exe")), "-y", "-nostdin", "-loglevel", "error",
            "-i", str(video),
        ]
        # When the destination clip is trimmed, its visible start is no longer
        # source frame 0. Seek to the effective trim-in so bridge replacements
        # target the same first visible frame the timeline/assembler uses.
        if trim_in > 0.0005:
            cmd += ["-ss", f"{trim_in:.6f}"]
        cmd += ["-map", "0:v:0", "-frames:v", "1", str(out)]
        try:
            # This runs on the GUI thread because the queue bridge needs the frame
            # path before it can construct the job. Bound it so a damaged/odd video
            # cannot freeze the application indefinitely.
            cp = subprocess.run(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired:
            QMessageBox.critical(self, "Timeline bridge", "Timed out while extracting the next clip's first frame. The regeneration was not queued.")
            return ""
        except Exception as exc:
            QMessageBox.critical(self, "Timeline bridge", f"Could not extract the next clip's first frame:\n{exc}")
            return ""
        if cp.returncode != 0 or not out.is_file():
            detail = (cp.stderr or cp.stdout or "FFmpeg frame extraction failed.").strip().splitlines()
            QMessageBox.critical(self, "Timeline bridge", detail[-1] if detail else "FFmpeg frame extraction failed.")
            return ""
        return str(out)


    def _timeline_soundtrack_preview_path(self, path: Path, trim_in, trim_out, volume_percent, speed_multiplier, soundtrack_preview):
        """Build/cache a selected-clip preview with the Timeline soundtrack mixed in.

        This lets the soundtrack drive editing decisions without requiring a full
        Timeline assembly after every clip change. The proxy represents only the
        selected clip's visible Timeline interval, with any soundtrack/VO/SFX that
        overlaps that interval positioned at the correct relative time.
        """
        data = soundtrack_preview if isinstance(soundtrack_preview, dict) else {}
        mode = str(data.get("mode") or "mix")
        if mode not in {"mix", "clips_only", "soundtrack_only"}:
            mode = "mix"
        soundtrack_items = [x for x in (data.get("clips") or []) if isinstance(x, dict)]
        raw_volume_sections = [x for x in (data.get("volume_sections") or []) if isinstance(x, dict)]
        if not data.get("force_proxy") and not soundtrack_items and mode != "soundtrack_only" and not raw_volume_sections:
            return None
        if not ffmpeg_tools_ready():
            self._ensure_ffmpeg_async()
            return None

        try:
            clip_start = max(0.0, float(data.get("timeline_start") or 0.0))
            clip_duration = max(0.04, float(data.get("timeline_duration") or 0.0))
            source_duration = float(self._probe_clip_duration(str(path), None) or 0.0)
            source_trim_in = max(0.0, float(trim_in or 0.0))
            if trim_out is None:
                source_trim_out = source_duration if source_duration > 0 else source_trim_in + clip_duration * float(speed_multiplier or 1.0)
            else:
                source_trim_out = max(source_trim_in + 0.001, float(trim_out))
                if source_duration > 0:
                    source_trim_out = min(source_trim_out, source_duration)
            source_used = max(0.001, source_trim_out - source_trim_in)
            speed = max(0.5, min(2.0, float(speed_multiplier or 1.0)))
            clip_duration = max(0.04, source_used / speed)
            clip_end = clip_start + clip_duration
            volume_percent = max(0, min(300, int(round(float(100 if volume_percent is None else volume_percent)))))
            volume_sections = []
            for section in raw_volume_sections:
                try:
                    start = max(0.0, min(clip_duration, float(section.get("start") or 0.0)))
                    end = max(start, min(clip_duration, float(section.get("end") or 0.0)))
                    level = max(0, min(300, int(round(float(section.get("volume_percent", 100))))))
                except Exception:
                    continue
                if end - start > 0.0005:
                    volume_sections.append({"start": start, "end": end, "volume_percent": level})
            volume_sections.sort(key=lambda x: (x["start"], x["end"]))

            overlaps = []
            for item in soundtrack_items:
                audio_path = Path(str(item.get("path") or ""))
                if not audio_path.is_file():
                    continue
                try:
                    track_start = max(0.0, float(item.get("timeline_start") or 0.0))
                    source_track_duration = max(0.0, float(item.get("source_duration") or 0.0))
                    track_trim_in = max(0.0, float(item.get("trim_in") or 0.0))
                    raw_out = item.get("trim_out")
                    track_trim_out = float(raw_out) if raw_out is not None else source_track_duration
                    if source_track_duration > 0:
                        track_trim_out = min(max(track_trim_out, track_trim_in), source_track_duration)
                    natural_duration = max(0.0, track_trim_out - track_trim_in)
                    raw_end = item.get("timeline_end")
                    if raw_end is not None:
                        natural_duration = min(natural_duration, max(0.0, float(raw_end) - track_start))
                    track_end = track_start + natural_duration
                    ov_start = max(clip_start, track_start)
                    ov_end = min(clip_end, track_end)
                    if ov_end - ov_start <= 0.001:
                        continue
                    source_offset = track_trim_in + (ov_start - track_start)
                    used = ov_end - ov_start
                    delay = ov_start - clip_start
                    gain = max(0.0, min(3.0, float(100 if item.get("volume_percent") is None else item.get("volume_percent")) / 100.0))
                    fade_in = max(0.0, float(item.get("fade_in_seconds") or 0.0))
                    fade_out = max(0.0, float(item.get("fade_out_seconds") or 0.0))
                    overlaps.append({
                        "path": str(audio_path), "source_offset": source_offset,
                        "duration": used, "delay": delay, "gain": gain,
                        "track_start": track_start, "track_end": track_end,
                        "overlap_start": ov_start, "overlap_end": ov_end,
                        "fade_in": fade_in, "fade_out": fade_out,
                    })
                except Exception:
                    continue

            if not data.get("force_proxy") and not overlaps and mode != "soundtrack_only" and not volume_sections:
                return None

            stat = path.stat()
            cache_payload = {
                "path": str(path.resolve()), "mtime": stat.st_mtime_ns, "size": stat.st_size,
                "trim_in": source_trim_in, "trim_out": source_trim_out, "volume": volume_percent,
                "speed": speed, "mode": mode, "clip_start": clip_start, "clip_duration": clip_duration,
                "overlaps": overlaps, "volume_sections": volume_sections,
            }
            key = hashlib.sha1(json.dumps(cache_payload, sort_keys=True, default=str).encode("utf-8", "ignore")).hexdigest()[:20]
            cache_dir = ROOT / "jobs" / "timeline_soundtrack_preview"
            cache_dir.mkdir(parents=True, exist_ok=True)
            proxy = cache_dir / f"{path.stem}_soundtrack_{key}.mp4"
            if proxy.is_file() and proxy.stat().st_size > 0:
                return proxy

            ffmpeg = str(ffmpeg_tool_path("ffmpeg.exe"))
            ffprobe = str(ffmpeg_tool_path("ffprobe.exe"))
            def has_audio(media_path):
                try:
                    cp = subprocess.run(
                        [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=index", "-of", "csv=p=0", str(media_path)],
                        capture_output=True, text=True, timeout=5,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
                    )
                    return cp.returncode == 0 and bool((cp.stdout or "").strip())
                except Exception:
                    return False

            args = [ffmpeg, "-y", "-nostdin", "-loglevel", "error"]
            if source_trim_in > 0.001:
                args += ["-ss", f"{source_trim_in:.6f}"]
            args += ["-t", f"{source_used:.6f}", "-i", str(path)]
            for ov in overlaps:
                if ov["source_offset"] > 0.001:
                    args += ["-ss", f"{ov['source_offset']:.6f}"]
                args += ["-t", f"{ov['duration']:.6f}", "-i", ov["path"]]

            filters = [f"[0:v:0]setpts=(PTS-STARTPTS)/{speed:.6f},fps=24,format=yuv420p[vout]"]
            if mode in {"mix", "clips_only"} and has_audio(path):
                gain = max(0.0, min(3.0, volume_percent / 100.0))
                base_audio_filters = [
                    "asetpts=PTS-STARTPTS",
                    f"atempo={speed:.6f}",
                    f"volume={gain:.6f}",
                ]
                for section in volume_sections:
                    section_gain = max(0.0, min(3.0, float(section["volume_percent"]) / 100.0))
                    base_audio_filters.append(
                        f"volume={section_gain:.6f}:enable='between(t,{section['start']:.6f},{section['end']:.6f})'"
                    )
                base_audio_filters += [
                    "aresample=48000",
                    "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo",
                ]
                filters.append("[0:a:0]" + ",".join(base_audio_filters) + "[abase]")
            else:
                filters.append(
                    f"anullsrc=r=48000:cl=stereo,atrim=duration={clip_duration:.6f},asetpts=PTS-STARTPTS[abase]"
                )

            soundtrack_labels = []
            for idx, ov in enumerate(overlaps, start=1):
                label = f"st{idx}"
                chain = (
                    f"[{idx}:a:0]asetpts=PTS-STARTPTS,volume={ov['gain']:.6f},"
                    f"aresample=48000,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
                )
                # Reproduce fades when the selected clip contains the actual start
                # or end of the soundtrack block. Mid-fade slices remain usable but
                # are not artificially restarted from silence.
                if ov["fade_in"] > 0.0005 and abs(ov["overlap_start"] - ov["track_start"]) < 0.002:
                    chain += f",afade=t=in:st=0:d={min(ov['fade_in'], ov['duration']):.6f}"
                if ov["fade_out"] > 0.0005 and abs(ov["overlap_end"] - ov["track_end"]) < 0.002:
                    fade_dur = min(ov["fade_out"], ov["duration"])
                    chain += f",afade=t=out:st={max(0.0, ov['duration'] - fade_dur):.6f}:d={fade_dur:.6f}"
                delay_ms = max(0, int(round(ov["delay"] * 1000.0)))
                chain += f",adelay={delay_ms}|{delay_ms}[{label}]"
                filters.append(chain)
                soundtrack_labels.append(label)

            current = "abase"
            for idx, label in enumerate(soundtrack_labels):
                mixed = f"pmix{idx}"
                filters.append(
                    f"[{current}][{label}]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[{mixed}]"
                )
                current = mixed
            filters.append(f"[{current}]atrim=duration={clip_duration:.6f},asetpts=PTS-STARTPTS[aout]")

            args += [
                "-filter_complex", ";".join(filters),
                "-map", "[vout]", "-map", "[aout]",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(proxy),
            ]
            completed = subprocess.run(
                args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
            )
            if completed.returncode == 0 and proxy.is_file() and proxy.stat().st_size > 0:
                return proxy
        except Exception:
            pass
        return None


    def _open_timeline_output_folder(self, output):
        path = Path(str(output or ""))
        folder = path.parent if path.suffix else path
        if not folder.is_dir():
            QMessageBox.warning(self, "Timeline output", "The output folder is no longer on disk.")
            return False
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder.resolve())))
        return True


    @staticmethod
    def _timeline_safe_name(text):
        value = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "").strip()).strip("_.")
        return value or "minimax_timeline"


    def _assembly_trace(self, message):
        """Best-effort, append-only diagnostic file; independent of queue logging."""
        try:
            from datetime import datetime as _dt
            path = ROOT / "jobs" / "timeline_assembly" / "assembly_diagnostics.log"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8", errors="replace") as handle:
                handle.write(f"[{_dt.now().isoformat(timespec='seconds')}] {message}\n")
                handle.flush()
        except Exception:
            pass


    def _assemble_timeline_project(self, project):
        """Join finished timeline clip outputs into one final MP4 without re-encoding."""
        clips = list((project or {}).get("clips") or [])
        self._assembly_trace(f"BEGIN project={str((project or {}).get('name'))!r} clips={len(clips)}")
        if not clips:
            QMessageBox.warning(self, "Timeline assembly", "The timeline has no clips to assemble.")
            return False
        outputs = []
        resolutions = set()
        jobs_by_id = {str(j.get("id")): j for j in self.queue_jobs if j.get("id")}
        for index, clip in enumerate(clips, 1):
            output = Path(str(clip.get("output") or ""))
            # Assembly means assembly: dependency/status/stale flags belong to
            # generation planning, not file concatenation. If a block has a real
            # video file, use it exactly as it appears in Timeline order.
            if not output.is_file():
                QMessageBox.warning(
                    self,
                    "Timeline assembly",
                    f"Clip {index} has no usable output file:\n\n{output}",
                )
                return False
            self._assembly_trace(f"VALIDATE clip {index}/{len(clips)} {str(output)!r}")
            outputs.append(output)
            job = jobs_by_id.get(str(clip.get("queue_job_id") or ""))
            if job and job.get("resolution"):
                resolutions.add(str(job.get("resolution")))
            elif clip.get("loaded_resolution"):
                resolutions.add(str(clip.get("loaded_resolution")))
        self._assembly_trace("VALIDATE complete; inspecting resolutions")
        normalize_mixed_resolution = False
        target_resolution = None
        if len(resolutions) > 1:
            # Mixed resolutions are a warning, never a hard blocker.  The user
            # remains in control: if they choose Assemble anyway, FFmpeg scales
            # the lower-resolution clips to the largest resolution already in
            # this timeline while leaving every source MP4 untouched.
            parsed_resolutions = []
            for value in sorted(resolutions):
                match = re.search(r"(\d+)\s*[x×]\s*(\d+)", str(value), re.IGNORECASE)
                if match:
                    w, h = int(match.group(1)), int(match.group(2))
                    if w > 0 and h > 0:
                        parsed_resolutions.append((w * h, w, h, str(value)))
            if parsed_resolutions:
                _, target_w, target_h, _ = max(parsed_resolutions, key=lambda item: (item[0], item[1], item[2]))
                target_resolution = (target_w, target_h)

            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("Timeline assembly")
            box.setText("The timeline contains clips with different output resolutions:")
            target_text = (
                f"\n\nThe assembled video will use {target_resolution[0]} × {target_resolution[1]}; "
                "lower-resolution clips will be scaled for the final video."
                if target_resolution else
                "\n\nThe clips will be normalized during assembly."
            )
            box.setInformativeText(
                "\n".join(sorted(resolutions))
                + target_text
                + "\n\nThe original clip files will not be changed."
            )
            assemble_anyway = box.addButton("Assemble anyway", QMessageBox.ButtonRole.AcceptRole)
            box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(assemble_anyway)
            box.exec()
            if box.clickedButton() is not assemble_anyway:
                return False
            normalize_mixed_resolution = True

        if not ffmpeg_tools_ready():
            self._ensure_ffmpeg_async()
            QMessageBox.information(
                self,
                "Timeline assembly",
                "FFmpeg is not ready yet. Install or repair FFmpeg in presets/bin and press Assemble Video again.",
            )
            return False

        self._assembly_trace("FFMPEG availability verified; preparing output")
        # Keep the final assembled video with the Timeline project. Projects made
        # before project-folder support fall back to the normal standalone output.
        project_folder = str((project or {}).get("project_folder") or "").strip()
        out_dir = Path(project_folder) if project_folder else DEFAULT_OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        base = self._timeline_safe_name((project or {}).get("name") or "MiniMax Timeline") + "_assembled"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        final_path = out_dir / f"{base}_{stamp}.mp4"
        suffix = 2
        while final_path.exists():
            final_path = out_dir / f"{base}_{stamp}_{suffix}.mp4"
            suffix += 1

        work_dir = ROOT / "jobs" / "timeline_assembly"
        work_dir.mkdir(parents=True, exist_ok=True)
        concat_path = work_dir / f"concat_{uuid.uuid4().hex}.txt"

        self._assembly_trace(f"OUTPUT path={str(final_path)!r}; begin media inspection")

        def ffconcat_path(path):
            return str(path.resolve()).replace("\\", "/").replace("'", "\\'")

        def _sample_boundary_gray_frames(path, start_seconds, frame_count):
            """Decode up to frame_count tiny grayscale frames at 24 fps."""
            try:
                ffmpeg = ffmpeg_tool_path("ffmpeg.exe")
                start_seconds = max(0.0, float(start_seconds or 0.0))
                frame_count = max(1, int(frame_count or 1))
                cmd = [
                    str(ffmpeg), "-v", "error", "-i", str(path),
                    "-ss", f"{start_seconds:.6f}", "-frames:v", str(frame_count), "-an",
                    "-vf", "fps=24,scale=64:64:flags=area,format=gray",
                    "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
                ]
                cp = subprocess.run(
                    cmd, capture_output=True, timeout=15,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                raw = cp.stdout or b""
                frame_size = 64 * 64
                if cp.returncode != 0 or len(raw) < frame_size:
                    return []
                count = min(frame_count, len(raw) // frame_size)
                return [raw[i * frame_size:(i + 1) * frame_size] for i in range(count)]
            except Exception:
                return []

        def _photometric_frame_mae(a, b):
            """Compare structure while discounting small brightness/contrast shifts.

            Continuation boundaries can be slightly darker/warmer even when they
            represent the same temporal image. Align B's mean/std to A before the
            MAE so overlap detection follows geometry/motion rather than grading.
            """
            if not a or not b or len(a) != len(b):
                return None
            n = float(len(a))
            ma = sum(a) / n
            mb = sum(b) / n
            va = sum((x - ma) * (x - ma) for x in a) / n
            vb = sum((x - mb) * (x - mb) for x in b) / n
            sa = max(1.0, va ** 0.5)
            sb = max(1.0, vb ** 0.5)
            scale = sa / sb
            total = 0.0
            for x, y in zip(a, b):
                corrected = (y - mb) * scale + ma
                total += abs(float(x) - corrected)
            return total / n

        def _detect_continuation_overlap(prev_path, prev_visible_end, cur_path, cur_start):
            """Find a repeated tail window at the start of a continuation.

            Search up to 20 frames. A single similar boundary frame is deliberately
            NOT enough to delete anything; at least 3 consecutive frames must match.
            This prevents the old one-frame rule from skipping a legitimate next
            frame while still removing a real re-rendered overlap when H3 supplies
            one.
            """
            max_frames = 20
            min_overlap = 3
            threshold = 2.75
            prev_visible_end = max(0.0, float(prev_visible_end or 0.0))
            cur_start = max(0.0, float(cur_start or 0.0))
            prev_start = max(0.0, prev_visible_end - max_frames / 24.0)
            prev_frames = _sample_boundary_gray_frames(prev_path, prev_start, max_frames)
            cur_frames = _sample_boundary_gray_frames(cur_path, cur_start, max_frames)
            if len(prev_frames) < min_overlap or len(cur_frames) < min_overlap:
                return 0, None, []

            max_overlap = min(max_frames, len(prev_frames), len(cur_frames))
            candidates = []
            chosen = 0
            chosen_score = None

            # Compare the previous visible suffix against the continuation prefix.
            # Prefer the LONGEST confidently matching overlap, not merely the
            # lowest single-frame score.
            for overlap in range(min_overlap, max_overlap + 1):
                pseq = prev_frames[-overlap:]
                cseq = cur_frames[:overlap]
                scores = []
                for pf, cf in zip(pseq, cseq):
                    score = _photometric_frame_mae(pf, cf)
                    if score is None:
                        scores = []
                        break
                    scores.append(float(score))
                if not scores:
                    continue
                avg = sum(scores) / len(scores)
                peak = max(scores)
                candidates.append((overlap, avg, peak))
                # Require both good average agreement and no catastrophic frame.
                if avg <= threshold and peak <= threshold * 1.8:
                    chosen = overlap
                    chosen_score = avg

            return chosen, chosen_score, candidates

        soundtrack_mode = str((project or {}).get("soundtrack_mode") or "mix")
        if soundtrack_mode not in {"mix", "clips_only", "soundtrack_only"}:
            soundtrack_mode = "mix"

        soundtrack_specs = []
        soundtrack_items = [] if soundtrack_mode == "clips_only" else list((project or {}).get("soundtrack_clips") or [])
        for audio_index, item in enumerate(soundtrack_items, 1):
            if not isinstance(item, dict):
                continue
            audio_path = Path(str(item.get("path") or ""))
            if not audio_path.is_file():
                QMessageBox.warning(
                    self, "Timeline assembly",
                    f"Soundtrack audio {audio_index} has no usable file:\n\n{audio_path}",
                )
                return False
            try:
                source_duration = max(0.0, float(item.get("source_duration") or 0.0))
            except Exception:
                source_duration = 0.0
            if source_duration <= 0.0:
                source_duration = float(self._probe_clip_duration(str(audio_path), None) or 0.0)
            try:
                trim_in = max(0.0, float(item.get("trim_in") or 0.0))
            except Exception:
                trim_in = 0.0
            raw_out = item.get("trim_out")
            try:
                trim_out = float(raw_out) if raw_out is not None else source_duration
            except Exception:
                trim_out = source_duration
            if source_duration > 0.0:
                trim_in = min(trim_in, source_duration)
                trim_out = min(max(trim_out, trim_in), source_duration)
            try:
                timeline_start = max(0.0, float(item.get("timeline_start") or 0.0))
            except Exception:
                timeline_start = 0.0
            used = max(0.0, trim_out - trim_in)
            raw_end = item.get("timeline_end")
            if raw_end is not None:
                try:
                    used = min(used, max(0.0, float(raw_end) - timeline_start))
                except Exception:
                    pass
            if used <= 0.0005:
                continue
            try:
                volume_percent = max(0, min(300, int(round(float(100 if item.get("volume_percent") is None else item.get("volume_percent"))))))
            except Exception:
                volume_percent = 100
            try:
                fade_in_seconds = max(0.0, min(used, float(item.get("fade_in_seconds") or 0.0)))
            except Exception:
                fade_in_seconds = 0.0
            try:
                fade_out_seconds = max(0.0, min(used, float(item.get("fade_out_seconds") or 0.0)))
            except Exception:
                fade_out_seconds = 0.0
            soundtrack_specs.append((item, audio_path, trim_in, used, timeline_start, volume_percent, fade_in_seconds, fade_out_seconds))
        has_soundtrack = bool(soundtrack_specs)
        if soundtrack_mode == "soundtrack_only" and not has_soundtrack:
            QMessageBox.warning(
                self,
                "Timeline assembly",
                "Soundtrack only is selected, but there is no usable soundtrack audio on the timeline."
            )
            return False

        # The timeline trimmer is non-destructive: in/out points live only in
        # project JSON.  Do not rely on concat-demuxer inpoint/outpoint here:
        # those directives are timestamp/keyframe sensitive and can leak source
        # preroll into the assembled result.  When a trim is present we instead
        # open every source as its own input with an exact seek/duration and then
        # concatenate reset-timestamp streams in a filter graph.
        trim_specs = []
        has_trim = False
        has_volume_adjustment = False
        has_volume_sections = False
        has_audio_fade = False
        has_video_edge_fade = False
        has_speed_adjustment = False
        has_transition = False
        has_loaded_media = any(str(c.get("generation_mode") or "") == "loaded" for c in clips)
        boundary_match_info = []
        for clip_index, (clip, path) in enumerate(zip(clips, outputs)):
            try:
                user_trim_in = max(0.0, float(clip.get("trim_in") or 0.0))
            except Exception:
                user_trim_in = 0.0

            # Assembly timing must follow the visible Timeline exactly. Do not
            # silently drop/re-align continuation frames here: hidden overlap
            # removal changes clip duration without changing Timeline geometry,
            # which shifts every later clip against the soundtrack.
            is_continuation = str(clip.get("generation_mode") or "new") == "continue"
            auto_overlap_drop_frames = 0
            trim_in = user_trim_in
            effective_start = trim_in

            raw_out = clip.get("trim_out")
            try:
                trim_out = float(raw_out) if raw_out is not None else None
            except Exception:
                trim_out = None
            source_duration = float(self._probe_clip_duration(str(path), clip.get("frames")) or 0.0)
            if source_duration > 0:
                effective_start = min(effective_start, max(0.0, source_duration - 0.001))
                trim_in = effective_start
                if trim_out is None:
                    trim_out = source_duration
                else:
                    trim_out = min(max(trim_out, effective_start + 0.001), source_duration)
            elif trim_out is None:
                trim_out = effective_start + max(0.001, float(clip.get('frames') or 24) / 24.0)
            effective_duration = max(0.001, float(trim_out) - effective_start)
            trimmed = effective_start > 0.001 or (source_duration > 0 and trim_out < source_duration - 0.02)
            has_trim = has_trim or trimmed
            try:
                volume_percent = max(0, min(300, int(round(float(100 if clip.get("volume_percent") is None else clip.get("volume_percent"))))))
            except Exception:
                volume_percent = 100
            has_volume_adjustment = has_volume_adjustment or volume_percent != 100
            try:
                speed_multiplier = max(0.5, min(2.0, round(float(clip.get("speed_multiplier", 1.0) or 1.0), 2)))
            except Exception:
                speed_multiplier = 1.0
            final_duration = max(0.001, float(effective_duration) / float(speed_multiplier))
            volume_sections = []
            raw_sections = clip.get("volume_sections") if isinstance(clip.get("volume_sections"), list) else []
            for section in raw_sections:
                if not isinstance(section, dict):
                    continue
                try:
                    section_start = max(0.0, min(final_duration, float(section.get("start") or 0.0)))
                    section_end = max(section_start, min(final_duration, float(section.get("end") or 0.0)))
                    section_volume = max(0, min(300, int(round(float(section.get("volume_percent", 100))))))
                except Exception:
                    continue
                if section_end - section_start > 0.0005:
                    volume_sections.append((section_start, section_end, section_volume))
            volume_sections.sort(key=lambda x: (x[0], x[1]))
            has_volume_sections = has_volume_sections or bool(volume_sections)
            try:
                audio_fade_in_seconds = max(0.0, min(final_duration, float(clip.get("audio_fade_in_seconds") or 0.0)))
            except Exception:
                audio_fade_in_seconds = 0.0
            try:
                audio_fade_out_seconds = max(0.0, min(final_duration, float(clip.get("audio_fade_out_seconds") or 0.0)))
            except Exception:
                audio_fade_out_seconds = 0.0
            has_audio_fade = has_audio_fade or audio_fade_in_seconds > 0.0005 or audio_fade_out_seconds > 0.0005
            try:
                video_fade_in_seconds = max(0.0, min(final_duration, float(clip.get("video_fade_in_seconds") or 0.0)))
            except Exception:
                video_fade_in_seconds = 0.0
            try:
                video_fade_out_seconds = max(0.0, min(final_duration, float(clip.get("video_fade_out_seconds") or 0.0)))
            except Exception:
                video_fade_out_seconds = 0.0
            has_video_edge_fade = has_video_edge_fade or video_fade_in_seconds > 0.0005 or video_fade_out_seconds > 0.0005
            has_speed_adjustment = has_speed_adjustment or abs(speed_multiplier - 1.0) > 0.0001
            transition_name = str(clip.get("transition_to_next") or "none").strip().lower()
            has_transition = has_transition or transition_name not in {"", "none"}
            trim_specs.append((clip, path, trim_in, trim_out, effective_duration, volume_percent, speed_multiplier, auto_overlap_drop_frames, audio_fade_in_seconds, audio_fade_out_seconds, video_fade_in_seconds, video_fade_out_seconds, volume_sections))

        # The previous seam-color experiment is intentionally disabled. Testing
        # showed that correcting RGB/luma did not remove the perceptual join. Keep
        # assembly visually faithful to the generated clips while boundary-frame
        # matching above decides whether frame 0 should actually be removed.
        seam_color_corrections = {}
        has_seam_color_match = False

        self._assembly_trace("MEDIA inspection complete; preparing FFmpeg inputs and filters")
        # The concat recipe remains useful for the unchanged fast stream-copy path.
        concat_lines = [f"file '{ffconcat_path(path)}'\n" for path in outputs]
        concat_path.write_text("".join(concat_lines), encoding="utf-8")

        has_auto_overlap_trim = False
        if has_trim or normalize_mixed_resolution or has_volume_adjustment or has_volume_sections or has_audio_fade or has_video_edge_fade or has_speed_adjustment or has_transition or has_soundtrack or has_loaded_media or has_seam_color_match:
            # Re-encode when Timeline editing requires it, or whenever a ready-made
            # external clip is present. Imported media may use different codecs,
            # frame rates or audio formats, so normalize it to the same 24-fps /
            # stereo assembly pipeline instead of trusting concat stream-copy.
            # Each clip
            # is an independent input so trim-in is exact and cannot be defeated by
            # concat-demuxer timestamps/keyframes.  Sources remain untouched.
            args = ["-y"]
            input_meta = []

            def _input_has_audio(path):
                try:
                    exe = ffmpeg_tool_path("ffprobe.exe")
                    out = subprocess.check_output(
                        [str(exe), "-v", "error", "-select_streams", "a:0",
                         "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
                        text=True, stderr=subprocess.DEVNULL, timeout=4.0,
                    ).strip()
                    return bool(out)
                except Exception:
                    return False

            for _clip, path, trim_in, trim_out, effective_duration, volume_percent, speed_multiplier, auto_overlap_drop_frames, audio_fade_in_seconds, audio_fade_out_seconds, video_fade_in_seconds, video_fade_out_seconds, volume_sections in trim_specs:
                self._assembly_trace(f"FFMPEG input {len(input_meta)+1}/{len(trim_specs)}: {str(path)!r} duration={effective_duration:.3f} trim={trim_in:.3f}-{trim_out:.3f}")
                # Input-side seek is used for ordinary user trims. When automatic
                # overlap matching finds a repeated continuation prefix, start at
                # source time zero and decode that extra overlap because it is
                # removed exactly in the filter graph below.
                if trim_in > 0.001:
                    args += ["-ss", f"{trim_in:.6f}"]
                read_duration = effective_duration
                args += ["-t", f"{read_duration:.6f}", "-i", str(path)]
                input_meta.append((len(input_meta), path, effective_duration, _input_has_audio(path), volume_percent, speed_multiplier, auto_overlap_drop_frames, audio_fade_in_seconds, audio_fade_out_seconds, video_fade_in_seconds, video_fade_out_seconds, volume_sections))

            filter_parts = []
            synthetic_audio_inputs = []
            video_labels = []
            audio_labels = []
            final_durations = []

            # Normalize each clip into an independent, zero-based 24-fps video
            # stream and 48-kHz stereo audio stream. xfade is strict about frame
            # rate/timebase/geometry compatibility, so normalizing here keeps the
            # transition path deterministic while leaving source MP4s untouched.
            for i, path, effective_duration, has_audio, volume_percent, speed_multiplier, auto_overlap_drop_frames, audio_fade_in_seconds, audio_fade_out_seconds, video_fade_in_seconds, video_fade_out_seconds, volume_sections in input_meta:
                final_duration = max(0.001, float(effective_duration) / float(speed_multiplier))
                final_durations.append(final_duration)
                vlabel = f"v{i}"
                # Remove exactly the repeated prefix detected by the overlap
                # search. If no multi-frame overlap was proven, preserve frame 0.
                vprefix = f"[{i}:v:0]"
                # Enforce the Timeline's visible source duration again in the
                # filter graph. Input-side -ss/-t is useful for efficiency, but
                # this trim is the authoritative boundary for final assembly.
                vchain = (
                    vprefix
                    + f"trim=start=0:duration={effective_duration:.6f},"
                    + f"setpts=(PTS-STARTPTS)/{speed_multiplier:.3f},fps=24,settb=AVTB"
                )
                if normalize_mixed_resolution and target_resolution:
                    tw, th = target_resolution
                    vchain += (
                        f",scale={tw}:{th}:force_original_aspect_ratio=decrease"
                        f",pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2"
                    )
                # Normalize square pixels for every input after any scale/pad.
                # FFmpeg concat/xfade requires identical SAR, not just dimensions.
                vchain += ",setsar=1,format=yuv420p"
                correction = seam_color_corrections.get(i)
                if correction:
                    base_label = f"vbase{i}"
                    orig_label = f"vorig{i}"
                    corr_src_label = f"vcsrc{i}"
                    corr_label = f"vcorr{i}"
                    filter_parts.append(vchain + f"[{base_label}]")
                    filter_parts.append(f"[{base_label}]split=2[{orig_label}][{corr_src_label}]")
                    filter_parts.append(
                        f"[{corr_src_label}]"
                        f"colorchannelmixer=rr={correction['r']:.6f}:gg={correction['g']:.6f}:bb={correction['b']:.6f},"
                        f"eq=contrast={correction['contrast']:.6f}:brightness={correction['brightness']:.6f}"
                        f"[{corr_label}]"
                    )
                    fade_seconds = max(0.05, min(final_duration, float(correction.get('fade_seconds') or 0.75)))
                    filter_parts.append(
                        f"[{corr_label}][{orig_label}]"
                        f"blend=all_expr='if(lt(T,{fade_seconds:.6f}),"
                        f"A*(1-T/{fade_seconds:.6f})+B*(T/{fade_seconds:.6f}),B)':shortest=1"
                        f"[{vlabel}]"
                    )
                    # Edge fades are applied after color matching so black remains
                    # neutral and is never tinted by an RGB correction.
                    if video_fade_in_seconds > 0.0005 or video_fade_out_seconds > 0.0005:
                        faded_label = f"vfaded{i}"
                        fade_chain = f"[{vlabel}]"
                        if video_fade_in_seconds > 0.0005:
                            fade_chain += f"fade=t=in:st=0:d={video_fade_in_seconds:.6f}:color=black"
                        if video_fade_out_seconds > 0.0005:
                            if not fade_chain.endswith(']'):
                                fade_chain += ','
                            fade_out_start = max(0.0, final_duration - video_fade_out_seconds)
                            fade_chain += f"fade=t=out:st={fade_out_start:.6f}:d={video_fade_out_seconds:.6f}:color=black"
                        filter_parts.append(fade_chain + f"[{faded_label}]")
                        vlabel = faded_label
                else:
                    if video_fade_in_seconds > 0.0005:
                        vchain += f",fade=t=in:st=0:d={video_fade_in_seconds:.6f}:color=black"
                    if video_fade_out_seconds > 0.0005:
                        fade_out_start = max(0.0, final_duration - video_fade_out_seconds)
                        vchain += f",fade=t=out:st={fade_out_start:.6f}:d={video_fade_out_seconds:.6f}:color=black"
                    filter_parts.append(vchain + f"[{vlabel}]")
                video_labels.append(vlabel)

                if has_audio:
                    alabel = f"a{i}"
                    gain = max(0.0, min(3.0, float(volume_percent) / 100.0))
                    aprefix = f"[{i}:a:0]"
                    audio_filters = [
                        f"atrim=start=0:duration={effective_duration:.6f}",
                        f"asetpts=PTS-STARTPTS",
                        f"atempo={speed_multiplier:.3f}",
                        f"volume={gain:.3f}",
                    ]
                    # Per-range volume is relative to the clip's normal volume and
                    # is evaluated after speed, so the entered times match what the
                    # user sees/hears on the Timeline. 0% cleanly mutes only that
                    # range without changing audio duration or lip-sync.
                    for section_start, section_end, section_volume in volume_sections:
                        section_gain = max(0.0, min(3.0, float(section_volume) / 100.0))
                        audio_filters.append(
                            f"volume={section_gain:.6f}:enable='between(t,{section_start:.6f},{section_end:.6f})'"
                        )
                    # Fade is intentionally applied AFTER the clip gain. So a clip
                    # set to 75% fades from silence up to exactly 75%, never back
                    # to 100%.
                    if audio_fade_in_seconds > 0.0005:
                        audio_filters.append(f"afade=t=in:st=0:d={audio_fade_in_seconds:.6f}")
                    if audio_fade_out_seconds > 0.0005:
                        fade_out_start = max(0.0, final_duration - audio_fade_out_seconds)
                        audio_filters.append(f"afade=t=out:st={fade_out_start:.6f}:d={audio_fade_out_seconds:.6f}")
                    # A source audio stream can be a few milliseconds (or more)
                    # shorter than its video stream because of AAC packetisation,
                    # encoder delay/padding, imported media, etc. If we concatenate
                    # those naturally-short audio streams as-is, every tiny
                    # difference accumulates and later clips start progressively
                    # earlier than their video. That shows up as lip-sync drift near
                    # the end of a long Timeline even though each source MP4 is in
                    # sync when played by itself.
                    #
                    # Force every clip's processed audio segment to the exact same
                    # effective Timeline duration as its processed video segment.
                    # apad only contributes silence when the decoded audio is short;
                    # atrim also caps audio that is longer. Reset PTS once more after
                    # that normalization so concat/acrossfade always receives a
                    # zero-based, duration-locked stream.
                    audio_filters.extend([
                        "aresample=48000",
                        "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo",
                        "apad",
                        f"atrim=duration={final_duration:.6f}",
                        "asetpts=PTS-STARTPTS",
                    ])
                    filter_parts.append(aprefix + ",".join(audio_filters) + f"[{alabel}]")
                    audio_labels.append(alabel)
                else:
                    synthetic_audio_inputs.append((i, final_duration))
                    audio_labels.append(None)

            # Append silent audio inputs only for source clips without an audio
            # stream. This keeps video/audio chain lengths identical.
            next_input = len(input_meta)
            for clip_i, duration in synthetic_audio_inputs:
                args += ["-f", "lavfi", "-t", f"{duration:.6f}", "-i", "anullsrc=r=48000:cl=stereo"]
                alabel = f"a{clip_i}"
                filter_parts.append(
                    f"[{next_input}:a:0]asetpts=PTS-STARTPTS,"
                    f"aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[{alabel}]"
                )
                audio_labels[clip_i] = alabel
                next_input += 1

            # Soundtrack inputs are independent audio-only sources. They are
            # trimmed non-destructively, normalized to stereo/48 kHz, delayed to
            # their exact timeline start position, then mixed over the assembled
            # clip audio after all clip-to-clip transitions are resolved.
            soundtrack_labels = []
            for sidx, (_item, audio_path, trim_in, used_duration, timeline_start, volume_percent, fade_in_seconds, fade_out_seconds) in enumerate(soundtrack_specs):
                if trim_in > 0.001:
                    args += ["-ss", f"{trim_in:.6f}"]
                args += ["-t", f"{used_duration:.6f}", "-i", str(audio_path)]
                input_index = next_input
                next_input += 1
                label = f"st{sidx}"
                gain = max(0.0, min(3.0, float(volume_percent) / 100.0))
                delay_ms = max(0, int(round(float(timeline_start) * 1000.0)))
                audio_filters = [
                    "asetpts=PTS-STARTPTS",
                    f"volume={gain:.3f}",
                    "aresample=48000",
                    "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo",
                ]
                if fade_in_seconds > 0.0005:
                    audio_filters.append(f"afade=t=in:st=0:d={fade_in_seconds:.6f}")
                if fade_out_seconds > 0.0005:
                    fade_out_start = max(0.0, used_duration - fade_out_seconds)
                    audio_filters.append(f"afade=t=out:st={fade_out_start:.6f}:d={fade_out_seconds:.6f}")
                audio_filters.append(f"adelay={delay_ms}|{delay_ms}")
                filter_parts.append(f"[{input_index}:a:0]" + ",".join(audio_filters) + f"[{label}]")
                soundtrack_labels.append(label)

            allowed_transitions = {
                "fade", "dissolve", "wipeleft", "wiperight", "wipeup", "wipedown",
                "slideleft", "slideright", "slideup", "slidedown",
                "smoothleft", "smoothright", "smoothup", "smoothdown",
                "circleopen", "circleclose", "pixelize", "radial", "zoomin",
            }

            # Build the timeline from left to right. A transition is stored on the
            # outgoing edge of clip i, so it overlaps clip i with clip i+1 and
            # shortens total timeline duration by exactly that overlap.
            current_v = video_labels[0]
            current_a = audio_labels[0]
            current_duration = final_durations[0]
            for i in range(1, len(input_meta)):
                edge_clip = trim_specs[i - 1][0]
                transition = str(edge_clip.get("transition_to_next") or "none").strip().lower()
                requested = float(edge_clip.get("transition_duration", 0.5) or 0.5)
                requested = max(0.1, min(3.0, round(requested, 1)))
                # xfade must leave at least one frame of valid material on both
                # sides. Clamp pathological saved values instead of failing the
                # entire assembly job.
                max_overlap = max(0.0, min(current_duration, final_durations[i]) - (1.0 / 24.0))
                duration = min(requested, max_overlap) if transition in allowed_transitions else 0.0

                next_v = video_labels[i]
                next_a = audio_labels[i]
                if duration > 0.0005:
                    offset = max(0.0, current_duration - duration)
                    out_v = f"vx{i}"
                    filter_parts.append(
                        f"[{current_v}][{next_v}]xfade=transition={transition}:"
                        f"duration={duration:.6f}:offset={offset:.6f}[{out_v}]"
                    )

                    audio_mode = str(edge_clip.get("transition_audio_mode") or "crossfade").strip().lower()
                    out_a = f"ax{i}"
                    if audio_mode == "hard_cut":
                        # Visual overlap still reduces timeline length. A hard audio
                        # cut therefore drops the overlapped tail of the outgoing
                        # audio and starts the next clip's audio at the cut point.
                        cut_a = f"acut{i}"
                        filter_parts.append(
                            f"[{current_a}]atrim=start=0:end={offset:.6f},asetpts=PTS-STARTPTS[{cut_a}]"
                        )
                        filter_parts.append(f"[{cut_a}][{next_a}]concat=n=2:v=0:a=1[{out_a}]")
                    else:
                        # 'fade_out_in' deliberately uses a steeper exponential
                        # curve, producing a deeper dip around the seam than the
                        # normal linear crossfade while preserving sync/duration.
                        curve = "exp" if audio_mode == "fade_out_in" else "tri"
                        filter_parts.append(
                            f"[{current_a}][{next_a}]acrossfade=d={duration:.6f}:c1={curve}:c2={curve}[{out_a}]"
                        )
                    current_v, current_a = out_v, out_a
                    current_duration = current_duration + final_durations[i] - duration
                else:
                    out_v = f"vc{i}"
                    out_a = f"ac{i}"
                    filter_parts.append(f"[{current_v}][{next_v}]concat=n=2:v=1:a=0[{out_v}]")
                    filter_parts.append(f"[{current_a}][{next_a}]concat=n=2:v=0:a=1[{out_a}]")
                    current_v, current_a = out_v, out_a
                    current_duration += final_durations[i]

            if soundtrack_mode == "mix":
                for sidx, soundtrack_label in enumerate(soundtrack_labels):
                    mixed = f"amix{sidx}"
                    filter_parts.append(
                        f"[{current_a}][{soundtrack_label}]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[{mixed}]"
                    )
                    current_a = mixed
            elif soundtrack_mode == "soundtrack_only":
                if len(soundtrack_labels) == 1:
                    soundtrack_mix = soundtrack_labels[0]
                else:
                    soundtrack_mix = "soundtrack_mix"
                    joined = "".join(f"[{label}]" for label in soundtrack_labels)
                    filter_parts.append(
                        f"{joined}amix=inputs={len(soundtrack_labels)}:duration=longest:dropout_transition=0:normalize=0[{soundtrack_mix}]"
                    )
                soundtrack_only = "soundtrack_only_out"
                # Keep final audio exactly as long as the assembled video, including
                # silence before/after positioned soundtrack clips.
                filter_parts.append(
                    f"[{soundtrack_mix}]apad=pad_dur={current_duration:.6f},atrim=duration={current_duration:.6f},"
                    f"asetpts=PTS-STARTPTS[{soundtrack_only}]"
                )
                current_a = soundtrack_only

            filter_parts.append(f"[{current_v}]setpts=PTS-STARTPTS[vout]")
            filter_parts.append(f"[{current_a}]asetpts=PTS-STARTPTS[aout]")
            # Windows CreateProcess has a finite command-line length (~32K UTF-16
            # characters).  Long timelines generate huge filter graphs; pass the
            # graph through a file so adding clips cannot prevent FFmpeg starting.
            # FFmpeg 9+ reads an option value from a file via -/filter_complex;
            # the legacy -filter_complex_script option was removed.
            filter_script_path = work_dir / f"filters_{uuid.uuid4().hex}.txt"
            try:
                filter_script_path.write_text(";".join(filter_parts), encoding="utf-8")
            except OSError as exc:
                QMessageBox.warning(self, "Timeline assembly", f"Could not save the FFmpeg filter script:\n{exc}")
                return False
            args += [
                "-/filter_complex", str(filter_script_path),
                "-map", "[vout]", "-map", "[aout]",
                "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart",
                str(final_path),
            ]
        else:
            args = [
                "-y", "-f", "concat", "-safe", "0", "-i", str(concat_path),
                "-map", "0:v:0", "-map", "0:a?", "-c", "copy",
                "-fflags", "+genpts", "-avoid_negative_ts", "make_zero",
                str(final_path),
            ]

        self._assembly_trace(f"COMMAND READY input_count={len(outputs)} args_count={len(args)} chars={sum(len(str(v)) for v in args)}")
        # Assembly is a first-class queue job.  This gives it the same persistent
        # Pending/Running/Finished lifecycle, cancellation controls and finished-
        # result autoplay behavior as normal MiniMax renders.
        active_assembly = next((
            j for j in self.queue_jobs
            if j.get("job_type") == "timeline_assembly"
            and j.get("state") in ("pending", "running")
            and str(j.get("timeline_project_id") or "") == str((project or {}).get("project_id") or (project or {}).get("id") or (project or {}).get("project_folder") or "")
        ), None)
        if active_assembly is not None:
            try:
                if concat_path.is_file():
                    concat_path.unlink()
            except Exception:
                pass
            QMessageBox.information(self, "Timeline assembly", "This timeline already has an assembly job in the queue.")
            return False

        project_key = str((project or {}).get("project_id") or (project or {}).get("id") or (project or {}).get("project_folder") or "")
        if target_resolution:
            queue_resolution = f"{target_resolution[0]} × {target_resolution[1]}"
        elif len(resolutions) == 1:
            queue_resolution = next(iter(resolutions))
        else:
            queue_resolution = "Timeline"
        job = {
            "id": uuid.uuid4().hex,
            "job_number": None,
            "job_type": "timeline_assembly",
            "timeline_project_id": project_key,
            "state": "pending",
            "created_at": time.time(),
            "started_at": None,
            "finished_at": None,
            "elapsed": 0,
            "mode": -1,
            "mode_name": "Timeline assembly",
            "model_label": "Timeline assembly",
            "output": str(final_path),
            "seed": "—",
            "actual_seed": None,
            "resolution": queue_resolution,
            "frames": None,
            "steps": None,
            "prompt": f"Assemble {len(outputs)} timeline clips",
            "args": list(args),
            "queue_program": str(ffmpeg_tool_path("ffmpeg.exe")),
            "progress": None,
            "phase": "Waiting to assemble",
            "error": "",
            "cancel_reason": "",
            "settings": {},
            "log_tail": "",
            "continue_last_result": False,
            "continue_from_job_id": None,
            "continue_from_job_number": None,
            "manual_continue_video": "",
            "glue_results": False,
            "timeline_assembly_concat": str(concat_path),
            "timeline_assembly_filter_script": str(filter_script_path) if "filter_script_path" in locals() else "",
            "timeline_soundtrack_mode": soundtrack_mode,
            "timeline_assembly_clip_count": len(outputs),
            "timeline_assembly_soundtrack_count": len(soundtrack_specs),
            "timeline_assembly_seam_color_matches": 0,
            "timeline_assembly_boundary_matches": [],
            "timeline_assembly_auto_overlap_boundaries": 0,
            "timeline_assembly_auto_overlap_frames": 0,
            "timeline_assembly_soundtrack": copy.deepcopy(list((project or {}).get("soundtrack_clips") or [])),
        }
        from helpers.queue_adapter import enqueue_tool_job
        marker = work_dir / f"assembly_{job['id']}.txt"
        marker.write_text(job['prompt'], encoding='utf-8')
        payload = {k:copy.deepcopy(v) for k,v in job.items() if k not in ('id','args','output')}
        payload.update(label='Timeline assembly: '+str(project.get('name') or ''), engine='timeline_assembly', cmd=[job['queue_program']]+job['args'], cwd=str(ROOT), outfile=str(final_path), out_file=str(final_path), timeline_source_job_id=job['id'])
        result=enqueue_tool_job('tools_ffmpeg',str(marker),str(final_path.parent),payload,priority=550)
        if not result: raise RuntimeError('FrameVision did not accept the assembly job.')
        self._known_jobs[job['id']]=job
        self.queue_jobs=list(self._known_jobs.values())
        self.timeline_widget.mark_assembly_queued(str(final_path),job['id'])
        self.timeline_widget._autosave_project()
        self.status.setText('Timeline assembly added to queue')
        return True


    def _enqueue_timeline_vsr(self, spec):
        """Use existing installed standalone-compatible VSR runners, not a second queue."""
        try:
            from helpers.queue_adapter import enqueue_tool_job
            engine=str(spec.get('engine') or 'nvidia_vsr')
            if engine not in ('nvidia_vsr','relayvsr'): raise ValueError('Unknown VSR engine.')
            source=require_file(spec.get('source'),'Source video'); scale=int(spec['scale'])
            if scale not in ((1,2,3,4) if engine=='relayvsr' else (1,2,3)): raise ValueError('Invalid upscale factor.')
            runner=require_file(ROOT/'runtime'/engine/'runner.py','VSR runner')
            py=require_file(PYTHON,'MiniMax Python')
            ffmpeg=require_file(ffmpeg_tool_path('ffmpeg.exe'),'FFmpeg'); ffprobe=require_file(ffmpeg_tool_path('ffprobe.exe'),'FFprobe')
            jid=uuid.uuid4().hex; out=ROOT/'output'/engine/f'{Path(source).stem}_vsr_x{scale}_{jid[:8]}.mp4'; out.parent.mkdir(parents=True,exist_ok=True)
            cmd=[py,'-u',runner,'--input',source,'--output',str(out),'--scale',str(scale),'--ffmpeg',ffmpeg,'--ffprobe',ffprobe]
            strength=0.75
            if engine=='relayvsr':
                config=ROOT/'presets'/'setsave'/'relayvsr.json'; data=read_settings(config); command=data.get('command') or []
                if not isinstance(command,list) or not all(any(token in str(x) for x in command) for token in ('{input}','{output}','{scale}')): raise ValueError('RelayVSR config is missing or invalid; repair the installation first.')
                require_file(ROOT/'environments'/'relayvsr'/'Scripts'/'python.exe','RelayVSR Python')
                require_file(ROOT/'models'/'relayvsr'/'native'/'diffusion_models'/'relayvsr_x4_int8_convrot.safetensors','RelayVSR checkpoint')
                require_file(ROOT/'models'/'relayvsr'/'native'/'vae'/'relayvsr_flash_vae_x4_fp32.safetensors','RelayVSR VAE')
                cmd+=['--config',str(config)]
            else:
                require_file(ROOT/'environments'/'maxine_vfx'/'Scripts'/'python.exe','NVIDIA VSR environment')
                require_file(ROOT/'models'/'nvidia_vsr'/'nvidia-vfx-python-samples'/'video_super_resolution.py','NVIDIA VSR backend')
                cfg=read_settings(ROOT/'presets'/'setsave'/'maxine_vsr.json'); strength=float(cfg.get('strength',0.75)); strength=strength if strength in (0.5,0.75,1.0) else 0.75
                cmd+=['--quality','ULTRA','--strength',str(strength)]
                if cfg.get('unblur_enabled') is True: cmd+=['--cleanup','DEBLUR_ULTRA','--cleanup-strength','0.5']
            payload=dict(engine=engine,job_type=engine,cmd=cmd,cwd=str(ROOT),outfile=str(out),out_file=str(out),label=f'Timeline {engine} x{scale}: {Path(source).name}',timeline_source_job_id=jid,timeline_project_id=spec['timeline_project_id'],timeline_clip_id=spec['timeline_clip_id'],vsr_source=source,vsr_scale=scale,vsr_strength=strength,resolution=f"{int(spec['width'])*scale} × {int(spec['height'])*scale}",clean_python_env=True)
            result=enqueue_tool_job('tools_ffmpeg',source,str(out.parent),payload,priority=550)
            if not result: raise RuntimeError('FrameVision did not accept the upscale job.')
            self._known_jobs[jid]={**payload,'id':jid,'state':'pending','output':str(out)}
            self.status.setText('Timeline upscale queued.')
            return True
        except Exception as exc:
            QMessageBox.warning(self,'Timeline VSR',str(exc)); return False
