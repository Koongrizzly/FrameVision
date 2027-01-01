"""FrameVision Animation Director. No separate inference server or audio dependencies."""
from pathlib import Path
from datetime import datetime
import array, json, math, os, re, subprocess, time, logging, statistics, tempfile, shutil
from PySide6 import QtCore as C, QtWidgets as W, QtGui as G
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/bloodmotion/director'
BIN=ROOT/'presets/bin'
ENGINE=BIN/'bloodmotion/bloodmotion.exe'
SKILL=ROOT/'assets/skills/bloodmotion.md'

def skill_sections(*titles):
    data=SKILL.read_text(encoding='utf-8-sig')
    parts=re.split(r'^##[ \t]+(.+?)[ \t]*$',data,flags=re.M)
    blocks=dict(zip(parts[1::2],parts[2::2]))
    for title in titles:
        if parts[1::2].count(title)!=1 or not blocks[title].strip():
            raise ValueError(f'Check {SKILL.name} for missing or duplicate section "{title}".')
    return '\n'.join(blocks[t].strip().replace('`','') for t in titles)+'\n'

PREF=ROOT/'presets/setsave/bloodmotion_director.json'
LOG=logging.getLogger('fv.bloodmotion')
MODES=['Music Reactive','Continuous Visualizer','Animated Story','Explainer','Advertisement','Custom']

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
    tmp.replace(path)

def tempo(onsets,manual):
    # Score timing at 10 ms resolution, then fit a phase to real transients.
    if not onsets or max(onsets)<1e-6:return manual or 0,0
    threshold=max(onsets)*.08
    peaks=[i for i in range(1,len(onsets)-1) if onsets[i]>threshold and onsets[i]>=onsets[i-1] and onsets[i]>onsets[i+1]]
    if not manual and len(peaks)<4:return 0,0
    def score(lag):
        return sum(onsets[i]*max(onsets[i+lag-1:i+lag+2]) for i in peaks if i+lag+1<len(onsets))
    if manual:bpm=manual
    else:
        scores={i:score(i) for i in range(28,103)}
        lag=max(range(30,101),key=lambda n:scores[n]+.33*scores.get(2*n,0))
        if scores[lag]<=0:return 0,0
        # Refine the estimate over many cycles rather than rounding each beat.
        import bisect
        periods=[]
        for i in peaks[:1600]:
            for n in (1,4,8,16):
                target=i+n*lag
                j=bisect.bisect_left(peaks,target)
                near=min(peaks[max(0,j-1):j+1],key=lambda t:abs(t-target))
                if abs(near-target)<=max(2,n*1.35):periods.extend([(near-i)/n]*n)
        bpm=round(6000/(statistics.median(periods) if periods else lag),2)
    span=6000/bpm
    bins=[0.0]*round(span)
    for i in peaks:bins[round(i%span)%len(bins)]+=onsets[i]
    phase=max(range(len(bins)),key=lambda i:bins[i]+.5*(bins[i-1]+bins[(i+1)%len(bins)]))
    return bpm,phase/100

def analyze(path,sensitivity,manual,check):
    # Adapted from auto_music_sync.analyze_music: normalized 50 ms RMS,
    # non-linear 0..20 sensitivity and one-second mean / std section labels.
    count=path.stat().st_size//2
    if not count:raise ValueError('Track contains no decoded audio.')
    duration=count/12000
    levels=[]
    with path.open('rb') as f:
        while True:
            data=f.read(120*2*500)
            if not data:break
            check()
            block=array.array('h',data)
            for i in range(0,len(block),120):
                part=block[i:i+120]
                levels.append(math.sqrt(sum(x*x for x in part)/len(part)))
    rms=[math.sqrt(statistics.mean(x*x for x in levels[i:i+5])) for i in range(0,len(levels),5)]
    peak=max(rms) or 1
    norm=[x/peak for x in rms]
    mean=statistics.mean(norm);std=statistics.pstdev(norm)
    scale=1+2.6*((10-sensitivity)/10)**1.75 if sensitivity<=10 else 1-.42*((sensitivity-10)/10)**1.2
    threshold=mean+std*.7*scale
    onsets=[max(0,(v-levels[i-1])/peak) if i else 0 for i,v in enumerate(levels)]
    bpm,phase=tempo(onsets,manual)
    hits=[]
    for i,v in enumerate(norm):
        if v<=threshold or v<max(norm[max(0,i-1):i+2]):continue
        pos=max(range(max(0,i*5-5),min(i*5+5,len(onsets))),key=onsets.__getitem__)
        hit=[pos/100,round(v,4)]
        if hits and hit[0]-hits[-1][0]<.15:
            if v>hits[-1][1]:hits[-1]=hit
        else:hits.append(hit)
    energy=[round(statistics.mean(norm[i:i+20]),4) for i in range(0,len(norm),20)]
    avg=statistics.mean(energy);delta=statistics.pstdev(energy)*.4
    labels=['break' if x<avg-delta else 'high' if x>avg+delta else 'mid' for x in energy]
    # Snap a regular grid to nearby peaks. Do not invent strong hits in silence.
    beats=[]
    if bpm:
        period=60/bpm
        for n in range(math.ceil(duration/period)):
            t=phase+n*period
            if t>=duration:break
            center=round(t*100)
            k=max(range(max(0,center-5),min(len(onsets),center+6)),key=onsets.__getitem__)
            if not manual and onsets[k]>.04:t=k/100
            v=max(norm[max(0,k//5-1):k//5+2])
            strength=v if v>=threshold else v*.28
            beats.append([round(t,5),round(strength,4)])
    return dict(duration=duration,bpm=bpm,phase=phase,energy=energy,labels=labels,beats=beats or hits,hits=hits)

def structure(path,a,check):
    """Half-second low-band levels and changes in pitch-class distribution."""
    try:import numpy as np
    except ImportError:return False
    freq=np.fft.rfftfreq(6000,1/12000)
    low=(freq>=30)&(freq<150)
    mid=(freq>=150)&(freq<=2400)
    classes=np.rint(12*np.log2(freq[mid]/440)).astype(int)%12
    prev=None;changes=[];bass=[]
    window=np.hanning(6000)
    with path.open('rb') as f:
        while True:
            buf=f.read(12000)
            if not buf:break
            check()
            x=np.frombuffer(buf,dtype='<i2')
            power=abs(np.fft.rfft(x.astype(float)*window[:len(x)],6000))**2
            bass.append(float(np.sqrt(power[low].sum())))
            chroma=np.bincount(classes,weights=power[mid],minlength=12)
            chroma/=max(float(chroma.sum()),1.)
            changes.append(0 if prev is None else round(float(abs(chroma-prev).sum())*50))
            prev=chroma
    peak=max(bass,default=0) or 1
    a['bass']=[round(100*v/peak) for v in bass];a['tonal_change']=changes
    return True

def timing_rows(a,c):
    import bisect
    fps=c['fps'];end=math.ceil(a['duration']*fps-1e-7)
    beats={round(t*fps):round(v*100) for t,v in a['beats'] if v>.01}
    times=sorted(beats)
    def snap(frame):
        j=bisect.bisect_left(times,frame)
        near=min(times[max(0,j-1):j+1],key=lambda t:abs(t-frame),default=frame)
        return near if abs(near-frame)<=.32*fps else frame
    energy=a['energy'];bass=a.get('bass',[]);tonal=a.get('tonal_change',[])
    rows={}
    for frame in sorted(set(times)|{snap(k) for k in range(fps,end,fps)}):
        if not 0<frame<end:continue
        sec=round(frame/fps);h=round(2*frame/fps)
        def delta(values,k,width):
            left=values[max(0,k-width):k];right=values[k:k+width]
            return statistics.mean(right)-statistics.mean(left) if left and right else 0
        change=100*delta(energy,sec,2);low=delta(bass,h,4)
        tone=max(tonal[max(0,h-1):h+1],default=0)
        tag=''
        if change>=15 and (low>=15 or not bass):tag='drop?'
        elif change<=-14 or low<=-32:tag='break?'
        elif change>=9:tag='rise'
        elif tone>=45:tag='phrase?'
        rows[frame]=[round(frame/fps,4),beats.get(frame,0),round(100*energy[min(len(energy)-1,int(frame/fps))]),bass[min(len(bass)-1,h)] if bass else None,tone if tonal else None,tag]
    return rows

def adaptive_cuts(a,c,rows,picks):
    import bisect
    fps=c['fps'];limit=c['length']*fps;end=max(1,math.ceil(a['duration']*fps-1e-7))
    minimum=min(2*fps,limit//2)
    positions=sorted(rows);cuts=[0]
    def fill(until):
        while until-cuts[-1]>limit:
            start=cuts[-1]
            first=start+minimum;last=min(start+limit,until-minimum)
            options=positions[bisect.bisect_left(positions,first):bisect.bisect_right(positions,last)]
            level=a['energy'][min(len(a['energy'])-1,start//fps)]
            target=start+limit*(.90-.36*level)
            def value(t):
                _,beat,_,_,tone,tag=rows[t]
                return abs(t-target)/limit-.15*beat/100-.09*(tone or 0)/100-{'drop?':.45,'break?':.33,'rise':.12}.get(tag,0)
            cuts.append(min(options,key=value) if options else min(last,max(first,round(target))))
    for frame in sorted(set(picks)):
        if frame-cuts[-1]<minimum or end-frame<minimum:continue
        fill(frame);cuts.append(frame)
    fill(end);cuts.append(end)
    return cuts

def timeline(a,c):
    fps=c['fps'];total=max(1,math.ceil(a['duration']*fps-1e-7))
    if c.get('adaptive'):return make_scenes(a,c,adaptive_cuts(a,c,timing_rows(a,c),[]))
    n=1 if c['mode']==MODES[1] else max(1,round(total/fps/c['length']))
    cuts=[0]
    for i in range(1,n):
        target=total*i/n;radius=min(total/n*.28,fps*3)
        options=[(round(t*fps),v) for t,v in a['beats'] if abs(t*fps-target)<radius]
        def rank(item):
            f,v=item;sec=int(f/fps);e=a['energy']
            change=abs(e[sec]-e[sec-1]) if 0<sec<len(e) else 0
            return abs(f-target)/radius-.35*v-.8*change
        cuts.append(min(options,key=rank)[0] if options else round(target))
    cuts.append(total)
    return make_scenes(a,c,cuts)

def make_scenes(a,c,cuts):
    fps=c['fps']
    scenes=[]
    for i,(l,r) in enumerate(zip(cuts,cuts[1:])):
        e=a['energy'][int(l/fps):math.ceil(r/fps)]
        labels=a['labels'][int(l/fps):math.ceil(r/fps)]
        label=max(set(labels),key=labels.count) if labels else 'free'
        scenes.append(dict(start=l,end=r,level=round(statistics.mean(e),3) if e else 0,label=label,brief='',done=False))
    return scenes

def pulse(html,scene,a,c):
    if not c['strength'] or not a['energy']:return html
    start=scene['start']/c['fps'];dur=(scene['end']-scene['start'])/c['fps']
    points={0:1,dur:1};gain=c['strength']/100
    def base(t):
        idx=min(len(a['energy'])-1,int(start+t))
        return 1+gain*.035*a['energy'][idx]
    for i in range(1,math.ceil(dur)):points[i]=base(i)
    for t,v in a['beats']:
        x=t-start
        if not 0<=x<dur or v<.015:continue
        for offset,power in ((-.045,0),(0,1),(.125,0)):
            z=x+offset
            if 0<=z<dur:points[z]=base(z)+gain*.064*v*power
    keys=''.join(f'{100*t/dur:.6f}%{{transform:scale({scale:.5f})}}' for t,scale in sorted(points.items()))
    style='<style>body{overflow:hidden;margin:0}#fvPulse{width:%dpx;height:%dpx;transform-origin:50%% 50%%;animation:fvBeat %.8fs linear both}@keyframes fvBeat{%s}</style>'%(c['w'],c['h'],dur,keys)
    # Keep BloodMotion's composition as the top-level fixed canvas.
    pattern=r'(<div\b(?=[^>]*\bdata-composition-id\s*=)[^>]*>)'
    html,n=re.subn(pattern,lambda m:m.group()+'<div id="fvPulse">',html,count=1,flags=re.I)
    if not n:raise ValueError('Missing composition wrapper')
    html,n=re.subn(r'</div>\s*</body>',r'</div></div></body>',html,count=1,flags=re.I)
    if not n:raise ValueError('Place artwork inside one root div ending immediately before </body>.')
    return re.sub('</head>',lambda m:style+m.group(),html,count=1,flags=re.I)

class DirectorJob(C.QThread):
    speed=C.Signal(str)
    progress=C.Signal(str)
    snapshot=C.Signal(object)
    def __init__(self,parent,action,cfg,project,selected):
        super().__init__(parent)
        self.host=parent;self.session=parent.session;self.model=dict(parent.cfg)
        self.action=action;self.c=cfg;self.project=project;self.selected=selected
        self.error='';self.movie=None;self.loading=False;self.started=0
        self.counted_tokens=0;self.counted_seconds=0.0
        self.review=self.verified=False;self.warning=""
        self.ff=next((x for x in (BIN/'ffmpeg.exe',ROOT/'bin/ffmpeg.exe') if x.is_file()),BIN/'ffmpeg.exe')
    def check(self):
        if self.isInterruptionRequested():raise InterruptedError('Stopped. Open the saved project to resume.')
    def tell(self,s):
        LOG.info('[Director] %s',s);self.progress.emit(s)
    def checkpoint(self):
        save(self.project/'director.json',self.data)
        self.snapshot.emit((str(self.project),json.loads(json.dumps(self.data))))
    def run_cmd(self,args,folder):
        self.check()
        flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
        env=dict(os.environ,PATH=str(self.ff.parent)+os.pathsep+os.environ.get('PATH',''))
        with tempfile.TemporaryFile() as logs:
            p=subprocess.Popen([str(x) for x in args],cwd=folder,env=env,stdout=logs,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=flags)
            while p.poll() is None:
                if self.isInterruptionRequested():
                    if os.name=='nt':subprocess.run(['taskkill.exe','/PID',str(p.pid),'/T','/F'],creationflags=flags,check=False)
                    else:p.kill()
                    p.wait();self.check()
                time.sleep(.15)
            logs.seek(0);text=logs.read().decode(errors='replace')[-3500:]
            LOG.info('[Director] %s %s',args[0],text)
            if p.returncode:raise RuntimeError(text[-700:] or f'{args[0]} returned {p.returncode}')
    def ffmpeg(self,args,folder):
        self.run_cmd([self.ff,'-hide_banner','-v','error','-nostdin','-y']+args,folder)
    def ask(self,skill,text):
        self.check()
        if not self.session.alive():
            self.loading=True
            try:self.session.load(self.model,self.tell,self.check)
            except Exception:
                self.session.stop();raise
            finally:self.loading=False
        self.check();start=time.monotonic()
        result,tokens=self.session.complete([dict(role='system',content=skill),dict(role='user',content=text if isinstance(text,list) else text+'\n/no_think')],384 if isinstance(text,list) else self.model['tokens'],self.check)
        self.check()
        elapsed=time.monotonic()-start
        phase='review' if isinstance(text,list) else ('planning' if text.startswith(self.c['mode']+'. ') else 'generation')
        self.record_speed(phase,tokens,elapsed)
        return result.split('</think>')[-1].strip()
    def record_speed(self,phase,tokens,elapsed):
        if isinstance(tokens,int) and tokens>0 and elapsed>0:
            self.counted_tokens+=tokens
            self.counted_seconds+=elapsed
            rate=f'{tokens/elapsed:.1f} tok/s'
            detail=f'{tokens:,} tokens · {rate}'
        else:
            rate='speed unavailable'
            detail='speed unavailable (no token count)'
        average=(f' · run avg {self.counted_tokens/self.counted_seconds:.1f} tok/s'
                 if self.counted_seconds else '')
        self.speed.emit(f'Qwen · last {phase} {rate}{average}')
        self.tell(f'Qwen {phase} {elapsed:.1f}s · {detail}{average}')
    def choose_timing(self):
        a=self.data['analysis'];c=self.c;fps=c['fps']
        rows=timing_rows(a,c);picks=[];fallback=0
        span=max(60,c['length']*2)
        import bisect
        positions=sorted(rows)
        for start in range(0,math.ceil(a['duration']),span):
            stop=min(start+span,a['duration'])
            window=positions[bisect.bisect_left(positions,start*fps):bisect.bisect_left(positions,stop*fps)]
            if not window:continue
            self.tell(f'Qwen choosing cuts · {start}–{stop:.2f}s · maximum {c["length"]}s')
            query=(f"{c['mode']}. {c['prompt'][:900]}\nTrack {a['duration']:.3f}s, {a['bpm']} BPM. "
                   f"Window {start}–{stop:.3f}s. Last proposed cut {(picks[-1] if picks else 0)/fps:.3f}s. "
                   f"Maximum {c['length']}s. Minimum {min(2,c['length']/2)}s. "
                   "Null means unavailable. Rows follow.\n"+json.dumps([rows[t] for t in window],separators=(',',':')))
            for attempt in range(2):
                reply=self.ask(skill_sections('Scene timing'),query)
                try:
                    values=json.loads(reply[reply.index('['):reply.rindex(']')+1])
                    if not isinstance(values,list) or len(values)>len(window):raise ValueError()
                    planned=[]
                    for v in values:
                        if type(v) not in (int,float) or not start<=v<=stop:raise ValueError()
                        frame=min(window,key=lambda t:abs(t-v*fps))
                        if abs(frame-v*fps)>.35*fps or (planned and frame<=planned[-1]):raise ValueError()
                        planned.append(frame)
                    if not planned and stop-start>c['length']:raise ValueError()
                    picks.extend(planned);break
                except (ValueError,TypeError):
                    if attempt:
                        fallback+=1;self.tell('Invalid timing response · using measured cues for this window')
                    else:query+='\nRetry. Return only an ascending JSON list of absolute seconds from column one.'
        cuts=adaptive_cuts(a,c,rows,picks)
        scenes=make_scenes(a,c,cuts)
        for shot in scenes:
            row=rows.get(shot['start'])
            shot['cue']=('opening' if not shot['start'] else (row[-1] if row and row[-1] else 'beat' if row and row[1] else 'timed'))
        self.data.update(scenes=scenes,timing=dict(proposed=picks,frames=cuts,fallback_windows=fallback))
        self.tell(f"Timing ready · {len(scenes)} scenes · {len(set(cuts)&set(picks))} Qwen cuts · {fallback} fallback windows")
        self.checkpoint()
    def plan(self):
        scenes=self.data['scenes'];c=self.c
        for i in range(0,len(scenes),12):
            group=scenes[i:i+12]
            if all(x['brief'] for x in group):continue
            if len(scenes)==1:
                group[0]['brief']=c['prompt'];self.checkpoint();continue
            self.tell(f'Planning scenes {i+1}–{i+len(group)} of {len(scenes)}')
            details=[f"{i+j+1}: {(x['end']-x['start'])/c['fps']:.2f}s {x['label']} energy {x['level']}" for j,x in enumerate(group)]
            if c.get('adaptive'):
                details=[line+' · starts on '+shot.get('cue','') for line,shot in zip(details,group)]
            query=f"{c['mode']}. {c['prompt']}\nTotal shots {len(scenes)}. Return {len(group)} strings. Previous shot: "+(scenes[i-1]['brief'] if i else 'none')+'\n'+'\n'.join(details)
            raw=self.ask(skill_sections('Shot planning'),query)
            try:
                briefs=json.loads(raw[raw.index('['):raw.rindex(']')+1])
                if len(briefs)!=len(group) or not all(isinstance(s,str) and s.strip() for s in briefs):raise ValueError()
            except ValueError:
                self.tell('Plan format mismatch. Using timed scene directions from the original prompt.')
                briefs=[f'Part {i+j+1} of {len(scenes)}. Develop a distinct variation for this moment: {info}' for j,info in enumerate(details)]
            for x,b in zip(group,briefs):
                if not x['brief']:x['brief']=b
            self.checkpoint()
    def vision(self,text,image):
        import base64
        uri='data:image/jpeg;base64,'+base64.b64encode(image).decode('ascii')
        return self.ask(skill_sections('Visual review') if text.startswith('Shot ') else 'Read the image and follow the user request.',
                        [{'type':'text','text':text+'\n/no_think'},{'type':'image_url','image_url':{'url':uri}}])
    def probe_vision(self):
        import secrets
        colors={'red':'#fa1111','green':'#00dc00','blue':'#1515fe','yellow':'#ffff00'}
        names=secrets.SystemRandom().sample(list(colors),4)
        img=G.QImage(512,192,G.QImage.Format_RGB32)
        pen=G.QPainter(img)
        for i,name in enumerate(names):pen.fillRect(i*128,0,128,192,G.QColor(colors[name]))
        pen.end()
        buf=C.QBuffer();buf.open(C.QIODevice.WriteOnly);img.save(buf,'JPEG')
        reply=self.vision('Name the four colored bars from left to right. Return only four color names separated by spaces.',bytes(buf.data()))
        if re.findall(r'\b(?:blue|green|red|yellow)\b',reply.lower())!=names:
            raise ValueError('Image input check failed. Choose a vision-capable model and backend.')
        self.verified=True
    def inspect_clip(self,i,s,folder):
        n=s['end']-s['start']
        fps=self.c['fps']
        count=min(n,max(6,math.ceil(2*n/fps)))
        if not count:raise ValueError('Empty scene')
        groups=math.ceil(count/6)
        self.tell(f'Scene {i+1} · {count} frames · {groups} review batches')
        # Select the midpoint of each equal time interval in one decode pass.
        select=f'gt(floor((n+1)*{count}/{n}+0.5),floor(n*{count}/{n}+0.5))'
        vf=f"select='{select}',scale=512:384:force_original_aspect_ratio=decrease,pad=512:384:(ow-iw)/2:(oh-ih)/2,tile=3x2"
        results=[]
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            path=Path(temp)
            self.ffmpeg(['-i',str((folder/'clip.mp4').resolve()),'-vf',vf,'-vsync','0','-q:v',2,'batch_%05d.jpg'],path)
            for batch in range(groups):
                self.check()
                first=batch*6
                valid=min(6,count-first)
                times=[(math.ceil((j+.5)*n/count)-1)/fps for j in range(first,first+valid)]
                stamps=', '.join(f'{t:.2f}s' for t in times)
                self.tell(f'Scene {i+1} · review {batch+1}/{groups} · {stamps}')
                sheet=path/f'batch_{batch+1:05d}.jpg'
                question=(f"Shot {i+1} · {self.c['mode']}. Brief: {s['brief']}\nOverall concept: {self.c['prompt'][:1300]}"
                          f"\nBatch {batch+1}/{groups} of a {n/fps:.2f}s shot. Only the FIRST {valid} cells contain frames, at {stamps}. "
                          "Ignore remaining black filler cells. Judge this interval only. Reference local timestamps in the reason.")
                result=self.inspect_sheet(question,sheet)
                result.update(times=times,batch=batch+1)
                results.append(result)
                if groups>1:
                    self.tell(f"Batch {batch+1} · {result['verdict']} · {result['score']}/100")
            # A brief visible defect should not disappear inside an average.
            worst=min(results,key=lambda r:(r['verdict']=='PASS',r['score']))
            shutil.copy2(path/f"batch_{worst['batch']:05d}.jpg",folder/'review.jpg')
        summary=dict(worst,frames=count,batches=results)
        summary['reason']=f"{worst['times'][0]:.2f}–{worst['times'][-1]:.2f}s · "+worst['reason']
        return summary

    def inspect_sheet(self,question,sheet):
        for attempt in range(2):
            reply=self.vision(question,sheet.read_bytes())
            try:
                result=json.loads(reply[reply.index('{'):reply.rindex('}')+1])
                keys=('correctness','continuity','detail','direction')
                if any(type(result[k]) is not int or not 0<=result[k]<=10 for k in keys):raise ValueError()
                if type(result['major']) is not bool:raise ValueError()
                if any(not isinstance(result[k],str) or not result[k].strip() for k in ('reason','revision')):raise ValueError()
                break
            except (KeyError,ValueError,TypeError):
                if attempt:raise ValueError('Invalid visual review after two requests')
                question+='\nUse the exact JSON schema with integer scores 0 to 10 and a boolean major.'
        scores={k:result[k] for k in keys}
        score=sum(scores[k]*w for k,w in zip(keys,(4,2,2,2)))
        if result['major']:score=min(score,49)
        passed=score>=80 and min(scores.values())>=7 and scores['correctness']>=8
        return dict(verdict='PASS' if passed else 'FLAG',score=score,scores=scores,
                    major=result['major'],reason=result['reason'][:400],revision=result['revision'][:700])

    def promote(self,folder,alt):
        backup=alt/'original'
        paths=['source.html','scene/index.html','review.jpg','clip.mp4']
        for name in paths:
            dst=backup/name
            dst.parent.mkdir(parents=True,exist_ok=True)
            if not dst.exists():
                tmp=dst.with_suffix('.copy')
                shutil.copy2(folder/name,tmp);tmp.replace(dst)
        try:
            for name in paths:
                tmp=folder/(name+'.new')
                shutil.copy2(alt/name,tmp);tmp.replace(folder/name)
        except Exception:
            for name in paths:shutil.copy2(backup/name,folder/name)
            raise

    def review_scene(self,i,s):
        folder=self.project/f'scene_{i+1:03d}'
        old=s.get('review',{})
        if old.get('selected'):return
        state=s.get('review_progress')
        if not state:
            state=dict(batch=datetime.now().strftime('%Y%m%d_%H%M%S_%f'),takes=[])
            s['review_progress']=state
            self.checkpoint()
        batch=state['batch']
        if not re.fullmatch(r'\d{8}_\d{6}_\d{6}',batch):raise ValueError('Invalid review folder')
        takes=state['takes']
        def location(number):
            return folder if number==1 else folder/f'review_{batch}_take_{number}'
        try:
            while len(takes)<3 and not any(t['verdict']=='PASS' for t in takes):
                self.check()
                number=len(takes)+1
                self.tell(f'Scene {i+1} · automatic review · take {number}/3')
                if not self.verified:self.probe_vision()
                target=location(number)
                if number>1 and not (target/'clip.mp4').is_file():
                    best=max(takes,key=lambda t:t['score'])
                    feedback=best['reason']+'\nRevised shot prompt: '+best['revision']
                    if number==3:
                        feedback+='\nUse a simpler construction with grouped moving parts. Avoid these previous defects: '+' / '.join(t['reason'] for t in takes)
                    try:
                        self.scene(i,dict(s,done=False),target,feedback)
                    except InterruptedError:raise
                    except Exception as exc:
                        self.check()
                        self.tell(f'Take {number} failed to render · {str(exc)[:180]}')
                        takes.append(dict(take=number,score=-1,verdict='ERROR',reason='Render failed',revision=''))
                        self.checkpoint()
                        continue
                result=self.inspect_clip(i,s,target)
                result['take']=number
                takes.append(result)
                self.tell(f"Scene {i+1} · take {number} · {result['verdict']} {result['score']}/100 · {result['reason']}")
                self.checkpoint()
        except InterruptedError:raise
        except Exception as exc:
            self.check()
            self.warning='Review paused · '+str(exc)[:240]
            self.tell(self.warning+' · continuing normal renders')
            self.review=False
            return
        self.check()
        winner=max(takes,key=lambda t:(t['verdict']=='PASS',t['score']))
        chosen=winner['take']
        report=dict(winner,selected=chosen,takes=takes)
        if chosen!=1:
            alt=location(chosen)
            self.promote(folder,alt)
            report['backup']=alt.name
        s['review']=report
        s.pop('review_progress',None)
        self.checkpoint()
        self.tell(f"Scene {i+1} · selected take {chosen}/{len(takes)} · {winner['score']}/100 · {winner['verdict']}")
    def scene(self,index,scene,alternative=None,feedback=''):
        c=self.c;a=self.data['analysis'];fps=c['fps'];n=scene['end']-scene['start'];duration=n/fps
        folder=alternative or self.project/f'scene_{index+1:03d}';folder.mkdir(exist_ok=True)
        final=folder/'clip.mp4';raw=folder/'source.html'
        if scene['done'] and final.is_file() and final.stat().st_size:return
        self.tell(f"Scene {index+1}/{len(self.data['scenes'])} · {duration:.2f}s")
        from helpers.bloodmotion import prepare
        sections=['Animation source','Director shots']
        if a['energy']:sections.append('Music reactive motion')
        skill=skill_sections(*sections)
        levels=a['energy'][int(scene['start']/fps):math.ceil(scene['end']/fps)]
        stride=max(1,math.ceil(len(levels)/24))
        cue=[round(statistics.mean(levels[i:i+stride]),2) for i in range(0,len(levels),stride)]
        bpm=a['bpm']
        prompt=f"""{c['mode']} · Overall request: {c['prompt']}
Shot {index+1} of {len(self.data['scenes'])}: {scene['brief']}
Canvas {c['w']}x{c['h']}, duration {duration:.8f}s, start at local time 0.
Energy every {stride}s (0 to 1): {cue}. Tempo: {bpm or 'unknown'} BPM. Seconds per beat: {round(60/bpm,5) if bpm else 'unknown'}."""
        if index:prompt+='\nPrevious shot: '+self.data['scenes'][index-1]['brief']
        if feedback:prompt+='\nCorrect this visible issue in a fresh implementation: '+feedback
        src=folder/'scene' ;src.mkdir(exist_ok=True)
        if not raw.exists():
            for attempt in range(2):
                response=self.ask(skill,prompt)
                try:
                    html=prepare(response,c['w'],c['h'],round(duration,8))
                    pulse(html,scene,a,c)
                    raw.write_text(html,encoding='utf8');break
                except (ValueError,KeyError,TypeError) as err:
                    (folder/f'incomplete_{attempt}.txt').write_text(response,encoding='utf8')
                    if attempt:raise
                    self.tell('Retrying with a simpler scene · '+str(err))
                    prompt+='\nPrevious error: '+str(err)+'. Simplify and return shorter valid HTML.'
        html=prepare(raw.read_text(encoding='utf8'),c['w'],c['h'],round(duration,8))
        (src/'index.html').write_text(pulse(html,scene,a,c),encoding='utf8')
        self.tell(f'Rendering scene {index+1}/{len(self.data["scenes"])}')
        rendered=folder/'render.mp4'
        rendered.unlink(missing_ok=True)
        self.run_cmd([ENGINE,'render','scene/','--quality',c['quality'],'--fps',fps,'-o','render.mp4'],folder)
        vf=f"fps={fps},scale={c['w']}:{c['h']}:force_original_aspect_ratio=decrease,pad={c['w']}:{c['h']}:(ow-iw)/2:(oh-ih)/2,setsar=1,tpad=stop_mode=clone:stop_duration={duration+1},trim=end_frame={n},setpts=N/({fps}*TB)"
        self.ffmpeg(['-i','render.mp4','-an','-vf',vf,'-frames:v',n,'-c:v','libx264','-bf','0','-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-video_track_timescale',fps*1000,'tmp.mp4'],folder)
        if not (folder/'tmp.mp4').stat().st_size:raise RuntimeError('Empty video')
        (folder/'tmp.mp4').replace(final);rendered.unlink(missing_ok=True)
        if alternative is None:
            scene.pop('review',None);scene.pop('review_progress',None);scene['done']=True;self.checkpoint()
    def assemble(self):
        c=self.c;fps=c['fps'];self.tell('Assembling the complete film')
        names=''.join(f"file 'scene_{i+1:03d}/clip.mp4'\nduration {(s['end']-s['start'])/fps:.9f}\n" for i,s in enumerate(self.data['scenes']))
        (self.project/'clips.txt').write_text(names,encoding='ascii')
        args=['-f','concat','-safe','1','-i','clips.txt']
        if c['audio']:args+=['-i',c['audio'],'-map','0:v:0','-map','1:a:0','-c:a','aac','-b:a','256k']
        else:args+=['-map','0:v:0','-an']
        args+=['-c:v','copy','-movflags','+faststart','assembling.mp4']
        self.ffmpeg(args,self.project)
        self.movie=self.project/('film_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.mp4')
        (self.project/'assembling.mp4').replace(self.movie)
        self.data['movie']=self.movie.name;self.data['last_run_seconds']=round(time.monotonic()-self.started,2);self.checkpoint()
    def run(self):
        self.started=time.monotonic()
        try:
            if not self.ff.is_file():raise RuntimeError('FFmpeg missing from presets/bin.')
            c=self.c
            if self.action in ('new','analyze','plan'):
                if c['audio']:
                    audio=Path(c['audio'])
                    if not audio.is_file():raise ValueError('Choose an existing track.')
                    self.tell('Measuring transients, tempo and energy')
                    with tempfile.TemporaryDirectory() as tmp:
                        pcm=Path(tmp)/'track.pcm'
                        self.ffmpeg(['-i',str(audio),'-map','0:a:0','-ac','1','-ar','12000','-f','s16le',str(pcm)],tmp)
                        a=analyze(pcm,c['sensitivity'],c['bpm'],self.check)
                        if c.get('adaptive'):
                            self.tell('Measuring bass and tonal changes')
                            if not structure(pcm,a,self.check):self.tell('NumPy unavailable · using beats and energy only')
                    c['signature']=[audio.stat().st_size,audio.stat().st_mtime_ns]
                else:a=dict(duration=c['duration'],beats=[],hits=[],energy=[],labels=[],bpm=0)
                self.data=dict(config=c,analysis=a,scenes=timeline(a,c))
                self.project=OUT/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                self.checkpoint()
                if self.action=='analyze':return
            else:
                self.data=json.loads((self.project/'director.json').read_text(encoding='utf8'));c=self.c=self.data['config']
                if c['audio']:
                    st=Path(c['audio']).stat()
                    if c['signature']!=[st.st_size,st.st_mtime_ns]:raise ValueError('Track changed. Start a new analysis.')
            if not ENGINE.is_file():raise RuntimeError('BloodMotion engine missing. Run the existing installer.')
            if c.get('adaptive') and 'timing' not in self.data:self.choose_timing()
            scenes=self.data['scenes']
            if self.action in ('redo','rerender'):
                scene=scenes[self.selected];folder=self.project/f'scene_{self.selected+1:03d}'
                raw=folder/'source.html'
                if self.action=='redo' and raw.is_file():raw.rename(folder/('old_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.html'))
                scene['done']=False;self.checkpoint()
            self.plan()
            if self.action=='plan':return
            for i,scene in enumerate(scenes):
                self.check();self.scene(i,scene)
                if self.review:self.review_scene(i,scene)
            self.check();self.assemble()
        except Exception as exc:
            self.error=str(exc) or type(exc).__name__;LOG.exception('Director interrupted')

class EnergyStrip(W.QWidget):
    """Energy by second, scene divisions and estimated beat cues."""
    def __init__(self):
        super().__init__()
        self.data=None;self.selected=-1
        self.setMinimumHeight(78);self.setMaximumHeight(106)
        self.setToolTip('Turquoise: one-second energy. Gold: scene cuts. Light ticks: beat cues. Click to select a scene.')
    picked=C.Signal(int)
    def mousePressEvent(self,event):
        if self.data:
            fraction=event.position().x()/max(1,self.width())
            scenes=self.data['scenes']
            self.picked.emit(next((i for i,s in enumerate(scenes) if fraction*scenes[-1]['end']<s['end']),len(scenes)-1))
    def mark(self,i):
        self.selected=i;self.update()
    def paintEvent(self,event):
        painter=G.QPainter(self)
        try:
            w,h=self.width(),self.height()
            painter.fillRect(self.rect(),G.QColor('#101e29'))
            if not self.data:
                painter.setPen(G.QColor('#a7bdc8'));painter.drawText(self.rect(),C.Qt.AlignCenter,'Analyze to see energy and scene cuts')
                return
            a=self.data['analysis'];scenes=self.data['scenes'];scale=w/scenes[-1]['end']
            if 0<=self.selected<len(scenes):
                shot=scenes[self.selected];painter.fillRect(round(scale*shot['start']),0,max(1,round(scale*(shot['end']-shot['start']))),h,G.QColor('#254454'))
            for i,v in enumerate(a['energy']):
                x=round(w*i/a['duration']);top=round((h-14)*(1-v))
                painter.fillRect(x,top,max(1,round(w*(i+1)/a['duration'])-x),h-14-top,G.QColor('#40c5b0'))
            painter.setPen(G.QColor('#9acadb'))
            for t,v in a['beats']:
                x=round(w*t/a['duration']);painter.drawLine(x,h-2,x,h-3-round(9*v))
            painter.setPen(G.QColor('#ffbd65'))
            for shot in scenes:
                x=round(shot['start']*scale);painter.drawLine(x,0,x,h)
        finally:painter.end()

class DirectorPanel(W.QWidget):
    def __init__(self,host):
        super().__init__()
        self.host=host;self.project=None;self.data=None;self.job=None
        self.setProperty('_fv_skip_restore',True)
        outer=W.QVBoxLayout(self);outer.setContentsMargins(2,6,2,6)
        outer.setSizeConstraint(W.QLayout.SetMinimumSize)
        self.form=W.QWidget();outer.addWidget(self.form)
        body=W.QVBoxLayout(self.form);body.setContentsMargins(0,0,0,0)
        def row(parent=body):
            r=W.QHBoxLayout();parent.addLayout(r);return r
        def button(r,label,fn):
            b=W.QPushButton(label);r.addWidget(b);b.clicked.connect(lambda checked=False:fn());return b
        def combo(values):
            box=W.QComboBox();box.addItems(values);return box
        def spin(lo,hi,value,suffix):
            box=W.QSpinBox();box.setRange(lo,hi);box.setValue(value);box.setSuffix(suffix);return box
        r=row();self.mode=combo(MODES);r.addWidget(self.mode,1)
        button(r,'Open',self.open_project);button(r,'Folder',self.folder)
        r=row();self.audio=W.QLineEdit();self.audio.setPlaceholderText('Optional track · full duration');r.addWidget(self.audio,1)
        button(r,'Track…',self.track);button(r,'Clear',self.audio.clear)
        self.prompt=W.QPlainTextEdit();self.prompt.setMinimumHeight(135);self.prompt.setMaximumHeight(220)
        self.prompt.setPlaceholderText('Describe the full production. For example, a psychedelic journey through rotating crystal tunnels. Build intensity with the bass and open into a weightless star field during the break.')
        body.addWidget(self.prompt)
        grid=W.QFormLayout();grid.setRowWrapPolicy(W.QFormLayout.WrapLongRows);body.addLayout(grid)
        self.length=spin(2,120,16,' s');self.duration=spin(1,7200,60,' s')
        self.bpm=W.QDoubleSpinBox();self.bpm.setRange(0,300);self.bpm.setDecimals(2);self.bpm.setSpecialValueText('Auto');self.bpm.setSuffix(' BPM')
        self.strength=spin(0,100,60,' %');self.sense=spin(0,20,10,'')
        self.sizebox=combo(['1280x720','1920x1080','1080x1920','1080x1080','2560x1440','3840x2160'])
        self.fps=combo(['24','25','30','50','60']);self.quality=combo(['High','Draft'])
        self.pacing=combo(['Target scene length','Qwen decides scene length'])
        self.pacing.setToolTip('Qwen uses beat, energy and phrase cues. Plan only previews the final cuts before rendering.')
        self.pacing.currentTextChanged.connect(self.toggle)
        self.length_label=W.QLabel('Target scene length')
        for label,field in [('Scene timing',self.pacing),(self.length_label,self.length),('Length without audio',self.duration),('Tempo override',self.bpm),('Beat sensitivity · 0–20',self.sense),('Reactive motion',self.strength),('Resolution',self.sizebox),('Frames per second',self.fps),('Render quality',self.quality)]:grid.addRow(label,field)
        self.mode.currentTextChanged.connect(self.toggle)
        self.audio.textChanged.connect(self.toggle)
        self.mode.currentTextChanged.connect(self.mode_changed)
        r=row()
        button(r,'Analyze',lambda:self.go('analyze'))
        button(r,'Plan only',lambda:self.go('plan'))
        r=row()
        button(r,'Create full video',lambda:self.go('new'))
        self.resume=button(r,'Resume',lambda:self.go('resume'))
        self.review=W.QCheckBox('Automatic Qwen review · 2 fps · up to 3 takes')
        self.review.setToolTip('Off keeps each render as is. On checks two frames per second (minimum six when available), retries weak scenes twice at most and assembles the best takes. Requires vision.')
        body.addWidget(self.review)
        self.analysis=W.QLabel('Choose a track or use the silent duration.');self.analysis.setWordWrap(True);body.addWidget(self.analysis)
        self.analysis.setTextFormat(C.Qt.PlainText)
        self.chart=EnergyStrip();body.addWidget(self.chart)
        self.list=W.QListWidget();self.list.setMinimumHeight(160);self.list.setWordWrap(True)
        self.list.setHorizontalScrollBarPolicy(C.Qt.ScrollBarAlwaysOff);body.addWidget(self.list)
        self.list.itemDoubleClicked.connect(lambda *_:self.open_scene())
        r=row()
        self.edit=button(r,'Edit scene',self.edit_scene)
        self.redo=button(r,'Regenerate',lambda:self.go('redo'))
        self.rerender=button(r,'Re-render',lambda:self.go('rerender'))
        self.verdict=W.QLabel();self.verdict.setWordWrap(True);self.verdict.setTextFormat(C.Qt.PlainText);body.addWidget(self.verdict)
        self.chart.picked.connect(self.list.setCurrentRow)
        self.list.currentRowChanged.connect(self.chart.mark)
        self.list.currentRowChanged.connect(self.enable)
        self.progress=W.QProgressBar();outer.addWidget(self.progress)
        self.rate=W.QLabel();self.rate.setWordWrap(True);outer.addWidget(self.rate)
        self.rate.setToolTip('Output tokens per second over each full model request, including prompt processing. Run average excludes loading, rendering and requests without token counts.')
        self.status=W.QLabel('Ready');self.status.setWordWrap(True);self.status.setTextFormat(C.Qt.PlainText);outer.addWidget(self.status)
        r=row(outer)
        self.stop=button(r,'Stop',self.cancel);self.stop.setEnabled(False)
        self.play=button(r,'Play film',self.play_film)
        button(r,'Open log',lambda:host.show_path(ROOT/'logs/bloodmotion.log'))
        self.live=W.QPlainTextEdit();self.live.setReadOnly(True);self.live.setMaximumBlockCount(300);self.live.setFixedHeight(125);outer.addWidget(self.live)
        self.clock=C.QTimer(self);self.clock.timeout.connect(self.update_time)
        self.stage='Ready'
        for field in self.findChildren(W.QComboBox)+self.findChildren(W.QAbstractSpinBox):
            field.setFocusPolicy(C.Qt.StrongFocus);field.installEventFilter(self)
        self.toggle();self.enable()
        try:
            last=json.loads(PREF.read_text(encoding='utf8'))
            self.restore(last['config']);self.review.setChecked(bool(last.get('auto_review',False)))
            if last.get('project') and (Path(last['project'])/'director.json').exists():
                p=Path(last['project']);self.populate((str(p),json.loads((p/'director.json').read_text(encoding='utf8'))))
        except (OSError,ValueError,TypeError,KeyError):pass
    def eventFilter(self,obj,event):
        if event.type()==C.QEvent.Wheel and isinstance(obj,(W.QComboBox,W.QAbstractSpinBox)):
            event.ignore();return True
        return super().eventFilter(obj,event)
    def toggle(self,*args):
        music=bool(self.audio.text().strip());self.duration.setEnabled(not music)
        self.length.setEnabled(self.mode.currentIndex()!=1)
        self.pacing.setEnabled(music and self.mode.currentIndex()!=1)
        self.length_label.setText('Maximum scene length' if music and self.mode.currentIndex()!=1 and self.pacing.currentIndex() else 'Target scene length')
        for ctrl in (self.bpm,self.sense,self.strength):ctrl.setEnabled(music)
    def mode_changed(self,*args):
        self.strength.setValue(60 if self.mode.currentIndex()<2 else 0)
    def track(self):
        path,_=W.QFileDialog.getOpenFileName(self,'Music track',str(ROOT/'output'),'Audio (*.mp3 *.wav *.flac *.ogg *.opus *.m4a *.aac *.aiff *.wma *.mp4);;All files (*)')
        if path:self.audio.setText(path)
    def folder(self):
        OUT.mkdir(parents=True,exist_ok=True);self.host.show_path(self.project or OUT)
    def config(self):
        w,h=map(int,self.sizebox.currentText().split('x'))
        return dict(adaptive=bool(self.audio.text().strip() and self.mode.currentIndex()!=1 and self.pacing.currentIndex()),w=w,h=h,fps=int(self.fps.currentText()),quality=self.quality.currentText().lower(),mode=self.mode.currentText(),
                    duration=self.duration.value(),length=self.length.value(),audio=self.audio.text().strip().strip('"'),
                    bpm=self.bpm.value(),sensitivity=self.sense.value(),strength=self.strength.value(),prompt=self.prompt.toPlainText().strip())
    def restore(self,c):
        self.pacing.setCurrentIndex(int(c.get('adaptive',False)))
        self.mode.setCurrentText(c['mode']);self.sizebox.setCurrentText(f"{c['w']}x{c['h']}")
        self.fps.setCurrentText(str(c['fps']));self.quality.setCurrentText(c['quality'].title())
        self.audio.setText(c['audio']);self.prompt.setPlainText(c['prompt'])
        for box,key in [(self.bpm,'bpm'),(self.sense,'sensitivity'),(self.strength,'strength'),(self.duration,'duration'),(self.length,'length')]:box.setValue(c[key])
        self.toggle()
    def remember(self):
        save(PREF,dict(config=self.config(),auto_review=self.review.isChecked(),project=str(self.project or '')))
    def open_project(self):
        name,_=W.QFileDialog.getOpenFileName(self,'Select director.json',str(OUT),'Director (director.json)')
        if not name:return
        try:
            d=json.loads(Path(name).read_text(encoding='utf8'));self.restore(d['config']);self.populate((str(Path(name).parent),d));self.remember()
        except Exception as e:self.report(str(e))
    def populate(self,packet):
        path,data=packet;old=self.list.currentRow() if str(self.project)==path else 0
        self.project=Path(path);self.data=data;a=data['analysis'];c=data['config'];scenes=data['scenes']
        bpm=a['bpm'];tempo_text=(f"{bpm:g} BPM"+(' manual' if c['bpm'] else ' estimated')) if bpm else 'No tempo'
        self.analysis.setText(f"{a['duration']:.2f} s   ·   {tempo_text}   ·   {len(a['beats'])} beat cues   ·   {len(scenes)} scenes\n{self.project.name}")
        if c.get('adaptive'):
            suffix='Qwen cuts pending · preview only' if 'timing' not in data else f"Adaptive · maximum {c['length']}s"
            if 'bass' not in a:suffix+=' · beats and energy only'
            self.analysis.setText(self.analysis.text()+'\n'+suffix)
        self.chart.data=data;self.chart.update()
        self.list.clear()
        for i,s in enumerate(scenes):
            review=s.get('review',{})
            status=review.get('verdict','')
            if review.get('selected'):status+=f" {review['score']}/100 · T{review['selected']}"
            elif s.get('review_progress'):status='Pending review'
            self.list.addItem(f"{status+' ' if status else ''}{'✓' if s['done'] else '○'} {i+1:02}   {s['start']/c['fps']:.2f}–{s['end']/c['fps']:.2f}s   {s['label']} {s['level']:.0%}   {s.get('cue','')} {s['brief'][:120]}")
        self.list.setCurrentRow(max(old,0))
        self.progress.setRange(0,len(scenes));self.progress.setValue(sum(s['done'] for s in scenes));self.enable()
        try:self.remember()
        except OSError:LOG.exception('Director preferences')
    def enable(self,*args):
        i=self.list.currentRow()
        r=self.data['scenes'][i].get('review',{}) if self.data and 0<=i<len(self.data['scenes']) else {}
        self.verdict.setText((('Replacement · ' if r.get('backup') else '')+r['verdict']+' · '+r['reason']) if r else '')
        if r.get('selected'):
            ratings='  ·  '.join(f"T{t['take']} {t['score'] if t['score']>=0 else 'failed'}" for t in r['takes'])
            self.verdict.setText(f"{ratings}  ·  Selected T{r['selected']}  ·  {r['reason']}")
        self.resume.setEnabled(bool(self.project))
        provisional=self.data and self.data['config'].get('adaptive') and 'timing' not in self.data
        for b in (self.edit,self.redo,self.rerender):b.setEnabled(self.list.currentRow()>=0 and not provisional)
        self.play.setEnabled(bool(self.data and self.data.get('movie')))
    def current(self):return self.project/f'scene_{self.list.currentRow()+1:03d}'
    def open_scene(self):
        p=self.current()/'clip.mp4'
        if p.exists():self.host.show_path(p)
    def play_film(self):
        p=self.project/Path(self.data['movie']).name
        if p.is_file() and p.suffix.lower()=='.mp4':self.host.show_path(p)
    def edit_scene(self):
        s=self.data['scenes'][self.list.currentRow()]
        raw=self.current()/'source.html'
        dialog=W.QDialog(self);dialog.setWindowTitle('Edit scene');dialog.resize(720,550);layout=W.QVBoxLayout(dialog)
        layout.addWidget(W.QLabel('Direction · Regenerate uses this brief'))
        brief=W.QPlainTextEdit(s['brief']);layout.addWidget(brief)
        layout.addWidget(W.QLabel('Source · Re-render uses this HTML'))
        source=W.QPlainTextEdit();layout.addWidget(source,3)
        original=raw.read_text(encoding='utf8') if raw.exists() else ''
        source.setPlainText(original);source.setReadOnly(not original)
        buttons=W.QDialogButtonBox(W.QDialogButtonBox.Save|W.QDialogButtonBox.Cancel);layout.addWidget(buttons)
        buttons.accepted.connect(dialog.accept);buttons.rejected.connect(dialog.reject)
        if dialog.exec():
            if s['brief']!=brief.toPlainText().strip() or original!=source.toPlainText():s.pop('review',None);s.pop('review_progress',None)
            s['brief']=brief.toPlainText().strip()
            if original and original!=source.toPlainText():
                shutil.copy2(raw,raw.with_name('before_edit_'+datetime.now().strftime('%H%M%S_%f')+'.html'))
                raw.write_text(source.toPlainText(),encoding='utf8');s['done']=False
            save(self.project/'director.json',self.data);self.populate((str(self.project),self.data))
    def report(self,s):
        self.stage=s;self.live.appendPlainText(s);self.status.setText(s);self.host.note(s)
    def update_time(self):
        if self.job:self.status.setText(f'{self.stage}  ·  {time.monotonic()-self.begin:.0f} s')
    def cancel(self):
        if not self.job:
            if self.host.busy:self.host.stop()
            return
        self.job.requestInterruption()
        if self.job.loading and self.host.session.runtime:self.host.session.runtime.cancelled.set()
        self.report('Stopping after current backend call')
    def go(self,action):
        if self.host.busy:return
        try:
            c=self.config()
            if c['audio'] and 0<c['bpm']<30:raise ValueError('Use Auto or a tempo of at least 30 BPM.')
            if action not in ('new','analyze','plan'):
                saved=self.data['config']
                saved.setdefault('adaptive',False)
                if any(saved[k]!=v for k,v in c.items()):
                    if not any(s['brief'] for s in self.data['scenes']) and all(c[k]==saved[k] for k in c if k!='prompt'):
                        saved['prompt']=c['prompt'];save(self.project/'director.json',self.data)
                    else:raise ValueError('Resume uses saved settings. Reopen director.json or use Create full video for a new run.')
            if action!='analyze' and not c['prompt']:raise ValueError('Enter your direction first.')
            self.host.save_config();self.remember()
            self.job=DirectorJob(self.host,action,c,self.project,self.list.currentRow())
            self.job.review=self.review.isChecked()
            self.rate.clear();self.job.speed.connect(self.rate.setText)
            self.job.progress.connect(self.report);self.job.snapshot.connect(self.populate);self.job.finished.connect(self.finished)
            self.form.setEnabled(False);self.stop.setEnabled(True);self.host.set_busy(True,'Animation Director')
            self.begin=time.monotonic();self.clock.start(500);self.progress.setRange(0,0)
            self.report('Starting Director');self.job.start();C.QTimer.singleShot(0,lambda:self.host.scroll.ensureWidgetVisible(self.stop,10,75))
        except Exception as e:self.report(str(e))
    def finished(self):
        j=self.job;self.job=None;self.clock.stop();self.host.set_busy(False)
        self.form.setEnabled(True);self.stop.setEnabled(False);self.enable()
        if not self.progress.maximum():self.progress.setRange(0,1)
        self.report((j.error or ('Saved '+str(j.movie) if j.movie else ('Plan ready. Edit any scene, then Resume.' if j.action=='plan' else 'Analysis ready. Resume to generate.')))+f' · {time.monotonic()-self.begin:.1f} s')
        if j.movie and getattr(j,'data',None):
            flagged=[str(n) for n,s in enumerate(j.data['scenes'],1) if s.get('review',{}).get('verdict')=='FLAG']
            if flagged:self.report(self.status.text()+' · Check scenes '+', '.join(flagged))
        if j.warning:self.report(j.warning+' · '+self.status.text())
        j.deleteLater()
