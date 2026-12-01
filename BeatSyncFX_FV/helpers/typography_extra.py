"""Timestamp-driven text effects. All drawing uses the shared Qt painter."""
import math
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPainterPath, QPen, QFontMetricsF
from .paint import _font, _text_path, color, clamp, ease_out_cubic, event_fade, _mix, draw_text, pulse
from .audio_reactivity import spectrum_at, energy_at
from .lyric_visibility import active_words


def centered_path(text, family, size):
    path, _, _ = _text_path(text, family, size)
    rect = path.boundingRect()
    path.translate(-rect.center().x(), -rect.center().y())
    return path


def draw_title(p,w,h,t,e,project,kind,base,family,tint,local,d,react,seed,sf):
    text=str(e.get('text','')).strip()
    if not text:return
    strength=clamp(float(e.get('audio_strength',65))/100)
    energy=react*strength
    _,tw,th=_text_path(text,family,base)
    size=base*min(1,w*.86/max(1,tw),h*.65/max(1,th))
    path=centered_path(text,family,size)
    b=path.boundingRect()
    if b.isEmpty():return
    alpha=p.opacity()
    p.setPen(Qt.PenStyle.NoPen)
    if kind=='3D Text Carousel':
        n=max(3,int(e.get('carousel_copies',5)))
        radius=min(w*.35,h*.42)*float(e.get('carousel_radius',65))/100
        vertical=e.get('carousel_axis')=='Vertical'
        phase=math.radians(float(e.get('carousel_speed',65)))*local + .25*energy*math.sin(local*5)
        # Audio modulates ring expansion, not accumulated phase (seek-safe).
        radius*=1+.22*energy
        items=[]
        for i in range(n):
            a=phase+math.tau*i/n; depth=math.cos(a); side=math.sin(a)
            if depth>-.15:items.append((depth,side))
        for depth,side in sorted(items):
            perspective=.65+.35*depth
            p.save();p.translate(0 if vertical else radius*side,radius*side if vertical else 0)
            p.scale(perspective*(1 if vertical else max(.08,depth)),perspective*(max(.08,depth) if vertical else 1))
            p.setOpacity(alpha*(.35+.65*max(0,depth)))
            p.fillPath(path,color(tint));p.restore()
    elif kind=='Electric Text':
        glow=clamp(float(e.get('electric_glow',70))/100)
        for width,opacity in ((12,.08),(7,.15),(3,.38)):
            p.strokePath(path,QPen(color(tint,opacity*glow),max(1,width*sf)))
        p.fillPath(path,color(tint))
        count=max(1,int(e.get('electric_arcs',12)))
        tick=int(local*max(1,float(e.get('electric_rate',18))))
        reach=size*float(e.get('electric_reach',45))/100*(.7+energy)
        polygons=path.toSubpathPolygons()
        edges=[pt for poly in polygons for pt in poly]
        if not edges:return
        for i in range(count):
            k=seed+i*79; a=edges[int(_mix(k,tick)*len(edges))%len(edges)]
            direction=math.tau*_mix(k,tick+1)
            bolt=QPainterPath(a)
            for j in range(1,7):
                f=j/6; jitter=(_mix(k+j*31,tick+2)-.5)*reach*.45*math.sin(math.pi*f)
                bolt.lineTo(a.x()+math.cos(direction)*reach*f-math.sin(direction)*jitter,a.y()+math.sin(direction)*reach*f+math.cos(direction)*jitter)
            p.strokePath(bolt,QPen(color(tint,.25*glow),max(2,7*sf)))
            p.strokePath(bolt,QPen(color('#FFFFFF',.8),max(1,1.4*sf)))
    elif kind=='Audio Wave Typography':
        fm=QFontMetricsF(_font(family,size)); advances=[fm.horizontalAdvance(c) for c in text]
        x=-sum(advances)/2; spectrum=spectrum_at(project.get('audio_envelopes'),t,.08)
        speed=float(e.get('wave_speed',100))/100; height=size*float(e.get('wave_height',65))/100
        source=e.get('wave_source','Spectrum'); tilt=float(e.get('wave_tilt',40))/100
        for i,(ch,advance) in enumerate(zip(text,advances)):
            a=local*5*speed-i*.62; band=clamp(spectrum[min(11,int(i*12/max(1,len(text))))])
            if source=='Selected band':band=energy
            if source=='Sine wave':band=.65+energy*.35
            amount=.12+.88*band
            if not ch.isspace():
                cp=centered_path(ch,family,size);p.save();p.translate(x+advance/2,math.sin(a)*height*amount);p.rotate(math.cos(a)*25*tilt*amount);p.fillPath(cp,color(tint));p.restore()
            x+=advance
    elif kind=='Shutter Slice':
        n=max(2,int(e.get('shutter_count',12))); vertical=e.get('shutter_axis')=='Vertical'
        duration=min(d,max(.05,float(e.get('shutter_time',900))/1000))
        phase=1-ease_out_cubic(local/duration); spread=size*float(e.get('shutter_spread',100))/100
        amplitude=spread*(phase+.45*energy)
        for i in range(n):
            shift=amplitude*(.3+.7*_mix(seed+i,8))*(-1 if i%2 else 1)
            # Clip after translation so each strip actually moves with its own mask.
            p.save();p.translate(0 if vertical else shift,shift if vertical else 0)
            clip=QRectF(b.left()+b.width()*i/n,b.top()-1,b.width()/n+.35,b.height()+2) if vertical else QRectF(b.left()-1,b.top()+b.height()*i/n,b.width()+2,b.height()/n+.35)
            p.setClipRect(clip,Qt.ClipOperation.IntersectClip);p.fillPath(path,color(tint));p.restore()


def draw_video_text(p,w,h,t,e,project):
    text=str(e.get('text','')).strip()
    if not text:return
    source=project.get('_typography_source')
    if source is None or source.isNull():return
    start,end=float(e['start']),float(e['end']);alpha=event_fade(e,t,start,end)*clamp(float(e.get('opacity',100))/100)
    if alpha<=0:return
    sf=min(w/1280,h/720);size=max(8,float(e.get('size',190))*sf)
    path=centered_path(text,e.get('font_family','Anton'),size);b=path.boundingRect()
    if b.isEmpty():return
    from PySide6.QtGui import QTransform
    fit=min(1,w*.92/max(1,b.width()),h*.88/max(1,b.height()))
    tr=QTransform();tr.translate(w*float(e.get('x',50))/100,h*float(e.get('y',50))/100);tr.rotate(float(e.get('rotation',0)));tr.scale(fit,fit);path=tr.map(path)
    outside=QPainterPath();outside.addRect(QRectF(0,0,w,h));outside=outside.subtracted(path)
    band=e.get('audio_react','Off');energy=0 if band=='Off' else energy_at(project.get('audio_envelopes'),t,band,float(e.get('audio_smooth',.12)))*clamp(float(e.get('audio_strength',65))/100)
    zoom=max(1,float(e.get('mask_zoom',100))/100)*(1+.25*energy)
    p.save();p.setOpacity(p.opacity()*alpha);p.fillPath(outside,color('#000000',clamp(float(e.get('mask_darkness',85))/100)))
    p.save();p.setClipPath(path,Qt.ClipOperation.IntersectClip)
    p.drawImage(QRectF((w-w*zoom)/2,(h-h*zoom)/2,w*zoom,h*zoom),source);p.restore()
    outline=float(e.get('mask_outline',2))*sf
    if outline>0:p.strokePath(path,QPen(color(e.get('color','#FFFFFF')),outline))
    p.restore()


def draw_lyric(p,w,h,t,project,o,style):
    words=active_words(project.get('words',[]),t)
    if not words:return
    word=max(words,key=lambda wd:float(wd['t0']));text=str(word.get('w','')).strip()
    if not text:return
    start,end=float(word['t0']),float(word['t1']);phase=clamp((t-start)/max(.001,end-start))
    fam=o.get('lyric_font','Anton');tint=o.get('highlight_color','#D9FA37');normal=o.get('lyric_color','#F8F9FF')
    if style=='Screen Takeover':text=text.upper()
    size=max(12,float(o.get('lyric_size',72))*min(w/1280,h/720));_,tw,th=_text_path(text,fam,size)
    beat,_=pulse(t,float(project.get('bpm',120)),float(project.get('t0',0)),.18)
    # Uses existing lyric size as a multiplier, with frame-fitting at nominal size.
    fit=min(4,w*.88/max(1,tw),h*.72/max(1,th)); tilt=(_mix(int(start*1000),7)-.5)*18
    if style=='Screen Takeover':
        scale=fit*(.55+.45*ease_out_cubic(phase/.20))*(1+.18*beat)
        draw_text(p,text.upper(),w/2,h/2,size,fam,tint,scale=scale,tilt=tilt*(1-ease_out_cubic(phase/.3)))
    else:
        scale=fit*(.10+1.15*phase**1.65)
        for i in range(3,0,-1):
            draw_text(p,text,w/2,h/2,size,fam,normal,opacity=.12*i/3,scale=max(.05,scale*(1-i*.17)),tilt=tilt)
        draw_text(p,text,w/2,h/2,size,fam,tint,scale=scale*(1+.12*beat),tilt=tilt)
