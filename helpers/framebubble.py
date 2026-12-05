#!/usr/bin/env python3
"""FrameBubble — standalone FrameVision Pygame bubble shooter.
Install as helpers/framebubble.py; no external art or new dependencies.
"""
import json
import math
import random
from pathlib import Path
import pygame as pg

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / 'presets' / 'setsave' / 'bubblescore.json'
SETTINGS = SCORES.with_name('bubble_settings.json')
AIM_MODES = ('Long', 'Normal', 'Off')
W,H = 1280,720
FPS=60
R=22
DX=44
DY=math.sqrt(3)*R
LEFT,RIGHT,TOP=300,980,110
COLS=15
GUN=pg.Vector2(640,650)
LIMIT=585
COLORS=[(239,73,91),(65,160,250),(80,210,119),(250,204,62),(177,100,245),(255,145,52)]

class Board:
    def __init__(self):
        self.cells={}
        self.offset=0
    def valid(self,k):
        r,c=k
        return r>=0 and 0<=c<COLS-(r%2)
    def pos(self,k):
        r,c=k
        return pg.Vector2(LEFT+R+10+c*DX+(r%2)*R, TOP+R+r*DY+self.offset)
    def neighbors(self,k):
        r,c=k
        return [v for v in [(r,c-1),(r,c+1),(r-1,c),(r+1,c),(r-1,c+(1 if r%2 else -1)),(r+1,c+(1 if r%2 else -1))] if self.valid(v)]
    def flood(self,starts,color=None):
        seen=set(); stack=list(starts)
        while stack:
            k=stack.pop()
            if k in seen or k not in self.cells or (color is not None and self.cells[k]!=color): continue
            seen.add(k); stack.extend(self.neighbors(k))
        return seen
    def snap(self,p,hit=None):
        candidates= self.neighbors(hit) if hit is not None else [(0,c) for c in range(COLS)]
        empty=[k for k in candidates if k not in self.cells and self.valid(k)]
        return min(empty,key=lambda k:self.pos(k).distance_squared_to(p)) if empty else None
    def resolve(self,k,color):
        self.cells[k]=color
        match=self.flood([k],color)
        if len(match)<3: return [],[]
        popped=[(self.pos(v),self.cells.pop(v)) for v in match]
        anchored=self.flood([v for v in self.cells if v[0]==0])
        dropped=[(self.pos(v),self.cells.pop(v)) for v in list(self.cells) if v not in anchored]
        return popped,dropped

class Game:
    def __init__(self):
        pg.init(); pg.display.set_caption('FrameBubble')
        dw,dh=pg.display.get_desktop_sizes()[0]
        self.screen=pg.display.set_mode((min(W,max(640,dw-80)),min(H,max(360,dh-120))),pg.RESIZABLE)
        self.canvas=pg.Surface((W,H)); self.clock=pg.time.Clock()
        self.font=pg.font.SysFont('consolas',23); self.small=pg.font.SysFont('consolas',17); self.big=pg.font.SysFont('consolas',48,bold=True)
        self.sprites=[self.make_bubble(c) for c in COLORS]
        self.bgfiles=[]
        for folder in (ROOT/'presets'/'startup',ROOT/'preset'/'startup'):
            if folder.is_dir(): self.bgfiles.extend(p for p in folder.iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg','.bmp','.webp'))
            if self.bgfiles: break
        self.bgpath=None; self.bg=None; self.running=True
        self.aim_mode=self.load_aim_mode(); self.scores=self.load_scores(); self.reset(); self.state='menu'
    def load_aim_mode(self):
        try:
            mode=json.loads(SETTINGS.read_text(encoding='utf-8')).get('aim_line')
            if mode in AIM_MODES: return mode
        except (OSError,ValueError,TypeError,AttributeError): pass
        return 'Long'
    def cycle_aim_mode(self):
        self.aim_mode=AIM_MODES[(AIM_MODES.index(self.aim_mode)+1)%len(AIM_MODES)]
        try:
            SETTINGS.parent.mkdir(parents=True,exist_ok=True)
            tmp=SETTINGS.with_suffix('.tmp')
            tmp.write_text(json.dumps({'aim_line':self.aim_mode},indent=2),encoding='utf-8')
            tmp.replace(SETTINGS)
        except OSError as e: print('FrameBubble settings save:',e)
    def load_scores(self):
        try:
            a=json.loads(SCORES.read_text(encoding='utf-8'))
            return sorted([v for v in a if isinstance(v,dict) and isinstance(v.get('score'),int)],key=lambda v:v['score'],reverse=True)[:10]
        except (OSError,ValueError,TypeError): return []
    def save_score(self):
        if self.saved or not self.score: return
        self.saved=True; self.scores.append({'score':self.score,'level':self.level}); self.scores.sort(key=lambda v:v['score'],reverse=True); self.scores=self.scores[:10]
        try:
            SCORES.parent.mkdir(parents=True,exist_ok=True); tmp=SCORES.with_suffix('.tmp'); tmp.write_text(json.dumps(self.scores,indent=2),encoding='utf-8'); tmp.replace(SCORES)
        except OSError as e: print('FrameBubble score save:',e)
    def make_bubble(self,color):
        s=pg.Surface((2*R+2,2*R+2),pg.SRCALPHA); center=(R+1,R+1)
        pg.draw.circle(s,tuple(int(x*.45) for x in color),center,R)
        for radius in range(R-2,0,-1):
            f=1-radius/R; shade=tuple(min(255,int(x*(.86+.25*f)+35*f)) for x in color)
            pg.draw.circle(s,shade,(R+1-int(f*4),R+1-int(f*5)),radius)
        pg.draw.ellipse(s,(255,255,255,155),(10,7,13,7)); return s
    def background(self):
        choices=[p for p in self.bgfiles if p!=self.bgpath] or self.bgfiles[:]; random.shuffle(choices); self.bg=None
        for p in choices:
            try:
                img=pg.image.load(str(p)).convert(); w,h=img.get_size(); scale=max(W/w,H/h); img=pg.transform.smoothscale(img,(int(w*scale),int(h*scale))); img.set_alpha(85)
                self.bg=pg.Surface((W,H)); self.bg.fill((12,14,24)); self.bg.blit(img,((W-img.get_width())//2,(H-img.get_height())//2)); self.bgpath=p; break
            except (pg.error,OSError): continue
    def reset(self):
        self.level=1; self.score=0; self.saved=False; self.particles=[]; self.state='play'; self.new_level()
    def new_level(self):
        self.board=Board(); self.misses=0; self.combo=0; self.shot=None; self.swapped=False; self.banner=1.5; self.background()
        n=min(6,3+(self.level-1)//2); rows=min(8,4+(self.level-1)//2)
        for r in range(rows):
            for c in range(COLS-r%2):
                k=(r,c); near=[self.board.cells[v] for v in self.board.neighbors(k) if v in self.board.cells]
                self.board.cells[k]=random.choice(near) if near and random.random()<.38 else random.randrange(n)
        self.current=self.pick(); self.next=self.pick(); self.notice=''
    def pick(self): return random.choice(sorted(set(self.board.cells.values()))) if self.board.cells else 0
    def mouse(self):
        x,y=pg.mouse.get_pos(); w,h=self.screen.get_size(); scale=min(w/W,h/H); return pg.Vector2((x-(w-W*scale)/2)/scale,(y-(h-H*scale)/2)/scale)
    def direction(self):
        d=self.mouse()-GUN; a=math.atan2(d.x,max(1,-d.y)); a=max(-1.30,min(1.30,a)); return pg.Vector2(math.sin(a),-math.cos(a))
    def fire(self):
        if self.shot is None and self.banner<=0:
            self.shot=[GUN.copy(),self.direction()*1050,self.current]; self.swapped=False
    def finish(self,p,hit):
        k=self.board.snap(p,hit); color=self.shot[2]; self.shot=None
        if k is None: self.lose(); return
        popped,dropped=self.board.resolve(k,color)
        if popped:
            self.combo+=1; self.score+=(len(popped)*10+len(dropped)*25)*min(5,self.combo); self.notice=f'COMBO x{min(5,self.combo)}' if self.combo>1 else 'POP!'
            for pos,c in popped:
                for _ in range(7):
                    a=random.random()*math.tau; v=random.uniform(65,230); self.particles.append([pos.copy(),pg.Vector2(math.cos(a)*v,math.sin(a)*v),c,.55,False])
            for pos,c in dropped: self.particles.append([pos,pg.Vector2(random.uniform(-75,75),-70),c,1.3,True])
            self.particles=self.particles[-450:]
        else:
            self.combo=0; self.misses+=1; self.notice=''
            if self.misses>=self.miss_limit(): self.board.offset+=DY; self.misses=0; self.notice='CEILING DOWN!'
        if not self.board.cells:
            self.score+=250*self.level; self.level+=1; self.new_level(); return
        if any(self.board.pos(v).y+R>=LIMIT for v in self.board.cells): self.lose(); return
        available=set(self.board.cells.values()); self.current=self.next if self.next in available else self.pick(); self.next=self.pick()
    def miss_limit(self): return max(3,6-(self.level-1)//3)
    def lose(self): self.state='over'; self.save_score()
    def update(self,dt):
        self.banner=max(0,self.banner-dt)
        if self.shot:
            p,v,c=self.shot
            # Small substeps prevent tunneling through bubbles at low frame rates.
            steps=max(1,math.ceil(v.length()*dt/7))
            for _ in range(steps):
                p+=v*(dt/steps)
                if p.x<LEFT+R: p.x=2*(LEFT+R)-p.x; v.x=abs(v.x)
                if p.x>RIGHT-R: p.x=2*(RIGHT-R)-p.x; v.x=-abs(v.x)
                hit=min(self.board.cells,key=lambda k:self.board.pos(k).distance_squared_to(p),default=None)
                if hit is not None and self.board.pos(hit).distance_squared_to(p)<=(2*R-1)**2: self.finish(p,hit); break
                if p.y<=TOP+R+self.board.offset: self.finish(p,None); break
        for q in self.particles:
            q[0]+=q[1]*dt; q[1].y+=650*dt; q[3]-=dt
        self.particles=[q for q in self.particles if q[3]>0 and q[0].y<H+R]
    def text(self,t,x,y,font=None,color=(235,240,250),center=False):
        s=(font or self.font).render(str(t),True,color); self.canvas.blit(s,s.get_rect(center=(x,y)) if center else (x,y))
    def bubble(self,p,c): self.canvas.blit(self.sprites[c],self.sprites[c].get_rect(center=(round(p[0]),round(p[1]))))
    def buttons(self):
        if self.state=='menu': return [('Start game','start',(490,300,300,52)),('How to play','info',(490,365,300,52)),(f'Aim line: {self.aim_mode}','aim',(490,430,300,52)),('Exit','exit',(490,495,300,52))]
        if self.state=='info': return [('Back','menu',(490,550,300,52))]
        if self.state=='over': return [('Play again','start',(490,365,300,52)),('Main menu','menu',(490,430,300,52))]
        if self.state=='pause': return [('Resume','resume',(490,330,300,52)),(f'Aim line: {self.aim_mode}','aim',(490,395,300,52)),('Main menu','menu',(490,460,300,52))]
        return [('Pause','pause',(1050,600,170,42)),('Menu','menu',(1050,650,170,42))]
    def action(self,a):
        if a=='start': self.reset()
        elif a=='exit': self.running=False
        elif a=='resume': self.state='play'
        elif a=='aim': self.cycle_aim_mode()
        else: self.state=a
    def event(self,e):
        if e.type==pg.QUIT: self.running=False
        elif e.type==pg.KEYDOWN:
            if e.key==pg.K_ESCAPE:
                if self.state=='play': self.state='pause'
                elif self.state=='pause': self.state='play'
                elif self.state=='menu': self.running=False
                else: self.state='menu'
            elif e.key==pg.K_p and self.state in ('play','pause'): self.state='pause' if self.state=='play' else 'play'
            elif e.key==pg.K_RETURN and self.state in ('menu','over'): self.reset()
            elif self.state=='play':
                if e.key==pg.K_SPACE: self.fire()
                elif e.key==pg.K_TAB: self.swap()
        elif e.type==pg.MOUSEBUTTONDOWN:
            if e.button==1:
                for _,a,r in self.buttons():
                    if pg.Rect(r).collidepoint(self.mouse()): self.action(a); return
                if self.state=='play' and LEFT<=self.mouse().x<=RIGHT: self.fire()
            elif e.button==3 and self.state=='play': self.swap()
    def swap(self):
        if self.shot is None and not self.swapped: self.current,self.next=self.next,self.current; self.swapped=True
    def draw(self):
        s=self.canvas; s.fill((12,14,24))
        if self.bg: s.blit(self.bg,(0,0))
        self.text('FRAMEBUBBLE',640,45,self.big,center=True)
        if self.state in ('play','pause','over'):
            pg.draw.rect(s,(90,110,145),(LEFT,TOP,RIGHT-LEFT,LIMIT-TOP),2,border_radius=8)
            for x in range(LEFT,RIGHT,18): pg.draw.line(s,(210,82,91),(x,LIMIT),(min(x+9,RIGHT),LIMIT),2)
            pg.draw.line(s,(145,160,190),(LEFT,TOP+self.board.offset),(RIGHT,TOP+self.board.offset),3)
            for k,c in self.board.cells.items(): self.bubble(self.board.pos(k),c)
            for p,v,c,l,fall in self.particles:
                if fall: self.bubble(p,c)
                else: pg.draw.circle(s,COLORS[c],(int(p.x),int(p.y)),max(1,int(l*8)))
            self.text('SCORE',42,130); self.text(self.score,42,165,self.big); self.text(f'Level {self.level}',42,235); self.text(f'Combo x{min(5,self.combo)}',42,278)
            self.text('Misses until drop',42,340,self.small)
            for i in range(self.miss_limit()): pg.draw.circle(s,(240,100,110) if i<self.misses else (80,95,120),(54+26*i,380),9)
            self.text('NEXT',1070,145); self.bubble((1100,210),self.next); self.text('Right click / Tab',1010,250,self.small); self.text('Swap once per shot',1010,276,self.small)
            self.text('HIGH SCORES',1010,335)
            for i,v in enumerate(self.scores[:8]): self.text(f'{i+1:2}. {v["score"]:7}',1010,370+i*25,self.small)
            if self.shot: self.bubble(self.shot[0],self.shot[2])
            else:
                d=self.direction(); p=GUN.copy()
                for i in range(1, {'Long':80, 'Normal':13, 'Off':1}[self.aim_mode]):
                    p+=d*13
                    if p.x<LEFT+R: p.x=2*(LEFT+R)-p.x; d.x=abs(d.x)
                    if p.x>RIGHT-R: p.x=2*(RIGHT-R)-p.x; d.x=-abs(d.x)
                    if p.y<=TOP+R+self.board.offset or any(self.board.pos(k).distance_squared_to(p)<(2*R)**2 for k in self.board.cells): break
                    if i%2==0: pg.draw.circle(s,(190,205,225),(round(p.x),round(p.y)),3)
                self.bubble(GUN,self.current)
            self.text(self.notice,640,695,self.small,center=True)
            if self.banner>0: self.text(f'LEVEL {self.level}',640,480,self.big,center=True)
        if self.state!='play':
            overlay=pg.Surface((W,H),pg.SRCALPHA); overlay.fill((8,10,20,205)); s.blit(overlay,(0,0)); self.text('FRAMEBUBBLE',640,120,self.big,center=True)
            if self.state=='menu': self.text('Match three. Drop clusters. Clear the frames.',640,220,center=True)
            elif self.state=='pause': self.text('PAUSED',640,240,self.big,center=True)
            elif self.state=='over': self.text(f'GAME OVER  |  Score {self.score}  |  Level {self.level}',640,250,center=True)
            elif self.state=='info':
                for i,t in enumerate(['Aim with mouse. Left click or Space to shoot.','Bounce shots off the side walls. Match 3 or more.','Disconnected bubbles fall for bonus points.','Right click or Tab swaps current and next bubble once per shot.','Missed matches lower the ceiling after several shots.','Clear the board to unlock the next background and level.','P or Escape pauses. Aim line: Long / Normal / Off.']): self.text(t,640,210+i*40,center=True)
        for label,a,r in self.buttons():
            rect=pg.Rect(r); pg.draw.rect(s,(54,76,108) if rect.collidepoint(self.mouse()) else (32,43,65),rect,border_radius=9); pg.draw.rect(s,(110,135,170),rect,1,border_radius=9); self.text(label,*rect.center,center=True)
        w,h=self.screen.get_size(); scale=min(w/W,h/H); size=(max(1,int(W*scale)),max(1,int(H*scale))); self.screen.fill((0,0,0)); self.screen.blit(s if size==(W,H) else pg.transform.scale(s,size),((w-size[0])//2,(h-size[1])//2)); pg.display.flip()
    def run(self):
        try:
            while self.running:
                dt=min(.05,self.clock.tick(FPS)/1000)
                for e in pg.event.get(): self.event(e)
                if self.state=='play': self.update(dt)
                self.draw()
        finally: pg.quit()

def main(): Game().run()
if __name__=='__main__': main()
