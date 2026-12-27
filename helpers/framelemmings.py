#!/usr/bin/env python3
"""FrameLemmings Stage 3 — an original, standalone FrameVision puzzle platformer.
Install in helpers/. Pygame is needed only for the GUI; --self-test tests the
simulation without Pygame. All art is original and replaceable. No downloads.
"""
from __future__ import annotations
import json, math, random, sys, os
from dataclasses import dataclass, replace
import tempfile
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'assets' / 'lemmings'
SAVE = ROOT / 'presets' / 'setsave' / 'lemmings_progress.json'
SCORES = ROOT / 'presets' / 'setsave' / 'lemscores.json'
W, H, WORLD_H, TOP = 640, 360, 264, 32
TICK = 30
SKILLS = ('Climb','Float','Bomb','Block','Build','Bash','Mine','Dig')
SHORT = ('CLIMB','FLOAT','BOMB','BLOCK','BUILD','BASH','MINE','DIG')
DESCRIPTIONS = (
    'Climber: permanently climbs vertical walls.',
    'Floater: permanently survives long falls.',
    'Bomber: explodes after five seconds; destroys soft terrain.',
    'Blocker: turns approaching walkers around. Bomb to remove.',
    'Builder: builds a 12-step staircase; can be reassigned.',
    'Basher: tunnels horizontally through soft terrain.',
    'Miner: digs a diagonal tunnel downwards.',
    'Digger: digs straight down through soft terrain.',
)
# Terrain materials: 1 earth, 2 rock, 3 steel, 4 brick, 5 staircase.
EARTH, ROCK, STEEL, BRICK, STEP, RIGHT, LEFT = 1,2,3,4,5,6,7

@dataclass(frozen=True)
class Level:
    name: str; category: str; width: int; spawn: tuple; exit: tuple
    total: int; required: int; seconds: int; rate: int
    skills: tuple; rects: tuple; hazards: tuple; hint: str
    extra_spawns: tuple=(); extra_exits: tuple=()

# Rectangles are x,y,width,height,material. Entrances and exits are feet coordinates.
# A hazard is x,y,w,h,kind. All layouts are independent and original.
def L(name, cat, spawn, exit, total, need, skills, rects, hint, hazards=(), width=640, seconds=150, rate=45):
    return Level(name,cat,width,spawn,exit,total,need,seconds,rate,tuple(skills),tuple(rects),tuple(hazards),hint)
def floor(x=0,y=200,w=640,mat=EARTH): return (x,y,w,WORLD_H-y,mat)
LEVELS = [
 L('The First Frame','Fun',(45,199,1),(570,199),20,15,(0,0,0,2,4,3,0,0),[floor(0,200,245),floor(279,200,361),(420,157,24,43,ROCK)], 'Build at the gap, then Bash just before the wall.',[(245,237,34,27,'water')],seconds=300),
 L('A Wall of Trouble','Fun',(55,199,1),(570,199),16,14,(0,0,0,0,0,3,0,0),[floor(),(235,157,24,43,ROCK)], 'Select Bash (6), then click a walker just before the rock wall.'),
 L('Mind the Gap','Fun',(50,199,1),(570,199),16,14,(0,0,0,0,5,0,0,0),[floor(0,200,245),floor(279,200,361)], 'Build (5) at the left lip of the gap. A bridge lasts twelve steps.',[(245,237,34,27,'water')]),
 L('Wrong Way!','Fun',(145,199,-1),(568,199),16,14,(0,0,0,2,0,0,0,0),[floor(90,200,550)], 'Block (4) the first walker before the left edge; the others turn back.',[(0,236,90,28,'water')]),
 L('The Long Drop','Fun',(65,89,1),(570,199),12,10,(0,12,0,0,0,0,0,0),[(0,90,170,18,ROCK),floor()], 'Give each walker Float (2) before the cliff. Unprotected falls are fatal.',rate=62),
 L('Up the Wall','Fun',(60,199,1),(570,159),12,10,(12,0,0,0,0,0,0,0),[floor(),floor(255,160,385,ROCK)], 'Give each walker Climb (1) before the high wall.',rate=58),
 L('Down to Business','Tricky',(55,129,1),(570,179),20,17,(0,0,0,0,0,0,0,4),[(0,130,320,14,EARTH),(300,70,20,60,STEEL),floor(0,180)], 'Dig (8) through the upper platform. The lower path passes under the steel.'),
 L('A Sloping Solution','Tricky',(55,149,1),(570,209),20,17,(0,0,0,0,0,0,4,0),[(0,150,280,35,ROCK),(225,100,20,50,STEEL),floor(0,210)], 'Mine (7) diagonally from around x=150, before the steel wall.'),
 L('One for the Team','Tricky',(55,199,1),(570,199),18,15,(0,0,2,2,0,0,0,0),[floor(mat=STEEL),(262,181,9,19,BRICK)], 'Block the leader next to the thin brick wall, then Bomb (3) that blocker. Steel survives.'),
 L('Two Bridges Too Far','Tricky',(55,199,1),(570,199),24,21,(0,0,0,0,8,0,0,0),[floor(0,200,196),floor(228,200,158),floor(419,200,221)], 'Two water gaps. Build near each lip; a missed bridge costs lives.',[(196,235,32,29,'water'),(386,235,33,29,'water')]),
 L('Through the Mountain','Taxing',(45,209,1),(735,209),28,24,(0,0,0,1,3,5,0,0),[floor(0,210,800),(170,150,38,60,ROCK),(390,155,44,55,BRICK),(595,148,34,62,ROCK)], 'Bash three walls. Scroll right (arrows or minimap) to see the exit.',width=800,seconds=180),
 L('Crossing the Furnace','Taxing',(45,199,1),(735,199),30,26,(0,0,0,2,7,3,0,0),[floor(0,200,210),floor(245,200,245),(335,155,26,45,ROCK),floor(522,200,278)], 'Bridge the lava, bash the wall, then bridge the second gap.',[(210,230,35,34,'lava'),(490,230,32,34,'lava')],width=800,seconds=180),
 L('The Upper Route','Taxing',(50,134,1),(735,205),26,22,(0,0,0,0,4,3,0,4),[(0,135,260,14,ROCK),(240,78,20,57,STEEL),floor(0,180,340),floor(372,206,428),(515,163,26,43,BRICK)], 'Dig to the middle shelf, build across the gap, then bash the wall.',[(340,240,32,24,'water')],width=800,seconds=180),
 L('The Last Wall','Mayhem',(55,199,1),(875,199),36,30,(0,0,3,3,6,5,0,0),[floor(0,200,300,STEEL),floor(334,200,566,STEEL),(210,156,24,44,ROCK),(485,181,9,19,BRICK),(700,151,35,49,ROCK)], 'Bash, bridge, bomb the thin wall (or use a spare basher), then bash again.',[(300,236,34,28,'lava')],width=900,seconds=210),
 L('The Great Escape','Mayhem',(55,109,1),(935,194),40,34,(0,0,2,3,8,6,2,5),[(0,110,240,15,ROCK),(220,52,20,58,STEEL),floor(0,155,315),floor(347,175,220),(465,127,30,48,ROCK),floor(600,195,380),(760,145,35,50,BRICK)], 'Dig, cross two gaps, and tunnel through both walls. Use the camera and pause.',[(315,240,32,24,'water'),(567,242,33,22,'lava')],width=980,seconds=240),
]

# The 15 original records keep their indices. New levels have stable IDs 15–39.
# Explicit puzzle blueprints: (kind, position, width, optional height/drop).
# G=gap, W=wall, O=one-way wall, B=thin bomb wall, D=dig down, M=mine down.
EXTRA_POLICIES=[]
def extra(name,cat,ops, *, total=24, need=None, rate=95, seconds=240, reverse=False, extra_spawn=False, exit_alt=False, trap=False, spare=0):
    width=max(640,ops[-1][1]+ops[-1][2]+135); y=180; start=0; rects=[]; hazards=[]; policy=[]; stock=[0]*8
    for kind,x,w,*args in ops:
        h=args[0] if args else 40
        if kind=='G':
            rects.append(floor(start,y,x-start)); hazards.append((x,239,w,25,'lava' if x%2 else 'water')); start=x+w
            policy.append(('Build',x-6,y-1)); stock[4]+=1
        elif kind in ('W','O','B'):
            mat=ROCK if kind=='W' else RIGHT if kind=='O' else BRICK
            rects.append((x,y-h,w,h,mat))
            if kind=='B':
                policy.extend([('Block',x-4,y-1),('Bomb',x-4,y-1)]); stock[3]+=1; stock[2]+=1
            else: policy.append(('Bash',x-5,y-1)); stock[5]+=1
        elif kind in ('D','M'):
            # Upper shelf ends against a steel stop; route goes below it.
            rects.append((start,y,x+w-start,14 if kind=='D' else 24,EARTH if kind=='D' else ROCK))
            rects.append((x+w-16,y-55,16,55,STEEL)); policy.append(('Dig' if kind=='D' else 'Mine',x-65,y-1)); stock[7 if kind=='D' else 6]+=1
            start=x-90; y+=h
        elif kind=='T':
            # Timed crusher, crossed by going underneath a diggable shelf.
            rects.append((start,y,x+w-start,14,EARTH)); hazards.append((x,y-24,w,24,'crusher'))
            rects.append((x+w-12,y-50,12,50,STEEL)); policy.append(('Dig',x-65,y-1)); stock[7]+=1; start=x-90; y+=h
    rects.append(floor(start,y,width-start,STEEL if any(o[0]=='B' for o in ops) and not any(o[0] in ('D','M','T') for o in ops) else EARTH))
    # Thin bomb walls need an indestructible walking surface at their feet.
    for kind,x,w,*_ in ops:
        if kind=='B':
            yy=next((py for sk,px,py in policy if sk=='Block' and px==x-4),y-1)+1
            rects.append((x-24,yy,w+48,5,STEEL))
    for i,n in enumerate(stock):
        if n: stock[i]+=spare
    spawn=(45,179,1); end=(width-45,y-1); spawns=((75,179,1),) if extra_spawn else (); exits=((width-30,y-1),) if exit_alt else ()
    if reverse:
        rects=[(width-x-w,yy,w,h,LEFT if m==RIGHT else m) for x,yy,w,h,m in rects]
        hazards=[(width-x-w,yy,w,h,k) for x,yy,w,h,k in hazards]
        spawn=(width-1-spawn[0],spawn[1],-1); end=(width-1-end[0],end[1]); spawns=tuple((width-1-x,yy,-1) for x,yy,_ in spawns); exits=tuple((width-1-x,yy) for x,yy in exits)
        policy=[(sk,width-1-x,yy) for sk,x,yy in policy]
    EXTRA_POLICIES.append(policy)
    return replace(L(name,cat,spawn,end,total,need if need is not None else total-3,stock,rects,'Plan the route; inspect the terrain and conserve skills.',hazards,width=width,seconds=seconds,rate=rate),extra_spawns=spawns,extra_exits=exits)

LEVELS += [
 extra('The Return Journey','Mayhem',[('W',200,26),('G',390,34),('W',560,24)],reverse=True,spare=1),
 extra('Twin Hatches','Mayhem',[('G',220,30),('W',410,28),('G',620,32)],extra_spawn=True,exit_alt=True,spare=1),
 extra('The Iron Gate','Mayhem',[('O',230,26),('G',430,34),('W',625,40)],spare=1),
 extra('Below the Crusher','Mayhem',[('T',260,55,44),('W',470,26),('G',640,30)],spare=1),
 extra('The Last Crossing','Mayhem',[('D',230,65,42),('G',420,34),('W',610,32),('G',795,33)],total=32,spare=1),
 # Veteran campaign: no free walks or isolated single-skill training stages.
 extra('No Room for Error','Taxing',[('G',185,32),('O',355,24),('G',535,34)],total=24,need=21),
 extra('Turn the Tables','Taxing',[('W',155,24),('G',310,34),('O',480,32)],reverse=True,need=21),
 extra('Down and Out','Taxing',[('D',240,60,46),('W',430,32),('G',600,32)],need=21),
 extra('The Sacrifice','Taxing',[('B',210,9,19),('G',410,34),('O',590,28)],rate=95,need=23),
 extra('Two Streams','Taxing',[('W',195,36),('G',385,33),('O',565,24)],extra_spawn=True,need=21,rate=95),
 extra('Under Pressure','Mayhem',[('T',235,65,42),('G',435,34),('O',620,32)],need=21),
 extra('Back to the Depths','Mayhem',[('D',245,55,40),('O',445,28),('G',630,31)],reverse=True,need=21),
 extra('Fault Lines','Mayhem',[('M',245,65,44),('G',435,30),('W',615,30)],need=21),
 extra('The Furnace Run','Mayhem',[('G',197,34),('W',350,35),('G',531,35),('O',720,25)],need=21),
 extra('Double or Nothing','Mayhem',[('B',210,9,19),('W',365,26),('G',540,32),('B',720,9,19)],need=20,rate=95),
 extra('Steel and Stone','Extreme',[('O',165,40),('W',325,30),('G',505,34),('O',700,35)],reverse=True,need=21),
 extra('The High Road','Extreme',[('M',250,65,46),('O',450,32),('G',635,34),('W',825,26)],need=21),
 extra('Silent Machinery','Extreme',[('T',260,60,44),('O',460,30),('G',650,34),('W',820,28)],reverse=True,need=21),
 extra('The Long March','Extreme',[('G',190,32),('W',365,30),('G',540,34),('O',730,35),('G',920,30)],total=32,need=28,extra_spawn=True,rate=95),
 extra('Two Ways Home','Extreme',[('D',250,60,44),('G',450,33),('O',625,30),('G',810,32)],total=30,need=26,exit_alt=True),
 extra('Bridge of Doubt','Insanity',[('G',170,34),('G',320,32),('O',485,35),('G',665,33),('W',850,24)],reverse=True,need=21),
 extra('Beneath the Iron','Insanity',[('M',245,65,44),('G',435,34),('O',615,32),('G',795,34),('W',965,30)],need=21),
 extra('The Demolition Crew','Insanity',[('B',190,9,19),('O',370,25),('G',545,33),('B',725,9,19),('G',900,31)],total=32,need=26,rate=95),
 extra('Machine Room','Insanity',[('T',250,65,45),('G',450,32),('O',625,40),('G',805,33),('W',985,32)],total=32,need=28,extra_spawn=True,rate=95),
 extra('Veterans Only','Insanity',[('D',250,65,44),('O',440,35),('G',620,34),('B',800,9,19),('G',980,34),('W',1160,38)],total=36,need=31,rate=95,seconds=300,reverse=True,exit_alt=True),
]

# Handcrafted branch layouts, with independently solved entrances/routes.
LEVELS[16]=replace(L('Twin Hatches','Mayhem',(45,199,1),(390,199),24,21,(0,0,0,0,3,3,0,0),
 [floor(0,200,125),floor(157,200,490),floor(680,200,120),(220,155,28,45,ROCK),(555,155,32,45,ROCK)],
 'Both groups must cross a gap and tunnel toward the middle.',[(125,240,32,24,'water'),(647,240,33,24,'lava')],width=800,rate=95,seconds=240),extra_spawns=((755,199,-1),))
EXTRA_POLICIES[1]=[('Build',119,199),('Build',686,199),('Bash',215,199),('Bash',590,199)]
LEVELS[24]=replace(L('Two Streams','Taxing',(45,129,1),(385,176),24,23,(0,0,0,0,0,1,0,1),
 [(0,130,320,14,EARTH),(300,70,20,60,STEEL),floor(0,177,800),(520,136,27,41,RIGHT)],
 'Two entrances, one exit. Follow the arrows and find a way down.',width=800,rate=95,seconds=240),extra_spawns=((755,176,-1),))
# The right-hand group faces left, so the directional wall must permit leftward bashing.
LEVELS[24]=replace(LEVELS[24],rects=tuple((*r[:4],LEFT if r[4]==RIGHT else r[4]) for r in LEVELS[24].rects))
EXTRA_POLICIES[9]=[('Dig',145,129),('Bash',550,176)]
LEVELS[34]=replace(L('Two Ways Home','Extreme',(320,199,1),(730,199),30,26,(0,0,0,1,1,1,0,0),
 [floor(0,200,190),floor(222,200,273),floor(528,200,272),(105,156,25,44,ROCK),(395,153,29,47,ROCK)],
 'One set of tools, two possible exits. Choose a route for the whole crew.',[(190,237,32,27,'water'),(495,237,33,27,'lava')],width=800,rate=95,seconds=240),extra_exits=((45,199),))
EXTRA_POLICIES[19]=[('Bash',390,199),('Build',489,199)]

LEVELS[27]=L('Fault Lines','Mayhem',(45,69,1),(755,199),18,17,(0,18,0,0,1,1,0,0),
 [(0,70,185,18,ROCK),floor(0,200,420),floor(453,200,347),(305,155,27,45,RIGHT)],
 'A dangerous drop, directional rock and a water gap. No spare bridge.',[(420,240,33,24,'water')],width=800,rate=95,seconds=240)
EXTRA_POLICIES[12]=[('FloatAll',0,0),('Bash',300,199),('Build',414,199)]
LEVELS[30]=L('Steel and Stone','Extreme',(310,129,-1),(825,179),24,21,(0,0,0,1,1,1,0,1),
 [(160,130,280,14,EARTH),(420,75,20,55,STEEL),floor(150,180,510),floor(693,180,207),(520,137,30,43,RIGHT)],
 'Wrong direction, an upper shelf and a narrow skill budget. Plan before the first drop.',[(0,175,150,89,'water'),(660,235,33,29,'lava')],width=900,rate=95,seconds=240)
EXTRA_POLICIES[15]=[('Block',240,129),('Dig',350,129),('Bash',515,179),('Build',654,179)]
LEVELS[31]=L('The High Road','Extreme',(45,69,1),(765,149),18,17,(18,18,0,0,1,0,0,0),
 [(0,70,180,14,ROCK),floor(0,180,400),floor(400,150,180,ROCK),floor(613,150,187,ROCK)],
 'Survive the long drop, scale the high rock and cross the chasm.',[(580,235,33,29,'water')],width=800,rate=95,seconds=240)
EXTRA_POLICIES[16]=[('FloatAll',0,0),('ClimbAll',0,0),('Build',574,149)]
LEVELS[20]=replace(LEVELS[20],required=24)
LEVELS[21]=replace(LEVELS[21],required=24)

# Tutorial stages reuse proven training layouts, without touching numbered scores.
TUTORIALS = [
 L('Meet the lemmings','Academy',(45,199,1),(190,199),4,4,(0,0,0,0,0,0,0,0),[floor()], 'They walk automatically. Press F for faster play.'),
 *[LEVELS[i] for i in (3,2,1,6,7,5,4,8)],
]
TUTORIAL_HINTS = [
 ('Watch the crew walk to the exit.','Try F to change speed; Space pauses.'),
 ('Press 4 or click BLOCK.','Click the first walker at the gold arrow.'),
 ('Press 5 or click BUILD.','Click a walker just before the water gap.'),
 ('Press 6 or click BASH.','Click a walker just before the rock wall.'),
 ('Press 8 or click DIG.','Click a walker on the upper platform.'),
 ('Press 7 or click MINE.','Click a walker at the gold arrow.'),
 ('Press 1 or click CLIMB.','Assign every walker before the tall wall.'),
 ('Press 2 or click FLOAT.','Assign every walker before the drop.'),
 ('Block the first walker next to the thin wall.','Then select BOMB (3) and click that blocker.'),
]

class Terrain:
    def __init__(self,width,rects):
        self.width=width; self.rows=[bytearray(width) for _ in range(WORLD_H)]; self.dirty=[]
        for x,y,w,h,m in rects: self.paint(x,y,w,h,m,force=True)
        self.dirty=[(0,0,width,WORLD_H)]
    def at(self,x,y):
        if x<0 or x>=self.width: return STEEL
        if y<0 or y>=WORLD_H: return 0
        return self.rows[y][x]
    def paint(self,x,y,w,h,m,force=False):
        x0=max(0,x); y0=max(0,y); x1=min(self.width,x+w); y1=min(WORLD_H,y+h)
        if x0>=x1 or y0>=y1: return False
        changed=False
        for yy in range(y0,y1):
            row=self.rows[yy]
            for xx in range(x0,x1):
                old=row[xx]
                if old!=m and (force or (old!=STEEL and (m==0 or old==0))):
                    row[xx]=m; changed=True
        if changed: self.dirty.append((x0,y0,x1-x0,y1-y0))
        return changed
    def blocked(self,x,y,w,h,d):
        forbidden=LEFT if d>0 else RIGHT
        return any(forbidden in self.rows[yy][max(0,x):min(self.width,x+w)] for yy in range(max(0,y),min(WORLD_H,y+h)))
    def blast(self,x,y,r):
        for yy in range(y-r,y+r+1):
            dx=math.isqrt(max(0,r*r-(yy-y)**2)); self.paint(x-dx,yy,2*dx+1,1,0)
    def steel_in(self,x,y,w,h):
        return any(STEEL in self.rows[yy][max(0,x):min(self.width,x+w)] for yy in range(max(0,y),min(WORLD_H,y+h)))
    def ground(self,x,y): return bool(self.at(x,y+1))
    def clear(self,x,y): return all(not self.at(x,yy) for yy in range(y-13,y+1))

@dataclass
class Lem:
    id: int; x: int; y: int; d: int=1; mode: str='fall'; age:int=0
    climb: bool=False; float: bool=False; fuse:int=0; fall:int=0; steps:int=0
    dead: bool=False; saved: bool=False
    def set(self,mode):
        if self.mode!=mode: self.mode=mode; self.age=0; self.steps=0

class Simulation:
    def __init__(self,level):
        self.level=level; self.terrain=Terrain(level.width,level.rects); self.lems=[]
        self.stock=dict(zip(SKILLS,level.skills)); self.tick=0; self.next_spawn=1; self.spawned=0
        self.saved=0; self.lost=0; self.rate=level.rate; self.result=None; self.events=[]
    @property
    def remaining(self): return max(0,self.level.seconds-math.floor(self.tick/TICK))
    @property
    def active(self): return [a for a in self.lems if not a.dead and not a.saved]
    def spawn(self):
        gates=(self.level.spawn,)+self.level.extra_spawns
        x,y,d=gates[self.spawned%len(gates)]; self.spawned+=1
        self.lems.append(Lem(self.spawned,x,y,d)); self.events.append(('spawn',x,y))
    def kill(self,a,why='fall'):
        if a.dead or a.saved: return
        a.dead=True; self.lost+=1; self.events.append((why,a.x,a.y))
    def rescue(self,a):
        if a.dead or a.saved: return
        a.saved=True; self.saved+=1; self.events.append(('save',a.x,a.y))
    def assign(self,a,skill,check_only=False):
        if self.result or a.dead or a.saved or not self.stock.get(skill,0): return False,'No skill available'
        t=self.terrain
        if skill=='Climb':
            if a.climb: return False,'Already a climber'
            if not check_only: a.climb=True
        elif skill=='Float':
            if a.float: return False,'Already a floater'
            if not check_only: a.float=True
        elif skill=='Bomb':
            if a.fuse: return False,'Already counting down'
            if not check_only: a.fuse=5*TICK
        else:
            if a.mode not in ('walk','build','bash','mine','dig') or not t.ground(a.x,a.y): return False,'Choose a grounded walker'
            if skill.lower()==a.mode: return False,'Already using that skill'
            if skill=='Bash' and not any(t.at(a.x+a.d*i,a.y-j) not in (0,STEEL,LEFT if a.d>0 else RIGHT) for i in range(1,7) for j in (0,3,6)):
                return False,'Move closer to soft terrain'
            if skill in ('Mine','Dig') and t.at(a.x,a.y+1)==STEEL: return False,'Cannot dig steel'
            if not check_only: a.set({'Block':'block','Build':'build','Bash':'bash','Mine':'mine','Dig':'dig'}[skill])
        if check_only: return True,''
        self.stock[skill]-=1; self.events.append(('assign',a.x,a.y)); return True,skill+' assigned'
    def walk(self,a):
        t=self.terrain; nx=a.x+a.d
        if not t.ground(a.x,a.y): a.set('fall'); a.fall=0; return
        for b in self.lems:
            if b is not a and not b.dead and not b.saved and b.mode=='block' and abs(b.y-a.y)<=4 and 0<=(b.x-a.x)*a.d<=5:
                a.d=-a.d; return
        if t.clear(nx,a.y):
            a.x=nx
            if not t.ground(nx,a.y): a.set('fall'); a.fall=0
            return
        for dy in (1,2,3):
            if t.clear(nx,a.y-dy) and t.ground(nx,a.y-dy):
                a.x=nx; a.y-=dy; return
        if a.climb and 0<nx<t.width-1: a.set('climb')
        else: a.d=-a.d
    def update_lem(self,a):
        t=self.terrain; a.age+=1
        if a.fuse:
            a.fuse-=1
            if not a.fuse:
                t.blast(a.x,a.y-5,20); self.kill(a,'boom'); return
        mode=a.mode
        if mode=='walk': self.walk(a)
        elif mode=='fall':
            speed=1 if a.float and a.fall>=12 else min(3,1+a.fall//9)
            if a.float and a.fall>=12 and a.age%2: speed=0
            for _ in range(speed):
                if t.ground(a.x,a.y):
                    if a.fall>52 and not a.float: self.kill(a)
                    else: a.set('walk'); a.fall=0
                    break
                a.y+=1; a.fall+=1
        elif mode=='climb':
            nx=a.x+a.d
            if t.clear(nx,a.y): a.x=nx; a.set('walk')
            elif t.at(a.x,a.y-14): a.d=-a.d; a.set('fall'); a.fall=0
            else: a.y-=1
            if a.y < -6: a.d=-a.d; a.set('fall'); a.fall=0
        elif mode=='block':
            if not t.ground(a.x,a.y): a.set('fall'); a.fall=0
        elif mode=='build':
            if not t.ground(a.x,a.y): a.set('fall'); a.fall=0
            elif a.age%6==0:
                nx=a.x+a.d*4; ny=a.y-2
                if not t.clear(nx,ny) or not t.clear(a.x+a.d,a.y-2): a.d=-a.d; a.set('walk')
                else:
                    left=min(a.x+a.d,nx); t.paint(left,ny+1,4,2,STEP)
                    # Fill a one-pixel seam on the inside if necessary, never replace existing material.
                    a.x=nx; a.y=ny; a.steps+=1
                    if a.steps==9: self.events.append(('build_warn',a.x,a.y))
                    if a.steps>=12: a.set('walk'); self.events.append(('build_done',a.x,a.y))
        elif mode=='bash':
            if not t.ground(a.x,a.y): a.set('fall'); a.fall=0
            elif a.age%2==0:
                nx=a.x+a.d; left=min(nx,a.x+a.d*5)
                if t.steel_in(left,a.y-14,5,15) or t.blocked(left,a.y-14,5,15,a.d): a.d=-a.d; a.set('walk')
                elif not any(t.at(a.x+a.d*i,a.y-j) for i in range(1,7) for j in range(0,14)):
                    a.set('walk')
                else: t.paint(left,a.y-14,5,15,0); a.x=nx
        elif mode=='mine':
            if not t.ground(a.x,a.y): a.set('fall'); a.fall=0
            elif a.age%3==0:
                nx=a.x+a.d*2; ny=a.y+1; left=min(a.x,nx)-1
                if t.steel_in(left,ny-14,4,15) or t.blocked(left,ny-14,4,15,a.d): a.d=-a.d; a.set('walk')
                else: t.paint(left,ny-14,4,15,0); a.x=nx; a.y=ny
        elif mode=='dig':
            if not t.ground(a.x,a.y): a.set('fall'); a.fall=0
            elif a.age%3==0:
                if t.steel_in(a.x-4,a.y+1,9,1) or t.blocked(a.x-4,a.y+1,9,1,a.d): a.set('walk')
                else: t.paint(a.x-4,a.y+1,9,1,0); a.y+=1
        if a.y>=WORLD_H+8: self.kill(a); return
        for x,y,w,h,kind in self.level.hazards:
            if x<=a.x<x+w and y<=a.y<y+h and (kind!='crusher' or self.tick%90<42): self.kill(a,kind); return
        for ex,ey in (self.level.exit,)+self.level.extra_exits:
            if abs(a.x-ex)<=5 and abs(a.y-ey)<=5 and a.mode not in ('fall','block','climb'):
                self.rescue(a); break
    def step(self):
        if self.result: return
        self.tick+=1
        if self.spawned<self.level.total and self.tick>=self.next_spawn and not getattr(self,'nuked',False):
            self.spawn(); self.next_spawn=self.tick+self.rate
        for a in self.lems:
            if not a.dead and not a.saved: self.update_lem(a)
        # A player may end early after reaching the quota, or wait for every walker.
        if self.spawned==self.level.total and not self.active: self.finish()
        elif not getattr(self,'nuked',False) and self.saved+(self.level.total-self.spawned)+len(self.active)<self.level.required: self.finish()
        elif self.remaining<=0: self.finish()
    def nuke(self):
        if self.result or getattr(self,'nuked',False): return
        self.nuked=True; self.lost+=self.level.total-self.spawned; self.spawned=self.level.total
        for i,a in enumerate(self.active):
            if not a.fuse: a.fuse=5*TICK+i*3
    def finish(self):
        self.result='won' if self.saved>=self.level.required else 'lost'
    def set_rate(self,rate):
        old=self.rate; self.rate=max(10,min(95,int(rate)))
        if self.spawned: self.next_spawn=max(self.tick+1,self.next_spawn+self.rate-old)

# --------- Headless verification; no Pygame import required ---------
def self_test(verbose=True):
    def run(i,policy):
        s=Simulation(LEVELS[i]); used=set()
        for _ in range(s.level.seconds*TICK+2):
            policy(s,used); s.step(); s.events.clear()
            if s.result: break
            if s.saved>=s.level.required: s.finish(); break
        if verbose: print(f'{i+1:02} {s.level.name}: {s.result}, {s.saved}/{s.level.required}, lost {s.lost}')
        return s
    def once(s,u,key,skill,x,mode='walk',lo=0,hi=999):
        if key in u: return
        for a in s.active:
            if a.mode==mode and abs(a.x-x)<=1 and lo<=a.y<=hi:
                if s.assign(a,skill)[0]: u.add(key); return
    def per(s,u,skill):
        for a in s.active:
            if a.id not in u and s.assign(a,skill)[0]: u.add(a.id)
    policies=[lambda s,u:(once(s,u,1,'Build',239),once(s,u,2,'Bash',415)),
        lambda s,u:once(s,u,1,'Bash',230),
        lambda s,u:once(s,u,1,'Build',239),
        lambda s,u:once(s,u,1,'Block',120),
        lambda s,u:per(s,u,'Float'),lambda s,u:per(s,u,'Climb'),
        lambda s,u:once(s,u,1,'Dig',130),
        lambda s,u:once(s,u,1,'Mine',150),
        lambda s,u:(once(s,u,1,'Block',258),once(s,u,2,'Bomb',258,'block')),
        lambda s,u:(once(s,u,1,'Build',190),once(s,u,2,'Build',380,lo=190)),
        lambda s,u:[once(s,u,x,'Bash',x) for x in (165,385,590)],
        lambda s,u:(once(s,u,1,'Build',204),once(s,u,2,'Bash',330),once(s,u,3,'Build',484,lo=190)),
        lambda s,u:(once(s,u,1,'Dig',130,hi=140),once(s,u,2,'Build',334,lo=155),once(s,u,3,'Bash',510,lo=190)),
        lambda s,u:(once(s,u,1,'Bash',205),once(s,u,2,'Build',294),once(s,u,3,'Bash',480,lo=190),once(s,u,4,'Bash',695,lo=190)),
        lambda s,u:(once(s,u,1,'Dig',130,hi=115),once(s,u,2,'Build',309,lo=145),once(s,u,3,'Bash',460,lo=170),once(s,u,4,'Build',561,lo=170),once(s,u,5,'Bash',755,lo=190)),
    ]
    def extra_policy(plan):
        def apply(s,u):
            for i,(skill,x,y) in enumerate(plan):
                if skill.endswith('All'):
                    for a in s.active:
                        key=(i,a.id)
                        if key not in u and s.assign(a,skill[:-3])[0]: u.add(key)
                    continue
                if i in u: continue
                once(s,u,i,skill,x,mode='block' if skill=='Bomb' else 'walk',lo=y-4,hi=y+4)
        return apply
    policies += [extra_policy(plan) for plan in EXTRA_POLICIES]
    # Steel, rectangular destructive edits, and explosive immunity.
    t=Terrain(64,[(0,20,64,5,EARTH),(30,20,4,5,STEEL)])
    t.blast(30,22,10); assert t.at(31,22)==STEEL and t.at(25,22)==0
    s=Simulation(LEVELS[0]); s.spawn(); a=s.lems[0]; assert not s.assign(a,'Build')[0]
    failed=0
    for i,p in enumerate(policies):
        s=run(i,p)
        if s.result!='won':
            failed+=1; print('  FAILED',s.stock,[(a.id,a.x,a.y,a.mode,a.d) for a in s.active[:8]])
    return int(bool(failed))

# --------- Pygame presentation layer ---------
# Imported only when the GUI is started. The simulation never depends on art.
pg=None
BG=(7,12,32); PANEL=(16,23,51); LINE=(61,77,126); TEXT=(240,247,255); MUTED=(173,192,223); GOLD=(255,205,109); GREEN=(129,242,160)
CYAN=(87,242,228); VIOLET=(174,130,255)

def load_progress():
    try:
        data=json.loads(SAVE.read_text(encoding='utf-8'))
        if not isinstance(data,dict): return {}
        return data
    except (OSError,ValueError,TypeError): return {}

def atomic_save(data, path=SAVE):
    try:
        path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,prefix=path.stem+'-',suffix='.tmp',delete=False) as f:
            tmp=Path(f.name); json.dump(data,f,indent=2)
        try: tmp.replace(path)
        finally: tmp.unlink(missing_ok=True)
    except (OSError,ValueError) as e: print('FrameLemmings save:',e)

def medal(level,saved):
    return 'Gold' if saved==level.total else 'Silver' if saved>=max(level.required,math.ceil(level.total*.9)) else 'Bronze'

def score_entry(index, saved, ticks):
    level=LEVELS[index]
    saved=int(saved); ticks=int(ticks)
    if not level.required<=saved<=level.total or not 0<=ticks<=level.seconds*TICK:
        raise ValueError('Invalid completed level record')
    remaining=max(0,level.seconds-ticks//TICK)
    return {'level':index+1,'name':level.name,'saved':saved,'ticks':ticks,
            'points':saved*1000+remaining,'campaign':'Classic' if index<20 else 'Veteran','campaign_level':index%20+1,'medal':medal(level,saved)}

def load_highscores(records):
    try:
        raw=json.loads(SCORES.read_text(encoding='utf-8'))
        if not isinstance(raw,dict): raw={}
    except (OSError,ValueError,TypeError): raw={}
    best={}
    for source in (raw.get('levels',{}),records):
        if not isinstance(source,dict): continue
        for key, value in source.items():
            try:
                i=int(key)
                if not 0<=i<len(LEVELS): continue
                entry=score_entry(i,value['saved'],value['ticks'])
                prev=best.get(str(i))
                if prev is None or (entry['points'],-entry['ticks'])>(prev['points'],-prev['ticks']): best[str(i)]=entry
            except (ValueError,TypeError,KeyError,OverflowError): continue
    return best

def save_highscores(best):
    latest=load_highscores({})
    for key,e in latest.items():
        if key not in best or (e['points'],-e['ticks'])>(best[key]['points'],-best[key]['ticks']): best[key]=e
    atomic_save({'version':2,'total_score':sum(e['points'] for e in best.values()),'campaign_totals':{name:sum(e['points'] for e in best.values() if e['campaign']==name) for name in ('Classic','Veteran')},'levels':best},SCORES)

def scaled_cover(img,size,opacity=100):
    w,h=size; iw,ih=img.get_size(); z=max(w/iw,h/ih)
    cw,ch=min(iw,max(1,round(w/z))),min(ih,max(1,round(h/z)))
    crop=img.subsurface(((iw-cw)//2,(ih-ch)//2,cw,ch))
    scaled=pg.transform.smoothscale(crop,size); scaled.set_alpha(opacity)
    out=pg.Surface(size); out.fill(BG); out.blit(scaled,(0,0)); return out

def sprite(mode,frame):
    """Draw original tiny, articulated pixel sprites. Facing right, feet at (8,18)."""
    s=pg.Surface((16,20),pg.SRCALPHA)
    def poly(c,points): pg.draw.polygon(s,c,points)
    def rect(c,x,y,w,h): pg.draw.rect(s,c,(x,y,w,h))
    def line(c,p,q,w=1): pg.draw.line(s,c,p,q,w)
    ink=(19,30,44); skin=(244,192,128); shade=(186,114,76); lit=(255,226,169)
    hair=(35,194,194); hair_hi=(127,255,234); hair_lo=(16,101,133)
    coat=(120,80,219); coat_hi=(192,155,255); coat_lo=(68,46,137); shoe=(42,43,60)
    walking=mode in ('walk','climb','build','bash','mine','dig'); k=(frame//2)%4; phase=frame%8
    bob=1 if mode in ('walk','build') and phase in (2,3,6,7) else 0
    # Hair silhouette, face and body are deliberately asymmetrical and layered.
    if mode=='float':
        poly(ink,[(0,5),(2,2),(5,0),(11,0),(14,2),(15,5)])
        poly((235,99,106),[(1,4),(3,2),(6,1),(10,1),(13,3),(14,4)])
        line((255,204,175),(8,1),(8,4)); line((180,183,211),(2,5),(7,10)); line((180,183,211),(14,5),(10,10))
        bob=2
    y=4+bob
    # legs and shoes, animated in a proper alternating stride
    if mode=='walk':
        pairs=[((5,15),(3,18),(11,15),(12,18)),((6,15),(6,18),(10,15),(8,18)),((5,15),(8,18),(11,15),(5,18)),((6,15),(6,18),(10,15),(11,18))][k]
        if phase%2:
            nxt=[((5,15),(3,18),(11,15),(12,18)),((6,15),(6,18),(10,15),(8,18)),((5,15),(8,18),(11,15),(5,18)),((6,15),(6,18),(10,15),(11,18))][(k+1)%4]
            pairs=tuple(((a[0]+b[0]+1)//2,(a[1]+b[1])//2) for a,b in zip(pairs,nxt))
    elif mode=='climb': pairs=[((6,14),(4,17),(10,14),(12,15)),((6,14),(5,15),(10,14),(12,18))][k%2]
    elif mode in ('fall','float'): pairs=((5,15),(3,17),(10,15),(12,17))
    else: pairs=((5,15),(4,18),(10,15),(11,18))
    for a,b in ((pairs[0],pairs[1]),(pairs[2],pairs[3])):
        line(coat_lo,a,b,2); rect(shoe,max(0,b[0]-1),b[1],3,1)
    # body with shoulder, tunic hem, shaded seam
    poly(ink,[(5,y+5),(10,y+5),(12,y+7),(12,15),(10,16),(4,16),(3,y+8)])
    poly(coat,[(5,y+6),(10,y+6),(11,y+8),(11,14),(10,15),(4,15),(4,y+8)])
    rect(coat_hi,5,y+7,2,max(1,14-(y+7))); rect(coat_lo,10,y+8,1,max(1,15-(y+8)))
    # long hair in an original tufted silhouette
    poly(ink,[(2,y+2),(2,y-1),(4,y-2),(5,y-4),(7,y-3),(9,y-4),(10,y-2),(12,y-1),(12,y+3),(10,y+6),(4,y+7),(2,y+5)])
    poly(hair_lo,[(3,y-1),(5,y-1),(5,y-3),(7,y-2),(9,y-3),(10,y-1),(11,y),(11,y+4),(9,y+6),(4,y+6),(3,y+4)])
    poly(hair,[(3,y),(5,y-1),(5,y-2),(7,y-1),(9,y-2),(10,y),(10,y+3),(7,y+4),(4,y+3),(3,y+4)])
    rect(hair_hi,5,y,3,1); rect(hair_hi,4,y+1,1,2)
    # face, pointed nose, ear, eye, highlight
    poly(skin,[(8,y+1),(11,y+1),(11,y+2),(13,y+3),(12,y+4),(11,y+4),(11,y+6),(8,y+6),(7,y+4)])
    rect(lit,9,y+1,2,1); rect(ink,10,y+2,1,1); rect(shade,9,y+5,2,1); rect(shade,7,y+3,1,1)
    # animated arms / distinct work poses
    if mode=='block':
        line(coat,(5,11),(1,10),2); line(skin,(1,10),(0,9)); line(coat,(10,11),(14,10),2); rect(skin,14,9,2,2)
    elif mode=='climb':
        line(coat,(10,11),(13,8-k%2*3),2); rect(skin,13,6-k%2*2,2,2)
    elif mode=='build':
        line(coat,(10,11),(13,13),2); rect(skin,13,12,2,2); rect((180,125,65),10,13+phase%3,6,2); rect((240,185,99),10,13+phase%3,6,1)
    elif mode in ('bash','mine','dig'):
        tip=(15,5+phase) if mode=='bash' else ((13,5+min(12,phase*3)) if mode=='dig' else (14,5+min(12,phase*3)))
        line(coat,(10,11),(12,10),2); rect(skin,12,10,2,2); line((171,119,63),(12,11),tip); line((196,211,220),(max(0,tip[0]-2),tip[1]),(min(15,tip[0]+1),min(19,tip[1]+1)),2)
    elif mode in ('fall','float'):
        line(coat,(5,11),(2,8),2); rect(skin,1,7,2,2); line(coat,(10,11),(13,8),2); rect(skin,13,7,2,2)
    else:
        arm=[(12,13),(13,12),(11,14),(9,14)][k]; line(coat,(9,10),arm,2); rect(skin,arm[0],arm[1],2,2)
    return s

class Art:
    def __init__(self):
        self.frames={}; self.objects={}; self.tiles={}; self.world_frames={}; self.zoom_cache={}; self.native_cache={}; self.custom_modes=set()
        for mode in ('walk','fall','climb','float','block','build','bash','mine','dig'):
            external=self.load_frames(mode)
            if external: self.custom_modes.add(mode)
            self.frames[mode]=external or [sprite(mode,i) for i in range(8)]
        for mode,seq in self.frames.items():
            right=[pg.transform.scale(im,(12,15)) for im in seq]
            self.world_frames[mode]=(right,[pg.transform.flip(im,True,False) for im in right])
        for name in ('entrance','exit','water','lava'):
            self.objects[name]=self.load_image(ASSETS/'objects'/f'{name}.png')
        for mat,name in ((EARTH,'dirt'),(ROCK,'rock'),(STEEL,'steel'),(BRICK,'brick'),(STEP,'step'),(RIGHT,'right'),(LEFT,'left')):
            tile=self.load_image(ASSETS/'terrain'/f'{name}.png')
            self.tiles[mat]=pg.transform.scale(tile,(16,16)) if tile else self.tile(mat)
    def load_image(self,path):
        try:
            if path.is_file() and path.stat().st_size<=32*1024*1024:
                im=pg.image.load(str(path))
                w,h=im.get_size()
                if w*h<=16_777_216 and max(w,h)<=8192: return im.convert_alpha()
        except (OSError,pg.error,ValueError): pass
        return None
    def load_frames(self,mode):
        folder=ASSETS/'characters'; frames=[]
        try: files=sorted(folder.glob(f'{mode}_*.png'))[:64]
        except OSError: files=[]
        for p in files:
            s=self.load_image(p)
            if s: frames.append(pg.transform.smoothscale(s,(min(128,s.get_width()),min(160,s.get_height()))))
        if frames: return frames
        s=self.load_image(folder/f'{mode}.png')
        if not s: return []
        w,h=s.get_size(); cell=max(1,round(h*16/20)); n=round(w/cell)
        if 2<=n<=64 and abs(w-n*cell)<=2:
            return [pg.transform.smoothscale(s.subsurface((i*w//n,0,(i+1)*w//n-i*w//n,h)),(min(128,w//n),min(160,h))) for i in range(n)]
        return [pg.transform.smoothscale(s,(min(128,w),min(160,h)))]
    def tile(self,mat):
        colors={EARTH:((97,62,38),(137,91,49),(67,43,34)),ROCK:((77,73,118),(132,121,176),(45,43,82)),STEEL:((52,101,140),(133,207,230),(26,48,84)),BRICK:((137,68,51),(192,109,75),(75,43,43)),STEP:((157,103,50),(225,170,82),(94,60,37))}
        colors[RIGHT]=colors[LEFT]=((75,111,113),(139,207,181),(40,75,82))
        mid,light,dark=colors[mat]; s=pg.Surface((16,16)); s.fill(mid); rng=random.Random(mat*71)
        if mat in (EARTH,ROCK):
            for i in range(65):
                x,y=rng.randrange(16),rng.randrange(16); pg.draw.line(s,rng.choice((light,dark,mid)),(x,y),(min(15,x+rng.randrange(1,4)),y))
            if mat==ROCK:
                for x,y in ((1,1),(9,2),(4,9),(12,12)):
                    pg.draw.polygon(s,dark,[(x,y),(min(15,x+5),y),(min(15,x+6),min(15,y+4)),(x,min(15,y+5))],1)
                    pg.draw.line(s,light,(x+1,y+1),(min(15,x+4),y+1))
        elif mat in (RIGHT,LEFT):
            d=1 if mat==RIGHT else -1
            pg.draw.line(s,light,(8-5*d,8),(8+5*d,8),2); pg.draw.lines(s,light,False,[(8+1*d,4),(8+5*d,8),(8+1*d,12)],2)
        elif mat==STEEL:
            pg.draw.rect(s,light,(0,0,16,16),1); pg.draw.line(s,dark,(1,14),(14,14)); pg.draw.line(s,dark,(14,1),(14,14))
            for p in ((2,2),(12,2),(2,12),(12,12)): pg.draw.rect(s,dark,(*p,2,2)); s.set_at(p,light)
        else:
            for y in (0,8):
                pg.draw.line(s,dark,(0,y),(15,y)); pg.draw.line(s,light,(0,y+1),(15,y+1)); x=0 if y==0 else 8; pg.draw.line(s,dark,(x,y),(x,y+7))
        return s
    def native_character(self,a,zoom,scale):
        mode='float' if a.mode=='fall' and a.float and a.fall>=12 else a.mode
        if mode not in self.custom_modes: return None
        seq=self.frames[mode]; i=(a.age//2)%len(seq); size=(max(1,round(12*zoom*scale)),max(1,round(15*zoom*scale)))
        key=(mode,i,a.d,size)
        if key not in self.native_cache:
            if len(self.native_cache)>=256: self.native_cache.clear()
            im=pg.transform.smoothscale(seq[i],size); self.native_cache[key]=pg.transform.flip(im,True,False) if a.d<0 else im
        return self.native_cache[key]
    def character(self,a,zoom=1):
        mode='float' if a.mode=='fall' and a.float and a.fall>=12 else a.mode
        seq=self.frames.get(mode,self.frames['walk']); i=(a.age//2)%len(seq); key=(mode,i,a.d,zoom)
        if key not in self.zoom_cache:
            im=pg.transform.scale(seq[i],(round(12*zoom),round(15*zoom))); self.zoom_cache[key]=pg.transform.flip(im,True,False) if a.d<0 else im
        return self.zoom_cache[key]

class TerrainArt:
    def __init__(self,terrain,art):
        self.revision=0; self.t=terrain; self.s=pg.Surface((terrain.width,WORLD_H),pg.SRCALPHA); self.patterns={}
        for mat,tile in art.tiles.items():
            surf=pg.Surface(self.s.get_size());
            for y in range(0,WORLD_H,16):
                for x in range(0,terrain.width,16): surf.blit(tile,(x,y))
            self.patterns[mat]=surf
        self.sync()
    def sync(self):
        t=self.t
        if not t.dirty: return
        self.revision+=1
        # Repaint only touched 32-pixel chunks, including the edge below edits.
        chunks=set()
        for x,y,w,h in t.dirty:
            for cy in range(y//32,(min(WORLD_H-1,y+h))//32+1):
                for cx in range(x//32,(x+w-1)//32+1): chunks.add((cx,cy))
        t.dirty.clear()
        for cx,cy in sorted(chunks): self.repaint(cx*32,cy*32,min(t.width,(cx+1)*32),min(WORLD_H,(cy+1)*32))
    def repaint(self,x0,y0,x1,y1):
        t=self.t
        self.s.fill((0,0,0,0),(x0,y0,x1-x0,y1-y0))
        for y in range(y0,y1):
            row=t.rows[y]; x=x0
            while x<x1:
                m=row[x]; end=x+1
                while end<x1 and row[end]==m: end+=1
                if m:
                    self.s.blit(self.patterns[m],(x,y),(x,y,end-x,1))
                    # Thin top edge: grass/dirt, mineral glint, metal or staircase lip.
                    edge={EARTH:(107,156,67),ROCK:(155,168,173),STEEL:(176,208,215),BRICK:(218,144,99),STEP:(246,201,112),RIGHT:(139,207,181),LEFT:(139,207,181)}[m]
                    if y==0: pg.draw.line(self.s,edge,(x,y),(end-1,y))
                    else:
                        prev=t.rows[y-1]; j=x
                        while j<end:
                            if prev[j]==0:
                                k=j+1
                                while k<end and prev[k]==0: k+=1
                                pg.draw.line(self.s,edge,(j,y),(k-1,y)); j=k
                            else: j+=1
                x=end

class Game:
    def __init__(self):
        pg.display.init(); pg.font.init(); pg.display.set_caption('FrameLemmings • FrameVision')
        try:
            dw,dh=pg.display.get_desktop_sizes()[0]
        except (pg.error,IndexError): dw,dh=1280,720
        size=(max(640,min(1600,dw-70)),max(360,min(900,dh-110)))
        self.screen=pg.display.set_mode(size,pg.RESIZABLE); self.canvas=pg.Surface((W,H)); self.world=pg.Surface((W,WORLD_H)); self.clock=pg.time.Clock()
        self.font=pg.font.SysFont('consolas',12); self.small=pg.font.SysFont('consolas',10); self.tiny=pg.font.SysFont('consolas',9); self.big=pg.font.SysFont('consolas',25,bold=True); self.medium=pg.font.SysFont('consolas',15,bold=True)
        self.art=Art(); self.progress=load_progress(); self.records=self.progress.get('records',{})
        if not isinstance(self.records,dict): self.records={}
        # Preserve legacy Level 1 scores, but do not compare different layouts.
        if self.progress.get('first_frame_revision')!=2:
            old=self.records.pop('0',None)
            if old is not None: self.progress['legacy_first_frame_record']=old
            try:
                raw=json.loads(SCORES.read_text(encoding='utf-8')); legacy=raw.get('levels',{}).pop('0',None)
                if legacy is not None: self.progress['legacy_first_frame_score']=legacy
                atomic_save(raw,SCORES)
            except (OSError,ValueError,TypeError,AttributeError): pass
            self.progress['first_frame_revision']=2; self.progress['records']=self.records; atomic_save(self.progress)
        self.highscores=load_highscores(self.records); self.last_score=0; self.new_best=False
        save_highscores(self.highscores)
        try: self.unlocked=max(0,min(19,int(self.progress.get('unlocked',0))))
        except (ValueError,TypeError): self.unlocked=0
        try: self.veteran_unlocked=max(20,min(39,int(self.progress.get('veteran_unlocked',20))))
        except (ValueError,TypeError): self.veteran_unlocked=20
        self.campaign=0; self.score_campaign=0; self.zoom=1; self.camera_y=0
        self.sound_on=self.progress.get('sound',True) is not False; self.hints_on=self.progress.get('hints',True) is not False; self.sounds={}; self.init_sound()
        self.bg_opacity=self.progress.get('bg_opacity',40)
        if self.bg_opacity not in (0,15,40,60,100): self.bg_opacity=40
        self.bgfiles=[]
        for folder in (ROOT/'presets'/'startup',ROOT/'preset'/'startup'):
            try: self.bgfiles=sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in ('.png','.jpg','.jpeg','.bmp','.webp'))
            except OSError: pass
            if self.bgfiles: break
        self.bgpath=None; self.bg=self.make_background(0); self.index=0; self.state='menu'; self.running=True; self.buttons=[]; self.sim=None; self.camera=0; self.speed=1; self.paused=False; self.sel='Build'; self.acc=0.; self.notice=''; self.notice_until=0; self.particles=[]; self.page=0; self.fullscreen=False; self.last_size=size; self.help_return='menu'; self.visual_time=0.; self.dragging=False
        self.tutorial=None; self.native_draw=[]; self.effects=[]; self.win_time=0.; self.minimized=False; self.confirm_action=None; self.confirm_return='play'; self.score_return='menu'; self.settings_return='menu'; self.direction=0; self.mini_key=None; self.mini=None
    def init_sound(self):
        try:
            import array
            pg.mixer.init(frequency=22050,size=-16,channels=1,buffer=512)
            rate,fmt,channels=pg.mixer.get_init()
            if fmt!=-16: return
            for name,freq,dur,end in [('assign',550,.09,810),('save',750,.15,1350),('boom',125,.22,35),('win',523,.45,1046),('fall',240,.14,90),('click',400,.055,500)]:
                a=array.array('h'); n=int(rate*dur)
                for i in range(n):
                    t=i/rate; amp=3500*(1-i/n); v=int(amp*math.sin(2*math.pi*(freq*t+(end-freq)*t*t/(2*dur))))
                    for _ in range(channels): a.append(v)
                self.sounds[name]=pg.mixer.Sound(buffer=a.tobytes())
                for ext in ('.wav','.ogg'):
                    path=ASSETS/'sounds'/(name+ext)
                    if path.is_file():
                        try: self.sounds[name]=pg.mixer.Sound(str(path))
                        except (pg.error,OSError): pass
                        break
        except (pg.error,OSError,ValueError): self.sounds={}
    def play_sound(self,name):
        if self.sound_on and name in self.sounds:
            try: self.sounds[name].play()
            except pg.error: pass
    def persist(self):
        self.progress.update(unlocked=self.unlocked,veteran_unlocked=self.veteran_unlocked,records=self.records,sound=self.sound_on,hints=self.hints_on,bg_opacity=self.bg_opacity); atomic_save(self.progress)
    def make_background(self,index):
        files=list(self.bgfiles); rng=random.Random(index*379+11)
        if files:
            # Rotate deterministic backgrounds; if retrying a level, keep its art.
            files=files[index%len(files):]+files[:index%len(files)]
            for p in files[:min(12,len(files))]:
                try:
                    img=self.art.load_image(p)
                    if img is None: continue
                    self.bgpath=p; return scaled_cover(img,(W,WORLD_H),round(255*self.bg_opacity/100))
                except (pg.error,OSError,ValueError): pass
        s=pg.Surface((W,WORLD_H));
        for y in range(WORLD_H):
            r=y/WORLD_H; c=(int(15+13*r),int(23+13*r),int(43+15*r)); pg.draw.line(s,c,(0,y),(W,y))
        for _ in range(52):
            x,y=rng.randrange(W),rng.randrange(165); s.set_at((x,y),(80,99,130))
        for i,col in enumerate(((30,42,61),(38,52,68))):
            points=[(0,WORLD_H)]+[(x,180+i*30+rng.randrange(-24,25)) for x in range(0,W+80,80)]+[(W,WORLD_H)]
            pg.draw.polygon(s,col,points)
        return s
    def start_tutorial(self,step=0):
        self.start(0, tutorial=step)
    def restart(self):
        self.start(self.index,tutorial=self.tutorial)
    def start(self,index,tutorial=None):
        self.tutorial=tutorial
        self.mini_key=None; self.mini=None; self.buttons=[]; self.direction=0; self.effects=[]
        self.index=max(0,min(len(LEVELS)-1,index)); self.campaign=self.index//20; self.zoom=1; self.camera_y=0; self.sim=Simulation(LEVELS[self.index] if tutorial is None else TUTORIALS[tutorial]); self.terrain_art=TerrainArt(self.sim.terrain,self.art); self.bg=self.make_background(self.index); self.state='play'; self.camera=0; self.speed=1; self.paused=False; self.acc=0.; self.particles=[]; self.notice=''; self.notice_until=0; self.sel=next((k for k in SKILLS if self.sim.stock[k]),'Build'); self.dragging=False
        if self.sim.level.spawn[2]<0: self.cam(self.sim.level.width-W)
        if tutorial is not None: self.paused=True; self.bg=self.make_background(tutorial)
    def end_level(self):
        s=self.sim; self.state='result'; self.paused=True; self.dragging=False; self.win_time=self.visual_time
        self.last_score=0; self.new_best=False
        if self.tutorial is not None:
            if s.result=='won': self.play_sound('win')
            return
        if s.result=='won':
            key=str(self.index); old=self.records.get(key,{})
            entry=score_entry(self.index,s.saved,min(s.tick,s.level.seconds*TICK)); self.last_score=entry['points']
            previous=self.highscores.get(key)
            if previous is None or (entry['points'],-entry['ticks'])>(previous['points'],-previous['ticks']):
                self.highscores[key]=entry; self.new_best=True; save_highscores(self.highscores)
            if not isinstance(old,dict): old={}
            try: old_saved=int(old.get('saved',0)); old_time=int(old.get('ticks',10**9))
            except (TypeError,ValueError): old_saved=0; old_time=10**9
            if s.saved>old_saved or (s.saved==old_saved and s.tick<old_time): self.records[key]={'saved':s.saved,'ticks':s.tick}
            if self.index<20: self.unlocked=max(self.unlocked,min(19,self.index+1))
            else: self.veteran_unlocked=max(self.veteran_unlocked,min(39,self.index+1))
            self.persist(); self.play_sound('win')
    def toast(self,msg): self.notice=msg; self.notice_until=self.visual_time+3
    def pos(self,pos=None):
        w,h=self.screen.get_size(); scale=min(w/W,h/H); sw,sh=max(1,int(W*scale)),max(1,int(H*scale)); x,y=pos if pos is not None else pg.mouse.get_pos()
        return (int((x-(w-sw)//2)*W/sw),int((y-(h-sh)//2)*H/sh))
    def text(self,msg,x,y,font=None,color=TEXT,center=False,surface=None):
        s=surface or self.canvas; im=(font or self.font).render(str(msg),True,color); rect=im.get_rect();
        if center: rect.center=(x,y)
        else: rect.topleft=(x,y)
        s.blit(im,rect); return rect
    def button(self,label,rect,action,active=False,enabled=True,font=None):
        r=pg.Rect(rect); hover=r.collidepoint(self.pos()) and enabled
        c=(24,72,88) if active else ((62,45,113) if hover else (24,34,69))
        if not enabled: c=(25,31,40)
        pg.draw.rect(self.canvas,c,r,border_radius=3); pg.draw.rect(self.canvas,CYAN if active else (VIOLET if hover else LINE if enabled else (41,49,60)),r,1,border_radius=3)
        self.text(label,*r.center,font or self.small, TEXT if enabled else (96,107,121),True)
        if enabled: self.buttons.append((r,action))
    def panel(self,rect): pg.draw.rect(self.canvas,PANEL,rect,border_radius=4); pg.draw.rect(self.canvas,LINE,rect,1,border_radius=4)
    def cam(self,x):
        if self.sim: self.camera=max(0,min(self.sim.level.width-int(W/self.zoom),int(x)))
    def map_click(self,x,y=None):
        if self.sim:
            self.cam((x-486)/146*self.sim.level.width-W/self.zoom/2)
            if y is not None: self.camera_y=max(0,min(WORLD_H-int(WORLD_H/self.zoom),int((y-315)/26*WORLD_H-WORLD_H/self.zoom/2)))
    def cycle_zoom(self):
        cx=self.camera+W/self.zoom/2; cy=self.camera_y+WORLD_H/self.zoom/2
        self.zoom={1:1.5,1.5:2,2:1}[self.zoom]; self.cam(cx-W/self.zoom/2)
        self.camera_y=max(0,min(WORLD_H-int(WORLD_H/self.zoom),int(cy-WORLD_H/self.zoom/2)))
        self.toast(f'Zoom {self.zoom:g}x • Up/Down to pan vertically')
    def select_campaign(self,c):
        self.campaign=c; self.change_state('select')
    def toggle_fullscreen(self):
        try:
            if not self.fullscreen:
                self.last_size=self.screen.get_size(); self.screen=pg.display.set_mode((0,0),pg.FULLSCREEN); self.fullscreen=True
            else: self.screen=pg.display.set_mode(self.last_size,pg.RESIZABLE); self.fullscreen=False
        except pg.error: pass
    def change_state(self,state):
        self.state=state; self.buttons=[]; self.dragging=False
    def pause_menu(self):
        self.change_state('pause')
    def confirm(self,label,action):
        self.confirm_return=self.state; self.confirm_label=label; self.confirm_action=action; self.change_state('confirm')
    def confirm_yes(self):
        action=self.confirm_action; self.confirm_action=None; self.buttons=[]
        if action: action()
    def confirm_no(self):
        self.confirm_action=None; self.change_state(self.confirm_return)
    def open_scores(self):
        self.score_return=self.state; self.score_campaign=self.campaign; self.change_state('scores')
    def open_settings(self):
        self.settings_return=self.state; self.change_state('settings')
    def single_step(self):
        if self.state=='play' and self.paused and not self.sim.result:
            self.sim.step(); self.consume_events(); self.terrain_art.sync()
            if self.sim.result: self.end_level()
    def event(self,e):
        if e.type==getattr(pg,'WINDOWMINIMIZED',-1): self.minimized=True; return
        if e.type in (getattr(pg,'WINDOWRESTORED',-2),getattr(pg,'WINDOWMAXIMIZED',-3)): self.minimized=False; return
        if e.type==pg.QUIT:
            if self.state in ('play','pause'): self.confirm('Exit and abandon this level?',lambda:setattr(self,'running',False))
            elif self.state!='confirm': self.running=False
            return
        if e.type==pg.KEYDOWN and e.key==pg.K_F11: self.toggle_fullscreen(); return
        if e.type==pg.KEYDOWN:
            if e.key==pg.K_ESCAPE:
                if self.state=='play': self.pause_menu()
                elif self.state=='pause': self.change_state('play')
                elif self.state=='confirm': self.confirm_no()
                elif self.state=='help': self.change_state(self.help_return)
                elif self.state=='scores': self.change_state(self.score_return)
                elif self.state=='settings': self.change_state(self.settings_return)
                elif self.state in ('select','result'): self.change_state('menu')
                else: self.running=False
                return
            if self.state=='play':
                if pg.K_1<=e.key<=pg.K_8: self.sel=SKILLS[e.key-pg.K_1]
                elif e.key==pg.K_SPACE or e.key==pg.K_p: self.paused=not self.paused
                elif e.key==pg.K_PERIOD: self.single_step()
                elif e.key==pg.K_d: self.direction={0:1,1:-1,-1:0}[self.direction]; self.toast('Selection: '+{0:'any',1:'right',-1:'left'}[self.direction])
                elif e.key==pg.K_f: self.speed={1:2,2:4,4:1}[self.speed]
                elif e.key==pg.K_LEFT: self.cam(self.camera-80)
                elif e.key==pg.K_RIGHT: self.cam(self.camera+80)
                elif e.key==pg.K_HOME: self.cam(0)
                elif e.key==pg.K_END: self.cam(self.sim.level.width-W/self.zoom)
                elif e.key==pg.K_z: self.cycle_zoom()
                elif e.key in (pg.K_UP,pg.K_DOWN): self.camera_y=max(0,min(WORLD_H-int(WORLD_H/self.zoom),self.camera_y+(-32 if e.key==pg.K_UP else 32)))
                elif e.key==pg.K_n: self.confirm('Nuke all remaining lemmings?',self.do_nuke)
                elif e.key==pg.K_MINUS: self.sim.set_rate(self.sim.rate+8)
                elif e.key in (pg.K_EQUALS,pg.K_PLUS,pg.K_KP_PLUS): self.sim.set_rate(self.sim.rate-8)
                elif e.key==pg.K_h: self.help_return='play'; self.state='help'
                elif e.key==pg.K_t: self.hints_on=not self.hints_on; self.persist(); self.toast('Hints '+('on' if self.hints_on else 'off'))
        if e.type==pg.MOUSEBUTTONUP and e.button==1: self.dragging=False
        if e.type==pg.MOUSEMOTION and self.dragging and self.state=='play': self.map_click(*self.pos(e.pos))
        if e.type==pg.MOUSEWHEEL and self.state=='play': self.cam(self.camera-e.y*64-e.x*64)
        if e.type!=pg.MOUSEBUTTONDOWN: return
        x,y=self.pos(e.pos)
        if e.button==1:
            for r,action in reversed(self.buttons):
                if r.collidepoint(x,y):
                    old=self.state; action()
                    if self.state!=old: self.buttons=[]
                    return
            if self.state=='play' and 486<=x<632 and 315<=y<341: self.dragging=True; self.map_click(x,y); return
            if self.state=='play' and 0<=x<W and TOP<=y<TOP+WORLD_H:
                wx,wy=int(x/self.zoom)+self.camera,int((y-TOP)/self.zoom)+self.camera_y; a=self.pick(wx,wy)
                if a:
                    ok,msg=self.sim.assign(a,self.sel); self.toast(msg)
                    if ok: self.consume_events()
                else: self.toast('Pick a crew member for '+self.sel)
        elif e.button==3 and self.state=='play':
            self.sel=SKILLS[(SKILLS.index(self.sel)+1)%len(SKILLS)]
    def pick(self,x,y):
        if not self.sim: return None
        cand=[a for a in self.sim.active if abs(a.x-x)<=10 and a.y-17<=y<=a.y+5]
        if not cand: return None
        if self.direction: cand=[a for a in cand if a.d==self.direction]
        if not cand: return None
        return min(cand,key=lambda a:(not self.sim.assign(a,self.sel,check_only=True)[0],(a.x-x)**2+(a.y-7-y)**2))
    def consume_events(self):
        s=self.sim
        for name,x,y in s.events:
            if name=='build_warn': self.toast('Builder down to three bricks!'); self.play_sound('click')
            if name in ('save','boom','fall','water','lava','crusher','build_done','assign'):
                self.play_sound(name if name in self.sounds else ('fall' if name in ('water','lava','crusher') else 'click'))
                if name in ('fall','water','lava','crusher','save'): self.effects.append((name,x,y,self.visual_time))
                if name in ('boom','save','fall','water','lava','crusher','build_done'):
                    color={'boom':(255,174,79),'save':(139,237,131),'fall':(191,191,211),'water':(88,179,235),'lava':(255,101,64),'crusher':(192,190,204),'build_done':(225,170,82)}[name]
                    for i in range(24 if name=='boom' else 8):
                        ang=random.random()*math.tau; vel=random.uniform(10,55); self.particles.append([float(x),float(y-5),math.cos(ang)*vel,math.sin(ang)*vel-12,random.uniform(.25,.65),color])
        s.events.clear(); self.particles=self.particles[-300:]
    def update(self,dt):
        self.visual_time+=dt; self.effects=[e for e in self.effects if self.visual_time-e[3]<.65][-100:]
        if self.state!='play': return
        if self.paused: return
        self.acc+=dt*self.speed; steps=0
        while self.acc>=1/TICK and steps<12 and not self.sim.result:
            self.acc-=1/TICK; self.sim.step(); steps+=1
        if steps==12: self.acc=min(self.acc,1/TICK)
        self.consume_events(); self.terrain_art.sync()
        if steps and not self.minimized:
            for a in self.sim.active:
                if a.mode in ('dig','bash','mine','build') and random.random()<.12:
                    self.particles.append([float(a.x+a.d*4),float(a.y-3),random.uniform(-18,18),random.uniform(-35,-12),.35,(190,149,94)])
            self.particles=self.particles[-300:]
        for p in self.particles: p[0]+=p[2]*dt; p[1]+=p[3]*dt; p[3]+=70*dt; p[4]-=dt
        self.particles=[p for p in self.particles if p[4]>0]
        if self.sim.result: self.end_level()
    def draw_gate(self,s,x,y,name):
        img=self.art.objects[name]
        if img:
            im=pg.transform.scale(img,(28,30)); s.blit(im,(x-14,y-29)); return
        if name=='entrance':
            pg.draw.rect(s,(24,27,42),(x-12,y-26,24,16),border_radius=2); pg.draw.rect(s,(131,148,169),(x-12,y-26,24,16),2,border_radius=2)
            pg.draw.rect(s,(65,77,101),(x-9,y-23,18,8)); pg.draw.line(s,(211,204,170),(x-9,y-24),(x+8,y-24)); pg.draw.rect(s,(12,17,25),(x-7,y-17,14,5)); pg.draw.rect(s,(101,122,142),(x-7,y-17,14,max(1,int(3+2*math.sin(self.visual_time*5))))); pg.draw.line(s,GOLD,(x-9,y-10),(x+9,y-10),2)
            pg.draw.polygon(s,GOLD,[(x-3,y-8),(x+3,y-8),(x,y-3)])
        else:
            pg.draw.polygon(s,(42,35,51),[(x-13,y+1),(x-13,y-17),(x,y-29),(x+13,y-17),(x+13,y+1)])
            pg.draw.lines(s,VIOLET,False,[(x-13,y),(x-13,y-17),(x,y-29),(x+13,y-17),(x+13,y)],3)
            pg.draw.rect(s,(7,21,28),(x-7,y-15,14,16),border_top_left_radius=5,border_top_right_radius=5)
            glow=round(174+42*math.sin(self.visual_time*4)); pg.draw.line(s,(76,glow,242),(x-7,y-1),(x+7,y-1),2)
            # The exit beacon uses the same cyan as the rescue meter.
            for j in range(5):
                h=2+round(1.5+1.5*math.sin(5*self.visual_time+j))
                pg.draw.rect(s,CYAN,(x-4+j*2,y-16-h,1,h))
            for dx in (-9,9):
                pg.draw.rect(s,CYAN,(x+dx-1,y-14,3,4)); pg.draw.rect(s,TEXT,(x+dx,y-14,1,2))
    def draw_world(self):
        s=self.sim; cam=self.camera; v=self.world; v.blit(self.bg,(0,0)); v.blit(self.terrain_art.s,(0,0),(cam,0,W,WORLD_H))
        for x,y,w,h,kind in s.level.hazards:
            xx=x-cam
            if xx+w<0 or xx>W: continue
            c=(33,96,142) if kind=='water' else (161,53,30); highlight=(95,194,225) if kind=='water' else (255,171,55)
            im=self.art.objects.get(kind)
            if kind=='crusher':
                closed=s.tick%90<42; hh=h if closed else 5
                pg.draw.rect(v,(109,120,139),(xx,y,w,hh)); pg.draw.rect(v,(223,179,73),(xx,y,w,hh),1)
                for j in range(0,w,8): pg.draw.line(v,(35,41,50),(xx+j,y),(xx+min(w-1,j+4),y+hh-1),2)
            elif im: v.blit(pg.transform.scale(im,(w,h)),(xx,y))
            else:
                pg.draw.rect(v,c,(xx,y,w,h)); t=int(self.visual_time*9)
                for j in range(0,w,5): pg.draw.line(v,highlight,(xx+j,y+(j+t)%4),(xx+min(w-1,j+4),y+(j+t+2)%4),1)
                if kind=='lava' and h>8:
                    for j in range(5,w,13):
                        by=y+4+(j+t*2)%max(1,h-5); pg.draw.circle(v,highlight,(xx+j,by),1)
        for sx,sy,_ in (s.level.spawn,)+s.level.extra_spawns: self.draw_gate(v,sx-cam,sy,'entrance')
        for ex,ey in (s.level.exit,)+s.level.extra_exits: self.draw_gate(v,ex-cam,ey,'exit')
        vw,vh=int(W/self.zoom),int(WORLD_H/self.zoom)
        if self.zoom!=1: v=pg.transform.scale(v.subsurface((0,self.camera_y,vw,vh)),(W,WORLD_H))
        for a in s.active:
            x=round((a.x-cam)*self.zoom); y=round((a.y-self.camera_y)*self.zoom)
            if not -25<=x<W+25 or not -25<=y<WORLD_H+30: continue
            im=self.art.character(a,self.zoom)
            mode='float' if a.mode=='fall' and a.float and a.fall>=12 else a.mode
            # Defer external art to the final display resolution, but keep the collision box unchanged.
            if self.state=='play' and mode in self.art.custom_modes and (self.tutorial is None or y>55): self.native_draw.append((a,x,y))
            else: v.blit(im,(x-im.get_width()//2,y-round(13*self.zoom)))
            if a.fuse: self.text(str((a.fuse+TICK-1)//TICK),x-3,y-round(29*self.zoom),self.small,GOLD,surface=v)
            if a.climb: pg.draw.rect(v,(102,208,241),(x-5,y-round(19*self.zoom),2,2))
            if a.float: pg.draw.rect(v,(248,184,100),(x+3,y-round(19*self.zoom),2,2))
            if a.mode=='build' and a.steps>=9: self.text('!',x+5,y-round(21*self.zoom),self.small,GOLD,surface=v)
        for kind,x,y,created in self.effects:
            age=self.visual_time-created; px=round((x-cam)*self.zoom); py=round((y-self.camera_y)*self.zoom)
            if not 0<=px<W or not 0<=py<WORLD_H: continue
            if kind=='save':
                pg.draw.circle(v,(133,236,132),(px,py-6),max(1,int(12*age)),1)
            elif kind in ('water','lava'):
                col=(100,192,241) if kind=='water' else (255,155,64)
                pg.draw.ellipse(v,col,(px-6,py-3,12,max(1,round(6*(1-age)))),1)
            else:
                seq=self.art.frames['fall']; im=pg.transform.scale(seq[0],(max(1,round(12*self.zoom)),max(1,round(15*self.zoom*(1-age)))))
                v.blit(im,(px-im.get_width()//2,py-im.get_height()+2))
        for x,y,vx,vy,life,col in self.particles:
            px,py=int((x-cam)*self.zoom),int((y-self.camera_y)*self.zoom)
            if -2<=px<W+2 and 0<=py<WORLD_H: pg.draw.rect(v,col,(px,py,2,2))
        self.canvas.blit(v,(0,TOP))
        if self.tutorial is not None and self.state=='play':
            target={1:120,2:239,3:230,4:130,5:150,8:258}.get(self.tutorial)
            if target is not None:
                tx=round((target-cam)*self.zoom); ty=round(({4:129,5:149}.get(self.tutorial,199)-self.camera_y)*self.zoom)+TOP
                if 8<tx<W-8:
                    pg.draw.line(self.canvas,GOLD,(tx,ty-35),(tx,ty-19),2)
                    pg.draw.polygon(self.canvas,GOLD,[(tx-4,ty-22),(tx+4,ty-22),(tx,ty-15)])
            lines=TUTORIAL_HINTS[self.tutorial]
            self.panel((8,TOP+5,380,43))
            for i,line in enumerate(lines): self.text(line,15,TOP+10+i*13,self.small,GOLD if i==0 else TEXT)
            self.text('Space / Play to continue • Retry anytime',15,TOP+36,self.tiny,MUTED)

        mx,my=self.pos(); a=self.pick(int(mx/self.zoom)+cam,int((my-TOP)/self.zoom)+self.camera_y) if TOP<=my<TOP+WORLD_H and self.state=='play' else None
        if a:
            x=round((a.x-cam)*self.zoom); y=round((a.y-self.camera_y)*self.zoom)+TOP; pg.draw.rect(self.canvas,GOLD,(x-round(9*self.zoom),y-round(21*self.zoom),round(18*self.zoom),round(23*self.zoom)),1); self.text(f'#{a.id} {a.mode.upper()}',max(2,min(W-95,x-22)),max(TOP,y-32),self.tiny,GOLD)
        if self.paused and self.state=='play':
            r=pg.Rect(470 if self.tutorial is not None else 246,TOP+8,148,22); pg.draw.rect(self.canvas,(20,29,44),r,border_radius=4); self.text('PAUSED • Assign skills',*r.center,self.small,GOLD,True)
    def draw_play(self):
        s=self.sim; self.draw_world(); self.canvas.fill(PANEL,(0,0,W,TOP)); pg.draw.line(self.canvas,LINE,(0,31),(W,31))
        self.text(f'{"C" if self.index<20 else "V"}{self.index%20+1:02}  {s.level.name}' if self.tutorial is None else f'ACADEMY {self.tutorial+1}/{len(TUTORIALS)}',7,3,self.font); self.text(f'{s.level.category}  |  Out {s.spawned}/{s.level.total}  Lost {s.lost}',7,17,self.small,MUTED)
        self.text(f'SAFE {s.saved}/{s.level.required}',260,3,self.medium,GREEN if s.saved>=s.level.required else CYAN)
        pg.draw.rect(self.canvas,LINE,(260,24,104,3))
        pg.draw.rect(self.canvas,GREEN if s.saved>=s.level.required else CYAN,
                     (260,24,min(104,104*s.saved//max(1,s.level.required)),3))
        self.text(f'{s.remaining//60:02}:{s.remaining%60:02}',382,5,self.medium,GOLD if s.remaining<30 else TEXT)
        self.button('Pause' if not self.paused else 'Play',(435,3,45,24),lambda:setattr(self,'paused',not self.paused),self.paused)
        self.button(f'{self.speed}x',(484,3,33,24),lambda:setattr(self,'speed',{1:2,2:4,4:1}[self.speed]))
        self.button('Retry',(521,3,40,24),lambda:self.confirm('Restart this level?',self.restart))
        self.button('Help',(565,3,32,24),self.show_help)
        self.button('Menu',(601,3,34,24),self.pause_menu)
        self.canvas.fill(PANEL,(0,296,W,64)); pg.draw.line(self.canvas,LINE,(0,296),(W,296))
        # Eight skill buttons, with animated representative sprite artwork.
        modes=('climb','float','walk','block','build','bash','mine','dig')
        for i,(skill,mode) in enumerate(zip(SKILLS,modes)):
            x=4+i*58; r=pg.Rect(x,299,55,42); enabled=s.stock[skill]>0
            pg.draw.rect(self.canvas,(22,70,89) if self.sel==skill else ((35,46,87) if enabled else (25,31,41)),r,border_radius=3)
            pg.draw.rect(self.canvas,CYAN if self.sel==skill else LINE,r,1,border_radius=3)
            seq=self.art.frames[mode]; im=seq[(int(self.visual_time*6))%len(seq)]; self.canvas.blit(pg.transform.scale(im,(16,20)),(x+3,301)); self.text(str(s.stock[skill]),x+25,302,self.medium,TEXT if enabled else MUTED)
            self.text(f'{i+1} {SHORT[i]}',x+27,332,self.tiny,TEXT if enabled else MUTED,True)
            self.buttons.append((r,lambda skill=skill:setattr(self,'sel',skill)))
        self.text('RATE',484,299,self.tiny,MUTED)
        self.button('-',(532,298,19,15),lambda:s.set_rate(s.rate+8),font=self.tiny)
        self.text(str(105-s.rate),567,305,self.small,center=True)
        self.button('+',(582,298,19,15),lambda:s.set_rate(s.rate-8),font=self.tiny)
        self.button('End',(605,298,29,15),self.finish_now,enabled=s.saved>=s.level.required,font=self.tiny)
        self.button('Nuke',(436,342,36,16),lambda:self.confirm('Nuke all remaining lemmings?',self.do_nuke),font=self.tiny)
        self.button(f'Z {self.zoom:g}x',(478,342,48,16),self.cycle_zoom,font=self.tiny)
        # Minimap is a lightweight material silhouette, not a second render of the scene.
        r=pg.Rect(486,315,146,26); pg.draw.rect(self.canvas,(13,20,31),r); tw=s.level.width
        key=(self.terrain_art,self.terrain_art.revision)
        if key!=self.mini_key: self.mini=pg.transform.scale(self.terrain_art.s,(r.w,r.h)); self.mini_key=key
        self.canvas.blit(self.mini,r)
        pg.draw.rect(self.canvas,(192,218,237),(r.x+int(self.camera*r.w/tw),r.y+int(self.camera_y*r.h/WORLD_H),max(1,int(W/self.zoom*r.w/tw)),max(1,int(r.h/self.zoom))),1)
        for a in s.active: pg.draw.rect(self.canvas,GREEN,(r.x+int(a.x*r.w/tw),r.y+int(a.y*r.h/WORLD_H),1,1))
        pg.draw.rect(self.canvas,LINE,r,1)
        hover=next((skill for i,skill in enumerate(SKILLS) if pg.Rect(4+i*58,299,55,42).collidepoint(self.pos())),None)
        hint=DESCRIPTIONS[SKILLS.index(hover)] if hover else (self.notice if self.notice_until>self.visual_time else (s.level.hint if self.hints_on else 'Hints off • T to toggle hints'))
        self.text(hint[:76],7,346,self.tiny,GOLD if hover or self.notice_until>self.visual_time else MUTED)
    def show_help(self): self.help_return=self.state; self.state='help'; self.dragging=False
    def do_nuke(self):
        self.sim.nuke(); self.change_state('play'); self.paused=False
    def finish_now(self):
        if self.sim.saved>=self.sim.level.required: self.sim.finish(); self.end_level()
    def draw_menu(self):
        self.canvas.fill(BG)
        self.canvas.blit(self.bg,(0,48))
        self.panel((171,8,298,343))
        self.text('F R A M E V I S I O N    /    A R C A D E',191,20,self.small,CYAN)
        title=self.big.render('FRAME',True,TEXT)
        subtitle=self.big.render('LEMMINGS',True,CYAN)
        wordmark=pg.Surface((title.get_width()+subtitle.get_width(),title.get_height()),pg.SRCALPHA)
        wordmark.blit(title,(0,0)); wordmark.blit(subtitle,(title.get_width(),0))
        self.canvas.blit(pg.transform.smoothscale(wordmark,(261,39)),(189,36))
        for i in range(40):
            color=CYAN if str(i) in self.highscores else (57,69,105) if i<20 else (83,59,122)
            pg.draw.rect(self.canvas,color,(191+i*6+(10 if i>=20 else 0),85,5,4))
        self.text(f'{len(self.highscores)} / 40 levels complete',191,94,self.small,MUTED)
        for i,label in enumerate(('Classic Campaign','Veteran Campaign')):
            y=117+i*37
            self.button('',(190,y,260,32),lambda i=i:self.select_campaign(i),active=i==0)
            self.text(label,201,y+7,self.medium)
            count=sum(str(j) in self.highscores for j in range(i*20,i*20+20))
            self.text(f'{count:02}/20',419,y+16,self.small,CYAN if not i else VIOLET,True)
        self.button('Academy  /  9 lessons',(190,191,260,28),self.start_tutorial,font=self.font)
        self.button('How to Play',(190,225,127,25),self.show_help,font=self.font)
        self.button('Settings',(323,225,127,25),self.open_settings,font=self.font)
        self.button('High Scores',(190,256,127,25),self.open_scores,font=self.font)
        self.button('Exit',(323,256,127,25),lambda:setattr(self,'running',False),font=self.font)
        crew=self.art.frames['walk']
        for i in range(9):
            frame=crew[(int(self.visual_time*7)+i)%len(crew)]
            self.canvas.blit(pg.transform.scale(frame,(24,30)),(193+i*28,299))
        pg.draw.line(self.canvas,CYAN,(190,328),(316,328),2)
        pg.draw.line(self.canvas,VIOLET,(322,328),(450,328),2)
    def toggle_hints(self): self.hints_on=not self.hints_on; self.persist()
    def toggle_sound(self): self.sound_on=not self.sound_on; self.persist(); self.play_sound('click')
    def draw_select(self):
        self.canvas.fill(BG); name=('CLASSIC','VETERAN')[self.campaign]; base=self.campaign*20
        self.text(name+' CAMPAIGN',12,9,self.big,VIOLET if self.campaign else CYAN); self.button('Back',(565,9,65,24),lambda:self.change_state('menu'))
        unlocked=self.unlocked if not self.campaign else self.veteran_unlocked
        self.button(f'Continue {unlocked%20+1:02}',(445,9,112,24),lambda:self.start(unlocked))
        for j in range(20):
            i=base+j; l=LEVELS[i]; col=j//5; row=j%5; x=8+col*158; y=49+row*56
            enabled=i<=unlocked; r=(x,y,150,51); self.panel(r); rec=self.highscores.get(str(i),{})
            self.text(f'{j+1:02}  {l.category}',x+5,y+4,self.small,GREEN if rec else MUTED)
            self.text(l.name[:23],x+5,y+17,self.small,TEXT if enabled else MUTED)
            self.text((f'{rec["medal"]} {rec["saved"]}/{l.total}' if rec else f'Rescue {l.required}/{l.total}') if enabled else 'LOCKED',x+5,y+34,self.small,GOLD if rec else MUTED)
            if enabled:
                self.buttons.append((pg.Rect(r),lambda i=i:self.start(i)))
                if pg.Rect(r).collidepoint(self.pos()): pg.draw.rect(self.canvas,GOLD,r,1,border_radius=4)
        self.text('DJ Grizzly: Get going fast! Rescue enough crew to unlock the next puzzle.',320,343,self.small,MUTED,True)
    def draw_scores(self):
        self.canvas.fill(BG); self.text('RESCUE RECORDS',12,9,self.big,CYAN)
        self.button('Back',(565,9,65,24),lambda:self.change_state(self.score_return))
        self.button('Classic',(320,9,110,24),lambda:setattr(self,'score_campaign',0),active=self.score_campaign==0)
        self.button('Veteran',(437,9,110,24),lambda:setattr(self,'score_campaign',1),active=self.score_campaign==1)
        base=self.score_campaign*20; entries=[e for k,e in self.highscores.items() if base<=int(k)<base+20]
        total=sum(e['points'] for e in entries); perfect=sum(e['medal']=='Gold' for e in entries)
        self.text(f'{total:,} points | {len(entries)}/20 complete | {perfect} perfect',12,39,self.medium,GREEN)
        self.text('LEVEL',12,61,self.small,MUTED); self.text('MEDAL',322,61,self.small,MUTED); self.text('RESCUED',402,61,self.small,MUTED); self.text('TIME',490,61,self.small,MUTED); self.text('POINTS',565,61,self.small,MUTED)
        for j in range(20):
            i=base+j; level=LEVELS[i]; y=76+j*13; e=self.highscores.get(str(i))
            if j%2==0: pg.draw.rect(self.canvas,PANEL,(8,y-1,624,13))
            self.text(f'{j+1:02}  {level.name}',12,y,self.small,TEXT if e else MUTED)
            if e:
                self.text(e['medal'],322,y,self.small,GOLD); self.text(f"{e['saved']}/{level.total}",402,y,self.small); self.text(f"{e['ticks']//TICK}s",490,y,self.small); self.text(f"{e['points']:,}",565,y,self.small,GOLD)
            else: self.text('—',565,y,self.small,MUTED)
        self.text('1,000 per rescue + seconds remaining. Gold = all rescued.',320,347,self.small,MUTED,True)
    def draw_help(self):
        self.canvas.fill(BG); self.text('HOW TO PLAY',12,8,self.big,GOLD); self.button('Back',(565,9,65,24),lambda:setattr(self,'state',self.help_return))
        self.text('Guide the crew from the entrance to the exit. Rescue the required number.',12,43,self.font)
        self.text('Click a skill, then click a character. Skills are limited; pause to plan.',12,60,self.font,MUTED)
        for i,desc in enumerate(DESCRIPTIONS):
            y=84+i*22; pg.draw.rect(self.canvas,PANEL,(8,y,624,20),border_radius=2); self.text(f'{i+1}',17,y+4,self.font,GOLD); self.text(desc,40,y+4,self.font)
        self.text('Space/P: tactical pause   Esc: menu   .: single tick   D: direction',12,270,self.small)
        self.text('Arrows / wheel / minimap: scroll   +/-: release rate   F11: fullscreen',12,286,self.small)
        self.text('Z: zoom  Up/Down: vertical pan  N: nuke  T: hints. Follow arrows on teal walls.',12,302,self.small,MUTED)
        self.text('End when quota is met; Nuke needs confirmation. Gold = rescue everyone.',12,318,self.small,MUTED)
        self.text('Progress saves automatically after a successful level.',12,334,self.small,MUTED)
    def draw_result(self):
        self.draw_world(); shade=pg.Surface((W,H),pg.SRCALPHA); shade.fill((5,9,16,195)); self.canvas.blit(shade,(0,0)); s=self.sim
        if s.result=='won' and self.visual_time-self.win_time<3:
            age=self.visual_time-self.win_time
            for cx,cy,delay in ((55,85,0),(585,95,.35),(72,250,.7),(565,245,1.05)):
                t=age-delay
                if 0<t<1.6:
                    radius=round(8+38*t)
                    for i in range(16):
                        ang=i*math.tau/16; color=(CYAN,VIOLET,GOLD)[i%3]
                        pg.draw.circle(self.canvas,color,(round(cx+math.cos(ang)*radius),round(cy+math.sin(ang)*radius+8*t*t)),max(1,round(3-t)))
        self.panel((117,37,406,264))
        if s.result=='won':
            line=('Every last one made it. Drop the beat!' if s.saved==s.level.total else
                  ('Queue cleared. Next crew on deck!', 'Rescue complete. Roll the credits!', 'Saved and exported. Nice work!')[self.index%3])
        else:
            line=('Out of time. Let’s rewind.' if s.remaining<=0 else 'That take needs a little editing.')
        self.text('DJ Grizzly: '+line,320,53,self.small,VIOLET,True)
        self.text('CREW RESCUED!' if s.result=='won' else 'TRY AGAIN',320,85,self.big,CYAN if s.result=='won' else (255,148,150),True)
        self.text(s.level.name,320,112,self.medium,center=True); self.text(f'Rescued {s.saved}/{s.level.total}   Required {s.level.required}',320,139,self.font,center=True)
        self.text(f'Lost {s.lost}   Time {s.tick//TICK}s',320,157,self.small,MUTED,True)
        if self.tutorial is not None:
            if s.result=='won':
                self.text('Training complete • no score recorded',320,173,self.small,GOLD,True)
                self.button('Next lesson' if self.tutorial+1<len(TUTORIALS) else 'Start Level 1',(167,181,306,30),lambda:self.start_tutorial(self.tutorial+1) if self.tutorial+1<len(TUTORIALS) else self.start(0),font=self.medium)
            else: self.text('Try again. Follow the lesson instructions.',320,193,self.small,GOLD,True)
            self.button('Retry lesson',(167,222,306,30),self.restart,font=self.font)
            self.button('Main menu',(167,260,306,27),lambda:self.change_state('menu'),font=self.font)
            return
        if s.result=='won':
            self.text(f'{medal(s.level,s.saved)} medal | Score: {self.last_score:,}'+(' | NEW BEST!' if self.new_best else ''),320,169,self.small,GOLD,True)
            label='Next level' if self.index%20<19 else 'Campaign complete!'
            self.button(label,(167,181,306,30),lambda:self.start(self.index+1) if self.index%20<19 else self.change_state('select'),font=self.medium)
        else: self.text(s.level.hint[:76] if self.hints_on else 'Try a different route or skill combination.',320,193,self.small,GOLD,True)
        self.button('Replay',(167,222,145,30),self.restart,font=self.font); self.button('Level select',(328,222,145,30),lambda:setattr(self,'state','select'),font=self.font)
        self.button('Main menu',(167,260,306,27),lambda:setattr(self,'state','menu'),font=self.font)
    def overlay(self,title):
        if self.sim is not None and (self.state!='settings' or self.settings_return!='menu'): self.draw_world()
        else: self.canvas.blit(self.bg,(0,TOP))
        shade=pg.Surface((W,H),pg.SRCALPHA); shade.fill((5,9,16,185)); self.canvas.blit(shade,(0,0)); self.panel((155,15,330,330)); self.text(title,320,36,self.big,CYAN,True)
    def draw_pause(self):
        self.overlay('CREW ON BREAK'); self.text(self.sim.level.name,320,61,self.medium,center=True)
        items=[('Resume',lambda:self.change_state('play')),('Restart level',lambda:self.confirm('Restart this level?',self.restart)),('Settings',self.open_settings),('Controls & help',self.show_help),('High scores',self.open_scores),('Main menu',lambda:self.confirm('Abandon this level?',lambda:self.change_state('menu'))),('Exit game',lambda:self.confirm('Exit and abandon this level?',lambda:setattr(self,'running',False)))]
        self.text('DJ Grizzly: Even the worker needs a break.',320,327,self.small,VIOLET,True)
        for i,(label,action) in enumerate(items): self.button(label,(190,80+i*35,260,29),action,font=self.medium)
    def draw_confirm(self):
        self.overlay('CONFIRM'); self.text(self.confirm_label,320,125,self.medium,center=True)
        self.button('Cancel',(190,180,125,35),self.confirm_no,font=self.medium)
        self.button('Yes',(325,180,125,35),self.confirm_yes,font=self.medium)
    def cycle_background(self):
        opts=(0,15,40,60,100); self.bg_opacity=opts[(opts.index(self.bg_opacity)+1)%len(opts)]
        self.bg=self.make_background(self.index if self.tutorial is None else self.tutorial); self.persist()
    def draw_settings(self):
        self.overlay('FRAMEVISION SETUP')
        self.button('Sound: '+('On' if self.sound_on else 'Off'),(190,90,260,32),self.toggle_sound,font=self.medium)
        self.button('Hints: '+('On' if self.hints_on else 'Off'),(190,130,260,32),self.toggle_hints,font=self.medium)
        self.button('Toggle fullscreen',(190,170,260,32),self.toggle_fullscreen,font=self.medium)
        self.button(f'Background: {self.bg_opacity}%',(190,210,260,32),self.cycle_background,font=self.medium)
        self.button('Back',(190,280,260,32),lambda:self.change_state(self.settings_return),font=self.medium)
    def draw(self):
        self.buttons=[]; self.native_draw=[]; self.canvas.fill(BG)
        if self.state=='menu': self.draw_menu()
        elif self.state=='select': self.draw_select()
        elif self.state=='scores': self.draw_scores()
        elif self.state=='help': self.draw_help()
        elif self.state=='play': self.draw_play()
        elif self.state=='result': self.draw_result()
        elif self.state=='pause': self.draw_pause()
        elif self.state=='confirm': self.draw_confirm()
        elif self.state=='settings': self.draw_settings()
        w,h=self.screen.get_size(); scale=min(w/W,h/H); sw,sh=max(1,int(W*scale)),max(1,int(H*scale)); ox,oy=(w-sw)//2,(h-sh)//2
        self.screen.fill((6,10,15)); self.screen.blit(pg.transform.scale(self.canvas,(sw,sh)),(ox,oy))
        if self.native_draw:
            oldclip=self.screen.get_clip(); self.screen.set_clip((ox,oy+round(TOP*scale),sw,round(WORLD_H*scale)))
            for a,x,y in self.native_draw:
                im=self.art.native_character(a,self.zoom,scale)
                if im is not None: self.screen.blit(im,(ox+round(x*scale)-im.get_width()//2,oy+round((TOP+y-13*self.zoom)*scale)))
            self.screen.set_clip(oldclip)
        pg.display.flip()
    def run(self):
        try:
            while self.running:
                dt=min(.08,self.clock.tick(30 if self.minimized else (60 if self.state=='play' and not self.paused else 20))/1000)
                for e in pg.event.get(): self.event(e)
                self.update(dt)
                if not self.minimized: self.draw()
        finally: pg.quit()

def acquire_game_lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    handle=path.open('a+b')
    try:
        handle.seek(0,os.SEEK_END)
        if handle.tell()==0: handle.write(b'0'); handle.flush()
        handle.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        return handle
    except (OSError,ImportError):
        handle.close(); return None

def main():
    global pg
    if '--self-test' in sys.argv: return self_test()
    try: import pygame as pg
    except ImportError:
        print('FrameLemmings requires the same Pygame installation as FrameBubble.'); return 1
    try: lock=acquire_game_lock(SAVE.parent/'framelemmings.lock')
    except OSError as e:
        print('FrameLemmings could not open its save folder:',e); return 1
    if lock is None:
        print('FrameLemmings is already running.'); return 0
    try: Game().run()
    finally: lock.close()
    return 0
if __name__=='__main__': raise SystemExit(main())
