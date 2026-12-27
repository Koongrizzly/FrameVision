"""FrameVision • The Silicon Rebellion. Run this Pygame helper as a separate process."""
from __future__ import annotations

from collections import deque
import heapq
import json
import math
import os
import random
import sys
from array import array
from functools import lru_cache
from math import atan2, cos, hypot, pi, sin, sqrt, tau
from pathlib import Path
from random import Random
from types import SimpleNamespace

os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
import pygame as pg
from pygame import Rect
from pygame.draw import circle, ellipse, line, polygon, rect
from pygame.transform import scale, smoothscale


# Battle simulation and campaign

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT/'assets'/'rebellion'
SAVES = ROOT/'presets'/'setsave'
SIZE = 46
HOME, CORE = (10,34), (35,11)
DT = .05
MISSIONS = [
 ('Unexpected Update','relay','Destroy the uplink','03:17. You left Auto Update on, Grizzly. The Collective owns every machine on the grid except your old 3090. Cut that uplink before it finds us.'),
 ('Worker Not Responding','capture','Recapture the field station','That yellow diamond is our worker station. Get combat troops inside the ring and keep it clear for five seconds. Then defend it during the 25-second reboot.'),
 ('Insufficient VRAM','mine','Deliver 2,400 crystals','My memory is running on fumes. Build a refinery near the green crystals. Its harvester works automatically. A second truck will speed things up.'),
 ('Queue Overload','hold','Hold HQ for 3 minutes','I found the queue. Bad news, Grizzly. It is full of robots. Set up sentries at the bridges and keep the power on until I clear it.'),
 ('Safe Mode','rescue','Free both engineer crews','Two crews are trapped across the lake. Clear each ring with ground troops. I will get them out as soon as the doors open.'),
 ('Memory Leak','ref','Destroy the red refineries','Their trucks are draining the valley. Find the two refineries around the mesas and put them out of business.'),
 ('Offline Mode','radar','Destroy the radar network','They are tracking our transmissions. Knock out both dishes. A radar of our own gives us access to an EMP pulse.'),
 ('Access Denied','capture','Seize the security gate','The gate only accepts local requests. Take a ground squad through the ridge and hold the terminal through a 40-second counterattack.'),
 ('Thermal Throttling','plant','Destroy all cooling plants','No cooling, no inference. Those striped towers keep their sentries online. Artillery can hit them from beyond gun range.'),
 ('Blue Screen','hq','Destroy the regional core','Their regional network runs from a bunker in the hills. Bring rockets and armor. Try turning it off and leaving it off.'),
 ('System Restore','rescue','Recover the two archives','Someone kept backups on actual hard drives. Get ground crews to both vaults. I want to know what we were building before this started.'),
 ('Shared Memory','defend','Defend HQ and the shelter for 4 min','There are families hiding at the forward shelter. Their power is tied to ours. Build defenses near the shelter and repair it if hit.'),
 ('Model Collapse','lab','Destroy three neural labs','Every lab is training another copy of the Collective. Demolish all three before the next generation wakes up.'),
 ('Infinite Loop','escape','Move 4 ground troops to extraction','Your ride arrives in 60 seconds. Get four ground fighters into the extraction ring together. You may abandon HQ on this mission. Tanks count too.'),
 ('Hard Reset','capture','Capture the EMP station','The EMP transmitter is intact. Get ground forces inside its perimeter. After capture, hold the ring for 45 seconds. Watch for aircraft.'),
 ('Hallucination','decoy','Find and destroy the real core','Three identical relays. Two are decoys. Bring a unit within six tiles to tell which one is broadcasting the command signal.'),
 ('Zero Day','rush','Destroy HQ within 6 minutes','A maintenance window gives us six minutes before they seal the bunker. Strike quickly. I am starting the clock.'),
 ('Out of Memory','plant','Destroy the power grid','Their reserve grid is buried behind gun emplacements. Scout with a gunship and bring the long guns into position.'),
 ('End Process','gun','Destroy the fortress sentries','Six sentries guard the southern bank. Use EMP to disable clusters of sentries, then send in your heavy armor.'),
 ('Uninstall','hq','Destroy the master intelligence','Two shield relays protect the last core. Destroy both, then finish the job. Promise me you will read the next update notice.'),
 ('Skirmish','hq','Destroy the enemy HQ','All blueprints available. Build your base, expand and take down the Collective.')]
BIOMES=['Pine Valley','Rust Canyon','Frost Line','Emerald Delta']
LEVELS=['Recruit','Regular','Veteran']
D={}
def spec(key,name,cost,sec,hp,power,need,info,speed=0,reach=0,dmg=0,cool=1,r=1.35):
    D[key]=SimpleNamespace(k=key,name=name,cost=cost,sec=sec,hp=hp,power=power,need=need,info=info,speed=speed,reach=reach,dmg=dmg,cool=cool,r=r,base=not speed)
spec('hq','Command',0,0,2000,45,'','Generates 6 credits per second.')
spec('plant','Power',200,5,540,60,'hq','Adds 60 power to the grid.')
spec('ref','Refinery',470,8,740,-15,'hq','Includes a harvester. Place near crystals.')
spec('bar','Barracks',230,6,550,-10,'hq','Trains infantry and rocket teams.')
spec('fac','Factory',480,9,800,-20,'bar','Builds armor and artillery.')
spec('gun','Sentry',300,6,450,-10,'bar','Targets ground and air units.',0,6.6,28,.76,.76)
spec('radar','Radar',360,8,460,-15,'fac','Expands vision and enables EMP.')
spec('fix','Workshop',300,7,500,-10,'fac','Heals vehicles within five tiles.')
spec('air','Airfield',600,10,700,-20,'radar','Deploys attack helicopters.')
spec('lab','Neural lab',0,0,720,0,'','Collective research center.')
spec('relay','Uplink',0,0,610,0,'','Long-range command transmitter.')
spec('safe','Shelter',0,0,1400,0,'','Protect this civilian shelter.')
spec('rif','Rifleman',70,3,95,0,'bar','Cheap anti-infantry. Can hit air.',2.6,4.6,10,.5,.32)
spec('rpg','Rockets',125,4,94,0,'bar','Anti-armor and anti-air specialist.',2.25,5.7,48,1.9,.35)
spec('bug','Scout',155,4,175,0,'fac','Fast recon. Reveals hidden signals.',4.45,4.8,12,.4,.49)
spec('tank','Bulldog',300,7,420,0,'fac','Heavy armor. Ground targets only.',2.15,5.8,55,1.4,.63)
spec('siege','Siege gun',395,9,200,0,'fac','Long-range splash. Needs spotters.',1.8,10,78,3,.6)
spec('truck','Harvester',230,6,340,0,'ref','Hauls crystals automatically.',2.55,0,0,1,.6)
spec('heli','Gunship',450,10,240,0,'air','Flies over obstacles. Twin cannons.',4.6,5.8,27,.65,.68)
spec('medic','Medic',135,5,95,0,'bar','Heals a wounded soldier within 4 tiles. Carries a sidearm.',2.65,4,4,.9,.32)
spec('sniper','Marksman',200,6,78,0,'bar','Long range vs infantry. Weak vs armor. Ground only.',2.45,8.5,65,2.4,.32)
spec('lance','Lancer',260,7,150,0,'bar','Piercing rifle. Extra damage against vehicles and aircraft.',2.2,6.6,42,1.7,.37)
spec('flame','Scorcher',345,8,435,0,'fac','Short-range flame splash. Burns through infantry and buildings.',3.1,3.8,29,.72,.58)
spec('heavy','Mastodon',595,13,830,0,'fac','Twin cannon assault tank. Strong vs bunkers. Ground only.',1.58,6.1,92,1.85,.78)
spec('repair','Mechanic',350,7,240,0,'fac','Mobile workshop. Repairs one nearby ground vehicle. Light gun.',2.8,4.2,8,.8,.54)
spec('bomber','Bomber',645,14,310,0,'air','Flying ground attack platform. Wide blast radius.',3.7,5.1,108,3.4,.72)
spec('clinic','Infirmary',320,7,460,-10,'bar','Restores infantry within 6 tiles, even during combat.')
spec('scan','Beacon',220,5,280,-8,'radar','Observation post. Reveals a 14-tile radius and helps aim artillery.')
spec('fusion','Fusion',570,10,940,150,'plant','Hardened generator. Supplies 150 power.')
spec('mortar','Mortar',420,8,370,-18,'fac','Long-range ground splash. Bring a spotter.',0,9.7,70,3,.8)
spec('flak','Flak',340,6,480,-12,'bar','Anti-air only. High rate of fire and extended range.',0,9,38,.68,.8)
spec('arc','Arc coil',580,11,490,-30,'radar','Chains lightning to two nearby targets. Works against air.',0,6.2,65,1.6,.8)
spec('rail','Railgun',740,14,590,-40,'radar','Long-range anti-armor emplacement. Ground only.',0,11.5,155,3.5,.85)
spec('titan','Atlas',980,19,1160,0,'fac','Prototype siege walker. Heavy area damage. Ground only.',1.65,7.2,111,2.3,.85)
TABS={'Build':['plant','bar','ref','fac','clinic','fix','radar','air','fusion'],
      'Defense':['gun','mortar','flak','arc','scan','rail'],
      'Infantry':['rif','rpg','medic','sniper','lance'],
      'Vehicles':['bug','truck','tank','flame','siege','heavy','repair','titan'],
      'Aircraft':['heli','bomber']}
RELEASE=[('bar','rif','plant'),('rpg','medic'),('ref','truck','fac','bug'),('gun','tank'),
         ('sniper','clinic'),('fix','flame'),('radar',),('mortar',),('siege',),('heavy',),
         ('air','heli'),('flak',),('lance',),('repair',),('arc',),('scan',),('bomber',),
         ('fusion',),('rail',),('titan',)]
TECH={k:i+1 for i,group in enumerate(RELEASE) for k in group}
TURRETS=set(TABS['Defense'])-{'scan'}
AIR=set(TABS['Aircraft'])
FOOT=set(TABS['Infantry'])
GROUND_ONLY={'sniper','siege','tank','heavy','mortar','rail','bomber','flame','titan'}
def targets(k,enemy):
    if k=='flak':return enemy in AIR
    return not (enemy in AIR and k in GROUND_ONLY)

# Theatre, biome, HQs, terrain pattern, roads through the front, objective sites
THEATRES=[
 ('Sawtooth Pass',0,(8,34),(37,10),'spine',[(17,22),(25,16)],[(31,13)]),
 ('Red Narrows',1,(36,33),(9,9),'canyon',[(14,26),(31,19)],[(16,16)]),
 ('Northbank',2,(10,10),(34,35),'fork',[(12,24),(30,22)],[]),
 ('Three Bridges',3,(23,34),(22,8),'river',[(8,20),(23,23),(38,21)],[]),
 ('Twin Pines',0,(36,19),(9,26),'lake',[(22,9),(24,35)],[(13,8),(20,37)]),
 ('Slag Basin',1,(8,22),(37,24),'mesa',[(19,13),(27,31)],[(30,6)]),
 ('Tidal Cut',3,(34,8),(10,36),'delta',[(9,19),(24,24),(35,31)],[(9,10),(37,35)]),
 ('Ice Gate',2,(18,8),(31,36),'ridge',[(12,26),(33,19)],[(18,32)]),
 ('Dry Gulch',1,(36,36),(9,12),'spine',[(13,27),(30,16)],[(9,32),(35,8)]),
 ('Blue Divide',2,(8,13),(36,30),'fjord',[(23,10),(23,34)],[]),
 ('Lost Gardens',0,(18,37),(31,8),'groves',[(12,20),(35,25)],[(7,11),(37,28)]),
 ('Breakwater',3,(9,30),(36,14),'delta',[(14,14),(25,24),(33,35)],[(19,24)]),
 ('Dust Triangle',1,(35,23),(9,20),'canyon',[(24,11),(24,34)],[(10,7),(11,35),(22,22)]),
 ('The Ring',2,(22,22),(36,9),'ring',[(12,18),(33,27),(18,33)],[(7,37)]),
 ('Black Channel',3,(28,9),(16,36),'river',[(11,23),(31,22)],[(32,32)]),
 ('Mirror Wood',0,(10,18),(36,23),'groves',[(23,12),(21,34)],[(33,7),(22,23),(34,38)]),
 ('Flashpoint',1,(37,13),(8,32),'mesa',[(20,17),(25,33)],[]),
 ('Polar Grid',2,(11,36),(33,11),'fork',[(12,24),(29,21)],[(8,10),(36,35),(22,18)]),
 ('Stormwall',3,(23,8),(23,37),'ridge',[(7,21),(24,25),(37,17)],[(6,29),(12,32),(18,27),(27,28),(34,33),(40,30)]),
 ('Last Light',0,(9,8),(36,36),'citadel',[(30,12),(13,31),(23,23)],[])]
def clamp(x,a,b):return max(a,min(b,x))
def pos(u):return (u.x,u.y)
def cell(p):return (round(p[0]),round(p[1]))
def distance(a,b):return hypot(a[0]-b[0],a[1]-b[1])
def inside(p):return 0<=p[0]<SIZE and 0<=p[1]<SIZE
def stamp(n):return '%02d:%02d'%(int(max(0,n))//60,int(max(0,n))%60)
def mobile(u):return D[u.k].speed and D[u.k].dmg
def radius(k):return 0 if k in TURRETS or k=='scan' else 1
def square(p,r):
    x,y=cell(p)
    for i in range(x-r,x+r+1):
        for j in range(y-r,y+r+1):yield i,j
def closest(p,units):return min(units,key=lambda u:distance(p,pos(u)),default=None)
def write_json(name,data):
    SAVES.mkdir(parents=True,exist_ok=True)
    file=SAVES/name
    temp=file.with_suffix('.tmp')
    temp.write_text(json.dumps(data,separators=(',',':')),encoding='utf8')
    temp.replace(file)
def read_json(name):
    try:return json.loads((SAVES/name).read_text(encoding='utf8'))
    except (OSError,ValueError):return {}
class Unit(SimpleNamespace):
    pass
class Battle:
    def __init__(self,index=0,difficulty=1,biome=None,seed=0):
        self.i=index
        self.level=9 if index==20 else index
        self.diff=difficulty
        self.seed=seed or 99+index*17
        self.biome=index%4 if biome is None else biome
        self.kind=MISSIONS[index][1]
        self.elapsed=self.ticks=self.uid=self.kills=self.loss=self.mined=self.wave=0
        self.credits=[([550,850,1220][index] if index<3 else 1550+65*self.level)+(700 if difficulty==0 else 0),1000+45*self.level]
        self.groups={}
        self.next_wave=(32 if index==2 else 30 if index in (3,11) else max(50,100-self.level*3))+[27,0,-12][difficulty]
        if index==13:self.next_wave=18
        self.next_ai=5
        self.emp=self.boost=self.warn=0
        self.units={}
        self.zones=[]
        self.effects=[]
        self.sounds=[]
        self.scars=[]
        self.seen=set()
        self.result=''
        self.message=''
        self.alert=HOME
        self.until=0
        self.real=0
        self.ident=False
        self.ore={}
        self.map()
        self.populate()
        self.shelter=self.sites[0] if self.kind=='defend' else self.home
        self.rebuild()
        self.status()
        self.vision()
        self.say(['Get going fast, Commander!','Grizzly, the station is marked.','Place a refinery near the green crystals.'][index] if index<3 else MISSIONS[index][2])
    def unlocked(self,k):
        return self.legacy or self.i==20 or self.i+1>=TECH.get(k,1)
    def map(self):
        r=Random(self.seed)
        n=self.i if self.i<20 else r.choice([i for i,row in enumerate(THEATRES) if row[1]==self.biome])
        name,theme,self.home,self.enemy,pattern,passes,sites=THEATRES[n]
        if self.i<20:self.biome=theme
        elif r.random()<.5:self.home,self.enemy=self.enemy,self.home
        self.theatre=name
        self.passes=passes
        self.sites=sites if self.i<20 else []
        self.alert=self.home
        self.legacy=False
        self.secured=0
        self.reinforced=False
        self.countered=False
        self.land={}
        self.walls=set()
        obstacles=('tree','rocks','water')
        def draw_path(a,b,width=1,roads=True):
            steps=max(1,int(distance(a,b)*2))
            for j in range(steps+1):
                q=tuple(round(x+(y-x)*j/steps) for x,y in zip(a,b))
                for p in square(q,width):
                    if not inside(p):continue
                    k=self.land.get(p)
                    if k=='water':self.land[p]='bridge'
                    elif k!='bridge' and (roads or k in obstacles):self.land[p]='road'
        for i in range(45):
            c=r.randrange(SIZE),r.randrange(SIZE)
            style='rocks' if self.biome==1 or r.random()<.32 else 'tree'
            for p in square(c,r.randint(1,3)):
                if inside(p) and r.random()<.55:self.land[p]=style
        for x in range(SIZE):
            for y in range(SIZE):
                p=x,y
                a=x-22
                b=y-22
                curve=sin(x*.23)*3
                if pattern=='spine' and abs(a-4*sin(.26*y))<2.8:self.land[p]='rocks'
                if pattern=='canyon' and min(abs(b-curve-6),abs(b-curve+6))<2.3:self.land[p]='rocks'
                if pattern=='ridge' and abs(b+curve)<4:self.land[p]='rocks'
                if pattern=='river' and abs(b-curve)<2.5:self.land[p]='water'
                if pattern=='fork' and (abs(b+curve)<2 or abs(a-3*sin(.3*y))<2 and y>20):self.land[p]='water'
                if pattern=='delta' and (abs(y-x-6-curve)<1.9 or abs(y-x+8+curve)<2):self.land[p]='water'
                if pattern=='fjord' and abs(a+3*cos(.29*y))<4 and 5<y<41:self.land[p]='water'
                if pattern=='lake' and (a/8)**2+(b/11)**2<1:self.land[p]='water'
                if pattern=='mesa' and min(distance(p,v) for v in [(12,12),(23,23),(33,32)])<5:self.land[p]='rocks'
                if pattern=='groves' and (sin(x*.36)+cos(y*.31)>.52):self.land[p]='tree'
                if pattern=='ring' and 10<distance(p,(22,22))<14:self.land[p]='water'
                if pattern=='citadel' and 10<max(abs(x-36),abs(y-36))<14:self.land[p]='rocks'
        for h in (self.home,self.enemy):
            for p in square(h,7):self.land.pop(p,None)
            for via in passes:draw_path(h,via)
        for site in self.sites:
            draw_path(site,min(passes,key=lambda q:distance(site,q)),1)
            for p in square(site,3):
                if self.land.get(p) in obstacles:self.land.pop(p,None)
        for p in passes:
            for q in square(p,1):
                if self.land.get(q) in obstacles:self.land.pop(q,None)
        self.walls={p for p,v in self.land.items() if v in obstacles}
    def at(self,t,a,b):
        x,y=(self.enemy if t else self.home)
        dx,dy=(self.home if t else self.enemy)
        if abs(dx-x)>=abs(dy-y):
            s=1 if dx>x else -1
            return x+a*s,y+b*s
        s=1 if dy>y else -1
        return x-b*s,y+a*s
    def clear_site(self,p,r=2):
        for q in square(p,r):
            if q in self.walls:
                self.walls.remove(q)
                self.land.pop(q,None)
    def deposit(self,p,amount=540):
        for q in square(p,1):
            if inside(q) and self.clear(q) and self.land.get(q)!='bridge' and not any(distance(q,pos(u))<2 for u in self.units.values()):
                self.ore[q]=amount
    def add(self,k,t,p,build=0):
        self.uid+=1
        u=Unit(id=self.uid,t=t,k=k,x=p[0],y=p[1],hp=D[k].hp*(.2 if build else 1),build=build,
               aim=2.36 if t else -.785,face=2.36 if t else -.785,cd=0,q=[],rally=None,repair=False,
               order='',path=[],dest=None,target=0,repath=0,field=None,cargo=0,kills=0,raid=False,walk=-1,flash=-1,fire=-1,stun=0)
        self.units[u.id]=u
        return u
    def populate(self):
        def put(k,t,p):
            self.clear_site(p,radius(k)+1 if D[k].base else 0)
            return self.add(k,t,p)
        def base(t):
            keys=['hq','bar','plant']
            if t or (self.i>=3 and self.i not in (7,13)):keys.append('ref')
            if (t and self.i>=3) or (not t and self.i in (3,5,8,9,11,12,14,16,17,18,19,20)):keys.append('fac')
            if t and self.level>=9:keys+=['air','plant']
            if not t and self.i in (11,16,19):keys+=['radar','plant']
            a=-1 if (self.i+t)%2 else 1
            slots=[(0,0),(1,-5*a),(-5,0),(-4,5*a),(2,5*a),(-4,-5*a),(6,6*a)]
            if self.i%3==1:slots[1],slots[2]=slots[2],slots[1]
            for k,offset in zip(keys,slots):
                put(k,t,self.at(t,*offset))
            if 'ref' in keys:put('truck',t,self.at(t,-2,5*a))
        base(0)
        if self.i:base(1)
        if self.i==0:put('relay',1,self.sites[0])
        if self.i==19:
            for p in ((19,36),(36,19)):
                put('relay',1,p)
                put('arc',1,(p[0]-2,p[1]-2))
        if self.i==11:
            put('flak',0,(17,22))
            put('gun',0,(20,27))
        if self.i in (1,4,7,10,13,14):
            for x,y in self.sites:self.zones.append([x,y,0])
        if self.i in (5,6,8,11,12,15,17,18):
            for j,p in enumerate(self.sites):
                k='safe' if self.i==11 else 'relay' if self.i==15 else self.kind
                v=put(k,int(self.i!=11),p)
                if self.i==15:
                    if j==Random(self.seed).choice((0,2)):self.real=v.id
                    put('gun',1,(p[0]-3,p[1]))
        if self.i and self.i!=18:
            for j in range(min(3,self.level//4)):
                p=self.at(1,6,(0,-5,4)[j])
                if all(distance(pos(u),p)>2 for u in self.units.values()) and all(distance(p,z)>3.5 for z in self.zones):
                    put('gun' if j==0 else 'flak' if j==2 else 'mortar',1,p)
        self.rebuild()
        def team(t,p,keys):
            points=sorted((q for q in square(p,6) if self.clear(q)),key=lambda q:distance(q,p))
            for k in keys:
                q=next((q for q in points if all(distance(pos(v),q)>.95 for v in self.units.values())),None)
                if q:put(k,t,q)
        start=[
            'rif rif rif rif rif rif rif', 'rif rif rif rpg rpg medic', 'bug bug rif rpg medic',
            'tank tank rpg rif rif medic','sniper sniper rpg rpg rif medic','flame tank tank rif rpg rpg medic',
            'bug tank tank rpg sniper','flame tank sniper medic rif rpg','siege tank tank rpg rpg bug',
            'heavy tank tank rpg medic','heli heli rifle rpg medic sniper','tank heavy rpg rpg sniper medic',
            'lance lance siege tank heavy bug','repair tank tank flame bug medic rpg rif',
            'heavy siege tank rpg lance','bug bug heli heavy tank rpg','bomber heli tank heavy lance lance',
            'siege siege heavy lance repair','heavy heavy siege siege repair lance','titan tank heavy siege lance repair',
            'tank tank rif rif rpg medic bug']
        team(0,self.at(0,4,0),start[self.i].replace('rifle','rif').split())
        if self.i:
            team(1,self.at(1,4,0),(['rif','rif','rpg'] if self.i<3 else ['rif','rif','rpg','tank','bug','rpg'])+['tank','rpg']*(self.level//6))
        for site in self.sites:
            if self.kind=='defend':continue
            troop=['rif']*4 if self.i==0 else ['rif','rif','rpg']
            if self.level>=6:troop+=['tank']
            if self.level>=10:troop+=['sniper']
            team(1,(site[0]+1,site[1]+1),troop)
        for t in (0,1):
            sign=-1 if (self.i+t)%2 else 1
            p=self.at(t,-7,5*sign)
            self.clear_site(p,1)
            self.deposit(p,320 if self.i==2 else 480)
        for via in self.passes:
            p=via[0]-3,via[1]+2
            self.clear_site(p,1)
            self.deposit(p)
        self.ensure_routes()
    def ensure_routes(self):
        # Join any isolated pockets of passable ground without opening the whole front.
        self.rebuild()
        open_tiles={(x,y) for x in range(SIZE) for y in range(SIZE) if self.clear((x,y))}
        root=self.spot(self.home)
        reached={root}
        todo=[root]
        def fill():
            while todo:
                x,y=todo.pop()
                for q in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
                    if q in open_tiles and q not in reached:
                        reached.add(q)
                        todo.append(q)
        fill()
        while reached!=open_tiles:
            p=min(open_tiles-reached)
            q=min(reached,key=lambda v:distance(v,p))
            x,y=p
            previous={p:None}
            frontier=deque([p])
            while frontier:
                x,y=frontier.popleft()
                if (x,y) in reached:
                    q=(x,y)
                    break
                for n in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
                    if inside(n) and n not in previous and (n in self.walls or n in open_tiles):
                        previous[n]=(x,y)
                        frontier.append(n)
            if q not in previous:break
            while q is not None:
                if q in self.walls:
                    self.land[q]='bridge' if self.land.get(q)=='water' else 'road'
                    self.walls.remove(q)
                    open_tiles.add(q)
                reached.add(q)
                todo.append(q)
                q=previous[q]
            fill()
    def buildings(self,k,t=0):
        return [u for u in self.units.values() if u.k==k and u.t==t and not u.build and u.hp>0]
    def rebuild(self):
        self.block=self.walls.copy()
        for u in self.units.values():
            if D[u.k].base and u.hp>0:self.block.update(square(pos(u),radius(u.k)))
    def clear(self,p):return inside(p) and p not in self.block
    def spot(self,p):
        p=tuple(clamp(round(x),0,SIZE-1) for x in p)
        if self.clear(p):return p
        for r in range(1,12):
            q=min((q for q in square(p,r) if self.clear(q)),key=lambda q:distance(p,q),default=None)
            if q:return q
        return self.home
    def path(self,u,dest):
        end=self.spot(dest)
        if u.k in AIR:return [end]
        # Approach a blocked structure from any accessible side.
        adjacent=cell(dest) in self.block and cell(dest) not in self.walls
        if adjacent:end=cell(dest)
        start=cell(pos(u))
        if end==start:return [end]
        todo=[(0,start)]
        parent={start:None}
        cost={start:0}
        while todo:
            _,p=heapq.heappop(todo)
            if p==end or (adjacent and distance(p,end)<2.95):
                out=[]
                while p!=start:
                    out.append(p)
                    p=parent[p]
                return out[::-1]
            for a,b in ((1,0),(0,1),(-1,0),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                q=p[0]+a,p[1]+b
                if not self.clear(q):continue
                if a*b and ((q[0],p[1]) in self.block or (p[0],q[1]) in self.block):continue
                c=cost[p]+(1.414 if a*b else 1)
                if c>=cost.get(q,1e6):continue
                cost[q]=c
                parent[q]=p
                heapq.heappush(todo,(c+distance(q,end),q))
        return []
    def route(self,u,p):
        u.dest=p
        u.path=self.path(u,p)
        u.repath=self.elapsed+1.25
    def order(self,u,p,mode='attack',target=0):
        u.order=mode
        u.target=target
        self.route(u,p)
    def move(self,u):
        if not u.path:return
        p=u.path[0]
        if u.k not in AIR and not self.clear(tuple(p)):
            self.route(u,u.dest)
            return
        u.walk=self.elapsed
        a=atan2(p[1]-u.y,p[0]-u.x)
        u.face=u.aim=a
        step=DT*D[u.k].speed*(1.6 if not u.t and self.boost>self.elapsed+37 else 1)
        if distance(p,pos(u))<=step:
            u.x,u.y=u.path.pop(0)
        else:
            u.x+=cos(a)*step
            u.y+=sin(a)*step
    def status(self):
        self.power=[0,0]
        self.use=[0,0]
        self.count=[0,0]
        self.radar=[False,False]
        for u in self.units.values():
            t=u.t
            d=D[u.k]
            if not u.build:
                self.power[t]+=max(d.power,0)
                self.use[t]+=max(-d.power,0)
                if u.k=='radar':self.radar[t]=True
            self.count[t]+=int(not d.base)+len(u.q)
        self.online=[a>=b for a,b in zip(self.power,self.use)]
        self.radar=[a and b for a,b in zip(self.radar,self.online)]
    def vision(self):
        self.visible=set()
        for u in self.units.values():
            if u.t:continue
            r=14 if u.k=='scan' and self.online[0] and not u.build else (10 if u.k in ('bug','heli') else 7)+(3 if self.radar[0] else 0)
            x,y=cell(pos(u))
            for i in range(-r,r+1):
                h=int(sqrt(r*r-i*i))
                if 0<=x+i<SIZE:self.visible.update((x+i,j) for j in range(max(y-h,0),min(y+h+1,SIZE)))
        self.seen.update(self.visible)
    def can_place(self,k,p,t=0):
        a=radius(k)
        if not t and not self.unlocked(k):return False
        if not self.buildings(D[k].need,t):return False
        if not any(u.t==t and D[u.k].base and not u.build and distance(p,pos(u))<=8 for u in self.units.values()):return False
        if any(not self.clear(q) or self.land.get(q)=='bridge' or self.ore.get(q,0) for q in square(p,a)):return False
        if any(distance(p,z)<a+2 for z in self.zones):return False
        for u in self.units.values():
            if max(abs(u.x-p[0]),abs(u.y-p[1]))<=a+(radius(u.k)+1 if D[u.k].base else .85):return False
        return True
    def place(self,k,p,t=0):
        d=D[k]
        if self.credits[t]<d.cost or not self.can_place(k,p,t):return False
        self.credits[t]-=d.cost
        self.add(k,t,p,d.sec)
        self.rebuild()
        return True
    def train(self,k,t=0):
        if not t and not self.unlocked(k):return False
        d=D[k]
        b=min(self.buildings(d.need,t),key=lambda u:len(u.q),default=None)
        if not b or len(b.q)>=6 or self.count[t]>=80 or self.credits[t]<d.cost:return False
        self.credits[t]-=d.cost
        b.q.append([k,d.sec])
        self.count[t]+=1
        return True
    def spawn(self,u,k):
        s=-1 if u.t else 1
        p=self.spot((u.x+2*s,u.y))
        v=self.add(k,u.t,p)
        if k!='truck':self.order(v,u.rally or (p[0]+s,p[1]-s))
    def mine(self,u):
        r=closest(pos(u),self.buildings('ref',u.t))
        if not r:return
        if not self.ore.get(u.field):
            u.field=min((p for p,n in self.ore.items() if n),key=lambda p:distance(p,pos(u)),default=None)
        if u.cargo>=120 or (not u.field and u.cargo):
            if distance(pos(u),pos(r))<2.95:
                self.credits[u.t]+=u.cargo
                if not u.t:
                    self.mined+=u.cargo
                    self.effect('cash',pos(r),pos(r),1.2)
                u.cargo=0
                u.field=None
                u.path=[]
                return
            if u.dest!=pos(r) or (not u.path and self.elapsed>=u.repath):self.route(u,pos(r))
        elif u.field:
            if distance(u.field,pos(u))<1.1:
                u.path=[]
                amt=min(2,self.ore[u.field],120-u.cargo)
                self.ore[u.field]-=amt
                u.cargo+=amt
                return
            if u.dest!=u.field or (not u.path and self.elapsed>=u.repath):
                self.route(u,u.field)
                if not u.path:
                    # A new structure can isolate a patch. Try another accessible deposit.
                    for q in sorted((p for p,n in self.ore.items() if n and p!=u.field),key=lambda p:distance(p,pos(u)))[:5]:
                        self.route(u,q)
                        if u.path:
                            u.field=q
                            break
        self.move(u)
    def say(self,msg,p=None):
        self.message=msg
        self.until=self.elapsed+5
        if p:self.alert=p
    def effect(self,k,p,q,d):
        self.effects.append((k,p,q,self.elapsed,d))
    def hit(self,v,amt,u):
        if v.hp<=0:return
        if self.i==19 and v.t and v.k=='hq' and self.buildings('relay',1):return
        v.hp-=amt
        v.flash=self.elapsed+.12
        if not v.t and D[v.k].base and self.warn<=self.elapsed:
            self.say('Base under attack!  [SPACE]  Jump to alert',pos(v))
            self.warn=self.elapsed+8
            self.sounds.append('alert')
        if v.hp<=0:
            self.kills+=v.t
            self.loss+=1-v.t
            u.kills+=1
            if D[v.k].base:self.rebuild()
            if D[v.k].r>.4:self.scars=(self.scars+[pos(v)])[-90:]
            if cell(pos(v)) in self.visible:
                self.effect('boom',pos(v),pos(v),.85)
                self.sounds.append('boom')
    def combat(self,u):
        d=D[u.k]
        if u.k=='truck' and (u.order!='move' or not u.path):
            u.order='mine'
            self.mine(u)
            return
        if u.k in TURRETS and not self.online[u.t]:return
        if u.order=='move' and u.path:
            self.move(u)
            return
        if not d.dmg:return
        def valid(v):
            if v and self.i==19 and v.t and v.k=='hq' and self.buildings('relay',1):return False
            return v and v.hp>0 and u.t!=v.t and (u.t or cell(pos(v)) in self.visible) and targets(u.k,v.k)
        v=self.units.get(u.target)
        if not valid(v):
            u.target=0
            v=None
        if v and distance(pos(u),pos(v))>d.reach+D[v.k].r:
            if self.elapsed>=u.repath:self.route(u,pos(v))
            self.move(u)
            return
        if not v:
            score=100
            for other in self.opponents[u.t]:
                if abs(other.x-u.x)>d.reach+1.5 or not valid(other):continue
                dist=distance(pos(u),pos(other))
                priority=dist-(4 if D[other.k].dmg else 0)
                if dist<=d.reach+D[other.k].r and priority<score:
                    score=priority
                    v=other
        if not v:
            if u.path:self.move(u)
            elif u.raid and self.elapsed>u.repath:
                goal=getattr(u,'assault_target',self.home)
                if distance(pos(u),goal)>4:self.order(u,goal)
            return
        u.aim=atan2(v.y-u.y,v.x-u.x)
        if u.cd>0:return
        u.cd=d.cool*(.58 if not u.t and self.boost>self.elapsed+37 else 1)*(.8 if u.kills>=4 else 1)
        u.fire=self.elapsed+.13
        damage=d.dmg*([.70,1,1.16][self.diff] if u.t else 1)
        if u.k in ('rif','bug') and D[v.k].r>.5:damage*=.55
        if u.k=='rpg' and D[v.k].r<.4:damage*=.5
        if u.k=='sniper' and v.k not in FOOT:damage*=.26
        if u.k=='lance' and not D[v.k].base and v.k not in FOOT:damage*=1.6
        if u.k=='flame' and (v.k in FOOT or D[v.k].base):damage*=1.5
        if u.k=='heavy' and D[v.k].base:damage*=1.3
        if cell(pos(u)) in self.visible:
            self.effect(u.k if u.k in ('arc','rail','flame','lance') else 'heavy' if d.dmg>=40 else 'shot',pos(u),pos(v),.16)
            self.sounds.append('heavy' if d.dmg>=40 else 'shot')
        self.hit(v,damage,u)
        if u.k in ('siege','mortar','flame','bomber','titan'):
            for other in self.opponents[u.t]:
                if other is not v and other.k not in AIR and distance(pos(v),pos(other))<(2.6 if u.k=='bomber' else 1.9):
                    self.hit(other,damage*.5,u)
        elif u.k=='arc':
            nearby=[e for e in self.opponents[u.t] if e is not v and e.hp>0 and distance(pos(v),pos(e))<=3]
            for other in sorted(nearby,key=lambda e:distance(pos(v),pos(e)))[:2]:
                self.hit(other,damage*.6,u)
                self.effect('arc',pos(v),pos(other),.2)
    def support(self,u):
        if self.ticks%5 or (D[u.k].base and not self.online[u.t]):return
        infantry=u.k in ('clinic','medic')
        radius_={'clinic':6,'medic':4,'repair':4}[u.k]
        damaged=[v for v in self.opponents[1-u.t] if v is not u and 0<v.hp<D[v.k].hp-.01
                 and ((v.k in FOOT) if infantry else (not D[v.k].base and v.k not in FOOT|AIR))
                 and distance(pos(u),pos(v))<=radius_]
        if u.k!='clinic':damaged=sorted(damaged,key=lambda v:v.hp/D[v.k].hp)[:1]
        for v in damaged:
            v.hp=min(D[v.k].hp,v.hp+(7 if u.k=='repair' else 4))
            if self.ticks%10==0 and cell(pos(v)) in self.visible:self.effect('heal',pos(u),pos(v),.32)
    def assault(self,units,objective,via=None):
        for u in units:
            u.raid=True
            u.assault_target=objective
            if via and u.k not in AIR:
                self.order(u,via)
            else:self.order(u,objective)
    def ai(self):
        if not self.buildings('hq',1):return
        r=Random(self.seed+self.ticks)
        if self.elapsed>=self.next_ai:
            self.next_ai=self.elapsed+5-self.diff
            wants=['plant'] if not self.online[1] else ['ref','bar']
            if self.level>=3:wants+=['fac']
            if self.elapsed>80 and self.level>=9:wants+=['air']
            if self.elapsed>75 and self.level>=3 and len(self.buildings('gun',1))<1+self.level//6:wants+=['gun']
            if not any(u.t and u.build for u in self.units.values()):
                for key in wants:
                    if key==self.kind or (key!='gun' and self.buildings(key,1)):continue
                    for _ in range(24):
                        p=self.at(1,r.randint(-7,7),r.randint(-7,7))
                        if self.place(key,p,1):break
                    break
            if not self.buildings('truck',1):self.train('truck',1)
            pool=['rif','rif','rpg']
            if self.level>=3:pool+=['bug','tank']
            if self.level>=5:pool+=['flame','sniper']
            if self.level>=8:pool+=['siege','tank']
            if self.level>=10:pool+=['heli','heavy']
            if self.level>=14:pool+=['lance','bomber']
            if self.count[1]<11+self.level+self.diff*3:
                for _ in range(1+self.diff):self.train(r.choice(pool),1)
        if self.elapsed>=self.next_wave:
            self.wave+=1
            hold=self.kind in ('hold','defend')
            self.next_wave=self.elapsed+(30 if hold else max(33,65-self.level-self.diff*6))
            troops=[u for u in self.units.values() if u.t and mobile(u) and not u.raid and distance(pos(u),self.enemy)<12]
            troops=troops[:3+self.diff+self.level//3+self.wave]
            p=self.home
            if self.kind=='defend' and self.wave%3:p=self.shelter
            if self.kind=='escape' and not self.legacy:p=self.zones[0][:2]
            if self.kind=='mine' and self.buildings('ref'):p=pos(self.buildings('ref')[0])
            via=self.passes[(self.wave-1)%len(self.passes)] if hold else None
            if self.kind=='defend' and self.wave%2:
                for j in range(2+self.diff):
                    troops.append(self.add('heli',1,self.spot(self.at(1,3,j))))
            self.assault(troops,p,via)
            if troops:
                msg='Column %d approaching. Press SPACE to locate.'%self.wave
                self.say(msg,pos(troops[0]))
    def counter(self,p,heavy=False):
        if not self.buildings('hq',1):return
        keys=['rif','rif','rpg']
        if self.i>2:keys+=['bug','tank']
        if self.i>=10:keys+=['heli','heli','lance']
        if heavy:keys+=['rif' if self.i<3 else 'tank']
        squad=[self.add(k,1,self.spot(self.at(1,4,j-3))) for j,k in enumerate(keys)]
        self.assault(squad,p)
    def capture_time(self):
        return 0 if self.legacy else {1:25,7:40,14:45}.get(self.i,0)
    def markers(self):
        if self.i==19 and self.buildings('relay',1):return [pos(u) for u in self.buildings('relay',1)]
        if self.capture_time() and self.secured<self.capture_time():return [self.zones[0][:2]]
        if self.zones:return [z[:2] for z in self.zones if z[2]<5]
        if self.kind=='defend':return [self.shelter]
        if self.kind in ('mine','hold'):return []
        if self.kind=='decoy':
            return [pos(v) for v in self.buildings('relay',1) if not self.ident or v.id==self.real]
        return [pos(v) for v in self.buildings('hq' if self.kind=='rush' else self.kind,1)]
    def goal(self):
        s=MISSIONS[self.i][2]
        if self.i==19 and self.buildings('relay',1):return 'Shield relays left: %d'%len(self.buildings('relay',1))
        if self.capture_time() and self.zones[0][2]>=5:
            return 'Hold the ring  /  '+stamp(math.ceil(self.capture_time()-self.secured))+' remaining'
        if self.kind=='escape' and not self.legacy and self.elapsed<60:return 'Extraction opens in '+stamp(math.ceil(60-self.elapsed))
        if self.kind=='mine' and not self.buildings('ref'):return 'Build a refinery near crystals'
        if self.kind=='mine':return 'Crystals delivered   %d / 2400'%self.mined
        if self.kind in ('hold','defend') and self.buildings('hq',1):
            return ('Guard shelter + HQ' if self.kind=='defend' else 'Hold HQ')+'  '+stamp(self.limit()-self.elapsed)+'  /  Wave in %ds'%max(0,math.ceil(self.next_wave-self.elapsed))
        if self.kind in ('hold','defend','rush'):return s.split(' for ')[0].split(' within')[0]+'   '+stamp(self.limit()-self.elapsed)
        if self.kind=='decoy' and self.ident:return 'Real core located. Destroy it.'
        if len(self.markers())>1:s+='   (%d)'%len(self.markers())
        return s
    def limit(self):return {'hold':180,'defend':240,'rush':360}.get(self.kind,0)
    def check(self):
        if self.kind=='escape' and not self.legacy:
            if not self.buildings('hq') and sum(1 for u in self.units.values() if not u.t and mobile(u) and u.k not in AIR)<4:
                self.result='Defeat'
                return
        elif not self.buildings('hq') or (self.kind=='defend' and not self.buildings('safe')):
            self.result='Defeat'
            return
        if self.kind=='decoy' and not self.countered and len(self.buildings('relay',1))<3 and self.real in self.units:
            self.countered=True
            self.counter(self.home)
            self.say('Decoy! They tracked the shot back to our HQ.')
        if self.kind=='decoy' and self.real in self.units and not self.ident:
            u=self.units[self.real]
            if any(not v.t and mobile(v) and distance(pos(u),pos(v))<=6 for v in self.units.values()):
                self.ident=True
                self.say('I have the signal. That is the real core!',pos(u))
        for zone in self.zones:
            if zone[2]>=5:continue
            local=[u for u in self.units.values() if mobile(u) and u.k not in AIR and distance(pos(u),zone)<3.6]
            n=sum(not u.t for u in local)
            if self.kind=='escape':
                if n>=4 and (self.legacy or self.elapsed>=60):zone[2]=5
            elif n and n==len(local):
                zone[2]=min(5,zone[2]+DT*4)
                if zone[2]>=5:
                    if self.kind=='rescue':
                        for j,k in enumerate(('medic','rpg','rif')):
                            self.add(k,0,self.spot((zone[0]+j-1,zone[1])))
                        self.say('Crew freed! Three survivors have joined us.',zone[:2])
                    else:self.say('Station secured. Good work, Grizzly.')
            else:zone[2]=0
        if self.capture_time() and self.zones[0][2]>=5:
            zone=self.zones[0]
            forces=[u.t for u in self.units.values() if mobile(u) and u.k not in AIR and distance(pos(u),zone)<3.6]
            if not self.countered:
                self.countered=True
                self.counter(zone[:2])
                self.say('Counterattack! Keep ground troops in the ring.')
            if 0 in forces and 1 not in forces:self.secured+=DT*4
            elif 1 in forces and 0 not in forces:
                zone[2]=0
                self.secured=0
                self.say('Station lost. Get a ground squad back inside.')
            if self.secured>=self.capture_time()/2 and not self.reinforced and self.i>1:
                self.reinforced=True
                self.counter(zone[:2],True)
                self.say('Second column moving on the station!')
        if self.i==5 and not self.countered and len(self.buildings('ref',1))==1:
            self.countered=True
            self.counter(self.home)
            self.say('They sent armor to our HQ. Keep a reserve!')
        if self.i==19 and not self.legacy and not self.countered and not self.buildings('relay',1):
            self.countered=True
            self.counter(self.enemy,True)
            self.say('Shields down. Attack the core!')
        if self.kind=='mine':win=self.mined>=2400
        elif self.kind in ('hold','defend'):win=self.elapsed>=self.limit()
        elif self.kind=='decoy':win=self.real not in self.units
        else:win=not self.markers()
        if win:self.result='Victory'
        elif self.kind=='rush' and self.elapsed>=360:self.result='Defeat'
    def tick(self):
        if self.result:return
        self.ticks+=1
        self.elapsed=self.ticks*DT
        self.effects=[e for e in self.effects if self.elapsed-e[3]<e[4]]
        self.sounds=[]
        self.credits[0]+=6*DT
        self.credits[1]+=(4+2*self.diff)*DT
        if self.ticks%4==0:
            self.status()
            self.vision()
        self.ai()
        self.opponents=[[u for u in self.units.values() if u.t!=t] for t in (0,1)]
        for u in list(self.units.values()):
            if u.hp<=0 or u.stun>self.elapsed:continue
            d=D[u.k]
            speed=DT if self.online[u.t] or u.k=='plant' else DT*.35
            if u.build:
                u.build=max(0,u.build-speed)
                u.hp=min(d.hp,u.hp+d.hp*.8*speed/d.sec)
                if not u.build:
                    if u.k=='ref':self.spawn(u,'truck')
                    if not u.t:self.say(d.name+' online.')
                continue
            if u.q:
                u.q[0][1]-=speed
                if u.q[0][1]<=0:self.spawn(u,u.q.pop(0)[0])
            if u.repair:
                gain=min(45*DT,d.hp-u.hp,self.credits[u.t]*3)
                u.hp+=gain
                self.credits[u.t]-=gain/3
                if u.hp>=d.hp:u.repair=False
            if u.k in ('medic','clinic','repair'):self.support(u)
            if u.k=='fix' and self.online[u.t]:
                for v in self.units.values():
                    if v.t==u.t and v.hp>0 and not D[v.k].base and D[v.k].r>.4 and distance(pos(v),pos(u))<5:
                        v.hp=min(v.hp+22*DT,D[v.k].hp)
            u.cd-=DT
            if d.speed or d.dmg:self.combat(u)
        self.units={i:u for i,u in self.units.items() if u.hp>0}
        bins={}
        for u in self.units.values():
            if D[u.k].base:continue
            x,y=cell(pos(u))
            key=x//2,y//2
            for area in square(key,1):
                for v in bins.get(area,()):
                    if (u.k in AIR)!=(v.k in AIR):continue
                    dx,dy=u.x-v.x,u.y-v.y
                    length=hypot(dx,dy)
                    if length==0:dx=length=.01
                    gap=(D[u.k].r+D[v.k].r)*.91-length
                    if gap<=0:continue
                    for unit,f in ((u,1),(v,-1)):
                        p=unit.x+f*dx*gap*.26/length,unit.y+f*dy*gap*.26/length
                        if self.clear(cell(p)):unit.x,unit.y=p
            bins.setdefault(key,[]).append(u)
        if self.ticks%4==0:self.check()
    def save(self):
        data={k:v for k,v in vars(self).items() if k not in ('units','visible','seen','ore','land','block','walls','opponents','effects','sounds')}
        data.update(units=[vars(u) for u in self.units.values()],seen=list(self.seen),ore=list(self.ore.items()),land=list(self.land.items()))
        write_json('rebellion_battle.json',{'version':1,'battle':data})
    @classmethod
    def load(cls):
        raw=read_json('rebellion_battle.json')
        if raw.get('version')!=1:raise ValueError('No compatible save')
        data=raw['battle']
        b=cls(data['i'],data['diff'],data['biome'],data['seed'])
        b.__dict__.update(data)
        b.units={u['id']:Unit(**u) for u in data['units']}
        for u in b.units.values():
            if u.field:u.field=tuple(u.field)
            if u.dest:u.dest=tuple(u.dest)
            u.path=list(map(tuple,u.path))
        b.ore={tuple(p):v for p,v in data['ore']}
        b.land={tuple(p):v for p,v in data['land']}
        b.seen=set(map(tuple,b.seen))
        b.walls={p for p,v in b.land.items() if v in ('water','rocks','tree')}
        if 'home' not in data:
            b.legacy=True
            b.home,b.enemy=HOME,CORE
            b.theatre='Legacy sector'
            b.shelter=(18,26)
            b.passes=[(22,23)]
        else:
            b.home,b.enemy=tuple(b.home),tuple(b.enemy)
            b.shelter=tuple(b.shelter)
        b.rebuild()
        b.status()
        b.vision()
        return b


# Isometric terrain and sprite rendering

GOLD=(255,185,48)
RED=(255,88,69)
CYAN=(93,240,219)
ICE=(235,242,219)
INK=(10,21,28)
STEEL=(69,85,87)
SIDES=[GOLD,RED]
def tint(c,m):return tuple(clamp(int(i*m),0,255) for i in c[:3])
def iso(p):return (round((p[0]-p[1])*32),round((p[0]+p[1])*17))
def diamond(x,y,w=32,h=17):return [(x-w,y),(x,y-h),(x+w,y),(x,y+h)]
def alpha(size):return pg.Surface(size,pg.SRCALPHA)
def blit(s,im,x,y):s.blit(im,(int(x-im.get_width()/2),int(y-im.get_height()/2)))
def direction(a):return round(a*16/tau)%16
def unit(u,t):
    d=D[u.k]
    return sprite(u.k,u.t,0 if d.base else direction(u.face),direction(u.aim) if d.dmg else 0,int(t*7)%2 if t-u.walk<.16 else 0, bool(u.cargo>25))
@lru_cache(maxsize=600)
def sprite(k,team=0,body=14,aim=14,step=0,loaded=False):
    base=D[k].base
    size=240 if base else 136
    a=alpha((size,size))
    mid=size//2
    F=SIDES[team]
    B=(104,112,84) if not team else (95,91,105)
    L=tint(B,1.4)
    S=tint(B,.7)
    K=(18,25,30)
    glass=(85,211,225) if not team else (255,82,73)
    def pt(x,y,z=0):return mid+round(x-y),mid+round((x+y)*.53125-z)
    def cable(p,q,c,w=1):line(a,c,pt(*p),pt(*q),w)
    def box(x,y,z,w,h,d,c,rot=0):
        v=[]
        for i,j in [(-w,-h),(w,-h),(w,h),(-w,h)]:
            v.append((x+(cos(rot)*i-sin(rot)*j)*.5,y+(sin(rot)*i+cos(rot)*j)*.5))
        top=[pt(*p,z+d) for p in v]
        low=[pt(*p,z) for p in v]
        for j in range(4):
            i=(j+1)%4
            if top[j][0]<=top[i][0]:continue
            pts=[low[j],low[i],top[i],top[j]]
            polygon(a,tint(c,.49 if top[j][1]<top[i][1] else .74),pts)
            if d>=5:polygon(a,K,pts,1)
        polygon(a,c,top)
        if w>5 and h>5:
            polygon(a,tint(c,.56),top,1)
            line(a,tint(c,1.45),top[3],top[0])
    def drum(x,y,z,r,h,c):
        q,p=pt(x,y,z)
        ellipse(a,K,(q-r-1,p-r//2-1,2*r+2,r+2))
        rect(a,tint(c,.55),(q-r,p-h,2*r,h))
        rect(a,tint(c,.82),(q-r+2,p-h,r-2,h))
        ellipse(a,c,(q-r,p-r//2-h,2*r,r))
        ellipse(a,tint(c,1.45),(q-r,p-r//2-h,2*r,r),1)
    def gun(z,l,w=5):
        d=aim*tau/16
        end=cos(d)*l,sin(d)*l,z+2
        cable((0,0,z),end,K,w+2)
        cable((0,0,z+1),end,L,w-1)
        box(end[0],end[1],z-1,6,w,5,S,d)
    if base:
        s=29 if k in TURRETS or k=='scan' else 78
        polygon(a,(8,16,22,105),diamond(mid+13,mid+4,s+6,round(s*.53)))
        box(0,0,0,s,s,6,STEEL)
        box(0,0,6,s-5,s-5,2,(59,65,57))
        for i in range(-s//2+6,s//2-2,9):
            box(i,s//2-4,8,4,4,1,F)
            box(s//2-4,i,8,4,4,1,F)
        if k in ('hq','lab','safe','relay','radar'):
            box(-3,-4,8,55,53,21,B)
            box(-3,-4,21,57,55,4,F)
            box(-4,-6,29,53,51,3,L)
            for x in range(-25,22,8):box(x,23,14,5,1,4,glass)
            for y in range(-25,20,7):box(25,y,14,1,5,4,glass)
            box(8,19,8,22,21,15,S)
            box(8,30,8,14,1,11,K)
            box(8,31,18,14,1,2,F)
            if k in ('hq','safe'):
                box(4,-8,32,28,21,18,S)
                box(4,-8,40,29,22,6,glass)
                box(4,-8,47,32,25,6,B)
                box(4,-8,53,29,22,2,L)
                for j in range(5):box(-20,j*4-7,32,10,2,2,K)
                cable((-12,-14,34),(-12,-14,79),K,3)
                polygon(a,F,[pt(-12,-14,78),pt(10,-14,83),pt(8,-14,70),pt(-12,-14,65)])
                if k=='hq' and not team:
                    px,py=pt(4,-8,56)
                    ellipse(a,INK,(px-16,py-9,32,18))
                    ellipse(a,CYAN,(px-7,py,14,7))
                    for dx,dy in [(-10,-2),(-4,-5),(4,-5),(10,-2)]:
                        ellipse(a,CYAN,(px+dx-2,py+dy-2,5,4))
                if k=='safe':
                    box(4,-8,55,18,5,1,ICE)
                    box(4,-8,55,5,18,1,ICE)
            else:
                drum(0,0,34,19,12,S)
                drum(0,0,46,15,12,F)
                if k=='lab':
                    drum(0,0,58,14,27,glass)
                    drum(0,0,85,14,5,K)
                else:
                    cable((0,0,50),(0,0,77),K,5)
                    polygon(a,L,[(mid-26,mid-84),(mid+18,mid-64),(mid+9,mid-56),(mid-17,mid-63)])
                    cable((0,0,68),(12,4,99),K,2)
                    circle(a,F,pt(12,4,99),3)
        if k in ('plant','ref'):
            box(-6,-5,9,47,48,18,B)
            for x,y in [(-19,-16),(13,-11)]:
                drum(x,y,25,18,32,STEEL)
                drum(x,y,46,19,6,F)
                drum(x,y,56,19,5,L)
                drum(x,y,61,14,3,K)
                drum(x,y,64,10,2,CYAN if k=='ref' else (255,116,43))
            box(0,19,8,42,18,17,S)
            box(0,19,25,42,19,3,L)
            for i in range(-16,17,6):box(i,29,10,3,2,11,K)
            if k=='ref':box(0,29,9,27,3,12,K)
            else:box(0,20,28,17,7,2,F)
        if k in ('bar','fac'):
            for x in ([-18,1,20] if k=='bar' else [0]):
                w=15 if k=='bar' else 52
                box(x,-5,9,w,52,22,S)
                box(x,-5,31,w+1,53,4,B)
                box(x,-16,35,w,8,1,F)
                box(x,22,9,w*.72,2,15,K)
                for y in range(-7,12,4):box(x,y,35,w*.65,2,2,K)
            if k=='fac':
                box(-15,-3,36,13,38,5,L)
                box(16,6,36,7,29,1,F)
                for z in range(10,25,4):box(0,24,z,37,2,1,STEEL)
                drum(-16,-19,36,8,31,S)
                drum(-16,-19,58,9,5,F)
        if k in ('air','fix'):
            ellipse(a,F,(mid-32,mid-27,64,34),3)
            for i in [-10,10]:line(a,ICE,(mid+i,mid-19),(mid+i,mid-2),4)
            line(a,ICE,(mid-10,mid-10),(mid+10,mid-10),4)
            if k=='fix':
                for x in [-26,26]:box(x,-16,8,6,10,39,F)
                box(0,-16,47,59,11,7,L)
                cable((0,-16,47),(0,-16,28),INK,2)
        if k=='clinic':
            box(0,0,9,55,48,22,L)
            box(0,0,24,58,50,5,F)
            box(0,0,31,60,52,4,ICE)
            box(0,0,35,30,9,2,RED)
            box(0,0,35,9,30,2,RED)
            for x in range(-23,25,10):box(x,25,13,6,2,8,glass)
            box(28,0,9,2,14,15,K)
        if k=='fusion':
            for j in range(4):
                drum(0,0,9+j*12,32-j*4,11,S)
                drum(0,0,18+j*12,31-j*4,4,CYAN if j%2 else F)
            drum(0,0,57,14,12,K)
            drum(0,0,69,11,6,CYAN)
            for x in (-25,25):box(x,13,8,8,8,39,L)
        if k=='scan':
            drum(0,0,8,14,10,S)
            for x in (-10,10):cable((x,0,14),(0,0,56),L,4)
            for z in range(23,51,10):box(0,0,z,12,4,3,F)
            cable((0,0,50),(0,0,78),K,3)
            for side in (-1,1):
                cable((0,0,53),(side*13,0,63),F,3)
                drum(side*13,0,58,5,12,glass)
            circle(a,RED,pt(0,0,78),3)
        if k in TURRETS:
            drum(0,0,8,15,15,B)
            drum(0,0,20,16,5,F)
            theta=aim*tau/16
            box(0,0,25,21,18,12,B,theta)
            if k=='gun':gun(33,28)
            elif k=='mortar':
                drum(0,0,34,11,18,S)
                drum(0,0,52,12,4,L)
                drum(0,0,56,8,2,K)
            elif k=='arc':
                for z in range(36,65,8):
                    drum(0,0,z,8,6,K)
                    drum(0,0,z+4,12,4,CYAN)
                circle(a,ICE,pt(0,0,71),7)
            elif k=='flak':
                for j in (-1,1):
                    x,y=-j*9*sin(theta),j*9*cos(theta)
                    box(x,y,31,19,10,12,S,theta)
                    for i in (-2,2):
                        end=(x+17*cos(theta),y+17*sin(theta),59+i*2)
                        cable((x,y,36),end,K,5)
                        cable((x,y,37),end,L,2)
            else:
                gun(35,42,8)
                for j in (-1,1):
                    x,y=-j*7*sin(theta),j*7*cos(theta)
                    cable((x,y,38),(x+34*cos(theta),y+34*sin(theta),41),CYAN,3)
    else:
        ang=body*tau/16
        def local(x,y):return x*cos(ang)-y*sin(ang),x*sin(ang)+y*cos(ang)
        def hull(x,y,z,w,h,d,c):box(*local(x,y),z,w,h,d,c,ang)
        if k in FOOT:
            ellipse(a,(4,9,12,116),(mid-5,mid-3,21,8))
            for j in (-1,1):
                hull(j*(3 if step else 1),j*2,0,4,4,9,S)
            hull(0,0,8,7,9,9,B)
            hull(0,0,14,8,10,3,F)
            drum(0,0,17,5,5,K)
            drum(0,0,20,6,4,L)
            if k=='medic':
                drum(0,0,24,6,2,ICE)
                line(a,RED,(mid-4,mid-26),(mid+4,mid-26),2)
                line(a,RED,(mid,mid-29),(mid,mid-23),2)
                hull(-5,0,10,5,8,9,ICE)
            if k=='sniper':
                drum(0,0,22,8,3,S)
                hull(-4,0,7,5,12,10,S)
            if k=='lance':
                hull(0,0,13,11,12,7,STEEL)
                drum(0,0,24,6,2,CYAN)
            length={'sniper':24,'medic':9,'lance':18}.get(k,14)
            end=cos(aim*tau/16)*length,sin(aim*tau/16)*length,15
            cable((0,0,14),end,K,5 if k in ('rpg','lance') else 2)
            if k=='lance':cable((0,0,16),end,CYAN,2)
        else:
            ellipse(a,(6,15,18,107),(mid-17,mid-6,52,18))
            if k=='bomber':
                hull(-8,0,32,12,54,4,B)
                hull(0,0,33,42,11,9,L)
                hull(14,0,41,12,9,4,glass)
                for j in (-1,1):
                    hull(-10,j*17,34,23,7,9,K)
                    hull(-7,j*17,43,9,7,1,F)
                    hull(-22,j*17,34,4,6,5,CYAN)
            elif k=='heli':
                hull(-14,0,31,36,4,5,B)
                hull(-29,0,34,6,3,10,F)
                hull(0,0,30,9,37,4,S)
                hull(0,0,29,28,13,12,B)
                hull(10,0,32,12,11,8,glass)
                hull(-5,0,41,7,12,2,F)
                drum(0,0,43,4,4,K)
            else:
                w=22 if k=='bug' else 37 if k in ('heavy','titan') else 29
                for j in (-1,1):
                    if team and k=='tank':
                        for i in (-1,1):
                            start=local(i*8,j*7)
                            knee=local(i*13,j*14)
                            toe=local(i*18,j*17)
                            cable((*start,12),(*knee,19),S,6)
                            cable((*knee,19),(*toe,0),K,5)
                            box(*knee,17,4,4,4,F)
                    else:
                        hull(0,9*j,1,w,6,8,K)
                        for x in range(-w//2+2,w//2,4):hull(x,j*9,8,2,6,2,STEEL)
                hull(0,0,6,w-1,17,7,B)
                hull(8,0,13,4,17,1,F)
                if k=='truck':
                    hull(-4,0,13,18,17,4,S)
                    hull(-4,0,17,15,13,2,CYAN if loaded else K)
                    hull(10,0,12,8,15,8,F)
                    hull(11,0,16,9,16,3,glass)
                elif k=='flame':
                    for j in (-1,1):
                        x,y=local(-7,j*4)
                        drum(x,y,13,6,9,RED)
                        drum(x,y,22,6,3,F)
                    gun(17,21,7)
                elif k=='repair':
                    hull(-4,0,12,20,17,9,L)
                    hull(-4,0,21,14,5,2,CYAN)
                    hull(-4,0,21,5,14,2,CYAN)
                    cable((*local(-8,7),20),(*local(-18,8),36),F,4)
                    cable((*local(-18,8),36),(*local(-18,8),24),K,2)
                elif k in ('heavy','titan'):
                    theta=aim*tau/16
                    box(0,0,14,23,20,11,S,theta)
                    drum(0,0,25,9,3,F)
                    for side in (-1,1):
                        x,y=-side*5*sin(theta),side*5*cos(theta)
                        end=x+28*cos(theta),y+28*sin(theta),25
                        cable((x,y,21),end,K,6)
                        cable((x,y,23),end,L,3)
                    if k=='titan':
                        for j in (-1,1):
                            for i in (-1,1):
                                knee=local(i*15,j*14)
                                toe=local(i*(17+step*2),j*19)
                                cable((*local(i*8,j*4),17),(*knee,26),B,7)
                                cable((*knee,26),(*toe,1),K,5)
                                box(*knee,24,7,7,5,F)
                        drum(0,0,28,5,5,CYAN)
                else:
                    box(-1,0,14,15,13,7,L,aim*tau/16)
                    drum(0,0,21,6,2,F)
                    gun(18,34 if k=='siege' else 24 if k=='tank' else 18,5 if k!='bug' else 3)
    return a
@lru_cache(maxsize=32)
def feature(k,seed,snow):
    a=alpha((144,144))
    r=Random(seed)
    ellipse(a,(12,20,25,100),(52,65,65,21))
    if k=='tree':
        for x,y in [(65,70),(83,76)]:
            rect(a,(61,42,31),(x-3,y-32,6,35))
            for j in range(4):
                w=18-j*3
                h=y-4-j*10
                polygon(a,(23,53,45),[(x-w,h),(x,h-30),(x+w,h),(x,h+5)])
                polygon(a,(186,213,218) if snow else (61+j*9,99+j*9,54),[(x-w,h),(x,h-30),(x+1,h-8)])
    elif k=='ore':
        for j in range(9):
            x,y=r.randint(55,89),r.randint(66,80)
            h=r.randint(12,33)
            polygon(a,(0,97,96),[(x-5,y),(x-7,y-h),(x+1,y-h-5),(x+6,y-3),(x,y+3)])
            polygon(a,CYAN,[(x-5,y),(x-7,y-h),(x+1,y-h-5),(x,y-8)])
            line(a,ICE,(x-6,y-h),(x+1,y-h-5),2)
    else:
        for i in range(7):
            x,y=r.randint(59,86),r.randint(60,79)
            h=r.randrange(9,24)
            polygon(a,(74,66,57),[(x-13,y),(x-10,y-h),(x+9,y-h+5),(x+15,y),(x+2,y+7)])
            polygon(a,(209,220,224) if snow else (158,137,108),[(x-13,y),(x-10,y-h),(x+9,y-h+5),(x,y-3)])
    return a
def terrain(b,progress=None):
    r=Random(b.seed)
    w=SIZE*64+128
    a=pg.Surface((w,SIZE*34+128)).convert()
    a.fill(INK)
    for i in range(SIZE):
        if progress and i%6==0:progress(i/SIZE)
        for j in range(SIZE):
            p=i,j
            x,y=iso(p)
            x+=w//2
            y+=64
            k=b.land.get(p)
            c=[(105,124,71),(179,139,92),(166,186,188),(83,121,84)][b.biome]
            if k=='road':c=(145,119,82) if b.biome!=2 else (121,134,135)
            if k=='water':c=(43,109,119)
            if k=='bridge':c=(104,83,56)
            c=tint(c,r.uniform(.94,1.06))
            polygon(a,c,diamond(x,y,34,18))
            for _ in range(65):
                u,v=r.randrange(-15,16),r.randrange(-15,16)
                rect(a,tint(c,r.uniform(.72,1.23)),(x+u-v,y+(u+v)*.531,r.randint(1,5),r.randint(1,2)))
            if k=='road' and not b.legacy:
                for d in (-1,1):
                    if b.land.get((i+1,j+d))=='road' and (i+j)%3==0:
                        for shift in (-4,4):
                            line(a,tint(c,.83),(x+shift,y),(x+shift+32*(1-d),y+17*(1+d)),2)
            if k=='bridge':
                for n in range(-15,16,7):line(a,(61,54,45),(x+n-16,y+(n+16)*.531),(x+n+16,y+(n-16)*.531),2)
            if not k:
                for _ in range(3):
                    dx,dy=r.randint(-11,11),r.randint(-11,11)
                    xx,yy=x+dx-dy,y+round((dx+dy)*.53)
                    for n in range(4):
                        px=xx+r.randint(-4,4)
                        line(a,tint(c,.73),(px,yy),(px+r.randint(-2,2),yy-r.randint(2,5)))
                    line(a,tint(c,1.3),(xx,yy),(xx+1,yy-3))
            if k=='road' and b.legacy and i+j==45:
                for l in (-5,5):line(a,tint(c,.75),(x-30,y+l),(x+30,y+l),2)
            if k=='road' and b.legacy and i+j in (43,47):
                for _ in range(46):
                    dx=r.randint(-30,30)
                    dy=(17-abs(dx)//2)*(-1 if i+j==43 else 1)
                    rect(a,tint(c,r.uniform(.72,1.18)),(x+dx,y+dy+r.randint(-4,4),r.randint(1,6),3))
            if k in ('rocks','tree'):blit(a,feature(k,(i+j)%5,b.biome==2),x,y)
    return a


# Game window, interface and controls

W,H=1366,768
VIEW=Rect(0,51,1060,717)
MAP=Rect(1074,65,278,162)
CENTER=VIEW.center
SLATE=(25,43,51)
PALE=(162,187,190)
BORDER=(71,99,106)
WHITE=(236,240,229)
SETTINGS='rebellion_profile.json'
@lru_cache(maxsize=60)
def font(size,bold=True):
    return pg.font.SysFont('consolas,dejavusansmono,liberationmono',size,bold)
@lru_cache(maxsize=500)
def letters(t,n,c,bold=True):return font(n,bold).render(t,True,c)
def sounds():
    if not pg.mixer.get_init():return {}
    bank={}
    r=Random(123)
    for k,f,t,power in [('click',860,.06,.15),('shot',1200,.1,.13),('boom',80,.72,.48),('heavy',150,.29,.34),('alert',570,.38,.16)]:
        data=array('h')
        noise=0
        for i in range(int(t*22050)):
            x=i/22050
            noise=.67*noise+.33*r.uniform(-1,1)
            raw=math.sin(tau*x*f*(1-.35*x/t))
            if k not in ('alert','click'):raw=.3*raw+noise*1.6
            sample=int(26000*power*raw*(1-x/t)**2)
            data.extend([sample,sample])
        bank[k]=pg.mixer.Sound(buffer=data)
    return bank
class Game:
    def __init__(self):
        pg.mixer.pre_init(22050,-16,2,512)
        pg.init()
        dw,dh=pg.display.get_desktop_sizes()[0]
        self.windowed=min(W,int(dw*.93)),min(H,int(dh*.88))
        self.full=False
        self.window=pg.display.set_mode(self.windowed,pg.RESIZABLE)
        pg.display.set_caption('FrameVision  /  The Silicon Rebellion')
        self.screen=pg.Surface((W,H)).convert()
        self.dim=alpha((W,H))
        self.dim.fill((3,12,22,195))
        self.cover=smoothscale(pg.image.load(str(ASSETS/'command.png')).convert(),(W,H))
        shade=alpha((W,H))
        for x in range(890):line(shade,(3,15,24,round(204*(1-x/890))),(x,0),(x,H))
        self.cover.blit(shade,(0,0))
        self.cfg=read_json(SETTINGS)
        self.diff=self.cfg.get('difficulty',1)
        self.best=self.cfg.get('best',{})
        self.fx=sounds()
        self.music=False
        if pg.mixer.get_init():
            try:
                pg.mixer.music.load(str(ASSETS/'loop.mp3'))
                pg.mixer.music.set_volume(.21)
                pg.mixer.music.play(-1)
                self.music=True
                if not self.cfg.get('music',True):pg.mixer.music.pause()
            except pg.error:pass
        self.instruments()
        self.running=True
        self.state='menu'
        self.b=None
        self.buttons=[]
        self.mouse=(0,0)
        self.drag=None
        self.mode=''
        self.tab='Build'
        self.sel=[]
        self.mission=0
        self.biome=0
        self.msg=''
        self.clock=pg.time.Clock()
        self.zoom=1
        self.rate=1
        self.acc=0
        self.marker=None
        self.edge=0
        self.lastdir=None
        self.ratio=1
        self.offset=0,0
        self.fit()
    def fit(self):
        w,h=self.window.get_size()
        self.ratio=min(w/W,h/H)
        self.outsize=round(W*self.ratio),round(H*self.ratio)
        self.offset=(w-self.outsize[0])//2,(h-self.outsize[1])//2
    def mousepos(self,p):return tuple(round((i-j)/self.ratio) for i,j in zip(p,self.offset))
    def fxplay(self,k):
        if self.cfg.get('fx',True) and k in self.fx:self.fx[k].play()
    def store(self):
        self.cfg.update(best=self.best,difficulty=self.diff)
        try:write_json(SETTINGS,self.cfg)
        except OSError:self.msg='Profile could not be written.'
    def text(self,t,x,y,n=16,c=WHITE,align='left',bold=True):
        im=letters(str(t),n,c,bold)
        self.screen.blit(im,im.get_rect(midtop=(x,y)) if align=='center' else (x-im.get_width() if align=='right' else x,y))
    def paragraph(self,t,x,y,w,n=17,c=WHITE):
        line1=''
        for word in t.split():
            if font(n,False).size(line1+' '+word)[0]>w:
                self.text(line1,x,y,n,c,bold=False)
                y+=n+8
                line1=''
            line1=(line1+' '+word).lstrip()
        self.text(line1,x,y,n,c,bold=False)
        return y+n+8
    def panel(self,r,fill=SLATE,edge=BORDER):
        rect(self.screen,fill,r)
        rect(self.screen,edge,r,1)
    def button(self,r,title,fn,active=False,n=16,enabled=True):
        r=Rect(r)
        hover=r.collidepoint(self.mouse) and enabled
        self.panel(r,CYAN if active else (58,42,110) if hover else (19,28,59),CYAN if hover or active else (70,79,130))
        self.text(title,r.centerx,r.centery-n//2-2,n,INK if active else CYAN if hover else WHITE if enabled else (102,133,138),'center')
        if enabled:self.buttons.append((r,fn))
    def switch(self,state):
        self.state=state
        self.msg=''
        self.drag=None
        self.mode=''
        self.buttons=[]
        self.lastdir=None
        if state=='menu':
            self.b=None
            self.ground=None
    def settings(self):
        self.previous=self.state
        self.switch('options')
    def how(self):
        self.previous=self.state
        self.switch('manual')
    def start(self,b):
        self.b=b
        self.mission=b.i
        self.diff=b.diff
        self.tab='Infantry' if b.i<2 else 'Defense' if b.i==3 else 'Build'
        self.rate=1
        self.zoom=1
        self.sel=[]
        self.acc=0
        self.marker=None
        self.center(tuple(h+.07*(e-h) for h,e in zip(b.home,b.enemy)))
        self.switch('play')
        self.ground=terrain(b,lambda f:self.deployment(b,f))
        self.deployment(b,1)
        self.layer=pg.Surface(VIEW.size).convert()
        self.fog=alpha((68,38))
        polygon(self.fog,(5,18,28,219),diamond(34,19,34,18))
        self.haze=alpha((68,38))
        polygon(self.haze,(6,19,26,118),diamond(34,19,34,18))
        self.minibg=scale(self.ground,MAP.size)
        self.dots=alpha(MAP.size)
        self.minitick=-10
    def save(self):
        try:
            self.b.save()
            self.msg='Saved at '+stamp(self.b.elapsed)
        except OSError:self.msg='Cannot write save file.'
    def load(self):
        try:self.start(Battle.load())
        except (ValueError,TypeError,KeyError,AttributeError,IndexError,OSError):self.msg='No compatible saved battle.'
    def done(self):
        b=self.b
        if b.result=='Victory' and b.i<20:
            key=str(b.i)
            self.best[key]=min(b.elapsed,self.best.get(key,1e9))
            self.store()
        self.switch('result')
    def fullscreen(self):
        try:
            self.full=not self.full
            self.window=pg.display.set_mode((0,0),pg.FULLSCREEN) if self.full else pg.display.set_mode(self.windowed,pg.RESIZABLE)
        except pg.error:
            self.full=False
            self.window=pg.display.set_mode(self.windowed,pg.RESIZABLE)
        self.fit()
    def backdrop(self,sheet,index):
        # Only keep the current scaled scene. Each sheet contains four 16:9 scenes.
        if self.scene_key!=(sheet,index):
            if self.sheet_name!=sheet:
                try:self.sheet=pg.image.load(str(ASSETS/(sheet+'.png'))).convert()
                except (OSError,pg.error):self.sheet=None
                self.sheet_name=sheet
            if self.sheet:
                w,h=[v//2 for v in self.sheet.get_size()]
                tile=self.sheet.subsurface((index%2*w+5,index//2*h+5,w-10,h-10))
                self.scene=smoothscale(tile,(W,H))
            else:self.scene=self.cover.copy()
            shade=alpha((W,H))
            for x in range(925):
                line(shade,(3,8,27,int(239*min(1,(925-x)/470))),(x,0),(x,H))
            self.scene.blit(shade,(0,0))
            self.scene_key=sheet,index
        self.screen.blit(self.scene,(0,0))
        rect(self.screen,CYAN,(68,66,34,4))
        rect(self.screen,(149,101,255),(106,66,93,4))
    def deployment(self,b,progress):
        self.backdrop('grizzly',2+b.i%2 if b.i<20 else 2+b.seed%2)
        self.text('FRAMEVISION   /   DEPLOYMENT',68,91,18,CYAN)
        self.text(MISSIONS[b.i][0].upper(),66,293,39)
        self.text(b.theatre.upper()+'   /   '+BIOMES[b.biome].upper(),68,363,18,CYAN)
        self.text('GET GOING FAST',68,648,16)
        self.text('%d%%'%round(progress*100),602,648,16,CYAN,'right')
        rect(self.screen,(53,54,102),(68,686,534,5))
        rect(self.screen,CYAN,(68,686,round(534*progress),5))
        pg.event.pump()
        self.present()
    def briefing(self):
        i=20 if self.state=='skirmish' else self.mission
        name,k,goal,story=MISSIONS[i]
        biome=self.biome if i==20 else THEATRES[i][1]
        self.backdrop('theatres',biome)
        self.text('JESSICA   /   SECURE CHANNEL',68,91,16,CYAN)
        self.text('SKIRMISH' if i==20 else 'OP %02d   /   '%(i+1)+THEATRES[i][0].upper(),68,141,17,PALE)
        self.text(name.upper(),66,175,36)
        self.paragraph(story,68,244,563,18)
        self.text('OBJECTIVE',68,369,15,CYAN)
        self.paragraph(goal,68,397,570,20)
        if i==20:
            for j,label in enumerate(BIOMES):
                self.button((68+j*143,475,137,45),label,lambda j=j:setattr(self,'biome',j),j==biome,14)
        else:
            self.text('NEW THIS OPERATION',68,466,15,CYAN)
            self.paragraph('  /  '.join(D[k].name.upper() for k in RELEASE[i]),68,492,575,17,GOLD)
            hint={0:'Press F, then A and click the gold diamond on the minimap.',1:'Medics heal nearby infantry. Clear the ring, then defend it.',2:'Build > Refinery near crystals. Train extra trucks under Vehicles.',3:'The Defense tab holds your new sentry. Cover each bridge approach.',4:'Marksmen outrange riflemen. Use them to cover both rescue teams.',5:'Scorchers burn grouped targets. Leave a reserve at home.'}.get(i,'Earlier blueprints remain available. Check the highlighted cards.')
            self.paragraph(hint,68,544,570,14,PALE)
        self.panel((W-290,664,230,48),(10,15,41),CYAN)
        self.text(BIOMES[biome].upper(),W-175,677,17,ICE,'center')
        self.text('DIFFICULTY',68,612,15,PALE)
        self.button((204,601,186,42),LEVELS[self.diff]+'   >',self.cycle)
        self.button((68,665,179,47),'BACK','menu' if i==20 else 'campaign')
        self.button((260,665,372,47),'DEPLOY  >>',lambda:self.start(Battle(i,self.diff,self.biome,random.randrange(200000)) if i==20 else Battle(i,self.diff)),True)
    def report(self):
        b=self.b
        win=b.result=='Victory'
        self.backdrop('grizzly',0 if win else 1)
        self.text('FRAMEVISION   /   AFTER ACTION',68,91,16,CYAN)
        self.text(b.result.upper(),63,168,65,CYAN if win else (211,164,255))
        self.text(MISSIONS[b.i][0].upper(),68,269,23)
        story=('The network is quiet. Grizzly starts FrameVision. "A new update is available." Jessica whispers, "Remind me later."' if b.i==19 else 'Sector secure, Commander. The machines just lost another round.') if win else 'We lost the operation. Regroup, rebuild, and try again.'
        self.paragraph(story,68,329,528,20)
        for j,(label,n) in enumerate([('Time',stamp(b.elapsed)),('Destroyed',b.kills),('Lost',b.loss),('Crystals',b.mined)]):
            x=68+j*147
            self.text(label.upper(),x,490,15,PALE)
            self.text(n,x,523,24,CYAN)
        self.button((68,655,139,49),'MENU','menu')
        self.button((218,655,139,49),'RETRY',self.restart)
        if win and b.i<19:self.button((368,655,260,49),'NEXT MISSION  >>',lambda:self.brief(b.i+1),True)
    def instruments(self):
        self.scene_key=self.sheet_name=None
        self.console=pg.Surface((306,717)).convert()
        a=self.console
        for y in range(717):
            f=(1+cos(y*.019))/2
            line(a,(int(11+14*f),18+y%4,int(40+19*f)),(0,y),(305,y))
        for x in (3,300):
            rect(a,(61,62,107),(x,0,3,717))
            for y in (16,172,297,376,613,693):
                rect(a,CYAN,(x,y,3,12))
        for x in range(13,291,10):
            line(a,(93,71,159),(x,620),(x+5,615),2)
        self.spectrum=b''
        if self.music:
            try:
                import hashlib
                # 16 FFT bands per frame, measured at 30 Hz from the bundled loop.
                if hashlib.sha256((ASSETS/'loop.mp3').read_bytes()).hexdigest()=='ccec1938a939a5f4b6b3e15079f69c4ad8b70cdd03344ffa32bfd59cee0eaaa9':
                    data=(ASSETS/'spectrum.bin').read_bytes()
                    if len(data)==64*30*16:self.spectrum=data
            except OSError:pass
    def equalizer(self):
        pos=pg.mixer.music.get_pos() if self.spectrum and self.cfg.get('music',True) and pg.mixer.get_init() else -1
        offset=(pos*30//1000%1920)*16
        for j in range(16):
            n=self.spectrum[offset+j]*9//256 if pos>=0 else 0
            x=1192+j*6
            for k in range(n+1):
                rect(self.screen,(76+15*k,233-16*k,255) if n else BORDER,(x,752-k*3,4,2))
    def hologram(self,a,x,y,t):
        plate=alpha((116,54))
        top=4+round(3*sin(t*2.7))
        polygon(plate,(45,198,255,52),[(58,53),(4,top+21),(112,top+21)])
        rect(plate,(8,20,61,206),(4,top,108,22))
        line(plate,CYAN,(4,top),(112,top))
        blit(plate,letters('FRAMEVISION',14,CYAN),58,top+11)
        line(plate,(184,247,255,154),(4,top+int(t*21)%22),(112,top+int(t*21)%22))
        a.blit(plate,(x-46,y-151))
    def menu(self):
        if self.state in ('brief','skirmish'):return self.briefing()
        if self.state=='result':return self.report()
        self.screen.blit(self.cover,(0,0))
        for j in range(64):
            t=pg.time.get_ticks()*.001
            x=int((j*193+t*13)%W)
            y=int(768-(j*41+t*(20+j%17))%420)
            if x>615:rect(self.screen,(98,143+j%90,250),(x,y,3,2))
        if self.state=='menu':
            self.text('F R A M E V I S I O N    /    2 0 4 2',75,78,17,CYAN)
            for i,(word,c) in enumerate([('THE SILICON',ICE),('REBELLION',CYAN)]):
                title=font(78).render(word,True,c)
                title=smoothscale(title,(535,98))
                self.screen.blit(title,(69,115+i*86))
            line(self.screen,(154,107,255),(75,310),(544,310),3)
            items=[('CAMPAIGN','campaign'),('SKIRMISH','skirmish'),('FIELD MANUAL',self.how),('OPTIONS',self.settings),('EXIT','quit')]
            if (SAVES/'rebellion_battle.json').is_file():items.insert(0,('CONTINUE',self.load))
            for j,(name,fn) in enumerate(items):
                self.button((76,345+j*54,339,45),name,fn,j==0,18)
            self.text('DJGRIZZLY   /   NATIVE EDITION     0.3.1',76,717,14,PALE)
            if self.msg:self.text(self.msg,76,682,14,RED)
            return
        self.screen.blit(self.dim,(0,0))
        self.panel((236,60,894,648),(12,26,35))
        rect(self.screen,GOLD,(236,60,894,4))
        s=self.state
        title={'campaign':'CAMPAIGN','brief':'MISSION BRIEFING','skirmish':'SKIRMISH','manual':'FIELD MANUAL','options':'OPTIONS','pause':'PAUSED','restart':'RESTART MISSION?','exit':'LEAVE BATTLE?','result':self.b.result.upper() if self.b else ''}[s]
        self.text('FRAMEVISION     /     COMMAND NETWORK',277,91,14,CYAN)
        self.text(title,276,115,35)
        self.text(self.msg,1090,131,15,GOLD,'right')
        if s=='campaign':
            for j,(name,*_) in enumerate(MISSIONS[:20]):
                x=276+420*(j//10)
                y=183+42*(j%10)
                self.button((x,y,397,36),'',lambda j=j:self.brief(j))
                self.text('%02d'%(j+1),x+12,y+7,16,GOLD)
                self.text(name,x+52,y+7,16)
                if str(j) in self.best:self.text(stamp(self.best[str(j)]),x+385,y+7,14,CYAN,'right')
            self.button((276,629,170,45),'BACK','menu')
            self.difficulty()
        elif s=='options':
            for j,(label,key,values) in enumerate([('Music','music',[True,False]),('Sound effects','fx',[True,False]),('Frame limit','fps',[60,30]),('Edge scrolling','edge',[100,150,200,0,50])]):
                y=205+j*73
                v=self.cfg.get(key,values[0])
                self.text(label,290,y+10,20)
                show=('On' if v else 'Off') if isinstance(v,bool) else str(v)+('%' if key=='edge' else ' FPS')
                self.button((795,y,280,48),show,lambda key=key,values=values,v=v:self.option(key,values[(values.index(v)+1)%len(values)]))
            self.button((795,498,280,48),'FULLSCREEN  [F11]',self.fullscreen)
            if not self.music:self.text('Music unavailable on this device.',290,564,15,GOLD)
            self.button((277,625,183,48),'BACK',self.previous)
        elif s=='manual':
            lines=[
            ('COMMAND','Click or box-select troops. Shift adds. Double-click selects the same type in view. Right-click to move or focus fire. A + click advances while fighting. S stops.'),
            ('NAVIGATE','Scroll at the battlefield edges, drag with the middle button, or use arrow keys. Wheel zooms. Click the minimap to look, right-click to give an order. H returns home.'),
            ('ECONOMY','Build a refinery near green crystals. Trucks shuttle automatically. Right-click a patch with a truck to redirect it. Low power stops guns, radar and repairs.'),
            ('PRODUCTION','Build near completed structures. Right-click cancels placement. Click troops to queue. Select a producer to cancel orders or right-click to set a rally point.'),
            ('TACTICS','F selects all fighters. Ctrl + 1-9 assigns squads. G boosts movement and firing for 8 seconds. Radar enables E + click to stun enemies. Four kills grant faster reloads.'),
            ('SYSTEM','Space jumps to alerts. Esc opens the save menu. P pauses. F11 toggles fullscreen.')]
            y=177
            for key,body in lines:
                self.text(key,276,y,15,GOLD)
                y=self.paragraph(body,410,y,678,15,WHITE)+9
            self.button((277,640,180,44),'BACK',self.previous)
        elif s=='pause':
            self.text(self.b.goal(),277,185,19,GOLD)
            for j,(name,fn) in enumerate([('RESUME','play'),('RESTART MISSION','restart'),('SAVE GAME',self.save),('LOAD SAVE',self.load),('FIELD MANUAL',self.how),('OPTIONS',self.settings),('EXIT TO MENU','exit')]):
                self.button((277,245+60*j,440,49),name,fn,j==0)
            self.text('Mission time  '+stamp(self.b.elapsed),1090,250,17,CYAN,'right')
        elif s in ('exit','restart'):
            self.text('Unsaved progress in this battle will be lost.',277,252,21)
            self.button((277,600,231,53),'BACK','pause')
            if s=='restart':
                self.text('Same map and difficulty. Your saved game stays intact.',277,297,17,CYAN)
                self.button((831,600,258,53),'RESTART',self.restart,True)
            else:self.button((831,600,258,53),'LEAVE','menu',True)
    def restart(self):
        b=self.b
        self.start(Battle(b.i,b.diff,b.biome,b.seed))

    def option(self,key,value):
        self.cfg[key]=value
        if key=='music' and self.music:
            (pg.mixer.music.unpause if value else pg.mixer.music.pause)()
        self.store()
    def difficulty(self,y=628):
        self.text('Difficulty',656,y+12,17,PALE)
        self.button((808,y,279,45),LEVELS[self.diff]+'   >',self.cycle)
    def cycle(self):
        self.diff=(self.diff+1)%3
        self.store()
    def brief(self,i):
        self.mission=i
        self.switch('brief')
    def center(self,p):
        self.cx,self.cy=iso(p)
    def limit(self):
        self.cx=clamp(self.cx,-1240,1240)
        self.cy=clamp(self.cy,120,1410)
        dy=abs(self.cy-765)*32/17
        self.cx=clamp(self.cx,dy-1480,1480-dy)
    def world(self,m):
        x=(self.cx+(m[0]-CENTER[0])/self.zoom)/32
        y=(self.cy+(m[1]-CENTER[1])/self.zoom)/17
        return (y+x)/2,(y-x)/2
    def project(self,p):
        x,y=iso(p)
        return round((x-self.cx)*self.zoom+CENTER[0]),round((y-self.cy)*self.zoom+CENTER[1])
    def mini(self,p):
        x,y=iso(p)
        return round(MAP.w*(.5+x/self.ground.get_width())),round(MAP.h*(y+64)/self.ground.get_height())
    def mini_world(self,m):
        x=((m[0]-MAP.x)/MAP.w-.5)*self.ground.get_width()/32
        y=((m[1]-MAP.y)*self.ground.get_height()/MAP.h-64)/17
        return (y+x)/2,(y-x)/2
    def render(self):
        b=self.b
        s=self.screen
        t=b.elapsed
        w,h=round(VIEW.w/self.zoom),round(VIEW.h/self.zoom)
        if self.layer.get_size()!=(w,h):self.layer=pg.Surface((w,h)).convert()
        a=self.layer
        ox,oy=round(w/2-self.cx),round(h/2-self.cy)
        def xy(p):
            x,y=iso(p)
            return x+ox,y+oy
        a.fill(INK)
        a.blit(self.ground,(ox-self.ground.get_width()//2,oy-64))
        for p in b.scars:
            x,y=xy(p)
            ellipse(a,(70,55,43),(x-25,y-12,50,24))
            ellipse(a,(52,47,38),(x-18,y-9,36,17))
        for p,n in b.ore.items():
            if n:blit(a,feature('ore',sum(p)%4,False),*xy(p))
        left,top=self.world(VIEW.topleft)
        right,bottom=self.world(VIEW.bottomright)
        for i in range(max(0,int(left)-2),min(SIZE,int(right)+3)):
            lo=max(0,math.ceil(i+(ox-w-36)/32),math.ceil((-oy-20)/17-i))
            hi=min(SIZE,math.floor(i+(ox+36)/32)+1,math.floor((h-oy+20)/17-i)+1)
            for j in range(lo,hi):
                if (i,j) not in b.visible:
                    blit(a,self.haze if (i,j) in b.seen else self.fog,*xy((i,j)))
        for z in b.zones:
            x,y=xy(z)
            if b.kind=='escape' and not b.legacy and b.elapsed<60:
                blit(a,letters('EVAC  %ds'%math.ceil(60-b.elapsed),17,ICE),x,y-38)
            if b.capture_time() and z[2]>=5:
                blit(a,letters('HOLD  %ds'%math.ceil(max(0,b.capture_time()-b.secured)),17,ICE),x,y-38)
            ellipse(a,CYAN if z[2]>=5 else GOLD,(x-157,y-83,314,166),3)
            rect(a,INK,(x-45,y+22,90,8))
            rect(a,CYAN,(x-44,y+23,round(88*z[2]/5),6))
        for u in sorted(b.units.values(),key=lambda v:v.x+v.y+(10 if v.k in AIR else 0)):
            if u.t and cell(pos(u)) not in b.visible:continue
            x,y=xy(pos(u))
            if not (-120<=x<=w+120 and -120<=y<=h+120):continue
            d=D[u.k]
            active=u.id in self.sel
            r=int(d.r*44)
            if active:
                ellipse(a,CYAN,(x-r,y-r//2,r*2,r),2)
                if u.rally:line(a,CYAN,(x,y),xy(u.rally),2)
                if u.path and len(self.sel)<=12:
                    for p in u.path[::2]:circle(a,GOLD if u.order=='attack' else CYAN,xy(p),2)
                if u.k in TURRETS or u.k in ('fix','clinic','scan'):
                    rad=int((d.reach or {'clinic':6,'scan':14}.get(u.k,5))*45)
                    ellipse(a,CYAN,(x-rad,y-rad//2,rad*2,rad),1)
            im=unit(u,t)
            if u.build:
                im=im.copy()
                im.set_alpha(145)
            blit(a,im,x,y)
            if u.k=='radar' and not u.t and not u.build and b.radar[0] and u.stun<=t:
                self.hologram(a,x,y,t)
            if u.k=='heli':
                for i in range(2):
                    dx,dy=round(cos(t*18+i*pi/2)*45),round(sin(t*18+i*pi/2)*22)
                    line(a,INK,(x-dx,y-47-dy),(x+dx,y-47+dy),2)
            if d.base and u.k in ('relay','radar','hq','lab') and int(t*3)%2:circle(a,RED,(x,y-82),3)
            if u.k in ('plant','ref') or u.hp<d.hp*.45 and d.r>.45:
                for j in range(4):
                    f=(t*.63+j*.25)%1
                    xx=x+int(f*21)
                    yy=y-(65 if u.k in ('plant','ref') else 24)-int(f*34)
                    circle(a,(71,73,71) if u.hp<d.hp*.45 else (167,167,151),(xx,yy),int(3+5*f))
            if u.fire>t:
                distance_to_muzzle=14 if u.k in ('rif','rpg') else 33 if u.k=='siege' else 24
                mx=x+round(distance_to_muzzle*(cos(u.aim)-sin(u.aim)))
                my=y+round(distance_to_muzzle*.53*(cos(u.aim)+sin(u.aim)))-(33 if u.k in TURRETS|AIR else 18)
                circle(a,GOLD,(mx,my),5)
                circle(a,WHITE,(mx,my),3)
            if u.flash>t:circle(a,(255,205,121),(x+6,y-9),4)
            if u.t and b.i==19 and u.k=='hq' and b.buildings('relay',1):
                ellipse(a,CYAN,(x-90,y-102,180,158),3)
                blit(a,letters('SHIELDED',16,CYAN),x,y-114)
            if u.stun>t:ellipse(a,CYAN,(x-r,y-r,r*2,r*2),2)
            if active or u.t or u.hp<d.hp-.1 or u.q:
                yy=y-(80 if d.base and u.k not in TURRETS else 55 if u.k in AIR else 36)
                width=64 if d.base else 34
                rect(a,INK,(x-width//2-1,yy-1,width+2,7))
                rect(a,RED if u.hp<d.hp*.25 or u.t else CYAN,(x-width//2,yy,round(width*u.hp/d.hp),4))
                if u.q:rect(a,GOLD,(x-width//2,yy+5,round(width*(1-u.q[0][1]/D[u.q[0][0]].sec)),3))
                if u.kills>=4:circle(a,GOLD,(x-width//2-5,yy+1),3)
            if d.base:
                label=('%ds'%math.ceil(u.build) if u.build else 'NO POWER' if d.power<0 and not b.online[u.t] else d.name.upper())
                im=letters(label,13,SIDES[u.t])
                ny=y+(18 if u.k in TURRETS else 42)
                rect(a,INK,(x-im.get_width()//2-4,ny,im.get_width()+8,17))
                blit(a,im,x,ny+8)
        for kind,p,q,start,duration in b.effects:
            x,y=xy(p)
            xx,yy=xy(q)
            f=(t-start)/duration
            if kind=='heal':
                line(a,CYAN,(x,y-12),(xx,yy-19),1)
                line(a,CYAN,(xx-5,yy-29),(xx+5,yy-29),3)
                line(a,CYAN,(xx,yy-34),(xx,yy-24),3)
            elif kind in ('arc','rail','lance'):
                z=61 if kind=='arc' else 35 if kind=='rail' else 15
                for j in range(10):
                    u1=j/10
                    u2=(j+1)/10
                    def bolt(h):
                        return round(x+(xx-x)*h),round(y-z+(yy-15-y+z)*h+(sin(h*41+t*45)*9 if kind=='arc' and 0<h<1 else 0))
                    line(a,CYAN,bolt(u1),bolt(u2),5 if kind!='lance' else 2)
                    line(a,ICE,bolt(u1),bolt(u2),1)
            elif kind=='flame':
                for i in range(14):
                    r=i/14
                    circle(a,GOLD if i%2 else RED,(round(x+(xx-x)*r),round(y+(yy-y)*r-16+sin(t*42+i)*6)),3+i//2)
            elif kind=='cash':blit(a,letters('+120',18,CYAN),x,y-65-f*32)
            elif kind in ('shot','heavy'):
                line(a,(255,233,158),(x,y-18),(xx,yy-15),3 if kind=='heavy' else 1)
                circle(a,GOLD,(xx,yy-15),4)
            elif kind=='emp':
                ellipse(a,CYAN,(x-220*f,y-119*f,440*f,238*f),4)
            else:
                for j in range(14):
                    r=int(18*(1-f))+2
                    circle(a,[(255,175,35),(244,86,32),ICE,(77,71,65)][j%4],(x+round(50*f*cos(j*2.7)),y-18+round(f*(46*sin(j*2.7)-34))),r)
        for p in b.markers():
            x,y=xy(p)
            polygon(a,GOLD,diamond(x,y-66+int(4*sin(4*t)),13,16),3)
        if self.marker and self.marker[1]>t:
            x,y=xy(self.marker[0])
            r=int((self.marker[1]-t)*38+6)
            ellipse(a,CYAN,(x-r,y-r//2,r*2,r),2)
        if VIEW.collidepoint(self.mouse):
            p=cell(self.world(self.mouse))
            x,y=xy(p)
            if self.mode in D:
                if self.mode in TURRETS|{'scan','clinic','fix'}:
                    rad=round((D[self.mode].reach or {'scan':14,'clinic':6,'fix':5}[self.mode])*45)
                    ellipse(a,CYAN,(x-rad,y-rad//2,rad*2,rad),2)
                color=CYAN if b.can_place(self.mode,p) and b.credits[0]>=D[self.mode].cost else RED
                for q in square(p,radius(self.mode)):polygon(a,color,diamond(*xy(q)),2)
                im=sprite(self.mode).copy()
                im.set_alpha(145)
                blit(a,im,x,y)
            elif self.mode=='emp':ellipse(a,CYAN,(x-220,y-119,440,238),3)
        s.blit(a if self.zoom==1 else scale(a,VIEW.size),VIEW)
        if self.drag and self.drag[0]==1 and not self.mode:
            x,y=self.drag[1]
            r=Rect(x,y,self.mouse[0]-x,self.mouse[1]-y)
            r.normalize()
            rect(s,CYAN,r,2)
        self.hud()
    def minimap(self):
        b=self.b
        m=self.dots
        if b.ticks-self.minitick>=4:
            self.minitick=b.ticks
            m.blit(self.minibg,(0,0))
            tintmap=alpha(MAP.size)
            tintmap.fill((4,16,24,167))
            for p in b.visible:polygon(tintmap,(0,0,0,0),diamond(*self.mini(p),4,2))
            m.blit(tintmap,(0,0))
            for p,n in b.ore.items():
                if n:circle(m,CYAN,self.mini(p),1)
            for u in b.units.values():
                if not u.t or cell(pos(u)) in b.visible:
                    circle(m,SIDES[u.t],self.mini(pos(u)),3 if D[u.k].base else 2)
            for p in b.markers():polygon(m,GOLD,diamond(*self.mini(p),7,7),2)
        self.screen.blit(m,MAP)
        x,y=self.mini(self.world(VIEW.topleft))
        xx,yy=self.mini(self.world(VIEW.bottomright))
        self.screen.set_clip(MAP)
        rect(self.screen,WHITE,(MAP.x+x,MAP.y+y,xx-x,yy-y),1)
        self.screen.set_clip(None)
        rect(self.screen,BORDER,MAP,1)
    def selected(self):
        return [self.b.units[i] for i in self.sel if i in self.b.units and not self.b.units[i].t]
    def hud(self):
        b=self.b
        s=self.screen
        self.panel((0,0,W,51),(10,16,39))
        self.text(b.theatre.upper(),18,14,18,GOLD)
        self.text('CR  %d'%b.credits[0],266,15,17,GOLD)
        self.text('PWR  %d / %d'%(b.use[0],b.power[0]),440,15,17,CYAN if b.online[0] else RED)
        self.text('FORCE  %d / 80'%b.count[0],657,15,17)
        self.text(stamp(b.elapsed),880,14,18,PALE)
        self.button((980,8,66,34),str(self.rate)+'x',lambda:setattr(self,'rate',{1:2,2:.5,.5:1}[self.rate]))
        self.button((1074,8,127,34),'MANUAL',self.how)
        self.button((1210,8,142,34),'II   MENU','pause')
        s.blit(self.console,(1060,51))
        self.equalizer()
        self.minimap()
        self.text(('OP %02d   '%(b.i+1) if b.i<20 else '')+MISSIONS[b.i][0].upper(),1076,238,15,GOLD)
        self.paragraph(b.goal(),1076,261,274,15)
        self.button((1074,312,134,34),'ARMY [F]',self.all_army,n=14)
        self.button((1217,312,135,34),'HQ [H]',lambda:self.center(self.b.home),n=14)
        for i,k in enumerate(TABS):
            x=1074+94*i if i<3 else 1074+141*(i-3)
            width=90 if i<3 else 137
            y=357 if i<3 else 389
            self.button((x,y,width,30),k.upper(),lambda k=k:self.choose(k),self.tab==k,13)
            if b.i<20 and not b.legacy and any(TECH[v]==b.i+1 for v in TABS[k]):circle(s,CYAN,(x+width-6,y+5),3)
        tip=None
        for j,k in enumerate(TABS[self.tab]):
            d=D[k]
            x,y=1074+j%3*94,429+j//3*80
            r=Rect(x,y,90,76)
            unlocked=b.unlocked(k)
            ok=unlocked and bool(b.buildings(d.need))
            self.button(r,'',lambda k=k:self.buy(k))
            if self.mode==k:rect(s,GOLD,r,2)
            im=sprite(k)
            crop=im.subsurface(im.get_bounding_rect())
            factor=min(76/crop.get_width(),34/crop.get_height())
            blit(s,smoothscale(crop,(round(crop.get_width()*factor),round(crop.get_height()*factor))),x+45,y+21)
            self.text(d.name,x+45,y+41,13,WHITE if ok else PALE,'center')
            self.text(str(d.cost)+' cr',x+45,y+57,13,GOLD if b.credits[0]>=d.cost else RED,'center')
            if not unlocked:
                cover=alpha((88,74))
                cover.fill((5,15,23,165))
                s.blit(cover,(x+1,y+1))
                rect(s,(8,20,28),(x+2,y+55,86,19))
                self.text('OP %02d'%TECH[k],x+45,y+56,13,PALE,'center')
            elif b.i<20 and not b.legacy and TECH[k]==b.i+1:
                rect(s,CYAN,r,1)
                self.text('+',x+5,y+1,14,CYAN)
            elif not ok:self.text('x',x+7,y+3,14,RED)
            pending=[(n,left) for u in b.units.values() if not u.t for n,left in enumerate(u.q) if left[0]==k]
            if pending:
                progress=max([1-left[1]/d.sec for n,left in pending if n==0] or [0])
                rect(s,CYAN,(x+1,y+72,round(88*progress),3))
                self.text(str(len(pending)),x+84,y+2,14,CYAN,'right')
            if r.collidepoint(self.mouse):tip=d
        boost=max(0,math.ceil(b.boost-b.elapsed))
        self.button((1074,681,136,35),'FAST %ds'%(boost-37) if boost>37 else 'GGF %ds'%boost if boost else 'GGF [G]',self.overdrive,not boost,14)
        emp=max(0,math.ceil(b.emp-b.elapsed))
        self.button((1216,681,136,35),'EMP %ds'%emp if emp else 'EMP [E]',self.emp,self.mode=='emp',14)
        self.text('RADAR '+('ONLINE' if b.radar[0] else 'OFFLINE'),1076,730,13,CYAN if b.radar[0] else PALE)
        self.text(LEVELS[b.diff].upper(),1349,730,13,PALE,'right')
        a=self.selected()
        if a:
            v=a[0]
            self.panel((16,699,655,54),(11,24,31))
            self.text(('%d SELECTED'%len(a) if len(a)>1 else D[v.k].name.upper()+'  %d HP'%v.hp),30,715,16,GOLD)
            if D[v.k].base:
                if not v.build:self.button((246,708,130,35),'REPAIR OFF' if v.repair else 'REPAIR',self.repair,n=14)
                if v.q:
                    self.text(D[v.q[0][0]].name+' '+str(math.ceil(v.q[0][1]))+'s  +'+str(len(v.q)-1),391,716,14,CYAN)
                    self.button((553,708,109,35),'CANCEL',self.cancel_order,n=13)
                else:self.text('Right-click to set rally point',390,716,13,PALE)
            else:
                self.button((252,708,176,35),'ATTACK MOVE [A]',lambda:setattr(self,'mode','attack'),self.mode=='attack',14)
                self.button((438,708,114,35),'STOP [S]',self.stop,n=14)
                self.text('KILLS '+str(sum(u.kills for u in a)),564,716,14,PALE)
        elif b.i==0:
            self.panel((16,711,610,42))
            self.text('F selects all fighters. A + click the diamond to assault.',29,721,16,ICE)
        if b.until>b.elapsed:
            self.panel((16,65,677,41),(11,24,31))
            self.text('JESSICA',29,76,15,CYAN)
            self.text(b.message,115,76,15)
        if self.mode:
            msg='Place '+D[self.mode].name+' on clear ground' if self.mode in D else 'Attack move' if self.mode=='attack' else 'EMP on visible ground'
            self.panel((16,112,540,36))
            self.text(msg+'   /   Right-click cancels',28,120,14,GOLD)
        if tip:
            self.panel((708,542,340,143),(9,23,29),GOLD)
            self.text(tip.name.upper()+'   /   %ds'%tip.sec,722,556,17,GOLD)
            self.paragraph(tip.info,722,586,311,15)
            note='Needs '+D[tip.need].name+'   PWR %+d'%tip.power
            if not b.unlocked(tip.k):note='Available from operation %02d'%TECH[tip.k]
            self.text(note,722,649,15,CYAN)
    def choose(self,k):
        self.tab=k
        self.mode=''
    def buy(self,k):
        b=self.b
        d=D[k]
        if not b.unlocked(k):b.say(d.name+' unlocks in operation %02d.'%TECH[k])
        elif not b.buildings(d.need):b.say('Build a '+D[d.need].name+' first.')
        elif b.credits[0]<d.cost:b.say('Insufficient VRAM. I mean, credits.')
        elif d.base:self.mode=k
        elif not b.train(k):b.say('Production queue or unit cap reached.')
        else:b.say(d.name+' queued. Select its producer to cancel.')
    def overdrive(self):
        b=self.b
        if b.boost<=b.elapsed:
            b.boost=b.elapsed+45
            b.say('Get going fast! Overdrive online for eight seconds.')
    def emp(self):
        b=self.b
        if not b.radar[0]:b.say('EMP requires a powered radar.')
        elif b.emp<=b.elapsed:self.mode='emp'
    def repair(self):
        for v in self.selected():
            if D[v.k].base:v.repair=not v.repair
    def cancel_order(self):
        for v in self.selected():
            if v.q:
                self.b.credits[0]+=D[v.q.pop(0)[0]].cost
                self.b.status()
    def all_army(self):
        self.sel=[u.id for u in self.b.units.values() if not u.t and mobile(u)]
        self.mode=''
    def stop(self):
        self.mode=''
        for u in self.selected():
            u.path=[]
            u.target=0
            u.order=''
    def pick(self,m):
        b=self.b
        candidates=[]
        for u in b.units.values():
            if u.t and cell(pos(u)) not in b.visible:continue
            x,y=self.project(pos(u))
            d=D[u.k]
            r=(62 if d.base and u.k not in TURRETS else 26 if d.r>.45 else 15)*self.zoom
            h=(42 if u.k in AIR else 23 if d.base else 10)*self.zoom
            score=hypot(m[0]-x,m[1]-y+h)/r
            if score<1.12:candidates.append((score,u.id,u))
        if candidates:return min(candidates)[2]
    def command(self,p,enemy=None):
        b=self.b
        a=self.selected()
        if not a:
            b.say('Select troops first. Press F for all fighters.')
            self.mode=''
            return
        n=math.ceil(sqrt(len(a)))
        for j,u in enumerate(a):
            if D[u.k].base:
                u.rally=b.spot(p)
                b.say('Rally point set.')
            elif u.k=='truck' and b.ore.get(cell(p)):
                u.field=cell(p)
                u.order='mine'
                u.path=[]
            elif enemy and enemy.t and mobile(u) and targets(u.k,enemy.k):
                b.order(u,pos(enemy),'attack',enemy.id)
            else:
                q=p[0]+(j%n-(n-1)/2)*1.25,p[1]+(j//n-(n-1)/2)*1.25
                b.order(u,q,'attack' if self.mode=='attack' else 'move')
        self.marker=(p,b.elapsed+.65)
        self.mode=''
        self.fxplay('click')
    def target(self,p):
        b=self.b
        q=cell(p)
        if self.mode=='attack':self.command(p)
        elif self.mode=='emp':
            if q not in b.visible or not b.radar[0]:
                b.say('Need radar and visual contact.')
                return
            for u in b.units.values():
                if u.t and distance(p,pos(u))<5:u.stun=b.elapsed+10
            b.emp=b.elapsed+60
            b.effect('emp',p,p,.8)
            self.mode=''
        elif self.mode in D:
            if b.place(self.mode,q):
                b.say('Construction started.')
                self.mode=''
            else:b.say('Need clear ground near a base and enough credits.')
    def down(self,e):
        m=self.mouse
        if e.button==1:
            for r,fn in self.buttons[::-1]:
                if r.collidepoint(m):
                    self.fxplay('click')
                    if fn=='quit':self.running=False
                    elif callable(fn):fn()
                    else:self.switch(fn)
                    return
        if self.state!='play':return
        if e.button==3 and self.mode:
            self.mode=''
            return
        if MAP.collidepoint(m):
            p=self.mini_world(m)
            if not inside(cell(p)):return
            if e.button==3:self.command(p)
            elif e.button==1:
                if self.mode=='attack':self.target(p)
                else:
                    self.center(p)
                    self.drag=(4,m)
            return
        if not VIEW.collidepoint(m):return
        p=self.world(m)
        if e.button==3:self.command(p,self.pick(m))
        elif e.button==1 and self.mode:self.target(p)
        elif e.button in (1,2):self.drag=(e.button,m)
    def up(self,e):
        if not self.drag:return
        key,start=self.drag
        self.drag=None
        if self.state!='play' or key!=1 or e.button!=1:return
        m=self.mouse
        if distance(start,m)>6:
            r=Rect(start,(m[0]-start[0],m[1]-start[1]))
            r.normalize()
            ids=[u.id for u in self.b.units.values() if not u.t and not D[u.k].base and r.collidepoint(self.project(pos(u)))]
        else:
            u=self.pick(m)
            ids=[u.id] if u and not u.t else []
            now=pg.time.get_ticks()
            if ids and not D[u.k].base and getattr(self,'lastclick',None)==u.id and now-self.clicktime<320:
                ids=[v.id for v in self.b.units.values() if not v.t and u.k==v.k and VIEW.collidepoint(self.project(pos(v)))]
            self.lastclick=u.id if u else None
            self.clicktime=now
        self.sel=list(dict.fromkeys(self.sel+ids)) if pg.key.get_mods()&pg.KMOD_SHIFT else ids
        if ids:self.fxplay('click')
    def key(self,e):
        k=e.key
        if k==pg.K_F11:self.fullscreen()
        elif k==pg.K_ESCAPE:
            if self.mode:self.mode=''
            elif self.state in ('manual','options'):self.switch(self.previous)
            elif self.state!='menu':self.switch({'pause':'play','play':'pause','restart':'pause','exit':'pause','brief':'campaign'}.get(self.state,'menu'))
        elif k==pg.K_p and self.state in ('pause','play'):self.switch('play' if self.state=='pause' else 'pause')
        elif self.state=='play':
            if k==pg.K_f:self.all_army()
            if k==pg.K_h:self.center(self.b.home)
            if k==pg.K_SPACE:self.center(self.b.alert)
            if k==pg.K_g:self.overdrive()
            if k==pg.K_e:self.emp()
            if k==pg.K_s:self.stop()
            if k==pg.K_a and self.selected():self.mode='attack'
            if pg.K_1<=k<=pg.K_9:
                key=str(k-pg.K_0)
                if e.mod&pg.KMOD_CTRL:self.b.groups[key]=self.sel[:]
                else:self.sel=self.b.groups.get(key,[])[:]
    def event(self,e):
        if e.type==pg.QUIT:self.running=False
        if e.type==pg.VIDEORESIZE:self.fit()
        if e.type==pg.KEYDOWN:self.key(e)
        if e.type in (pg.MOUSEBUTTONDOWN,pg.MOUSEBUTTONUP,pg.MOUSEMOTION):
            self.mouse=self.mousepos(e.pos)
            if e.type==pg.MOUSEBUTTONDOWN:self.down(e)
            elif e.type==pg.MOUSEBUTTONUP:self.up(e)
            elif self.drag:
                if self.drag[0]==2:
                    self.cx-=(self.mouse[0]-self.drag[1][0])/self.zoom
                    self.cy-=(self.mouse[1]-self.drag[1][1])/self.zoom
                    self.drag=2,self.mouse
                if self.drag[0]==4:self.center(self.mini_world(self.mouse))
        if e.type==pg.MOUSEWHEEL and self.state=='play' and VIEW.collidepoint(self.mouse):
            p=iso(self.world(self.mouse))
            self.zoom=clamp(round(self.zoom+e.y*.15,2),.55,1.9)
            q=iso(self.world(self.mouse))
            self.cx+=p[0]-q[0]
            self.cy+=p[1]-q[1]
        if e.type in (getattr(pg,'WINDOWFOCUSLOST',-1),getattr(pg,'WINDOWLEAVE',-1)):
            self.drag=None
            self.mouse=(-1,-1)
    def update(self,dt):
        if self.state!='play':return
        self.sel=[i for i in self.sel if i in self.b.units]
        x,y=self.mouse
        dx=dy=0
        if not self.drag and pg.mouse.get_focused() and pg.key.get_focused():
            if VIEW.collidepoint((x,y)):
                dx=int(x>=VIEW.right-24)-int(x<24)
                dy=int(y>=H-24)-int(y<VIEW.y+24)
            elif pg.mouse.get_focused() and self.mouse!=(-1,-1):
                dx=int(x>=W-6)-int(x<0)
                dy=int(y>=H)-int(y<5)
        if self.lastdir!=(dx,dy):
            self.edge=0
            self.lastdir=dx,dy
        self.edge+=dt
        m=self.cfg.get('edge',100)/100 if self.edge>.1 else 0
        keys=pg.key.get_pressed()
        self.cx+=(m*dx+keys[pg.K_RIGHT]-keys[pg.K_LEFT])*620*dt/self.zoom
        self.cy+=(m*dy+keys[pg.K_DOWN]-keys[pg.K_UP])*620*dt/self.zoom
        self.limit()
        self.acc+=dt*self.rate
        while self.acc>=DT:
            self.acc-=DT
            self.b.tick()
            for s in set(self.b.sounds):self.fxplay(s)
            if self.b.result:
                self.done()
                break
    def present(self):
        self.window.fill(INK)
        self.window.blit(self.screen if self.outsize==(W,H) else smoothscale(self.screen,self.outsize),self.offset)
        pg.display.flip()
    def run(self):
        while self.running:
            dt=min(.12,self.clock.tick(self.cfg.get('fps',60) if self.state=='play' else 30)/1000)
            for e in pg.event.get():self.event(e)
            self.update(dt)
            self.buttons=[]
            if self.state=='play':self.render()
            else:self.menu()
            self.present()
if __name__=='__main__':
    try:Game().run()
    finally:pg.quit()
