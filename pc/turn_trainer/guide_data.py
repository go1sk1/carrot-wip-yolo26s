"""Optional visual experiment. Only training/tuning assets are rendered here."""
from __future__ import annotations
import argparse
import json
from dataclasses import replace
import math
from pathlib import Path
import os
import tempfile

import numpy as np

from course_run import reference
from turn_courses import Cameras, Course, RATIO, courses
import guide_vision as vision


def variants(part,replicas):
    if part not in ('train','tune') or not 1<=replicas<=8:
        raise ValueError('시각 학습에는 훈련과 개발용 코스만 쓸 수 있습니다.')
    presets=courses(part)
    for repeat in range(replicas):
        for i,c in enumerate(presets):
            if repeat:
                rng=np.random.default_rng(c.seed*100+repeat)
                # Keep the same road geometry. Vary camera, approach and marking nuisance factors.
                c=replace(c,marks=(c.marks+repeat)%4,seed=c.seed+100000*repeat,
                          light=int(rng.integers(4)),tilt=float(rng.uniform(-1.25,2.1)),
                          width=float(rng.uniform(2.95,4.15)),lamp=int(rng.choice([0,0,0,1,2,3])))
            yield repeat,i,c


def render(c,repeat,count=96):
    rng=np.random.default_rng(c.seed*17+2123)
    route,states=reference(c)
    cam=Cameras(route)
    # Position perturbations teach recovery instead of repeating the steering history.
    a=np.searchsorted(states[:,6],-min(12.,c.kph/3.6*2.6))
    b=np.searchsorted(states[:,6],c.length+6.)
    pts=np.minimum(len(states)-1,np.linspace(max(a,12),b-1,count).astype(int))
    anchor=math.radians(float(rng.normal(0.,.075)))
    cal=c.tilt+math.degrees(anchor)
    values=[]
    for j,i in enumerate(pts):
        x,y,h,v,yaw,steer,s=states[i,:7]
        direction=np.interp(s,route.s,route.angle)
        unstable=rng.random()<.6
        # Mix centred, drifting and explicit recoveries. No future speed is provided.
        dy,dh=(rng.normal(0.,1.,2)*([.89,.12] if unstable else [.16,.018]))
        dy=float(np.clip(dy,-1.8,1.8))
        dh=float(np.clip(dh-.04*dy,-.28,.28))
        p=np.array([x-dy*math.sin(direction),y+dy*math.cos(direction)])
        h+=dh
        normal=cam.view(p,h,False)
        wide=cam.view(p,h,True)
        image=vision.project(normal,wide,cal)
        s,_=route.nearest(p)
        actual=vision.label(route,p,h,s)
        painted=vision.sight(route,s)
        n=states[max(i-10,0)]
        tweak=float(rng.normal(0.,.032 if unstable else .005))
        hand_delta=math.degrees(math.atan(2.85*tweak))*RATIO
        lamp=c.indicator(i/20.-5.)
        if rng.random()<.08:
            lamp=0
        if rng.random()<.035:
            lamp=-lamp
        motion=vision.causal(v,yaw+tweak*v,steer*RATIO+hand_delta,lamp,n[4]+.85*tweak*v,
                             n[5]*RATIO+.85*hand_delta)
        values.append((image,motion,actual,painted,float(s),dy,dh))
    return dict(zip(('pixels','state','target','line','s','shift','angle'),
                    [np.stack(a) for a in zip(*values)]))


def make(root,part,replicas,count,shard=0,workers=1):
    folder=root/part
    folder.mkdir(exist_ok=True,parents=True)
    for j,(repeat,i,c) in enumerate(variants(part,replicas)):
        if j%workers!=shard:
            continue
        file=folder/f'{c.name}-{repeat}.npz'
        meta=json.dumps(dict(case=c.info(),render=vision.WORLD,count=count),sort_keys=True)
        if file.exists():
            with np.load(file,allow_pickle=False) as f:
                if str(f['meta'].item())==meta:
                    continue
            raise ValueError(file.name)
        data=render(c,repeat,count)
        with tempfile.TemporaryDirectory(dir=folder) as parent:
            tmp=Path(parent)/file.name
            np.savez(tmp,meta=meta,**data)
            os.rename(tmp,file)
        if (j//workers)%7==0:
            print(part,j,c.name,repeat,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--shard',default=0,type=int)
    p.add_argument('--workers',default=1,type=int)
    opts=p.parse_args()
    make(opts.root,'tune',1,96,opts.shard,opts.workers)
    make(opts.root,'train',4,96,opts.shard,opts.workers)
    print('DONE',flush=True)
