"""PC-only simulated visibility challenges and independent path forecasts.

The scripted occluder is a screen-space stimulus, not a tracked vehicle.
Geometry generates pixels, provides the initial approach and scores each run.
There is no connection to a driver-assistance stack or to a vehicle.
"""
from __future__ import annotations

from collections import Counter
import copy
import math

import numpy as np
from PIL import Image, ImageDraw

import course_run as run
import course_drive as drive
import course_extension as extension
import guide_inference as optical
import turn_consistency as stability


EDITION='optics-1'
SCENES={'clear':'기본 시야','faint':'흐린 유도선','van':'앞차 가림','both':'가림 · 흐린 선 · 낮은 카메라'}
LIMITED=('vehicle','prior_pc','refined','timed','checked','bounded')
NAMES={'prior_pc':'PC 1.12.0 · 20Hz 모의','refined':'PC 진입 보완 · 20Hz 모의',
       'timed':'v5 · 330ms 확인','checked':'PC 진입 보완 · 330ms 확인',
       'bounded':'PC 진입 보완 · 330ms · v5 이동량',
       'blend':'콤마 + 가상 영상 예측'}
CHALLENGE=('comma',*LIMITED,'sight','blend')
TITLES=dict(NAMES,comma='콤마',vehicle=extension.NAMES['vehicle'],sight=optical.NAMES['sight'])


def roads():
    """Twelve new left/right pairs. The camera condition varies within each road."""
    layout=((7.5,8.,82),(12.4,15.5,87),(16.4,18.5,100),(22.8,22.5,72),
            (29.6,25.5,104),(36.7,27.5,114),(45.6,33.5,92),(53.7,36.5,123),
            (62.2,41.5,99),(77.2,46.5,122),(89.4,52.5,83),(111.2,56.5,107))
    cases=[]
    for i,(r,s,a) in enumerate(layout):
        for sign in (1,-1):
            number=len(cases)
            rate=s if sign==1 or s<=40 else (31.5,34.5,38.5,39.5)[i-8]
            cases.append(run.Course(f'E{number+1:02d}',sign,r,a,rate,shape=i%6,
                         width=(3.3,3.5,3.8)[i%3],marks=(0,1,0,3)[i%4],
                         light=(0,1,2,3)[(i//2)%4],profile=(i//2)%4,
                         lamp=2 if i in (3,9) else 1 if i==6 else 3 if i==10 else 0,
                         lag=.09+.035*(i%4),tilt=-.5+.45*(i%6),
                         drift=sign*(.38 if i%2 else -.25),seed=917430+number))
    return cases


def occlude(rgb,tick,wide,pitch,height):
    """Mask the van's changing silhouette in both virtual pinhole views.

    The fixed clock sets its distance and lateral position. It never marks the
    target lane, responds to the route or discloses the desired future heading.
    """
    t=tick*run.DT
    d=7.5+2.4*math.cos(.75*t)
    offset=.92*math.sin(.60*t)
    f=320./math.tan(math.radians(60 if wide else 20))
    k=f/d
    center=320.+k*offset
    bottom=200.-f*math.tan(math.radians(pitch))+height*k
    def xy(dx,dz):
        return round(center+k*dx),round(bottom-k*dz)
    result=Image.fromarray(rgb)
    draw=ImageDraw.Draw(result)
    def box(x1,z1,x2,z2,color):
        draw.rectangle((*xy(x1,z2),*xy(x2,z1)),fill=color)
    draw.ellipse((*xy(-1.13,.20),*xy(1.13,-.09)),fill=(39,42,44))
    for x in (-.76,.76):
        box(x-.12,0.,x+.12,.47,(30,34,38))
    outline=((-1.,.22),(-1.,1.1),(-.82,1.86),(-.65,1.94),(.65,1.94),(.82,1.86),
             (1.,1.1),(1.,.22))
    draw.polygon([xy(x,z) for x,z in outline],fill=(135,145,154),outline=(79,86,95))
    box(-.77,1.13,.77,1.73,(46,66,79))
    box(-.96,.21,.96,.34,(63,71,76))
    box(-.28,.48,.28,.62,(178,184,184))
    for x in (-.83,.83):
        box(x-.10,.62,x+.1,.98,(153,44,35))
    return np.asarray(result)


class Scene:
    def __init__(self,route,mode):
        if mode not in SCENES:
            raise ValueError('가상 시야 조건을 확인하세요.')
        self.mode=mode
        self.height=1.20 if mode=='both' else 1.75
        self.pitch=route.c.tilt
        self.estimate=self.pitch+(.45 if mode=='both' else 0.)
        self.cam=run.Cameras(route,height=self.height,paint=.135 if mode in ('faint','both') else 1.)

    def frame(self,p,heading,tick):
        def sample(wide):
            a=self.cam.view(p,heading,wide)
            if self.mode in ('van','both'):
                return occlude(a,tick,wide,self.pitch,self.height)
            return a
        return sample(False),sample(True)


def mixture(base,camera,speed,maximum=.86):
    """Fused near point for a synthetic prediction experiment only.

    Explicitly a predictor, not the 15 cm comparison. Match by arc length,
    normalise uncertainty and retain the native forecast on unavailable views.
    """
    fallback=run.sim_world.follow(base)
    if fallback is None or camera is None or not math.isfinite(speed):
        return fallback,'native'
    s=min(11.5,max(2.85,.67*speed))
    ref=run.observer.geometry(base,s)
    pts=camera['points']
    if ref is None or pts.shape!=(len(optical.v.STATIONS),2) or not np.isfinite(pts).all():
        return fallback,'range'
    source,normal=ref
    guess=optical.interp(pts,s)
    risk=float(np.interp(s,optical.v.STATIONS,camera['risk']))
    visible=float(np.interp(s,optical.v.STATIONS,camera['visible']))
    if (guess[0]<.4 or not .5*s<=np.linalg.norm(guess)<=1.5*s or
            not 0.<=risk<=.60 or not 0.<=visible<=1.):
        return fallback,'uncertain'
    # Project the image estimate onto the local normal at the native station.
    # At least a fraction of the predicted offset always remains native.
    confidence=(.68+.32*visible)*(.85 if not camera['seen'] else 1.)/(1.+(risk/.34)**2)
    goal=source+maximum*confidence*float((guess-source)@normal)*normal
    target=run.sim_world.follow(np.array([source,goal]))
    return (target,'combined') if target is not None else (fallback,'range')


class Trial:
    def __init__(self,models,visual,view,kinds,maximum):
        self.model=models
        self.observer=extension.Comparison()
        self.entry=stability.EntryCheck()
        self.optical=optical.Perception(visual,view.estimate,view.height)
        self.kinds=set(kinds)
        self.maximum=maximum

    def split(self,name):
        clone=copy.copy(self)
        clone.model=drive.fork(self.model)
        clone.observer=copy.deepcopy(self.observer)
        clone.entry=copy.copy(self.entry)
        clone.optical=copy.copy(self.optical)
        clone.optical.motion=copy.copy(self.optical.motion)
        clone.kinds={name} if isinstance(name,str) else set(name)
        return clone

    def step(self,tick,pair,speed,yaw,hand,lamp):
        out={}
        sensors=speed,yaw,hand,lamp
        if self.kinds.intersection(('sight','blend')):
            picture=self.optical.step(tick,*pair,*sensors)
            if 'sight' in self.kinds:
                aim=optical.following(picture['points'],min(16.,max(2.85,.67*speed)))
                out['sight']=(aim,0.,'image')
        if not self.kinds-{'sight'}:
            return out
        if self.kinds.intersection(LIMITED):
            bundle=self.model.step(tick,*pair,*sensors)
            if bundle is None:
                return out
            base=bundle['comma']
            clock=(tick+1)*50_000_000
            pub=clock+30_000_000
            voter=self.observer.voter
            x,ctx=bundle['x'],bundle['turn_context']
            vote=voter.observe(clock,clock,pub,pub,x,ctx,base,bundle['motion'],bundle['joint'],
                               matched=extension.eligible(bundle['scene']))
            screened=self.entry.assess(vote,voter.start,clock,x,ctx,bundle['scene'],base)
            # Preserve the unchanged v5 and the previous PC calculation for comparison.
            for label in LIMITED:
                if label not in self.kinds:
                    continue
                v=screened if label in ('refined','checked','bounded') else vote
                if label in ('timed','checked','bounded'):
                    v=stability.elapsed(v,voter.start,voter.last,clock)
                if label in ('prior_pc','refined','checked','bounded'):
                    v=stability.check(v,voter.start,clock,x,base,ctx)
                    # Isolate the movement rule at the same confirmation time.
                    # The screened decision is the same until the first different target.
                    move=stability.reference.shadow_path if label=='bounded' else stability.shadow_path
                    path,m=move(base,v,int(x[11]))
                else:
                    path,m=stability.reference.shadow_path(base,v,int(x[11]))
                out[label]=run.sim_world.follow(path),m,v['reason']
        else:
            base,_=self.model.comma.run(*pair,lamp)
        if 'comma' in self.kinds:
            out['comma']=run.sim_world.follow(base),0.,'original'
        if 'blend' in self.kinds:
            goal,reason=mixture(base,picture,speed,self.maximum)
            out['blend']=goal,0.,reason
        return out


def compare(c,models,visual,*,partial=False,kinds=None,mode='clear',maximum=.86,
            check=lambda:None,progress=lambda f,name:None):
    names=tuple(NAMES if kinds is None else kinds)
    if (not names or len(set(names))!=len(names) or set(names)-set(TITLES)
            or not 0.<maximum<1.):
        raise ValueError('시야 시험 설정을 확인하세요.')
    route,ref=run.reference(c)
    view=Scene(route,mode)
    car=run.Bicycle(c)
    models.reset()
    common=Trial(models,visual,view,names,maximum)
    horizon=run.scan_time(c)
    end=horizon+3*run.FPS
    def compute(i,state,vehicle):
        pair=view.frame(vehicle.position,vehicle.hd,i)
        return state.step(i,pair,vehicle.v,vehicle.yaw,vehicle.steer*run.RATIO,
                          c.indicator(run.START+i*run.DT))
    for first in range(horizon):
        if first%10==0:
            check()
            progress(.20*first/horizon,'진입 카메라와 차량 이력')
        if ((partial and ref[first,2]*c.sign>=math.radians(20.)) or
                (not partial and ref[first,6]>=-2.)):
            break
        compute(first,common,car)
        car.step(ref[first,8],c.speed(run.START+(first+1)*run.DT))
    else:
        raise ValueError('공통 진입 경로를 만들 수 없습니다.')
    if not np.allclose([*car.position,car.hd],ref[first,:3]):
        raise ValueError('시야 시험 인계 상태 오류')
    # Six limited variants see identical images until their first distinct
    # simulated target. Share the observation only for that identical prefix.
    # A fork copies all camera buffers, recurrent history, vote and car state.
    scores={}
    grouped=tuple(k for k in names if k in LIMITED)
    batches=([grouped] if grouped else [])+[(k,) for k in names if k not in LIMITED]
    completed=0
    for batch in batches:
        check()
        traces={k:[] for k in batch}
        reasons={k:Counter() for k in batch}
        statuses={k:'시간 초과' for k in batch}
        branches=[(batch,common.split(batch),copy.deepcopy(car),ref[first,6])]
        for tick in range(first,end):
            if not branches:
                break
            if tick%10==0:
                check()
                done=completed+len(batch)*(tick-first)/(end-first)
                progress(.2+.8*done/len(names),TITLES[batch[0]])
            following=[]
            for group,twin,vehicle,last in branches:
                at,side=route.nearest(vehicle.position)
                row=drive._state(tick,vehicle,at,side,0.)
                stop=drive._status(vehicle,route,c,at,side,last)
                if stop:
                    for k in group:
                        traces[k].append(list(row))
                        statuses[k]=stop
                    continue
                targets=compute(tick,twin,vehicle)
                matching={}
                for k in group:
                    item=list(row)
                    traces[k].append(item)
                    target,amount,reason=targets.get(k,(None,0.,'invalid'))
                    if (target is None or not math.isfinite(target) or
                            not math.isfinite(amount) or abs(amount)>stability.LIMIT):
                        statuses[k]='예측 형식 오류'
                        continue
                    item[8]=round(float(amount),7)
                    reasons[k][reason]+=1
                    matching.setdefault(target,[]).append(k)
                for target,keys in matching.items():
                    use_parent=len(keys)==len(group)
                    branch=twin if use_parent else twin.split(keys)
                    clone=vehicle if use_parent else copy.deepcopy(vehicle)
                    clone.step(target,c.speed(run.START+(tick+1)*run.DT))
                    following.append((tuple(keys),branch,clone,at))
            branches=following
        for name in batch:
            result=drive._result(traces[name],statuses[name],c.width,reasons[name])
            result.update(start=first,sensor=EDITION)
            if name in ('sight','blend'):
                result['camera_model']=optical.SHA256
            scores[name]=result
        completed+=len(batch)
    scores={k:scores[k] for k in names}
    sample=route.point(np.linspace(-5.,c.length+10.,max(60,math.ceil(2*c.length))))
    shared=ref[:first+1]
    valid=bool(np.all(abs(shared[:,7])<=c.width*.5) and not shared[:,9].any())
    progress(1.,'시야 비교 완료')
    return dict(loop=drive.LOOP,case=c.info(),partial=bool(partial),handoff=drive.STARTS[int(partial)],
                model=models.digest,min_radius=round(route.min_radius,4),valid=valid,first=first,
                route=np.round(sample,4).tolist(),shared=ref[max(0,first-40):first,:2].round(4).tolist(),
                scores=scores,mode=mode,part=mode,sensor=EDITION)
