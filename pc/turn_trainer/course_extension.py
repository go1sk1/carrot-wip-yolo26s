"""Feedback experiments for paired PC and vehicle-comparison forecasts.

The only simulated actuator is the procedural road lab's Bicycle. Every model
gets a private state after handoff. No network, device or message publisher.
"""
from __future__ import annotations

from collections import Counter
import copy
import math
import numpy as np

import course_candidate as learning
import course_drive as drive
import course_run as run
import guide_inference as lens
import turn_return
import turn_feedback
import turn_observer as current


PROTOCOL='turn-review-2'
NAMES={'vehicle':'v5 현행 판단 · 20Hz 모의','release':'진입·복귀 개선 예측',
       'legacy':'기존 사거리 영상 보정','corridor':'가상 영상 근거리 보정'}


def eligible(scene):
    return (np.shape(scene)==(8,) and np.isfinite(scene).all() and
            0.<scene[5]<=1. and scene[6] in (1.,2.,3.) and 0.<=scene[7]<=.2)


class Comparison:
    """Stateless sensors plus the versioned, production shadow voter."""
    def __init__(self):
        self.voter=current.Observer(max_gap_ns=110_000_000)

    def step(self,tick,r):
        stamp=(tick+1)*50_000_000
        pub=stamp+30_000_000
        c=r['comma']
        x=r['x']
        vote=self.voter.observe(stamp,stamp,pub,pub,x,r['turn_context'],c,r['motion'],r['joint'],
                                matched=eligible(r['scene']))
        path,peak=current.shadow_path(c,vote,int(x[11]))
        return path,float(peak),vote['reason']


class Corridor:
    """Compare a near point with the virtual camera. Never used for real replay.

    Preserve the native aim if thin markings, signal, agreement in time or
    visibility are missing. The projected lateral shift stays within 15 cm.
    """
    def __init__(self):
        self.key=None
        self.hits=0
        self.tick=-1

    def hold(self,original,reason):
        self.key=None
        self.hits=0
        return original,0.,reason

    def step(self,tick,base,obs,speed,yaw,hand,lamp):
        fallback=run.sim_world.follow(base)
        side=-lamp
        if (fallback is None or not current.eligible(speed,side) or not obs.get('seen')
                or not np.isfinite((yaw,hand)).all() or lamp*yaw<-.035 or lamp*hand< -14.):
            return self.hold(fallback,'evidence')
        d=min(11.5,max(2.85,.67*speed))
        geom=current.geometry(base,d)
        if geom is None:
            return self.hold(fallback,'short')
        origin,normal=geom
        p=np.vstack(([0.,0.],obs['points']))
        lengths=np.linalg.norm(np.diff(p,axis=0),axis=1)
        arc=np.r_[0.,lengths.cumsum()]
        if np.any(lengths<=.02) or not np.isfinite(arc).all() or arc[-1]<d:
            return self.hold(fallback,'projection')
        target=np.array([np.interp(d,arc,a) for a in p.T])
        error=float((target-origin)@normal)
        risk=float(np.interp(d,lens.v.STATIONS,obs['risk']))
        prob=float(np.interp(d,lens.v.STATIONS,obs['visible']))
        if not (0.<=risk<=.50 and .55<=prob<=1. and np.isfinite(error)):
            return self.hold(fallback,'weak')
        shift=side*error
        margin=.03+.5*risk
        if side*target[1]<.04 or abs(shift)<margin or (shift<0 and side*origin[1]<.10):
            return self.hold(fallback,'straight')
        key=(side,1 if shift>0. else -1)
        if self.key!=key or tick!=self.tick+1:
            self.hits=0
        self.key,self.tick=key,tick
        self.hits+=1
        if self.hits<3:
            return fallback,0.,'waiting'
        amount=math.copysign(min(current.MAX_SHIFT_M,abs(shift)-margin),shift)
        aim=origin+amount*side*normal
        if aim[0]<.4:
            return self.hold(fallback,'forward')
        return run.sim_world.follow(np.array([origin,aim])),float(amount),'near'


class Alternative:
    def __init__(self,models,net,config,visual,pitch,sign,kinds):
        self.models=models
        self.net=net
        self.config=config
        self.kinds=set(kinds)
        self.observation=Comparison()
        self.trend=turn_return.Release()
        self.median=turn_feedback.TurnFeedback(sign)
        self.lens=lens.Perception(visual,pitch) if 'corridor' in kinds else None
        self.near=Corridor()
        self.last=None

    def branch(self,kind):
        twin=copy.copy(self)
        twin.kinds={kind}
        twin.models=drive.fork(self.models)
        for name in ('observation','trend','median','near'):
            setattr(twin,name,copy.deepcopy(getattr(self,name)))
        if self.lens:
            twin.lens=copy.copy(self.lens)
            twin.lens.motion=copy.copy(self.lens.motion)
        return twin

    def step(self,tick,car,normal,wide,lamp):
        v=car.v
        hand=car.steer*run.RATIO
        state=(v,car.yaw,hand,lamp)
        r=self.models.step(tick,normal,wide,*state)
        result={}
        if 'legacy' in self.kinds:
            # Velocity at the camera position, vehicle heading and the image pair.
            # Position itself never enters the fit.
            velocity=(np.zeros(2) if self.last is None else (car.position-self.last)/run.DT)
            self.last=car.position.copy()
            self.median.update(velocity,car.hd,normal,wide)
        if 'corridor' in self.kinds:
            obs=self.lens.step(tick,normal,wide,*state)
        if r is None:
            return {}
        if 'vehicle' in self.kinds:
            path,peak,reason=self.observation.step(tick,r)
            result['vehicle']=(run.sim_world.follow(path),peak,reason)
        if 'release' in self.kinds:
            packet={k:r[k][None] for k in learning.INPUTS}
            raw,merged=learning.forecast(self.net,self.config,packet,r['joint'][None])
            path,w1,w2=self.trend.forecast((tick+1)*50_000_000,r['x'],r['turn_context'],r['scene'],
                                           r['comma'],raw[0],merged[0])
            reason='returning' if w2>.01 else 'near' if w1>.01 else 'normal'
            result['release']=(run.sim_world.follow(path),0.,reason)
        if 'legacy' in self.kinds:
            ai=self.models.ai
            net={k:v for k,v in ai.net.items() if k not in ('path','motion')}
            original=run.tm.predict(ai.name,net,ai.last_features)[0][0]
            target,fit=self.median.command(run.sim_world.follow(original),car.hd,v)
            result['legacy']=(target,0.,'angle' if fit and fit['delta'] else 'fit' if fit else 'missing')
        if 'corridor' in self.kinds:
            result['corridor']=self.near.step(tick,r['comma'],obs,*state)
        return result


def compare(c,models,net,config,visual,*,partial=False,kinds=None,
            check=lambda:None,progress=lambda x,msg:None):
    """Fork from the same warmed camera and vehicle state as course_drive.trial."""
    options=tuple(kinds if kinds is not None else [k for k in NAMES if net is not None or k!='release'])
    if (not options or len(set(options))!=len(options) or set(options)-set(NAMES)
            or ('release' in options and net is None) or ('corridor' in options and visual is None)):
        raise ValueError('후속 비교 모델 구성을 확인하세요.')
    if 'release' in options:
        learning.verify(net,config)
    route,reference=run.reference(c)
    cam=run.Cameras(route)
    car=run.Bicycle(c)
    models.reset()
    shared=Alternative(models,net,config,visual,c.tilt,c.sign,options)
    horizon=run.scan_time(c)
    end=horizon+3*run.FPS
    def advance(tick,runner,vehicle):
        lamp=c.indicator(run.START+tick*run.DT)
        return runner.step(tick,vehicle,cam.view(vehicle.position,vehicle.hd,False),
                           cam.view(vehicle.position,vehicle.hd,True),lamp)
    for first in range(horizon):
        if first%10==0:
            check()
            progress(.15*first/horizon,'진입 카메라와 회전 이력')
        if ((partial and reference[first,2]*c.sign>=math.radians(20.)) or
                (not partial and reference[first,6]>=-2.)):
            break
        advance(first,shared,car)
        car.step(reference[first,8],c.speed(run.START+(first+1)*run.DT))
    else:
        raise ValueError('공통 도로 시작점을 찾을 수 없습니다.')
    if not np.allclose([*car.position,car.hd],reference[first,:3]):
        raise ValueError('공통 진입 이력 불일치')
    results={}
    for j,kind in enumerate(options):
        check()
        twin=shared.branch(kind)
        vehicle=copy.deepcopy(car)
        last=reference[first,6]
        status='시간 초과'
        trace=[]
        counts=Counter()
        for tick in range(first,end):
            if tick%10==0:
                check()
                progress(.15+.85*(j+(tick-first)/(end-first))/len(options),NAMES[kind])
            along,side=route.nearest(vehicle.position)
            row=drive._state(tick,vehicle,along,side,0.)
            trace.append(row)
            stop=drive._status(vehicle,route,c,along,side,last)
            if stop:
                status=stop
                break
            last=along
            step=advance(tick,twin,vehicle)
            if kind not in step or step[kind][0] is None or not math.isfinite(step[kind][0]):
                status='예측 누락'
                break
            target,amount,reason=step[kind]
            row[8]=round(amount,7)
            counts[reason]+=1
            vehicle.step(target,c.speed(run.START+(tick+1)*run.DT))
        summary=drive._result(trace,status,c.width,counts)
        summary.update(start=first,protocol=PROTOCOL)
        if kind=='corridor':
            summary['camera_model']=lens.SHA256
        results[kind]=summary
    progress(1.,'후속 비교 완료')
    return results
