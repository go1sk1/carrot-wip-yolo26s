"""Closed-loop Turn Lab world-1 trials. The vehicle is virtual and lives only in RAM."""
from __future__ import annotations

from collections import deque
import copy
import math
import random

import numpy as np
from PIL import Image

import k5_coach
import k5_response
import turn_courses as world
import trajectory as tr
import turn_memory
import turn_models as tm
import turn_scene


# Tenths of millimetres: no radius on the existing integer-millimetre grids.
DOMAINS={'learn':2,'select':4,'audit':6,'transfer':7,'challenge':8}
PERIOD=4  # Legacy 5 Hz optical decisions and logging / teacher sample interval.
K5_PERIOD=1  # One camera decision every 50 ms; five 10 ms controller steps.
W=world
DELAY_MS=70


class GoalDelay:
    """Virtual input queue, independent of the steering actuator's time constant.

    Each physics tick contributes exactly 50 ms of goals. A delayed switch
    inside a tick happens on the original 10 ms integration grid. No camera
    time, supervision horizon or timestamp is advanced to disguise the lag.
    """
    def __init__(self,initial,ms):
        if type(ms)!=int or ms not in range(0,200,10) or W.FPS!=20:
            raise ValueError('가상차의 계산 대기 시간을 확인하세요.')
        self.previous=initial
        steps,remainder=divmod(ms,50)
        self.held=remainder//10
        self.pending=deque([initial]*steps)

    def advance(self,car,goal,v_next,steering=None):
        self.pending.append(goal)
        current=self.pending.popleft()
        if steering is None:
            car.step(current,v_next,held=self.held,previous=self.previous)
        else:
            steering.step(car,current,v_next,held=self.held,previous=self.previous)
        self.previous=current


def design(kind,number,parent=None):
    marker=DOMAINS[kind]
    if type(number)!=int or number<0 or (parent is not None and kind!='learn'):
        raise ValueError('코스 구분 오류')
    seed=10**12*marker+number
    r=random.Random(seed)
    sign=1 if number%2==0 else -1
    shape=(number//2)%6
    top=60 if sign==1 else 40
    kph=r.randint(9,top)
    a=r.uniform(49.,131.)
    gain=(1.,1.18,1.55,1.55,1.76,2.25)[shape]
    v=kph/3.6
    radius=gain*max(r.uniform(7.5,13.5),v*v/r.uniform(1.45,4.12))
    radius=min(117.,radius)
    if parent is not None:
        if parent['sign']!=sign:
            raise ValueError('재도전 방향 오류')
        shape=parent['shape']
        kph=min(top,max(8,parent['kph']+r.randint(-3,3)))
        a=min(143.,max(41.,parent['angle']+r.uniform(-12.,12.)))
        radius=max(7.,min(119.,parent['radius']*r.uniform(.91,1.17)))
    radius=(math.floor(radius*1000)*10+marker)/10000
    a=min(a,max(42.,math.degrees(15*kph/3.6/radius)))
    return W.Course(kind+'-'+str(number),sign,radius,round(a,3),kph,shape,
                    width=r.choice((3.05,3.2,3.4,3.55,3.8,4.05)),
                    marks=r.randrange(4),light=r.randrange(4),profile=r.randrange(4),
                    lamp=r.choice((0,0,0,1,2,3)),lag=round(r.uniform(.065,.25),4),
                    tilt=round(r.uniform(-.55,1.6),4),drift=round(r.uniform(-.51,.51),4),
                    seed=seed)


def follow(path,index=1):
    # One second is the legacy check. K5 uses a two-second preview to allow
    # the slew-limited controller to wind in and release before the apex.
    x,y=path[index]
    if not np.isfinite(path).all() or x<.4:
        return None
    return math.degrees(math.atan2(-2*W.BASE*y,x*x+y*y+2*W.REAR*x))


class Observer:
    """Input whitelist. Only past vehicle samples and current rendered pixels enter V5."""
    def __init__(self):
        self.past=deque(maxlen=310)

    def sample(self,tick,car,lamp):
        self.past.append([tick/W.FPS,car.v,-car.yaw,-car.steer*W.RATIO,-lamp])

    def see(self,rgb):
        s=np.asarray(self.past)
        h=s[[-11,-6,-1],1:5]
        rgb=np.asarray(Image.fromarray(rgb).resize((320,200),Image.Resampling.BILINEAR))
        a=np.clip(4*np.diff(h[:,0]),-12,12)
        return dict(x=tr.features(rgb,h)[None],turn_context=turn_memory.context(s,s[-1,0])[None],
                    origin=tr.baseline(h)[None],scene=np.array([[a[1],a[0],0.,*turn_scene.MISSING]]))


def clone(car):
    other=copy.copy(car)
    other.rear=car.rear.copy()
    other.position=car.position.copy()
    return other


def target(route,vehicle,t):
    """Counterfactual recovery by a reference driver starting at the learner's own pose.

    Only the trainer can call this branch. Never export its map or future information.
    """
    car=clone(vehicle)
    hd=car.hd
    c,s=math.cos(hd),math.sin(hd)
    points=[]
    # Use a moving search window for the rear axle on the dense route.
    ref=route.guide(car.position,hd,car.v)
    pos=route.nearest(car.rear)[0]
    for j in range(1,61):
        k=round((pos+140.)*20)
        lo,hi=max(0,k-25),min(k+40,len(route.s))
        delta=route.xy[lo:hi]-car.rear
        index=lo+int(np.argmin(delta[:,0]**2+delta[:,1]**2))
        dx,dy=car.rear-route.xy[index]
        a=route.angle[index]
        pos=route.s[index]+dx*math.cos(a)+dy*math.sin(a)
        aim=pos+max(3.2,.8*car.v)
        idx=int(route.s.searchsorted(aim))
        if not 0<idx<len(route.s):
            raise ValueError('기준 차량의 경로 범위 오류')
        frac=(aim-route.s[idx-1])/(route.s[idx]-route.s[idx-1])
        u,v=route.xy[idx-1]+frac*(route.xy[idx]-route.xy[idx-1])-car.rear
        cmd=math.degrees(math.atan2(2*W.BASE*(v*math.cos(car.hd)-u*math.sin(car.hd)),u*u+v*v))
        car.step(cmd,car.c.speed(t+j*W.DT))
        if not j%10:
            dx,dy=car.position-vehicle.position
            points.append((dx*c+dy*s,dx*s-dy*c))
    return np.array(points),ref


def prepare(course):
    """Preflight and shared approach follow only the reference, before any handoff."""
    route=W.Route(course)
    car=W.Bicycle(course)
    tracker=Observer()
    start=80
    steps=round((course.duration+7.5)*W.FPS)
    for i in range(steps):
        t=i*W.DT-5.
        if i==start:
            initial=clone(car)
        if i<start:
            tracker.sample(i,car,course.indicator(t))
        if abs(route.nearest(car.position)[1])>course.width/2 or car.saturated:
            return None
        car.step(route.guide(car.position,car.hd,car.v),course.speed(t+W.DT))
    if route.nearest(car.position)[0]<course.length+4 or abs(car.hd-route.angle[-1])>math.radians(15):
        return None
    return route,W.Cameras(route),start,steps,initial,tracker


def trial(scene,net,*,learning=False,teacher_rate=0.,check=lambda:None,delay_ms=0,controlled=False,outputs=None):
    route,camera,start,end,car,tracker=scene
    course=route.c
    car=clone(car)
    obs=Observer()
    obs.past=tracker.past.copy()
    rng=random.Random(int(course.seed)+19)
    records=[]
    trace=[]
    errors=[]
    losses=[]
    last=car.steer
    queue=GoalDelay(last,delay_ms)
    steering=k5_response.Steering(car,W.RATIO) if controlled else None
    snapshots=[]
    variations=[]
    interventions=outside=body=saturated=0
    stopped=False
    for i in range(start,end):
        t=i*W.DT-5.
        station,d=route.nearest(car.position)
        angle=np.interp(station,route.s,route.angle)
        diff=math.remainder(car.hd-angle,math.tau)
        e=abs(d)
        errors.append(e)
        outside+=int(e>course.width/2.)
        # Approximate vehicle footprint projected onto local lane normal (1.86 x 4.90 m).
        body+=int(e+.93*abs(math.cos(diff))+2.45*abs(math.sin(diff))>course.width/2.)
        saturated+=int(car.saturated)
        obs.sample(i,car,course.indicator(t))
        sample=(i-start)%PERIOD==0
        if (i-start)%(K5_PERIOD if controlled else PERIOD)==0:
            check()
            if sample:
                trace.append([round(float(z),4) for z in (*car.position,d,car.v,car.steer*W.RATIO,t)])
            if e>max(3.,course.width) or abs(diff)>1.25:
                stopped=True
                break
            f=obs.see(camera.view(car.position,car.hd,True))
            path=tm.predict(tm.FUSION,net,f)[0][0]
            cmd=follow(path,3) if controlled else follow(path)
            if cmd is None:
                if not learning:
                    stopped=True
                    break
                cmd=0.
            cmd=max(-32.,min(32.,cmd))
            if learning and sample:
                y,ref=target(route,car,t)
                # Cap hard examples, so a single crash never dominates all subsequent fits.
                weight=1.+min(2.,e+abs(diff)*3+abs(cmd-ref)*.04)
                records.append((f['x'][0],f['turn_context'][0],y,ref,weight))
                if controlled:
                    snapshots.append(steering.snapshot(car.v,last,cmd)+(queue.previous,))
                losses.append(float(np.linalg.norm(y[1]-path[1])))
                if e>.57*course.width or abs(diff)>.56 or rng.random()<teacher_rate:
                    cmd=ref
                    if controlled:
                        preview=follow(y,3)
                        if preview is not None:
                            cmd=max(-28.,min(28.,preview))
                    interventions+=1
            variations.append(abs(cmd-last))
            last=cmd
        queue.advance(car,cmd,course.speed(t+W.DT),steering)
    finish=bool(not stopped and station>=course.length+3 and abs(car.hd-route.angle[-1])<math.radians(15))
    valid=bool(finish and not outside and not saturated)
    # Score all elapsed steps. An early exit cannot improve the mean.
    tail=end-start-len(errors)
    mean=float((sum(errors)+tail*max(3.,course.width))/(end-start))
    jerk=float(np.mean(variations)) if variations else 0.
    loss=mean+2.0*int(not finish)+1.0*int(not valid)+.20*body/(end-start)+.04*jerk
    result=dict(name=course.name,side=course.sign,delay_ms=delay_ms,score=round(loss,6),finish=finish,
                success=valid,body_ok=valid and not body,departed=bool(outside),saturation=bool(saturated),
                mean=round(mean,6),peak=round(float(max(errors)),6),frames=len(trace),
                interventions=interventions,change=round(jerk,5),
                error1=round(float(np.mean(losses)),6) if losses else None)
    if controlled:
        result.update(steering.summary(),speed_kph=course.kph,camera_hz=W.FPS//K5_PERIOD)
        if outputs is not None:
            outputs.extend(steering.outputs)
        if learning:
            records,metrics=k5_coach.relabel(records,snapshots,delay_ms,K5_PERIOD,check)
            result.update(metrics)
    return result,records,trace


def as_arrays(records):
    return {k:np.asarray(v,dtype=np.float32) for k,v in zip(('x','ctx','y','guide','weight'),zip(*records))}
