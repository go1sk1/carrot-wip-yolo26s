"""Feedback trials in the PC road laboratory. Never publish vehicle commands."""
from __future__ import annotations
from collections import Counter
import copy
import math
import numpy as np

import course_candidate as candidate
import course_gate as gate
import course_run as run

LOOP='feedback-1'
NAMES={'comma':'콤마','old':'기존 제한 보정','adjusted':'확인 후 제한 보정',
       'motion':'v5 단독 예측','joint':'v5 + 콤마 예측','mixed':'새 후보 예측'}
STARTS=('교차로 2 m 전','20° 회전 후')


def fork(models):
    """Share the ONNX session and read-only weights, never recurrent state."""
    child=copy.copy(models)
    child.vote=copy.copy(models.vote)
    child.ai=copy.copy(models.ai)
    for k in ('motion','frames'):
        setattr(child.ai,k,copy.copy(getattr(models.ai,k)))
    child.comma=copy.copy(models.comma)
    for k in ('images','features','desires'):
        setattr(child.comma,k,copy.copy(getattr(models.comma,k)))
    return child


def _sensors(i,cam,c,car,models,screen,net,config):
    stamp=(i+1)*50_000_000
    v=car.v
    normal=cam.view(car.position,car.hd,False)
    wide=cam.view(car.position,car.hd,True)
    r=models.step(i,normal,wide,v,car.yaw,car.steer*run.RATIO,c.indicator(run.START+i*run.DT))
    if r is None:
        return None
    r['old']=r['shadow']
    if net is None:
        return r
    batch={k:np.asarray(r[k])[None] for k in candidate.INPUTS}
    raw,mixed=candidate.forecast(net,config,batch,r['joint'][None])
    r['mixed']=mixed[0]
    r['adjusted'],r['step'],r['reason']=screen.apply(r['comma'],r['x'],r['scene'],models.last_vote,
                                                     raw[0],mixed[0],stamp)
    return r


def _status(car,route,c,station,lateral,last):
    # Centre of the simulated car. No certification of wheel/bumper clearance.
    if abs(station-last)>max(3.,car.v*run.DT*3.):
        return '구간 불연속'
    if abs(lateral)>max(5.,c.width*1.5):
        return '경로 이탈'
    if station>=c.length+5.:
        heading=abs(math.degrees(car.hd)-c.sign*c.angle)
        return '진출 완료' if heading<=15. else '진출 방향 오류'


def _state(i,car,station,lateral,peak):
    return [i,*[round(float(x),5) for x in
            (*car.position,car.hd,car.v,car.steer*run.RATIO,station,lateral,peak)],int(car.saturated)]


def _result(track,status,width,reason,alias=None):
    q=np.asarray(track)
    outside=int((abs(q[:,7])>width/2.).sum())
    limit=int(q[:,9].sum())
    return dict(result=status,success=status=='진출 완료' and not outside and not limit,
                outside=round(float(outside*run.DT),3),saturated=limit,
                maximum=round(float(abs(q[:,7]).max()),5),last=float(q[-1,6]),
                active=int(np.count_nonzero(q[:,8])),under=int((q[:,8]>0).sum()),
                over=int((q[:,8]<0).sum()),reasons=dict(reason),alias=alias,track=track)


def trial(c,models,net,config,*,partial=False,kinds=None,check=lambda:None,
          progress=lambda fraction,msg:None):
    """Warm up on the same approach and fork at the exact same physical state.

    After handoff, only pixels, scripted speed/indicator and current vehicle
    motion feed the model. Map coordinates are accessed solely to render, score
    and stop each run. No target curve or map preview reaches follow().
    """
    kinds=tuple(kinds or (NAMES if net is not None else list(NAMES)[:2]+['motion','joint']))
    if (not kinds or set(kinds)-set(NAMES) or len(set(kinds))!=len(kinds)
            or (net is None and set(kinds)&{'mixed','adjusted'})):
        raise ValueError('실행할 비교 모델을 확인하세요.')
    if net is not None:
        candidate.verify(net,config)
    route,reference=run.reference(c)
    cam=run.Cameras(route)
    car=run.Bicycle(c)
    models.reset()
    screen=gate.Evidence(gap=110_000_000)
    start=run.scan_time(c)
    for i in range(start):
        if i%10==0:
            check()
            progress(.12*i/start,'공통 진입 경로와 차량 상태 준비')
        if ((not partial and reference[i,6]>=-2.) or
                (partial and reference[i,2]*c.sign>=math.radians(20.))):
            start=i
            break
        _sensors(i,cam,c,car,models,screen,net,config)
        car.step(reference[i,8],c.speed(run.START+(i+1)*run.DT))
    if start>=run.scan_time(c) or not np.allclose([*car.position,car.hd],reference[start,:3]):
        raise ValueError('공통 진입 기준을 생성하지 못했습니다.')
    shared=reference[:start+1]
    valid=bool(np.all(abs(shared[:,7])<=c.width*.5) and not shared[:,9].any())
    end=run.scan_time(c)+3*run.FPS
    results={}
    changes={'old':False,'adjusted':False}
    for j,kind in enumerate(kinds):
        check()
        progress(.12+.88*j/len(kinds),NAMES[kind])
        if kind in changes and 'comma' in results and not changes[kind]:
            # Deterministically identical frame, state and input at every step.
            results[kind]=dict(results['comma'],alias='comma')
            continue
        vehicle=copy.deepcopy(car)
        pair=fork(models)
        monitor=copy.copy(screen)
        status='시간 초과'
        track=[]
        reasons=Counter()
        last=reference[start,6]
        for i in range(start,end):
            if i%10==0:
                check()
                progress(.12+.88*(j+(i-start)/(end-start))/len(kinds),NAMES[kind])
            along,side=route.nearest(vehicle.position)
            row=_state(i,vehicle,along,side,0.)
            track.append(row)
            stop=_status(vehicle,route,c,along,side,last)
            if stop:
                status=stop
                break
            last=along
            r=_sensors(i,cam,c,vehicle,pair,monitor,net,config)
            if r is None:
                status='예측 누락'
                break
            if kind=='comma':
                changes['old'] |= bool(r['amount'])
                changes['adjusted'] |= bool(r.get('step'))
            if kind=='old':
                row[8]=round(float(r['amount']),7)
                reasons[pair.last_vote['reason']]+=1
            if kind=='adjusted':
                row[8]=round(float(r['step']),7)
                reasons[r['reason']]+=1
            target=run.sim_world.follow(r[kind])
            if target is None or not math.isfinite(target):
                status='예측 형식 오류'
                break
            vehicle.step(target,c.speed(run.START+(i+1)*run.DT))
        results[kind]=_result(track,status,c.width,reasons)
    sample=route.point(np.linspace(-5.,c.length+10.,max(60,math.ceil(2*c.length))))
    progress(1.,'비교 완료')
    return dict(loop=LOOP,case=c.info(),partial=bool(partial),handoff=STARTS[int(partial)],
                model=models.digest,min_radius=round(route.min_radius,4),valid=valid,first=start,
                route=np.round(sample,4).tolist(),shared=reference[max(0,start-40):start,:2].round(4).tolist(),
                scores=results)
