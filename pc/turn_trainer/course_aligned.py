"""Distance-matched virtual runs. Inputs stop at the current exposure.

'near' and 'aligned' both aim at the same Comma arc length. The only
difference is a bounded lateral change in the second run. The additional
'progress' run evaluates the PC six-point predictor with the original
one-second criterion. The only vehicle in this file is the lab's Bicycle.
"""
from __future__ import annotations

from collections import Counter
import copy
import math

import numpy as np

import course_candidate
import course_drive as drive
import course_extension as extension
import course_run as run
import course_sensor as sensor
import guide_inference
import turn_progress
import turn_return


REV='aligned-1'
NAMES={'near':'콤마 · 같은 근거리','aligned':'같은 근거리 + 영상 제한 보정',
       'progress':turn_progress.NAME}
PLAIN=('near','aligned')


def baseline(native,speed):
    """Same station as Corridor.step, including when no offset is accepted."""
    d=min(11.5,max(2.85,.67*speed))
    g=extension.current.geometry(native,d)
    if g is None:
        return run.sim_world.follow(native)
    return run.sim_world.follow(np.array([g[0],g[0]]))


def pair(tick,voter,base,picture,v,yaw,hand,lamp):
    native=baseline(base,v)
    goal,shift,reason=voter.step(tick,base,picture,v,yaw,hand,lamp)
    if abs(shift)<5.e-8:
        return native,0.,reason
    # Reconstruct the copied position. Catch an accidental change in the
    # comparison distance or normal convention before it reaches a score.
    d=min(11.5,max(2.85,.67*v))
    origin,normal=extension.current.geometry(base,d)
    point=origin-lamp*shift*normal
    if (abs(shift)>extension.current.MAX_SHIFT_M or not math.isfinite(shift)
            or np.linalg.norm(point-origin)>extension.current.MAX_SHIFT_M+1e-8
            or goal is None or not math.isclose(goal,run.sim_world.follow(np.array([origin,point])),
                                                abs_tol=1e-8)):
        raise ValueError('같은 거리의 모의 경로 보정량을 확인하세요.')
    return goal,shift,reason


class Trajectory:
    """The chronological, single-frame counterpart of turn_progress.predict."""
    def __init__(self):
        self.release=turn_return.Release()
        self.score=0.
        self.tick=None

    def next(self,tick,packet,raw,mixed):
        stamp=(tick+1)*50_000_000
        x,ctx,scene,base=(packet[k] for k in ('x','turn_context','scene','comma'))
        path,_,recent=self.release.forecast(stamp,x,ctx,scene,base,raw,mixed)
        yaw,steer=x[9:11]
        active=abs(steer)>45. and abs(yaw)>.13 and steer*yaw>0.
        gap=tick-self.tick if self.tick is not None else 0
        self.tick=tick
        if not 1<=gap<=7:
            self.score=0.
        self.score=max(float(active),self.score-.16*gap*run.DT) if gap>=1 else float(active)
        if (not 1.<=x[8]<=40. or abs(yaw)>2. or abs(steer)>=760. or
                any(turn_return.segments(p)[1].min()<=.02 for p in (base,raw,path))):
            self.score=0.
            return path
        return turn_progress._estimate(x[None],scene[None],base[None],raw[None],path[None],
                    np.array([[recent]]),np.array([[self.score]]))[0]


def compare(c,models,visual,net,config,*,partial=False,mode='clear',check=lambda:None,
            progress=lambda p,title:None):
    """Warm once, then run each model with its own sensor and vehicle history."""
    route,ref=run.reference(c)
    camera=sensor.Scene(route,mode)
    models.reset()
    common=run.Bicycle(c)
    vision=guide_inference.Perception(visual,camera.estimate,camera.height)
    voter=extension.Corridor()
    predictor=Trajectory()
    methods=('aligned','near','progress') if net is not None else ('aligned','near')
    horizon=run.scan_time(c)
    end=horizon+3*run.FPS

    def sample(tick,car,engine,visual_state,judge,prediction):
        pair_rgb=camera.frame(car.position,car.hd,tick)
        state=car.v,car.yaw,car.steer*run.RATIO,c.indicator(run.START+tick*run.DT)
        if prediction is not None:
            bundle=engine.step(tick,*pair_rgb,*state)
            if bundle is None:
                if visual_state is not None:
                    visual_state.step(tick,*pair_rgb,*state)
                return {}
            base=bundle['comma']
        else:
            base,_=engine.comma.run(*pair_rgb,state[-1])
        result={}
        if visual_state is not None:
            obs=visual_state.step(tick,*pair_rgb,*state)
            result['aligned']=pair(tick,judge,base,obs,*state)
        elif prediction is None:
            result['near']=baseline(base,state[0]),0.,'native'
        if prediction is not None and tick>=40:
            inputs={k:bundle[k][None] for k in course_candidate.INPUTS}
            raw,mixed=course_candidate.forecast(net,config,inputs,bundle['joint'][None])
            path=prediction.next(tick,bundle,raw[0],mixed[0])
            result['progress']=run.sim_world.follow(path),0.,'forecast'
        return result

    for first in range(horizon):
        if first%10==0:
            check()
            progress(.20*first/horizon,'근거리 비교 · 카메라와 속도 이력')
        if ((partial and ref[first,2]*c.sign>=math.radians(20.)) or
                (not partial and ref[first,6]>=-2.)):
            break
        sample(first,common,models,vision,voter,predictor if net is not None else None)
        common.step(ref[first,8],c.speed(run.START+(first+1)*run.DT))
    else:
        raise ValueError('근거리 시험 시작 지점 누락')
    if not np.allclose([*common.position,common.hd],ref[first,:3]):
        raise ValueError('같은 거리의 두 출발 상태가 다릅니다.')
    scores={}
    for j,name in enumerate(methods):
        check()
        engine=drive.fork(models)
        car=copy.deepcopy(common)
        status='시간 초과'
        trace=[]
        reasons=Counter()
        last=ref[first,6]
        for tick in range(first,end):
            if tick%10==0:
                check()
                progress(.2+.8*(j+(tick-first)/(end-first))/len(methods),NAMES[name])
            at,side=route.nearest(car.position)
            row=drive._state(tick,car,at,side,0.)
            trace.append(row)
            stop=drive._status(car,route,c,at,side,last)
            if stop:
                status=stop
                break
            last=at
            result=sample(tick,car,engine,vision if name=='aligned' else None,
                          voter if name=='aligned' else None,predictor if name=='progress' else None)
            target,amount,reason=result.get(name,(None,0.,'invalid'))
            if target is None or not math.isfinite(target) or abs(amount)>.15:
                status='예측 형식 오류'
                break
            row[8]=round(float(amount),7)
            reasons[reason]+=1
            car.step(target,c.speed(run.START+(tick+1)*run.DT))
        final=drive._result(trace,status,c.width,reasons)
        final.update(start=first,alignment=REV,sensor=sensor.EDITION)
        if name=='aligned':
            final['camera_model']=guide_inference.SHA256
        if name=='progress':
            final['predictor']=turn_progress.REV
        scores[name]=final
    validate(scores)
    progress(1.,'동일 거리 비교 완료')
    return scores


def validate(scores):
    first,second=scores['near'],scores['aligned']
    if (first['active'] or first['alignment']!=REV or second['alignment']!=REV
            or second['camera_model']!=guide_inference.SHA256):
        raise ValueError('같은 거리의 원본 또는 영상 보정 값 오류')
    if 'progress' in scores and (scores['progress']['predictor']!=turn_progress.REV or
                                 scores['progress']['alignment']!=REV):
        raise ValueError('가감속 보완 예측 버전 불일치')
    if not second['active'] and first['track']!=second['track']:
        raise ValueError('보정이 없는데 근거리 궤적이 달라졌습니다.')
    for a,b in zip(first['track'],second['track']):
        if a[:8]!=b[:8] or a[9]!=b[9] or a[8]:
            raise ValueError('영상 보정이 발생하기 전에 두 궤적이 달라졌습니다.')
        if b[8]:
            return
    if second['active']:
        raise ValueError('근거리 보정 시작 시점을 찾을 수 없습니다.')
