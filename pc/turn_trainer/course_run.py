"""Offline multi-course comparison using Turn Lab and MetaDrive's published model adapters."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import os
import sys
import time
import math
import tempfile

import numpy as np
from PIL import Image

if not getattr(sys,'frozen',False):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'turn_sim'))
import sim_models as sm
import sim_world
import turn_observer_130 as observer  # Fixed v1.3.0 comparator
import turn_models as tm
from turn_courses import Bicycle, Route, Cameras, Course, courses, BASE, REAR, RATIO, SIZE, FPS, DT
from simulation_link import plain, sha

# Bump whenever a course, sensor, reference driver or frame convention changes.
ENGINE='world-1'
V5='실주행 재학습'
COMMA='콤마'
ACTIVE='기존 가상 보정'
NEW='개선 후보'
START=-5.


def model_for(session,sim):
    candidates=sm.choices(session.folder)
    path=candidates[0]
    if (path.key!='path' or path.digest!=session.motion or path.parent_sha256!=session.parent
            or path.format!=5):
        raise ValueError('기준 회차의 v5 경로 재학습 모델이 필요합니다.')
    return path,plain(sim/'models'/sm.ONNX)


class CpuModel(sm.Comma):
    """Same verified graph and feature packing. Do not spin worker threads between frames."""
    def __init__(self,model,threads=2):
        import onnxruntime as ort
        payload=model.read_bytes()
        if len(payload)!=60792584 or hashlib.sha256(payload).hexdigest()!=sm.COMMA_SHA:
            raise ValueError('내장 비교용 콤마 가중치를 확인하세요.')
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=threads
        opts.add_session_config_entry('session.intra_op.allow_spinning','0')
        self.session=ort.InferenceSession(payload,sess_options=opts,providers=['CPUExecutionProvider'])
        self.cameras=[sm.Projection(*SIZE,b) for b in (False,True)]
        self.reset()


class Models:
    def __init__(self,session,sim,threads=2):
        model,graph=model_for(session,sim)
        self.digest=model.digest
        self.ai=sm.Learned(model)
        self.comma=CpuModel(graph,threads)
        self.reset()

    def reset(self):
        self.ai.reset()
        self.comma.reset()
        self.vote=observer.Observer()
        self.last_vote=None

    def step(self,tick,normal,wide,v,yaw,steer,lamp):
        # No course parameters, reference location, ideal path or end time.
        comma,scene=self.comma.run(normal,wide,lamp)
        path,_=self.ai.run(tick,wide,v,yaw,steer,lamp,scene)
        if path is None:
            return
        features=self.ai.last_features
        joint=tm.predict(self.ai.name,self.ai.net,dict(features,paired=comma[None]))[0][0]
        x,ctx,scene=[features[k][0] for k in ('x','turn_context','scene')]
        stamp=(tick+1)*50_000_000
        pub=stamp+30_000_000
        vote=self.vote.observe(stamp,stamp,pub,pub,x,ctx,comma,path,joint,matched=True)
        self.last_vote=vote
        shadow,amount=observer.shadow_path(comma,vote,int(x[11]))
        return dict(x=x,turn_context=ctx,scene=scene,comma=comma,motion=path,joint=joint,
                    shadow=shadow,amount=amount,vote=vote['proposal'])


def scan_time(c):
    return round((-START+c.duration+2.)*FPS)+1


def reference(c):
    route=Route(c)
    car=Bicycle(c)
    states=[]
    for i in range(scan_time(c)+3*FPS):
        t=START+i*DT
        p=car.position
        s,d=route.nearest(p)
        target=route.guide(p,car.hd,car.v)
        states.append([*p,car.hd,car.v,car.yaw,car.steer,s,d,target,float(car.saturated)])
        car.step(target,c.speed(t+DT))
    return route,np.array(states)


def labels(states,ticks):
    pos=states[ticks,:2]
    hd=states[ticks,2]
    delta=states[ticks[:,None]+np.arange(10,61,10),:2]-pos[:,None]
    c,s=np.cos(hd)[:,None],np.sin(hd)[:,None]
    x,y=delta[:,:,0],delta[:,:,1]
    ref=np.stack([x*c+y*s,x*s-y*c],axis=2)
    hand=states[ticks[:,None]+np.arange(10,61,10),5]*RATIO
    return ref,hand


def master_key(c,model):
    return dict(engine=ENGINE,comma=sm.COMMA_SHA,model=model,case=c.info(),fps=FPS)


def record(c,models,check=lambda:None,progress=lambda x:None,preview=None):
    route,states=reference(c)
    cam=Cameras(route)
    models.reset()
    values=[]
    n=scan_time(c)
    for i in range(n):
        if i%10==0:
            check()
            progress(i/n)
        x,y,hd,v,yaw,steer=states[i,:6]
        wide=cam.view((x,y),hd,True)
        road=cam.view((x,y),hd,False)
        signal=c.indicator(START+i*DT)
        sample=models.step(i,road,wide,v,yaw,steer*RATIO,signal)
        if sample is None or i<40:
            continue
        if preview and i%5==0:
            preview(i,wide)
        values.append(dict(tick=i,**sample))
    result={key:np.asarray([v[key] for v in values]) for key in values[0]}
    result.update(states=states,min_radius=np.array(route.min_radius))
    result['y'],result['wheel_deg']=labels(states,result['tick'])
    if any(not np.isfinite(a).all() for a in result.values()):
        raise ValueError('가상 주행 자료 누락')
    return result


def cache_file(root,c):
    return plain(root/(c.name+'.npz'))


def encode_key(c,model):
    return json.dumps(master_key(c,model),sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()


def save_case(root,c,model,values):
    root=plain(root)
    root.mkdir(parents=True,exist_ok=True)
    file=cache_file(root,c)
    key=np.frombuffer(encode_key(c,model),np.uint8)
    with tempfile.TemporaryDirectory(prefix='.run-',dir=root) as tmp:
        p=Path(tmp)/file.name
        np.savez_compressed(p,meta=key,**values)
        verify_case(p,c,model)
        # Content is only published after round-trip validation.
        os.replace(p,file)
    return file


def verify_case(file,c,model):
    with np.load(plain(file),allow_pickle=False) as z:
        if z['meta'].tobytes()!=encode_key(c,model):
            raise ValueError('코스 또는 모델이 다른 결과입니다.')
        result={k:z[k] for k in z.files if k!='meta'}
    n=scan_time(c)-40
    for k,shape in [('tick',(n,)),('x',(n,408)),('scene',(n,8)),('turn_context',(n,5)),
                    ('states',(scan_time(c)+60,10)),('wheel_deg',(n,6)),('vote',(n,)),('amount',(n,))]:
        if result[k].shape!=shape:
            raise ValueError('모의 프레임 수 불일치')
    if (not all(result[k].shape==(n,6,2) for k in ('comma','motion','joint','shadow','y'))
            or not np.array_equal(result['tick'],np.arange(40,scan_time(c)))
            or not all(np.isfinite(v).all() for v in result.values())):
        raise ValueError('모의 예측 경로 누락')
    actual,wheel=labels(result['states'],result['tick'])
    if not np.allclose(actual,result['y']) or not np.allclose(wheel,result['wheel_deg']):
        raise ValueError('기준 차량 위치와 정답 경로가 일치하지 않습니다.')
    return result


def reference_metrics(c,data):
    d=data['states']
    t=data['tick']
    scope=(d[t,6]>=-2.) & (d[t,6]<=c.length+2.)
    if not scope.any():
        scope=np.ones(len(t),bool)
    out=dict(case=c.name,side=c.side,kph=c.kph,radius=c.radius,angle=c.angle,
             min_radius=float(data['min_radius']),frames=len(t),maximum=round(float(abs(d[:,7]).max()),4),
             outside=float(np.count_nonzero(abs(d[:,7])>c.width/2)*DT),
             saturated=int(d[:,9].sum()),hypotheses=int(np.count_nonzero(data['amount'])))
    out['valid']=bool(not out['outside'] and not out['saturated']
                      and d[-1,6]>=c.length+5. and abs(d[-1,2]-math.radians(c.angle)*c.sign)<math.radians(15))
    out['motion_kph']=round(float(np.median(np.linalg.norm(data['comma'][scope,1],axis=1))*3.6),2)
    for name in ('comma','motion','joint','shadow'):
        norm=np.linalg.norm(data[name]-data['y'],axis=2)
        out[name]=[round(float(v),5) for v in norm[scope].mean(axis=0)[1::2]]
    return out
