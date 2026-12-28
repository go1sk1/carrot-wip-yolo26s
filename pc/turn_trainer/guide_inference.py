"""Secondary camera model for the procedural PC simulator only.

The two camera intrinsics below are those of the synthetic renderer. This file
has no real-device interface and its input calibration is not that of a C3X.
"""
from __future__ import annotations
from collections import deque
import math
from pathlib import Path

import numpy as np
import course_run as run
import course_drive as drive
import guide_vision as v
import simulation_link as link

# Trust only the model evaluated with this PC build. No path is taken from a job.
FILE='guide.onnx'
SHA256='61fc3927a65f60b3ee9fb489d72b01260e443146085f402e5e61950e7d588654'
BYTES=1353805
NAMES={'sight':'영상 도로 추정','guided':'콤마 + 영상 제한 보정'}
PALETTE='sight-1'


def asset():
    return link.plain(Path(__file__).resolve().parent/'simulation_assets'/FILE)


class Visual:
    def __init__(self,path):
        import onnxruntime as ort
        if (link.plain(path).stat().st_size!=BYTES or link.sha(path)!=SHA256):
            raise ValueError('가상 카메라 실험 모델 해시가 다릅니다.')
        cfg=ort.SessionOptions()
        cfg.intra_op_num_threads=1
        cfg.add_session_config_entry('session.intra_op.allow_spinning','0')
        self.model=ort.InferenceSession(path.read_bytes(),sess_options=cfg,providers=['CPUExecutionProvider'])
        if ([n.name for n in self.model.get_inputs()]!=['birds_eye','motion']
                or [n.name for n in self.model.get_outputs()]!=['geometry']):
            raise ValueError('가상 영상 추정 모델 형식 오류')

    def infer(self,view,state):
        if (view.shape!=(2,v.GRID,v.GRID) or view.dtype!=np.uint8 or state.shape!=(v.SENSORS,)
                or state.dtype!=np.float32 or not np.isfinite(state).all()):
            raise ValueError('가상 영상과 현재 운동 신호를 확인하세요.')
        out=self.model.run(['geometry'],dict(birds_eye=v.scale(view)[None],motion=state[None]))[0][0]
        if out.shape!=(6,len(v.STATIONS)) or not np.isfinite(out).all():
            raise ValueError('가상 영상 추정 누락')
        return out.astype(float)


def markings(view,pos,z):
    """Find thin, bright features near the predicted boundaries on the local plane.

    This tests synthetic paint contrast directly. No map labels enter the decision.
    A brightness response is not evidence of a safe lane on a real road.
    """
    road=view[1].astype(float)
    bright=(road>=np.median(road[5:45,24:56])+31.) & (road>83.)
    high=road-view[0].astype(float)
    bright&=(high>18.)
    # Reject broad, contiguous painted stripes such as a zebra crossing.
    bright&=~(np.roll(bright,3,axis=1)&np.roll(bright,-3,axis=1))
    idx=np.where((pos[:,0]>2.)&(pos[:,0]<14.))[0]
    if not len(idx):
        return 0
    found=[]
    angles=np.arctan2(z[2,idx],1.+z[3,idx])
    for side in (-1.,1.):
        x=pos[idx,0]-side*1.75*np.sin(angles)
        y=pos[idx,1]+side*1.75*np.cos(angles)
        i=np.floor((x-1.5)/v.STEP).astype(int)
        j=np.floor(y/v.STEP+v.GRID/2).astype(int)
        ix=i[:,None,None]+np.arange(-2,3)[None,:,None]
        jx=j[:,None,None]+np.arange(-2,3)[None,None,:]
        valid=(ix>=0)&(ix<v.GRID)&(jx>=0)&(jx<v.GRID)
        raw=bright[np.clip(ix,0,v.GRID-1),np.clip(jx,0,v.GRID-1)]
        locations=idx[((raw&valid).sum((1,2))>=2)]
        found.append(bool(len(locations)>=2 and v.STATIONS[locations[-1]]-v.STATIONS[locations[0]]>=1.45))
    return sum(found)


def interp(points,s):
    return np.array([np.interp(s,v.STATIONS,p) for p in points.T])


def following(points,s):
    x,y=interp(points,s)
    if not np.isfinite([x,y]).all() or x<.4:
        return None
    return math.degrees(math.atan2(-2.*run.BASE*y,x*x+y*y+2*run.REAR*x))


def transport(points,speed,yaw):
    # Re-express the previous observation in the current vehicle frame.
    d=speed*run.DT
    turn=yaw*run.DT
    x=d*math.cos(.5*turn)+run.REAR*(math.cos(turn)-1.)
    y=-d*math.sin(.5*turn)-run.REAR*math.sin(turn)
    co,si=math.cos(turn),math.sin(turn)
    return (interp(points,v.STATIONS+d).T-[x,y])@np.array([[co,si],[-si,co]])


class Perception:
    def __init__(self,model,pitch,height=1.75):
        self.height=height
        self.model,self.pitch=model,pitch
        self.motion=deque(maxlen=11)
        self.points=None
        self.last=None

    def step(self,tick,normal,wide,speed,yaw,hand,indicator):
        if self.last is not None and tick!=self.last+1:
            self.motion.clear()
            self.points=None
        self.last=tick
        self.motion.append((yaw,hand))
        state=v.causal(speed,yaw,hand,indicator,*self.motion[0])
        view=v.project(normal,wide,self.pitch,self.height)
        z=self.model.infer(view,state)
        current=v.unpack(z)
        seen=markings(view,current,z)
        age=0 if self.points is None else .48
        if age:
            transported=transport(self.points,speed,yaw)
            self.points=current+age*np.clip(transported-current,-1.,1.)
        else:
            self.points=current
        return dict(points=self.points.copy(),seen=seen,
                    visible=1./(1.+np.exp(-np.clip(z[4],-30.,30.))),
                    risk=np.logaddexp(0.,z[5])*v.SIGMA)


class LensProposal:
    """A separate early-turn hypothesis for the virtual camera comparison only.

    Keep the entire Comma trajectory except for the same small, tapered copy
    displacement used by the older observer. No corrections without evidence.
    """
    def __init__(self):
        self.key=None
        self.last=-1
        self.frames=0

    def hold(self,path,reason):
        self.frames=0
        self.key=None
        return path.copy(),0.,reason

    def step(self,tick,speed,yaw,hand,indicator,base,camera):
        obs=run.observer
        side=-indicator
        if (not obs.eligible(speed,side) or camera is None or not camera.get('seen')
                or not np.isfinite([yaw,hand]).all() or indicator*yaw<-.035 or indicator*hand< -14.):
            return self.hold(base,'evidence')
        dist=min(12.,1.7*speed)
        if dist<4.5 or obs.geometry(base,dist) is None:
            return self.hold(base,'reference')
        target=interp(camera['points'],dist)
        origin,normal=obs.geometry(base,dist)
        # Use arc length in both polylines. Do not compare different speeds.
        pts=np.vstack(([0.,0.],camera['points']))
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
        if arc[-1]<dist or not np.all(np.diff(arc)>.02):
            return self.hold(base,'distance')
        aim=np.array([np.interp(dist,arc,a) for a in pts.T])
        offset=float(side*((aim-origin)@normal))
        k=(v.STATIONS>=2.6)&(v.STATIONS<=dist+.8)
        paint=float(camera['visible'][k].mean())
        risk=float(np.interp(dist,v.STATIONS,camera['risk']))
        if (not math.isfinite(offset+paint+risk) or paint<.58 or not 0<=risk<=.65
                or side*target[1]<.16 or (offset<0 and side*origin[1]<.3)):
            return self.hold(base,'geometry')
        margin=.09+min(.42,1.5*risk)
        if abs(offset)<=margin:
            return self.hold(base,'small')
        code=1 if offset>0 else -1
        if self.key!=(side,code) or tick!=self.last+1:
            self.frames=0
        self.last=tick
        self.key=side,code
        self.frames+=1
        if self.frames<3:
            return base.copy(),0.,'waiting'
        # Same cosine taper and 15 cm ceiling, with an uncertainty margin.
        shift=code*min(obs.MAX_SHIFT_M,.25*(abs(offset)-margin))
        length=np.linalg.norm(np.diff(np.vstack(([0.,0.],base)),axis=0),axis=1).cumsum()
        scale=.5-.5*np.cos(np.pi*np.clip(length/dist,0.,2.))
        return base+np.outer(scale,normal*side*shift),float(shift),'camera'


def evaluate(c,visual,*,partial=False,models=None,mode='sight',lead=.81,
             minimum=3.8,check=lambda:None,progress=lambda f:None,trace=False):
    """Feedback trial on rendered images. Sight is the perception-only control.

    Guided samples the native network at the exact same exposure. External
    code receives only the measured comparison track and aggregate counts.
    """
    if mode not in NAMES or (mode=='guided' and models is None):
        raise ValueError('가상 영상 비교 설정을 확인하세요.')
    if mode=='guided':
        models.comma.reset()
    from collections import Counter
    route,reference=run.reference(c)
    cam=run.Cameras(route)
    car=run.Bicycle(c)
    perceive=Perception(visual,c.tilt)
    limited=LensProposal()
    count=Counter()
    horizon=run.scan_time(c)
    end=horizon+3*run.FPS
    start=None
    status='시간 초과'
    last=reference[0,6]
    score=[]
    seen=0
    log=[]
    for tick in range(end):
        if tick%10==0:
            check()
            progress(tick/end)
        time=run.START+tick*run.DT
        station,deviation=route.nearest(car.position)
        if start is None:
            if ((not partial and station>=-2.) or
                    (partial and car.hd*c.sign>=math.radians(20.))):
                start=tick
                if start>=horizon or not np.allclose([*car.position,car.hd],reference[tick,:3]):
                    raise ValueError('가상 카메라 진입점 오류')
            elif tick>=horizon:
                raise ValueError('해당 조건의 공통 진입 경로를 만들 수 없습니다.')
        if start is not None:
            row=drive._state(tick,car,station,deviation,0.)
            score.append(row)
            stop=drive._status(car,route,c,station,deviation,last)
            if stop:
                status=stop
                break
        last=station
        # No use of station, lateral error, route or future measurements for
        # perception or decisions after the common approach ends.
        normal=cam.view(car.position,car.hd,False)
        wide=cam.view(car.position,car.hd,True)
        signal=c.indicator(time)
        hand=car.steer*run.RATIO
        picture=perceive.step(tick,normal,wide,car.v,car.yaw,hand,signal)
        if mode=='guided':
            native,_=models.comma.run(normal,wide,signal)
            detached,amount,reason=limited.step(tick,car.v,car.yaw,hand,signal,native,picture)
        if start is None:
            target=reference[tick,8]
        else:
            seen+=int(bool(picture['seen']))
            if mode=='sight':
                target=following(picture['points'],min(16.,max(minimum,lead*car.v)))
            else:
                target=run.sim_world.follow(detached)
                row[8]=round(float(amount),7)
                count[reason]+=1
            if target is None or not math.isfinite(target):
                status='예측 형식 오류'
                break
            if trace:
                log.append([tick,station,deviation,car.steer,target,picture['seen'],
                            float(picture['risk'][5]),float(picture['visible'][5])])
        car.step(target,c.speed(time+run.DT))
    if not score:
        raise ValueError('유효한 모의 주행 자료가 없습니다.')
    summary=drive._result(score,status,c.width,count)
    summary.update(seen=seen,start=start,camera_model=SHA256,engine=PALETTE)
    if trace:
        summary.update(trace=log)
    progress(1.)
    return summary
