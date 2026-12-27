"""Causal trajectory readout for recorded driving. No vehicle or simulator API.

Learn heading and distance per half-second segment. An optional second readout
can use a synchronized, already published modelV2 trajectory at decision time.
All training inputs from the parent model are out-of-drive predictions.
"""
from __future__ import annotations

import numpy as np

from trajectory import TIMES, LEVER
import turn_scene

# A fixed proposal model is re-fitted in each training split. No turn or drive
# identifier, target speed, route geometry or future measurement enters inference.
PROPOSAL = dict(size=24,steps=80,vision=.008)
SHAPES = {'heading':(6,9),'speed':(6,8),'joint_heading':(6,13),
          'joint_speed':(6,11),'support':(1,)}
MID = TIMES[None,:]-.25


def validate(net):
    if (set(net)!=set(SHAPES) or any(net[k].shape!=s or net[k].dtype!=np.float32 or
            not np.isfinite(net[k]).all() for k,s in SHAPES.items())
            or any(np.max(abs(net[k]))>8. for k in net if k!='support')
            or not 0<=net['support'][0]<=1 or net['support'][0] not in (0,1)):
        raise ValueError('실주행 경로 가중치 형식 오류')
    return net


def paired(positions, exposure, model_exposure, published, decision, matched):
    """Drop invalid, late or ambiguous comparisons. Frame IDs must match upstream.

    Exposure times are sensor timestamps in ns, publication and decision are
    monotonic times in the same boot. No interpolation from a later camera pair.
    """
    n = len(positions)
    p = np.asarray(positions,dtype=float)
    if p.shape!=(n,6,2) or np.shape(matched)!=(n,):
        raise ValueError('동일 프레임 비교 형식 오류')
    times = [np.asarray(a) for a in (exposure,model_exposure,published,decision)]
    if any(a.shape!=(n,) or a.dtype.kind!='i' for a in times):
        raise ValueError('카메라와 모델의 원본 시각이 필요합니다.')
    camera,model,pub,now = times
    valid = (np.asarray(matched,dtype=bool) & (camera>0) & (model>0)
             & (np.abs(model-camera)<=20_000_000) & (pub>=np.maximum(camera,model))
             & (now>=pub) & (now-np.minimum(camera,model)<=200_000_000)
             & np.isfinite(p).all(axis=(1,2)) & (np.max(abs(p),axis=(1,2))<200.))
    return np.where(valid[:,None,None],p,np.nan)


def segments(path, side):
    delta = np.diff(path,axis=1,prepend=np.zeros_like(path[:,:1]))
    return np.arctan2(side*delta[:,:,1],delta[:,:,0]),2.*np.linalg.norm(delta,axis=2)


def integrate(heading, speed, side):
    ds = np.maximum(speed,0.)*.5
    return np.stack((np.cos(heading)*ds,np.sin(heading)*ds*side),axis=2).cumsum(1)


def _columns(*arrays):
    return np.stack(np.broadcast_arrays(*arrays),axis=2)


def _basis(f,original,paired_path=None):
    x = np.asarray(f['x'],float)
    a,b,_,kn,kf,quality,_,_ = (v[:,None] for v in turn_scene.validate(f['scene'],len(x)).T)
    progress,_,_,left,right = (v[:,None] for v in f['turn_context'].T)
    v,rate,wheel,lamp = (v[:,None] for v in x[:,8:12].T)
    v = np.maximum(v,1.)
    side = np.sign(rate+wheel*v/2800.+.06*lamp-.4*np.clip(progress,-.1,.1))
    side = np.where(side==0.,1.,side)
    yaw,hand,signal,phase = rate*side,wheel*side,lamp*side,-progress*side
    recent = np.where(side>0,right,left)
    intent = np.maximum(recent,.55*np.clip((abs(hand)-30.)/80.,0.,1.))
    prev_yaw,prev_hand = x[:,1:2]*side,x[:,2:3]*side
    trend = np.clip(.33*(yaw-prev_yaw)+.67*v*(hand-prev_hand)/2600.,-.19,.19)
    acc = np.clip(.5*a+.25*b+.5*(v-x[:,0:1]),-3.,3.)
    entry,exit_ = np.clip((.3-phase)*3.,0.,1.),np.clip((phase-.7)*1.75,0.,1.)
    fast = np.clip((v-6.)/6.,0.,1.)
    quality = np.minimum(1.,quality*2.5)
    h,speed = segments(original,side)
    t = MID
    warm = np.clip(t-.15,0.,1.)

    # Finite-horizon physical hypotheses. Both continued turning and release
    # are available to the regression. None is a terminal-heading constraint.
    avg = (v+np.clip(v+np.minimum(t,1.65)*acc,.6,35.))*.5
    drift = np.arctan(LEVER*yaw/v)
    steady = drift+yaw*t
    change = np.maximum(-.9*yaw,trend*np.minimum(t/.65,1.))
    change *= np.where(change>0,1.05,.75)
    motion = drift+yaw*avg/v*t+change*(t+.85/v)*np.minimum(1.,avg/v)
    lead = np.clip((8.-v)/4.,0.,1.)*entry*signal
    onset = (np.clip(yaw,.33,.44)-np.maximum(yaw+trend,0.))*np.maximum(t-.35,0.)
    wind = motion+lead*onset
    release = wind-.1*np.logaddexp(0.,(wind-np.maximum(0.,1.54-phase))/.1)
    bend = np.clip(intent*release+(1.-intent)*motion-h,-.6,.6)
    road_rate = -(.6*kn+.4*kf)*side*v
    road = steady+quality*np.clip(road_rate-yaw,-.24,.24)*(t+.5/v)
    near = motion-h
    ahead = road-h
    za = _columns(bend,ahead*quality,ahead*(1.-intent),bend*entry,bend*exit_,near*.3,
                  road-steady,.1*entry*intent,.1*exit_)
    # Shrink toward short-term measured motion, then the visual/phase cues.
    angle = h+.6*((.52+.06*intent)*warm*bend+.5*(1.-warm)*near+.12*(1.-intent)*quality*ahead)
    dv = v+acc*np.minimum(t,1.5)-speed
    trend_v = v+acc*t-speed
    recover = v+acc*np.minimum(t,.85)+np.maximum(t-.85,0.)*(.37+.4*exit_)-speed
    zv = _columns(dv,trend_v,recover,np.maximum(a,0)*t,entry*acc,exit_*acc,
                  (.55*exit_+.15*intent-.35*fast)*np.maximum(t-.45,0.),np.clip((5.-v)*.3,-.65,.9)*t)
    velocity = speed+.6*dv*(1.-warm)+(.15*dv+.1*trend_v)*warm
    if paired_path is not None:
        ch,cs = segments(paired_path,side)
        dh = np.clip(ch-angle,-.45,.45)
        ds = np.clip(cs-velocity,-2.5,2.5)
        za = np.dstack((za,_columns(dh,dh*quality,dh*fast,dh*intent)))
        zv = np.dstack((zv,_columns(ds,ds*quality,ds*fast)))
        angle += dh*(.43+.22*fast)*(.1+.9*warm)
        velocity += ds*(.15+.85*warm)*.15
    return side,za,zv,angle,velocity


def _fit(z,residual,ids,scale,penalty):
    """Equal turn weight, robust ridge with a separate loss scale at each horizon."""
    _,idx,n = np.unique(ids,return_inverse=True,return_counts=True)
    mass = 1./(len(n)*n[idx])
    params = []
    for i in range(6):
        x = z[:,i]/scale
        y = residual[:,i]/scale
        w = mass
        for _ in range(3):
            co = np.linalg.solve((x.T*w)@x+penalty*np.eye(x.shape[1]),x.T@(w*y))
            w = mass/np.sqrt(1.+((y-x@co)/(.13+.14*i))**2)
        params.append(co)
    return np.asarray(params,dtype=np.float32)


def fit(data,proposal):
    n = len(data['id'])
    if (proposal.shape!=(n,6,2) or not np.isfinite(proposal).all()
            or not np.isfinite(data['y']).all() or len(np.unique(data['route']))<2):
        raise ValueError('실주행 분리 학습 입력을 확인하세요.')
    result = {k:np.zeros(s,np.float32) for k,s in SHAPES.items()}
    for joint in (False,True):
        sel = np.ones(n,bool)
        if joint:
            if 'paired' not in data:
                continue
            sel = np.isfinite(data['paired']).all(axis=(1,2))
            if len(np.unique(data['route'][sel]))<2:
                continue
            result['support'][0] = 1.
        batch = {k:data[k][sel] for k in ('x','turn_context','scene')}
        side,za,zv,angle,velocity = _basis(batch,proposal[sel],data['paired'][sel] if joint else None)
        actual,speed = segments(data['y'][sel],side)
        prefix = 'joint_' if joint else ''
        result[prefix+'heading'] = _fit(za,actual-angle,data['id'][sel],.13,6.)
        result[prefix+'speed'] = _fit(zv,speed-velocity,data['id'][sel],1.,8.)
    return validate(result)


def train(data,check=lambda:None,config=PROPOSAL):
    import turn_models as tm
    held = tm.groups(data['route'])
    if not held:
        raise ValueError('서로 다른 수동 주행이 두 개 이상 필요합니다.')
    proposal = np.full_like(data['y'],np.nan)
    for mask in held:
        check()
        model = tm.fit_fusion(data,~mask,config,check)[tm.FUSION]
        proposal[mask] = tm.predict(tm.FUSION,model,tm.inputs(data,mask))[0]
    return fit(data,proposal)


def predict(net,features,original):
    """Return six positions only. No vehicle steering, speed or actuator request."""
    def read(f,path,other):
        key = '' if other is None else 'joint_'
        side,za,zv,angle,speed = _basis(f,path,other)
        angle += (za*net[key+'heading']).sum(2)
        speed += (zv*net[key+'speed']).sum(2)
        return integrate(angle,speed,side)
    pair = features.get('paired')
    if pair is None or not net['support'][0]:
        return read(features,original,None)
    if pair.shape!=original.shape:
        raise ValueError('동일 시점의 콤마 경로 여섯 점이 필요합니다.')
    mask = np.isfinite(pair).all(axis=(1,2))
    if mask.all():
        return read(features,original,pair)
    out = read(features,original,None)
    if mask.any():
        batch = {k:features[k][mask] for k in ('x','turn_context','scene')}
        out[mask] = read(batch,original[mask],pair[mask])
    return out
