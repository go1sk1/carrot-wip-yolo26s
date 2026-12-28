"""Offline six-point forecast with feedback from the last two seconds.

Inputs are completed camera-time forecasts and synchronized vehicle signals.
Never pass a driver label, an assisted/manual flag, a vote or a command here.
The PC report keeps the preceding forecast and the reference observer intact.
"""
from __future__ import annotations

import numpy as np

import course_candidate as model

REV='trace-1'
NAME='직전 예측 오차 반영'
# This is a bound on the change to a forecast, not a shadow-path allowance.
LIMIT_M=.30


def _unit(v):
    return np.clip(v,0.,1.)


def _history(times,group,speed,yaw,h,hc,s,sc):
    """Compare completed segments with motion measured since each exposure.

    For an exposure roughly j half-seconds old, use the midpoint of segment j.
    Its measurement must already exist. Each 0.5 s of history counts once,
    regardless of the sampling rate. Never interpolate through a gap.
    """
    n=len(times)
    result=np.zeros((n,4,5))
    ix=np.lexsort((times,group))
    dt=np.diff(times[ix])
    keep=(group[ix[:-1]]==group[ix[1:]])&(dt>10_000_000)&(dt<=350_000_000)
    measured=np.hypot(speed,1.71*yaw)
    bearing=np.arctan2(1.71*yaw,speed)
    for block in np.split(ix,np.flatnonzero(~keep)+1):
        if len(block)<2:
            continue
        ns=times[block]-times[block[0]]
        sec=ns/1.e9
        rate=yaw[block]
        angle=np.r_[0.,np.cumsum(.5*(rate[:-1]+rate[1:])*np.diff(sec))]
        for j in range(4):
            wanted=ns-(j+1)*500_000_000
            right=np.searchsorted(ns,wanted)
            left=np.maximum(0,right-1)
            old=np.where(abs(ns[right]-wanted)<=abs(ns[left]-wanted),right,left)
            selected=abs(ns[old]-wanted)<=150_000_000
            if not selected.any():
                continue
            now=block[selected]
            prev=old[selected]
            at=block[prev]
            # The latest midpoint precedes now by at least 100 ms.
            t=sec[prev]+.5*j+.25
            theta=np.interp(t,sec,angle+bearing[block])-angle[prev]
            v=np.interp(t,sec,measured[block])
            lab=abs(model.angle(theta-h[at,j]))*v
            car=abs(model.angle(theta-hc[at,j]))*v
            result[now,j]=np.column_stack([lab,car,v-s[at,j],abs(v-sc[at,j]),np.ones(len(now))])
    return result


def _estimate(x,scene,clock,stream,native,prior):
    h,s=model.segments(prior,1.)
    hc,sc=model.segments(native,1.)
    observed=_history(clock,stream,x[:,8],x[:,9],h,hc,s,sc)
    count=observed[:,:,4].sum(1,keepdims=True)
    seen=_unit(.5*count)
    def average(index):
        return observed[:,:,index].sum(1,keepdims=True)/np.maximum(count,1.)
    # Trust a change of direction more when the recent native velocity vector
    # tracked the car more closely. Ignore a constant initial heading bias.
    confidence=_unit((average(0)-average(1)+.03)/.2)*_unit((.9-average(3))/.6)
    delta=model.angle(hc-h)
    turn=model.angle(delta-delta[:,:1])
    influence=seen*confidence*_unit((.32-abs(delta))/.2)
    heading=h+.6*turn*influence*np.minimum(model.T/1.5,1.)
    # Only propagate a small recent speed residual, fading through strong
    # acceleration, abrupt changes in acceleration and tighter bends.
    memory=np.power(.2,np.arange(4))
    residual=(observed[:,:,2]@memory)[:,None]/np.maximum(1.e-6,(observed[:,:,4]@memory)[:,None])
    recent=x[:,8:9]-x[:,:1]
    acc=np.clip(.35*scene[:,:1]+.25*scene[:,1:2]+.8*recent,-4.,4.)
    steady=_unit((1.5-abs(acc))/.8)*_unit(1.-abs(acc-2.*recent)/2.)
    offset=seen*steady*_unit((.85-abs(h[:,-1:]))/.55)*np.clip(1.05*residual,-LIMIT_M,LIMIT_M)
    tangent=np.stack([np.cos(heading),np.sin(heading)],axis=2)
    path=model.integrate(heading,s,1.)+tangent*(offset*model.T/3.)[:,:,None]
    diff=path-prior
    peak=np.linalg.norm(diff,axis=2).max(axis=1)
    scaled=prior+diff*np.minimum(1.,LIMIT_M/np.maximum(1.e-6,peak))[:,None,None]
    step=np.diff(scaled,axis=1,prepend=np.zeros_like(scaled[:,:1]))
    reliable=(count[:,0]>0)&(np.linalg.norm(step,axis=2)>.02).all(1)
    return np.where(reliable[:,None,None],scaled,prior)


def predict(x,scene,clock,stream,native,prior):
    """Forecast in original input order. Invalid data breaks history."""
    n=len(x)
    x,scene,native,prior=[np.asarray(q,dtype=float) for q in (x,scene,native,prior)]
    clock,stream=np.asarray(clock),np.asarray(stream)
    if (x.shape!=(n,408) or scene.shape!=(n,8) or clock.shape!=(n,) or stream.shape!=(n,)
            or not np.issubdtype(clock.dtype,np.integer)
            or native.shape!=(n,6,2) or prior.shape!=(n,6,2)):
        raise ValueError('직전 예측 비교의 시각이나 경로가 맞지 않습니다.')
    clock=clock.astype(np.int64)
    valid=((clock>0)&(x[:,8]>=1.)&(x[:,8]<=40.)&(abs(x[:,9])<=2.)&(abs(x[:,10])<760.)
           &np.isfinite(x).all(1)&np.isfinite(scene).all(1))
    for q in (native,prior):
        step=np.diff(q,axis=1,prepend=np.zeros_like(q[:,:1]))
        length=np.linalg.norm(step,axis=2)
        valid&=np.isfinite(q).all((1,2))&(length>.02).all(1)&(length<=16.01).all(1)
    result=prior.copy()
    if not valid.any():
        return result
    # Number runs before filtering so a rejected exposure cannot join two runs.
    ix=np.lexsort((clock,stream))
    split=np.zeros(n,dtype=int)
    split[ix]=np.cumsum(np.r_[True,stream[ix[:-1]]!=stream[ix[1:]]]|~valid[ix])
    result[valid]=_estimate(x[valid],scene[valid],clock[valid],split[valid],native[valid],prior[valid])
    return result
