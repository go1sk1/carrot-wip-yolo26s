"""A six-point trajectory estimate for PC diagnostics only.

Compare the change of direction, discount a Comma speed mismatch and treat
acceleration after a recent turn separately from a launch. No commands, no
changes to either observer and no knowledge of the next steering angle.
"""
from __future__ import annotations

import numpy as np

import course_candidate as model

REV='progress-1'
NAME='가감속·복귀 보완 예측'


def unit(value):
    return np.clip(value,0.,1.)


def memory(stream,times,x,valid):
    """Retain decaying evidence of a turn while motion is continuous."""
    history=np.zeros((len(x),1))
    prev=None
    for i in np.lexsort((times,stream)):
        if not valid[i]:
            prev=None
            continue
        yaw,steer=x[i,9:11]
        active=abs(steer)>45. and abs(yaw)>.13 and steer*yaw>0.
        score=float(active)
        if prev is not None and stream[i]==stream[prev]:
            delta=(int(times[i])-int(times[prev]))/1.e9
            if .01<=delta<=.35:
                score=max(score,history[prev,0]-.16*delta)
        history[i,0]=score
        prev=i
    return history


def _estimate(x,scene,native,raw,release,recent,history):
    h,s=model.segments(release,1.)
    hc,sc=model.segments(native,1.)
    _,sr=model.segments(raw,1.)
    t=model.T
    v=x[:,8:9]
    yaw=x[:,9:10]
    hand=x[:,10:11]
    wheel=hand-x[:,6:7]
    acc=np.clip(.35*scene[:,:1]+.25*scene[:,1:2]+.8*(v-x[:,:1]),-4.,4.)
    velocity=np.hypot(v,1.71*yaw)
    near=np.maximum(velocity+acc*.25,.3)
    straight=unit((.12-abs(yaw))/.09)*unit((50.-abs(hand))/30.)
    coast=velocity+np.maximum(acc,-2.5)*np.minimum(t,2.)
    target=.45*sr+.30*coast+.25*(near+sc-sc[:,:1])
    target+=.50*unit((acc-.55)/.75)*(coast-target)
    # A car pulling away from a stop has no observed preceding bend.
    held=np.maximum(history,recent)
    moving=unit((v-2.5)/3.)*unit(1.-unit((acc-.4)/.7)*(1.-held))
    strength=np.maximum(unit((acc-.95)/.40),unit(-acc/.9))
    progress=s+.65*straight*np.maximum(recent,moving)*np.clip(target-s,-1.8,1.8)*strength
    progress=np.clip(progress,.10,32.)
    turn=unit((abs(yaw)-.04)/.17)
    agree=1./(1.+((sc[:,:1]-near)/.4)**2)
    delta=model.angle(hc-h)
    gap=model.angle(delta-delta[:,:1])
    # A shared heading bias at the first point does not predict a future bend.
    direction=np.tanh(delta/.04)
    winding=unit(direction*wheel/16.)
    change=unit(-direction*delta[:,:1]/.02)
    gate=np.maximum(winding,change)*unit((v-3.)/3.)
    trust=.75*turn*agree*unit((.42-abs(delta))/.34)*np.minimum(t/2.,1.)**2
    adjust=trust*gate*np.clip(gap,-.35,.35)
    # Limit the influence of the tangent update on the forecast. No part of
    # this forecast is applied to the separate 15 cm observer comparison.
    amount=np.sum(abs(adjust)*progress*.5,axis=1,keepdims=True)
    adjust*=np.minimum(1.,.30/np.maximum(1e-6,amount))
    neutral=held*unit((.11-abs(yaw))/.09)*unit((45.-abs(hand))/35.)
    clear=unit(acc-.15)*unit((.30-abs(h))/.2)*unit((.16-abs(hc))/.11)
    heading=h+adjust-.65*neutral*clear*np.clip(h,-.12,.12)
    return model.integrate(heading,progress,1.)


def predict(x,scene,clock,stream,native,raw,release,weights):
    n=len(x)
    if (np.shape(x)!=(n,408) or np.shape(scene)!=(n,8) or np.shape(weights)!=(n,2)
            or np.shape(clock)!=(n,) or np.shape(stream)!=(n,)
            or not np.issubdtype(np.asarray(clock).dtype,np.integer)
            or any(np.shape(a)!=(n,6,2) for a in (native,raw,release))):
        raise ValueError('보완 예측의 시각이나 경로가 맞지 않습니다.')
    clock,stream=np.asarray(clock),np.asarray(stream)
    x,scene,native,raw,release,weights=[np.asarray(a,dtype=float) for a in
                                      (x,scene,native,raw,release,weights)]
    valid=((clock>0)&(x[:,8]>=1.)&(x[:,8]<=40.)&(abs(x[:,9])<=2.)&(abs(x[:,10])<760.)
           &(weights>=0.).all(1)&(weights<=1.).all(1))
    for a in (x,scene,weights):
        valid&=np.isfinite(a).all(1)
    for a in (native,raw,release):
        valid&=np.isfinite(a).all((1,2))
        step=np.diff(a,axis=1,prepend=np.zeros_like(a[:,:1]))
        valid&=(np.hypot(step[:,:,0],step[:,:,1])>.02).all(1)
    result=release.copy()
    if valid.any():
        hist=memory(stream,clock,x,valid)
        result[valid]=_estimate(x[valid],scene[valid],native[valid],raw[valid],release[valid],
                                weights[valid,1:2],hist[valid])
    return result
