"""Supervised dataset aggregation for the native v5 path head. No device interface."""
from __future__ import annotations

import math
import numpy as np
import turn_path as tp
import turn_models as tm
import turn_courses as w

TRAINABLE=('w1','b1','w2','b2','w3','b3')
FIELDS=('x','ctx','y','guide','weight')
REPLAY=12288


def calibrate(base,bank):
    """Visual likelihood only. Preserve the vehicle, memory and motion readouts."""
    net={k:v.copy() for k,v in base['path'].items()}
    x=bank['x']
    z=tp._pool(x)
    loc=z.mean(0)
    d,v=np.linalg.eigh(np.cov(z.T))
    whiten=v/np.sqrt(.0002+np.maximum(d,0.))
    distance=lambda b:np.mean(((b-loc)@whiten)**2,1)
    # Constrain the synthetic gate on archived manual inputs, without using their targets.
    edge=min(2.15,float(np.percentile(distance(z),98.5)))
    protected=float(distance(tp._pool(bank['anchor'])).min())
    edge=min(edge,.82*protected)
    slope=max(9.,7./max(.01,protected-edge))
    if edge<.15 or slope>80:
        raise ValueError('수동 자료와 모의 영상의 분포를 안정적으로 분리할 수 없습니다.')
    net.update(loc=loc.astype('f'),whiten=whiten.astype('f'),mix=np.array([-slope,edge*slope],'f'))
    # Retain every trained layer and its coordinate system when starting the new course family.
    return dict(base,path=tp.validate(net,base))


def _batch(net,model,arrays):
    x=arrays['x']
    z=tp._inputs(net,model,x,arrays['ctx'])
    goal=arrays['y'].copy()
    # Distil some reference steering into the one-second waypoint used by the PC tracker.
    # The remaining five waypoints and recovery path are still supervised by rollout.
    a=np.radians(np.clip(arrays['guide'],-28.,28.))
    d=goal[:,1,0]
    den=np.maximum(.1,d*d+2.*w.REAR*d)
    k=np.clip(np.tan(a)/(2.*w.BASE),-.46/np.sqrt(den),.46/np.sqrt(den))
    desired=-2.*k*den/(1.+np.sqrt(np.maximum(.01,1.-4*k*k*den)))
    goal[:,1,1]+=.60*np.clip(desired-goal[:,1,1],-.25*x[:,8],.25*x[:,8])
    label=(goal/tp._distance(x)[:,:,None]).reshape(-1,12)
    label=((label-net['offset'])/net['std']).astype('f')
    return z,label,arrays.get('weight',np.ones(len(x),np.float32))


def fit(model,bank,previous,new,cycle,check=lambda:None):
    """Continue all three dense layers. Do not change the published PC model or other heads."""
    net={k:v.copy() for k,v in model['path'].items()}
    rng=np.random.default_rng(872039+cycle)
    groups=[_batch(net,model,bank)]
    if new:
        groups.append(_batch(net,model,new))
    if previous:
        groups.append(_batch(net,model,previous))
    n=0
    m={}
    v={}
    importance=np.array([.55,1.,1.,3.,.7,1.25,.55,2.0,.45,.75,.35,.6],np.float32)
    total=390 if not cycle else 38
    for step in range(total):
        if step%12==0:
            check()
        counts=([128],[64,64],[46,32,50])[len(groups)-1]
        rows=[]
        for (data,target,weight),count in zip(groups,counts):
            j=rng.integers(0,len(data),size=count)
            rows.append((data[j],target[j],weight[j]))
        z,y,weights=(np.concatenate(s) for s in zip(*rows))
        z+=rng.normal(0.,.008,z.shape).astype('f')
        h1=np.tanh(z@net['w1']+net['b1'])
        h2=np.tanh(h1@net['w2']+net['b2'])
        err=h2@net['w3']+net['b3']-y
        delta=np.clip(err,-.65,.65)*importance*weights[:,None]/weights.sum()
        lr=(.00125 if not cycle else 0.00019/(1.+cycle/150.)**.23)
        lr*=.13+.87*math.cos(math.pi*step/(2*total))**2
        for layer,inp in ((3,h2),(2,h1),(1,z)):
            key='w'+str(layer)
            g=inp.T@delta
            b=delta.sum(0)
            if layer>1:
                delta=(delta@net[key].T)*(1.-inp*inp)
            for name,grad in ((key,g),('b'+str(layer),b)):
                m[name]=.9*m.get(name,0.)+.1*grad
                v[name]=.999*v.get(name,0.)+.001*grad*grad
                update=(m[name]/(1.-.9**(step+1)))/(np.sqrt(v[name]/(1.-.999**(step+1)))+1.e-7)
                net[name]-=lr*(update+.0001*net[name])
        n+=len(z)
    return dict(model,path=tp.validate(net,model)),n


def drift(base,candidate,bank):
    """Prediction drift on the original inputs, never described as test accuracy."""
    f=dict(x=bank['anchor'],turn_context=bank['history'],origin=bank['origin'],scene=bank['scene'])
    b=candidate['path']
    result=dict(gate=float(tp.probability(b,f['x']).max()),frames=len(f['x']))
    for mode in ('solo','joint'):
        v=bank['valid']
        if mode=='joint' and not v.any():
            continue
        q=f if mode=='solo' else dict({k:p[v] for k,p in f.items()},paired=bank['paired'][v])
        pa=tm.predict(tm.FUSION,base,q)[0]
        pb=tm.predict(tm.FUSION,candidate,q)[0]
        shift=np.linalg.norm(pa-pb,axis=-1)
        result[mode]=dict(peak=float(shift.max()),one=float(shift[:,1].mean()),
                          three=float(shift[:,5].mean()),n=len(shift))
    for key in ('peak','one'):
        result[key]=max(result[k][key] for k in ('solo','joint') if k in result)
    return result
