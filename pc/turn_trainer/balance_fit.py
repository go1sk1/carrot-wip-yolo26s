"""Offline continuation of a verified v5. The serialized inference graph is unchanged."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

import balance_targets as targets
import trajectory as tr
import turn_models as tm
import turn_motion as motion
import turn_memory as memory


@dataclass(frozen=True)
class Recipe:
    # These weights govern incremental fits only. The installed prior supplies
    # the initial coefficients, all visual features and 96% of memory mass.
    manual_path:float=.33
    manual_wheel:float=.45
    direct:float=.75
    heading:float=.10
    speed:float=.30
    wheel:float=.015
    manual_station:float=.6
    station_penalty:float=.5
    prototypes:int=96
    extension:float=.04


def subset(data,index):
    return {k:v[index] for k,v in data.items()}


def base(net):
    if not all(k in net for k in ('memory','motion','path')) or not net['motion']['support'][0]:
        raise ValueError('콤마 연동 학습을 마친 v5 원본이 필요합니다.')
    motion.validate(net['motion'])
    return {k:v for k,v in net.items() if k not in ('motion','path')}


def before(net,rows,manual,check=lambda:None):
    """Never query a manual target against a memory bank containing that drive."""
    parent=base(net)
    n=len(rows['id'])
    pred=np.full((n,6,2),np.nan)
    wheel=np.full((n,6),np.nan)
    if manual:
        folds=tm.groups(rows['route'])
        if len(folds)<2:
            raise ValueError('수동 학습에는 서로 다른 주행이 두 개 이상 필요합니다.')
        for held in folds:
            check()
            q=tm.fit_fusion(rows,~held,motion.PROPOSAL,check)[tm.FUSION]
            pred[held],wheel[held]=tm.predict(tm.FUSION,q,tm.inputs(rows,held))
    else:
        for j in range(0,n,2048):
            check()
            sl=slice(j,j+2048)
            pred[sl],wheel[sl]=tm.predict(tm.FUSION,parent,tm.inputs(rows,sl))
    if not np.isfinite(pred).all() or not np.isfinite(wheel).all():
        raise ValueError('경로 입력 계산 오류')
    return pred,wheel


def _wrap(d):
    return np.arctan2(np.sin(d),np.cos(d))




def _station(rows,label,side,za,h,v):
    """Derivative of path position normal to the native tangent at equal arc.

    Segment length is fixed during this heading update. The length of each
    segment up to the comparison point is its contribution to the Jacobian.
    Unavailable stations and extrapolated segments contribute no target.
    """
    x=rows['x']
    d=targets.station(x)
    path=rows['paired']
    sign=label['side']
    pred=targets.offset(path,motion.integrate(h,v,side),d,sign)
    tangent=targets._at(path,d)-targets._at(path,d-1.)
    norm=np.maximum(.8,np.linalg.norm(tangent,axis=1))[:,None]
    nx,ny=-tangent[:,1:2]/norm,tangent[:,0:1]/norm
    lengths=.5*np.maximum(v,0.)
    travel=np.minimum(lengths,np.maximum(0.,d[:,None]-lengths.cumsum(1)+lengths))
    slope=travel*(-nx*np.sin(h)+side*ny*np.cos(h))*sign[:,None]
    error=label['metres']-pred
    # Protect near-field agreement during the wind-in phase. The main
    # trajectory and angle losses include releases and unlit indicators too.
    lamp=x[:,11]
    eligible=(np.isfinite(error)&np.isin(lamp,(-1.,1.))&(lamp*x[:,9]>.045)&(lamp*x[:,10]>15.)
              &(lamp*(x[:,10]-x[:,2])>=0.)&(lamp*(x[:,10]-x[:,6])>=0.))
    matrix=(slope[eligible,:4,None]*za[eligible,:4]).reshape(-1,4*za.shape[2])
    return (matrix,error[eligible]),eligible

class Domain:
    """The only law at inference remains turn_models.predict on a native v5."""
    def __init__(self,net,rows,proposal,check=lambda:None):
        proposal,previous_wheel=proposal
        n=len(rows['id'])
        if (not n or not np.isfinite(rows['y']).all() or proposal.shape!=(n,6,2)
                or previous_wheel.shape!=(n,6) or not np.isfinite(previous_wheel).all()
                or not np.isfinite(proposal).all() or rows['paired'].shape!=(n,6,2)):
            raise ValueError('미래 경로 또는 주행별 사전 예측 누락')
        self.rows=n
        self.ids=rows['id']
        self.labels=targets.labels(rows)
        self.systems={}
        self.local={}
        latents=[]
        f={k:rows[k] for k in ('x','turn_context','scene')}
        for prefix,other in (('',None),('joint_',rows['paired'])):
            check()
            if other is not None and not np.isfinite(other).all():
                raise ValueError('동기화된 콤마 표본만 사용할 수 있습니다.')
            side,za,zv,a,v=motion._basis(f,proposal,other)
            truth,vel=motion.segments(rows['y'],side)
            prev=net['motion']
            ha=prefix+'heading'
            hv=prefix+'speed'
            a+=(za*prev[ha]).sum(2)
            v+=(zv*prev[hv]).sum(2)
            self.local[ha]=_station(rows,self.labels,side,za,a,v)
            da=_wrap(truth-a)
            dv=vel-v
            self.systems[ha]=(za.astype(np.float32),da)
            self.systems[hv]=(zv.astype(np.float32),dv)
            del za,zv
        # Joint design of the two wheel heads with the original causal gate.
        # The v5 wheel head affects the first three half-second steps only.
        x=f['x']
        w=tm.contribution(net,x)[:,None]
        for name,fraction in (('vehicle',1.-w),('visual',w)):
            check()
            expert=net[name]
            h=np.tanh(tr.standardize(x,expert)@expert['w1']+expert['b1'])
            latents.append((fraction*np.column_stack([h,np.ones(n)])).astype(np.float32))
        self.z=np.hstack(latents)
        heads=np.vstack([net[k]['wheel_head'] for k in ('vehicle','visual')])
        self.direct=rows['wheel_deg']+x[:,10:11]-self.z@heads
        self.replay=rows['wheel_deg']-previous_wheel
        evidence=np.maximum(abs(x[:,9]),abs(x[:,10])*x[:,8]/2600.)
        self.factor=np.clip((evidence-.02)/.06,0.,1.)[:,None]
        self.factor=self.factor**2*(3.-2.*self.factor)
        self.inputs=rows

    def weights(self,balanced):
        return targets.Weights(self.ids,self.labels,balanced)


def _solve(parts,weights,penalty,sigma):
    """Iteratively reweighted least squares around the loaded v5 coefficients."""
    width=parts[0][0].shape[1]
    ridge=penalty*np.eye(width)
    factors=[None]*len(parts)
    for iteration in range(3):
        lhs=rhs=0.
        for k,((x,y),(share,measure)) in enumerate(zip(parts,weights)):
            w=share*(measure.mass if not iteration else measure.robust(factors[k]))
            xtw=x.T*w
            lhs=lhs+xtw@x
            rhs=rhs+xtw@y
        beta=np.linalg.solve(lhs+ridge,rhs)
        if iteration<2:
            for k,(x,y) in enumerate(parts):
                residual=((y-x@beta)/sigma)**2
                if residual.ndim==2:
                    residual=residual.mean(axis=1)
                factors[k]=1./np.sqrt(1.+residual)
    return beta


def compress(r,weights,recipe):
    """Compress camera, kinematics and response statistics. No image archive."""
    features={k:r[k] for k in ('x','turn_context','scene','origin')}
    return memory.train(features,r['y'],r['wheel_deg'],weights.mass,limit=recipe.prototypes)


def join_memory(table,learned,share):
    """Match the native v5 bounded bank, retaining the prior mass distribution."""
    cap=memory.LIMIT-len(learned['mass'])
    if len(table['mass'])>cap:
        raw={k:v for k,v in table.items() if k!='mass'}
        old,count=memory._compress(raw,table['mass'][:,0].astype(float),limit=cap)
        table=dict(old,mass=count[:,None])
    result={k:np.vstack([v,learned[k]]).astype(np.float32) for k,v in table.items()}
    result['mass']=np.vstack([(1.-share)*table['mass'],share*learned['mass']]).astype(np.float32)
    return memory.validated(result,driver=True)


def update(original,sim,manual,recipe=Recipe(),*,balanced=True,check=lambda:None,extra=None):
    """Continue v5 in place in model space. The input dictionary stays immutable."""
    base(original)
    if (not all(0.<v<1. for v in (recipe.manual_path,recipe.manual_wheel,recipe.direct,recipe.extension,recipe.manual_station))
            or type(recipe.prototypes)!=int or not 1<=recipe.prototypes<memory.LIMIT
            or not all(0.<v<100 for v in (recipe.speed,recipe.heading,recipe.wheel,recipe.station_penalty))):
        raise ValueError('학습 비중과 규제값을 확인하세요.')
    parts=(sim,manual)
    weights=[(1.-recipe.manual_path,sim.weights(balanced)),(recipe.manual_path,manual.weights(balanced))]
    new=dict(original)
    readout=original['motion'].copy()
    for key in sim.systems:
        heading=key.endswith('heading')
        penalty=recipe.heading*.13**2 if heading else recipe.speed
        # Scripted virtual speed is least transferable after 1.5 s. Retain the
        # original manual speed coefficients there and taper heading increments.
        taper=(0.,0.,0.,0.,.5,.25) if heading else (1.,1.,1.,0.,0.,0.)
        values=readout[key].copy()
        if heading:
            systems=[]
            local_weights=[]
            for source,share in zip(parts,(1.-recipe.manual_station,recipe.manual_station)):
                (z,residual),mask=source.local[key]
                if len(z):
                    systems.append((z,residual))
                    w=targets.Weights(source.ids[mask],subset(source.labels,mask),balanced)
                    local_weights.append((share,w))
            if systems:
                scale=sum(share for share,_ in local_weights)
                local_weights=[(share/scale,w) for share,w in local_weights]
                change=_solve(systems,local_weights,recipe.station_penalty,.25)
                values[:4]+=change.reshape(4,-1)
        for j,strength in enumerate(taper):
            if not strength:
                continue
            check()
            inputs=[(p.systems[key][0][:,j].astype(float),p.systems[key][1][:,j]) for p in parts]
            scale=(.13 if heading else 1.)*(.13+.14*j)
            values[j]+=strength*_solve(inputs,weights,penalty,scale)
        readout[key]=values
    new['motion']=motion.validate(readout)
    # Fit both experts jointly, with the same class constraints on driver
    # changes and errors of the out-of-drive forecast. No angle enters a path.
    terms=[]
    importance=[]
    for p,share,(_,measure) in zip(parts,(1.-recipe.manual_wheel,recipe.manual_wheel),weights):
        check()
        z=p.z.astype(float)
        terms.extend(((z,p.direct[:,:3]),(z*p.factor,p.replay[:,:3])))
        importance.extend(((share*recipe.direct,measure),(share*(1.-recipe.direct),measure)))
    delta=_solve(terms,importance,recipe.wheel,np.array([20.,30.,40.]))
    j=0
    for name in ('vehicle','visual'):
        check()
        head=original[name]['wheel_head'].copy()
        head[:,:3]+=delta[j:j+len(head)]
        j+=len(head)
        if not np.isfinite(head).all():
            raise ValueError('핸들각 출력 학습 오류')
        new[name]=dict(original[name],wheel_head=head)
    if extra is None:
        extra=compress(sim.inputs,weights[0][1],recipe)
    new['memory']=join_memory(original['memory'],extra,recipe.extension)
    return new
