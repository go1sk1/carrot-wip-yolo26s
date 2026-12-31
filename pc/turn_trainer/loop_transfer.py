"""Offline calibration of the existing v5 motion readouts. No vehicle interface.

The simulator's image classifier stays frozen. Only seven shared heading
features available in both domains can receive a correction. A second system
uses an actual, synchronized comma path on manual frames only. Synthetic
examples never supply a modelV2 output. The K5 counterfactual loss is separate
from the inputs and never treats a predicted wheel command as a measurement.
"""
from __future__ import annotations

import numpy as np

import balance_targets as geometry
import turn_models as models
import turn_motion as motion


# Order follows turn_motion._basis. Exclude road-only and native-only columns.
# The two late headings, all segment speeds and all other modules stay fixed.
COLUMNS=(0,2,3,4,5,7,8)
# Do not force the first half-second response and subsequent release to
# have the same sign. Share a decaying correction from 1 to 2 seconds.
TEMPORAL=np.array([[1.,0.],[0.,1.],[0.,.4],[0.,.1],[0.,0.],[0.,0.]])
WIDTH=len(COLUMNS)*TEMPORAL.shape[1]
HORIZONS=(.2,1.,.6,.35)
HEADS=('heading','joint_heading')
MODES=('current','manual','combined')
RIDGE=0.15
SYNTHETIC_SHARE=.25
MAX_COEFFICIENT=.05


def inputs(d,paired=False):
    f={k:d[k] for k in ('x','origin','turn_context','scene')}
    if paired:
        f['paired']=d['paired']
    return f


def previous(net,d):
    """Base encoders, fusion and memory, before the two v5 path heads."""
    frozen={k:v for k,v in net.items() if k not in ('motion','path')}
    return models.predict(models.FUSION,frozen,inputs(d))[0]


def take(d,mask):
    return {k:v[mask] for k,v in d.items()}


def proposals(d,check):
    """Nested split. Never fit the parent on the turn being labelled."""
    folds=models.groups(d['route'])
    if not folds:
        raise ValueError('기준 경로 학습에 서로 다른 주행이 필요합니다.')
    out=np.full(d['y'].shape,np.nan)
    for held in folds:
        check()
        net=models.fit_fusion(d,~held,motion.PROPOSAL,check)[models.FUSION]
        out[held]=models.predict(models.FUSION,net,models.inputs(d,held))[0]
    if not np.isfinite(out).all():
        raise ValueError('주행별 기준 경로가 누락됐습니다.')
    return out


def _normal(delta):
    length=np.linalg.norm(delta,axis=1)
    vec=np.column_stack((-delta[:,1],delta[:,0]))
    return vec/np.maximum(length,.1)[:,None],length


def _turn_mass(ids):
    _,inverse,counts=np.unique(ids,return_inverse=True,return_counts=True)
    if not len(counts):
        raise ValueError('유효한 회전이 없습니다.')
    return 1./(len(counts)*counts[inverse])


class Objective:
    """Small-angle path Jacobians, using labels only after causal features.

    Fit perpendicular position error at fixed times and at the observer's
    distance min(12 m, 1.7 * speed). For a fixed arc the last segment can
    be partial. We hold speeds fixed, so these lengths are angle-independent.
    """

    def __init__(self,rows,parent,prior,*,joint=False,virtual=False,importance=None):
        if virtual and (joint or 'paired' in rows):
            raise ValueError('가상 차량에는 콤마 경로를 추가하지 않습니다.')
        x=rows['x']
        n=len(x)
        pair=rows['paired'] if joint else None
        side,za,zv,angle,speed=motion._basis(inputs(rows),parent,pair)
        prefix='joint_' if joint else ''
        self.start=angle+(za*prior[prefix+'heading']).sum(2)
        self.heading=(za[:,:,None,COLUMNS]*TEMPORAL[None,:,:,None]).reshape(n,6,WIDTH)
        # Native-only terms can correlate with an individual drive. Check
        # whether the sign survives removing each drive from the normal
        # equations. No synthetic native trajectories enter this check.
        self.removals=[]
        if joint:
            for route in np.unique(rows['route']):
                keep=rows['route']!=route
                self.removals.append(keep)
        self.step=np.maximum(0.,speed+(zv*prior[prefix+'speed']).sum(2))*.5
        self.side=side
        self.mass=_turn_mass(rows['id'])
        if importance is not None:
            if importance.shape!=(n,) or not np.isfinite(importance).all() or (importance<=0).any():
                raise ValueError('조향 학습 가중치를 확인하세요.')
            self.mass=self.mass*importance
            self.mass/=self.mass.sum()
        self.y=rows['y']
        if (self.y.shape!=(n,6,2) or not np.isfinite(self.y).all() or
                not np.isfinite(self.start).all() or not np.isfinite(self.step).all()):
            raise ValueError('경로 학습 자료에 유효하지 않은 값이 있습니다.')
        at=geometry.station(x)
        # The future trajectory is only used on the loss side. Virtual cars
        # have no published model, so measure across their teacher's tangent.
        path=self.y if virtual else rows['paired']
        tangent=geometry._at(path,at)-geometry._at(path,at-1.)
        normal,length=_normal(tangent)
        center=geometry._at(self.y,at)
        ok=((at>=4.5)&(self.step.sum(1)>=at)&(self.step.min(1)>.02)&(length>=.8)
            &np.isfinite(center).all(1)&np.isfinite(normal).all(1))
        self.ok=ok
        self.normal=np.where(ok[:,None],normal,0.)
        self.center=np.where(ok[:,None],center,0.)
        self.portion=np.minimum(self.step,np.maximum(0.,at[:,None]-self.step.cumsum(1)+self.step))

    def terms(self,coeff):
        angle=self.start+self.heading@coeff
        c=np.cos(angle)
        s=np.sin(angle)
        direction=np.stack((c,s*self.side),axis=2)
        tangent=np.stack((-s,c*self.side),axis=2)
        def equation(dist,target,normal,strength,scale):
            pose=(direction*dist[:,:,None]).sum(1)
            slope=dist*(tangent*normal[:,None,:]).sum(2)
            design=(self.heading*slope[:,:,None]).sum(1)
            error=((target-pose)*normal).sum(1)
            # Smooth bounded influence of large late errors.
            weight=self.mass*strength/np.sqrt(1.+(error/scale)**2)
            return design,weight,error+design@coeff
        for j,strength in enumerate(HORIZONS):
            ds=self.step.copy()
            ds[:,j+1:]=0.
            target=self.y[:,j]
            normal,length=_normal(target-self.y[:,j-1] if j else target)
            yield equation(ds,target,normal,(length>.02)*strength/(j+1)**1.5,.06*(j+1)**1.9)
        yield equation(self.portion,self.center,self.normal,self.ok,.23)

    def solve(self,coeff):
        terms=list(self.terms(coeff))
        def estimate(scale):
            lhs=RIDGE*np.eye(WIDTH)
            rhs=np.zeros(WIDTH)
            for x,w,y in terms:
                w=w*scale
                lhs+=(x.T*w)@x
                rhs+=x.T@(w*y)
            return np.linalg.solve(lhs,rhs)
        change=estimate(1.)
        for keep in self.removals:
            total=self.mass@keep
            if total<=0:
                raise ValueError('결합 경로에는 여러 주행이 필요합니다.')
            part=estimate(keep/total)
            change=np.where(change*part>0.,change,0.)
        return change


def consensus(real,virtual):
    """Discard conflicting gradient directions and cap the simulator's vote."""
    if not np.isfinite([real,virtual]).all():
        raise ValueError('학습 갱신 값이 유효하지 않습니다.')
    capped=np.clip(virtual,-2.*abs(real),2.*abs(real))
    update=real+SYNTHETIC_SHARE*(capped-real)
    return np.clip(np.where(real*virtual>0.,update,0.),-MAX_COEFFICIENT,MAX_COEFFICIENT)


def fit(real,sim,check):
    """IRLS around a fixed prior. Refit from scratch, never accumulate drift."""
    base=np.zeros(WIDTH)
    combined=base.copy()
    for _ in range(2):
        check()
        base=np.clip(real.solve(base),-MAX_COEFFICIENT,MAX_COEFFICIENT)
        combined=consensus(real.solve(combined),sim.solve(combined))
    return base,combined


def calibrated(net,manual,parent,virtual,check,*,importance=None,sim_weight=None):
    original=net['motion']
    motion.validate(original)
    if not original['support'][0]:
        raise ValueError('실제 콤마 경로로 학습한 V5가 필요합니다.')
    prior=previous(net,virtual)
    sim=Objective(virtual,prior,original,virtual=True,importance=sim_weight)
    outputs={name:dict(original) for name in MODES[1:]}
    for key in HEADS:
        real=Objective(manual,parent,original,joint=key.startswith('joint_'),importance=importance)
        if not real.ok.any() or not sim.ok.any():
            raise ValueError('회전 경로의 같은 거리에서 비교할 표본이 없습니다.')
        for name,amount in zip(MODES[1:],fit(real,sim,check),strict=True):
            weights=original[key].copy()
            weights[:,COLUMNS]+=TEMPORAL@amount.reshape(-1,len(COLUMNS))
            outputs[name][key]=weights
    return dict(current=net,**{k:dict(net,motion=motion.validate(v)) for k,v in outputs.items()})
