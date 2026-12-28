"""Offline signed labels and stratified loss weights. No targets enter prediction."""
from __future__ import annotations

import numpy as np

from turn_courses import BASE, RATIO

UNDER, OVER, NEAR, MISSING = 1, -1, 0, 2
MARGIN_M=.15
MARGIN_DEG=10.


def station(x):
    return np.minimum(12.,1.7*np.asarray(x[:,8],dtype=float))


def _at(paths,d):
    p=np.asarray(paths,dtype=float)
    q=np.zeros((len(p),7,2))
    q[:,1:]=p
    step=np.diff(q,axis=1)
    ds=np.linalg.norm(step,axis=2)
    arc=ds.cumsum(1)
    j=np.minimum(5,(arc<d[:,None]).sum(1))
    i=np.arange(len(j))
    valid=((ds.min(1)>.02)&(arc[:,-1]>=d)&(d>0)&(d<=12.)&np.isfinite(p).all((1,2)))
    alpha=1.-(arc[i,j]-d)/np.maximum(.02,ds[i,j])
    point=q[i,j]+alpha[:,None]*step[i,j]
    return np.where(valid[:,None],point,np.nan)


def offset(comma,path,d,side):
    """Vectorized equivalent of turn_observer.offset at a shared physical arc."""
    c=_at(comma,d)
    delta=c-_at(comma,d-1.)
    length=np.linalg.norm(delta,axis=1)
    move=_at(path,d)-c
    across=delta[:,0]*move[:,1]-delta[:,1]*move[:,0]
    return np.where((length>=.8)&(d>=4.5)&np.isin(side,(-1,1)),
                    side*across/np.maximum(.8,length),np.nan)


def equivalent(p):
    """Simulated bicycle handwheel at 1 s from the local circumcircle, left +.

    This is a geometric proxy, never a recorded actuator or planner command.
    Real recordings use the synchronized, vehicle-calibrated steering.equivalent.
    """
    a,b,c=np.asarray(p,dtype=float)[:,:3].transpose(1,0,2)
    u,v=b-a,c-b
    spans=np.array([np.linalg.norm(d,axis=1) for d in (u,v,c-a)])
    k=2.*(u[:,0]*v[:,1]-u[:,1]*v[:,0])/np.maximum(spans.prod(0),1.e-6)
    return np.where(spans.min(0)>.02,-RATIO*np.degrees(np.arctan(BASE*k)),np.nan)


def classify(gap,threshold):
    return np.where(np.isfinite(gap),np.where(gap>threshold,UNDER,
                    np.where(gap< -threshold,OVER,NEAR)),MISSING).astype(np.int8)


def labels(rows):
    n=len(rows['id'])
    direction=rows['side']
    if (direction.shape!=(n,) or not np.isin(direction,(-1,1)).all()
            or rows['wheel_deg'].shape!=(n,6) or rows['equiv'].shape!=(n,)
            or not np.isfinite(rows['wheel_deg']).all()):
        raise ValueError('회전 방향 또는 핸들각 표본을 확인하세요.')
    # A compound bend can cross over to the other side. Use the reference
    # wheel to label the local bend, falling back to the turn for a release.
    hand=rows['wheel_deg'][:,1]
    side=np.where(abs(hand)>MARGIN_DEG,-np.sign(hand),direction)
    aligned=np.isfinite(rows['paired']).all((1,2))
    signed=np.where(aligned,-side*(hand-rows['equiv']),np.nan)
    target=offset(rows['paired'],rows['y'],station(rows['x']),side)
    return dict(degrees=signed,metres=target,side=side,
                steering=classify(signed,MARGIN_DEG),path=classify(target,MARGIN_M))


def _targets(counts):
    # Preserve the existing total weight of the near and unavailable groups.
    out=counts.copy()
    if min(counts[0],counts[2])>0.:
        out[0]=out[2]=.5*(counts[0]+counts[2])
    return out


class Weights:
    """Rake the 4x4 steering/path table separately inside each source domain.

    Start with equal mass per turn. Fit both marginal constraints if feasible.
    Keep unsupported cells empty. In sparse data prioritize measured steering
    and record the residual imbalance instead of synthesizing a missing class.
    """
    def __init__(self,ids,targets,balanced=True):
        n=len(ids)
        if (not n or np.shape(ids)!=(n,) or
                any(np.shape(targets[k])!=(n,) or not np.isin(targets[k],(-1,0,1,2)).all()
                    for k in ('steering','path'))):
            raise ValueError('균형 학습 표본이나 분류 오류')
        _,idx,counts=np.unique(ids,return_inverse=True,return_counts=True)
        mass=1./(len(counts)*counts[idx])
        self.balanced=balanced
        self.groups=((targets['steering']+1)*4+targets['path']+1).astype(np.intp)
        self.table=np.bincount(self.groups,weights=mass,minlength=16)
        self.mass=mass
        if balanced:
            m=self.table.copy().reshape(4,4)
            hand=_targets(m.sum(1))
            path=_targets(m.sum(0))
            for _ in range(160):
                m*=path/np.maximum(m.sum(0),1.e-30)
                m*=(hand/np.maximum(m.sum(1),1.e-30))[:,None]
                if abs(m.sum(0)-path).max()<1.e-10:
                    break
            else:
                m=self.table.copy().reshape(4,4)
                m*=(hand/np.maximum(m.sum(1),1.e-30))[:,None]
            self.mass=mass*(m.ravel()/np.maximum(self.table,1.e-30))[self.groups]
            self.table=m.ravel()
        if not np.isclose(self.mass.sum(),1.) or np.min(self.mass)<0:
            raise ValueError('균형 학습 비중 오류')

    def robust(self,factor):
        """Rebalance after downweighting outliers at every robust fitting step."""
        if (np.shape(factor)!=self.groups.shape or not np.isfinite(factor).all()
                or np.min(factor)<=0.):
            raise ValueError('강건 회귀 비중 오류')
        w=self.mass*factor
        # Restore each cell separately. The natural control arm restores the
        # original marginals with the same algorithm as the treatment arm.
        now=np.bincount(self.groups,weights=w,minlength=16)
        return w*(self.table/np.maximum(now,1.e-30))[self.groups]

    def info(self):
        counts=np.bincount(self.groups,minlength=16).reshape(4,4)
        weight=self.table.reshape(4,4)
        def marginal(i):
            count=counts.sum(i)
            w=weight.sum(i)
            return dict(under=int(count[2]),over=int(count[0]),near=int(count[1]),
                        missing=int(count[3]),under_mass=float(w[2]),over_mass=float(w[0]),
                        near_mass=float(w[1]),missing_mass=float(w[3]),
                        balanced=bool(min(count[0],count[2])>0 and abs(w[0]-w[2])<1.e-8))
        return dict(steering=marginal(1),path=marginal(0),
                    effective_rows=float(1./(self.mass@self.mass)),
                    maximum=float(self.mass.max()))
