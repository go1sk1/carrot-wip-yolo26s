"""PC replay only. Align actual lens calibration to the simulated image plane.

Measurements are computed on the image pair and past motion only. Geometry of the
test road and subsequent manual steering are inaccessible to the estimator.
"""
from __future__ import annotations

from functools import lru_cache
from bisect import bisect_right
import numpy as np

from cutin_tracks import rotation
import guide_vision as v

W,H=640,400
LIMIT_NS=1_000_000_000
MAX_SKEW_NS=8_000_000


class Calibration:
    def __init__(self):
        self.times=[]
        self.values=[]

    def add(self,event):
        c=event.liveCalibration
        t=int(event.logMonoTime)
        if self.times and t<=self.times[-1]:
            raise ValueError('카메라 보정 시각이 순서와 다릅니다.')
        a=tuple(c.rpy)+tuple(c.wide)
        h=tuple(c.height)
        valid=(c.status==1 and len(c.rpy)==len(c.wide)==3 and all(abs(x)<.25 for x in a)
               and len(h)==1 and .65<h[0]<2.5)
        self.times.append(t)
        self.values.append(a+h if valid else None)

    def at(self,wide_ns,normal_ns):
        if min(wide_ns,normal_ns)<=0 or abs(wide_ns-normal_ns)>MAX_SKEW_NS:
            return
        i=bisect_right(self.times,min(wide_ns,normal_ns))-1
        if i<0 or max(wide_ns,normal_ns)-self.times[i]>LIMIT_NS:
            return
        return self.values[i]


@lru_cache(maxsize=12)
def index(pose):
    """Return source indices on the common ground grid after measured calibration."""
    if len(pose)!=7 or not np.isfinite(pose).all() or not .65<pose[-1]<2.5 or max(map(abs,pose[:6]))>=.25:
        raise ValueError('카메라 자세 또는 높이를 확인하세요.')
    x,y=np.meshgrid(1.5+(np.arange(v.GRID*2)+.5)*v.STEP/2.,
                    (np.arange(v.GRID*2)-v.GRID+.5)*v.STEP/2.,indexing='ij')
    xyz=np.stack([x,y,np.full_like(x,pose[-1])],axis=-1)
    r=rotation(pose[:3])
    def indices(turn,f):
        dx,dy,dz=(xyz@turn.T).transpose(2,0,1)
        u=(964+f*dy/np.maximum(.1,dx))*W/1928
        b=(604+f*dz/np.maximum(.1,dx))*H/1208
        ok=(dx>.1)&(u>=0.)&(u<W)&(b>=0.)&(b<H)
        return np.where(ok,W*b.astype(int)+u.astype(int),-1)
    normal=indices(r,2648.)
    wide=indices(rotation(pose[3:6])@r,567.)
    use=(normal>=0)&(x>5.)
    return wide,normal,use


def project(normal,wide,pose):
    if any(img.dtype!=np.uint8 or img.shape!=(H,W,3) for img in (wide,normal)):
        raise ValueError('두 카메라 크기 오류')
    a,b,take=index(tuple(round(float(x),6) for x in pose))
    def luminance(img,which):
        return np.where(which<0,0,img[:,:,1].ravel()[which])
    y=np.where(take,luminance(normal,b),luminance(wide,a))
    blocks=y.reshape(v.GRID,2,v.GRID,2)
    return np.stack([blocks.min(axis=(1,3)),blocks.max(axis=(1,3))])


def state(x):
    # x stores right-positive values at fixed history offsets.
    return v.causal(x[8],-x[9],-x[10],-x[11],-x[1],-x[2])



def assess(data,used,paths,views,check):
    """Compare native, learned and optical predictions at a common forward arc.

    Do not use this simulation-only network as a replacement for a real road
    model. Strong real-camera disagreement is recorded, never fed to a car.
    """
    if not views:
        return {}
    import guide_inference
    import turn_observer
    model=guide_inference.Visual(guide_inference.asset())
    names=[k for k in ('comma','joint','mixed','release','progress','trace') if k in paths]
    values={k:[] for k in (*names,'optical')}
    phases=[]
    ids=[]
    for i,(trip,row,phase,_) in enumerate(used):
        key=(str(row['route'])+'--'+str(row['number']),row['frame'])
        if key not in views:
            continue
        if i%20==0:
            check()
        x=data['x'][i]
        distance=min(12.,float(x[8])*1.7)
        native=paths['comma'][i]
        basis=turn_observer.geometry(native,distance)
        target=turn_observer.point(data['y'][i],distance)
        if basis is None or target is None:
            continue
        positions={k:turn_observer.point(paths[k][i],distance) for k in names}
        if any(q is None for q in positions.values()):
            continue
        marker=model.infer(views[key],state(x))
        optical=np.vstack(([0.,0.],v.unpack(marker)))
        length=np.r_[0.,np.linalg.norm(np.diff(optical,axis=0),axis=1).cumsum()]
        if length[-1]<distance or not np.all(np.diff(length)>.01):
            continue
        positions['optical']=np.array([np.interp(distance,length,axis) for axis in optical.T])
        for k,point in positions.items():
            values[k].append(float(abs((point-target)@basis[1])))
        phases.append(phase)
        ids.append(trip['id'])
    def summary(label):
        sel=np.ones(len(phases),bool) if label=='all' else np.equal(np.asarray(phases,str),label)
        if not sel.any():
            return dict(n=0,turns=0,mae={})
        return dict(n=int(sel.sum()),turns=len(np.unique(np.asarray(ids)[sel])),
                    mae={k:float(np.mean(np.asarray(a)[sel])) for k,a in values.items()})
    return dict(pairs=len(views),camera=guide_inference.SHA256,groups={
        name:summary(name) for name in ('all','main','before','exit')})
