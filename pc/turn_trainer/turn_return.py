"""Trajectory forecast for the PC lab, in camera coordinates.

Only the motion history and model forecasts enter this calculation. It never
constructs a steering request. An admissible shadow displacement is an entirely
separate measurement on the original Comma path.
"""
from __future__ import annotations

from collections import deque
import numpy as np


REV='turn-release-1'
MEMORY_NS=3_500_000_000
MAX_GAP_NS=350_000_000


def unit(x):
    return min(1.,max(0.,float(x)))


def segments(path):
    delta=np.diff(path,axis=0,prepend=np.zeros((1,2)))
    return np.unwrap(np.arctan2(delta[:,1],delta[:,0])),np.linalg.norm(delta,axis=1)


def coordinates(heading,length):
    return np.stack([length*np.cos(heading),length*np.sin(heading)],axis=1).cumsum(axis=0)


class Release:
    """One instance per stream. No knowledge of turn numbers, phases or destination."""

    def __init__(self):
        self.history=deque()
        self.side=0

    def reset(self):
        self.history.clear()
        self.side=0

    def read(self,time,x,ctx,scene,reach):
        v,rate,steer,lamp=map(float,x[8:12])
        if self.history:
            elapsed=time-self.history[-1][0]
            if elapsed<=0 or elapsed>MAX_GAP_NS:
                self.reset()
            if elapsed<=0:
                return 0.,0.
        if (not 1.<=v<=40. or lamp not in (-1.,0.,1.) or not np.isfinite(reach)):
            self.reset()
            return 0.,0.
        hand=abs(steer)
        yaw=abs(rate)
        phase=abs(float(ctx[0]))
        direction=1 if steer>=0. else -1
        # Indicators can change before the wheels have straightened. Require
        # actual reversed motion rather than discarding a release on a lamp edge.
        if hand>29. and yaw>.07 and direction*rate>0:
            if self.side*direction<0:
                self.history.clear()
            self.side=direction
        evidence=min(unit((hand-28.)/40.),unit((yaw-.08)/.08))
        self.history.append((time,hand,phase,evidence))
        while time-self.history[0][0]>MEMORY_NS:
            self.history.popleft()
        peak=max(p[1] for p in self.history)
        turn=max(p[2] for p in self.history)
        memory=max(e*unit((MEMORY_NS-(time-t))/700_000_000.) for t,_,_,e in self.history)
        # Early in a bend, modestly stabilise the heading and the speed forecast.
        near=unit((.2-phase)/.18)*unit((40.-hand)/28.)*unit((.085-yaw)/.045)
        # Fade towards native geometry only when motion has subsided and
        # signed road evidence and sufficient preview distance remain available.
        quality=unit((scene[5]-.09)/.22) if scene[6] in (1.,2.,3.) and 0<=scene[7]<=.2 else 0.
        back=memory*unit((peak-hand-22.)/35.)*unit((.25-yaw)/.19)
        back*=unit((turn-.55)/.45)*quality*unit((reach-.70)/.24)
        return near,back

    def forecast(self,time,x,ctx,scene,native,proposal,combined):
        if (np.shape(x)!=(408,) or np.shape(scene)!=(8,) or np.shape(ctx)!=(5,)
                or any(np.shape(a)!=(6,2) for a in (native,proposal,combined))
                or not all(np.isfinite(a).all() for a in (x,ctx,scene,native,proposal,combined))
                or not isinstance(time,(int,np.integer)) or time<=0):
            self.reset()
            raise ValueError('시각, 차량 상태와 세 경로를 확인하세요.')
        a,na=segments(native)
        h,nh=segments(combined)
        _,npred=segments(proposal)
        if min(na.min(),nh.min(),npred.min())<=.01:
            self.reset()
            return combined.copy(),0.,0.
        near,back=self.read(int(time),x,ctx,scene,float(na.sum()/nh.sum()))
        if near==0. and back==0.:
            return combined.copy(),0.,0.
        # Match headings at the same travelled distance rather than the same time.
        # Beyond the observed arc, hold its last tangent instead of adding curvature.
        tangent=np.interp(nh.cumsum()-.5*nh,na.cumsum()-.5*na,a)
        gap=tangent-h
        turn=np.arctan2(np.sin(gap),np.cos(gap))
        early=coordinates(h+.25*near*np.clip(turn,-.25,.25),
                          nh+.25*near*np.clip(npred-nh,-1.,1.))
        matched=coordinates(tangent,nh)
        # Do not add curvature just because the native preview ends too early.
        # Check whether the replacement would diverge farther from the present
        # constant-yaw arc. One extra metre halves the weight of that change.
        neutral=np.linalg.norm(combined[-1])*np.sin(1.5*x[9])
        departure=max(0.,abs(matched[-1,1]-neutral)-abs(combined[-1,1]-neutral))
        confidence=1./(1.+departure**2)
        update=early+back*(matched-early)
        return combined+confidence*(update-combined),near*confidence,back*confidence


def predict(rows,raw,mixed):
    """Return to the original input order after a chronological causal pass."""
    n=len(rows['x'])
    stream=rows['route']
    times=rows['stamp_ns']
    if (np.shape(times)!=(n,) or np.shape(stream)!=(n,) or np.shape(raw)!=(n,6,2)
            or np.shape(mixed)!=(n,6,2) or not np.issubdtype(times.dtype,np.integer)):
        raise ValueError('시간순 경로 자료를 확인하세요.')
    out=mixed.astype(float,copy=True)
    controls=np.zeros((n,2))
    observer=Release()
    previous=None
    for i in np.lexsort((times,stream)):
        if stream[i]!=previous:
            observer.reset()
        previous=stream[i]
        cur=rows['comma'][i]
        if not np.isfinite([cur,raw[i],mixed[i]]).all():
            observer.reset()
            continue
        out[i],controls[i,0],controls[i,1]=observer.forecast(times[i],rows['x'][i],rows['turn_context'][i],
                                              rows['scene'][i],cur,raw[i],mixed[i])
    return out,controls
