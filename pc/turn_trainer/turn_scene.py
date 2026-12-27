"""Causal road shape and longitudinal motion inputs for the PC turn learner.

Only perception lines and boundaries are read here. Never use the model's
future ego path or the future measured vehicle response as the road shape.
"""
from __future__ import annotations
from bisect import bisect_right
import math

import numpy as np


BRANCH = 'carrot-wip-hybrid'
SOURCES = ('관측 부족', '양쪽 차선', '한쪽 차선', '양쪽 도로 경계', '한쪽 도로 경계')
# Recent and preceding acceleration, CAN flag, near/far signed curvature
# (+left, 1/m), confidence, geometric source, exposure age in seconds.
WIDTH = 8
STATIONS = np.array([2., 7., 12., 6., 13., 20.])
MISSING = (0., 0., 0., 0., 0.)


def _line(line):
    if not 5 <= len(line.x) == len(line.y) <= 128:
        return None
    x, y = np.asarray(list(line.x)), np.asarray(list(line.y))
    if (not np.isfinite([x,y]).all() or np.any(np.diff(x) <= 0.)
            or x[0] > STATIONS.min() or x[-1] < STATIONS.max()):
        return None
    at = np.interp(STATIONS,x,y)
    if np.max(abs(at)) > 32. or np.max(abs(np.diff(at.reshape(2,3),axis=1))) > 15.:
        return None
    return at


def curvature(y):
    """Signed inverse circumradius on each triple. Model Y points right."""
    x = STATIONS.reshape(2,3)
    dx,dy = np.diff(x),np.diff(y.reshape(2,3))
    lengths = np.hypot(dx,dy).prod(1)*np.hypot(dx.sum(1),dy.sum(1))
    return -2.*(dx[:,0]*dy[:,1]-dx[:,1]*dy[:,0])/lengths


def geometry(model):
    """Zero confidence is missing evidence, never a straight-road label."""
    for lanes in (True,False):
        if lanes:
            lines,sd,p = model.laneLines,model.laneLineStds,model.laneLineProbs
            if len(lines)!=4 or len(sd)!=4 or len(p)!=4:
                continue
            indices = (1,2)
        else:
            lines,sd = model.roadEdges,model.roadEdgeStds
            if len(lines)!=2 or len(sd)!=2:
                continue
            indices = (0,1)
        usable=[]
        for j,i in enumerate(indices):
            if lanes:
                if not (.30<=p[i]<=1. and 0.<=sd[i]<=1.2):
                    continue
                confidence = p[i]/(1.+sd[i])
            else:
                if not 0.<=sd[i]<=3.:
                    continue
                confidence = .7/(1.+sd[i]*.5)
            y = _line(lines[i])
            if y is None or not .1 < y[0]*(-1 if j==0 else 1) < (5. if lanes else 15.):
                continue
            usable.append((y,confidence,sd[i]))
        if not usable:
            continue
        if len(usable)==2:
            (left,cl,_),(right,cr,_) = usable
            width = right-left
            if (width.min() < (2.1 if lanes else 3.) or width.max() > (6. if lanes else 25.)
                    or np.ptp(width) > (2.2 if lanes else 10.)
                    or np.max(abs(curvature(left)-curvature(right))) > .045):
                continue
            y,quality,source = (left+right)/2.,min(cl,cr),1 if lanes else 3
        else:
            y,confidence,uncertainty = usable[0]
            if (lanes and confidence<.30) or (not lanes and uncertainty>1.8):
                continue
            quality,source = .6*confidence,2 if lanes else 4
        k = curvature(y)
        if np.max(abs(k)) <= .16:
            return float(k[0]),float(k[1]),float(quality),source
    return MISSING[:4]


class Readings:
    """Individual log segment. Store only scalar sensor and perception data."""
    def __init__(self):
        self.accel = []
        self.road = []
        self.publications = {}
        self.hybrid = False

    def observe_model(self, event):
        m, published = event.modelV2,event.logMonoTime
        t = m.timestampEof
        if not 0 < t <= published or published-t > 200_000_000:
            return
        self.road.append((published,t,m.frameId,m.frameIdExtra,geometry(m)))
        pair = (m.frameIdExtra,m.frameId,t)
        self.publications[pair] = published if pair not in self.publications else 0

    def publication(self, extra, stamp, main, model_ns):
        """The paired study waits for publication. The independent model never does."""
        pub = self.publications.get((extra,main,model_ns),0)
        return pub if (0 < stamp <= pub and pub-stamp <= 200_000_000
                       and abs(stamp-model_ns) <= 20_000_000) else 0


class History:
    def __init__(self, parts):
        accel,observations = [],[]
        for part in parts:
            if len(part) < 7:
                continue
            scene = part[6].scene
            accel.extend(scene.accel)
            wide = {f[1]:f[2] for f in part[3]}
            for pub,t,main,extra,g in scene.road:
                other = wide.get(extra)
                if (part[5].get(main)==t and other and other <= pub and abs(other-t)<=20_000_000):
                    observations.append((pub,min(t,other),g))
        self.accel = sorted(accel)
        self.at = [v[0] for v in self.accel]
        self.road = sorted(observations)
        self.rt = [v[0] for v in self.road]

    def longitudinal(self, stamp, h):
        # Causal fallback from two previous quarter-second speed intervals.
        fallback = (4.*(h[2,0]-h[1,0]),4.*(h[1,0]-h[0,0]),0.)
        i = bisect_right(self.at,stamp-500_000_000)
        j = bisect_right(self.at,stamp)
        window = self.accel[i:j]
        if (not window or window[0][0] > stamp-445_000_000 or stamp-window[-1][0]>55_000_000
                or any(not 0 < b[0]-a[0] <= 55_000_000 for a,b in zip(window,window[1:]))
                or any(not math.isfinite(a) or abs(a)>12. for _,a in window)):
            return fallback
        mid = bisect_right(self.at,stamp-200_000_000)-i
        return (np.mean([a for _,a in window[mid:]]),np.mean([a for _,a in window[:mid]]),1.)

    def sample(self, stamp, h):
        g = MISSING
        i = bisect_right(self.rt,stamp)-1
        if i>=0:
            _,exposure,shape = self.road[i]
            age = (stamp-exposure)*1.e-9
            if 0 <= stamp-exposure <= 200_000_000 and shape[2]>0:
                g = (*shape,age)
        a,b,flag = self.longitudinal(stamp,h)
        return np.array([np.clip(a,-12.,12.),np.clip(b,-12.,12.),flag,*g],float)


def validate(rows, n):
    if (rows.shape!=(n,WIDTH) or not np.isfinite(rows).all()
            or np.any(abs(rows[:,:2])>12.) or not np.isin(rows[:,2],[0,1]).all()
            or np.any(abs(rows[:,3:5])>.16) or np.any((rows[:,5]<0)|(rows[:,5]>1))
            or not np.isin(rows[:,6],range(len(SOURCES))).all()
            or np.any((rows[:,5]==0)!=(rows[:,6]==0))
            or np.any(rows[rows[:,5]==0,3:]!=0)
            or np.any((rows[:,7]<0)|(rows[:,7]>.20))):
        raise ValueError('가감속 또는 전방 도로 관측값 오류')
    return rows
