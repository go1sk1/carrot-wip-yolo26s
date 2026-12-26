"""Camera tracks and explicitly provisional lane-entry annotations for PC replay."""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import math
import numpy as np

# C3X K5 wide camera. Raw 1928x1208, preview 384x240 (pinhole approximation).
F=567.*384/1928
HORIZONS=(.5,1.,2.)
LABELS={'enter':'진입','pass':'비진입','skip':'제외','review':'확인 필요'}
FEATURES=('방향','경계 간격','중심 위치','차로 폭','화면 X','화면 Y','차량 폭','차량 높이',
          '신뢰도','대형','이륜','자차 속도','요레이트','조향각','방향지시','레이더 대응',
          '레이더 거리','상대 속도','횡위치','횡속도','경계 변화','중심 변화','크기 변화','시간차')


def rotation(angles):
    a,b,c=angles
    x,y,z=map(math.cos,(a,b,c))
    u,v,w=map(math.sin,(a,b,c))
    return np.array([[z*y,z*v*u-w*x,z*v*x+w*u],
                     [w*y,w*v*u+z*x,w*v*x-z*u],[-v,y*u,y*x]])


def project(row):
    if not row['cal'] or not row['lanes']:
        return None
    rot=rotation(row['cal'][3:])@rotation(row['cal'][:3])
    lines=[]
    for pts in row['lanes']:
        xyz=np.asarray(pts)@rot.T
        if np.min(xyz[:,0])<1:
            return None
        xy=xyz[:,1:]/xyz[:,:1]*F+[192,120]
        stop=np.where(np.diff(xy[:,1])>=0)[0]
        if len(stop):
            xy=xy[:int(stop[0])+1]
        if len(xy)<4:
            return None
        lines.append(xy[::-1])
    return lines


def boundary(lines,y):
    if not lines or any(y<l[0,1] or y>l[-1,1] for l in lines):
        return None
    left,right=[float(np.interp(y,l[:,1],l[:,0])) for l in lines]
    if not 12<right-left<180 or not 0<left<right<384:
        return None
    return (left+right)/2,right-left


def overlap(a,b):
    area=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return area/max(1.,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area)


def link(tracks,boxes):
    # A near tie is a broken observation, never permission to swap vehicle identities.
    candidates=[]
    for i,track in enumerate(tracks):
        a=track[-1][1]
        w,h=a[2]-a[0],a[3]-a[1]
        dx=dy=0.
        if len(track)>1:
            prev=track[-2][1]
            dx=(a[0]+a[2]-prev[0]-prev[2])*.4
            dy=(a[3]-prev[3])*.8
        pred=[a[0]+dx,a[1]+dy,a[2]+dx,a[3]+dy]
        for j,b in enumerate(boxes):
            if (a[5]==3)!=(b[5]==3) or not .56<(b[2]-b[0])/w<1.8 or not .56<(b[3]-b[1])/h<1.8:
                continue
            score=.7*overlap(pred,b)+.3*overlap(a,b)
            if score>=.32:
                candidates.append((score,i,j))
    pairs={}
    used=set()
    for score,i,j in sorted(candidates,reverse=True):
        if i in pairs or j in used:
            continue
        if any((i==u or j==v) and (i,j)!=(u,v) and s>=score-.06 for s,u,v in candidates):
            continue
        pairs[i]=j
        used.add(j)
    return pairs,used


def tracks(rows):
    active=[]
    for row in rows:
        boxes=row['boxes']
        if active and not .18<=row['t']-active[0][-1][0]['t']<=.36:
            yield from active
            active=[]
        pairs,used=link(active,boxes)
        new=[]
        for i,group in enumerate(active):
            if i in pairs:
                group.append((row,boxes[pairs[i]]))
                new.append(group)
            else:
                yield group
        active=new+[[(row,b)] for j,b in enumerate(boxes) if j not in used]
    yield from active


def radar_match(row,x,width):
    # yRel is positive to the left. Require both range and bearing agreement.
    # Do not inject a radar hit when multiple targets are plausible.
    candidates=[]
    for rid,d,y,v,vy in row['radar']:
        dist=d+1.52
        if not 2.5<=dist<=45 or not .8<width*dist/F<5.2 or row['car'][0]+v<-.5:
            continue
        center=192-F*y/dist+F*(row['cal'][2]+row['cal'][5])
        err=abs(x-center)/max(width,10.)
        if err<.38:
            candidates.append((err,rid,d,y,v,vy))
    candidates.sort()
    if not candidates or len(candidates)>1 and candidates[1][0]-candidates[0][0]<.12:
        return None
    return candidates[0][1:]


@dataclass
class Point:
    frame: int
    t: float
    box: list
    speed: float
    yaw: float
    steering: float
    blinker: int
    lane: float
    center: float
    radar: tuple|None

    @property
    def width(self):
        return self.box[2]-self.box[0]

    def gap(self,side):
        return self.center*side-.5-self.width/(2*self.lane)


def points(group,lines):
    block=[]
    for row,b in group:
        lane=boundary(lines[row['i']],b[3])
        v,yaw,steer,blink=row['car']
        if (not lane or abs(yaw)>.085 or blink or abs(steer)>45 or
            b[0]<2 or b[2]>382 or b[3]>208 or b[2]-b[0]<10):
            if block:
                yield block
            block=[]
            continue
        mid,w=lane
        cx=(b[0]+b[2])/2
        p=Point(row['i'],row['t'],b,v,yaw,steer,blink,w,(cx-mid)/w,radar_match(row,cx,b[2]-b[0]))
        if block and (abs(block[-1].center-p.center)>.42 or not .53<w/block[-1].lane<1.9):
            yield block
            block=[]
        block.append(p)
    if block:
        yield block


def features(seq,side):
    # No prior frame outside this window, future information, event index or label.
    out=[]
    prev=seq[0]
    for p in seq:
        a,b,c,d,conf,kind=p.box
        _,dist,y,v,vy=p.radar or (0,0.,0.,0.,0.)
        dt=p.t-prev.t
        row=[side,p.gap(side),p.center*side,p.lane/100.,(a+c)/768.,d/240.,
             p.width/100.,(d-b)/100.,conf,int(kind in (5,7)),int(kind==3),p.speed,p.yaw,
             p.steering,p.blinker,int(p.radar is not None),dist,v,y,vy,
             p.gap(side)-prev.gap(side),side*(p.center-prev.center),p.width/prev.width-1.,dt]
        out.append(row)
        prev=p
    return np.asarray(out,np.float32)


def classify(block,side):
    """Weak label only. A sustained overlap plus inward movement is a review candidate."""
    g=np.asarray([p.gap(side) for p in block])
    center=np.asarray([side*p.center for p in block])
    # Median-filter the *labels*, never the model inputs.
    for i in range(4,len(block)-1):
        if (max(g[i],g[i+1])<=-.10 and min(center[i],center[i+1])>-.28 and
            np.median(g[max(0,i-9):i-2])>.015 and
            np.median(center[max(0,i-9):i-2])-max(center[i],center[i+1])>.13):
            return 'enter',i
    pos=int(np.argmin(g[4:]))+4
    if block[-1].t-block[3].t>=2 and np.min(g)>-.025 and np.max(center)-np.min(center)<.55:
        return 'pass',pos
    return 'review',pos


def scenes(meta):
    rows=meta['rows']
    lines={r['i']:project(r) for r in rows}
    for group in tracks(rows):
        if len(group)<6:
            continue
        for block in points(group,lines):
            if len(block)<6:
                continue
            side=1 if block[0].center>0 else -1
            if (not .48<side*block[0].center<1.75 or block[0].gap(side)<-.06 or
                min(p.gap(side) for p in block)>.55 or max(p.speed for p in block)<1.0):
                continue
            kind,mark=classify(block,side)
            if kind=='review' and min(p.gap(side) for p in block)>.09 and len(block)<12:
                continue
            first=block[0]
            key=sha256(repr((meta['source'],first.frame,first.box)).encode()).hexdigest()[:32]
            yield key,block,side,kind,mark


def windows(block,side,label,mark):
    if label not in ('enter','pass') or not 4<=mark<len(block):
        return []
    result=[]
    for i in range(3,len(block)):
        p=block[i]
        if side*p.center<.45 or not -.095<=p.gap(side)<=.64:
            continue
        entry=block[mark].t-p.t if label=='enter' else math.inf
        if entry<=0 or entry>2. and block[-1].t-p.t<2.:
            continue
        y=[int(entry<=h+1e-6) for h in HORIZONS]
        result.append((i,y))
    # Keep the last two seconds before the crossing and a few early negatives.
    pos=[w for w in result if w[1][-1]]
    neg=[w for w in result if not w[1][-1]]
    if len(neg)>6:
        neg=[neg[i] for i in np.linspace(0,len(neg)-1,6,dtype=int)]
    return neg+pos
