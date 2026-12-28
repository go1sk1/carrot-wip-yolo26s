"""Read-only confidence screening on top of the simulator's independent observer.

Scoring code is kept separate from decisions. Never send proposals to a car.
"""
from __future__ import annotations
from collections import Counter
import math

import numpy as np

from course_run import observer
import review_paths

LABELS={'held':'기존 보류','reference':'기준 없음','evidence':'도로 근거 부족',
        'confirmation':'근거 연속성 부족','uncertain':'차이 작음','opposed':'방향 불일치',
        'accepted':'비교용 보정','state':'시각 또는 상태 오류'}
MAX_AGE=.2


def base_path(c,v,side):
    shadow,amount=observer.shadow_path(c,v,side)
    return np.asarray(shadow,float),float(amount)


class Evidence:
    """Require a consistent path difference as well as actual line evidence."""
    def __init__(self,*,gap=observer.MAX_GAP_NS):
        self.gap=gap
        self.reset()

    def reset(self):
        self.start=self.last=self.side=self.frames=0

    def apply(self,native,x,scene,vote,raw,mixed,stamp,*,valid=True):
        side=float(x[11])
        label=int(vote.get('proposal',0))
        # A one-sided road edge alone cannot justify a path adjustment.
        supported=(np.shape(scene)==(8,) and np.isfinite(scene).all()
                   and scene[6] in (1.,2.,3.) and .10<=scene[5]<=1. and 0<=scene[7]<=MAX_AGE)
        if (not valid or stamp<=0 or (self.last and stamp<=self.last)
                or side not in (-1.,1.) or not observer.eligible(float(x[8]),side)
                or not supported or vote.get('reason') not in ('waiting','shadow')):
            self.reset()
            why='evidence' if not supported else 'state'
            return native.copy(),0.,why if label else 'held'
        if stamp-self.last>self.gap or self.side!=side:
            self.reset()
        if not self.last:
            self.start=stamp
        self.frames+=1
        self.last,self.side=stamp,side
        if label not in (-1,1):
            return native.copy(),0.,'held'
        if self.frames<3 or stamp-self.start<observer.MIN_EVIDENCE_NS:
            return native.copy(),0.,'confirmation'
        prior,amount=base_path(native,vote,int(side))
        if not amount:
            return native.copy(),0.,'reference'
        station=vote['station']
        independent=observer.offset(native,raw,station,side)
        combined=observer.offset(native,mixed,station,side)
        if independent is None or combined is None:
            return native.copy(),0.,'reference'
        votes=np.array((independent,combined,vote['joint_m'],vote['independent_m']))*label
        support=float(np.min(votes))
        if support<=0.:
            return native.copy(),0.,'opposed'
        # Cross-check agreement at a common arc length. Increase the margin
        # at longer distances, with weak geometry or model disagreement.
        margin=.055+.055*(station/12.)**2+.045*(1.-scene[5])
        margin+=min(.12,.15*float(np.std(votes)))
        if support<=margin:
            return native.copy(),0.,'uncertain'
        fraction=min(1.,.25*(support-margin)/abs(amount))
        output=native+(prior-native)*fraction
        if not math.isfinite(fraction) or not np.isfinite(output).all():
            return native.copy(),0.,'state'
        return output,float(fraction*amount),'accepted'


def timestamps(case,data):
    """Simulation clock only. Match the same exposure and fixed 30 ms publication lag."""
    stamp=(data['tick']+1)*50_000_000
    n=len(stamp)
    return dict(data,stamp_ns=stamp,model_ns=stamp,published_ns=stamp+30_000_000,
                hybrid=np.ones(n,bool),side=np.full(n,-case.sign),id=np.repeat(case.name,n),
                new=data['motion'])


def observations(rows,raw,mixed,*,dense=False):
    """Build both copies in time order without indexing future measurements."""
    delay=110_000_000 if dense else observer.MAX_GAP_NS
    voter=observer.Observer(max_gap_ns=delay)
    gate=Evidence(gap=delay)
    last=None
    out=[]
    for i,key in enumerate(rows['id']):
        if key!=last:
            voter.reset()
            gate.reset()
        last=key
        x,c=rows['x'][i],rows['comma'][i]
        a,b,p=[int(rows[k][i]) for k in ('stamp_ns','model_ns','published_ns')]
        matched=bool(rows['hybrid'][i])
        v=voter.observe(a,b,p,p,x,rows['turn_context'][i],c,rows['new'][i],rows['joint'][i],matched=matched)
        old,peak=base_path(c,v,int(x[11]))
        new,step,reason=gate.apply(c,x,rows['scene'][i],v,raw[i],mixed[i],a,valid=matched)
        out.append((old,new,v,peak,step,reason))
    return out


def evaluate(rows,raw,mixed,*,dense=False):
    """Score actual displacements of detached polylines, including holds."""
    observed=observations(rows,raw,mixed,dense=dense)
    previous=[]
    current=[]
    for i,(old,new,v,peak,step,reason) in enumerate(observed):
        side=int(rows['side'][i])
        d=v.get('station')
        base=rows['comma'][i]
        def project(path):
            return observer.offset(base,path,d,side) if d else None
        desired=project(rows['y'][i])
        achieved=project(old)
        final=project(new)
        previous.append(dict(v,peak=peak,desired=desired,achieved=achieved))
        current.append(dict(v,peak=step,reason=reason,desired=desired,achieved=final,
                            proposal=v['proposal'] if step else 0,original=v['proposal']))
    return dict(old=np.stack([e[0] for e in observed]),adjusted=np.stack([e[1] for e in observed]),
                events=current,before=previous)


def results(evaluation,rows,use=None):
    if use is None:
        use=np.ones(len(rows['id']),bool)
    old=evaluation['before']
    events=evaluation['events']
    counts=review_paths.counts
    before=counts(old,rows,use)
    after=counts(events,rows,use)
    fixed=counts(events,rows,use,stage='original')
    return dict(original=before,selected=after,common=fixed,
                reasons=dict(Counter(e['reason'] for i,e in enumerate(events) if use[i] and e['original'])))


def compare(data):
    """Aggregate across both directions and adjustment kinds with the actual denominator."""
    v=list(data.values())
    item={k:sum(e[k] for e in v) for k in ('n','better','worse','evaluated','neutral','opposite')}
    for name in ('before','after'):
        item[name]=(sum(e['evaluated']*(e[name] or 0.) for e in v)/item['evaluated']
                    if item['evaluated'] else None)
    item['worst_increase']=max((e['worst_increase'] or 0.) for e in v)
    return item
