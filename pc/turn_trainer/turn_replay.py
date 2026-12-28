"""Pair three read-only observers on an identical chronological PC replay."""
from __future__ import annotations

import numpy as np

import course_run
import turn_observer as installed
import turn_observer_130 as historical
import turn_consistency as refined


BRANCH='af74b9132a1149a705211636e92bb772da5ed573'
VOTER='d96b3f38529a532d3e37b486ff04bf48718354c8fddac0d50e3cad41a6b46eae'
REFERENCE='47fc82bfce114c22d73ba2be14dad673600741cc'
OLDER='기존 v5 제한 보정'
NEWER='기기판 v5 모의 보정'
PROPOSED='PC 보완판 모의 보정'
VERSIONS=('prior','vehicle','refined')


def prepare(data,records):
    return dict(data,
                stamp_ns=np.array([q[1]['stamp_ns'] for q in records],np.int64),
                model_ns=np.array([q[1]['model_ns'] for q in records],np.int64),
                published_ns=np.array([q[1]['published_ns'] for q in records],np.int64),
                hybrid=np.array([bool(q[1]['hybrid']) for q in records]))


def votes(rows,forecast):
    """Only past samples enter the vote. The camera/actuator gates of a car
    cannot be inferred here. Manual replay always means hypothetical eligibility.
    """
    names=VERSIONS
    observers=[(version,version.Observer()) for version in (historical,installed)]
    paths={k:np.array(forecast['comma'],dtype=float,copy=True) for k in names}
    screen=refined.EntryCheck()
    order=np.lexsort((rows['stamp_ns'],rows['id']))
    events=[None]*len(order)
    key=None
    for i in order:
        if key!=rows['id'][i]:
            screen.reset()
            for _,observer in observers:
                observer.reset()
        key=rows['id'][i]
        stamp,model,pub=(int(rows[k][i]) for k in ('stamp_ns','model_ns','published_ns'))
        x,guide=rows['x'][i],rows['scene'][i]
        native,motion,joint=(forecast[k][i] for k in ('comma','motion','joint'))
        matched=(bool(rows['hybrid'][i]) and np.isfinite(guide).all() and
                 guide[6] in (1.,2.,3.) and 0.<guide[5]<=1. and 0<=guide[7]<=.2)
        side=int(x[11]) if x[11] in (-1.,1.) else 0
        e={'side':side,'station':None,'wanted':None}
        votes=[o.observe(stamp,model,pub,pub,x,rows['turn_context'][i],native,
                         motion,joint,matched=matched) for _,o in observers]
        start=observers[1][1].start
        current=screen.assess(votes[1],start,stamp,x,rows['turn_context'][i],guide,native)
        votes.append(refined.check(current,start,stamp,x,native,rows['turn_context'][i]))
        for name,version,vote in zip(names,(historical,installed,refined),votes):
            result,shift=version.shadow_path(native,vote,side)
            if not shift:
                result=native
            elif (side==0 or not matched or vote['reason']!='shadow' or
                  not np.isfinite(result).all() or
                  np.max(np.linalg.norm(result-native,axis=1))>installed.MAX_SHIFT_M+1.e-8):
                raise ValueError('경로 복사본의 이동 범위를 확인하세요.')
            paths[name][i]=result
            if shift:
                if e['station'] is not None and abs(e['station']-vote['station'])>1e-7:
                    raise ValueError('비교 거리 불일치')
                e['station']=float(vote['station'])
            e[name]=dict(reason=vote['reason'] if matched else 'input',shift=float(shift))
        events[i]=e
    return paths,events


def evaluate(rows,forecast):
    """Only this second pass is allowed to access the human future path."""
    paths,events=votes(rows,forecast)
    for i,e in enumerate(events):
        d=e['station']
        if d is None:
            continue
        native=forecast['comma'][i]
        e['wanted']=installed.offset(native,rows['y'][i],d,e['side'])
        for k,path in paths.items():
            e[k]['actual']=installed.offset(native,path[i],d,e['side'])
    return paths,events


def counts(events,ids):
    """Score all eligible points from all versions, including holds on a shared set."""
    active=[(i,e) for i,e in enumerate(events) if e['station'] is not None]
    common=[(i,e) for i,e in active if e['wanted'] is not None and
            all(e[k]['actual'] is not None for k in VERSIONS)]
    result=dict(union=len(active),comparable=len(common),turns=len({str(ids[i]) for i,_ in common}))
    if common:
        result['original']=float(np.mean([abs(q['wanted']) for _,q in common]))
    for k in VERSIONS:
        after=[abs(e['wanted']-e[k]['actual']) for _,e in common]
        delta=np.asarray([abs(e['wanted'])-err for (_,e),err in zip(common,after)])
        result[k]=dict(active=sum(bool(e[k]['shift']) for _,e in active),
                       more=sum(e[k]['shift']>0. for _,e in common),
                       less=sum(e[k]['shift']<0. for _,e in common),
                       better=int((delta>1e-6).sum()),worse=int((delta< -1.e-6).sum()),
                       fixed_m=float(np.mean(after)) if after else None,
                       worst_m=float(max(0.,-delta.min())) if after else None)
    return result
