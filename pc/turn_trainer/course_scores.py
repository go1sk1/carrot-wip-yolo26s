"""Paired scoring for both forecasts and limited lateral changes, in metres."""
from __future__ import annotations

import numpy as np
import road_metrics as road
import course_candidate as model
import course_gate as gate
import course_run as run


def errors(y,paths):
    use=np.isfinite(y).all((1,2))
    for path in paths.values():
        use&=np.isfinite(path).all((1,2))
    if not use.any():
        raise ValueError('공통 예측 시점이 없습니다.')
    p={k:v[use] for k,v in paths.items()}
    out={}
    # Each method is sampled on the very same intersection of observed arc lengths.
    for i in range(0,int(use.sum()),1000):
        sl=slice(i,i+1000)
        true=y[use][sl]
        part={k:v[sl] for k,v in p.items()}
        geometry=road.measure(true,part)
        for key,q in part.items():
            g=geometry['paths'][key]
            error=np.linalg.norm(q-true,axis=-1)
            a=np.column_stack([error[:,1::2],g['lateral_m'][:,1::2],g['equal_distance_m'][:,1::2],
                               g['longitudinal_m'][:,1::2]])
            out.setdefault(key,[]).append(a)
    for key,values in out.items():
        m=np.full((len(y),12),np.nan)
        m[use]=np.vstack(values)
        out[key]=m
    return use,out


def _means(v):
    valid=np.isfinite(v)
    return [float(np.mean(u[m])) if m.any() else None for u,m in zip(v.T,valid.T)]


def summary(v,groups,match):
    if not np.any(match):
        return {}
    a=v[match]
    ids=groups[match]
    unique,group=np.unique(ids,return_inverse=True)
    # A single long bend must not outweigh multiple short ones.
    means=[]
    for i in range(len(unique)):
        means.append(_means(a[group==i]))
    frame=_means(a)
    turns=_means(np.asarray(means,float))
    pct=[float(np.nanpercentile(u,95)) if np.isfinite(u).any() else None for u in a.T]
    def pack(seq):
        return dict(position=seq[:3],lateral=seq[3:6],equal=seq[6:9],longitudinal=seq[9:12])
    return dict(count=len(a),groups=len(unique),frames=pack(frame),turns=pack(turns),p95=pack(pct))


def analysis(rows,raw,mixed,*,dense=False):
    comparison=gate.evaluate(rows,raw,mixed,dense=dense)
    paths=dict(comma=rows['comma'],motion=rows['new'],joint=rows['joint'],mixed=mixed,
               old=comparison['old'],adjusted=comparison['adjusted'])
    use,data=errors(rows['y'],paths)
    use&=np.asarray(rows['hybrid'],bool)
    return dict(mask=use,data=data,comparison=comparison)


def breakdown(rows,measure,scope=None):
    if scope is None:
        scope=np.ones(len(measure['mask']),bool)
    use=scope&measure['mask']
    totals=gate.results(measure['comparison'],rows,use)
    return dict(count=int(scope.sum()),matched=int(use.sum()),turns=len(np.unique(rows['id'][use])),
                forecast={k:summary(v,rows['id'],use) for k,v in measure['data'].items()},
                proposals=totals,displacement={k:gate.compare(totals[k]) for k in ('original','selected','common')})


def events(rows,measure,*,all_frames=False):
    records=[]
    previous=measure['comparison']['before']
    for i,e in enumerate(measure['comparison']['events']):
        if not all_frames and not e.get('original'):
            continue
        x=rows['x'][i]
        item=dict(id=str(rows['id'][i]),index=i,matched=bool(measure['mask'][i]),
                  side=int(rows['side'][i]),speed=float(x[8]*3.6),yaw=float(x[9]),wheel=-float(x[10]),
                  source=int(rows['scene'][i,6]),stamp=int(rows['stamp_ns'][i]),
                  station=e.get('station'),current=e['original'],selected=e['proposal'],
                  original_peak=previous[i]['peak'],peak=e['peak'],status=e['reason'],
                  actual=e['desired'],old=previous[i]['achieved'],new=e['achieved'])
        if 'frame' in rows:
            item['frame']=int(rows['frame'][i])
        records.append(item)
    return records


def simulated(c,records,net,config):
    row=gate.timestamps(c,records)
    raw,mixed=model.forecast(net,config,model.batch(row),row['joint'])
    performance=analysis(row,raw,mixed,dense=True)
    if not np.allclose(performance['comparison']['old'],records['shadow'],atol=1.e-7,rtol=0):
        raise ValueError('기존 시뮬레이션 경로가 재실행과 다릅니다.')
    summary=run.reference_metrics(c,records)
    s=records['states'][records['tick'],6]
    scope=(s>=-2)&(s<=c.length+2)
    return dict(case=c.info(),reference=summary,all=breakdown(row,performance),
                bend=breakdown(row,performance,scope)),row,performance
