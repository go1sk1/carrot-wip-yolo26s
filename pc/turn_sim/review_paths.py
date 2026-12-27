"""Offline comparison of held-out paths. This module is never part of on-device decisions."""
from __future__ import annotations

import base64
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

import road_metrics as road
import turn_observer as observer


def classify(rows, *, dense=False, require_guide=False):
    """Only past or already published observations enter Observer. Score truth afterwards."""
    voter = observer.Observer(max_gap_ns=110_000_000 if dense else observer.MAX_GAP_NS)
    last = None
    estimates = []
    for i,key in enumerate(rows['id']):
        if last!=key:
            voter.reset()
        last = key
        x,guide = rows['x'][i],rows['scene'][i]
        a,b,c = [int(rows[k][i]) for k in ('stamp_ns','model_ns','published_ns')]
        synced = bool(rows['hybrid'][i]) and (not require_guide or int(guide[6]) in (1,2,3))
        native = rows['comma'][i]
        v = voter.observe(a,b,c,c,x,rows['turn_context'][i],native,rows['new'][i],rows['joint'][i],matched=synced)
        side = int(x[11])
        copy,peak = observer.shadow_path(native,v,side)
        estimates.append((v,copy,peak))
    # All decisions have now been made. Only the evaluator can access the withheld future.
    events = []
    for i,(vote,copy,peak) in enumerate(estimates):
        c,side = rows['comma'][i],int(rows['side'][i])
        d = vote.get('station')
        ref = observer.offset(c,rows['y'][i],d,side) if d else None
        achieved = observer.offset(c,copy,d,side) if d else None
        raw = observer.offset(c,rows['joint'][i],d,side) if d else None
        events.append(dict(vote,peak=peak,desired=ref,achieved=achieved,joint=raw))
    return np.stack([p for _,p,_ in estimates]),events


def counts(events,rows,mask,stage='proposal',actual='achieved'):
    results = {}
    for code,name in ((1,'under'),(-1,'over')):
        js = [i for i,e in enumerate(events) if mask[i] and e[stage]==code]
        ok = [i for i in js if events[i]['desired'] is not None and events[i][actual] is not None]
        need = np.asarray([events[i]['desired'] for i in ok])
        applied = np.asarray([events[i][actual] for i in ok])
        delta = abs(need)-abs(need-applied)
        results[name] = dict(n=len(js),evaluated=len(ok),turns=len(np.unique(rows['id'][ok])),
                             above_30=int(np.sum(rows['x'][ok,8]*3.6>30.)),
                             better=int((delta>1.e-6).sum()),worse=int((delta< -1.e-6).sum()),
                             neutral=int((abs(delta)<=1.e-6).sum()),opposite=int((need*code<0.).sum()),
                             before=float(abs(need).mean()) if ok else None,
                             after=float(abs(need-applied).mean()) if ok else None,
                             worst_increase=float(max(0.,-delta.min())) if ok else None)
    return results


def stats(rows):
    keys = [k for k in ('comma','old','old4','new','joint','shadow') if k in rows]
    valid = np.logical_and.reduce([np.isfinite(rows[k]).all(axis=(1,2)) for k in keys])
    target = rows['y'][valid]
    paths = {k:rows[k][valid] for k in keys}
    geometry = road.measure(target,paths)['paths']
    values = {}
    for key,p in paths.items():
        error = np.linalg.norm(p-target,axis=2)
        cross = geometry[key]['lateral_m'][:,-1]
        def score(m):
            if not m.any():
                return None
            return dict(n=int(m.sum()),point_m=error[m][:,1::2].mean(0).tolist(),
                        lateral_m=float(cross[m].mean()),p95_lateral_m=float(np.percentile(cross[m],95)))
        values[key] = dict(all=score(np.ones(len(p),bool)),
                           left=score(rows['side'][valid]<0),right=score(rows['side'][valid]>0))
    return int(valid.sum()),values


def assessment(data,*,dense=False):
    rows = dict(data)
    rows['shadow'],events = classify(rows,dense=dense)
    _,guide = classify(rows,dense=dense,require_guide=True)
    matched,forecast = stats(rows)
    n = len(events)
    masks = {str(k):rows['id']==k for k in np.unique(rows['id'])}
    def summary(mask):
        return dict(side=int(rows['side'][mask][0]),frames=int(mask.sum()),
                    speeds_kph=[float(f(rows['x'][mask,8])*3.6) for f in (np.min,np.max)],
                    proposal=counts(events,rows,mask),guide=counts(guide,rows,mask))
    m = np.ones(n,dtype=bool)
    result = dict(frames=n,paired=matched,turns=len(masks),routes=len(np.unique(rows['route'])),
                  prediction=forecast,confirmed=counts(events,rows,m,'confirmed','joint'),
                  raw_displacement=counts(events,rows,m,'proposal','joint'),
                  limited=counts(events,rows,m),with_guide=counts(guide,rows,m),
                  by_turn={key:summary(use) for key,use in masks.items()},
                  reasons=dict(Counter(e['reason'] for e in events)))
    return result,rows,events


def frame_data(rows,events):
    """Embed only a local thumbnail, anonymous turn number and numeric estimates."""
    output = []
    for i,e in enumerate(events):
        jpeg = str(rows['img'][i])
        if len(jpeg)>200000 or not base64.b64decode(jpeg,validate=True).startswith(b'\xff\xd8'):
            raise ValueError('잘못된 광각 썸네일')
        x = rows['x'][i]
        paths = {k:np.asarray(rows[k][i],float).round(5).tolist()
                 for k in ('comma','old4','new','joint','shadow','y')}
        output.append(dict(id=int(rows['id'][i]),side=int(rows['side'][i]),time=float(rows['sec'][i]),
                           speed=float(x[8]*3.6),hand=float(-x[10]),guide=int(rows['scene'][i,6]),
                           img=jpeg,vote=e,paths=paths))
    return output


def write_report(target,frames,report,simulations):
    for s in simulations:
        if not re.fullmatch(r'[BLR][0-9]{2}[PXMW]?/[0-9]+(?:-[0-9]+)*/시뮬레이션\.html',s['link']):
            raise ValueError('시험 경로 확인 필요')
    page = Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    block = json.dumps(dict(frames=frames,report=report,sims=simulations),ensure_ascii=False,
                       allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    target.write_text(page.replace('/*PAYLOAD*/',block),encoding='utf8')
