"""Paired PC scoring on held-out drives and the untouched virtual road bank."""
from __future__ import annotations

import numpy as np

import balance_targets as targets
import course_run
import road_metrics as road
import turn_models as tm
import turn_motion
import turn_observer as observer
import turn_path

NAMES={'comma':'콤마 단독','previous':'기존 v5','small':'120코스 균형 학습',
       'expanded':'1,200코스 비중 조정 전','merged':'1,200코스 균형 학습'}
PHASES={'main':'회전 중','before':'진입','exit':'복귀','all':'전체'}
DIMENSIONS=('position1','position3','lateral3','distance3','station','wheel1')


def predict(net,rows,check=lambda:None):
    """Both paths from a shared encoder, identical to two turn_models.predict calls."""
    x=rows['x']
    parent={k:v for k,v in net.items() if k not in ('path','motion')}
    out={'solo':np.empty((len(x),6,2)),'joint':np.empty((len(x),6,2)),
         'wheel':np.empty((len(x),6))}
    for start in range(0,len(x),1024):
        check()
        sl=slice(start,start+1024)
        f=tm.inputs(rows,sl)
        p,out['wheel'][sl]=tm.predict(tm.FUSION,parent,f)
        z=turn_path.direct(net['path'],net,f)
        w=turn_path.probability(net['path'],f['x'])[:,None,None]
        for key,inputs in (('solo',f),('joint',dict(f,paired=rows['paired'][sl]))):
            path=turn_motion.predict(net['motion'],inputs,p)
            out[key][sl]=w*z+(1.-w)*path
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError('경로 또는 핸들각 출력 오류')
    return out


def _mean(values,ids):
    valid=np.isfinite(values)
    if not valid.any():
        return None
    groups=np.unique(ids[valid],return_inverse=True)[1]
    result=np.bincount(groups,weights=values[valid])/np.bincount(groups)
    return float(result.mean())


def _diffs(rows,preds,labels,key,check):
    truth=rows['y']
    n=len(truth)
    names=('comma',*preds)
    errors={name:np.full((n,len(DIMENSIONS)),np.nan) for name in names}
    d=targets.station(rows['x'])
    side=labels['side']
    for start in range(0,n,1024):
        check()
        idx=slice(start,start+1024)
        p={'comma':rows['paired'][idx]}
        p.update({k:z[key][idx] for k,z in preds.items()})
        common=road.measure(truth[idx],p,optional=('comma',))
        for name,path in p.items():
            err=errors[name]
            position=np.linalg.norm(path-truth[idx],axis=2)
            fields=common['paths'][name]
            err[idx,:2]=position[:,[1,5]]
            err[idx,2]=fields['lateral_m'][:,-1]
            err[idx,3]=fields['equal_distance_m'][:,-1]
            err[idx,4]=abs(targets.offset(p['comma'],path,d[idx],side[idx])-labels['metres'][idx])
            angle=rows['equiv'][idx] if name=='comma' else preds[name]['wheel'][idx,1]
            err[idx,5]=abs(angle-rows['wheel_deg'][idx,1])
    return errors


def _breakdown(diff,ids,masks):
    common=np.logical_and.reduce([np.isfinite(d) for d in diff.values()])
    result={}
    for group,use in masks.items():
        n=int(use.sum())
        if not n:
            continue
        valid=use[:,None]&common
        values={}
        for name,err in diff.items():
            values[name]={k:_mean(err[ok,i],ids[ok])
                          for i,(k,ok) in enumerate(zip(DIMENSIONS,valid.T))}
        result[group]=dict(rows=n,turns=int(len(np.unique(ids[use]))),
                           counts=dict(zip(DIMENSIONS,valid.sum(0).tolist())),values=values)
    return result


def evaluate(rows,preds,check=lambda:None):
    """Use all paired frames without changing class frequencies during scoring."""
    label=targets.labels(rows)
    ids=rows['id']
    ok=np.isfinite(rows['paired']).all((1,2))
    valid=rows.get('phase',np.full(len(ids),'main'))=='main'
    phase=valid&ok
    masks={'all':ok,'main':phase}
    if 'phase' in rows:
        masks.update({k:ok&(rows['phase']==k) for k in ('before','exit')})
    for name,axis in (('hand','steering'),('path','path')):
        for k,code in (('under',1),('over',-1),('near',0),('missing',2)):
            masks[name+'_'+k]=phase&(label[axis]==code)
    for key,sign in (('left',-1),('right',1)):
        masks[key]=phase&(rows['side']==sign)
    speed=rows['x'][:,8].astype(float)*3.6
    masks.update(slow=phase&(speed<20.),medium=phase&(speed>=20.)&(speed<35.),fast=phase&(speed>=35.))
    detail={str(i):phase&(ids==i) for i in np.unique(ids[phase])}
    out=dict(rows=len(ids),paired=int(ok.sum()),turns=int(len(np.unique(ids))),
             drives=len(np.unique(rows['route'])) if 'route' in rows else None)
    for key in ('joint','solo'):
        diff=_diffs(rows,preds,label,key,check)
        out[key]=_breakdown(diff,ids,masks)
        if key=='joint':
            out['by_id']=_breakdown(diff,ids,detail)
    return out


def proposals(rows,preds,check=lambda:None):
    """Score detached copies only, with identical input gates and capture cadence.

    There are no lateral-authority, steering-torque, or control-acceptance labels
    here. An unrecorded curvature must not be invented to infer a missing signal.
    """
    models=('previous','merged')
    n=len(rows['x'])
    stamps=rows.get('stamp_ns',np.arange(1,n+1,dtype=np.int64)*50_000_000)
    pubs=rows.get('published_ns',stamps+30_000_000)
    targets_ns=rows.get('model_ns',stamps)
    valid=rows.get('hybrid',np.ones(n,bool))
    flags={name:observer.Observer() for name in models}
    events=[]
    key=last=None
    attempted=matched_count=0
    undecided=0
    for j,i in enumerate(np.lexsort((stamps,rows['id']))):
        if j%256==0:
            check()
        tick=int(stamps[i])
        if key!=rows['id'][i]:
            last=None
            key=rows['id'][i]
            for voter in flags.values():
                voter.reset()
        if last is not None and tick-last<165_000_000:
            continue
        attempted+=1
        last=tick
        x,ctx,scene=rows['x'][i],rows['turn_context'][i],rows['scene'][i]
        stamp,pub=int(targets_ns[i]),int(pubs[i])
        p=rows['paired'][i]
        side=int(x[11]) if x[11] in (-1.,1.) else 0
        ok=(bool(valid[i]) and side!=0 and np.isfinite(p).all() and
            scene[6] in (1.,2.,3.) and 0.<scene[5]<=1. and 0<=scene[7]<=.2)
        if not ok:
            for voter in flags.values():
                voter.reset()
            continue
        matched_count+=1
        d=min(12.,float(x[8])*1.7)
        row={}
        active=False
        for k,voter in flags.items():
            vote=voter.observe(tick,stamp,pub,pub,x,ctx,p,preds[k]['solo'][i],
                               preds[k]['joint'][i],matched=True)
            path,shift=observer.shadow_path(p,vote,side)
            if shift:
                if np.max(np.linalg.norm(path-p,axis=1))>observer.MAX_SHIFT_M+1.e-8:
                    raise ValueError('비교 경로 이동 범위 오류')
                active=True
            row[k]=(float(shift),observer.offset(p,path,d,side) if shift else 0.)
        if not active:
            continue
        wanted=observer.offset(p,rows['y'][i],d,side)
        if wanted is None or any(r[1] is None for r in row.values()):
            undecided+=1
        else:
            events.append((int(key),wanted,row))
    result=dict(attempted=attempted,evidence=matched_count,unscored=undecided,
                comparable=len(events),turns=len({i for i,_,_ in events}))
    result['comma']=float(np.mean([abs(g) for _,g,_ in events])) if events else None
    for k in models:
        after=[abs(g-r[k][1]) for _,g,r in events]
        diff=np.array([abs(g)-a for (_,g,_),a in zip(events,after)])
        active=np.array([r[k][0] for _,_,r in events])
        result[k]=dict(added=int((active>0).sum()),released=int((active<0).sum()),
                       stayed=int((active==0).sum()),better=int((diff>1.e-6).sum()),
                       worse=int((diff< -1.e-6).sum()),mean=float(np.mean(after)) if after else None,
                       worst=max(0.,float(-diff.min())) if len(diff) else None)
        for action,mask in (('added',active>0),('released',active<0)):
            result[k][action+'_better']=int((mask&(diff>1.e-6)).sum())
            result[k][action+'_worse']=int((mask&(diff< -1.e-6)).sum())
    return result
