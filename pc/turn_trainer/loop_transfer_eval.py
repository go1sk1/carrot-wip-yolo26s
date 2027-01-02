"""Out-of-drive measurements of the existing PC v5, manual fit and shared fit."""
from __future__ import annotations

import numpy as np

import balance_targets as geometry
import k5_loss
import k5_study
import loop_transfer as tr
import turn_models as models
import turn_path


def predict(net,d,joint):
    path=models.predict(models.FUSION,net,tr.inputs(d,joint))[0]
    if path.shape!=d['y'].shape or not np.isfinite(path).all():
        raise ValueError('분리 검증에서 경로를 계산하지 못했습니다.')
    return path


def prepare(rows,cases,check):
    # Cache only deterministic out-of-drive proposals. Never cache a fitted
    # correction or use a previous correction as the prior for the next run.
    seen=np.zeros(len(rows['id']),bool)
    result=[]
    for mask,net in cases:
        check()
        if (mask.dtype!=bool or mask.shape!=seen.shape or not mask.any()
                or (seen&mask).any() or set(rows['route'][mask])&set(rows['route'][~mask])
                or set(rows['id'][mask])&set(rows['id'][~mask])):
            raise ValueError('평가 주행을 통째로 분리해야 합니다.')
        train=tr.take(rows,~mask)
        trial=tr.take(rows,mask)
        result.append((net,train,tr.proposals(train,check),trial))
        seen|=mask
    if not seen.all():
        raise ValueError('분리 검증에서 빠진 회전이 있습니다.')
    return result,tr.proposals(rows,check)


def _mean(ids,values):
    return float(tr._turn_mass(ids)@values)


def score(d,pred,*,both_sides=True):
    """Same-frame comparisons on common support. Report changes of support."""
    st=geometry.station(d['x'])
    def offset(path):
        return geometry.offset(d['paired'],path,st,d['side'])
    label=offset(d['y'])
    target=d['y'][:,1]
    out={k:offset(v) for k,v in pred.items()}
    available=np.isfinite(label)
    valid=available & np.isfinite(list(out.values())).all(0)
    ids=d['id']
    sides=d['side']
    if not valid.any() or (both_sides and set(sides[valid])!={-1,1}):
        raise ValueError('양방향의 유효한 공통 거리 표본이 부족합니다.')
    result=dict(samples=len(ids),turns=len(set(ids)),eligible=int(available.sum()),
                compared=int(valid.sum()),compared_turns=len(set(ids[valid])))
    by_drive=[]
    for route in np.unique(d['route']):
        pick=valid&(d['route']==route)
        if not pick.any():
            raise ValueError('공통 거리 표본이 없는 주행이 있습니다.')
        by_drive.append(pick)
    masks=dict(arc=valid,left=valid&(sides==-1),right=valid&(sides==1))
    errors={k:abs(values-label)*1000 for k,values in out.items()}
    for name,err in errors.items():
        row={k:(_mean(ids[m],err[m]) if m.any() else None) for k,m in masks.items()}
        one=np.linalg.norm(pred[name][:,1]-target,axis=1)*1000
        row.update(one=_mean(ids,one),p95=float(np.percentile(err[valid],95)),
                   drives=[_mean(ids[m],err[m]) for m in by_drive],
                   coverage=int((np.isfinite(err)&available).sum()))
        result[name]=row
    for ref in ('current','manual'):
        delta=errors['combined'][valid]-errors[ref][valid]
        turns=np.unique(ids[valid])
        gains=np.array([delta[ids[valid]==i].mean() for i in turns])
        # These are development diagnostics, not an independent road test.
        result['versus_'+ref]=dict(wins=int((gains<0).sum()),losses=int((gains>0).sum()),
                                   worst_turn=float(gains.max()),best_turn=float(gains.min()))
    return result


def compare_paths(rows,pred):
    """Two geometric thresholds from the observer. No timing or control vote."""
    st=geometry.station(rows['x'])
    gaps={}
    for name in tr.MODES:
        gaps[name]=np.stack([geometry.offset(rows['paired'],pred[mode][name],st,rows['side'])
                             for mode in ('solo','joint')])
    valid=np.isfinite(list(gaps.values())).all((0,1))
    decisions={}
    for name,(a,b) in gaps.items():
        matched=valid&(abs(a)>.18)&(abs(b)>.09)&(a*b>0.)
        decisions[name]=np.where(matched,np.sign(b),0.)
    before=decisions['current']
    after=decisions['combined']
    return dict(compared=int(valid.sum()),current=int(np.count_nonzero(before)),
                manual=int(np.count_nonzero(decisions['manual'])),combined=int(np.count_nonzero(after)),
                gained=int(((before==0)&(after!=0)).sum()),lost=int(((before!=0)&(after==0)).sum()),
                reversed=int((before*after<0).sum()))


def cross_validate(prepared,virtual,check):
    records=[]
    pred={key:{name:[] for name in (*tr.MODES,'native')} for key in ('solo','joint')}
    for net,train,parent,trial in prepared:
        check()
        models_by_mode=tr.calibrated(net,train,parent,virtual,check)
        records.append(trial)
        for key,paths in pred.items():
            for name,n in models_by_mode.items():
                paths[name].append(predict(n,trial,key=='joint'))
            paths['native'].append(trial['paired'])
    rows={k:np.concatenate([r[k] for r in records]) for k in records[0]}
    paths={k:{name:np.concatenate(p) for name,p in values.items()} for k,values in pred.items()}
    return {k:score(rows,v) for k,v in paths.items()},compare_paths(rows,paths)


def flags(scores):
    """Reasons the simulation contribution has not shown consistent benefit."""
    problems=[]
    for mode,s in scores.items():
        c=s['combined']
        if (s['compared_turns']!=s['turns'] or c['coverage']<s['current']['coverage']
                or c['coverage']<s['manual']['coverage']):
            problems.append(mode+'.coverage')
        for other in ('current','manual'):
            b=s[other]
            for k in ('arc','one','left','right','p95'):
                if c[k]>=b[k]:
                    problems.append(f'{mode}.{other}.{k}')
            if any(x>y for x,y in zip(c['drives'],b['drives'],strict=True)):
                problems.append(f'{mode}.{other}.drive')
    return problems


def impact(net,combined,rows):
    """In-sample sensitivity only. Do not score this as held-out accuracy."""
    gate=turn_path.probability(net['path'],rows['x'])
    result=dict(gate_median=float(np.median(gate)),gate_max=float(gate.max()))
    for mode in ('solo','joint'):
        current=predict(net,rows,mode=='joint')
        trial=predict(combined,rows,mode=='joint')
        mm=np.linalg.norm(current-trial,axis=2)*1000
        result[mode]=dict(moved_1mm=int((mm[:,1]>=1.).sum()),p50=float(np.median(mm[:,1])),
                          p95=float(np.percentile(mm[:,1],95)),peak=float(mm.max()))
    return result


def compare_variants(winner,rows,prepared,virtual,check,*,controls=None,field=None):
    folds,all_proposals=prepared
    if controls is None:
        scores,agreement=cross_validate(folds,virtual,check)
        variants=tr.calibrated(winner,rows,all_proposals,virtual,check)
        steering=dict(status='unavailable',problems=['no_windows'])
    else:
        weight=k5_loss.virtual_weights(virtual,check)
        # Seal the full fit independently of held-out and follow-up scores.
        variants,detail=k5_loss.fit(winner,rows,all_proposals,virtual,check,weight,controls,field=field)
        held,paths,steering=k5_study.validate(folds,virtual,controls,check,weight,field=field)
        scores={key:score(held,values) for key,values in paths.items()}
        agreement=compare_paths(held,paths)
        steering['fit']=detail
    report=dict(scores=scores,agreement=agreement,unresolved=flags(scores),impact=impact(winner,variants['combined'],rows),
                drives=len(set(rows['route'])),folds=len(folds),turns=len(set(rows['id'])),
                left_turns=len(set(rows['id'][rows['side']==-1])),samples=len(rows['id']),
                virtual_turns=len(set(virtual['id'])),virtual_samples=len(virtual['id']))
    if controls is not None and (not detail.get('qualified') or not all(
            part.get('qualified') for part in steering['folds'])):
        steering['problems'].append('training_response')
    if 'field' in variants:
        report['field_impact']=impact(winner,variants['field'],rows)
    if field is not None:
        # Store the aggregate with the hashed receipt for resumable training.
        report['field']=dict(field)
    report['steering']=steering
    report['unresolved'].extend('k5.'+p for p in steering['problems'])
    return variants,report


def experiment(winner,rows,prepared,virtual,check):
    variants,report=compare_variants(winner,rows,prepared,virtual,check)
    return variants['combined'],report
