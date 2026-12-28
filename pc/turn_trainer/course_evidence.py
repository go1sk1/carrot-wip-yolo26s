"""PC-only paired fixed-trajectory scoring, separate from the simulated drives."""
from __future__ import annotations
import numpy as np

import course_candidate as predictor
import course_gate as gate
import course_learning as learning
import course_run as run
import course_scores as scores
import simulation_link as link
import turn_replay as replay
import turn_return
import turn_progress


def analyze(rows,net=None,*,existing=None,valid=True,dense=True,history=None,advanced=None):
    """Score all predictions on the same support, including every held vote.

    For real rows the caller supplies predictions fitted on the other drives.
    Earlier samples may initialise the release predictor, never a training label.
    """
    rows=dict(rows,route=rows.get('route',rows['id']),new=rows['motion'])
    if net is None:
        raw,mixed=rows['raw'],rows['mixed']
    else:
        raw,mixed=predictor.forecast(net,learning.CONFIG,predictor.batch(rows),rows['joint'])
    if history is None:
        release,activity=turn_return.predict(rows,raw,mixed)
    else:
        release,activity=history
    if advanced is None:
        advanced=turn_progress.predict(rows['x'],rows['scene'],rows['stamp_ns'],rows['route'],
                                       rows['comma'],raw,release,activity)
    paths=dict(comma=rows['comma'],motion=rows['motion'],joint=rows['joint'],mixed=mixed,
               release=release,progress=advanced)
    copies,events=replay.evaluate(rows,paths)
    if existing is None:
        existing=gate.evaluate(rows,raw,mixed,dense=dense)
    paths.update(old=existing['old'],adjusted=existing['adjusted'],vehicle=copies['vehicle'],
                 refined=copies['refined'])
    use,data=scores.errors(rows['y'],paths)
    use&=rows['hybrid'].astype(bool)
    study=scores.breakdown(rows,dict(mask=use,data=data,comparison=existing))
    audit=replay.counts(events,rows['id'])
    return dict(all=study,shadow=audit,valid=valid,phase=turn_return.REV,refinement=turn_progress.REV,
                observer=replay.VOTER,consistency=replay.refined.REV,revision=replay.BRANCH,
                original=replay.REFERENCE,activity=[int(np.count_nonzero(a[use])) for a in activity.T])


def simulated(session,models,net,identity,check,emit):
    """Compute two held-out fixed-vehicle cohorts only on explicit full-suite runs."""
    root=link.plain(session.root/learning.LIBRARY/'기준주행'/run.ENGINE/session.motion)
    groups={}
    total=sum(len(run.courses(group)) for group in ('test','stress'))
    j=0
    for group in ('test','stress'):
        parts=[]
        for ix,c in enumerate(run.courses(group)):
            check()
            folder=link.plain(root/group)
            file=run.cache_file(folder,c)
            def stage(p):
                emit((j+p)/total,f'기준 경로 {j+1} / {total} · {c.name}')
            stage(0.)
            if not file.is_file():
                values=run.record(c,models,check,stage)
                run.save_case(folder,c,session.motion,values)
            d=run.verify_case(file,c,session.motion)
            j+=1
            if not run.reference_metrics(c,d)['valid']:
                continue
            row=gate.timestamps(c,d)
            row['id']=np.full(len(row['x']),ix,dtype=np.int32)
            parts.append({k:row[k] for k in ('id','x','scene','turn_context','motion','joint','comma',
                          'stamp_ns','model_ns','published_ns','hybrid','y','side')})
        check()
        if not parts:
            continue
        rows={k:np.concatenate([part[k] for part in parts]) for k in parts[0]}
        result=analyze(rows,net)
        result.update(model=session.motion,candidate=identity['candidate'])
        groups[group]=result
    return groups
