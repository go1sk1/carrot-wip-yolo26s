"""Read-only real-data side of the PC simulation. Split before fitting."""
from __future__ import annotations

import numpy as np

import k5_loss
import k5_metrics
import k5_records
import loop_transfer as tr
import loop_transfer_data as corpus


def controls(home,rows,check,*,training=True):
    import k5_frames
    expanded = k5_frames.expand(home,rows,check)
    if expanded is not rows:
        corpus.aligned(expanded,training=training)
    dense,receipt = k5_records.attach(home,expanded,check)
    if 'k5_ready' not in dense:
        return None,receipt
    dense['k5_anchor'] = np.arange(len(dense['id']))<len(rows['id'])
    if not (dense['k5_anchor']&dense['k5_ready']).any():
        return None,dict(receipt,status='unavailable')
    receipt.update(anchors=len(rows['id']),extra=len(dense['id'])-len(rows['id']),
                   features=k5_frames.digest(dense))
    return dense,receipt


def split(dense,train,trial):
    a = np.isin(dense['route'],np.unique(train['route']))
    b = np.isin(dense['route'],np.unique(trial['route']))
    if (not np.all(a^b) or not a.any() or not b.any()
            or set(dense['id'][a])&set(dense['id'][b])):
        raise ValueError('조향 검증의 주행이 분리되지 않았습니다.')
    return tr.take(dense,a),tr.take(dense,b)


def predict(variants,rows):
    return {key:k5_loss.paths(value,rows) for key,value in variants.items()}


def validate(folds,virtual,dense,check,weight,*,field=None):
    """One fit per excluded drive. Every additional frame follows its drive."""
    records = []
    diagnostics = []
    for net,train,parent,trial in folds:
        check()
        fit,held = split(dense,train,trial)
        models,detail = k5_loss.fit(net,train,parent,virtual,check,weight,fit,field=field)
        if detail['status']!='trained':
            raise ValueError('학습용 조향 이력이 없는 분리 주행입니다.')
        mask = held['k5_anchor']
        if any(not np.array_equal(held[q][mask],trial[q]) for q in ('route','id','stamp_ns','frame')):
            raise ValueError('평가용 광각 프레임의 순서가 다릅니다.')
        diagnostics.append(detail)
        records.append((held,predict(models,held)))
    rows = {k:np.concatenate([d[k] for d,_ in records]) for k in dense}
    paths = {key:tuple(np.concatenate([p[key][i] for _,p in records]) for i in (0,1))
             for key in records[0][1]}
    if len(rows['id'])!=len(dense['id']):
        raise ValueError('평가용 조향 표본 수가 다릅니다.')
    # Keep legacy geometric scores on exactly the original 5 Hz anchors.
    anchor = rows['k5_anchor']
    old = tr.take({k:rows[k] for k in corpus.COMMON|corpus.EXTRA},anchor)
    base = {mode:{key:paths[key][j][anchor] for key in tr.MODES} for j,mode in enumerate(('solo','joint'))}
    for mode in base:
        base[mode]['native'] = old['paired']
    control = k5_metrics.compare(rows,paths,check)
    control['folds'] = diagnostics
    return old,base,control


def external(home,rows,variants,check):
    dense,source = controls(home,rows,check,training=False)
    if dense is None:
        return dict(source=source,status='unavailable',problems=['no_windows'])
    return dict(k5_metrics.compare(dense,predict(variants,dense),check),source=source)
