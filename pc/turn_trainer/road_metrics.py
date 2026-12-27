"""Drive replay metrics, in a forward/right frame fixed at exposure.

Road-aligned endpoint distances and common arc-length distance are separate
quantities. The reference is sampled at 0.5 s intervals, not a map centreline.
"""
from __future__ import annotations

import numpy as np

STATIONS = 10
EPS_M = .001
KEYS = ('lateral_m', 'longitudinal_m', 'equal_distance_m')


def mean_by_turn(values, ids, use):
    """Weight turns equally at each horizon. Empty comparisons have no score."""
    values = np.asarray(values, float)
    ids, use = np.asarray(ids), np.asarray(use, bool)
    if values.ndim != 2 or values.shape[0] != len(ids) or use.shape != ids.shape:
        raise ValueError('회전별 오차 배열 불일치')
    if not use.any():
        return None
    sub = values[use]
    unique, group = np.unique(ids[use], return_inverse=True)
    result = []
    for x in sub.T:
        valid = np.isfinite(x)
        count = np.bincount(group[valid], minlength=len(unique))
        sums = np.bincount(group[valid], weights=x[valid], minlength=len(unique))
        mask = count > 0
        result.append(round(float(np.mean(sums[mask]/count[mask])), 4) if mask.any() else None)
    return result


def _track(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 3 or p.shape[1:] != (6, 2):
        raise ValueError('0.5~3초 위치 6개가 필요합니다.')
    p = np.concatenate((np.zeros((len(p),1,2)),p),axis=1)
    diff = np.diff(p,axis=1)
    steps = np.linalg.norm(diff,axis=2)
    return p, diff, steps, steps.cumsum(axis=1)


def _interpolate(track, stations):
    """Use only observed segments. Search over a batch of seven-knot paths."""
    p, diff, steps, total = track
    batch = np.arange(len(p))[:,None,None]
    # For a stationary segment choose the first matching vertex. Successive
    # identical points have the same coordinates at that distance.
    j = np.sum(stations[:,:,:,None] > total[:,None,None,:],axis=3)
    j = np.minimum(j, np.arange(6)[None,:,None])
    start = np.column_stack([np.zeros(len(p)),total[:,:-1]])[batch,j]
    length = steps[batch,j]
    alpha = np.divide(stations-start, length, out=np.zeros_like(stations), where=length>0)
    return p[batch,j] + np.clip(alpha,0.,1.)[:,:,:,None]*diff[batch,j]


def measure(reference, predictions, *, optional=()):
    """Compute geometry once, before any left/right, phase or turn filters.

    Include all competitors at the same stations. An unavailable optional
    forecast (comma) does not truncate AI-only rows. No path is extended.
    """
    ref = _track(reference)
    p,step,length,total = ref
    if not np.isfinite(p).all():
        raise ValueError('실측 경로가 유효하지 않습니다.')
    tangent = np.divide(step, length[:,:,None], out=np.full_like(step,np.nan),
                        where=length[:,:,None] > EPS_M)
    span = total.copy()
    tracks = {}
    for name, values in predictions.items():
        rec = _track(values)
        if rec[0].shape != p.shape:
            raise ValueError('검증 표본 수 불일치')
        ok = np.isfinite(rec[0]).all(axis=(1,2))
        if name not in optional and not ok.all():
            raise ValueError('예측 경로가 유효하지 않습니다.')
        span[ok] = np.minimum(span[ok],rec[3][ok])
        tracks[name] = rec,ok
    stations = span[:,:,None]*(np.arange(1,STATIONS+1)/STATIONS)
    actual = _interpolate(ref,stations)
    result = {}
    for name,(track,ok) in tracks.items():
        err = track[0][:,1:]-p[:,1:]
        along = np.sum(err*tangent,axis=2)
        across = err[:,:,1]*tangent[:,:,0] - err[:,:,0]*tangent[:,:,1]
        sampled = _interpolate(track,stations)
        same = np.linalg.norm(sampled-actual,axis=3).mean(axis=2)
        same[span<=EPS_M] = np.nan
        for channel in (across,along,same):
            channel[~ok] = np.nan
        result[name] = dict(lateral_m=np.abs(across),longitudinal_m=np.abs(along),
                            equal_distance_m=same)
    return dict(paths=result,span_m=span,reference_m=total,
                moving=length>EPS_M,comparable=span>EPS_M)


def summarize(geom,ids,use,exclude=()):
    values={k: {key:mean_by_turn(val,ids,use) for key,val in group.items()}
            for k,group in geom['paths'].items() if k not in exclude}
    return dict(stations=STATIONS,paths=values,
                span_m=mean_by_turn(geom['span_m'],ids,use),
                reference_m=mean_by_turn(geom['reference_m'],ids,use),
                lateral_n=geom['moving'][use].sum(axis=0).tolist(),
                distance_n=geom['comparable'][use].sum(axis=0).tolist())


def vector(geom,index):
    return {k:v[index] for k,v in geom.items() if k in ('span_m','reference_m')} | {
        'paths':{name:{k:x[index] for k,x in values.items()} for name,values in geom['paths'].items()}}


ANGLE_LIMIT = 10.


def directions(actual, forecast, mask):
    """Counts at each horizon, on the same measured angles. Never drop weak predictions."""
    a, b = actual[mask], forecast[mask]
    if (a.shape != b.shape or a.ndim != 2 or a.shape[1] != 6
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError('방향 비교를 위한 핸들각 누락')
    large = np.abs(a) >= ANGLE_LIMIT
    strong = np.abs(b) >= ANGLE_LIMIT
    opposite = a*b < 0.
    return {key:use.sum(axis=0).tolist() for key,use in (
        ('measured',large), ('same',large & strong & ~opposite),
        ('opposite',large & strong & opposite), ('weak',large & ~strong),
        ('opposite_any',large & opposite), ('spurious',~large & strong))}


def primary_rank(rows):
    """Three 3 s criteria have equal votes. No summing metres and degrees."""
    criteria = ['lateral_m','equal_distance_m']
    if any('wheel_mae_deg' in values for values in rows.values()):
        criteria.append('wheel_mae_deg')
    def end(item,key):
        line = item.get(key)
        return line[-1] if line else None
    if not rows or any(end(x,k) is None or not np.isfinite(end(x,k)) for x in rows.values() for k in criteria):
        return {}
    def rank(k,v):
        # Equal values share their average rank.
        a = [end(other,k) for other in rows.values()]
        return 1 + sum(x<v for x in a) + .5*(a.count(v)-1)
    return {name:sum(rank(k,end(item,k)) for k in criteria) for name,item in rows.items()}
