"""Estimate a driver's lateral position at one station, only in an offline report.

The signed value is relative to Comma, positive toward the turn. It is not a
path or a correction request. The observer, its copy and its 15 cm limit are
unchanged. The forecasts share inputs, so their spread is not a probability.
"""
from __future__ import annotations

import math
import numpy as np

import turn_replay


REV='station-1'
SOURCES=('motion','joint','raw','mixed','release')
MARGIN=2.*turn_replay.installed.MAX_SHIFT_M


def estimate(x,context,native,forecasts,copy,distance,side,peak):
    """Use past and current measurements only. No target or future arguments."""
    if (side not in (-1,1) or not peak or not math.isfinite(peak)
            or abs(peak)>turn_replay.installed.MAX_SHIFT_M+1e-8
            or distance is None or not 0.<distance<=12.
            or np.shape(x)!=(408,) or np.shape(context)!=(5,)
            or not np.isfinite(x).all() or not np.isfinite(context).all()
            or x[11]!=side):
        return None
    offset=turn_replay.installed.offset
    current=offset(native,copy,distance,side)
    if current is None or not math.isfinite(current):
        return None
    direction=1 if peak>0 else -1
    def fallback(reason):
        return dict(estimate_m=current,limited_m=current,reason=reason)
    if direction*current<=0.:
        return fallback('projection')
    # Do not infer a deeper release while entering or winding the wheel.
    if direction<0 and (context[1]<1. or side*(x[10]-x[6])>0.):
        return fallback('winding')
    offsets=[]
    for key in SOURCES:
        if key not in forecasts:
            return fallback('missing')
        value=offset(native,forecasts[key],distance,side)
        if value is None or not math.isfinite(value):
            return fallback('range')
        offsets.append(direction*value)
    lo,hi=min(offsets),max(offsets)
    if lo<=MARGIN:
        return fallback('agreement')
    # Subtract a margin, then discount the smallest displacement by the
    # agreement ratio. A single extreme prediction cannot increase the estimate.
    prediction=(lo-MARGIN)*lo/hi
    if prediction<=abs(current):
        return fallback('limited')
    return dict(estimate_m=direction*prediction,limited_m=current,reason='estimate')


def predict(x,context,forecast,copy,events):
    out=[]
    for i,e in enumerate(events):
        peak=e['refined']['shift']
        if not peak:
            out.append(None)
            continue
        bank={key:forecast[key][i] for key in SOURCES if key in forecast}
        out.append(estimate(x[i],context[i],forecast['comma'][i],bank,copy[i],
                            e['station'],e['side'],peak))
    return out


def score(ids,events,predictions):
    """Only this step reads the measured offsets. Include every valid fallback."""
    if len(ids)!=len(events) or len(events)!=len(predictions):
        raise ValueError('한 지점의 실측 편차와 예측 편차 수가 맞지 않습니다.')
    comparable=[]
    active=0
    for i,(e,p) in enumerate(zip(events,predictions)):
        active+=int(bool(e['refined']['shift']))
        if p is None or e['wanted'] is None:
            continue
        if not math.isclose(p['limited_m'],e['refined']['actual'],abs_tol=1e-7):
            raise ValueError('같은 거리에서 측정한 경로의 한도 적용 결과가 다릅니다.')
        comparable.append((i,e['wanted'],p['limited_m'],p['estimate_m']))
    result=dict(version=REV,active=active,matched=len(comparable),
                turns=len({str(ids[i]) for i,*_ in comparable}))
    if not comparable:
        return result
    _,truth,limited,forecast=np.asarray(comparable).T
    err=np.abs(truth-forecast)
    old=np.abs(truth-limited)
    delta=old-err
    revised=np.abs(forecast-limited)>1e-6
    result.update(native_m=float(abs(truth).mean()),limited_m=float(old.mean()),
                  estimate_m=float(err.mean()),revised=int(revised.sum()),
                  better=int((delta>1e-6).sum()),worse=int((delta< -1e-6).sum()),
                  worse_than_native=int((err>abs(truth)+1e-6).sum()),
                  max_loss_m=float(max(0.,-delta.min())),max_m=float(err.max()),
                  limited_max_m=float(old.max()),p95_m=float(np.percentile(err,95)),
                  limited_p95_m=float(np.percentile(old,95)))
    return result
