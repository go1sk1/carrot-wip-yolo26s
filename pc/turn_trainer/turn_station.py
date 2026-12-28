"""One-point estimate of where a driver will pass, for offline scoring only.

This module returns lateral distances only. It never builds a path, changes a
vote or scales a shadow-path displacement. The forecasts share inputs.
"""
from __future__ import annotations

import math
import numpy as np

import turn_gap
import turn_replay

REV='station-2'
SOURCES=(*turn_gap.SOURCES,'trace')


def extend(initial,forecast,events):
    """After a valid first estimate, require a sixth forecast at the same arc."""
    if len(initial)!=len(events):
        raise ValueError('비교 시점 수가 맞지 않습니다.')
    out=[]
    for i,(point,event) in enumerate(zip(initial,events)):
        if point is None:
            out.append(None)
            continue
        value=point['estimate_m']
        result=dict(point,first_m=value,extended=False)
        out.append(result)
        if point['reason']!='estimate' or not value or not math.isfinite(value):
            continue
        side=event['side']
        station=event['station']
        if (side not in (-1,1) or station is None or not 0.<station<=12.
                or not value*point['limited_m']>0. or not all(k in forecast for k in ('comma',*SOURCES))):
            continue
        direction=math.copysign(1.,value)
        native=forecast['comma'][i]
        common=math.inf
        for key in SOURCES:
            path=forecast[key][i]
            if np.shape(path)!=(6,2) or not np.isfinite(path).all():
                break
            offset=turn_replay.installed.offset(native,path,station,side)
            if offset is None or not math.isfinite(offset):
                break
            common=min(common,direction*offset)
        else:
            # Proximity to any of the forecasts limits the change. An outlier
            # farther from the reference cannot pull the estimate toward it.
            residual=common-turn_gap.MARGIN
            if residual>abs(value)+1.e-6:
                result.update(estimate_m=direction*residual,extended=True)
    return out
