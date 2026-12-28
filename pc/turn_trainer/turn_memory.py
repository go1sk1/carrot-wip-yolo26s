"""Offline, causal phase matching for the wide/CAN fusion model.

The MLPs contribute short-term motion, steering and travel distance.
A bounded kernel regressor estimates shape and absolute steering at each horizon. It stores
pooled descriptors and learned responses, never frames or route identifiers.
"""
from __future__ import annotations
import numpy as np

import trajectory as tr
import turn_scene


LOOKBACK = 15.
CONTEXT = 5
LIMIT = 1024
BATCH = 128
SHAPES = {'key': 42, 'phase': 4, 'shape': 12, 'angle': 6, 'mass': 1}
DRIVER_SHAPES = {**SHAPES, 'drive': 5, 'change': 6}


def context(state, stamp):
    """Return radians turned, duration, peak wheel and recent lamps, all causal.

    The scan ends at the last CAN measurement at/before exposure. Restart
    after a gap or a reversal. No labelled turn boundary is supplied.
    """
    times = state[:, 0]
    begin, end = times.searchsorted([stamp-LOOKBACK-.1, stamp], side='right')
    segment = state[begin:end]
    if not len(segment) or stamp-segment[-1, 0] > .055:
        raise ValueError('촬영 시점의 차량 이력이 없습니다.')
    gaps = np.flatnonzero(np.diff(segment[:, 0]) > .055)
    if len(gaps):
        segment = segment[gaps[-1]+1:]
    grid = stamp - .1*np.arange(151)
    take = segment[:, 0].searchsorted(grid, side='right')-1
    valid = (take >= 0) & (grid-segment[take, 0] <= .055)
    take = take[:int(np.logical_and.accumulate(valid).sum())]
    # Incoming vehicle coordinates are right-positive. Wheel labels are left-positive.
    yaw, wheel, lamp = -segment[take, 2:5].T
    if not len(yaw) or not np.isfinite([yaw, wheel, lamp]).all():
        raise ValueError('회전 이력의 센서값이 올바르지 않습니다.')
    side = np.sign(yaw[0]+.001*wheel[0]+.025*lamp[0])
    moving = np.logical_and.accumulate(side*yaw > .045)
    peak = side*np.max(side*wheel[moving], initial=0.)
    return np.array([.1*yaw[moving].sum(), .1*moving.sum(), peak,
                     float(np.any(lamp[:31] > 0)), float(np.any(lamp[:31] < 0))])


def _descriptor(features):
    x = np.asarray(features['x'], dtype=float)
    ctx = np.asarray(features.get('turn_context'), dtype=float)
    if (x.ndim != 2 or x.shape[1] != 408 or ctx.shape != (len(x), CONTEXT)
            or not np.isfinite(ctx).all() or not np.isfinite(x).all()
            or np.any((ctx[:, 1] < 0) | (ctx[:, 1] > LOOKBACK+.11))
            or not np.isin(ctx[:, 3:], [0., 1.]).all()):
        raise ValueError('시각에 맞춘 회전 이력이 필요합니다.')
    v, yaw, wheel, lamp = x[:, 8], -x[:, 9], -x[:, 10], -x[:, 11]
    progress, elapsed, peak, left, right = ctx.T
    evidence = .5*yaw + (.55*v/2600.)*wheel + .035*lamp + np.clip(progress, -.05, .05)
    side = np.sign(evidence)
    # A tie has no directional evidence. Its prediction below uses only measured motion.
    side = np.where(side == 0, 1., side)
    p, r, a, peak = (side*value for value in (progress, yaw, wheel, peak))
    recent = np.where(side > 0, left, right)
    # Compare both turns in the same orientation, including the road image.
    cells = x[:, 24:152].reshape(-1, 8, 16).copy()
    cells[side < 0] = cells[side < 0, :, ::-1]
    image = cells.reshape(-1, 4, 2, 8, 2).mean(axis=(2, 4)).reshape(len(x), 32)
    key = np.column_stack((p/.34, r/.13, a/65., (a+side*x[:, 2])/38.,
                           (r+side*x[:, 1])/.10, lamp*side/.95,
                           (v-x[:, 0])/.5, v/3., peak/135., elapsed/5., image*.4))
    phase = np.column_stack((p, r, (peak-a)/36., recent))
    scale = np.maximum(v, 2.5)**(2./3.)
    return key, phase, side, scale, evidence


def _drive(features, side):
    """Fold right turns onto left turns, preserving the longitudinal signs."""
    if 'scene' not in features:
        raise ValueError('가감속과 전방 도로 관측 이력이 필요합니다.')
    a,b,_,near,far,q,_,_ = turn_scene.validate(features['scene'],len(side)).T
    return np.column_stack((a,b,side*near,side*far,q))


def _drive_dist(a, b):
    # Unobserved geometry must not become evidence for a straight road.
    common = np.minimum(a[:,4:5],b[:,4])
    return (_sqdist(a[:,:2],b[:,:2])/1.4**2
            + common*_sqdist(a[:,2:4],b[:,2:4])/.020**2)


def _compress(table, mass, *, coords=None, limit=LIMIT):
    """Pool local neighbours in input space. Carry each turn's original mass."""
    if type(limit)!=int or not 1<=limit<=LIMIT:
        raise ValueError('회전 학습 표 크기 오류')
    if len(mass) <= limit:
        return table, mass
    # Split on the highest-variance coordinate at each level. Sorting by
    # heading alone can cancel opposite steering trends at the same heading.
    if coords is None:
        coords = np.column_stack((table['key'], _phase_key(table['key'], table['phase'], 3.)))
    groups = []

    def split(indices, leaves):
        if leaves == 1:
            groups.append(indices)
            return
        block = coords[indices]
        w = mass[indices]/mass[indices].sum()
        variance = w @ (block-w@block)**2
        axis = int(variance.argmax())
        if variance[axis] <= 1.e-12:
            groups.append(indices)
            return
        order = indices[np.argsort(block[:, axis], kind='stable')]
        left = leaves//2
        cut = left*len(order)//leaves
        split(order[:cut], left)
        split(order[cut:], leaves-left)

    split(np.arange(len(mass)), limit)
    order = np.concatenate(groups)
    starts = np.cumsum([0]+[len(g) for g in groups[:-1]])
    pooled_mass = np.add.reduceat(mass[order], starts)
    pooled = {name:np.add.reduceat(values[order]*mass[order, None], starts, axis=0)
                    / pooled_mass[:, None] for name,values in table.items()}
    if 'drive' in table:
        # Missing road readings carry no curvature mass, including during pooling.
        d = table['drive'][order]
        q = d[:,4:5]*mass[order,None]
        pooled['drive'][:,2:4] = np.add.reduceat(d[:,2:4]*q,starts,axis=0) / np.maximum(
            np.add.reduceat(q,starts,axis=0),1.e-12)
    return pooled, pooled_mass


def train(features, path, wheel, mass, *, limit=LIMIT):
    """Fit on the supplied training rows only. Each manoeuvre has equal total weight."""
    key, phase, side, speed, _ = _descriptor(features)
    # A half-strength constant-yaw prior stabilizes the near field. Learning
    # absolute angles avoids subtracting an unbounded delta from current lock.
    shape = (path-.5*features['origin']) / speed[:, None, None]
    shape[:, :, 1] *= side[:, None]
    angle = wheel*(side*speed)[:, None]
    table = dict(key=key, phase=phase, shape=shape.reshape(len(key), 12), angle=angle)
    if 'scene' in features:
        # Supervise winding and release directly. Target is the signed change
        # over each half second, based on the last *available* steering angle.
        table['drive'] = _drive(features,side)
        table['change'] = side[:,None]*np.diff(wheel,axis=1,prepend=-features['x'][:,10:11])
    table, mass = _compress(table, mass, limit=limit)
    table['mass'] = mass[:, None]
    return validated({k: np.asarray(v, dtype=np.float32) for k,v in table.items()})


def validated(table, *, driver=None):
    driver = 'drive' in table if driver is None else driver
    shapes = DRIVER_SHAPES if driver else SHAPES
    if set(table) != set(shapes):
        raise ValueError('결합 모델의 회전 학습값 누락')
    n = table['key'].shape[0] if table['key'].ndim == 2 else 0
    if (not 0 < n <= LIMIT or any(table[k].shape != (n, cols)
            or table[k].dtype.kind != 'f' or not np.isfinite(table[k]).all()
            or np.max(np.abs(table[k])) > 1.e5 for k, cols in shapes.items())
            or np.any(table['mass'] <= 0) or not np.isclose(table['mass'].sum(), 1.)):
        raise ValueError('결합 모델의 회전 학습값 오류')
    if driver:
        d = table['drive']
        if (np.any(abs(d[:,:2])>12.) or np.any(abs(d[:,2:4])>.160001)
                or np.any((d[:,4]<0)|(d[:,4]>1)) or np.any(abs(table['change'])>=1520.)):
            raise ValueError('결합 모델의 가감속·곡률·조향 변화 오류')
    return table


def _sqdist(a, b):
    return np.maximum(0., (a*a).sum(1)[:, None]+(b*b).sum(1)-2.*(a@b.T))


def _average(dist, mass, bandwidth, response):
    delta = dist-dist.min(axis=1, keepdims=True)
    weights = np.exp(-delta/(2.*bandwidth**2))*mass
    return (weights@response) / weights.sum(axis=1, keepdims=True)


def _length(path):
    step = np.diff(path, axis=1, prepend=np.zeros_like(path[:, :1]))
    return step, np.linalg.norm(step, axis=2)


def _timing(shape, neural, origin, x):
    """Use speed estimates along the learned path, without rotating its normal."""
    vector, ds = _length(shape)
    arc = ds.cumsum(1)
    speed = np.maximum(1., x[:, 8])
    acceleration = np.clip(2.*(x[:, 8]-x[:, 0]), -2., 2.)
    # Estimate travelled distance at the midpoint of each half-second
    # interval. Stop extending the acceleration trend after 1.5 seconds.
    ramp = np.minimum(tr.TIMES-.25, 1.5)
    ratio = np.clip(1.+acceleration[:, None]*ramp/speed[:, None], .1, 2.)
    new_steps = .5*(_length(neural)[1] + _length(origin)[1]*ratio)
    # Bound the tail to one additional predicted segment. In the absence of
    # a usable shape the caller retains the neural forecast.
    length = new_steps.cumsum(1)
    length *= np.minimum(1., (arc[:, -1:]+ds[:, -1:])/np.maximum(length[:, -1:], 1.e-8))
    j = np.minimum((length[:, :, None] > arc[:, None, :]).sum(2), 5)
    i = np.arange(len(x))[:, None]
    unit = vector/np.maximum(ds[:, :, None], 1.e-8)
    path = shape[i,j]+unit[i,j]*(length-arc[i,j])[:, :, None]
    return np.where((ds.min(1) > 1.e-4)[:, None, None], path, neural)


def _phase_key(k, phase, time):
    progress, rate, released, indicator = phase.T
    # This is a similarity coordinate only. It never forces a 90-degree
    # heading, an output sign, or a cut-off on the predicted angle.
    anticipated = np.clip(progress+np.maximum(0., rate)*time, 0., 1.7)
    return np.column_stack((4.*anticipated, released, 2.*indicator,
                            progress/.45, k[:, 8]*1.5))


def predict(table, features, neural, neural_angle):
    """Pure inference, with workspace bounded independently of the number of examples."""
    key, phase, side, speed, evidence = _descriptor(features)
    origin, x = features['origin'], features['x']
    bank = {k:np.asarray(v, dtype=float) for k,v in table.items()}
    drive = _drive(features,side) if 'drive' in bank else None
    mass = bank['mass'][:, 0]
    pred_shape = np.empty((len(x), 6, 2))
    angle = np.empty((len(x), 6))
    changes = np.empty_like(angle)
    for start in range(0, len(key), BATCH):
        sl = slice(start, start+BATCH)
        d = _sqdist(key[sl], bank['key'])
        # The extra descriptors inform the steering readout only. Keep the
        # separately validated reference path independent of this readout.
        dynamic = _drive_dist(drive[sl],bank['drive']) if drive is not None else None
        response = _average(d, mass, .85, bank['shape'])
        pred_shape[sl] = response.reshape(-1, 6, 2)
        for j, horizon in enumerate(tr.TIMES):
            extra = _sqdist(_phase_key(key[sl], phase[sl], horizon),
                            _phase_key(bank['key'], bank['phase'], horizon))
            targets = bank['angle'][:,j:j+1]
            if drive is not None:
                targets = np.column_stack((targets,bank['change'][:,j]))
                # The last half-second of acceleration and the near road view
                # lose relevance with time. At 2 s rely on absolute turn phase.
                extra += min(1.,max(0.,2.-horizon))*dynamic
            response = _average(d+extra,mass,1.5,targets)
            angle[sl,j] = response[:,0]
            if drive is not None:
                changes[sl,j] = response[:,1]
    pred_shape[:, :, 1] *= side[:, None]
    pred_shape = pred_shape*speed[:, None, None]+.5*origin
    angle *= (side/speed)[:, None]
    path = _timing(pred_shape, neural, origin, x)
    # The short-horizon MLP captures fast steering changes. Hand off to the
    # absolute phase estimate continuously before the two-second horizon.
    near = np.clip(1.-tr.TIMES/2., 0., 1.)
    near = near*near*(3.-2.*near)
    path += near[:, None]*(neural-path)
    angle += near*(neural_angle-angle)
    if drive is not None:
        # The predicted increments inform the onset of turning and release.
        # Fade back to absolute angle, so errors in the increments cannot drift.
        trend = -x[:,10:11]+side[:,None]*changes.cumsum(1)
        angle += .4*near*(trend-angle)
    # Suppress transfer from tight-turn examples onto near-straight inputs.
    # A lamp by itself cannot establish that the vehicle has begun to turn.
    motion = np.maximum(abs(x[:, 9]), abs(x[:, 10])*x[:, 8]/2600.)
    amount = np.clip((motion-.02)/.06, 0., 1.)
    amount = amount*amount*(3.-2.*amount)
    # At entry the wheel may lead the chassis. Require the same trend over
    # both CAN intervals and corroborating yaw, even with a lamp on.
    lamp = x[:, 11]
    change = np.minimum(lamp*(x[:, 10]-x[:, 2]), lamp*(x[:, 10]-x[:, 6]))
    trend = np.clip((change-1.)/3., 0., 1.)
    yaw_support = np.clip(lamp*x[:, 9]/.02, 0., 1.)
    low_speed = np.clip((11.-x[:, 8])/3., 0., 1.)
    amount = np.maximum(amount, trend*yaw_support*low_speed)
    amount = np.where(evidence == 0., 0., amount)[:, None]
    # Retain the image MLP's weak-motion lookahead without borrowing a
    # full turning trajectory for a straight approach.
    approach = np.clip((abs(x[:, 9])+.5*abs(x[:, 10])*x[:, 8]/2600.)/.06, 0., 1.)
    prior = .4*np.maximum(abs(lamp)*np.clip((11.-x[:, 8])/4., 0., 1.), approach)
    base = origin + prior[:, None, None]*(neural-origin)
    path = base + amount[:, :, None]*(path-base)
    anchor = -x[:, 10:11]
    return path, anchor+amount*(angle-anchor)
