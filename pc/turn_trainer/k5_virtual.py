"""Post-limit virtual error for the motion head used in mixed training.

No paired comma path exists in a simulation. Isolate the solo motion
head instead of scoring the synthetic image head a second time. A
successful torque-constrained teacher supplies both poses and angles.
"""
from __future__ import annotations

import numpy as np

import k5_coach as coach
import k5_control as k
import k5_replay as replay
import loop_transfer as transfer
import turn_motion as motion

WEIGHTS = np.array([.4,.4,.2])


def commands(paths):
    """Same two-second preview and angle cap as the PC tracker."""
    x,y = paths[:,3].T
    if not np.isfinite(paths).all():
        raise ValueError('가상 경로가 유효하지 않습니다.')
    return np.clip(np.degrees(np.arctan2(-2.*k.BASE*y,x*x+y*y+2.*(k.BASE-k.FRONT)*x)),-32.,32.)


def score(rows, options, check):
    """Compare realized trajectories with an identical PI history and queue."""
    state = rows['k5_state']
    if len(state)!=len(options) or options.ndim!=2 or not np.isfinite(options).all():
        raise ValueError('조향 이력과 후보의 길이가 다릅니다.')
    totals = dict(loss=[],angle=[],path=[],full=[],slew=[],motion=[])
    for first in range(0,len(state),192):
        part = slice(first,first+192)
        initial = state[part]
        pose,wheel,count,full,slew = coach.rollout(initial,options[part],initial[:,9],delay=replay.CAMERA_MS//10,
                                                   hold=5,repeats=3,check=check)
        angle = abs(wheel-rows['k5_wheel'][part,None,:3])@WEIGHTS
        path = abs(pose-rows['y'][part,None,:3,1])@WEIGHTS
        moved = (count>0) & (abs(wheel-wheel[:,:1]).max(2)>=.1)
        loss = angle+20.*path+.6*full+.2*slew
        for name,arr in zip(totals,(loss,angle,path,full,slew,moved),strict=True):
            totals[name].append(arr)
    return {name:np.concatenate(values) for name,values in totals.items()}


def compare(rows,net,variants,check):
    base = transfer.previous(net,rows)
    features = transfer.inputs(rows)
    options = np.column_stack([commands(motion.predict(v['motion'],features,base)) for v in variants])
    trial = score(rows,options,check)
    mass = transfer._turn_mass(rows['id'])
    result = {}
    for key,x in trial.items():
        if key=='motion':
            result[key] = np.array([len(np.unique(rows['id'][col])) for col in x.T])
        else:
            result[key] = mass@(x-x[:,:1])
    return result


def _shared_step(net,step):
    """Only the physical columns shared by both early heading readouts."""
    revised = dict(net['motion'])
    if (step.shape!=(len(transfer.COLUMNS),) or not np.isfinite(step).all()
            or abs(step).max()>transfer.MAX_COEFFICIENT):
        raise ValueError('조향 탐색 범위 오류')
    delta = transfer.TEMPORAL@np.broadcast_to(step,(2,len(step)))
    for key in transfer.HEADS:
        value = revised[key].copy()
        value[:,transfer.COLUMNS] += delta
        revised[key] = value
    return dict(net,motion=motion.validate(revised))


def proposals(rows,net,check):
    """Bounded coordinate search in actuator space, recomputed on every fold.

    Try each physical column in both directions on the *solo* virtual
    policy. A sign is useful only with lower post-limit angle, lateral
    and total error. Probe one sign reversal at a time because columns
    are correlated. The whole step must subsequently pass the real
    training split and a fresh joint-controller rollout in both domains.
    """
    axes = np.eye(len(transfer.COLUMNS))*transfer.MAX_COEFFICIENT
    probes = [net]+[_shared_step(net,a*sign) for a in axes for sign in (-1.,1.)]
    result = compare(rows,net,probes,check)
    useful = ((result['motion']>=2) & (result['angle']<0.) & (result['path']<0.)
              & (result['loss']<0.) & (result['slew']<=.01) & (result['full']<=.01))
    loss = np.where(useful,result['loss'],0.)[1:].reshape(len(axes),2)
    step = np.sign(loss[:,0]-loss[:,1])*transfer.MAX_COEFFICIENT
    if not step.any():
        return
    seen = set()
    for i in [-1,*np.flatnonzero(step)]:
        direction = step.copy()
        if i>=0:
            direction[i] *= -1.
        for scale in (.5,1.):
            value = direction*scale
            if tuple(value) not in seen:
                seen.add(tuple(value))
                yield _shared_step(net,value)
