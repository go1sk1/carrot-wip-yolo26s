"""PC K5 native MPC replay on a verified archived model/plan pair.

The K5 plan, solver status, 17 published values and original path are
checked before a private auxiliary solve. Manual turns have no steering
authority. The result is a counterfactual, never a vehicle request.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

import k5_mpc as mpc
import k5_heading as heading
import k5_observer as observer

T = heading.TIMES


def _plans(grid, edit, speed, state):
    xyz,v = grid[:,:3],grid[:,3]
    changed = xyz.copy()
    delta = np.zeros((8,2))
    delta[1:7] = edit
    shift = heading.approach_grid(delta)
    if np.linalg.norm(shift,axis=1).max()>observer.MAX_SHIFT_M+1.e-10:
        return None
    changed[:,:2] += shift
    (old,rate0),(new,rate1) = heading.pair(xyz,changed,v)
    if abs(new-old).max() > .06 or abs(rate1-rate0).max() > .35:
        return None
    prior,start,ratio,base = state
    edited = grid[:,[1,4,5]].copy()
    edited[:,0] = changed[:,1]
    edited[:,1] += new-old
    edited[:,2] += rate1-rate0
    try:
        candidate = mpc.solve(prior,[0.,0.,0.,start],mpc.parameters(v,ratio),edited)
    except ArithmeticError:
        return None
    a,b = mpc.states(base)[:17],mpc.states(candidate)[:17]
    if (abs(a[:,1]-b[:,1]).max()>.35 or abs(a[:,2]-b[:,2]).max()>.035
            or abs((a[:,3]-b[:,3])/np.maximum(v[:17],6.)).max()*speed**2>.30
            or (np.diff(a[:,0])<=0.).any() or (np.diff(b[:,0])<=0.).any()):
        return None
    return np.stack((mpc.samples(base,v),mpc.samples(candidate,v)),axis=1)


def response(grid, edit, speed, delay, target, side, mode, state, lines, bounds):
    """Directional test over the native delay neighbourhood, including knots."""
    plans = _plans(grid,edit,speed,state)
    if plans is None:
        return 0.
    psi,curve,length = plans
    if abs(length[:,0]).max()>1.e-5 or (np.diff(length,axis=1)<=0.).any():
        return 0.
    t = T[:17]
    lo,hi = max(.01,delay-.1)+.13,min(1.,delay+.1)+.13
    lags = np.r_[delay+.13,lo,hi,t[(lo<t)&(t<hi)]]
    def sample(q):
        return np.stack([np.interp(lags,t,row) for row in q])
    start = curve[:,0,None]
    step = .25/max(1.,speed)**2
    raw = 2.*sample(psi)/np.maximum(.001,sample(length))-start
    bounded = np.clip(raw,start-step,start+step)
    diff = bounded[1]-bounded[0]
    direction = side*mode
    if (direction*diff).min()>1.e-8:
        return float(diff[0])
    # Native model-referenced reduction only at a shared turn-side rate limit.
    if (lines or mode!=-1 or side*target<=0. or speed<2. or not np.array_equal(*bounded)
            or abs(psi[:,0]).max()>1.e-5 or sample(length).min()<=.001):
        return 0.
    proposed = sample(curve)
    delta = raw[1]-raw[0]
    adjusted = target+delta
    if ((side*start).min()<=0. or abs(bounded-(start+side*step)).max()>1.e-10
            or (side*(raw[1]-bounded[0])).min()<=0. or (direction*delta).min()<=1.e-8
            or (direction*(proposed[1]-proposed[0])).min()<=1.e-8 or (side*proposed[1]).min()<=0.
            or (side*adjusted).min()<=0. or abs(delta).max()*speed**2>.30
            or abs(delta).max()>step):
        return 0.
    # All lag-dependent limits on the previous target must overlap.
    # The previous PI target differs per branch and is checked at 100 Hz.
    low = max(target,float(adjusted.max()))-step
    high = min(target,float(adjusted.min()))+step
    if high<=low:
        return 0.
    bounds[:] = low,high
    return float(delta[0])


def project(rows, solo, joint, check=lambda:None):
    """Replay the causal observer in timestamp order; reset at every turn."""
    n = len(solo)
    correction = np.zeros(n)
    proposed = np.zeros(n,bool)
    bounds = np.zeros((n,2))
    for identifier in np.unique(rows['id']):
        check()
        judge = observer.Observer()
        ix = np.flatnonzero(rows['id']==identifier)
        for i in ix[np.argsort(rows['stamp_ns'][ix])]:
            if not rows['k5_valid'][i] or ('k5_clear' in rows and not rows['k5_clear'][i]):
                judge.reset()
                continue
            target,ratio,stiffness,roll,offset,lag = rows['k5_live'][i]
            v,yaw,hand,lamp = map(float,rows['x'][i,8:12])
            stamp,model,pub = (int(rows[key][i]) for key in ('stamp_ns','model_ns','published_ns'))
            native = rows['paired'][i]
            vote = judge.observe(stamp,model,pub,pub+7_000_000,rows['x'][i],rows['turn_context'][i],
                                 native,solo[i],joint[i],matched=True,curvature=target)
            side = observer.turn_side(lamp,v,yaw,hand,native,target)
            guide = int(rows['scene'][i,6])
            if guide in (0,4) and vote['raw']:
                md = SimpleNamespace(position=SimpleNamespace(t=T,yStd=rows['k5_std'][i]),
                                     action=SimpleNamespace(desiredCurvature=target))
                if not observer.model_path_support(md,native,solo[i],joint[i],side,v,yaw,hand,
                                                   vote['raw'],vote['station']):
                    judge.reset()
                    continue
            elif guide not in (0,4) and (guide not in (1,2,3) or not 0.<rows['scene'][i,5]<=1.):
                judge.reset()
                continue
            if vote['reason']!='shadow' or stamp-judge.start<330_000_000:
                continue
            if not side or not rows['k5_native'][i] or side*target<=0.:
                continue
            # The real observer writes five decimals. A near-gap check or
            # a 15 cm bound can fail after serialization even on a valid vote.
            a,b,reference = (np.asarray(q,float).round(5) for q in (solo[i],joint[i],native))
            speed = round(v*3.6,3)/3.6
            mode = vote['proposal']
            grid = rows['k5_path'][i]
            plan = np.column_stack([np.interp(heading.PATH_TIMES,T,q-q[0]) for q in grid[:,:2].T])
            first,second = observer.offsets(plan,a,b,vote['station'],side)
            if (first is None or second is None or mode*first<=.18 or mode*second<=.09
                    or np.max(abs(np.stack((a,b,reference))))>150.):
                continue
            try:
                path,amount = observer.supported_path(reference,vote,side,a,b,speed,yaw)
                checked,how = observer.supported_path(reference,vote,side,a,b,speed,yaw,plan=plan)
                if abs(amount-how)>.00001 or abs(path.round(5)-checked).max()>.000031:
                    continue
            except ValueError:
                continue
            if not amount or min(mode*first,mode*second)<abs(amount):
                continue
            proposed[i] = True
            state = tuple(rows[key][i] for key in ('k5_iterate','k5_start','k5_ratio','k5_base'))
            correction[i] = response(grid,path.round(5)-reference,v,lag,target,side,mode,
                                     state,rows['k5_lines'][i],bounds[i])
    return correction,proposed,bounds
