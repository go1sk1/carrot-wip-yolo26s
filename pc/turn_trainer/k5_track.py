"""Timestamped K5 native plans. Reconstruct the unedited RTI warm start.

All archived channels stay on the scoring side. Never seed with the
current solution's future path or vehicle motion. Only x0[3], a fixed
boundary condition, is recovered from each plan's first curvature.
"""
from __future__ import annotations

from bisect import bisect_right

import numpy as np

import k5_heading as heading
import k5_mpc as mpc


def before(series, stamp, age):
    ix = bisect_right(series,stamp,key=lambda row:row[0])
    return series[ix-1] if ix and stamp-series[ix-1][0]<=age else None


def conditions(cs):
    # The human supplied the steering label with assistance disabled. Only
    # this counterfactual removes their steering input. Other overrides stay.
    return bool(cs.gear==2 and cs.canValid and not any((
        cs.standstill,cs.gasPressed,cs.brakePressed,cs.canTimeout,cs.aeb,cs.fcw,
        cs.espActive,cs.espDisabled,cs.vehicleSensorsInvalid,cs.faultTemporary,
        cs.faultPermanent,cs.parking,cs.hold,cs.regenBraking,cs.stockSccFault,
        cs.stockFcaFault,cs.stockFcaFaultConfirmed)))


def lane_change(m):
    v = m.meta.desireState
    return len(v)>4 and max(v[1],v[2])<=.1 and max(v[3],v[4])>.1


def plan(q):
    if (not q.mpcSolutionValid or len(q.dPathPoints)!=33 or len(q.psis)!=17
            or len(q.curvatures)!=17 or len(q.distances)!=17):
        return None
    data = np.asarray([list(q.psis),list(q.curvatures),list(q.distances)])
    y = np.array(list(q.dPathPoints))
    if (not np.isfinite(y).all() or not np.isfinite(data).all() or abs(y).max()>500.
            or abs(data[0]).max()>4. or abs(data[1]).max()>1. or abs(data[2]).max()>200.
            or (np.diff(data[2])<=0.).any()):
        return None
    return y,data,bool(q.useLaneLines)


def arrays(count, ticks):
    return dict(k5_iterate=np.zeros((count,mpc.SIZE)), k5_base=np.zeros((count,mpc.SIZE)),
                k5_start=np.zeros(count), k5_ratio=np.zeros(count),
                k5_plan_ns=np.zeros(count,np.int64), k5_native=np.zeros(count,bool),
                k5_lines=np.zeros(count,bool), k5_lane=np.zeros(count,bool), k5_lane_ticks=np.zeros((count,ticks),bool),
                k5_change=np.zeros((count,ticks),bool), k5_residual=np.zeros((count,3)))


def reconstruct(data, lookup, models, plans, geometry, switches, native, ok, check):
    history = np.zeros(mpc.SIZE)
    last, length = 0,0
    for j,stamp in enumerate(sorted(models)):
        if j%128==0:
            check()
        grid = models[stamp]
        p = plans.get(stamp)
        parameter = before(geometry,stamp,200_000_000)
        if not p or p[1] is None or parameter is None or not 0<=p[0]-stamp<100_000_000:
            length = 0
            continue
        if stamp-last>100_000_000 or not length:
            history = np.zeros(mpc.SIZE)
            length = 0
        last = stamp
        published,(y,reference,lines) = p
        ratio = parameter[1]
        if not np.isfinite(ratio) or not (ratio==0. or .3<ratio<.7):
            length = 0
            continue
        grid = grid.copy()
        grid[:,1] = y
        v = grid[:,3]
        if lines:
            grid[:,4],grid[:,5] = heading.pair(grid[:,:3],grid[:,:3],v)[0]
        initial = reference[1,0]*max(6.,v[0])
        try:
            value = mpc.solve(history,[0.,0.,0.,initial],mpc.parameters(v,ratio),grid[:,[1,4,5]])
        except ArithmeticError:
            length = 0
            continue
        error = abs(mpc.samples(value,v)-reference).max(1)
        i = lookup.get(stamp)
        if i is not None and ok[i]:
            selector = before(switches,published,500_000_000)
            data['k5_residual'][i] = error
            data['k5_plan_ns'][i] = published
            data['k5_lines'][i] = lines
            data['k5_lane'][i] = lines and selector is not None and abs(selector[1])>0
            # Three preceding unedited updates, plus agreement with the
            # recorded 17 points. Missing or stale references never qualify.
            if (length>=3 and np.all(error<=[2.e-5,2.e-6,2.e-4])
                    and (not lines or selector is not None)):
                data['k5_native'][i] = True
                data['k5_iterate'][i] = history
                data['k5_base'][i] = value
                data['k5_start'][i] = initial
                data['k5_ratio'][i] = ratio
                native[i] = grid
        history = value
        length += 1


def select(stamps, plans, switches, delays, states, commands, changes, poses, params):
    """Select lane vs action exactly at a 100 Hz tick, never before publication."""
    published = sorted((t,stamp) for stamp,(t,_) in plans.items())
    if not published or not switches or not delays or not poses or not params:
        return None
    pt = np.array([q[0] for q in published],np.int64)
    source = np.array([q[1] for q in published],np.int64)
    valid = np.array([plans[t][1] is not None for t in source])
    lines = np.array([valid[i] and plans[t][1][2] for i,t in enumerate(source)])
    values = np.array([plans[t][1][1] if valid[i] else np.zeros((3,17)) for i,t in enumerate(source)])
    speed = np.asarray(states,float)
    def last(times,age):
        ix = times.searchsorted(stamps,side='right')-1
        return ix,(ix>=0)&(stamps-times[ix]<age)
    sw,d = np.asarray(switches,float),np.asarray(delays,float)
    pi,plan_ok = last(pt,100_000_000)
    si,sw_ok = last(sw[:,0],500_000_000)
    di,d_ok = last(d[:,0],500_000_000)
    vi,speed_ok = last(speed[:,0],30_000_000)
    tau = d[di,1]+.13
    lane = lines[pi] & (abs(sw[si,1])>0.)
    ok = plan_ok & valid[pi] & (~lines[pi] | sw_ok) & (~lane | (d_ok & speed_ok & (tau>.13) & (tau<=1.13)))
    # A new model may be visible before the plan corresponding to it.
    # Only an unedited target can be used during this gap.
    same = source[pi]==commands[:,:,0]
    n = np.nonzero(lane & ok)
    v = speed[vi[n],1]
    t = tau[n]
    j = np.searchsorted(heading.TIMES[:17],t)
    u = (t-heading.TIMES[j-1])/(heading.TIMES[j]-heading.TIMES[j-1])
    def interp(field):
        lo = values[pi[n],field,j-1]
        return lo+u*(values[pi[n],field,j]-lo)
    base = values[pi[n],1,0]
    step = .25/np.maximum(1.,v)**2
    commands[n[0],n[1],1] = np.clip(2.*interp(0)/np.maximum(.001,interp(2))-base,base-step,base+step)
    pose,lp = np.asarray(poses,float),np.asarray(params,float)
    ip,pose_ok = last(pose[:,0],100_000_000)
    il,lp_ok = last(lp[:,0],250_000_000)
    ego = speed[vi,1]
    ok &= speed_ok & (ego>=0.) & (ego<60.)
    permit = (pose_ok & (pose[ip,1]>0.) & lp_ok & (lp[il,-1]>0.) & sw_ok
              & d_ok & (tau>.13) & (tau<=1.13) & (speed[vi,4]>0.) & (ego>=2.))
    return ok,lane,changes,same,ego,permit,speed[vi,5],speed[vi,6].astype(np.uint8)
