"""Controller-in-the-loop counterfactuals for training, never policy inputs."""
from __future__ import annotations

from collections import deque

import numpy as np

import k5_control as k
import k5_response as plant

HORIZON = 150


def tracker(angle):
    return -np.tan(np.radians(angle))/k.BASE


def rollout(snapshot, options, after, *, delay, hold, check, repeats=1):
    """Try one decision with identical history; use a common continuation.

    Each column is a real decision alternative, including the learner. Speed
    is held at the camera measurement. No future speed or pose is observed.
    """
    if (not 0 <= delay < 20 or hold < 1 or repeats < 1 or hold*repeats+delay >= 50 or snapshot.shape[0] != len(options)
            or snapshot.shape[1] not in (10+plant.PIPE,11+plant.PIPE)):
        raise ValueError('조향 학습 시점과 이력을 확인하세요.')
    v,wheel,rate,goal,integral,out,limited,high,last,_ = snapshot[:,:10].T[:,:,None]
    vm = k.Geometry(v, batch=True)
    c = k.Control(goal, integral, out.astype(np.int32))
    c.limited, c.high_frames = limited.astype(bool), high.astype(np.int32)
    pending = deque(snapshot[:,10:10+plant.PIPE].T[:,:,None])
    old, trial, following = tracker(last), tracker(options), tracker(after[:,None])
    earlier = tracker(snapshot[:,-1:]) if snapshot.shape[1]>10+plant.PIPE else old
    changed = np.zeros(options.shape, np.int32)
    full, slew = np.zeros_like(options), np.zeros_like(options)
    heading, lateral = np.zeros_like(options), np.zeros_like(options)
    poses, angles = [], []
    for t in range(HORIZON):
        if t % 25 == 0:
            check()
        target = earlier if t < delay-hold else old if t < delay else trial if t < delay+repeats*hold else following
        pending.append(c.tick(vm, wheel, target))
        full += abs(c.torque) >= 1.-1.e-6
        slew += c.requested != c.output
        applied = pending.popleft()
        changed += applied != applied[:,:1]
        wheel, rate = plant.dynamics(wheel, rate, applied, vm.v2, batch=True)
        dyaw = np.clip(plant.yaw_rate(v, wheel), -7./v, 7./v)*k.DT
        lateral += v*np.sin(heading+.5*dyaw)*k.DT
        heading += dyaw
        if t+1 in (50, 100, HORIZON):
            poses.append(-(lateral+(k.BASE-k.FRONT)*np.sin(heading)))
            angles.append(wheel)
    return np.stack(poses,axis=2), np.stack(angles,axis=2), changed, full/HORIZON, slew/HORIZON


def relabel(records, snapshots, delay_ms, period, check):
    """Choose a reachable recovery label by physical tracking, not torque size."""
    if not records or len(records) != len(snapshots) or delay_ms % 10:
        raise ValueError('가상 조향 이력과 교사 표본이 다릅니다.')
    s = np.asarray(snapshots, dtype=float)
    v, cmd = s[:,0], s[:,9]
    y = np.stack([row[2] for row in records])
    # Score commands *after* converting the actual waypoint. A blended
    # label which lands in the old quantization bin earns no credit.
    x, dy = y[:,3].T
    scale = np.minimum(.22*v,.12*np.maximum(0.,x))
    choices = dy[:,None]+scale[:,None]*np.array([0.,-.25,.25,-.5,.5,-.75,.75,-1.,1.])
    den = x*x+2.*(k.BASE-k.FRONT)*x
    steer = np.degrees(np.arctan2(-2.*k.BASE*choices,den[:,None]+choices*choices))
    options = np.column_stack([cmd,np.clip(steer,-32.,32.)])
    guide = options[:,1]
    pose, wheel, counts, full, slew = rollout(s, options, guide, delay=delay_ms//10, hold=period*5, check=check, repeats=3)
    residual = abs(pose-y[:,None,:3,1])
    cost = .5*residual[:,:,0]+residual[:,:,1]+.6*residual[:,:,2]
    if not np.isfinite(cost).all() or not np.isfinite(wheel).all():
        raise ValueError('토크 제한 후 경로가 유효하지 않습니다.')
    i = np.arange(len(cost))
    # Adjacent reference segments give a teacher wheel-angle estimate.
    # An unwind must improve position *and* avoid a residual steering lock.
    steps = np.diff(y[:,:4],axis=1,prepend=np.zeros_like(y[:,:1]))
    tangent = np.unwrap(np.arctan2(steps[:,:,1],steps[:,:,0]),axis=1)
    distance = np.linalg.norm(steps,axis=2)
    bend = -np.diff(tangent,axis=1)/np.maximum(.5,(distance[:,1:]+distance[:,:-1])*.5)
    goal = np.degrees(bend*k.BASE*plant.CHASSIS_RATIO*(1.-k.SLIP*v[:,None]**2))
    excess = abs(wheel-goal[:,None,:])@np.array([.2,.35,.45])
    terminal = abs(wheel[:,:,2]-goal[:,2:3])
    penalty = cost + .75*full + .15*slew + .014*excess
    # A small trust region and two controls: the policy and the ordinary
    # teacher. Do not amplify a change which is ineffective at the wheel.
    penalty[:,1:] += .004*np.abs(choices-dy[:,None])
    moved = (counts>0) & (abs(wheel-wheel[:,:1]).max(2)>=.1)
    reachable = moved & (cost<cost[:,:1]-.0005) & (penalty<penalty[:,:1])
    reachable &= (excess < excess[:,:1]) & (terminal<=terminal[:,:1]+.1)
    reachable[:,2:] &= ((cost[:,2:]<cost[:,1:2]-.0005) & (penalty[:,2:]<penalty[:,1:2])
                         & (abs(wheel[:,2:]-wheel[:,1:2]).max(2)>=.1) & (excess[:,2:]<excess[:,1:2]))
    best = np.argmin(np.where(reachable,penalty,np.inf),axis=1)
    gain = cost[:,0]-cost[i,best]
    useful = best>0
    weight_scale = np.where(useful,1.+np.minimum(gain/.12,.9),.65)
    # Extra recovery coverage where the driver must return to centre.
    release = (abs(s[:,1])>35.) & (abs(goal[:,2])<.5*abs(s[:,1]))
    weight_scale *= np.where(release,1.4,1.)
    adjusted = []
    for j,(features,ctx,points,angle,weight) in enumerate(records):
        if best[j]>1:
            points = points.copy()
            points[3,1] = choices[j,best[j]-1]
        adjusted.append((features,ctx,points,angle,float(min(4.,weight*weight_scale[j]))))
    return adjusted,dict(probes=len(records), reachable=int(moved.any(1).sum()), improved=int(useful.sum()),
                         relabeled=int((best>1).sum()),gain_mm=round(float(gain[useful].sum()*1000.),3))
