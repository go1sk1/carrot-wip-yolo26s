"""Attach authenticated, same-frame native references to the offline loss only."""
from __future__ import annotations

from collections import defaultdict
from bisect import bisect_right
from io import BytesIO
import hashlib
import re

import numpy as np

import k5_track as track
import simulation_link as link

GRID = np.arange(33, dtype=float)**2*(10./1024.)
TIMES = np.arange(1, 7)*.5
PRE = 150
POST = 100
NS = 10_000_000


def clear_history(states, times):
    """C3X observer hold following a pedal, standstill or unavailable vehicle.

    Preserve every intervening carState, including a one-tick brake between
    images. A discontinuity must first accumulate a new continuous history.
    A manual demonstration supplies its steering label, never permission.
    """
    t = states[:,0].astype(np.int64)
    ix = t.searchsorted(times,side='right')-1
    broken = (np.diff(t,prepend=t[0])<=0)|(np.diff(t,prepend=t[0])>30_000_000)
    stops = broken | (states[:,4]!=1) | (states[:,1]<0.)
    last = np.maximum.accumulate(np.where(stops,t,0))
    return (ix>=0)&(times-t[ix]<30_000_000)&(times-last[ix]>=300_000_000)


def _windows(rows, indexes, states, actions, history, future, ready, *, selectors=None):
    # Only the pre-exposure vehicle samples warm the counterfactual PID.
    # Subsequent native targets are frozen exogenous references on the loss
    # side. Never feed them or the future wheel labels to predict()/vote().
    if not states or not actions or not len(indexes):
        return
    states = np.asarray(sorted(states),float)
    actions = np.asarray(sorted(actions),float)
    stamps = rows['stamp_ns'][indexes,None]+NS*np.arange(-PRE,POST)
    cmd = actions[:,0].searchsorted(stamps,side='right')-1
    cs = states[:,0].searchsorted(stamps[:,:PRE],side='right')-1
    usable = ((cmd>=0).all(1)&(cs>=0).all(1)&((stamps-actions[cmd,0])<100_000_000).all(1)
              &((stamps[:,:PRE]-states[cs,0])<30_000_000).all(1))
    usable &= np.isfinite(states[cs,1:]).all((1,2)) & (abs(actions[cmd,1])<=.3).all(1)
    usable &= ((states[cs,1]>=0.)&(states[cs,1]<60.)&(abs(states[cs,2])<720.)).all(1)
    commands = actions[cmd,:2]
    if selectors is not None:
        data,plans,switches,delays,poses,parameters = selectors
        selection = track.select(stamps,plans,switches,delays,states,commands,
                                 actions[cmd,2].astype(bool),poses,parameters)
        if selection is None:
            return
        available,lane,change,same,speed,permit,indicator,pedal = selection
        usable &= available.all(1)
        data['k5_lane_ticks'][indexes] = lane
        data['k5_change'][indexes] = change
        data['k5_same'][indexes] = same[:,PRE:]
        data['k5_speed'][indexes] = speed[:,PRE:]
        data['k5_clear'][indexes] = clear_history(states,rows['published_ns'][indexes])
        data['k5_permit'][indexes] = (permit[:,PRE:] & (actions[cmd[:,PRE:],3]==0)
                                      & clear_history(states,stamps[:,PRE:]))
        data['k5_pedal'][indexes] = pedal[:,PRE:]
        data['k5_indicator'][indexes] = indicator[:,PRE:]
    ix = np.asarray(indexes)[usable]
    history[ix,:,:3] = states[cs[usable],1:4]
    history[ix,:,3] = commands[usable,:PRE,1]
    future[ix] = commands[usable,PRE:]
    ready[ix] = True


def _segment(root, key, inventory, check):
    import archive
    folder = link.plain(root/'realdata'/key)
    entry = inventory[key]
    manifest = link.doc(folder/'verified.json')
    if manifest['sha256'] != entry['sha256']:
        raise ValueError('조향 로그의 두 검증 기록이 다릅니다.')
    path = link.plain(folder/'rlog.zst')
    size = entry['meta']['rlog.zst'][0]
    if not 0 < size <= 128<<20 or path.stat().st_size != size:
        raise ValueError('조향 로그 크기 오류')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry['sha256']['rlog.zst']:
        raise ValueError('조향 로그 무결성 오류')
    yield from archive.read_events(BytesIO(raw),check)


def _reference(m):
    position = m.position
    if not np.array_equal(np.asarray(list(position.t)),GRID):
        raise ValueError('주행 모델 시간축 오류')
    xyz = np.array([list(position.x),list(position.y),list(position.z)]).T
    v = m.velocity
    speed = np.linalg.norm(np.array([list(v.x),list(v.y),list(v.z)]),axis=0)
    if xyz.shape != (33,3) or speed.shape != (33,):
        raise ValueError('주행 모델 경로 크기 오류')
    return np.column_stack((xyz, np.maximum(speed,1.),list(m.orientation.z),list(m.orientationRate.z)))


def attach(home, rows, check):
    """No synthetic native references. Missing data remains explicitly unscored."""
    root = link.plain(home/'자동수집')
    if not (root/'수집목록.json').is_file():
        return rows,dict(status='unavailable',matched=0)
    import archive
    index = link.doc(root/'수집목록.json',64<<20)
    keys = defaultdict(dict)
    for i,(route,frame,stamp) in enumerate(zip(rows['route'],rows['frame'],rows['published_ns'],strict=True)):
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}',str(route)) or frame < 0:
            raise ValueError('주행 자료 식별 오류')
        keys[str(route)][int(stamp)] = i
    if sum(map(len,keys.values())) != len(rows['id']):
        raise ValueError('중복된 주행 모델 발행 시각')
    native = np.zeros((len(rows['id']),33,6))
    live = np.zeros((len(native),6))
    ok = np.zeros(len(native),bool)
    history = np.zeros((len(native),PRE,4))
    future = np.zeros((len(native),POST,2))
    ready = np.zeros(len(native),bool)
    uncertainty = np.zeros((len(native),33))
    data = track.arrays(len(native),PRE+POST)
    data['k5_same'] = np.zeros((len(native),POST),bool)
    data['k5_speed'] = np.zeros((len(native),POST))
    data['k5_permit'] = np.zeros((len(native),POST),bool)
    data['k5_clear'] = np.zeros(len(native),bool)
    data['k5_pedal'] = np.zeros((len(native),POST),np.uint8)
    data['k5_indicator'] = np.zeros((len(native),POST),np.int8)
    digests = []
    for route, lookup in keys.items():
        # Frame numbers locate candidate files only. Require exact publication
        # and camera identities, and agreement with the authenticated six points.
        candidates = {int(rows['frame'][i])//1200 for i in lookup.values()}
        seen = set()
        delays, parameters = [], []
        states, actions = [], []
        switches, geometry, models, plans, poses = [],[],{},{},[]
        wanted = sorted(lookup)
        for shift in (0,-1,1):
            segments = {int(rows['frame'][i])//1200+shift for i in lookup.values()
                        if (not ok[i] or (shift==-1 and rows['frame'][i]%1200<45)
                            or (shift==1 and rows['frame'][i]%1200>1160))}
            for n in sorted(segments-seen):
                key = f'{route}--{n}'
                if key not in index or n < 0 or (n-shift) not in candidates:
                    continue
                seen.add(n)
                check()
                captures = {}
                car = None
                for name,event in _segment(root,key,index,check):
                    t = int(event.logMonoTime)
                    if name == 'carParams':
                        car = event.carParams.fingerprint
                        if car and car != archive.FINGERPRINT:
                            raise ValueError('K5 이외 차종의 기록입니다.')
                    elif name == 'liveParameters':
                        lp = event.liveParameters
                        valid = (lp.valid and lp.sensorValid and lp.posenetValid
                                 and lp.angleOffsetValid and lp.steerRatioValid)
                        parameters.append((t,float(lp.steerRatio),float(lp.stiffnessFactor),
                                           float(lp.roll),float(lp.angleOffsetDeg),valid))
                        geometry.append((t,lp.centerToFrontRatio))
                    elif name == 'livePose':
                        pose = event.livePose
                        poses.append((t,pose.inputsOK and pose.posenetOK and pose.sensorsOK))
                    elif name == 'carrotMan':
                        switches.append((t,event.carrotMan.vTurnSpeed))
                    elif name == 'lateralPlan':
                        q = event.lateralPlan
                        when = int(q.modelMonoTime)
                        if when in plans:
                            plans[when] = (t,None)
                        else:
                            plans[when] = (t,track.plan(q))
                    elif name == 'liveDelay':
                        delays.append((t,float(event.liveDelay.lateralDelay)))
                    elif name == 'carState':
                        cs = event.carState
                        speed = cs.vEgo if cs.canValid and not cs.canTimeout else -1.
                        states.append((t,speed,cs.steeringAngleDeg,cs.rate,track.conditions(cs),
                                       int(cs.right)-int(cs.left),int(cs.gasPressed)+2*int(cs.brakePressed)))
                    elif name == 'modelV2':
                        m = event.modelV2
                        actions.append((t,float(m.action.desiredCurvature),track.lane_change(m),m.meta.laneChangeState))
                        pos = bisect_right(wanted,t-1)
                        if pos<len(wanted) and wanted[pos]-t<=700_000_000:
                            models[t] = _reference(m)
                        if t not in lookup:
                            continue
                        i = lookup[t]
                        if (ok[i] or t in captures or m.frameIdExtra!=rows['frame'][i]
                                or m.timestampEof!=rows['model_ns'][i]):
                            raise ValueError('카메라와 모델의 프레임이 다릅니다.')
                        captures[t] = (models[t],float(m.action.desiredCurvature),list(m.position.yStd))
                digests.append(index[key]['sha256']['rlog.zst'])
                # The static fingerprint may be published late. Dynamic channels
                # can be written out of order, but must precede model publication.
                if car != archive.FINGERPRINT:
                    continue
                parameters.sort()
                delays.sort()
                for t,(grid,target,std) in captures.items():
                    i = lookup[t]
                    a = bisect_right(parameters,t,key=lambda row:row[0])
                    b = bisect_right(delays,t,key=lambda row:row[0])
                    if not (a and b and parameters[a-1][-1] and t-parameters[a-1][0]<200_000_000
                            and t-delays[b-1][0]<=500_000_000):
                        continue
                    six = np.column_stack([np.interp(TIMES,GRID,q-q[0]) for q in grid[:,:2].T])
                    values = np.array([target,*parameters[a-1][1:5],delays[b-1][1]])
                    if (not np.isfinite(grid).all() or not np.isfinite(values).all()
                            or not np.allclose(six,rows['paired'][i],atol=3.e-5,rtol=0.)
                            or not (abs(values[0])<=.3 and 1.<values[1]<40. and .1<=values[2]<=5.
                                    and abs(values[3])<.3 and abs(values[4])<15. and 0.<values[5]<=1.)):
                        raise ValueError('같은 시각의 주행 경로 또는 차량 파라미터가 다릅니다.')
                    live[i],native[i],ok[i] = values,grid,True
                    if len(std)==33 and np.isfinite(std).all():
                        uncertainty[i] = std
        switches.sort()
        geometry.sort()
        track.reconstruct(data,lookup,models,plans,geometry,switches,native,ok,check)
        _windows(rows,list(lookup.values()),states,actions,history,future,ready,
                 selectors=(data,plans,switches,delays,sorted(poses),parameters))
    ready &= ok & data['k5_native']
    status = 'complete' if ready.all() else 'partial' if ok.any() else 'unavailable'
    receipt = dict(status=status, matched=int(ok.sum()), windows=int(ready.sum()), total=len(ok),
                   reconstructed=int(data['k5_native'].sum()),lanes=int(data['k5_lane'].sum()),
                   digest=hashlib.sha256(''.join(sorted(digests)).encode('ascii')).hexdigest())
    if not ok.any():
        return rows,receipt
    return dict(rows,k5_live=live,k5_path=native,k5_valid=ok,k5_ready=ready,
                k5_history=history,k5_future=future,k5_std=uncertainty,**data),receipt
