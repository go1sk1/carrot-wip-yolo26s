"""Verified assisted logs describe operating conditions, never steering labels.

Only an aggregate histogram crosses into PC training. It contains no target,
future motion, image, time, route identifier or inferred human intervention.
The last third of the selected drive is excluded from fitting. No transport.
"""
from __future__ import annotations

import hashlib
import math
import re

import numpy as np

import k5_control as control
import k5_records
import k5_track
import simulation_link as link

FORMAT = 1
# Direction, speed (m/s), absolute wheel angle (deg), absolute yaw (rad/s).
EDGES = ((4.,7.,10.),(45.,85.,150.),(.12,.25,.4))
SHAPE = (2,4,4,4)
MIN_TRACKS = 3
MAX_SEGMENTS = 240


def bucket(v, wheel, yaw):
    return np.ravel_multi_index(((yaw>0.).astype(int),*(
        np.searchsorted(edges,abs(value),side='right')
        for edges,value in zip(EDGES,(v,wheel,yaw),strict=True))), SHAPE)


def select(home, excluded):
    """Select one verified, distinct assisted drive. Leave a chronological tail out."""
    root = link.plain(home/'자동수집')
    if not link.plain(root/'수집목록.json').is_file():
        return None
    inventory = link.doc(root/'수집목록.json',64<<20)
    candidates = {}
    excluded = set(map(str,excluded))
    for key,item in inventory.items():
        m = re.fullmatch(r'([a-zA-Z0-9_-]{1,80})--([0-9]{1,6})',key)
        if not m or item.get('kind')!='on' or m[1] in excluded:
            continue
        if 'sha256' not in item:  # metadata-only entries have no verified local log
            continue
        if not link.SHA.fullmatch(item.get('sha256',{}).get('rlog.zst','')):
            raise ValueError('운행 조건 로그의 서명을 확인하세요.')
        candidates.setdefault(m[1],[]).append((int(m[2]),key))
    choices = [q for q in candidates.values() if len(q)>=6]
    if not choices:
        return None
    latest = max(choices,key=lambda q:max(inventory[k]['meta']['rlog.zst'][1] for _,k in q))
    if len({i for i,_ in latest})!=len(latest):
        raise ValueError('운행 조건 로그의 구간 번호가 중복됐습니다.')
    ordered = [k for _,k in sorted(latest)[-MAX_SEGMENTS:]]
    boundary = len(ordered)*2//3
    selected = ordered[:boundary]
    signatures = [inventory[k]['sha256']['rlog.zst'] for k in ordered]
    overlap = {entry.get('sha256',{}).get('rlog.zst') for key,entry in inventory.items()
               if key.rsplit('--',1)[0] in excluded}
    if len(set(signatures))!=len(ordered) or set(signatures)&overlap:
        raise ValueError('중복된 운행 조건 로그입니다.')
    digest = hashlib.sha256(''.join(signatures[:boundary]).encode('ascii')).hexdigest()
    return root,inventory,selected,dict(format=FORMAT,digest=digest,segments=boundary,held=len(ordered)-boundary)


def _collect(events):
    import archive
    states,commands,outputs = [],[],[]
    car = None
    for name,e in events:
        stamp = int(e.logMonoTime)
        if name=='carParams':
            if e.carParams.fingerprint!=archive.FINGERPRINT:
                raise ValueError('운행 조건의 K5 차종이 다릅니다.')
            car = True
        elif name=='carState':
            cs = e.carState
            valid = (k5_track.conditions(cs) and not cs.pressed and not (cs.left and cs.right))
            states.append((stamp,cs.vEgo,-cs.steeringAngleDeg,-cs.yawRate,cs.torque,
                           int(cs.right)-int(cs.left),valid))
        elif name=='carControl':
            cc = e.carControl
            commands.append((stamp,cc.latActive,cc.actuators.torque))
        elif name=='carOutput':
            outputs.append((stamp,e.carOutput.actuators.torque))
    if not car or not states or not commands or not outputs:
        return None
    return tuple(np.asarray(sorted(v),float) for v in (states,commands,outputs))


def _windows(states,commands,outputs):
    """Pre-command state, current recorded request and strictly previous output.

    The +/-2 CAN-unit perturbation is a local headroom probe, not observed
    actuation. It never changes the allowed torque or supplies a target sign.
    Start from a cold history on each segment and across gaps/overrides.
    """
    ts,active,raw = commands.T
    a = states[:,0].searchsorted(ts,side='right')-1
    b = outputs[:,0].searchsorted(ts,side='left')-1
    when,v,wheel,yaw,driver,lamp,permitted = states[a].T
    prior,last = outputs[b].T
    fresh = ((a>=0)&(b>=0)&(ts-when<30e6)&(ts-prior<30e6)&(np.diff(ts,prepend=0)>0)
             &(np.diff(ts,prepend=0)<=30e6))
    good = (fresh&(active==1)&(permitted==1)&np.isfinite([v,wheel,yaw,driver,raw,last]).all(0)
            &(abs(last)<=1.)&(abs(raw)<=1.)&(abs(driver)<5000.)&(abs(wheel)<720.)&(abs(yaw)<2.))
    # Check every intervening carState, even if there was no command at that tick.
    denied = states[states[:,6]!=1,0]
    ix = denied.searchsorted(ts,side='right')
    blocked = np.maximum.accumulate(np.where(good,0.,ts))
    if len(denied):
        blocked = np.maximum(blocked,np.where(ix,denied[ix-1],0.))
    good &= ts-blocked>=300e6
    direction = np.sign(yaw)
    usable = (good&(abs(yaw)>.045)&(wheel*direction>15.)&(lamp*direction>=0.)
              &(v>=4.5/1.7)&(v*3.6<=np.where(direction>0.,40.,60.)))
    # Start at the first usable command, never one tick before it.
    edge = (~usable)|(~np.r_[False,usable[:-1]])|(np.diff(direction,prepend=0)!=0)
    span = ts-np.maximum.accumulate(np.where(edge,ts,0.))
    ix = np.flatnonzero(usable&(span>=330e6))
    if not len(ix):
        return np.zeros(np.prod(SHAPE)),0,0,0
    # A long bend cannot dominate shorter turns. Split at every interruption.
    group = edge.cumsum()[ix]
    _,labels,n = np.unique(group,return_inverse=True,return_counts=True)
    request = np.rint(raw[ix]*control.MAX)
    previous = np.rint(last[ix]*control.MAX)
    def limited(delta):
        return control.limit_torque(np.clip(request+delta,-control.MAX,control.MAX),
                                    previous,driver[ix],batch=True)
    reach = limited(-2)!=limited(2)
    bins = bucket(v[ix],wheel[ix],yaw[ix])
    mass = np.bincount(bins,weights=reach.astype(float)/n[labels],minlength=np.prod(SHAPE))
    return mass,len(ix),int(reach.sum()),len(np.unique(group[reach]))


def profile(selection,check):
    if selection is None:
        return None
    root,inventory,keys,source = selection
    total = np.zeros(np.prod(SHAPE))
    frames = exposed = turns = complete = 0
    for key in keys:
        check()
        values = _collect(k5_records._segment(root,key,inventory,check))
        if values is None:
            continue
        part,n,r,g = _windows(*values)
        total += part
        frames += n
        exposed += r
        turns += g
        complete += 1
    status = 'calibrated' if turns>=MIN_TRACKS and total.sum()>0. else 'insufficient'
    return dict(source=source,status=status,complete=complete,eligible=frames,reachable=exposed,
                groups=turns,mass=total.tolist())


def _features(x):
    v,yaw,hand = x[:,8:11].T
    bins = bucket(v,hand,yaw)
    valid = (abs(yaw)>.045)&(np.sign(yaw)*hand>15.)&(v>=4.5/1.7)
    valid &= (v*3.6<=np.where(yaw>0.,40.,60.))&(yaw*x[:,11]>=0.)
    return bins,valid


def weights(rows,profile):
    """Bounded covariate weighting. Fit statistics on this split only."""
    ids = rows['id']
    if not profile or profile['status']!='calibrated':
        return np.ones(len(ids))
    mass = np.asarray(profile['mass'],float)
    if (mass.shape!=(np.prod(SHAPE),) or not np.isfinite(mass).all() or (mass<0).any()
            or not mass.sum()>0. or profile['groups']<MIN_TRACKS):
        raise ValueError('운행 조건의 학습 분포가 유효하지 않습니다.')
    x = rows['x']
    bins,valid = _features(x)
    _,index,n = np.unique(ids,return_inverse=True,return_counts=True)
    hist = np.bincount(bins,weights=valid/n[index],minlength=len(mass))
    if hist.sum()==0:
        return np.ones(len(ids))
    # Shrink sparse density ratios toward one and bound each frame.
    prior = .01
    ratio = np.sqrt((mass/mass.sum()+prior)/(hist/hist.sum()+prior))
    return np.where(valid,np.clip(ratio[bins],.5,2.),.5)


def training_batches(state,previous,new):
    """Apply the last verified histogram to fitting only, once per sample.

    The bank, evaluation courses, ground truth and replay on disk never
    change. When a replay slot is used again its original weight is read.
    """
    result = state.get('transfer') or {}
    profile = result.get('field') or {}
    if (state.get('transfer_issue') or result.get('enabled') is not False
            or result.get('mode')!='pc-research-only'
            or profile.get('status')!='calibrated' or 'mass' not in profile):
        return previous,new,None
    counts = dict(samples=0,raised=0,lowered=0,cycle=result['cycle'])

    def adjusted(batch):
        if not batch:
            return batch
        x = batch['x']
        _,valid = _features(x)
        # There are no event identifiers on the main replay ring. Balance
        # within this training pool, leaving non-turns at their teacher weight.
        gain = weights(dict(x=x,id=np.zeros(len(x),dtype=int)),profile)
        scale = np.where(valid,.5+.5*gain,1.).astype(np.float32)
        counts['samples'] += int(valid.sum())
        counts['raised'] += int((scale>1.).sum())
        counts['lowered'] += int((scale<1.).sum())
        return dict(batch,weight=batch['weight']*scale)

    return adjusted(previous),adjusted(new),counts
