"""Drive-held-out metrics. Keep authority, integer outputs and motion distinct."""
from __future__ import annotations

import numpy as np

import k5_loss
import k5_projection
import k5_replay
from loop_transfer import _turn_mass


def _mean(ids,x):
    return float(_turn_mass(ids)@x) if len(ids) else None


def effects(output, old, new, plain):
    """Separate lost, modified and newly created post-limit steering effects."""
    a,b = output[:,old],output[:,new]
    base = output[:,plain]
    affected = a!=base
    active = b!=base
    changed = a!=b
    return dict(changed=int(changed.sum()),assisted=int(active.sum()),
                retained=int((active & affected & ~changed).sum()),
                lost=int((affected & ~active).sum()),gained=int((active & ~affected).sum()),
                modified=int((active & affected & changed).sum()))


def stages(data,old,new):
    """Count aligned 100 Hz differences including carry-over from earlier ticks."""
    def changed(name):
        values = data[name]
        return values[:,old]!=values[:,new]
    desired,raw,delivered = map(changed,('target','request','output'))
    return dict(target_ticks=int(desired.sum()),requested_ticks=int(raw.sum()),
                masked_ticks=int((raw&~delivered).sum()),carry_ticks=int((~raw&delivered).sum()))


def opportunities(sim,edits,response,old,new,ms):
    """Partition the timed differences, counting brake first if both pedals are down.

    A frame can reach several ticks or replay windows. A later change due to
    stored controller state is deliberately counted by stages(), not here.
    """
    changed = abs(edits[:,old]-edits[:,new])>1.e-10
    frames = sim.schedule[ms]
    valid = (frames>=0)&changed[frames]
    reached = len(np.unique(frames[valid]))
    pedal = sim.rows['k5_pedal'][sim.index]
    if (pedal.shape!=valid.shape or not np.isin(pedal,[0,1,2,3]).all()
            or ((pedal!=0)&sim.permit).any()):
        raise ValueError('가감속 페달과 차량 보류 기록이 다릅니다.')
    answer = dict(changed_frames=int(changed.sum()),timed_frames=reached,
                  missing_frames=int(changed.sum())-reached,slots=int(valid.sum()))

    def partition(name,mask):
        answer[name] = int((valid&mask).sum())
        valid[mask] = False

    partition('brake',pedal>=2)
    partition('gas',pedal==1)
    partition('vehicle',~sim.permit)
    partition('motion',abs(response['permitted'][:,old]-response['permitted'][:,new])<=1.e-10)
    partition('curvature',(abs(response['filtered'][:,old]-response['filtered'][:,new])<=1.e-10)
              | (response['target'][:,old]==response['target'][:,new]))
    answer['delivered'] = int(valid.sum())
    return answer


def compare(rows,pred,check=lambda:None):
    """A fresh controller for each one-second anchor. Never fit on these results."""
    if not rows or 'k5_ready' not in rows or not (rows['k5_ready']&rows.get('k5_anchor',True)).any():
        return dict(status='unavailable',problems=['no_windows'])
    sim = k5_replay.Replay(rows,check)
    ix = sim.index
    ids = rows['id'][ix]
    edits,counts,bounds = [],[],[]
    modes = list(pred)
    if 'current' not in modes or 'combined' not in modes or 'plain' in modes:
        raise ValueError('조향 비교 모델을 확인하세요.')
    modes = ['current']+[q for q in modes if q!='current']
    for name in modes:
        check()
        correction,proposed,limits = k5_projection.project(rows,*pred[name],check)
        bounds.append(limits)
        edits.append(correction)
        counts.append(int(proposed.sum()))
    edits = np.column_stack(edits)
    # Explicit no-advisory reference. Never a human torque label.
    edits = np.column_stack([edits,np.zeros(len(edits))])
    modes.append('plain')
    counts.append(0)
    bounds = np.stack([*bounds,np.zeros_like(bounds[0])],axis=1)
    data = sim.run(edits,bounds=bounds,trace=True)
    old = modes.index('current')
    active = abs(rows['x'][ix,10])<85.
    sides = rows['side'][ix]
    routes = rows['route'][ix]
    low = rows['x'][ix,8]<7.
    valid = rows['k5_valid']
    trial = modes.index('combined')
    mass = _turn_mass(ids)
    result = dict(status='measured',controller=k5_loss.REVISION,camera_ms=k5_replay.CAMERA_MS,
                  windows=len(ix),frames=len(valid),matched=int(valid.sum()),turns=len(set(ids)),
                  reconstructed=int(rows['k5_native'].sum()),lane=int(rows['k5_lane'].sum()),
                  mpc_sha256=k5_projection.mpc.SHA256,
                  permit_ticks=int(rows['k5_permit'][ix].sum()),
                  raw_lanes=int(rows['k5_lines'].sum()),
                  lane_ticks=int(sim.lanes[:,k5_replay.PRE:].sum()),
                  pulses=int(data['pulses'].sum()),ticks=len(ix)*k5_replay.POST,
                  anchors=int(rows.get('k5_anchor',np.ones(len(valid),bool)).sum()),
                  low=int(low.sum()),in_range=int(active.sum()),models={},delay_trials=[])
    if 'k5_clear' in rows:
        result['clear_frames'] = int(rows['k5_clear'].sum())
    if 'field' in modes and 'k5_pedal' in rows:
        result['field_opportunities'] = opportunities(sim,edits,data,old,modes.index('field'),k5_replay.CAMERA_MS)
    if 'k5_pedal' in rows:
        result['opportunities'] = opportunities(sim,edits,data,old,trial,k5_replay.CAMERA_MS)
    # One trained model and one common reference. Recompute the deadline
    # join and the closed loop for each delay, without changing the split.
    for ms in (*k5_replay.TRAIN_DELAYS,90):
        response = data if ms==k5_replay.CAMERA_MS else sim.run(edits,camera_ms=ms,bounds=bounds,trace=True)
        delta = k5_loss.assess(response,mass)
        result['delay_trials'].append(dict(ms=ms,slots=int(response['pulses'].sum()),
            offered=int(response['offered'][:,trial].sum()),admitted=int(response['admitted'][:,trial].sum()),
            effective=int(response['effective'][:,trial].sum()),
            **effects(response['output'],old,trial,-1),**stages(response,old,trial),
            moved=int(delta['motion'][trial]),angle=float(delta['angle'][trial]),path_mm=float(1000.*delta['path'][trial]),
            loss=float(delta['loss'][trial])))
    for j,name in enumerate(modes):
        curve = abs(edits[:,j]-edits[:,old])>1.e-10
        changed = data['output'][:,j]!=data['output'][:,old]
        moved = abs(data['wheel'][:,j]-data['wheel'][:,old]).max(1)
        angle = data['angle'][:,j,1]
        offset = 1000.*data['path'][:,j,1]
        objective = data['loss'][:,j]
        def group(mask):
            return _mean(ids[mask],objective[mask])
        result['models'][name] = dict(
            proposals=counts[j],projected=int(np.count_nonzero(edits[:,j])),changed_curves=int(curve.sum()),
            available_turns=len(set(ids[data['effective'][:,j]>0])),
            offered=int(data['offered'][:,j].sum()),admitted=int(data['admitted'][:,j].sum()),
            effective=int(data['effective'][:,j].sum()),
            changed_ticks=int(changed.sum()),changed_windows=int(changed.any(1).sum()),
            impact=effects(data['output'],old,j,-1),**stages(data,old,j),
            moved_turns=len(set(ids[moved>=.1])),cuts=int(data['cuts'][:,j].sum()),
            changed_turns=len(set(ids[changed.any(1)])),moved_01=int((moved>=.1).sum()),
            moved_1=int((moved>=1.).sum()),peak_delta=float(moved.max()),
            angle_05=_mean(ids,data['angle'][:,j,0]),angle=_mean(ids,angle),angle_p95=float(np.percentile(angle,95)),
            path_05=_mean(ids,1000.*data['path'][:,j,0]),path=_mean(ids,offset),path_p95=float(np.percentile(offset,95)),
            saturated=int(data['full'][:,j].sum()),slew=int(data['slew'][:,j].sum()),
            loss=_mean(ids,objective),in_range=group(active),low=group(low),left=group(sides==-1),right=group(sides==1),
            drives=[group(routes==route) for route in np.unique(routes)])
    result['problems'] = veto(result)
    return result


def veto(result):
    """A learning diagnostic only. Even a pass never authorizes deployment."""
    if result.get('status')!='measured':
        return ['no_windows']
    new = result['models']['combined']
    problems = []
    if (result['matched']!=result['frames'] or result.get('reconstructed')!=result['frames']
            or result['windows']!=result['anchors']
            or not new['effective'] or not result['in_range'] or not result['low']
            or new['left'] is None or new['right'] is None):
        problems.append('coverage')
    if new['moved_turns']<2:
        problems.append('no_motion')
    if any(item[k]>0. for item in result['delay_trials'] for k in ('angle','path_mm','loss')):
        problems.append('delay')
    for ref in ('current','manual','path_only','plain'):
        if ref not in result['models']:
            continue
        base = result['models'][ref]
        for key in ('angle','path','loss'):
            if new[key]>=base[key]:
                problems.append(ref+'.'+key)
        for key in ('angle_05','path_05','angle_p95','path_p95','low','in_range','left','right','saturated','slew','cuts'):
            if new[key] is not None and new[key]>base[key]:
                problems.append(ref+'.'+key)
        if any(a>b for a,b in zip(new['drives'],base['drives'],strict=True)):
            problems.append(ref+'.drive')
    return problems
