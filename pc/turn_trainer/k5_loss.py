"""Offline, actuator-aware calibration of the two deployable V5 motion heads."""
from __future__ import annotations

import numpy as np

import k5_coach as coach
import k5_control as k
import k5_field
import k5_projection as projection
import k5_replay as replay
import k5_response as plant
import k5_virtual as virtual_test
import loop_transfer as transfer
import turn_models as models
import turn_motion as motion
import turn_path

REVISION = 'K5-acados-torque-3'


def _weights(ids, gain):
    # Give every turn equal total mass. A long turn cannot dominate.
    mass = np.ones(len(ids))
    for i in np.unique(ids):
        mask = ids==i
        mass[mask] = gain[mask]/gain[mask].mean()
    return mass


def manual_weights(rows, simulator):
    """Local sensitivity probes are for importance only, never interventions."""
    ix = simulator.index
    speed = np.maximum(rows['x'][:,8].astype(float),2.)
    target = rows['k5_live'][:,0]
    step = np.minimum(.25/speed**2,.85*abs(target))
    probes = np.column_stack((np.zeros_like(step),step,-step))
    result = simulator.run(probes,sequence=False)
    cost = result['loss']
    best = 1+cost[:,1:].argmin(1)
    i = np.arange(len(ix))
    gain = cost[:,0]-cost[i,best]
    angle = result['angle'].mean(2)
    path = result['path'].mean(2)
    useful = ((gain>.01)&(angle[i,best]<angle[:,0])&(path[i,best]<path[:,0])
              &(result['output'][i,best]!=result['output'][:,0]).any(1))
    measured = abs(rows['x'][ix,10])<85.
    raw = np.ones(len(step))
    raw[ix] = .35+np.where(useful,np.minimum(4.,np.maximum(0.,gain)*6.)*np.where(measured,1.,.25),0.)
    anchor = rows.get('k5_anchor',np.ones(len(step),bool))
    return _weights(rows['id'][anchor],raw[anchor]),dict(windows=len(ix),usable=int(useful.sum()),
        in_range=int((useful&measured).sum()),expired=int((result['pulses']==0).sum()))


def control_weights(rows, simulator):
    """An extra fit on locally controllable training labels only.

    The existing geometric teacher still sees the whole turn. This fit
    gets no gradient from a block where a pedal, timing, motion, rounding
    or the rate limit prevents a useful change. Never feed these labels
    into the policy. The two probes are local sensitivity tests only.
    """
    ix = simulator.index
    target = rows['k5_live'][:,0]
    speed = np.maximum(rows['x'][:,8].astype(float),2.)
    step = np.minimum(.25/speed**2,.85*abs(target))
    probes = np.column_stack((np.zeros_like(step),step,-step))
    result = simulator.run(probes,first_block=True)
    old = result['output'][:,:1]
    usable = (result['output'][:,1:]!=old).any(axis=2)
    movement = abs(result['wheel'][:,1:]-result['wheel'][:,:1]).max(axis=2)
    for field in ('angle','path'):
        err = result[field].mean(axis=2)
        usable &= err[:,1:]<err[:,:1]
    gain = result['loss'][:,:1]-result['loss'][:,1:]
    usable &= (gain>.01)&(movement>=.1)
    best = np.max(np.where(usable,gain,0.),axis=1)
    mask = best>0.
    near = abs(rows['x'][ix,10])<85.
    selected = ix[mask]
    drives = len(np.unique(rows['route'][selected]))
    info = dict(blocks=int(mask.sum()),measured_range=int((mask&near).sum()),
                turns=len(np.unique(rows['id'][selected])),drives=drives)
    if drives<2 or info['turns']<2:
        return None,info
    raw = np.zeros(len(target))
    raw[ix] = np.minimum(1.,best/.15)*np.where(near,1.,.25)
    return raw[rows.get('k5_anchor',np.ones(len(raw),bool))],info


def virtual_weights(rows, check):
    """Re-evaluate the teacher's path with the same quantized plant.

    Historical virtual examples have a measured pose but no torque history.
    Compare a cold start and a steady-state estimate. Require consistent
    progress. These probes never create a paired comma trajectory.
    """
    x = rows['x'].astype(float)
    speed, wheel = x[:,8],-x[:,10]
    rate = (x[:,6]-x[:,10])*4.
    vm = k.Geometry(speed,batch=True)
    current = vm.actual(wheel)
    old = np.degrees(np.arctan(-current*k.BASE))
    p,y = rows['y'][:,3].T
    goal = np.degrees(np.arctan2(-2*k.BASE*y,p*p+y*y+2.*(k.BASE-k.FRONT)*p))
    options = np.column_stack([old,np.clip(goal,-28.,28.)])
    if 'k5_state' in rows:
        # Score the deployed preview conversion from an identical state.
        initial = rows['k5_state']
        choices = np.column_stack([initial[:,9],virtual_test.commands(rows['y'])])
        trial = virtual_test.score(rows,choices,check)
        wheel = trial['angle'][:,0]-trial['angle'][:,1]
        path = trial['path'][:,0]-trial['path'][:,1]
        gain = trial['loss'][:,0]-trial['loss'][:,1]
        improved = trial['motion'][:,1] & (wheel>0.) & (path>0.)
        return _weights(rows['id'],.5+np.where(improved,np.clip(gain,0.,2.),0.))
    match = (plant.STIFF+plant.LOAD*speed**2/(1.+.00115*speed**2))*wheel
    estimate = np.clip(np.rint(match),-k.MAX,k.MAX)
    gain = []
    for prior in (np.zeros_like(estimate),estimate):
        z = np.zeros_like(prior)
        start = np.column_stack((speed,wheel,rate,current,z,prior,z,z,old,goal,*([prior]*plant.PIPE)))
        paths,angles,counts,full,slew = coach.rollout(start,options,goal,delay=replay.CAMERA_MS//10,hold=5,check=check)
        residual = abs(paths-rows['y'][:,None,:3,1])
        cost = residual@np.array([.5,1.,.6])+.24*full+.08*slew
        moves = (counts[:,1]>0)&(abs(angles[:,1]-angles[:,0]).max(1)>=.1)
        gain.append(np.where(moves,cost[:,0]-cost[:,1],0.))
    robust = np.minimum(*gain)
    return _weights(rows['id'],.5+np.clip(robust/.05,0.,2.))


def paths(net,rows):
    return tuple(models.predict(models.FUSION,net,transfer.inputs(rows,joint))[0] for joint in (False,True))


def _near(net,rows,parent,importance,key):
    """Fit the first two headings separately. No use of the validation drive."""
    joint = key=='joint_heading'
    side,z,_,start,_ = motion._basis(transfer.inputs(rows),parent,rows['paired'] if joint else None)
    start += (z*net['motion'][key]).sum(2)
    desired,_ = motion.segments(rows['y'],side)
    error = (desired-start+np.pi)%(2.*np.pi)-np.pi
    mass = transfer._turn_mass(rows['id'])*importance
    def solve(mask):
        if not mask.any():
            raise ValueError('회전 방향 갱신의 주행 분리 오류')
        coeff = np.zeros((2,len(transfer.COLUMNS)))
        for _ in range(3):
            for j in range(2):
                design = z[:,j,transfer.COLUMNS]
                residual = error[:,j]-design@coeff[j]
                weights = mass*mask/mass[mask].sum()/np.sqrt(1.+(residual/.04)**2)
                lhs = design.T*weights
                step = np.linalg.solve(lhs@design+.003*np.eye(len(transfer.COLUMNS)),lhs@error[:,j])
                coeff[j] = np.clip(step,-transfer.MAX_COEFFICIENT,transfer.MAX_COEFFICIENT)
        return coeff
    value = solve(np.ones(len(mass),bool))
    if joint:
        for drive in np.unique(rows['route']):
            value = np.where(value*solve(rows['route']!=drive)>0.,value,0.)
    return value


def _candidates(net,rows,parent,virtual,importance,sim_weight,physical,focus=None):
    """Two short horizons, with a separate fit for controllable blocks."""
    sim = _near(net,virtual,transfer.previous(net,virtual),sim_weight,'heading')
    directions = [{},{}] if focus is None else [{},{},{}]
    for key in transfer.HEADS:
        original = net['motion'][key]
        directions[0][key] = (physical['motion'][key]-original)[:2,transfer.COLUMNS].astype(float)
        manual = _near(net,rows,parent,importance,key)
        directions[1][key] = transfer.consensus(manual,sim)
        if focus is not None:
            directions[2][key] = transfer.consensus(_near(net,rows,parent,focus,key),sim)
    for direction in directions:
        for scale in ((.5,.5),(1.,1.),(1.,0.),(0.,1.),(1.5,1.5)):
            updated = dict(net['motion'])
            cap = transfer.MAX_COEFFICIENT
            for key in transfer.HEADS:
                step = direction[key]*np.asarray(scale)[:,None]
                weights = updated[key].copy()
                weights[:,transfer.COLUMNS] += transfer.TEMPORAL@np.clip(step,-cap,cap)
                updated[key] = weights
            yield dict(net,motion=motion.validate(updated))


def _field_steps(net,rows,parent,virtual,sim_weight,gain,available,check):
    """Use the Jacobian of the two earliest measured positions.

    Restrict the search to physical heading columns shared by car and
    simulation. The signed regression uses nested held-out predictions.
    An additional loss at the actual operating point ranks combinations.
    Never transfer a virtual vehicle target as a native plan.
    """
    if len(np.unique(rows['route'][available]))<2:
        return
    sim_base = transfer.previous(net,virtual)
    sim = _near(net,virtual,sim_base,sim_weight,'heading')
    observed = transfer.previous(net,rows)
    terms = {}
    # A first-order approximation only orders steps. Full MPC, steering
    # limits, response and exact geometry are evaluated on complete models.
    for key in transfer.HEADS:
        joint = key=='joint_heading'
        live = transfer.Objective(rows,observed,net['motion'],joint=joint)
        start = live.start[:,:2]
        dt = live.step[:,:2]
        sin,cos = np.sin(start),np.cos(start)
        change = np.stack((-sin,cos*live.side),axis=2)
        delta = dt[:,:,None]*np.stack((cos,sin*live.side),axis=2)
        residual = delta.cumsum(1)-rows['y'][:,:2]
        unit = residual/np.maximum(np.linalg.norm(residual,axis=2,keepdims=True),.01)
        slope = (dt[:,:,None]*change*np.flip(np.flip(unit,axis=1).cumsum(1),axis=1)).sum(2)
        terms[key] = slope[:,:,None]*live.heading[:,:2,:].sum(1).reshape(len(dt),2,-1)
    # Rows receiving higher density in a recent, disjoint drive get more
    # influence. Keep all manual turns represented and cap every coefficient.
    base = transfer._turn_mass(rows['id'])
    focus = base*gain*available
    focus /= focus.sum()
    seen = set()
    for importance in (gain, gain*(.1+available)):
        fit = {key:_near(net,rows,parent,importance,key) for key in transfer.HEADS}
        for priority in (0.,.5,.9):
            check()
            directions = {}
            for key in transfer.HEADS:
                real = fit[key]
                gradient = np.einsum('n,nij->ij',base*(1.-priority)+focus*priority,terms[key])
                benefit = np.einsum('n,nij->ij',focus,terms[key])
                keep = (gradient*real<0.) & (benefit*real<0.) & (real*sim>0.)
                step = np.where(keep,transfer.consensus(real,sim),0.)
                directions[key] = step
            for scale in (.125,.25,.375,.5,.625):
                result = dict(net['motion'])
                fingerprint = []
                for key in transfer.HEADS:
                    cap = transfer.MAX_COEFFICIENT
                    step = np.clip(directions[key]*scale,-cap,cap)
                    edited = result[key].copy()
                    edited[:,transfer.COLUMNS] += transfer.TEMPORAL@step
                    result[key] = edited
                    fingerprint.append(edited.tobytes())
                if tuple(fingerprint) not in seen:
                    seen.add(tuple(fingerprint))
                    yield dict(net,motion=motion.validate(result))


def _prepare(net,rows):
    """Reuse only frozen quantities within this split. See turn_models.predict."""
    f = transfer.inputs(rows)
    old = transfer.previous(net,rows)
    gate = turn_path.probability(net['path'],f['x'])[:,None,None]
    direct = gate*turn_path.direct(net['path'],net,f)
    def run(candidate):
        return tuple(direct+(1.-gate)*motion.predict(candidate['motion'],transfer.inputs(rows,j),old)
                     for j in (False,True))
    return run


def assess(data,mass,*,drives=None,ids=None):
    """Paired, equal-turn training errors; compare only within a fixed delay."""
    def change(field):
        return mass@(field-field[:,:1])
    movement = abs(data['wheel']-data['wheel'][:,:1]).max(2)>=.1
    result = dict(loss=change(data['loss']),angle=change(data['angle'].mean(2)),
                  path=change(data['path'].mean(2)),full=change(data['full']),slew=change(data['slew']),
                  motion=movement.sum(0))
    if drives is not None:
        loss = data['loss']-data['loss'][:,:1]
        result['worst_drive'] = np.max([mass[drives==d]@loss[drives==d] for d in np.unique(drives)],axis=0)
        result['motion_drives'] = np.array([len(set(drives[mask])) for mask in movement.T])
        result['motion_turns'] = np.array([len(set(ids[mask])) for mask in movement.T])
    return result


def choose(scores,geometric,simulation=None):
    """A measured improvement must survive task, delay and drive checks.

    Preserve both independent baselines. Unqualified but directionally
    useful probes can be inspected on the PC. No probe authorizes a
    real vehicle, a selected simulation model or another training fold.
    """
    if (not np.isfinite(geometric).all() or replay.CAMERA_MS not in scores
            or not all(np.isfinite(list(q.values())).all() for q in scores.values())):
        raise ValueError('조향 검증 결과에 누락된 수치가 있습니다.')
    nominal = scores[replay.CAMERA_MS]
    eligible = (geometric<=geometric[0]*1.005).all(1)
    eligible[:2] = False
    if simulation is None or not eligible.any():
        return 0,False
    if not np.isfinite(list(simulation.values())).all():
        raise ValueError('가상 조향 결과에 누락된 수치가 있습니다.')
    # Every proposed vector is tested as a unit. Independent readouts
    # must retain their geometric quality. No credit for mere actuation.
    eligible &= (simulation['motion']>=2)
    for key in ('angle','path','loss'):
        eligible &= (simulation[key]<0.) & (nominal[key]<0.)
        eligible &= np.max([q[key] for q in scores.values()],axis=0)<=0.
    for key in ('full','slew'):
        eligible &= simulation[key]<=.01
    if not eligible.any():
        return 0,False
    robust = eligible & (nominal['motion']>=2)
    if 'motion_drives' in nominal:
        robust &= (nominal['motion_drives']>=2) & (nominal['motion_turns']>=2)
    for q in scores.values():
        robust &= (q['full']<=0.) & (q['slew']<=0.)
        if 'worst_drive' in q:
            robust &= q['worst_drive']<=0.
    # The product ranks a common reduction in training losses without a
    # unit-dependent trade-off. Each input must already pass its own gates.
    gain = -nominal['loss']-np.mean([q['loss'] for q in scores.values()],axis=0)
    utility = -simulation['loss']*gain
    choice = robust if robust.any() else eligible
    return int(np.argmax(np.where(choice,utility,-np.inf))),bool(robust.any())


def field_experiment(scores, geometry, reachable, virtual):
    """A separate, non-promotable geometry experiment for sparse control data.

    Keep the existing selector independent. Ties in the manual steering loss
    can inform research, never a positive finding about steering performance.
    Require improved real paths on both heads, including field-weighted
    opportunities, and improved simulated response beyond the torque limiter.
    """
    if virtual is None or reachable is None:
        return 0
    geometry = np.asarray(geometry,float)
    reachable = np.asarray(reachable,float)
    if (geometry.shape!=reachable.shape or geometry.ndim!=2 or geometry.shape[1]!=2
            or not np.isfinite([geometry,reachable]).all() or np.any(geometry<0.)
            or np.any(reachable<0.) or not np.isfinite(list(virtual.values())).all()):
        raise ValueError('실차 조건 학습 오차를 확인하세요.')
    keep = (geometry<geometry[0]).all(1)&(reachable<reachable[0]).all(1)
    keep[:2] = False
    keep &= virtual['motion']>=2
    for key in ('angle','path','loss'):
        keep &= virtual[key]<0.
    for key in ('full','slew'):
        keep &= virtual[key]<=.01
    for score in scores.values():
        for key in ('angle','path','loss','full','slew','worst_drive'):
            if key in score:
                keep &= np.asarray(score[key])<=0.
    if not keep.any():
        return 0
    # Rank the already eligible models by the product of three gains.
    # Treat the weaker path head as limiting in both real-data strata.
    improvement = (reachable[0]-reachable).min(1)*(geometry[0]-geometry).min(1)
    return int(np.argmax(np.where(keep,-virtual['loss']*improvement,-np.inf)))


def fit(net,rows,parent,virtual,check,sim_weight=None,control_rows=None,*,field=None):
    """Refit only on the current training split. Never advance from a prior edit."""
    original = transfer.calibrated(net,rows,parent,virtual,check)
    observations = control_rows if control_rows is not None else rows
    if ('k5_ready' not in observations or
            not (observations['k5_ready']&observations.get('k5_anchor',True)).any()):
        return original,dict(status='unavailable')
    anchor = observations.get('k5_anchor',np.ones(len(observations['id']),bool))
    if any(not np.array_equal(observations[q][anchor],rows[q]) for q in ('route','id','stamp_ns','frame')):
        raise ValueError('학습 주행과 광각 재생의 기준 시점이 다릅니다.')
    sim = replay.Replay(observations,check)
    importance,detail = manual_weights(observations,sim)
    focus,detail['control'] = control_weights(observations,sim)
    if sim_weight is None:
        sim_weight = virtual_weights(virtual,check)
    # A disjoint assisted drive sets density ratios only. The signed target
    # still comes exclusively from a manual example or a simulated road.
    # Recompute the denominator on the training split, never the held drive.
    opportunity = None
    if field and field['status']=='calibrated':
        gain = k5_field.weights(rows,field)
        importance = _weights(rows['id'],importance*gain)
        sim_weight = _weights(virtual['id'],sim_weight*k5_field.weights(virtual,field))
        if focus is not None:
            focus = focus*gain
        available = observations['k5_clear'][anchor] & observations['k5_ready'][anchor]
        opportunity = transfer._turn_mass(rows['id'])*gain*available
        if len(np.unique(rows['route'][available]))<2 or opportunity.sum()<=0.:
            opportunity = None
        else:
            opportunity /= opportunity.sum()
        detail['field'] = dict(source=field['source']['digest'],up=int((gain>1.).sum()),
                               down=int((gain<1.).sum()),clear=int(observations['k5_clear'].sum()))
    physical = transfer.calibrated(net,rows,parent,virtual,check,importance=importance,sim_weight=sim_weight)
    candidates = [net,original['combined']]
    candidates.extend(_candidates(net,rows,parent,virtual,importance,sim_weight,physical['combined'],focus))
    if opportunity is not None:
        candidates.extend(_field_steps(net,rows,parent,virtual,sim_weight,gain,available,check))
    supervised = len(candidates)
    if 'k5_state' in virtual:
        candidates.extend(virtual_test.proposals(virtual,net,check))
    mass = transfer._turn_mass(rows['id'])
    geometry,edits,bounds,reachable = [],[],[],[]
    predict = _prepare(net,observations)
    for candidate in candidates:
        check()
        solo,joint = predict(candidate)
        errors = [np.linalg.norm(p[anchor,:2]-rows['y'][:,:2],axis=2).mean(1) for p in (solo,joint)]
        geometry.append([float(mass@error) for error in errors])
        if opportunity is not None:
            reachable.append([float(opportunity@error) for error in errors])
        correction,_,limits = projection.project(observations,solo,joint,check)
        edits.append(correction)
        bounds.append(limits)
    edits = np.column_stack(edits)
    bounds = np.stack(bounds,axis=1)
    weights = transfer._turn_mass(observations['id'][sim.index])
    scores = {ms:assess(sim.run(edits,camera_ms=ms,bounds=bounds),weights,
                        drives=observations['route'][sim.index],ids=observations['id'][sim.index])
              for ms in replay.TRAIN_DELAYS}
    physical_test = virtual_test.compare(virtual,net,candidates,check) if 'k5_state' in virtual else None
    selected,passed = choose(scores,np.asarray(geometry),physical_test)
    results = {str(ms):{name:vec.tolist() for name,vec in q.items()} for ms,q in scores.items()}
    detail.update(status='trained',selected=selected,candidates=len(candidates),qualified=passed,
                  search='retain' if not selected else 'controller' if selected>=supervised else 'supervised',
                  controller_candidates=len(candidates)-supervised,
                  training_gain=float(-scores[replay.CAMERA_MS]['loss'][selected]),
                  deltas=results,geometry=geometry,
                  virtual={k:v.tolist() for k,v in (physical_test or {}).items()})
    variants = dict(original,combined=candidates[selected],path_only=original['combined'])
    if field and field['status']=='calibrated':
        alternative = field_experiment(scores,geometry,reachable or None,physical_test)
        variants['field'] = candidates[alternative]
        detail['field'].update(selected=alternative,geometry=reachable,enabled=False)
    return variants,detail
