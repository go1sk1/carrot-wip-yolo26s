"""Delayed, read-only scoring of V5 paths. No inputs to voting, MPC or control."""
from __future__ import annotations

from collections import deque
import math

import numpy as np

from .learned.trajectory import motion_path

SECOND = 1_000_000_000
MAX_GAP = 55_000_000
MIDPOINTS = (np.arange(100)+.5)*.01
STEPS = np.array([100])


def with_learning(record, readout):
    """Detach telemetry from the already submitted request.

    The simulation weight applies to the direct path only. The other path
    includes real driving data and still operates at zero direct weight.
    """
    if readout is None:
        return record
    weight = float(readout.weight[0,0,0])
    direct = readout.direct[0]
    motion = readout.motion[0]
    shift = np.linalg.norm(readout.independent[0]-motion,axis=1)
    if (not 0. <= weight <= 1. or not np.isfinite(shift).all()
            or not np.isfinite(direct[1]).all() or not np.isfinite(motion[1]).all()):
        return record
    learning = dict(direct_weight=weight,independent_shift_mm=float(shift.max()*1000.),
                    direct_1s=direct[1].round(5).tolist(),motion_1s=motion[1].round(5).tolist())
    return dict(record,learning=learning)


def observed_position(rows, stamp):
    """Estimate the body-centre displacement from actual samples bracketing 1 s.

    The same midpoint integration and sign convention as the PC scorer.
    Reject missing boundaries, stale gaps, clock reversals and corrupt signals.
    This measures the driven track, not a desired path or a steering effect.
    """
    start = rows[:,0].searchsorted(stamp,side='right')-1
    end = rows[:,0].searchsorted(stamp+SECOND)
    if start<0 or end>=len(rows) or end<=start:
        return None
    sample = rows[start:end+1,:4]
    gaps = np.diff(sample[:,0])
    if (not np.isfinite(sample).all() or np.any(gaps<=0) or np.any(gaps>MAX_GAP)
            or np.any(sample[:,1]<0) or np.any(sample[:,1]>=75)
            or np.any(abs(sample[:,2])>2.) or np.any(abs(sample[:,3])>=760.)
            or sample[0,0]>stamp or sample[-1,0]<stamp+SECOND):
        return None
    seconds = (sample[:,0]-stamp)*1.e-9
    v,w = (np.interp(MIDPOINTS,seconds,x) for x in sample[:,1:3].T)
    xy = motion_path(v,w,STEPS)[0]
    # sensor_row stores right-positive wheel angles. Restore the CAN sign.
    wheel = -np.interp([0.,1.],seconds,sample[:,3])
    return xy,wheel


def _score(item, rows):
    observed = observed_position(rows,item['capture_ns'])
    if observed is None:
        return None
    xy,wheel = observed
    errors = {k:round(math.hypot(p[0]-xy[0],p[1]-xy[1]),6)
              for k,p in item['predictions'].items()}
    return dict(item,observed_1s=xy.round(5).tolist(),measured_steering_deg=wheel.round(3).tolist(),
                position_error_m=errors)


class PathAudit:
    """A bounded delayed queue owned by the observer, independent of control.

    No feedback to the current or next prediction. A missing controlsState
    sample is unknown, never proof that the actuator did or did not move.
    """
    def __init__(self, boot, weight):
        self.boot,self.weight = boot,weight
        self.pending = deque(maxlen=32)
        self.history = None
        self.source = None
        self.last_capture = 0
        self.counts = dict(predictions=0,prepared=0,shift_ge_1mm=0,scored=0,blocked=0,
                           dropped=0,errors=0,observed_targets=0)

    def reset(self):
        self.counts['dropped'] += len(self.pending)
        self.pending.clear()
        self.last_capture = 0

    def _remember(self,record):
        learn = record.get('learning')
        t = record['capture_ns']
        if (not learn or t<=self.last_capture or record['weight']!=self.weight
                or record['source']!=self.source):
            return
        if len(self.pending)==self.pending.maxlen:
            self.counts['dropped'] += 1
        self.last_capture = t
        self.counts['predictions'] += 1
        self.counts['prepared'] += int(record['wide_prepared'])
        self.counts['shift_ge_1mm'] += int(learn['independent_shift_mm']>=1.)
        predicted = {k:record[k][1] for k in ('native','independent','paired')}
        predicted.update(direct=learn['direct_1s'],motion=learn['motion_1s'])
        if record['candidate_queued']:
            predicted['requested']=record['shadow'][1]
        original = {k:record[k] for k in ('frame','wide','capture_ns','published_ns','decision_ns',
                    'guide','turn_side','path_only','wide_prepared','v_kph','peak_m','candidate_queued',
                    'request_checked_ns','submitted_ns','model_seen_ns')}
        self.pending.append(dict(original,schema=1,boot=self.boot,weight=self.weight,source=self.source,
            direct_weight=learn['direct_weight'],independent_shift_mm=learn['independent_shift_mm'],
            predictions=predicted,comparison_reason=record['vote']['reason'],blocked=False,
            observed_control_ns=None,native_curvature=None,curvature_delta=None,
            last_control_ns=None,observed_ticks=0,max_abs_delta=None,
            torque_samples=0,torque_at_limit=0,max_abs_torque=None))

    def _control(self,control):
        if control is None:
            return
        stamp,trace=control[:2]
        if (not trace.active or trace.status!='control_target' or trace.weight!=self.weight
                or not math.isfinite(trace.nativeDesiredCurvature)
                or not math.isfinite(trace.curvatureDelta) or trace.curvatureDelta==0.):
            return
        # Conflated controlsState can skip a tick. Count only distinct
        # observations, never interpolate or add per-tick curvature deltas.
        for p in reversed(self.pending):
            if not (p['candidate_queued'] and p['frame']==trace.frame
                    and p['published_ns']==trace.modelMonoTime
                    and p['decision_ns']<=p['request_checked_ns']<=stamp<p['published_ns']+100_000_000
                    and (p['last_control_ns'] is None or stamp>p['last_control_ns'])):
                continue
            state=control[2] if len(control)>2 else None
            if state is not None and not math.isclose(
                    float(state.desiredCurvature),trace.nativeDesiredCurvature+trace.curvatureDelta,
                    rel_tol=0.,abs_tol=1.e-7):
                return
            if p['observed_control_ns'] is None:
                p['observed_control_ns']=int(stamp)
                p['native_curvature']=float(trace.nativeDesiredCurvature)
                p['curvature_delta']=float(trace.curvatureDelta)
                self.counts['observed_targets']+=1
            p['last_control_ns']=int(stamp)
            p['observed_ticks']+=1
            p['max_abs_delta']=max(p['max_abs_delta'] or 0.,abs(float(trace.curvatureDelta)))
            # This is the total controller output, not the assist's torque
            # contribution, a CAN acknowledgement or measured wheel movement.
            lateral=getattr(state,'lateralControlState',None)
            if lateral is not None and lateral.which()=='torqueState':
                value=lateral.torqueState
                if value.active and math.isfinite(value.output) and abs(value.output)<=1.:
                    torque=abs(float(value.output))
                    p['torque_samples']+=1
                    p['torque_at_limit']+=int(torque==1.)
                    p['max_abs_torque']=max(p['max_abs_torque'] or 0.,torque)
            return

    def update(self, history, source, blocked_until, record, control=None):
        if history is not self.history or source!=self.source:
            self.reset()
            self.history,self.source = history,source
        if record is not None:
            self._remember(record)
        if not self.pending:
            return None
        self._control(control)
        if blocked_until>self.pending[0]['capture_ns']:
            for item in self.pending:
                if item['capture_ns']<blocked_until:
                    item['blocked'] = True
        if history.last<self.pending[0]['capture_ns']+SECOND:
            return None
        # Bound work after a pause. An incomplete trace never gets a score.
        item = self.pending.popleft()
        scored = _score(item,history.rows[:history.n])
        if scored is None:
            self.counts['dropped'] += 1
        else:
            self.counts['scored'] += 1
            self.counts['blocked'] += int(item['blocked'])
        return scored
