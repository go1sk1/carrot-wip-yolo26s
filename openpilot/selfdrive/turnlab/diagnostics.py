"""Bounded read-only evidence for an attached viewer. Never an assist input."""
from __future__ import annotations

import base64
import math
import re

import numpy as np

from . import assist_contract as contract

FEATURES=('x','origin','turn_context','scene')
TOPICS=('carState','carControl','carOutput','controlsState')


def pack_features(features):
    """Preserve the actual numeric network inputs, including the observed lamp."""
    out={}
    for name in FEATURES:
        a=np.asarray(features[name])
        if a.dtype.kind!='f' or a.dtype.itemsize not in (4,8) or a.size>408 or not np.isfinite(a).all():
            raise ValueError('feature format')
        out[name]={'type':a.dtype.str,'shape':list(a.shape),'bytes':base64.b64encode(a.tobytes()).decode('ascii')}
    return out


def row(topic,event):
    stamp=int(event.logMonoTime)
    if not event.valid:
        return [stamp,None]
    obj=getattr(event,topic)
    if topic=='carState':
        values=[obj.vEgo,obj.aEgo,obj.steeringAngleDeg,obj.steeringRateDeg,obj.yawRate,
                obj.steeringTorque,obj.steeringTorqueEps,obj.steeringPressed,obj.gasPressed,obj.brakePressed,
                obj.leftBlinker,obj.rightBlinker,obj.latEnabled,obj.canValid,obj.steerFaultTemporary,obj.steerFaultPermanent]
    elif topic=='carControl':
        a=obj.actuators
        values=[obj.enabled,obj.latActive,obj.longActive,a.curvature,a.torque,a.steeringAngleDeg,a.accel]
    elif topic=='carOutput':
        a=obj.actuatorsOutput
        values=[a.curvature,a.torque,a.torqueOutputCan,a.steeringAngleDeg,a.accel]
    else:
        t=obj.turnlabAssist
        values=[obj.desiredCurvature,obj.curvature,t.active,str(t.status)[:96]]
        if t.active:
            values.extend([t.frame,t.modelMonoTime,t.nativeDesiredCurvature,t.curvatureDelta,t.pathPeakM,
                           t.mode,t.side,t.indicator,t.directionInferred,str(t.weight)[:64]])
    return [stamp]+[None if isinstance(v,float) and not math.isfinite(v) else v for v in values]


class Evidence:
    """Use non-conflated reads so short control publications survive a 20 Hz display."""
    def __init__(self,messaging,*,root=None,boot=None):
        self.messaging=messaging
        self.sockets={key:messaging.sub_sock(key,conflate=False) for key in TOPICS}
        self.root,self.boot=root,boot
        self.next_check=self.last_report=0

    def observer_progress(self,now):
        # The observer's existing five-second status file is useful even
        # when no matched camera pair reached the display. Never feed it back.
        if self.root is None or not self.boot or now<self.next_check:
            return None
        self.next_check=now+1_000_000_000
        try:
            s=contract.read_private(self.root/'status.json',4096)
            stamp=s['at']
            counts=s['model_outcomes']
            if (s['schema']!=1 or s['boot']!=self.boot or s['role'] not in ('observe','closed_course')
                    or type(stamp)!=int or not self.last_report<stamp<=now or now-stamp>6_000_000_000
                    or not re.fullmatch('[a-f0-9]{64}',s['weight'])
                    or not isinstance(counts,dict) or len(counts)>64
                    or not all(re.fullmatch('[a-z_]{1,32}',key) for key in counts)
                    or not all(type(v)==int and v>=0 for v in
                               (*counts.values(),s['candidate_requests'],s['observed_control_frames']))):
                return None
            self.last_report=stamp
            progress = {k:s[k] for k in ('at','weight','role','model_outcomes','candidate_requests','observed_control_frames')}
            audit = s.get('path_audit')
            if isinstance(audit,dict):
                keys = ('predictions','prepared','shift_ge_1mm','scored','blocked','dropped','errors','observed_targets')
                if all(type(audit.get(k)) is int and audit[k]>=0 for k in keys):
                    progress['path_audit'] = {k:audit[k] for k in keys}
            return progress
        except (OSError,ValueError,KeyError,TypeError,OverflowError):
            return None

    def sample(self,now):
        result={'schema':1,'at_ns':now,'limited':[]}
        for topic,sock in self.sockets.items():
            rows=result[topic]=[]
            for _ in range(24):
                event=self.messaging.recv_one_or_none(sock)
                if event is None:
                    break
                if not 0<=now-event.logMonoTime<500_000_000:
                    if topic not in result['limited']:
                        result['limited'].append(topic)
                    continue
                rows.append(row(topic,event))
            else:
                if topic not in result['limited']:
                    result['limited'].append(topic)
        progress=self.observer_progress(now)
        if progress is not None:
            result['observer']=progress
        return result


def comparison(value,data,boot,now):
    """Only export the observation and MPC samples for this exact display pair."""
    rec=value['record']
    result={k:rec[k] for k in ('wide','model_ns','decision_ns','guide','vote','evidence_ns',
             'model_seen_ns','wide_prepared','path_only','request_checked_ns','submitted_ns',
             'independent','paired','candidate_queued','model_curvature','yaw_rate','v_kph','measured_deg') if k in rec}
    result['inputs']=value.get('inputs')
    learn=rec.get('learning')
    if isinstance(learn,dict):
        weight,shift=learn.get('direct_weight'),learn.get('independent_shift_mm')
        if (type(weight) is float and 0.<=weight<=1. and type(shift) is float and 0.<=shift<=300_000.):
            result['learning']=dict(direct_weight=weight,independent_shift_mm=shift)
    # Keep proposal, request and target separate even on older clients.
    if type(rec.get('decision_ns')) is int and type(rec.get('published_ns')) is int:
        delay=rec['decision_ns']-rec['published_ns']
        result['decision_delay_ms']=round(delay/1e6,3)
        if not data.get('proposal'):
            result['request_status']=data.get('reason','held')
        elif rec.get('candidate_queued'):
            result['request_status']='queued'
        elif max(rec.get('request_checked_ns',0)-rec['published_ns'],delay)>=contract.MAX_SOLVE_START_NS:
            result['request_status']='decision_expired'
        else:
            result['request_status']='not_queued'
    result['mpc']=None
    try:
        plan=contract.read_private(contract.CURVATURE,8192)
        if (plan['schema']==2 and plan['boot']==boot and plan['model_mono_ns']==data['model_ns']
                and data['model_ns']<=plan['planned_ns']<=now and plan['record']['frame']==data['frame']
                and plan['record']['weight']==data['weight'] and plan['record']['capture_ns']==data['capture_ns']):
            parts={}
            for key in ('native','proposed'):
                values=np.asarray([plan[key][s] for s in ('psis','curvatures','distances')],float)
                if values.shape!=(3,17) or not np.isfinite(values).all():
                    return result
                parts[key]=values.tolist()
            result['mpc']=dict(parts,planned_ns=plan['planned_ns'],
                               **{k:plan[k] for k in ('received_ns','started_ns','model_release') if k in plan})
    except (OSError,ValueError,KeyError,TypeError,OverflowError):
        pass
    return result
