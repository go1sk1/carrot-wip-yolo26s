"""Bounded read-only evidence for an attached viewer. Never an assist input."""
from __future__ import annotations

import base64
import math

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
    def __init__(self,messaging):
        self.messaging=messaging
        self.sockets={key:messaging.sub_sock(key,conflate=False) for key in TOPICS}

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
        return result


def comparison(value,data,boot,now):
    """Only export the observation and MPC samples for this exact display pair."""
    rec=value['record']
    result={k:rec[k] for k in ('wide','model_ns','decision_ns','guide','vote','evidence_ns',
             'independent','paired','candidate_queued','model_curvature','yaw_rate','v_kph','measured_deg') if k in rec}
    result['inputs']=value.get('inputs')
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
            result['mpc']=dict(parts,planned_ns=plan['planned_ns'])
    except (OSError,ValueError,KeyError,TypeError,OverflowError):
        pass
    return result
