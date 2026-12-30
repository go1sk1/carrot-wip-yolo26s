"""Use only the independently solved difference in the existing native control mode."""
from __future__ import annotations

from pathlib import Path
import math
from types import SimpleNamespace

import numpy as np

from . import assist_contract as contract
from .assist import _k5_delay_contract,clock,fresh,state
from .assist_response import curvature_response


class CurrentControl:
    def __init__(self,sm,cc,now,previous):
        self.sm,self.cc=sm,cc
        # controlsd publishes these two topics and does not subscribe to itself.
        # Use this loop's authority and previous target, without creating an IPC loop.
        self.controls=SimpleNamespace(desiredCurvature=previous)
        self.valid=dict(sm.valid,carControl=True,controlsState=True)
        self.alive=dict(sm.alive,carControl=True,controlsState=True)
        self.logMonoTime=dict(sm.logMonoTime,carControl=now,controlsState=now)

    def __getitem__(self,name):
        if name == 'carControl':
            return self.cc
        return self.controls if name == 'controlsState' else self.sm[name]


class CurvatureAssist:
    def __init__(self,vehicle,params,*,root=Path('/data/k5-turnlab'),now=clock):
        self.vehicle,self.params,self.now=vehicle,params,now
        self.cfg=None
        self.shown=False
        self.received=None
        self.trace=None
        self.reason='disabled'
        try:
            if not _k5_delay_contract(vehicle):
                return
            self.cfg=contract.profile(root)
            self.boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            from openpilot.selfdrive.controls.lib import drive_helpers
            self.helpers=drive_helpers
            self.reason='ready'
        except Exception:
            self.cfg=None

    def clear(self):
        if self.shown:
            try:
                from .runtime import replace
                replace(contract.RECEIPT,{})
            except OSError:
                pass
        self.shown=False
        self.received=None
        self.trace=None

    def refine(self,sm,cc,baseline,previous,roll,tau,*,allowed=True):
        if self.cfg is None:
            return baseline
        try:
            if not allowed:
                raise ValueError('native steering owner')
            result=self._refine(sm,cc,baseline,previous,roll,tau)
            return result
        except Exception as exc:
            self.reason=type(exc).__name__+':'+str(exc)[:80]
            self.clear()
            return baseline

    def _refine(self,sm,cc,baseline,previous,roll,tau):
        from openpilot.common.internal_identity import INTERNAL_BY_HASH
        now=self.now()
        try:
            data=contract.read_private(contract.CURVATURE,8192)
        except FileNotFoundError:
            # The plan mailbox is only created after a successful solve.
            data={}
        if data=={}:
            self.reason='no_correction_plan'
            self.clear()
            return baseline
        # Empty mailboxes are common at 100 Hz. No authority lookup or
        # model interpolation is necessary to keep the unmodified target.
        current=CurrentControl(sm,cc,now,previous)
        permission=state(current,self.params,self.cfg,now)
        if permission is None or not all(map(math.isfinite,(baseline,previous,roll,tau))) or not 0 <= tau <= 2.:
            raise ValueError('current authority')
        if (not isinstance(data,dict) or data.get('schema') != 2 or data.get('boot') != self.boot
                or type(data.get('planned_ns')) is not int or type(data.get('model_mono_ns')) is not int):
            raise ValueError('MPC receipt')
        stamp=int(sm.logMonoTime['modelV2'])
        if (data['model_mono_ns'] != stamp or not stamp <= data['planned_ns'] <= now
                or data['planned_ns']-stamp >= contract.MAX_MODEL_AGE_NS):
            raise ValueError('MPC receipt frame')
        value=dict(schema=1,boot=self.boot,record=data['record'])
        rec=contract.checked_request(value,self.cfg,self.boot,sm['modelV2'],stamp,now,max_age_ns=100_000_000)
        cs=sm['carState']
        # checked_request has just validated the full inferred direction.
        side=rec.get('turn_side',rec['indicator'])
        if (side != permission[1] or rec['indicator'] != int(cs.rightBlinker)-int(cs.leftBlinker)
                or rec['source'] != INTERNAL_BY_HASH.get(str(sm['modelV2'].meta.cutinModelSha256))
                or not math.isfinite(float(sm['modelV2'].action.desiredCurvature))
                or side*sm['modelV2'].action.desiredCurvature <= 0):
            raise ValueError('current model source')
        if (not math.isfinite(cs.steeringRateDeg) or abs(cs.vEgo-rec['v_kph']/3.6) > contract.MAX_SPEED_CHANGE_MPS
                or -side*cs.steeringAngleDeg < -side*rec['measured_deg']-1.
                or (rec['vote']['proposal']==-1 and -side*cs.steeringRateDeg > 40.)):
            raise ValueError('motion changed after inference')
        direction=side*rec['vote']['proposal']
        release=None
        if data.get('model_release') is True:
            # A preceding plan, an active lane selector or a different native
            # target cannot authorise a model-referenced reduction.
            plan=sm['lateralPlan']
            target=float(sm['modelV2'].action.desiredCurvature)
            expected=self.helpers.laneless_curvature_smooth_tau(cs.vEgo,target,previous)
            if (not fresh(sm,'lateralPlan',now,100) or plan.modelMonoTime!=stamp
                    or not plan.mpcSolutionValid or plan.useLaneLines or rec['vote']['proposal']!=-1
                    or tau!=expected or not math.isclose(baseline,target+(previous-target)*math.exp(
                        -self.helpers.DT_CTRL/tau),rel_tol=0.,abs_tol=1.e-10)):
                raise ValueError('model reference changed')
            release=(target,previous,side)
        delta,relative=curvature_response(data['native'],data['proposed'],self.vehicle,cs.vEgo,
                                          *permission[2][:3],direction,self.helpers,release=release)
        if relative!=(release is not None):
            raise ValueError('MPC response changed')
        # This is exactly the native filter's alpha. No speed gain, additional
        # attenuation or selector change is introduced by the experiment.
        alpha=1.-math.exp(-self.helpers.DT_CTRL/tau) if tau > 0 else 1.
        candidate=baseline+alpha*delta
        old,_=self.helpers.clip_curvature(sm['carState'].vEgo,previous,baseline,roll)
        new,_=self.helpers.clip_curvature(sm['carState'].vEgo,previous,candidate,roll)
        if direction*(new-old) <= 1.e-10 or side*new <= 0 or np.float32(new)==np.float32(old):
            raise ValueError('native clipping removes or reverses correction')
        if state(CurrentControl(sm,cc,self.now(),previous),self.params,self.cfg,self.now()) != permission:
            raise ValueError('authority changed')
        self.reason='control_target'
        self.trace=dict(frame=rec['frame'],stamp=stamp,weight=self.cfg['sha256'],mode=rec['vote']['proposal'],
                        side=side,indicator=rec['indicator'],inferred=rec.get('direction_inferred',False),
                        peak=rec['peak_m'],delta=new-old,native=old,target=new)
        identity=(stamp,rec['frame'],rec['vote']['proposal'])
        if self.received != identity:
            from .runtime import replace
            replace(contract.RECEIPT,dict(schema=3,boot=self.boot,stage='controlTarget',frame=rec['frame'],
                        capture=rec['capture_ns'],decision=self.now(),model=rec['source'],side=side,
                        indicator=rec['indicator'],direction_inferred=rec.get('direction_inferred',False),
                        mode=rec['vote']['proposal'],shift_um=round(rec['peak_m']*1.e6),model_mono_ns=stamp,
                        raw_delta=delta,filtered_delta=alpha*delta,base_target=old,target=new,
                        weight=self.cfg['sha256'],steering_measured=False))
            self.received=identity
            self.shown=True
        return candidate

    def annotate(self,message,model_stamp,lat_active,desired):
        """Add provenance to the normal rlog, even when the short RAM receipt rotates."""
        message.status=self.reason
        trace=self.trace
        if (trace and lat_active and trace['stamp']==model_stamp
                and math.isclose(desired,trace['target'],rel_tol=0.,abs_tol=1.e-8)):
            message.active=True
            message.frame=trace['frame']
            message.modelMonoTime=trace['stamp']
            message.weight=trace['weight']
            message.mode=trace['mode']
            message.side=trace['side']
            message.indicator=trace['indicator']
            message.directionInferred=trace['inferred']
            message.pathPeakM=trace['peak']
            message.curvatureDelta=trace['delta']
            message.nativeDesiredCurvature=trace['native']
