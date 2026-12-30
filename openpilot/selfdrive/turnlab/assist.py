"""Private closed-course native-MPC refinement. No new steering permission or CAN writer."""
from __future__ import annotations

from copy import copy
from pathlib import Path
import math
import time
from typing import NamedTuple

import numpy as np

from . import assist_contract as contract
from . import paired_heading
from .assist_response import (
    _k5_delay_contract, _native_history, _seed_solver, bounded_difference, samples, curvature_response,
)


def clock():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def fresh(sm, name, now, age):
    return bool(sm.valid[name] and sm.alive[name] and 0 < sm.logMonoTime[name] <= now <= sm.logMonoTime[name]+age*1_000_000)


def authority(sm, params):
    cs,cc,sd = [sm[k] for k in ('carState','carControl','selfdriveState')]
    if (not cc.latActive or not cs.latEnabled or str(cs.gearShifter) != 'drive' or cs.standstill
            or cs.steeringPressed or cs.gasPressed or cs.brakePressed or not cs.canValid or cs.canTimeout
            or cs.steerFaultTemporary or cs.steerFaultPermanent or str(sd.alertStatus) != 'normal'
            or str(sd.alertSound) != 'none'):
        return None
    if sd.active and sd.enabled and cc.enabled:
        return 'active'
    if (not sd.active and not sd.enabled and str(sd.state) == 'disabled' and not cc.enabled
            and not cc.longActive and params.get_bool('AlwaysLateral')):
        return 'always_lateral'
    return None


class TurnInputs(NamedTuple):
    manual: float
    smooth: float
    delay: float
    desired: float
    actuator: float
    roll: float
    speed: float
    indicator: int


def state(sm, params, cfg, now):
    if not all(fresh(sm,n,now,age) for n,age in (
            ('modelV2',100),('carState',50),('carControl',50),('controlsState',50),
            ('selfdriveState',100),('liveParameters',250),('liveDelay',500),('livePose',100))):
        return None
    cs,cc,md,lp,pose = [sm[k] for k in ('carState','carControl','modelV2','liveParameters','livePose')]
    side = contract.observer.current_side(cs,md)
    mode = authority(sm,params)
    cap = cfg['left_kph'] if side == -1 else cfg['right_kph']
    if (not mode or side not in (-1,1) or not 2 <= cs.vEgo <= cap/3.6
            or md.meta.laneChangeState.raw != 0 or not pose.inputsOK or not pose.sensorsOK or not pose.posenetOK
            or not lp.valid or not lp.sensorValid or not lp.posenetValid or not lp.angleOffsetValid or not lp.steerRatioValid
            or cc.actuators.parallaxActive or not math.isfinite(cs.yawRate) or not math.isfinite(cs.steeringAngleDeg)
            or -side*cs.yawRate <= .045 or -side*cs.steeringAngleDeg <= 15):
        return None
    if any(getattr(cs,k,False) for k in (
            'espActive','espDisabled','stockAeb','stockFcw','vehicleSensorsInvalid','brakeHoldActive',
            'parkingBrake','regenBraking','stockSccFault','stockFcaFault','stockFcaFaultConfirmed')):
        return None
    delay = sm['liveDelay'].lateralDelay
    manual = params.get_float('SteerActuatorDelay')*.01
    smooth = params.get_float('LatSmoothSec')*.01
    values = TurnInputs(manual,smooth,delay,sm['controlsState'].desiredCurvature,
                        cc.actuators.curvature,lp.roll,cs.vEgo,int(cs.rightBlinker)-int(cs.leftBlinker))
    if not all(map(math.isfinite,values)) or not 0 <= manual <= 1 or not 0 <= smooth <= .15 or not 0 < delay <= 1:
        return None
    return mode,side,values


def same_turn(captured, current):
    """The planner waits across 100 Hz updates of the same model frame."""
    if current is None or captured[:2] != current[:2]:
        return False
    initial, latest = captured[2], current[2]
    # Delay settings, lag and the physical lamp must still match. The two
    # native targets, roll and speed are measurements, not frame identities.
    # state() has rechecked the full permission and sensor contract above.
    return (initial[:3] == latest[:3] and initial.indicator == latest.indicator
            and initial.desired*latest.desired >= 0 and initial.actuator*latest.actuator >= 0
            and abs(initial.speed-latest.speed) <= contract.MAX_SPEED_CHANGE_MPS)


def input_times(sm):
    # The model and radar loop and the private poller own different sockets.
    # Never rewind a permission check when switching between their snapshots.
    return tuple(sm.logMonoTime[k] for k in ('carState','carControl','controlsState','selfdriveState',
                                             'liveParameters','liveDelay','livePose'))


class TurnAssist:
    def __init__(self, vehicle, solver_factory, heading, *, root=Path('/data/k5-turnlab'), now=clock):
        self.vehicle,self.heading,self.root,self.now = vehicle,heading,Path(root),now
        self.cfg = self.solver = self.helpers = None
        self.native_heading = None
        self.frame = None
        self.pending_times = ()
        self.blocked_until = self.last_model = self.last_applied = 0
        self.shown = False
        self.reason = 'disabled'
        try:
            if not _k5_delay_contract(vehicle):
                return
            self.cfg = contract.profile(self.root)
            self.boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            from openpilot.selfdrive.controls.lib import drive_helpers
            from openpilot.selfdrive.controls.lib.lateral_planner import yaw_from_path_no_scipy
            self.native_heading = yaw_from_path_no_scipy
            self.helpers = drive_helpers
            self.solver = solver_factory()
            self.reason = 'ready'
        except Exception:
            self.cfg = None

    def clear(self):
        if self.shown:
            from .runtime import replace
            try:
                replace(contract.CURVATURE,{})
            except OSError:
                pass
            self.shown = False

    def capture(self, planner, sm, parameters, weights):
        self.frame = None
        self.clear()
        if self.cfg is None:
            return
        try:
            from openpilot.common.internal_identity import INTERNAL_BY_HASH
            now = self.now()
            current = state(sm,planner.params,self.cfg,now)
            if current is None:
                self.blocked_until = now+300_000_000
                self.reason = 'authority'
                return
            if now < self.blocked_until:
                self.reason = 'recent_override'
                return
            if planner.solution_invalid_cnt or planner.laneless_only:
                self.reason = 'native_plan'
                return
            sha = str(sm['modelV2'].meta.cutinModelSha256)
            if sha not in INTERNAL_BY_HASH:
                return
            # Match the exact native solve and its previous iterate. No second update().
            self.pending_times = input_times(sm)
            self.frame = (sm.logMonoTime['modelV2'],sm['modelV2'].frameId,sha,planner.x0.copy(),parameters.copy(),
                          tuple(weights),current,_native_history(planner.lat_mpc))
            self.last_model = sm.logMonoTime['modelV2']
        except Exception:
            self.frame = None
            self.reason = 'capture'

    @staticmethod
    def may_have_request():
        """Negative hint for extra wakeups only. The regular poll still runs."""
        try:
            return contract.REQUEST.lstat().st_size > 3  # empty mailbox is "{}" plus newline
        except OSError:
            return False

    def publish_if_ready(self, planner, sm, pm, carrot):
        if self.frame is None or self.cfg is None:
            return False
        try:
            return self._publish(planner,sm,pm,carrot)
        except Exception:
            self.frame = None
            self.reason = 'invalid'
            return False

    def _publish(self, planner, sm, pm, carrot):
        stamp,frame,sha,x0,parameters,weights,captured,history = self.frame
        now = self.now()
        if (stamp != sm.logMonoTime['modelV2'] or frame != sm['modelV2'].frameId
                or not 0 <= now-stamp < contract.MAX_MODEL_AGE_NS
                or str(sm['modelV2'].meta.cutinModelSha256) != sha):
            self.frame = None
            self.reason = 'expired'
            return False
        permission = state(sm,planner.params,self.cfg,now)
        times = input_times(sm)
        if not same_turn(captured,permission) or any(a<b for a,b in zip(times,self.pending_times,strict=True)):
            self.frame = None
            if permission is None:
                self.blocked_until = now+300_000_000
            self.reason = 'authority_changed'
            return False
        self.pending_times = times
        try:
            value = contract.read_private(contract.REQUEST)
        except FileNotFoundError:
            return False
        if not value:
            return False
        pending=value.get('record') if isinstance(value,dict) else None
        if (isinstance(pending,dict) and (pending.get('published_ns') != stamp
                or pending.get('frame') != sm['modelV2'].frameId)):
            # The atomic mailbox can still contain the preceding model's result.
            # Leave this frame available for its own result instead of consuming it.
            return False
        received = self.now()
        if not 0<=received-stamp<contract.MAX_SOLVE_START_NS:
            self.frame = None
            self.reason = 'deadline'
            return False
        rec = contract.checked_request(value,self.cfg,self.boot,sm['modelV2'],stamp,received)
        from openpilot.common.internal_identity import INTERNAL_BY_HASH
        if rec['source'] != INTERNAL_BY_HASH.get(sha):
            raise ValueError('assist source identity')
        if (permission[1] != rec.get('turn_side',rec['indicator'])
                or rec['indicator'] != int(sm['carState'].rightBlinker)-int(sm['carState'].leftBlinker)):
            return False
        self.frame = None
        plan = copy(planner)
        path,amount = contract.candidate_path(planner.path_xyz,planner.t_idxs,rec)
        if rec['vote']['proposal']*amount <= 0:
            return False
        plan.path_xyz = path
        if self.native_heading is not None and self.heading is self.native_heading:
            (old_yaw,old_rate),(new_yaw,new_rate) = paired_heading.pair(planner.path_xyz,plan.path_xyz,planner.v_plan)
        else:
            old_yaw,old_rate = self.heading(planner.path_xyz,planner.v_plan,smooth_window=5,clip_rate=2.,align_first_yaw=None)
            new_yaw,new_rate = self.heading(plan.path_xyz,planner.v_plan,smooth_window=5,clip_rate=2.,align_first_yaw=None)
        plan.plan_yaw = planner.plan_yaw+(new_yaw-old_yaw)
        plan.plan_yaw_rate = planner.plan_yaw_rate+(new_rate-old_rate)
        if abs(new_yaw-old_yaw).max() > .06 or abs(new_rate-old_rate).max() > .35:
            return False
        plan.y_pts = plan.path_xyz[:,1].copy()
        started = self.now()
        if not received<=started<stamp+contract.MAX_SOLVE_START_NS:
            self.reason = 'deadline'
            return False
        _seed_solver(self.solver,planner.lat_mpc,history)
        self.solver.set_weights(*weights)
        self.solver.run(x0,parameters,plan.y_pts,plan.plan_yaw,plan.plan_yaw_rate)
        plan.lat_mpc = self.solver
        plan.x_sol = self.solver.x_sol
        speed = sm['carState'].vEgo
        if not bounded_difference(planner,plan,max(speed,captured[2].speed)):
            self.reason = 'native_bounds'
            return False
        response = permission[2]
        original,proposed=samples(planner),samples(plan)
        direction=permission[1]*rec['vote']['proposal']
        release = None
        if not planner.lanelines_active and rec['vote']['proposal']==-1:
            release = (sm['modelV2'].action.desiredCurvature,response.desired,permission[1])
        try:
            _,model_release = curvature_response(original,proposed,self.vehicle,speed,*response[:3],
                                                  direction,self.helpers,release=release)
        except ValueError:
            self.reason = 'mpc_response'
            return False
        now = self.now()
        if (stamp != sm.logMonoTime['modelV2'] or frame != sm['modelV2'].frameId
                or str(sm['modelV2'].meta.cutinModelSha256) != sha
                or state(sm,planner.params,self.cfg,now) != permission or not fresh(sm,'carrotMan',now,500)):
            self.reason = 'authority_changed'
            return False
        now = self.now()
        if not started<=now<stamp+contract.MAX_MODEL_AGE_NS:
            self.reason = 'deadline'
            return False
        from .runtime import replace
        try:
            replace(contract.CURVATURE,dict(schema=2,boot=self.boot,record=rec,planned_ns=now,
                        received_ns=received,started_ns=started,
                        model_mono_ns=stamp,native=original,proposed=proposed,model_release=model_release))
            self.shown = True
        except OSError:
            self.reason = 'candidate_write_failed'
            return False
        self.last_applied = stamp
        self.reason = 'mpc_candidate'
        return True
