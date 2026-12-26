"""Optional same-model turn solve, never blocking on Jetson or mutating the native MPC."""
from __future__ import annotations

from copy import copy

import numpy as np

from .comma_source import CommaSource, lateral_authority
from .openpilot_hooks import OpenpilotHooks


def _k5_delay_contract(vehicle):
    """Only recognise the actual K5 control time grid and lag estimator."""
    try:
        if vehicle is None or vehicle.carFingerprint != "KIA_K5_DL3_24" or vehicle.notCar:
            return False
        from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N, ModelConstants
        from openpilot.selfdrive.locationd.lagd import MAX_LAG
        times = ModelConstants.T_IDXS[:17]
        return bool(CONTROL_N == len(times) == 17 and times[0] == 0. and times[11] >= 1.18 and
                    np.isfinite(times).all() and np.all(np.diff(times) > 0.) and
                    .0 < MAX_LAG <= 1. and 0. < vehicle.steerActuatorDelay + .2 <= 1.)
    except Exception:
        return False


def _current_delay(planner, sm, now):
    try:
        if not CommaSource.fresh(sm, "liveDelay", now, 500):
            return False
        # The active fork uses either 0 (automatic lag) or a manual
        # hundredths-of-a-second value. Include every lag in [0, 1 s].
        return (0. < sm["liveDelay"].lateralDelay <= 1. and
                0. <= planner.params.get_float("SteerActuatorDelay") <= 100. and
                0. <= planner.params.get_float("LatSmoothSec") <= 15.)
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError, OSError, OverflowError):
        return False


def bounded_plan(baseline, proposed, md, speed, *, verified_delay=False):
    """Check the two native MPC solutions and the model's own initial curvature."""
    old, new = baseline.lat_mpc, proposed.lat_mpc
    if (baseline.solution_invalid_cnt or old.solution_status or new.solution_status or
            not 0 <= old.cost <= 1e6 or not 0 <= new.cost <= 1e6):
        return False
    if not all(np.isfinite(a).all() for a in (old.x_sol,new.x_sol,new.u_sol,proposed.v_plan)):
        return False
    if new.x_sol.shape != old.x_sol.shape or new.x_sol.shape != (33,4):
        return False
    if (np.max(np.abs(new.x_sol[:17,1]-old.x_sol[:17,1])) > .35 or
            np.max(np.abs(new.x_sol[:17,2]-old.x_sol[:17,2])) > .035 or
            np.any(np.diff(new.x_sol[:17,0]) <= 0) or np.any(np.diff(old.x_sol[:17,0]) <= 0)):
        return False
    v = np.maximum(baseline.v_plan[:17],6.)
    difference = (new.x_sol[:17,3]-old.x_sol[:17,3])/v
    if np.max(abs(difference) * speed**2) > .30:
        return False
    # When this is the first available lane plan in a turn, reject a step
    # away from the current native driving model, even for a small path edit.
    if not baseline.lanelines_active:
        desired = float(md.action.desiredCurvature)
        initial = float(new.x_sol[0,3]/v[0])
        bound = min(.004, .20/speed**2)
        if not np.isfinite(desired) or abs(initial-desired) > bound:
            return False
        # controlsd uses 2*psi/distance - k0 and then clips towards k0.
        # The ratio of linearly interpolated psi and distance lies between
        # endpoint ratios on monotone positive distances. Check the entire
        # delay horizon before allowing a move off the raw model.
        dist = new.x_sol[1:17, 0]
        if np.any(dist <= 0.) or abs(new.x_sol[0, 0]) > 1e-5 or abs(new.x_sol[0, 2]) > 1e-5:
            return False
        effective = 2.*new.x_sol[1:17, 2]/dist-initial
        if abs(desired) >= .001 and np.any(effective*desired <= 0.):
            return False
        if not verified_delay:
            if np.max(abs(effective-desired)) > bound:
                return False
        else:
            # A changing turn at t=2.5 s need not equal the instantaneous
            # curvature. The K5 controller cannot sample past knot 11 with
            # a verified lag <= 1 s and smoothing <= 0.15 s. Check every
            # earlier knot against the instantaneous native target.
            if (np.max(abs(effective[:11]-desired)) > bound or
                    np.any(old.x_sol[1:17,0] <= 0.) or abs(old.x_sol[0,0]) > 1e-5 or
                    abs(old.x_sol[0,2]) > 1e-5):
                return False
            original = 2.*old.x_sol[1:17,2]/old.x_sol[1:17,0] - old.x_sol[0,3]/v[0]
            # Keep the entire future inside the same bound relative to
            # the native MPC. Cross-check neighbouring endpoints too, so
            # different interpolated distances cannot hide a larger change.
            if (np.max(abs(original[:11]-desired)) > bound or
                    np.max(abs(effective-original)) > bound or
                    np.max(abs(effective[1:]-original[:-1])) > bound or
                    np.max(abs(effective[:-1]-original[1:])) > bound or
                    (abs(desired) >= .001 and np.any(original*desired <= 0.))):
                return False
    return True


def _native_history(native):
    # update() overwrites both buffers in place. Save the previous native
    # iterate before its solve, never the next (possibly corrected) path.
    if native.solution_status or native.x_sol.shape != (33, 4) or native.u_sol.shape != (32, 1):
        raise ValueError("native iterate unavailable")
    x, u = native.x_sol.copy(), native.u_sol.copy()
    if not np.isfinite(x).all() or not np.isfinite(u).all():
        raise ValueError("invalid native iterate")
    return x, u


def _seed_solver(solver, native, history):
    # The K5 solver performs a real-time iteration. Starting from zeros
    # changes its linearisation even with identical references. Recreate
    # the native warm start in the auxiliary solver only.
    target = solver.solver
    if solver is native or target is native.solver:
        raise ValueError("auxiliary solver must be independent")
    x, u = history
    for i, value in enumerate(x):
        target.set(i, "x", value)
    for i, value in enumerate(u):
        target.set(i, "u", value)


class TurnPlan:
    def __init__(self, solver_factory, heading, hooks=None, *, vehicle=None):
        self.k5_delay = _k5_delay_contract(vehicle)
        self.hooks = hooks or OpenpilotHooks("lateral")
        self.heading = heading
        self.frame = None
        self.solver = None
        try:
            self.solver = solver_factory()
        except Exception:
            pass

    def capture(self, planner, sm, active, parameters, weights):
        self.frame = None
        try:
            car = sm["carState"]
            if (not active or self.solver is None or car.leftBlinker == car.rightBlinker or
                    not sm["carControl"].latActive or planner.laneless_only or
                    planner.useLaneLineSpeedApply <= 0 or not self.hooks.selected() or
                    not self.hooks.cfg.control_enabled or not self.hooks.cfg.turn_enabled):
                return
            self.hooks.source.params = planner.params
            authority = lateral_authority(car, sm["carControl"], sm["selfdriveState"], planner.params)
            if authority is None or planner.solution_invalid_cnt:
                return
            self.frame = (sm.logMonoTime["modelV2"], self.hooks.owner, planner.x0.copy(),
                          parameters.copy(), weights, authority, _native_history(planner.lat_mpc))
        except Exception:
            self.frame = None

    def publish_if_ready(self, planner, sm, pm, carrot):
        # Try on the model wake and, on the K5, on the independent radar wake.
        # Neither wake waits. A new model always discards the previous candidate.
        if self.frame is None:
            return False
        try:
            stamp, owner, x0, params, weights, authority, history = self.frame
            if (stamp != sm.logMonoTime["modelV2"] or not 0 <= self.hooks.clock_ns()-stamp < 31_000_000 or
                    not sm.all_checks(["liveParameters","carrotMan"]) or
                    not 2. <= sm["carState"].vEgo <= self.hooks.cfg.max_turn_speed_kph/3.6 or
                    abs(sm["carrotMan"].vTurnSpeed) <= planner.params.get_int("UseLaneLineCurveSpeed")):
                self.frame = None
                return False
            if not self.hooks.consumer.path.is_file():
                return False
            plan = copy(planner)
            plan.path_xyz = planner.path_xyz.copy()
            plan.path_xyz[:,1] -= planner.pathOffset
            app = self.hooks.lateral_candidate(plan,sm)
            if not app or owner != self.hooks.owner or app['always_lateral'] != (authority == 'always_lateral'):
                return False
            self.frame = None
            checked = app.pop("_checked")
            if not 0 <= self.hooks.clock_ns()-stamp < 35_000_000:
                return False
            plan.path_xyz[:,1] += planner.pathOffset
            # Preserve native yaw and rate. A path tangent can include side
            # slip and camera lever arm. Recomputing absolute headings here
            # would change the reference even at zero lateral correction.
            ref, rate = self.heading(planner.path_xyz, planner.v_plan,
                                     smooth_window=5, clip_rate=2., align_first_yaw=None)
            new, new_rate = self.heading(plan.path_xyz, plan.v_plan,
                                        smooth_window=5, clip_rate=2., align_first_yaw=None)
            plan.plan_yaw = planner.plan_yaw + (new-ref)
            plan.plan_yaw_rate = planner.plan_yaw_rate + (new_rate-rate)
            if np.max(abs(new-ref)) > .06 or np.max(abs(new_rate-rate)) > .35:
                return False
            plan.y_pts = plan.path_xyz[:,1].copy()
            if not all(np.isfinite(a).all() for a in (plan.y_pts,plan.plan_yaw,plan.plan_yaw_rate,x0,params)):
                return False
            # The reference and initial state are from exactly the same native
            # solve. Never call the main planner update twice for one frame.
            if not 0 <= self.hooks.clock_ns()-stamp < 38_000_000:
                return False
            plan.lat_mpc = self.solver
            _seed_solver(self.solver, planner.lat_mpc, history)
            self.solver.set_weights(*weights)
            if not 0 <= self.hooks.clock_ns()-stamp < 38_000_000:
                return False
            self.solver.run(x0,params,plan.y_pts,plan.plan_yaw,plan.plan_yaw_rate)
            plan.x_sol = self.solver.x_sol
            now = self.hooks.clock_ns()
            delay = self.k5_delay and _current_delay(planner, sm, now)
            if (not 0 <= now-stamp < 42_000_000 or
                    not bounded_plan(planner,plan,sm["modelV2"],sm["carState"].vEgo,verified_delay=delay)):
                return False
            if (not self.hooks.selected() or self.hooks.owner != owner or
                    not self.hooks.cfg.control_enabled or not self.hooks.cfg.turn_enabled or
                    not 0 <= self.hooks.clock_ns()-stamp < 45_000_000):
                return False
            model,result,now = self.hooks._current(sm)
            if (model.timestamp_ns != app["source_timestamp_ns"] or result["hold"] is not None or
                    result.get("sequence") != app.get("candidate_sequence") or
                    result.get("guide", {}).get("mode") != app["mode"] or
                    (delay and not _current_delay(planner, sm, self.hooks.clock_ns())) or
                    not 0 <= self.hooks.clock_ns()-stamp < 45_000_000 or
                    result.get("path_correction") != checked or model.always_lateral != app["always_lateral"] or
                    model.speed_mps > self.hooks.cfg.max_turn_speed_kph/3.6 or
                    not 0 <= now-model.timestamp_ns <= self.hooks.cfg.max_source_age_ms*1e6):
                return False
            # This copy carries the supplied wide-lane plan for this publication
            # only. The native planner, controlsd, its safety limits and CAN stay unchanged.
            plan.lanelines_active = True
            plan.publish(sm,pm,carrot)
            self.hooks._record(dict(app,timestamp_ns=self.hooks.clock_ns(),stage="lateralPlan"))
            return True
        except Exception:
            self.frame = None
            return False
