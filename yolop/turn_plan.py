"""Optional same-model turn solve, never blocking on Jetson or mutating the native MPC."""
from __future__ import annotations

from copy import copy

import numpy as np

from .comma_source import lateral_authority
from .openpilot_hooks import OpenpilotHooks


def bounded_plan(baseline, proposed, md, speed):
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
            np.any(np.diff(new.x_sol[:17,0]) <= 0)):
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
        if (np.max(abs(effective-desired)) > bound or
                (abs(desired) >= .001 and np.any(effective*desired <= 0.))):
            return False
    return True


class TurnPlan:
    def __init__(self, solver_factory, heading, hooks=None):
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
            if authority is None:
                return
            self.frame = (sm.logMonoTime["modelV2"], self.hooks.owner, planner.x0.copy(),
                          parameters.copy(), weights, authority)
        except Exception:
            self.frame = None

    def publish_if_ready(self, planner, sm, pm, carrot):
        # Try on the model wake and, on the K5, on the independent radar wake.
        # Neither wake waits. A new model always discards the previous candidate.
        if self.frame is None:
            return False
        try:
            stamp, owner, x0, params, weights, authority = self.frame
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
            self.solver.reset(x0=x0)
            self.solver.set_weights(*weights)
            self.solver.run(x0,params,plan.y_pts,plan.plan_yaw,plan.plan_yaw_rate)
            plan.x_sol = self.solver.x_sol
            if (not 0 <= self.hooks.clock_ns()-stamp < 42_000_000 or
                    not bounded_plan(planner,plan,sm["modelV2"],sm["carState"].vEgo)):
                return False
            if (not self.hooks.selected() or self.hooks.owner != owner or
                    not self.hooks.cfg.control_enabled or not self.hooks.cfg.turn_enabled or
                    not 0 <= self.hooks.clock_ns()-stamp < 45_000_000):
                return False
            model,result,now = self.hooks._current(sm)
            if (model.timestamp_ns != app["source_timestamp_ns"] or result["hold"] is not None or
                    result.get("sequence") != app.get("candidate_sequence") or
                    result.get("guide", {}).get("mode") != app["mode"] or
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
