import json
from dataclasses import replace
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from tests.helpers import FakePerception, candidate, pair
from tests.test_c3x import signals
from yolop.config import Config
from yolop.core import Pipeline
from yolop.openpilot_hooks import OpenpilotHooks
from yolop.protocol import atomic_json
from yolop.turn_plan import TurnPlan, _current_delay, _k5_delay_contract, _response_aligned, _response_state, bounded_plan


class Helpers:
    DT_CTRL = .01
    ModelConstants = NS(T_IDXS=np.arange(33, dtype=float)**2*(10./1024.))

    @classmethod
    def get_lag_adjusted_curvature(cls, vehicle, speed, yaw, curve, delay, distance):
        ts = cls.ModelConstants.T_IDXS[:17]
        return 2.*np.interp(delay, ts, yaw)/np.interp(delay, ts, distance) - curve[0]

    @staticmethod
    def clip_curvature(speed, previous, value, roll):
        return value, False

    @staticmethod
    def laneless_curvature_smooth_tau(speed, target, previous):
        return .1


class Solver:
    def __init__(self):
        self.solver = self
        self.seed = {}
        self.solution_status = 0
        self.x_sol = np.zeros((33,4))
        self.x_sol[:,0] = np.arange(33)
        self.u_sol = np.zeros((32,1))
        self.cost = self.solve_time = 0.

    def set(self, index, field, value):
        self.seed[field, index] = value.copy()

    def set_weights(self,*weights):
        self.weights = weights

    def run(self,x0,p,y,heading,yaw_rate):
        self.initial = x0.copy()
        self.x_sol[:,1] = y
        self.x_sol[:,2] = -.00015*np.arange(33)
        self.heading, self.yaw_rate = heading.copy(), yaw_rate.copy()


class Planner:
    def __init__(self):
        self.laneless_only = False
        self.useLaneLineSpeedApply = 40
        self.lanelines_active = False
        self.x0 = np.zeros(4)
        self.path_xyz = np.column_stack((np.arange(33,dtype=float),np.zeros((33,2))))
        self.v_plan = np.full(33,6.)
        self.plan_yaw = np.zeros(33)
        self.plan_yaw_rate = np.zeros(33)
        self.pathOffset = 0.
        self.lat_mpc = Solver()
        self.solution_invalid_cnt = 0
        self.params = NS(get_int=lambda key:0)

    def publish(self,sm,pm,carrot):
        pm.append((sm.logMonoTime["modelV2"],self.lanelines_active,self.path_xyz.copy()))


class TurnFixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.now = 1_005_000_000
        self.hooks = OpenpilotHooks("lateral",self.root,lambda:self.now,"test")
        self.sm = signals()
        self.sm["modelV2"].position = NS(x=list(range(33)),y=[-.01*i*i for i in range(33)])
        self.sm["modelV2"].action = NS(desiredCurvature=0.)
        self.sm["carState"].leftBlinker = True
        self.sm.put("navInstruction",maneuverType="turn",maneuverDistance=14.,maneuverModifier="left")
        self.sm.put("carrotMan",externalRouteActive=False,vehicleNaviAtcActive=False,vTurnSpeed=20.)
        self.sm.put("liveParameters", roll=0.)
        self.sm.put("liveDelay", lateralDelay=.37)
        self.sm["controlsState"].desiredCurvature = self.sm["controlsState"].curvature = 0.
        cs = self.sm["carState"]
        cs.steeringAngleDeg = cs.steeringRateDeg = cs.steeringTorque = cs.steeringTorqueEps = cs.yawRate = 0.
        self.sm["carControl"].actuators = NS(curvature=0.,parallaxActive=False)
        self.lease = dict(at=self.now,relay_id="a"*32,cfg=Config().to_dict())
        atomic_json(self.hooks.owner_path,self.lease)
        self.pm = []
        self.planner = Planner()
        self.planner.params.get_float = {"SteerActuatorDelay":0., "LatSmoothSec":13.}.__getitem__
        self.planner.path_xyz[:, 1] = self.sm["modelV2"].position.y
        self.planner.lat_mpc.x_sol[:, 1] = self.sm["modelV2"].position.y
        self.turn = TurnPlan(Solver,lambda path,speeds,**kw:(np.zeros(33),np.zeros(33)),self.hooks)
        self.turn.vehicle = NS(carFingerprint="KIA_K5_DL3_24",notCar=False)
        self.turn.k5_delay = True
        self.turn.drive_helpers = Helpers
        self.capture()

    def capture(self):
        self.turn.capture(self.planner,self.sm,True,np.ones((33,2)),(1.,.1,0.,.04,700.))

    def complete(self):
        m=self.hooks.source.model_from_sm(self.sm,self.now)
        r=candidate(m,relay_id=self.lease["relay_id"],sequence=1)
        atomic_json(self.root/"yolop-result.json",r)

    def attempt(self):
        return self.turn.publish_if_ready(self.planner,self.sm,self.pm,None)

    def test_response_snapshot_honours_configured_speed_through_publication(self):
        for cap in (25,30,50):
            cfg = Config(max_turn_speed_kph=cap)
            self.sm["carState"].vEgo = cap/3.6
            self.assertIsNotNone(_response_state(self.planner,self.sm,self.now,cfg))
            self.sm["carState"].vEgo += .001
            self.assertIsNone(_response_state(self.planner,self.sm,self.now,cfg))
        self.assertFalse(self.attempt())
        self.assertFalse(self.pm)

    def test_late_radar_wake_can_refine_exactly_once_without_mutating_original_mpc(self):
        self.assertFalse(self.attempt())
        self.assertFalse(self.hooks.receipt.exists())
        self.now += 22_000_000
        self.complete()
        self.assertTrue(self.attempt())
        self.assertFalse(self.attempt())
        self.assertEqual(len(self.pm),1)
        self.assertTrue(self.pm[0][1])
        self.assertLess(self.pm[0][2][15,1],self.sm["modelV2"].position.y[15])
        self.assertFalse(self.planner.lanelines_active)
        np.testing.assert_allclose(self.planner.path_xyz[:,1],self.sm["modelV2"].position.y)
        np.testing.assert_allclose(self.planner.lat_mpc.x_sol[:,1],self.sm["modelV2"].position.y)
        self.assertTrue(self.hooks.receipt.exists())
        receipt = json.loads(self.hooks.receipt.read_bytes())
        self.assertEqual(receipt["turn"], "left")
        self.assertEqual(receipt["model_mono_ns"], self.sm.logMonoTime["modelV2"])
        self.assertLessEqual(receipt["plan_start_ns"], receipt["plan_end_ns"])

    def test_clock_driver_solution_and_new_frame_vetoes(self):
        self.complete()
        self.sm["carState"].steeringPressed = True
        self.assertFalse(self.attempt())
        self.sm["carState"].steeringPressed = False
        self.turn.solver.solution_status=1
        self.assertFalse(self.attempt())
        self.turn.solver.solution_status=0
        self.capture()
        self.sm.logMonoTime["modelV2"]+=1
        self.assertFalse(self.attempt())
        self.sm.logMonoTime["modelV2"]-=1
        self.capture()
        self.now+=46_000_000
        self.assertFalse(self.attempt())
        self.assertFalse(self.pm)
        self.assertFalse(self.hooks.receipt.exists())

    def test_no_authority_when_native_speed_guard_or_lane_setting_disallows(self):
        self.complete()
        self.planner.laneless_only=True
        self.capture()
        self.assertFalse(self.attempt())
        self.planner.laneless_only=False
        self.planner.useLaneLineSpeedApply=0
        self.capture()
        self.assertFalse(self.attempt())
        self.assertFalse(self.pm)

    def test_inconsistent_native_reference_does_not_publish(self):
        self.complete()
        self.sm["modelV2"].action.desiredCurvature=.08
        self.assertFalse(self.attempt())
        self.assertFalse(self.pm)
        self.assertFalse(self.hooks.receipt.exists())

    def test_no_global_heading_change_from_reference_geometry(self):
        self.planner.plan_yaw[:] = .28
        self.planner.plan_yaw_rate[:] = .14
        def heading(path, speed, **opts):
            change = path[:,1]-self.planner.path_xyz[:,1]
            return .45 + change, -.2 + 2.*change
        self.turn.heading = heading
        self.complete()
        self.assertTrue(self.attempt())
        delta = self.pm[0][2][:,1]-self.planner.path_xyz[:,1]
        np.testing.assert_allclose(self.turn.solver.heading, .28+delta)
        np.testing.assert_allclose(self.turn.solver.yaw_rate, .14+2.*delta)
        np.testing.assert_allclose(self.planner.plan_yaw, .28)
        np.testing.assert_allclose(self.planner.plan_yaw_rate, .14)
        self.assertNotIn("_checked",self.hooks.receipt.read_text())

    def test_too_late_to_start_skips_auxiliary_solve(self):
        self.complete()
        self.now=1_031_000_000
        self.assertFalse(self.attempt())
        self.assertFalse(hasattr(self.turn.solver,"initial"))

    def test_changed_candidate_with_identical_sequence_blocked_before_publication(self):
        self.complete()
        run = self.turn.solver.run
        def substitute(*args):
            run(*args)
            m = self.hooks.source.model_from_sm(self.sm,self.now)
            atomic_json(self.hooks.consumer.path,candidate(m,change=-.01,relay_id=self.lease["relay_id"],sequence=1))
        self.turn.solver.run=substitute
        self.assertFalse(self.attempt())
        self.assertFalse(self.pm)
        self.assertFalse(self.hooks.receipt.exists())

    def test_overrun_during_solve_has_no_publication(self):
        self.complete()
        run = self.turn.solver.run
        def overrun(*args):
            run(*args)
            self.now += 43_000_000
        self.turn.solver.run = overrun
        self.assertFalse(self.attempt())
        self.assertFalse(self.pm)
        self.assertFalse(self.hooks.receipt.exists())

    def always_lateral(self):
        sd, cc = self.sm["selfdriveState"], self.sm["carControl"]
        sd.active = sd.enabled = cc.enabled = cc.longActive = False
        sd.state = "disabled"
        self.planner.params.get_bool = lambda key: key == "AlwaysLateral"
        self.capture()

    def supplemental(self, guided, gas, speed):
        self.always_lateral()
        self.sm.valid["navInstruction"] = guided
        cs = self.sm["carState"]
        cs.gasPressed, cs.vEgo, cs.yawRate = gas, speed, .12
        self.sm["livePose"].angularVelocityDevice.z = -.12
        self.sm["livePose"].velocityDevice.x = speed
        meta = self.sm["modelV2"].meta
        meta.desire, meta.desireState = "turnLeft", [.2, .8, 0., 0., 0.]
        self.capture()
        m = self.hooks.source.model_from_sm(self.sm, self.now)
        pipe = Pipeline(Config(), FakePerception(Config(), mode="virtual"))
        for j in reversed(range(6)):
            frame = replace(m, model_frame_id=m.model_frame_id-j, road_frame_id=m.road_frame_id-j,
                            wide_frame_id=m.wide_frame_id-j, timestamp_ns=m.timestamp_ns-j*50_000_000)
            result, _ = pipe.process(pair(frame), frame.timestamp_ns+4_000_000)
        self.assertIsNone(result["hold"])
        atomic_json(self.root/"yolop-result.json", dict(result, relay_id=self.lease["relay_id"], sequence=1))

    def test_supplemental_turns_are_solved_without_publication(self):
        for guided, gas, speed in ((False, True, 6.), (False, False, 6.), (True, True, 6.), (True, False, 1.5)):
            with self.subTest(guided=guided, gas=gas, speed=speed):
                self.supplemental(guided, gas, speed)
                self.assertFalse(self.attempt())
                path = self.root/"yolop-lateral-hold.json"
                record = json.loads(path.read_text())
                self.assertEqual(record["hold"], "turn_evaluation")
                self.assertFalse(record["lateral_applied"] or record["longitudinal_applied"])
                path.unlink()
                self.assertFalse(self.pm or self.hooks.receipt.exists())
                np.testing.assert_allclose(self.planner.path_xyz[:,1],self.sm["modelV2"].position.y)

    def test_wheel_takes_priority_during_supplemental_solve(self):
        self.supplemental(False, True, 6.)
        run = self.turn.solver.run
        def intervene(*args):
            run(*args)
            self.sm["carState"].steeringPressed = True
        self.turn.solver.run = intervene
        self.assertFalse(self.attempt())
        self.assertTrue(self.sm["carState"].steeringPressed)
        self.assertFalse((self.root/"yolop-lateral-hold.json").exists())
        self.assertFalse(self.pm or self.hooks.receipt.exists())

    def test_always_lateral_without_engagement_can_publish_a_lateral_plan_only(self):
        self.always_lateral()
        self.complete()
        self.assertTrue(self.attempt())
        receipt = json.loads(self.hooks.receipt.read_text())
        self.assertTrue(receipt["always_lateral"])
        self.assertTrue(receipt["lateral_applied"])
        self.assertFalse(receipt["longitudinal_applied"])
        self.assertFalse(self.sm["carControl"].enabled)
        self.assertFalse(self.sm["carControl"].longActive)
        self.assertEqual(len(self.pm), 1)
        self.assertFalse(self.attempt())

    def test_always_lateral_veto_before_native_capture_and_before_read(self):
        self.always_lateral()
        self.complete()
        for stream, field, bad in (
                ("carControl", "latActive", False), ("carControl", "enabled", True),
                ("carControl", "longActive", True), ("carState", "latEnabled", False),
                ("carState", "steerFaultTemporary", True), ("carState", "steerFaultPermanent", True),
                ("carState", "standstill", True), ("carState", "gearShifter", "reverse"),
                ("selfdriveState", "active", True), ("selfdriveState", "enabled", True),
                ("selfdriveState", "alertStatus", "critical"), ("selfdriveState", "alertSound", "warningImmediate"),
                ("selfdriveState", "state", "softDisabling"), ("selfdriveState", "state", "preEnabled")):
            with self.subTest(stream=stream, field=field):
                self.capture()
                obj = self.sm[stream]
                old = getattr(obj, field)
                setattr(obj, field, bad)
                self.assertFalse(self.attempt())
                self.capture()
                self.assertIsNone(self.turn.frame)
                setattr(obj, field, old)
        self.assertFalse(self.pm)
        self.assertFalse(self.hooks.receipt.exists())

    def test_always_lateral_revoked_during_native_solve(self):
        self.always_lateral()
        self.complete()
        run = self.turn.solver.run
        def revoke(*args):
            run(*args)
            self.planner.params.get_bool = lambda key: False
        self.turn.solver.run = revoke
        self.assertFalse(self.attempt())
        self.assertTrue(hasattr(self.turn.solver, "initial"))
        self.assertFalse(self.pm)
        self.assertFalse(self.hooks.receipt.exists())

    def test_always_lateral_does_not_inherit_authority(self):
        self.complete()
        self.always_lateral()
        self.assertFalse(self.attempt())
        self.complete()
        self.sm["selfdriveState"].active = self.sm["selfdriveState"].enabled = True
        self.sm["carControl"].enabled = True
        self.sm["selfdriveState"].state = "enabled"
        self.assertFalse(self.attempt())
        self.capture()
        self.always_lateral()
        for value in (False, None, 1, "1"):
            self.planner.params.get_bool = lambda key: value
            self.capture()
            self.assertIsNone(self.turn.frame)
        self.planner.params.get_bool = lambda key: 1/0
        self.capture()
        self.assertIsNone(self.turn.frame)
        self.assertFalse(self.pm)

    def test_pedals_wheel_can_and_native_force_decel_still_take_priority(self):
        self.always_lateral()
        self.complete()
        for attr in ("gasPressed", "brakePressed", "steeringPressed", "canTimeout"):
            setattr(self.sm["carState"], attr, True)
            self.assertFalse(self.attempt())
            setattr(self.sm["carState"], attr, False)
        self.sm["controlsState"].forceDecel = True
        self.assertFalse(self.attempt())
        self.assertFalse(self.pm)

    def test_always_lateral_rechecks_driver_and_native_state_after_mpc(self):
        self.always_lateral()
        self.complete()
        run = self.turn.solver.run
        for stream, field, bad in (
                ("carState", "steeringPressed", True), ("carState", "gasPressed", True),
                ("carState", "brakePressed", True), ("carState", "canValid", False),
                ("carControl", "latActive", False), ("carState", "latEnabled", False),
                ("controlsState", "forceDecel", True), ("selfdriveState", "state", "preEnabled"),
                ("selfdriveState", "alertSound", "warningImmediate")):
            with self.subTest(stream=stream, field=field):
                self.capture()
                obj = self.sm[stream]
                old = getattr(obj, field)
                def interrupt(*args):
                    run(*args)
                    setattr(obj, field, bad)
                self.turn.solver.run = interrupt
                self.assertFalse(self.attempt())
                self.assertEqual(getattr(obj, field), bad)
                setattr(obj, field, old)
        self.assertFalse(self.pm)
        self.assertFalse(self.hooks.receipt.exists())

    def test_auxiliary_uses_native_pre_solve_state_and_input_only(self):
        self.always_lateral()
        baseline = self.planner.lat_mpc
        old_x = np.arange(132, dtype=float).reshape(33,4) * .00001
        old_u = np.arange(32, dtype=float).reshape(32,1) * .00003
        final = baseline.x_sol.copy()
        baseline.x_sol[:] = old_x
        baseline.u_sol[:] = old_u
        self.capture()
        baseline.x_sol[:] = final
        baseline.u_sol[:] = 0.
        self.complete()
        self.assertTrue(self.attempt())
        seed = self.turn.solver.seed
        self.assertEqual(len(seed), 65)
        np.testing.assert_array_equal([seed["x", i] for i in range(33)], old_x)
        np.testing.assert_array_equal([seed["u", i] for i in range(32)], old_u)
        np.testing.assert_array_equal(baseline.x_sol, final)
        np.testing.assert_array_equal(baseline.u_sol, np.zeros_like(old_u))
        self.assertFalse(baseline.seed)

    def test_bad_native_history_and_shared_solver_fail_closed(self):
        self.always_lateral()
        self.complete()
        baseline = self.planner.lat_mpc
        for name, value in (("x_sol", np.zeros((32,4))), ("u_sol", np.zeros((32,))),
                            ("u_sol", np.full((32,1), np.nan)), ("x_sol", np.full((33,4), np.inf)),
                            ("solution_status", 1)):
            with self.subTest(field=name):
                saved = getattr(baseline, name)
                setattr(baseline, name, value)
                self.capture()
                self.assertIsNone(self.turn.frame)
                setattr(baseline, name, saved)
        self.capture()
        self.turn.solver.solver = baseline.solver
        self.assertFalse(self.attempt())
        self.assertFalse(baseline.seed)
        self.assertFalse(self.pm)

    def test_seed_failure_or_overrun_never_publishes(self):
        self.always_lateral()
        self.complete()
        def fail(index, field, value):
            if index == 7 and field == "u":
                raise ValueError("incomplete iterate")
        self.turn.solver.set = fail
        self.assertFalse(self.attempt())
        self.capture()
        def delay(index, field, value):
            self.now += 1_000_000
        self.turn.solver.set = delay
        self.assertFalse(self.attempt())
        self.assertFalse(hasattr(self.turn.solver, "initial"))
        self.assertFalse(self.pm)
        self.assertFalse(self.hooks.receipt.exists())

    def test_verified_k5_delay_keeps_the_full_future_bound(self):
        proposed = Planner()
        old, new = self.planner.lat_mpc, proposed.lat_mpc
        old.x_sol[:,1] = 0.
        target = .02
        self.sm["modelV2"].action.desiredCurvature = target
        idx = np.arange(33)
        forecast = target + np.clip(idx-11,0,5) * .0013
        for s in (old, new):
            s.x_sol[:,3] = target*6.
            s.x_sol[:,2] = (forecast+target)*idx*.5

        def allowed(known):
            return bounded_plan(self.planner, proposed, self.sm["modelV2"], 6., verified_delay=known)
        self.assertFalse(allowed(False))
        self.assertTrue(allowed(True))
        new.x_sol[11,2] += .025
        self.assertFalse(allowed(True))
        new.x_sol[11] = old.x_sol[11]
        new.x_sol[16,2] += .034
        self.assertFalse(allowed(True))
        new.x_sol[16] = old.x_sol[16]
        new.x_sol[15,2] += .024
        self.assertFalse(allowed(True))  # crossed interpolation endpoints
        new.x_sol[15] = old.x_sol[15]
        old.x_sol[5,2] += .015
        self.assertFalse(allowed(True))
        old.x_sol[5] = new.x_sol[5]
        old.x_sol[13,0] = old.x_sol[12,0]
        self.assertFalse(allowed(True))

    def test_verified_lag_requires_fresh_source_and_bounded_settings(self):
        self.sm.put("liveDelay", lateralDelay=.37)
        settings = {"SteerActuatorDelay":0., "LatSmoothSec":13.}
        self.planner.params.get_float = settings.__getitem__
        self.assertTrue(_current_delay(self.planner, self.sm, self.now))
        for k, bad in (("SteerActuatorDelay",101.), ("LatSmoothSec",16.),
                       ("LatSmoothSec",-1.), ("LatSmoothSec",float("nan"))):
            saved = settings[k]
            settings[k] = bad
            self.assertFalse(_current_delay(self.planner, self.sm, self.now))
            settings[k] = saved
        self.assertFalse(_current_delay(self.planner, self.sm, self.now+500_000_000))
        for lag in (0., 1.01, float("nan")):
            self.sm["liveDelay"].lateralDelay = lag
            self.assertFalse(_current_delay(self.planner, self.sm, self.now))
        self.assertFalse(_k5_delay_contract(NS(carFingerprint="other")))
        self.assertFalse(_k5_delay_contract(NS(carFingerprint="KIA_K5_DL3_24",notCar=True)))
        self.assertFalse(_k5_delay_contract(None))

    def test_delay_settings_changed_before_publication_keep_native_plan(self):
        self.always_lateral()
        self.complete()
        self.turn.k5_delay = True
        self.sm.put("liveDelay", lateralDelay=.37)
        self.planner.params.get_float = lambda key: 0.
        original = self.hooks._current
        reads = []
        def read(*args):
            result = original(*args)
            reads.append(1)
            if len(reads) == 2:
                self.sm.valid["liveDelay"] = False
            return result
        self.hooks._current = read
        self.assertFalse(self.attempt())
        self.assertEqual(len(reads), 2)
        self.assertFalse(self.pm)
        self.assertFalse(self.hooks.receipt.exists())

    def test_unverified_vehicle_or_controller_never_enters_handoff(self):
        self.always_lateral()
        self.complete()
        for field, value in (("k5_delay",False),("drive_helpers",None),("vehicle",None)):
            old = getattr(self.turn, field)
            setattr(self.turn, field, value)
            self.capture()
            self.assertIsNone(self.turn.frame)
            setattr(self.turn, field, old)
        self.assertFalse(self.attempt())
        self.assertFalse(self.pm)

    def test_opposite_effect_and_handoff_larger_than_path_change_are_vetoed(self):
        self.always_lateral()
        self.complete()
        # Image asks for a leftward change (negative curvature). At first
        # the MPC delta is negative, but it has not overcome the change of
        # controller. In the second case the handoff dominates the edit.
        for native, model in ((.0002,-.0005),(-.00025,0.),(-.0007,0.)):
            self.capture()
            self.planner.lat_mpc.x_sol[:,2] = np.arange(33)*native*.5
            self.sm["modelV2"].action.desiredCurvature = model
            self.sm["controlsState"].desiredCurvature = model
            self.sm["carControl"].actuators.curvature = model
            self.assertFalse(self.attempt())
            hold = json.loads((self.root/"yolop-lateral-hold.json").read_text())
            self.assertEqual(hold["hold"],"response_mismatch")
            self.assertEqual(hold["stage"],"lateralHold")
            self.assertFalse(hold["lateral_applied"])
            self.assertFalse(hold["longitudinal_applied"])
            self.assertFalse(self.hooks.receipt.exists())
        self.assertFalse(self.pm)

    def test_missing_stale_or_conflicting_controller_signal_keeps_native(self):
        self.always_lateral()
        self.complete()
        for name,age in (("controlsState",51),("carState",51),("carControl",51),
                         ("liveDelay",501),("liveParameters",251)):
            self.capture()
            saved = self.sm.logMonoTime[name]
            self.sm.logMonoTime[name] = self.now-age*1_000_000
            self.assertFalse(self.attempt())
            self.sm.logMonoTime[name] = saved
        for owner,key,value in ((self.sm["carControl"].actuators,"parallaxActive",True),
                                (self.sm["controlsState"],"desiredCurvature",float("nan")),
                                (self.sm["liveParameters"],"roll",float("inf"))):
            self.capture()
            old = getattr(owner,key)
            setattr(owner,key,value)
            self.assertFalse(self.attempt())
            setattr(owner,key,old)
        self.assertFalse(self.pm)
        self.assertFalse(self.hooks.receipt.exists())

    def test_recheck_even_a_valid_delay_change_after_calculation(self):
        self.always_lateral()
        self.complete()
        original = self.hooks._current
        calls = []
        def read(*args):
            result = original(*args)
            calls.append(1)
            if len(calls)==2:
                self.sm["liveDelay"].lateralDelay = .46
            return result
        self.hooks._current = read
        self.assertFalse(self.attempt())
        self.assertEqual(len(calls),2)
        self.assertFalse(self.pm)

    def test_direction_check_both_signs_mixed_path_clipping_and_smoothing(self):
        a, b = self.planner, Planner()
        a.lat_mpc.x_sol[:,2] = 0.
        state = (0., .13, .37, 0., 0., 0., 6.)
        for sign in (-1.,1.):
            delta = np.zeros(33)
            delta[10:13] = sign*.01
            b.lat_mpc.x_sol[:,2] = -sign*.00015*np.arange(33)
            def aligned(s=state, helpers=Helpers):
                return _response_aligned(a,b,0.,{"delta_y":delta},s,self.turn.vehicle,helpers)
            self.assertTrue(aligned())
            a.lanelines_active = True
            self.assertTrue(aligned())
            a.lanelines_active = False
            # A different filter time constant can reverse the finite-step
            # effect even when steady-state curvatures agree.
            self.assertFalse(aligned((0.,.13,.37,sign*.01,0.,0.,6.)))
            self.assertFalse(aligned((0.,.13,.37,0.,sign*.01,0.,6.)))
            class Clipped(Helpers):
                @staticmethod
                def clip_curvature(speed, previous, value, roll):
                    return 0., True
            self.assertFalse(aligned(helpers=Clipped))
            delta[15] = -sign*.005
            self.assertFalse(aligned())
            delta[:] = 0.
            self.assertFalse(aligned())

    def test_lag_neighbourhood_and_intermediate_knots(self):
        a, b = self.planner, Planner()
        dy = np.zeros(33)
        dy[12] = .01
        b.lat_mpc.x_sol[:,2] = -.00015*np.arange(33)
        def aligned(manual):
            return _response_aligned(a,b,0.,{"delta_y":dy},(manual,.13,.37,0.,0.,0.,6.),
                                     self.turn.vehicle,Helpers)
        self.assertTrue(aligned(0.))
        b.lat_mpc.x_sol[7,2] = .00005
        self.assertFalse(aligned(0.))
        self.assertTrue(aligned(.20))

    def test_planner_rejects_late_source_even_with_fast_execution(self):
        self.complete()
        pub = self.sm.logMonoTime["modelV2"]
        md = self.sm["modelV2"]
        md.modelExecutionTime = .039
        md.timestampEof = pub-49_999_999
        self.assertTrue(self.hooks._drive_current(self.sm, pub+1))
        for end in (pub-50_000_000,pub+1):
            md.timestampEof = end
            self.assertFalse(self.hooks._drive_current(self.sm, pub+1))
        self.assertFalse(self.pm)

    def test_car_intervention_and_conflicting_yaw_veto_both_authorities(self):
        cs = self.sm["carState"]
        for always in (False, True):
            if always:
                self.always_lateral()
            self.complete()
            for flag in ("stockAeb","stockFcw","espActive","vehicleSensorsInvalid","brakeHoldActive",
                         "parkingBrake","paddleStopActive"):
                self.capture()
                setattr(cs,flag,True)
                self.assertFalse(self.attempt(),flag)
                hold=json.loads((self.root/"yolop-lateral-hold.json").read_text())
                self.assertEqual(hold["hold"],"vehicle_intervention")
                self.assertIs(hold["always_lateral"],always)
                setattr(cs,flag,False)
            self.capture()
            cs.yawRate = .16
            self.sm["controlsState"].curvature = .02
            self.assertFalse(self.attempt())
            hold=json.loads((self.root/"yolop-lateral-hold.json").read_text())
            self.assertEqual(hold["hold"],"vehicle_inconsistent")
            self.sm["controlsState"].curvature = 0.
            cs.yawRate=0.
            self.assertFalse(self.pm)
            self.assertFalse(self.hooks.receipt.exists())

    def test_vehicle_observation_rechecked_just_before_publication(self):
        self.always_lateral()
        self.complete()
        original = self.hooks._current
        calls = []
        def read(*args):
            result = original(*args)
            calls.append(1)
            if len(calls) == 2:
                self.sm["carState"].stockAeb=True
            return result
        self.hooks._current = read
        self.assertFalse(self.attempt())
        self.assertEqual(len(calls),2)
        self.assertFalse(self.pm)
        self.assertFalse(self.hooks.receipt.exists())
