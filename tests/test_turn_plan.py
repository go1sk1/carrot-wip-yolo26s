import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from tests.helpers import candidate
from tests.test_c3x import signals
from yolop.config import Config
from yolop.openpilot_hooks import OpenpilotHooks
from yolop.protocol import atomic_json
from yolop.turn_plan import TurnPlan


class Solver:
    def __init__(self):
        self.solution_status = 0
        self.x_sol = np.zeros((33,4))
        self.x_sol[:,0] = np.arange(33)
        self.u_sol = np.zeros((32,1))
        self.cost = self.solve_time = 0.

    def reset(self,x0):
        self.initial = x0.copy()

    def set_weights(self,*weights):
        self.weights = weights

    def run(self,x0,p,y,heading,yaw_rate):
        self.x_sol[:,1] = y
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
        self.sm.put("liveParameters")
        self.lease = dict(at=self.now,relay_id="a"*32,cfg=Config().to_dict())
        atomic_json(self.hooks.owner_path,self.lease)
        self.pm = []
        self.planner = Planner()
        self.planner.path_xyz[:, 1] = self.sm["modelV2"].position.y
        self.planner.lat_mpc.x_sol[:, 1] = self.sm["modelV2"].position.y
        self.turn = TurnPlan(Solver,lambda path,speeds,**kw:(np.zeros(33),np.zeros(33)),self.hooks)
        self.capture()

    def capture(self):
        self.turn.capture(self.planner,self.sm,True,np.ones((33,2)),(1.,.1,0.,.04,700.))

    def complete(self):
        m=self.hooks.source.model_from_sm(self.sm,self.now)
        r=candidate(m,relay_id=self.lease["relay_id"],sequence=1)
        atomic_json(self.root/"yolop-result.json",r)

    def attempt(self):
        return self.turn.publish_if_ready(self.planner,self.sm,self.pm,None)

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
