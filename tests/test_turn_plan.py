import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from tests.helpers import result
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


class Planner:
    def __init__(self):
        self.laneless_only = False
        self.useLaneLineSpeedApply = 40
        self.lanelines_active = False
        self.x0 = np.zeros(4)
        self.path_xyz = np.column_stack((np.arange(33,dtype=float),np.zeros((33,2))))
        self.v_plan = np.full(33,6.)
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
        self.sm["modelV2"].position = NS(x=list(range(33)),y=[0.]*33)
        self.sm["modelV2"].action = NS(desiredCurvature=0.)
        self.sm["carState"].leftBlinker = True
        self.sm.put("navInstruction",maneuverType="turn",maneuverDistance=14.,maneuverModifier="left")
        self.sm.put("carrotMan",externalRouteActive=False,vehicleNaviAtcActive=False,vTurnSpeed=20.)
        self.sm.put("liveParameters")
        self.lease = dict(at=self.now,relay_id="a"*32,cfg=Config().to_dict())
        atomic_json(self.hooks.owner_path,self.lease)
        self.pm = []
        self.planner = Planner()
        self.turn = TurnPlan(Solver,lambda path,speeds,**kw:(np.zeros(33),np.zeros(33)),self.hooks)
        self.capture()

    def capture(self):
        self.turn.capture(self.planner,self.sm,True,np.ones((33,2)),(1.,.1,0.,.04,700.))

    def complete(self):
        m=self.hooks.source.model_from_sm(self.sm,self.now)
        delta = [.025*max(0.,1.-abs(i-15)/10.) for i in m.path_x]
        r=result(m,relay_id=self.lease["relay_id"],accel_limit_mps2=None,
                 path_correction=dict(turn="left",x=list(m.path_x),delta_y=delta))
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
        self.assertLess(self.pm[0][2][15,1],0.)
        self.assertFalse(self.planner.lanelines_active)
        self.assertTrue(np.all(self.planner.path_xyz[:,1]==0.))
        self.assertTrue(np.all(self.planner.lat_mpc.x_sol[:,1]==0.))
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
