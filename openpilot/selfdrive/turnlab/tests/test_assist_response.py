"""Native selector direction, smoothing, lag and solver independence regressions."""

import unittest
from types import SimpleNamespace as NS
import numpy as np
from openpilot.selfdrive.turnlab.assist_response import _response_aligned, _native_history, _seed_solver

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

class Response(unittest.TestCase):
    def setUp(self):
        self.planner=Planner()
        self.turn=NS(vehicle=NS(carFingerprint="KIA_K5_DL3_24",notCar=False))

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

