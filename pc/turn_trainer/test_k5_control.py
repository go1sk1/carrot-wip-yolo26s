"""Deterministic checks for the PC-only controller and steering plant."""
from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import numpy as np

import k5_control as k
import k5_response as plant
import loop_road as road


class ControlTest(unittest.TestCase):
    def test_integer_driver_limit_then_asymmetric_slew(self):
        check = k.limit_torque
        self.assertEqual(check(500,409),409)
        self.assertEqual(check(-500,-409),-409)
        self.assertEqual(check(400,0),3)
        self.assertEqual(check(400,0,lane_change=True),1)
        self.assertEqual(check(-9,8),4)
        self.assertEqual(check(-9,8,lane_change=True),5)
        self.assertEqual(check(-9,1),-3)
        self.assertEqual(check(9,-1),3)
        self.assertEqual(check(410,395,-256),397)
        self.assertEqual(check(-410,-395,256),-397)
        self.assertEqual(check(405,395,-480),391)
        self.assertEqual(check(-405,-395,480),-391)
        self.assertEqual(check(2.5,0),2)
        self.assertEqual(check(-1.5,0),-2)

    def test_geometry_gravity_and_float32_error(self):
        vm = k.Geometry(7.25,ratio=13.55,stiffness=.95,roll=.012,offset=-.7)
        self.assertAlmostEqual(vm.actual(11.),-.0055694284481805755,13)
        self.assertAlmostEqual(vm.angle(vm.actual(11.)),11.,12)
        self.assertAlmostEqual(vm.filtered(-.009,0.),-.0007101423599044068,13)
        np.testing.assert_allclose(k.pid(vm,-.009,11.,.03),
            [.5235278869729507,.029263471886515617,-.3437131196260452,-.20907823923342114],
            rtol=0.,atol=1.e-12)
        self.assertAlmostEqual(k.Geometry(12.).filtered(.005,0.),.05/144.)
        self.assertAlmostEqual(k.Geometry(40.).filtered(.1,.1),3./1600.)
        self.assertAlmostEqual(k.Geometry(2.).filtered(1.,1.),.2)
        vm = k.Geometry(10.)
        self.assertAlmostEqual(vm.filtered(.001,0.,.0003),.0013*(1.-math.exp(-.1)))
        self.assertAlmostEqual(vm.filtered(.0004,0.,lane_tau=0.),.0004)
        self.assertAlmostEqual(k.lane_target(10.,[0.,1.],[0.,.25],[0.,10.],.02),.0225)
        self.assertAlmostEqual(k.lane_target(10.,[0.,1.],[0.,-.25],[0.,10.],-.02),-.0225)

    def test_integrator_and_override(self):
        vm = k.Geometry(8.)
        self.assertNotEqual(k.pid(vm,.001,0.,.004)[1],.004)
        for v,limited,pressed in [(4.999,False,False),(8.,True,False),(8.,False,True)]:
            self.assertEqual(k.pid(k.Geometry(v),.001,0.,.004,limited,pressed)[1],.004)
        self.assertEqual(k.pid(vm,.2,0.,.06)[1],0.)
        c = k.Control(integral=.03)
        c.tick(vm,0.,0.,correction=.04,pressed=True)
        self.assertEqual(c.desired,0.)
        self.assertEqual(c.integral,.03)
        self.assertTrue(c.limited)
        c.tick(vm,0.,.003)
        self.assertEqual(c.integral,.03)
        self.assertEqual(c.tick(vm,4.,.02,active=False),0)
        self.assertEqual((c.desired,c.integral,c.limited,c.output,c.request),(vm.actual(4.),0.,False,0,False))
        # Always-lateral can be active with the main assistance state off.
        c.tick(vm,0.,.02,enabled=False)
        self.assertFalse(c.limited)
        self.assertTrue(c.request)

    def test_angle_fault_request_not_the_numeric_field(self):
        vm = k.Geometry(5.)
        for angle in (-85.,85.):
            c = k.Control()
            out = [c.tick(vm,angle,0.) for _ in range(89)]
            self.assertTrue(all(out))
            for _ in range(2):
                self.assertEqual(c.tick(vm,angle,0.),0)
                self.assertFalse(c.request)
                self.assertNotEqual(c.output,0)
            self.assertNotEqual(c.tick(vm,angle,0.),0)
            c.tick(vm,84.99,0.)
            self.assertEqual(c.high_frames,0)

    def test_batched_control_matches_individual_histories(self):
        rng = np.random.default_rng(11605)
        v = np.array([2.,4.9,5.,8.,11.,21.,34.,37.])
        spec = dict(ratio=rng.uniform(10.,15.,len(v)),roll=rng.uniform(-.03,.03,len(v)),
                    offset=rng.uniform(-2.,2.,len(v)),stiffness=rng.uniform(.75,1.25,len(v)))
        vm = k.Geometry(v,**spec,batch=True)
        singles = [k.Geometry(s,**{p:q[i] for p,q in spec.items()}) for i,s in enumerate(v)]
        vector = k.Control()
        singles_c = [k.Control() for _ in v]
        for t in range(192):
            wheel = rng.uniform(-60.,60.,len(v))
            wheel[:2] = [-90.,98.]
            target = rng.uniform(-.06,.06,len(v))
            kw = dict(pressed=rng.random(len(v))<.08,driver=rng.integers(-500,500,len(v)),
                      lane_change=rng.random(len(v))<.15,correction=rng.uniform(-.0005,.0005,len(v)))
            tau = None if t<96 else .13
            a = vector.tick(vm,wheel,target,lane_tau=tau,**kw)
            b = [c.tick(singles[i],wheel[i],target[i],lane_tau=tau,**{p:q[i] for p,q in kw.items()})
                 for i,c in enumerate(singles_c)]
            np.testing.assert_array_equal(a,b)
            for key in ('output','requested','request','high_frames','limited','torque','desired','integral'):
                np.testing.assert_allclose(getattr(vector,key),[getattr(c,key) for c in singles_c],rtol=0,atol=1.e-11)

    def test_camera_and_eps_delays_are_independent(self):
        car = SimpleNamespace(steer=0.,v=7.,hd=0.,rear=np.zeros(2))
        plant0 = plant.Steering(car,13.55)
        q = road.GoalDelay(0.,70)
        for _ in range(5):
            q.advance(car,8.,7.,plant0)
        self.assertEqual(plant0.outputs[:7],[0]*7)
        self.assertEqual(plant0.outputs[7:10],[3,6,9])
        self.assertEqual(plant0.wheel,0.)
        self.assertEqual(plant0.ticks,25)
        q.advance(car,8.,7.,plant0)
        self.assertGreater(plant0.wheel,0.)
        self.assertGreater(car.hd,0.)
        self.assertGreater(plant0.summary()['slew'],0)
        self.assertEqual(plant.dynamics(0.,0.,35.,7.**2),(0.,0.))
        self.assertTrue(plant.curvature(1.)<0.<plant.yaw_rate(7.,1.))


if __name__=='__main__':
    unittest.main()
