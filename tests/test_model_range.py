"""Reference trajectories are offline measurements, never steering commands."""
import unittest

import numpy as np

from tools.replay_steering import distance_error, integrate, local_path


class SteeringReplay(unittest.TestCase):
    def test_straight_and_pose_sign(self):
        t=np.linspace(0.,1.,101)
        p=integrate(t,np.full_like(t,5.),t*0,t*0)
        np.testing.assert_allclose(p[-1],[5.,0.,0.],atol=1e-8)
        self.assertAlmostEqual(distance_error(p[:,:2],p[:,:2]+[0.,.25],3.),.25)
        self.assertIsNone(distance_error(p[:,:2],p[:,:2],6.))

    def test_left_and_right_quarter_circle(self):
        for sign in (-1,1):
            t=np.linspace(0.,np.pi,500)
            p=integrate(t,5.+0*t,t*0,sign*.5+0*t)
            np.testing.assert_allclose(p[-1],[10.,sign*10.,sign*np.pi/2],atol=.0001)
            q=local_path(p,250)
            np.testing.assert_allclose(q[0],[0.,0.])
            self.assertGreater(q[-1,0],0.)
            self.assertGreater(sign*q[-1,1],0.)

    def test_reject_moving_backwards_in_time_or_gaps(self):
        for t in ([0.,.13],[0.,0.],[.01,-.01],[0.,float("nan")]):
            with self.assertRaises(ValueError):
                integrate(t,[3.,3.],[0.,0.],[0.,0.])

    def test_interpolation_has_no_lookahead_or_extrapolation(self):
        a=np.array([[0.,0.],[1.,0.],[2.,0.]])
        b=np.array([[0.,0.],[0.,1.],[0.,2.]])
        self.assertEqual(distance_error(a,b,1.5),1.5)
        self.assertIsNone(distance_error(a,b,2.5))
        self.assertIsNone(distance_error(a,[[0.,0.]],1.))
