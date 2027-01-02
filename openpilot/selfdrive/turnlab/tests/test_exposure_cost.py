"""Equality checks for work moved away from the same-frame request."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from openpilot.selfdrive.turnlab import observations as obs, turn_observer as vote
from openpilot.selfdrive.turnlab.learned import trajectory as tr, turn_path


class SameExposure(unittest.TestCase):
    def test_padded_and_unpadded_image_descriptors(self):
        rng = np.random.default_rng(3360)
        h = rng.normal(size=(3,4))
        for p in (rng.uniform(0,255,(96,320)).astype('f'),np.zeros((96,320),'f'),
                  rng.uniform(0,255,(96,320))[:,::-1]):
            z = (p-p.mean())/(p.std()+12.)
            dy = np.diff(z,axis=0,append=z[-1:])
            dx = np.diff(z,axis=1,append=z[:,-1:])
            block = [q.reshape(8,12,16,20).mean((1,3)).ravel() for q in (z,abs(dx+dy),abs(dx-dy))]
            wanted = np.concatenate((tr.vehicle_features(h),*block)).astype('f')
            np.testing.assert_array_equal(tr.road_features(p,h),wanted)

    def test_hidden_is_local_to_the_current_exposure(self):
        rng = np.random.default_rng(23)
        for n in (1,13):
            x = rng.normal(size=(n,408)).astype('f')
            ctx = rng.normal(size=(n,5))
            base = {}
            for key in ('visual','vehicle'):
                base[key] = dict(mu=0.,sd=1.,scale=1.,w1=rng.normal(size=(408,8)),b1=np.zeros(8),
                                 w2=rng.normal(size=(8,12)),b2=np.zeros(12),y0=0.,ys=1.)
            hidden = [tr.run_net(m,x,np.zeros((n,6,2)),with_hidden=True)[1] for m in base.values()]
            expected = turn_path._embedding(base,x,ctx)
            with patch.object(tr,'standardize',side_effect=AssertionError('evaluated twice')):
                actual = turn_path._embedding(base,x,ctx,hidden)
            np.testing.assert_array_equal(actual,expected)
            self.assertFalse(np.array_equal(expected,turn_path._embedding(base,-x,ctx)))

    def test_road_is_materialized_once_or_discarded_on_source_reset(self):
        reader = obs.ReadOnly(dict(left_kph=60,right_kph=40,sha256='0'*64),None,assist=True)
        md = SimpleNamespace()
        reader.pending_road = (120,100,md)
        with patch.object(obs.turn_scene,'geometry',return_value=(.1,.1,.3,2)) as evaluate:
            reader.complete_road()
            reader.complete_road()
            self.assertIsNone(reader.road_at(119))
            self.assertEqual(reader.road_at(120),(120,100,(.1,.1,.3,2)))
            reader.pending_road = (130,110,md)
            reader.reset('owner',clear=True)
            reader.complete_road()
            self.assertIsNone(reader.road_at(130))
            evaluate.assert_called_once_with(md)

    def test_direction_requires_finite_progress_even_beyond_the_station(self):
        curve = np.array([[3.*i,.14*i*i] for i in range(1,7)])
        self.assertEqual(vote.turn_side(0,5.,.1,25.,curve,.01),1)
        for end in (np.nan,np.inf,-np.inf):
            bad = curve.copy()
            bad[-1,0] = end
            self.assertEqual(vote.turn_side(0,5.,.1,25.,bad,.01),0)
        curve[-1] = curve[-2]
        self.assertEqual(vote.turn_side(0,5.,.1,25.,curve,.01),0)
