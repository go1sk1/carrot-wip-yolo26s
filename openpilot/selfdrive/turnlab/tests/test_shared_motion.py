"""The optimized split must reproduce both independent exported regressions."""
from unittest.mock import patch
import unittest

import numpy as np

from openpilot.selfdrive.turnlab import inference as inf
from openpilot.selfdrive.turnlab.learned import turn_motion as tm


def fixture(n, dtype):
    rng = np.random.default_rng(974)
    x = rng.normal(size=(n,408)).astype(np.float32)
    x[:,8] = np.resize([.8,1.,2.,4.,6.,9.,12.,16.66],n)
    x[:,10] = np.resize([0.,-30.,36.,100.,-110.,230.,-320.],n)
    x[:,11] = np.resize([1.,0.,-1.],n)
    ctx = rng.uniform(-1.,1.,size=(n,5)).astype(dtype)
    ctx[:,3:] = rng.integers(2,size=(n,2))
    scene = np.zeros((n,8),dtype=dtype)
    scene[:,:2] = rng.uniform(-4,4,size=(n,2))
    scene[:,3:5] = rng.uniform(-.15,.15,size=(n,2))
    scene[:,5] = np.resize([.011,.25,.4,.7,1.],n)
    scene[:,6] = np.resize([1.,2.,3.,4.],n)
    scene[::7,3:] = 0.
    # Include a tie and the two possible measured turn directions.
    x[0,9:12] = 0.
    ctx[0,0] = 0.
    f = dict(x=x,turn_context=ctx,scene=scene)
    m = {k:rng.normal(size=shape).astype(np.float32) for k,shape in tm.SHAPES.items()}
    m['support'][:] = 1
    origin,pair = rng.normal(size=(2,n,6,2)).cumsum(axis=2)
    return tm.validate(m),f,origin,pair


class Reuse(unittest.TestCase):
    def test_matches_unmodified_training_runtime_and_never_mutates_the_basis(self):
        for n in (1,2,59,131):
            for dtype in (np.float32,np.float64):
                with self.subTest(n=n,dtype=dtype):
                    m,f,origin,pair = fixture(n,dtype)
                    expected = tm.predict(m,f,origin)
                    motion,basis = inf._common_motion(m,f,origin)
                    np.testing.assert_array_equal(motion,expected)
                    for x in basis:
                        x.flags.writeable = False
                    for other in (pair,-pair,pair):
                        expected = tm.predict(m,dict(f,paired=other),origin)
                        with patch.object(tm,'_basis',side_effect=AssertionError('second basis')):
                            actual = inf._paired_motion(m,other,basis)
                        np.testing.assert_array_equal(actual,expected)
                    np.testing.assert_array_equal(motion,tm.predict(m,f,origin))

    def test_different_native_paths_cannot_change_independent_or_inject_later_state(self):
        m,f,origin,pair = fixture(3,float)
        f['origin'] = origin
        motion,basis = inf._common_motion(m,f,origin)
        pre = inf.Prepared(motion.copy(),motion,np.zeros((3,1,1)),origin,None,basis)
        expected = tm.predict(m,dict(f,paired=pair),origin)
        f['x'][:] = -10.
        independent,actual,wheel = inf.finish({'motion':m},f,pair,pre)
        np.testing.assert_array_equal(independent,motion)
        np.testing.assert_array_equal(actual,expected)
        self.assertIsNone(wheel)
        different = inf.finish({'motion':m},f,-pair,pre)
        np.testing.assert_array_equal(independent,different[0])
        self.assertFalse(np.array_equal(actual,different[1]))
        for bad in (pair[1:],pair*np.nan,pair[:,:-1]):
            with self.assertRaises(ValueError):
                inf.finish({'motion':m},f,bad,pre)

    def test_scene_validation_is_not_skipped_on_wide_prediction(self):
        m,f,origin,_ = fixture(4,float)
        for key,value in ((6,9.),(5,np.nan),(7,.3)):
            bad = f['scene'].copy()
            bad[1,key] = value
            with self.assertRaises(ValueError):
                inf._common_motion(m,dict(f,scene=bad),origin)
