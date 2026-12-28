"""Offline causal error feedback and exposure ordering."""
import unittest

import numpy as np

import course_candidate
import turn_history as trace


def sample(n=36,dt=200_000_000):
    x=np.zeros((n,408))
    x[:,[0,4,8]]=5.
    x[:,[1,5,9]]=.08
    x[:,[2,6,10]]=37.
    phase=np.broadcast_to(np.arange(6)[None,:],(n,6))
    prior=course_candidate.integrate(.03+.04*phase,np.full((n,6),4.4),1.)
    car=course_candidate.integrate(.03+.03*phase,np.full((n,6),5.),1.)
    return [x,np.zeros((n,8)),np.arange(n,dtype=np.int64)*dt+1_500_000_000,
            np.zeros(n,dtype=int),car,prior]


class TestHistory(unittest.TestCase):
    def test_no_command_or_teacher_input(self):
        data=sample()
        before=[a.copy() for a in data]
        after=trace.predict(*data)
        self.assertEqual(after.shape,(36,6,2))
        for x,y in zip(data,before):
            np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(after[:2],data[-1][:2])
        delta=np.linalg.norm(after-data[-1],axis=2)
        self.assertGreater(delta[-1].max(),.05)
        self.assertLessEqual(delta.max(),trace.LIMIT_M+1.e-10)

    def test_prefix_invariance_with_irregular_clock(self):
        data=sample(53)
        data[2][:]=np.cumsum((np.arange(53)%4+1)*63_000_000)
        expected=trace.predict(*data)
        for n in (1,2,3,6,12,25,29,50):
            np.testing.assert_allclose(trace.predict(*(a[:n] for a in data)),
                                       expected[:n],atol=1.e-12,rtol=1.e-12)
        data[0][25:,9]=-.5
        data[4][25:]*=-1.
        np.testing.assert_allclose(trace.predict(*data)[:25],expected[:25],atol=1.e-12)

    def test_shuffle_and_stream_partition(self):
        a=sample()
        b=sample()
        b[3][:]=5
        b[0][:,9]=-.12
        b[4][:,:,1]*=-1.
        expected=np.concatenate([trace.predict(*a),trace.predict(*b)])
        ids=np.random.default_rng(71).permutation(len(expected))
        args=[np.concatenate(ab)[ids] for ab in zip(a,b)]
        np.testing.assert_allclose(trace.predict(*args),expected[ids],atol=1.e-12)

    def test_resets_without_using_missing_exposures(self):
        for kind in ['gap','route','speed','bad','path','scene','timestamp']:
            with self.subTest(kind=kind):
                args=sample()
                if kind=='gap':args[2][15:]+=151_000_000
                if kind=='route':args[3][15:]=1
                if kind=='speed':args[0][14,8]=0
                if kind=='bad':args[0][14,2]=np.nan
                if kind=='path':args[4][14]=0.
                if kind=='scene':args[1][14]=np.nan
                if kind=='timestamp':args[2][14:]-=200_000_000
                result=trace.predict(*args)
                # At a duplicate timestamp the latest timestamp starts a new run.
                first=14 if kind=='timestamp' else 15
                alone=trace.predict(*(a[first:] for a in args))
                np.testing.assert_allclose(result[first:],alone,atol=1.e-12)
                np.testing.assert_array_equal(result[first],args[-1][first])

    def test_unavailable_and_short_inputs(self):
        args=sample()
        args[4][:]=np.nan
        np.testing.assert_array_equal(trace.predict(*args),args[-1])
        self.assertEqual(trace.predict(*(a[:0] for a in args)).shape,(0,6,2))
        args[2]=args[2].astype(float)
        with self.assertRaises(ValueError):trace.predict(*args)
        with self.assertRaises(ValueError):trace.predict(*sample()[:-1],np.zeros((36,5,2)))

    def test_equal_tangents_and_speed_give_no_drift(self):
        x,scene,times,ids,_,_=sample()
        x[:,[1,5,9]]=0.
        ref=course_candidate.integrate(np.zeros((len(x),6)),np.full((len(x),6),5.),1.)
        result=trace.predict(x,scene,times,ids,ref,ref)
        np.testing.assert_allclose(result,ref,atol=1.e-12)
        self.assertFalse(np.shares_memory(result,ref))

    def test_exposure_boundary_no_cross_turn(self):
        args=sample(40,50_000_000)
        args[3][20:]=1
        got=trace.predict(*args)
        for begin in [0,20]:
            np.testing.assert_array_equal(got[begin:begin+7],args[-1][begin:begin+7])
        np.testing.assert_allclose(got[:20],got[20:],atol=1.e-12)

    def test_mirror(self):
        args=sample()
        original=trace.predict(*args)
        args[0][:,[1,2,5,6,9,10]]*=-1.
        args[-1][:,:,1]*=-1.
        args[-2][:,:,1]*=-1.
        np.testing.assert_allclose(trace.predict(*args),original*[1.,-1.],atol=1.e-12)


if __name__=='__main__':
    unittest.main()
