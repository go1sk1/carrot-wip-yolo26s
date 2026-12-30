"""Independent spacing, smoothing and invalid-input tests for K5 heading pairs."""
import unittest

import numpy as np

from openpilot.selfdrive.turnlab import paired_heading as ph


def references(n):
    rng = np.random.default_rng(8519)
    for i in range(n):
        v = rng.uniform(1.,17.,size=33)
        v[0] = (2.,5.99999,6.,6.00001,9.,16.66)[i%6]
        path = rng.normal(size=(33,3)).cumsum(axis=0)
        if i%7==0:
            path[:,:2] = 0.
        elif i%7==1:
            path[:,0] = np.arange(33)*.25
            path[:,1] = 0.
        elif i%7==2:
            path[5:12,:] = path[4]
        elif i%7==3:
            t = np.arange(33)**2*(10./1024.)
            k = rng.choice([-1.,1.])*rng.uniform(.005,.1)
            path[:,0] = np.sin(v[0]*t*k)/k
            path[:,1] = (1.-np.cos(v[0]*t*k))/k
        shifted = path.copy()
        shifted[:,:2] += rng.uniform(-.1,.1,size=(33,2))
        if i%2:
            path,shifted = shifted,path
        yield path,shifted,v


class PairedHeading(unittest.TestCase):
    def test_gradients_match_numpy_for_both_axes_and_mixed_spacing(self):
        for original,other,_ in references(21):
            xy = np.stack((original[:,:2].T,other[:,:2].T))
            ds = np.maximum(.05,np.linalg.norm(np.diff(xy,axis=-1),axis=1))
            s = np.zeros((2,33))
            s[:,1:] = np.cumsum(ds,axis=-1)
            first,second = ph._derivatives(xy,s)
            for source in range(2):
                for axis in range(2):
                    ref = np.gradient(xy[source,axis],s[source])
                    np.testing.assert_array_equal(first[source,axis],ref)
                    np.testing.assert_array_equal(second[source,axis],np.gradient(ref,s[source]))

    def test_no_cross_path_leak_or_mutation_and_edge_padding_matches_reference(self):
        for path,other,v in references(14):
            for array in (path,other,v):
                array.flags.writeable = False
            for w in (5,7,9):
                values = np.stack((path[:,0],other[:,1]))
                got = ph._smooth(values,w)
                for x,y in zip(values,got,strict=True):
                    pad = w//2
                    expected = np.convolve(np.pad(x,(pad,pad),mode='edge'),np.ones(w)/w,mode='same')
                    np.testing.assert_array_equal(y,expected[pad:-pad])
            a,b = ph.pair(path,other,v)
            p,q = ph.pair(other,path,v)
            np.testing.assert_array_equal(a,q)
            np.testing.assert_array_equal(b,p)
            np.testing.assert_array_equal(a,ph.pair(path,-other,v)[0])

    def test_reject_bad_grid_or_nonfinite_values(self):
        x,y,v = next(references(1))
        for args in ((x[:-1],y,v),(x,y[:,:2],v),(x,y,v[1:]),(x*np.nan,y,v),(x,y,v*np.nan)):
            with self.assertRaises(ValueError):
                ph.pair(*args)
        with self.assertRaises(ValueError):
            ph._derivatives(np.zeros((2,2,33)),np.zeros((2,33)))
