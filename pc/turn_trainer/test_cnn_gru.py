"""Gradient, causality, paired evaluation and model portability tests."""
import tempfile
from pathlib import Path
import unittest

import numpy as np

import archive
import cnn_gru as seq
import pipeline
import trajectory


class SequenceTest(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(199)

    def test_gradients_all_trainable_layers(self):
        pixels=self.rng.standard_normal((2,4,24,48))
        signals=self.rng.standard_normal((2,4,24))
        model={k:v.astype(float) for k,v in seq._init(self.rng).items()}
        pred,cache=seq._forward(pixels,signals,model)
        d=self.rng.normal(size=pred.shape)
        gradients=seq._backward(model,cache,d)
        self.assertEqual(set(gradients),set(model))
        for key,g in gradients.items():
            direction=self.rng.standard_normal(g.shape)
            def dot(sign):
                perturbed={**model,key:model[key]+sign*1.e-6*direction}
                return np.sum(seq._forward(pixels,signals,perturbed)[0]*d)
            numeric=(dot(1)-dot(-1))/2.e-6
            self.assertGreater(np.linalg.norm(g),0)
            self.assertAlmostEqual(float(numeric),float((direction*g).sum()),places=6,msg=key)

    def test_no_future_or_crossing_windows(self):
        def sample(i):
            return dict(sec=i*.2,key='turn',route='r',x=np.full(408,i),gray=np.full((24,48),i))
        rows=[sample(i) for i in range(5)]
        a,b=list(seq.windows(rows))
        self.assertEqual(a['sec'],rows[3]['sec'])
        np.testing.assert_array_equal(a['states'][:,0],[0,1,2,3])
        np.testing.assert_array_equal(b['images'][:,0,0],[1,2,3,4])
        for key,value in [('sec',.15),('sec',.65),('key','other'),('route','other')]:
            with self.subTest(key=key):
                wrong=[*rows[:2],dict(rows[2],**{key:value}),*rows[3:]]
                self.assertEqual(list(seq.windows(wrong)),[])

    def test_learning_order_and_reload(self):
        # Left and right halves are identical. Motion labels depend only on early visual input.
        rng=self.rng
        imgs=np.full((12,4,24,48),95,np.uint8)
        imgs[:6,0,:12]=210
        imgs[6:,1,:12]=210
        h=np.zeros((12,4,24),np.float32)
        org=np.zeros((12,6,2))
        y=org.copy()
        y[:6,:,0]=1.
        y[6:,:,0]=-1.
        net=seq.train(imgs,h,org,y,np.arange(12))
        out=seq.run_net(net,imgs,h,org)
        self.assertLess(np.abs(out-y).mean(),.1)
        self.assertGreater(float(abs(out[0]-out[-1]).max()),1.2)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'model.npz'
            seq.save(p,net)
            saved=seq.load(p)
            np.testing.assert_allclose(seq.run_net(saved,imgs,h,org),out)
            frames=rng.integers(0,255,(4,200,320,3),dtype=np.uint8)
            hist=rng.random((4,3,4))
            states=np.stack([trajectory.features(f,a)[:24] for f,a in zip(frames,hist)])
            pixels=np.stack([seq.image(f) for f in frames])
            expected=seq.run_net(net,pixels[None],states[None],trajectory.baseline(hist[-1])[None])
            np.testing.assert_allclose(seq.predict(saved,frames,hist,[0,.2,.4,.6]),expected[0])
            with self.assertRaises(ValueError):
                seq.predict(saved,frames,hist,[0,.2,.15,.7])
            seq.save(p,dict(net,sd=np.zeros(24)))
            with self.assertRaises(ValueError):
                seq.load(p)

    def test_cancellation(self):
        def stop():
            raise archive.Stop()
        with self.assertRaises(archive.Stop):
            seq.train(np.zeros((1,4,24,48)),np.zeros((1,4,24)),np.zeros((1,6,2)),
                      np.zeros((1,6,2)),np.array(['r']),stop)

    def test_comma_missing_does_not_shrink_model_comparison(self):
        rows=[]
        for i in (0,1):
            for j in range(3):
                rows.append(dict(key=str(i),route=str(i),x=np.zeros(408,np.float32),
                                 origin=np.zeros((6,2)),y=np.full((6,2),float(i)),
                                 images=np.zeros((4,24,48),np.uint8),states=np.zeros((4,24),np.float32),
                                 side=['좌회전','우회전'][i],
                                 comma=np.full((6,2),np.nan if j==2 else 0.)))
        _,s=pipeline.fit(rows,lambda:None,lambda *args:None)
        self.assertEqual((s['full']['samples'],s['comparison']['samples']),(6,4))
        self.assertIsNone(s['full']['comma'])
        self.assertEqual(s['by_side']['좌회전']['turns'],1)
        self.assertEqual(s['by_side']['우회전']['samples'],3)
        self.assertNotEqual(rows[0]['fold'],rows[-1]['fold'])
        for k in ('pred','seq'):
            # The left-out route is predicted from the other route, including mirror augmentation.
            self.assertAlmostEqual(float(rows[0][k][0,0]),1.,places=4)
            self.assertAlmostEqual(float(rows[-1][k][0,0]),0.,places=4)


if __name__=='__main__':
    unittest.main()
