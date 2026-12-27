"""Run with python -B -m unittest -v test_turnlab.py. No private samples required."""
import csv
from pathlib import Path
import tempfile
import threading
import unittest
import numpy as np
import archive
import pipeline as p
import trajectory as ai


class TestArchive(unittest.TestCase):
    def test_discover(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for location in ('A','B'):
                a=root/location/'abc--1'
                a.mkdir(parents=True)
                for file in ('rlog.zst','ecamera.hevc'):
                    (a/file).write_bytes(b'x')
            (root/'bad--1').mkdir()
            (root/'bad--1'/'ecamera.hevc').touch()
            notes=[]
            self.assertEqual(len(archive.discover([root,root/'A'],notes,lambda:None)),1)
            self.assertEqual(len(notes),2)

    def test_no_samples_and_cancel(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            marker=base/'이전기록.txt'
            marker.write_text('old')
            with self.assertRaises(ValueError):
                p.run([base],base/'학습결과')
            stop=threading.Event()
            stop.set()
            with self.assertRaises(archive.Stop):
                p.run([base],base/'학습결과',stop=stop)
            self.assertEqual(marker.read_text(),'old')

    def test_discriminants(self):
        s=archive.SCHEMA
        self.assertEqual(s.Event.schema.fields['carState'].proto.discriminantValue,21)
        self.assertEqual(s.Model.schema.fields['frameIdExtra'].proto.slot.offset,7)
        self.assertEqual(s.CarControl.schema.fields['latActive'].proto.slot.offset,2)
        self.assertEqual(s.CarState.schema.fields['yawRate'].proto.slot.offset,9)

    def test_join_across_boundary(self):
        rows=[(i*.1,(.29 if 10<=i<65 else 0),7) for i in range(80)]
        turns=archive.detect("a",rows,[(1,0,4),(2,4,8)])
        self.assertEqual(len(turns),1)
        self.assertEqual(turns[0].segs,[1,2])
        self.assertEqual(turns[0].direction,'좌회전')
        self.assertFalse(turns[0].edge)
        self.assertEqual(archive.detect("a",rows[:30]+rows[40:],[(1,0,8)]),[])

    def test_assist_off_is_strict(self):
        t=np.arange(0,2,.01)
        cc=np.column_stack([t, t*0, t*0])
        out=cc[:,:2].copy()
        self.assertEqual(p.status(cc,out,0,1.99),p.OFF)
        cc[42,1]=1
        self.assertEqual(p.status(cc,out,0,1.99),p.ASSIST)
        cc[42,1]=0
        self.assertEqual(p.status(cc[15:],out,0,1.99),p.MISSING)
        out[5,1]=.5
        self.assertEqual(p.status(cc,out,0,1.99),p.ASSIST)
        self.assertEqual(p.status(cc,[],0,1.99),p.MISSING)

    def test_mismatched_camera(self):
        path=np.array([np.arange(4),np.arange(4)*5,np.zeros(4)])
        m={5:(7,1_000_000_000,path)}
        self.assertTrue(np.isnan(p.recorded({},m,5,1_000_000_000)).all())
        r={7:1_000_000_000}
        self.assertTrue(np.isnan(p.recorded(r,m,5,1_025_000_000)).all())
        self.assertEqual(p.recorded(r,m,5,1_003_000_000)[-1,0],15)


class TestModel(unittest.TestCase):
    def test_kinematics(self):
        t=np.arange(0,5,.01)
        a=np.column_stack([t,t*0+5,t*0,t*0,t*0])
        np.testing.assert_allclose(ai.reference(a,1.),np.column_stack([ai.TIMES*5,ai.TIMES*0]))
        self.assertIsNone(ai.reference(a,3.))
        self.assertIsNone(ai.reference(np.delete(a,range(150,175),0),1.))
        a[:,2]=.2
        self.assertGreater(ai.reference(a,1.)[-1,1],0)

    def test_future_never_in_history(self):
        t=np.arange(0,5,.01)
        a=np.column_stack([t,t*0+4,t*0,t*0,t*0])
        b=a.copy()
        b[t>1,1:]=2
        np.testing.assert_array_equal(ai.history(a,1),ai.history(b,1))
        self.assertNotEqual(ai.reference(a,1)[-1,0],ai.reference(b,1)[-1,0])

    def test_route_partition(self):
        self.assertFalse(p.groups(['x','x','x']))
        a=np.repeat([str(i) for i in range(8)],4)
        groups=p.groups(a)
        np.testing.assert_equal(np.stack(groups).sum(axis=0),np.ones(len(a)))
        for test in groups:
            self.assertFalse(set(a[test]) & set(a[~test]))

    def test_turn_weight(self):
        y=np.zeros((3,6,2))
        v=y.copy()
        v[:, :, 0]=np.array([1,1,5])[:,None]
        values=p.equal_turn_error(y,v,np.array([1,1,2]),np.ones(3,bool))
        self.assertEqual(values,[3.]*6)

    def test_train_reload(self):
        rng=np.random.default_rng(123)
        states=np.array([[5,.08,23,1],[5,.09,24,1],[5,.1,25,1]],float)
        img=rng.integers(0,256,(200,320,3),dtype=np.uint8)
        x=np.stack([ai.features(img,states+i*.01) for i in range(16)])
        np.testing.assert_array_equal(ai.mirror(ai.mirror(x)),x)
        org=np.stack([ai.baseline(states+i*.01) for i in range(16)])
        y=org.copy()
        y[:,:,1]-=2
        net=ai.train(x,org,y,np.repeat([0,1],8))
        self.assertLess(abs(ai.run_net(net,x,org)-y).mean(),.25)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'모델.npz'
            ai.save(path,net)
            saved=ai.load(path)
            np.testing.assert_allclose(ai.predict(saved,img,states),ai.run_net(net,x,org)[0],atol=1e-5)

    def test_examples(self):
        turn=archive.Turn('A',10,15,-90,18,[],False)
        x=np.zeros(408)
        x[10]=140
        row=p.example(turn,[dict(sec=t,x=x) for t in np.arange(0,5,.2)])
        self.assertEqual(row['radius'],15.9)
        self.assertEqual(row['wheel'],[140]*9)
        self.assertIsNone(p.example(turn,[]))


if __name__=='__main__':
    unittest.main()
