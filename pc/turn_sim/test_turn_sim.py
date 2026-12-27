"""Portable test suite. No GPU, camera, network, trained weights or full openpilot checkout required."""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import sim_models as models
import sim_world as world
import simulation
import live_view
import turn_feedback as feedback
import turn_path
import training_views


class TwoModels(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        store = self.home/'자동수집'
        self.folder = store/'학습결과/20261227-191956-263489'
        ai = self.folder/'AI분석'
        ai.mkdir(parents=True)
        self.write(store/'학습상태.json',dict(result=self.folder.name))
        self.write(self.home/'자동수집.json',dict(store=str(store)))
        reco = dict(sha256=hashlib.sha256(b'example').hexdigest(),bytes=7)
        self.meta = dict(version='1.9.0',automatic=True,assist=0,turns=2,samples=90,
                         models={'결합':dict(reco,file='fusion.npz')})
        self.write(self.folder/'summary.json',self.meta)
        self.write(ai/'analysis.json',dict(automatic=True,turns=2,candidate='결합',source_version='1.9.0',
                                          status='기존 모델 유지',weights={'결합':dict(reco,file='fusion_candidate.npz')}))
        (ai/'fusion_candidate.npz').write_bytes(b'example')

    @staticmethod
    def write(path,data):
        path.write_text(json.dumps(data),encoding='utf8')

    def test_select_exactly_one_and_check_hash(self):
        self.assertEqual(models.latest(self.home),self.folder)
        opts = models.choices(self.folder)
        self.assertEqual([o.key for o in opts],['candidate','base'])
        with patch.object(models.tm,'load',return_value={}) as load:
            models.Learned(opts[0])
            load.assert_called_once()
            self.assertEqual(load.call_args.args[1].getvalue(),b'example')
            opts[0].file.write_bytes(b'tainted')
            with self.assertRaisesRegex(ValueError,'해시'):
                opts[0].load()
            self.assertEqual(load.call_count,1)

    def test_no_unapproved_folders(self):
        self.write(self.folder/'summary.json',dict(self.meta,automatic=False))
        with self.assertRaises(ValueError):
            models.choices(self.folder)
        self.write(self.home/'자동수집/학습상태.json',dict(result='../other'))
        with self.assertRaises(ValueError):
            models.latest(self.home)

    def test_no_promoting_a_candidate_from_another_version(self):
        self.write(self.folder/'summary.json',dict(self.meta,version='2.0'))
        self.assertEqual([c.key for c in models.choices(self.folder)],['base'])

    def test_vision_history_without_future_or_stale_road(self):
        with patch.object(models.Choice,'load',return_value={}):
            model = models.Learned(models.choices(self.folder)[0])
        image = np.zeros((400,640,3),np.uint8)
        seen = []
        def fake(_,net,f):
            seen.append(f)
            return f['origin'],None
        with patch.object(models.tm,'predict',side_effect=fake):
            for i in range(12):
                model.run(i,image,5.,.2,70.,1,(i*.01,0.,1.,1))
        self.assertEqual(len(seen),2)
        np.testing.assert_allclose(seen[0]['x'][0,8:12],[5.,-.2,-70.,-1.])
        self.assertAlmostEqual(seen[0]['scene'][0,3],.09)
        self.assertAlmostEqual(seen[0]['scene'][0,7],.05)
        model.reset()
        self.assertEqual(len(model.motion),0)
        self.assertIsNone(model.last_geometry)

    def test_project_and_pack(self):
        for wide in (False,True):
            p = models.Projection(640,400,wide)
            rgb = np.zeros((400,640,3),np.uint8)
            rgb[:,:,0] = 255
            packed = p.pack(rgb)
            self.assertEqual(packed.shape,(6,128,256))
            # Carrot sim/lib/camerad.py shifts chroma coefficients by 8, luma by 7.
            np.testing.assert_equal(packed[:,0,0],[82,82,82,82,109,184])

    def test_comma_temporal_queues(self):
        class Cam:
            def pack(self,image):
                return np.full((6,128,256),image,np.uint8)
        seen = []
        class Session:
            def run(self,out,inputs):
                seen.append((inputs['img'][0,::6,0,0].tolist(),
                             float(inputs['features_buffer'][0,-1,0]),
                             inputs['desire_pulse'][0].sum(0).tolist()))
                out = np.zeros((1,2576))
                out[:,1064:1576] = len(seen)
                return [out]
        c = models.Comma.__new__(models.Comma)
        c.session,c.cameras = Session(),[Cam(),Cam()]
        c.reset()
        for i in range(9):
            c.run(i+1,i+2,1)
        self.assertEqual(seen[-1][:2],([5,9],5.))
        self.assertEqual(seen[-1][2],[0,1,0,0,0,0,0,0])
        c.reset()
        c.run(44,45,-1)
        self.assertEqual(seen[-1],([0,44],0.,[0,0,1,0,0,0,0,0]))

    def test_path_uses_clock_not_linear_indices(self):
        raw=np.zeros(2576)
        plan=raw[1576:2071].reshape(33,15)
        plan[:,0]=models.T*4+2.
        plan[:,1]=-models.T
        pred,_ = models.decode(raw)
        np.testing.assert_allclose(pred[-1],[12,-3])
        raw[-1]=np.nan
        with self.assertRaises(ValueError):
            models.decode(raw)


class Geometry(unittest.TestCase):
    def test_independent_raw_target_reconstruction(self):
        path = np.tile([5.,.75],(6,1))
        target = world.follow(path)
        row = dict(active=True,feedback=None,hd=-1.2,xy=[19.,8.],
                   learned=world.world_xy([19.,8.],-1.2,path).round(4).tolist(),target=round(target,3))
        case = dict(rows=[row])
        simulation.verify_unassisted(case,'learned')
        simulation.verify_unassisted(case,'before')
        row['target']+=.1
        with self.assertRaises(ValueError):
            simulation.verify_unassisted(case,'learned')
        row.update(feedback={'delta':0.},target=target)
        with self.assertRaises(ValueError):
            simulation.verify_unassisted(case,'learned')

    def test_no_test_geometry_in_generation(self):
        self.assertNotIn(10.,training_views.CORNERS)
        self.assertTrue(set(training_views.SPEEDS).isdisjoint({12,15,18,20,24}))
        with self.assertRaises(ValueError):
            training_views.render(10.,1,0,None,None)

    def test_left_right_and_rate_limits(self):
        left = np.tile([5.,-1.],(6,1))
        right = left*[1,-1]
        self.assertGreater(world.follow(left),0)
        self.assertAlmostEqual(world.follow(left),-world.follow(right))
        self.assertIsNone(world.follow(np.zeros((6,2))))
        np.testing.assert_allclose(world.world_xy([0.,0.],0.,left)[0],[5.,1.])
        np.testing.assert_allclose(world.world_xy([0.,0.],np.pi/2,right)[0],[1.,5.])
        self.assertAlmostEqual(world.actuator(14.,0.),1.4)
        self.assertAlmostEqual(world.actuator(-40.,-32.),-32.)

    def test_evaluation_uses_common_future(self):
        rows = [dict(xy=[float(i),0],s=i) for i in range(63)]
        for i in range(3):
            target = np.array([[i+10*j,0.] for j in range(1,7)])
            rows[i].update(comma=target,learned=target+[0.,2.])
        rows[1]['learned']=None
        self.assertEqual(simulation.measure(rows,2),
                         dict(count=2,error=[[0.,0.,0.],[2.,2.,2.]]))
        self.assertNotIn('errors',rows[1])


def camera(half_fov,offset,near,far):
    # Synthetic yellow median with an arbitrary break. No MetaDrive map is present.
    focal = 320/math.tan(math.radians(half_fov))
    im = np.zeros((400,640,3),dtype=np.uint8)
    for row in range(200,400):
        dist = 1.75*focal/(row-199.5+focal*math.tan(math.radians(.5)))
        col = round(320-offset*focal/dist)
        if (dist<=near or dist>=far) and 1<col<639:
            im[row,col-1:col+2] = [220,187,44]
    return im


class VisualFeedback(unittest.TestCase):
    def test_two_different_intersections_from_pixels_only(self):
        for sign,offset,gap in [(1,1.9,24.),(-1,4.7,34.)]:
            control = feedback.TurnFeedback(sign)
            for step in range(20):
                near = 11.-step*.25
                cams = [camera(f,offset,near,near+gap) for f in (20,60)]
                control.update([5,0],0,*cams)
            entry,radius = control.fit
            self.assertAlmostEqual(entry,11.,delta=.35)
            self.assertAlmostEqual(radius,gap/2+sign*offset,delta=.6)
            self.assertAlmostEqual(control.xy[0],4.75)
            # On a straight, keep small nonzero learned steering, constrain gross error.
            self.assertEqual(control.command(.5,0,5)[0],.5)
            self.assertLess(control.command(20,0,5)[0],5)
            self.assertEqual(control.command(None,0,5),(None,None))
            for _ in range(36):
                control.update([5,0],0,*[np.zeros_like(c) for c in cams])
            angle,trace = control.command(-12*sign,0,5)
            self.assertGreater(sign*angle,0)
            self.assertAlmostEqual(angle,trace['raw']+trace['delta'],places=3)
            self.assertGreaterEqual(trace['samples'],8)

    def test_inconsistent_or_missing_markings_keep_original(self):
        control = feedback.TurnFeedback(1)
        road,wide = camera(20,1.75,9,37),camera(60,1.75,9,37)
        for _ in range(20):
            control.update([4.,0],0,road,camera(60,5.25,9,37))
            control.update([4.,0],0,road,np.zeros_like(wide))
        for _ in range(7):
            control.update([4.,0],0,road,wide)
        self.assertIsNone(control.fit)
        self.assertEqual(control.command(13.,0,5),(13.,None))
        control.update([float('nan'),0],0,road,wide)
        self.assertFalse(control.samples)

    def test_live_frames_do_not_use_future_and_hold_stopped_run(self):
        def row(t):
            return dict(xy=[t,0.],hd=.1,learned=[[t+1,0]],wheel=1,kph=10,dev=.1,t=t,feedback=None)
        route = type('Road',(),dict(center=np.array([[0.,0.],[1.,0.]])))()
        prior = {'learned':dict(rows=[row(i) for i in range(3)],photos=['a','b','c'])}
        for tick,expected,ended in [(1,'b',False),(3,'c',True)]:
            frame = live_view.frame_pair(1,'tracked',tick,[row(i) for i in range(tick+1)],
                                         ['d']*(tick+1),route,prior)
            a,b = frame['panels']
            self.assertEqual((a['photo'],a['still'],b['photo']),(expected,ended,'d'))
            self.assertEqual(a['trail'][-1][0],min(2,tick))


class TrainedPath(unittest.TestCase):
    def test_calibration_and_output_shape(self):
        rng=np.random.default_rng(23)
        params=dict(whiten=np.eye(27),loc=np.zeros(27),mix=np.array([-2.,1.]))
        x=rng.normal(size=(3,408))
        p=turn_path.probability(params,x)
        self.assertTrue(np.all((p>=0)&(p<=1)))
        sample=dict(x=x)
        prior=np.zeros((3,6,2))
        predicted=np.ones_like(prior)
        with patch.object(turn_path,'direct',return_value=predicted):
            np.testing.assert_allclose(turn_path.forward(params,{},sample,prior),p[:,None,None]*predicted)
        with self.assertRaises(ValueError):
            turn_path.validate(params,dict(visual=dict(b1=np.zeros(4)),vehicle=dict(b1=np.zeros(4))))

    def test_only_identical_parent_and_result_can_supply_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'학습결과/20261227-123456-123456'
            folder.mkdir(parents=True)
            summary=dict(automatic=True,assist=0,version='1.10.0',samples=99,turns=3,
                         models={'결합':dict(file='fusion.npz',bytes=123,sha256='a'*64)})
            (folder/'summary.json').write_text(json.dumps(summary),encoding='utf8')
            parent=models.choices(folder)[0]
            path=models.path_store(parent)
            path.mkdir(parents=True)
            rec=dict(parent_sha256=parent.digest,result=folder.name,sha256='b'*64,bytes=11,format=4,views=9000)
            (path/'current.json').write_text(json.dumps(rec),encoding='utf8')
            self.assertEqual([c.key for c in models.choices(folder)],['path','base'])
            rec['parent_sha256']='c'*64
            (path/'current.json').write_text(json.dumps(rec),encoding='utf8')
            with self.assertRaisesRegex(ValueError,'원본'):
                models.choices(folder)


if __name__ == '__main__':
    unittest.main()
