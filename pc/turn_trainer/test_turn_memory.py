"""Synthetic checks for causal fusion, common scoring and backward-compatible replay."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

import archive
import experiments
import pipeline
import road_metrics as road
import trajectory
import turn_memory as memory
import turn_models as tm
import turnlab


def signal(left=1.):
    # Internal yaw and handwheel are right-positive.
    t = np.arange(2001)*.01
    curve = np.where(t >= 5., -left, 0.)
    return np.column_stack((t, np.full(len(t), 6.), curve*.20, curve*80., curve))


def row(seed, side=1.):
    rng = np.random.default_rng(seed)
    s = signal(side)
    h = trajectory.history(s, 10.)
    img = rng.integers(0, 255, (200,320,3), dtype=np.uint8)
    x = trajectory.features(img, h)
    return dict(route='day'+str(seed//4),key='turn'+str(seed//2),manual=True,
                side='좌회전' if side>0 else '우회전', images=np.zeros((4,24,48),np.uint8),
                states=np.tile(x[:24],(4,1)), origin=trajectory.baseline(h),
                turn_context=memory.context(s,10.), x=x, y=trajectory.reference(s,10.),
                wheel_deg=np.linspace(70.,-12.,6)*side,comma=np.zeros((6,2)),
                comma_deg=np.ones(6)*30., sec=0.1)


def examples():
    return [row(i,1. if (i//2)%2 else -1.) for i in range(12)]


def nothing(*args):
    pass


class TurnHistory(unittest.TestCase):
    def test_exposure_and_prior_only(self):
        state = signal()
        ref = memory.context(state, 9.999)
        self.assertAlmostEqual(ref[0], 1.)
        self.assertAlmostEqual(ref[1], 5.)
        np.testing.assert_array_equal(ref[2:], [80., 1., 0.])
        state[state[:,0]>=10.,1:] *= -7.
        np.testing.assert_array_equal(memory.context(state,9.999),ref)
        with self.assertRaises(ValueError):
            memory.context(state,24.)

    def test_restart_at_gap_and_reversal(self):
        a = signal()
        subset = a[(a[:,0]<=8.)|(a[:,0]>=8.2)]
        self.assertLessEqual(memory.context(subset,10.)[1],2.)
        a[a[:,0]<9.,2:]*=-1
        ref = memory.context(a,10.)
        self.assertLess(ref[1],1.2)
        self.assertGreater(ref[0],0.)
        self.assertEqual(ref[2],80.)
        self.assertTrue(np.all(ref[3:] == 1))

    def test_limited_history_and_crossing_a_file_boundary(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        st = signal()
        earlier = []
        for ts,v,yaw,wheel,light in st[st[:,0]<9.]:
            c = SimpleNamespace(canValid=True,canTimeout=False,aeb=False,faultTemporary=False,
                                faultPermanent=False,gear=2,vEgo=v,yawRate=-yaw,
                                steeringAngleDeg=-wheel,left=light<0,right=light>0)
            earlier.append(('carState',SimpleNamespace(logMonoTime=round(ts*1e9),carState=c)))
        with patch.object(archive,'events',return_value=earlier):
            together = archive.prefix_motion(st[st[:,0]>=9.], SimpleNamespace(log=None),9.5,nothing)
        np.testing.assert_allclose(memory.context(together,10.),memory.context(st,10.))
        self.assertLessEqual(memory.context(st,20.)[1],memory.LOOKBACK+.11)

    def test_opposite_threshold_and_neutral_coverage(self):
        actual = np.tile([10.,-10.,-20.,90.,1.,0.],(2,1))
        guess = np.tile([-10.,10.,9.,20.,18.,-40.],(2,1))
        counts = road.directions(actual,guess,np.array([True,False]))
        self.assertEqual(counts['opposite'],[1,1,0,0,0,0])
        self.assertEqual(counts['weak'],[0,0,1,0,0,0])
        self.assertEqual(counts['opposite_any'],[1,1,1,0,0,0])
        self.assertEqual(counts['spurious'],[0,0,0,0,1,1])
        np.testing.assert_array_equal(sum(np.array(counts[k]) for k in ('same','weak','opposite')),
                                      counts['measured'])
        guess[0,2]=np.nan
        with self.assertRaises(ValueError):
            road.directions(actual,guess,np.ones(2,dtype=bool))

    def test_search_cannot_hide_errors_in_neutral_or_opposite_predictions(self):
        base={k:dict(turns=3,errors_m=[1.,2.,3.],same=[2,2,2],
                     opposite=[1,1,1],opposite_any=[2,2,2]) for k in ('left','right','all')}
        test=copy.deepcopy(base)
        test['all']['errors_m'][-1]=2.
        self.assertTrue(experiments.improves(base,test))
        for k,change in [('opposite',1),('same',-1),('opposite_any',1)]:
            case=copy.deepcopy(test)
            case['right'][k][-1]+=change
            self.assertFalse(experiments.improves(base,case))


class MemoryFusion(unittest.TestCase):
    def test_bounded_bank_preserves_total_mass(self):
        n=memory.LIMIT+337
        rng=np.random.default_rng(77)
        mass=rng.uniform(.1,3.,n)
        mass/=mass.sum()
        tables={k:rng.normal(size=(n,v)) for k,v in memory.SHAPES.items() if k!='mass'}
        tiny,weight=memory._compress(tables,mass)
        self.assertEqual(len(weight),memory.LIMIT)
        self.assertAlmostEqual(sum(weight),1.)
        for k,v in tables.items():
            np.testing.assert_allclose(weight@tiny[k],mass@v,atol=1.e-6)

    def test_large_fits_preserve_opposite_unwind_trends_at_identical_heading(self):
        n=memory.LIMIT*2
        tables={k:np.zeros((n,v)) for k,v in memory.SHAPES.items() if k!='mass'}
        trend=np.tile([-1.,1.],n//2)
        tables['key'][:,3]=trend
        tables['angle'][:,5]=50.*trend
        mass=np.where(trend>0.,1.5,.5)/n
        tiny,weight=memory._compress(tables,mass)
        np.testing.assert_allclose(tiny['angle'][:,5],[-50.,50.])
        np.testing.assert_allclose(weight,[.25,.75])

    def test_exact_mirror_and_real_opposite_sign_is_possible(self):
        base=row(3,1.)
        train=tm.pack([base])
        f=tm.inputs(train,slice(None))
        bank=memory.train(f,train['y'],train['wheel_deg'],np.ones(1))
        mirror={'x':trajectory.mirror(f['x']),'origin':f['origin']*[1,-1],
                'turn_context':f['turn_context'][:,[0,1,2,4,3]]*[-1,1,-1,1,1]}
        path,a=memory.predict(bank,f,f['origin'],np.full((1,6),20.))
        other,z=memory.predict(bank,mirror,mirror['origin'],np.full((1,6),-20.))
        np.testing.assert_allclose(path*[1,-1],other)
        np.testing.assert_allclose(a,-z)
        self.assertLess(a[0,-1],-10.)
        self.assertGreater(a[0,0],0.)

    def test_no_lamp_or_image_alone_transfers_full_steering(self):
        pack=tm.pack(examples())
        train=tm.inputs(pack,slice(None))
        bank=memory.train(train,pack['y'],pack['wheel_deg'],tm._weights(pack['id']))
        for lamp in (0,1,-1):
            history=np.tile([8.,0.,0.,lamp],(3,1))
            x=trajectory.features(np.zeros((200,320,3),np.uint8),history)
            f=dict(x=x[None,:],origin=trajectory.baseline(history)[None,:],
                   turn_context=np.zeros((1,memory.CONTEXT)))
            path,angle=memory.predict(bank,f,f['origin'],np.full((1,6),95.))
            self.assertEqual(np.abs(angle).max(),0.)
            self.assertEqual(np.abs(path[:,:,1]).max(),0.)

    def test_same_drive_truth_and_comma_are_never_inputs(self):
        first=examples()
        second=copy.deepcopy(first)
        for a in second[:4]:
            a['sec']=9.
            a['wheel_deg']*=3
            a['y']*=4
            a['comma']+=7
            a['comma_deg']-=20
        for group in (first,second):
            nets,summary=pipeline.fit(group,nothing,nothing)
            self.assertIn('memory',nets[tm.FUSION])
            self.assertIn('legacy',summary['full']['direction'])
            self.assertEqual(summary['full']['direction']['fusion']['measured'][-1],len(first))
        for a,b in zip(first[:4],second[:4]):
            np.testing.assert_allclose(a['fusion'],b['fusion'])
            np.testing.assert_allclose(a['wheel_predictions']['fusion'],b['wheel_predictions']['fusion'])

    def test_legacy_replay_and_invalid_tables(self):
        samples=examples()
        nets,summary=pipeline.fit(samples,nothing,nothing)
        features=tm.inputs(tm.pack(samples),slice(None))
        model=nets[tm.FUSION]
        self.assertTrue({'comma','y','wheel_deg','id','sec','route'}.isdisjoint(features))
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)/'20261227'
            folder.mkdir()
            file=folder/'fusion.npz'
            tm.save(tm.FUSION,file,model)
            restored=tm.load(tm.FUSION,file)
            for a,b in zip(tm.predict(tm.FUSION,model,features),tm.predict(tm.FUSION,restored,features)):
                np.testing.assert_allclose(a,b)
            f=dict(features)
            del f['turn_context']
            with self.assertRaises(ValueError):
                tm.predict(tm.FUSION,model,f)
            legacy=dict(model)
            del legacy['memory']
            tm.save(tm.FUSION,file,legacy)
            for a,b in zip(tm.predict(tm.FUSION,model,features,legacy=True),
                           tm.predict(tm.FUSION,tm.load(tm.FUSION,file),f)):
                np.testing.assert_allclose(a,b)
            (folder/'summary.json').write_text('{"version":"1.7.0"}')
            for name in ('결과.html','turn_model.npz','cnn_gru.npz','vehicle_mlp.npz'):
                (folder/name).touch()
            self.assertEqual(turnlab.latest(folder.parent)[0],folder)
            for key in ('angle','key','mass'):
                bad=copy.deepcopy(model)
                bad['memory'][key][0,0]=np.nan
                tm.save(tm.FUSION,file,bad)
                with self.assertRaises(ValueError):
                    tm.load(tm.FUSION,file)

    def test_unverified_assisted_rows_never_enter_memory(self):
        rows=examples()
        rows[1]['manual']=False
        nets,summary=pipeline.fit(rows,nothing,nothing)
        self.assertNotIn('memory',nets[tm.FUSION])
        self.assertNotIn('direction',summary['full'])


if __name__=='__main__':
    unittest.main()
