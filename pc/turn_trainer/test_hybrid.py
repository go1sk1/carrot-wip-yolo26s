"""PC-only regression tests. No user recordings, network or vehicle."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import hybrid_fit as fit
import hybrid_study as study
import pipeline
import turn_memory
import turn_review as review
import turn_scene
from test_turn_scene import road,sample_context


def example(sign=1.,fold=1,tag=1):
    # CAN descriptors use right positive. All wheel targets use left positive.
    x = np.zeros(408)
    x[:12] = np.array([[5.,-.09*sign,-20.*sign,-sign],[5.,-.12*sign,-30.*sign,-sign],
                       [5.,-.16*sign,-45.*sign,-sign]]).ravel()
    cells = np.linspace(-1.,1.,128).reshape(8,16)
    x[24:152] = (cells if sign>0 else cells[:,::-1]).ravel()
    scene = sample_context()
    scene[3:5] *= sign
    path = np.column_stack((np.arange(1,7)*2.5,-sign*np.arange(1,7)**2*.15))
    truth = sign*np.array([75.,99.,130.,115.,52.,-11.])
    base = sign*np.array([40.,45.,60.,70.,54.,30.])
    independent = sign*np.array([72.,95.,119.,103.,55.,36.])
    stamp = 1_000_000_000+tag
    return dict(x=x,turn_context=np.array([.1*sign,.7,45.*sign,float(sign>0),float(sign<0)]),
                scene=scene,comma=path,comma_deg=base,origin=path.copy(),recent_peak=45.,
                wheel_deg=truth,wheel_predictions={'fusion':independent},stamp_ns=stamp,
                model_ns=stamp-4_000_000,published_ns=stamp+34_000_000,
                key='turn'+str(fold),route='drive'+str(fold),hybrid=True,manual=True,fold=fold,
                sec=-.2,frame=tag,kph=18.,phase='main')


def batch(rows):
    return {k:np.stack([r[k] for r in rows]) for k in study.INPUTS}


def decision(r,other=None):
    v = r['wheel_predictions']['fusion']
    return study._decision(r,v,v if other is None else other)


class TimingAndGuards(unittest.TestCase):
    def test_recent_peak_keeps_crossing_but_not_future_or_stale_input(self):
        stamps = np.arange(0.,5.1,.01)
        series = np.zeros((len(stamps),5))
        series[:,0]=stamps
        series[:,3]=2.
        series[20,3]=240.
        series[200,3]=-80.
        series[401,3]=120.
        self.assertEqual(fit.recent_peak(series,4.),80.)
        self.assertEqual(fit.recent_peak(np.delete(series,np.s_[250:270],axis=0),4.),2.)
        self.assertEqual(fit.recent_peak(series,9.),0.)

    def test_before_after_forecast_publication(self):
        history = turn_scene.Readings()
        m = road()
        event = SimpleNamespace(logMonoTime=1_006_000_000,modelV2=m)
        history.observe_model(event)
        def read(stamp=980_000_000,main=2,extra=7):
            return history.publication(extra,stamp,main,m.timestampEof)
        self.assertEqual(read(),event.logMonoTime)
        self.assertEqual(read(949_000_000),0)
        self.assertEqual(read(main=1),0)
        self.assertEqual(read(extra=6),0)
        history.observe_model(event)
        self.assertEqual(read(),0)

    def test_missing_or_late_is_not_a_pair(self):
        r = example()
        self.assertTrue(study.eligible(r))
        for change in [dict(hybrid=False),dict(manual=False),dict(published_ns=None),
                       dict(published_ns=r['stamp_ns']-1),dict(published_ns=r['stamp_ns']+200_000_001),
                       dict(model_ns=r['stamp_ns']+20_000_001),dict(model_ns=0),
                       dict(comma_deg=np.full(6,np.nan)),dict(comma=np.full((6,2),np.nan))]:
            self.assertFalse(study.eligible(dict(r,**change)))
        for change in [dict(hybrid=False),dict(manual=False),dict(fold=0),dict(scene=np.zeros(8))]:
            self.assertEqual(decision(dict(r,**change))['status'],review.UNKNOWN)

    def test_requires_both_signs_and_both_horizons(self):
        for sign in (-1.,1.):
            r = example(sign)
            base = r['comma_deg']
            d = decision(r)
            self.assertEqual(d['status'],review.CANDIDATE)
            np.testing.assert_allclose(d['addition'],sign*np.array([16.,20.]))
            smaller = base + sign*15.
            np.testing.assert_allclose(decision(r,smaller)['addition'],[sign*7.5]*2)
            for candidate in (-smaller,base+sign*9.99,base+sign*np.array([12.,9.,9.,9.,9.,9.])):
                self.assertNotIn('addition',decision(r,candidate))
            # No addition if the independent estimate disagrees either.
            self.assertNotIn('addition',decision(dict(r,wheel_predictions={'fusion':-smaller}),smaller))
            r['x'][8]=50.01/3.6
            self.assertNotIn('addition',decision(r))

    def test_release_including_slowdown(self):
        for sign in (-1.,1.):
            r=example(sign)
            for k,target in [('x',-46.),('x',-40.),('turn_context',65.)]:
                changed = r[k].copy()
                changed[6 if k=='x' else 2] = sign*target
                self.assertEqual(decision(dict(r,**{k:changed}))['status'],review.KEEP)
            r['comma_deg'][1] = sign*30.
            self.assertEqual(decision(r)['status'],review.KEEP)
            self.assertNotIn('addition',decision(example(sign),sign*np.array([80.,67.]*3)))

    def test_posthoc_truth_changes_score_only(self):
        r=example()
        independent=r['wheel_predictions']['fusion'][None]
        original=r['comma_deg'].copy()
        result=study._evaluate([r],independent,independent)['main']
        self.assertEqual((result['changed'],result['confirmed'],result['improved']),(1,1,1))
        np.testing.assert_array_equal(r['values']['added'][2:],original[2:])
        d = r['decision']
        r['wheel_deg'] = -r['wheel_deg']
        score = study._evaluate([r],independent,independent)['main']
        self.assertEqual(r['decision'],d)
        self.assertEqual((score['changed'],score['confirmed'],score['worse']),(1,0,1))
        np.testing.assert_array_equal(original,r['comma_deg'])

    def test_route_split_and_no_duplicates(self):
        first,second=example(),example(-1.,2)
        extra=dict(example(tag=7),phase='before',fold=0)
        selected=study._select([first,second],[first,extra,dict(extra,route='unknown')])
        self.assertEqual([s['fold'] for s in selected],[1,2,1])
        with self.assertRaises(ValueError):
            study._select([first,dict(second,route=first['route'])],[])
        result=study.run(None,{'folds':0},[first],[],{},lambda:None)
        self.assertFalse(result['ready'] or result['control'])
        result=study.run(None,{'folds':2,'steering_truth':True},[first,dict(second,hybrid=False)],
                         [],{1:True},lambda:None)
        self.assertFalse(result['ready'])

    def test_margins_require_full_manual_window(self):
        # A nonzero assist immediately before the label invalidates the anchor.
        times=np.arange(0.,6.,.01)
        cc=np.column_stack((times,np.zeros((len(times),2))))
        commands=cc[:,:2].copy()
        self.assertEqual(pipeline.status(cc,commands,.5,4.),pipeline.OFF)
        commands[399,1]=.01
        self.assertEqual(pipeline.status(cc,commands,.5,4.),pipeline.ASSIST)
        self.assertEqual(pipeline.status(cc[:195],commands,.5,4.),pipeline.MISSING)

class PairedStudy(unittest.TestCase):
    def test_post_turn_fallback_and_constant_direction_input(self):
        r=example()
        r['x'][9:11]=[.02,10.]
        r['turn_context']=np.zeros(5)
        r['recent_peak']=120.
        a=batch([r])
        model=fit.train(a,r['wheel_deg'][None],[1])
        combined=fit.predict(model,a,r['wheel_predictions']['fusion'][None])
        np.testing.assert_allclose(combined[0],r['comma_deg'])
        unrelated=dict(a,recent_peak=np.array([10.]))
        alt=fit.predict(model,unrelated,r['wheel_predictions']['fusion'][None])
        self.assertGreater(np.max(abs(alt-combined)),5.)

    def test_lamp_and_single_edge_do_not_authorize_an_addition(self):
        r=example()
        r['x'][9:11]=0.
        self.assertNotIn('addition',decision(r))
        for source in (2.,4.):
            r=example()
            r['scene'][6]=source
            self.assertEqual(decision(r)['status'],review.UNKNOWN)

    def test_release_is_not_a_new_request_when_predictions_stay_high(self):
        r=example()
        r['turn_context'][2]=90.
        r['side']='좌회전'
        r['x'][2]=-56.
        r['x'][6]=-49.
        pred=r['wheel_predictions']['fusion'][None]
        scores=study._evaluate([r],pred,pred)
        self.assertEqual(scores['release']['n'],1)
        self.assertEqual(scores['release']['changed'],0)
        self.assertEqual(scores['left']['shortage'],1)
        self.assertEqual(sum(scores['left']['withheld'].values()),1)
        self.assertEqual(scores['right']['n'],0)

    def test_mirror_and_future_labels(self):
        rows=[example(),example(-1.,2)]
        inputs=batch(rows)
        independent=np.stack([r['wheel_predictions']['fusion'] for r in rows])
        truth=np.stack([r['wheel_deg'] for r in rows])
        model=fit.train(inputs,truth,[1,2])
        result=fit.predict(model,inputs,independent)
        np.testing.assert_allclose(result[0],-result[1],atol=1.e-6)
        injected=dict(inputs,truth=-truth,sec=[0.,200.],direction=[1,1],wheel_deg=truth+10.,id=[0,0])
        np.testing.assert_array_equal(result,fit.predict(model,injected,independent))
        with self.assertRaises(ValueError):
            fit.predict(model,dict(inputs,comma_deg=np.full((2,6),np.nan)),independent)

    def test_bounded_bank_reload_and_schema(self):
        n=turn_memory.LIMIT+50
        inputs=batch([example()]*n)
        inputs['x'][:,8]=np.linspace(1.,9.,n)
        truth=np.tile(example()['wheel_deg'],(n,1))
        model=fit.train(inputs,truth,np.arange(n)%3)
        self.assertLessEqual(len(model['key']),turn_memory.LIMIT)
        self.assertAlmostEqual(float(model['mass'].sum()),1.,places=5)
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/'local.npz'
            fit.save(p,model)
            copy=fit.load(p)
            for k in model:
                np.testing.assert_array_equal(model[k],copy[k])
            np.savez(p,**model,schema=np.array([99],np.int32))
            with self.assertRaises(ValueError):
                fit.load(p)
        for bad in [dict(model,mass=-model['mass']),dict(model,unknown=np.zeros(1)),
                    dict(model,key=np.zeros((1,2))),dict(model,residual=np.full_like(model['residual'],np.nan))]:
            with self.assertRaises(ValueError):
                fit.validated(bad)

    def test_fold_uses_neither_own_labels_nor_all_data_estimate(self):
        rows=[example(1.,1),example(1.,2)]
        for r in rows:
            r['x'][[2,6,10]]=0.
            r['x'][[1,5,9]]=0.
            r['turn_context'][:3]=0.
        first=rows[0]['wheel_predictions']['fusion']
        def fake(name,net,f):
            self.assertNotIn('comma_deg',f)
            self.assertNotIn('comma',f)
            return None,np.tile(first,(len(f['x']),1))
        with patch.object(study.models,'predict',side_effect=fake),tempfile.TemporaryDirectory() as tmp:
            replay={1:'one',2:'two'}
            def run():
                return study._estimate(Path(tmp),rows,replay,lambda:None)[1]
            initial=run()
            rows[0]['wheel_deg']+=60.
            changed=run()
            np.testing.assert_array_equal(changed[0],initial[0])
            self.assertGreater(abs(changed[1]-initial[1]).max(),10.)
            rows[1]['route']=rows[0]['route']
            with self.assertRaises(ValueError):
                run()

    def test_replay_preserves_original_batch_with_skipped_and_extra_frames(self):
        # Mimic a float32 kernel switch at a batch boundary near zero.
        main=[example(1.,1,i+1) for i in range(4)]
        main[0]['hybrid']=False
        main[2]['hybrid']=False
        extra=dict(example(1.,1,11),phase='exit')
        expected=main[1]['wheel_predictions']['fusion'].copy()
        expected[1]=-.13241081434587443
        calls=[]
        def fake(name,net,features):
            self.assertEqual(set(features),{'x','scene','turn_context','origin'})
            n=len(features['x'])
            calls.append(n)
            a=np.tile(expected,(n,1))
            if n!=len(main):
                a[:,1]-=.000003
            return None,a
        with patch.object(study.models,'predict',side_effect=fake):
            bag=[main[3],extra,main[1]]
            out=study._fold_angles(None,main,bag)
            self.assertEqual(calls,[4,1])
            np.testing.assert_array_equal(out[[0,2]],np.tile(expected,(2,1)))
            self.assertFalse(np.allclose(out[1],expected))
            with self.assertRaises(ValueError):
                study._fold_angles(None,main,[dict(main[1],frame=999)])
            with self.assertRaises(ValueError):
                study._fold_angles(None,main,[dict(main[1],x=main[1]['x']+1.)])
            with self.assertRaises(ValueError):
                study._fold_angles(None,main+[main[0]],bag)

    def test_real_replay_disagreement_still_blocks_publication(self):
        rows=[example(1.,1),example(1.,2)]
        expected=rows[0]['wheel_predictions']['fusion'][None].copy()
        for r in rows:
            r['wheel_predictions']['fusion'][1]=-.13241081434587443
        expected[0,1]=-.1324138403711146
        with patch.object(study.models,'predict',return_value=(None,expected)),tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,'분리 검증값 불일치'):
                study._estimate(Path(tmp),rows,{1:1,2:2},lambda:None,samples=rows)
            self.assertFalse((Path(tmp)/fit.FILE).exists())

    def test_report_and_provisional_output(self):
        one,two=example(),example(1.,2)
        info=dict(folds=2,steering_truth=True,records=[dict(key=r['key'],id=i) for i,r in enumerate([one,two])],
                  version=pipeline.VERSION,when='time')
        expected=one['wheel_predictions']['fusion'][None]
        with patch.object(study.models,'predict',return_value=(None,expected)),tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)
            result=study.run(target,info,[one,two],[],{1:1,2:2},lambda:None)
            self.assertTrue(result['ready'])
            self.assertFalse(result['control'])
            self.assertEqual(result['groups']['main']['n'],2)
            self.assertEqual(result['groups']['early1']['n'],0)
            self.assertNotIn('/*DATA*/',(target/'보정비교.html').read_text(encoding='utf-8'))
            self.assertEqual(len((target/'보정비교.csv').read_text(encoding='utf-8-sig').splitlines()),13)
            self.assertTrue((target/fit.FILE).is_file())


if __name__=='__main__':
    unittest.main()
