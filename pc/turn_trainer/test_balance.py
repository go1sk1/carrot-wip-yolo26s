"""Regression tests for PC-only, loss-balanced v5 continuation."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import balance_fit as fit
import balance_publish as pub
import balance_roads as layout
import balance_scores as scores
import balance_store as store
import balance_targets as bt
import balance_train as job
import balance_views
import course_candidate as research
import course_learning as learning
import course_run as run
import simulation_job
import simulation_link as link
import trajectory as tr
import turn_memory
import turn_models as tm
import turn_motion
import turn_path


def example():
    rng=np.random.default_rng(173)
    n=48
    q=np.arange(n)
    side=np.where(q//8%2,-1,1)
    speed=4.+.4*(q%8)
    gap=np.where(q%8<5,1,np.where(q%8==5,-1,0))
    x=rng.normal(0.,.12,(n,408)).astype(np.float32)
    primary=np.stack([speed,side*.21,side*(70.+q%8),side],axis=1)
    for i in range(3):
        x[:,4*i:4*i+4]=primary
        x[:,4*i+2]-=side*(2-i)*3.
    hand=-side[:,None]*(68.+q[:,None]%8+np.arange(1.,7.))
    def future(factor):
        return np.stack([tr.baseline(np.array([[v,s*.21*a]])) for s,v,a in zip(side,speed,factor)])
    origin=future(np.ones(n))
    y=future(np.ones(n)+.13*np.sin(q))
    comma=future(1.-.62*gap)
    scene=np.zeros((n,8))
    scene[:,5:]=[.35,3.,.05]
    return dict(x=x,turn_context=np.zeros((n,5)),scene=scene,paired=comma,
                origin=origin,id=q//8+1,route=np.repeat(['a','b','c'],16),
                y=y,side=side,wheel_deg=hand,equiv=hand[:,1]+side*gap*20.)


def network(d):
    net=tm.fit_fusion(d,np.arange(len(d['id'])),dict(size=6,steps=4,vision=.01),lambda:None)[tm.FUSION]
    views={k:np.tile(v,(3,)+(1,)*(v.ndim-1)) for k,v in d.items() if k in ('x','turn_context','y')}
    direct=turn_path._fit(net,d,views,lambda:None,lambda f:None,1)
    net['path']=dict(direct,loc=np.zeros(27,np.float32),whiten=np.eye(27,dtype=np.float32),
                     mix=np.array([-1.,0.],np.float32))
    net['motion']=turn_motion.fit(d,d['origin'])
    return net


class Banks(unittest.TestCase):
    def test_distinct_roads_and_reserved_radii(self):
        train=layout.roads()
        self.assertEqual(train[:120],tuple(run.courses('train')))
        self.assertEqual(len(train),1200)
        self.assertEqual(len({(c.radius,c.angle,c.shape,c.sign) for c in train}),1200)
        self.assertEqual(sum(run.scan_time(c)-40 for c in train),319619)
        self.assertEqual(len(layout.roads('dev')),48)
        self.assertEqual(len(layout.roads('hold')),144)
        for sign in (-1,1):
            side=[c for c in train if c.sign==sign]
            self.assertEqual(len(side),600)
            self.assertEqual([sum(c.shape==i for c in side) for i in range(6)],[100]*6)
            self.assertEqual((min(c.kph for c in side),max(c.kph for c in side)),(8,60 if sign>0 else 40))
        for reserve in (layout.roads('dev'),layout.roads('hold'),run.courses('test'),
                        run.courses('tune'),run.courses('stress')):
            self.assertFalse({c.radius for c in train}&{c.radius for c in reserve})
        self.assertEqual(len({c.name for key in layout.BANKS for c in layout.roads(key)}),1392)

    def test_mirrored_under_and_over(self):
        d=example()
        lab=bt.labels(d)
        np.testing.assert_array_equal(lab['steering'],np.tile([1]*5+[-1,0,0],6))
        np.testing.assert_array_equal(lab['path'].reshape(-1,8)[:,:6],np.tile([1]*5+[-1],(6,1)))
        d['paired'][0]=np.nan
        d['equiv'][1]=np.nan
        lab=bt.labels(d)
        self.assertEqual(lab['steering'][0],bt.MISSING)
        self.assertEqual(lab['path'][0],bt.MISSING)
        self.assertEqual(lab['steering'][1],bt.MISSING)
        self.assertEqual(lab['path'][1],bt.UNDER)

    def test_compound_reversal_direction_and_return(self):
        d=example()
        d['wheel_deg'][0,1]=45.
        d['wheel_deg'][1,1]=0.
        label=bt.labels(d)
        self.assertEqual(label['side'][0],-1)
        self.assertEqual(label['side'][1],d['side'][1])
        np.testing.assert_equal(bt.classify(np.array([10.,-10.,11.,-11.,np.nan]),10.),[0,0,1,-1,2])

    def test_same_distance_as_observer(self):
        d=example()
        distance=bt.station(d['x'])
        values=bt.offset(d['paired'],d['y'],distance,d['side'])
        for i,v in enumerate(values):
            one=scores.observer.offset(d['paired'][i],d['y'][i],distance[i],int(d['side'][i]))
            self.assertAlmostEqual(one,v,places=10)
        d['paired'][:,2]=d['paired'][:,1]
        self.assertTrue(np.isnan(bt.offset(d['paired'],d['y'],distance,d['side'])).all())

    def test_marginals_survive_outliers(self):
        ids=np.arange(100)//10
        t={'steering':np.repeat([1,-1,0,2],[64,16,10,10]),
           'path':np.tile([1,1,1,1,1,-1,-1,-1,0,2],10)}
        weighted=bt.Weights(ids,t)
        for w in (weighted.mass,weighted.robust(np.geomspace(.01,1.,len(ids)))):
            self.assertAlmostEqual(w.sum(),1.,places=9)
            for field in t.values():
                self.assertAlmostEqual(w[field==1].sum(),w[field==-1].sum(),places=8)
                self.assertGreater(w[field==0].sum(),0.)
                self.assertGreater(w[field==2].sum(),0.)
        plain=bt.Weights(ids,t,False)
        self.assertFalse(plain.info()['steering']['balanced'])
        self.assertGreater(plain.info()['steering']['under_mass'],plain.info()['steering']['over_mass'])

    def test_sparse_class_is_not_fabricated(self):
        t={'steering':np.ones(4,int),'path':np.array([1,-1,0,0])}
        w=bt.Weights(np.arange(4),t)
        self.assertFalse(w.info()['steering']['balanced'])
        self.assertEqual(w.info()['steering']['over_mass'],0)
        self.assertTrue(w.info()['path']['balanced'])
        with self.assertRaises(ValueError):
            w.robust(np.array([.1,.2,.4,np.nan]))

    def test_reject_wrong_bank_before_loading_graph(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            with self.assertRaises(ValueError):
                store.generate(root,'train',layout.roads('hold')[:1],root)
            with self.assertRaises(ValueError):
                store.location(root,'..')
            self.assertFalse(job.available(root))

    def test_original_simulator_features_and_archive(self):
        c=layout.roads()[0]
        rec=store.Recorder.__new__(store.Recorder)
        scene=(.002,.003,.45,3.)
        with patch.object(store.run,'CpuModel') as fake:
            fake.return_value.run.return_value=example()['paired'][0],scene
            rec.__init__(Path.cwd())
            data=run.record(c,rec)
        with tempfile.TemporaryDirectory() as t:
            root=Path(t).resolve()
            folder=store.location(root,'train')
            file=store.save(folder,c,data)
            saved=store.read(file,c)
            d=store.synthetic(c,0,saved)
            np.testing.assert_array_equal(data['y'],d['y'])
            np.testing.assert_array_equal(data['wheel_deg'],d['wheel_deg'])
            for j in (0,len(d['x'])//2,-1):
                state=data['states'][data['tick'][j]]
                np.testing.assert_allclose(d['origin'][j],tr.baseline(np.array([[state[3],-state[4]]])),atol=1.e-10)
            with self.assertRaises(ValueError):
                store.read(file,replace(c,kph=c.kph+1))
            with patch.object(layout,'roads',return_value=(c,)):
                tag=store.seal(root,'train')
                with patch.object(store,'Recorder',side_effect=AssertionError):
                    self.assertEqual(store.prepare(root,'train',root,lambda:None,lambda n,total:None),tag)
                file.write_bytes(file.read_bytes()+b'damage')
                with self.assertRaises(ValueError):
                    store.dataset(root,'train')


class Continuation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=example()
        cls.net=network(cls.rows)

    def test_preserve_prior_and_round_trip_native_v5(self):
        d=self.rows
        old=self.net
        sim=fit.Domain(old,d,fit.before(old,d,False))
        manual=fit.Domain(old,d,fit.before(old,d,True))
        before=old['memory']['mass'].copy()
        a=fit.update(old,sim,manual,fit.Recipe(prototypes=12))
        b=fit.update(old,sim,manual,fit.Recipe(prototypes=12),balanced=False)
        self.assertIs(a['path'],old['path'])
        self.assertIs(a['vehicle']['w1'],old['vehicle']['w1'])
        np.testing.assert_array_equal(before,old['memory']['mass'])
        self.assertAlmostEqual(a['memory']['mass'][:len(before)].sum(),.96,places=6)
        self.assertTrue(np.any(a['motion']['heading']!=b['motion']['heading']))
        self.assertTrue(np.any(a['motion']['joint_heading']!=old['motion']['joint_heading']))
        self.assertTrue(np.any(a['visual']['wheel_head']!=old['visual']['wheel_head']))
        np.testing.assert_array_equal(a['motion']['joint_speed'][3:],old['motion']['joint_speed'][3:])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp).resolve()/'net.npz'
            digest=pub.save_model(path,a,d)
            self.assertEqual(digest,link.sha(path))
            with np.load(path,allow_pickle=False) as f:
                self.assertEqual(int(f['version']),5)
            new=tm.load_fusion(path)
            self.assertEqual(new['motion']['support'][0],1)
            np.testing.assert_array_equal(a['vehicle']['wheel_head'],new['vehicle']['wheel_head'])

    def test_no_future_fields_in_prediction(self):
        d=self.rows
        original=scores.predict(self.net,d)
        changed=dict(d,y=d['y']*2,side=-d['side'],equiv=-d['equiv'],wheel_deg=d['wheel_deg']+100,
                     id=d['id'][::-1],route=d['route'][::-1])
        out=scores.predict(self.net,changed)
        for name in original:
            np.testing.assert_array_equal(original[name],out[name])

    def test_nested_proposals_exclude_their_drive(self):
        d=self.rows
        test=d['route']=='b'
        changed={k:v.copy() for k,v in d.items()}
        changed['wheel_deg'][test]+=12.
        changed['y'][test]+=2.
        a=fit.before(self.net,d,True)
        b=fit.before(self.net,changed,True)
        for v,w in zip(a,b):
            np.testing.assert_array_equal(v[test],w[test])

    def test_malformed_and_cancelled(self):
        with self.assertRaises(ValueError):
            fit.before(self.net,fit.subset(self.rows,slice(0,16)),True)
        def stopped():
            raise InterruptedError
        with self.assertRaises(InterruptedError):
            fit.before(self.net,self.rows,False,stopped)
        with self.assertRaises(ValueError):
            fit.base(dict(self.net,motion=dict(self.net['motion'],support=np.zeros(1,np.float32))))

    def test_memory_never_exceeds_loader_capacity(self):
        table=self.net['memory']
        rep=turn_memory.LIMIT//len(table['mass'])
        doubled={k:np.repeat(v,rep,axis=0) for k,v in table.items()}
        doubled['mass']/=rep
        new=fit.join_memory(doubled,table,.04)
        self.assertLessEqual(len(new['key']),turn_memory.LIMIT)
        self.assertAlmostEqual(new['mass'].sum(),1.,places=6)
        self.assertAlmostEqual(new['mass'][-len(table['mass']):].sum(),.04,places=6)

    def test_sparse_and_identical_shadow_replay(self):
        d=self.rows
        a=scores.predict(self.net,d)
        r=scores.proposals(d,dict(previous=a,merged=a))
        self.assertEqual(r['previous'],r['merged'])
        raw=dict(d,phase=np.repeat(['main','before','exit'],16))
        out=scores.evaluate(raw,dict(previous=a,merged=a))
        self.assertEqual(out['joint']['main']['rows'],16)
        self.assertEqual(out['solo']['all']['rows'],48)
        self.assertEqual(out['joint']['exit']['values']['merged'],out['joint']['exit']['values']['previous'])

    def test_per_action_outcomes_are_disjoint(self):
        d=self.rows.copy()
        d['scene']=np.broadcast_to([0.,0.,0.,0.,0.,.8,2.,.03],(len(d['id']),8))
        q=scores.predict(self.net,d)
        slots=iter([.10,-.10,-.10,.10]*len(d['id']))
        def fake(path,vote,side):
            return path,next(slots)
        # Every other point represents an alternate change of direction.
        target=iter([.09,-.09,.33,-.09,.09,.33]*len(d['id']))
        from unittest.mock import patch
        with (patch.object(scores.observer,'shadow_path',side_effect=fake),
              patch.object(scores.observer,'offset',side_effect=lambda *args:next(target)),
              patch.object(scores.observer.Observer,'observe',return_value=None)):
            result=scores.proposals(d,dict(previous=q,merged=q))
        self.assertGreater(result['comparable'],1)
        for m in ('previous','merged'):
            v=result[m]
            self.assertEqual(v['better'],v['added_better']+v['released_better'])
            self.assertEqual(v['worse'],v['added_worse']+v['released_worse'])
            self.assertGreater(v['added_better'],0)
            self.assertEqual(v['released_worse'],v['released'])

    def test_research_control_and_holdout(self):
        d=self.rows
        simulated=research.prepare(dict(d,comma=d['paired']))+(bt.labels(d),)
        config=dict(learning.CONFIG,units=8)
        x,_,a=learning.folds(simulated,d,48,d['paired'],lambda:None,config)
        change=dict(d,wheel_deg=d['wheel_deg'].copy(),y=d['y'].copy(),equiv=d['equiv'].copy())
        change['y'][:16]*=1.3
        change['equiv'][:16]+=20.
        z,_,b=learning.folds(simulated,change,48,d['paired'],lambda:None,config)
        np.testing.assert_array_equal(x[:16],z[:16])
        np.testing.assert_array_equal(a[0][0]['coef'],b[0][0]['coef'])

    def test_no_unrequested_remerge(self):
        from types import SimpleNamespace
        current=SimpleNamespace(motion='f'*64,weights={'v5':{'balance':{'format':pub.REV}}})
        with (patch.object(pub,'ready',return_value=Path('saved.html')),
              patch.object(job,'resources',side_effect=AssertionError),
              patch.object(job,'train',side_effect=AssertionError)):
            session,path=job.run(current,None,None,None)
            self.assertIs(session,current)
            self.assertEqual(path,Path('saved.html'))

    def test_cli_is_local_and_standalone(self):
        for action in ('balance','restore'):
            cmd=simulation_job.command(Path.cwd(),action,Path.cwd()/'training')
            self.assertIn('--sim-'+action,cmd)
            self.assertNotIn('--watch',cmd)
            self.assertNotIn('--sync-now',cmd)


class Activation(unittest.TestCase):
    def setUp(self):
        self.work=tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root=Path(self.work.name).resolve()
        self.folder=self.root/'학습결과'/'20260101-000000-000000'
        self.folder.mkdir(parents=True)
        data=example()
        self.net=network(data)
        parent=self.folder/tm.FILES[tm.FUSION]
        tm.save(tm.FUSION,parent,fit.base(self.net))
        meta=dict(file=parent.name,sha256=link.sha(parent),bytes=parent.stat().st_size)
        summary=dict(automatic=True,assist=0,manual=True,routes=3,turns=6,samples=48,folds=3,records=[],
                     models={tm.FUSION:meta})
        (self.folder/'summary.json').write_bytes(learning.encoded(summary))
        s=link.source(self.folder)
        s.motion_folder.mkdir(parents=True)
        file=s.motion_folder/'model.npz'
        digest=pub.save_model(file,self.net,data)
        record=dict(format=5,turns=6,manual=48,views=99,sha256=digest,bytes=file.stat().st_size,
                    parent_sha256=s.parent,result=s.folder.name,drives=3)
        file.rename(pub.model_file(s,digest))
        self.live=s.motion_folder/pub.POINTER
        self.old=learning.encoded(record)
        self.live.write_bytes(self.old)
        self.session=link.source(self.folder)
        self.stage=self.root/'stage'
        self.stage.mkdir()
        new=dict(self.net,motion=self.net['motion'].copy())
        new['motion']['heading']=self.net['motion']['heading']+.001
        new_digest=pub.save_model(self.stage/'model.npz',new,data)
        trial=scores.predict(new,data)
        predicted={k:trial for k in scores.NAMES if k!='comma'}
        checks=dict(scores=scores.evaluate(data,predicted),proposals=scores.proposals(data,predicted))
        self.report=dict(previous=digest,merged=new_digest,source=link.sha(self.folder/'summary.json'),
                         library=dict(courses=1200,frames=319619,sha256='1'*64),
                         recorded=checks,virtual=checks)
        folds=self.stage/'folds'
        folds.mkdir()
        digest_set={}
        for i in range(1,4):
            blob=folds/f'group-{i}.npz'
            blob.write_bytes((self.stage/'model.npz').read_bytes())
            digest_set[str(i)]=dict(sha256=link.sha(blob))
        (folds/'목록.json').write_bytes(learning.encoded(dict(base=s.parent,session=s.folder.name,
            source=self.report['source'],model=new_digest,folds=digest_set)))

    def test_unusable_manual_logs_fail_before_camera_work(self):
        with (patch.object(store,'manual',side_effect=ValueError('자료 부족')),
              patch.object(job,'resources',side_effect=AssertionError('expensive'))):
            with self.assertRaisesRegex(ValueError,'자료 부족'):
                job.run(self.session,None,lambda:None,lambda *args:None)

    def test_automatic_merge_repeats_only_standard_replay(self):
        # The workstation has a completed local bank and an eligible new run.
        home=self.root/'home'
        home.mkdir()
        info=dict(enabled=True,submitted=self.folder.name)
        path=home/'saved.html'
        path.write_text('offline')
        advanced=replace(self.session,weights=dict(self.session.weights,v5={'sha256':'9'*64,
                                           'balance':{'format':pub.REV}}))
        with (patch.object(simulation_job,'latest',return_value=self.folder),
              patch.object(simulation_job,'settings',return_value=info),
              patch.object(link,'simulator',return_value=self.root),
              patch.object(job,'available',return_value=True),
              patch.object(job,'run',return_value=(advanced,path)) as merge,
              patch.object(simulation_job,'standard',side_effect=lambda s,v,*rest:v) as simulate,
              patch.object(simulation_job.review,'study',return_value={}),
              patch.object(simulation_job,'report',return_value=path) as report):
            self.assertEqual(simulation_job.worker(home,self.folder,'run',automatic=True),0)
            merge.assert_called_once()
            self.assertEqual(len(simulate.call_args_list),2)
            self.assertEqual(simulate.call_args_list[0].args[1].motion,self.session.motion)
            self.assertEqual(simulate.call_args_list[1].args[1],advanced)
            self.assertEqual(report.call_args.args[0],advanced)
            self.assertEqual(simulation_job.status(home)['motion'],advanced.motion)

    def test_run_button_and_unprepared_watcher_do_not_replace_v5(self):
        home=self.root/'home'
        home.mkdir()
        path=home/'test.html'
        path.write_text('offline')
        with (patch.object(simulation_job,'latest',return_value=self.folder),
              patch.object(simulation_job,'settings',return_value=dict(enabled=True,submitted=self.folder.name)),
              patch.object(link,'simulator',return_value=self.root),
              patch.object(job,'available',return_value=False) as bank,
              patch.object(job,'run',side_effect=AssertionError('unexpected merge')),
              patch.object(simulation_job,'standard',return_value=self.session),
              patch.object(simulation_job.review,'study',return_value={}),
              patch.object(simulation_job,'report',return_value=path)):
            self.assertEqual(simulation_job.worker(home,self.folder,'run',automatic=True),0)
            bank.return_value=True
            self.assertEqual(simulation_job.worker(home,self.folder,'run',automatic=False),0)
            self.assertEqual(self.live.read_bytes(),self.old)

    def test_previous_version_can_only_open_matching_legacy_reports(self):
        s=self.session
        self.assertTrue(simulation_job.compatible_version(s,'1.12.1'))
        self.assertFalse(simulation_job.compatible_version(s,'1.12.0'))
        current,report=pub.publish(s,self.stage,self.report,link.sha(self.live),lambda:None)
        self.assertFalse(simulation_job.compatible_version(current,'1.12.1'))
        self.assertTrue(simulation_job.compatible_version(current,simulation_job.VERSION))
        self.assertTrue(simulation_job.compatible_version(current,'1.13.0'))
        self.assertTrue(simulation_job.compatible_version(current,'1.13.1'))
        self.assertTrue(simulation_job.compatible_version(current,'1.13.2'))
        self.assertTrue(simulation_job.compatible_version(current,'1.13.3'))
        self.assertTrue(simulation_job.compatible_version(current,'1.14.0'))
        self.assertTrue(simulation_job.compatible_version(current,'1.15.0'))
        self.assertTrue(simulation_job.compatible_version(current,'1.16.0'))
        self.assertTrue(simulation_job.compatible_version(current,'1.17.0'))
        self.assertTrue(simulation_job.compatible_version(current,'1.18.0'))
        self.assertFalse(simulation_job.compatible_version(current,'1.19.0'))
        s,_=pub.restore(current)
        self.assertTrue(simulation_job.compatible_version(s,'1.12.1'))

    def test_fold_tampering_leaves_the_verified_model_active(self):
        (self.stage/'folds'/'group-2.npz').write_bytes(b'interrupted')
        with self.assertRaisesRegex(ValueError,'가중치'):
            pub.publish(self.session,self.stage,self.report,link.sha(self.live),lambda:None)
        self.assertEqual(self.old,self.live.read_bytes())
        self.assertEqual(link.source(self.folder).motion,self.session.motion)


    def test_pc_pointer_and_restore_preserve_both_results(self):
        before=self.session
        current,report=pub.publish(before,self.stage,self.report,link.sha(self.live),lambda:None)
        self.assertEqual(pub.ready(current),report)
        self.assertNotEqual(before.output,current.output)
        self.assertNotEqual(before.motion,current.motion)
        self.assertEqual(pub.model_file(before,before.motion).stat().st_size,before.weights['v5']['bytes'])
        restored,old=pub.restore(current)
        self.assertEqual(self.old,self.live.read_bytes())
        self.assertEqual(restored.weights,before.weights)
        self.assertEqual(link.sha(old),before.motion)
        self.assertTrue(report.is_file())
        self.assertEqual(link.sha(pub.model_file(current,current.motion)),current.motion)

    def test_validation_error_restores_exact_pointer(self):
        receipt=dict(self.session.weights['v5'],views=150)
        def fail(session):
            raise ValueError('verification')
        with self.assertRaisesRegex(ValueError,'verification'):
            pub._switch(self.session,learning.encoded(receipt),lambda:None,link.sha(self.live),fail)
        self.assertEqual(self.live.read_bytes(),self.old)

    def test_does_not_replace_a_concurrent_selection(self):
        checksum=link.sha(self.live)
        self.live.write_bytes(self.old+b'\n')
        with self.assertRaises(ValueError):
            pub.publish(self.session,self.stage,self.report,checksum,lambda:None)
        self.assertEqual(self.live.read_bytes(),self.old+b'\n')

    def test_changed_backup_and_report_are_detected(self):
        current,html=pub.publish(self.session,self.stage,self.report,link.sha(self.live),lambda:None)
        live=self.live.read_bytes()
        html.write_bytes(html.read_bytes()+b'?')
        with self.assertRaises(ValueError):
            pub.ready(current)
        pub.checkpoint(current,self.session.motion).write_bytes(self.old+b' ')
        with self.assertRaises(ValueError):
            pub.restore(current)
        self.assertEqual(self.live.read_bytes(),live)

    def test_cancellation_precedes_commit(self):
        def abort():
            raise InterruptedError
        with self.assertRaises(InterruptedError):
            pub.publish(self.session,self.stage,self.report,link.sha(self.live),abort)
        self.assertEqual(self.live.read_bytes(),self.old)

    def test_missing_legacy_folds_use_only_training_drives(self):
        rows=example()
        train=fit.subset(rows,rows['route']!='c')
        source={k:np.tile(rows[k][:16],(8,)+(1,)*(rows[k].ndim-1)) for k in ('x','y','turn_context')}
        def direct(parent,data,views,check):
            self.assertEqual(set(data['route']),{'a','b'})
            self.assertIs(views,source)
            return self.net['path']
        with patch.object(turn_path,'train',side_effect=direct):
            cold=job._fold(train,source,lambda:None)
        self.assertEqual(len(cold['memory']['mass']),len(train['x']))
        self.assertEqual(cold['motion']['support'][0],1.)

    def _legacy(self):
        import shutil
        self.copy=self.root/'comparison-stage'
        shutil.copytree(self.stage,self.copy)
        self.report['archived_folds']=False
        self.active,self.report_file=pub.publish(self.session,self.stage,self.report,link.sha(self.live),lambda:None)
        self.previous_pointer=self.live.read_bytes()
        self.legacy_scores=link.sha(self.report_file)
        self.reference=dict(self.report,fold_basis=balance_views.provenance())
        self.assertTrue(pub.needs_recheck(self.active))
        self.assertEqual(pub.original(self.active),self.session)

    def _recheck(self):
        return pub.publish(self.session,self.copy,self.reference,link.sha(self.live),
                           lambda:None,current=self.active)

    def test_recheck_keeps_bytes_and_separate_validation_and_restore(self):
        self._legacy()
        old_npz=pub.model_file(self.active,self.active.motion)
        model_time=old_npz.stat().st_mtime_ns
        active,report=self._recheck()
        self.assertEqual(active.motion,self.active.motion)
        self.assertEqual(active.weights['v5']['views'],self.active.weights['v5']['views'])
        self.assertEqual(old_npz.stat().st_mtime_ns,model_time)
        self.assertEqual(old_npz, pub.model_file(active,active.motion))
        self.assertEqual(link.sha(old_npz),active.motion)
        self.assertFalse(pub.needs_recheck(active))
        self.assertEqual(report,pub.ready(active))
        self.assertEqual(active.output.parent,self.active.output)
        self.assertTrue((active.output/ pub.HTML).is_file())
        self.assertEqual(link.sha(self.report_file),self.legacy_scores)
        self.assertEqual(pub.ready(self.active),self.report_file)
        self.assertNotEqual(job.review.validation_dir(active),job.review.validation_dir(self.active))
        self.assertNotEqual(self.previous_pointer,self.live.read_bytes())
        self.assertIn(self.previous_pointer,[p.read_bytes() for p in (active.motion_folder/'이전-v5').glob('report-*.json')])
        self.assertTrue(simulation_job.compatible_version(active,simulation_job.VERSION))
        self.assertTrue(simulation_job.compatible_version(active,'1.13.3'))
        self.assertTrue(simulation_job.compatible_version(active,'1.14.0'))
        self.assertTrue(simulation_job.compatible_version(active,'1.15.0'))
        self.assertTrue(simulation_job.compatible_version(active,'1.16.0'))
        self.assertTrue(simulation_job.compatible_version(active,'1.17.0'))
        self.assertTrue(simulation_job.compatible_version(active,'1.18.0'))
        self.assertFalse(simulation_job.compatible_version(active,'1.19.0'))
        self.assertFalse(simulation_job.compatible_version(active,'1.13.2'))
        with patch.object(job,'train',side_effect=AssertionError('duplicate training')):
            self.assertEqual(job.run(active,None,lambda:None,lambda *args:None),(active,report))
        restored,_=pub.restore(active)
        self.assertEqual(restored,self.session)
        self.assertEqual(self.live.read_bytes(),self.old)

    def test_recheck_requires_same_model(self):
        self._legacy()
        bad=self.copy/'model.npz'
        bad.write_bytes(b'different')
        self.reference['merged']=link.sha(bad)
        with self.assertRaises(ValueError):self._recheck()
        self.assertEqual(self.previous_pointer,self.live.read_bytes())
        self.assertEqual(pub.ready(self.active),self.report_file)

    def test_recheck_rejects_changed_input_and_recipe(self):
        self._legacy()
        for key,value in (('holdout',{'sha256':'9'*64}),('config',{'new':1}),('fold_basis',{}),
                          ('weight',{'effective':0}),('archived_folds',True)):
            with self.subTest(key=key):
                with patch.dict(self.reference,{key:value}):
                    with self.assertRaises(ValueError):self._recheck()
            self.assertEqual(self.previous_pointer,self.live.read_bytes())

    def test_recheck_must_start_from_verified_original(self):
        self._legacy()
        old=pub.checkpoint(self.active,self.session.motion)
        old.write_bytes(old.read_bytes()+b' ')
        with patch.object(job,'preflight',side_effect=AssertionError('bad original')):
            with self.assertRaises(ValueError):
                job.run(self.active,None,lambda:None,lambda *args:None)
        self.assertEqual(self.previous_pointer,self.live.read_bytes())

    def test_validation_layout_not_taken_from_path_in_pointer(self):
        self._legacy()
        record=json.loads(self.live.read_bytes())
        record['balance']['layout']='../other'
        self.live.write_bytes(learning.encoded(record))
        with self.assertRaises(ValueError):link.source(self.folder)

    def test_recheck_skips_sessions_with_archived_folds(self):
        self.report['archived_folds']=True
        selected,html=pub.publish(self.session,self.stage,self.report,link.sha(self.live),lambda:None)
        self.assertFalse(pub.needs_recheck(selected))
        with patch.object(job,'preflight',side_effect=AssertionError('archive already verified')):
            self.assertEqual(job.run(selected,None,lambda:None,lambda *args:None),(selected,html))

    def test_invalid_frozen_basis_is_not_activated(self):
        self.report['archived_folds']=False
        self.report['fold_basis']=dict(balance_views.provenance(),frames=1)
        with self.assertRaises(ValueError):pub.publish(self.session,self.stage,self.report,link.sha(self.live),lambda:None)
        self.assertEqual(self.old,self.live.read_bytes())

    def test_recheck_job_refreshes_combined_report(self):
        self._legacy()
        home=self.root/'home'
        home.mkdir()
        def refresh(session,*unused):
            self.assertEqual(session,self.active)
            return self._recheck()
        with (patch.object(link,'simulator',return_value=self.root),
              patch.object(job,'run',side_effect=refresh),
              patch.object(simulation_job,'standard',side_effect=AssertionError('no simulator')),
              patch.object(simulation_job.review,'study',return_value={}) as evaluate,
              patch.object(simulation_job,'report',return_value=None) as combined):
            self.assertEqual(simulation_job.worker(home,self.folder,'balance'),0)
        s=link.source(self.folder)
        self.assertEqual(combined.call_args.args[0],s)
        self.assertEqual(evaluate.call_args.args[0],s)
        self.assertEqual(s.motion,self.active.motion)
        self.assertEqual(Path(simulation_job.status(home)['file']),pub.ready(s))
        self.assertIn('가중치 유지',simulation_job.status(home)['message'])


class ValidationImages(unittest.TestCase):
    def test_no_stand_in_for_different_simulator(self):
        r=dict(views=34200,epochs=115,speeds=list(balance_views.SPEEDS),corners=list(balance_views.CORNERS))
        balance_views.check_recipe(r)
        for key,other in [('views',319619),('epochs',110),('speeds',[18]),('corners',[10,17])]:
            with self.assertRaises(ValueError):balance_views.check_recipe({**r,key:other})

    def test_fixed_synthetic_basis_dimensions_and_finiteness(self):
        ref=balance_views.load()
        self.assertEqual(set(ref),{'x','turn_context','y'})
        for key,shape in [('x',(34200,408)),('turn_context',(34200,5)),('y',(34200,6,2))]:
            self.assertEqual(ref[key].shape,shape)
            self.assertFalse(ref[key].flags.writeable)
            self.assertTrue(np.isfinite(ref[key]).all())
        self.assertEqual(len(balance_views.CORNERS),19)
        self.assertEqual(sum(p[1] for p in balance_views.PACKS),19)

    def test_pack_digest_is_checked_before_decoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp).resolve()
            record=('synthetic.npz',1,4,'0'*64)
            (folder/record[0]).write_bytes(b'test')
            with patch.object(np,'load',side_effect=AssertionError('must verify first')):
                with self.assertRaisesRegex(ValueError,'해시'):
                    balance_views._read(folder,record)
        def stop():raise InterruptedError
        with self.assertRaises(InterruptedError):balance_views.load(stop)

    def test_missing_pack_prevents_partial_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):balance_views.load(folder=Path(tmp))

    def test_rejects_personal_fields_and_nan(self):
        d={k:np.ones((1,*phase),kind) for k,(phase,kind) in balance_views.FIELDS.items()}
        balance_views._validate(d,1)
        with self.assertRaises(ValueError):balance_views._validate(dict(d,route='other'),1)
        d['y'][0,0,0]=np.nan
        with self.assertRaises(ValueError):balance_views._validate(d,1)
