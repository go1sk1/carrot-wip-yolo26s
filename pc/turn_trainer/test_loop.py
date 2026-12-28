"""Continuous PC training tests use small synthetic fixtures, without devices or network."""
from __future__ import annotations

from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

import loop_data as data
import loop_engine as engine
import loop_fit as fit
import loop_pool as pool
import loop_road as roads
import loop_stats as stats
import loop_store as store
import test_balance
import turn_courses as world
import turn_models as tm


class ClosedLoop(unittest.TestCase):
    def test_adaptive_width_keeps_one_writer_during_contention(self):
        self.assertEqual(pool.capacity((0,0),(5,100),4,12,8<<30),1)
        self.assertEqual(pool.capacity((0,0),(80,100),1,12,8<<30),2)
        self.assertEqual(pool.capacity((0,0),(80,100),4,12,8<<30),4)
        self.assertEqual(pool.capacity((0,0),(95,100),4,12,3<<30),1)
        self.assertEqual(pool.capacity(None,None,1,12,8<<30),1)

    def test_reproducible_disjoint_families(self):
        seen=set()
        for domain in roads.DOMAINS:
            cases=[roads.design(domain,j) for j in range(480)]
            self.assertEqual(cases[115],roads.design(domain,115))
            self.assertEqual(len({q.seed for q in cases}),480)
            self.assertEqual({q.shape for q in cases if q.sign==-1},set(range(6)))
            self.assertEqual({q.shape for q in cases if q.sign==1},set(range(6)))
            self.assertTrue(all(8<=q.kph<=(40 if q.sign==-1 else 60) for q in cases))
            self.assertTrue(all(round(q.radius*10000)%10==roads.DOMAINS[domain] for q in cases))
            current={q.radius for q in cases}
            self.assertFalse(seen&current)
            seen|=current
        parent=asdict(roads.design('learn',3))
        newer=roads.design('learn',101,parent)
        self.assertEqual(newer.shape,parent['shape'])
        self.assertNotEqual(parent['radius'],newer.radius)
        with self.assertRaises(ValueError):
            roads.design('audit',5,parent)
        with self.assertRaises(ValueError):
            roads.design('learn',6,parent)

    def test_reference_labels_and_no_state_leak(self):
        for direction in (1,-1):
            c=world.Course('case',direction,18.,79.,19.,shape=1,drift=.18)
            route=world.Route(c)
            car=world.Bicycle(c)
            for i in range(147):
                car.step(route.guide(car.position,car.hd,car.v),c.speed((i+1)/20-5))
            pose=car.position.copy()
            rear=car.rear.copy()
            target,angle=roads.target(route,car,147/20-5)
            np.testing.assert_array_equal(car.position,pose)
            np.testing.assert_array_equal(car.rear,rear)
            self.assertAlmostEqual(angle,route.guide(pose,car.hd,car.v))
            axis=car.hd
            truth=[]
            for i in range(1,61):
                car.step(route.guide(car.position,car.hd,car.v),c.speed((147+i)/20-5))
                if i%10==0:
                    x,y=car.position-pose
                    truth.append([math.cos(axis)*x+math.sin(axis)*y,math.sin(axis)*x-math.cos(axis)*y])
            np.testing.assert_allclose(target,truth,atol=.0005)
            self.assertGreater(direction*roads.follow(target),0.)

    def test_no_teacher_and_causal_visual_feedback_at_evaluation(self):
        c=world.Course('test',1,12.,55.,15.,drift=.12)
        scene=roads.prepare(c)
        measured=[]
        def predict(name,net,f):
            self.assertEqual(set(f),{'x','turn_context','origin','scene'})
            self.assertEqual(f['x'].shape,(1,408))
            measured.append(f['x'][0].copy())
            path=np.zeros((1,6,2))
            path[0,:,0]=np.arange(1,7)*2.1
            path[0,1,1]=net
            return path,None
        with patch.object(tm,'predict',side_effect=predict),patch.object(roads,'target',side_effect=AssertionError):
            a,records,ta=roads.trial(scene,0.)
            first=np.stack(measured)
            measured.clear()
            b,_,tb=roads.trial(scene,.46)
        np.testing.assert_array_equal(first[0],measured[0])
        self.assertFalse(np.array_equal(first[1][24:],measured[1][24:]))
        self.assertNotEqual(ta[2],tb[2])
        self.assertEqual(a['interventions']+b['interventions'],0)
        self.assertFalse(records)

    def test_same_tracking_formula_as_published_sim(self):
        import sim_world
        for x in (.25,.5,2.,6.):
            for y in (-1.5,0.,.3,2.1):
                path=np.tile(np.array([x,y]),(6,1))
                self.assertEqual(roads.follow(path),sim_world.follow(path))

    def test_unbalanced_or_harmful_candidate_blocked(self):
        old=dict(n=24,success=10,body_ok=3,saturation=1,departed=4,left=6,right=4,score=1.,mean=.76)
        new=dict(old,success=12,score=.91,mean=.70,left=7,right=5)
        drift=dict(one=.0001,peak=.025)
        self.assertTrue(engine.qualify(old,new,drift))
        for k,v in dict(n=12,body_ok=2,score=1.,left=4,saturation=4,mean=.8).items():
            self.assertFalse(engine.qualify(old,dict(new,**{k:v}),drift))
        self.assertFalse(engine.qualify(old,new,dict(drift,peak=.07)))

    def test_failure_penalty_and_counterfactual_labels(self):
        scene=roads.prepare(world.Course('test',-1,15.,65.,17.))
        pred=np.tile([4.,-.5],(1,6,1))
        with patch.object(tm,'predict',return_value=(pred,None)):
            before,_,_=roads.trial(scene,{})
            after,records,_=roads.trial(scene,{},learning=True,teacher_rate=1.)
        self.assertFalse(before['success'])
        self.assertGreater(before['score'],after['score'])
        b=roads.as_arrays(records)
        self.assertEqual(b['y'].shape,(after['interventions'],6,2))
        self.assertTrue(all(np.isfinite(d).all() for d in b.values()))


class Store(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example=test_balance.example()
        cls.net=test_balance.network(cls.example)

    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home=Path(folder.name).resolve()/'K5-TurnLab'
        self.root=data.directory(self.home)
        self.root.mkdir()

    def database(self):
        db=store.connection(self.root)
        self.addCleanup(db.close)
        return db

    def test_exclusive_and_stop_target(self):
        self.assertFalse(store.busy(self.root))
        with store.mutex(self.root):
            self.assertTrue(store.busy(self.root))
            sig=store.Signal(self.root)
            self.assertTrue(store.request_stop(self.root))
            with self.assertRaises(store.Stopped):
                sig.check()
        self.assertFalse(store.busy(self.root))
        sig=store.Signal(self.root)
        sig.check()
        self.assertFalse(store.request_stop(self.root))

    def test_version_five_and_real_update(self):
        net=self.net
        a=data.bytes_of(net)
        ex=self.example
        anchors=dict(x=ex['x'],ctx=ex['turn_context'],guide=ex['wheel_deg'][:,1]/14.,y=ex['y'])
        candidate,n=fit.fit(net,anchors,None,dict(anchors,weight=np.ones(48,'f')),2)
        self.assertEqual(n,38*128)
        b=data.bytes_of(candidate)
        self.assertNotEqual(a,b)
        self.assertEqual(data.bytes_of(net),a)
        clone=data.read_model(b)
        self.assertTrue(all(np.array_equal(net['motion'][k],clone['motion'][k]) for k in clone['motion']))
        self.assertTrue(all(not np.array_equal(net['path'][k],clone['path'][k]) for k in fit.TRAINABLE))
        np.testing.assert_allclose(tm.predict(tm.FUSION,candidate,ex)[0],tm.predict(tm.FUSION,clone,ex)[0])

    def test_paired_replay_uses_real_scene_and_skips_invalid_rows(self):
        ex=self.example
        bank=dict(anchor=ex['x'],history=ex['turn_context'],valid=np.arange(48)%3!=0,
                  origin=ex['origin'],scene=ex['scene'],paired=ex['paired'])
        check=fit.drift(self.net,self.net,bank)
        self.assertEqual(check['solo']['n'],48)
        self.assertEqual(check['joint']['n'],32)
        self.assertEqual(check['peak'],0.)

    def test_pool_order_and_evaluation_isolation(self):
        c=world.Course('eval',1,9.,45.,16.,drift=.1)
        other=world.Course('eval2',-1,9.,45.,16.,drift=-.1)
        signal=store.Signal(self.root)
        lane=pool.Pool(signal)
        try:
            serial=lane.group([c,other],self.net,self.net,0.)
            with patch.object(pool,'system_times',return_value=(9999,10000)),patch.object(pool,'capacity',return_value=2):
                lane.adjust()
            parallel=lane.group([c,other],self.net,self.net,0.)
            self.assertEqual(serial,parallel)
            self.assertEqual([v[0]['name'] for v in parallel],['eval','eval2'])
            self.assertTrue(all(a['interventions']==0 for a,_,_,_ in parallel))
            self.assertEqual(signal.parallel,2)
        finally:
            lane.close()

    @unittest.skipUnless(os.name=='nt','Windows priority')
    def test_windows_highest_variable_priority_in_separate_process(self):
        import subprocess,sys
        value=subprocess.check_output([sys.executable,'-B','-c',
            'import loop_store;print(loop_store.training_priority())'],cwd=Path(__file__).parent,text=True)
        self.assertEqual(value.strip(),'High / Highest')

    def test_malformed_receipt_or_seed_refused(self):
        path=self.home/'자동수집'/'경로재학습'/'20261228-111111-000001'/('b'*64)
        path.mkdir(parents=True)
        raw=data.bytes_of(self.net)
        sha=data.digest(raw)
        record=dict(sha256=sha,format=5,result=path.parent.name,parent_sha256=path.name,
                    balance=dict(courses=1200),bytes=len(raw))
        data.write(path/'current-v5.json',record)
        blob=path/f'fusion_path_{sha}.npz'
        blob.write_bytes(raw)
        self.assertEqual(data.current(self.home)[1],record)
        blob.write_bytes(raw[::-1])
        with self.assertRaises(ValueError):
            data.current(self.home)
        data.write(self.root/'seed.json',dict(model=sha,data='a'*64))
        (self.root/'seed.npz').write_bytes(raw)
        (self.root/'anchors.npz').write_bytes(b'bad')
        with self.assertRaises(ValueError):
            data.pinned(self.home)

    def test_resume_and_atomicity(self):
        db=self.database()
        meta=dict(seed='test',cycle=1,best_at=1)
        item=dict(x=np.zeros((8,4)))
        st=store.commit(db,meta,self.net,self.net,'train',{},batch=item,save=True)
        with self.assertRaises(sqlite3.IntegrityError):
            store.commit(db,dict(meta,cycle=1,seed='other'),self.net,self.net,'train',{},batch=item)
        self.assertEqual(store.load(db,'test')[0],st)
        self.assertEqual(len(store.history(db)),1)
        with self.assertRaises(ValueError):
            store.load(db,'wrong')
        store.publish(self.root,db)
        self.assertEqual(data.digest((self.root/'PC-후보.npz').read_bytes()),st['winner'])
        self.assertFalse(self.home.exists())
        self.assertFalse(list(self.root.rglob('current-v5.json')))
        with db:
            db.execute("UPDATE live SET learner=x'00' WHERE id=1")
        with self.assertRaises(ValueError):
            store.load(db,'test')

    def test_hour_boundary_and_audit_exclusion(self):
        db=self.database()
        for t in (100.,3699.75,3700.,7300.):
            db.execute('INSERT INTO log(t,kind,detail) VALUES (?,?,?)',(t,'train',json.dumps(dict(
                 n=12,observed=62,retry=2,interventions=3))))
        db.execute('INSERT INTO log(t,kind,detail) VALUES (?,?,?)',(3701.,'audit',json.dumps(dict(
            old=dict(success=3),new=dict(n=36,success=7),wins=5,losses=1))))
        stats0=stats.hours(db,dict(start=100.),7420.)
        self.assertEqual([v['turns'] for v in stats0],[24,12,12])
        self.assertEqual([v['frames'] for v in stats0],[124,62,62])
        self.assertEqual([v['exam'] for v in stats0],[0,36,0])
        self.assertEqual([v['new'] for v in stats0],[0,7,0])

    def test_report_is_local_and_script_escaped(self):
        db=self.database()
        st=dict(seed='test',start=time.time(),cycle=0,audit=None)
        data.write(self.root/'상태.json',dict(phase='</script><img src=bad>'))
        store.commit(db,st,self.net,self.net,'init',{})
        text=stats.render(self.root).read_text(encoding='utf-8')
        self.assertNotIn('__TURNLAB_LOOP_DATA__',text)
        self.assertNotIn('<img src=bad>',text)
        self.assertNotIn('https://',text)
        self.assertNotIn('http://',text)


if __name__=='__main__':
    unittest.main()
