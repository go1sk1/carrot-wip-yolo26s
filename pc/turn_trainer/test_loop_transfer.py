"""Offline tests for cross-drive learning and its separate transactional record."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import loop_data as data
import loop_store as store
import loop_transfer as tr
import loop_transfer_data as corpus
import loop_transfer_eval as evaluation
import loop_transfer_run as run
import simulation_link as link
import test_balance
import turn_motion


def check():
    pass


def examples():
    d=test_balance.example()
    n=len(d['id'])
    stamps=np.arange(n,dtype=np.int64)*200_000_000+1_000_000_000
    d.update(stamp_ns=stamps,model_ns=stamps+2_000_000,published_ns=stamps+32_000_000,
             frame=np.arange(n,dtype=np.int64)+100)
    return {k:d[k] for k in corpus.COMMON|corpus.EXTRA}


def virtual(d,start=0):
    return {k:v.copy() if k!='id' else v-1+start for k,v in d.items() if k in corpus.COMMON}


class Motion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=examples()
        cls.net=test_balance.network(test_balance.example())

    def test_direction_consensus_and_bound(self):
        actual=np.array([.01,-.01,.04,0.,.02,-.05])
        sim=np.array([1.,-1.,-.04,1.,0.,-1.])
        np.testing.assert_allclose(tr.consensus(actual,sim),[.0125,-.0125,0.,0.,0.,-.05])
        with self.assertRaises(ValueError):
            tr.consensus(actual,sim*np.nan)

    def test_labels_do_not_enter_features_or_virtual_pairing(self):
        d=self.rows
        self.assertEqual(set(tr.inputs(d)),{'x','origin','turn_context','scene'})
        self.assertEqual(set(tr.inputs(d,True)),set(tr.inputs(d))|{'paired'})
        with self.assertRaises(ValueError):
            tr.Objective(d,d['origin'],self.net['motion'],virtual=True)
        v=virtual(d)
        with self.assertRaises(ValueError):
            tr.Objective(v,v['origin'],self.net['motion'],virtual=True,joint=True)
        p=tr.previous(self.net,d)
        changed=dict(d,y=d['y']+29.,wheel_deg=d['wheel_deg']+10.,paired=d['paired']+3.)
        np.testing.assert_array_equal(p,tr.previous(self.net,changed))

    def test_only_early_physical_headings_can_change(self):
        d=self.rows
        prior=data.bytes_of(self.net)
        variants=tr.calibrated(self.net,d,d['origin'],virtual(d),check)
        self.assertEqual(set(variants),set(tr.MODES))
        self.assertEqual(data.bytes_of(self.net),prior)
        different=0
        for kind in ('manual','combined'):
            n=data.read_model(data.bytes_of(variants[kind]))
            for k,v in n['motion'].items():
                before=self.net['motion'][k]
                mask=np.zeros_like(v,dtype=bool)
                if k in tr.HEADS:
                    mask[:4,tr.COLUMNS]=True
                np.testing.assert_array_equal(v[~mask],before[~mask])
                different+=np.count_nonzero(v!=before)
                self.assertLessEqual(np.max(abs(v-before)),tr.MAX_COEFFICIENT+1.e-6)
            self.assertEqual(data.bytes_of(dict(n,motion=self.net['motion'])),prior)
        self.assertGreater(different,0)

    def test_path_jacobian_agrees_with_finite_differences(self):
        d=self.rows
        obj=tr.Objective(d,d['origin'],self.net['motion'],joint=True)
        coeff=np.linspace(-.002,.002,tr.WIDTH)
        eps=1.e-6
        delta=np.cos(np.arange(tr.WIDTH))
        def residual(z):
            return np.concatenate([y-x@z for x,w,y in obj.terms(z)])
        numeric=(residual(coeff-eps*delta)-residual(coeff+eps*delta))/(2*eps)
        analytic=np.concatenate([x@delta for x,w,y in obj.terms(coeff)])
        np.testing.assert_allclose(analytic,numeric,atol=2.e-8,rtol=1.e-7)
        pos=turn_motion.predict(self.net['motion'],tr.inputs(d,True),d['origin'])
        np.testing.assert_allclose(pos,turn_motion.integrate(obj.start,obj.step*2,obj.side))

    def test_drive_is_absent_from_nested_training(self):
        d=self.rows
        seen=[]
        def fit(subset,mask,*args):
            self.assertFalse(set(subset['route'][mask])&set(subset['route'][~mask]))
            seen.append(set(subset['route'][mask]))
            return {tr.models.FUSION:self.net}
        with patch.object(tr.models,'fit_fusion',side_effect=fit):
            result=tr.proposals(d,check)
            self.assertTrue(np.isfinite(result).all())
            self.assertEqual(len(seen),3)
        mask=np.arange(len(d['id']))<2
        with self.assertRaisesRegex(ValueError,'통째로'):
            evaluation.prepare(d,[(mask,self.net)],check)

    def test_turn_mass_and_reporting_common_support(self):
        np.testing.assert_allclose(tr._turn_mass(np.array([1,1,2])),[.25,.25,.5])
        d=self.rows
        pred={k:d['y'].copy() for k in tr.MODES}
        pred['combined'][0]=0.
        scores=evaluation.score(d,pred)
        self.assertEqual(scores['compared'],len(d['id'])-1)
        self.assertEqual(scores['current']['arc'],0.)
        self.assertGreater(scores['combined']['one'],0.)
        self.assertIn('joint.coverage',evaluation.flags(dict(joint=scores)))

    def test_geometry_thresholds_are_strict_and_directional(self):
        raw=self.rows
        d=tr.take(raw,slice(0,6))
        d['paired']=np.tile(np.column_stack((np.arange(1.,7.)*3.,np.zeros(6))),(6,1,1))
        signals=dict(solo=[.18,.19,.2,.2,-.2,.5],joint=[.15,.09,.1,-.1,-.1,.1])
        predictions={}
        for mode,offset in signals.items():
            base=d['paired'].copy()
            base[:,:,1]=np.array(offset)[:,None]
            new=base.copy()
            new[2,:,1]=0.
            new[4,:,1]*=-1.
            new[0,:,1]=.22
            predictions[mode]=dict(current=base,manual=base,combined=new)
        stats=evaluation.compare_paths(d,predictions)
        self.assertEqual(stats,dict(compared=6,current=3,manual=3,combined=3,gained=1,lost=1,reversed=1))

    def test_worlds_reproducible_and_replay_bounded(self):
        gen=corpus.windows(3100,2,check)
        self.assertEqual(set(gen),set(corpus.COMMON)|{'k5_state','k5_wheel'})
        self.assertEqual(gen['k5_wheel'].shape,(len(gen['id']),6))
        corrupt=gen['k5_state'].copy()
        corrupt[0,10]=409.5
        with self.assertRaises(ValueError):
            corpus.merge(None,dict(gen,k5_state=corrupt),4)
        self.assertEqual(len(set(gen['id'])),2)
        self.assertEqual(set(gen['id']%2),{0,1})
        with self.assertRaises(ValueError):
            corpus.windows(0,3,check)
        old=virtual(self.rows)
        new=virtual(self.rows,16)
        with self.assertRaisesRegex(ValueError,'조향 방식'):
            corpus.merge(old,gen,4)
        with self.assertRaises(ValueError):
            corpus.merge(old,old,12)
        self.assertEqual(set(corpus.merge(old,new,4)['id']),{18,19,20,21})
        with self.assertRaises(ValueError):
            corpus.merge(old,dict(new,paired=self.rows['paired']),12)

    def test_clock_mismatch_reuse_and_nonfinite_are_rejected(self):
        corpus.aligned(self.rows)
        for key,value in [('model_ns',self.rows['stamp_ns'][0]+8_000_001),
                          ('published_ns',self.rows['model_ns'][0]+50_000_000),
                          ('frame',self.rows['frame'][1]),('stamp_ns',0),('side',-1),
                          ('x',np.nan),('paired',np.inf),('id',3)]:
            d={k:v.copy() for k,v in self.rows.items()}
            d[key][0]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                corpus.aligned(d)


class Checkpoints(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home=Path(folder.name).resolve()/'K5-TurnLab'
        self.root=data.directory(self.home)
        self.root.mkdir()
        self.db=store.connection(self.root)
        self.addCleanup(self.db.close)
        self.d=examples()
        self.v=virtual(self.d)
        self.net=test_balance.network(test_balance.example())
        self.seed=data.digest(data.bytes_of(self.net))
        self.trainer=run.Trainer(self.home,dict(model=self.seed),{})
        self.signal=store.Signal(self.root)
        st=dict(seed=self.seed,cycle=10,best_at=8,best_count=1)
        self.st=store.commit(self.db,st,self.net,self.net,'init',{})
        self.signal.run=self.st

    def exercise(self,state):
        cases=[(f,self.net) for f in tr.models.groups(self.d['route'])]
        source=(self.d,cases,dict(seed=self.seed))
        sim=virtual(self.d,run.START)
        with (patch.object(corpus,'load',return_value=source),
              patch.object(corpus,'windows',return_value=sim),
              patch.object(tr,'proposals',side_effect=lambda rows,cb:rows['origin']),
              patch.object(run,'FIRST',6)):
            return self.trainer.step(self.db,state,self.net,self.signal)

    def test_no_overwrite_resume_and_corruption(self):
        before=self.db.execute('SELECT learner,winner FROM live').fetchone()
        self.assertTrue(self.trainer.due(self.st))
        st=self.exercise(self.st)
        self.assertNotIn('transfer_issue',st)
        self.assertEqual(before,self.db.execute('SELECT learner,winner FROM live').fetchone())
        self.assertEqual(st['cycle'],self.st['cycle'])
        self.assertEqual(st['winner'],self.st['winner'])
        self.assertEqual(self.db.execute('SELECT COUNT(*) FROM replay').fetchone()[0],0)
        self.assertFalse((self.root/'PC-후보.npz').exists())
        self.assertFalse(st['transfer']['enabled'])
        self.assertEqual(st['transfer']['mode'],run.RESEARCH)
        self.assertFalse(self.trainer.due(st))
        self.assertTrue(self.trainer.due(dict(st,cycle=st['cycle']+run.INTERVAL)))
        self.assertFalse(self.trainer.due(dict(st,best_count=0)))
        path=self.root/corpus.DIRECTORY/run.FILE
        data.atomic(path,b'interrupted')
        self.assertEqual(self.exercise(st),st)
        blob,bank=run.restore(self.db,st)
        self.assertEqual(path.read_bytes(),blob)
        self.assertEqual(len(bank['id']),48)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM log WHERE kind='transfer'").fetchone()[0],1)
        with self.assertRaises(ValueError):
            run.commit(self.db,self.st,problem='stale')
        with self.db:
            self.db.execute("UPDATE trajectory SET bank=X'00'")
        with self.assertRaises(ValueError):
            run.restore(self.db,st)
        blocked=self.exercise(st)
        self.assertIn('transfer_issue',blocked)
        self.assertEqual(st['transfer'],blocked['transfer'])
        self.assertEqual(path.read_bytes(),blob)

    def test_missing_evidence_keeps_simulator_and_pause_propagates(self):
        bad=self.trainer.step(self.db,self.st,self.net,self.signal)
        self.assertIn('transfer_issue',bad)
        self.assertNotIn('transfer',bad)
        self.assertEqual(bad['winner'],self.st['winner'])
        with patch.object(corpus,'load',side_effect=store.Stopped()),self.assertRaises(store.Stopped):
            self.trainer.step(self.db,bad,self.net,self.signal)

    def test_extension_hash_and_mask_must_match(self):
        raw=data.pack(**self.d)
        cache=self.root/corpus.DIRECTORY/corpus.EXAMPLES
        data.atomic(cache,raw)
        self.assertEqual(corpus._read(cache,data.digest(raw)),raw)
        with self.assertRaises(ValueError):
            corpus._read(cache,'0'*64)
        with self.assertRaises(ValueError):
            run.export(self.root,dict(weights=data.digest(raw),enabled=True,mode=run.RESEARCH),raw)

    def test_tampered_metadata_cannot_authorize_model(self):
        old=self.exercise(self.st)
        st=json.loads(data.encode(old))
        st['transfer']['enabled']=True
        with self.assertRaises(ValueError):
            run.restore(self.db,st)
        self.assertFalse(link.doc(self.root/corpus.DIRECTORY/run.RECEIPT)['enabled'])


if __name__=='__main__':
    unittest.main()
