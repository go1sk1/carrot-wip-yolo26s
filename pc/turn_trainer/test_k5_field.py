"""Regression tests for offline K5 covariates and intervention timing."""
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import k5_control as control
import k5_field as field
import k5_loss
import k5_records
import loop_data as data
import loop_transfer_run as run


def stream(n=150, requested=0., delivered=0.):
    t = (1_000+np.arange(n))*10_000_000
    unit = np.ones(n)
    states = np.column_stack([t-2e6,5.*unit,55.*unit,.16*unit,0.*unit,unit,unit])
    commands = np.column_stack([t,unit,requested*unit])
    outputs = np.column_stack([t-1e6,delivered*unit])
    return states,commands,outputs


class Field(unittest.TestCase):
    def test_no_lookahead_and_no_steering_labels(self):
        s,c,o = stream()
        mass,n,k,g = field._windows(s,c,o)
        self.assertEqual((n,k,g),(87,87,1))
        self.assertAlmostEqual(float(mass.sum()),1.)
        # A coincident output cannot become this command's previous torque.
        o[-1] = c[-1,0],1.
        np.testing.assert_array_equal(mass,field._windows(s,c,o)[0])
        self.assertEqual(field._windows(s[:63],c[:63],o[:63])[1],0)
        self.assertEqual(field._windows(s[:64],c[:64],o[:64])[1],1)
        s[:,5] = -1.
        self.assertEqual(field._windows(s,c,o)[1],0)

    def test_single_veto_and_gaps_restart_both_clocks(self):
        s,c,o = stream()
        for action in ('veto','short','gap','missing','nan','inactive'):
            a,b,d = s.copy(),c.copy(),o.copy()
            if action=='veto':
                a[80,-1] = 0.
            elif action=='short':
                a = np.insert(a,81,a[80],axis=0)
                a[81,0] += 1e6
                a[81,-1] = 0.
            elif action=='gap':
                b = np.delete(b,np.s_[78:83],axis=0)
            elif action=='missing':
                d = np.delete(d,np.s_[78:83],axis=0)
            elif action=='nan':
                a[80,1] = np.nan
            else:
                b[80,1] = 0.
            with self.subTest(action=action):
                self.assertLess(field._windows(a,b,d)[1],30)

    def test_timing_guard_never_uses_the_next_state(self):
        states,commands,_ = stream()
        # k5_records stores the prevalidated permission in column four.
        states = states[:,[0,1,2,3,6,5,4]]
        states[77,4] = 0.
        stop = int(states[77,0])
        ticks = np.array([stop-1,stop,stop+299_999_999,stop+300_000_000],np.int64)
        np.testing.assert_array_equal(k5_records.clear_history(states,ticks),[True,False,False,True])
        gap = np.delete(states,np.s_[94:103],axis=0)
        self.assertFalse(k5_records.clear_history(gap,commands[115:116,0])[0])

    def test_slew_and_rounded_output_are_part_of_the_probe(self):
        mass,n,k,g = field._windows(*stream(requested=.8))
        self.assertEqual((n,k,g),(87,0,0))
        self.assertEqual(mass.sum(),0.)
        self.assertEqual(control.limit_torque(410,0),3)
        s,c,o = stream()
        s[:,1] = 22.
        self.assertEqual(field._windows(s,c,o)[1],0)

    def test_winner_and_held_labels_are_not_inputs(self):
        s,_,_ = stream(16)
        rows = dict(id=np.arange(16)//2,x=np.zeros((16,408)),y=np.ones((16,6,2)))
        rows['x'][:,8:12] = s[:,[1,3,2,5]]
        rows['x'][8:,9:12] *= -1.
        mass = field._windows(*stream())[0]
        profile = dict(status='calibrated',mass=mass.tolist(),groups=4)
        gain = field.weights(rows,profile)
        rows['y'][:] = np.nan
        np.testing.assert_array_equal(field.weights(rows,profile),gain)
        self.assertTrue(np.all((.5<=gain)&(gain<=2.)))
        self.assertGreater(gain[0],gain[-1])
        np.testing.assert_array_equal(field.weights(rows,None),1.)
        with self.assertRaises(ValueError):
            field.weights(rows,dict(profile,mass=[-1.]))

    def test_exclude_training_drive_and_latest_third(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp).resolve()
            root = home/'자동수집'
            root.mkdir()
            entries = {}
            for route,start in [('trial',0),('learn',100)]:
                for i in range(9):
                    key = route+'--'+str(i)
                    entries[key] = dict(kind='on',meta={'rlog.zst':[12,start+i]},
                                        sha256={'rlog.zst':hashlib.sha256(key.encode()).hexdigest()})
            path = root/'수집목록.json'
            path.write_text(json.dumps(entries),encoding='utf8')
            _,_,keys,proof = field.select(home,['learn'])
            self.assertEqual(keys,['trial--'+str(i) for i in range(6)])
            self.assertEqual(proof['held'],3)
            self.assertIsNone(field.select(home,['trial','learn']))
            entries['trial--1']['sha256'] = entries['learn--5']['sha256']
            path.write_text(json.dumps(entries),encoding='utf8')
            with self.assertRaises(ValueError):
                field.select(home,['learn'])

    def test_tied_torque_loss_can_never_qualify_the_experiment(self):
        zeros = np.zeros(3)
        points = np.array([[1.,1.],[.95,.95],[.9,.9]])
        scores = {70:dict(angle=zeros,path=zeros,loss=zeros,full=zeros,slew=zeros,motion=zeros)}
        virt = dict(angle=-np.ones(3),path=-np.ones(3),loss=-np.ones(3),
                    full=zeros,slew=zeros,motion=np.full(3,3))
        self.assertEqual(k5_loss.field_experiment(scores,points,points,virt),2)
        self.assertEqual(k5_loss.choose(scores,points,virt),(0,False))
        scores[70]['loss'] = np.array([0.,0.,1.e-10])
        self.assertEqual(k5_loss.field_experiment(scores,points,points,virt),0)

    def test_field_file_requires_independent_hash_and_disabled_mode(self):
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.execute('CREATE TABLE field_trial (id INTEGER PRIMARY KEY,digest TEXT,weights BLOB)')
        blob = b'separate'
        detail = dict(field_weights=data.digest(blob),enabled=False,mode=run.RESEARCH)
        db.execute('INSERT INTO field_trial VALUES(1,?,?)',(detail['field_weights'],blob))
        with patch.object(data,'read_model') as load:
            self.assertEqual(run.experiment(db,detail),blob)
            load.assert_called_once_with(blob)
        with self.assertRaises(ValueError):
            run.experiment(db,dict(detail,enabled=True))
        db.execute("UPDATE field_trial SET weights=X'00'")
        with self.assertRaises(ValueError):
            run.experiment(db,detail)

    def test_main_fit_is_bounded_and_never_compounds_replay_weights(self):
        s,_,_ = stream(15)
        x = np.zeros((15,408),np.float32)
        x[:,8:12] = s[:,[1,3,2,5]]
        x[6:12,9:12] *= -1.
        x[12:,9] = 0.
        labels = np.arange(15)
        batch = dict(x=x,y=labels,weight=np.full(15,2.,np.float32))
        m = field._windows(*stream())[0]
        profile = dict(status='calibrated',mass=m.tolist(),groups=4)
        transfer = dict(enabled=False,mode=run.RESEARCH,cycle=44,field=profile)
        state = dict(transfer=transfer)
        old,new,counts = field.training_batches(state,batch,batch)
        self.assertEqual(counts,dict(samples=24,raised=12,lowered=12,cycle=44))
        self.assertIs(old['y'],labels)
        self.assertEqual(new['weight'].dtype,np.float32)
        np.testing.assert_allclose(new['weight'][:6],1.+np.sqrt(1.01/.51),rtol=1e-6)
        np.testing.assert_allclose(new['weight'][6:12],1.5)
        np.testing.assert_allclose(new['weight'][12:],2.)
        np.testing.assert_array_equal(old['weight'],new['weight'])
        np.testing.assert_array_equal(batch['weight'],2.)
        np.testing.assert_array_equal(field.training_batches(state,None,batch)[1]['weight'],new['weight'])
        for invalid in ({},dict(transfer=transfer,transfer_issue={'problem':'stale'}),
                        dict(transfer=dict(transfer,enabled=True)),
                        dict(transfer=dict(transfer,field={'status':'insufficient'}))):
            untouched,stored,detail = field.training_batches(invalid,batch,batch)
            self.assertIs(untouched,batch)
            self.assertIs(stored,batch)
            self.assertIsNone(detail)

    def test_atomic_experiment_is_separate_and_fails_closed_on_replacement(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(data,'read_model'):
            db = run.store.connection(Path(tmp).resolve())
            try:
                state = dict(cycle=70,seed='s',learner='learner',winner='winner')
                db.execute('INSERT INTO live VALUES(1,?,?,?)',(json.dumps(state),b'a',b'b'))
                db.commit()
                blob,bank,other = b'main',b'bank',b'alternative'
                detail = dict(cycle=70,prior='winner',mode=run.RESEARCH,enabled=False,
                              weights=data.digest(blob),bank=data.digest(bank),field_weights=data.digest(other))
                args = dict(result=detail,weights=blob,bank=bank)
                with self.assertRaises(ValueError):
                    run.commit(db,state,field_weights=b'bad',**args)
                updated = run.commit(db,state,field_weights=other,**args)
                self.assertEqual(run.experiment(db,updated['transfer']),other)
                self.assertEqual(db.execute('SELECT learner,winner FROM live').fetchone(),(b'a',b'b'))
                with self.assertRaises(ValueError):
                    run.commit(db,state,field_weights=other,**args)
                second = dict(detail)
                del second['field_weights']
                restored = run.commit(db,updated,result=second,weights=blob,bank=bank)
                self.assertIsNone(run.experiment(db,restored['transfer']))
                self.assertEqual(db.execute('SELECT COUNT(*) FROM field_trial').fetchone()[0],0)
                self.assertEqual(db.execute('SELECT learner,winner FROM live').fetchone(),(b'a',b'b'))
            finally:
                db.close()
