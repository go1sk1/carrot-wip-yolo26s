"""A secondary fit is reproducible, resumable and has no promotion path."""
import copy
import sqlite3
import unittest
from unittest.mock import patch, Mock

import loop_field_fit as trial
import loop_store as store


class PairedFit(unittest.TestCase):
    def setUp(self):
        self.db=sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        self.state=dict(seed='seed',cycle=10,learner='main',winner='best',
                        transfer=dict(step=3,cycle=8,enabled=False,mode='pc-research-only',
                                      field=dict(source='source',mass=[1.],status='calibrated')))
        self.token=trial.occasion(self.state)
        self.assertIsNotNone(self.token)
        self.raw=b'secondary'
        self.receipt=dict(sha256=trial.data.digest(self.raw),mode=trial.MODE,enabled=False,
                          trial=self.token,updates=2,fitted_at=10)
        self.state['train']=dict(field_training=self.receipt)
        self.dev=dict(first=94,next=118,excluded=0,old=dict(n=24),
                      base=[dict(name='r',side=1)],test=[dict(name='r',side=1)],
                      steering=dict(new=dict(n=24,success=12,matched_ticks=310)),accepted=True)

    def test_once_per_verified_transfer(self):
        s=copy.deepcopy(self.state)
        s['field_review']=dict(trial=self.token)
        self.assertIsNone(trial.occasion(s))
        s['transfer']['step']+=1
        self.assertNotIn(trial.occasion(s),(None,self.token))
        for change in (dict(field={}),dict(enabled=True),dict(mode='simulation-only')):
            self.assertIsNone(trial.occasion(dict(s,transfer=dict(s['transfer'],**change))))
        self.assertIsNone(trial.occasion(dict(s,transfer_issue='incomplete')))
        self.assertIsNone(trial.occasion(dict(s,transfer=None)))

    def test_read_requires_matching_step_parent_and_bytes(self):
        with self.assertRaises(ValueError):
            trial.pending(self.db,self.state,self.token)
        with self.db:
            trial.persist(self.db,self.state,self.raw)
        with patch.object(trial.data,'read_model',return_value='cached') as read:
            self.assertEqual(trial.pending(self.db,self.state,self.token),('cached',self.receipt))
            read.assert_called_once_with(self.raw)
        self.assertIsNone(trial.pending(self.db,self.state,'another'))
        for change in (dict(cycle=11),dict(learner='other')):
            with self.assertRaises(ValueError):
                trial.pending(self.db,dict(self.state,**change),self.token)
        self.db.execute('UPDATE field_fit SET weights=?',(b'corrupt',))
        with self.assertRaises(ValueError):
            trial.pending(self.db,self.state,self.token)

    def test_failed_write_preserves_the_row(self):
        with self.db:
            trial.persist(self.db,self.state,self.raw)
        with self.assertRaises(ValueError),self.db:
            trial.persist(self.db,self.state,b'corrupt')
        with self.assertRaises(ValueError),self.db:
            self.receipt['enabled']=True
            trial.persist(self.db,self.state,self.raw)
        self.assertEqual(self.db.execute('SELECT primary_hash,weights FROM field_fit').fetchall(),
                         [('main',self.raw)])

    def test_resume_fits_only_the_secondary_from_the_original_replay(self):
        with self.db:
            trial.persist(self.db,self.state,self.raw)
        before=copy.deepcopy(self.state)
        check=Mock()
        with (patch.object(trial.data,'read_model',return_value='cached'),
              patch.object(trial.data,'bytes_of',return_value=b'next'),
              patch.object(trial.k5_field,'training_batches',return_value=('a','b',dict(samples=2))) as weight,
              patch.object(trial.fit,'fit',return_value=('new',100)) as fit):
            out,proof=trial.experiment(self.db,self.state,'main','bank','old','next',check)
            weight.assert_called_once_with(self.state,'old','next')
            fit.assert_called_once_with('cached','bank','a','b',11,check)
        self.assertEqual(out,b'next')
        self.assertEqual((proof['enabled'],proof['updates'],proof['fitted_at']),(False,3,11))
        self.assertEqual(before,self.state)

    def test_bad_or_overdue_trial_cannot_be_used_for_the_next_fit(self):
        with patch.object(trial.fit,'fit') as fit:
            for updates in (0,8,9):
                self.receipt['updates']=updates
                trial.persist(self.db,self.state,self.raw)
                with patch.object(trial.data,'read_model',return_value='cached'):
                    raw,proof=trial.experiment(self.db,self.state,None,None,None,None,None)
                self.assertIsNone(raw)
                self.assertIn('problem',proof)
                self.assertFalse(proof['enabled'])
            fit.assert_not_called()

    def test_legacy_receipt_and_pause(self):
        self.state['train']['field_training']=dict(samples=3)
        self.assertIsNone(trial.pending(self.db,self.state,self.token))
        with (patch.object(trial.k5_field,'training_batches',return_value=('a','b',dict(samples=2))),
              patch.object(trial.fit,'fit',side_effect=store.Stopped),
              self.assertRaises(store.Stopped)):
            trial.experiment(self.db,self.state,'main','bank','old','next',None)

    def test_no_promotion_even_if_the_secondary_wins(self):
        before=copy.deepcopy((self.state,self.dev))
        for losses in (1,0):
            def compare(kind,reference,old,new,signal):
                self.assertEqual((kind,old,new),('select','main','compared'))
                reference['base'][0]['steering']=dict(ticks=4)
                return dict(old=dict(n=24,success=12),new=dict(n=24,success=15),losses=losses),{}
            with patch.object(trial,'pending',return_value=('compared',self.receipt)):
                q=trial.review(self.db,self.state,'main',self.dev,None,compare,lambda result:[])
            self.assertEqual(q['problems'],['lost_course'] if losses else [])
            self.assertIs(q['enabled'],False)
            self.assertEqual(q['baseline'],'main')
            self.assertEqual(before,(self.state,self.dev))

    def test_non_reproduced_reference_is_not_scored(self):
        callback=Mock(return_value=(dict(old=dict(n=24,success=13),losses=0),{}))
        veto=Mock()
        with patch.object(trial,'pending',return_value=('compared',self.receipt)):
            q=trial.review(self.db,self.state,'main',self.dev,None,callback,veto)
        self.assertEqual(q['problems'],['unavailable'])
        self.assertFalse(q['enabled'])
        veto.assert_not_called()


if __name__=='__main__':
    unittest.main()
