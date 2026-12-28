"""Offline PC worker tests. No real crash, simulator, watcher, billing or vehicle."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import unittest
import hashlib

import auto_import as auto
import simulation_job as job
import simulation_link as link
import turn_models as tm

STAGE='모델 두 개의 SHA-256 확인 중'
CRASH=0xc0000005


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home=Path(tmp.name).resolve()
        self.sim=self.home/'K5-MetaDrive'
        self.sim.mkdir()
        self.folder=self.home/'학습결과'/'20010101-000000-000000'
        self.folder.mkdir(parents=True)
        self.file=self.folder/tm.FILES[tm.FUSION]
        self.file.write_bytes(b'test-only source')
        model=dict(file=self.file.name,sha256=link.sha(self.file),bytes=self.file.stat().st_size)
        self.info=dict(samples=10,turns=3,folds=3,automatic=True,manual=True,assist=0,routes=3,
                       models={tm.FUSION:model},records=[])
        auto.write_json(self.folder/'summary.json',self.info)
        self.parent=link.source(self.folder)
        self.report=self.sim/'test.html'
        self.report.write_bytes(b'unit test')
        self.v5=b'native format stub'
        self.digest=hashlib.sha256(self.v5).hexdigest()
        self.cmds=[]
        self.events=[]
        self.complete=False

    def save(self,corrupt=False):
        d=self.parent.motion_folder
        d.mkdir(parents=True,exist_ok=True)
        (d/('fusion_path_'+self.digest+'.npz')).write_bytes(b'!'+self.v5[1:] if corrupt else self.v5)
        auto.write_json(d/'current-v5.json',dict(format=5,sha256=self.digest,bytes=len(self.v5),
            result=self.folder.name,parent_sha256=self.parent.parent,manual=10,turns=3,views=13))

    def exercise(self,code=CRASH,*,second=0,stage=STAGE,error=False,cancelled=False,corrupt=False,
                 changed=False,save=True,before=None,valid=True,stop=False):
        def check():
            if stop and self.cmds:
                raise InterruptedError
        def spawn(exe,args):
            self.cmds.append(args)
            path=Path(args[args.index('--job')+1])
            if len(self.cmds)==1:
                if save:self.save(corrupt)
                if changed:auto.write_json(self.folder/'summary.json',dict(self.info,when='changed'))
                auto.write_json(path/'progress',dict(percent=50,message=stage,error=error,cancelled=cancelled))
                exit_code=code
            elif len(self.cmds)==2:
                exit_code=second
                self.complete=second==0
                data=dict(percent=50,message=STAGE)
                if self.complete:data.update(percent=100,report=str(self.report))
                auto.write_json(path/'progress',data)
            else:self.fail('more than one restart')
            return SimpleNamespace(returncode=exit_code,poll=lambda:exit_code)
        def ready(items):
            return {'url':self.report.as_uri()} if self.complete else None
        with (patch.object(link,'simulator',return_value=self.sim),
              patch.object(link,'installed',return_value=self.sim/'K5MetaDrive.exe'),
              patch.object(link,'reports',return_value=[]),patch.object(link,'standard',side_effect=ready),
              patch.object(job,'spawn',side_effect=spawn),
              patch.object(tm,'load',return_value={'motion':{}} if valid else {})):
            return job.standard(self.home,before or self.parent,check,lambda n,t:self.events.append(t))

    def test_resume_with_saved_path_and_hash_only(self):
        current=self.exercise()
        self.assertEqual(current.motion,self.digest)
        self.assertEqual(len(self.cmds),2)
        first,last=self.cmds
        self.assertIn('--train',first)
        self.assertNotIn('--train',last)
        self.assertEqual(last[last.index('--expect')+1],self.digest)
        self.assertEqual(last[last.index('--model')+1],'path')
        self.assertNotEqual(first[first.index('--job')+1],last[last.index('--job')+1])
        self.assertTrue(any('학습 없이' in s for s in self.events))

    def test_signed_exit_and_second_error_stop(self):
        with self.assertRaisesRegex(ValueError,'0xC0000005'):
            self.exercise(CRASH-(1<<32),second=CRASH)
        self.assertEqual(len(self.cmds),2)
        self.assertNotIn('--train',self.cmds[-1])

    def test_no_retry_on_existing_v5(self):
        self.save()
        with self.assertRaisesRegex(ValueError,'0xC0000005'):
            self.exercise(before=link.source(self.folder),save=False)
        self.assertEqual(len(self.cmds),1)
        self.assertNotIn('--train',self.cmds[0])

    def test_require_saved_model(self):
        with self.assertRaises(ValueError):
            self.exercise(save=False)
        self.assertEqual(len(self.cmds),1)

    def test_hash_mismatch_stops(self):
        with self.assertRaises(ValueError):
            self.exercise(corrupt=True)
        self.assertEqual(len(self.cmds),1)

    def test_changed_receipt_stops(self):
        with self.assertRaises(ValueError):
            self.exercise(changed=True)
        self.assertEqual(len(self.cmds),1)

    def test_valid_digest_but_not_v5(self):
        with self.assertRaisesRegex(ValueError,'경로 모델 형식'):
            self.exercise(valid=False)
        self.assertEqual(len(self.cmds),1)

    def test_never_retry_cancellation(self):
        with self.assertRaises(InterruptedError):
            self.exercise(cancelled=True)
        self.assertEqual(len(self.cmds),1)

    def test_operator_stop_overrides_recovery(self):
        with self.assertRaises(InterruptedError):
            self.exercise(stop=True)
        self.assertEqual(len(self.cmds),1)

    def test_other_failures_stay_visible(self):
        for kwargs in ({'stage':'다른 단계'},{'error':True},{'code':1},{'code':0}):
            with self.subTest(**kwargs):
                self.cmds.clear()
                with self.assertRaises(ValueError):
                    self.exercise(**kwargs)
                self.assertEqual(len(self.cmds),1)
