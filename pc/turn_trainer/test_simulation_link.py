"""Test local source selection, CLI isolation and observer job state transitions."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import auto_import as auto
import coach
import simulation_link as link
import simulation_review as review
import simulation_job as job
import turn_models as tm


class SimulatorLinkTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home=Path(self.tmp.name).resolve()
        self.store=self.home/'자동수집'
        self.name='20261227-213251-955148'
        self.folder=self.store/'학습결과'/self.name
        self.folder.mkdir(parents=True)
        auto.write_json(self.home/auto.PROFILE,dict(store=str(self.store),enabled=True))
        auto.write_json(self.store/auto.TRAIN,dict(result=self.name))
        self.model=self.folder/tm.FILES[tm.FUSION]
        self.model.write_bytes(b'test model')
        self.raw=self.store/'학습자료'/('a'*64+'.npz')
        self.raw.parent.mkdir()
        self.raw.write_bytes(b'test-only')
        self.entry=dict(file=self.model.name,bytes=self.model.stat().st_size,sha256=link.sha(self.model))
        self.summary=dict(version='1.12.0',models={tm.FUSION:self.entry},
                          routes=3,samples=61,turns=8,folds=3,manual=True,automatic=True,
                          records=[dict(mode='조향 보조 꺼짐',frames=9,source=[self.raw.stem,link.sha(self.raw)])],
                          assist=0,when='2026-12-27 21:32:51')
        auto.write_json(self.folder/'summary.json',self.summary)
        self.analysis=self.folder/'AI분석'/'analysis.json'

    def rank(self,name):
        self.analysis.parent.mkdir(exist_ok=True)
        f=self.analysis.parent/tm.CANDIDATES[tm.FUSION]
        f.write_bytes(b'tuned')
        item=dict(bytes=5,sha256=link.sha(f),file=f.name)
        data=dict(candidate=name,automatic=True,assist=0,turns=8,weights={tm.FUSION:item},source_version='1.12.0')
        auto.write_json(self.analysis,data)

    def test_requires_explicit_manual_provenance(self):
        for bad,value in (('assist',1),('automatic',False),('manual',False),('routes',1),('folds',0)):
            auto.write_json(self.folder/'summary.json',dict(self.summary,**{bad:value}))
            with self.assertRaises(ValueError):
                link.source(self.folder)
        self.summary['records'][0]['mode']='보조'
        auto.write_json(self.folder/'summary.json',self.summary)
        with self.assertRaises(ValueError):
            link.source(self.folder)

    def test_latest_does_not_scan_loose_models(self):
        self.assertEqual(self.folder,job.latest(self.home))
        auto.write_json(self.store/auto.TRAIN,dict(result='../other'))
        with self.assertRaises(ValueError):
            job.latest(self.home)

    def test_variant_selection(self):
        current=link.source(self.folder)
        cmd=job.sim_args(current,self.home,self.home)
        self.assertIn('--train',cmd)
        self.assertIn('base',cmd)
        self.assertIn(link.sha(self.model),cmd)
        self.rank(tm.FUSION)
        ai=link.source(self.folder)
        self.assertEqual(ai.kind,'candidate')
        self.assertNotEqual(ai.parent,current.parent)
        self.assertEqual(ai.sim_folder,self.folder)
        self.assertIn(ai.parent,job.sim_args(ai,self.home,self.home))
        self.model.write_bytes(b'bad')
        with self.assertRaises(ValueError):
            link.source(self.folder)

    def test_other_architecture_keeps_ranking_and_source(self):
        self.rank(tm.GRU)
        original=link.sha(self.analysis)
        s=link.source(self.folder)
        self.assertTrue(s.alternate)
        branch=link.simulation_source(s)
        self.assertTrue(branch.folder.is_relative_to(self.store))
        self.assertNotEqual(branch.folder,s.folder)
        self.assertEqual(branch.kind,'base')
        self.assertEqual(branch.parent,s.parent)
        self.assertEqual(branch.motion_folder,s.motion_folder)
        self.assertEqual(link.sha(self.model),link.sha(branch.folder/self.model.name))
        self.assertEqual(link.sha(self.analysis),original)
        self.assertFalse((branch.folder/'AI분석').exists())
        self.assertEqual(link.simulation_source(s),branch)
        (branch.folder/self.model.name).write_bytes(b'wrong')
        with self.assertRaises(ValueError):
            link.simulation_source(s)

    def test_rejects_invalid_input_cache(self):
        self.rank(tm.STATE)
        s=link.source(self.folder)
        self.raw.write_bytes(b'unrelated')
        with self.assertRaises(ValueError):
            link.simulation_source(s)
        self.assertFalse(s.sim_folder.exists())

    def test_provenance_for_retrained_model(self):
        s=link.source(self.folder)
        s.motion_folder.mkdir(parents=True)
        source=b'mock v5'
        sha=hashlib.sha256(source).hexdigest()
        f=s.motion_folder/('fusion_path_'+sha+'.npz')
        f.write_bytes(source)
        p=s.motion_folder/'current-v5.json'
        meta=dict(format=5,result=self.name,parent_sha256=s.parent,manual=61,turns=8,sha256=sha,bytes=len(source),views=12)
        auto.write_json(p,meta)
        new=link.source(self.folder)
        cmd=job.sim_args(new,self.home,self.home)
        self.assertNotIn('--train',cmd)
        self.assertIn('path',cmd)
        self.assertIn(sha,cmd)
        auto.write_json(p,dict(meta,parent_sha256='0'*64))
        with self.assertRaises(ValueError):
            link.source(self.folder)

    def test_shadow_settings_are_explicit_and_idempotent(self):
        self.assertFalse(job.settings(self.home))
        job.configure(self.home,True)
        with patch.object(job,'launch') as launch:
            job.resume(self.home)
            launch.assert_not_called()
            auto.write_json(self.home/link.SETTINGS,dict(enabled=True,after=''))
            with patch.object(coach,'enabled',return_value=True):
                auto.write_json(self.folder/coach.JOB,dict(state='key'))
                job.resume(self.home)
                launch.assert_not_called()
                self.rank(tm.FUSION)
                (self.analysis.parent/coach.REPORT).write_text('ok')
                job.resume(self.home)
                job.resume(self.home)
                launch.assert_called_once_with(self.home,'run',self.folder,automatic=True)
            job.configure(self.home,False)
            job.resume(self.home)
            self.assertEqual(launch.call_count,1)

    def test_cancel_preserves_previous_output(self):
        s=link.source(self.folder)
        s.output.mkdir(parents=True)
        file=s.output/job.HTML
        file.write_text('original',encoding='utf8')
        with patch.object(review,'study',side_effect=InterruptedError):
            self.assertEqual(job.worker(self.home,self.folder,'report'),2)
        self.assertEqual(file.read_text(encoding='utf8'),'original')
        self.assertEqual(job.status(self.home)['state'],'cancelled')
        self.assertFalse(job.active(self.home))

    def test_skip_when_verified_replay_exists(self):
        s=link.source(self.folder)
        report=dict(kind='v5',kph=18,paired=False,layout='auto',handoff='교차로 2 m 전',
                    runs={k:dict(valid=True) for k in link.SIDES})
        self.assertIsNone(link.standard([dict(report,paired=True)]))
        self.assertIsNone(link.standard([dict(report,kph=20)]))
        report['runs']['우회전']['valid']=False
        self.assertIsNone(link.standard([report]))
        report['runs']['우회전']['valid']=True
        with patch.object(link,'reports',return_value=[report]),patch.object(job,'spawn') as proc:
            self.assertIs(job.standard(self.home,s,lambda:None,lambda *_:None),s)
            proc.assert_not_called()

    def test_malformed_report_is_skipped(self):
        s=link.source(self.folder)
        p=self.home/'시뮬레이션결과'/self.name
        p.mkdir(parents=True)
        for item in (dict(meta=[]),dict(meta=dict(result=self.name)),dict(meta=None),{}):
            auto.write_json(p/'summary.json',item)
            self.assertEqual(link.reports(s,self.home),[])

    def test_no_remote_or_inline_injection(self):
        data={'name':'</script><script>window.hooked=true</script>'}
        self.assertNotIn('<',job.payload(data))
        self.assertEqual(json.loads(job.payload(data)),data)
        with self.assertRaises(ValueError):
            job.payload({'x':float('nan')})
        with self.assertRaises(ValueError):
            job.command(self.home,'sync-now',self.folder)
        cmd=job.command(self.home,'report',self.folder)
        self.assertNotIn('--sync-now',cmd)
        self.assertNotIn('--train',cmd)
        self.assertIn('--sim-report',cmd)

    def test_corrupt_angle_rows_do_not_silently_label(self):
        row=dict(wheel_deg=np.zeros(6),comma_deg=np.ones(6))
        review._verify_angle(row,dict(truth=[0.]*6,comma=[1.]*6))
        with self.assertRaises(ValueError):
            review._verify_angle(row,dict(truth=[3.]*6,comma=[1.]*6))

    def test_training_files_exclude_scored_drive(self):
        s=link.source(self.folder)
        with patch.object(review,'held_out') as hold:
            self.assertEqual(review.validation_files(s,{}),{})
            hold.assert_not_called()
        pred,fold=review.held_out({'route':np.array(['a','b']), 'id':np.arange(2),
                                   'paired':np.zeros((2,6,2))},2,lambda:None,lambda *_:None)
        self.assertEqual(set(pred),{'comma'})
        self.assertFalse(fold.any())
