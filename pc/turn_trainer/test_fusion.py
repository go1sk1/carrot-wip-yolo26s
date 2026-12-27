"""Public fixtures only: CAN truth, independent folds, missing calibration and saved experts."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import tempfile
import tkinter as tk
import unittest
from unittest.mock import patch

import numpy as np

import archive
import experiments
import pipeline
import steering
import trajectory as mlp
import turn_models as tm
import turnlab


def nothing(*args):
    pass


def samples():
    # Each trip covers entry and rotation. The measured angle sign is opposite
    # the internal right-positive state. Comma is deliberately an awful oracle.
    rng=np.random.default_rng(77)
    rows=[]
    for drive in range(3):
        for k in range(6):
            x=rng.normal(0,.1,408).astype(np.float32)
            x[9]=x[5]=.24 if k>2 else 0.
            x[10]=77.
            rows.append(dict(route=str(drive),key=str(drive),side='우회전',x=x,sec=(k-2)*.2,
                states=np.tile(x[:24],(4,1)),images=np.zeros((4,24,48),np.uint8),
                origin=np.zeros((6,2)),y=rng.normal(size=(6,2)),manual=True,
                wheel_deg=np.full(6,-77.),comma=np.ones((6,2))*22,comma_deg=np.full(6,25.)))
    return rows


class Labels(unittest.TestCase):
    def test_can_sign_and_alignment(self):
        t=np.arange(0,5,.01)
        state=np.stack([t,0*t+4,0*t,-5*t,0*t],axis=1)
        np.testing.assert_allclose(steering.measured(state,.985),5*(.985+np.r_[0.,mlp.TIMES]))
        self.assertIsNone(steering.measured(state,2.))
        self.assertIsNone(steering.measured(np.delete(state,range(130,140),axis=0),1.))
        state[200,3]=np.nan
        self.assertIsNone(steering.measured(state,1.))

    def signals(self):
        s=steering.Signals()
        s.vehicle=(1600.,2.8,1.4,0.,100000.,100000.)
        s.settings=(100.,0.)
        s.history=[(980_000_000,True,15.,1.,1.,0.,.5),
                   (1_000_001_000,True,28.,1.,9.,0.,.5)]
        tt=np.linspace(0,4,33)
        s.forecasts[12]=(31,10**9,np.array([tt,tt*0+4.,tt,tt/10.]))
        s.finish()
        return s

    def test_comma_equivalent_uses_past_calibration_and_predicted_speed(self):
        s=self.signals()
        value=s.compare(12,1_003_000_000,31,10**9)
        expected=1.-np.degrees((mlp.TIMES+.003)/10./4.*15.*2.8)
        np.testing.assert_allclose(value,expected)
        self.assertEqual(steering.effective_ratio(15.,87.,0.),13.05)
        self.assertEqual(steering.effective_ratio(15.,87.,145.),14.5)
        s.forecasts[12][2][3]*=-1
        np.testing.assert_allclose(s.compare(12,1_003_000_000,31,10**9),2.-expected)

    def test_missing_invalid_and_out_of_sync_signals(self):
        s=self.signals()
        for arg in [(11,10**9,31,10**9),(12,10**9,42,10**9),
                    (12,10**9+20_000_001,31,10**9),(12,10**9,31,10**9-1)]:
            self.assertTrue(np.isnan(s.compare(*arg)).all())
        for field,value in [('vehicle',None),('settings',None),('history',[]),
                            ('history',[(100,True,15.,1.,0.,0.,.5)]),
                            ('history',[(999_000_000,False,15.,1.,0.,0.,.5)]),
                            ('history',[(999_000_000,True,15.,1.,0.,float('nan'),.5)])]:
            s=self.signals()
            setattr(s,field,value)
            s.finish()
            self.assertTrue(np.isnan(s.compare(12,10**9,31,10**9)).all())
        s=self.signals()
        s.forecasts[12][2][1]=0
        self.assertTrue(np.isnan(s.compare(12,10**9,31,10**9)).all())

    def test_wire_projection_velocity_yaw_and_live(self):
        s=steering.Signals()
        ev=archive.SCHEMA.Event.new_message(logMonoTime=999_000_000)
        lp=ev.init('liveParameters')
        lp.valid=lp.sensorValid=lp.posenetValid=True
        lp.steerRatio=13.
        lp.stiffnessFactor=1.
        s.observe('liveParameters',ev)
        self.assertTrue(s.history[-1][1])
        ev=archive.SCHEMA.Event.new_message(logMonoTime=1_030_000_000)
        m=ev.init('modelV2')
        m.frameId=13
        m.frameIdExtra=11
        m.timestampEof=10**9
        m.velocity.t=m.orientationRate.t=np.linspace(0,10,33).tolist()
        m.velocity.x=[6.]*33
        m.orientationRate.z=[.18]*33
        s.observe('modelV2',ev)
        self.assertEqual(s.forecasts[11][:2],(13,10**9))


class Fusion(unittest.TestCase):
    def test_desktop_switches_between_auto_and_manual_without_starting_a_watcher(self):
        with tempfile.TemporaryDirectory() as td:
            home=Path(td)
            store=home/'auto'
            folder=store/'학습결과'/'20261227-170000-000000'
            folder.mkdir(parents=True)
            for f in ('결과.html',*tm.FILES.values()):
                (folder/f).touch()
            scores={k:[2.]*6 for k in (*tm.KEYS.values(),'comma')}
            info=dict(version=pipeline.VERSION,when='2026-12-27',full=scores,
                      comparison=dict(scores,samples=25,wheel_common={'fusion':[19.]*6}),
                      routes=2,folds=2,turns=2,samples=25,left=1,assist=0)
            (folder/'summary.json').write_text(json.dumps(info),encoding='utf-8')
            turnlab.auto.write_json(home/turnlab.auto.PROFILE,dict(enabled=False,store=str(store)))
            try:
                root=tk.Tk()
            except tk.TclError as exc:
                self.skipTest(str(exc))
            root.withdraw()
            try:
                with patch.object(turnlab.auto,'launch') as launch:
                    ui=turnlab.Window(root,home)
                    self.assertEqual(ui.folder,folder)
                    self.assertEqual([x['text'] for x in ui.metric],['2.00 m']*4)
                    self.assertIn('19.0°',ui.summary['text'])
                    ui.source.current(1)
                    ui.refresh_result(force=True)
                    self.assertIsNone(ui.info)
                    ui.source.current(0)
                    ui.refresh_result(force=True)
                    self.assertEqual(ui.folder,folder)
                    launch.assert_not_called()
            finally:
                root.destroy()

    def test_manual_labels_paired_exclusions_and_angle_sign(self):
        rows=samples()
        rows[0]['comma_deg'][1]=np.nan
        rows[1]['comma'][:]=np.nan
        nets,summary=pipeline.fit(rows,nothing,nothing)
        self.assertEqual(set(nets),set(tm.NAMES))
        self.assertEqual(summary['comparison']['samples'],17)
        self.assertEqual(summary['full']['wheel_samples'],16)
        self.assertEqual(summary['full']['wheel_common']['comma'],[102.]*6)
        self.assertEqual(summary['full']['wheel_common']['fusion'],[0.]*6)
        self.assertTrue(all(r['fold']>0 for r in rows))
        self.assertTrue(all(r['blend']>=.55 if r['x'][9]==0. else r['blend']<=.35 for r in rows))
        self.assertEqual(sum(v['samples'] for v in summary['by_phase'].values()),18)

    def test_only_training_drives_and_earlier_signals_affect_estimate(self):
        a=samples()
        b=copy.deepcopy(a)
        for r in b[:6]:
            r['y']*=2.
            r['wheel_deg']+=80.
            r['comma'][:]=0
            r['comma_deg'][:]=440.
            r['sec']+=8
        for rows in (a,b):
            pipeline.fit(rows,nothing,nothing)
        for x,y in zip(a[:6],b[:6]):
            for k in ('motion','pred','seq','fusion','blend'):
                np.testing.assert_allclose(x[k],y[k])
            for k in tm.KEYS.values():
                np.testing.assert_allclose(x['wheel_predictions'][k],y['wheel_predictions'][k])

    def test_no_inner_split_uses_prior_and_roundtrip(self):
        rows=samples()[:6]
        nets,report=pipeline.fit(rows,nothing,nothing,True)
        self.assertEqual(report['folds'],0)
        self.assertIsNone(report['full']['fusion'])
        self.assertIsNone(report['full']['wheel']['fusion'])
        np.testing.assert_equal(nets[tm.FUSION]['gate'],tm.PRIOR)
        data=tm.pack(rows)
        with tempfile.TemporaryDirectory() as td:
            report=tm.verify(Path(td),nets,data)
            self.assertTrue(all(r['wheel'] for r in report.values()))
            saved=tm.load(tm.FUSION,Path(td)/'fusion.npz')
            f=tm.inputs(data,slice(None))
            self.assertFalse({'wheel_deg','y','route','sec'} & f.keys())
            camera=tm.predict(tm.VISION,saved['visual'],f)[0]
            vehicle=tm.predict(tm.STATE,saved['vehicle'],f)[0]
            weight=tm.contribution(saved,f['x'])[:,None,None]
            np.testing.assert_allclose(tm.predict(tm.FUSION,saved,f)[0],weight*camera+(1.-weight)*vehicle)
            f['x'][:,24:]+=17.
            np.testing.assert_allclose(tm.predict(tm.STATE,saved['vehicle'],f)[0],vehicle)
            saved['gate'][0]=np.nan
            file=Path(td)/'bad.npz'
            tm.save(tm.FUSION,file,saved)
            with self.assertRaises(ValueError):
                tm.load(tm.FUSION,file)

    def test_assisted_data_cannot_become_manual_truth(self):
        rows=samples()
        rows[3]['manual']=False
        nets,report=pipeline.fit(rows,nothing,nothing)
        self.assertFalse(report['steering_truth'])
        self.assertNotIn('wheel_head',nets[tm.VISION])
        self.assertNotIn('wheel',report['full'])

    def test_no_steering_regression_for_improvement(self):
        old={k:dict(turns=4,errors_m=[1.,2.,3.],wheel_mae_deg=[20,30,40])
             for k in ('left','right','all')}
        new=copy.deepcopy(old)
        new['all']['errors_m'][-1]=2.7
        self.assertTrue(experiments.improves(old,new))
        new['left']['wheel_mae_deg'][-1]+=1
        self.assertFalse(experiments.improves(old,new))

    def test_previous_report_and_incomplete_upgrade(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for stamp,v in [('20261226','1.5.0'),('20261227',pipeline.VERSION)]:
                p=root/stamp
                p.mkdir()
                (p/'summary.json').write_text(json.dumps({'version':v}))
                for f in ('결과.html','cnn_gru.npz','turn_model.npz'):
                    (p/f).touch()
            self.assertEqual(turnlab.latest(root)[0].name,'20261226')
            for f in ('vehicle_mlp.npz','fusion.npz'):
                (p/f).touch()
            self.assertEqual(turnlab.latest(root)[0].name,'20261227')


if __name__=='__main__':
    unittest.main()
