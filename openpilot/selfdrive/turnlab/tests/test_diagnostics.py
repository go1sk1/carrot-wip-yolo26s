"""The log must preserve source timestamps and never promote a plan to a command."""
import base64
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.turnlab import diagnostics as diag, runtime
import test_assist_control as control


class Diagnostics(unittest.TestCase):
    def test_offline_observer_summary_never_replaces_events_or_crosses_boot(self):
        messaging=NS(sub_sock=lambda k,conflate:k,recv_one_or_none=lambda k:None)
        reader=diag.Evidence(messaging,root=Path('/example'),boot='boot')
        report=dict(schema=1,boot='boot',role='closed_course',weight='a'*64,at=8_000_000_000,
                    model_outcomes={'history':12,'image_wait':3,'driver':1},candidate_requests=1,
                    observed_control_frames=0,unrelated='not part of the diagnostic')
        with patch.object(diag.contract,'read_private',return_value=report) as read:
            first=reader.sample(9_000_000_000)
            self.assertEqual(first['observer']['model_outcomes'],report['model_outcomes'])
            self.assertNotIn('unrelated',first['observer'])
            self.assertNotIn('observer',reader.sample(9_010_000_000))
            read.assert_called_once_with(Path('/example/status.json'),4096)
            self.assertNotIn('observer',reader.sample(10_000_000_000))
        for change in ({'boot':'another'},{'at':1},{'at':17_000_000_000},{'model_outcomes':{'a':-1}},
                       {'model_outcomes':{'a':'bad'}},{'schema':2},{'role':'other'}):
            reader=diag.Evidence(messaging,root=Path('/example'),boot='boot')
            with patch.object(diag.contract,'read_private',return_value=dict(report,**change)):
                result=reader.sample(9_000_000_000)
                self.assertNotIn('observer',result)
                self.assertEqual(result['controlsState'],[])

    def test_features_round_trip_without_entering_the_request(self):
        f={k:np.zeros(shape,dtype=np.float32 if k=='x' else float) for k,shape in
           zip(diag.FEATURES,((1,408),(1,6,2),(1,5),(1,8)))}
        f['x'][0,10]=42.123
        rec={'frame':41}
        with patch.object(runtime,'replace') as write:
            self.assertTrue(runtime.display_snapshot(rec,'b',f))
            data=write.call_args.args[1]
        self.assertNotIn('inputs',rec)
        for k,v in data['inputs'].items():
            np.testing.assert_array_equal(np.frombuffer(base64.b64decode(v['bytes']),v['type']).reshape(v['shape']),f[k])
        self.assertLess(len(runtime.encode(data)),16384)

    def test_path_scores_expose_only_valid_counts_without_hiding_older_status(self):
        messaging=NS(sub_sock=lambda k,conflate:k,recv_one_or_none=lambda k:None)
        counts=dict(predictions=31,prepared=18,shift_ge_1mm=0,scored=10,blocked=3,
                    dropped=1,errors=0,observed_targets=2)
        for change in ({},{'scored':-1},{'observed_targets':True},{'prepared':None}):
            report=dict(schema=1,boot='boot',role='closed_course',weight='a'*64,at=8_000_000_000,
                        model_outcomes={},candidate_requests=3,observed_control_frames=2,
                        path_audit=dict(counts,secret='ignored',**change))
            reader=diag.Evidence(messaging,root=Path('/example'),boot='boot')
            with patch.object(diag.contract,'read_private',return_value=report):
                summary=reader.sample(9_000_000_000)['observer']
                self.assertEqual(summary.get('path_audit'),None if change else counts)
                self.assertEqual(summary['candidate_requests'],3)

    def test_match_plan_by_frame_and_time(self):
        fx=control.Control();fx.make()
        rec=fx.payload['record']
        data=dict(frame=rec['frame'],model_ns=rec['published_ns'],capture_ns=rec['capture_ns'],weight=rec['weight'])
        with patch.object(diag.contract,'read_private',return_value=fx.payload):
            value=diag.comparison({'record':rec},data,'boot',fx.now)
            self.assertIsNotNone(value['mpc'])
            self.assertNotIn('active',value)
            for key in ('frame','model_ns','capture_ns'):
                self.assertIsNone(diag.comparison({'record':rec},dict(data,**{key:0}),'boot',fx.now)['mpc'])

    def test_burst_keeps_transient_target_and_invalid_rows(self):
        trace=NS(active=True,status='control_target',frame=52,modelMonoTime=1000,nativeDesiredCurvature=.01,
                 curvatureDelta=.0002,pathPeakM=.07,mode=1,side=1,indicator=0,directionInferred=True,weight='a'*64)
        t=NS(turnlabAssist=trace,curvature=.012,desiredCurvature=.0102)
        queue=[NS(logMonoTime=1002,valid=True,controlsState=t),NS(logMonoTime=1003,valid=False)]
        messaging=NS(sub_sock=lambda k,conflate:k,recv_one_or_none=lambda k:queue.pop(0) if queue and k=='controlsState' else None)
        result=diag.Evidence(messaging).sample(1010)
        self.assertEqual(result['controlsState'][0][0:6],[1002,.0102,.012,True,'control_target',52])
        self.assertEqual(result['controlsState'][1],[1003,None])
        self.assertEqual(result['carOutput'],[])
        json.dumps(result,allow_nan=False)

    def test_device_schema_fields(self):
        try:
            from openpilot.cereal import messaging
        except ImportError:
            self.skipTest('device messaging')
        for topic in diag.TOPICS:
            m=messaging.new_message(topic,valid=True)
            self.assertGreater(len(diag.row(topic,m)),2)
