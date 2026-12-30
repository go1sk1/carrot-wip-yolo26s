"""Paired geometry, publication provenance and stale display input boundaries."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import importlib.util
import io
import json
import select
import signal
import sys

from openpilot.selfdrive.turnlab import assist_contract as c,viewer,runtime
import test_assist_control as control


class Viewer(unittest.TestCase):
    def setUp(self):
        self.fx=control.Control();self.fx.make()
        self.sm=self.fx.sm;self.cfg=self.fx.h.cfg
        self.value=dict(schema=1,boot='boot',record=deepcopy(self.fx.payload['record']))
        self.observer=dict(role='observe',sha256='a'*64)
        self.polls=[];self.sm.update=lambda timeout:self.polls.append(timeout)
        self.feed=viewer.Feed(now=lambda:self.fx.now,sm=self.sm,boot='boot')

    def snapshot(self,**kwargs):
        def read(path,*args):
            return self.value if path==c.VIEW else self.observer
        with patch.object(c,'read_private',side_effect=read),patch.object(c,'profile',return_value=self.cfg):
            return self.feed.snapshot(**kwargs)

    def test_paired_paths_remain_numerically_unchanged_and_never_grant_control(self):
        before=deepcopy(self.value)
        value=self.snapshot()
        self.assertEqual(value['state'],'proposal')
        self.assertEqual(value['data']['native'],before['record']['native'])
        self.assertEqual(value['data']['proposed'],before['record']['shadow'])
        self.assertEqual(value['data']['peak_m'],before['record']['peak_m'])
        self.assertEqual(self.value,before)
        self.assertEqual(self.polls,[0])
        self.snapshot();self.assertEqual(self.polls,[0],'multiple readers must share one poll')

    def test_fast_reads_keep_new_measurements_and_batch_events_once_per_model(self):
        calls=[]
        self.feed.evidence=NS(sample=lambda now:calls.append(now) or {'schema':1})
        self.assertIn('events',self.snapshot(fast=True))
        for i in (1,2):
            self.fx.now+=20_000_000
            self.sm.logMonoTime['carState']=self.fx.now-1_000_000
            self.sm['carState'].steeringAngleDeg=2.5*i
            item=self.snapshot(fast=True)
            self.assertEqual(item['vehicle']['steering_deg'],2.5*i)
            self.assertEqual(item['state'],'instruments')
            self.assertIsNone(item['data'])
            self.assertNotIn('events',item)
            self.assertNotIn('comparison',item)
        self.assertEqual(self.polls,[0,0,0])
        self.assertEqual(len(calls),1)
        self.fx.now+=20_000_000
        self.sm.logMonoTime['modelV2']=self.fx.now-2_000_000
        self.assertIn('events',self.snapshot(fast=True))
        self.assertIn('events',self.snapshot())
        self.fx.now+=80_000_000
        self.assertIn('events',self.snapshot(fast=True))
        self.assertEqual(len(calls),4)

    def test_no_shift_comparison_preserves_diagnostics_without_an_orange_path(self):
        rec=self.value['record']
        rec.update(shadow=deepcopy(rec['native']),peak_m=0.,guide=0,
                   vote=dict(reason='road',proposal=0,raw=0,count=0,confirmed=0))
        s=self.snapshot()
        self.assertEqual(s['state'],'native')
        self.assertIsNone(s['data']['proposed'])
        self.assertEqual(s['comparison']['guide'],0)
        self.assertEqual(s['comparison']['request_status'],'road')
        self.assertEqual(s['data']['reason'],'road')
        self.assertEqual(rec['shadow'],rec['native'])

    def test_expired_decision_and_queued_proposal_do_not_claim_control(self):
        rec=self.value['record']
        rec.update(candidate_queued=True)
        s=self.snapshot()
        self.assertEqual(s['state'],'proposal')
        self.assertEqual(s['comparison']['request_status'],'queued')
        rec.update(candidate_queued=False,decision_ns=rec['published_ns']+73_000_000)
        self.fx.now=rec['decision_ns']+1_000_000
        s=self.snapshot()
        self.assertEqual(s['comparison']['decision_delay_ms'],73)
        self.assertEqual(s['comparison']['request_status'],'decision_expired')
        self.assertNotEqual(s['state'],'applied')

    def test_fast_feed_accepts_an_atomic_late_pair_once_and_does_not_freeze_the_next_blue_line(self):
        original=deepcopy(self.value)
        self.value={}
        with patch.object(viewer,'display_revision',side_effect=[(1,2),(1,2),(2,3),(2,3),(2,3)]):
            self.assertEqual(self.snapshot(fast=True)['reason'],'comparison_waiting')
            self.fx.now+=8_000_000
            self.assertEqual(self.snapshot(fast=True)['state'],'instruments')
            self.value=original
            self.fx.now+=8_000_000
            self.assertEqual(self.snapshot(fast=True)['state'],'proposal')
            self.assertEqual(self.snapshot(fast=True)['state'],'instruments')
            self.sm.logMonoTime['modelV2']+=40_000_000
            self.sm['modelV2'].frameId+=1
            self.fx.now+=40_000_000
            new=self.snapshot(fast=True)
            self.assertEqual(new['reason'],'comparison_waiting')
            self.assertEqual(new['data']['frame'],self.sm['modelV2'].frameId)
            self.assertIsNone(new['data']['proposed'])

    def test_10_ms_speed_and_angle_do_not_disguise_missing_controls(self):
        self.sm['carControl'].latActive=False
        self.sm.logMonoTime['carControl']=self.fx.now-5_000_000
        self.snapshot(fast=True)
        for i in range(1,5):
            self.fx.now+=10_000_000
            self.sm.logMonoTime['carState']=self.fx.now-1_000_000
            self.sm['carState'].steeringAngleDeg=-.7*i
            item=self.snapshot(fast=True)
            self.assertEqual(item['state'],'instruments')
            v=item['vehicle']
            self.assertAlmostEqual(v['steering_deg'],-.7*i)
            self.assertIs(v['lat_active'],False)
            self.assertEqual(v['control_valid_for_ms'],95-10*i)
        self.assertEqual(len(self.polls),5)
        self.sm.logMonoTime['carControl']=self.fx.now-101_000_000
        v=self.snapshot(fast=True)['vehicle']
        self.assertIsNone(v['lat_active'])
        self.assertEqual(v['control_valid_for_ms'],0)
        self.assertEqual(v['valid_for_ms'],99)

    def test_vehicle_published_during_poll_is_not_rejected_as_future(self):
        def arrive(_):
            self.fx.now+=2_000_000
            self.sm.logMonoTime['carState']=self.fx.now-1_000_000
        self.sm.update=arrive
        v=self.snapshot()['vehicle']
        self.assertEqual(v['valid_for_ms'],99)
        self.assertAlmostEqual(v['steering_deg'],self.sm['carState'].steeringAngleDeg)

    def test_only_published_matching_control_metadata_confirms_the_target(self):
        rec=self.value['record']
        trace=NS(active=True,status='control_target',frame=rec['frame'],modelMonoTime=rec['published_ns'],
                 weight=rec['weight'],side=1,mode=1,curvatureDelta=.001,pathPeakM=rec['peak_m'])
        self.sm['controlsState'].turnlabAssist=trace
        self.assertEqual(self.snapshot()['state'],'applied')
        for key,bad in (('frame',99),('modelMonoTime',rec['published_ns']+1),('weight','b'*64),
                        ('active',False),('status','mpc_candidate'),('mode',-1),('curvatureDelta',-.001)):
            old=getattr(trace,key);setattr(trace,key,bad)
            self.assertEqual(self.snapshot()['state'],'proposal',key)
            setattr(trace,key,old)
        self.sm['carState'].steeringPressed=True
        self.assertEqual(self.snapshot()['state'],'proposal')
        self.assertTrue(self.snapshot()['vehicle']['override'])

    def test_unsignalled_proposal_needs_explicit_inferred_control_provenance(self):
        from test_no_indicator import without_indicator
        without_indicator(self.fx)
        self.value['record']=deepcopy(self.fx.payload['record'])
        rec=self.value['record']
        value=self.snapshot()
        self.assertEqual(value['state'],'proposal')
        self.assertEqual(value['data']['indicator'],0)
        self.assertTrue(value['data']['direction_inferred'])
        trace=NS(active=True,status='control_target',frame=rec['frame'],modelMonoTime=rec['published_ns'],
                 weight=rec['weight'],side=1,mode=1,curvatureDelta=.001,pathPeakM=rec['peak_m'])
        self.sm['controlsState'].turnlabAssist=trace
        self.assertEqual(self.snapshot()['state'],'proposal')
        trace.directionInferred=True;trace.indicator=0
        self.assertEqual(self.snapshot()['state'],'applied')
        trace.indicator=1
        self.assertEqual(self.snapshot()['state'],'proposal')
        trace.indicator=0
        self.sm['carState'].leftBlinker=self.sm['carState'].rightBlinker=True
        self.assertEqual(self.snapshot()['state'],'proposal')

    def test_mismatched_boot_weight_frame_time_or_geometry_never_draws_a_proposal(self):
        original=deepcopy(self.value)
        variants=[]
        v=deepcopy(original);v['boot']='old-boot';variants.append(v)
        for key,bad in (('weight','b'*64),('source','scarab'),('capture_ns',1),('frame',True),('peak_m',.16)):
            v=deepcopy(original);v['record'][key]=bad;variants.append(v)
        v=deepcopy(original);v['record']['shadow'][1][1]+=.1;variants.append(v)
        v=deepcopy(original);v['record']['native'][2][0]=float('nan');variants.append(v)
        for v in variants:
            self.value=v;out=self.snapshot()
            self.assertEqual(out['state'],'native')
            self.assertIsNone(out['data']['proposed'])
        self.fx.now+=300_000_000
        out=self.snapshot();self.assertIsNone(out['data']);self.assertEqual(out['valid_for_ms'],0)

    def test_external_model_missing_profile_and_inactive_mode_are_explicit(self):
        self.sm['modelV2'].meta.cutinModelSha256='b'*64
        self.assertEqual(self.snapshot()['reason'],'not_internal')
        with patch.object(c,'read_private',side_effect=FileNotFoundError):
            self.assertEqual(self.feed.snapshot()['reason'],'profile_missing')
        self.sm['modelV2'].meta.cutinModelSha256=control.CD210
        with patch.object(c,'profile',side_effect=ValueError),patch.object(c,'read_private',side_effect=lambda p,*a:self.value if p==c.VIEW else self.observer):
            self.assertFalse(self.feed.snapshot()['enabled'])

    def test_display_write_failure_cannot_stop_assistance_or_change_a_record(self):
        original=deepcopy(self.value)
        with patch.object(runtime,'replace',side_effect=OSError('display unavailable')):
            self.assertFalse(runtime.display_snapshot(self.value['record'],'boot'))
            self.assertFalse(runtime.display_snapshot(None,'boot'))
        self.assertEqual(self.value,original)

    def test_worker_eof_invalid_command_and_idle_release_the_subscriber(self):
        previous=signal.getsignal(signal.SIGTERM)
        for command in ('','invalid\n','snapshot\n','live\n'):
            feed=NS(sm=object(),snapshot=lambda fast=False:dict(protocol=viewer.PROTOCOL,fast=fast))
            source,output=io.StringIO(command),io.StringIO()
            with patch.object(viewer,'Feed',return_value=feed),patch.object(sys,'stdin',source),patch.object(sys,'stdout',output),patch.object(select,'select',side_effect=[([source],[],[]),([],[],[])]):
                viewer.main()
            self.assertIsNone(feed.sm)
            self.assertEqual(signal.getsignal(signal.SIGTERM),previous)
            if command in ('snapshot\n','live\n'):
                self.assertEqual(json.loads(output.getvalue())['fast'],command=='live\n')
                self.assertEqual(json.loads(output.getvalue())['protocol'],viewer.PROTOCOL)
            else:
                self.assertEqual(output.getvalue(),'')

    def test_worker_broken_output_and_termination_release_the_subscriber(self):
        class Closed(io.StringIO):
            def write(self,value):raise BrokenPipeError()
        for terminated in (False,True):
            def snapshot():
                if terminated:raise SystemExit(0)
                return dict(protocol=viewer.PROTOCOL)
            feed=NS(sm=object(),snapshot=snapshot);source=io.StringIO('snapshot\n')
            with patch.object(viewer,'Feed',return_value=feed),patch.object(sys,'stdin',source),patch.object(sys,'stdout',Closed()),patch.object(select,'select',return_value=([source],[],[])):
                if terminated:
                    with self.assertRaises(SystemExit):viewer.main()
                else:viewer.main()
            self.assertIsNone(feed.sm)


@unittest.skipUnless(importlib.util.find_spec('aiohttp') is not None,'legacy Python HTTP backend is not installed')
class Http(unittest.IsolatedAsyncioTestCase):
    async def test_local_endpoints_are_read_only_bounded_and_serve_the_comparison(self):
        from aiohttp import web
        from aiohttp.test_utils import TestClient,TestServer
        path=Path(__file__).resolve().parents[2]/'carrot/server/features/turnlab.py'
        spec=importlib.util.spec_from_file_location('turnlab_view_routes',path)
        route=importlib.util.module_from_spec(spec);spec.loader.exec_module(route)
        app=web.Application();route.register(app)
        app['turnlab_view_feed']=NS(snapshot=lambda:dict(protocol=viewer.PROTOCOL,state='waiting',data=None))
        async with TestClient(TestServer(app)) as client:
            result=await client.get('/api/turnlab/info')
            self.assertTrue((await result.json())['read_only'])
            self.assertEqual(result.headers['Cache-Control'],'no-store')
            result=await client.get('/api/turnlab/state')
            self.assertIsNone((await result.json())['data'])
            self.assertEqual((await client.post('/api/turnlab/state',json={'control':True})).status,405)
            result=await client.get('/turnlab/')
            self.assertIn('v5 보정 제안 경로',await result.text())
            self.assertIn("connect-src 'self'",result.headers['Content-Security-Policy'])
            result=await client.get('/turnlab/assets/viewer.mjs')
            self.assertEqual(result.content_type,'text/javascript')
            self.assertEqual((await client.get('/turnlab/assets/assist_control.py')).status,404)


if __name__=='__main__':
    unittest.main()
