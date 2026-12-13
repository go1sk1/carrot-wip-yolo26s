import asyncio
import copy
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from .control_application import SCHEMA, csv_blocks, snapshot
from .track_ui import add_routes


def sample(axis='lateral', stamp=100):
    return dict(formatVersion=1,scope='lateral_target_after_curvature_limit' if axis=='lateral' else 'longitudinal_target',
                sessionId='session-a',summarySessionId='session-a',sampleMonoTime=stamp,modelFrameId=10,
                nativeValue=.01,finalValue=.011,deltaValue=.001,valid=True,applied=True,
                sourceFrameId=9,sourceTimestampNs=50,requested=True,requestedValue=.002,
                reason='applied_to_control_target',requestReason='native_turn_lane_assist',
                lateralAccelerationDelta=.1,observedSeconds=10.,appliedSeconds=2.,peakAbsDelta=.001,
                sampleCount=1000,appliedSampleCount=200,speedMps=10.)


def remote():
    return dict(armed=True,session_id='session-a',application=dict(schema=SCHEMA,
        lateral=dict(fresh=True,age_ms=10,sample=sample()),
        longitudinal=dict(fresh=True,age_ms=10,sample=sample('longitudinal')),
        vehicle=dict(fresh=True,age_ms=5,valid=True,steeringAngleDeg=2.,aEgo=-.2)))


class ApplicationTests(unittest.TestCase):
    def test_notice_is_aged_from_change_and_never_crosses_sessions(self):
        value=remote()
        value['application']['notice']={'session_id':'session-a','label':'YOLO 조향 반영','age_ms':2200}
        self.assertEqual(snapshot(value,.5,True)['notice']['age_ms'],2700)
        self.assertNotIn('notice',snapshot(value,.8,True))
        self.assertNotIn('notice',snapshot(value,0,False))
        value['session_id']='new'
        self.assertNotIn('notice',snapshot(value,0,True))
        value.update(armed=False,session_id='session-a')
        self.assertNotIn('notice',snapshot(value,0,True))

    def test_separate_expiration_for_overlapping_detection_and_applied_change(self):
        value=remote()
        event=value['application']['notice']=dict(session_id='session-a',label='YOLO 조향 반영',age_ms=2800,cutin_age_ms=200)
        self.assertEqual(snapshot(value,.1,True)['notice']['cutin_age_ms'],300)
        self.assertEqual(snapshot(value,.3,True)['notice'],dict(session_id='session-a',label='끼어들기 감지',age_ms=500))
        event.update(age_ms=100,cutin_age_ms=2900)
        self.assertEqual(snapshot(value,.1,True)['notice'],dict(session_id='session-a',label='YOLO 조향 반영',age_ms=200))
        event['session_id']='other'
        self.assertNotIn('notice',snapshot(value,0,True))

    def test_applied_label_keeps_the_original_event_cause_and_legacy_fallback(self):
        value=remote()
        for old,new,expected in (
                ('YOLO 가속 완화 반영','커브 가속 완화','커브 가속 완화'),
                ('YOLO 가속 완화 반영','끼어들기 감속','끼어들기 감속'),
                ('YOLO 조향·가속 완화 반영','YOLO 조향·커브 가속 완화','YOLO 조향·커브 가속 완화'),
                ('YOLO 조향·가속 완화 반영','끼어들기 감속','끼어들기 감속'),
                ('끼어들기 감속 반영',None,'끼어들기 감속'),
                ('YOLO 가속 완화 반영',None,'YOLO 가속 완화 반영'),
                ('끼어들기 감지','끼어들기 감속','끼어들기 감지'),
                ('YOLO 조향 반영','끼어들기 감속','YOLO 조향 반영')):
            event=dict(session_id='session-a',label=old,age_ms=200,cutin_age_ms=50)
            if new is not None:
                event['display_label']=new
            value['application']['notice']=event
            notice=snapshot(value,.1,True)['notice']
            self.assertEqual(notice['label'],expected)
            self.assertEqual('cutin_age_ms' in notice,expected.startswith(('커브 ', 'YOLO ')))
            self.assertEqual(notice['age_ms'],300)
            self.assertEqual(event['label'],old)

    def test_curve_expiry_can_leave_a_newer_detection_only(self):
        value=remote()
        value['application']['notice']=dict(session_id='session-a',label='YOLO 가속 완화 반영',
            display_label='커브 가속 완화',age_ms=2900,cutin_age_ms=250)
        self.assertEqual(snapshot(value,.2,True)['notice'],dict(session_id='session-a',label='끼어들기 감지',age_ms=450))

    def test_turn_and_slowing_notices_keep_independent_deadlines(self):
        value=remote()
        n=value['application']['notice']=dict(session_id='session-a',label='YOLO 조향·가속 완화 반영',
            display_label='YOLO 조향·커브 가속 완화',age_ms=210,turn_age_ms=2750,speed_label='커브 가속 완화',
            speed_age_ms=210,cutin_age_ms=25)
        for direction in ('좌회전 보정','우회전 보정'):
            n['turn_label']=direction
            self.assertEqual(snapshot(value,.1,True)['notice'],dict(session_id='session-a',label=direction,
                age_ms=2850,speed_label='커브 가속 완화',speed_age_ms=310,cutin_age_ms=125))
            self.assertEqual(snapshot(value,.25,True)['notice'],dict(session_id='session-a',label='커브 가속 완화',
                age_ms=460,cutin_age_ms=275))
        n.update(turn_age_ms=210,speed_age_ms=2750,speed_label='끼어들기 감속')
        self.assertNotIn('speed_label',snapshot(value,.25,True)['notice'])
        self.assertEqual(snapshot(value,.25,True)['notice']['label'],'우회전 보정')
        n.update(turn_label='bad',turn_age_ms=True)
        self.assertEqual(snapshot(value,.1,True)['notice']['label'],'YOLO 조향·커브 가속 완화')

    def test_turn_only_and_cut_in_compatibility(self):
        value=remote()
        n=value['application']['notice']=dict(session_id='session-a',label='YOLO 조향 반영',age_ms=2800,
            turn_age_ms=2800,turn_label='좌회전 보정')
        self.assertEqual(snapshot(value,.1,True)['notice'],dict(session_id='session-a',label='좌회전 보정',age_ms=2900))
        self.assertNotIn('notice',snapshot(value,.2,True))
        n.update(label='끼어들기 감속 반영',speed_label='끼어들기 감속',age_ms=0,speed_age_ms=0)
        self.assertEqual(snapshot(value,.1,True)['notice']['speed_label'],'끼어들기 감속')
        self.assertEqual(snapshot(value,.2,True)['notice']['label'],'끼어들기 감속')
        n['session_id']='other'
        self.assertNotIn('notice',snapshot(value,0.,True))

    def test_no_telemetry_is_unknown_and_does_not_invent_zero_intervention(self):
        self.assertFalse(snapshot({},0.,True)['available'])
        value=snapshot(remote(),0.,False)
        self.assertFalse(value['available']);self.assertNotIn('lateral',value)

    def test_display_age_includes_transport_cache_and_rejects_old_session(self):
        source=remote();before=copy.deepcopy(source)
        self.assertTrue(snapshot(source,.2,True)['lateral']['fresh'])
        self.assertFalse(snapshot(source,.8,True)['lateral']['fresh'])
        source['session_id']='other'
        self.assertFalse(snapshot(source,0.,True)['lateral']['fresh'])
        source['armed']=False
        self.assertFalse(snapshot(source,0.,True)['lateral']['fresh'])
        self.assertEqual(before['application']['lateral']['age_ms'],10)
        self.assertEqual(source['application']['lateral']['age_ms'],10)

    def test_csv_deduplicates_unchanged_axis_and_preserves_clock_and_delta(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'track-events.jsonl';app=snapshot(remote(),0.,True)
            second=copy.deepcopy(app);second['lateral']['sample']['sampleMonoTime']=101
            records=[dict(kind='session_command',action='arm'),dict(kind='control_application',application=app),
                     dict(kind='control_application',application=second)]
            p.write_text(''.join(json.dumps(r)+'\n' for r in records)+'{"partial":',encoding='utf-8')
            data=b''.join(csv_blocks(p)).decode('utf-8-sig')
            rows=list(csv.DictReader(io.StringIO(data)))
            self.assertEqual(len(rows),3)
            self.assertEqual(rows[-1]['sampleMonoTime'],'101')
            self.assertEqual(rows[0]['deltaValue'],'0.001')
            self.assertEqual(rows[0]['sourceFrameId'],'9')
            self.assertEqual(rows[0]['scope'],'lateral_target_after_curvature_limit')
            self.assertNotIn('token',data)

    def test_strength_csv_keeps_saved_and_session_separate_and_legacy_unknown_blank(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'track-events.jsonl'
            app=snapshot(remote(),0.,True)
            levels=dict(saved=dict(steering=1,curve=-1,cutin=0),session=dict(steering=0,curve=0,cutin=0))
            app['longitudinal']['sample']['sessionId']='earlier'
            p.write_text(json.dumps(dict(kind='control_application',application=app,strength=levels))+'\n')
            rows=list(csv.DictReader(io.StringIO(b''.join(csv_blocks(p)).decode('utf-8-sig'))))
            self.assertEqual((rows[0]['saved_steering'],rows[0]['saved_curve'],rows[0]['session_steering']),('강','약','기본'))
            self.assertEqual(rows[1]['session_steering'],'')
            p.write_text(json.dumps(dict(kind='control_application',application=app))+'\n')
            self.assertNotIn('기본',b''.join(csv_blocks(p)).decode('utf-8-sig'))

    def test_download_is_read_only_and_ignores_path_parameters(self):
        async def run():
            with tempfile.TemporaryDirectory() as folder:
                p=Path(folder)/'track-events.jsonl'
                p.write_text(json.dumps(dict(kind='control_application',application=snapshot(remote(),0.,True)))+'\n')
                bridge=SimpleNamespace(event_path=p,status=lambda:{'armed':False})
                app=web.Application();add_routes(app,bridge)
                async with TestClient(TestServer(app)) as client:
                    response=await client.get('/api/track/applications.csv?path=/etc/shadow')
                    self.assertEqual(response.status,200)
                    self.assertEqual(response.headers['X-Recording-Scope'],'viewer-observed-control-samples')
                    self.assertIn('deltaValue',await response.text())
                    self.assertEqual((await client.post('/api/track/applications.csv')).status,405)
        asyncio.run(run())


if __name__=='__main__':unittest.main()
