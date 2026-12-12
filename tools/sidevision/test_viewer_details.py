import asyncio
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
from aiohttp.test_utils import TestClient,TestServer
from tools.sidevision import live,viewer_details as details
from tools.sidevision.wifi_view import application,Preview


class ProbeTests(unittest.TestCase):
    def test_update_probe_keeps_versions_and_stage_without_private_identifiers(self):
        value={'active':'2026.12.12.11','transaction':None,'completion':{'stage':'waiting','version':'2026.12.12.11',
               'error':'stationary_required','boot_id':'private','request_id':'private','comma_command':{'data':'private'}}}
        with patch.object(details,'read_bounded',return_value=json.dumps(value).encode()):
            result=details.update_probe(Path('/unused'))
        self.assertEqual(result['selected'],'2026.12.12.11')
        self.assertEqual(result['stage'],'waiting')
        self.assertTrue(result['comma_command_acknowledged'])
        self.assertNotIn('private',json.dumps(result))
        with patch.object(details,'read_bounded',side_effect=OSError):
            self.assertFalse(details.update_probe(Path('/unused'))['available'])

    def test_schedule_read_does_not_require_initialized_detector(self):
        raw={'schedule_id':'expected','owner_pid':123,'updated':10,'enabled':True,'frames':21}
        with patch.object(details,'read_bounded',return_value=json.dumps(raw).encode()), \
             patch.object(Path,'is_symlink',return_value=False),patch.object(Path,'is_file',return_value=True), \
             patch.object(details.os,'kill') as kill:
            result=details.schedule_probe(Path('/fixed'),'expected',lambda:10.2)
        self.assertEqual(result['file_state'],'readable');self.assertTrue(result['identity_matches'])
        self.assertTrue(result['owner_alive']);self.assertEqual(result['age_ms'],200)
        kill.assert_called_once_with(123,0)

    def test_missing_permission_and_identity_mismatch_are_distinct(self):
        with patch.object(Path,'is_symlink',return_value=False),patch.object(Path,'is_file',return_value=False):
            for error,state in [(FileNotFoundError(),'missing'),(PermissionError(),'permission_denied')]:
                with patch.object(details,'read_bounded',side_effect=error):
                    self.assertEqual(details.schedule_probe('/fixed','id',lambda:1)['file_state'],state)
            with patch.object(details,'read_bounded',return_value=b'{"schedule_id":"other"}'):
                self.assertFalse(details.schedule_probe('/fixed','id',lambda:1)['identity_matches'])

    def test_service_probe_has_fixed_read_only_argv_and_timeout(self):
        run=Mock(return_value=SimpleNamespace(returncode=0,stdout='NRestarts=2\nMemoryCurrent=300\nSecret=hidden\n'))
        result=details.service_probe(run)
        self.assertEqual(result,{'available':True,'NRestarts':'2','MemoryCurrent':'300'})
        args,kwargs=run.call_args
        self.assertEqual(args[0][:3],['systemctl','show',details.UNIT])
        self.assertEqual(kwargs['timeout'],2);self.assertNotIn('shell',kwargs)

    def test_service_probe_failure_and_memory_events_are_explicit(self):
        self.assertEqual(details.service_probe(Mock(side_effect=FileNotFoundError())),{'available':False})
        with patch.object(details,'read_bounded',return_value=b'low 0\nhigh 3\nmax 8\noom 1\noom_kill 1\n'):
            self.assertEqual(details.memory_events(),{'high':3,'max':8,'oom':1,'oom_kill':1})

    def test_log_tail_filters_boot_unit_and_secrets(self):
        rows=[{'boot_id':'old','unit':details.UNIT,'message':'old failure'},
              {'boot_id':'0123456789abcdef0123456789abcdef','unit':'other','message':'unrelated'},
              {'boot_id':'0123456789abcdef0123456789abcdef','unit':details.UNIT,'message':'token=secret-value observer exited'},
              {'boot_id':'0123456789abcdef0123456789abcdef','transport':'kernel','message':'oom-kill: killed process 123'}]
        data=b'\n'.join(json.dumps(r).encode() for r in rows)
        stream=io.BytesIO(data);stream.fileno=lambda:999
        path=Path('/fixed/diagnostics/events-12345678901234567890-1234abcd.jsonl')
        with patch.object(Path,'is_symlink',return_value=False),patch.object(Path,'iterdir',return_value=iter([path])), \
             patch.object(Path,'open',return_value=stream),patch.object(details.os,'fstat',return_value=SimpleNamespace(st_size=len(data))):
            result=details.recent_events('/fixed','0123456789abcdef0123456789abcdef')
        text=json.dumps(result)
        self.assertEqual(len(result),2);self.assertNotIn('secret-value',text)
        self.assertNotIn('old failure',text);self.assertNotIn('unrelated',text)


class Reply:
    status=200
    def __init__(self,value):self.value=value
    async def __aenter__(self):return self
    async def __aexit__(self,*_):pass
    def raise_for_status(self):pass
    async def json(self):return self.value


class Input:
    onroad=True
    def get(self,url,**_):
        if url.endswith('/api/vision_test/status'):
            return Reply({'device':{'is_onroad':self.onroad,'is_offroad':not self.onroad,'carrot_vision_enabled':True}})
        if url.endswith('/api/egpu/model'):
            return Reply({'ok':True,'jetlink':{'state':'ready','fresh':True,'active':self.onroad}})
        return Reply({})


class TraceTests(unittest.TestCase):
    def test_trace_records_silent_missing_lock_without_changing_gpu_policy(self):
        obj=live.Observer.__new__(live.Observer)
        obj.args=SimpleNamespace(endpoint='http://fake',cooperative_schedule=Path('/fixed'))
        obj.gpu_admission=SimpleNamespace(update=lambda _:None)
        obj.offroad_since=None;obj.preparation_error=None;obj.prepare_attempts=0
        obj.prepare_last_deferred=None;obj.offroad_observations=0;obj.started=1;obj.write=Mock()
        obj.detector=SimpleNamespace(cooperative_prepared=False,
            prepare_cooperative=Mock(side_effect=FileNotFoundError('priority lock missing')))
        http=Input()
        async def run():
            with ThreadPoolExecutor(max_workers=1) as executor:
                obj.executor=executor
                for now,onroad in [(10,True),(20,False),(23,False),(30,True)]:
                    http.onroad=onroad
                    with patch.object(live,'time',SimpleNamespace(monotonic=lambda:now)):
                        await obj.runtime(http)
        asyncio.run(run())
        self.assertEqual(obj.prepare_attempts,1);self.assertEqual(obj.offroad_observations,2)
        self.assertEqual(obj.prepare_last_deferred['kind'],'FileNotFoundError')
        self.assertIsNone(obj.preparation_error);self.assertFalse(obj.detector.cooperative_prepared)
        self.assertTrue(obj.runtime_diagnostics['is_onroad']);self.assertTrue(obj.runtime_diagnostics['link_active'])
        obj.detector.prepare_cooperative.assert_called_once_with()


class HttpDetailsTests(unittest.IsolatedAsyncioTestCase):
    async def test_details_are_on_demand_and_cached_without_inference(self):
        collect=Mock(return_value={'service':{'NRestarts':'0'}})
        client=TestClient(TestServer(application(Preview(),lambda:{'state':'camera_waiting','session':None},
            diagnostics=lambda:{'read_only':True},diagnostic_details=collect)))
        await client.start_server()
        try:
            await client.get('/api/frame');collect.assert_not_called()
            response=await client.get('/api/diagnostics');self.assertEqual((await response.json())['service']['NRestarts'],'0')
            await client.get('/api/diagnostics');self.assertEqual(collect.call_count,1)
            response=await client.post('/api/diagnostics');self.assertEqual(response.status,405)
        finally:await client.close()


if __name__=='__main__':unittest.main()

