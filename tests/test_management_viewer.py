import importlib.util
import json
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

from yolop.config import Config
from yolop.consumer import Consumer
from yolop.core import Pipeline
from yolop.data import Detection
from yolop.viewer import ViewerState, make_viewer
from tests.helpers import FakePerception, model, pair


class EndToEndTests(unittest.TestCase):
    def test_camera_observations_to_actual_planner_limit(self):
        cfg=Config(); perception=FakePerception(cfg); pipeline=Pipeline(cfg,perception)
        found=[]
        for i,margin in enumerate([1,.8,.5,.25,0,-.15,-.25]):
            m=model(model_frame_id=10+i,road_frame_id=10+i,wide_frame_id=11+i,timestamp_ns=1_000_000_000+i*50_000_000)
            perception.detections=[Detection((0,0,10,10),.95,'road',18-i*.1,1.8+.85+margin)]
            out,_=pipeline.process(pair(m),m.timestamp_ns+10_000_000)
            if out['accel_limit_mps2'] is not None:
                found.append(out)
                c=Consumer(cfg,application_path=None)
                accel,_,app=c.apply(.5,m.path_y,m,m.timestamp_ns+20_000_000,out)
                self.assertLess(accel,0)
                self.assertTrue(app['longitudinal_applied'])
        self.assertTrue(found)


class ViewerTests(unittest.TestCase):
    def test_http_status_controls_and_expiry(self):
        state=ViewerState(Config())
        state.set_config=lambda data:data
        server=make_viewer(state,('127.0.0.1',0))
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        base='http://127.0.0.1:'+str(server.server_port)
        try:
            html=urllib.request.urlopen(base+'/').read().decode()
            self.assertIn('실제 제어 사용',html)
            self.assertIn('끼어들기 최대 속도',html)
            import re
            token=re.search("const token='([a-f0-9]+)'",html)[1]
            state.update(connected=True,heartbeat=time.monotonic()-2,application={'longitudinal_applied':True})
            status=json.load(urllib.request.urlopen(base+'/api/status'))
            self.assertFalse(status['connected'])
            self.assertIsNone(status['application'])
            request=urllib.request.Request(base+'/api/settings',data=b'{"max_cutin_speed_kph":45}',
                                           headers={'X-Yolop-Token':token,'Content-Type':'application/json'})
            self.assertEqual(json.load(urllib.request.urlopen(request))['settings']['max_cutin_speed_kph'],45)
            request.add_header('Origin','http://example.invalid')
            with self.assertRaises(urllib.error.HTTPError) as e:urllib.request.urlopen(request)
            self.assertEqual(e.exception.code,403)
        finally:
            server.shutdown();server.server_close();thread.join()


class ManagementTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        package=types.ModuleType('legacy_test');package.__path__=[]
        sys.modules['legacy_test']=package
        update=types.ModuleType('legacy_test.update')
        update.status=lambda:{'updating':False,'checkpoint':None}
        update.installed=lambda:{'component_version':'old','source_commit':'a'*40}
        update.HOST_BUSY=threading.Event()
        sys.modules['legacy_test.update']=update
        package.update=update
        spec=importlib.util.spec_from_file_location('legacy_test.project_manager','integration/legacy/project_manager.py')
        self.manager=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.manager)
        self.manager.ROOT=self.root/'project';self.manager.ROOT.mkdir()
        self.manager.LEGACY=self.root/'legacy';self.manager.LEGACY.mkdir()
        self.manager.LINK=self.root/'link.json'
        self.manager.store(self.manager.LINK,{'connected':False,'updated':time.monotonic()})

    def tearDown(self):
        self.temp.cleanup()
        for name in ('legacy_test','legacy_test.update'):sys.modules.pop(name,None)

    def test_default_and_selected_project_check(self):
        m=self.manager
        self.assertEqual(m.selected(),'yolo26s')
        m.store(m.ROOT/'selection.json',{'project':'yolop'})
        self.assertEqual(m.selected(),'yolop')
        self.assertEqual(m.status()['project'],'yolop')
        self.assertIn('/updates/yolop/channel.json',m.CHANNELS['yolop'])

    def test_detached_install_allowed_driving_install_blocked(self):
        m=self.manager;m.guard()
        m.store(m.LINK,{'connected':True,'parked':False,'updated':time.monotonic()})
        with self.assertRaises(ValueError):m.guard()
        m.store(m.LINK,{'connected':True,'parked':True,'updated':time.monotonic()})
        m.guard()

    def test_save_requires_both_devices_and_pc_companion(self):
        m=self.manager
        with self.assertRaises(ValueError):m.save_current()
        m.store(m.LINK,{'connected':True,'parked':True,'updated':time.monotonic()})
        with self.assertRaises(ValueError):m.save_current()
        m.store(m.ROOT/'pc-companion.json',{'updated':time.monotonic()})
        job=m.save_current()
        self.assertEqual(job['state'],'queued')
        with self.assertRaises(ValueError):m.guard()
        with self.assertRaises(ValueError):m.save_current()

    def test_all_five_buttons_are_added(self):
        html=self.manager.markup('<head></head><section id="updates"></section>')
        for label in ('새버전확인','yolo26s프로젝트로 변경','yolop프로젝트로 변경','현재상태 저장','저장한상태 복구'):
            self.assertIn(label,html)

    def test_release_path_validation(self):
        m=self.manager
        value={'schema':1,'project':'yolop','version':'0.1.0','source_commit':'a'*40,
               'files':{name:'a'*64 for name in ['yolop/cli.py','yolop/core.py','yolop/consumer.py','yolop/web/index.html','config/default.json',
                                               'a.py','b.py','c.py','d.py','e.py']}}
        m.validate_channel(value)
        value['files']['../outside']='a'*64
        with self.assertRaises(ValueError):m.validate_channel(value)

    def test_mutable_channels_get_fresh_requests_immutable_sources_keep_urls(self):
        import io
        seen=[]
        class Response(io.BytesIO):
            def __init__(self,url):super().__init__(b'{}');self.url=url
            def geturl(self):return self.url
        def open_request(request,timeout):
            seen.append(request.full_url)
            return Response(request.full_url)
        m=self.manager
        with patch.object(m.urllib.request,'urlopen',side_effect=open_request):
            m.fetch(m.CHANNELS['yolop'])
            fixed=m.RAW+'a'*40+'/yolop/core.py'
            m.fetch(fixed)
        self.assertTrue(seen[0].startswith(m.CHANNELS['yolop']+'?check='))
        self.assertEqual(seen[1],fixed)

