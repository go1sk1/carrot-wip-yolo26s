import json
import os
from pathlib import Path
import tempfile
import unittest
from .cooperative import load_config,identity,digest,SOURCES,MODELS
from .boot import bootstrap_text


class CooperativeConfigurationTests(unittest.TestCase):
    def test_unknown_runtime_and_changed_engine_cannot_enable_scheduler(self):
        with tempfile.TemporaryDirectory(dir=os.environ['SIDEVISION_TEST_ROOT'],prefix='cooperative-pins-') as tmp:
            root=Path(tmp)/'addon';runtime=Path(tmp)/'runtime'
            for name in SOURCES:
                p=runtime/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(name.encode())
            (root/'models').mkdir(parents=True)
            for name in MODELS:(root/'models'/name).write_bytes(name.encode())
            self.assertIsNone(load_config(root,runtime))
            config={'schema':1,'enabled':True,'control_enabled':False,
                    'sources':{n:digest(runtime/n) for n in SOURCES},
                    'models':{n:digest(root/'models'/n) for n in MODELS}}
            config['identity']=identity(config)
            (root/'cooperative-config.json').write_text(json.dumps(config))
            self.assertEqual(load_config(root,runtime,True)['identity'],config['identity'])
            (root/'models'/MODELS[0]).write_bytes(b'updated model')
            with self.assertRaisesRegex(ValueError,'timing must be validated'):load_config(root,runtime,True)
            (runtime/SOURCES[0]).write_bytes(b'upstream update')
            with self.assertRaisesRegex(ValueError,'runtime changed'):load_config(root,runtime)
            config['enabled']=False
            (root/'cooperative-config.json').write_text(json.dumps(config))
            self.assertIsNone(load_config(root,runtime,True))

    def test_gpu_initialization_cannot_run_before_offroad_preparation(self):
        import importlib.util,sys
        from types import SimpleNamespace
        from unittest.mock import patch
        from .gpu_schedule import GpuDeferred
        stubs={} if importlib.util.find_spec('aiohttp') else {'aiohttp':SimpleNamespace()}
        with patch.dict(sys.modules,stubs):
            from .live import Detector
        detector=Detector(SimpleNamespace(cooperative_schedule=Path('/run/example')))
        with self.assertRaises(GpuDeferred):detector.process(object(),'test',0)
        self.assertIsNone(detector.engine)
        self.assertIsNone(detector.road_engine)

    def test_boot_order_installs_hook_before_primary_without_network_wait(self):
        text=bootstrap_text(cooperative=True)
        self.assertIn('Before=carrot-jetlink.service',text)
        self.assertNotIn('network-online.target',text)
        self.assertNotIn('Before=carrot-jetlink.service',bootstrap_text())


class BootHandoffTests(unittest.TestCase):
    def test_only_reviewed_models_and_matching_boot_and_active_files(self):
        from . import cooperative_host as hook, driving_models
        from unittest.mock import patch
        self.assertEqual(hook.SOURCES, driving_models.SOURCES)
        self.assertEqual({sha: commit for sha, (commit, _) in hook.DRIVING.items()},
                         {sha: commit for _, sha, commit in driving_models.MODELS.values()})
        with tempfile.TemporaryDirectory(dir=os.environ['SIDEVISION_TEST_ROOT']) as tmp:
            root = Path(tmp)
            state = root/'app-updater/selection.json'
            version = '2026.12.14.9'
            active = root/'app-updater/releases'/version
            for base in (root, active):
                (base/'tools/sidevision').mkdir(parents=True)
                for name in ('gpu_schedule.py','cooperative_host.py'):
                    (base/'tools/sidevision'/name).write_text(name)
            runtime = root/'backend'
            def status():
                return hook.handoff_status(root, runtime, {'sources':hook.SOURCES}, digest)
            def supports():
                return status()[1]=='verified'
            with self.subTest('signed helpers'):
                self.assertFalse(supports())
                for value in ({'active':version,'transaction':{'before':{}}}, {'active':'../a'},
                              {'active':'2026.12.14.8'}, {}, []):
                    state.write_text(json.dumps(value))
                    self.assertFalse(supports())
                state.write_text(json.dumps({'active':version}))
                self.assertEqual(status(),(version,'verified'))
                old = active/'tools/sidevision/gpu_schedule.py'
                old.write_text('rollback')
                self.assertEqual(status(),(None,'helper_mismatch'))
                old.write_text('gpu_schedule.py')
                self.assertEqual(hook.handoff_status(root,runtime,{'sources':{}},digest),(None,'runtime_mismatch'))
                with patch.object(Path,'read_bytes',side_effect=[state.read_bytes(),b'{}']):
                    self.assertEqual(status(),(None,'selection_unavailable'))

class HybridBootTests(unittest.TestCase):
    def make_peer(self, sha):
        from . import cooperative_host as hook
        from types import SimpleNamespace as NS
        from unittest.mock import Mock
        self.activate, self.publish = Mock(), Mock()
        self.frames, self.errors = [], []
        self.msg = NS(HELLO_REQ=1, HELLO_RESP=2, ENGINE_REQ=3, STATE_REQ=4, STATE_RESP=5,
                      PING=6, SHUTDOWN_REQ=7, UPLOAD_CHUNK=8, UPLOAD_DONE=9)

        class Base:
            def _send_json(peer, kind, seq, value, flags=0):
                self.frames.append(value)

            def _error(peer, seq, code, message):
                self.errors.append(code)

            def handle(peer, msg):
                {1:peer.on_hello, 3:peer.on_engine_req, 4:peer.on_state}[msg.msg_type](msg)

            def on_hello(peer, msg):
                peer._send_json(2, msg.seq, {'backend':'trt'})

            def on_engine_req(peer, msg):
                self.frames.append({'opened':json.loads(msg.payload)})

            def on_state(peer, msg):
                peer._send_json(5, msg.seq, {'loaded':sha})

        folder = tempfile.TemporaryDirectory(dir=os.environ['SIDEVISION_TEST_ROOT'])
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        (root/'SOURCE_COMMIT').write_text(hook.DRIVING[sha][0])
        runtime = NS(CarrotSession=Base, Session=Base, ROOT=root, P=NS(Msg=self.msg), WIFI_MESSAGE=11,
                     HUD_MESSAGE=12, NAVI_MESSAGE=13, BLINKER_BEGIN=14, BLINKER_DATA=15, LIBRARY_REQUEST=16,
                     HUD_CAPABILITY='hud', HUD_USB_CAPABILITY='usb', NAVI_CAPABILITY='nav', PUMP_CAPABILITY='pump',
                     WIFI_CAPABILITY='wifi', BLINKER_CAPABILITY='blink')
        self.peer = hook.companion_type(runtime, self.publish, self.activate)()
        self.peer.t, self.peer.telemetry, self.peer.blinker = NS(protocol_version=2), NS(read=lambda:{}), NS(supported=lambda:False)
        return self.peer

    def send(self, kind, body):
        from types import SimpleNamespace
        self.peer.handle(SimpleNamespace(msg_type=kind, seq=1, payload=json.dumps(body).encode()))

    def hello(self, name):
        self.send(1, {'client':{'name':name}})

    def test_local_never_builds_or_switches_even_on_second_hello(self):
        from . import cooperative_host as hook
        sha = next(iter(hook.DRIVING))
        self.make_peer(sha)
        self.hello('carrot-sidevision-local')
        self.send(4, {})
        self.assertIsNone(self.frames[-1]['loaded'])
        self.assertEqual(self.frames[-1]['engine_state'], 'disabled')
        self.publish.assert_called_with(True)
        self.send(3, {'sha256':sha})
        self.hello('carrot-sidevision-external:'+sha)
        self.assertEqual(self.errors, ['unsupported','incompatible'])
        self.activate.assert_not_called()

    def test_external_handshake_reuses_engine_cache_inside_live_display_telemetry(self):
        from . import cooperative_host as hook
        from types import SimpleNamespace
        from unittest.mock import Mock
        sha = next(iter(hook.DRIVING))
        peer = self.make_peer(sha)
        raw = Mock()
        raw.read.side_effect = AssertionError('blocking sensor read during inference')
        cached = self.activate.return_value.telemetry
        cached.read.side_effect = [{'temp_c': 47}, {}]  # An expired sample must stay unavailable.
        for sample in ({'temp_c': 47}, {}):
            receiver = Mock()
            receiver.telemetry.return_value = {'ready': True}
            display = SimpleNamespace(original=raw, blinker=receiver)
            peer.telemetry = display
            self.hello('carrot-sidevision-external:'+sha)
            self.assertIs(peer.telemetry, display)
            self.assertIs(display.blinker, receiver)
            self.assertIs(display.original, cached)
            self.assertEqual(display.original.read(), sample)
        self.activate.assert_called_once_with(sha)
        raw.read.assert_not_called()

    def test_only_exact_paired_boot_can_use_the_pinned_engine(self):
        from . import cooperative_host as hook
        from .gpu_schedule import EXTERNAL_MODE
        for sha, (_, size) in hook.DRIVING.items():
            self.make_peer(sha)
            self.hello('carrot-sidevision-external:'+next(other for other in hook.DRIVING if other != sha))
            self.activate.assert_not_called()
            self.hello('carrot-sidevision-external:'+sha)
            self.hello('carrot-sidevision-external:'+sha)
            self.activate.assert_called_once_with(sha)
            self.assertEqual(self.frames[-1]['sidevision_mode'], EXTERNAL_MODE)
            self.publish.assert_called_with(True, external=True)
            self.send(3, {'sha256':sha,'nbytes':size+1,'frame_skip':4})
            self.send(3, {'sha256':sha,'nbytes':size,'frame_skip':4})
            self.assertEqual(self.frames[-1]['opened']['sha256'],sha)
            self.send(8,{})
            self.send(16,{})
            self.hello('carrot-sidevision-local')
            self.assertEqual(self.errors, ['incompatible','incompatible','unsupported','unsupported','incompatible'])
