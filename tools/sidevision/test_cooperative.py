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
        self.assertEqual(hook.MODELS, {m[1] for m in driving_models.MODELS.values()})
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
            (runtime/hook.TRT).mkdir(parents=True)
            for name in hook.BACKEND:
                (runtime/hook.TRT/name).write_text(name)
            def status():
                return hook.handoff_status(root, runtime, {'sources':hook.SOURCES}, digest)
            def supports():
                return status()[1]=='verified'
            with patch.object(hook, 'BACKEND', {n:digest(runtime/hook.TRT/n) for n in hook.BACKEND}):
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
                (runtime/hook.TRT/'engine.py').write_text('unknown')
                self.assertEqual(status(),(version,'backend_mismatch'))
                with patch.object(Path,'read_bytes',side_effect=[state.read_bytes(),b'{}']):
                    self.assertEqual(status(),(None,'selection_unavailable'))

    def test_query_is_nonblocking_and_checks_the_correct_stream(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from .cooperative_host import stream_probe
        class Engine:
            stream = 23
            device_state = object()
        runtime = SimpleNamespace(cudaStreamQuery=Mock(side_effect=[(34,), (0,), (5,)]),
                                  cudaError_t=SimpleNamespace(cudaErrorNotReady=34))
        def check(result):
            if result != (0,):
                raise ValueError('CUDA fault')
        trt = SimpleNamespace(TrtEngine=Engine, cudart=SimpleNamespace(_rt=runtime, check=check))
        with patch.dict(sys.modules, {'jetlink.server.backends.trt.engine':trt}):
            engine = Engine()
            ready = stream_probe(engine)
            self.assertFalse(ready())
            self.assertTrue(ready())
            with self.assertRaisesRegex(ValueError,'CUDA fault'):
                ready()
            engine.device_state = None
            self.assertTrue(stream_probe(engine)())
            self.assertEqual(runtime.cudaStreamQuery.call_count, 3)
            runtime.cudaStreamQuery.assert_called_with(23)


if __name__=='__main__':unittest.main()
