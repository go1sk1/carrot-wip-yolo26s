import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from . import recording_worker as worker


class RecordingWorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.source=self.root/'app-updater/releases/test'
        script=self.source/'tools/sidevision/recording_worker.py';script.parent.mkdir(parents=True)
        self.code=Path(worker.__file__).read_bytes();script.write_bytes(self.code)
        self.units={}
        for kind,unit in worker.UNITS.items():
            p=self.root/'systemd'/unit;p.parent.mkdir(exist_ok=True)
            text=f'[Service]\nUser=root\nMemoryMax=256M\nExecStart={self.root}/venv/bin/python -B -m tools.sidevision.{worker.MODULES[kind]} --spool {self.root}/candidates'+(' --auto-mount' if kind=='usb' else '')+'\n'
            p.write_text(text);self.units[unit]=text
        def durable(p,data):
            p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data if isinstance(data,bytes) else json.dumps(data).encode())
        self.meta={'files':{'tools/sidevision/recording_worker.py':{'sha256':hashlib.sha256(self.code).hexdigest()}}}
        self.manager={'offroad':Mock(),'selected':lambda _: 'test','verified_folder':lambda *_:(self.source,self.meta),'durable':durable}

    def tearDown(self):self.tmp.cleanup()

    def test_installs_only_verified_source_and_preserves_service_identity(self):
        with patch.object(worker.os,'geteuid',return_value=0,create=True),patch.object(worker,'manager',return_value=self.manager),patch.object(worker.subprocess,'run') as run:
            worker.install(self.root)
        for unit in worker.UNITS.values():
            text=(self.root/'systemd'/unit).read_text()
            self.assertIn('User=root\nMemoryMax=256M\n',text)
            self.assertIn(str(self.root/'app-updater/recording_worker.py')+' --root ',text)
        run.assert_any_call(['systemctl','restart',*worker.UNITS.values()],check=True)
        self.assertNotIn('carrot-jetlink',str(run.call_args_list))
        self.assertEqual((self.root/'app-updater/recording_worker.py').read_bytes(),self.code)

    def test_bad_signature_result_or_unexpected_service_cannot_mutate_units(self):
        self.meta['files']['tools/sidevision/recording_worker.py']['sha256']='0'*64
        with patch.object(worker.os,'geteuid',return_value=0,create=True),patch.object(worker,'manager',return_value=self.manager),patch.object(worker.subprocess,'run') as run, self.assertRaises(ValueError):
            worker.install(self.root)
        run.assert_not_called()
        for unit,text in self.units.items():self.assertEqual((self.root/'systemd'/unit).read_text(),text)

    def test_onroad_installation_is_rejected_before_any_source_write(self):
        self.manager['offroad'].side_effect=RuntimeError('onroad')
        with patch.object(worker.os,'geteuid',return_value=0,create=True),patch.object(worker,'manager',return_value=self.manager),self.assertRaises(RuntimeError):
            worker.install(self.root)
        self.assertFalse((self.root/'app-updater/recording_worker.py').exists())

    def test_supervisor_writes_status_without_root_diagnostics_access(self):
        handlers={}
        child=Mock(pid=1234);child.poll.return_value=None
        def durable(path,value):
            if path.parent==self.root/'diagnostics':raise PermissionError('root-owned diagnostics')
            path.parent.mkdir(exist_ok=True);path.write_text(json.dumps(value))
        def sleep(_):handlers[worker.signal.SIGTERM](None,None)
        manager={'selected':lambda root:'2026.12.11.3',
                 'verified_folder':lambda root,version:(self.source,self.meta),'durable':durable}
        with patch.object(worker,'manager',return_value=manager),patch.object(worker.signal,'signal',side_effect=lambda number,handler:handlers.update({number:handler})),patch.object(worker.subprocess,'Popen',return_value=child),patch.object(worker.time,'sleep',side_effect=sleep):
            worker.run(self.root,'rlogs')
        state=json.loads((self.root/'candidates/.recording-worker-rlogs.json').read_text())
        self.assertEqual(state['version'],'2026.12.11.3')
        self.assertEqual(state['state'],'active')
        child.terminate.assert_called_once()


if __name__=='__main__':unittest.main()
