import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .usb_export import scan, _diagnostic_exports


class UsbDiscoveryTests(unittest.TestCase):
    def test_real_lsblk_tree_semantics_preserve_usb_parent(self):
        # util-linux emits children only for NAME or explicit --tree. Partition
        # TRAN is null on the actual FAT32 device; inheritance is necessary.
        partition={'path':'/dev/sda1','type':'part','tran':None,'fstype':'vfat',
                   'uuid':'5C5D-D340','ro':False,'mountpoints':[None]}
        disk={'path':'/dev/sda','type':'disk','tran':'usb','fstype':None,'mountpoints':[None]}
        mounted=[]
        def command(args,**kwargs):
            if args[0]=='lsblk':
                columns=args[args.index('-o')+1].split(',')
                tree=('--tree' in args or 'NAME' in columns)
                nodes=[dict(disk,children=[partition])] if tree else [disk,partition]
                return SimpleNamespace(stdout=json.dumps({'blockdevices':nodes}))
            if args[0]=='udisksctl':mounted.append(args[args.index('--block-device')+1]);return SimpleNamespace(stdout='')
            if args[0]=='findmnt':return SimpleNamespace(stdout=json.dumps({'filesystems':[{'target':'/media/root/5C5D-D340'}]}))
            raise AssertionError(args)
        with tempfile.TemporaryDirectory(dir=os.environ['SIDEVISION_TEST_ROOT'],prefix='usb-discovery-') as tmp:
            _diagnostic_exports.clear()
            with patch('tools.sidevision.usb_activity.stationary',return_value=True), \
                 patch('tools.sidevision.usb_export.subprocess.run',side_effect=command), \
                 patch('tools.sidevision.usb_export.export_to',return_value={'copied':1}), \
                 patch('tools.sidevision.usb_export.export_snapshot',return_value={'state':'complete'}):
                result=scan(Path(tmp),'jetson',auto_mount=True)
            self.assertEqual(mounted,[str(Path('/dev/sda1'))])
            self.assertEqual(result[0]['uuid'],'5C5D-D340')
            self.assertEqual(result[0]['copied'],1)


class ParkedBackupTests(unittest.TestCase):
    def setUp(self):
        from . import test_rlog_capture
        self.fixture=test_rlog_capture.RlogCaptureTests()
        self.fixture.setUp()
        self.spool=self.fixture.spool
        self.usb=self.fixture.root/'usb';self.usb.mkdir()
        self.disk=dict(path='/dev/sda1',type='disk',tran='usb',fstype='vfat',uuid='AB12-CD34',ro=False,mountpoints=[str(self.usb)])
        _diagnostic_exports.clear()
        self.addCleanup(self.fixture.tearDown)
        self.addCleanup(_diagnostic_exports.clear)

    def scan(self):
        value=SimpleNamespace(stdout=json.dumps({'blockdevices':[self.disk]}))
        with patch('tools.sidevision.usb_export.subprocess.run',return_value=value):
            return scan(self.spool,'jetson',auto_mount=True)[0]

    def test_moving_signal_stop_and_disconnection_only_discover(self):
        self.disk['mountpoints']=[None]
        with patch('tools.sidevision.usb_activity.parked_sample',side_effect=['stationary_speed',TimeoutError(),None]), \
             patch('tools.sidevision.usb_export.checked_mount') as mount,patch('tools.sidevision.usb_export.export_to') as copy, \
             patch('tools.sidevision.usb_export.export_snapshot') as diag:
            for _ in range(3):self.assertEqual(self.scan()['state'],'waiting_vehicle')
            for op in (mount,copy,diag):op.assert_not_called()
        self.assertTrue(self.fixture.event.exists())

    def test_only_diagnostics_wait_300s(self):
        with patch('tools.sidevision.usb_activity.parked_sample',return_value='offroad'), \
             patch('tools.sidevision.usb_export.export_to',return_value={'copied':0}) as copy, \
             patch('tools.sidevision.usb_export.export_snapshot',return_value={'state':'complete'}) as diag, \
             patch('time.monotonic',return_value=20) as now:
            self.scan()
            now.return_value=319.99;self.scan();self.assertEqual(diag.call_count,1)
            now.return_value=320;self.scan();self.assertEqual(diag.call_count,2)
            self.assertEqual(copy.call_count,3)

    def test_motion_during_transfer_clears_live_badge_and_retries(self):
        from . import usb_activity as ua
        from .core import io_checkpoint
        original=self.fixture.event.read_bytes()
        existing=self.usb/'keep.copying';existing.write_bytes(b'keep')
        self.assertFalse(ua.backup_active(self.spool))
        with patch.object(ua,'parked_sample',return_value='parked_gear') as mode:
            def interrupt(src,dst,*args):
                self.assertTrue(ua.backup_active(self.spool))
                dst.write(src.read(10))
                mode.return_value='stationary_speed'
                io_checkpoint(fresh=True)
            with patch('shutil.copyfileobj',side_effect=interrupt):
                self.assertEqual(self.scan()['state'],'waiting_vehicle')
            self.assertFalse(ua.backup_active(self.spool))
            self.assertEqual(list(self.usb.iterdir()),[existing])
            self.assertEqual(self.fixture.event.read_bytes(),original)
            mode.return_value='parked_gear'
            self.assertEqual(self.scan()['copied'],1)
            self.assertFalse(ua.backup_active(self.spool))
            self.assertEqual(next(self.usb.glob('*.zip')).read_bytes(),original)
            self.assertEqual(existing.read_bytes(),b'keep')

    def test_lease_clears_on_exception_and_idle_scan_does_not_light_it(self):
        from . import usb_activity as ua
        from .core import io_checkpoint
        with patch.object(ua,'parked_sample',return_value='offroad'):
            with self.assertRaises(OSError),ua.backup_window(self.spool):
                io_checkpoint()
                self.assertFalse(ua.backup_active(self.spool))
                io_checkpoint(active=True)
                self.assertTrue(ua.backup_active(self.spool))
                raise OSError('unplug')
            self.assertFalse(ua.backup_active(self.spool))

    def test_start_moving_during_retirement_keeps_pending_sources(self):
        from . import usb_activity as ua,usb_retention
        from .rlog_capture import capture
        from .usb_export import export_to
        with patch('urllib.request.urlopen',side_effect=self.fixture.opener):
            log=Path(capture(self.fixture.event,self.spool,'http://192.168.60.1:7000')['bundle'])
        with patch.object(usb_retention,'retire_verified',return_value={}):export_to(self.spool,self.usb)
        with patch.object(ua,'parked_sample',return_value='offroad') as mode,ua.backup_window(self.spool):
            def move(*args):mode.return_value=None
            with patch.object(usb_retention,'sync_usb',side_effect=move),self.assertRaises(ua.BackupPaused):
                usb_retention.retire_verified(self.spool,self.usb)
        self.assertTrue(log.exists());self.assertTrue(self.fixture.event.exists())
        self.assertGreater(export_to(self.spool,self.usb)['deleted_local_files'],0)


if __name__=='__main__':unittest.main()
