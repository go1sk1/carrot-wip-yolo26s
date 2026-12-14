import hashlib
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from .test_rlog_capture import RlogCaptureTests
from .rlog_capture import capture,scan
from .usb_export import export_to
from .usb_retention import retire_verified
from .spool_lock import spool_lock
from .learning_events import event_archive,read_event


class UsbRetentionTests(unittest.TestCase):
    def setUp(self):
        self.fixture=RlogCaptureTests();self.fixture.setUp()
        self.root=self.fixture.root;self.spool=self.fixture.spool;self.event=self.fixture.event
        self.usb=self.root/'usb';self.usb.mkdir()
        self.policy=self.root/'sessions/recording-storage.json'
        self.policy.parent.mkdir(exist_ok=True)
        self.policy.write_text(json.dumps(dict(schema=1,delete_after_usb=True,delete_oldest=False,reserve_mb=4096)))

    def pair(self):
        with patch('urllib.request.urlopen',side_effect=self.fixture.opener):
            result=capture(self.event,self.spool,'http://192.168.60.1:7000')
        self.logs=Path(result['bundle'])
        self.cached=self.spool/'rlog-cache'/self.fixture.entry['segment']/'rlog.zst'
        self.digest=hashlib.sha256(self.event.read_bytes()).hexdigest()

    def copy_only(self):
        with patch('tools.sidevision.usb_retention.retire_verified',return_value={}):export_to(self.spool,self.usb)

    def test_no_usb_keeps_local_files(self):
        self.pair();self.assertTrue(self.event.exists());self.assertTrue(self.logs.exists())

    def test_copy_only_keeps_verified_event_logs_and_cache(self):
        self.pair()
        self.policy.unlink()
        result=export_to(self.spool,self.usb)
        self.assertEqual(result['copied'],2)
        self.assertEqual(result['deleted_local_files'],0)
        self.assertTrue(all(p.exists() for p in (self.event,self.logs,self.cached)))

    def test_event_copy_waits_for_original_rlog(self):
        result=export_to(self.spool,self.usb)
        self.assertEqual(result['copied'],1);self.assertTrue(self.event.exists())
        self.assertEqual(result['deleted_local_files'],0);self.assertTrue(result['retained'])

    def test_complete_pair_removes_only_verified_sources(self):
        self.pair();(self.spool/'user.txt').write_text('keep');(self.usb/'user.txt').write_text('keep')
        result=export_to(self.spool,self.usb)
        self.assertEqual(result['deleted_local_files'],3)
        for p in (self.event,self.logs,self.cached):self.assertFalse(p.exists())
        self.assertEqual(len(list(self.usb.glob('sidevision-*.zip'))),2)
        for p in (self.spool/'user.txt',self.usb/'user.txt'):self.assertEqual(p.read_text(),'keep')
        record=json.loads((self.spool/'usb-retirements'/(self.digest+'.json')).read_text())
        self.assertEqual(record['state'],'complete');self.assertTrue(record['usb_verified'])

    def test_corrupt_usb_keeps_both_sources(self):
        self.pair();self.copy_only()
        target=next(self.usb.glob('sidevision-event-*.zip'));target.write_bytes(b'corrupted')
        result=retire_verified(self.spool,self.usb)
        self.assertEqual(result['deleted_local_files'],0)
        self.assertTrue(self.event.exists());self.assertTrue(self.logs.exists());self.assertTrue(self.cached.exists())

    def test_missing_usb_log_keeps_both_sources(self):
        self.pair();self.copy_only();next(self.usb.glob('sidevision-rlogs-*.zip')).unlink()
        self.assertEqual(retire_verified(self.spool,self.usb)['deleted_local_files'],0)
        self.assertTrue(self.event.exists());self.assertTrue(self.logs.exists())

    def test_sync_failure_keeps_local_files(self):
        self.pair()
        with patch('tools.sidevision.usb_retention.sync_usb',side_effect=OSError('USB unplugged')):
            result=export_to(self.spool,self.usb)
        self.assertEqual(result['deleted_local_files'],0);self.assertTrue(self.event.exists());self.assertTrue(self.cached.exists())

    def test_shared_cache_waits_for_other_candidate(self):
        self.pair();meta,rows,data=read_event(self.event)
        other=event_archive(self.spool/'other.zip',[(row,data[row['image']],None) for row in rows],{'other':True},[])
        result=export_to(self.spool,self.usb)
        self.assertFalse(self.event.exists());self.assertTrue(other.exists());self.assertTrue(self.cached.exists())
        with patch('urllib.request.urlopen',side_effect=self.fixture.opener):capture(other,self.spool,'http://192.168.60.1:7000')
        export_to(self.spool,self.usb);export_to(self.spool,self.usb)
        self.assertFalse(other.exists());self.assertFalse(self.cached.exists())

    def test_interrupted_deletion_resumes_without_new_rlog(self):
        self.pair();original=Path.unlink
        def interrupt(path,*args,**kwargs):
            if path==self.logs:raise OSError('power interruption')
            return original(path,*args,**kwargs)
        with patch.object(Path,'unlink',interrupt):result=export_to(self.spool,self.usb)
        self.assertTrue(self.event.exists());self.assertTrue(self.logs.exists());self.assertFalse(self.cached.exists())
        with patch('urllib.request.urlopen',side_effect=AssertionError('must not fetch again')):
            self.assertEqual(scan(self.spool,'http://192.168.60.1:7000')[0]['state'],'usb_archived')
        export_to(self.spool,self.usb)
        self.assertFalse(self.event.exists());self.assertFalse(self.logs.exists())

    def test_active_archive_reader_defers_usb(self):
        self.pair()
        with spool_lock(self.spool) as locked:
            self.assertTrue(locked);result=export_to(self.spool,self.usb)
        self.assertEqual(result['state'],'waiting');self.assertTrue(self.event.exists())
        self.assertEqual(export_to(self.spool,self.usb)['deleted_local_files'],3)

    def test_hardlinked_source_is_not_deleted(self):
        self.pair();os.link(self.event,self.root/'preserved.zip')
        result=export_to(self.spool,self.usb)
        self.assertEqual(result['deleted_local_files'],0);self.assertTrue(self.event.exists());self.assertTrue(self.logs.exists())


if __name__=='__main__':unittest.main()
