import hashlib
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from . import storage_policy as storage
from . import test_rlog_capture as fixture
from .learning_events import event_archive, read_event
from .replay_ui import add_routes
from .rlog_capture import capture
from .usb_export import export_to


class StoragePolicyTests(unittest.TestCase):
    def setUp(self):
        self.fixture=fixture.RlogCaptureTests();self.fixture.setUp()
        self.root=self.fixture.root;self.spool=self.fixture.spool;self.event=self.fixture.event
        self.usb=self.root/'usb';self.usb.mkdir()
        config=self.spool.parent/'sessions/recording-storage.json';config.parent.mkdir(exist_ok=True)
        config.write_text(json.dumps(dict(schema=1,delete_after_usb=True,delete_oldest=True,reserve_mb=4096)))

    def tearDown(self):self.fixture.tearDown()

    def test_oldest_completed_archive_reclaims_space_and_keeps_models_and_pending(self):
        old=self.event;old.rename(self.spool/'20000101T000000-old.zip');old=self.spool/'20000101T000000-old.zip'
        _,rows,data=read_event(old)
        new=event_archive(self.spool/'20990101T000000-new.zip',[(r,data[r['image']],None) for r in rows],{},[])
        os.utime(old,(1,1));os.utime(new,(2,2))
        pending=self.spool/'recording.pending';pending.write_bytes(b'active')
        model=self.spool.parent/'models';model.mkdir(exist_ok=True);(model/'model.plan').write_bytes(b'keep')
        reserve=4096*1024**2
        disk=lambda _:SimpleNamespace(free=reserve-1 if old.exists() else reserve+256*1024**2,total=16*1024**3)
        with patch.object(storage.shutil,'disk_usage',side_effect=disk):result=storage.maintain(self.spool)
        self.assertFalse(old.exists());self.assertTrue(new.exists());self.assertEqual(pending.read_bytes(),b'active')
        self.assertEqual((model/'model.plan').read_bytes(),b'keep')
        self.assertEqual(result['notice']['reason'],'low_space_cleanup')

    def test_manual_delete_requires_exact_hash_and_preserves_unrelated_files(self):
        digest=hashlib.sha256(self.event.read_bytes()).hexdigest()
        other=self.spool/'user.txt';other.write_text('keep')
        with self.assertRaises(ValueError):storage.delete_event(self.spool,self.event.name,'0'*64)
        self.assertTrue(self.event.exists())
        result=storage.delete_event(self.spool,self.event.name,digest)
        self.assertFalse(self.event.exists());self.assertEqual(other.read_text(),'keep')
        self.assertEqual(result['deleted_files'],1)
        with self.assertRaises(ValueError):storage.delete_event(self.spool,'../outside.zip',digest)

    def test_busy_archive_is_retained_without_a_deletion_intent(self):
        digest=hashlib.sha256(self.event.read_bytes()).hexdigest()
        with patch.object(storage,'file_unused',return_value=False), self.assertRaises(ValueError):
            storage.delete_event(self.spool,self.event.name,digest)
        self.assertTrue(self.event.exists())
        self.assertFalse((self.spool/'record-deletions'/(digest+'.json')).exists())

    def continuous(self,name):
        _,rows,data=read_event(self.event)
        return event_archive(self.spool/name,[(r,data[r['image']],None) for r in rows],
                             {'recording_mode':'continuous'},[{'code':'research_continuous'}])

    def test_continuous_usb_retirement_verifies_shared_rlogs_before_removal(self):
        first=self.continuous('continuous-a.zip');second=self.continuous('continuous-b.zip')
        # The original fixture event remains and still requires its source rlog.
        with patch('urllib.request.urlopen',side_effect=self.fixture.opener):
            capture(first,self.spool,'http://192.168.60.1:7000')
        logs=list((self.spool/'rlogs').glob('*.zip'));self.assertTrue(logs)
        result=export_to(self.spool,self.usb)
        self.assertFalse(first.exists());self.assertFalse(second.exists())
        self.assertTrue(self.event.exists());self.assertTrue(list(self.usb.glob('sidevision-event-*.zip')))
        self.assertGreater(result['deleted_local_files'],0)
        self.assertTrue(logs[0].exists())  # Shared with the remaining legacy event.

    def test_continuous_event_copy_alone_does_not_delete_local_source(self):
        event=self.continuous('continuous-a.zip')
        export_to(self.spool,self.usb)
        self.assertTrue(event.exists())

    def test_only_closed_control_journals_can_export_and_retire(self):
        folder=self.spool.parent/'sessions/20261211T010203-1234abcd';folder.mkdir()
        closed=folder/'track-events.1797000000000000000.jsonl';closed.write_text('{"test":1}\n')
        active=folder/'track-events.jsonl';active.write_text('{"active":true}\n')
        export_to(self.spool,self.usb)
        self.assertFalse(closed.exists());self.assertTrue(active.exists())
        copied=list(self.usb.glob('sidevision-control-*.jsonl'));self.assertEqual(len(copied),1)
        self.assertEqual(copied[0].read_text(),'{"test":1}\n')

    def test_unreadable_first_archive_is_preserved_without_blocking_cleanup(self):
        bad=self.spool/'broken.zip';bad.write_bytes(b'not a recording')
        os.utime(bad,(1,1))
        reserve=4096*1024**2
        disk=lambda _: SimpleNamespace(free=reserve-1 if self.event.exists() else reserve+256*1024**2,total=16*1024**3)
        with patch.object(storage.shutil,'disk_usage',side_effect=disk):
            result=storage.maintain(self.spool)
        self.assertFalse(self.event.exists())
        self.assertEqual(bad.read_bytes(),b'not a recording')
        self.assertEqual(result['notice']['deleted_records'],1)

    def test_reference_scan_only_hashes_possible_shared_segments(self):
        from . import usb_retention
        original=usb_retention.sha256(self.event)
        _,rows,data=read_event(self.event)
        for i in range(16):
            event_archive(self.spool/f'other-{i}.zip',
                          [(dict(r,source_segment_index=100+i),data[r['image']],None) for r in rows],{},[])
        with patch.object(usb_retention,'sha256',wraps=usb_retention.sha256) as hashed:
            self.assertFalse(usb_retention.needed_cache(self.spool,'00000001--abc--7',original))
            self.assertEqual(hashed.call_count,1)
        duplicate=self.spool/'duplicate.zip'
        duplicate.write_bytes(self.event.read_bytes())
        self.assertTrue(usb_retention.needed_cache(self.spool,'00000001--abc--7',original))
        duplicate.write_bytes(b'unrecognized')
        self.assertTrue(usb_retention.needed_cache(self.spool,'00000001--abc--7',original))

    def test_replay_delete_requires_same_origin_and_exact_selected_file(self):
        import asyncio
        async def run():
            app=web.Application();add_routes(app,self.spool)
            async with TestClient(TestServer(app)) as client:
                value=await (await client.get('/api/replay/clip',params={'name':self.event.name})).json()
                payload=dict(name=self.event.name,archive_sha256=value['archive_sha256'])
                self.assertEqual((await client.post('/api/replay/delete',json=payload)).status,403)
                origin=str(client.make_url('/')).rstrip('/')
                bad=dict(payload,archive_sha256='0'*64)
                self.assertEqual((await client.post('/api/replay/delete',json=bad,headers={'Origin':origin})).status,409)
                self.assertTrue(self.event.exists())
                result=await client.post('/api/replay/delete',json=payload,headers={'Origin':origin})
                self.assertEqual(result.status,200);self.assertFalse(self.event.exists())
        asyncio.run(run())


if __name__=='__main__':unittest.main()
