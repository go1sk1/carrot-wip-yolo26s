import hashlib
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from pathlib import Path
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from . import storage_policy as storage
from . import usb_export
from .cloud_queue import DriveQueue
from .spool_lock import copying, event_lock, source_lock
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
        self.assertEqual(result['last_action']['reason'],'low_space_cleanup')

    def queued(self,name,age,segment=17):
        _,rows,data=read_event(self.event)
        path=event_archive(self.spool/name,[(dict(r,source_segment_index=segment),data[r['image']],None)
                                          for r in rows],{'label':name},[])
        os.utime(path,(age,age))
        return path

    def reclaim_one(self,expected):
        # Reproduce the reported 4.17 GB. Reaching the target must stop FIFO.
        disk=lambda _:SimpleNamespace(free=4_170_000_000 if expected.exists() else 4_710_000_000,total=32*1024**3)
        with patch.object(storage.shutil,'disk_usage',side_effect=disk):
            state=storage.maintain(self.spool,storage.WRITE_HEADROOM)
        self.assertFalse(expected.exists())
        self.assertEqual(state['last_action']['deleted_records'],1)
        self.assertFalse(state['low_space'])
        self.assertIsNone(state['notice'])
        self.assertEqual(state['waiting'],'')

    def test_usb_verification_keeps_only_active_event_and_queue_skips_retired_file(self):
        os.utime(self.event,(1,1))
        middle=self.queued('z-older.zip',2)
        last=self.queued('y-newer.zip',3)
        checking,finish=Event(),Event()
        sha=usb_export.sha256
        def verify(path):
            # The source descriptor is closed. Only the lease can protect it.
            if path.suffix=='.copying' and not checking.is_set():
                checking.set()
                if not finish.wait(10):raise TimeoutError('test did not release USB')
            return sha(path)
        with patch.object(usb_export,'sha256',side_effect=verify), ThreadPoolExecutor(1) as pool:
            worker=pool.submit(export_to,self.spool,self.usb)
            try:
                self.assertTrue(checking.wait(5))
                self.reclaim_one(middle)
                self.assertTrue(self.event.exists());self.assertTrue(last.exists())
                self.assertFalse((self.spool/'record-deletions'/(sha(self.event)+'.json')).exists())
            finally:finish.set()
            self.assertEqual(worker.result(timeout=10)['copied'],2)
        self.assertEqual({p.read_bytes() for p in self.usb.glob('*.zip')},{self.event.read_bytes(),last.read_bytes()})
        self.reclaim_one(self.event)
        self.assertTrue(last.exists())

    def test_drive_upload_lease_outlives_file_reads_and_releases_on_error(self):
        os.utime(self.event,(1,1))
        older=self.queued('next.zip',2)
        queue=DriveQueue({'folder_id':'abcdef123456','rclone_config':'unused'})
        def upload(source):
            self.assertEqual(source,self.event)
            self.reclaim_one(older)
            self.assertTrue(source.exists())
            raise OSError('simulated interruption')
        with patch.object(queue,'upload',side_effect=upload), self.assertRaisesRegex(OSError,'interruption'):
            queue.drain(self.spool)
        self.reclaim_one(self.event)

    def test_drive_copies_a_whole_record_before_moving_to_next_event(self):
        with patch('urllib.request.urlopen',side_effect=self.fixture.opener):
            logs=Path(capture(self.event,self.spool,'http://192.168.60.1:7000')['bundle'])
        os.utime(self.event,(1,1));other=self.queued('next.zip',2)
        queue=DriveQueue({'folder_id':'abcdef123456','rclone_config':'unused'})
        transferred=[]
        def upload(source):
            transferred.append(source)
            if source==logs:
                self.reclaim_one(other)
                self.assertTrue(self.event.exists());self.assertTrue(logs.exists())
            return {'verified':True}
        with patch.object(queue,'upload',side_effect=upload):
            self.assertEqual(queue.drain(self.spool),2)
        self.assertEqual(transferred,[self.event,logs])
        self.reclaim_one(self.event)

    def test_copying_supplement_protects_owner_and_cached_log(self):
        with patch('urllib.request.urlopen',side_effect=self.fixture.opener):
            logs=Path(capture(self.event,self.spool,'http://192.168.60.1:7000')['bundle'])
        os.utime(self.event,(1,1));other=self.queued('next.zip',2)
        with copying(self.spool,logs) as ready:
            self.assertTrue(ready)
            self.reclaim_one(other)
            self.assertTrue(self.event.exists());self.assertTrue(logs.exists())
            self.assertTrue((self.spool/'rlog-cache'/self.fixture.entry['segment']/'rlog.zst').exists())
        self.reclaim_one(self.event)
        self.assertFalse(logs.exists())

    def test_closed_journal_copy_skips_in_order_but_active_journal_never_retires(self):
        folder=self.spool.parent/'sessions/20261211T010203-1234abcd';folder.mkdir()
        first=folder/'track-events.1797000000000000000.jsonl';first.write_text('one')
        active=folder/'track-events.jsonl';active.write_text('active')
        os.utime(first,(1,1));os.utime(active,(0,0))
        with source_lock(self.spool,first,exclusive=True) as ready:
            self.assertTrue(ready)
            self.reclaim_one(self.event)
            self.assertTrue(first.exists())
        self.reclaim_one(first)
        self.assertTrue(active.exists())

    def test_interrupted_retirement_cannot_resume_during_copy(self):
        digest=hashlib.sha256(self.event.read_bytes()).hexdigest()
        with patch.object(storage,'_finish_deletion',side_effect=OSError('power loss')), self.assertRaises(OSError):
            storage.delete_event(self.spool,self.event.name,digest)
        journal=self.spool/'record-deletions'/(digest+'.json')
        before=journal.read_bytes()
        with copying(self.spool,self.event) as ready:
            self.assertTrue(ready)
            self.reclaim_one(self.queued('other.zip',2))
            self.assertTrue(self.event.exists());self.assertEqual(journal.read_bytes(),before)
        self.reclaim_one(self.event)
        self.assertEqual(json.loads(journal.read_text())['state'],'complete')

    def test_all_copying_waits_then_recovers_and_clears_old_notices(self):
        digest=hashlib.sha256(self.event.read_bytes()).hexdigest()
        disk=SimpleNamespace(free=4_170_000_000,total=32*1024**3)
        threshold=4096*1024**2+storage.WRITE_HEADROOM
        with patch.object(storage.shutil,'disk_usage',return_value=disk), event_lock(self.spool,digest) as locked:
            self.assertTrue(locked)
            state=storage.maintain(self.spool,storage.WRITE_HEADROOM)
            self.assertEqual(state['notice']['reason'],'low_space_blocked')
            self.assertIn('복사 중',state['waiting']);self.assertTrue(self.event.exists())
            self.assertFalse((self.spool/'record-deletions').exists())
            for action in ('low_space','low_space_blocked','low_space_cleanup'):
                storage.update_notice(self.spool,action,0,0)
                disk.free=threshold-1
                self.assertTrue(storage.status(self.spool)['low_space'])
                disk.free=threshold
                state=storage.maintain(self.spool,storage.WRITE_HEADROOM)
                self.assertIsNone(state['notice']);self.assertFalse(state['low_space'])
                self.assertEqual(state['last_action']['reason'],action)
                self.assertIsNone(storage.status(self.spool)['notice'])

    def test_other_confirmations_expire_but_low_space_still_shows(self):
        for reason in ('manual','usb_verified'):
            with patch.object(storage.time,'time',return_value=1000):
                storage.update_notice(self.spool,reason,1024,1)
                self.assertEqual(storage.status(self.spool)['notice']['reason'],reason)
            with patch.object(storage.time,'time',return_value=1006):
                self.assertIsNone(storage.status(self.spool)['notice'])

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
        self.assertEqual(result['last_action']['deleted_records'],1)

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
