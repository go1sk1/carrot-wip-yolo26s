"""Opt-in front archiving. Real Cap'n Proto times, local mock reader, no device."""
from compression import zstd
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import archive
import auto_import as auto
import front_capture as front
import read_comma
from test_auto import A, B, Device, movie, nothing, recording


def minute(number,begin,packets,active=None):
    """Six-second files with one continuous manual turn across their boundaries."""
    def event(step):
        return archive.SCHEMA.Event.new_message(logMonoTime=10**9+step*20_000_000,valid=True)
    def events():
        e=event(number*300)
        pair=e.init('initData').params.init('entries',1)[0]
        pair.key,pair.value='AlwaysLateral',b'0'
        yield e.to_bytes()
        e=event(number*300)
        e.init('carParams').fingerprint=archive.FINGERPRINT
        yield e.to_bytes()
        for i in range(300):
            j=number*300+i
            e=event(j)
            car=e.init('carState')
            car.gear=2
            car.canValid=True
            car.vEgo=6.9
            car.yawRate=.31 if begin<=j<begin+250 else 0.
            car.steeringAngleDeg=87. if car.yawRate else 0.
            yield e.to_bytes()
            e=event(j)
            e.init('carControl').latActive=j==active
            yield e.to_bytes()
            e=event(j)
            e.init('carOutput').actuators.torque=0.
            yield e.to_bytes()
            if not i%5:
                for name in ('roadEncodeIdx','wideRoadEncodeIdx'):
                    e=event(j)
                    frame=e.init(name)
                    frame.frameId=j//5
                    frame.segmentId=i//5
                    frame.segmentNum=number
                    frame.timestampEof=e.logMonoTime
                    frame.len=len(packets[i//5])
                    frame.flags=8 if not i else 0
                    yield e.to_bytes()
    log=zstd.compress(b''.join(events()))
    video=b''.join(packets)
    return {'rlog.zst':log,'qlog.zst':log,'ecamera.hevc':video,front.VIDEO:video}


class FrontTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packets=movie()
        cls.wide=recording(cls.packets)
        cls.both=dict(cls.wide,**{front.VIDEO:b''.join(cls.packets)})

    def setUp(self):
        work=tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root=Path(work.name)
        self.folder=self.root/front.FOLDER
        self.memo={}
        self.cfg=dict(store=str(self.root),enabled=True,front_turns=True)
        auto.write_json(self.root/auto.PROFILE,self.cfg)

    def sync(self,ch,drop=()):
        auto.sync(ch,self.root,nothing,nothing)
        return front.sync(ch,self.root,drop,nothing,nothing,self.memo)

    def split(self,begin,active=None):
        return Device({A[:-1]+str(i):minute(i,begin,self.packets,active) for i in range(5)})

    def test_previous_minute_and_turn_crossing(self):
        ch=self.split(735)  # 14.7 to 19.68, plus 3.2 before and 2 after
        s=self.sync(ch)
        self.assertEqual((s['turns'],s['selected'],s['saved'],s['new']),(1,3,3,3))
        self.assertEqual({f.parent.name for f in self.folder.glob('*/fcamera.hevc')},
                         {A[:-1]+d for d in '123'})
        self.assertEqual(ch.sent.count(front.VIDEO),3)
        self.assertFalse(list((self.root/'realdata').glob('*/fcamera.hevc')))
        self.assertFalse(any(front.VIDEO in r['meta'] for r in auto.read_json(self.root/auto.INDEX).values()))
        with patch.object(archive,'scan',side_effect=AssertionError('re-scanned unchanged route')):
            self.assertEqual(self.sync(ch)['new'],0)
        self.assertEqual(ch.sent.count(front.VIDEO),3)

    def test_recovery_only_and_late_minute(self):
        full=self.split(605)  # 12.1 to 17.08, recovery crosses 18 s
        early=Device({n:v for n,v in full.source.items() if n[-1] in '012'})
        self.assertEqual(self.sync(early)['saved'],2)
        self.assertEqual(self.sync(full)['new'],1)
        self.assertTrue((self.folder/(A[:-1]+'3')/front.VIDEO).is_file())
        self.assertFalse((self.folder/(A[:-1]+'4')).exists())

    def test_no_copy_with_intervention_or_exclusion(self):
        self.assertEqual(self.sync(self.split(735,800))['selected'],0)
        self.assertFalse(list(self.folder.glob('*/*.hevc')))
        self.assertEqual(self.sync(Device({B:self.both}),[B+'@3.000'])['selected'],0)

    def test_assisted_cutin_and_invalid_control_do_not_opt_in(self):
        bad=Device({A:{**recording(self.packets,flag=b'1'),front.VIDEO:b'front'},
                    B:{**recording(self.packets,torque=True),front.VIDEO:b'front'}})
        auto.sync(bad,self.root,nothing,nothing,assisted=True)
        self.assertEqual(front.sync(bad,self.root,[],nothing,nothing,self.memo)['selected'],0)
        self.assertNotIn(front.VIDEO,bad.sent)

    def test_delayed_front_keeps_learning_fingerprint_and_receipts(self):
        s=self.sync(Device({A:self.wide}))
        self.assertEqual((s['selected'],s['missing'],s['failed']),(1,1,0))
        wide=self.root/'realdata'/A/'verified.json'
        receipt=wide.read_bytes()
        old=['1.10.0',[],[(p.name,m) for p,m in auto.approved(self.root)]]
        token=hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest()
        auto.write_json(self.root/auto.TRAIN,dict(token=token,summary='cached'))
        ch=Device({A:self.both})
        s=self.sync(ch)
        self.assertEqual((s['saved'],s['new'],s['missing'],s['failed']),(1,1,0,0))
        self.assertEqual(ch.sent,[front.VIDEO])
        self.assertEqual(receipt,wide.read_bytes())
        with patch.object(auto.pipeline,'run',side_effect=AssertionError('unexpected fit')):
            self.assertEqual(auto.train(self.root,[],nothing,nothing),'cached')
        self.assertEqual(self.sync(Device({}))['saved'],1)
        self.assertEqual(self.sync(ch,[A+'@3.000'])['selected'],0)
        self.assertTrue((self.folder/A/front.VIDEO).is_file())

    def test_failure_does_not_publish_partial_files_or_overwrite(self):
        ch=Device({A:self.both})
        auto.sync(ch,self.root,nothing,nothing)
        with patch.object(ch,'copy',side_effect=ConnectionError('closed')):
            with self.assertRaises(ConnectionError):
                self.sync(ch)
        self.assertFalse(list(self.folder.iterdir()))
        with patch.object(ch,'copy',return_value='0'*64):
            self.assertEqual(self.sync(ch)['failed'],1)
        self.assertFalse((self.folder/A).exists())
        self.assertFalse(list(self.folder.glob('.receiving-*')))
        self.assertEqual(self.sync(ch)['new'],1)
        file=self.folder/A/front.VIDEO
        file.write_bytes(b'x'*file.stat().st_size)
        self.assertEqual(self.sync(ch)['failed'],1)
        self.assertEqual(file.read_bytes()[:1],b'x')

    def test_bad_size_wrong_peer_record_and_low_disk(self):
        ch=Device({A:self.both})
        auto.sync(ch,self.root,nothing,nothing)
        ch.files[A][front.VIDEO]=[front.MAX_BYTES+1,1]
        self.assertEqual(self.sync(ch)['failed'],1)
        ch=Device({A:self.both})
        ch.files[A]['rlog.zst'][1]+=1
        self.assertEqual(self.sync(ch)['failed'],1)
        self.assertNotIn(front.VIDEO,ch.sent)
        with patch.object(front.shutil,'disk_usage') as disk:
            disk.return_value.free=auto.RESERVE
            self.assertEqual(self.sync(Device({A:self.both}))['failed'],1)
        self.assertFalse((self.folder/A).exists())

    def test_default_opt_out_and_reader_metadata(self):
        ch=Device({A:self.both})
        cfg=dict(store=str(self.root),enabled=True)
        auto.write_json(self.root/auto.PROFILE,cfg)
        with patch.object(auto,'connect',return_value=ch),patch.object(auto,'train',return_value='trained'):
            self.assertEqual(auto.watch(self.root,once=True),0)
            self.assertNotIn(front.VIDEO,ch.sent)
            self.assertFalse(self.folder.exists())
            auto.write_json(self.root/auto.PROFILE,self.cfg)
            self.assertEqual(auto.watch(self.root,once=True),0)
            self.assertEqual(ch.sent.count(front.VIDEO),1)
            self.assertEqual(auto.read_json(self.root/auto.STATUS)['front']['saved'],1)
        src=self.root/A
        src.mkdir()
        for key in ('ecamera.hevc','rlog.zst',front.VIDEO,'dcamera.hevc'):
            path=src/key
            path.write_bytes(b'x')
            os.utime(path,(10,10))
        with patch.object(read_comma,'DATA',self.root):
            self.assertEqual(set(read_comma.inventory()[0][A]),{'ecamera.hevc','rlog.zst',front.VIDEO})
            (src/front.VIDEO).write_bytes(b'')
            self.assertEqual(set(read_comma.inventory()[0][A]),{'ecamera.hevc','rlog.zst'})

    def test_failure_keeps_wide_learning_active(self):
        ch=Device({A:self.both})
        with patch.object(auto,'connect',return_value=ch),patch.object(auto,'train',return_value='ok') as train, \
                patch.object(front,'sync',side_effect=ConnectionError('closed')):
            self.assertEqual(auto.watch(self.root,once=True),0)
            train.assert_called_once()
            state=auto.read_json(self.root/auto.STATUS)
            self.assertEqual(state['front']['failed'],1)
            self.assertEqual(state['training'],'ok')

    def test_changed_log_blocks_only_its_drive(self):
        ch=Device({A:self.both,B:self.both})
        auto.sync(ch,self.root,nothing,nothing)
        path=self.root/'realdata'/A/'rlog.zst'
        path.write_bytes(bytes(path.stat().st_size))
        s=self.sync(ch)
        self.assertEqual((s['saved'],s['failed']),(1,1))
        self.assertFalse((self.folder/A).exists())
        self.assertTrue((self.folder/B/front.VIDEO).is_file())
        self.assertIn(A.rsplit('--',1)[0],auto.read_json(self.folder/front.STATUS)['route_errors'])
        path.write_bytes(self.both['rlog.zst'])
        self.assertEqual(self.sync(ch)['saved'],2)

    def test_watcher_survives_changing_front_setting_during_copy(self):
        seen=[]
        def change(agent,cfg):
            seen.append(cfg['front_turns'])
            self.assertLessEqual(len(seen),2)
            if len(seen)==1:
                auto.write_json(self.root/auto.PROFILE,dict(cfg,front_turns=False))
            else:
                auto.write_json(self.root/auto.PROFILE,dict(cfg,enabled=False))
            raise archive.Stop('설정 변경')
        with patch.object(auto.Monitor,'cycle',change):
            self.assertEqual(auto.watch(self.root),0)
        self.assertEqual(seen,[True,False])


if __name__=='__main__':
    unittest.main()
