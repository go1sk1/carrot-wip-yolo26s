"""Offline integration tests. Synthetic HEVC and Cap'n Proto, no personal recordings."""
from compression import zstd
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import av
import numpy as np
import archive
import auto_import as auto
import read_comma
import turnlab

A='12345678--0123456789--0'
B='12345679--0123456789--0'


def nothing(*args):
    pass


def movie():
    codec=av.CodecContext.create('libx265','w')
    codec.width,codec.height=160,100
    codec.pix_fmt='yuv420p'
    codec.options={'preset':'ultrafast','tune':'zerolatency',
                   'x265-params':'log-level=error:pools=none:frame-threads=1:bframes=0'}
    packets=[]
    for i in range(60):
        im=np.full((100,160,3),i,np.uint8)
        im[:,i:i+6,:]=255
        frame=av.VideoFrame.from_ndarray(im,format='rgb24').reformat(format='yuv420p')
        packets.extend(bytes(p) for p in codec.encode(frame))
    packets.extend(bytes(p) for p in codec.encode())
    return packets


def recording(packets,flag=b'0',torque=False,*,turn=True):
    def event(t):
        return archive.SCHEMA.Event.new_message(logMonoTime=t,valid=True)
    def stream():
        e=event(1)
        p=e.init('initData').params.init('entries',1)[0]
        p.key='AlwaysLateral'
        p.value=flag
        yield e.to_bytes()
        e=event(2)
        e.init('carParams').fingerprint=archive.FINGERPRINT
        yield e.to_bytes()
        for i in range(600):
            t=10**9+i*20_000_000
            e=event(t)
            v=e.init('carState')
            v.gear=2
            v.canValid=True
            v.vEgo=6.9
            v.yawRate=-.31 if turn and 100<=i<350 else 0
            v.steeringAngleDeg=-87 if v.yawRate else 0
            yield e.to_bytes()
            e=event(t)
            e.init('carControl').latActive=False
            yield e.to_bytes()
            e=event(t)
            e.init('carOutput').actuators.torque=.25 if torque and i==150 else 0
            yield e.to_bytes()
            if i%10==0:
                e=event(t)
                f=e.init('wideRoadEncodeIdx')
                f.frameId=f.segmentId=i//10
                f.len=len(packets[i//10])
                f.timestampEof=t
                f.flags=8 if i==0 else 0
                yield e.to_bytes()
    buf=zstd.compress(b''.join(stream()))
    return {'rlog.zst':buf,'qlog.zst':buf,'ecamera.hevc':b''.join(packets)}


class Device:
    parked=True
    pending=0
    name='test'
    route=('test','192.168.60.1',False)

    def __init__(self,source,fail=''):
        self.source,self.fail=source,fail
        self.files={k:{f:[len(v),1] for f,v in d.items()} for k,d in source.items()}
        self.sent=[]

    def copy(self,name,key,target,check):
        self.sent.append(key)
        v=self.source[name][key]
        target.write(v)
        if key=='ecamera.hevc':
            if self.fail=='disconnect':
                raise ConnectionError()
            if self.fail=='hash':
                return 'bad'
        return hashlib.sha256(v).hexdigest()

    def close(self):
        pass


class AutoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packets=movie()
        cls.good=recording(cls.packets)

    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.cfg=dict(enabled=True,store=str(self.root))
        auto.write_json(self.root/auto.PROFILE,self.cfg)

    def pull(self,ch):
        return auto.sync(ch,self.root,nothing,nothing)

    def train(self):
        return auto.train(self.root,[],nothing,nothing)

    def test_off_only_first_and_second_drive(self):
        ch=Device({A:self.good})
        with patch.object(auto,'connect',return_value=ch):
            self.assertEqual(auto.watch(self.root,once=True),0)
            self.assertEqual(len(ch.sent),3)
            first,s=turnlab.latest(self.root/'학습결과')
            self.assertTrue(s['automatic'] and s['manual'])
            self.assertIsNone(s['full']['cnn_gru'])
            self.assertTrue((first/'cnn_gru.npz').is_file())
            self.assertTrue((first/'성능비교.csv').is_file())
            self.assertEqual((s['turns'],s['folds'],s['assist'],s['all_ai']),(1,0,0,None))
            self.assertEqual(s['records'][0]['speed'],round(6.9*3.6,1))
            self.assertEqual(s['records'][0]['direction'],'우회전')
            self.assertGreater(s['samples'],20)
            self.assertEqual(self.pull(ch)['new'],0)
            self.train()
            self.assertEqual(len(ch.sent),3)
            self.assertEqual(turnlab.latest(self.root/'학습결과')[0],first)
        self.assertEqual(self.pull(Device({B:self.good}))['new'],1)
        with patch.object(auto,'connect',return_value=None):
            auto.watch(self.root,once=True)
        second,s=turnlab.latest(self.root/'학습결과')
        self.assertNotEqual(first,second)
        self.assertEqual((s['turns'],s['folds'],s['assist'],s['reused']),(2,2,0,1))
        self.assertEqual(len(s['all_ai']),6)
        self.assertEqual(len(s['full']['cnn_gru']),6)
        self.assertEqual(len(s['full']['fusion']),6)
        self.assertEqual(s['full']['wheel_samples'],0)
        self.assertTrue(s['steering_truth'])
        self.assertEqual(len(s['full']['wheel']['fusion']),6)
        self.assertEqual(auto.file_hash(second/'fusion.npz'),s['models']['결합']['sha256'])
        self.assertIn('결합',auto.read_json(self.root/auto.TRAIN)['summary'])
        self.assertEqual(auto.file_hash(second/'vehicle_mlp.npz'),s['models']['차량 MLP']['sha256'])
        self.assertEqual(s['full']['samples'],s['samples'])
        self.assertEqual(auto.file_hash(second/'cnn_gru.npz'),s['models']['CNN+GRU']['sha256'])
        self.assertTrue(all(m['pc_p95_ms']>=m['pc_median_ms']>0 for m in s['models'].values()))
        self.assertEqual(auto.file_hash(second/'turn_model.npz'),s['sha256'])

    def _setup_automatic(self):
        self.assertEqual(self.pull(Device({A:self.good}))['new'],1)
        self.train()
        return auto.read_json(self.root/auto.TRAIN)

    def _append_straight(self,name=B):
        sample=recording(self.packets,turn=False)
        self.assertEqual(self.pull(Device({name:sample}))['new'],1)

    def _expect_full(self,exclude=()):
        with patch.object(auto.pipeline,'run',side_effect=auto.pipeline.NoTurns('재검사')) as run:
            self.assertIn('추가 주행 대기',auto.train(self.root,exclude,nothing,nothing))
        run.assert_called_once()

    def test_reuse_legacy_after_multiple_turnless_drives(self):
        before=self._setup_automatic()
        self.assertNotIn('scanned_segments',before)
        with patch.object(auto.pipeline,'run',side_effect=AssertionError('unexpected fit')) as run:
            for n,name in enumerate((B,'12345670--0123456789--3'),2):
                self._append_straight(name)
                self.assertEqual(self.train(),before['summary'])
                after=auto.read_json(self.root/auto.TRAIN)
                self.assertEqual(after['result'],before['result'])
                self.assertEqual(after['scanned_segments'],n)
                self.assertNotEqual(after['token'],before['token'])
                with patch.object(archive,'scan',side_effect=AssertionError('duplicate scan')):
                    self.assertEqual(self.train(),before['summary'])
        run.assert_not_called()
        # An arrival following a skipped route may complete an old partial turn.
        self._append_straight(B[:-1]+'1')
        self._expect_full()

    def test_straight_continuation_can_change_margins(self):
        self._setup_automatic()
        self._append_straight(A[:-1]+'1')
        self._expect_full()

    def test_new_turn_not_reused_after_straight_route(self):
        self._setup_automatic()
        self._append_straight()
        self.train()
        self.pull(Device({'1234567a--0123456789--1':self.good}))
        self._expect_full()

    def test_new_exclusions_do_not_reuse(self):
        self._setup_automatic()
        self._append_straight()
        self._expect_full(['different'])

    def test_scoring_revision_does_not_reuse(self):
        self._setup_automatic()
        self._append_straight()
        with patch.object(auto.pipeline,'TRAINING_REVISION','changed'):
            self._expect_full()

    def test_notes_or_incomplete_results_never_reused(self):
        before=self._setup_automatic()
        self._append_straight()
        def uncertain(segs,notes,check,say):
            notes.append('불확실')
            return []
        with patch.object(archive,'scan',side_effect=uncertain):
            self._expect_full()
        auto.write_json(self.root/auto.TRAIN,before)
        (self.root/'학습결과'/before['result']/'turn_model.npz').write_bytes(b'altered')
        self._expect_full()

    def test_changed_old_token_or_capture_not_reused(self):
        before=self._setup_automatic()
        self._append_straight()
        auto.write_json(self.root/auto.TRAIN,dict(before,token='a'*64))
        self._expect_full()
        auto.write_json(self.root/auto.TRAIN,before)
        raw=self.root/'realdata'/A/'ecamera.hevc'
        data=raw.read_bytes()
        raw.write_bytes(bytes([data[0]^1])+data[1:])
        with self.assertRaisesRegex(ValueError,'해시 불일치'):
            self.train()
        self.assertEqual(auto.read_json(self.root/auto.TRAIN),before)

    def test_cancel_or_changed_collection_does_not_advance(self):
        before=self._setup_automatic()
        self._append_straight()
        with patch.object(archive,'scan',side_effect=archive.Stop):
            with self.assertRaises(archive.Stop):
                self.train()
        self.assertEqual(auto.read_json(self.root/auto.TRAIN),before)
        items=auto.approved(self.root)
        with patch.object(auto,'approved',side_effect=[items,items[:1]]):
            with self.assertRaisesRegex(ValueError,'확인 중'):
                self.train()
        self.assertEqual(auto.read_json(self.root/auto.TRAIN),before)
        self.assertEqual(self.train(),before['summary'])

    def test_old_queued_or_incomplete_ai_not_mistaken_for_done(self):
        self._setup_automatic()
        self._append_straight()
        import coach
        auto.write_json(self.root/coach.CONFIG,{'enabled':True})
        with patch.object(auto.pipeline,'run',side_effect=auto.pipeline.NoTurns('재검사')) as run:
            auto.train(self.root,[],nothing,nothing,self.root)
        run.assert_called_once()

    def test_on_missing_and_conflicting_logs(self):
        on=recording(self.packets,b'1')
        ch=Device({A:on,B:recording(self.packets,b'')})
        self.assertEqual(self.pull(ch)['skipped'],2)
        self.assertNotIn('ecamera.hevc',ch.sent)
        mixed={**self.good,'rlog.zst':on['rlog.zst']}
        ch=Device({'12345670--0123456789--0':mixed})
        self.assertEqual(self.pull(ch)['skipped'],1)
        self.assertNotIn('ecamera.hevc',ch.sent)
        self.assertEqual(auto.approved(self.root),[])

    def test_steering_output(self):
        self.pull(Device({A:recording(self.packets,torque=True)}))
        self.assertIn('추가 주행 대기',self.train())
        self.assertFalse((self.root/'학습결과').exists())

    def test_disconnection_and_hash(self):
        for failure in ('disconnect','hash'):
            with self.assertRaises(OSError):
                self.pull(Device({A:self.good},failure))
            self.assertFalse((self.root/'realdata'/A).exists())
            self.assertFalse(list(self.root.glob('.receiving-*')))
        self.assertEqual(self.pull(Device({A:self.good}))['new'],1)
        f=self.root/'realdata'/A/'ecamera.hevc'
        f.write_bytes(bytes(f.stat().st_size))
        with self.assertRaisesRegex(ValueError,'해시'):
            self.train()

    def test_driving_and_paths(self):
        ch=Device({A:self.good})
        ch.parked=False
        with self.assertRaises(ValueError):
            self.pull(ch)
        self.assertEqual(ch.sent,[])
        self.assertFalse(auto.validate('../'+A,ch.files[A]))
        self.assertFalse(auto.validate(A,dict(ch.files[A],dcamera=[1,2])))
        with self.assertRaises(ValueError):
            auto.host('example.com')
        with self.assertRaises(ValueError):
            auto.host('-oProxyCommand=test')

    def test_remote_filters(self):
        from os import utime
        d=self.root/A
        d.mkdir()
        for key in ('rlog.zst','ecamera.hevc','dcamera.hevc','other'):
            f=d/key
            f.write_bytes(b'v')
            utime(f,(100,100))
        with patch.object(read_comma,'DATA',self.root),patch.object(read_comma,'PARAMS',self.root):
            self.assertEqual(set(read_comma.inventory()[0][A]),{'rlog.zst','ecamera.hevc'})
            (d/'ecamera.hevc.lock').touch()
            self.assertEqual(read_comma.inventory(),({},1))
            for key in ('IsOnroad','IsEngaged','IsOffroad'):
                (self.root/key).write_bytes(b'1' if key=='IsOffroad' else b'0')
            self.assertTrue(read_comma.parked())
            (self.root/'IsEngaged').write_bytes(b'1')
            self.assertFalse(read_comma.parked())

    def test_disabled_and_single_owner(self):
        auto.write_json(self.root/auto.PROFILE,dict(self.cfg,enabled=False))
        with patch.object(auto,'connect') as conn:
            auto.watch(self.root,once=True)
            conn.assert_not_called()
        with auto.exclusive(self.root/'agent.lock') as acquired:
            self.assertTrue(acquired and auto.active(self.root))
            auto.watch(self.root,once=True)
            self.assertTrue((self.root/auto.REQUEST).exists())
        self.assertFalse(auto.active(self.root))


if __name__=='__main__':
    unittest.main()
