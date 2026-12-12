from fractions import Fraction
import struct
from types import SimpleNamespace
import unittest

from .live_protocol import FrameSync, StateHistory, decode_compact, rtp_timestamp


class ProtocolTests(unittest.TestCase):
    def test_decode_telemetry_waits_for_its_mapping_and_expires(self):
        sync=FrameSync()
        sync.note_decode(5,10.,10.014)
        self.assertEqual(sync.camera_timing(5,10.015),{})
        sync.add(struct.pack('>4sIIQ',b'CVF2',45,5,123),10.02)
        self.assertAlmostEqual(sync.camera_timing(5,10.03)['rtp_complete_to_receive_ms'],14.)
        self.assertFalse(sync.camera_timing(sync.add_usb(46,5,10.03),10.04))
        self.assertFalse(sync.camera_timing(5,13.))
        for i in range(200):sync.note_decode(i,14.,14.02)
        self.assertEqual(len(sync.decoded),64)

    def test_exact_rtp_mapping_and_expiry(self):
        sync=FrameSync()
        self.assertFalse(sync.add(b'bad',1))
        self.assertTrue(sync.add(struct.pack('>4sII',b'CVF1',123,0xfffffffe),1))
        self.assertEqual(sync.frame_id(0xfffffffe,1.1),123)
        self.assertIsNone(sync.frame_id(0xfffffffd,1.1))
        self.assertIsNone(sync.frame_id(0xfffffffe,3.01))
        for i in range(300):
            sync.add(struct.pack('>4sII',b'CVF1',i,i),2)
        self.assertEqual(len(sync.rows),256)

    def test_pts_origin_wrap_and_missing_adapter(self):
        frame=SimpleNamespace(pts=9000,time_base=Fraction(1,90000))
        receiver=SimpleNamespace(_RTCRtpReceiver__timestamp_mapper=SimpleNamespace(_origin=0xfffffff0))
        self.assertEqual(rtp_timestamp(receiver,frame),8984)
        self.assertIsNone(rtp_timestamp(SimpleNamespace(),frame))

    def test_batch_compatibility_and_truncation(self):
        frame=struct.pack('<4sBBHI',b'CVS1',11,0,3,70)+b'\x02'+struct.pack('<Q',123456789)
        decoded=decode_compact(frame)[0]
        self.assertEqual(decoded[0],'roadCameraState')
        self.assertEqual(decoded[2]['timestampEof'],123456789)
        batch=b'CVB1'+struct.pack('<HI',1,len(frame))+frame
        self.assertEqual(decode_compact(batch),[decoded])
        for malformed in (batch[:-1],batch+b'x',frame[:-1],b'CVS1',struct.pack('<4sBBH',b'CVS1',9,0,1)):
            with self.assertRaises((ValueError,struct.error)):
                decode_compact(malformed)

    def test_model_requires_exact_frame_and_freshness(self):
        h=StateHistory()
        h.update('modelV2',65535,{'frameId':100},1)
        self.assertTrue(h.update('modelV2',0,{'frameId':101},1.05))
        self.assertFalse(h.update('modelV2',65534,{'frameId':999},1.06))
        self.assertFalse(h.update('modelV2',0,{'frameId':999},1.07))
        h.update('carState',1,{'vEgo':12},1.04)
        self.assertTrue(h.associated(100,1.1)['model_frame_id_exact'])
        self.assertFalse(h.associated(102,1.1)['model_frame_id_exact'])
        self.assertFalse(h.associated(None,1.1)['model_frame_id_exact'])
        self.assertFalse(h.associated(101,1.6)['model_frame_id_exact'])
        self.assertNotIn('carState',h.associated(101,1.6))
        self.assertEqual(h.associated(101,1.1)['carState']['association'],'nearby-receipt-time-only')


if __name__=='__main__':
    unittest.main()
