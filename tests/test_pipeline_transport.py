import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path

from yolop.config import Config
from yolop.core import Pipeline
from yolop.protocol import decode, encode, pack_pair, unpack_pair
from yolop.relay import Relay, make_server
from yolop.sync import SyncError
from yolop.transport import Client, LatestSlot
from tests.helpers import FakePerception, model, pair, result


class PipelineTests(unittest.TestCase):
    def test_dual_camera_and_no_duplicate(self):
        cfg=Config();p=Pipeline(cfg,FakePerception(cfg));sample=pair()
        out,observations=p.process(sample,1_020_000_000)
        self.assertEqual(set(observations),{'road','wide'})
        self.assertTrue(out['control_enabled'])
        with self.assertRaises(SyncError):p.process(sample,1_030_000_000)

    def test_unvalidated_calibration_holds_actual_control(self):
        cfg=Config();p=Pipeline(cfg,FakePerception(cfg,False))
        out,_=p.process(pair(),1_020_000_000)
        self.assertEqual(out['hold'],'calibration_or_vehicle_invalid')
        self.assertIsNone(out['accel_limit_mps2'])

    def test_late_inference_and_reconnect_reset(self):
        cfg=Config();p=Pipeline(cfg,FakePerception(cfg))
        times=iter([0,250_000_000])
        with self.assertRaises(SyncError):p.process(pair(),1_020_000_000,lambda:next(times))
        out,_=p.process(pair(model(session='new')),1_020_000_000)
        self.assertEqual(out['session'],'new')


class ProtocolTests(unittest.TestCase):
    def test_roundtrip_preserves_original_frame_metadata(self):
        sample=pair();restored=unpack_pair(decode(encode(pack_pair(sample))))
        self.assertEqual(restored.model,sample.model)
        self.assertEqual(restored.wide.frame_id,sample.wide.frame_id)
        self.assertEqual(restored.road.capture_ns,sample.road.capture_ns)

    def test_latest_slot_never_accumulates_backlog(self):
        slot=LatestSlot()
        for i in range(100):slot.put(i)
        self.assertEqual(slot.take(),99)
        self.assertEqual(slot.replaced,99)

    def test_nonfinite_json_rejected(self):
        with self.assertRaises(ValueError):decode(b'{"x":NaN}')
        with self.assertRaises(ValueError):encode({'x':float('inf')})

    def test_authenticated_http_exchange_and_result_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            relay=Relay(Config(),Path(tmp)/'result.json',clock_ns=lambda:1_020_000_000)
            relay.publish(pair())
            key=b'x'*32
            server=make_server(relay,key,('127.0.0.1',0))
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            client=Client('127.0.0.1',server.server_port,key)
            try:
                response,_=client.exchange(0,Config())
                self.assertIsNotNone(response['pair'])
                good=result(sequence=response['sequence'])
                response,_=client.exchange(response['sequence'],Config(),good)
                self.assertTrue(response['accepted'])
                self.assertTrue((Path(tmp)/'result.json').exists())
                response,_=client.exchange(0,Config(),good)
                self.assertFalse(response['accepted'])
                bad=Client('127.0.0.1',server.server_port,b'y'*32)
                with self.assertRaises(ValueError):bad.exchange(0,Config())
                bad.close()
            finally:
                client.close();server.shutdown();server.server_close();thread.join()

    def test_settings_apply_without_vehicle_admission_and_invalidate_old_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            relay=Relay(Config(),Path(tmp)/'r',clock_ns=lambda:1_020_000_000)
            relay.publish(pair())
            response=relay.exchange({'request_id':'a'*32,'after_sequence':0,'settings':Config(max_cutin_speed_kph=45).to_dict()})
            self.assertIsNone(response['settings_error'])
            relay.parked=True
            response=relay.exchange({'request_id':'b'*32,'settings':Config(max_cutin_speed_kph=45).to_dict()})
            self.assertEqual(response['settings']['max_cutin_speed_kph'],45)
            self.assertIsNone(response['pair'])
