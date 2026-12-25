"""Isolation between shared GPU launches, frames and calibrated cameras."""
import time
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from tests.helpers import pair
from tests.test_perception import calibration
from yolop.config import Config
from yolop.relay import Relay, make_server
from yolop.tensorrt_backend import TensorRTBackend
from yolop.transport import Client, N16_NAV, N16_SLOT_NS, Worker, preview_start
from yolop.vision import Perception


class ReusedOutputs:
    size = (320, 320)

    def __init__(self):
        self.calls = 0
        self.outputs = {"det_out":np.zeros((1,1,6),np.float32),
                        "lane_line_seg":np.zeros((1,2,320,320),np.float32),
                        "drive_area_seg":np.zeros((1,2,320,320),np.float32)}

    def infer_borrowed(self, tensor):
        self.calls += 1
        flag = self.calls % 2 == 1
        for scores in ("lane_line_seg", "drive_area_seg"):
            self.outputs[scores][0,1].fill(float(flag))
        self.outputs["det_out"][0,0] = [160,180,20,20,.97 if flag else .2,.99]
        return self.outputs


class SharedGPU(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.backend = ReusedOutputs()
        self.p = pair()
        self.frames = {"road":self.p.road,"wide":self.p.wide}
        self.cv = Perception(self.backend, {k:replace(calibration(),camera=k) for k in self.frames}, self.cfg)
        self.worker = Worker(self.cfg, self.cv, None, SimpleNamespace(update=Mock()))

    def test_pair_decodes_first_before_readback_and_drains_failed_decodes(self):
        order = []
        class Backend(ReusedOutputs):
            infer_pair = TensorRTBackend.infer_pair
            def _launch(self, tensor):
                order.append("wide launch")
                self.tensor = tensor
            def _read(self):
                order.append("wide read")
                return self.infer_borrowed(self.tensor)
        self.cv.backend = b = Backend()
        original = self.cv._decode
        def decode(frame, tx, outputs):
            order.append(frame.camera)
            return original(frame,tx,outputs)
        self.cv._decode = decode
        self.cv.prefetch(self.frames)
        self.assertEqual(order, ["wide launch","road","wide read","wide"])
        self.assertTrue(self.cv.infer(self.p.road,self.p.model)["drive_mask"].all())
        self.assertFalse(self.cv.infer(self.p.wide,self.p.model)["drive_mask"].any())
        self.cv._decode = Mock(side_effect=ValueError("bad road"))
        with self.assertRaisesRegex(ValueError, "bad road"):
            self.cv.prefetch(self.frames)
        self.assertEqual(b.calls,4)
        self.assertFalse(self.cv.cache)
        self.assertEqual(order[-2:],["wide launch","wide read"])

    def test_delay_uses_elapsed_time_not_clock_offset(self):
        road = self.p.road
        local = 123_456_789_000_000
        def timing(age=8, transfer=4, gap=50, previous=42, identity=N16_NAV):
            prior = (identity,road.capture_ns-gap*1_000_000,previous*1_000_000)
            return preview_start(road,road.capture_ns+age*1_000_000,local,local+transfer*1_000_000,prior)
        for age in (0,6,12,15):
            self.assertEqual(timing(age),local+N16_SLOT_NS-age*1_000_000)
        self.assertEqual(timing(transfer=19),local+40_000_000)
        self.assertEqual(timing(identity="a"*64),local)
        self.assertIsNone(preview_start(road,road.capture_ns,local,local,None))
        self.assertEqual(timing(previous=47),local+37_500_000)
        self.assertEqual(timing(previous=51),local+39_000_000)
        for params in (dict(age=16), dict(age=-1),dict(gap=100),dict(gap=35),dict(previous=53)):
            self.assertIsNone(timing(**params))

    def test_processing_one_pair_cannot_erase_the_next_preview_or_its_wakeup(self):
        w = self.worker
        newer = {k:replace(v,frame_id=v.frame_id+1,capture_ns=v.capture_ns+50_000_000)
                 for k,v in self.frames.items()}
        for frames,generation,keep in ((newer,1,True),(self.frames,2,True),
                                       (newer,0,False),(self.frames,1,False)):
            queued = (frames,self.cfg,generation,None)
            w.preview.put(queued)
            w.ready.clear()
            w._retire_preview(self.p,1)
            self.assertEqual(w.ready.is_set(),keep)
            self.assertIs(w.preview.take(0),queued if keep else None)

    def test_late_or_skipped_n16_requires_the_actual_pair_before_launch(self):
        w = self.worker
        w.ready.wait = Mock()
        self.assertFalse(w._preview_current(self.frames,self.cfg,0,None))
        w.ready.wait.assert_called_once_with(.060)
        w.incoming.put((pair(),))
        self.assertFalse(w._preview_current(self.frames,self.cfg,0,None))
        w.incoming.put((self.p,))
        self.assertTrue(w._preview_current(self.frames,self.cfg,0,None))

    def test_expired_idle_connection_is_replaced_without_replaying_a_result(self):
        import threading
        with tempfile.TemporaryDirectory() as root:
            relay = Relay(self.cfg,Path(root)/"result.json")
            key = b"o"*32
            with make_server(relay,key,("127.0.0.1",0)) as server:
                thread = threading.Thread(target=server.serve_forever,daemon=True)
                thread.start()
                client = Client("127.0.0.1",server.server_port,key)
                try:
                    client.exchange(0,self.cfg)
                    initial = client.connection
                    client.last_reply -= 1_600_000_000
                    client.exchange(0,self.cfg,result_only=True)
                    self.assertIsNot(client.connection,initial)
                    self.assertEqual(len(relay.requests),2)
                finally:
                    client.close()
                    server.shutdown()
                    thread.join(2)

    def test_not_reused_across_cameras_or_an_equal_but_distinct_frame(self):
        self.cv.prefetch(self.frames)
        self.assertEqual(self.backend.calls, 2)
        road = self.cv.infer(self.p.road,self.p.model)
        wide = self.cv.infer(self.p.wide,self.p.model)
        self.assertTrue(road["drive_mask"].all())
        self.assertTrue(road["lane_mask"].all())
        self.assertEqual(len(road["alignment_contacts"]), 1)
        self.assertFalse(wide["drive_mask"].any())
        self.assertEqual(len(wide["alignment_contacts"]), 0)
        self.assertEqual(self.cv.cache_hits,2)
        self.cv.prefetch(self.frames)
        self.cv.infer(replace(self.p.road),self.p.model)
        self.cv.calibrations["wide"] = replace(self.cv.calibrations["wide"],contact_bias=.001)
        self.cv.infer(self.p.wide,self.p.model)
        self.assertEqual(self.cv.cache_hits, 2)
        self.assertEqual(self.backend.calls, 6)
        self.assertTrue(road["lane_mask"].all())

    def test_wakeup_aborts_superseded_or_invalid_preview(self):
        w = self.worker
        w.ready.wait = Mock()
        def current():
            return w._preview_current(self.frames,self.cfg,0,time.monotonic_ns()+20_000_000)

        self.assertTrue(current())
        self.assertTrue(w.ready.wait.called)
        w.incoming.put((self.p,))
        w.ready.set()
        self.assertTrue(current())
        w.incoming.put((pair(),))
        self.cv.prefetch(self.frames,current)
        self.assertEqual(self.backend.calls,0)
        w.incoming.clear()
        self.assertFalse(current())
        w.ready.clear()
        w.configure(dict(control_enabled=False))
        self.assertFalse(current())

    def test_model_already_available_does_not_wait_for_scheduling_slot(self):
        self.worker.ready.set()
        self.worker.incoming.put((self.p,))
        self.worker.ready.wait = Mock(wraps=self.worker.ready.wait)
        self.assertTrue(self.worker._preview_current(self.frames,self.cfg,0,0))
        self.worker.ready.wait.assert_not_called()

    def test_native_timings_keep_overruns_but_not_duplicates_other_models_or_stale_data(self):
        with tempfile.TemporaryDirectory() as root:
            now = [1_000_000_000]
            relay = Relay(self.cfg,Path(root)/"test.json",clock_ns=lambda:now[0])
            md = SimpleNamespace(meta=SimpleNamespace(cutinModelSha256=N16_NAV))
            for i in range(205):
                now[0] += 50_000_000
                md.timestampEof = now[0]-42_000_000
                md.modelExecutionTime = .050 if i%10==0 else .038
                relay.record_timing(md,now[0])
                relay.record_timing(md,now[0])
            def read(n):
                return relay.exchange({"request_id":f"{n:032x}"})["source"]["model_timing"]
            self.assertEqual(read(1),dict(model="N16 Nav",samples=200,overrun=20,median_ms=38.,p95_ms=50.))
            md.meta.cutinModelSha256 = "b"*64
            md.modelExecutionTime = .039
            md.timestampEof += 1
            relay.record_timing(md,now[0])
            self.assertEqual(read(2),dict(model="bbbbbbbb",samples=1,overrun=0,median_ms=39.,p95_ms=39.))
            md.modelExecutionTime = float("nan")
            relay.record_timing(md,now[0])
            self.assertEqual(read(3)["samples"],1)
            now[0] += 1_000_000_000
            self.assertIsNone(read(4))

    def test_plan_comparison_uses_exact_model_publication_and_absolute_arrival(self):
        with tempfile.TemporaryDirectory() as root:
            now = [4_000_000_000]
            relay = Relay(self.cfg,Path(root)/"replay.json",clock_ns=lambda:now[0])
            md = SimpleNamespace(meta=SimpleNamespace(cutinModelSha256=N16_NAV), modelExecutionTime=.038)
            for i in range(209):
                now[0] += 50_000_000
                md.timestampEof = now[0]-85_000_000
                published = md.timestampEof+40_000_000
                relay.record_timing(md,now[0],published)
                end = published+25_000_000
                if i%4:
                    relay.result_arrivals[md.timestampEof] = end+(-1 if i%2 else 1)
                relay.record_plan(published+1,end-1,now[0])
                relay.record_plan(published,end,now[0])
                relay.record_plan(published,end,now[0])
            def read(n):
                return relay.exchange({"request_id":f"{n:032x}"})["source"]["plan_timing"]
            self.assertEqual(read(1),dict(samples=200,accepted_by_publication=100))
            now[0] += 1_000_000_000
            self.assertIsNone(read(2))
            md.meta.cutinModelSha256 = "b"*64
            md.timestampEof = now[0]-50_000_000
            relay.record_timing(md, now[0], now[0]-10_000_000)
            relay.record_plan(published,now[0],now[0])
            self.assertIsNone(read(3))
            self.assertFalse(relay.result_arrivals)
