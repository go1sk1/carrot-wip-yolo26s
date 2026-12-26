import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tests.helpers import pair, model, profile
from yolop.config import Config, N16_NAV
from yolop.relay import Relay, make_server
from yolop.transport import Client, Worker, GPU_WINDOW_NS, gpu_deadline
from yolop.viewer import ViewerState
from yolop.vision import Perception
from yolop.wide_pose import WidePose


class Backend:
    size = (320,320)

    def __init__(self):
        self.calls = 0

    def infer_borrowed(self, tensor):
        self.calls += 1
        scores = np.zeros((1,2,320,320),dtype=np.float32)
        return dict(drive_area_seg=scores,lane_line_seg=scores)


class SharedGPU(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.backend = Backend()
        alignment = WidePose(profile())
        self.vision = Perception(self.backend, {"wide":alignment.base}, self.cfg)
        self.vision.alignment = alignment
        self.vision.require_prepared = True
        self.worker = Worker(self.cfg, self.vision, None, ViewerState(self.cfg))
        self.pair = pair(model(model_id=N16_NAV))
        self.gate = dict(ready=True,frame_id=10,timestamp_ns=1_000_000_000,phase_held=False,extra_ns=0)
        self.entry = ({"wide": self.pair.wide}, self.cfg, 0)
        self.started = time.monotonic_ns()
        self.item = (self.pair, 1_040_000_000, self.started, 1, self.cfg, 0, self.gate)

    def test_deadline_uses_elapsed_time_not_absolute_clock_offset(self):
        for origin in [123_000_000_000, 9_250_000_000_000]:
            self.assertEqual(gpu_deadline(self.pair, 1_041_000_000, origin+41_000_000, self.gate),
                             origin+GPU_WINDOW_NS)
        for issue in (dict(frame_id=11),dict(timestamp_ns=1),dict(ready=False),dict(phase_held=True),
                      dict(extra_ns=-1),dict(extra_ns=5_000_001)):
            self.assertEqual(gpu_deadline(self.pair,1_040_000_000,self.started,dict(self.gate,**issue)),0)

    def test_prefetch_only_never_launches_gpu(self):
        self.worker.ready.set()
        self.worker._prepare(self.entry)
        self.assertEqual(self.backend.calls,0)

    def test_full_model_required_and_no_second_launch_on_infer(self):
        with patch("yolop.transport.time.monotonic_ns",return_value=self.started+900_000):
            self.worker._prepare(self.entry, self.item)
        self.assertTrue(self.vision.prepared(self.pair))
        self.vision.infer(self.pair.wide, self.pair.model)
        self.assertFalse(self.vision.prepared(self.pair))
        with self.assertRaises(ValueError):
            self.vision.infer(self.pair.wide, self.pair.model)
        self.assertEqual(self.backend.calls,1)

    def test_late_or_replaced_input_aborts(self):
        with patch("yolop.transport.time.monotonic_ns",return_value=self.started+12_000_000):
            self.worker._prepare(self.entry, self.item)
        self.worker.incoming.put(self.item)
        self.worker._prepare(self.entry, self.item)
        self.assertEqual(self.backend.calls,0)

    def test_no_spare_time_after_preprocessing(self):
        with patch("yolop.transport.time.monotonic_ns",
                   side_effect=[self.started,self.started,self.started+13_000_000]):
            self.worker._prepare(self.entry,self.item)
        self.assertEqual(self.backend.calls,0)

    def test_configuration_or_epoch_change_discards_prepared_work(self):
        for changes in ({"control_enabled":False},{"turn_enabled":False}):
            self.worker.configure(changes)
            self.worker._prepare(self.entry,self.item)
            self.assertEqual(self.backend.calls,0)

    def test_equal_but_distinct_video_cannot_claim_results(self):
        self.vision.prefetch(self.entry[0],lambda:self.pair.model)
        foreign = replace(self.pair.wide)
        self.assertFalse(self.vision.prepared(replace(self.pair,wide=foreign)))
        with self.assertRaises(ValueError):
            self.vision.infer(foreign,self.pair.model)
        self.assertEqual(self.backend.calls,1)

    def test_newer_preview_survives_retirement(self):
        newer = replace(self.pair.wide,frame_id=12,capture_ns=self.pair.wide.capture_ns+50_000_000)
        self.worker.preview.put(({"wide":newer},self.cfg,0))
        self.assertIsNone(self.worker._retire_preview(self.pair,0))
        self.assertIs(self.worker.preview.item[0]["wide"],newer)
        self.assertTrue(self.worker.ready.is_set())

    def test_no_priority_information_cannot_grant_gpu(self):
        self.worker._prepare(self.entry, (*self.item[:-1],None))
        self.assertEqual(0,self.backend.calls)

    def test_distinct_extra_id_is_bound_to_primary(self):
        self.assertNotEqual(self.pair.road.frame_id,self.pair.wide.frame_id)
        self.worker._prepare(({"wide":replace(self.pair.wide,frame_id=10)},self.cfg,0),self.item)
        self.assertEqual(self.backend.calls,0)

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
                return relay.exchange({"version":2,"request_id":f"{n:032x}"})["source"]["model_timing"]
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
                return relay.exchange({"version":2,"request_id":f"{n:032x}"})["source"]["plan_timing"]
            self.assertEqual(read(1),dict(samples=200,accepted_by_publication=100))
            now[0] += 1_000_000_000
            self.assertIsNone(read(2))
            md.meta.cutinModelSha256 = "b"*64
            md.timestampEof = now[0]-50_000_000
            relay.record_timing(md, now[0], now[0]-10_000_000)
            relay.record_plan(published,now[0],now[0])
            self.assertIsNone(read(3))
            self.assertFalse(relay.result_arrivals)
