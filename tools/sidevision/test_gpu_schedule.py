"""Dedicated Jetson availability and camera expiry, without a primary model."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock

from . import gpu_schedule as gpu


class DedicatedVisionTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory(dir=os.environ.get('SIDEVISION_TEST_ROOT'))
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.clock = [time.monotonic()]
        self.worker = gpu.DedicatedVision(self.root, lambda:self.clock[0], identity='engines')

    def test_link_never_uses_legacy_window_or_stale_contact(self):
        (self.root/'sidevision-window.json').write_text('{"enabled": true}')
        self.assertFalse(self.worker.available())
        gpu.publish_link(self.root,'engines','2026.12.14.24',True)
        state = self.worker.read_state()
        self.clock[0] = state['updated']
        self.assertTrue(self.worker.available())
        self.assertFalse(state['driving_engine'])
        self.assertFalse(hasattr(gpu,'PrimarySchedule'))
        for dt in (-1, 2.5, 30):
            self.clock[0] = state['updated'] + dt
            self.assertFalse(self.worker.available())
        self.clock[0] = state['updated']
        for change in ({'schedule_id':'other'},{'mode':'legacy'},{'enabled':False},
                       {'driving_engine':True},{'owner_pid':-1},{'updated':'now'}):
            self.worker.link.write_text(json.dumps({**state,**change}))
            self.assertFalse(self.worker.available())

    def test_engine_work_never_consults_a_lock_or_grant(self):
        self.worker.read_state = Mock(side_effect=AssertionError('no scheduler'))
        for index in range(10):
            self.assertEqual(self.worker.run(lambda:index),index)
        self.assertEqual(len(self.worker.records),2)
        self.assertEqual(set(self.worker.records[-1]),{'run_ms'})
        self.assertFalse(list(self.root.iterdir()))

    def test_expired_input_and_expired_output_never_escape(self):
        self.worker.frame_deadline = self.clock[0] + .2
        def slow():
            self.clock[0] += .2
            return 'stale'
        with self.assertRaises(gpu.GpuDeferred):self.worker.run(slow)
        detector=Mock()
        with self.assertRaises(gpu.GpuDeferred):self.worker.run(detector)
        detector.assert_not_called()
