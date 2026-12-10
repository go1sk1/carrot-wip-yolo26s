import asyncio
import importlib.util
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from .gpu_admission import GpuAdmission


class GpuAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.
        self.gate = GpuAdmission(lambda:self.now)

    def status(self,state='ready',**fields):
        return {'ok':True,'jetlink':{'label':'jetSON','state':state,'fresh':True,'active':False,**fields}}

    def test_cold_start_not_allowed_when_driving_model_is_ready_or_reconnecting(self):
        for state in ('ready','active','connecting','retrying','loading','preparing'):
            self.gate.update(self.status(state))
            self.assertFalse(self.gate.can_run(),state)

    def test_unknown_or_stale_status_never_starts_cuda(self):
        for value in (None,{},self.status('absent',fresh=False),{'ok':False}):
            self.gate.update(value)
            self.assertFalse(self.gate.can_run())
        self.gate.update(self.status('absent'))
        self.assertTrue(self.gate.can_run())
        self.now += 2.6
        self.assertFalse(self.gate.can_run())

    def test_active_flag_prevents_false_absence(self):
        self.gate.update(self.status('absent',active=True))
        self.assertFalse(self.gate.can_run())

    def test_ready_revokes_previous_absence(self):
        self.gate.update(self.status('absent'))
        self.assertTrue(self.gate.can_run())
        self.gate.update(self.status('ready'))
        self.assertFalse(self.gate.can_run())

    def test_blocked_frame_never_reaches_detector(self):
        # This queue/admission test does not exercise HTTP. The Windows analysis
        # environment need not install the Jetson-only streaming dependencies.
        stubs={} if importlib.util.find_spec('aiohttp') else {'aiohttp':SimpleNamespace()}
        with patch.dict(sys.modules,stubs):
            from .live import Observer
        async def check():
            observer=Observer.__new__(Observer)
            observer.args=SimpleNamespace(max_fps=20,cooperative_schedule=None)
            import time
            observer.started=time.monotonic()
            observer.stop=asyncio.Event()
            observer.frame_queue=asyncio.Queue()
            observer.session_id='session'
            observer.gpu_admission=self.gate
            observer.last_result_at=1.
            observer.counts={'gpu_deferred':0,'stale_dropped':0}
            import time
            await observer.frame_queue.put((object(),time.monotonic(),'session',0))
            observer.transition=lambda *args:observer.stop.set()
            # No executor or detector exists: accidental inference fails the test.
            await observer.consume()
            self.assertEqual(observer.counts['gpu_deferred'],1)
            self.assertIsNone(observer.last_result_at)
        asyncio.run(check())


if __name__=='__main__':unittest.main()
