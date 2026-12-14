"""Source identity and the original camera deadline on the dedicated worker."""
import os
import tempfile
import unittest
from types import SimpleNamespace

from .gpu_schedule import DedicatedVision, GpuDeferred
from .resident_inference import Worker
from .test_resident_inference import header, FakeDetector
from .track_bridge import TrackBridge


class FrameTimeTests(unittest.TestCase):
    def test_bound_is_local_to_one_camera_and_arm_and_cannot_authorize_work(self):
        bridge = TrackBridge('.', SimpleNamespace())
        bridge.remote = {'session_id':'arm', 'armed':True}
        fields = dict(camera_present=True, camera_valid=True, model_present=True, model_valid=True)
        ack = dict(session_id='arm', source_session='camera', transport='websocket', accepted=True,
                   source_cache=fields, received_monotonic_s=40., round_trip_ms=10.,
                   source_timestamp_ns=8_000_000_000, check_age_ms=170.)
        bridge.delivery_history.append(ack)
        def age():
            return bridge.frame_age_floor('camera', 8_100_000_000, 40.015, {'camera_dispatch_ms':24.})
        self.assertAlmostEqual(age(), 85.)
        for k,v in [('source_session','other'),('session_id','another'),('round_trip_ms',80.),('transport','http')]:
            bridge.delivery_history.clear()
            bridge.delivery_history.append(dict(ack, **{k:v}))
            self.assertEqual(age(), 24.)
        self.assertEqual(bridge.frame_age_floor('camera', None, 42., {}), 0.)
        self.assertEqual(bridge.frame_age_floor('camera', None, 42., {'camera_dispatch_ms':float('nan')}), 0.)

    def test_deadline_counts_both_engines_and_cannot_be_renewed_by_a_late_result(self):
        with tempfile.TemporaryDirectory(dir=os.environ['SIDEVISION_TEST_ROOT']) as directory:
            now = [10.]
            schedule = DedicatedVision(directory, lambda:now[0], identity='models')
            schedule.available = lambda:True
            detector = FakeDetector()
            detector.scheduler = schedule
            calls = []
            def step(label,elapsed):
                calls.append(label)
                now[0] += elapsed
            def process(*args,**kwargs):
                schedule.run(lambda:step('road',.04))
                schedule.run(lambda:step('detector',.055))
                return {},b''
            detector.process = process
            worker = Worker(detector,'models',lambda:now[0])
            def frame(age):
                return worker.handle(dict(header(now[0]),control_observation=True,
                                          early_observation=True,frame_age_floor_ms=age),bytes(768),self.fail)
            with self.assertRaises(GpuDeferred):frame(110.)
            self.assertEqual(calls,['road','detector'])
            self.assertIsNone(schedule.frame_deadline)
            self.assertIsNone(worker.failed)
            now[0] += .02
            self.assertEqual(frame(15.)[0]['result'],{})
            self.assertEqual(calls,['road','detector']*2)

    def test_expired_before_first_engine_never_runs(self):
        detector = FakeDetector()
        worker = Worker(detector,'models',lambda:10.)
        for age in (200.,220.,500.,501.,-1.,float('nan'),False):
            with self.assertRaises(GpuDeferred):
                worker.handle(dict(header(),control_observation=True,frame_age_floor_ms=age),bytes(768))
        self.assertEqual(detector.calls,0)

    def test_comparison_never_blends_arms_or_camera_runs_or_assumes_full_history(self):
        bridge = TrackBridge('.', SimpleNamespace())
        bridge.remote = {'session_id':'arm'}
        for i in range(120):
            bridge.timing_history.append(dict(session_id='arm', source_session='cam',
                outcome='accepted' if i < 116 else 'native_rejected', check_age_ms=134.416 if i < 80 else 191.))
        stats = bridge.cd210_comparison()
        self.assertEqual((stats['accepted_delta'], stats['check_delta_ms']), (0,0.))
        self.assertEqual(stats['under_one_model_period_left'],40)
        bridge.timing_history.append(dict(session_id='arm',source_session='new',outcome='local_skipped'))
        stats = bridge.cd210_comparison()
        self.assertEqual(stats['samples'], 1)
        self.assertNotIn('accepted_delta',stats)
        self.assertNotIn('check_delta_ms',stats)
        bridge.remote = {'session_id':'other'}
        self.assertEqual(bridge.cd210_comparison()['samples'],0)

    def test_proxy_only_forwards_the_exact_frame_once(self):
        from .resident_inference import ResidentDetector, Pixels
        proxy = ResidentDetector(SimpleNamespace())
        proxy.control_observations = True
        proxy.control_max_fps = 10
        samples = []
        class Stop(Exception):
            pass
        def capture(packet,*args,**kwargs):
            samples.append(packet.get('frame_age_floor_ms'))
            raise Stop
        proxy.request = capture
        for session, ts in [('same',10.), ('other',10.), ('same',10.1), ('same',10.)]:
            if len(samples) < 3:
                proxy.frame_age_sample = ('same',10.,83.)
            with self.assertRaises(Stop):
                proxy.process_early(Pixels(bytes(768),16,16),session,ts,lambda _:None)
        self.assertEqual(samples,[83.,None,None,None])
