"""CD210 reference and all supported model selections use one observer deadline."""
import os
import tempfile
import unittest
from types import SimpleNamespace

from .driving_models import MODELS, identity
from .gpu_schedule import PrimarySchedule, OptionalSchedule, GpuDeferred
from .resident_inference import Worker, ADAPTIVE_CONTROL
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

    @unittest.skipIf(os.name == 'nt', 'POSIX priority lock')
    def test_all_models_match_cd210_for_same_lease_and_drop_late_second_job(self):
        # Synthetic primary releases at t+10 and t+95 ms. A camera already
        # 110 ms old cannot finish that second job. The next frame is clean.
        traces = {}
        for key, (_, sha, _) in MODELS.items():
            selected = identity(key, sha)['id']
            with tempfile.TemporaryDirectory(dir=os.environ['SIDEVISION_TEST_ROOT']) as directory:
                now = [10.]
                primary = PrimarySchedule(directory, lambda:now[0], identity=selected)
                schedule = OptionalSchedule(directory, lambda:now[0], identity=selected)
                try:
                    detector = FakeDetector()
                    detector.scheduler = schedule
                    worker = Worker(detector, selected, lambda:now[0])
                    calls = []
                    primary.window.deadline = lambda t:t+.030
                    primary.publish(True, now[0])
                    def wait(left):
                        now[0] += min(.001,left)
                        if now[0] >= (10.010 if not calls else 10.095):
                            primary.publish(False, now[0])
                    schedule._wait_for_state = wait
                    def first():
                        calls.append('road')
                        now[0] += .008
                        primary.publish(True, now[0])
                    def second():
                        calls.append('detector')
                        now[0] += .006
                    def process(frame,session,received,observation_ready):
                        schedule.run_first(first, .010, (second,.008,lambda:True))
                        schedule.run(second, .008)
                        result, jpeg = FakeDetector.process(detector,frame,session,received)
                        observation_ready(result)
                        return result,jpeg
                    detector.process = process
                    packet = dict(header(),identity=selected, control_observation=True, early_observation=True,
                                  control_prepare=True, adaptive_control=ADAPTIVE_CONTROL, frame_age_floor_ms=110.)
                    delivered = []
                    with self.assertRaises(GpuDeferred):
                        worker.handle(packet, bytes(16*16*3), delivered.append)
                    self.assertEqual(calls,['road'])
                    self.assertEqual(delivered, [])
                    self.assertLessEqual(now[0],10.083)
                    self.assertIsNone(schedule.frame_deadline)
                    self.assertIsNone(worker.failed)
                    # No debt carried forward to another image or camera.
                    now[0] = 10.2
                    primary.publish(False, now[0])
                    worker.handle(dict(packet,received=now[0],session='new',frame_age_floor_ms=20.),
                                  bytes(16*16*3),delivered.append)
                    self.assertEqual(len(delivered),1)
                    self.assertEqual(calls,['road','road','detector'])
                    self.assertIsNone(schedule.frame_deadline)
                    self.assertEqual(primary.timeouts,0)
                    traces[selected] = (calls, now[0], len(schedule.records))
                finally:
                    schedule.close()
                    os.close(primary.lock)
        self.assertEqual(set(traces),set(MODELS))
        for trace in traces.values():
            self.assertEqual(trace,traces['cd210-research'])

    @unittest.skipIf(os.name == 'nt', 'POSIX priority lock')
    def test_lock_recheck_and_reservation_before_first_engine(self):
        with tempfile.TemporaryDirectory(dir=os.environ['SIDEVISION_TEST_ROOT']) as tmp:
            now = [12.]
            primary = PrimarySchedule(tmp, lambda:now[0])
            schedule = OptionalSchedule(tmp,lambda:now[0])
            try:
                primary.window.deadline = lambda t:t+.03
                primary.publish(False, now[0])
                schedule.frame_deadline = now[0]+.017
                calls = []
                with self.assertRaises(GpuDeferred):
                    schedule.run_first(lambda:calls.append(0),.010,(lambda:calls.append(1),.008,lambda:True))
                self.assertFalse(calls)
                original = schedule.snapshot
                def delayed():
                    now[0] += .004
                    return original()
                schedule.snapshot = delayed
                schedule.frame_deadline = now[0]+.015
                with self.assertRaises(GpuDeferred):
                    schedule.run(lambda:calls.append(2),.008)
                self.assertFalse(calls)
            finally:
                schedule.close()
                os.close(primary.lock)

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
        proxy.control_prepare_s = .02
        proxy.control_max_fps = 12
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
