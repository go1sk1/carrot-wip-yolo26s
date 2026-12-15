"""Dedicated Jetson availability and camera expiry, without a primary model."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock

from . import gpu_schedule as gpu
from .gpu_schedule import FrameWindow, admissible


class ResidentSlotTests(unittest.TestCase):
    def setUp(self):
        from . import resident_inference as resident
        tmp = tempfile.TemporaryDirectory(dir=os.environ.get('SIDEVISION_TEST_ROOT'))
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.now = 100.
        self.primary = gpu.PrimarySchedule(self.root, lambda:self.now, 'engines')
        self.primary.host_revision = 'same'
        self.addCleanup(os.close, self.primary.lock)
        gpu.publish_link(self.root,'engines','same',True,external=True)
        self.gate = resident.ResidentSchedule(self.root,lambda:self.now,identity='engines')
        self.addCleanup(self.gate.close)
        for _ in range(10):
            self.drive()
        self.assertTrue(self.gate.available())
        self.gate.shared._wait_for_state = lambda remaining:self.advance(remaining)

    def advance(self, dt, value=None):
        self.now += dt
        return value

    def drive(self, work=.024):
        self.now = 100.+self.primary.count*.05
        self.primary.run(lambda:self.advance(work))

    def after_road(self, work=.031):
        self.drive(work)
        self.gate.frame_deadline = self.now+.15
        self.gate.begin_pair((0,2))
        self.gate.run(lambda:self.advance(.0084), budget=.010)
        return Mock(slices=(1,2), run=lambda:self.advance(.0065,'full'),
                    run_prefix=Mock(side_effect=lambda:self.advance(.0049)),
                    run_tail=Mock(side_effect=lambda:self.advance(.0017,'tail')))

    def test_single_detector_recovers_one_missed_grant_without_using_signal(self):
        for _ in range(4):
            for nominal in (0, 2):
                self.drive(.040)  # 6 ms available, detector needs 8 ms
                self.assertEqual((self.primary.count-1) % 5, nominal)
                self.gate.frame_deadline = self.now+.090
                self.gate.begin_pair((0,2), single_detector=True)
                self.gate.shared._wait_for_state = lambda remaining:self.drive()
                result = self.gate.run(lambda:self.advance(.005,'ok'),budget=.008)
                self.assertEqual(result,'ok')
                self.assertEqual(self.gate.last_pair[1] % 5,nominal+1)
                self.assertEqual(self.gate.records[-1]['recovered'],1)
                self.assertAlmostEqual(self.gate.records[-1]['wait_ms'],34.)
                self.assertFalse(self.gate._allow_pair(self.gate.last_pair))
            self.drive()
            self.assertEqual(self.gate.run_signal(lambda:'signal',self.now+.1),'signal')
        self.assertEqual((self.primary.count,self.primary.max_wait,self.primary.timeouts),(30,0,0))

    def test_recovery_is_not_credit_for_a_second_frame_or_another_plan(self):
        self.drive()
        self.gate.begin_pair((0,2), single_detector=True)
        self.gate.run(lambda:self.advance(.005),budget=.008)
        self.assertEqual(self.gate.records[-1]['recovered'],0)
        for slots,single in (((0,2),True), ((0,2),False), ((0,2,3),True)):
            self.gate.begin_pair(slots,single_detector=single)
            self.assertFalse(self.gate._allow_pair((self.primary.generation,10)))
            self.assertFalse(self.gate._allow_pair((self.primary.generation,11)))
            self.assertFalse(self.gate._allow_pair((self.primary.generation,14)))
        self.gate.begin_pair((0,2),single_detector=True)
        self.assertTrue(self.gate._allow_pair((self.primary.generation,12)))
        self.gate.begin_pair((0,2),single_detector=True)
        self.assertFalse(self.gate._allow_pair((self.primary.generation,13)))

    def test_recovery_preserves_owner_budget_and_original_camera_deadline(self):
        for mode in ('owner','expired','too_short'):
            while self.primary.count % 5:
                self.drive()
            self.drive(.040)
            self.gate.frame_deadline = self.now + (.030 if mode=='expired' else .070)
            self.gate.begin_pair((0,2),single_detector=True)
            def advance_window(remaining):
                if mode=='owner':
                    self.primary.generation = 'other-owner'
                self.drive(.040 if mode=='too_short' else .024)
            self.gate.shared._wait_for_state = advance_window
            with self.assertRaises(gpu.GpuDeferred):
                self.gate.run(lambda:self.fail('no valid grant'),budget=.008)
            self.assertIsNone(self.gate.shared.gate)
            self.assertIsNone(self.gate.shared.frame_deadline)
            self.assertFalse(self.gate.records)

    def test_worker_negotiates_recovery_only_for_native_single_detector(self):
        from types import SimpleNamespace
        from .resident_inference import Worker, PLAN
        from .test_resident_inference import FakeDetector, header
        detector = FakeDetector()
        detector.scheduler = self.gate
        worker = Worker(detector,'models',lambda:self.now)
        self.drive()
        modes = []
        def process(*args, **kwargs):
            modes.append(self.gate.recover_missed)
            return {}, b'jpeg'
        detector.process = process
        for native,road,rate,plan in ((True,None,8,PLAN),(False,'road',8,PLAN),(True,None,12,PLAN),
                                      (True,None,8,None),(True,'road',8,PLAN)):
            detector.args = SimpleNamespace(native_road=native,road_engine=road)
            req = dict(header(self.now),control_observation=True,early_observation=True,
                       control_fps=rate,plan=plan)
            worker.handle(req,bytes(768),Mock())
            self.assertFalse(self.gate.recover_missed)
            self.advance(.11)
        self.assertEqual(modes,[True,False,False,False,False])

    def test_full_window_uses_original_graph(self):
        engine = self.after_road(.028)
        self.assertEqual(self.gate.run_detector(engine),'full')
        engine.run_prefix.assert_not_called()
        self.assertNotIn('prefix_ms', self.gate.records[-1])

    def test_two_fresh_grants_can_fit_in_one_camera_cycle(self):
        engine = self.after_road(.030)
        self.assertEqual(self.gate.run_detector(engine),'tail')
        engine.run_prefix.assert_called_once()
        self.assertEqual(self.gate.last_pair[1],10)
        self.assertEqual(len(self.gate.records),2)
        self.assertAlmostEqual(self.gate.records[-1]['run_ms'],6.6)
        self.assertEqual(self.gate.records[-1]['wait_ms'],0)
        self.assertIsNone(self.gate.shared.gate)

    def test_primary_takes_lock_between_parts_and_both_waits_count(self):
        engine = self.after_road()
        self.gate.shared._wait_for_state = lambda remaining:self.drive()
        self.assertEqual(self.gate.run_detector(engine),'tail')
        self.assertEqual(self.primary.timeouts,0)
        self.assertEqual(self.gate.last_pair[1],11)
        timing = self.gate.records[-1]
        self.assertAlmostEqual(timing['prefix_ms'],4.9)
        self.assertGreater(timing['tail_wait_ms'],25)
        self.assertGreaterEqual(timing['wait_ms'],timing['tail_wait_ms'])
        self.assertAlmostEqual(timing['run_ms'],6.6)

    def test_expired_prefix_is_never_an_observation(self):
        engine = self.after_road()
        self.gate.frame_deadline = self.now+.017
        with self.assertRaises(gpu.GpuDeferred):
            self.gate.run_detector(engine)
        engine.run_prefix.assert_called_once()
        engine.run_tail.assert_not_called()
        self.assertIsNone(self.gate.shared.gate)
        self.assertIsNone(self.gate.shared.frame_deadline)
        self.assertEqual(len(self.gate.records),1)

    def test_generation_change_between_parts_cancels_observation(self):
        engine = self.after_road()
        self.primary.generation = 'next-owner'
        self.gate.shared._wait_for_state = lambda remaining:self.drive()
        with self.assertRaises(gpu.GpuDeferred):
            self.gate.run_detector(engine)
        engine.run_prefix.assert_called_once()
        engine.run_tail.assert_not_called()

    def test_cold_tail_cannot_use_the_short_warm_allowance(self):
        engine = self.after_road()
        grants = iter((.0436,.024))  # 2.4 ms, then 22 ms.
        self.gate.shared._wait_for_state = lambda remaining:self.drive(next(grants))
        engine.run_tail.side_effect = lambda:self.advance(.00235,'resumed')
        self.assertEqual(self.gate.run_detector(engine),'resumed')
        self.assertEqual(self.gate.last_pair[1],12)
        self.assertFalse(getattr(self.gate,'slices_disabled',False))
        self.assertEqual(self.primary.timeouts,0)

    def test_expired_tail_never_reaches_the_caller(self):
        engine = self.after_road(.030)
        engine.run_tail.side_effect = lambda:self.advance(.16,'stale')
        with self.assertRaises(gpu.GpuDeferred):
            self.gate.run_detector(engine)
        self.assertTrue(self.gate.slices_disabled)
        self.assertEqual(len(self.gate.records),1)

    def test_link_loss_after_prefix_prevents_tail(self):
        engine = self.after_road(.030)
        engine.run_prefix.side_effect = lambda:gpu.publish_link(self.root,'engines','same',False,external=True)
        with self.assertRaises(gpu.GpuDeferred):
            self.gate.run_detector(engine)
        engine.run_tail.assert_not_called()

    def test_overrun_reverts_to_original_graph(self):
        engine = self.after_road()
        engine.run_prefix.side_effect = lambda:self.advance(.0061)
        self.gate.shared._wait_for_state = lambda remaining:self.drive()
        self.assertEqual(self.gate.run_detector(engine),'tail')
        self.assertTrue(self.gate.slices_disabled)
        engine = self.after_road(.030)
        self.assertEqual(self.gate.run_detector(engine),'full')
        engine.run_prefix.assert_not_called()

    def test_insufficient_window_defers_full_graph(self):
        engine = self.after_road(.032)
        self.gate.shared._wait_for_state = lambda remaining:self.drive()
        self.assertEqual(self.gate.run_detector(engine),'full')
        engine.run_prefix.assert_not_called()

    def test_twenty_primary_cycles_balanced_frequent_and_overload(self):
        from .live_protocol import PAIR_SLOTS
        for rate,slots in PAIR_SLOTS.items():
            before = self.primary.count
            pairs = signals = 0
            for index in range(20):
                self.drive()
                tick = index%5
                if tick in slots:
                    self.gate.begin_pair(slots)
                    self.gate.run(lambda:self.advance(.0084),budget=.010)
                    self.gate.run(lambda:self.advance(.0066),budget=.008)
                    pairs += 1
                if tick == 4:
                    self.gate.run_signal(lambda:self.advance(.006),self.now+.20)
                    signals += 1
                with self.assertRaises(gpu.GpuDeferred):
                    self.gate.run_signal(lambda:self.fail('duplicate or wrong slot'),self.now+.20)
            self.assertEqual((self.primary.count-before,pairs,signals),(20,rate,4))
            self.assertEqual((self.primary.max_wait,self.primary.timeouts),(0,0))

    def test_usb_target_tracks_the_driving_clock_but_never_grants_work(self):
        from types import SimpleNamespace
        from .resident_inference import ResidentDetector
        proxy = ResidentDetector(SimpleNamespace(cooperative_schedule=self.root,cooperative_id='engines'))
        proxy.schedule_state = self.gate.read_state()
        self.drive()
        self.assertAlmostEqual(proxy.phase_anchor(self.now),100.50)
        self.assertAlmostEqual(proxy.pair_anchor(self.now),100.514)
        self.assertEqual(proxy.phase_anchor(self.now+.200),0.)
        proxy.args.cooperative_id = 'stale'
        self.assertEqual(proxy.phase_anchor(self.now),0.)
        self.assertFalse(self.gate.records)

    def test_same_cycle_during_and_after_primary_reply(self):
        from .resident_inference import camera_cycle
        slots=[]
        def reply():
            slots.append(camera_cycle(self.gate.shared.read_state()))
            self.advance(.024)
            self.primary.begin_reply()
            slots.append(camera_cycle(self.gate.shared.read_state()))
        self.now=100.50
        self.primary.run(reply, stream_ready=lambda:True)
        slots.append(camera_cycle(self.gate.shared.read_state()))
        self.assertEqual(slots,[(self.primary.generation,10)]*3)

    def test_short_grant_starts_only_a_prepared_detector_before_road(self):
        self.drive(.037)
        self.gate.begin_pair((0,2,3))
        result = self.gate.run_prepared(lambda:self.fail('road needs 10 ms'),
            lambda:self.advance(.0066,'detected'),lambda:True)
        self.assertEqual(result,(True,'detected'))
        self.assertEqual(self.gate.records[-1]['wait_ms'],0)
        self.drive()
        self.assertEqual(self.gate.run(lambda:'road',budget=.010),'road')

    def test_unprepared_detector_and_stale_frame_do_not_start(self):
        self.drive(.037)
        self.gate.frame_deadline = self.now+.026
        self.gate.begin_pair((0,2,3))
        with self.assertRaises(gpu.GpuDeferred):
            self.gate.run_prepared(lambda:self.fail(),lambda:self.fail(),lambda:False)
        self.assertFalse(self.gate.records)

    def test_spill_takes_precedence_and_signal_never_uses_the_same_cycle(self):
        for _ in range(4):
            self.drive(.031)
        self.gate.begin_pair((0,2,3))
        self.gate.run(lambda:self.advance(.0084),budget=.010)
        self.gate.shared._wait_for_state = lambda remaining:self.drive()
        self.assertEqual(self.gate.run(lambda:self.advance(.0066,'second'),budget=.008),'second')
        with self.assertRaises(gpu.GpuDeferred):
            self.gate.run_signal(lambda:self.fail(),self.now+.20)
        self.assertEqual(self.gate.last_pair[1],14)
        self.assertGreater(self.gate.records[-1]['wait_ms'],20)
        self.assertEqual(self.primary.timeouts,0)

    def test_slot_changed_under_lock_and_signal_deadline(self):
        for _ in range(5):
            self.drive()
        old = self.gate.shared.read_state()
        with unittest.mock.patch.object(self.gate.shared,'snapshot',wraps=self.gate.shared.snapshot), \
             unittest.mock.patch.object(self.gate.shared,'read_state',
                 side_effect=[old,old,old,dict(old,frames=16)]):
            with self.assertRaises(gpu.GpuDeferred):
                self.gate.run_signal(lambda:self.fail(),self.now+.20)
        self.assertIsNone(self.gate.last_signal)
        with self.assertRaises(gpu.GpuDeferred):
            self.gate.run_signal(lambda:self.fail(),self.now+.005)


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
        self.assertIsNone(self.worker.shared)
        for dt in (-1, 2.5, 30):
            self.clock[0] = state['updated'] + dt
            self.assertFalse(self.worker.available())
        self.clock[0] = state['updated']
        for change in ({'schedule_id':'other'},{'mode':'legacy'},{'enabled':False},
                       {'driving_engine':True},{'owner_pid':-1},{'updated':'now'}):
            self.worker.link.write_text(json.dumps({**state,**change}))
            self.assertFalse(self.worker.available())

    def test_external_requires_both_reviewed_host_and_primary_window(self):
        gpu.publish_link(self.root,'engines','build-a',True, external=True)
        self.assertFalse(self.worker.available())
        primary = gpu.PrimarySchedule(self.root, lambda:self.clock[0], 'engines')
        self.addCleanup(os.close, primary.lock)
        self.addCleanup(self.worker.close)
        self.assertFalse(self.worker.available())
        primary.host_revision = 'build-a'
        primary.publish(False, self.clock[0])
        self.assertTrue(self.worker.available())
        self.worker.frame_deadline = self.clock[0] + .001
        op = Mock()
        with self.assertRaises(gpu.GpuDeferred):
            self.worker.run(op)
        op.assert_not_called()
        gpu.publish_link(self.root, 'engines', 'build-a', False)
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


class WindowTests(unittest.TestCase):
    def test_shortest_arrival_reserves_jitter_and_warmup_cannot_grant(self):
        window=FrameWindow()
        start=10
        window.start(start)
        self.assertEqual(window.deadline(start+.024),start+.024)
        for delta in [.050,.050,.047,.053,.050,.050,.050,.050]:
            start+=delta;window.start(start)
        self.assertAlmostEqual(window.deadline(start+.024),start+.043)
        # A discontinuity invalidates the history rather than granting a long gap.
        window.start(start+1)
        self.assertEqual(window.deadline(start+1.024),start+1.024)

    def test_slow_primary_does_not_grant_negative_budget(self):
        window=FrameWindow()
        for i in range(10):window.start(i*.05)
        self.assertEqual(window.deadline(.51),.51)

    def test_stale_busy_cooldown_and_insufficient_windows_all_defer(self):
        state={'schema':1,'enabled':True,'busy':False,'updated':1.,'deadline':1.02}
        self.assertTrue(admissible(state,1.001,.009))
        for changed in ({'busy':True},{'enabled':False},{'schema':2},{'deadline':1.005},{'updated':.8},{'updated':2.}):
            self.assertFalse(admissible({**state,**changed},1.001,.009))
        for broken in ({},None,{'schema':1}):self.assertFalse(admissible(broken,1.001,.009))
        for budget in (0,-1,.1,float('nan')):self.assertFalse(admissible(state,1.001,budget))


@unittest.skipIf(os.name=='nt','POSIX file locking is verified on Jetson')
class RestartTests(unittest.TestCase):
    def test_notifications_do_not_grant_gpu_access_and_polling_remains_available(self):
        import time
        from .gpu_schedule import PrimarySchedule,OptionalSchedule,GpuDeferred
        from unittest.mock import patch
        with tempfile.TemporaryDirectory(dir=os.environ['SIDEVISION_TEST_ROOT']) as tmp:
            primary=PrimarySchedule(tmp)
            try:
                for use_notifications in (True,False):
                    schedule=OptionalSchedule(tmp)
                    try:
                        if not use_notifications and schedule.notification is not None:
                            os.close(schedule.notification)
                            schedule.notification=None
                        primary.publish(True,time.monotonic())
                        with self.assertRaises(GpuDeferred):
                            schedule.run(lambda:self.fail('busy primary'),.008,timeout=.015)
                        primary.window.deadline=lambda now:now+.040
                        primary.publish(False,time.monotonic())
                        with patch.object(schedule,'snapshot',side_effect=[{},schedule.read_state(),schedule.read_state()]):
                            self.assertEqual(schedule.run(lambda:123,.010),123)
                    finally:schedule.close()
            finally:os.close(primary.lock)

    def test_recheck_charges_state_read_time_to_the_current_gpu_window(self):
        from .gpu_schedule import PrimarySchedule,OptionalSchedule,GpuDeferred
        from unittest.mock import patch
        with tempfile.TemporaryDirectory(dir=os.environ['SIDEVISION_TEST_ROOT']) as tmp:
            now=[10.]
            primary=PrimarySchedule(tmp,lambda:now[0]);optional=OptionalSchedule(tmp,lambda:now[0])
            def slow_snapshot():
                now[0]+=.005
                return {'schema':1,'enabled':True,'busy':False,'updated':10.,'deadline':10.019}
            try:
                with patch.object(optional,'snapshot',side_effect=slow_snapshot),self.assertRaises(GpuDeferred):
                    optional.run(lambda:self.fail('window closed while reading'),.010,timeout=.010)
            finally:
                optional.close();os.close(primary.lock)

    def test_wedged_optional_lock_is_bounded_and_logged(self):
        import fcntl
        from .gpu_schedule import PrimarySchedule
        with tempfile.TemporaryDirectory(dir=os.environ['SIDEVISION_TEST_ROOT'],prefix='gpu-timeout-') as tmp:
            primary=PrimarySchedule(tmp)
            blocking=os.open(Path(tmp)/'sidevision-priority.lock',os.O_RDWR)
            fcntl.flock(blocking,fcntl.LOCK_EX)
            calls=[]
            try:
                with self.assertLogs('carrot.sidevision.gpu',level='WARNING') as records:
                    self.assertEqual(primary.run(lambda:calls.append(1) or 123),123)
                self.assertEqual(calls,[1]);self.assertEqual(primary.timeouts,1)
                self.assertGreaterEqual(primary.last_wait,.012)
                self.assertLess(primary.last_wait,.06)
                self.assertIn('optional GPU lock timeout',records.output[0])
            finally:
                fcntl.flock(blocking,fcntl.LOCK_UN);os.close(blocking);os.close(primary.lock)

    def test_status_reader_does_not_close_worker_lock_and_restart_refreshes_it(self):
        from .gpu_schedule import PrimarySchedule,OptionalSchedule
        with tempfile.TemporaryDirectory(dir=os.environ['SIDEVISION_TEST_ROOT'],prefix='gpu-restart-') as tmp:
            directory=Path(tmp);now=[10.]
            primary=PrimarySchedule(directory,lambda:now[0]);optional=OptionalSchedule(directory,lambda:now[0])
            self.assertTrue(optional.available())
            old=optional.lock
            os.close(primary.lock)
            (directory/'sidevision-priority.lock').rename(directory/'old-primary-lock')
            replacement=PrimarySchedule(directory,lambda:now[0])
            try:
                self.assertTrue(optional.available())
                self.assertEqual(optional.lock,old)
                self.assertEqual(optional.snapshot(),{})
                self.assertNotEqual(optional.lock,old)
                self.assertEqual(optional.snapshot()['generation'],replacement.generation)
            finally:
                optional.close();os.close(replacement.lock)




@unittest.skipIf(os.name == 'nt', 'Uses the primary POSIX priority lock')
class ReadyWindowTests(unittest.TestCase):
    def make(self):
        from .gpu_schedule import PrimarySchedule, OptionalSchedule
        tmp = tempfile.TemporaryDirectory(dir=os.environ['SIDEVISION_TEST_ROOT'])
        self.addCleanup(tmp.cleanup)
        now = [10.]
        primary = PrimarySchedule(tmp.name, lambda:now[0])
        self.addCleanup(os.close, primary.lock)
        optional = OptionalSchedule(tmp.name, lambda:now[0])
        self.addCleanup(optional.close)
        return now, primary, optional

    def test_js62_identical_grant_still_reads_checks_and_locks_twice_per_engine(self):
        import json
        from unittest.mock import patch
        now, primary, opt = self.make()
        primary.window.deadline = lambda t:t+.016727
        primary.publish(False, now[0])
        def road():
            now[0] += .008297
        with patch('os.read', wraps=os.read) as reads, patch('os.kill', wraps=os.kill) as alive, \
             patch('json.loads', wraps=json.loads) as parse, patch('fcntl.flock', wraps=opt.fcntl.flock) as locks:
            opt.run(road,.010)
            self.assertEqual(opt.run(lambda:'ok',.008),'ok')
            self.assertEqual((reads.call_count,alive.call_count,parse.call_count,locks.call_count),(4,4,1,4))
        old = opt.snapshot()
        old['busy'] = True
        old['lock_identity'][0] += 1
        self.assertFalse(opt.snapshot()['busy'])
        with patch('os.kill',side_effect=ProcessLookupError()):
            self.assertEqual(opt.snapshot(),{})
        opt.identity = 'other'
        self.assertEqual(opt.snapshot(),{})
        opt.identity = primary.identity
        primary.state.write_bytes(b'{')
        self.assertEqual(opt.snapshot(),{})
        primary.state.unlink()
        self.assertEqual(opt.snapshot(),{})

    def test_js62_changed_bytes_under_priority_lock_always_win(self):
        from unittest.mock import patch
        from .gpu_schedule import GpuDeferred
        now, primary, opt = self.make()
        primary.window.deadline = lambda t:t+.020
        primary.publish(False,now[0])
        # Swap to a different deadline of the same length after taking
        # the real lock. Previously parsed data must not grant the job.
        before = primary.state.read_bytes().ljust(1024)
        primary.window.deadline = lambda t:t+.007
        primary.publish(False,now[0])
        after = primary.state.read_bytes().ljust(1024)
        self.assertEqual(len(before),len(after))
        primary.state.write_bytes(before)
        pending = primary.state.with_suffix('.pending')
        pending.write_bytes(after)
        acquire = opt.fcntl.flock
        def transition(fd, mode):
            acquire(fd, mode)
            if mode & opt.fcntl.LOCK_EX:
                os.replace(pending,primary.state)
        opt._wait_for_state = lambda left:now.__setitem__(0,now[0]+.002)
        with patch('fcntl.flock',side_effect=transition), self.assertRaises(GpuDeferred):
            opt.run(lambda:self.fail('deadline shortened under lock'),.008,timeout=.010)
        self.assertFalse(pending.exists())
        self.assertFalse(opt.records)

    def test_js62_first_check_does_not_round_up_or_hold_a_previous_lease(self):
        from .gpu_schedule import GpuDeferred
        now, primary, opt = self.make()
        primary.window.deadline = lambda t:t+.016492
        primary.publish(False,now[0])
        opt.run(lambda:now.__setitem__(0,now[0]+.008310),.010)
        now[0] += .000211  # 7.971 ms left on JS-62 frame 7036
        opt._wait_for_state = lambda left:now.__setitem__(0,now[0]+.002)
        with self.assertRaises(GpuDeferred):
            opt.run(lambda:self.fail('window below 8 ms'),.008,timeout=.010)
        self.assertEqual(len(opt.records),1)
        primary.publish(False,now[0])
        self.assertEqual(opt.run(lambda:'fresh',.008),'fresh')

    def test_only_matching_verified_response_hands_off_gpu_before_send(self):
        from .cooperative_host import install_schedule, DRIVING
        from unittest.mock import patch
        from .gpu_schedule import GpuDeferred
        from types import SimpleNamespace
        import threading
        protocol = SimpleNamespace(Msg=SimpleNamespace(INFER_RESP=2), Status=SimpleNamespace(OK=0),
                                   unpack_infer_resp=lambda header:(42,header[0]))
        for verified in (True, False):
            now, primary, opt = self.make()
            primary.window.deadline = lambda t:max(t,10.046)
            original = (bytes([0]), b'data')
            events = []
            class Session:
                def _infer(self, loaded, msg):
                    now[0] += .028
                    for kind, seq, parts in ((1,7,original),(2,8,original),(2,7,(b'\0',)),(2,7,(b'\4', b'data')),
                                             (2,7,(b'', b'data'))):
                        self._send(kind,seq,parts)
                    thread = threading.Thread(target=self._send,args=(2,7,original))
                    thread.start()
                    thread.join()
                    return self._send(2,msg.seq,original,flags=8)

                def _send(self, kind, seq, parts=(), flags=0):
                    state = opt.snapshot()
                    events.append((kind,seq,parts,flags,state['busy']))
                    if flags and verified:
                        def work(ms):
                            now[0] += ms/1000
                        opt.run(lambda:work(8.22),.010)
                        opt.run(lambda:work(6.69),.008)
                    return 123
            primary.host_revision = '2026.12.14.14'
            primary.handoff_status = 'verified' if verified else 'backend_mismatch'
            install_schedule(Session, protocol, primary, verified)
            obj = Session()
            loaded = SimpleNamespace(engine=object(),sha256=next(iter(DRIVING)))
            with patch('tools.sidevision.cooperative_host.stream_probe', return_value=lambda:True):
                self.assertEqual(obj._infer(loaded, SimpleNamespace(seq=7)),123)
            self.assertEqual([e[-1] for e in events[:-1]],[True]*6)
            self.assertEqual(events[-1], (2,7,original,8,not verified))
            self.assertEqual(len(opt.records),2 if verified else 0)
            self.assertEqual(opt.snapshot()['host_revision'],primary.host_revision)
            self.assertEqual(opt.snapshot()['handoff_status'],primary.handoff_status)
            self.assertEqual(opt.snapshot()['probe_frames'],int(verified))
            self.assertEqual(opt.snapshot()['handoffs'],int(verified))
            if verified:
                self.assertEqual([row['in_reply'] for row in opt.records],[1,1])
                self.assertAlmostEqual(opt.snapshot()['reply_ms'],14.91)
                self.assertAlmostEqual(opt.snapshot()['deadline'],10.046)
                self.assertFalse(opt.snapshot()['reply_pending'])
                now[0] = 10.043
                opt._wait_for_state = lambda left:now.__setitem__(0,now[0]+.1)
                with self.assertRaises(GpuDeferred):
                    opt.run(lambda:self.fail('must not extend the original deadline'),.008)
            self.assertEqual(primary.count,1)
            self.assertEqual(primary.timeouts,0)
            self.assertFalse(primary.held)

    def test_early_release_preserves_cooldown_and_offroad_preparation_barrier(self):
        from .gpu_schedule import GpuDeferred
        for gap, cooldown, pending in ((.007,0,False),(.019,11.,False),(.019,0,True)):
            now, primary, opt = self.make()
            primary.window.deadline = lambda t:t+gap
            primary.cooldown = cooldown
            def operation():
                primary.begin_reply()
                self.assertEqual(opt.snapshot()['busy'],not pending)
                now[0] += .6
                with self.assertRaises(GpuDeferred):
                    opt.prepare_idle(lambda:self.fail('USB reply still pending'))
                raise ConnectionError('send failed')
            with self.assertRaises(ConnectionError):
                primary.run(operation, stream_ready=lambda:True)
            self.assertFalse(primary.held)
            self.assertFalse(opt.snapshot()['reply_pending'])
            self.assertEqual(primary.count,1)

    def test_tight_handoff_rechecks_primary_and_runs_cpu_once_outside_lock(self):
        import fcntl
        from unittest.mock import patch
        now, primary, opt = self.make()
        primary.window.deadline = lambda t:t+.0085
        primary.publish(False, now[0])
        calls = []
        def cpu():
            fcntl.flock(primary.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            fcntl.flock(primary.lock,fcntl.LOCK_UN)
            calls.append('cpu')
        def wait(left):
            now[0] += .040
            primary.publish(False, now[0])
        opt._wait_for_state = wait
        state = opt.snapshot()
        busy = dict(state,busy=True)
        fresh = dict(state,updated=10.04,deadline=10.049)
        with patch.object(opt,'snapshot',side_effect=[state,busy,busy,fresh,fresh]):
            opt.run(lambda:calls.append('gpu'),.008,on_wait=cpu)
        self.assertEqual(calls,['cpu','gpu'])
        self.assertAlmostEqual(opt.records[-1]['wait_ms'],40.)
        self.assertEqual(opt.records[-1]['first_busy'],0)
        opt.run(lambda:calls.append('gpu'),.008,on_wait=cpu)
        self.assertEqual(calls,['cpu','gpu','gpu'])

    def test_ready_detector_uses_only_a_window_that_fits_its_full_budget(self):
        from .gpu_schedule import GpuDeferred
        for gap, ready, expected in ((.011, True, 'road'), (.009, True, 'vehicle'),
                                     (.007, True, None), (.009, False, None)):
            now, primary, opt = self.make()
            primary.window.deadline = lambda t:t+gap
            primary.publish(False, now[0])
            opt._wait_for_state = lambda left:now.__setitem__(0,now[0]+.002)
            calls = []
            def run():
                return opt.run_first(lambda:calls.append('road'),.010,
                                     (lambda:calls.append('vehicle'),.008,lambda:ready),timeout=.011)
            if expected is None:
                with self.assertRaises(GpuDeferred):
                    run()
                self.assertEqual(calls, [])
            else:
                self.assertEqual(run(), (expected == 'vehicle', None))
                self.assertEqual(calls, [expected])

    def test_shorter_job_can_still_fit_during_locked_recheck(self):
        from .gpu_schedule import GpuDeferred
        from unittest.mock import patch
        for gap, ready, changed, expected in ((.0083, True, {}, True), (.0079, True, {}, False),
              (.0083, False, {}, False), (.0083, True, {'busy':True}, False),
              (.0083, True, {'enabled':False}, False), (.0083, True, {'generation':'new'}, False)):
            now, primary, opt = self.make()
            primary.window.deadline = lambda t:t+.0101
            primary.publish(False, now[0])
            state = opt.read_state()
            attempts, calls = [], []
            def snapshot():
                attempts.append(1)
                if len(attempts)==1:
                    return state
                if len(attempts)==2:
                    now[0] = state['deadline']-gap
                    return dict(state, **changed)
                now[0] += .020
                return {}
            opt._wait_for_state = lambda left:now.__setitem__(0,now[0]+.020)
            with patch.object(opt,'snapshot',side_effect=snapshot):
                def run():
                    return opt.run_first(lambda:self.fail('road does not fit'),.010,
                                         (lambda:calls.append(now[0]), .008, lambda:ready), timeout=.015)
                if expected:
                    self.assertEqual(run(),(True,None))
                    self.assertEqual(len(attempts),2)
                    self.assertAlmostEqual(opt.records[-1]['window_ms'],gap*1000)
                else:
                    with self.assertRaises(GpuDeferred):
                        run()
                self.assertEqual(len(calls),int(expected))

    def test_no_alternate_if_primary_closes_after_lock_or_input_is_late(self):
        from .gpu_schedule import GpuDeferred
        from unittest.mock import patch
        for preempt in (True, False):
            now, primary, opt = self.make()
            primary.window.deadline = lambda t:t+.009
            primary.publish(False, now[0])
            open_window = opt.read_state()
            def snapshot():
                now[0] += .0001
                return dict(open_window, busy=preempt and now[0] > 10.00015)
            def ready():
                if not preempt:
                    now[0] += .002
                return True
            opt._wait_for_state = lambda left:now.__setitem__(0,now[0]+.002)
            fail = lambda:self.fail('a closed window must not execute')
            with patch.object(opt, 'snapshot', side_effect=snapshot), self.assertRaises(GpuDeferred):
                opt.run_first(fail,.010,(fail,.008,ready),timeout=.010)
            self.assertFalse(opt.records)


@unittest.skipIf(os.name == 'nt', 'Requires POSIX file locking')
class ReplyOverlapTests(unittest.TestCase):
    def setUp(self):
        from .gpu_schedule import PrimarySchedule, OptionalSchedule
        tmp = tempfile.TemporaryDirectory(dir=os.environ['SIDEVISION_TEST_ROOT'])
        self.addCleanup(tmp.cleanup)
        self.now = 0.
        self.primary = PrimarySchedule(tmp.name, lambda: self.now)
        self.addCleanup(os.close, self.primary.lock)
        self.observer = OptionalSchedule(tmp.name, lambda: self.now)
        self.addCleanup(self.observer.close)
        for i in range(8):
            self.primary.window.start(.05 * i)
        self.now = .400

    def test_pending_copy_retains_lock_until_reply_and_rechecks(self):
        statuses = iter([False, True])
        def original():
            self.now += .029
            self.primary.begin_reply()
            self.assertTrue(self.observer.snapshot()['busy'])
            self.now += .003
        self.primary.run(original, stream_ready=lambda:next(statuses))
        state = self.observer.snapshot()
        self.assertEqual((state['handoffs'], state['stream_deferrals']), (0, 1))
        self.assertAlmostEqual(state['updated'], .432)
        self.assertTrue(admissible(state, self.now, .010))

    def test_unfinished_copy_invalid_output_or_probe_failure_never_grants(self):
        def raised():
            raise RuntimeError('CUDA query failed')
        for ready, valid in ((lambda:False, True), (lambda:True, False), (raised, True)):
            self.primary.cooldown = 0
            def original():
                if valid:
                    self.primary.begin_reply()
                self.assertTrue(self.observer.snapshot()['busy'])
                return 'original result'
            self.assertEqual(self.primary.run(original, stream_ready=ready), 'original result')
            self.assertFalse(admissible(self.observer.snapshot(), self.now, .008))
            self.now += .05
        self.assertEqual(self.primary.handoff_errors, 1)
        self.assertEqual(self.primary.handoffs, 0)

    def test_cooldown_small_gap_and_warmup_keep_full_lock(self):
        for reason in ('cooldown', 'late', 'warmup'):
            if reason == 'cooldown':
                self.primary.cooldown = self.now + .2
            if reason == 'warmup':
                self.primary.window.intervals.clear()
            def original():
                if reason == 'late':
                    self.now += .0381
                self.primary.begin_reply()
                self.assertTrue(self.observer.snapshot()['busy'])
            self.primary.run(original, stream_ready=lambda:self.fail('No budget to use a CUDA query'))
            self.assertEqual(self.primary.handoff_errors, 0)
            self.primary.cooldown = 0
            self.now = .45 if reason == 'cooldown' else .50
        self.assertEqual(self.primary.handoffs, 0)

    def test_failed_handoff_publication_preserves_primary_and_closes_observer(self):
        from unittest.mock import patch
        publish = self.primary.publish
        attempts = []
        def flaky(busy, now, **kwargs):
            attempts.append(busy)
            if len(attempts) == 2:
                raise OSError('schedule unavailable')
            publish(busy, now, **kwargs)
        with patch.object(self.primary, 'publish', side_effect=flaky):
            self.assertEqual(self.primary.run(lambda:self.primary.begin_reply() or 3, stream_ready=lambda:True), 3)
        self.assertEqual((self.primary.count, self.primary.handoffs, self.primary.handoff_errors), (1,0,1))
        self.assertFalse(self.observer.snapshot()['enabled'])

    def test_first_deadline_is_not_renewed_and_an_early_primary_still_wins(self):
        from .gpu_schedule import GpuDeferred
        def original():
            self.now += .030
            self.primary.begin_reply()
            self.observer.run(lambda:None,.010)
            self.now += .00821
        self.primary.run(original, stream_ready=lambda:True)
        self.observer._wait_for_state = lambda dt:setattr(self, 'now', self.now + dt)
        with self.assertRaises(GpuDeferred):
            self.observer.run(lambda:self.fail('only 7.79 ms left'), .008, timeout=.001)
        self.now = .440
        self.primary.run(lambda:self.assertTrue(self.observer.snapshot()['busy']))
        self.assertAlmostEqual(self.observer.snapshot()['deadline'], .476)


if __name__=='__main__':unittest.main()
