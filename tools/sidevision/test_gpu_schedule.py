import unittest
import os
from pathlib import Path
import tempfile
from .gpu_schedule import FrameWindow,admissible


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
        import fcntl,time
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


if __name__=='__main__':unittest.main()
