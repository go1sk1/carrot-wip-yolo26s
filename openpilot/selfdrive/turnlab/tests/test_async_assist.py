"""Asynchronous camera, planner and control clocks. No publishers or vehicle inputs."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.common.internal_identity import CD210
from openpilot.selfdrive.turnlab import assist, assist_contract as contract, observations, runtime
from openpilot.selfdrive.turnlab.assist_control import CurvatureAssist
from openpilot.selfdrive.turnlab.learned import turn_memory
import test_assist as fixtures
import test_assist_response as response
import test_observation as inputs

MS = 1_000_000


class PendingFrame(unittest.TestCase):
    def prepare(self):
        gates = fixtures.Gates()
        gates.make(-1, 21.6)
        self.sm, self.params = gates.sm, gates.params
        cfg, self.rec, md, path = fixtures.fixture(-1, 1, 6.)
        self.stamp = self.rec['published_ns']
        self.now = self.stamp + MS
        md.meta = NS(laneChangeState=NS(raw=0), cutinModelSha256=CD210)
        md.action = NS(desiredCurvature=-.01)
        self.sm['modelV2'] = md
        self.sm['carrotMan'] = NS()
        self.sm.valid['carrotMan'] = self.sm.alive['carrotMan'] = True
        self.sm.logMonoTime = dict.fromkeys(self.sm, self.stamp)
        self.cs, self.cc = self.sm['carState'], self.sm['carControl']
        self.plan = response.Planner()
        self.plan.params = self.params
        self.plan.path_xyz = path
        self.plan.lat_mpc.x_sol[:, 1] = path[:, 1]
        self.plan.t_idxs = md.position.t
        self.assist = assist.TurnAssist(None, None, lambda *a, **kw: (np.zeros(33), np.zeros(33)), now=lambda: self.now)
        self.assist.cfg, self.assist.boot = cfg, 'boot'
        self.assist.solver, self.assist.helpers = response.Solver(), response.Helpers
        self.box = {}
        self.capture()

    def capture(self):
        self.assist.capture(self.plan, self.sm, np.ones((33, 2)), (1., .11, 0., .04, 700.))
        self.assertIsNotNone(self.assist.frame)

    def poll(self, ms, *, ready=False):
        self.now = self.stamp + ms * MS
        if ready:
            self.box[contract.REQUEST] = contract.request(self.rec, 'boot', self.assist.cfg)
        with patch.object(contract, 'read_private', side_effect=lambda path, *a: self.box.get(path, {})), \
             patch.object(runtime, 'replace', side_effect=self.box.__setitem__):
            return self.assist.publish_if_ready(self.plan, self.sm, None, None)

    def advance(self, ms):
        self.cs.vEgo -= .008
        self.cs.steeringAngleDeg += .3
        self.sm['controlsState'].desiredCurvature -= .0002
        self.cc.actuators.curvature -= .00015
        self.sm['liveParameters'].roll += .00001
        for name in ('carState', 'carControl', 'controlsState', 'liveParameters'):
            self.sm.logMonoTime[name] = self.stamp + ms * MS

    def test_progress_between_20hz_frame_and_100hz_car_updates(self):
        for always in (False, True):
            self.prepare()
            if always:
                self.sm['selfdriveState'] = NS(active=False, enabled=False, state='disabled',
                                               alertStatus='normal', alertSound='none')
                self.cc.enabled = self.cc.longActive = False
                self.params.get_bool = lambda k: k == 'AlwaysLateral'
                self.capture()
            original = self.plan.lat_mpc.x_sol.copy()
            for ms in (10, 20):
                self.advance(ms)
                self.assertFalse(self.poll(ms))
                self.assertIsNotNone(self.assist.frame)
            self.advance(30)
            self.assertTrue(self.poll(32, ready=True), self.assist.reason)
            self.assertEqual(self.box[contract.CURVATURE]['record'], self.rec)
            np.testing.assert_array_equal(original, self.plan.lat_mpc.x_sol)
            h = CurvatureAssist(None, self.params, now=lambda: self.now)
            h.cfg, h.boot, h.helpers = self.assist.cfg, 'boot', response.Helpers
            with patch.object(contract, 'read_private', side_effect=lambda path, *a: self.box[path]), \
                 patch.object(runtime, 'replace', side_effect=self.box.__setitem__):
                target = h.refine(self.sm, self.cc, -.01, -.01, 0., .1)
            self.assertLess(target, -.01)
            self.assertEqual(h.reason, 'control_target')
            self.assertEqual(h.trace['frame'], self.rec['frame'])

    def test_fresh_updates_never_hide_lost_permission_or_discontinuity(self):
        for what in ('steering', 'gas', 'brake', 'lat', 'gear', 'lane', 'lamp', 'mode',
                     'fault', 'speed_jump', 'model', 'frame_id', 'sensor', 'stale', 'invalid', 'calibration',
                     'settings', 'delay', 'desired_reversal', 'actuator_reversal', 'rewind'):
            with self.subTest(what=what):
                self.prepare()
                self.advance(10)
                if what == 'steering': self.cs.steeringPressed = True
                if what == 'gas': self.cs.gasPressed = True
                if what == 'brake': self.cs.brakePressed = True
                if what == 'lat': self.cc.latActive = False
                if what == 'gear': self.cs.gearShifter = 'reverse'
                if what == 'lane': self.sm['modelV2'].meta.laneChangeState.raw = 2
                if what == 'lamp': self.cs.rightBlinker = True
                if what == 'mode':
                    self.sm['selfdriveState'] = NS(active=False, enabled=False, state='disabled',
                                                   alertStatus='normal', alertSound='none')
                    self.cc.enabled = self.cc.longActive = False
                    self.params.get_bool = lambda k: k == 'AlwaysLateral'
                if what == 'fault': self.cs.steerFaultTemporary = True
                if what == 'speed_jump': self.cs.vEgo += .6
                if what == 'model': self.sm.logMonoTime['modelV2'] += MS
                if what == 'frame_id': self.sm['modelV2'].frameId += 1
                if what == 'sensor': self.sm['livePose'].sensorsOK = False
                if what == 'stale': self.sm.logMonoTime['controlsState'] -= 80 * MS
                if what == 'invalid': self.sm['controlsState'].desiredCurvature = float('nan')
                if what == 'calibration': self.sm['liveParameters'].steerRatioValid = False
                if what == 'settings': self.params.get_float = lambda k: 8.
                if what == 'delay': self.sm['liveDelay'].lateralDelay += .01
                if what == 'rewind': self.sm.logMonoTime['carState'] = self.stamp - MS
                if what == 'desired_reversal': self.sm['controlsState'].desiredCurvature *= -1
                if what == 'actuator_reversal': self.cc.actuators.curvature *= -1
                self.assertFalse(self.poll(11))
                self.assertIsNone(self.assist.frame)
                self.assertFalse(self.poll(32, ready=True))
                self.assertNotIn(contract.CURVATURE, self.box)

    def test_short_intervention_between_models_still_requires_recovery(self):
        self.prepare()
        self.advance(10)
        self.cs.steeringPressed = True
        self.assertFalse(self.poll(11))
        self.cs.steeringPressed = False
        for elapsed in (50, 300, 350):
            self.now = self.stamp + elapsed * MS
            self.sm.logMonoTime = dict.fromkeys(self.sm, self.now)
            self.assist.capture(self.plan, self.sm, np.ones((33, 2)), (1., .11, 0., .04, 700.))
            self.assertEqual(self.assist.frame is not None, elapsed == 350)
            if elapsed < 311:
                self.assertEqual(self.assist.reason, 'recent_override')

    def test_same_authority_still_needs_current_frame_and_time_budget(self):
        for ms in (38, 45, 60):
            with self.subTest(ms=ms):
                self.prepare()
                self.assertFalse(self.poll(ms, ready=True))
                self.assertEqual(self.assist.reason, 'deadline' if ms == 38 else 'expired')
                self.assertNotIn(contract.CURVATURE, self.box)

    def test_override_during_solver_does_not_write(self):
        self.prepare()
        self.advance(30)
        solve = self.assist.solver.run
        def intervene(*args):
            solve(*args)
            self.cs.brakePressed = True
        with patch.object(self.assist.solver, 'run', side_effect=intervene):
            self.assertFalse(self.poll(32, ready=True))
        self.assertNotIn(contract.CURVATURE, self.box)

    def test_failed_candidate_write_does_not_report_success(self):
        self.prepare()
        self.now = self.stamp + 31 * MS
        value = contract.request(self.rec, 'boot', self.assist.cfg)
        with patch.object(contract, 'read_private', return_value=value), patch.object(runtime, 'replace', side_effect=OSError):
            self.assertFalse(self.assist.publish_if_ready(self.plan, self.sm, None, None))
        self.assertEqual(self.assist.reason, 'candidate_write_failed')
        self.assertFalse(self.assist.shown)
        self.assertEqual(self.assist.last_applied, 0)


class SamplingRecovery(unittest.TestCase):
    def replay(self, gap_at=None):
        # One image every 50 ms, so resetting the entire history at every
        # underfilled image prevents it from ever reaching 500 ms.
        camera = inputs.Camera()
        sm = inputs.Messages.make(CD210, 1)
        reader = observations.ReadOnly(inputs.CFG, None, lambda: now, period_ns=45 * MS,
                                       min_evidence_ns=contract.MIN_EVIDENCE_NS)
        records = []
        for i in range(43):
            stamp = sm.tick(i)
            now = stamp + 25 * MS
            camera.set(sm['wideRoadCameraState'])
            if i == gap_at:
                continue
            sm.logMonoTime['carState'] = now - 3 * MS
            try:
                rec = reader.collect(sm, camera)
            except ValueError:
                reader.reset('invalid', clear=True)
                rec = None
            if rec:
                records.append((i, rec))
        return records

    def test_input_warmup_recovers_without_pausing_the_turn(self):
        def predict(net, features, pair, *, with_wheel):
            self.assertFalse(with_wheel)
            adjusted = pair.copy()
            adjusted[:, :, 1] += .72
            return adjusted, adjusted, None
        with patch.object(observations.inference, 'predict', predict):
            records = self.replay(gap_at=20)
        early = [i for i, rec in records if i < 20 and rec['vote']['proposal']]
        late = [i for i, rec in records if i > 20 and rec['vote']['proposal']]
        self.assertTrue(early)
        self.assertTrue(late)
        self.assertGreaterEqual(min(i for i, _ in records), 11)
        self.assertGreaterEqual(min(i for i, _ in records if i > 20), 32)
        self.assertGreaterEqual(min(late), 39)
        self.assertTrue(all(r['evidence_ns'] >= 330 * MS for _, r in records if r['vote']['proposal']))


class PathOnly(unittest.TestCase):
    def test_both_directions_and_batches_preserve_the_full_path(self):
        rng = np.random.default_rng(338)
        n = turn_memory.BATCH + 3
        x = rng.normal(size=(n, 408))
        x[:, 8] = 6.
        x[:, 9:12] = np.where(np.arange(n)[:, None] % 2, -1., 1.) * [.12, 60., 1.]
        features = dict(x=x, origin=rng.normal(size=(n, 6, 2)), turn_context=np.zeros((n, 5)),
                        scene=np.zeros((n, 8)))
        neural = rng.normal(size=(n, 6, 2))
        for layout in (turn_memory.SHAPES, turn_memory.DRIVER_SHAPES):
            table = {k: rng.normal(size=(7, width)) for k, width in layout.items()}
            table['mass'][:] = 1.
            full, wheel = turn_memory.predict(table, features, neural, np.zeros((n, 6)))
            self.assertEqual(wheel.shape, (n, 6))
            with patch.object(turn_memory, '_phase_key', side_effect=AssertionError('wheel readout')):
                path, ignored = turn_memory.predict(table, features, neural, None)
            self.assertIsNone(ignored)
            np.testing.assert_array_equal(path, full)
