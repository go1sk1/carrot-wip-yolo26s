"""A disagreement may veto a request, never reverse it or change its magnitude."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.turnlab import assist_contract as contract, runtime, turn_observer as obs, viewer
from openpilot.selfdrive.turnlab.learned import trajectory
import test_observation as fixture


def arc(curvature, side, times=trajectory.TIMES):
    theta = curvature * 6. * times
    return np.column_stack((np.sin(theta), side * (1. - np.cos(theta)))) / curvature


def vote_at(voter, n, side, lamp, *, yaw=.20, winding=True, age=1.5, paths=(.062, .0615),
            angles=None, rates=None, peak=80.):
    x = np.zeros(408, dtype=np.float32)
    x[:12] = [6., side*yaw, side*50., lamp, 6., side*yaw, side*(66. if winding else 80.), lamp,
              6., side*yaw, side*80., lamp]
    if angles is not None:
        x[2:12:4] = side*np.array(angles)
    if rates is not None:
        x[1:12:4] = side*np.array(rates)
    ctx = np.array([-.2*side, age, -peak*side, 0., 0.])
    stamp = 1_000_000_000 + n * 50_000_000
    native = arc(.055, side)
    a, b = (arc(k, side) for k in paths)
    for data in (x, ctx, native, a, b):
        data.flags.writeable = False
    return voter.observe(stamp, stamp, stamp+24_000_000, stamp+28_000_000, x, ctx, native,
                         a, b, matched=True, curvature=side*.035)


class TestMotionConflict(unittest.TestCase):
    def stable(self, side, **kwargs):
        voter = obs.Observer()
        for n in range(10):
            vote = vote_at(voter, n, side, 0, **kwargs)
        return vote

    def test_can_threshold_is_not_relaxed_by_float_promotion(self):
        # At the limit float32 subtraction can round up while subtracting
        # the promoted samples yields 9.9999995. Keep any original veto.
        for side in (-1, 1):
            for lamp in (0, side):
                for angles in ((5.4, 5.3, 15.2), (5.4, 5.4, 15.4), (6.75, 6.25, 15.75)):
                    first, middle, last = side*np.asarray(angles, np.float32)
                    previous = side*(middle-first)
                    change = side*(float(last)-middle)
                    limited = change>=10. or (previous<0.<change and change-previous>=10.)
                    reader = obs.Observer()
                    for n in range(10):
                        vote = vote_at(reader, n, side, lamp, yaw=.25, angles=angles,
                                       paths=(.045, .044), peak=16.)
                    self.assertEqual(vote['confirmed'], obs.OVER)
                    if limited:
                        self.assertEqual((vote['reason'], vote['proposal']), ('winding', 0))
                    # A weak inward vote gets the same CAN-based wind-in guard.
                    if change>=10.:
                        reader = obs.Observer()
                        for n in range(10):
                            vote = vote_at(reader, n, side, lamp, yaw=.17, angles=angles,
                                           paths=(.06, .059), peak=16.)
                        self.assertEqual(vote['confirmed'], obs.UNDER)
                        self.assertEqual((vote['reason'], vote['proposal']), ('weak_motion', 0))

    def test_wind_in_needs_both_direction_and_corroboration(self):
        for side in (-1, 1):
            for lamp in (0, side):
                def classify(rates, angles=(60., 72., 80.), age=.8):
                    voter = obs.Observer()
                    for n in range(10):
                        vote = vote_at(voter, n, side, lamp, angles=angles, rates=rates,
                                       paths=(.05, .051), age=age)
                    return vote

                # A quick endpoint change can be hidden by the last interval average.
                onset = classify((.14, .15, .16), (60., 64., 73.))
                self.assertEqual((onset['reason'], onset['proposal']), ('winding', 0))
                self.assertEqual(classify((.17, .16, .15), (60., 64., 73.))['proposal'], obs.OVER)
                # A sustained wind-in only suppresses the vote while the gap is closing.
                rates = (.16, .20, .23)
                closing = classify(rates)
                self.assertEqual((closing['reason'], closing['proposal']), ('winding', 0))
                self.assertEqual(classify((.14, .15, .16))['proposal'], obs.OVER)
                self.assertEqual(classify(rates, angles=(61., 72., 80.))['proposal'], obs.OVER)
                self.assertEqual(classify(rates, age=1.1)['proposal'], obs.OVER)

    def test_partial_agreement_does_not_discard_a_useful_vote(self):
        for side in (-1, 1):
            for curves, kind, contrary, aligned in [((.06, .059), obs.UNDER, .19, .26),
                                                     ((.05, .051), obs.OVER, .26, .19)]:
                args = dict(paths=curves, angles=(80., 80., 80.))
                held = self.stable(side, **args, yaw=contrary)
                self.assertEqual((held['reason'], held['proposal']), ('weak_motion', 0))
                self.assertEqual(self.stable(side, **args, yaw=aligned)['proposal'], kind)
                # The far point is outside, the midpoint is inside. This is not
                # sustained opposition across the whole approach for either sign.
                self.assertEqual(self.stable(side, **args, yaw=.24)['proposal'], kind)

    def test_a_nonsteady_arc_or_a_reversing_trend_is_not_a_unanimous_conflict(self):
        for side in (-1, 1):
            args = dict(paths=(.06, .059), angles=(80., 80., 80.))
            self.assertEqual(self.stable(side, **args, rates=(.15, .17, .19))['proposal'], obs.UNDER)
            self.assertTrue(obs._opposes((-.04, -.05, -.03), 1))
            self.assertFalse(obs._opposes((-.04, -.05, -.02), 1))
            self.assertFalse(obs._opposes((.04, 0., .03), -1))

    def test_arc_not_reaching_the_station_cannot_authorize_a_vote(self):
        with patch.object(trajectory, 'baseline', return_value=np.full((6, 2), np.nan)):
            for side in (-1, 1):
                blocked = self.stable(side, paths=(.06, .059), angles=(80., 80., 80.))
                self.assertEqual((blocked['proposal'], blocked['reason']), (0, 'weak_motion'))

    def test_opposing_body_path_can_veto_either_weaker_expert(self):
        for side in (-1, 1):
            for lamp in (0, side):
                for winding, age in ((True, 1.5), (False, .7)):
                    for paths in ((.07, .0615), (.0615, .07)):
                        with self.subTest(side=side, lamp=lamp, winding=winding, paths=paths):
                            voter = obs.Observer()
                            for n in range(10):
                                vote = vote_at(voter, n, side, lamp, winding=winding, age=age, paths=paths)
                            support = min(vote['independent_m'], vote['joint_m'])
                            self.assertGreater(support, obs.LARGE_GAP_M)
                            native = arc(.055, side)
                            body = trajectory.baseline(np.array([[6., side*.20, side*80., lamp]] * 3))
                            self.assertLess(obs.offset(native, body, vote['station'], side), -support)
                            self.assertEqual(vote['confirmed'], obs.UNDER)
                            self.assertEqual((vote['reason'], vote['proposal']), ('weak_motion', 0))
                            shadow, peak = obs.shadow_path(native, vote, side)
                            self.assertEqual(peak, 0.)
                            np.testing.assert_array_equal(native, shadow)

    def test_conflict_is_local_and_accepted_amount_is_unchanged(self):
        for side in (-1, 1):
            voter = obs.Observer()
            for n in range(9):
                before = vote_at(voter, n, side, 0, yaw=.24)
            held = vote_at(voter, 9, side, 0)
            after = vote_at(voter, 10, side, 0, yaw=.24)
            self.assertEqual(held['proposal'], 0)
            self.assertEqual(before['proposal'], obs.UNDER)
            self.assertEqual(after['proposal'], obs.UNDER)
            for vote in (before, after):
                support = min(vote['independent_m'], vote['joint_m'])
                expected = .25*support + .25*(support - obs.LARGE_GAP_M)
                self.assertAlmostEqual(obs.shadow_path(arc(.055, side), vote, side)[1], expected)
            self.assertEqual(vote_at(voter, 11, side, 0, paths=(.07, .07))['proposal'], obs.UNDER)
            self.assertEqual(vote_at(voter, 12, side, 0, winding=False)['proposal'], obs.UNDER)
            # The original veto remains in force even when the new comparison would allow it.
            self.assertEqual(vote_at(voter, 13, side, 0, yaw=.24, paths=(.06, .06))['proposal'], 0)

    def test_synchronized_reader_holds_request_and_displays_native_path(self):
        for side in (-1, 1):
            for lamp in (side, 0):
                def prepare(seq, reader, sm, camera):
                    md, cs = sm['modelV2'], sm['carState']
                    path = arc(.055, side, contract.TIMES)
                    md.position.x, md.position.y = path.T.tolist()
                    md.position.t = contract.TIMES.tolist()
                    md.action = SimpleNamespace(desiredCurvature=side*.035)
                    cs.rightBlinker, cs.leftBlinker = lamp == 1, lamp == -1
                    cs.vEgo, cs.yawRate = 6., -side*.20
                    cs.steeringAngleDeg = -side*(35.+3.*seq)
                    reader.period_ns = 45_000_000
                    reader.min_evidence_ns = contract.MIN_EVIDENCE_NS

                def predict(net, features, native, *, with_wheel):
                    self.assertFalse(with_wheel)
                    return arc(.062, side)[None], arc(.0615, side)[None], None

                with patch.object(fixture.inference, 'predict', predict):
                    _, _, records = fixture.replay(fixture.CFG, None, fixture.CD210, side,
                                                   last=24, reader_fn=prepare)
                last = records[-1]
                self.assertGreaterEqual(last['evidence_ns'], contract.MIN_EVIDENCE_NS)
                self.assertEqual(last['vote']['reason'], 'weak_motion')
                self.assertEqual(last['indicator'], lamp)
                self.assertEqual(last['direction_inferred'], not lamp)
                self.assertFalse(contract.request(last, 'boot', fixture.CFG))
                self.assertFalse(runtime.badge(last, 'boot'))
                payload = dict(schema=1, boot='boot', record=last)
                view = viewer.paired(payload, fixture.CFG, 'boot', last['decision_ns'], last['source'])
                self.assertEqual(view['proposal'], 0)
                self.assertEqual(view['native'], last['native'])
                self.assertIsNone(view['proposed'])
