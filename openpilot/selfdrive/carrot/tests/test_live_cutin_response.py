"""Live-only cut-in response. No messaging sockets, hardware, or vehicle output."""

import itertools
from types import SimpleNamespace as NS
import unittest  # noqa: TID251  The native comma test runner has no pytest dependency.

from openpilot.selfdrive.controls.lib.cutin_predecel import get_cutin_predecel_accel_limit, apply_cutin_predecel_accel_limit
from openpilot.selfdrive.controls.lib.cutin_response import EarlyCutinLimit, LiveCutinAlerts, supports_early_cutin


class Sample(dict):
  def __init__(self, i, tid=16, *, y=-2.2, d=12., v=-1., main=1, second=False, listed=True, risk=True):
    super().__init__()
    self.time = 2_000_000_000 + i * 50_000_000
    self.logMonoTime = {'liveTracks': self.time - 18_000_000, 'radarState': self.time}
    self.valid = dict.fromkeys(('liveTracks', 'radarState', 'carState', 'carControl', 'selfdriveState', 'controlsState'), True)
    self.alive = self.valid.copy()
    self['carState'] = NS(steeringPressed=False, gasPressed=False, brakePressed=False, leftBlinker=False, rightBlinker=False,
                          gearShifter='drive', standstill=False, canValid=True)
    self['controlsState'] = NS(forceDecel=False)
    self['selfdriveState'] = NS(enabled=True, active=True)
    self['carControl'] = NS(longActive=True)
    lead = NS(status=True, radar=True, dRel=d, yRel=y, vRel=v, score=.9, radarTrackId=tid)
    empty = NS(status=False, radar=False, radarTrackId=-1)
    errors = NS(canError=False, radarFault=False, wrongConfig=False, radarUnavailableTemporary=False)
    self.radar = self['radarState'] = NS(leadOne=NS(status=main is not None, radar=True, radarTrackId=main),
                                        leadTwo=NS(**vars(lead)) if second else empty,
                                        leadCutInRisk=lead if risk else empty, radarErrors=errors,
                                        leadsCutIn=[NS(**vars(lead))] if listed else [], mdMonoTime=self.time - 16_000_000)
    self.point = NS(measured=True, radarSource='frontRadar', dRel=d, yRel=y, vRel=v, trackId=tid, yvRel=-.4 if y > 0 else .4)
    self['liveTracks'] = NS(points=[self.point], errors=NS(**vars(errors)))

  def all_checks(self, fields):
    return all(self.alive[k] and self.valid[k] for k in fields)


def alert(tracker, sm, elapsed=0):
  return tracker.update(sm, sm.time + elapsed, sm['selfdriveState'].enabled, sm['carState'].leftBlinker)


def limit(gate, sm, gap=20., elapsed=0, desired=0., active=True):
  native = get_cutin_predecel_accel_limit(sm.radar) if active and not sm['carState'].gasPressed else None
  return gate.limit(sm, sm.time + elapsed, native, active, gap, desired)


class TestLiveCutin(unittest.TestCase):
  def test_vehicle_scope(self):
    params = NS(get_int=lambda _: 3, get_bool=lambda _: False)
    cp = NS(carFingerprint='KIA_K5_DL3_24', radarUnavailable=False, radarDelay=0.)
    self.assertTrue(supports_early_cutin(cp, params))
    for name, val in (('radarDelay', .1), ('radarUnavailable', True), ('carFingerprint', 'other')):
      self.assertFalse(supports_early_cutin(NS(**{**vars(cp), name: val}), params))
    self.assertFalse(supports_early_cutin(cp, NS(get_int=lambda _: 0)))
    self.assertFalse(supports_early_cutin(cp, NS(get_int=lambda _: 1, get_bool=lambda _: True)))

  def test_legacy_unchanged(self):
    tracker = LiveCutinAlerts(False)
    self.assertEqual([alert(tracker, Sample(i, second=i in (2, 3, 5))) for i in range(6)],
                     [False, False, True, False, False, True])

  def test_bypass_lead_two_then_promotion_is_one_event(self):
    tracker = LiveCutinAlerts(True)
    self.assertEqual([alert(tracker, Sample(i, second=i >= 3)) for i in range(10)], [False, True] + [False]*8)

  def test_selected_vehicle_still_immediate(self):
    tracker = LiveCutinAlerts(True)
    self.assertTrue(alert(tracker, Sample(0, second=True, risk=False)))
    self.assertFalse(alert(tracker, Sample(1)))
    self.assertFalse(alert(tracker, Sample(2)))

  def test_all_64_missing_measurement_patterns(self):
    for mask in itertools.product((True, False), repeat=6):
      tracker = LiveCutinAlerts(True)
      events = [alert(tracker, Sample(i, listed=present)) for i, present in enumerate(mask)]
      expected = [i for i in range(1, 6) if mask[i] and mask[i-1]]
      self.assertEqual([i for i, event in enumerate(events) if event], expected[:1], mask)

  def test_duplicate_messages_and_missed_scans(self):
    for delta in (0, 1, 19_999_999, 80_000_001, 100_000_000):
      for source in ('liveTracks', 'model', 'radarState'):
        with self.subTest(delta=delta, source=source):
          a, b = Sample(0), Sample(1)
          if source == 'model':
            b.radar.mdMonoTime = a.radar.mdMonoTime + delta
          else:
            b.logMonoTime[source] = a.logMonoTime[source] + delta
          tracker = LiveCutinAlerts(True)
          self.assertFalse(alert(tracker, a))
          self.assertFalse(alert(tracker, b))
    a, b = Sample(0), Sample(1)
    tracker = LiveCutinAlerts(True)
    self.assertFalse(any(alert(tracker, a, i*10_000_000) for i in range(5)))
    self.assertTrue(alert(tracker, b))
    self.assertFalse(alert(tracker, b, 1_000_000))

  def test_late_sensor_within_budget_counts_once_and_only_for_its_own_state(self):
    t = LiveCutinAlerts(True)
    a, b = Sample(0), Sample(1)
    self.assertFalse(alert(t, a))
    missing = Sample(1)
    missing.logMonoTime['liveTracks'] = a.logMonoTime['liveTracks']
    self.assertFalse(alert(t, missing, 5_000_000))
    self.assertTrue(alert(t, b, 30_000_000))
    self.assertFalse(alert(t, b, 40_000_000))
    self.assertFalse(alert(t, Sample(2), 40_000_000))
    t = LiveCutinAlerts(True)
    self.assertFalse(alert(t, a))
    self.assertFalse(alert(t, missing))
    self.assertFalse(alert(t, Sample(2)))

  def test_inactive_invalid_or_missing(self):
    for group, name, value in (('liveTracks', 'valid', False), ('radarState', 'alive', False),
                               ('radarState', 'valid', False), ('liveTracks', 'alive', False)):
      t = LiveCutinAlerts(True)
      a, b = Sample(0), Sample(1)
      getattr(b, name)[group] = value
      self.assertFalse(any(alert(t, s) for s in (a, b, Sample(2))))
      self.assertTrue(alert(t, Sample(3)))
    for bad in (Sample(1, risk=False), Sample(1, listed=False), Sample(1, main=None), Sample(1, main=16), Sample(1, tid=42)):
      t = LiveCutinAlerts(True)
      self.assertFalse(any(alert(t, s) for s in (Sample(0), bad, Sample(2))))

  def test_recent_primary_and_disabled(self):
    t = LiveCutinAlerts(True)
    self.assertFalse(any(alert(t, Sample(i, main=16 if not i else 1)) for i in range(12)))
    self.assertTrue(alert(t, Sample(12)))
    t = LiveCutinAlerts(True)
    a = Sample(0, second=True)
    a['selfdriveState'].enabled = False
    self.assertFalse(alert(t, a))
    self.assertFalse(alert(t, Sample(1)))
    self.assertTrue(alert(t, Sample(2)))

  def test_identity_and_source(self):
    for key, value in (('trackId', 9), ('dRel', 15.), ('yRel', 2.1), ('vRel', .1), ('measured', False),
                       ('radarSource', 'scc'), ('radarSource', 'corner235'), ('yvRel', 0.), ('yvRel', -.2),
                       ('yvRel', float('inf')), ('dRel', float('nan'))):
      t, b = LiveCutinAlerts(True), Sample(1)
      setattr(b.point, key, value)
      self.assertFalse(alert(t, Sample(0)))
      self.assertFalse(alert(t, b), key)
    for field in ('dRel', 'yRel', 'vRel'):
      b = Sample(1)
      setattr(b.radar.leadsCutIn[0], field, getattr(b.radar.leadsCutIn[0], field) + .11)
      t = LiveCutinAlerts(True)
      self.assertFalse(alert(t, Sample(0)) or alert(t, b))
    for error in ('canError', 'wrongConfig', 'radarFault', 'radarUnavailableTemporary'):
      for scope in ('radar', 'raw'):
        b, t = Sample(1), LiveCutinAlerts(True)
        setattr(b.radar.radarErrors if scope == 'radar' else b['liveTracks'].errors, error, True)
        self.assertFalse(alert(t, Sample(0)) or alert(t, b))

  def test_invalid_geometry_or_ambiguous(self):
    for test in ('duplicate', 'two_tracks', 'non_radar', 'weak', 'stale', 'score', 'velocity', 'signaling', 'id'):
      a, b, t = Sample(0), Sample(1), LiveCutinAlerts(True)
      if test == 'duplicate':
        b.radar.leadsCutIn *= 2
      elif test == 'two_tracks':
        b['liveTracks'].points *= 2
      elif test == 'non_radar':
        b.radar.leadsCutIn[0].radar = False
      elif test == 'weak':
        b.radar.leadCutInRisk.score = .1
      elif test == 'stale':
        b.logMonoTime['liveTracks'] -= 70_000_000
      elif test == 'score':
        b.radar.leadCutInRisk.score = float('nan')
      elif test == 'velocity':
        b = Sample(1, v=.01)
      elif test == 'signaling':
        b['carState'].leftBlinker = True
      else:
        b = Sample(1, tid=-1)
      self.assertFalse(alert(t, a) or alert(t, b), test)

  def test_gap_side_recycled_id_and_distinct_vehicles(self):
    t = LiveCutinAlerts(True)
    self.assertTrue(alert(t, Sample(0, second=True)))
    self.assertFalse(alert(t, Sample(1, listed=False)))
    self.assertFalse(alert(t, Sample(2, second=True, d=11.8)))
    self.assertTrue(alert(t, Sample(3, second=True, tid=23, d=16.)))
    self.assertTrue(alert(t, Sample(4, second=True, y=2.2)))
    self.assertTrue(alert(t, Sample(5, second=True, d=24., y=2.2)))
    self.assertTrue(alert(t, Sample(14, second=True, d=24., y=2.2)))

  def test_one_invalid_packet_cannot_rearm_or_recycle_a_recent_lead(self):
    t = LiveCutinAlerts(True)
    self.assertTrue(alert(t, Sample(0, second=True)))
    bad = Sample(1)
    bad.valid['radarState'] = False
    self.assertFalse(alert(t, bad))
    self.assertFalse(alert(t, Sample(2, second=True)))
    other = LiveCutinAlerts(True)
    self.assertFalse(any(alert(other, s) for s in (Sample(0, main=16), bad, Sample(2), Sample(3))))

  def test_reidentified_after_gap_but_not_a_second_visible_vehicle(self):
    t = LiveCutinAlerts(True)
    self.assertTrue(alert(t, Sample(0, second=True, y=-.2)))
    self.assertFalse(alert(t, Sample(1, second=True, y=.1)))
    self.assertFalse(alert(t, Sample(3, second=True, y=.15, tid=77)))
    s = Sample(4, second=True, y=.24, tid=52)
    s.radar.leadsCutIn.append(Sample(4, y=.1, tid=77).radar.leadCutInRisk)
    self.assertTrue(alert(t, s))
    self.assertTrue(alert(t, Sample(5, second=True, y=.3, d=30., tid=52)))

  def test_reidentification_and_concurrent_promotion(self):
    t = LiveCutinAlerts(True)
    self.assertTrue(alert(t, Sample(0, second=True)))
    self.assertFalse(alert(t, Sample(1, tid=31, second=True)))
    a, b, c = Sample(3, tid=50, d=19.), Sample(4, tid=50, d=19.), Sample(5, tid=50, d=19.)
    b.radar.leadTwo = Sample(4, tid=32, y=1.8, second=True).radar.leadTwo
    b.radar.leadsCutIn.append(b.radar.leadTwo)
    self.assertFalse(alert(t, a))
    self.assertTrue(alert(t, b))
    self.assertFalse(alert(t, c))
    self.assertFalse(alert(t, Sample(6, tid=32, y=1.8, second=True)))


class TestLiveCutinLimit(unittest.TestCase):
  def test_one_existing_limit_only(self):
    gate = EarlyCutinLimit()
    self.assertEqual([limit(gate, Sample(i)) for i in range(5)], [0., -.25, -.25, -.25, -.25])
    self.assertIsNone(limit(gate, Sample(5, risk=False)))
    self.assertEqual(limit(gate, Sample(6)), 0.)

  def test_missing_candidate_cannot_bypass_hold(self):
    gate = EarlyCutinLimit()
    self.assertEqual([limit(gate, Sample(i, listed=i%2 == 0)) for i in range(6)], [0.]*6)
    self.assertEqual(limit(gate, Sample(6)), 0.)
    self.assertEqual(limit(gate, Sample(7)), -.25)

  def test_short_confirmation_does_not_renew(self):
    gate = EarlyCutinLimit()
    a, b = Sample(0), Sample(1)
    self.assertEqual([limit(gate, a, elapsed=i*10_000_000) for i in range(4)], [0.]*4)
    self.assertEqual(limit(gate, b), -.25)
    self.assertEqual(limit(gate, b, elapsed=65_000_000), 0.)

  def test_measured_after_publication_not_counted(self):
    gate = EarlyCutinLimit()
    results = []
    for i in range(5):
      x = Sample(i)
      x['liveTracks'] = Sample(i+1)['liveTracks']
      x.logMonoTime['liveTracks'] += 50_000_000
      results.append(limit(gate, x, elapsed=38_000_000))
    self.assertEqual(results, [0., 0., -.25, -.25, -.25])

  def test_overrides_and_adequate_spacing(self):
    for k, field, value in (('carState', 'gasPressed', True), ('carState', 'brakePressed', True),
                            ('carState', 'steeringPressed', True), ('carState', 'leftBlinker', True),
                            ('carState', 'standstill', True), ('carState', 'gearShifter', 'reverse'),
                            ('carState', 'canValid', False), ('carControl', 'longActive', False),
                            ('selfdriveState', 'enabled', False), ('selfdriveState', 'active', False)):
      gate = EarlyCutinLimit()
      a, b, c = Sample(0), Sample(1), Sample(2)
      setattr(b[k], field, value)
      self.assertEqual(limit(gate, a), 0.)
      self.assertIn(limit(gate, b), (0., None))
      self.assertEqual(limit(gate, c), 0., field)
    for gap in (0., 11., 12., float('inf'), float('nan')):
      gate = EarlyCutinLimit()
      self.assertTrue(all(limit(gate, Sample(i), gap) == 0. for i in range(5)))

  def test_preserve_native_near_or_outside_joint_scope(self):
    for sm in (Sample(0, d=1.5, v=-.12), Sample(0, d=2., v=-.25), Sample(0, v=-.05),
               Sample(0, d=46.), Sample(0, y=0.), Sample(0, y=7.)):
      self.assertEqual(get_cutin_predecel_accel_limit(sm.radar), -.25)
      self.assertEqual(limit(EarlyCutinLimit(), sm), -.25)
    for key, value in (('dRel', 13.), ('vRel', -.3), ('yRel', 2.2), ('radar', False)):
      sm = Sample(1)
      setattr(sm.radar.leadsCutIn[0], key, value)
      self.assertEqual(limit(EarlyCutinLimit(), sm), -.25)
    for source in ('liveTracks', 'leadsCutIn'):
      a, b = Sample(0), Sample(1)
      if source == 'liveTracks':
        b['liveTracks'].points.append(NS(**{**vars(b.point), 'measured': False}))
      else:
        b.radar.leadsCutIn.append(NS(**{**vars(b.radar.leadCutInRisk), 'radar': False}))
      t = LiveCutinAlerts(True)
      self.assertFalse(alert(t, a) or alert(t, b))

  def test_preserve_independent_or_more_urgent_limit_and_no_acceleration(self):
    for sm in (Sample(0, v=-5.), Sample(1, d=4.), Sample(2, second=True), Sample(3, main=16),
               Sample(4, listed=False), Sample(5, v=.5), Sample(6, risk=False)):
      self.assertEqual(limit(EarlyCutinLimit(), sm), get_cutin_predecel_accel_limit(sm.radar))
    x = Sample(0)
    x['controlsState'].forceDecel = True
    self.assertEqual(limit(EarlyCutinLimit(), x), -.25)
    for desired in (-2., -.4, -.25, -.18, -.01, 0., .2, 1.):
      new = limit(EarlyCutinLimit(), Sample(0), desired=desired)
      self.assertEqual(new, max(-.25, min(0., desired)))
      for maximum in (-2., -.5, -.2, 0., 1.):
        before = apply_cutin_predecel_accel_limit(maximum, desired, -.25)
        after = apply_cutin_predecel_accel_limit(maximum, desired, new)
        self.assertLessEqual(before, after)
        self.assertLessEqual(after, max(0., desired - .15))
        if maximum <= -.25 or desired <= -.25:
          self.assertEqual(before, after)
        else:
          # The held ceiling cannot overrule a stricter independent limit.
          self.assertLessEqual(after, max(maximum, desired - .15))
