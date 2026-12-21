"""The calibrated decision is made in the observer, with an unchanged measurement contract."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from . import observe
from .display_tracks import read_notice_model
from .fusion import DECISION_SCHEMA, decide_cutin, notice_model_id, read_decision_model
from .radar import RadarFusion, encode_scan, steady_side
from .wire import N16


class DecisionTest(unittest.TestCase):
  def setUp(self):
    self.model = ('test', (0., 1., .5))
    self.t = dict(id=90, entry=None, side='right', state='confirmed', basis='real', kind='truck', inward=.2,
                  confidence=.87, clipped=False, lateral_lane_widths=.94, gap=-.08, entered_at=.8)
    self.hit = dict(track_id=90, candidates=1, radar_id=12, side='right', decision='matched', steady_side=True,
                    d_rel=13., y_rel=-3.3, vy_rel=.02, v_rel=-1.)
    self.d = dict(camera='wide', frame=20, source_ns=1000000000, tracks=[self.t], boxes=1,
                  radar=dict(state='ok', scan_ns=980000000, age_ms=20., matches=[self.hit]),
                  plan=dict(would_decelerate=False), measurements=[])
    self.s = NS(camera='wide', frame=20, source_ns=self.d['source_ns'], ego_change=False, ego_path=None,
                motion=NS(healthy=True, override=False))
    self.events = NS(raw={})
    self.radar = NS(apply=lambda s, d, *args: d)
    self.dual = NS(finish=lambda job, d: d)

  def test_observer_decides_before_serialize_without_changing_measurements(self):
    original = deepcopy(self.d)
    baseline = observe.observation(self.s, self.d, 'session')
    with patch.object(observe, 'observation', wraps=observe.observation) as package, patch.object(observe, 'atomic') as send:
      result = observe.finish_frame(self.dual, None, self.s, self.d, 'session', Path('mock'),
                                    radar=self.radar, events=self.events, decision_model=self.model)
    self.assertIs(package.call_args.args[1], result)
    self.assertEqual(json.loads(send.call_args.args[1]), baseline)
    self.assertEqual(result['tracks'][0]['state'], 'approach')
    self.assertEqual(result['tracks'][0]['candidate_state'], 'confirmed')
    self.assertEqual(result['cutin_decision']['frame'], 20)
    self.assertEqual(self.d, original)
    self.assertIs(decide_cutin(self.s, self.d, None), self.d)
    self.assertIs(decide_cutin(self.s, self.d, ('other', (-3., .1, .2))), self.d)

  def test_stale_braking_competitors_and_camera_contacts(self):
    for changes in (dict(frame=8), dict(source_ns=1), dict(camera='road'), dict(road_ns=970000000),
                    dict(preview_only=True), dict(ego_path={'yaw': 0}), dict(camera_contact=True),
                    dict(camera_measurements=[{}]), dict(measurements=[{}]), dict(sent_empty_reason='radar_moving_out'),
                    dict(plan={'would_decelerate': True}), dict(tracks=[dict(self.t, entry=dict(trackId=90))]),
                    dict(tracks=[self.t, dict(self.t, id=21)]), dict(tracks=[dict(self.t, clipped=True)]),
                    dict(tracks=[dict(self.t, basis='virtual')]), dict(tracks=[dict(self.t, kind='motorcycle')]),
                    dict(tracks=[dict(self.t, lateral_lane_widths=.82)]), dict(tracks=[dict(self.t, gap=-.17)]),
                    dict(radar=dict(self.d['radar'], age_ms=90)), dict(radar=dict(self.d['radar'], scan_ns=1000000001))):
      d = dict(self.d, **changes)
      self.assertIs(decide_cutin(self.s, d, self.model), d, changes)
    for changes in (dict(ego_change=True), dict(motion=NS(override=True, healthy=True)),
                    dict(motion=NS(healthy=False, override=False))):
      s = NS(**dict(vars(self.s), **changes))
      self.assertIs(decide_cutin(s, self.d, self.model), self.d)
    self.t['entry'] = {'trackId': 90}
    self.assertIs(decide_cutin(self.s, self.d, self.model), self.d)

  def test_never_use_an_unmatched_or_inward_target(self):
    for side, sign in [('left', 1), ('right', -1)]:
      self.t.update(lateral_lane_widths=-sign*1.10, gap=-.04, state='entering', side=side)
      self.hit.update(side=side, y_rel=sign*3.)
      self.assertEqual(decide_cutin(self.s, self.d, self.model)['tracks'][0]['state'], 'approach')
      for delta in (dict(decision='ambiguous'), dict(decision='no_match'), dict(decision='new_match'),
                    dict(candidates=2), dict(steady_side=False), dict(vy_rel=-.12*sign), dict(y_rel=-3.*sign), dict(v_rel=-20.),
                    dict(v_rel=True), dict(radar_id=None), dict(d_rel=float('nan'))):
        d = dict(self.d, radar=dict(self.d['radar'], matches=[dict(self.hit, **delta)]))
        self.assertIs(decide_cutin(self.s, d, self.model), d, delta)
      d = dict(self.d, radar=dict(self.d['radar'], matches=[self.hit, dict(self.hit, track_id=1)]))
      self.assertIs(decide_cutin(self.s, d, self.model), d)

  def test_late_road_and_no_outbound_keep_camera_result(self):
    job = NS(pair_entry=False, display_only=False)
    with patch.object(observe, 'atomic'):
      for job, path in ((job, Path('mock')), (None, None)):
        d = deepcopy(self.d)
        out = observe.finish_frame(self.dual, job, self.s, d, 'session', path, radar=self.radar, events=self.events,
                                   decision_model=self.model)
        self.assertEqual(out['tracks'], self.d['tracks'])
        self.assertNotIn('cutin_decision', out)

  def test_radar_requires_two_distinct_associations_and_releases_on_loss(self):
    points = [(13., -3.3, -2., .01)] * 3
    self.assertTrue(steady_side(points, 'right'))
    self.assertFalse(steady_side(points[:2], 'right'))
    for first in [(13., -3.55, -2., 0.), (13., -3.3, -2., .5), (13., 3.3, -2., 0.)]:
      self.assertFalse(steady_side([first, *points[1:]], 'right'))
    self.s.shape = (1928, 1208)
    self.s.motion.active = True
    self.t.update(box=[.53, .4, .60, .56], range_estimate=14.52)
    calibration = dict(calStatus='calibrated', rpyCalib=[0.]*3, wideFromDeviceEuler=[0.]*3, height=[1.4])
    data = dict(preview_only=False, n16_ready=True, driving_model=N16, cutin_link=dict(model=N16, session='session'))
    events = NS(raw=data, get=lambda name, *a: calibration if name == 'liveCalibration' else {'yawRate': 0.})
    radar = RadarFusion()
    with patch.object(observe, 'atomic'):
      for i, expected in enumerate(('confirmed', 'approach', 'confirmed', 'confirmed')):
        source = 1_000_000_000 + i*50_000_000
        self.s.source_ns, self.s.frame = source, i+20
        self.d.update(source_ns=source, frame=i+20)
        point = NS(trackId=12, measured=True, radarSource='frontRadar', dRel=13., yRel=-3.3, vRel=0., yvRel=0.)
        raw = NS(errors=NS(to_dict=lambda: {}), points=[] if i == 2 else [point])
        scans = [encode_scan(source - delay, raw) for delay in (120_000_000, 70_000_000, 20_000_000)]
        data['front_radar_v1'] = dict(state='ok', at=source, scans=scans, scan_ns=source-20_000_000)
        d = observe.finish_frame(self.dual, None, self.s, self.d, 'session', Path('mock'),
                                 radar=radar, events=events, decision_model=self.model)
        self.assertEqual(d['tracks'][0]['state'], expected)
        self.assertEqual(d['measurements'], [])
        self.assertEqual(self.t['state'], 'confirmed')

  def test_advisory_and_decision_files_are_not_interchangeable(self):
    with tempfile.TemporaryDirectory() as root:
      p = Path(root) / 'model.json'
      self.assertIsNone(read_decision_model(p))
      w = list(self.model[1])
      valid = dict(schema=DECISION_SCHEMA, weights=w, id=notice_model_id(w, DECISION_SCHEMA))
      p.write_text(json.dumps(valid))
      self.assertEqual(read_decision_model(p)[1], tuple(w))
      self.assertIsNone(read_notice_model(p))
      for value in (dict(valid, schema='notice-geometry-v1'), dict(valid, id=notice_model_id(w)),
                    dict(valid, weights=[0., -1., 1.]), dict(valid, weights=[0., float('nan'), .5]), []):
        p.write_text(json.dumps(value))
        self.assertIsNone(read_decision_model(p))
      p.write_bytes(b'x' * 2049)
      self.assertIsNone(read_decision_model(p))
