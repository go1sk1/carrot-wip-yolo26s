"""Model output may refine viewer text, never a control or an alert trigger."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from . import drive_recording, viewer
from .display_tracks import notice_model_id, notice_review, read_notice_model
from .wire import N16


class LocalNoticeTest(unittest.TestCase):
  def setUp(self):
    self.model = 'example', (0., 1., .4)
    self.track = dict(id=1, side='right', entry=None, basis='real', clipped=False, state='confirmed',
                      confidence=.8, lateral_lane_widths=.91, inward=.1, gap=-.06)
    self.hit = dict(track_id=1, decision='matched', candidates=1, side='right', y_rel=-3., vy_rel=.02, d_rel=15.)
    self.data = dict(frame=71, camera='wide', driving_model=N16, tracks=[self.track], measurements=[], source_ns=5_000_000_000,
                     plan={'would_decelerate': False}, radar=dict(state='ok', age_ms=30., scan_ns=4_970_000_000, matches=[self.hit]))
    now = time.monotonic()
    self.observer = dict(updated=now, state='observing', current=self.data,
                         radar_history=dict(updated=now, frame=71, model=N16, session='a'))
    self.link = dict(updated=now, video_at=now, driving_model=N16, session='a', connected=True, roundtrip_ms=4.,
                     application=dict(supported=True, applied=False, age_ms=25.,
                                      vehicle=dict(fresh=True, gear='drive', speed_kph=30., age_ms=1.)))

  def boundary(self, data):
    return (notice_review(data, self.model) or {}).get('boundary', False)

  def test_recording_retains_original_evidence_and_alert(self):
    original = deepcopy(self.data)
    self.assertTrue(self.boundary(self.data))
    with patch.object(drive_recording, 'NOTICE_MODEL', self.model):
      result = drive_recording.snapshot(self.link, self.observer, self.link['updated'], {'session': 'a'})
      for delta in [dict(applied=True), dict(age_ms=205.), dict(age_ms=-1.)]:
        link = dict(self.link, application=dict(self.link['application'], **delta))
        braking = drive_recording.snapshot(link, self.observer, self.link['updated'], {'session': 'a'})
        self.assertNotIn('notice_review', braking['detection'])
    self.assertTrue(result['detection']['notice_review']['boundary'])
    self.assertEqual(self.data, original)
    self.assertEqual(result['detection']['tracks'], original['tracks'])
    self.assertIsNone(notice_review(self.data, None))

  def test_always_keep_entry_braking_and_multiple_alerts(self):
    for delta in [dict(measurements=[{}]), dict(camera_measurements=[{}]), dict(plan={'would_decelerate': True}),
                  dict(ego_path=True), dict(display_only=True), dict(preview_only=True),
                  dict(tracks=[dict(self.track, entry={'distance': 10.})]),
                  dict(tracks=[self.track, dict(self.track, state='approach', id=2)]),
                  dict(tracks=[self.track, dict(self.track, id=2, lateral_lane_widths=.65)]),
                  dict(tracks=[dict(self.track, lateral_lane_widths=.82, gap=-.01)]),
                  dict(tracks=[dict(self.track, basis='virtual')]), dict(tracks=[dict(self.track, clipped=True)])]:
      self.assertFalse(self.boundary(dict(self.data, **delta)))

  def test_side_mirrors_and_weak_radar(self):
    for side, sign in [('left', 1), ('right', -1)]:
      self.track.update(side=side, lateral_lane_widths=-sign*.91)
      self.hit.update(side=side, y_rel=sign*3.)
      self.assertTrue(self.boundary(self.data))
      for hit in [dict(self.hit, candidates=2), dict(self.hit, vy_rel=-sign*.8), dict(self.hit, y_rel=sign*2.),
                  dict(self.hit, decision='new_match'), dict(self.hit, y_rel=-sign*3.)]:
        self.assertFalse(self.boundary(dict(self.data, radar=dict(self.data['radar'], matches=[hit]))))

  def test_freshness_and_integrity(self):
    for bad in [dict(age_ms=90.), dict(scan_ns=5_000_000_001), dict(scan_ns=4_910_000_000), dict(state='unavailable'),
                dict(matches=[self.hit, self.hit]), dict(matches=[None])]:
      self.assertFalse(self.boundary(dict(self.data, radar=dict(self.data['radar'], **bad))))
    for x in (None, float('nan'), float('inf'), True, '1.1', -1.1):
      self.assertFalse(self.boundary(dict(self.data, tracks=[dict(self.track, lateral_lane_widths=x)])))

  def test_outer_box_retains_confirmed_and_ambiguous_traffic(self):
    self.track.update(lateral_lane_widths=1.2)
    self.hit.update(decision='ambiguous')
    self.assertFalse(self.boundary(self.data))
    self.track.update(state='entering')
    self.assertTrue(self.boundary(self.data))
    self.track.update(gap=-.19)
    self.assertFalse(self.boundary(self.data))

  def test_viewer_requires_current_identity_and_inactive_assist(self):
    with patch.object(viewer, 'NOTICE_MODEL', self.model):
      self.assertTrue(viewer.current_review(self.observer, self.data, self.link)['boundary'])
      for delta in [dict(session='b'), dict(connected=False), dict(driving_model='other'), dict(video_at=0.),
                    dict(application=dict(self.link['application'], applied=True)),
                    dict(application=dict(self.link['application'], age_ms=200.))]:
        self.assertIsNone(viewer.current_review(self.observer, self.data, dict(self.link, **delta)))
      self.observer['radar_history']['frame'] += 1
      self.assertIsNone(viewer.current_review(self.observer, self.data, self.link))

  def test_digest_and_schema(self):
    with tempfile.TemporaryDirectory() as d:
      path = Path(d) / 'model.json'
      self.assertIsNone(read_notice_model(path))
      weights = [0., 1., .4]
      value = dict(schema='notice-geometry-v1', weights=weights, id=notice_model_id(weights))
      path.write_text(json.dumps(value))
      self.assertEqual(read_notice_model(path)[1], tuple(weights))
      for other in [{}, dict(value, schema='other'), dict(value, id='bad'), dict(value, weights=[1., 0., .4])]:
        path.write_text(json.dumps(other))
        self.assertIsNone(read_notice_model(path))

  def test_training_is_reproducible_and_groups_are_disjoint(self):
    from .train_notice import train
    rows = [dict(group=i, case=i, sample=i, label=i <= 2,
                 track=dict(self.track, gap=-.22 if i <= 2 else -.04, lateral_lane_widths=.63 if i <= 2 else .94))
            for i in range(1, 5)]
    model, report = train(rows)
    self.assertEqual(model, train(rows[::-1])[0])
    self.assertEqual([x['held_group'] for x in report['folds']], list(range(1, 5)))
    for fold in report['folds']:
      self.assertEqual([p['sample'] for p in fold['predictions']], [fold['held_group']])
    for bad in [rows[:2], rows + [rows[0]], rows + [dict(rows[0], group=3, sample=5)],
                rows + [dict(rows[0], label=False, sample=5)]]:
      with self.assertRaises(ValueError):
        train(bad)
