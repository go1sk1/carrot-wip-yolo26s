"""Same-camera YOLO measurements, brief timing holds and independent viewer continuity."""
import base64
from collections import Counter
from concurrent.futures import Future
from copy import deepcopy
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest  # noqa: TID251
from unittest.mock import Mock, patch  # noqa: TID251

import numpy as np
from PIL import Image

from . import comma, observe, viewer
from .detector import center_detections, road_recheck
from .display_tracks import DisplayTracker, measured, same_notice
from .pipeline import CENTER_SIZE, DetectionRows, Pipeline
from .test_cutin import LANE, box
from .test_model_priority import events
from .tracking import Box, Tracker
from .wire import N16, decode_snapshot, dumps, encode_snapshot, mac, verify


def photo(size):
  buf = BytesIO()
  Image.new('RGB', size).save(buf, format='JPEG')
  return base64.b64encode(buf.getvalue()).decode('ascii')


def packet(i):
  stamp = i * 50_000_000
  wide = {'frame': i, 'width': 640, 'height': 400, 'capture_ns': stamp, 'source_width': 1928, 'source_height': 1208, 'capture_time': stamp*1e-9, 'jpeg': 'YQ=='}
  road = dict(wide, width=384, height=240, jpeg=photo((384, 240)))
  link = {'model': N16, 'session': 'test', 'now_ns': stamp+54_000_000, 'roundtrip_ms': 7.}
  return {'sent': stamp*1e-9+.042, 'cutin_link': link, 'cameras': {'wide': wide, 'road': road},
              'center_v1': {'frame': i, 'capture_ns': stamp, 'jpeg': photo(CENTER_SIZE)}, 'mono': {'modelV2': stamp+40_000_000},
              'n16_ready': True, 'preview_only': False, 'driving_model': N16, 'dual_camera': True, 'road_stream': True, 'road_view': True}


def picture(i, *boxes):
  return {'frame': i, 'source_ns': i*50_000_000, 'detections': DetectionRows(boxes)}


class ExposureTest(unittest.TestCase):
  def test_two_dimensions_match_and_crop_is_not_an_additional_camera(self):
    self.assertEqual(CENTER_SIZE, (352, 240))
    b = Box(.2, .25, .5, .80, .8, 7)
    edge = replace(b, x1=.001)
    def model(_):
      return [b, edge, replace(b, y2=.99), replace(b, score=.24), replace(b, bottom_clipped=True)]
    center, = center_detections(model, np.zeros((240, 352, 3), np.uint8))
    self.assertAlmostEqual(center.x1, (788 + .2*352)/1928)
    self.assertAlmostEqual(center.y2, (452 + .8*240)/1208)
    road, = road_recheck(model, np.zeros((240, 384, 3), np.uint8))
    self.assertAlmostEqual(road.x1, (4 + .2*376)/384)
    self.assertAlmostEqual(road.y2, .8*226/240)
    with self.assertRaises(ValueError):
      center_detections(model, np.zeros((240, 384, 3), np.uint8))
    with self.assertRaises(ValueError):
      road_recheck(model, np.zeros((240, 352, 3), np.uint8))

  def test_camera_bytes_round_trip_without_modifying_original(self):
    p = packet(11)
    original = deepcopy(p)
    for binary in (False, True):
      encoded = encode_snapshot({'snapshot': p}, binary)
      self.assertEqual(decode_snapshot(encoded), {'snapshot': original})
      self.assertEqual(p, original)

  def test_negotiation_and_tight_budget_preserve_existing_sensor_and_grant(self):
    key = b'k' * 32
    with tempfile.TemporaryDirectory() as d:
      call = comma.Relay(key, lambda: 1_060_000_000, Path(d)/'received')
      p = packet(20)
      p.pop('cutin_link')
      p['events'] = {}
      call.dual_camera = True
      call.publish(p, {}, {})
      def exchange(i, **kw):
        data = {'request_id': f'{i:032x}', 'session': call.session, 'result': None, 'pair_entry': True, 'dual_capable': True,
                    'road_stream': True, 'road_video': True, 'wide_640': True, 'binary_v1': True}
        raw = dumps(dict(data, **kw))
        body, signature = call.exchange(raw, mac(key, raw))
        self.assertTrue(verify(key, body, signature))
        return decode_snapshot(body)['snapshot']
      self.assertNotIn('center_v1', exchange(1))
      enabled = exchange(2, center_v1=True)
      self.assertEqual(enabled['center_v1'], p['center_v1'])
      self.assertNotIn('center_v1', exchange(3, center_v1=True, wide_640=False))
      oversized = dict(p, center_v1=dict(p['center_v1'], jpeg='YWFh'*3900))
      call.publish(oversized, {}, {})
      with patch.object(comma, 'MAX_SNAPSHOT', 10_000):
        tight = exchange(4, center_v1=True)
      self.assertNotIn('center_v1', tight)
      self.assertEqual(enabled['cameras'], tight['cameras'])
      self.assertEqual(enabled.get('pair_entry'), tight.get('pair_entry'))
      self.assertIn('center_v1', call.snapshot)
      for i, crop in enumerate((None, {}, {'frame':20}, dict(p['center_v1'], capture_ns=100)), 5):
        call.publish(dict(p, center_v1=crop), {}, {})
        other = exchange(i, center_v1=True)
        self.assertNotIn('center_v1', other)
        self.assertEqual(other['cameras'], enabled['cameras'])

  def setUp(self):
    self.clock = 2.
    self.extra = observe.ExtraDetections(lambda: self.clock)
    self.status = NS(counts=Counter(), road_tracker=DisplayTracker(), info={})
    self.model = Mock(return_value=[Box(.35, .15, .60, .75, .88, 7)])
    self.dual = NS(primary=NS(road_small=self.model), fault=False, pending=None)
    self.p = packet(11)
    self.wide = dict(picture(11), n16_ms=38., received=self.clock, camera='wide', session='test', driving_model=N16)

  def once(self):
    self.extra.measure(self.p, self.wide, self.dual, self.status, None, 'stream')

  def test_only_real_fresh_matches_and_empty_model_output(self):
    self.once()
    self.once()
    self.assertEqual(self.model.call_count, 1)
    hit, = measured(self.wide)
    self.assertTrue(hit['native_center'])
    self.assertFalse(hit['track_id'])
    self.assertNotIn('estimated', hit)
    self.assertEqual(self.wide['detections'], [])
    self.assertFalse({'entry', 'tracks', 'measurements', 'plan'} & self.wide.keys())

  def test_optional_inference_failure_does_not_cancel_the_completed_observation(self):
    before = deepcopy(self.wide)
    self.model.side_effect = Exception('optional view error')
    self.once()
    self.assertEqual(self.wide, before)
    self.assertEqual(self.status.counts['extra_rejected'], 1)
    self.assertGreater(self.extra.due, self.clock)

  def test_late_or_malformed_crop_never_invalidates_primary(self):
    self.p['center_v1']['jpeg'] = 'invalid'
    before = deepcopy(self.wide)
    self.once()
    self.assertEqual(self.wide, before)
    self.assertEqual(self.model.call_count, 0)
    self.assertEqual(self.status.counts['extra_rejected'], 1)
    self.p = packet(11)
    self.extra = observe.ExtraDetections(lambda: self.clock)
    def late(_):
      self.clock += .031
      return []
    self.model.side_effect = late
    self.once()
    self.assertEqual(self.wide, before)
    self.assertEqual(self.status.counts['center_late'], 1)

  def test_no_cross_frame_reuse_or_borrowing_a_busy_road_model(self):
    invalid = [
      ('wide', 'source_ns', 1), ('wide', 'session', 'other'), ('wide', 'received', 1.95), ('wide', 'n16_ms', 45.),
      ('crop', 'frame', 10), ('crop', 'capture_ns', 2), ('crop', 'jpeg', 'A'*16385),
      ('link', 'roundtrip_ms', 19.), ('link', 'now_ns', 700_000_000), ('p', 'preview_only', True),
      ('p', 'dual_camera', False), ('p', 'n16_ready', False), ('camera', 'width', 384), ('camera', 'source_width', 1920),
    ]
    for name, key, value in invalid:
      obj = {'wide': self.wide, 'crop': self.p['center_v1'], 'link': self.p['cutin_link'], 'p': self.p, 'camera': self.p['cameras']['wide']}[name]
      with self.subTest(name=name, key=key), patch.dict(obj, {key:value}):
        self.once()
        self.model.assert_not_called()
    self.dual.pending = Future()
    self.once()
    self.dual.pending.set_exception(RuntimeError())
    self.once()
    self.model.assert_not_called()

  def test_a_missing_close_road_track_has_priority_in_the_last_few_milliseconds(self):
    self.wide['received'] = self.clock - .018
    truck = Box(.45,.37,.59,.62,.73,7)
    for i in range(6,11):
      self.status.road_tracker.update(picture(i,truck),'road')
    road = {'frame':11, 'capture_ns':550_000_000, 'session':'test', 'mode':'dual', 'detections':[]}
    def run(image):
      self.clock += .005
      return [truck]
    self.model.side_effect = run
    self.extra.measure(self.p,self.wide,self.dual,self.status,road,'road')
    self.assertEqual(self.model.call_count,1)
    self.assertEqual(len(road['recheck_detections']),1)
    self.assertFalse(road['detections'])
    self.assertNotIn('center_detections',self.wide)
    self.assertNotIn('tracks',road)

  def test_two_scales_disagreeing_only_changes_which_inference_runs_first(self):
    car = Box(.435,.465,.485,.519,.91,2)
    large = Box(.434,.421,.501,.521,.61,7)
    road_box = Box(.12,.42,.25,.57,.82,2)
    for i in range(6,11):
      self.status.road_tracker.update(picture(i,road_box),'road')
    old = dict(picture(10,car)['detections'][0], trail=[[9]])
    prior = {'session': 'test', 'driving_model': N16, 'frame': 10, 'source_ns': 500_000_000, 'display': [old]}
    self.status.info['last_center'] = prior
    self.wide.update(picture(11,large), received=self.clock-.018)
    self.assertTrue(self.extra.merged_vehicle(self.status,self.wide))
    for change in ({'session':'other'},{'frame':9},{'source_ns':350_000_000}):
      with patch.dict(prior,change):
        self.assertFalse(self.extra.merged_vehicle(self.status,self.wide))
    road = {'frame': 11, 'capture_ns': 550_000_000, 'session': 'test', 'mode': 'dual', 'detections': []}
    def run(image):
      self.clock += .0055
      return []
    self.model.side_effect = run
    self.extra.measure(self.p,self.wide,self.dual,self.status,road,'road')
    self.assertEqual(self.model.call_count,1)
    self.assertEqual(self.wide['center_detections'],[])
    self.assertNotIn('recheck_detections',road)
    row, = measured(self.wide)
    self.assertEqual(row['kind'],7)
    self.assertNotIn('native_center',row)

  def test_recovery_paces_before_consuming_the_next_image(self):
    prior = NS(camera='wide',model_ns=80_000_000,source_ns=80_000_000,model_ms=40.,age=lambda at:at-9.93)
    slept = []
    observe.pace_after_gap(10.04,prior,lambda:10.021,slept.append)
    self.assertAlmostEqual(slept.pop(),.011)
    for due in (9.99,10.01,10.5):
      observe.pace_after_gap(due,prior,lambda:10.021,slept.append)
    for bad in [{'camera': 'road'},{'model_ms': 45.},{'model_ns': 0},{'source_ns': 20_000_000},{'age': lambda at:.150}]:
      sample = NS(**{**vars(prior),**bad})
      observe.pace_after_gap(10.04,sample,lambda:10.021,slept.append)
    self.assertFalse(slept)

  def test_recovery_checks_the_newest_picture_and_keeps_existing_deadlines(self):
    from .snapshot import Hold
    sample = NS(camera='wide',model_ns=80_000_000,source_ns=80_000_000,model_ms=40.,age=lambda at:at-9.96)
    def attempt(*, tag=7, late=False, start=10.032):
      path = NS(stat=lambda:NS(st_mtime_ns=tag))
      clock = iter((10.034,10.051 if late else 10.040))
      return observe.inference_slot(10.040,start,sample,path,7,lambda:next(clock),lambda _:None)
    self.assertAlmostEqual(attempt(),10.080)
    for kwargs in ({'tag':8},{'start':10.021}):
      with self.assertRaisesRegex(Hold,'cooldown'):
        attempt(**kwargs)
    with self.assertRaisesRegex(Hold,'late_input'):
      attempt(late=True)
    sample.model_ms = 45.
    with self.assertRaisesRegex(Hold,'cooldown'):
      attempt()

  def test_synchronized_slot_only_after_full_health_streak(self):
    screen = observe.RoadDisplay(lambda: self.clock)
    def run(i, busy=False, linked=True, ms=37.):
      self.clock = 2+i*.05
      p = packet(i)
      state = events(i, ms)
      state['roadCameraState'] = {'frameId': i, 'timestampEof': i*50_000_000}
      cell = i, i*50_000_000
      return screen.prepare('lane_unavailable', state, p, self.clock-.003, busy, 0., wide_slot=cell if linked else None)

    with patch.object(observe, 'resources'):
      self.assertIsNone(run(1))
      self.assertIsNone(run(2))
      for i in range(3, 17):
        item = run(i)
        self.assertIsNotNone(item)
        self.assertTrue(item[0]['matched_slot'])
        screen.started(item[0], self.clock)
      self.assertIsNone(run(17, busy=True))
      self.assertIsNone(run(18, linked=False))
      self.assertIsNone(run(19, ms=45.))
      self.assertIsNone(run(20, ms=55.))
      self.assertIsNone(run(21))
      self.assertIsNone(run(22))
      self.assertIsNotNone(run(23))

class MeasurementHistoryTest(unittest.TestCase):
  def setUp(self):
    self.b = Box(.45, .37, .60, .60, .82, 7)
    self.track = DisplayTracker()

  def test_only_yolo_hits_count_and_resume_cannot_predict(self):
    t, b = self.track, self.b
    for i in range(1, 6):
      r, = t.update(picture(i, b), 'a')
      self.assertEqual((r['visual_id'], r['image_hits'], r['first_frame']), (1, i, 1))
    predicted, = t.update(picture(6), 'a')
    self.assertTrue(predicted['estimated'])
    self.assertNotIn('image_hits', predicted)
    t.interrupt()
    self.assertEqual(t.update(picture(7), 'a'), [])
    r, = t.update(picture(9, b), 'a')
    self.assertEqual((r['visual_id'], r['image_hits']), (1, 6))
    self.assertIsNone(r['cutin_state'])
    self.assertEqual(t.update(picture(10), 'a'), [])
    self.assertEqual(t.update(picture(11, b), 'a')[0]['visual_id'], 1)
    r, = t.update(picture(12, b), 'b')
    self.assertNotEqual(r['visual_id'], 1)
    self.assertEqual(r['image_hits'], 1)

  def test_do_not_resume_on_ambiguous_evidence_or_turn(self):
    for alternative in ('overlap', 'motorcycle', 'turn', 'late', 'different_size', 'stream'):
      t = DisplayTracker()
      b = self.b
      for i in range(1, 5):
        t.update(picture(i, b), 'a')
      t.interrupt()
      if alternative == 'turn':
        t.update(picture(5, b), 'a', turning=True)
      candidates = [b]
      if alternative == 'overlap':
        candidates.append(replace(b, x1=.49, x2=.64))
      if alternative == 'motorcycle':
        candidates = [replace(b, cls=3)]
      if alternative == 'different_size':
        candidates = [replace(b, y2=.79)]
      v = picture(11 if alternative == 'late' else 7, *candidates)
      hits = t.update(v, 'b' if alternative == 'stream' else 'a')
      self.assertTrue(all(d['visual_id'] != 1 and d['image_hits'] == 1 for d in hits), alternative)

  def test_expired_motion_cannot_hide_a_measured_return_or_authorize_a_prediction(self):
    for returned, score in ((10,.72), (9,.27)):
      t = DisplayTracker()
      for i in range(1, 6):
        t.update(picture(i, self.b), 'stream')
      for i in range(6, 9):
        estimate, = t.update(picture(i), 'stream')
        self.assertTrue(estimate['estimated'])
      if returned == 9:
        t.interrupt()
      row, = t.update(picture(returned, replace(self.b, score=score)), 'stream')
      self.assertEqual((row['visual_id'], row['image_hits'], row['first_frame']), (1, 6, 1))
      self.assertFalse(row.get('estimated'))
      self.assertEqual(t.update(picture(returned+1), 'stream'), [])

  def test_a_measured_truck_must_be_stable_and_unambiguous_to_resolve_parts(self):
    whole = Box(.07,.34,.40,.73,.60,7)
    left = Box(.07,.356,.34,.73,.46,7)
    right = Box(.21,.346,.40,.68,.36,7)
    p = picture(6, whole, left, right)
    self.assertEqual(len(self.track.update(p,'stream')), 3)
    for variant in ('unique', 'contact', 'different_kind', 'neighbour', 'side_by_side'):
      t = DisplayTracker()
      for i in range(1, 6):
        t.update(picture(i, whole, *([right] if variant == 'neighbour' else [])), 'stream')
      a = replace(left,cls=2) if variant == 'different_kind' else left
      b = replace(right,x1=.30,x2=.54) if variant == 'side_by_side' else right
      v = picture(6, whole, a, b)
      if variant == 'contact':
        v['tracks'] = [{'box':[a.x1,a.y1,a.x2,a.y2], 'state':'entering', 'id':4}]
      rows = t.update(v,'stream')
      self.assertEqual(len(rows), 1 if variant == 'unique' else 3, variant)
      self.assertEqual(len(v['detections']), 3)
      if variant == 'contact':
        self.assertEqual(rows[1]['cutin_state'], 'entering')

  def test_old_points_expire_even_when_id_survives(self):
    for i in range(1, 49):
      r, = self.track.update(picture(i, self.b), 'a')
    self.assertEqual(r['visual_id'], 1)
    self.assertEqual(r['image_hits'], 22)
    self.assertEqual(r['first_frame'], 27)

  def test_no_center_duplicates_or_transfer_of_an_alert(self):
    original = replace(self.b, score=.35)
    p = dict(picture(1, original), center_detections=DetectionRows([self.b, replace(self.b, cls=5)]))
    r, = measured(p)
    self.assertTrue(r['native_center'])
    self.assertEqual(r['confidence'], self.b.score)
    p['tracks'] = [{'id': 19, 'state': 'entering', 'box': r['box']}]
    r, = measured(p)
    self.assertEqual((r['cutin_state'], r['track_id'], r['confidence']), ('entering', 19, .35))
    self.assertTrue(r['native_confirmed'])
    road = dict(r, kind=5, cutin_state='entering')
    peer = dict(r, cutin_state=None)
    self.assertTrue(same_notice(road, road['box'], peer))
    self.assertFalse(same_notice(road, road['box'], dict(peer, kind=2)))
    self.assertFalse(same_notice(road, [.02, .15, .06, .25], peer))
    self.assertFalse(same_notice(road, road['box'], dict(peer, secondary=True)))

  def test_road_recheck_requires_recent_measurements_and_a_unique_new_detection(self):
    t, b = self.track, self.b
    v = dict(picture(3), capture_ns=150_000_000)
    t.update(picture(1, b), 'one')
    self.assertFalse(t.missing(v, 'one'))
    t.update(picture(2, b), 'one')
    self.assertFalse(t.missing(v, 'two'))
    self.assertFalse(t.missing(dict(v, detections=DetectionRows([b])), 'one'))
    a = t.missing(v, 'one')
    self.assertEqual(a, [b])
    self.assertFalse(t.recover_boxes(a, [], []))
    self.assertFalse(t.recover_boxes(a, [], [replace(b, score=.23)]))
    self.assertFalse(t.recover_boxes(a, [], [replace(b, cls=3)]))
    self.assertFalse(t.recover_boxes(a, [], [b, replace(b, x1=.49, x2=.64)]))
    self.assertFalse(t.recover_boxes([b, b], [], [b]))
    hit, = t.recover_boxes(a, [], [b, replace(b, cls=5, score=.5)])
    v['recheck_detections'] = DetectionRows([hit])
    row, = t.road_view(v, 'one')['display']
    self.assertTrue(row['road_recheck'])
    self.assertEqual((row['visual_id'], row['track_id'], row['image_hits']), (1, 0, 3))
    self.assertIsNone(row['cutin_state'])
    self.assertFalse(v['detections'])

  def test_ctrl_recovery_after_low_contrast_pause_keeps_no_contact(self):
    p = Pipeline()
    tr = p.tracker
    b = replace(box(2), cls=7)
    for i in range(1, 14):
      tr.observe(i, i*.05, [replace(b, score=.8 if i <= 7 else .34)], LANE)
    prior = tr.tracks[1]
    prior.state, prior.entered, prior.count = 'confirmed', .48, 6
    p.pending = 'discard'
    for _ in range(3):
      p.clear(interrupted=True)
    self.assertIsNone(p.pending)
    self.assertFalse(tr.tracks)
    self.assertFalse(tr.identities[1].body)
    for i in range(17, 36, 2):
      row, = tr.observe(i, i*.05+.001, [replace(b, cls=5, score=.74)], LANE)
      self.assertEqual(row['id'], 1)
      self.assertLessEqual(len(tr.tracks[1].history), 1)
      self.assertLessEqual(len(tr.tracks[1].contacts), 1)
      self.assertGreater(row['image_hits'], 3)
      self.assertIsNone(row['entry'])
      self.assertIsNone(row['entered_at'])
      self.assertFalse(row['state'] == 'confirmed')
      tr.pause()

  def test_long_measured_run_can_resume_id_after_busy_slots_but_loses_all_contact(self):
    b = replace(box(2),cls=7)
    for changing in (False, True):
      t = Tracker()
      for i in range(1, 11):
        t.observe(i,i*.05,[b],LANE)
      t.pause()
      t.pause()
      weak = replace(b,score=.26,cls=5 if changing else 7)
      r, = t.observe(14,.70,[weak],LANE)
      self.assertIsNone(r['entry'])
      self.assertIsNone(r['entered_at'])
      if changing:
        self.assertNotEqual(r['id'], 1)
        continue
      self.assertEqual(r['id'], 1)
      current = t.tracks[1]
      self.assertEqual(len(current.history), 1)
      self.assertLessEqual(len(current.body_history), 1)
      self.assertLessEqual(len(current.contacts), 1)
      fresh = Tracker()
      fresh.observe(14,.70,[weak],LANE)
      self.assertEqual(current.outside, fresh.tracks[1].outside)
      self.assertEqual(current.state, fresh.tracks[1].state)
      self.assertEqual(r['image_hits'], 11)

  def test_alternate_capture_cadence_must_reconfirm_before_a_new_gap(self):
    b = replace(box(2), cls=7)
    for mode in ('same', 'weak', 'different', 'too_late', 'ambiguous', 'blocked'):
      t = Tracker()
      t.observe(1,.05,[replace(b,score=.56)],LANE)
      t.pause()
      frame = 4 if mode == 'too_late' else 3
      hit = replace(b,score=.28) if mode == 'weak' else replace(b,cls=2) if mode == 'different' else b
      if mode == 'blocked':
        hit = replace(b,x1=b.x1+.035,x2=b.x2+.035)
      boxes = [hit,replace(hit,x1=hit.x1+.01)] if mode == 'ambiguous' else [hit]
      rows = t.observe(frame,frame*.05,boxes,LANE)
      self.assertFalse(any(r['entry'] or r['entered_at'] for r in rows))
      if mode == 'same':
        self.assertEqual((rows[0]['id'],rows[0]['image_hits']), (1,2))
        self.assertEqual(len(t.tracks[1].history), 1)
        self.assertLessEqual(len(t.tracks[1].body_history), 1)
      else:
        self.assertFalse(any(r['id']==1 for r in rows),mode)

  def test_multiple_overlapping_holds_require_established_and_current_measurements(self):
    for ticks,confidence,matched in ((7,.75,True),(8,.8,True),(9,.8,False),(8,.5,False)):
      t = DisplayTracker()
      for i in range(1,10):
        t.update(picture(i,self.b),'stream')
      t.interrupt()
      for j in range(1,ticks):
        self.assertFalse(t.update(picture(9+j),'stream'))
      row, = t.update(picture(9+ticks,replace(self.b,score=confidence)),'stream')
      self.assertEqual(row['visual_id'] == 1,matched)
      self.assertFalse(row.get('estimated'))
      self.assertFalse(t.update(picture(10+ticks),'stream'))

  def test_silhouette_recovery_refuses_a_stale_or_weak_return(self):
    for frames, score in ((6, .84), (4, .28)):
      tracker = Tracker()
      b = box(2)
      for i in range(1, 5):
        tracker.observe(i, i*.05, [b], LANE)
      tracker.interrupt()
      row, = tracker.observe(4 + frames, (4+frames)*.05, [replace(b, score=score)], LANE)
      self.assertNotEqual(row['id'], 1)
      self.assertIsNone(row['entry'])

  def test_cpu_handoff_preserves_only_real_positions_on_the_same_camera(self):
    for i in range(1, 8):
      row, = self.track.update(picture(i, self.b), 'gpu')
    row.update(cutin_state='entering')
    item = self.track.handoff(row, 7)
    self.assertNotIn('cutin_state', item)
    self.assertEqual([p[0] for p in item['trail']], [4, 5, 6])
    view = {'frame': 7, 'source_ns': 350_000_000, 'display': [item]}
    cpu = DisplayTracker()
    cpu.seed(view, 'camera')
    self.assertEqual(cpu.live[0].hits, 1)
    self.assertEqual(cpu.update(picture(8), 'camera'), [])
    found, = cpu.update(picture(12, self.b), 'camera')
    self.assertEqual((found['visual_id'], found['image_hits']), (row['visual_id'], 5))
    self.assertIsNone(found.get('cutin_state'))
    fresh, = cpu.update(picture(13, self.b), 'new session')
    self.assertNotEqual(fresh['visual_id'], row['visual_id'])
    self.assertEqual(fresh['image_hits'], 1)
    for bad in ([item['trail'][-1]]*2, [[1]*7], [None], [[9,400_000_000,.1,.2,.3,.4,.8,7]]):
      cpu.clear()
      cpu.seed(dict(view, display=[dict(item, trail=bad)]), 'camera')
      self.assertEqual(len(cpu.history[row['visual_id']]), 1)

  def test_seed_is_measured_only_and_cannot_replay_alerts(self):
    v = picture(4, self.b)
    v['display'] = [dict(v['detections'][0], visual_id=74, cutin_state='confirmed')]
    self.track.seed(v, 'same')
    self.assertEqual(self.track.update(picture(5), 'same'), [])
    row, = self.track.update(picture(6, self.b), 'same')
    self.assertEqual(row['visual_id'], 74)
    self.assertIsNone(row['cutin_state'])
    self.track.seed(v, 'same')
    self.assertEqual(self.track.previous[0], 6)
    self.track.clear()
    v['display'][0]['estimated'] = True
    self.track.seed(v, 'same')
    self.assertFalse(self.track.live)



class SupplementalViewerTest(unittest.TestCase):
  def setUp(self):
    self.now = 10.
    clock = patch.object(viewer.time, 'monotonic', side_effect=lambda: self.now)
    clock.start()
    self.addCleanup(clock.stop)
    p = packet(20)
    identity = {'session':'test','driving_model':N16}
    self.link = dict(identity, updated=self.now, connected=True, dual_camera=True, parked=False, road_stream=True)
    self.video = dict(identity, camera='wide', frame=p['cameras']['wide'], road_video=p['cameras']['road'],
                      center_v1=p['center_v1'], received=self.now, source_age=.064)
    self.truck = Box(.45, .41, .53, .52, .78, 7)
    self.real = dict(picture(19, self.truck)['detections'][0], visual_id=73, cutin_state='entering')
    self.hint = dict(identity, frame=19, source_ns=950_000_000, received=9.95, display=[self.real])
    self.obs = {'state':'n16_timing', 'updated':self.now, 'road_turning':False, 'engine_ready':True, 'started_at':1., 'last_center':self.hint}

  def test_compact_uses_all_three_feature_scales_and_global_top_100(self):
    from .detector import CenterCPU, prepare
    mini = CenterCPU.__new__(CenterCPU)
    mini.grid, mini.strides = mini.anchors()
    self.assertEqual(mini.grid.shape, (2,504))
    self.assertEqual(np.bincount(mini.strides.astype(int))[[8,16,32]].tolist(), [384,96,24])
    self.assertEqual(mini.grid[:,[0,384,480]].tolist(), [[.5]*3,[.5]*3])
    offset = np.full((4,504), 1., dtype=np.float32)
    cls = np.full((80,504), -20., dtype=np.float32)
    cls[7, 24*5+11] = 1.
    box, = mini.decode(offset,cls,(192,128,0,0))
    self.assertEqual(box.cls,7)
    self.assertAlmostEqual(box.x1,84/192)
    self.assertAlmostEqual(box.y2,52/128)
    cls[:2,:60] = 5.
    self.assertEqual(mini.decode(offset,cls,(192,128,0,0)),[])
    cls[7,1] = np.nan
    with self.assertRaises(ValueError):
      mini.decode(offset,cls,(192,128,0,0))
    with self.assertRaises(ValueError):
      CenterCPU.graph('different graph')
    with self.assertRaises(ValueError):
      prepare(np.zeros((240,352,3),np.uint8),CenterCPU.SIZE)

  def make_primary(self):
    return {'frame':20,'source_ns':1_000_000_000,'driving_model':N16,'session':'test','received':self.now,
            'center_skipped':True,'display':[],'detections':[],'tracks':[],'elapsed_ms':9.}

  def test_only_current_compact_hits_can_reserve_a_following_exposure(self):
    worker = viewer.RoadFallback(Mock(), Mock(), wide=True)
    runner = viewer.CenterRecovery(Mock())
    with patch.object(viewer, 'read', return_value=self.video), \
         patch.object(viewer, 'detect_center_cpu', side_effect=[[self.truck], []]) as infer:
      self.assertEqual(runner.process(worker, self.obs, self.link)['frame'], 20)
      self.obs.pop('last_center')
      for frame in (21, 22):
        self.now += .05
        data = packet(frame)
        self.video.update(received=self.now, frame=data['cameras']['wide'], center_v1=data['center_v1'])
        self.obs['updated'] = self.link['updated'] = self.now
        if frame == 21:
          result = runner.process(worker, self.obs, self.link)
          self.assertEqual((result['frame'], result['source_ns']), (21, 1_050_000_000))
          self.assertFalse(result['detections'] or result['display'])
        self.assertIsNone(runner.process(worker, self.obs, self.link))
      self.assertEqual(infer.call_count, 2)

  def test_compact_gap_is_display_only_and_has_no_control_grant(self):
    from .dual import DualCamera
    from .test_cutin import sample
    budget = observe.ViewBudget()
    detector = NS(road_small=Mock())
    budget.pressure(packet(17), 9.8)
    budget.last_road = 9.95
    for i in (18, 19, 20):
      budget.select(detector, packet(i), 39., 9. + i * .05)
      self.assertEqual(budget.fill_road, i == 20)
    self.assertTrue(budget.defer(10.))
    raw = dict(packet(20), pair_entry=True)
    worker = DualCamera(None, detector, clock=lambda: 10.)
    self.addCleanup(worker.close)
    worker.session = 'test'
    worker.compact = detector.road_small
    active = replace(sample(4), frame=20, model_ms=39.)
    with patch.object(worker.reader, 'sample', return_value=active), patch.object(worker, '_detect', return_value=[]):
      self.assertIsNone(worker.begin(raw, 10., replace(active, model_ms=45.), defer_road=True, fill_display=True))
      job = worker.begin(raw, 10., active, defer_road=True, fill_display=True)
      self.assertTrue(job.display_only)
      self.assertFalse(job.pair_entry)
      self.assertIsNone(job.transform)
    for i, value in enumerate((42., 39., 39., 50., None), 21):
      budget.select(detector, packet(i), value, i * .05 + 9.)
      self.assertFalse(budget.fill_road)

  def test_compact_input_guards_and_budget(self):
    worker = viewer.RoadFallback(Mock(),Mock(),wide=True)
    runner = viewer.CenterRecovery(Mock())
    current = self.make_primary()
    self.obs.update(state='observing',current=current)
    with patch.object(viewer,'read',return_value=self.video), patch.object(viewer,'detect_center_cpu',return_value=[self.truck]) as detect:
      for obj, change in ((self.video,{'session':'wrong'}),(self.video,{'received':9.91}),(self.video,{'source_age':.15}),
                          (self.video['center_v1'],{'capture_ns':2}), (self.link,{'parked':True}),(self.obs,{'road_turning':True}),
                          (self.obs,{'state':'host_health'}),(self.hint,{'session':'wrong'}),(current,{'center_detections':[]}),
                          (current,{'frame':21}),(current,{'source_ns':900_000_000})):
        with self.subTest(changes=change), patch.dict(obj,change):
          self.assertIsNone(runner.process(worker,self.obs,self.link))
      detect.assert_not_called()
      runner.refill = self.now
      runner.budget = .005
      self.assertIsNone(runner.process(worker,self.obs,self.link))
      detect.assert_not_called()
      runner.budget = .12
      result = runner.process(worker,self.obs,self.link)
      self.assertTrue(result['display_only'] and result['compact_center'])
      self.assertEqual(result['display'][0]['visual_id'],73)
      self.assertIsNone(result['display'][0]['cutin_state'])
      self.now += .03
      self.assertIsNone(runner.process(worker,self.obs,self.link))
      detect.assert_called_once()
      self.assertFalse({'tracks','measurements','cutin_decision','plan'} & result.keys())

  def test_unserved_next_exposure_is_never_an_old_picture(self):
    worker = viewer.RoadFallback(Mock(),Mock(),wide=True)
    runner = viewer.CenterRecovery(Mock())
    current = dict(self.make_primary(),frame=19,source_ns=950_000_000,received=9.95,center_skipped=False)
    obs = dict(self.obs,state='observing',current=current,updated=9.98)
    with patch.object(viewer,'read',return_value=self.video), patch.object(viewer,'detect_center_cpu',return_value=[self.truck]):
      self.assertIsNone(runner.process(worker,obs,self.link))
      self.now += .031
      hit = runner.process(worker,obs,self.link)
    self.assertEqual((hit['frame'],hit['source_ns'],hit['received']),(20,1_000_000_000,10.))
    self.assertNotIn('tracks',hit)

  def test_cooldown_only_saves_wait_for_the_exact_next_photo(self):
    worker = viewer.RoadFallback(Mock(),Mock(),wide=True)
    runner = viewer.CenterRecovery(Mock())
    current = dict(self.make_primary(),frame=19,source_ns=950_000_000,received=9.95,center_skipped=False)
    obs = dict(self.obs,state='observing',current=current,updated=9.98)
    sample = NS(ego_change=False,frame=20,source_ns=1_000_000_000)
    with tempfile.TemporaryDirectory() as path, patch.object(viewer,'RUNTIME',Path(path)), \
         patch.object(viewer,'detect_center_cpu',return_value=[self.truck]):
      (Path(path)/'video.json').write_bytes(dumps(dict(self.video,source_age=.122)))
      note = Path(path)/'center-cooldown.json'
      self.now += .010
      for test in ({'ego_change': True},{'frame': 21},{'source_ns': 950_000_000}):
        with patch.dict(vars(sample),test):
          observe.note_center_skip(note,sample,10.,'test',N16,1.)
          self.assertIsNone(runner.process(worker,obs,self.link))
      observe.note_center_skip(note,sample,10.,'test',N16,1.)
      self.assertIsNone(runner.process(worker,dict(obs,started_at=2.),self.link))
      self.assertEqual(runner.process(worker,obs,self.link)['frame'],20)
      self.assertFalse((Path(path)/'outbound.json').exists())
      self.assertFalse((Path(path)/'approach.json').exists())

  def test_compact_late_and_session_change_drop_the_result(self):
    def slow(*args):
      self.now += .075
      return [self.truck]
    worker = viewer.RoadFallback(Mock(),Mock(),wide=True)
    runner = viewer.CenterRecovery(Mock())
    with patch.object(viewer,'read',return_value=self.video),patch.object(viewer,'detect_center_cpu',side_effect=slow):
      self.assertIsNone(runner.process(worker,self.obs,self.link))
      self.assertEqual(runner.late,1)
    self.now = 10.
    worker = viewer.RoadFallback(Mock(),Mock())
    wide = viewer.RoadFallback(Mock(),Mock(),wide=True)
    wide.recovery = viewer.CenterRecovery(Mock())
    with patch.object(viewer,'read',side_effect=[self.video,dict(self.link,session='next')]), \
         patch.object(viewer,'detect_center_cpu',return_value=[self.truck]),patch.object(viewer,'atomic') as write:
      viewer.fill_view(worker,wide,self.obs,self.link)
      write.assert_not_called()

  def test_exact_supplement_preserves_real_detections_and_alerts(self):
    result = self.make_primary()
    row = dict(self.real,cutin_state=None,native_center=True,compact_center=True)
    cpu = dict(result,cpu=True,compact_center=True,display_only=True,display=[row],camera='wide')
    for changes in ({'frame':19},{'source_ns':12},{'session':'other'},{'received':9.90},{'camera':'road'},{'display_only':False}):
      self.assertIs(viewer.add_center_detections(result,dict(cpu,**changes)),result)
    for changes in ({'confidence':.23},{'estimated':True},{'image_match':True},{'cutin_state':'entering'}):
      self.assertIs(viewer.add_center_detections(result,dict(cpu,display=[dict(row,**changes)])),result)
    protected = dict(self.real,cutin_state='confirmed')
    for real in (protected,dict(protected,cutin_state=None)):
      result['display'] = [real]
      self.assertIs(viewer.add_center_detections(result,cpu),result)
    result['display'] = [dict(self.real,estimated=True,cutin_state=None)]
    original = deepcopy(result)
    merged = viewer.add_center_detections(result,cpu)
    self.assertEqual(result,original)
    hit, = merged['display']
    self.assertTrue(hit['compact_center'])
    self.assertFalse(hit.get('estimated'))
    self.assertIsNone(hit['cutin_state'])
    self.assertIs(merged['tracks'],result['tracks'])

  def test_real_cpu_repaint_once_keeps_clock_and_gpu_warning(self):
    import asyncio
    primary = self.make_primary()
    primary['display'] = [dict(self.real,box=[.1,.4,.2,.6],visual_id=2,track_id=4)]
    obs = dict(self.obs,state='observing',current=primary)
    runner = viewer.CenterRecovery(Mock())
    wide = viewer.RoadFallback(Mock(),Mock(),wide=True)
    with patch.object(viewer,'read',return_value=self.video),patch.object(viewer,'detect_center_cpu',return_value=[self.truck]):
      cpu = runner.process(wide,obs,self.link)
    frames = []
    def publish(record, jpeg):
      original.frame = record
      frames.append(record)
    original = NS(frame=None,video=None,publish=publish,publish_video=lambda r,j:setattr(original,'video',r))
    preview = viewer.AdaptedPreview(original)
    data = {'video.json':self.video,'status.json':obs,'link.json':self.link}
    with patch.object(viewer,'read',side_effect=lambda f,*_:data.get(f,{})):
      asyncio.run(preview.refresh())
      self.now += .022
      data['wide-cpu.json'] = cpu
      asyncio.run(preview.refresh())
      asyncio.run(preview.refresh())
    self.assertEqual([r['source_frame_id'] for r in frames],[20,20])
    self.assertEqual([r['received_monotonic_s'] for r in frames],[10.,10.])
    self.assertNotEqual(frames[0]['index'],frames[1]['index'])
    self.assertEqual(frames[1]['detections'][0],frames[0]['detections'][0])
    self.assertEqual(frames[1]['detections'][0]['cutin_state'],'entering')
    self.assertEqual(len(frames[1]['detections']),2)
    self.assertTrue(frames[1]['detections'][1]['exact_only'])
    self.assertIsNone(frames[1]['detections'][1]['cutin_state'])
    self.assertEqual(frames[0]['cutin_observation'],frames[1]['cutin_observation'])

  def test_one_real_native_inference_in_shared_cpu_slot(self):
    detect, center = Mock(return_value=[]), Mock(return_value=[self.truck])
    worker = viewer.RoadFallback(detect, Mock(), wide=True, center=center)
    result = worker.process(self.video, self.obs, self.link)
    self.assertTrue(result['display_only'] and result['cpu'] and result['native_center'])
    row, = result['display']
    self.assertEqual((row['visual_id'], row['image_hits'], row['cutin_state']), (73, 2, None))
    self.assertFalse({'estimated', 'secondary'} & row.keys())
    self.assertEqual(self.real['cutin_state'], 'entering')
    self.assertIsNone(worker.process(self.video, self.obs, self.link))
    self.now += .14
    self.assertIsNone(worker.process(self.video, self.obs, self.link))
    center.assert_called_once_with(base64.b64decode(self.video['center_v1']['jpeg']))
    detect.assert_not_called()

  def test_malformed_or_wrong_exposure_reverts_to_regular_wide(self):
    crop = self.video['center_v1']
    for target, changes in ((crop,{'frame':21}), (crop,{'capture_ns':True}), (crop,{'jpeg':'bad!'}),
                            (self.hint,{'session':'other'}), (self.hint,{'frame':20}), (self.hint,{'received':9.7}),
                            (self.hint,{'driving_model':'other'}), (self.video['frame'],{'source_width':1920})):
      with self.subTest(changes=changes), patch.dict(target, changes):
        detect, center = Mock(return_value=[]), Mock(return_value=[self.truck])
        worker = viewer.RoadFallback(detect, Mock(), wide=True, center=center)
        r = worker.process(self.video, self.obs, self.link)
        self.assertNotIn('native_center', r)
        self.assertFalse(r['detections'])
        detect.assert_called_once_with(b'a')
        center.assert_not_called()

  def test_road_hold_can_link_a_real_cpu_box_after_the_overlay_was_cleared(self):
    with tempfile.TemporaryDirectory() as name, patch.object(observe,'STATUS',Path(name)/'test.json'):
      status = observe.Status('wide',Path(name))
      prior = dict(self.hint, capture_ns=self.hint['source_ns'], independent=True, detections=[self.real])
      status.road_stream = 'stream'
      status.info['road_display'] = prior
      status.update('n16_timing',stream='stream')
      held = deepcopy(status.info)
      self.assertNotIn('road_display',held)
      self.assertNotIn('cutin_state',held['last_road']['display'][0])
      worker = viewer.RoadFallback(Mock(return_value=[self.truck]), Mock())
      result = worker.process(self.video, dict(self.obs, last_road=held['last_road']), self.link)
      self.assertEqual(result['display'][0]['visual_id'],73)
      self.assertIsNone(result['display'][0]['cutin_state'])
      self.now += .21
      status.update('n16_recovery',stream='stream')
      self.assertNotIn('last_road',status.info)

  def test_second_road_scale_requires_recent_confirmation_and_full_coverage(self):
    active = dict(self.hint, capture_ns=self.hint['source_ns'], anchors=[{'rechecked_at':950_000_000}], detections=[self.real])
    for turning, old, edge in ((False,False,False),(False,False,True),(True,False,False),(False,True,False)):
      other = dict(self.real, box=[.001,.41,.2,.52])
      trial = dict(active, anchors=[{'rechecked_at':800_000_000 if old else 950_000_000}], detections=[self.real, other] if edge else [self.real])
      detect, recheck = Mock(return_value=[]), Mock(return_value=[self.truck])
      worker = viewer.RoadFallback(detect, Mock(), recheck=recheck)
      with self.subTest(turn=turning, old=old, edge=edge), patch.object(viewer,'screen_result',return_value=trial):
        res = worker.process(self.video, dict(self.obs,road_turning=turning), self.link)
        use = not turning and not old and not edge
        self.assertEqual((recheck.call_count, detect.call_count), (int(use), int(not use)))
        self.assertEqual(res.get('rechecked', False), use)
        if use:
          self.assertEqual(res['display'][0]['visual_id'], 73)
          self.assertIsNone(res['display'][0]['cutin_state'])

  def test_picture_match_is_an_estimate_and_cannot_displace_an_alert(self):
    hit = {'box':[.45,.5,.55,.6], 'label':'승용차', 'native_center':True, 'verified_car':True, 'source_frame':10, 'age_ms':50.}
    old = {'box':[.44,.39,.56,.6], 'confidence':.33, 'label':'트럭'}
    for prev in (dict(old,cutin_state='entering'), dict(old,confidence=.58), dict(old,label='승용차'), dict(old,estimated=True)):
      rows = [prev]
      viewer.add_center_match(rows,hit,11)
      self.assertEqual(rows,[prev])
    for bad in (dict(hit,age_ms=111),dict(hit,source_frame=8),dict(hit,source_frame=11),dict(hit,native_center=False)):
      rows = []
      viewer.add_center_match(rows,bad,11)
      self.assertFalse(rows)
    rows = [old]
    viewer.add_center_match(rows,hit,11)
    row, = rows
    self.assertTrue(row['estimated'] and row['image_match'] and row['exact_only'])
    self.assertIsNone(row['cutin_state'])
    self.assertIsNone(row['track_id'])


class DrivingRecordTest(unittest.TestCase):
  def test_controller_source_pedals_and_a_short_change_survive_later_polls(self):
    from openpilot.cereal import log
    from . import drive_recording
    from .feedback import Feedback
    from .test_recording import link

    class SM(dict):
      pass

    sm = SM()
    for name in ('longitudinalPlan', 'controlsState', 'carControl', 'carOutput', 'carState'):
      event = log.Event.new_message()
      event.init(name)
      sm[name] = getattr(event, name)
    sm.alive = sm.valid = dict.fromkeys(sm, True)
    sm.logMonoTime = dict.fromkeys(sm, 1_020_000_000)
    sm.logMonoTime['longitudinalPlan'] = sm['controlsState'].longitudinalPlanMonoTime = 1_000_000_000
    sm['longitudinalPlan'].longitudinalPlanSource = 'lead0'
    sm['carControl'].longActive = True
    sm['carOutput'].actuatorsOutput.accel = -.2
    sm['carState'].gearShifter = 'drive'
    sm['carState'].brakePressed = True
    sm['carState'].gasPressed = False
    cutin = sm['longitudinalPlan'].n16Cutin
    cutin.applied = True
    cutin.beforeAcceleration, cutin.afterAcceleration = -.1, -.25
    cutin.sourceTimestampNs, cutin.frameId = 930_000_000, 11
    with patch.object(comma, 'source_clock_ns', return_value=1_050_000_000):
      app = comma.application_value(sm)
    self.assertEqual(app['plan_source'], 'lead0')
    self.assertTrue(app['vehicle']['brake_pressed'])
    self.assertFalse(app['vehicle']['gas_pressed'])
    p = link(driving_model=N16)
    feedback = Feedback()
    feedback.reset(p['session'])
    for bad in (dict(app, controller_confirmed=False), dict(app, controller_output_ns=1),
                dict(app, applied=False), dict(app, long_active=False), dict(app, commanded_acceleration=None)):
      feedback.observe(bad, 9.6)
      self.assertNotIn('last_change',feedback.status())
    feedback.observe(app, 9.7)
    feedback.observe(app, 9.8)
    feedback.observe(dict(app, applied=False),9.9)
    p.update(application=dict(app, applied=False), feedback=feedback.status())
    row = drive_recording.snapshot(p, {}, 10.01)
    self.assertEqual(row['application']['plan_source'], 'lead0')
    self.assertFalse(row['application']['applied'])
    self.assertTrue(row['vehicle']['brake_pressed'])
    self.assertEqual(row['recent_cutin_change']['plan_ns'], 1_000_000_000)
    self.assertEqual(row['recent_cutin_change']['session_count'], 1)
    self.assertNotIn('recent_cutin_change', drive_recording.snapshot(dict(p,session='new'), {}, 10.01))
    self.assertNotIn('recent_cutin_change', drive_recording.snapshot(dict(p,updated=11.5), {}, 11.5))
    feedback.reset('new')
    self.assertNotIn('last_change', feedback.status())

  def test_separate_lane_hold_tracks_have_no_proposals_or_contacts(self):
    from .drive_recording import measured_view
    hit = {'visual_id':2, 'image_hits':9, 'first_frame':5, 'native_center':True, 'cutin_state':'entering', 'motion':'towards'}
    view = {'frame':14,'display':[hit,dict(hit,secondary=True),dict(hit,estimated=True),dict(hit,image_match=True)]}
    saved = measured_view(view, ('frame',))
    self.assertEqual(saved['image_tracks'], [{'visual_id':2, 'image_hits':9, 'first_frame':5, 'native_center':True}])
    self.assertEqual(view['display'][0]['cutin_state'], 'entering')
