"""Signed paired observations through the planner, without a vehicle bus."""

from concurrent.futures import Future
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest  # noqa: TID251
from unittest.mock import patch  # noqa: TID251

from .comma import Relay
from .consumer import Consumer
from .dual import DualCamera, Job
from .fusion import Fusion
from .observe import finish_frame, observation
from .pipeline import Pipeline
from .test_cutin import CAR, box, sample
from .test_dual import image, result
from .transport import Receiver
from .wire import AGE_NS, MODEL_NAMES, N16, PAIR_SCHEMA, SCHEMA, Receipt, dumps, mac

NS0 = 1_000_000_000
SESSION = 'a' * 32


def contact(track=1, distance=11., closing=2., clipped=False):
  return dict(trackId=track, distance=distance, closingSpeed=closing, clipped=clipped)


def pair(w=NS0, r=NS0+2_000_000, frame=20):
  return dict(schema=SCHEMA, session=SESSION, model=N16, camera='dual', frame=frame, available=True,
              wide_ns=w, road_ns=r, source_ns=min(w, r), entries=[contact()], road_ids=[1])


def camera(i, objects):
  row = result(*[(b, k, 'confirmed' if entry else 'approach') for b, k, entry in objects])
  row.update(frame=i, source_ns=NS0+i*50_000_000, pair_entry=True, speed=18.)
  for tr, (_, k, entry) in zip(row['tracks'], objects, strict=True):
    if entry:
      tr.update(entry=dict(entry, trackId=k))
      row['measurements'].append(tr['entry'])
  return row


class PriorityTest(unittest.TestCase):
  def setUp(self):
    self.fusion = Fusion()
    self.b = box(4, right=True)

  def measure(self, i, wide, road):
    primary = camera(i, [(self.b, 5, wide)])
    other = camera(i, [(self.b, 7, road)])
    return self.fusion.merge(primary, other, lambda b: b)

  def test_first_qualified_camera_owns_only_while_fresh(self):
    self.assertEqual(self.measure(1, None, None)['measurements'], [])
    row = self.measure(2, None, contact(distance=14.))
    self.assertEqual(row['road_ids'], [5])
    # Never latch the first distance and never add the two measurements.
    row = self.measure(3, contact(distance=10.), contact(distance=13., clipped=True))
    self.assertEqual(row['measurements'], [contact(5, distance=13., clipped=True)])
    self.assertEqual(row['road_ids'], [5])
    self.assertEqual(row['boxes'], 1)
    self.assertEqual(self.measure(4, contact(), None)['measurements'], [contact(5)])
    row = self.measure(5, contact(), contact(distance=9.))
    self.assertNotIn('road_ids', row)
    self.assertEqual(row['measurements'], [contact(5)])

  def test_handoff_does_not_create_a_second_notification(self):
    from .feedback import Feedback
    feedback = Feedback()
    ids = []
    for i in range(1, 4):
      w = camera(i, [] if i == 1 else [(self.b, 4, contact(distance=10.))])
      r = camera(i, [] if i == 3 else [(self.b, 5, contact(distance=12.))])
      row = self.fusion.merge(w, r, lambda x: x)
      value = observation(sample(i), row, SESSION)
      feedback.detection(value, i*.05)
      ids.append(value['entries'][0]['trackId'])
      self.assertEqual(value['camera'], 'wide' if i == 3 else 'dual')
    self.assertEqual(len(set(ids)), 1)
    self.assertEqual(len(feedback.events), 1)

  def test_tie_wide_first_reset_and_invalid_secondary(self):
    for w, r in ((contact(), contact(distance=9.)), (contact(), None), (contact(), contact(distance=9.))):
      self.assertEqual(self.measure(1, w, r)['measurements'], [contact(5)])
    self.fusion.clear()
    self.assertEqual(self.measure(1, None, contact())['road_ids'], [5])
    for change in (dict(distance=2.), dict(closing=30.), dict(distance=float('nan'))):
      row = self.measure(2, contact(), contact(**change))
      self.assertEqual(row['measurements'], [contact(5)])
      self.assertNotIn('road_ids', row)
    self.fusion.clear()
    self.assertNotIn('road_ids', self.measure(1, contact(), contact(distance=9.)))

  def test_opposite_first_cameras_for_two_vehicles(self):
    a, b = self.b, box(4)
    for i in (1, 2):
      w = camera(i, [(a, 1, contact(distance=10.)), (b, 2, contact(distance=9.) if i == 2 else None)])
      r = camera(i, [(b, 1, contact(distance=14.)), (a, 2, contact(distance=8.) if i == 2 else None)])
      w['tracks'][1]['side'] = r['tracks'][0]['side'] = 'left'
      out = self.fusion.merge(w, r, lambda x: x)
      self.assertEqual(out['road_ids'], [2])
      self.assertEqual(out['measurements'], [contact(1, distance=10.), contact(2, distance=14.)])

  def test_unconfirmed_and_ungranted_tracks_never_add_contacts(self):
    for state, grant in (('approach', True), ('entering', True), ('confirmed', False)):
      r = camera(1, [(self.b, 5, contact())])
      r['tracks'][0]['state'] = state
      r['pair_entry'] = grant
      self.assertFalse(self.fusion.merge(camera(1, []), r, lambda x: x)['measurements'])

  def test_ambiguous_overlap_cannot_replace_a_wide_contact(self):
    wider = replace(self.b, x1=self.b.x1-.045)
    second = replace(self.b, x2=self.b.x2+.06)
    r = camera(4, [(self.b, 1, contact(distance=8.))])
    w = camera(4, [(wider, 4, contact(distance=11.)), (second, 6, contact(distance=12.))])
    w['tracks'][1]['range_estimate'] += 3.
    out = self.fusion.merge(w, r, lambda b: b)
    self.assertEqual(out['measurements'], w['measurements'])
    self.assertNotIn('road_ids', out)

  def test_grant_requires_fresh_driving_state(self):
    s = sample(5)
    data = dict(cameras=dict(wide=image(), road=image()), dual_camera=True, n16_ready=True,
                preview_only=False, pair_entry=True)
    for change, motion, ego in (({}, CAR, True), ({'preview_only': True}, CAR, False), ({'n16_ready': False}, CAR, False),
                                ({}, replace(CAR, healthy=False), False), ({}, replace(CAR, override=True), False),
                                ({}, replace(CAR, active=False), False), ({}, replace(CAR, gear='reverse'), False)):
      worker = DualCamera(None, None, clock=lambda: s.arrival+.005)
      worker.pool = NS(submit=lambda *_: Future())
      r = replace(s, camera='road', motion=motion, ego_change=ego)
      with patch.object(worker.reader, 'sample', return_value=r), patch('tools.n16_cutin.dual.projection', return_value=lambda x: x):
        job = worker.begin(dict(data, **change), s.arrival, s)
      self.assertFalse(job.pair_entry)

  def test_first_wide_sent_once_even_if_road_late(self):
    s = sample(5)
    f = Future()
    job = Job(f, 1., None, None, 1., True)
    d = DualCamera(None, None, clock=lambda: 1.04)
    wide = camera(s.frame, [(self.b, 5, contact())])
    with patch('tools.n16_cutin.observe.atomic') as send:
      finish_frame(d, job, s, wide, SESSION, Path('unused'))
    send.assert_called_once()
    self.assertEqual(json.loads(send.call_args.args[1])['camera'], 'wide')
    self.assertEqual(d.reason, 'road_unavailable')

  def test_late_road_after_previous_contact_reverts_to_current_wide(self):
    s = sample(5)
    d = DualCamera(None, None, clock=lambda: 1.04)
    d.fusion.first = {('road', 1): 1}
    job = Job(Future(), 1., None, None, 1., True)
    wide = camera(s.frame, [(self.b, 5, contact())])
    self.assertIs(finish_frame(d, job, s, wide, SESSION), wide)
    self.assertFalse(d.has_road_contact)


class ProvenanceTest(unittest.TestCase):
  def test_pair_requires_issuance_and_is_single_use_in_both_orders(self):
    for delta in (-8_000_000, 0, 8_000_000):
      for primary in (False, True):
        r = Receipt(SESSION, lambda: NS0+50_000_000)
        both = pair(r=NS0+delta)
        single = dict(pair(), source_ns=NS0, camera='wide')
        r.issue(20, NS0)
        with self.assertRaises(ValueError):
          r.accept(both)
        r.issue_pair(image(), image(ns=NS0+delta))
        first, late = (single, both) if primary else (both, single)
        got = r.accept(first)
        self.assertEqual(got['expires_ns'], first['source_ns']+AGE_NS)
        for p in (first, late):
          with self.assertRaises(ValueError):
            r.accept(p)

  def test_invalid_or_expired_pair_rejected(self):
    now = [NS0+50_000_000]
    r = Receipt(SESSION, lambda: now[0])
    r.issue(20, NS0)
    for other in (image(21), image(ns=NS0+8_000_001), image(ns=NS0-8_000_001)):
      r.issue_pair(image(), other)
    self.assertEqual(r.pairs, {})
    r.issue_pair(image(), image(ns=NS0+2_000_000))
    for change in (dict(road_ns=NS0), dict(road_ids=[]), dict(road_ids=[2]), dict(road_ids=[True]),
                   dict(road_ids=[1, 1]), dict(frame=21), dict(session='old'), dict(preview_only=True),
                   dict(source_ns=NS0+2_000_000), dict(camera='road'), dict(model='invalid')):
      with self.assertRaises(ValueError):
        r.accept(dict(pair(), **change))
    now[0] = NS0+AGE_NS
    with self.assertRaises(ValueError):
      r.accept(pair())

  def test_newer_capture_must_align_and_oldest_must_be_after_override(self):
    r = Receipt(SESSION, lambda: NS0+50_000_000)
    r.issue(20, NS0)
    r.issue_pair(image(), image(ns=NS0+2_000_000))
    p = r.accept(pair())
    self.assertEqual(p['schema'], PAIR_SCHEMA)
    c = Consumer()
    def step(model=NS0+5_000_000, motion=CAR, now=NS0+50_000_000, native=0.):
      return c.step(native, motion, p, model, now, .05)
    self.assertFalse(step(model=NS0+1_000_000)[1])
    self.assertFalse(step(motion=replace(CAR, active=False))[1])
    self.assertFalse(step(motion=replace(CAR, healthy=False))[1])
    self.assertFalse(step(motion=replace(CAR, follow=None))[1])
    self.assertEqual(step(), (-.025, True))
    self.assertEqual(step(native=-1.2), (-1.2, False))
    self.assertFalse(step(now=NS0+AGE_NS)[1])
    c = Consumer()
    self.assertFalse(step(motion=replace(CAR, override=True), now=NS0+1_000_000, model=NS0)[1])
    self.assertFalse(step()[1])

  def test_selected_strength_is_applied_once_even_for_two_contacts(self):
    for strength, rate in ((-1, .4), (0, .5), (1, .6)):
      for clipped in (True, False):
        c = Consumer()
        c.strength = strength
        packet = dict(pair(), schema=PAIR_SCHEMA, entries=[contact(1, clipped=clipped), contact(2, clipped=clipped)])
        for i in range(26):
          stamp = NS0 + i*50_000_000
          packet.update(source_ns=stamp, wide_ns=stamp, road_ns=stamp+1_000_000)
          actual, used = c.step(0., CAR, packet, stamp+5_000_000, stamp+40_000_000, .05)
          self.assertTrue(used)
          self.assertAlmostEqual(actual, -rate * min(.5 if clipped else 1., (i+1)*.05))

  def test_peer_arming_and_actual_snapshot_boundaries(self):
    with tempfile.TemporaryDirectory() as td:
      root = Path(td)
      key = b'k'*32
      (root/'dual-camera').write_bytes(b'1')
      enabled = root/'enabled'
      stopped = False
      relay = Relay(key, lambda: NS0+n*50_000_000+40_000_000, root/'out', enabled, lambda: stopped)
      n = 0
      def send(peer=True, preview=False, ready=True, budget=256*1024, road=True):
        nonlocal n
        n += 1
        # A readiness loss retires the old captures. Supply a new pair on each tick.
        cams = {k: dict(image(ns=NS0+n*50_000_000), jpeg='A'*4000) for k in ('wide','road')}
        if not road:
          del cams['road']
        relay.publish(dict(sent=1.03+n*.05, cameras=cams, preview_only=preview, n16_ready=ready, dual_camera=True), {}, {})
        data = dumps(dict(request_id=str(n).zfill(32), session=relay.session, dual_capable=True, pair_entry=peer))
        with patch('tools.n16_cutin.comma.MAX_SNAPSHOT', budget):
          return json.loads(relay.exchange(data, mac(key, data))[0])['snapshot']
      self.assertFalse(send().get('pair_entry'))
      enabled.write_bytes(b'1')
      stopped = True
      self.assertFalse(send().get('pair_entry'))
      stopped = False
      for args in (dict(peer=False), dict(ready=False), dict(preview=True), dict(budget=6500), dict(road=False)):
        snapshot = send(**args)
        if args.get('ready') is False:
          self.assertIsNone(snapshot)
        else:
          self.assertFalse(snapshot.get('pair_entry'))
        self.assertEqual(relay.receipt.pairs, {})
      self.assertTrue(send()['pair_entry'])
      stamp = NS0+n*50_000_000
      self.assertEqual(relay.receipt.pairs, {stamp: stamp})
      relay.dual_camera = False
      self.assertFalse(send().get('pair_entry'))
      self.assertEqual(relay.receipt.pairs, {})

class SignedPlannerTest(unittest.TestCase):
  def test_all_supported_models_keep_identity_through_both_camera_paths(self):
    for model in MODEL_NAMES:
      for dual in (False, True):
        with self.subTest(model=MODEL_NAMES[model], dual=dual):
          rows = self.run_sequence(1, 0, dual, model=model)
          first = next(row for row in rows if row[2])
          self.assertEqual(first, (7, 'dual', True, -.025) if dual else (8, 'wide', True, -.025))

  def run_sequence(self, wide_delay, road_delay, grant=True, *, right=True, model=N16):
    with tempfile.TemporaryDirectory() as td:
      paths = Path(td)
      enabled, target = paths/'enabled', paths/'input'
      enabled.write_bytes(b'1')
      option = paths/'dual-camera'
      option.write_bytes(b'1' if grant else b'0')
      key = bytes(range(32))
      now = [10**10]
      relay = Relay(key, lambda: now[0], target, enabled, lambda: False)
      rx = Receiver(key, root=paths, clock=lambda: now[0]*1e-9)

      def exchange(body):
        raw, signature = relay.exchange(body, mac(key, body))
        response = NS(status=200, read=lambda _: raw, getheader=lambda _: signature)
        rx.connection = NS(getresponse=lambda: response, close=lambda: None)

      rx.post = exchange
      now[0] -= 50_000_000
      relay.publish(dict(sent=9.94, cameras={}, n16_ready=True, driving_model=model, preview_only=False), {}, {})
      self.assertEqual(rx.exchange()['driving_model'], model)
      pipeline, consumer = Pipeline(), Consumer(target, enabled)
      worker = DualCamera(None, None, clock=lambda: s.arrival+.005)
      rows = []
      # Replay paired frames every 50 ms. The fixture's geometry was
      # defined at 100 ms intervals, so interpolate the motion at 20 Hz.
      worker.session = relay.session
      for i in range(15):
        base = sample(i/2)
        s = replace(base, frame=200+i, source_ns=int(base.source_ns), model_ns=int(base.model_ns))
        now[0] = s.source_ns+40_000_000
        wide, road = image(s.frame, s.source_ns), image(s.frame, s.source_ns-1_000_000)
        relay.publish(dict(sent=s.sent, cameras=dict(wide=wide, road=road), n16_ready=True, driving_model=model,
                           preview_only=False, dual_camera=grant), {}, {})
        rx.exchange()
        data = json.loads((paths/'input.packet').read_bytes()[8:])
        wide_boxes = [box((i-wide_delay)/2, right)] if i >= wide_delay else []
        with patch('tools.n16_cutin.pipeline.decode_jpeg', return_value=b''):
          primary = pipeline.infer(s, lambda _: wide_boxes, clock=lambda: s.arrival+.003)
        task = Future()
        task.set_result([box((i-road_delay)/2, right)] if i >= road_delay else [])
        r = replace(s, camera='road', source_ns=road['capture_ns'])
        if grant:
          worker.pool = NS(submit=lambda *_: task)
        # Use one image coordinate system for the fixture. The real registration
        # and camera calibration are checked separately in test_dual.
        with patch.object(worker.reader, 'sample', return_value=r), patch('tools.n16_cutin.dual.projection', return_value=lambda x: x):
          job = worker.begin(data, s.arrival, s)
        self.assertEqual(bool(job and job.pair_entry), grant and s.motion.active)
        out = paths/'outbound.json'
        self.assertEqual(data['cutin_link']['model'], model)
        merged = finish_frame(worker, job, s, primary, relay.session, out, model=data['cutin_link']['model'])
        self.assertEqual(observation(s, merged, relay.session, model), json.loads(out.read_bytes()))
        rx.sent_result = None  # File mtime resolution varies in the on-device test filesystem.
        ack = rx.exchange(want_snapshot=False)
        self.assertTrue(ack['receipt']['accepted'])
        packet = consumer.read(now[0])
        self.assertEqual(packet['model'], model)
        value, applied = consumer.step(0., s.motion, packet, s.model_ns, now[0], .05)
        self.assertLessEqual(len(packet['entries']), 1)
        rows.append((i, packet['camera'], applied, value))
        if packet['camera'] == 'dual':
          option.write_bytes(b'0')
          with self.assertRaises(ValueError):
            consumer.read(now[0])
          option.write_bytes(b'1')
      return rows

  def test_road_first_wide_first_tie_and_disabled(self):
    for right in (False, True):
      for wd, rd, grant, expected, start in ((1, 0, True, 'dual', 7), (0, 1, True, 'wide', 7),
                                             (0, 0, True, 'wide', 7), (1, 0, False, 'wide', 8),
                                             (20, 0, True, 'dual', 7), (0, 20, True, 'wide', 7)):
        with self.subTest(right=right, wide_delay=wd, road_delay=rd, grant=grant):
          rows = self.run_sequence(wd, rd, grant, right=right)
          self.assertEqual(next(i for i, _, applied, _ in rows if applied), start)
          self.assertEqual(rows[start][1:], (expected, True, -.025))
          self.assertEqual(rows[start+1][1:], (expected, True, -.05))
          self.assertTrue(all(v >= -.5 for _, _, _, v in rows))
