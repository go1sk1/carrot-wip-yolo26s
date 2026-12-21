"""Synthetic and authenticated loopback. Never creates a vehicle publisher."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from . import drive_recording, test_cutin as fixtures
from .consumer import Consumer
from .feedback import Feedback
from .observe import Status, finish_frame, observation
from .pipeline import Pipeline
from .radar import RadarFusion, RadarRelay, _decode, encode_scan
from .snapshot import Input
from .wire import N16, Receipt, decode_snapshot, encode_snapshot


def point(key=37, d=12., y=1.5, v=-3., vy=-1., source='frontRadar', measured=True):
  return NS(trackId=key, dRel=d, yRel=y, vRel=v, yvRel=vy, radarSource=source, measured=measured)


def radar(*points, bad=False):
  return NS(points=points, errors=NS(to_dict=lambda: {'canError': bad}))


class RadarTest(unittest.TestCase):
  def setUp(self):
    self.fx = fixtures.EgoPathTest()
    self.fx.reader = Input(None, 'wide')
    self.model = Pipeline()
    self.fusion = RadarFusion()

  def camera(self, i, *, side=1, key=37, outward=False, extra=False, closing=3.8, dx=-.8, **kwargs):
    s, box = self.fx.scene(i, side=side, **kwargs)
    events, data = self.fx.inputs
    data['driving_model'] = N16
    events.get('carState')['leftBlindspot'] = side == -1
    events.get('carState')['rightBlindspot'] = side == 1
    x, y = events.get('modelV2')['current_lead'][:2]
    if outward:
      y = side*(1.05 + .06*(i-10))
    vy = (-1.2 if outward else 1.2)*side
    scans = []
    for delta in (.125, .075, .025):
      p = point(key, x-1.52+dx+closing*delta, -y-vy*delta, -closing, vy)
      other = [NS(**{**vars(p), 'trackId': 39})] if extra else []
      scans.append(encode_scan(s.source_ns-round(delta*1e9), radar(p, *other)))
    data['front_radar_v1'] = dict(at=s.source_ns, state='ok', scan_ns=s.source_ns-25_000_000, scans=scans)
    original = self.model.evaluate(s, [box], s.arrival+.002)
    return s, original, data, events, self.fx.session

  def series(self, **kw):
    self.setUp()
    for i in range(1, 13):
      args = self.camera(i, **kw)
      row = self.fusion.apply(*args)
    return args, row

  def test_filter_only_measured_forward_no_scc_or_corner_or_truncation(self):
    scan = radar(point(), point(0, source='scc'), point(43, source='corner235'), point(47, measured=False))
    self.assertEqual(list(_decode(encode_scan(10, scan))[1]), [37])
    for invalid in (radar(point(), point()), radar(point(), bad=True), radar(point(v=float('nan'))),
                    radar(*[point(i) for i in range(33)])):
      with self.assertRaises(ValueError):
        encode_scan(10, invalid)

  def test_relay_selects_pre_capture_in_both_wire_formats_and_drops_invalid(self):
    r = RadarRelay()
    r.session, r.vehicle = 'test', 'KIA_K5_DL3_24'
    class SM(dict):
      alive = valid = updated = {'liveTracks': True}
    sm = SM(liveTracks=radar(point()))
    for i in range(6):
      sm.logMonoTime = {'liveTracks': 1_000_000_000+i*50_000_000}
      r.update(sm, None, 'test')
    for binary in (False, True):
      snap = dict(front_radar_v1=r.packet(1_210_000_000), events={'carState': b'fixture'})
      decoded = decode_snapshot(encode_snapshot({'snapshot': snap}, binary))['snapshot']
      self.assertEqual([_decode(b)[0] for b in decoded['front_radar_v1']['scans']], [1100000000,1150000000,1200000000])
    self.assertEqual(r.packet(1_400_000_000)['state'], 'stale')
    sm.valid = {'liveTracks': False}
    r.update(sm, None, 'test')
    self.assertFalse(r.scans)

  def test_inward_refines_actual_gap_and_never_stacks_with_native(self):
    for side in (-1, 1):
      (s, original, data, events, session), refined = self.series(side=side)
      optical, = original['measurements']
      contact, = refined['measurements']
      self.assertEqual(refined['radar']['matches'][0]['decision'], 'refined')
      self.assertLess(contact['distance'], optical['distance'])
      self.assertGreater(contact['closingSpeed'], optical['closingSpeed'])
      self.assertEqual(contact['trackId'], optical['trackId'])
      now = s.source_ns + 90_000_000
      # Set the unmodified camera gap just outside the normal following threshold.
      t = (optical['distance']-.25+(15.-optical['closingSpeed'])**2/5.-31.)/15.
      car = replace(s.motion, comfort_brake=4.5, follow=t)
      for row, native, override, expected in [(original, 0., False, 0.), (refined, 0., False, -.025),
                                               (refined, -.9, False, -.9), (refined, 0., True, 0.)]:
        receipt = Receipt(session, lambda: now)
        receipt.issue(s.frame, s.source_ns)
        receipt.issue_radar(data['cameras']['wide'], data['front_radar_v1'])
        packet = receipt.accept(observation(s, row, session))
        value, applied = Consumer().step(native, replace(car, override=override), packet, s.model_ns, now, .05)
        self.assertAlmostEqual(value, expected)
        self.assertEqual(applied, expected < native)

  def test_outward_removes_only_auxiliary_request_and_explains_it(self):
    (s, original, data, _, session), row = self.series(outward=True)
    self.assertTrue(original['measurements'])
    self.assertEqual(row['measurements'], [])
    self.assertEqual(row['radar']['matches'][0]['decision'], 'moving_out')
    now = s.source_ns+90_000_000
    receipt = Receipt(session, lambda: now)
    receipt.issue(s.frame, s.source_ns)
    receipt.issue_radar(data['cameras']['wide'], data['front_radar_v1'])
    p = receipt.accept(observation(s, row, session))
    c = Consumer()
    self.assertEqual(c.step(.1, s.motion, p, s.model_ns, now, .05), (.1, False))
    self.assertEqual(c.value['reason'], 'radar_moving_out')

  def test_missing_point_ambiguity_disagreement_and_switched_id_fall_back(self):
    for kw, why in (({'extra': True}, 'ambiguous'), ({'closing': -1.}, 'speed_disagreement'), ({'dx': 10.}, 'no_match')):
      args, row = self.series(**kw)
      self.assertEqual(row['measurements'], args[1]['measurements'])
      self.assertEqual(row['radar']['matches'][0]['decision'], why)
    args = self.camera(13, key=42)
    row = self.fusion.apply(*args)
    self.assertEqual(row['radar']['matches'][0]['decision'], 'new_match')
    self.assertEqual(row['measurements'], args[1]['measurements'])

  def test_preview_replay_future_wrong_session_bad_calibration_and_stale_have_no_authority(self):
    for kind in ('none','preview','repeat','future','session','stamp','bad','bad_height','stale'):
      (s, original, data, events, session), _ = self.series()
      raw = data['front_radar_v1']
      if kind == 'none':
        data.pop('front_radar_v1')
      elif kind == 'preview':
        data['preview_only'] = True
      elif kind == 'repeat':
        raw['scans'][0] = raw['scans'][1]
      elif kind == 'future':
        raw['scans'][-1] = encode_scan(s.source_ns+1, radar(point()))
      elif kind == 'session':
        session = 'b'*32
      elif kind == 'stamp':
        raw['at'] -= 1
      elif kind == 'bad':
        raw['scans'][0] = '!!!'
      elif kind == 'bad_height':
        events.get = (lambda get: lambda name, *a: dict(get(name), height=[]) if name=='liveCalibration' else get(name))(
          events.get)
      else:
        raw['scans'] = [encode_scan(s.source_ns-i*50000000, radar(point())) for i in (4,3,2)]
      row = self.fusion.apply(s, original, data, events, session)
      self.assertIn(row['radar']['state'], ('invalid','unavailable','stale'))
      self.assertEqual(row['measurements'], original['measurements'])
      self.assertFalse(self.fusion.links)

  def test_no_visual_confirmation_no_authority_and_one_to_one(self):
    self.series()
    s, original, data, events, session = self.camera(13)
    other = dict(original['tracks'][0], id=987, entry=None)
    row = self.fusion.apply(s, dict(original, tracks=[*original['tracks'], other]), data, events, session)
    self.assertEqual(row['measurements'], original['measurements'])
    self.assertEqual([r['decision'] for r in row['radar']['matches']], ['ambiguous']*2)
    for i in (14,15):
      s, original, data, events, session = self.camera(i)
      row = self.fusion.apply(s, dict(original, measurements=[]), data, events, session)
      self.assertFalse(row['measurements'])

  def test_final_camera_pair_and_original_expiry_survive_refinement(self):
    self.series()
    s, original, data, events, session = self.camera(13)
    tid = original['measurements'][0]['trackId']
    road_ns = s.source_ns - 2_000_000
    pair = dict(original, road_ids=[tid], road_ns=road_ns)
    job = NS(pair_entry=True, future=NS(done=lambda: True))
    dual = NS(finish=lambda *_: pair)
    with tempfile.TemporaryDirectory() as folder:
      target = Path(folder)/'out'
      merged = finish_frame(dual, job, s, original, session, target, radar=self.fusion, events=events)
      wire = json.loads(target.read_bytes())
    self.assertEqual(wire['entries'], merged['measurements'])
    self.assertNotEqual(wire['entries'], original['measurements'])
    self.assertEqual(wire['source_ns'], road_ns)
    self.assertNotIn('radar', wire)
    receipt = Receipt(session, lambda: s.source_ns+85_000_000)
    receipt.issue(s.frame, s.source_ns)
    receipt.issue_radar(data['cameras']['wide'], data['front_radar_v1'])
    receipt.issue_pair(dict(frame=s.frame, capture_ns=s.source_ns), dict(frame=s.frame, capture_ns=road_ns))
    self.assertEqual(receipt.accept(wire)['road_ids'], [tid])
    with self.assertRaises(ValueError):
      receipt.accept(wire)

  def test_authentication_and_expiry_through_real_relay_receiver_and_consumer(self):
    from .comma import Relay
    from .transport import Receiver
    from .wire import mac
    key = bytes(range(32))
    now = [9_950_000_000]
    with tempfile.TemporaryDirectory() as folder:
      root = Path(folder)
      enabled, target = root/'enabled', root/'input'
      enabled.write_bytes(b'1')
      relay = Relay(key, lambda: now[0], target, enabled, lambda: False)
      rx = Receiver(key, root=root, clock=lambda: now[0]*1e-9)

      def exchange(body):
        value, signature = relay.exchange(body, mac(key, body))
        response = NS(status=200, read=lambda _: value, getheader=lambda _: signature)
        rx.connection = NS(getresponse=lambda: response, close=lambda: None)

      rx.post = exchange
      relay.publish(dict(sent=9.94, cameras={}, n16_ready=True, driving_model=N16, preview_only=False), {}, {})
      rx.exchange()
      for i in range(1, 13):
        s, optical, data, events, _ = self.camera(i)
        now[0] = s.source_ns+55_000_000
        relay.publish(dict(data, dual_camera=False), {}, {})
        rx.exchange()
        events.raw = json.loads((root/'input.packet').read_bytes()[8:])
        self.assertEqual(events.raw['front_radar_v1'], data['front_radar_v1'])
        result = finish_frame(NS(finish=lambda job, row: row), None, s, optical, relay.session,
                              root/'outbound.json', radar=self.fusion, events=events)
        rx.sent_result = None
        self.assertTrue(rx.exchange(want_snapshot=False)['receipt']['accepted'])
      consumer = Consumer(target, enabled)
      packet = consumer.read(now[0])
      self.assertEqual(packet['entries'], result['measurements'])
      self.assertEqual(packet['camera_entries'], optical['measurements'])
      self.assertNotEqual(packet['entries'], packet['camera_entries'])
      camera, = packet['camera_entries']
      follow = (camera['distance']-.25+(15.-camera['closingSpeed'])**2/5.-31.)/15.
      motion = replace(s.motion, comfort_brake=4.5, follow=follow)
      for age, expected in ((90, -.025), (175, 0.), (199, 0.)):
        output, used = Consumer().step(0., motion, packet, s.model_ns, s.source_ns+age*1_000_000, .05)
        self.assertAlmostEqual(output, expected)
        self.assertEqual(used, expected < 0.)
      with self.assertRaises(ValueError):
        consumer.read(s.source_ns+200_000_000)

  def test_reject_untracked_competitor_and_disagreeing_outbound_velocity(self):
    self.series()
    s, base, data, events, session = self.camera(13)
    box = base['tracks'][0]['box']
    row = self.fusion.apply(s, dict(base, detections=[dict(box=box), dict(box=[0., .3, 1., .6])]), data, events, session)
    self.assertEqual(row['radar']['matches'][0]['decision'], 'ambiguous')
    self.assertEqual(row['measurements'], base['measurements'])
    args, row = self.series(outward=True, closing=-1.)
    self.assertEqual(row['radar']['matches'][0]['decision'], 'speed_disagreement')
    self.assertEqual(row['measurements'], args[1]['measurements'])

  def test_radar_wire_cannot_add_ids_enlarge_corrections_or_extend_expiry(self):
    (s, original, data, _, session), row = self.series()
    wire = observation(s, row, session)
    for field, v in [('radar_ns', s.source_ns+1), ('radar_ns', s.source_ns-90_000_000), ('camera_entries', []),
                     ('entries', [dict(wire['entries'][0], trackId=777)]),
                     ('entries', [dict(wire['entries'][0], closingSpeed=12.)])]:
      rx = Receipt(session, lambda: s.source_ns+80_000_000)
      rx.issue(s.frame, s.source_ns)
      with self.assertRaises(ValueError):
        rx.accept(wire)
      rx.issue_radar(data['cameras']['wide'], data['front_radar_v1'])
      with self.assertRaises(ValueError):
        rx.accept(dict(wire, **{field: v}))

  def test_diagnostics_unit_preserves_pinned_collector_and_requires_idle_for_restart(self):
    from . import bootstrap
    import hashlib
    import os
    import shlex
    from unittest.mock import Mock
    with tempfile.TemporaryDirectory() as td:
      root = Path(td)
      path = root/'tools/sidevision/diagnostics.py'
      path.parent.mkdir(parents=True)
      path.write_text('test')
      original = 'ExecStart=/usr/bin/python3 -B -m tools.sidevision.diagnostics --root /run/carrot-data/sidevision-learning/diagnostics'
      self.assertEqual(bootstrap.radar_journal_unit(original, root), original)
      digest = Mock()
      digest.hexdigest.return_value = '81b785cdba8028beb972d0d11b9f7f6af1257df46a5cba18e5a0846495365fbd'
      with patch.object(hashlib, 'sha256', return_value=digest):
        args = shlex.split(bootstrap.radar_journal_unit(original, root))
      self.assertEqual(args[-2], '-c')
      compile(args[-1], '<collector>', 'exec')
      self.assertIn('n16-cutin-recording.service', args[-1])
      self.assertEqual(path.read_text(), 'test')
      boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
      with patch.object(bootstrap, 'DATA', root), patch.object(bootstrap.time, 'monotonic', return_value=5.), patch.object(
        bootstrap, 'run', return_value=str(os.getpid())) as control:
        for parked, state in [(False, 'waiting'), (True, 'recording'), (True, 'saving'), (True, 'waiting')]:
          (root/'link.json').write_text(json.dumps(dict(parked=parked, connected=True, updated=4.9)))
          (root/'recording.json').write_text(json.dumps(dict(state=state, boot_id=boot)))
          bootstrap.refresh_radar_logging(root, root, root)
          self.assertEqual(control.call_count, 2 if parked and state == 'waiting' else 0)
        self.assertIn('try-restart', control.call_args.args)

  def test_recording_contains_diagnostics_when_saved_in_park(self):
    from .test_recording import link
    import gzip
    (s, _, _, _, session), row = self.series()
    status = Status('wide', Path('engine'))
    with patch('tools.n16_cutin.observe.time.monotonic', return_value=10.):
      status.note_radar(session, N16, row)
    info = dict(status.info, current=dict(row, driving_model=N16), updated=10., state='observing')
    meta = dict(peer_ns=s.source_ns+90_000_000, driving_model=N16, control_enabled=True, strength=0)
    with tempfile.TemporaryDirectory() as td, patch('builtins.print') as logged:
      root = Path(td)
      (root/'video.json').write_text(json.dumps(dict(session=session)))
      rec = drive_recording.Recorder(root/'driving', root)
      rec.tick(link(**meta), info, 10.01)
      saved = rec.finalize(rec.tick(link('park', **meta), info, 10.02))
      sample = json.loads(gzip.decompress((rec.root/saved['file']).read_bytes()))
      self.assertEqual(sample['radar']['recent'][0]['matches'][0]['radar_id'], 37)
      self.assertIsNone(sample['radar']['recent'][0]['plan'])
      self.assertEqual(sample['detection']['radar']['matches'][0]['decision'], 'refined')
      self.assertEqual(json.loads(logged.call_args.args[0])['event'], 'yolo_radar')

  def test_diagnostics_bind_frame_time_and_session_not_just_nearest_plan(self):
    (s, original, _, _, session), row = self.series()
    status = Status('wide', Path('engine'))
    with patch('tools.n16_cutin.observe.time.monotonic', return_value=10.):
      status.note_radar(session, N16, row)
    feedback = Feedback()
    feedback.reset(session)
    app = dict(frameId=s.frame, sampled_ns=s.source_ns+90000000, supported=True, age_ms=3., applied=True,
               long_active=True, beforeAcceleration=.11, afterAcceleration=-.025, commanded_acceleration=-.02,
               reason='confirmed_cutin', controller_confirmed=True)
    link = dict(peer_ns=s.source_ns+95000000, session=session, driving_model=N16)
    feedback.observe(dict(app, sourceTimestampNs=s.source_ns-1), 10.)
    link['feedback'] = feedback.status()
    snap = drive_recording.radar_snapshot(status.info, link, 10.01)
    self.assertIsNone(snap['radar']['recent'][0]['plan'])
    feedback.observe(dict(app, sourceTimestampNs=s.source_ns), 10.01)
    link['feedback'] = feedback.status()
    snap = drive_recording.radar_snapshot(status.info, link, 10.02)
    self.assertEqual(snap['radar']['recent'][0]['plan']['command'], -.02)
    self.assertEqual(drive_recording.radar_snapshot(status.info, dict(link, session='other'), 10.02), {})
    journal = drive_recording.RadarJournal()
    with patch('builtins.print') as logger:
      for i in range(3):
        journal.emit(dict(snap, control_enabled=True, strength=0), 10.+i*.5, 'test')
      logger.assert_called_once()
      record = json.loads(logger.call_args.args[0])
    self.assertEqual(record['event'], 'yolo_radar')
    self.assertEqual(record['contacts'][0]['matches'][0]['radar_id'], 37)

  def test_viewer_and_report_separate_scan_match_correction_and_planner_use(self):
    from . import viewer
    from .viewer_bridge import Bridge, radar_status
    (s, _, _, _, session), result = self.series()
    status = Status('wide', Path('engine'))
    link = dict(connected=True, updated=10., session=session, driving_model=N16, peer_ns=s.source_ns+95_000_000)
    with patch('time.monotonic', return_value=10.):
      status.note_radar(session, N16, result)
      history = status.info['radar_history']
      self.assertEqual(radar_status(status.info, link)['stage'], 'corrected')
      self.assertEqual(radar_status(status.info, link)['corrections'], 1)
      for reason, stage in [('no_match','receiving'), ('new_match','receiving'), ('ambiguous','receiving'),
                            ('matched','matched'), ('agrees','matched'), ('refined','corrected')]:
        history['sample']['matches'][0]['decision'] = reason
        self.assertEqual(radar_status(status.info, link)['stage'], stage)
      missed = [dict(decision='no_match')]*3
      full = dict(result, radar=dict(result['radar'], matches=[*missed, dict(decision='refined')]))
      with patch.dict(history['sample'], matches=missed):
        self.assertEqual(radar_status(dict(status.info, current=full), link)['stage'], 'corrected')
        self.assertEqual(radar_status(dict(status.info, current=dict(full, frame=s.frame+1)), link)['stage'], 'receiving')
      for change in [dict(session='other'), dict(driving_model='other'), dict(connected=False), dict(parked=True),
                     dict(updated=9.6)]:
        self.assertFalse(radar_status(status.info, dict(link, **change)))
      for state in ('stale', 'invalid', 'unsupported_vehicle', 'unavailable', 'warming'):
        history['state'] = state
        self.assertEqual(radar_status(status.info, link)['stage'], 'waiting')
      history['state'] = 'ok'
      plan = dict(frame=s.frame, source_ns=s.source_ns, reason='radar_gap_brake', applied=True, controller_confirmed=False)
      for change in [dict(frame=s.frame+1), dict(source_ns=s.source_ns-1), dict(reason='confirmed_cutin'),
                     dict(reason='expired_at_apply'), dict(reason='radar_unknown')]:
        link['feedback'] = dict(session=session, plans=[dict(plan, **change)])
        self.assertNotIn('recent_plan', radar_status(status.info, link))
      link['feedback'] = dict(session='other', plans=[plan])
      self.assertNotIn('recent_plan', radar_status(status.info, link))
      link['feedback']['session'] = session
      data = {'link.json': link, 'status.json': dict(status.info, updated=10.)}
      with patch.object(viewer, 'read', side_effect=data.get):
        screen = viewer.summary()['radar']
      report = Bridge(None, data.get, Path('.')).input_diagnostics()['n16']['radar']
      self.assertEqual(screen, report)
      self.assertEqual(screen['received_frames'], 1)
      self.assertEqual(screen['recent_plan'], dict(frame=s.frame, reason='radar_gap_brake', age_ms=95,
                                                  applied=True, controller_confirmed=False))
      self.assertNotIn('session', json.dumps(report))
      self.assertNotIn('track_id', json.dumps(report))
      plan.update(reason='radar_gap_hold', applied=False)
      self.assertFalse(radar_status(status.info, link)['recent_plan']['applied'])
      link.update(peer_ns=s.source_ns+1_500_000_000)
      self.assertNotIn('recent_plan', radar_status(status.info, link))
      history['updated'] = 9.5
      self.assertEqual(radar_status(status.info, link)['stage'], 'waiting')
      history['updated'] = 10.
      history['sample'] = None
      self.assertFalse(radar_status(status.info, link))
