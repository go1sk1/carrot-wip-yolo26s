"""Connection and actuation regressions with no CAN interface or running car."""

import http.client
import asyncio
import base64
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest  # noqa: TID251  Also runnable in the stock Jetlink Python environment.
from unittest.mock import Mock, patch  # noqa: TID251  Standard-library on-device harness.

from .comma import Relay, serve, native_ready, preview_phase
from .consumer import Consumer
from .longitudinal import Motion
from .transport import Receiver
from .wire import CD210, LOCAL_MODELS, N16, SCARAB, SPRINGBOCK, PARALLAX, SCHEMA, Receipt, dumps, entries, mac, verify
from . import viewer
from .feedback import Feedback
from . import network
from . import bootstrap, observe

KEY = b'x' * 32
SESSION = 'a' * 32


def result(stamp=1_000_000_000):
  return {
    'schema': SCHEMA,
    'model': N16,
    'session': SESSION,
    'available': True,
    'source_ns': stamp,
    'frame': 25,
    'camera': 'wide',
    'entries': [{'trackId': 3, 'distance': 11.0, 'closingSpeed': 2.5, 'clipped': False}],
  }


def packet(stamp=1_000_000_000):
  return dict(result(stamp), received_ns=stamp + 35_000_000, expires_ns=stamp + 200_000_000)


def car(**values):
  data = {'speed': 18.0, 'accel': 0.0, 'native': 0.0, 'follow': 1.2, 'active': True, 'override': False, 'gear': 'drive', 'healthy': True}
  return Motion(**dict(data, **values))


class WireTest(unittest.TestCase):
  def test_diagnostics_revoke_measurements_without_granting_authority(self):
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / 'observation'
      enabled = path.with_name('enabled')
      enabled.write_bytes(b'1')
      now = 1_065_000_000
      relay = Relay(KEY, lambda: now, target=path, control_path=enabled)
      consumer = Consumer(path, enabled)
      def send(i, **fields):
        payload = dict(result(), session=relay.session, **fields)
        body = dumps(dict(request_id=f'{i:032x}', snapshot=False, result=payload))
        return json.loads(relay.exchange(body, mac(KEY, body))[0])['receipt']
      relay.receipt.issue(25, 1_000_000_000)
      self.assertTrue(send(1)['accepted'])
      self.assertTrue(consumer.read(now)['entries'])
      self.assertFalse(send(2, available=False, hold='lane_unavailable')['accepted'])
      self.assertEqual(json.loads(path.read_bytes()), {'hold': 'lane_unavailable', 'checked_ns': now})
      with self.assertRaisesRegex(ValueError, 'lane_unavailable'):
        consumer.read(now)
      with self.assertRaisesRegex(ValueError, 'input_missing'):
        consumer.read(now + 200_000_000)
      path.write_bytes(dumps(packet()))
      with patch('tools.n16_cutin.comma.atomic', side_effect=OSError('no space')):
        self.assertFalse(send(25, available=False, hold='n16_gap')['accepted'])
      self.assertFalse(path.exists())
      self.assertFalse(send(3, available=False, hold='confirmed_cutin')['accepted'])
      self.assertFalse(path.exists())
      self.assertFalse(send(4, available=False, hold='no_hud', preview_only=True)['accepted'])
      self.assertFalse(path.exists())
      path.write_bytes(dumps(dict(packet(), hold='no_hud', checked_ns=now)))
      with self.assertRaises(ValueError):
        consumer.read(now)

  def test_empty_frame_and_unaligned_frame_are_not_adequate_gap(self):
    for tag, expected in [('no_boxes', 'no_boxes'), ('no_track', 'no_track'), ('confirmed_cutin', 'no_crossing'), ([], 'no_crossing')]:
      receipt = Receipt(SESSION, lambda: 1_060_000_000)
      receipt.issue(25, 1_000_000_000)
      p = receipt.accept(dict(result(), entries=[], empty_reason=tag))
      self.assertEqual(p['schema'], SCHEMA)
      c = Consumer()
      self.assertEqual(c.step(0., car(), p, 1_050_000_000, 1_060_000_000, .05), (0., False))
      self.assertEqual(c.value['reason'], expected)
    p = packet()
    c = Consumer()
    self.assertEqual(c.step(0., car(), p, p['source_ns'] - 1, 1_060_000_000, .05), (0., False))
    self.assertEqual(c.value['reason'], 'awaiting_model')
    self.assertTrue(c.step(0., car(), p, p['source_ns'], 1_100_000_000, .05)[1])
    self.assertFalse(c.step(0., car(), p, p['source_ns'], 1_200_000_000, .05)[1])

  def test_observer_reports_empty_stage_separately_from_confirmed_contacts(self):
    s = NS(camera='wide', source_ns=1_000_000_000, frame=25, motion=car(), ego_change=False)
    for boxes, tracks, reason in ((0, [], 'no_boxes'), (1, [], 'no_track'), (1, [{}], 'no_crossing')):
      v = observe.observation(s, dict(measurements=[], boxes=boxes, tracks=tracks), SESSION)
      self.assertEqual(v['empty_reason'], reason)
      self.assertEqual(v['entries'], [])
    s.ego_change = True
    self.assertEqual(observe.observation(s, dict(measurements=[], boxes=1), SESSION)['empty_reason'], 'ego_change')
    self.assertNotIn('empty_reason', observe.observation(s, dict(measurements=result()['entries'], boxes=1), SESSION))

  def test_live_strength_reaches_the_authenticated_camera_packet(self):
    from .snapshot import read_packet

    with tempfile.TemporaryDirectory() as folder:
      root = Path(folder)
      relay = Relay(KEY, lambda: 1_050_000_000, root / 'out', root / 'enabled', lambda: True)
      rx = Receiver(KEY, root=root, clock=lambda: 1.1)

      def exchange(body):
        data, signature = relay.exchange(body, mac(KEY, body))
        response = NS(status=200, read=lambda _: data, getheader=lambda _: signature)
        rx.connection = NS(getresponse=lambda: response, close=lambda: None)

      rx.post = exchange
      expected = rx.exchange()['strength']
      for index, level in enumerate((-1, 0, 1), 1):
        relay.parked = lambda parked=index == 2: parked
        (root / 'settings.json').write_bytes(dumps(dict(id=str(index)*32, strength=level, session=relay.session, expected=expected)))
        expected = level
        cam = dict(frame=index, capture_time=1.0, capture_ns=1_000_000_000, width=384, height=240, jpeg='AA==')
        relay.publish(dict(version=1, sent=1.03, cameras={'wide': cam}, n16_ready=True), {}, {})
        reply = rx.exchange()
        self.assertTrue(reply['settings_ack']['ok'])
        self.assertEqual(reply['control_sample_ns'], 1_050_000_000)
        self.assertTrue(reply['strength_limits'])
        self.assertEqual(reply['strength'], level)
        with patch('tools.n16_cutin.snapshot.time.monotonic', return_value=1.105):
          self.assertEqual(read_packet(root / 'input.packet')[1]['cutin_link']['strength'], level)
        self.assertFalse(reply['control_enabled'])
      for invalid in ({'strength': -1}, {'strength': True, 'expected': 1, 'session': relay.session},
                      {'strength': 2, 'expected': 1, 'session': relay.session},
                      {'strength': 0, 'expected': True, 'session': relay.session},
                      {'strength': 0, 'expected': 0, 'session': relay.session},
                      {'strength': -1, 'expected': 1, 'session': 'x'*32}):
        with self.assertRaises(ValueError):
          relay.configure(dict(id='4'*32, **invalid))
      self.assertEqual((root / 'strength').read_bytes(), b'1')

  def test_strength_applies_on_next_fresh_tick_without_reset_or_arming(self):
    with tempfile.TemporaryDirectory() as folder:
      root = Path(folder)
      control, target = root/'enabled', root/'out'
      control.write_bytes(b'1')
      relay = Relay(KEY, target=target, control_path=control, parked=lambda: False)
      consumer = Consumer(target, control)
      target.write_bytes(dumps(packet()))
      before = target.read_bytes()
      expected = 0
      for index, (level, output) in enumerate(((0, -.025), (1, -.055), (-1, -.075), (0, -.100))):
        if index:
          relay.configure(dict(id=str(index)*32, session=relay.session, expected=expected, strength=level))
        now = 1_040_000_000 + index*50_000_000
        value, applied = consumer.step(0., car(), consumer.read(now), 1_040_000_000, now, .05)
        self.assertTrue(applied and relay.enabled())
        self.assertAlmostEqual(value, output)
        self.assertEqual(consumer.strength, level)
        self.assertEqual(target.read_bytes(), before)
        expected = level
      with self.assertRaises(ValueError):
        consumer.read(1_200_000_000)

  def test_supported_model_change_revokes_old_receipts_even_for_same_camera(self):
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / 'accepted'
      relay = Relay(KEY, lambda: 1_060_000_000, path)
      relay.publish(dict(n16_ready=True, preview_only=False, driving_model=N16), {}, {})
      previous = relay.session
      relay.receipt.issue(25, 1_000_000_000)
      with self.assertRaisesRegex(ValueError, 'model mismatch'):
        relay.receipt.accept(dict(result(), session=previous, model=SPRINGBOCK))
      path.write_bytes(dumps(relay.receipt.accept(dict(result(), session=previous))))
      relay.publish(dict(n16_ready=True, preview_only=False, driving_model=SPRINGBOCK), {}, {})
      self.assertNotEqual(previous, relay.session)
      self.assertFalse(path.exists())
      self.assertFalse(relay.receipt.issued)
      with self.assertRaises(ValueError):
        relay.receipt.accept(dict(result(), session=previous))
      with self.assertRaises(ValueError):
        relay.receipt.accept(dict(result(), session=relay.session, model=SPRINGBOCK))
      relay.receipt.issue(25, 1_000_000_000)
      session = relay.session
      relay.publish(dict(n16_ready=False, preview_only=False), {}, {})
      self.assertNotEqual(session, relay.session)
      self.assertFalse(relay.receipt.issued)
      self.assertIsNone(relay.active_model)

  def test_active_output_requires_matching_jetson_and_standby_only_for_internal_models(self):
    for sha in (N16, SPRINGBOCK, PARALLAX, SCARAB, CD210):
      link = dict(state='ready', sha256=N16 if sha in LOCAL_MODELS else sha, updated=10.,
                  peer=dict(carrot_host='jetson', backend='trt'), transport='usb')
      if sha in LOCAL_MODELS:
        for invalid in (dict(peer=None), dict(peer={'carrot_host': 'other', 'backend': 'trt'}), dict(transport='tcp')):
          self.assertFalse(native_ready(dict(link, **invalid), None, 10.01, sha))
      active = None if sha in LOCAL_MODELS else dict(active=True, sha256=sha, updated=10.)
      self.assertTrue(native_ready(link, active, 10.01, sha))
      self.assertFalse(native_ready(link, active, 12., sha))
      self.assertFalse(native_ready(dict(link, state='loading'), active, 10.01, sha))
      self.assertFalse(native_ready(dict(link, sha256=SPRINGBOCK if sha != SPRINGBOCK else N16), active, 10.01, sha))
      if active:
        self.assertFalse(native_ready(link, dict(active, active=False), 10.01, sha))
    for sha in ('', None, [], 'f' * 64):
      self.assertFalse(native_ready(dict(state='ready', sha256=sha, updated=10.), dict(active=True, sha256=sha, updated=10.), 10.01, sha))

  def test_parallax_and_cutin_preserve_the_stronger_plan_and_both_stops(self):
    from openpilot.selfdrive.controls.lib.carrot_cruise import longitudinal_targets
    with tempfile.TemporaryDirectory() as t:
      c = Consumer(Path(t) / 'test', Path(t) / 'enabled')
      for native in (-1.2, .2):
        for entry in (False, True):
          for stop in (False, True):
            for px in (None, -.8, .3):
              for request in (False, True):
                c.previous, c.session = -.5, SESSION
                p = packet()
                if not entry:
                  p['entries'] = []
                y, _ = c.step(native, car(), p, 1_020_000_000, 1_050_000_000, .05)
                action = NS(parallaxAcceleration=px, parallaxShouldStop=request) if px is not None else None
                target, speed, stopping = longitudinal_targets(action, 18., y, 18., stop)
                self.assertAlmostEqual(target, min([native] + ([-.5] if entry else []) + ([] if px is None else [px])))
                self.assertLessEqual(speed, 18.)
                self.assertEqual(stopping, stop or (px is not None and request))

  def test_native_selection_requires_an_active_recent_n16_model(self):
    link = {'state': 'ready', 'sha256': N16, 'updated': 10.0}
    model = {'active': True, 'sha256': N16, 'updated': 10.0}
    self.assertTrue(native_ready(link, model, 10.01))
    for changes in ({'active': False}, {'sha256': 'another-model'}, {'updated': 7.0}, {'updated': 11.0}):
      self.assertFalse(native_ready(link, dict(model, **changes), 10.01))
    self.assertFalse(native_ready(link, [], 10.01))

  def test_benchmark_phase_is_bound_to_the_current_preview_deadline(self):
    with tempfile.TemporaryDirectory() as t:
      path = Path(t) / 'phase'
      self.assertIsNone(preview_phase(20.0, 10.0, path))
      path.write_bytes(dumps({'preview_until': 20.0, 'sequence': 5, 'finished_ns': 10_000_000_000}))
      self.assertEqual(preview_phase(20.0, 10.005, path), 5)
      self.assertEqual(preview_phase(20.0, 10.030, path), 0)
      self.assertEqual(preview_phase(21.0, 10.005, path), 0)
      path.write_bytes(b'x' * 1025)
      self.assertEqual(preview_phase(20.0, 10.005, path), 0)

  def test_startup_warm_and_restart_have_separate_conditions(self):
    normal = bootstrap.unit('observer')
    startup = bootstrap.unit('observer', startup=True)
    self.assertIn('After=carrot-protected-storage.service carrot-jetlink.service', normal)
    self.assertNotIn('--startup-before-host', normal)
    self.assertNotIn('After=carrot-protected-storage.service carrot-jetlink.service', startup)
    self.assertIn('After=carrot-protected-storage.service carrot-jetlink-performance.service', startup)
    self.assertIn('--startup-before-host', startup)
    self.assertEqual(
      next(line for line in normal.splitlines() if line.startswith('ExecStart=')),
      next(line for line in startup.splitlines() if line.startswith('ExecStart=')),
    )

  def test_unavailable_thermal_zone_does_not_abort_cold_start(self):
    unavailable = Mock()
    unavailable.read_text.side_effect = TypeError('temporary empty sysfs read')
    cpu = Mock()
    cpu.read_text.return_value = '45000'
    with patch.object(observe.Path, 'read_text', return_value='MemAvailable: 3000000 kB'), patch.object(
      observe.Path, 'glob', return_value=[unavailable, cpu]
    ):
      observe.boot_resources()

  def test_preview_measures_return_time_without_issuing_brake_authority(self):
    with tempfile.TemporaryDirectory() as t:
      root = Path(t)
      enabled = root / 'enabled'
      enabled.write_bytes(b'1')
      now = [1_060_000_000]
      relay = Relay(KEY, lambda: now[0], root / 'accepted', enabled, lambda: True)
      preview = dict(result(), session=relay.session, available=False, preview_only=True)
      request = dumps({'request_id': 'c' * 32, 'snapshot': False, 'result': preview})
      value = json.loads(relay.exchange(request, mac(KEY, request))[0])
      self.assertFalse((root / 'accepted').exists())
      self.assertFalse(value['receipt']['accepted'])
      self.assertAlmostEqual(value['receipt']['check_age_ms'], 60.0)
      now[0] += 20_000_000
      request = dumps({'request_id': 'd' * 32, 'snapshot': False, 'result': preview})
      duplicate = json.loads(relay.exchange(request, mac(KEY, request))[0])
      self.assertEqual(duplicate['receipt']['checked_ns'], value['receipt']['checked_ns'])
      self.assertAlmostEqual(duplicate['receipt']['age_ms'], 20.0)
      relay.receipt.issue(25, 1_000_000_000)
      preview['available'] = True
      request = dumps({'request_id': 'e' * 32, 'snapshot': False, 'result': preview})
      relay.exchange(request, mac(KEY, request))
      self.assertFalse((root / 'accepted').exists())

  def test_network_setup_ignores_other_usb_and_rebinds(self):
    with tempfile.TemporaryDirectory() as t:
      net = Path(t) / 'other'
      (net / 'device').mkdir(parents=True)
      (net / 'idVendor').write_text('ffff')
      (net / 'idProduct').write_text('0001')
      calls = []

      def run(args, **kwargs):
        calls.append(args)
        return NS(stdout=json.dumps([{'ifindex': 17, 'flags': ['UP'], 'addr_info': []}]))

      self.assertFalse(network.configure(net, run))
      self.assertEqual(calls, [])
      with patch.object(network, 'identity', side_effect=[(17, net), (18, net)]):
        self.assertFalse(network.configure(net, run))
      self.assertEqual(len(calls), 1)
      self.assertEqual(calls[0][:3], ['ip', '-j', 'address'])

  def test_switch_on_road_revokes_old_inputs_and_requires_new_capture(self):
    with tempfile.TemporaryDirectory() as t:
      root = Path(t)
      enabled = root / 'enabled'
      enabled.write_bytes(b'1')
      now = [1_060_000_000]
      relay = Relay(KEY, lambda: now[0], root / 'accepted', enabled, lambda: False)
      relay.receipt.issue(25, 1_000_000_000)
      p = dict(result(), session=relay.session)
      serial = [0]

      def send(**value):
        serial[0] += 1
        body = dumps(dict(request_id=f'{serial[0]:032x}', snapshot=False, **value))
        return json.loads(relay.exchange(body, mac(KEY, body))[0])

      state = send(result=p)
      self.assertTrue(state['live_control'])
      self.assertTrue((root / 'accepted').exists())
      setting = dict(id='b'*32, enabled=False, expected=True, session=relay.session, sample_ns=state['now_ns'])
      off = send(settings=setting)
      self.assertTrue(off['settings_ack']['ok'])
      self.assertFalse(off['control_enabled'])
      self.assertFalse((root / 'accepted').exists())
      self.assertEqual(enabled.read_bytes(), b'0')
      now[0] = 1_100_000_000
      on = dict(setting, enabled=True, expected=False, id='d'*32, sample_ns=off['now_ns'])
      for invalid in (dict(id='c'*32, enabled=True), dict(on, session='x'*32), dict(on, enabled=1),
                      dict(on, expected=0), dict(on, expected=True), dict(on, sample_ns=now[0]+1),
                      dict(on, sample_ns=1_050_000_000), dict(on, sample_ns=True)):
        with self.assertRaises(ValueError):
          relay.configure(invalid)
      with patch.object(relay, 'clock_ns', return_value=on['sample_ns']+1_000_000_000), self.assertRaises(ValueError):
        relay.configure(on)
      self.assertEqual(enabled.read_bytes(), b'0')
      relay.receipt.issue(26, 1_080_000_000)
      self.assertTrue(send(settings=on)['settings_ack']['ok'])
      self.assertEqual(enabled.read_bytes(), b'1')
      self.assertFalse(relay.receipt.issued)
      send(result=dict(p, source_ns=1_080_000_000, frame=26))
      self.assertFalse((root / 'accepted').exists())
      now[0] = 1_160_000_000
      relay.receipt.issue(27, 1_120_000_000)
      send(result=dict(p, source_ns=1_120_000_000, frame=27))
      self.assertTrue((root / 'accepted').exists())

  def test_planner_reads_live_switch_on_every_fresh_tick(self):
    with tempfile.TemporaryDirectory() as folder:
      root = Path(folder)
      target, switch = root/'out', root/'enabled'
      consumer = Consumer(target, switch)
      target.write_bytes(dumps(packet()))
      for index, enabled in enumerate((True, False, True)):
        now = 1_040_000_000 + index*50_000_000
        switch.write_bytes(b'1' if enabled else b'0')
        if not enabled:
          with self.assertRaisesRegex(ValueError, 'disabled'):
            consumer.read(now)
          continue
        data = consumer.read(now)
        for state in (car(active=False), car(healthy=False), car(gear='park')):
          self.assertEqual(consumer.step(0., state, data, now, now, .05), (0., False))
        self.assertTrue(consumer.step(0., car(), data, now, now, .05)[1])

  def test_signature_size_and_contacts(self):
    b = dumps(result())
    self.assertTrue(verify(KEY, b, mac(KEY, b)))
    self.assertFalse(verify(KEY, b + b' ', mac(KEY, b)))
    self.assertFalse(verify(b'q' * 32, b, mac(KEY, b)))
    for bad in (
      None,
      [{'trackId': 1, 'distance': float('nan'), 'closingSpeed': 2.0, 'clipped': False}],
      [{'trackId': True, 'distance': 10.0, 'closingSpeed': 2.0, 'clipped': False}],
    ):
      with self.assertRaises(ValueError):
        entries(bad)
    with self.assertRaises(ValueError):
      entries(result()['entries'] * 2)

  def test_only_issued_capture(self):
    now = [1_060_000_000]
    receipt = Receipt(SESSION, lambda: now[0])
    p = result()
    with self.assertRaises(ValueError):
      receipt.accept(p)
    receipt.issue(25, p['source_ns'])
    accepted = receipt.accept(p)
    self.assertEqual(accepted['expires_ns'], 1_200_000_000)
    for change in ({}, {'frame': 26}, {'session': 'b' * 32}, {'source_ns': 2_000_000_000}):
      with self.assertRaises(ValueError):
        receipt.accept(dict(p, **change))
    self.assertIsNone(receipt.accept(dict(p, available=False)))
    now[0] = 1_200_000_000
    with self.assertRaises(ValueError):
      receipt.accept(p)

  def test_unready_camera_grants_no_contact(self):
    with tempfile.TemporaryDirectory() as t:
      relay = Relay(KEY, lambda: 1_060_000_000, Path(t) / 'received')
      relay.session = SESSION
      relay.receipt.session = SESSION
      cam = {'frame': 25, 'capture_time': 1.0}
      relay.publish({'sent': 1.04, 'cameras': {'wide': cam}, 'n16_ready': False}, {}, {})
      raw = dumps({'request_id': '0' * 32, 'result': None})
      relay.exchange(raw, mac(KEY, raw))
      self.assertFalse(relay.receipt.issued)
      relay.snapshot['n16_ready'] = True
      raw = dumps({'request_id': '1' * 32, 'result': None})
      relay.exchange(raw, mac(KEY, raw))
      self.assertIn(1_000_000_000, relay.receipt.issued)


class ConsumerTest(unittest.TestCase):
  def test_saved_strength_sets_both_ramp_and_limit_in_planner_and_replay(self):
    from .longitudinal import DecelPlan

    with tempfile.TemporaryDirectory() as folder:
      root = Path(folder)
      (root / 'enabled').write_bytes(b'1')
      for level, rate in ((-1, 0.4), (0, 0.5), (1, 0.6)):
        (root / 'strength').write_text(str(level))
        for clipped in (False, True):
          with self.subTest(level=level, clipped=clipped):
            consumer = Consumer(root / 'state', root / 'enabled')
            replay = DecelPlan()
            vehicle = car(speed=60 / 3.6)
            cap = rate / 2 if clipped else rate
            for tick in range(1, 26):
              stamp = 1_000_000_000 + tick * 50_000_000
              model, now = stamp + 40_000_000, stamp + 60_000_000
              p = packet(stamp)
              p['frame'] = tick
              entry = p['entries'][0]
              entry.update(distance=20.0, closingSpeed=15 / 3.6, clipped=clipped)
              (root / 'state').write_bytes(dumps(p))
              actual, applied = consumer.step(0.0, vehicle, consumer.read(now), model, now, 0.05)
              predicted = replay.step(vehicle, [{'state': 'confirmed', 'entry': entry}], stamp, model, now, 0.05, strength=level)
              expected = -min(tick * 0.05 * rate, cap)
              self.assertTrue(applied)
              self.assertAlmostEqual(actual, expected)
              self.assertAlmostEqual(predicted['planned_a'], expected)
            self.assertEqual(consumer.step(-1.0, car(native=-1.0), p, model, now, 0.05), (-1.0, False))

  def test_strong_does_not_bypass_control_guards(self):
    consumer = Consumer()
    consumer.strength = 1
    for changes in ({'active': False}, {'override': True}, {'healthy': False}, {'gear': 'reverse'}):
      with self.subTest(**changes):
        self.assertEqual(consumer.step(0.0, car(**changes), packet(), 1_040_000_000, 1_060_000_000, 0.05), (0.0, False))
    consumer = Consumer()
    consumer.strength = 1
    for change in ({'distance': 45.0}, {'closingSpeed': 0.39}):
      p = packet()
      p['entries'][0].update(change)
      self.assertEqual(consumer.step(0.0, car(), p, 1_040_000_000, 1_060_000_000, 0.05), (0.0, False))
    self.assertEqual(consumer.step(0.0, car(), packet(), 1_040_000_000, 1_200_000_000, 0.05), (0.0, False))

  def test_detection_with_steering_only_has_no_ungranted_brake(self):
    from dataclasses import replace
    from .pipeline import Pipeline
    from .test_cutin import sample, box

    pipeline = Pipeline()
    states = []
    for i in range(9):
      frame = sample(i)
      frame = replace(frame, cruise=False, motion=replace(frame.motion, active=False))
      r = pipeline.evaluate(frame, [box(i)], frame.arrival + 0.005)
      states.append(r['tracks'][0]['state'])
      self.assertFalse(r['plan']['would_decelerate'])
    self.assertIn('confirmed', states)

  def test_native_numpy_targets(self):
    import numpy as np

    state = car(native=np.float64(0.1), follow=np.float64(1.2))
    target, applied = Consumer().step(np.float64(0.1), state, packet(), 1_050_000_000, 1_060_000_000, 0.05)
    self.assertTrue(applied)
    self.assertLess(target, 0.1)

  def test_current_headway_and_native_priority(self):
    p = packet()
    p['entries'][0]['distance'] = 30.0
    d = Consumer()
    small = d.step(0.0, car(follow=0.1), p, 1_050_000_000, 1_060_000_000, 0.05)[0]
    d = Consumer()
    large = d.step(0.0, car(follow=1.8), p, 1_050_000_000, 1_060_000_000, 0.05)[0]
    self.assertEqual(small, 0.0)
    self.assertLess(large, 0.0)
    self.assertEqual(d.step(-1.0, car(native=-1.0), p, 1_050_000_000, 1_070_000_000, 0.05), (-1.0, False))

  def test_repeated_planner_tick_has_original_expiry(self):
    d = Consumer()
    p = packet()
    a1, first = d.step(0.0, car(), p, 1_050_000_000, 1_060_000_000, 0.05)
    a2, second = d.step(0.0, car(), p, 1_100_000_000, 1_110_000_000, 0.05)
    self.assertTrue(first and second)
    self.assertAlmostEqual((a1, a2)[0], -0.025)
    self.assertAlmostEqual(a2, -0.05)
    self.assertFalse(d.step(0.0, car(), p, 1_200_000_000, 1_200_000_000, 0.05)[1])

  def test_override_stale_pose_reverse_and_clock(self):
    p = packet()
    for opts in ({'override': True}, {'gear': 'reverse'}, {'healthy': False}, {'active': False}):
      self.assertFalse(Consumer().step(0.0, car(**opts), p, 1_050_000_000, 1_060_000_000, 0.05)[1])
    for model, now in ((999_000_000, 1_060_000_000), (1_300_000_000, 1_060_000_000), (1_200_000_000, 1_200_000_000)):
      self.assertFalse(Consumer().step(0.0, car(), p, model, now, 0.05)[1])
    d = Consumer()
    d.step(0.0, car(override=True), p, 1_050_000_000, 1_060_000_000, 0.05)
    self.assertFalse(d.step(0.0, car(), p, 1_100_000_000, 1_110_000_000, 0.05)[1])

  def test_read_configuration_and_no_lifetime_renewal(self):
    with tempfile.TemporaryDirectory() as t:
      root = Path(t)
      state, enabled = root / 'state', root / 'enabled'
      state.write_bytes(dumps(packet()))
      enabled.write_bytes(b'1')
      c = Consumer(state, enabled)
      self.assertEqual(c.read(1_060_000_000)['source_ns'], 1_000_000_000)
      with self.assertRaises(ValueError):
        c.read(1_200_000_000)
      enabled.write_bytes(b'0')
      with self.assertRaises(ValueError):
        c.read(2_100_000_000)

  def test_invalid_frame_metadata_is_rejected_before_planner_publication(self):
    with tempfile.TemporaryDirectory() as t:
      root = Path(t)
      state, enabled = root / 'state', root / 'enabled'
      enabled.write_bytes(b'1')
      c = Consumer(state, enabled)
      for frame in ('invalid', -1, 0x100000000, True, 1.5, [], {}, None):
        with self.subTest(frame=frame):
          state.write_bytes(dumps(dict(packet(), frame=frame)))
          with self.assertRaises(ValueError):
            c.read(1_060_000_000)
      for frame in (0, 0xffffffff):
        state.write_bytes(dumps(dict(packet(), frame=frame)))
        self.assertEqual(c.read(1_060_000_000)['frame'], frame)

  def test_finish_expiry_restores_native_and_no_override(self):
    class SM(dict):
      def all_checks(self, names):
        return all(n in self for n in names)

    sm = SM(
      carState=NS(vEgo=18.0, aEgo=0.0, gasPressed=False, brakePressed=False, steeringPressed=False, gearShifter='drive',
                  leftBlinker=False, rightBlinker=False, yawRate=0., steeringAngleDeg=0.),
      selfdriveState=NS(active=True, enabled=True, alertStatus='normal'),
      carControl=NS(longActive=True),
      controlsState=NS(forceDecel=False),
      livePose=NS(inputsOK=True, posenetOK=True, sensorsOK=True),
      cameraOdometry=NS(),
      modelV2=NS(meta=NS(cutinModelSha256=N16, laneChangeState='off'), timestampEof=1_050_000_000, frameAge=0, frameDropPerc=0.0, modelExecutionTime=0.025),
    )
    planner = NS(output_a_target=0.1, CP=NS(openpilotLongitudinalControl=True), mpc=NS(t_follow=1.2), dt=0.05)
    carrot = NS(comfort_brake=2.5, stop_distance=6.0)
    c = Consumer()
    tick = iter((1_060_000_000, 1_200_000_000))
    with patch.object(c, 'read', return_value=packet()):
      v = c.apply(planner, sm, False, carrot, lambda: next(tick))
    self.assertEqual(planner.output_a_target, 0.1)
    self.assertFalse(v['applied'])
    self.assertEqual(v['reason'], 'expired_at_apply')

    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'input'
      reader = Consumer(path, path.with_name('enabled'))
      for payload, expected in (
        (None, 'input_missing'), (b'[]', 'invalid_input'),
        (dumps(dict(hold='n16_recovery', checked_ns=1_150_000_000)), 'n16_recovery'),
        (dumps(packet()), 'input_expired'),
      ):
        if payload is not None:
          path.write_bytes(payload)
        result = reader.apply(planner, sm, False, carrot, lambda: 1_200_000_000)
        self.assertEqual(result['reason'], expected)
        self.assertFalse(result['applied'])
        self.assertEqual(result['source_ns'], 0)
        self.assertEqual(planner.output_a_target, .1)

  def test_auxiliary_fault_restores_partial_planner_changes(self):
    class Coasting:
      def __init__(self):
        self.target = 12.0

      def reset(self):
        self.target = 0.0
        raise RuntimeError('injected optional fault')

    planner = NS(output_a_target=0.1, a_desired=0.1, output_v_target_now=18.0, output_j_target_now=0.0, coasting_target=12.0, coasting=Coasting())
    c = Consumer()

    def fail(*_):
      planner.output_a_target = -0.2
      planner.coasting.reset()

    with patch.object(c, '_apply', side_effect=fail):
      value = c.apply(planner, None, False, None)
    self.assertFalse(value['applied'])
    self.assertEqual(value['reason'], 'auxiliary_fault')
    self.assertEqual(planner.output_a_target, 0.1)
    self.assertEqual(planner.a_desired, 0.1)
    self.assertEqual(planner.coasting.target, 12.0)
    self.assertEqual(c.faults, 1)


class RebootTest(unittest.TestCase):
  def test_new_boot_warm_is_independent_of_gear_and_engagement(self):
    # The observer sees a new release decision before it has any car packets.
    # Nothing is written to the driving model or to an actuator.
    with tempfile.TemporaryDirectory() as t:
      root = Path(t)
      gate, health = root / 'ready', root / 'health'
      (root / 'boot-update-required').touch()
      with patch.object(bootstrap, 'verified_n16_boot', return_value=True), patch.object(observe, 'boot_resources'):
        window = observe.BootWindow(root, gate, health)
        with self.assertRaisesRegex(observe.Hold, 'waiting_for_boot_model'):
          window.claim()
        # This packet is written by boot_update.receive_wifi even with a
        # car in D. It is not an inference session.
        (root / 'carrot-jetlink-bootstrap.json').write_bytes(dumps({'onroad': True}))
        gate.touch()
        self.assertTrue(window.claim())
        window.check()
        self.assertFalse(observe.BootWindow(root, gate, health).claim())
        health.touch()
        with self.assertRaises(observe.Hold):
          window.check()
        self.assertFalse(window.claim())

  def test_boot_window_rejects_late_wrong_or_live_host(self):
    with tempfile.TemporaryDirectory() as t:
      root = Path(t)
      (root / 'boot-update-required').touch()
      for i, reason in enumerate(('late', 'wrong_release', 'health', 'native_session')):
        gate, health = root / str(i), root / ('health' + str(i))
        with patch.object(bootstrap, 'verified_n16_boot', return_value=reason != 'wrong_release'):
          window = observe.BootWindow(root, gate, health)
          with self.assertRaises(observe.Hold):
            window.claim()
          gate.touch()
          if reason == 'late':
            window.last_wait -= 2
          if reason == 'health':
            health.touch()
          if reason == 'native_session':
            (root / 'carrot-jetlink').mkdir()
            (root / 'carrot-jetlink/control.sock').touch()
          self.assertFalse(window.claim(), reason)
          self.assertFalse(window.claim(), reason)


class PoweredStartupTest(unittest.TestCase):
  def test_camera_precedes_detector_and_does_not_renew_a_frozen_image(self):
    with tempfile.TemporaryDirectory() as name:
      root = Path(name)
      rx = Receiver(KEY, root=root)
      rx.session = SESSION
      image = {'width': 384, 'height': 240, 'capture_ns': 995000000, 'frame': 5, 'jpeg': '/9j/2Q=='}
      packet = {'cameras': {'wide': image}, 'n16_ready': False}
      rx.publish_video(packet, 1000000000, 10.)
      video = json.loads((root / 'video.json').read_bytes())
      self.assertEqual((video['session'], video['received'], video['frame']), (SESSION, 10., image))
      for change in ({}, {'capture_ns': 999000000}, {'capture_ns': 1300000001}, {'capture_ns': 1290000000, 'width': 1}):
        rx.publish_video({'cameras': {'wide': dict(image, **change)}}, 1300000000, 10.3)
      self.assertEqual(rx.video_frames, 1)
      self.assertEqual(rx.video_at, 10.)
      self.assertFalse((root / 'outbound.json').exists())
      with patch('tools.n16_cutin.transport.atomic', side_effect=OSError):
        rx.publish_video({'cameras': {'wide': dict(image, capture_ns=1290000000)}}, 1300000000, 10.3)
      self.assertEqual(rx.video_frames, 1)

  def test_viewer_separates_gear_video_usb_and_engine(self):
    link = {'connected': True, 'updated': 10., 'video_at': 9.9, 'video_frames': 17,
            'application': {'vehicle': {'gear': 'drive', 'fresh': True, 'speed_kph': 0.8, 'age_ms': 30.}}}
    status = {'updated': 10., 'state': 'recovering'}
    with patch.object(viewer, 'read', side_effect={'link.json': link, 'status.json': status}.get), patch.object(time, 'monotonic', return_value=10.05):
      view = viewer.summary()
      self.assertTrue(view['comma_connected'] and view['video_connected'])
      self.assertFalse(view['engine_running'] or view['control_applied'])
      self.assertEqual((view['gear'], view['speed_kph'], view['phase']), ('D', 0.8, 'warming'))
      link['video_at'] = 9.
      link['application']['vehicle']['age_ms'] = 250.
      view = viewer.summary()
      self.assertTrue(view['comma_connected'])
      self.assertFalse(view['video_connected'])
      self.assertIsNone(view['gear'])
      self.assertIsNone(view['speed_kph'])

  def test_recovery_uses_model_boundaries_and_never_requires_parking(self):
    with tempfile.TemporaryDirectory() as name:
      packet_path = Path(name) / 'input.packet'
      with patch.object(observe, 'resources') as health, patch.object(bootstrap, 'prewarm_allowed', return_value=True), \
          patch.object(observe, 'wait_for_packet') as wait, patch.object(time, 'sleep') as sleep, \
          patch.object(time, 'monotonic', return_value=10.), patch.object(observe, 'read_packet', side_effect=AssertionError('no car signals')):
        pacer = observe.RecoveryPacer(packet_path)
        pacer.slot()  # Can recover even before a camera connection exists.
        self.assertFalse(wait.called)
        for gear in ('park', 'drive', 'neutral', 'reverse', 'unknown'):
          packet_path.write_bytes(dumps({'gear': gear, 'n16_ready': True, 'longActive': True, 'vEgo': 19.}))
          pacer.slot()
          wait.assert_called_with(packet_path, packet_path.stat().st_mtime_ns)
        self.assertEqual((health.call_count, wait.call_count, sleep.call_count), (6, 5, 5))
        self.assertAlmostEqual(sleep.call_args.args[0], 0.040)

  def test_recovery_still_requires_healthy_n16_and_verified_boot(self):
    pacer = observe.RecoveryPacer(None)
    with patch.object(observe, 'resources') as health, patch.object(bootstrap, 'prewarm_allowed', return_value=False):
      with self.assertRaisesRegex(observe.Hold, 'waiting_for_boot_model'):
        pacer.slot()
      for reason in ('wrong_model', 'host_health', 'host_memory'):
        health.side_effect = observe.Hold(reason)
        with self.assertRaisesRegex(observe.Hold, reason):
          pacer.slot()

  def test_restart_warms_once_in_three_passes_without_measurements(self):
    # Keep this unit test GPU-free even in Jetson's production venv.
    import sys
    fake = Mock()
    engine = fake.Trt.return_value
    engine.size = (384, 256)
    fake.Trt.side_effect = lambda path, before_load: (before_load(), engine)[1]
    with patch.dict(sys.modules, {'tools.n16_cutin.detector': fake, 'PIL': Mock(), 'numpy': Mock()}), patch.object(observe, 'resources') as health, \
        patch.object(bootstrap, 'prewarm_allowed', return_value=True), patch.object(observe, 'atomic') as send, \
        patch.object(time, 'sleep'), patch.object(observe, 'read_packet', side_effect=AssertionError('no vehicle subscription')):
      result = observe.warm(Path('test.plan'), Path('disconnected/input.packet'))
      self.assertIs(result, fake.Detector.return_value)
      self.assertEqual((fake.Trt.call_count, result.call_count, health.call_count), (1, 3, 6))
      send.assert_not_called()
      engine.close.assert_not_called()
      health.side_effect = [None, None, None, observe.Hold('host_health')]
      with self.assertRaisesRegex(observe.Hold, 'host_health'):
        observe.warm(Path('test.plan'))
      engine.close.assert_called_once()
      send.assert_not_called()

  def test_recovery_drops_measurements_received_while_loading(self):
    with self.assertRaisesRegex(observe.Hold, 'awaiting_new_frame'):
      observe.require_new_frame(12., 12.)
    with self.assertRaises(observe.Hold):
      observe.require_new_frame(11.9, 12.)
    observe.require_new_frame(12.01, 12.)


class HttpTest(unittest.TestCase):
  def test_feedback_counts_adjacent_confirmations_and_preserves_event_order(self):
    f = Feedback()
    f.reset(SESSION)
    f.detection(result(), 2.0)
    v = {
      'sampled_ns': 1_000_000_000,
      'age_ms': 5,
      'supported': True,
      'beforeAcceleration': 0.1,
      'afterAcceleration': -0.1,
      'applied': True,
      'long_active': True,
      'commanded_acceleration': -0.15,
    }
    f.observe(v, 2.02)
    f.observe(dict(v, sampled_ns=1_050_000_000), 2.07)
    f.observe(dict(v, sampled_ns=2_000_000_000), 3.02)
    self.assertAlmostEqual(f.status()['applied_seconds'], 0.05)
    self.assertEqual([e['kind'] for e in f.status()['events']], ['detected', 'braking'])
    f.observe(dict(v, sampled_ns=2_050_000_000, age_ms=200), 3.07)
    self.assertIsNone(f.previous)
    f.reset('b' * 32)
    self.assertEqual(f.status()['events'], [])

  def test_idle_wait_interrupts_on_the_first_new_packet(self):
    def run_wait(missing):
      now = [0.0]

      def stat():
        if now[0] < 0.00362 and missing:
          raise FileNotFoundError
        return NS(st_mtime_ns=555 if now[0] < 0.00362 else 558)

      def sleep(delay):
        now[0] += delay

      # Packet 558 arrived 3.62 ms after expiry in the recorded 555 -> 558 gap.
      observe.wait_for_packet(NS(stat=stat), 555, lambda: now[0], sleep)
      self.assertTrue(0.00362 <= now[0] <= 0.005)
      observe.wait_for_packet(NS(stat=stat), 558, lambda: now[0], sleep)
      self.assertTrue(0.1 <= now[0] < 0.11)

    for missing in (False, True):
      with self.subTest(missing=missing):
        run_wait(missing)

  def test_only_parked_empty_stream_slows_down_and_writes_are_immediate(self):
    with tempfile.TemporaryDirectory() as folder:
      root = Path(folder)
      now = [1.0]
      receiver = Receiver(KEY, root=root, clock=lambda: now[0])
      reply = {'parked': True, 'state': 'camera_waiting'}
      with patch.object(receiver, 'exchange', return_value=reply) as exchange:
        receiver.step()
        self.assertAlmostEqual(receiver.next_poll, 1.040)
        now[0] = 1.006
        receiver.step()
        self.assertEqual(exchange.call_count, 1)
        for file in ('settings.json', 'outbound.json'):
          path = root / file
          path.write_bytes(dumps({'id': 'fresh'}))
          receiver.step()
          exchange.assert_called_with(False)
          path.unlink()
        self.assertEqual(exchange.call_count, 3)
        for parked, state in ((False, 'camera_waiting'), (True, 'receiving'), (False, 'receiving')):
          reply.update(parked=parked, state=state)
          now[0] += 0.050
          receiver.step()
          exchange.assert_called_with(True)
          self.assertAlmostEqual(receiver.next_poll - now[0], 0.005)

  def test_reconnect_is_bounded_and_cannot_reissue_an_old_frame(self):
    with tempfile.TemporaryDirectory() as folder:
      root = Path(folder)
      receiver = Receiver(KEY, root=root)
      receiver.session, receiver.snapshot_seq = SESSION, 12
      receiver.last_comma_ns = 1_060_000_000
      root.joinpath('input.packet').write_bytes(b'old')
      outbound = root / 'outbound.json'
      outbound.write_bytes(dumps(result()))
      with patch.object(receiver, 'post', side_effect=TimeoutError):
        for delay in (5, 10, 20, 40, 80, 160, 250, 250):
          self.assertAlmostEqual(receiver.step() * 1000, delay)
          self.assertFalse(root.joinpath('input.packet').exists())
          self.assertFalse(json.loads(root.joinpath('link.json').read_bytes())['connected'])
      requests = []

      def post(body):
        request = json.loads(body)
        requests.append(request)
        reply = dumps({
          'schema': SCHEMA, 'model': N16, 'request_id': request['request_id'], 'session': SESSION,
          'now_ns': 1_090_000_000, 'camera_unchanged': True, 'snapshot_seq': 12,
        })
        response = NS(status=200, read=lambda _: reply, getheader=lambda _: mac(KEY, reply))
        receiver.connection = NS(getresponse=lambda: response, close=lambda: None)

      with patch.object(receiver, 'post', side_effect=post):
        receiver.step()
        self.assertEqual(receiver.failures, 0)
        self.assertEqual(requests[-1]['snapshot_since'], 12)
        self.assertIsNone(requests[-1]['result'])
        self.assertFalse(root.joinpath('input.packet').exists())
        # A late inference from before the socket failure must also be dropped.
        receiver.sent_result = None
        outbound.write_bytes(dumps(result()))
        receiver.exchange(False)
        self.assertIsNone(requests[-1]['result'])
        receiver.sent_result = None
        outbound.write_bytes(dumps(result(1_080_000_000)))
        receiver.exchange(False)
        self.assertEqual(requests[-1]['result']['source_ns'], 1_080_000_000)
      with patch.object(receiver, 'post', side_effect=TimeoutError):
        receiver.next_poll = 0.0
        self.assertAlmostEqual(receiver.step(), 0.005)

  def test_authenticated_camera_measurement_application_exchange(self):
    import socket

    with tempfile.TemporaryDirectory() as t:
      root = Path(t)
      root.joinpath('runtime').mkdir()
      clock = [1_060_000_000]
      relay = Relay(KEY, lambda: clock[0], root / 'accepted')
      cam = {'frame': 25, 'capture_time': 1.0, 'width': 384, 'height': 240, 'jpeg': 'AA=='}
      relay.publish({'sent': 1.04, 'cameras': {'wide': cam}, 'n16_ready': True}, {'cpu_percent': 30.0}, {})
      sock = socket.socket()
      sock.bind(('127.0.0.1', 0))
      port = sock.getsockname()[1]
      sock.close()
      stop = threading.Event()
      thread = threading.Thread(target=serve, args=(relay, stop, port), daemon=True)
      thread.start()
      receiver = Receiver(KEY, '127.0.0.1', port, root / 'runtime')
      try:
        for _ in range(30):
          try:
            receiver.exchange()
            break
          except (OSError, http.client.HTTPException):
            receiver.close()
            time.sleep(0.01)
        self.assertIsNotNone(receiver.session)
        self.assertTrue((root / 'runtime/input.packet').is_file())
        original = (root / 'runtime/input.packet').read_bytes()
        original_tag = (root / 'runtime/input.packet').stat().st_mtime_ns
        receiver.exchange()
        self.assertEqual((root / 'runtime/input.packet').read_bytes(), original)
        self.assertEqual((root / 'runtime/input.packet').stat().st_mtime_ns, original_tag)
        # A new server session cannot acknowledge an old sequence without
        # delivering its own snapshot, even if the counters happen to match.
        relay.session = 'b' * 32
        relay.receipt.session = relay.session
        receiver.exchange()
        self.assertEqual(receiver.session, relay.session)
        self.assertNotEqual((root / 'runtime/input.packet').read_bytes(), original)
        p = dict(result(), session=receiver.session)
        root.joinpath('runtime/outbound.json').write_bytes(dumps(p))
        receiver.exchange(False)
        self.assertEqual(json.loads((root / 'accepted').read_bytes())['entries'], p['entries'])
        self.assertTrue((root / 'runtime/input.packet').is_file())
        received = json.loads((root / 'accepted').read_bytes())
        receiver.exchange(False)
        self.assertEqual(json.loads((root / 'accepted').read_bytes()), received)
        clock[0] = 1_250_000_000
        receiver.exchange()
        self.assertFalse((root / 'runtime/input.packet').exists())
      finally:
        receiver.close()
        stop.set()
        thread.join(1.0)
      self.assertFalse(thread.is_alive())


class CommaHudTest(unittest.TestCase):
  def setUp(self):
    directory = tempfile.TemporaryDirectory()
    self.addCleanup(directory.cleanup)
    self.root = Path(directory.name)
    self.hud = self.root / 'hud.json'
    self.control = self.root / 'enabled'
    self.control.write_bytes(b'0')
    self.hint = self.root / 'approach.json'
    self.now = 1_060_000_000
    self.parked = False
    self.relay = Relay(KEY, lambda: self.now, self.root / 'accepted', self.control, lambda: self.parked, self.hud)
    self.camera = {'frame': 25, 'capture_ns': 1_000_000_000, 'capture_time': 1., 'width': 384, 'height': 240, 'jpeg': 'AA=='}
    self.packet = {'sent': 1.05, 'cameras': {'wide': self.camera}, 'n16_ready': True, 'preview_only': False}
    self.rx = Receiver(KEY, root=self.root, clock=lambda: self.now * 1e-9)
    self.requests = []

    def post(body):
      self.requests.append(json.loads(body))
      data, signature = self.relay.exchange(body, mac(KEY, body))
      reply = NS(status=200, read=lambda _: data, getheader=lambda _: signature)
      self.rx.connection = NS(getresponse=lambda: reply)

    self.rx.post = post
    self.relay.publish(self.packet, {}, {})
    self.rx.exchange()

  def test_tracks_cross_signed_link_even_with_deceleration_off(self):
    for state in ('approach', 'entering', 'confirmed'):
      with self.subTest(state=state):
        self.camera['frame'] += 1
        self.camera['capture_ns'] += 10_000_000
        self.relay.publish(self.packet, {}, {})
        self.rx.exchange()
        sample = NS(camera='wide', frame=self.camera['frame'], source_ns=self.camera['capture_ns'])
        tracks = [{'state': state, 'camera': 'road'}]
        observe.publish_approach(self.hint, sample, {'tracks': tracks, 'wide_view': {'tracks': []}}, self.rx.session)
        self.rx.exchange(False)
        self.assertIsNone(self.requests[-1]['result'])
        self.relay.publish(self.packet, {}, {})
        self.assertEqual(json.loads(self.hud.read_bytes()), {'approach': sample.source_ns, 'braking': 0})
        self.rx.exchange(False)
        self.assertNotIn('approach', self.requests[-1])
        self.assertFalse(self.relay.target.exists())
        self.assertEqual(self.relay.receipt.previous, 0)

  def test_unissued_stale_preview_parked_or_disconnected_hints_are_ignored(self):
    def send(**updates):
      hint = {'frame': 25, 'source_ns': 1_000_000_000}
      req = {'request_id': f'{len(self.requests):032x}', 'session': self.rx.session, 'snapshot': False, 'approach': hint}
      self.rx.post(dumps(dict(req, **updates)))
      self.relay.publish(self.packet, {}, {})
      self.assertFalse(self.hud.exists())

    send(session='0'*32)
    send(approach={'frame': 24, 'source_ns': 1_000_000_000})
    send(approach={'frame': 25, 'source_ns': 1_000_000_001})
    send(approach={'frame': 25, 'source_ns': True})
    self.parked = True
    send()
    self.parked = False
    self.hint.write_bytes(dumps({'session': self.rx.session, 'frame': 25, 'source_ns': 1_000_000_000}))
    self.rx.discard_through_ns = self.now
    self.rx.exchange(False)
    self.assertNotIn('approach', self.requests[-1])
    self.now = 1_200_000_000
    send()
    self.packet.update(preview_only=True, sent=1.19)
    self.camera.update(frame=26, capture_ns=1_190_000_000)
    self.relay.publish(self.packet, {}, {})
    self.rx.exchange()
    send(approach={'frame': 26, 'source_ns': 1_190_000_000})
    self.assertEqual(self.relay.approach_ns, 0)

  def test_display_hint_never_changes_same_frame_measurement_or_grants_braking(self):
    self.control.write_bytes(b'1')
    p = dict(result(), session=self.rx.session)
    sample = NS(camera='wide', source_ns=p['source_ns'], frame=p['frame'])
    observe.publish_approach(self.hint, sample, {'tracks': [], 'display': [{'estimated': True, 'cutin_state': 'confirmed'}]}, self.rx.session)
    self.assertFalse(self.hint.exists())
    observe.publish_approach(self.hint, sample, {'tracks': [{'state': 'confirmed'}]}, self.rx.session)
    (self.root / 'outbound.json').write_bytes(dumps(p))
    self.rx.exchange(False)
    self.assertEqual(self.requests[-1]['result'], p)
    expected = Receipt(self.rx.session, lambda: self.now)
    expected.issue(25, p['source_ns'])
    self.assertEqual(json.loads(self.relay.target.read_bytes()), expected.accept(p))
    self.relay.publish(self.packet, {}, {})
    self.assertEqual(json.loads(self.hud.read_bytes())['braking'], 0)
    self.relay.publish(None, {}, {})
    self.assertFalse(self.hud.exists())

  def test_braking_requires_local_confirmed_negative_output_and_fresh_selected_plan(self):
    value = {'applied': True, 'long_active': True, 'controller_confirmed': True, 'sourceTimestampNs': 1_000_000_000,
             'selected_plan_ns': 1_040_000_000, 'beforeAcceleration': 0.2, 'afterAcceleration': -0.1, 'commanded_acceleration': -0.2}
    for change in ({'applied': False}, {'long_active': False}, {'controller_confirmed': False}, {'sourceTimestampNs': 0},
                   {'beforeAcceleration': -0.2}, {'afterAcceleration': 0.1}, {'commanded_acceleration': -0.01},
                   {'commanded_acceleration': None}, {'selected_plan_ns': self.now + 1}):
      self.relay.publish(self.packet, {}, dict(value, **change))
      self.assertFalse(self.hud.exists())
    self.now += 180_000_000
    self.relay.publish(self.packet, {}, value)
    self.assertFalse(self.hud.exists())
    self.now -= 180_000_000
    self.relay.publish(self.packet, {}, value)
    self.now += 50_000_000
    self.relay.publish(self.packet, {}, value)
    self.assertEqual(json.loads(self.hud.read_bytes()), {'approach': 0, 'braking': 1_040_000_000})
    self.relay.publish(dict(self.packet, n16_ready=False), {}, value)
    self.assertFalse(self.hud.exists())

  def test_braking_ends_on_first_inactive_sample_without_extending_approach(self):
    value = {'applied': True, 'long_active': True, 'controller_confirmed': True, 'sourceTimestampNs': 1_000_000_000,
             'selected_plan_ns': 1_040_000_000, 'beforeAcceleration': 0.2, 'afterAcceleration': -0.1, 'commanded_acceleration': -0.2}
    for change in ({'applied': False}, {'long_active': False}, {'controller_confirmed': False},
                   {'commanded_acceleration': 0.}, {'afterAcceleration': 0.1}, {'selected_plan_ns': None}):
      with self.subTest(change=change):
        self.relay.publish(self.packet, {}, value)
        self.assertEqual(json.loads(self.hud.read_bytes())['braking'], value['selected_plan_ns'])
        self.relay.publish(self.packet, {}, dict(value, **change))
        self.assertFalse(self.hud.exists())
    self.relay.approach_ns = 1_000_000_000
    self.relay.publish(self.packet, {}, value)
    self.assertEqual(json.loads(self.hud.read_bytes())['braking'], value['selected_plan_ns'])
    self.relay.publish(self.packet, {}, {})
    self.assertEqual(json.loads(self.hud.read_bytes()), {'approach': 1_000_000_000, 'braking': 0})

  def test_hud_io_failure_does_not_break_publication(self):
    self.relay.approach_ns = 1_000_000_000
    with patch('tools.n16_cutin.comma.atomic', side_effect=OSError('full')):
      self.relay.publish(self.packet, {}, {})
    self.assertIs(self.relay.snapshot, self.packet)
    self.assertFalse(self.hud.exists())
    self.relay.publish(self.packet, {}, {})
    self.assertTrue(self.hud.exists())


class DisplayTest(unittest.TestCase):
  def test_road_retry_is_only_the_first_fresh_transport_timeout(self):
    retry = dict(state='connecting', connected=False, session=None, updated=100., error='TimeoutError', failures=1)
    link = dict(retry)
    with patch.object(viewer, 'read', side_effect=lambda name: link if name == 'link.json' else {}), \
         patch.object(viewer.time, 'monotonic', return_value=100.05):
      info = viewer.summary()
      self.assertTrue(info['road_retry'])
      self.assertFalse(info['comma_connected'] or info['road_stream'] or info['road_connected'])
      for change in (dict(connected=True), dict(state='camera_waiting'), dict(updated=99.), dict(updated=101.),
                     dict(error='ValueError'), dict(session=SESSION), dict(failures=2), dict(failures=True)):
        link = dict(retry, **change)
        self.assertFalse(viewer.summary()['road_retry'], change)

  def test_wide_stream_publishes_once_and_wakes_for_late_result(self):
    from .wire import atomic
    with tempfile.TemporaryDirectory() as name, patch.object(viewer, 'RUNTIME', Path(name)):
      root = Path(name)
      original = NS(video=None, frame=None)
      def video(record, image):
        original.video = record
      def detection(record, image):
        original.frame = record
      original.publish_video, original.publish = Mock(side_effect=video), Mock(side_effect=detection)
      adapted = viewer.AdaptedPreview(original)
      def tick():
        asyncio.run(adapted.refresh_changed())
      image = dict(frame=12, capture_ns=600000000, width=640, height=400, jpeg='YQ==')
      stamp = time.monotonic()
      first = dict(frame=image, received=stamp, session=SESSION)
      tick()
      atomic(root/'video.json', dumps(first))
      tick()
      self.assertEqual(original.publish_video.call_count, 1)
      self.assertEqual(original.publish.call_count, 0)
      with patch.object(viewer, 'read', side_effect=AssertionError('unchanged files were parsed')):
        for _ in range(10):
          tick()
      result = dict(frame=12, elapsed_ms=8., source_ns=image['capture_ns'], display=[])
      atomic(root/'status.json', dumps(dict(state='observing', updated=time.monotonic(), current=result)))
      tick()
      self.assertEqual(original.publish.call_count, 1)
      self.assertEqual(original.publish_video.call_count, 1)
      self.assertEqual(original.video['received'], stamp)
      self.assertEqual(original.frame['received_monotonic_s'], stamp)
      for i in (13, 14):
        atomic(root/'video.json', dumps(dict(first, frame=dict(image, frame=i, capture_ns=i*50000000))))
      tick()
      self.assertEqual(original.video['source_frame_id'], 14)
      self.assertEqual(original.publish_video.call_count, 2)
      self.assertEqual(original.publish.call_count, 1)
      atomic(root/'video.json', dumps(dict(first, received=stamp-1)))
      tick()
      self.assertEqual(original.publish_video.call_count, 2)
      self.assertFalse((root/'outbound.json').exists())

  def test_strength_help_requires_a_connected_profile_aware_comma(self):
    link = {'connected': True, 'updated': time.monotonic()}
    with patch.object(viewer, 'read', side_effect=lambda name: link if name == 'link.json' else {}):
      self.assertFalse(viewer.summary()['strength_limits'])
      link['strength_limits'] = True
      self.assertTrue(viewer.summary()['strength_limits'])
      link['connected'] = False
      self.assertFalse(viewer.summary()['strength_limits'])
    self.assertIn('0.4 / 0.5 / 0.6 m/s³', viewer.STRENGTH_HELP)
    self.assertIn('-0.4 / -0.5 / -0.6 m/s²', viewer.STRENGTH_HELP)

  def test_single_label_and_state_per_vehicle(self):
    # Two class scores from one query, plus a different vehicle on the same side.
    box = [.58235677, .43463542, .72981771, .5984375]
    sedan = {'box': box, 'kind': 2, 'confidence': .5137}
    truck = dict(sedan, kind=7, confidence=.3521)
    neighbor = dict(truck, box=[.71, .41, .89, .68], confidence=.94)
    track = {'id': 4, 'state': 'entering', 'side': 'right', 'box': [round(x, 5) for x in box]}
    for order in ([truck, neighbor, sedan], [sedan, truck, neighbor]):
      current = {'detections': order, 'tracks': [track]}
      before = dumps(current)
      rows = viewer.display_detections(current)
      self.assertEqual([(r['kind'], r['confidence'], r['track_id'], r['cutin_state']) for r in rows],
                       [(7, .94, 0, None), (2, .5137, 4, 'entering')])
      self.assertEqual(dumps(current), before)

  def test_near_duplicates_preserve_distinct_tracks_and_untracked_preview(self):
    a = {'box': [.20, .30, .40, .60], 'kind': 7, 'confidence': .81}
    b = {'box': [.21, .30, .40, .60], 'kind': 2, 'confidence': .58}
    current = {'detections': [b, a], 'tracks': []}
    rows = viewer.display_detections(current)
    self.assertEqual(len(rows), 1)
    self.assertEqual((rows[0]['kind'], rows[0]['cutin_state']), (7, None))
    current['tracks'] = [{'id': 1, 'box': b['box'], 'state': 'confirmed'}]
    rows = viewer.display_detections(current)
    self.assertEqual([(r['kind'], r['track_id'], r['cutin_state']) for r in rows], [(7, 1, 'confirmed')])
    current['tracks'].append({'id': 2, 'box': a['box'], 'state': 'approach'})
    rows = viewer.display_detections(current)
    self.assertEqual([(r['track_id'], r['cutin_state']) for r in rows], [(2, 'approach'), (1, 'confirmed')])

  def test_only_current_box_gets_the_warning(self):
    d = {'box': [.60, .41, .76, .58], 'kind': 2, 'confidence': .9}
    t = {'id': 9, 'box': d['box']}
    for state in ('adjacent', 'approach', 'entering', 'confirmed', 'canceled', 'cleared', 'unknown'):
      row, = viewer.display_detections({'detections': [d], 'tracks': [dict(t, state=state)]})
      self.assertEqual(row['cutin_state'], state if state in ('approach', 'entering', 'confirmed') else None)
    other = dict(t, state='confirmed', box=[.51, .41, .67, .58])
    row, = viewer.display_detections({'detections': [d], 'tracks': [other]})
    self.assertEqual((row['track_id'], row['cutin_state']), (0, None))

  def test_native_setup_keeps_android_boot_handshake_and_live_power_errors(self):
    original = {'complete': False, 'busy': False, 'error': 'obsolete installer state',
                'viewer_id': 'v1', 'nonce': 'a' * 32, 'viewer_park': True}
    value = viewer.setup_status(original, '2026.12.17.04', 'boot-now')
    self.assertTrue(value['complete'])
    self.assertIsNone(value['error'])
    self.assertEqual(value['viewer_id'], 'v1')
    self.assertEqual(value['nonce'], 'a' * 32)
    self.assertTrue(value['viewer_park'])
    original.update(operation={'action': 'reboot', 'state': 'failed', 'error': 'power request failed'})
    self.assertEqual(viewer.setup_status(original, '2026.12.17.04', 'boot-now')['error'], 'power request failed')
    original.update(busy=True, operation={'action': 'shutdown', 'state': 'running'})
    self.assertTrue(viewer.setup_status(original, '2026.12.17.04', 'boot-now')['busy'])

  def test_stalled_observer_does_not_keep_a_current_detection(self):
    at = time.monotonic()
    observer = {'updated': at - .4, 'state': 'observing', 'engine_ready': True,
                'current': {'frame': 12, 'source_ns': 10, 'tracks': [{'state': 'confirmed'}]}}
    link = {'updated': at, 'connected': True, 'application': {}}
    with patch.object(viewer, 'read', side_effect=lambda name: observer if name == 'status.json' else link):
      info = viewer.summary()
      self.assertTrue(info['engine_running'])
      self.assertEqual(info['phase'], 'hold')
      self.assertEqual(info['tracks'], [])

  def test_lane_hold_shows_boxes_on_exact_wide_image_without_notices(self):
    now = time.monotonic()
    frame = dict(frame=54, capture_ns=70000, width=640, height=400, jpeg='YQ==')
    video = dict(session=SESSION, received=now, frame=frame)
    wide = dict(frame=54, source_ns=70000, elapsed_ms=6., session=SESSION, driving_model=N16,
                display_only=True, received=now, detections=[dict(box=[.25,.3,.5,.5], kind=2, confidence=.8)])
    state = dict(updated=now, state='lane_unavailable', current=None, wide_display=wide, counts=dict(wide_display_frames=4))
    link = dict(connected=True, session=SESSION, updated=now, video_at=now, driving_model=N16)
    payload = {'video.json': video, 'link.json': link, 'status.json': state}
    published = []
    original = NS(video=None, frame=None, publish_video=lambda value, jpeg: None,
                  publish=lambda value, jpeg: published.append(value))
    adapted = viewer.AdaptedPreview(original)
    with patch.object(viewer, 'read', side_effect=lambda name: payload.get(name, {})):
      asyncio.run(adapted.refresh())
      result = published[0]
      self.assertEqual(result['detections'][0]['box'], [160, 120, 320, 200])
      self.assertIsNone(result['detections'][0]['cutin_state'])
      self.assertFalse(result['cutin_observation']['available'])
      self.assertFalse(result['native_comparison']['available'])
      info = viewer.summary()
      self.assertTrue(info['wide_display'])
      self.assertEqual(info['processed'], 4)
      self.assertEqual(info['tracks'], [])
      self.assertFalse(info['control_applied'])
      for change in (dict(session='z'), dict(frame=53), dict(source_ns=70001), dict(received=now-.25)):
        state['wide_display'] = dict(wide, **change)
        asyncio.run(adapted.refresh())
      self.assertEqual(len(published), 1)

  def test_preserved_preview_binds_lanes_notices_and_boxes_to_the_same_frame(self):
    at = time.monotonic()
    video = {'received': at - .1, 'session': SESSION, 'frame': {'frame': 12, 'width': 384, 'height': 240,
                                                        'jpeg': base64.b64encode(b'upstream validated jpeg').decode()}}
    box = [.56, .44, .72, .61]
    current = {'frame': 12, 'source_ns': 1_100_000_000, 'elapsed_ms': 6,
               'detections': [{'box': box, 'kind': 7, 'confidence': .32}, {'box': box, 'kind': 2, 'confidence': .82}],
               'tracks': [{'id': 4, 'box': box, 'state': 'confirmed', 'entered_at': 1.0}],
               'native_lanes': [[[.3, .9], [.4, .6], [.45, .5]], [[.7, .9], [.6, .6], [.55, .5]]]}
    state = {'updated': at, 'state': 'observing', 'current': current}
    published = []
    original = NS(video=None, frame=None)

    def publish_video(value, jpeg):
      original.video = value

    def publish(value, jpeg):
      original.frame = value
      published.append(value)

    original.publish_video, original.publish = publish_video, publish
    adapted = viewer.AdaptedPreview(original)
    with patch.object(viewer, 'read', side_effect=lambda name: video if name == 'video.json' else state):
      asyncio.run(adapted.refresh())
      first = published[-1]
      detection, = first['detections']
      self.assertEqual((detection['label'], detection['track_id'], detection['cutin_state']), ('승용차', 4, 'confirmed'))
      self.assertEqual(len(viewer.summary()['detections']), 1)
      self.assertEqual(first['native_comparison']['lanes_pixels'][0][0], [.3 * 384, .9 * 240])
      self.assertEqual(first['cutin_observation']['session'], SESSION)
      confirmed = first['cutin_observation']['confirmed_s']
      video['frame']['frame'] = current['frame'] = 13
      video['received'] += .05
      current['source_ns'] += 50_000_000
      asyncio.run(adapted.refresh())
      self.assertEqual(published[-1]['cutin_observation']['confirmed_s'], confirmed)
      video['frame']['frame'] = 14
      asyncio.run(adapted.refresh())
      self.assertEqual(len(published), 2)
      original.snapshot = lambda *_a, **_k: {'frame': {
        'session': SESSION, 'source_frame_id': original.frame['source_frame_id'], 'native_comparison': {'available': True}}}
      packet = adapted.snapshot({})
      self.assertEqual(packet['frame']['native_comparison']['lanes_pixels'], first['native_comparison']['lanes_pixels'])
      original.snapshot = lambda *_a, **_k: {'frame': {
        'session': SESSION, 'source_frame_id': 99, 'native_comparison': {'available': True}}}
      self.assertNotIn('lanes_pixels', adapted.snapshot({})['frame']['native_comparison'])
      # A restarted camera can reuse the old frame number. Wait for its own result.
      video['frame'].update(frame=13, capture_ns=current['source_ns'] + 1_000_000)
      video['session'] = 'b' * 32
      asyncio.run(adapted.refresh())
      self.assertEqual(len(published), 2)
      current.update(source_ns=video['frame']['capture_ns'], tracks=[])
      asyncio.run(adapted.refresh())
      self.assertEqual(published[-1]['session'], video['session'])
      self.assertIsNone(published[-1]['detections'][0]['cutin_state'])
      self.assertNotIn('confirmed_s', published[-1]['cutin_observation'])

  def test_secondary_inference_requires_fresh_parking_confirmation(self):
    live = {'updated': time.monotonic(), 'connected': True, 'parked': True}
    self.assertTrue(viewer.secondary_allowed(live))
    for changes in ({'parked': False}, {'connected': False}, {'updated': time.monotonic() - 1.0}):
      self.assertFalse(viewer.secondary_allowed(dict(live, **changes)))

  def test_signal_worker_exit_cannot_block_camera_refresh(self):
    async def check():
      retiring, release, refreshed, closed = (asyncio.Event() for _ in range(4))
      calls = []

      async def refresh():
        if retiring.is_set():
          refreshed.set()

      async def stop():
        calls.append('stop')
        signal.process = None
        retiring.set()
        await release.wait()
        closed.set()

      preview = NS(refresh_changed=refresh, last_files=())
      signal = NS(task=asyncio.create_task(asyncio.sleep(60)), process=object(), stop=stop)
      with patch.object(viewer, 'read', return_value={'connected': False}):
        loop = asyncio.create_task(viewer.preview_loop(preview, signal))
        try:
          await asyncio.wait_for(retiring.wait(), .5)
          self.assertTrue(signal.task.cancelled())
          self.assertTrue(preview.stopping_signal)
          await asyncio.wait_for(refreshed.wait(), .25)
          self.assertFalse(closed.is_set())
        finally:
          loop.cancel()
          await asyncio.sleep(0)
          release.set()
          await asyncio.gather(loop, return_exceptions=True)
      self.assertTrue(closed.is_set())
      self.assertFalse(preview.stopping_signal)
      self.assertEqual(calls, ['stop'])

    asyncio.run(check())

  def test_signal_exit_runs_once_and_releases_after_reconnect(self):
    async def check():
      started, release, finished = (asyncio.Event() for _ in range(3))
      calls = []

      async def stop():
        calls.append('stop')
        started.set()
        await release.wait()
        signal.process = None
        finished.set()

      async def refresh():
        if started.is_set() and not release.is_set() and len(calls) == 1:
          self.assertTrue(preview.stopping_signal)

      signal = NS(task=None, process=object(), stop=stop)
      preview = NS(refresh_changed=refresh, last_files=(), stopping_signal=False)
      link = {'connected': False}
      with patch.object(viewer, 'read', return_value=link):
        loop = asyncio.create_task(viewer.preview_loop(preview, signal))
        try:
          await asyncio.wait_for(started.wait(), .5)
          await asyncio.sleep(.09)
          self.assertEqual(calls, ['stop'])
          link.update(connected=True, parked=True, updated=time.monotonic())
          self.assertTrue(preview.stopping_signal)
          release.set()
          await asyncio.wait_for(finished.wait(), .5)
          self.assertFalse(preview.stopping_signal)
          self.assertFalse(loop.done())
        finally:
          release.set()
          loop.cancel()
          await asyncio.gather(loop, return_exceptions=True)

    asyncio.run(check())

  def test_preserved_viewer_uses_one_approach_notice(self):
    markup = viewer.cutin_markup(
      """<strong data-kind="detection" hidden>끼어들기 감지</strong>
      const alert=detected?'끼어들기 감지':approaching?'끼어들기 접근':'';
      const text=current?n.label:speed||alert;
      if(extra.textContent!==secondary)extra.textContent=secondary;
      cutinBadge.dataset.kind=detected?'detection':'approach';
      const kind=text==='끼어들기 접근'?'approach':text==='끼어들기 감지'?'detection':'applied';
      for(const d of f.detections||[]){draw(d);}"""
    )
    self.assertNotIn('끼어들기 감지', markup)
    self.assertIn("const alert=(detected||approaching)?'끼어들기 접근':'';", markup)
    self.assertIn('const text=current?n.label:speed||alert;', markup)
    self.assertIn("cutinBadge.dataset.kind='approach';", markup)
    self.assertIn("const kind=text==='끼어들기 감속'?'braking':text==='끼어들기 접근'?'approach':'applied';", markup)
    self.assertIn("extra.dataset.kind=secondary==='끼어들기 감속'?'braking':'applied';", markup)
    css = Path(viewer.__file__).with_name('status.css').read_text(encoding='utf-8')
    self.assertIn('#targetNotices [data-kind="braking"] { color:#ff4747;', css)
    self.assertEqual(markup.count('window.n16PaintCutinBox?.(boxes,d,f.width)'), 1)

  def test_wide_labels_use_the_visible_band_and_keep_the_legacy_fallback(self):
    markup = viewer.split_markup(viewer.cutin_markup(
      'boxes.scale(w/f.width,h/f.height);for(const d of f.detections||[]){draw(d);}'
    ))
    self.assertEqual(markup.count('let laneMark;'), 1)
    self.assertIn('laneMark=window.n16PaintVirtual?.(', markup)
    self.assertIn('if(!window.n16PaintWideDetections?.(boxes,f,wideTop(f.height),wideEnd(f.height),laneMark))for(', markup)
    self.assertEqual(markup.count('window.n16PaintCutinBox?.(boxes,d,f.width)'), 1)

  def test_detection_is_not_presented_as_braking(self):
    at = time.monotonic()
    observation = {
      'updated': at,
      'state': 'observing',
      'counts': {'observing': 20},
      'current': {'source_ns': 10, 'frame': 25, 'elapsed_ms': 7.0, 'tracks': [{'state': 'confirmed', 'side': 'right'}], 'detections': []},
    }
    link = {'updated': at, 'connected': True, 'application': {}}

    def read(name):
      return observation if name == 'status.json' else link

    with patch.object(viewer, 'read', side_effect=read):
      for state in ('approach', 'entering', 'confirmed'):
        with self.subTest(state=state):
          observation['current']['tracks'][0]['state'] = state
          info = viewer.summary()
          self.assertEqual(info['phase'], 'confirmed' if state == 'confirmed' else 'approach')
          self.assertEqual(info['label'], '끼어들기 접근')
          self.assertFalse(info['control_applied'])
      link['application'] = {
        'supported': True,
        'applied': True,
        'long_active': True,
        'age_ms': 2.0,
        'sourceTimestampNs': 10,
        'commanded_acceleration': -0.3,
        'afterAcceleration': -0.2,
      }
      info = viewer.summary()
      self.assertEqual(info['phase'], 'braking')
      self.assertEqual(info['label'], '끼어들기 감속')
      link['application']['applied'] = False
      link['feedback'] = {'events': [{'kind': 'braking', 'at': at}]}
      info = viewer.summary()
      self.assertEqual(info['label'], '끼어들기 접근')
      self.assertFalse(info['control_applied'])
      self.assertEqual(info['recent_events'], link['feedback']['events'])
      link['application']['applied'] = True
      link['application']['age_ms'] = 200.0
      self.assertEqual(viewer.summary()['phase'], 'confirmed')
      link['application']['age_ms'] = 2.0
      link['application']['commanded_acceleration'] = 0.1
      self.assertFalse(viewer.summary()['control_applied'])
      self.assertTrue(viewer.summary()['acceleration_trim'])
      observation.update(state='no_hud', current=None)
      link['updated'] = at - 10
      self.assertEqual(viewer.summary()['phase'], 'waiting')


if __name__ == '__main__':
  unittest.main()
