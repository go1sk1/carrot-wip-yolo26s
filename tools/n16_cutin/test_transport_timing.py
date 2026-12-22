"""Exercise the actual authenticated exchange without opening a device socket."""

import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest  # noqa: TID251
from unittest.mock import patch  # noqa: TID251

from .comma import Relay
from .transport import Receiver, camera_poll_delay
from .wire import BINARY_V1, N16, SCHEMA, decode_snapshot, encode_snapshot, dumps, mac, atomic, verify


class TestRoadStream(unittest.TestCase):
  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.root = Path(tmp.name)
    self.now = 2_000_000_000
    self.key = b'r' * 32
    self.tx = Relay(self.key, lambda: self.now, self.root / 'measurements')
    self.tx.road_source = SimpleNamespace(latest_road=None)
    self.rx = Receiver(self.key, root=self.root)
    self.rx.session = self.tx.session
    self.rx.post = self.respond
    self.replies = []

  def respond(self, body):
    raw, signature = self.tx.exchange(body, mac(self.key, body))
    self.assertTrue(verify(self.key, raw, signature))
    self.replies.append(decode_snapshot(raw))
    response = SimpleNamespace(status=200, read=lambda _: raw, getheader=lambda _: signature)
    self.rx.connection = SimpleNamespace(getresponse=lambda: response, close=lambda: None)

  def image(self, i, lag=40_000_000):
    stamp = self.now - lag
    return dict(frame=i, capture_ns=stamp, capture_time=stamp * 1e-9, width=384, height=240, jpeg='YQ==')

  def publish(self, cameras, dual=False):
    self.tx.dual_camera = dual
    self.tx.publish(dict(sent=self.now * 1e-9, version=1, n16_ready=True, preview_only=False, cameras=cameras,
                         dual_camera=dual, road_stream=True, road_view=False), {}, {})

  def test_wide_stats_distinguish_capture_and_delivery_gaps_and_reset(self):
    packet = {'cameras': {'wide': self.image(1)}}
    self.rx.publish_video(packet, self.now, 2.)
    self.rx.publish_video(packet, self.now, 2.01)
    self.now += 100_000_000
    self.rx.publish_video({'cameras': {'wide': self.image(2, 90_000_000)}}, self.now, 2.12)
    self.assertEqual(self.rx.wide_stats, dict(frames=2, invalid_or_repeat=1, max_gap_ms=120., max_capture_gap_ms=50., gaps_90ms=1))
    self.assertEqual(self.rx.exchange()['wide_video']['frames'], 2)
    self.tx.reset_session(self.now, N16)
    self.assertEqual(self.rx.exchange()['wide_video'], {})

  def test_binary_roundtrip_preserves_legacy_and_cached_inputs(self):
    wide, road = self.image(1), dict(self.image(1), jpeg='AQI=')
    data = dict(cameras=dict(wide=wide, road=road, road_preview=road), events={'a': b'\x00\xff', 'b': b'abc'})
    reply = dict(snapshot=data, road_frame=road)
    legacy = encode_snapshot(reply)
    raw = encode_snapshot(reply, True)
    self.assertTrue(raw.startswith(BINARY_V1))
    self.assertEqual(decode_snapshot(raw), json.loads(legacy))
    self.assertEqual(decode_snapshot(legacy), json.loads(legacy))
    self.assertEqual(data['events']['a'], b'\x00\xff')
    self.assertEqual(road['jpeg'], 'AQI=')
    self.assertEqual(encode_snapshot(reply), legacy)
    for bad in (raw[:-1], raw + b'x', raw[:7], raw.replace(b'"a":2', b'"a":0'), raw.replace(b'"a":2', b'"a":9')):
      with self.assertRaises(ValueError):
        decode_snapshot(bad)
    self.assertFalse(verify(self.key, raw[:-1] + b'x', mac(self.key, raw)))

  def test_binary_requires_opt_in_and_does_not_expand_legacy_budget(self):
    self.publish({'wide': self.image(7)})
    self.tx.snapshot['events'] = {'modelV2': b'a' * 12000}
    body = dumps({'request_id': 'a' * 32})
    legacy, signature = self.tx.exchange(body, mac(self.key, body))
    self.assertTrue(verify(self.key, legacy, signature))
    self.assertIn('modelV2', json.loads(legacy)['snapshot']['events'])
    link = self.rx.exchange()
    self.assertTrue(link['binary_v1'] and link['binary_response'])
    self.assertLess(link['response_bytes'], len(legacy))
    data = dict(snapshot=dict(events={'model': b'a' * 210000}))
    self.assertEqual(encode_snapshot(data, True), encode_snapshot(data))

  def test_local_sequence_tracks_deliveries_separately_from_relay(self):
    from .transport import HEADER
    for i in range(1, 4):
      self.now += 50_000_000
      self.publish({'wide': self.image(i)})
      if i == 2:
        continue
      self.rx.exchange()
      link = json.loads((self.root / 'input.packet').read_bytes()[HEADER.size:])['cutin_link']
      self.assertEqual(link['snapshot_seq'], i)
      self.assertEqual(link['mailbox_seq'], 1 if i == 1 else 2)
      self.assertNotIn('mailbox_seq', self.replies[-1]['snapshot'])

  def test_signed_road_only_and_stalled_wide_keep_distinct_clocks(self):
    from . import viewer
    feed = viewer.RoadFeed()
    cursor = ''
    with patch.object(viewer, 'RUNTIME', self.root):
      for i in range(1, 21):
        self.now += 50_000_000
        self.tx.road_source.latest_road = self.image(300+i)
        if i == 5:
          self.publish({'wide': self.image(17)})
        self.rx.exchange()
        self.assertTrue(self.rx.road_stream)
        item = feed.next_frame(cursor)
        self.assertEqual(item['frame']['source_frame_id'], 300+i)
        cursor = item['cursor']
        self.assertIsNone(feed.next_frame(cursor))
        if i < 5:
          self.assertFalse((self.root/'input.packet').exists())
          self.assertFalse((self.root/'video.json').exists())
      self.assertEqual(self.rx.video_frames, 1)
      self.assertEqual(self.rx.road_stats['frames'], 20)
      self.assertFalse(self.tx.receipt.pairs)
      self.assertFalse((self.root/'measurements').exists())
      self.assertEqual(self.tx.display_until, 0)
      self.rx.exchange()
      self.assertNotIn('road_frame', self.replies[-1])
      self.assertEqual(self.rx.road_stats['frames'], 20)
      atomic(self.root/'link.json', dumps(dict(updated=time.monotonic(), connected=True, session='new', road_stream=True)))
      self.assertIsNone(feed.next_frame(''))

  def test_late_result_has_one_separate_delivery_for_the_same_picture(self):
    from . import viewer
    feed = viewer.RoadFeed()
    self.tx.road_source.latest_road = self.image(30)
    self.rx.exchange()
    with patch.object(viewer, 'RUNTIME', self.root):
      first = feed.next_frame('', updates=True)
      cursor = first['cursor']
      self.assertIsNone(first['frame']['road_display'])
      self.assertIsNone(feed.next_frame(cursor, updates=True))
      image = first['frame']['road_video']
      road = dict(frame=30, capture_ns=image['capture_ns'], received=time.monotonic(), session=self.rx.session,
                  independent=True, detections=[dict(box=[.1,.2,.4,.5], confidence=.9, kind=2)])
      for change in [dict(frame=29, capture_ns=image['capture_ns']-50_000_000), dict(capture_ns=image['capture_ns']-1),
                     dict(session='other'), dict(received=time.monotonic()-.26)]:
        atomic(self.root/'status.json', dumps(dict(road_display=dict(road, **change))))
        self.assertIsNone(feed.next_frame(cursor, updates=True))
      atomic(self.root/'status.json', dumps(dict(road_display=road)))
      self.assertIsNone(feed.next_frame(cursor))  # Old clients expect an image.
      late = feed.next_frame(cursor, updates=True)
      self.assertTrue(late['frame']['marks_only'])
      self.assertNotIn('road_video', late['frame'])
      self.assertEqual(late['frame']['capture_ns'], image['capture_ns'])
      self.assertEqual(late['frame']['road_display']['frame'], 30)
      self.assertGreaterEqual(late['age_ms'], first['age_ms'])
      self.assertIsNone(feed.next_frame(late['cursor'], updates=True))
      self.now += 50_000_000
      self.tx.road_source.latest_road = self.image(31)
      self.rx.exchange()
      newer = feed.next_frame(cursor, updates=True)
      self.assertEqual(newer['frame']['road_video']['frame'], 31)
      self.assertFalse((self.root/'outbound.json').exists())

  def test_no_view_no_wide_road_input_cannot_create_a_pair(self):
    from .transport import HEADER
    self.tx.road_source.latest_road = self.image(90)
    self.rx.exchange()
    self.publish({})
    self.rx.exchange()
    packet = json.loads((self.root/'input.packet').read_bytes()[HEADER.size:])
    self.assertEqual(packet['display_road']['frame'], 90)
    self.assertFalse(packet['road_view'])
    self.assertFalse(packet['cameras'])
    self.assertFalse(self.tx.receipt.issued)
    self.assertFalse(self.tx.receipt.pairs)
    self.publish({'wide': self.image(998)})
    self.rx.exchange()
    packet = json.loads((self.root/'input.packet').read_bytes()[HEADER.size:])
    self.assertNotIn('display_road', packet)
    self.assertNotIn('road', packet['cameras'])

  def test_native_crop_negotiation_preserves_camera_grants_and_inputs(self):
    from .transport import HEADER

    def deliver(i, size=8, *, valid=True):
      cam = self.image(i)
      stamp = cam['capture_ns']
      channel = [stamp, .5, .48, 22., 14.]
      crop = {'frame': i, 'capture_ns': stamp if valid else stamp-1, 'camera': 'road', 'jpeg': 'A'*size}
      detail = {'frame': i, 'track': 7, 'scan': stamp-10_000_000, 'distance': 29., 'speed': 0., 'road': channel, 'wide': channel, 'sample': crop}
      self.tx.dual_camera = True
      self.tx.publish({'sent': self.now*1e-9, 'version': 1, 'n16_ready': True, 'preview_only': False, 'road_view': True,
                           'cameras': {'wide': cam, 'road': cam}, 'dual_camera': True, 'road_stream': True}, {}, {}, detail)
      self.rx.exchange()
      self.now += 50_000_000
      snapshot = self.replies[-1]['snapshot']
      self.assertTrue(snapshot['pair_entry'])
      self.assertEqual(set(snapshot['cameras']), {'wide', 'road'})
      self.assertNotIn('detail_v1', snapshot)
      raw = (self.root/'input.packet').read_bytes()[HEADER.size:]
      self.assertNotIn('detail_v1', json.loads(raw))
      self.assertNotIn(b'"sample"', raw)
      return self.replies[-1]

    self.assertNotIn('detail_v1', deliver(4))
    self.rx.view_check = self.rx.view_until = self.rx.clock()+1.
    self.assertIn('detail_v1', deliver(8))
    file = self.root/'detail-crop.json'
    original = file.read_bytes()
    self.assertEqual(json.loads(original)['frame'], 8)
    self.assertEqual(json.loads((self.root/'detail-focus.json').read_bytes())['frame'], 8)
    self.assertIn('detail_v1', deliver(12, valid=False))
    self.assertEqual(file.read_bytes(), original)
    with patch('tools.n16_cutin.comma.MAX_SNAPSHOT', 4900):
      self.assertNotIn('detail_v1', deliver(16, 9500))
    self.assertEqual(file.read_bytes(), original)
    self.assertEqual(self.rx.road_stats['frames'], 4)
    self.assertEqual(self.rx.received, 4)
    self.assertFalse((self.root/'measurements').exists())

  def test_strict_pair_reuses_one_image_and_budget_protects_primary(self):
    cam = self.image(11)
    self.tx.road_source.latest_road = cam
    self.publish({'wide': cam, 'road': cam}, dual=True)
    self.rx.exchange()
    reply = self.replies[-1]
    self.assertNotIn('road_frame', reply)
    self.assertTrue(reply['snapshot']['pair_entry'])
    self.assertEqual(len(self.tx.receipt.pairs), 1)
    self.assertEqual(self.rx.road_stats['frames'], 1)
    self.now += 50_000_000
    self.tx.road_source.latest_road = dict(self.image(78), jpeg='A'*9000)
    self.publish({'wide': self.image(12)}, dual=True)
    with patch('tools.n16_cutin.comma.MAX_SNAPSHOT', 4500):
      self.rx.exchange()
    reply = self.replies[-1]
    self.assertNotIn('road_frame', reply)
    self.assertEqual(set(reply['snapshot']['cameras']), {'wide'})
    self.assertFalse(reply['snapshot'].get('pair_entry'))

  def test_switch_drops_old_images_but_allows_new_timing_without_wide(self):
    from .transport import HEADER
    retired = self.image(40)
    self.tx.road_source.latest_road = retired
    self.rx.exchange()
    self.tx.camera_floor = self.now
    for i in (1, 2):
      self.now += 50_000_000
      if i == 2:
        self.tx.road_source.latest_road = self.image(108)
      self.tx.publish(dict(sent=self.now * 1e-9, version=1, n16_ready=True, preview_only=False, road_stream=True,
                           mono=dict(modelV2=self.now-1_000_000), cameras=dict(wide=retired, road=retired)), {}, {})
      self.rx.exchange()
      packet = json.loads((self.root/'input.packet').read_bytes()[HEADER.size:])
      self.assertFalse(packet['cameras'])
      self.assertEqual(packet.get('display_road',{}).get('frame'), None if i == 1 else 108)
      self.assertFalse(self.tx.receipt.issued)
      self.assertFalse(self.tx.receipt.pairs)

  def test_live_video_full_rate_but_no_backlog_for_observer(self):
    from .transport import HEADER
    samples = []
    for i in range(1, 21):
      self.now += 50_000_000
      self.tx.road_source.latest_road = self.image(i)
      self.publish({})
      self.rx.exchange()
      sample = json.loads((self.root/'input.packet').read_bytes()[HEADER.size:])
      if 'display_road' in sample:
        samples.append(sample['display_road']['frame'])
    self.assertEqual(samples, [1,5,9,13,17])
    self.assertEqual(self.rx.road_stats['frames'], 20)

  def test_road_cannot_replay_stale_corrupt_or_pre_switch_images(self):
    for lag in (-1, 200_000_000):
      self.tx.road_source.latest_road = self.image(3, lag)
      self.rx.exchange()
      self.assertNotIn('road_frame', self.replies[-1])
    self.tx.camera_floor = self.now - 39_000_000
    self.tx.road_source.latest_road = self.image(4)
    self.rx.exchange()
    self.assertNotIn('road_frame', self.replies[-1])
    for change in (dict(width=640), dict(jpeg='x'*27309), dict(frame=-2)):
      self.tx.road_source.latest_road = dict(self.image(8, 10_000_000), **change)
      self.rx.exchange()
    self.assertFalse((self.root/'road-video.json').exists())
    self.assertEqual(self.rx.road_stats['frames'], 0)


class TestCameraPollTiming(unittest.TestCase):
  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.now = 1.0
    self.rx = Receiver(b'k' * 32, root=Path(tmp.name), clock=lambda: self.now)
    self.rx.session = 'a' * 32
    self.rx.post = self.respond
    self.calls = []
    self.frame = 1
    self.session = self.rx.session

  def respond(self, body):
    request = json.loads(body)
    self.calls.append(request)
    ns = round(self.now * 1e9)
    frame = dict(frame=self.frame, capture_ns=ns - 45_000_000, width=384, height=240, jpeg='AA==')
    packet = dict(n16_ready=True, sent=self.now - .001, mono={'modelV2': ns - 4_000_000}, cameras={'wide': frame})
    fresh = request['snapshot'] and request['snapshot_since'] != self.frame
    data = dumps(dict(schema=SCHEMA, model=N16, request_id=request['request_id'], session=self.session,
                      now_ns=ns, snapshot=packet if fresh else None, snapshot_seq=self.frame,
                      camera_unchanged=not fresh, parked=False))
    response = SimpleNamespace(status=200, read=lambda _: data, getheader=lambda _: mac(self.rx.key, data))
    self.rx.connection = SimpleNamespace(getresponse=lambda: response, close=lambda: None)

  def test_early_writes_keep_original_poll_deadline(self):
    self.rx.step()
    self.assertAlmostEqual(self.rx.next_poll, 1.026)
    self.now = 1.008
    self.rx.step()
    self.assertEqual(len(self.calls), 1)
    self.rx.root.joinpath('outbound.json').write_bytes(dumps(dict(session=self.session, available=False)))
    self.rx.step()
    self.assertFalse(self.calls[-1]['snapshot'])
    self.assertIs(self.calls[-1]['result']['available'], False)
    self.now = 1.024
    self.rx.root.joinpath('settings.json').write_bytes(dumps({'id': 'test'}))
    self.rx.step()
    self.assertEqual(self.calls[-1]['settings'], {'id': 'test'})
    self.assertAlmostEqual(self.rx.next_poll, 1.026)
    self.now = 1.027
    self.rx.step()
    self.assertTrue(self.calls[-1]['snapshot'])
    self.assertAlmostEqual(self.rx.next_poll, 1.032)
    self.assertEqual(self.rx.video_frames, 1)

  def test_interrupted_enable_is_not_retried_even_after_a_brief_disconnect(self):
    self.rx.step()
    request = dict(id='b'*32, enabled=True, expected=False, session=self.session, sample_ns=self.rx.last_comma_ns)
    path = self.rx.root / 'settings.json'
    path.write_bytes(dumps(request))
    self.now += .005
    def timeout(body):
      raise TimeoutError

    self.rx.post = timeout
    self.rx.step()
    self.rx.post = self.respond
    for _ in range(3):
      self.now += .05
      self.rx.step()
      self.assertIsNone(self.calls[-1]['settings'])
      ack = json.loads((self.rx.root/'link.json').read_bytes())['settings_ack']
      self.assertEqual(ack['id'], request['id'])
      self.assertFalse(ack['ok'])
    fresh = dict(request, id='c'*32, sample_ns=self.rx.last_comma_ns)
    path.write_bytes(dumps(fresh))
    self.rx.step()
    self.assertEqual(self.calls[-1]['settings'], fresh)

  def test_no_slowdown_on_reconnect_replay_or_error(self):
    self.rx.step()
    self.now += .05
    self.session = 'b' * 32
    self.frame += 1
    self.rx.step()
    self.assertAlmostEqual(self.rx.next_poll, self.now + .005)
    self.now += .05
    self.frame += 1
    self.rx.step()
    self.assertAlmostEqual(self.rx.next_poll, self.now + .026)
    self.now += .008
    self.rx.root.joinpath('settings.json').write_bytes(dumps({'id': 'test'}))
    def timeout(body):
      raise TimeoutError

    self.rx.post = timeout
    self.assertEqual(self.rx.step(), .005)
    self.assertEqual(self.rx.next_poll, 0)
    self.assertFalse((self.rx.root / 'input.packet').exists())
    self.rx.post = self.respond
    self.now += .005
    self.frame += 1
    self.rx.step()
    self.assertAlmostEqual(self.rx.next_poll, self.now + .005)
    self.now += .01
    self.rx.snapshot_seq = None
    self.rx.last_video_ns = round(self.now * 1e9) - 45_000_000
    self.rx.step()
    self.assertAlmostEqual(self.rx.next_poll, self.now + .005)

  def test_late_unverified_or_malformed_input_never_adds_delay(self):
    valid = dict(sent=1.0, n16_ready=True, mono={'modelV2': 995_000_000})
    self.assertAlmostEqual(camera_poll_delay(valid, 1_000_000_000), .025)
    self.assertAlmostEqual(camera_poll_delay(dict(sent=1., preview_only=True), 1_003_000_000), .027)
    self.assertEqual(camera_poll_delay(valid, 1_055_000_000), 0)
    for changes in (dict(n16_ready=False), dict(mono=None), dict(mono={'modelV2': True}),
                    dict(mono={'modelV2': 1_000_000_001}), dict(sent=1.001), dict(sent=float('nan'))):
      self.assertEqual(camera_poll_delay(dict(valid, **changes), 1_000_000_000), 0)
