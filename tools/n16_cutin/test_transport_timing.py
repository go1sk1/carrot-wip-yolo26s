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

  def separate(self):
    self.rx.start_returns()
    channel = self.rx.returns
    self.addCleanup(channel.stop)
    self.posted = []

    def send(body):
      raw, signature = self.tx.exchange(body, mac(self.key, body))
      self.posted.append(body)
      response = SimpleNamespace(status=200, read=lambda _: raw, getheader=lambda _: signature)
      channel.connection = SimpleNamespace(getresponse=lambda: response, close=lambda: None)

    channel.post = send
    return channel

  def result(self, frame):
    return dict(schema=SCHEMA, session=self.tx.session, model=N16, frame=frame, camera='wide',
                source_ns=self.image(frame)['capture_ns'], available=True, entries=[], empty_reason='no_track')

  def wait_for(self, check):
    until = time.monotonic()+1.
    while time.monotonic() < until:
      if check():
        return
      time.sleep(.002)
    self.fail('Result worker did not respond')

  def test_result_uses_second_connection_while_camera_is_waiting(self):
    channel = self.separate()
    self.publish({'wide': self.image(61), 'road': self.image(61)}, dual=True)
    self.rx.exchange()
    self.assertTrue(channel.status()['active'])
    before = (self.root/'input.packet').read_bytes()
    result = self.result(61)

    def stalled(body):
      self.assertIsNone(json.loads(body)['result'])
      atomic(self.root/'outbound.json', dumps(result))
      self.wait_for(lambda: channel.replies == 1)
      self.respond(body)

    self.rx.post = stalled
    self.rx.exchange()
    self.assertEqual((self.root/'input.packet').read_bytes(), before)
    self.assertEqual(json.loads((self.root/'measurements').read_bytes())['source_ns'], result['source_ns'])
    self.assertTrue(self.tx.road_stream)
    self.assertEqual(len(self.posted), 1)
    self.assertFalse(json.loads(self.posted[0])['snapshot'])
    self.assertEqual(self.tx.receipt.previous, result['source_ns'])
    self.rx.post = self.respond
    self.rx.exchange()
    self.assertEqual(len(self.posted), 1)
    # The next camera exchange does not make the old result reusable.
    raw = self.posted[0]
    with self.assertRaises(ValueError):
      self.tx.exchange(raw, mac(self.key, raw))

  def test_result_socket_rejects_settings_owner_mismatch_and_previous_session(self):
    channel = self.separate()
    self.publish({'wide': self.image(42)})
    self.rx.exchange()
    request = dict(session=self.tx.session, request_id='d'*32, result=self.result(42),
                   snapshot=False, return_v1=channel.owner, return_seq=1, pair_entry=True)
    for change in ({'settings': {}}, {'approach': {}}, {'return_v1': 'z'*32},
                   {'snapshot': True}, {'return_seq': 0}, {'return_seq': True}):
      raw = dumps(dict(request, **change))
      with self.assertRaises(ValueError):
        self.tx.exchange(raw, mac(self.key, raw))
    self.assertFalse((self.root/'measurements').exists())
    self.tx.reset_session(self.now, N16)
    raw = dumps(request)
    with self.assertRaises(ValueError):
      self.tx.exchange(raw, mac(self.key, raw))
    self.assertEqual(self.tx.return_seq, 0)

  def test_lost_result_ack_never_replays_and_primary_falls_back(self):
    channel = self.separate()
    self.publish({'wide': self.image(30)})
    self.rx.exchange()
    old = channel.owner
    post = channel.post

    def lost(body):
      post(body)
      raise TimeoutError('ack lost')

    channel.post = lost
    atomic(self.root/'outbound.json', dumps(self.result(30)))
    self.wait_for(lambda: channel.errors == 1)
    self.rx.exchange()
    self.assertIsNone(self.tx.return_owner)
    self.assertFalse(channel.status()['active'])
    self.assertEqual(len(self.posted), 1)
    self.assertNotEqual(old, channel.owner)
    self.now += 50_000_000
    self.publish({'wide': self.image(31)})
    self.rx.exchange()
    atomic(self.root/'outbound.json', dumps(self.result(31)))
    self.rx.exchange(False)
    self.assertEqual(json.loads((self.root/'measurements').read_bytes())['frame'], 31)
    self.assertEqual(len(self.posted), 1)
    channel.post = post
    channel.retry_at = 0.
    self.rx.exchange()
    self.assertTrue(channel.status()['active'])
    self.assertEqual(self.rx.reconnects, 0)

  def test_older_relay_keeps_results_inline(self):
    channel = self.separate()

    def legacy(body):
      req = json.loads(body)
      req.pop('return_offer', None)
      self.respond(dumps(req))

    self.rx.post = legacy
    self.publish({'wide': self.image(45)})
    self.rx.exchange()
    self.assertFalse(channel.status()['active'])
    atomic(self.root/'outbound.json', dumps(self.result(45)))
    self.rx.exchange(False)
    self.assertEqual(json.loads((self.root/'measurements').read_bytes())['frame'], 45)
    self.assertIsNone(channel.thread.ident)

  def test_idle_result_socket_and_bad_signature(self):
    channel = self.separate()
    self.publish({'wide': self.image(8)})
    self.rx.exchange()
    closed = []
    channel.connection = SimpleNamespace(close=lambda: closed.append(True))
    channel.last_use = self.rx.clock() - .4
    self.wait_for(lambda: closed)
    def broken(body):
      self.posted.append(body)
      response = SimpleNamespace(status=200, read=lambda _: b'{}', getheader=lambda _: '0'*64)
      channel.connection = SimpleNamespace(getresponse=lambda: response, close=lambda: None)
    channel.post = broken
    atomic(self.root/'outbound.json', dumps(self.result(8)))
    self.wait_for(lambda: channel.errors == 1)
    self.assertEqual(channel.replies, 0)
    self.assertFalse((self.root/'measurements').exists())

  def test_direct_input_preserves_authenticated_images_and_events(self):
    from .snapshot import camera_payload, input_bytes, read_packet
    self.rx.direct = True
    self.tx.dual_camera = True
    wide, road = self.image(23), dict(self.image(23), jpeg='Yg==')
    wide.update(width=640, height=400, source_width=1928, source_height=1208)
    packet = dict(sent=self.now * 1e-9, version=1, n16_ready=True, preview_only=False, events={'modelV2': b'\0\1'},
                  cameras={'wide': wide, 'road': road}, dual_camera=True, road_stream=True, road_view=False)
    self.tx.publish(packet, {}, {})
    self.rx.exchange()
    incoming = self.root / 'input.packet'
    raw = incoming.read_bytes()
    self.assertTrue(raw[8:].startswith(BINARY_V1))
    received, decoded = read_packet(incoming)
    self.assertEqual(decoded['cutin_link']['received'], received)
    self.assertEqual(decoded['cutin_link']['session'], self.tx.session)
    self.assertEqual(decoded['events']['modelV2'], b'\0\1')
    for name, blob in (('wide', b'a'), ('road', b'b')):
      cam = decoded['cameras'][name]
      self.assertEqual(cam['jpeg'], blob)
      self.assertEqual(camera_payload(cam, cam['capture_time']), (blob, cam['capture_ns']))
    self.assertEqual(json.loads((self.root / 'video.json').read_bytes())['frame']['jpeg'], 'YQ==')
    self.assertEqual(json.loads((self.root / 'road-video.json').read_bytes())['road_video']['jpeg'], 'Yg==')
    self.assertEqual(input_bytes('Yg=='), b'b')
    self.assertEqual(input_bytes(b'Yg=='), b'b')
    self.assertEqual(input_bytes(decoded['events']['modelV2']), b'\0\1')
    with self.assertRaises(ValueError):
      input_bytes(b'Yg==#')
    self.assertEqual(self.rx.transfer_counts['native_inputs'], 1)
    with self.assertRaises(ValueError):
      input_bytes('Yg==#')
    for broken in (raw[:-1], raw + b'\0'):
      incoming.write_bytes(broken)
      with self.assertRaises(ValueError):
        read_packet(incoming)
    self.assertEqual(wide['jpeg'], 'YQ==')

  def test_direct_input_preserves_json_and_preview_formats(self):
    from .snapshot import read_packet
    self.rx.direct = True
    image = self.image(1)
    p = dict(sent=self.now * 1e-9, version=1, n16_ready=False, preview_only=True,
             cameras={'wide': image}, events={'modelV2': b'\xff'})
    self.tx.publish(p, {}, {})
    self.rx.exchange()
    incoming = self.root / 'input.packet'
    self.assertFalse(incoming.read_bytes()[8:].startswith(BINARY_V1))
    self.assertEqual(read_packet(incoming)[1]['cameras']['wide']['jpeg'], 'YQ==')
    legacy = dumps({'snapshot': {'version': 1, 'n16_ready': True, 'preview_only': False, 'cameras': {'wide': image}}})
    self.assertEqual(decode_snapshot(legacy, native=True), decode_snapshot(legacy))

  def test_direct_input_rejects_bad_signature_and_forgets_failed_link(self):
    self.rx.direct = True
    self.publish({'wide': self.image(1)})
    self.rx.exchange()
    incoming = self.root / 'input.packet'
    self.assertTrue(incoming.is_file())
    def rejected(body):
      self.respond(body)
      self.rx.connection.getresponse().getheader = lambda name: '0' * 64
    self.rx.post = rejected
    self.rx.step()
    self.assertEqual(self.rx.failures, 1)
    self.assertFalse(incoming.exists())

  def test_native_fields_keep_display_and_timing_records_separate(self):
    from .transport import detector_packet
    p = dict(version=1, n16_ready=True, preview_only=False, road_view=True, dual_camera=False,
             cameras={'wide': self.image(4), 'road_preview': self.image(4)}, center_v1=self.image(4))
    data = encode_snapshot(dict(snapshot=p, timing_v1={'events': {'modelV2': b'x'}}), binary=True)
    v = decode_snapshot(data, native=True)
    self.assertEqual(v['timing_v1']['events']['modelV2'], 'eA==')
    self.assertEqual(v['snapshot']['center_v1']['jpeg'], 'YQ==')
    sample = detector_packet(v['snapshot'])
    self.assertEqual(sample['display_road']['jpeg'], 'YQ==')
    self.assertNotIn('road', sample['cameras'])
    self.assertNotIn('road_preview', sample['cameras'])
    self.assertEqual(sample['cameras']['wide']['jpeg'], b'a')

  def expect_late(self, *, parked=True, active_view=True, detailed=False):
    self.tx.parked = lambda: parked
    self.rx.clock = lambda: self.now * 1e-9
    self.rx.view_check = self.rx.clock() + 10
    self.rx.view_until = self.rx.view_check if active_view else 0
    self.tx.dual_camera = True
    self.tx.publish({'sent': self.now * 1e-9, 'n16_ready': not parked, 'preview_only': parked, 'cameras': {'wide': self.image(41), 'road': self.image(41)},
                         'mono': {'modelV2': self.now}, 'dual_camera': True, 'road_stream': True, 'road_view': active_view}, {}, {})
    self.rx.step()
    self.now += 50_000_000
    wide = self.image(42)
    self.tx.publish({'sent': self.now * 1e-9, 'n16_ready': not parked, 'preview_only': parked, 'cameras': {'wide': wide},
                         'mono': {'modelV2': self.now}, 'dual_camera': True, 'road_stream': True, 'road_view': active_view, 'road_omitted': detailed}, {}, {})
    self.rx.step()
    self.tx.road_source.latest_road = dict(wide)
    self.now += 12_000_000
    result = {'session': self.rx.session, 'source_ns': wide['capture_ns'], 'frame': 42, 'camera': 'wide', 'available': False, 'preview_only': parked}
    atomic(self.root / 'outbound.json', dumps(result))
    return result

  def test_late_ack_never_republishes_wide_or_moves_the_camera_deadline(self):
    self.expect_late()
    deadline = self.rx.next_poll
    self.assertEqual(len(self.replies), 2)
    original = [(name, (self.root / name).read_bytes()) for name in ('input.packet', 'video.json')]
    self.rx.step()
    self.assertEqual(len(self.replies), 3)
    reply = self.replies[-1]
    self.assertIsNone(reply['snapshot'])
    self.assertFalse(reply['camera_polled'])
    self.assertEqual(reply['road_frame']['frame'], 42)
    self.assertEqual(self.rx.next_poll, deadline)
    self.assertEqual(json.loads((self.root / 'road-video.json').read_bytes())['road_video']['frame'], 42)
    self.assertEqual(self.rx.video_frames, 2)
    self.assertFalse(self.tx.receipt.pairs)
    for name, data in original:
      self.assertEqual(data, (self.root / name).read_bytes())
    self.now += 3_000_000
    self.rx.step()
    self.assertEqual(len(self.replies), 3)
    self.now += 20_000_000
    self.rx.step()
    self.assertTrue(self.replies[-1]['camera_polled'])
    self.assertNotIn('road_frame', self.replies[-1])

  def test_late_ack_viewer_only_even_with_live_model(self):
    self.expect_late(parked=False)
    issued = dict(self.tx.receipt.issued)
    pairs = dict(self.tx.receipt.pairs)
    self.rx.step()
    self.assertEqual(self.replies[-1]['road_frame']['frame'], 42)
    self.assertIsNone(self.replies[-1]['snapshot'])
    self.assertEqual(issued, self.tx.receipt.issued)
    self.assertEqual(pairs, self.tx.receipt.pairs)
    self.assertNotIn(self.tx.road_source.latest_road['capture_ns'], pairs)

  def test_late_ack_no_viewer(self):
    self.expect_late(active_view=False)
    self.rx.step()
    self.assertNotIn('road_frame', self.replies[-1])

  def test_late_ack_size_hold(self):
    self.expect_late(detailed=True)
    self.rx.step()
    self.assertNotIn('road_frame', self.replies[-1])

  def test_late_ack_wrong_frame(self):
    self.expect_late()
    self.tx.road_source.latest_road['frame'] += 1
    self.rx.step()
    self.assertNotIn('road_frame', self.replies[-1])

  def test_late_ack_wrong_exposure(self):
    self.expect_late()
    self.tx.road_source.latest_road['capture_ns'] += 8_000_001
    self.rx.step()
    self.assertNotIn('road_frame', self.replies[-1])

  def test_late_ack_dropped_at_deadline(self):
    self.expect_late()
    self.now += 13_000_000
    self.rx.step()
    self.assertNotIn('road_frame', self.replies[-1])

  def test_late_ack_changed_snapshot(self):
    self.expect_late()
    self.tx.snapshot_seq += 1
    self.rx.step()
    self.assertNotIn('road_frame', self.replies[-1])

  def test_late_ack_wrong_result(self):
    result = self.expect_late()
    atomic(self.root / 'outbound.json', dumps(dict(result, source_ns=result['source_ns'] - 1)))
    self.rx.step()
    self.assertNotIn('road_frame', self.replies[-1])

  def test_independent_clocks_are_local_to_their_own_exposures(self):
    self.expect_late()
    wide = json.loads((self.root / 'video.json').read_bytes())
    self.assertEqual(wide['reply_ns'], self.now - 12_000_000)
    self.assertEqual(wide['sent'], (self.now - 12_000_000) * 1e-9)
    self.rx.step()
    road = json.loads((self.root / 'road-video.json').read_bytes())
    self.assertEqual(road['reply_ns'], self.now)
    self.assertNotIn('sent', road)
    self.assertNotIn('reply_ns', self.tx.snapshot)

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

  def test_native_viewer_gets_every_header_without_a_second_jpeg_or_grant(self):
    from .snapshot import read_packet
    for direct in (False, True):
      self.rx.direct = direct
      for i in range(1, 13):
        self.now += 50_000_000
        index = i + 12 * direct
        self.tx.road_source.latest_road = dict(self.image(index), source_width=1928, source_height=1208)
        self.publish({'wide': self.image(index)})
        self.tx.snapshot.update(road_view=True, view_paused=False)
        self.rx.exchange()
        _, packet = read_packet(self.root / 'input.packet')
        headers = packet['native_road_headers']
        self.assertEqual([h['frame'] for h in headers], [index, index-1] if index > 1 else [1])
        self.assertEqual(headers[0]['capture_ns'], self.now - 40_000_000)
        self.assertEqual(headers[0]['source_width'], 1928)
        self.assertFalse(any('jpeg' in h for h in headers))
        self.assertNotIn('display_road', packet)
        self.assertEqual(set(packet['cameras']), {'wide'})
        self.assertFalse(self.tx.receipt.pairs)
    sample = dict(self.tx.snapshot)
    cutoff = headers[1]['capture_ns']
    self.assertEqual(self.rx.observer_input(dict(sample, road_floor=cutoff))['native_road_headers'], headers[:1])
    self.assertEqual(self.rx.observer_input(dict(sample, sent=sample['sent']+.16))['native_road_headers'], [])
    for field, value in (('dual_camera', True), ('preview_only', True), ('view_paused', True),
                         ('n16_ready', False), ('road_stream', False), ('road_view', False)):
      self.assertNotIn('native_road_headers', self.rx.observer_input(dict(sample, **{field: value})))

  def test_previous_native_marks_do_not_consume_the_next_jpeg_or_its_own_result(self):
    from . import viewer
    feed = viewer.RoadFeed()
    now = time.monotonic()
    link = dict(connected=True, session='session', updated=now, road_stream=True,
                parked=False, driving_model=N16, dual_camera=False)
    def photo(i):
      return dict(frame=i, capture_ns=i * 50_000_000, jpeg='YQ==')
    def publish(i):
      road = dict(photo(i), native_only=True, independent=True, session='session', received=now,
                  detections=[], native_lead_m=18., native_lead_point=[194,145])
      atomic(self.root/'status.json', dumps(dict(road_display=road, road_turning=False, updated=now)))
    def image(i):
      atomic(self.root/'road-video.json', dumps(dict(session='session', received=now, road_video=photo(i))))
    with patch.object(viewer, 'RUNTIME', self.root):
      atomic(self.root/'link.json', dumps(link))
      image(20)
      first = feed.next_frame('', updates=True)
      image(21)
      second = feed.next_frame(first['cursor'], updates=True)
      publish(20)
      late = feed.next_frame(second['cursor'], updates=True)
      self.assertIsNone(late['frame']['road_display'])
      self.assertTrue(late['frame']['marks_only'])
      self.assertNotIn('road_video', late['frame'])
      prior = late['frame']['previous_native']
      self.assertEqual((prior['frame'], prior['capture_ns'], prior['age_ms']), (20, 1_000_000_000, 50))
      self.assertIsNone(feed.next_frame(late['cursor'], updates=True))
      bundled = feed.next_frame(first['cursor'], updates=True)
      self.assertEqual(bundled['frame']['previous_native'], prior)
      self.assertEqual(bundled['frame']['road_video'], photo(21))
      publish(21)
      exact = feed.next_frame(late['cursor'], updates=True)
      self.assertEqual(exact['frame']['road_display']['frame'], 21)
      self.assertNotIn('previous_native', exact['frame'])
      image(22)
      next_image = feed.next_frame(exact['cursor'], updates=True)
      self.assertNotIn('previous_native', next_image['frame'])
      self.assertIsNone(feed.next_frame(next_image['cursor'], updates=True))
      image(23)
      self.assertNotIn('previous_native', feed.next_frame(next_image['cursor'], updates=True)['frame'])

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


class TestLocalDisplayTiming(unittest.TestCase):
  def test_bounded_match_only_on_existing_viewer_origin(self):
    from . import viewer
    from .snapshot import screen_timing
    with tempfile.TemporaryDirectory() as folder, patch.object(viewer, 'RUNTIME', Path(folder)), patch.object(time, 'monotonic', return_value=10.):
      video = Path(folder) / 'screen-timing.json'
      link = Path(folder) / 'link.json'
      session = 'a' * 32
      packet = [int(session[-8:], 16), 11, 3200, [48, 3199, 47, 1, 170], [47, 3160, 44, 2, 200], None, None]
      request = SimpleNamespace(method='GET', host='localhost:8787', headers={'X-N16-Cadence': json.dumps(packet)})
      atomic(link, dumps({'connected': True, 'updated': 9.95, 'session': session}))
      for headers in ({}, {'Referer': 'http://localhost:8787.example.org/'}, {'Sec-Fetch-Site': 'cross-site'},
                      {'Origin': 'http://other', 'Sec-Fetch-Site': 'same-origin'}):
        with patch.dict(request.headers, headers):
          viewer.note_draws(request, 10.)
          self.assertFalse(video.exists())
      request.headers['Referer'] = 'http://localhost:8787/'
      for raw in ('x', '[]', '[NaN]', 'x' * 512, json.dumps([0, *packet[1:]])):
        with patch.dict(request.headers, {'X-N16-Cadence': raw}):
          viewer.note_draws(request, 10.)
          self.assertFalse(video.exists())
      viewer.note_draws(request, 10.)
      received = json.loads(video.read_bytes())
      self.assertEqual(received, {'session': session, 'updated': 10., 'values': packet})
      self.assertEqual(screen_timing(received['values'], session)['wide_exact'], packet[4])
      self.assertIsNone(screen_timing(packet, 'b' * 32))
      for row in ([1], [False] * 5, ['text'] * 5, [1, 9, 0, 0, 0], [1, 9, 4, 5, 0],
                  [1, 3201, 1, 0, 0], [1, 9, 1, 0, -1], [49, 3190, 44, 3, 150]):
        self.assertIsNone(screen_timing([*packet[:4], row, None, None], session))
      with patch.object(viewer, 'atomic', side_effect=OSError()):
        viewer.note_draws(request, 10.)
      atomic(link, dumps({'connected': False, 'updated': 9.95, 'session': session}))
      video.unlink()
      viewer.note_draws(request, 10.)
      self.assertFalse(video.exists())


class TestLatePreview(unittest.TestCase):
  def setUp(self):
    from concurrent.futures import Future
    from . import observe
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.root = Path(tmp.name)
    self.now = 2.010
    self.frame = {'frame': 20, 'capture_ns': 1_960_000_000}
    self.session = 'c' * 32
    self.link = {'session': self.session, 'state': 'receiving', 'parked': True, 'connected': True, 'road_stream': True, 'updated': 2.008, 'dual_camera': True}
    self.video = {'received': 2.008, 'source_age': .048, 'session': self.session, 'road_video': dict(self.frame, jpeg='AA==')}
    self.body = {'state': 'preview_observing', 'updated': 2.007, 'current': {'frame': 20, 'source_ns': 1_960_000_000, 'preview_only': True}}
    self.status = SimpleNamespace(info={'control_output': False}, written=2.007, counts={'road_late_preview': 0}, last='preview_observing')
    self.input = self.root / 'input.packet'
    self.input.write_bytes(b'unchanged')
    self.tag = self.input.stat().st_mtime_ns
    self.probe = observe.LatePreview(self.frame, self.session, 2.)
    self.display = observe.RoadDisplay(clock=lambda: self.now)
    self.job = Future()
    self.dual = SimpleNamespace(pool=True, peer=True, fault=False, submit_display=lambda *a: self.job)
    swap = patch.object(observe, 'STATUS', self.root / 'status.json')
    swap.start()
    self.addCleanup(swap.stop)

  def tick(self):
    for k, item in (('status', self.body), ('link', self.link), ('road-video', self.video)):
      atomic(self.root / (k + '.json'), dumps(item))
    return self.probe.tick(self.display, self.dual, self.status, self.input, self.tag)

  def test_only_exact_parked_result_and_no_retimestamp(self):
    from . import viewer
    self.assertIs(self.tick(), self.probe)
    self.assertIs(self.tick(), self.probe)
    self.now += .006
    self.job.set_result([])
    self.assertIsNone(self.tick())
    body = json.loads((self.root / 'status.json').read_bytes())
    r = body.pop('road_display')
    self.assertEqual(body.pop('counts'), {'road_late_preview': 1, 'road_display_frames': 1, 'road_display_boxes': 0})
    self.assertEqual(body, self.body)
    self.assertTrue(r['independent'] and r['late_preview'])
    self.assertEqual(r['received'], self.video['received'])
    self.assertEqual(self.input.read_bytes(), b'unchanged')
    self.assertFalse((self.root / 'outbound.json').exists())
    with patch.object(viewer, 'RUNTIME', self.root), patch.object(time, 'monotonic', return_value=self.now):
      body['road_display'] = r
      self.assertEqual(viewer.screen_boxes(body, self.video)['frame'], 20)
      self.video['road_video'].update(frame=21, capture_ns=2_010_000_000)
      self.assertIsNone(viewer.screen_boxes(body, self.video))

  def test_previous_image_can_be_replaced_within_the_same_launch_window(self):
    self.video['road_video']['frame'] -= 1
    self.assertIs(self.tick(), self.probe)
    self.assertIs(self.probe.tick(self.display, self.dual, self.status, self.input, self.tag), self.probe)
    self.assertIsNone(self.probe.work)
    self.video['road_video']['frame'] += 1
    self.now = self.video['received'] = 2.017
    self.assertIs(self.tick(), self.probe)
    self.assertIsNotNone(self.probe.work)

  def test_failed_status_write_counts_nothing(self):
    self.assertIs(self.tick(), self.probe)
    self.job.set_result([])
    with patch('tools.n16_cutin.observe.atomic', side_effect=OSError()):
      self.assertIsNone(self.tick())
    self.assertEqual(self.status.counts, {'road_late_preview': 0})
    self.assertNotIn('road_display', json.loads((self.root / 'status.json').read_bytes()))

  def test_late_boxes_retain_exact_capture_through_both_road_cursors(self):
    from . import viewer
    self.status.counts.update(road_display_frames=41, road_display_boxes=5, preview_observing=45)
    self.assertIs(self.tick(), self.probe)
    self.now += .006
    self.job.set_result([SimpleNamespace(x1=.25, y1=.25, x2=.5, y2=.5, score=.87, cls=2)])
    with patch.object(viewer, 'RUNTIME', self.root), patch.object(time, 'monotonic', return_value=self.now):
      feed = viewer.RoadFeed()
      first = feed.next_frame('', updates=True)
      self.assertIsNone(first['frame']['road_display'])
      self.assertIsNone(self.tick())
      expected = {'road_late_preview': 1, 'road_display_frames': 42, 'road_display_boxes': 6, 'preview_observing': 45}
      self.assertEqual(self.status.counts, expected)
      self.assertEqual(json.loads((self.root / 'status.json').read_bytes())['counts'], expected)
      update = feed.next_frame(first['cursor'], updates=True)
      self.assertTrue(update['frame']['marks_only'])
      self.assertEqual(update['frame']['capture_ns'], self.frame['capture_ns'])
      self.assertIsNone(feed.next_frame(update['cursor'], updates=True))
      ready = viewer.RoadFeed().next_frame('', updates=True)
      for value in (ready, update):
        m = value['frame']['road_display']
        self.assertEqual((m['frame'], m['capture_ns']), (20, self.frame['capture_ns']))
        self.assertTrue(m['tracked'])
        self.assertNotIn('projection', m)
        self.assertEqual(m['detections'][0]['box'], [96, 60, 192, 120])
      self.video['road_video'].update(frame=21, capture_ns=self.frame['capture_ns'] + 50_000_000)
      atomic(self.root / 'road-video.json', dumps(self.video))
      self.assertIsNone(feed.next_frame(update['cursor'], updates=True)['frame']['road_display'])

  def test_already_shown_pair_is_not_scheduled_again(self):
    road = dict(self.frame, jpeg='AA==', width=384, height=240)
    packet = {'display_road': road, 'cutin_link': {'session': self.session}, 'road_stream': True, 'road_view': True,
                  'preview_only': True, 'n16_ready': False, 'dual_camera': True, 'sent': 2.}
    shown = dict(self.frame, session=self.session)
    self.assertIsNone(self.display.preview(packet, 2., self.dual, None, shown))
    self.assertFalse(self.display.starts)
    shown['session'] = 'd' * 32
    self.assertIsNotNone(self.display.preview(packet, 2., self.dual, None, shown))
    self.assertEqual(len(self.display.starts), 1)

  def test_late_or_unavailable_rejected(self):
    for k, value in (('session', 'z' * 32), ('state', 'connecting'), ('parked', False), ('connected', False),
                     ('driving_model', 'running'), ('dual_camera', False), ('updated', 1.3), ('road_stream', False)):
      with patch.dict(self.link, {k: value}):
        self.assertIsNone(self.tick())
    for k, value in (('capture_ns', 1_969_000_000), ('frame', 21), ('jpeg', 'bad-')):
      with patch.dict(self.video['road_video'], {k: value}):
        self.assertIsNone(self.tick())
    self.assertIsNone(self.probe.work)
    self.now = 2.019
    self.assertIsNone(self.tick())
    self.assertIsNone(self.probe.work)

  def test_new_packet_or_starting_engine_discards_completed_work(self):
    self.assertIs(self.tick(), self.probe)
    self.job.set_result([])
    self.link['parked'] = False
    self.assertIsNone(self.tick())
    self.link['parked'] = True
    self.tag -= 1
    self.assertIsNone(self.tick())
    self.assertEqual(json.loads((self.root / 'status.json').read_bytes()), self.body)
    self.assertFalse(self.status.counts['road_late_preview'])

  def test_expired_work_is_discarded(self):
    self.assertIs(self.tick(), self.probe)
    self.now = 2.035
    self.job.set_result([])
    self.assertIsNone(self.tick())
    self.assertFalse(self.status.counts['road_late_preview'])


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

  def test_short_wait_is_only_for_unchanged_paired_readers_near_the_next_picture(self):
    relay = Relay(b'k' * 32, clock_ns=lambda: 0, parked=lambda: False, control_path=None)
    relay.active_model = N16
    relay.road_stream = True
    relay.road_source = None
    relay.snapshot = {'sent': 1., 'preview_only': False, 'dual_camera': True}
    request = {'session': relay.session}
    with patch.object(relay.published, 'wait') as sleep:
      relay.wait_for_publication(request, 0, 1_045_000_000)
      sleep.assert_called_once_with(.002)
      sleep.reset_mock()
      for field in ('settings', 'approach', 'result'):
        relay.wait_for_publication(dict(request, **{field: {}}), 0, 1_045_000_000)
      relay.wait_for_publication(request, 1, 1_045_000_000)
      sleep.assert_not_called()
      relay.wait_for_publication(request, 0, 1_025_000_000)
      sleep.assert_called_once_with(.004)

  def test_dual_poll_wakes_at_deadline_without_spinning(self):
    self.rx.state = 'receiving'
    self.rx.road_stream = True
    self.rx.next_poll = self.now + .001
    self.assertAlmostEqual(self.rx.step(), .001)
    self.assertFalse(self.calls)
    self.rx.next_poll = self.now + .0001
    self.assertAlmostEqual(self.rx.step(), .0005)
    self.rx.road_stream = False
    self.assertAlmostEqual(self.rx.step(), .002)
    self.assertFalse(self.calls)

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


class TestMailboxWake(unittest.TestCase):
  def test_only_atomic_target_wakes_and_latest_value_wins(self):
    from .transport import MailboxWake
    with tempfile.TemporaryDirectory() as tmp:
      target = Path(tmp) / "outbound.json"
      wake = MailboxWake(target)
      self.addCleanup(wake.close)
      if wake.fd < 0:
        self.skipTest('Linux inotify required')
      atomic(target.with_name('link.json'), b'other')
      before = time.monotonic()
      wake.wait(.006)
      self.assertGreaterEqual(time.monotonic() - before, .005)
      atomic(target, b'first')
      atomic(target, b'last')
      before = time.monotonic()
      wake.wait(.5)
      self.assertLess(time.monotonic() - before, .4)
      self.assertEqual(target.read_bytes(), b'last')
      wake.close()
      with patch('time.sleep') as pause:
        wake.wait(.002)
        pause.assert_called_once_with(.002)

  def test_no_directory_retains_original_wait(self):
    from .transport import MailboxWake
    with tempfile.TemporaryDirectory() as tmp, patch('time.sleep') as pause:
      wake = MailboxWake(Path(tmp) / 'missing' / 'input.packet')
      self.assertLess(wake.fd, 0)
      wake.wait(.002)
      pause.assert_called_once_with(.002)
      wake.close()

  def test_retry_cannot_be_interrupted_by_an_outbound_event(self):
    rx = Receiver(b'z' * 32)
    rx.state = 'receiving'
    rx.failures = 2
    with patch.object(rx, 'step', side_effect=[.010, StopIteration]), patch('time.sleep') as pause, \
         patch('tools.n16_cutin.transport.MailboxWake') as watcher:
      with self.assertRaises(StopIteration):
        rx.run()
      pause.assert_called_once_with(.010)
      watcher.return_value.wait.assert_not_called()
      watcher.return_value.close.assert_called_once_with()
