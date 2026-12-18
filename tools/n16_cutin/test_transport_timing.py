"""Exercise the actual authenticated exchange without opening a device socket."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest  # noqa: TID251

from .transport import Receiver, camera_poll_delay
from .wire import N16, SCHEMA, dumps, mac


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
