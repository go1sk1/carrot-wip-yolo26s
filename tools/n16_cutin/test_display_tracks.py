"""Camera resolution negotiation and short display-only vehicle tracks."""

import asyncio
import base64
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from .display_tracks import DisplayTracker
from .observe import observation
from .snapshot import Hold, SD_SIZE, WIDE_SIZE, camera_size
from .transport import Receiver


def car(x=.4, kind=2):
  return dict(box=[x, .4, x + .125, .55], kind=kind, confidence=.9)


def sample(i, *dets):
  return dict(frame=i, source_ns=1_000_000_000 + i * 50_000_000,
              detections=list(dets), tracks=[], measurements=[])


class DisplayTest(unittest.TestCase):
  def setUp(self):
    self.tracker = DisplayTracker()

  def seed(self, x=.4):
    self.tracker.update(sample(1, car(x)), 'a')
    return self.tracker.update(sample(2, car(x)), 'a')[0]['visual_id']

  def test_reacquire_after_three_without_reviving_alert(self):
    uid = self.seed()
    seen = sample(3, car(.41))
    seen['tracks'] = [dict(box=[.41, .4, .535, .55], id=19, state='confirmed')]
    rows = self.tracker.update(seen, 'a')
    self.assertEqual(rows[0]['cutin_state'], 'confirmed')
    self.assertNotIn('visual_id', seen['detections'][0])
    for i in range(4, 7):
      result = sample(i)
      result['display'] = self.tracker.update(result, 'a')
      row, = result['display']
      self.assertGreater(row['box'][0], .41)
      self.assertEqual((row['estimated'], row['visual_id'], row['track_id'], row['age_ms']), (True, uid, 0, (i - 3) * 50))
      self.assertIsNone(row['cutin_state'])
      self.assertEqual(result['detections'], [])
      self.assertEqual(result['tracks'], [])
      packet = observation(NS(camera='wide', source_ns=result['source_ns'], frame=i), result, 'a')
      self.assertEqual(packet['entries'], [])
      self.assertNotIn('display', packet)
    self.assertEqual(self.tracker.update(sample(7, car(.42, 7)), 'a')[0]['visual_id'], uid)

  def test_expiration_and_single_hit(self):
    self.tracker.update(sample(1, car()), 'a')
    self.assertFalse(self.tracker.update(sample(2), 'a'))
    self.tracker.clear()
    uid = self.seed()
    for i in range(3, 6):
      self.assertTrue(self.tracker.update(sample(i), 'a'))
    self.assertFalse(self.tracker.update(sample(6), 'a'))
    self.assertNotEqual(self.tracker.update(sample(7, car()), 'a')[0]['visual_id'], uid)

  def test_turn_gap_restart_edges_and_repeat(self):
    for frame, stream, turning in [(sample(3), 'b', False), (sample(3), 'a', True),
                                   (dict(sample(3), source_ns=1_261_000_000), 'a', False),
                                   (sample(6), 'a', False), (sample(2), 'a', False)]:
      self.tracker.clear()
      self.seed()
      self.assertFalse(self.tracker.update(frame, stream, turning=turning))
    self.tracker.clear()
    self.seed(0.)
    self.assertFalse(self.tracker.update(sample(3), 'a'))

  def test_ambiguous_or_cross_class_cannot_leave_ghost(self):
    uid = self.seed()
    rows = self.tracker.update(sample(3, car(.37), car(.43)), 'a')
    self.assertEqual(len(rows), 2)
    self.assertNotIn(uid, {r['visual_id'] for r in rows})
    self.tracker.clear()
    uid = self.seed()
    row, = self.tracker.update(sample(3, car(kind=3)), 'a')
    self.assertNotEqual(row['visual_id'], uid)

  def test_neighbours_keep_their_ids(self):
    a, b = self.tracker.update(sample(1, car(.23), car(.46)), 'a')
    self.tracker.update(sample(2, car(.46), car(.23)), 'a')
    direct, estimated = self.tracker.update(sample(3, car(.46)), 'a')
    self.assertEqual(direct['visual_id'], b['visual_id'])
    self.assertEqual(estimated['visual_id'], a['visual_id'])


class WideTest(unittest.TestCase):
  def test_relay_requires_authenticated_current_session(self):
    from .comma import Relay
    from .wire import dumps, mac
    key = b'x' * 32
    relay = Relay(key)
    for i, session in enumerate(['previous', relay.session, relay.session]):
      request = dict(session=session, request_id=str(i) * 32, snapshot=False)
      if i != 2:
        request['wide_640'] = True
      data = dumps(request)
      if i == 1:
        with self.assertRaises(ValueError):
          relay.exchange(data, mac(b'y' * 32, data))
        self.assertFalse(relay.wide_640)
      relay.exchange(data, mac(key, data))
      self.assertEqual(relay.wide_640, i == 1)
      self.assertFalse(relay.dual)

  def test_viewer_projects_estimated_box_and_lanes_into_current_image(self):
    from . import viewer
    original = NS(video=None, frame=None, publish_video=Mock(), publish=Mock())
    tracker = DisplayTracker()
    tracker.update(sample(1, car()), 'a')
    tracker.update(sample(2, car()), 'a')
    current = dict(sample(3), native_path=[[.25, .5]], native_lanes=[[[.75, .5]]], elapsed_ms=6.)
    current['display'] = tracker.update(current, 'a')
    video = dict(received=time.monotonic(), session='a', frame=dict(frame=3, width=640, height=400,
                 capture_ns=current['source_ns'], jpeg=base64.b64encode(b'jpeg').decode()))
    state = dict(updated=time.monotonic(), state='observing', current=current)
    with patch.object(viewer, 'read', side_effect=[video, state]):
      asyncio.run(viewer.AdaptedPreview(original).refresh())
    frame = original.publish.call_args.args[0]
    row, = frame['detections']
    self.assertEqual((row['estimated'], row['track_id'], row['cutin_state']), (True, 1, None))
    self.assertEqual([round(x) for x in row['box']], [256, 160, 336, 220])
    self.assertEqual(frame['native_comparison']['path_pixels'], [[160, 200]])
    self.assertEqual(frame['native_comparison']['lanes_pixels'], [[[480, 200]]])
    self.assertEqual(frame['cutin_observation']['tracks'], [])

  def test_bad_local_plan_falls_back_but_does_not_ignore_holds(self):
    from . import observe, detector
    import numpy as np
    base = Path('cutin-384x256.plan')
    engine = Mock(size=(384, 256), return_value=np.zeros((1, 100, 6), np.float32))
    with patch.object(observe.RecoveryPacer, 'slot'), patch.object(observe, 'resources'), \
         patch.object(detector, 'wide_plan', return_value=Path('cutin-640x448.plan')), \
         patch.object(detector, 'Trt', side_effect=[engine, ValueError('incompatible'), engine, Hold('host_health')]):
      self.assertIsNone(observe.warm(base).wide)
      with self.assertRaises(Hold):
        observe.warm(base)
      engine.close.assert_called_once()

  def test_capability_expires(self):
    with tempfile.TemporaryDirectory() as root:
      receiver = Receiver(b'x' * 32, root=root)
      status = Path(root) / 'status.json'
      self.assertFalse(receiver.high_resolution(5))
      for now, ready in [(6, False), (7, True)]:
        status.write_text(json.dumps(dict(updated=now, engine_ready=ready, wide_640=True)))
        self.assertEqual(receiver.high_resolution(now), ready)
      self.assertFalse(receiver.high_resolution(9.1))
      status.write_text('[]')
      self.assertFalse(receiver.high_resolution(10))

  def test_only_wide_can_change_and_jpeg_must_match(self):
    from .pipeline import decode_jpeg
    from PIL import Image
    from io import BytesIO
    for size in [SD_SIZE, WIDE_SIZE]:
      frame = dict(zip(('width', 'height'), size, strict=True))
      self.assertEqual(camera_size(frame, 'wide'), size)
      self.assertEqual(camera_size(frame, 'road'), size if size == SD_SIZE else None)
      buf = BytesIO()
      Image.new('RGB', size).save(buf, 'JPEG')
      self.assertEqual(decode_jpeg(buf.getvalue(), size).shape[:2], size[::-1])
      with self.assertRaises(Hold):
        decode_jpeg(buf.getvalue(), WIDE_SIZE if size == SD_SIZE else SD_SIZE)

  def test_slow_model_uses_small_engine_for_that_exposure(self):
    from .pipeline import detection_input
    from PIL import Image
    from io import BytesIO
    buf = BytesIO()
    Image.new('RGB', WIDE_SIZE).save(buf, 'JPEG')
    for ms, limited in [(44.9, False), (45., True), (49., True), (38., False)]:
      shot = NS(jpeg=buf.getvalue(), preview_size=WIDE_SIZE, model_ms=ms)
      pixels, fallback = detection_input(shot)
      self.assertEqual(fallback, limited)
      self.assertEqual(pixels.shape[:2], (SD_SIZE if limited else WIDE_SIZE)[::-1])
      self.assertEqual(shot.preview_size, WIDE_SIZE)

  def test_plan_digest_and_letterbox(self):
    from .detector import WIDE_EXPORT_SHA256, decode, prepare, wide_plan
    import hashlib
    import numpy as np
    with tempfile.TemporaryDirectory() as root:
      base = Path(root) / 'cutin-384x256.plan'
      self.assertIsNone(wide_plan(base))
      plan = base.with_name('cutin-640x448.plan')
      plan.write_bytes(b'plan')
      meta = dict(size='640x448', source_sha256=WIDE_EXPORT_SHA256, model='yolo26s',
                  engine=plan.name, precision='fp16', sha256=hashlib.sha256(b'plan').hexdigest())
      plan.with_suffix('.json').write_text(json.dumps(meta))
      self.assertEqual(wide_plan(base), plan)
      plan.write_bytes(b'changed')
      self.assertIsNone(wide_plan(base))
    _, transform = prepare(np.zeros((400, 640, 3), np.uint8), (640, 448))
    self.assertEqual(transform, (640, 400, 0, 24))
    output = np.zeros((1, 100, 6), np.float32)
    output[0, 0] = [160, 124, 480, 324, .9, 2]
    box, = decode(output, transform)
    self.assertEqual((box.x1, box.y1, box.x2, box.y2), (.25, .25, .75, .75))
