"""Camera option, independent histories and same-vehicle association."""

import asyncio
from concurrent.futures import Future
from dataclasses import replace
import itertools
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as NS
import unittest  # noqa: TID251
from unittest.mock import AsyncMock, patch  # noqa: TID251

from .comma import Relay
from .dual import DualCamera, Job
from .fusion import Fusion, paired, projection
from .test_cutin import box, sample
from .tracking import Box
from .transport import Receiver
from .viewer import display_detections
from .viewer_bridge import Bridge
from .wire import dumps, mac


def image(index=20, ns=1_000_000_000):
  return {'frame': index, 'capture_time': ns * 1e-9, 'capture_ns': ns}


class OptionTest(unittest.TestCase):
  def test_parked_images_reuse_only_unchanged_timestamps_and_copy_each_selection(self):
    import os
    from .comma import ParkedImages, screen_cameras

    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'capture'
      now = [20.]
      loads = []

      class Published:
        @property
        def latest(self):
          loads.append(now[0])
          try:
            data = json.loads(self.path.read_bytes())
            if 0 <= now[0] - data['updated'] < .3:
              return data['cameras']
          except (ValueError, OSError):
            pass
          return {}

      def post(n):
        temp = path.with_suffix('.new')
        temp.write_bytes(dumps({'updated': 19.995, 'cameras': {
          'wide': dict(image(n), time=19.99, jpeg='wide'),
          'road': dict(image(n), time=19.99, jpeg='road'),
        }}))
        temp.replace(path)

      camera, parked = Published(), ParkedImages()
      camera.path = path
      with patch('tools.n16_cutin.comma.time.monotonic', side_effect=lambda: now[0]):
        post(4)
        first = parked.read(camera)
        self.assertEqual(first['wide']['frame'], 4)
        first['wide']['frame'] = 77
        first.pop('road')
        for _ in range(4):
          now[0] += .005
          current = parked.read(camera)
          self.assertEqual(current['wide']['frame'], 4)
          self.assertEqual(current['wide']['time'], 19.99)
          self.assertEqual(current['road']['frame'], 4)
          self.assertNotIn('road', screen_cameras(current, False, False, False))
          current['wide']['jpeg'] = ''
          self.assertEqual(parked.read(camera)['wide']['jpeg'], 'wide')
        self.assertEqual(len(loads), 1)
        # The writer replaces the whole file even when sizes match.
        ident = path.stat()
        post(5)
        os.utime(path, ns=(ident.st_atime_ns, ident.st_mtime_ns))
        self.assertEqual(parked.read(camera)['wide']['frame'], 5)
        self.assertEqual(len(loads), 2)
        now[0] = 20.071
        self.assertEqual(parked.read(camera)['wide']['frame'], 5)
        self.assertEqual(len(loads), 3)
        now[0] = 20.301
        self.assertFalse(parked.read(camera))
        now[0] = 19.8
        self.assertFalse(parked.read(camera))
        now[0] = 20.
        self.assertEqual(parked.read(camera)['wide']['frame'], 5)
        path.unlink()
        self.assertEqual(parked.read(camera), {})
        path.write_bytes(b'not json')
        self.assertEqual(parked.read(camera), {})
        post(6)
        self.assertEqual(parked.read(camera)['wide']['frame'], 6)

  def test_parked_images_missing_capture_time_is_never_reused(self):
    from .comma import ParkedImages
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'capture'
      path.touch()
      camera = NS(path=path, latest={'wide': image(15)})
      reader = ParkedImages()
      self.assertEqual(reader.read(camera), camera.latest)
      camera.latest = {'wide': image(16)}
      self.assertEqual(reader.read(camera)['wide']['frame'], 16)
      camera.latest = {}
      self.assertEqual(reader.read(camera), {})

  @unittest.skipUnless((Path(__file__).parents[1]/'jetlink/hud_camera.py').is_file(), 'Camera publisher is installed on the comma')
  def test_parked_reader_cannot_publish_stale_frames_across_driving_switch(self):
    import sys
    from . import comma

    with tempfile.TemporaryDirectory() as folder:
      relay = Relay(b'a'*32, target=Path(folder)/'test')
      i = [0]
      reads, calls, published = [], [], []

      class Subscriber(dict):
        seen = dict.fromkeys(comma.SERVICES, False)
        valid = alive = updated = {'modelV2': True}
        logMonoTime = {}

        def update(self, timeout):
          i[0] += 1
          self['modelV2'] = NS(frameAge=0, frameDropPerc=0., modelExecutionTime=.038)

      def get_bool(key):
        return (key == 'IsOnroad' and i[0] in (3, 4)) or (key == 'IsOffroad' and i[0] not in (3, 4))

      def preview(self, camera):
        reads.append(self)
        return {'wide': dict(image(7 if i[0] <= 2 else 20), width=384)}

      class Camera:
        process = NS(poll=lambda: None)

        @property
        def latest(self):
          calls.append(i[0])
          return {'wide': dict(image(10 + i[0]), width=384)}

        def close(self):
          pass

      def publish(packet, *args):
        published.append((packet['preview_only'], packet['n16_ready'], packet['cameras']['wide']['frame']))

      modules = {'openpilot.cereal': NS(log=None, messaging=NS(SubMaster=lambda *a, **kw: Subscriber())),
                 'openpilot.common.params': NS(Params=lambda: NS(get_bool=get_bool))}
      with (patch.dict(sys.modules, modules), patch('tools.jetlink.hud_camera.CameraPublisher', return_value=Camera()),
            patch.object(Path, 'read_bytes', return_value=b'112.'),
            patch.object(comma, 'time', NS(monotonic=lambda: 100.)),
            patch.object(comma, 'preview_phase', return_value=None),
            patch.object(comma, 'active_model', return_value=comma.N16),
            patch.object(comma, 'RadarRelay'), patch.object(comma, 'performance'),
            patch.object(comma, 'application_value'), patch.object(relay, 'publish', side_effect=publish),
            patch.object(comma.ParkedImages, 'read', preview), patch('tools.n16_cutin.checkpoint.pinned', return_value=None)):
        comma.capture_loop(relay, NS(is_set=lambda: i[0] >= 5))
      self.assertEqual(calls, [3, 4])
      self.assertEqual(len(reads), 3)
      self.assertIs(reads[0], reads[1])
      self.assertIsNot(reads[0], reads[-1])
      self.assertEqual(published, [(True, False, 7), (False, True, 13), (False, True, 14), (True, False, 20)])

  @unittest.skipUnless((Path(__file__).parents[1]/'jetlink/hud_camera.py').is_file(), 'Camera publisher is installed on the comma')
  def test_detail_is_opt_in_and_published_after_both_unmodified_full_views(self):
    import base64
    import sys
    import numpy as np
    from tools.jetlink import hud_camera as hud  # noqa: TID251  Match the standalone camera entry point.

    class Done(BaseException):
      pass

    plane = np.full((1812, 1984), 128, np.uint8)
    plane[:1208, :1928] = 35
    frame = NS(width=1928, height=1208, uv_offset=1208*1984, stride=1984, data=plane)

    class Client:
      def __init__(self, name, stream, conflate):
        self.frame_id = 0

      def is_connected(self):
        return True

      def recv(self, timeout_ms):
        self.frame_id += 1
        if self.frame_id == 9:
          raise Done
        self.timestamp_eof = 1_000_000_000 + self.frame_id*50_000_000
        plane[:1208, :1928] = 32 if self.frame_id < 6 else 100
        return frame

    ipc = NS(VisionIpcClient=Client, VisionStreamType=NS(VISION_STREAM_ROAD='road', VISION_STREAM_WIDE_ROAD='wide'))
    modules = {'msgq.visionipc': ipc,
               'openpilot.common.display_scheduling': NS(DisplayScheduler=lambda *a, **kw: NS(update=lambda _: None)),
               'openpilot.common.params': NS(Params=lambda: NS(get_bool=lambda _: True))}
    publish = hud.publish_detail
    captures = {}
    for mode in (b'C', b'D', b'E', b'F', b'G', b'H'):
      with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
        camera = object.__new__(hud.CameraPublisher)
        camera.path = Path(folder)/'frames.json'
        camera.road_tag = camera.road_cache = None
        commands = iter([mode] + [b'']*10)
        presented = []

        def inspect(path, pair, samples, camera=camera, presented=presented):
          index = pair['wide']['frame']
          self.assertEqual(pair, json.loads(path.read_bytes())['cameras'])
          self.assertEqual(camera.latest_road, pair['road'])
          publish(path, pair, samples)
          crop = camera.latest_detail(index)
          name = crop['camera']
          presented.append((index, name))
          self.assertEqual(crop['capture_ns'], pair[name]['capture_ns'])
          self.assertEqual(len(samples[name][1][0]), 384*360)
          self.assertLessEqual(len(base64.b64decode(crop['jpeg'], validate=True)), 12288)
          self.assertIsNone(camera.latest_detail(index+1))

        with (patch.dict(sys.modules, modules), patch.object(hud.sys, 'stdin', NS(buffer=NS(read1=lambda _, it=commands: next(it)))),
              patch.object(hud.os, 'set_blocking'), patch.object(hud.os, 'getppid', return_value=2),
              patch.object(hud.ctypes, 'CDLL'), patch.object(hud.time, 'sleep'),
              patch.object(hud, 'publish_detail', side_effect=inspect), self.assertRaises(Done)):
          hud.CameraPublisher.run(camera.path, switchable=True)
        self.assertEqual(presented, [(4, 'road'), (8, 'wide')] if mode in (b'E', b'F', b'H') else [])
        pair = json.loads(camera.path.read_bytes())['cameras']
        captures[mode] = {k: v['jpeg'] for k, v in pair.items()}
        crop = camera.latest_center(pair['wide'])
        if mode in (b'G', b'H'):
          self.assertIsNotNone(crop)
          self.assertLessEqual(len(base64.b64decode(crop['jpeg'], validate=True)), 12288)
          self.assertIsNone(camera.latest_center(dict(pair['wide'], frame=9)))
          self.assertIsNone(camera.latest_center(dict(pair['wide'], capture_ns=1)))
        else:
          self.assertIsNone(crop)
    self.assertEqual(captures[b'C'], captures[b'E'])
    self.assertEqual(captures[b'D'], captures[b'F'])
    self.assertEqual(captures[b'D'], captures[b'G'])
    self.assertEqual(captures[b'D'], captures[b'H'])

  @unittest.skipUnless((Path(__file__).parents[1]/'jetlink/hud_camera.py').is_file(), 'Camera publisher is installed on the comma')
  def test_capture_without_wide_uses_live_health_and_view_lease(self):
    import sys
    from . import comma
    from tools.jetlink import hud_camera as hud
    with tempfile.TemporaryDirectory() as folder:
      relay = Relay(b'a'*32, target=Path(folder)/'test')
      relay.road_stream = relay.smooth = relay.dual_capable = True
      modes, packets = [], []
      camera = NS(latest={}, process=NS(poll=lambda:None), close=lambda:None,
                  set_stream=lambda **kw:modes.append('dual' if kw['dual'] else 'live' if kw['viewing'] else 'low'),
                  set_dual=lambda enabled, **kw:modes.append('wide'))
      class Subscriber(dict):
        seen = dict.fromkeys(comma.SERVICES,False)
        valid = alive = updated = {'modelV2':True}
        logMonoTime = {}
        def update(self, timeout):
          i = len(packets)
          relay.display_until = 100 if i in (1,2) else 0
          relay.dual_camera = i == 4
          self['modelV2'] = NS(frameAge=0, frameDropPerc=0., modelExecutionTime=.045 if i in (2,3) else .039)
      modules = {'openpilot.cereal':NS(log=None, messaging=NS(SubMaster=lambda *a,**kw:Subscriber())),
                 'openpilot.common.params':NS(Params=lambda:NS(get_bool=lambda name:name=='IsOnroad'))}
      def publish(packet, *args):
        packets.append((packet, relay.road_source is camera))
      with (patch.dict(sys.modules, modules), patch.object(hud, 'CameraPublisher', return_value=camera),
            patch.object(comma, 'source_clock_ns', return_value=50), patch.object(comma, 'active_model', return_value=comma.N16),
            patch.object(comma, 'performance'), patch.object(comma, 'application_value'),
            patch.object(relay, 'publish', side_effect=publish), patch('tools.n16_cutin.checkpoint.pinned', return_value=None)):
        comma.capture_loop(relay, NS(is_set=lambda:len(packets)>=6))
      self.assertEqual(modes, ['low','live','low','wide','dual','low'])
      self.assertEqual([active for _, active in packets], [True,True,True,False,True,True])
      self.assertTrue(all(p['road_stream'] and not p['cameras'] for p,_ in packets))
      self.assertEqual([p['road_view'] for p,_ in packets], [False,True,False,False,False,False])
      self.assertEqual([p['dual_camera'] for p,_ in packets], [False]*4+[True,False])
      self.assertIsNone(relay.road_source)

  @unittest.skipUnless((Path(__file__).parents[1]/'jetlink/hud_camera.py').is_file(), 'Camera publisher is installed on the comma')
  def test_real_camera_worker_polls_road_without_wide_or_duplicate_encodes(self):
    import sys
    from tools.jetlink import hud_camera as hud
    class Done(BaseException):
      pass
    seen = []
    class Client:
      def __init__(self, name, stream, conflate):
        self.road = stream == 'road'
        self.frame_id = 0
      def is_connected(self):
        return True
      def recv(self, timeout_ms):
        if not self.road:
          return None
        self.frame_id += 1
        if self.frame_id == 21:
          raise Done
        self.timestamp_eof = 1_000_000_000 + self.frame_id * 50_000_000
        return NS(width=1928, height=1208, index=self.frame_id)
    ipc = NS(VisionIpcClient=Client, VisionStreamType=NS(VISION_STREAM_ROAD='road', VISION_STREAM_WIDE_ROAD='wide'))
    modules = {'msgq.visionipc':ipc,
               'openpilot.common.display_scheduling':NS(DisplayScheduler=lambda *a, **kw:NS(update=lambda _:None)),
               'openpilot.common.params':NS(Params=lambda:NS(get_bool=lambda _:True))}
    for mode, step in ((b'8',4), (b'A',1), (b'C',1), (b'D',1)):
      with tempfile.TemporaryDirectory() as folder:
        camera = object.__new__(hud.CameraPublisher)
        camera.path = Path(folder)/'test.json'
        camera.road_tag = camera.road_cache = None
        commands = iter([mode] + [b'']*21)
        seen.clear()
        with (patch.dict(sys.modules, modules), patch.object(hud.sys,'stdin',NS(buffer=NS(read1=lambda _:next(commands)))),
              patch.object(hud.os,'set_blocking'), patch.object(hud.os,'getppid',return_value=2),
              patch.object(hud.ctypes,'CDLL'), patch.object(hud.time,'sleep'),
              patch.object(hud,'preview_nv12',side_effect=lambda f,s:seen.append(f.index)),
              patch.object(hud,'jpeg_preview',return_value=b'road')):
          with self.assertRaises(Done):
            hud.CameraPublisher.run(camera.path, switchable=True)
        self.assertEqual(seen, list(range(step,21,step)))
        self.assertEqual(camera.latest_road['frame'],20)
        self.assertFalse(camera.path.exists())

  @unittest.skipUnless((Path(__file__).parents[1]/'jetlink/hud_camera.py').is_file(), 'Camera publisher is installed on the comma')
  def test_screen_can_recover_late_road_without_extending_pair_window(self):
    from tools.jetlink.hud_camera import PreviewPair
    q = PreviewPair(independent=True)
    wide = dict(image(), time=1.)
    self.assertFalse(q.push({'wide': wide}, 1.))
    self.assertEqual(q.push({}, 1.013), {'wide': wide})
    self.assertFalse(q.push({'road': image()}, 1.020))
    second = dict(image(21, 1_050_000_000), time=1.05)
    self.assertEqual(q.push({'wide': second}, 1.063), {'wide': second, 'road_preview': image()})
    self.assertEqual(q.push({'wide': second}, 1.064), {'wide': second})
    for ns, key in ((1_058_000_000, 'road'), (1_058_000_001, 'road_preview')):
      self.assertEqual(set(q.push({'wide': second, 'road': image(21, ns)}, 1.065)), {'wide', key})

  @unittest.skipUnless((Path(__file__).parents[1]/'jetlink/hud_camera.py').is_file(), 'Camera publisher is installed on the comma')
  def test_publisher_pairs_once_and_falls_back(self):
    from tools.jetlink.hud_camera import PreviewPair
    q = PreviewPair()
    a = dict(image(), time=1.)
    self.assertEqual(q.push({'road': image()}, 1.), {})
    self.assertEqual(set(q.push({'wide': a}, 1.001)), {'wide', 'road'})
    self.assertEqual(q.push({}, 1.005), {})
    self.assertEqual(q.push({'wide': a, 'road': image(21)}, 1.005), {})
    self.assertEqual(q.push({}, 1.014), {'wide': a})
    self.assertEqual(q.push({}, 1.015), {})
    self.assertEqual(q.push({'wide': a, 'road': image(20, 1_009_000_000)}, 1.015), {'wide': a})

  @unittest.skipUnless((Path(__file__).parents[1]/'jetlink/hud_camera.py').is_file(), 'Camera publisher is installed on the comma')
  def test_switchable_worker_raw_frames_retain_both_identical_jpegs(self):
    from tools.jetlink import hud_camera as hud
    camera = object.__new__(hud.CameraPublisher)
    with tempfile.TemporaryDirectory() as folder:
      camera.path = Path(folder)/'frames.json'
      camera.road_cache = camera.road_tag = None
      frames = {'wide': {'jpeg': b'\xff\xd8wide', 'capture_ns': 42000}, 'road': {'jpeg': b'\x00road', 'capture_ns': 42001}}
      with patch.object(hud.time, 'monotonic', return_value=2.):
        frame = hud.camera_bytes(frames, 1.95)
        camera.path.write_bytes(frame)
        camera.path.with_suffix('.road').write_bytes(hud.camera_bytes({'road': frames['road']}, 1.95))
        self.assertEqual(camera.latest, frames)
        self.assertEqual(camera.latest_road, frames['road'])
        for bad in (frame[:-1], frame+b'X', frame[:7], b'CJP1'+bytes([255])*6, hud.camera_bytes(frames, 1.6)):
          camera.path.write_bytes(bad)
          self.assertEqual(camera.latest, {})
        with self.assertRaises(ValueError):
          hud.camera_bytes({'wide': {'jpeg': bytes(20481)}}, 1.95)
        old = {'wide': {'jpeg': 'YQ=='}}
        camera.path.write_text(json.dumps(dict(updated=1.95, cameras=old)))
        self.assertEqual(camera.latest, old)

  def test_dual_stream_reads_road_ready_during_wide_encode(self):
    import sys
    from tools.jetlink import hud_camera as hud

    class Done(BaseException):
      pass

    now = [1.]
    reads = []

    class Client:
      def __init__(self, name, stream, conflate):
        self.stream = stream
        self.frame_id = 20
        self.timestamp_eof = 1_000_000_000 + (13_000 if stream == 'road' else 0)

      def is_connected(self):
        return True

      def recv(self, timeout_ms):
        reads.append((self.stream, timeout_ms))
        if self.stream == 'road' and now[0] < 1.010:
          return None
        return NS(width=1928, height=1208)

    def encode(_, size):
      now[0] += .014 if size == hud.WIDE_SIZE else .005
      return b'jpeg'

    ipc = NS(VisionIpcClient=Client, VisionStreamType=NS(VISION_STREAM_ROAD='road', VISION_STREAM_WIDE_ROAD='wide'))
    modules = {'msgq.visionipc': ipc,
               'openpilot.common.display_scheduling': NS(DisplayScheduler=lambda *a, **kw: NS(update=lambda _: None)),
               'openpilot.common.params': NS(Params=lambda: NS(get_bool=lambda _: True))}
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'frame.json'
      with (patch.dict(sys.modules, modules), patch.object(hud.sys, 'stdin', NS(buffer=NS(read1=lambda _: b'D'))),
            patch.object(hud.os, 'set_blocking'), patch.object(hud.os, 'getppid', return_value=2),
            patch.object(hud.ctypes, 'CDLL'), patch.object(hud.time, 'sleep', side_effect=Done),
            patch.object(hud.time, 'monotonic', side_effect=lambda: now[0]),
            patch.object(hud, 'preview_nv12'), patch.object(hud, 'jpeg_preview', side_effect=encode)):
        with self.assertRaises(Done):
          hud.CameraPublisher.run(path, switchable=True)
      cameras = json.loads(path.read_bytes())['cameras']
      self.assertEqual(set(cameras), {'wide', 'road'})
      self.assertEqual(cameras['road'], json.loads(path.with_suffix('.road').read_bytes()))
      self.assertEqual(cameras['road']['capture_ns'] - cameras['wide']['capture_ns'], 13_000)
      self.assertEqual(reads, [('wide', 0), ('road', 0)])

  def test_live_session_bound_setting_does_not_arm(self):
    with tempfile.TemporaryDirectory() as temp:
      control = Path(temp) / 'enabled'
      key = b'a' * 32
      off = False
      relay = Relay(key, lambda: 1_050_000_000, Path(temp) / 'out', control, lambda: off)
      seq = 0

      def send(setting=None, capable=True):
        nonlocal seq
        seq += 1
        raw = dumps({'request_id': str(seq).zfill(32), 'dual_capable': capable, 'settings': setting})
        return json.loads(relay.exchange(raw, mac(key, raw))[0])

      def change(enabled, expected=False, binding=relay.session):
        return send({'id': str(seq).zfill(32), 'dual_camera': enabled, 'expected': expected, 'session': binding})

      self.assertFalse(send()['dual_camera'])
      for args in ((1,), (True, True), (True, False, 'old')):
        self.assertFalse(change(*args)['settings_ack']['ok'])
      self.assertTrue(change(True)['dual_camera'])
      self.assertFalse(change(True)['settings_ack']['ok'])  # Stale expected state.
      self.assertTrue(relay.dual)
      self.assertTrue(Relay(key, control_path=control).dual_camera)
      send(capable=False)
      self.assertFalse(relay.dual)
      send()
      self.assertTrue(relay.dual)
      relay.publish({'sent': 1.04, 'cameras': {'wide': image(), 'road': image()}, 'n16_ready': True}, {}, {})
      self.assertIsNone(send()['snapshot'])
      self.assertFalse(relay.receipt.issued)
      relay.clock_ns = relay.receipt.clock_ns = lambda: 1_110_000_000
      cams = {'wide': image(21, 1_100_000_000), 'road': image(21, 1_100_010_000)}
      relay.publish(dict(sent=1.105, cameras=cams, n16_ready=True, dual_camera=True), {}, {})
      send()
      self.assertEqual(relay.receipt.issued, {1_100_000_000: (21, 'wide')})
      off = True
      self.assertFalse(change(False, True)['dual_camera'])
      self.assertFalse(Relay(key, control_path=control).dual_camera)
      self.assertFalse(control.exists())

  def test_packet_budget_never_discards_wide_to_fit_road(self):
    relay = Relay(b'x'*32, lambda: 1_050_000_000)
    cams = {k: dict(image(), jpeg='A'*4000) for k in ('wide','road')}
    relay.publish(dict(sent=1.04, cameras=cams, n16_ready=True, dual_camera=True), {}, {})
    raw = dumps(dict(request_id='b'*32, dual_capable=True))
    with patch('tools.n16_cutin.comma.MAX_SNAPSHOT', 6500):
      data = json.loads(relay.exchange(raw, mac(relay.key, raw))[0])
    self.assertEqual(set(data['snapshot']['cameras']), {'wide'})
    self.assertEqual(set(relay.snapshot['cameras']), {'road', 'wide'})

  def test_signed_roundtrip_toggle_reaches_packet_and_status(self):
    with tempfile.TemporaryDirectory() as folder:
      root = Path(folder)
      key = bytes(range(32))
      relay = Relay(key, lambda: 1_050_000_000, root/'out', root/'enabled', lambda: False)
      rx = Receiver(key, root=root, clock=lambda: 1.1)

      def exchange(body):
        data, signature = relay.exchange(body, mac(key, body))
        response = NS(status=200, read=lambda _: data, getheader=lambda _: signature)
        rx.connection = NS(getresponse=lambda: response, close=lambda: None)

      rx.post = exchange
      self.assertFalse(rx.exchange()['dual_camera'])
      self.assertTrue(rx.exchange()['dual_supported'])
      setting = dict(id='p'*32, session=relay.session, expected=False, dual_camera=True)
      (root/'settings.json').write_bytes(dumps(setting))
      reply = rx.exchange()
      self.assertTrue(reply['dual_camera'] and reply['settings_ack']['ok'])
      self.assertTrue(relay.dual)
      self.assertTrue(reply['live_settings'])
      relay.clock_ns = relay.receipt.clock_ns = lambda: 1_090_000_000
      cams = {name: dict(image(21, 1_070_000_000), width=384, height=240, jpeg='AA==') for name in ('road', 'wide')}
      relay.publish(dict(sent=1.08, cameras=cams, n16_ready=True, dual_camera=relay.dual), {}, {})
      rx.exchange()
      packet = json.loads((root/'input.packet').read_bytes()[8:])
      self.assertTrue(packet['dual_camera'])
      self.assertEqual(set(packet['cameras']), {'road', 'wide'})
      self.assertEqual(json.loads((root/'video.json').read_bytes())['camera'], 'wide')

  def test_live_switch_discards_prior_pairs_and_only_grants_fresh_captures(self):
    with tempfile.TemporaryDirectory() as folder:
      root = Path(folder)
      control, target = root/'enabled', root/'out'
      control.write_bytes(b'1')
      now = 1_040_000_000
      relay = Relay(b'x'*32, lambda: now, target, control, lambda: False)
      seq = itertools.count()

      def exchange(**fields):
        raw = dumps(dict(request_id=str(next(seq)).zfill(32), session=relay.session, dual_capable=True, pair_entry=True, **fields))
        return json.loads(relay.exchange(raw, mac(relay.key, raw))[0])

      def switch(enabled):
        setting = dict(id=str(next(seq)).zfill(32), session=relay.session, expected=not enabled, dual_camera=enabled)
        response = exchange(settings=setting)
        self.assertTrue(response['settings_ack']['ok'])
        self.assertEqual(response['dual_camera'], enabled)
        self.assertIsNone(response['snapshot'])
        self.assertFalse(target.exists() or relay.receipt.pairs or relay.receipt.issued)
        self.assertTrue(response['control_enabled'])

      def publish(wide, road):
        relay.publish(dict(sent=now*1e-9, cameras={'wide': image(42, wide), 'road': image(42, road)},
                           n16_ready=True, dual_camera=True, preview_only=False), {}, {})
        return exchange()['snapshot']

      target.write_bytes(b'old')
      switch(True)
      now += 50_000_000
      self.assertEqual(set(publish(1_041_000_000, 1_039_000_000)['cameras']), {'wide'})
      self.assertFalse(relay.receipt.pairs)
      self.assertTrue(publish(1_060_000_000, 1_061_000_000)['pair_entry'])
      self.assertTrue(relay.receipt.pairs)
      switch(False)
      self.assertIsNone(publish(1_060_000_000, 1_061_000_000))
      now += 50_000_000
      new = publish(1_110_000_000, 1_111_000_000)
      self.assertFalse(new['dual_camera'] or new.get('pair_entry'))
      self.assertEqual(set(new['cameras']), {'wide'})
      self.assertEqual(relay.receipt.issued, {1_110_000_000: (42, 'wide')})

  def test_reused_tensor_matches_bgr_letterbox_with_strided_jpeg_views(self):
    import cv2
    import numpy as np
    from .detector import prepare
    rng = np.random.default_rng(16)
    for width, height in ((640, 192), (384, 256), (320, 192), (640, 448)):
      frame = rng.integers(0, 256, (240, 384, 3), np.uint8)[:, :, ::-1]
      target = np.full((1, 3, height, width), np.nan, np.float32)
      for image in (frame, frame[:192], frame[:, :160]):
        got, (w, h, x, y) = prepare(image, (width, height), target)
        letterbox = np.full((height, width, 3), 114, dtype=np.uint8)
        letterbox[y:y+h, x:x+w] = cv2.resize(np.ascontiguousarray(image), (w, h), interpolation=cv2.INTER_LINEAR)
        expected = np.ascontiguousarray(letterbox[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        expected *= np.float32(1 / 255.)
        self.assertIs(got, target)
        np.testing.assert_array_equal(got, expected)

  def test_graph_and_pinned_storage_are_released_once_after_stream_sync(self):
    from .detector import Trt
    log = []
    def record(name):
      return lambda arg: log.append((name, arg))
    net = object.__new__(Trt)
    net.cuda = NS(cudaStreamSynchronize=record('sync'), cudaGraphExecDestroy=record('graph'),
                  cudaStreamDestroy=record('stream'), cudaFreeHost=record('host'), cudaFree=record('device'))
    net.stream, net.graph, net.host, net.ptrs = 1, 2, [3, 4], [5, 6]
    net.close()
    net.close()
    self.assertEqual(log, [('sync', 1), ('graph', 2), ('stream', 1), ('host', 3), ('host', 4), ('device', 5), ('device', 6)])

  def test_shared_weights_have_independent_binding_and_stream_ownership(self):
    from .detector import Trt
    sequence = itertools.count(1)
    frees = []
    cuda = NS(cudaError_t=NS(cudaSuccess=0), cudaDeviceGetStreamPriorityRange=lambda: (0, 1, 0),
              cudaStreamCreateWithPriority=lambda *_: (0, next(sequence)), cudaMalloc=lambda *_: (0, next(sequence)),
              cudaStreamSynchronize=lambda _: None, cudaStreamDestroy=lambda _: None, cudaFree=frees.append)
    engine = NS(create_execution_context=lambda: NS(set_tensor_address=lambda *_: True))
    primary = object.__new__(Trt)
    primary.logger = primary.runtime = None
    primary.engine, primary.cuda = engine, cuda
    primary.shape, primary.size = (1, 3, 256, 384), (384, 256)
    primary._allocate('image', 'detections')
    peer = primary.new_context()
    self.assertIs(primary.engine, peer.engine)
    self.assertIsNot(primary.context, peer.context)
    self.assertNotEqual(primary.stream, peer.stream)
    self.assertTrue(set(primary.ptrs).isdisjoint(peer.ptrs))
    peer.close()
    self.assertTrue(set(primary.ptrs).isdisjoint(frees))
    primary.close()
    self.assertEqual(len(set(frees)), 4)

  def test_bridge_requires_current_live_peer(self):
    link = dict(session='j'*32, updated=time.monotonic(), connected=True, parked=False, dual_camera=False, dual_supported=True, live_settings=True)
    b = Bridge(NS(status=dict), lambda _: link, Path('.'))
    request = dict(enabled=True, expected=False, binding=link['session'])

    async def apply(cmd):
      link['dual_camera'] = cmd['dual_camera']

    with patch.object(b, 'send_setting', new_callable=AsyncMock, side_effect=apply) as send:
      for invalid in ({'updated': time.monotonic()-1}, {'connected': False}, {'dual_supported': False}, {'live_settings': False}):
        with patch.dict(link, invalid), self.assertRaises(ValueError):
          asyncio.run(b.set_dual_camera(request))
      for change in ({'binding': 'stale'}, {'expected': True}, {'enabled': 1}, {'enabled': 'false'}, {'arm': True}):
        with self.assertRaises(ValueError):
          asyncio.run(b.set_dual_camera(dict(request, **change)))
      send.assert_not_called()
      asyncio.run(b.set_dual_camera(request))
      send.assert_awaited_once_with(dict(dual_camera=True, expected=False, session=link['session']))


def result(*items):
  dets, tracks = [], []
  for b, key, state in items:
    corners = [b.x1, b.y1, b.x2, b.y2]
    dets.append(dict(box=corners, confidence=b.score, kind=b.cls))
    if key:
      tracks.append(dict(id=key, side='right', state=state, range_estimate=12, box=[round(v, 5) for v in corners],
                         entered_at=12.3 if state == 'confirmed' else None, entry=None))
  return dict(frame=20, detections=dets, tracks=tracks, measurements=[], camera='wide')


class AssociationTest(unittest.TestCase):
  def setUp(self):
    frame = sample(0)
    self.wide = replace(frame, shape=(1928, 1208), wide_rotation=(0., 0., 0.), lane=replace(frame.lane, focal=567/1928))
    self.road = replace(frame, camera='road', shape=(1928, 1208), lane=replace(frame.lane, focal=2648/1928))
    self.project = projection(self.wide, self.road)
    self.car = Box(.66, .42, .85, .64, .92, 2)
    self.small = self.project(self.car)

  def test_partially_clipped_duplicate_different_vehicle_classes(self):
    truck = replace(self.car, x2=1., cls=7)
    wide = replace(self.project(truck), cls=2, x2=.648)
    primary = result((wide, 31, 'adjacent'))
    primary['measurements'] = [{'trackId': 31}]
    other = result((truck, 98, 'confirmed'), (replace(truck, cls=5, score=.37), None, None))
    merged = Fusion().merge(primary, other, self.project)
    self.assertEqual(merged['boxes'], 1)
    self.assertEqual(len(merged['tracks']), 1)
    self.assertEqual(merged['tracks'][0]['state'], 'confirmed')
    self.assertEqual(display_detections(merged)[0]['track_id'], 31)
    self.assertEqual(display_detections(merged)[0]['cutin_state'], 'confirmed')
    self.assertEqual(merged['measurements'], [{'trackId': 31}])
    self.assertEqual(primary['tracks'][0]['state'], 'adjacent')

  def test_inner_edge_of_an_entering_sliver_in_both_orientations(self):
    for right in (True, False):
      a = Box(.601, .46, .771, .576, .87, 2)
      b = Box(.946, .554, .9993, .972, .44, 2)
      if not right:
        a, b = (replace(x, x1=1-x.x2, x2=1-x.x1) for x in (a, b))
      rot = (.0, .0264, -.0167 if right else .0167)
      project = projection(replace(self.wide, wide_rotation=rot), self.road)
      output = Fusion().merge(result((a, 1, 'adjacent')), result((b, 3, 'approach')), project)
      self.assertEqual(output['boxes'], 1)
      self.assertEqual(output['matched_vehicles'], 1)
      distractor = replace(b, y1=.28, y2=.56)
      self.assertEqual(Fusion().merge(result((a, 1, 'adjacent')), result((distractor, 3, 'approach')), project)['boxes'], 2)

  def test_two_nearby_cars_and_reversed_detection_order(self):
    other = replace(self.car, x1=.45, x2=.63)
    a = result((self.small, 1, 'confirmed'), (self.project(other), 2, 'adjacent'))
    b = result((other, 1, 'adjacent'), (self.car, 2, 'entering'))
    merged = Fusion().merge(a, b, self.project)
    self.assertEqual(merged['boxes'], 2)
    self.assertEqual([t['id'] for t in merged['tracks']], [1, 2])
    self.assertEqual([d['cutin_state'] for d in display_detections(merged)], ['confirmed', None])

  def test_handoff_and_road_only_do_not_create_control_contacts(self):
    f = Fusion()
    b = result((self.car, 2, 'confirmed'))
    b['measurements'] = [{'trackId': 2}]
    rows = [f.merge(a, b, self.project) for a in (result(), result((self.small, 3, 'entering')), result())]
    self.assertEqual(len({r['tracks'][0]['id'] for r in rows}), 1)
    self.assertTrue(all(r['measurements'] == [] and r['boxes'] == 1 for r in rows))
    self.assertAlmostEqual(rows[0]['detections'][0]['box'][0], .5 + .16 * 567/2648)
    self.assertEqual(f.merge(result(), result(), self.project)['tracks'], [])

  def test_sync_and_rotation(self):
    self.assertTrue(paired(image(), image(20, 1_000_100_000)))
    for img in [None, image(21), image(20, 1_030_000_000), {'frame': 20}]:
      self.assertFalse(paired(image(), img))
    for bad in (replace(self.road, frame=90), replace(self.road, model_ns=123), replace(self.road, source_ns=9)):
      with self.assertRaises(ValueError):
        projection(self.wide, bad)
    turn = projection(replace(self.wide, wide_rotation=(0., 0., .035)), self.road)
    self.assertGreater(turn(self.car).mid, self.small.mid)

  def test_different_sides_and_ranges_are_not_collapsed(self):
    a = result((self.small, 1, 'approach'))
    for fields in ({'side': 'left'}, {'range_estimate': 25}):
      b = result((self.car, 2, 'approach'))
      b['tracks'][0].update(fields)
      self.assertEqual(Fusion().merge(a, b, self.project)['boxes'], 2)

  def test_regular_camera_can_confirm_when_wide_cannot_see_the_car(self):
    clock = [0.]
    worker = DualCamera(None, None, clock=lambda: clock[0])
    rows = []
    for i in range(9):
      s = replace(sample(i), camera='road')
      clock[0] = s.arrival + .001
      task = Future()
      task.set_result([box(i, right=True)])
      job = Job(task, clock[0], s, self.project, s.arrival)
      rows.append(worker.finish(job, dict(result(), frame=s.frame)))
    self.assertEqual(rows[4]['tracks'][0]['state'], 'confirmed')
    self.assertFalse(any(r['measurements'] for r in rows))
    self.assertEqual(len({r['tracks'][0]['id'] for r in rows}), 1)

  def test_disabled_missing_late_and_failed_road_never_block_wide(self):
    worker = DualCamera(None, None, clock=lambda: 1.05)
    self.assertIsNone(worker.begin({}, 1.))
    self.assertIsNone(worker.pool)
    self.assertIsNone(worker.begin({'dual_camera': True, 'cameras': {'wide': image()}}, 1.))
    base = result((self.small, 1, 'approach'))
    self.assertIs(worker.finish(None, base), base)
    stale = Future()
    stale.set_result([self.car])
    self.assertIs(worker.finish(Job(stale, 1., self.road, self.project, 1.), base), base)
    fault = Future()
    fault.set_exception(RuntimeError('test'))
    self.assertIs(worker.finish(Job(fault, 1.05, self.road, self.project, 1.), base), base)
    self.assertTrue(worker.fault)
    worker.close()
