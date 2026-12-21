"""Offline tests. N16_PRESERVED_SOURCE optionally selects the actual archived JSON packager."""

import asyncio
import base64
import io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch
from aiohttp.test_utils import TestClient, TestServer
from aiohttp import web

from . import cutin_report as cr


def sample(buffer, i, now, alert=False, session='our-session', data='AAAAAAAA', wrong=False, preview=False):
  stamp = (i+60)*100000000
  vehicle = dict(id=13, state='approach' if alert else 'adjacent', kind='car', side='right', gap=.02,
                 camera='road', confidence=.91, basis='real', inward=.1, box=[.25, .3, .45, .51],
                 range_estimate=16.1, secret='never-send', jpeg='never-send')
  wide = dict(frame=i, capture_ns=stamp, jpeg=data)
  frame = dict(session=session, received=now, frame=wide, road_video=wide)
  result = dict(frame=i, source_ns=stamp, driving_model='n16', tracks=[vehicle], preview_only=preview, road_ns=stamp-1000,
                display=[dict(visual_id=5, kind=2, box=[.4,.3,.7,.6])], plan=dict(reason='no_crossing', native_a=.4, planned_a=.4))
  application = dict(frameId=i, sourceTimestampNs=stamp-1000, applied=True, age_ms=15, supported=True, controller_confirmed=True,
                     beforeAcceleration=.2, afterAcceleration=-.1, commanded_acceleration=-.11, long_active=True)
  link = dict(session='mismatch' if wrong else session, connected=True, updated=now, driving_model='n16', application=application)
  state = dict(updated=now, state='observing', current=result)
  buffer.ingest(link, frame, state, {}, now)


def incident():
  from PIL import Image
  jpeg = io.BytesIO()
  Image.new('RGB', (384, 240), 'red').save(jpeg, 'JPEG')
  image = base64.b64encode(jpeg.getvalue()).decode()
  buffer = cr.Buffer()
  for i in range(107):
    sample(buffer, i, time.monotonic()-12+i/10, i in (50, 51), data=image)
  return buffer


class History(unittest.TestCase):
  def test_window_identity_feedback_and_expiry(self):
    buffer = incident()
    self.assertEqual(len(buffer.scenes), 1)
    event = buffer.scenes[-1]
    self.assertEqual(event.info()['samples'], 101)
    self.assertEqual(event.info()['wide'], 101)
    trace = event.trace()
    self.assertLessEqual(len(trace['frames']), 100)
    center, = [r for r in trace['frames'] if r['ms'] == 0]
    self.assertEqual(center['frame'], 50)
    self.assertEqual(center['tracks'][0][:3], [13, 'road', 'right'])
    self.assertEqual(center['wide'][0][0], 5)
    self.assertEqual(center['applied_plan'][1:3], [True, True])
    self.assertNotIn('never-send', json.dumps(trace))
    buffer.expire(time.monotonic()+1801)
    self.assertFalse(buffer.scenes)

  def test_mismatched_or_preview_frames_do_not_trigger(self):
    b = cr.Buffer()
    sample(b, 1, 10, True, wrong=True)
    sample(b, 2, 11, True, preview=True)
    self.assertFalse(b.scenes)
    sample(b, 3, 12, True)
    sample(b, 4, 12.1, True, session='new')
    self.assertEqual([s.info()['samples'] for s in b.scenes], [1, 1])
    for i in range(5, 94, 18):
      sample(b, i, 13+i/10, True, session='new')
    self.assertEqual(len(b.scenes), 3)

  def test_plain_mp4_and_frame_index(self):
    event = incident().scenes[0]
    clip = cr.camera_mp4(event.records['wide'], 'wide', event, 'a'*32)
    self.assertEqual(clip[4:8], b'ftyp')
    info = json.loads(clip[clip.rindex(b'js89')+4:])
    self.assertEqual(info['ms_frame'][50], [0, 50])
    with tempfile.TemporaryDirectory() as tmp:
      files = cr.stage_video(event, 'a'*32, Path(tmp))
      self.assertEqual(len(files), 2)
      for f in files:
        raw = (Path(tmp)/(f['camera']+'.mp4')).read_bytes()
        self.assertEqual(cr.sha(raw), f['sha256'])
        self.assertEqual(raw[4:8], b'ftyp')


class Transfer(unittest.IsolatedAsyncioTestCase):
  async def test_short_notice_between_polls_and_exact_image_session(self):
    b = cr.Buffer()
    now = time.monotonic()
    link = dict(connected=True, session='a', updated=now, driving_model='n16')
    video = dict(session='a', received=now, frame=dict(frame=81, capture_ns=3333, jpeg='AAAAAAAA'))
    observer = dict(state='observing', updated=now, current=dict(frame=81, source_ns=3333, driving_model='n16',
                    tracks=[dict(id=7, side='left', state='approach')]))
    b.queue.extend([(video, {}), (video, observer), (video, {})])
    worker = asyncio.create_task(b.run(lambda k: link if k == 'link.json' else {}))
    try:
      for _ in range(50):
        if b.scenes:
          break
        await asyncio.sleep(.01)
      self.assertEqual(b.scenes[0].info()['targets'], [7])
    finally:
      worker.cancel()
      await asyncio.gather(worker, return_exceptions=True)

  async def test_resume_confirmed_offsets_and_remote_digest(self):
    raw = b'x'*1100001
    rid = 'a'*32
    fields = dict(camera='wide', name='a'*8+'--'+'b'*10+'--0--qcamera.mp4', bytes=len(raw), sha256=cr.sha(raw))
    state = dict(id='DL-'+'5'*32, receipt='JS-9001', request_id=rid, key='1'*64, files=[fields])
    data, progress = bytearray(raw[:524288]), []
    verified = False

    async def server(req):
      self.assertEqual(json.loads(req['manifest'])['js_receipt'], 'JS-9001')
      if req['action'] == 'chunk':
        self.assertEqual(req['offset'], len(data))
        block = base64.b64decode(req['data'])
        self.assertEqual(cr.sha(block), req['sha256'])
        data.extend(block)
      complete = req['action'] == 'finish'
      return dict(ok=True, id=state['id'], offsets=[len(data)], complete=complete,
                  files=[dict(id='drive-fake', sha256_verified=verified, md5_verified=True, bytes=len(data))])

    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp)
      (path/'wide.mp4').write_bytes(raw)
      with self.assertRaises(ValueError):
        await cr.send_video(path, state, lambda *args: progress.append(args), server)
      self.assertEqual(data, raw)
      self.assertEqual(progress[0], ('video', 524288, len(raw)))
      verified = True
      await cr.send_video(path, state, lambda *args: progress.append(args), server)
      self.assertEqual(progress[-1], ('verify', len(raw), len(raw)))


@unittest.skipUnless(os.environ.get('N16_PRESERVED_SOURCE'), 'archived Jetson viewer required')
class ArchivedViewer(unittest.IsolatedAsyncioTestCase):
  async def asyncSetUp(self):
    import tools
    tools.__path__.append(str(Path(os.environ['N16_PRESERVED_SOURCE'])/'tools'))
    from tools.sidevision import github_diagnostics as gh
    self.gh = gh
    folder = tempfile.TemporaryDirectory()
    self.addCleanup(folder.cleanup)
    self.root = Path(folder.name)
    self.public = []

    async def local(raw, digest):
      self.public.append(raw)
      base = 'https://github.com/'+gh.REPOSITORY
      return dict(schema=12, id=digest, sha256=digest, repository=gh.REPOSITORY, number=9001, receipt='JS-9001',
                  issue_url=base+'/issues/9001', file_url=base+'/blob/master/test')

    self.collect = AsyncMock(return_value=dict(ssid='never-send', hardware=dict(test=True)))
    self.make = lambda: cr.Intake(gh.Reports(self.root, self.collect, type('Client', (), {'submit': staticmethod(local)})()), gh)
    self.item = self.make()
    self.item.buffer = incident()
    self.request = dict(request_id='e'*32, event=self.item.buffer.scenes[-1].key, video=True)

  async def run_request(self, data):
    await self.item.start(data)
    if self.item.base.task:
      await self.item.base.task
    return self.item.status()

  async def test_consent_failure_restart_and_independent_receipts(self):
    with patch.object(cr, 'stage_video', side_effect=ValueError), patch.object(cr, 'send_video', new_callable=AsyncMock) as upload:
      with self.assertRaises(ValueError):
        await self.item.start(dict(self.request, event='unknown'))
      self.assertIn('notice', await self.run_request(self.request))
      self.assertEqual(self.public, [])
      upload.assert_not_awaited()
    with patch.object(cr, 'send_video', side_effect=OSError('never-send')):
      result = await self.run_request(self.request)
    self.assertEqual(result.get('receipt'), 'JS-9001', result)
    self.assertEqual(result['attachment'], 'pending')
    self.assertNotIn('never-send', json.dumps(result))
    with self.assertRaises(ValueError):
      await self.item.start(dict(request_id='9'*32))
    raw, = self.public
    self.assertLessEqual(len(raw), self.gh.MAX_REPORT)
    trace = json.loads(raw)['diagnostics']['cutin_event']
    self.assertEqual(trace['trigger'][0][0], 13)
    self.assertTrue(trace['video_requested'])
    for sensitive in (b'never-send', b'jpeg', b'DL-', b'our-session', b'/9j/', b'wide.mp4', b'--qcamera'):
      self.assertNotIn(sensitive, raw)
    self.item = self.make()
    with patch.object(cr, 'send_video', new_callable=AsyncMock) as transfer:
      result = await self.run_request(dict(request_id=self.request['request_id'], action='retry'))
      self.assertEqual(transfer.await_args.args[1]['receipt'], 'JS-9001')
    self.assertEqual(result['attachment'], 'verified')
    self.assertEqual(len(self.public), 1)
    self.assertFalse(list(self.item.directory.iterdir()))

  async def test_disabled_no_clip_and_public_retry(self):
    original = self.item.base.client
    self.item.base.client = AsyncMock()
    self.item.base.client.submit.side_effect = OSError
    with patch.object(cr, 'stage_video') as stage, patch.object(cr, 'send_video') as send:
      first = await self.run_request(dict(self.request, video=False))
      self.assertEqual(first['state'], 'failed')
      self.item.base.client = original
      second = await self.run_request(dict(request_id=first['request_id'], action='retry'))
      self.assertEqual(second['sha256'], first['sha256'])
      self.assertEqual(second['attachment'], 'none')
      self.collect.assert_awaited_once()
      stage.assert_not_called()
      send.assert_not_called()

  async def test_omit_or_expire_never_reposts(self):
    for expire in (False, True):
      self.request['request_id'] = ('c' if expire else 'd')*32
      with patch.object(cr, 'send_video', side_effect=OSError):
        first = await self.run_request(self.request)
      self.assertEqual(first['attachment'], 'pending')
      if expire:
        with patch.object(cr.time, 'time', return_value=time.time()+86401):
          self.item.expire()
        self.assertEqual(self.item.status()['attachment'], 'expired')
      else:
        status = await self.item.start(dict(request_id=first['request_id'], action='omit'))
        self.assertEqual(status['attachment'], 'omitted')
      self.assertFalse((self.item.directory/'pending.json').exists())
      self.assertEqual(self.item.status()['receipt'], 'JS-9001')
    self.assertEqual(len(self.public), 2)

  async def test_original_route_is_guarded_and_download_works(self):
    app = web.Application()
    original = self.gh.add_routes
    with cr.install(self.gh, lambda name: {}):
      self.gh.add_routes(app, self.root, self.collect)
    self.assertIs(self.gh.add_routes, original)
    path = '/api/diagnostic-report'
    with patch.object(self.gh.Intake, 'submit', new_callable=AsyncMock, side_effect=OSError):
      async with TestClient(TestServer(app)) as client:
        origin = {'Origin': str(client.make_url('/')).rstrip('/')}
        self.assertEqual((await client.post(path, json=self.request)).status, 403)
        self.assertEqual((await client.post(path, json=self.request, headers=origin)).status, 409)
        self.assertEqual((await client.post(path, json=dict(request_id='b'*32), headers=origin)).status, 202)
        for _ in range(100):
          result = await (await client.get(path)).json()
          if not result['busy']:
            break
          await asyncio.sleep(.01)
        self.assertEqual(result['state'], 'failed')
        file = await client.get(path+'/file')
        self.assertNotIn('cutin_event', json.loads(await file.read())['diagnostics'])
