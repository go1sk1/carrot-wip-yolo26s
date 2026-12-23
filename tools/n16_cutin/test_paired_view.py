"""Viewer camera isolation, trusted two-device checkpoint and actual Git rollback tests."""

from concurrent.futures import Future
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from . import checkpoint as cp, update
from .comma import Relay, screen_cameras
from .dual import DualCamera, Job
from .observe import ViewBudget, finish_frame, wide_display
from .test_cutin import sample, box
from .viewer import AdaptedPreview, cutin_markup, split_markup, wide_presentation_markup, wide_recovery_markup
from .wire import dumps, mac


class DisplayTest(unittest.TestCase):
  def test_wide_only_viewer_renders_legacy_option_hidden_and_disabled(self):
    from .viewer import camera_markup
    original = '<label class="option"><input type="checkbox" id="trackAutomatic">'
    markup = camera_markup(original)
    self.assertIn('id="dualCameraLegacyControl" hidden', markup)
    self.assertIn('id="dualCamera" disabled', markup)
    self.assertIn('기본 구성: 광각 YOLO 감지', markup)
    self.assertEqual(markup.count('id="trackAutomatic"'), 1)

  def test_wide_retry_keeps_unknown_archives_intact(self):
    page = """ root.SidevisionStream={unpack,connect,transferClock};
stopVideo=SidevisionStream.connect('video',{fallback:()=>poll(mine)});
stopRecognition=SidevisionStream.connect('overlays',{fallback:()=>pollRecognition(mine)});
async function poll(mine){
 while(mine===generation){
  try{
   const arrived=performance.now();if(mine!==generation)return;
   await draw(data,mine,arrived);
  }catch{if(mine===generation){networkConnected=false;}}
  if(retry)await new Promise(resolve=>setTimeout(resolve,250));
 }
}
async function pollRecognition(mine){
 while(mine===generation){
  const arrived=performance.now();if(mine!==generation)return;
  await drawRecognition(data,mine,arrived);
  if(retry)await new Promise(resolve=>setTimeout(resolve,250));
 }
}"""
    updated = wide_recovery_markup(page)
    self.assertEqual(updated.count('SidevisionStream.resume('), 2)
    self.assertEqual(updated.count('if(retry&&active())'), 2)
    self.assertEqual(updated.count('arrived,active);'), 2)
    self.assertEqual(updated.count('if(mine!==generation||!active())return;'), 2)
    self.assertIn('if(mine===generation&&active()){networkConnected=false;', updated)
    self.assertEqual(wide_recovery_markup(updated), updated)
    for key in ('while(mine===generation){', 'fallback:()=>poll(mine)', 'await drawRecognition(data,mine,arrived);',
                'arrived=performance.now();if(mine!==generation)return;', ' root.SidevisionStream={unpack,connect,transferClock};'):
      for malformed in (page.replace(key, '', 1), page + key):
        self.assertEqual(wide_recovery_markup(malformed), malformed)

  def test_wide_display_adapts_only_the_known_streaming_draw(self):
    signature = 'async function draw(data,mine,arrived,current=()=>true){'
    guard = ' if(mine!==generation||!current()){image.close?.();return}'
    end = ' if(resume||(recognitionUntil&&now>=recognitionUntil))renderContinuity();'
    live, poll = 'await draw(data,mine,arrived,current)', 'await draw(data,mine,arrived)'
    page = '\n'.join((live, signature, guard, 'renderCost(now-start);', end, '}', poll))
    changed = wide_presentation_markup(page)
    self.assertIn('await draw(data,mine,arrived,current,true)', changed)
    self.assertEqual(changed.count(poll), 1)
    self.assertIn('renderCost(decoded-start+now-paintAt);', changed)
    self.assertEqual(changed.count(guard), 2)  # After decode and before deferred paint.
    self.assertEqual(changed.count('window.n16Wide?.stage?.('), 1)
    self.assertEqual(wide_presentation_markup(changed), changed)
    for marker in (signature, guard, end, live):
      for candidate in (page.replace(marker, ''), page + marker):
        self.assertEqual(wide_presentation_markup(candidate), candidate)
    reversed_body = page.replace(guard, '').replace(end, end + guard)
    self.assertEqual(wide_presentation_markup(reversed_body), reversed_body)

  def test_late_road_is_screen_only_and_is_not_replayed(self):
    from .transport import Receiver, detector_packet
    from .wire import paired
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      receiver = Receiver(b'a' * 32, root=root)
      receiver.session = 'current'
      def image(i):
        return dict(frame=i, capture_ns=1_000_000_000 + i * 50_000_000, width=384, height=240, jpeg='YQ==')
      def send(i, road, **kwargs):
        wide = image(i)
        packet = dict(cameras=dict(wide=wide, road_preview=road), dual_camera=True, road_view=True, **kwargs)
        self.assertFalse(paired(wide, packet['cameras'].get('road')))
        receiver.publish_video(packet, wide['capture_ns'] + 5_000_000, i * .05)
        mailbox = detector_packet(packet)
        self.assertEqual(mailbox['cameras'], {'wide': wide})
        return json.loads((root/'video.json').read_bytes()).get('road_video'), mailbox
      late, sample = send(21, image(20))
      self.assertEqual((late['frame'], late['capture_ns'], late['independent']), (20, 2_000_000_000, True))
      self.assertEqual(sample['display_road'], image(20))
      self.assertIsNone(send(22, image(20))[0])
      self.assertIsNone(send(24, image(21))[0])
      self.assertIsNone(send(25, dict(image(25), capture_ns=image(25)['capture_ns'] + 10_000_000))[0])
      self.assertIsNone(send(26, dict(image(26), width=640))[0])
      fresh, sample = send(29, image(29))
      self.assertNotIn('display_road', sample)
      self.assertEqual(fresh['frame'], 29)
      self.assertEqual(receiver.road_stats['gaps_350ms'], 1)
      self.assertEqual(receiver.road_stats['frames'], 2)

  def test_pause_drains_only_a_granted_jpeg_without_authorizing_inference(self):
    from .transport import Receiver, detector_packet
    wide = dict(frame=20, capture_ns=1_000_000_000, width=384, height=240, jpeg='YQ==')
    pair = {'wide': wide, 'road': dict(wide, jpeg='Yg==')}
    drain = screen_cameras(pair, dual=False, display=False, video=True)
    self.assertEqual(set(drain), {'wide', 'road_preview'})
    self.assertEqual(screen_cameras(pair, False, False, False), {'wide': wide})
    self.assertEqual(screen_cameras(drain, True, False, False), {'wide': wide})
    self.assertIs(screen_cameras(pair, True, False, False), pair)
    packet = dict(cameras=drain, road_view=False, view_paused=True, dual_camera=False)
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      receiver = Receiver(b'a' * 32, root=root)
      receiver.publish_video(packet, 1_040_000_000, 3.)
      self.assertEqual(json.loads((root/'video.json').read_bytes())['road_video']['jpeg'], 'Yg==')
      self.assertEqual(receiver.road_stats['drained'], 1)
      sample = detector_packet(packet)
      self.assertEqual(sample['cameras'], {'wide': wide})
      self.assertNotIn('display_road', sample)
      self.assertIsNone(DualCamera(None, None).begin(sample, 3.))

  def test_independent_preview_survives_switch_only_above_floor_and_cannot_issue_pair(self):
    key = b'a' * 32
    relay = Relay(key, lambda: 1_050_000_000)
    relay.dual_capable = relay.dual_camera = True
    relay.camera_floor = 980_000_000
    wide = dict(frame=20, capture_ns=1_000_000_000, capture_time=1.)
    for i, stamp in enumerate((980_000_000, 1_000_000_000)):
      cameras = dict(wide=wide, road_preview=dict(wide, capture_ns=stamp))
      relay.publish(dict(cameras=cameras, sent=1., dual_camera=True, n16_ready=True, preview_only=False, road_view=True), {}, {})
      req = dumps(dict(request_id=str(i) * 32, session=relay.session, dual_capable=True, pair_entry=True, road_view=True, road_video=True))
      snapshot = json.loads(relay.exchange(req, mac(key, req))[0])['snapshot']
      self.assertEqual('road_preview' in snapshot['cameras'], i == 1)
      self.assertFalse(snapshot.get('pair_entry'))
      self.assertFalse(relay.receipt.pairs)

  def test_lane_free_boxes_are_bound_to_road_capture_and_session(self):
    from .viewer import screen_boxes
    road = dict(frame=19, capture_ns=900_000_000, session='s', received=9.8,
                detections=[dict(box=[.25, .25, .5, .5], confidence=.8, kind=2)])
    observer = dict(state='lane_unavailable', road_display=road)
    video = dict(session='s', received=9.95, road_video=dict(frame=22, capture_ns=1_050_000_000))
    with patch('tools.n16_cutin.viewer.time.monotonic', return_value=10.):
      result = screen_boxes(observer, video)
      self.assertEqual(result['detections'][0]['box'], [96, 60, 192, 120])
      self.assertAlmostEqual(result['age_ms'], 150)
      self.assertEqual(set(result), {'mode', 'frame', 'age_ms', 'detections'})
      for change in (dict(session='b'), dict(frame=17), dict(frame=22), dict(capture_ns=1_060_000_000), dict(received=9.7)):
        self.assertIsNone(screen_boxes(dict(observer, road_display=dict(road, **change)), video))
      self.assertIsNone(screen_boxes(dict(observer, state='observing'), video))

  def test_real_lines_suppress_stale_virtual_overlay_on_road_view(self):
    from .viewer import screen_boxes

    virtual = {'width_m': 3.2, 'range_m': 30}
    lines = [[[1, 2], [2, 3], [3, 4]], [[8, 2], [7, 3], [6, 4]]]
    road = dict(frame=19, capture_ns=900_000_000, session='s', received=9.9,
                detections=[], virtual_lane=virtual, lanes_pixels=lines)
    video = dict(session='s', received=9.95, road_video=dict(frame=19, capture_ns=900_000_000))
    with patch('tools.n16_cutin.viewer.time.monotonic', return_value=10.):
      result = screen_boxes(dict(state='lane_unavailable', road_display=road), video)
      self.assertEqual(result['lanes_pixels'], lines)
      self.assertNotIn('virtual_lane', result)
      result = screen_boxes(dict(state='lane_unavailable', road_display=dict(road, lanes_pixels=[])), video)
      self.assertEqual(result['virtual_lane'], virtual)

  def test_no_observation_is_waiting_in_live_and_inactive_views(self):
    html = cutin_markup("""
      if(input.accepted===false){detail='거절 · '+detail;}
      result.inputWarning=input.accepted===false;
      if(!active&&!requested&&input.accepted===false){result.state='YOLO 입력 거절 · '+reasonText(input.reason);}
      if(input.accepted===true&&input.reason==='receiving')detail='수락';
    """)
    self.assertEqual(html.count("input.accepted===false&&input.reason!=='observation_unavailable'"), 3)
    self.assertIn("if(input.accepted===true&&input.reason==='receiving')detail='수락'", html)
    self.assertIn("detail='거절 · '+detail", html)

  def test_pressure_selects_only_an_existing_road_engine(self):
    budget = ViewBudget()
    detector = NS(wide=object(), road_small=object())
    view = dict(road_view=True, preview_only=False, n16_ready=True, cutin_link=dict(session='a'))
    self.assertIsNone(budget.select(detector, view, 39., 1.))
    self.assertIs(budget.select(detector, dict(view, view_paused=True), 45., 2.), detector.road_small)
    self.assertIs(budget.select(detector, view, 39., 2.74), detector.road_small)
    self.assertIsNone(budget.select(detector, view, 39., 2.75))
    self.assertIsNone(budget.select(detector, dict(view, preview_only=True), None, 3.))
    detector.road_small = None
    self.assertIsNone(budget.select(detector, view, 46., 5.))

  def test_smaller_road_context_does_not_call_wide_or_change_the_input_jpeg(self):
    from unittest.mock import Mock
    worker = DualCamera(None, NS(model=None))
    self.addCleanup(worker.close)
    light = Mock(return_value=[box(3)])
    pixels = object()
    with patch('tools.n16_cutin.dual.decode_jpeg', return_value=pixels):
      worker.compact = light
      work = worker.submit_display(b'jpeg', float('inf'))
      worker.compact = None
      self.assertEqual(len(work.result(timeout=2)), 1)
      light.assert_called_once_with(pixels)
      self.assertIsNone(worker.peer)

  def test_display_uses_original_camera_boxes_and_keeps_control_contacts(self):
    result = dict(frame=8, source_ns=99, detections=['fused'], tracks=['control'],
                  wide_view=dict(detections=['wide'], tracks=['visual']))
    self.assertEqual(wide_display(result), dict(frame=8, source_ns=99, detections=['wide'], tracks=['visual']))
    self.assertEqual((result['detections'], result['tracks']), (['fused'], ['control']))
    self.assertIs(wide_display(result), result)

  def test_only_pairs_and_model_budget(self):
    wide = sample(4)
    worker = DualCamera(None, None)
    data = {'road_view': True, 'dual_camera': False, 'pair_entry': True}
    self.assertIsNone(worker.begin(data, wide.arrival, replace(wide, model_ms=45.0)))
    self.assertEqual(worker.reason, 'n16_priority')
    self.assertIsNone(worker.begin(data, wide.arrival, wide))
    self.assertEqual(worker.reason, 'road_unpaired')
    self.assertIsNone(worker.pool)

  def test_road_display_has_no_entry_authority(self):
    wide = sample(6)
    road = replace(wide, camera='road')
    frame = dict(frame=wide.frame, capture_ns=wide.source_ns, jpeg='YQ==')
    data = dict(road_view=True, dual_camera=False, pair_entry=True, preview_only=False, n16_ready=True,
                cameras=dict(wide=frame, road=frame))
    worker = DualCamera(None, None, clock=lambda: wide.arrival + .002)
    self.addCleanup(worker.close)
    base = dict(camera='wide', frame=wide.frame, tracks=[], detections=[], measurements=[{'trackId': 3}])
    with patch.object(worker.reader, 'sample', return_value=road), patch.object(worker, '_detect', return_value=[box(3)]):
      job = worker.begin(data, wide.arrival, wide)
      self.assertTrue(job.display_only)
      self.assertFalse(job.pair_entry)
      with tempfile.TemporaryDirectory() as d:
        path = Path(d) / 'out.json'
        with patch.object(worker.fusion, 'merge', side_effect=AssertionError), patch.object(worker.tracker, 'observe', side_effect=AssertionError):
          out = finish_frame(worker, job, wide, base, 'session', path)
        packet = json.loads(path.read_bytes())
        self.assertEqual((packet['entries'], packet['camera']), (base['measurements'], 'wide'))
        self.assertNotIn('road_view', packet)
        self.assertNotIn('road_ids', packet)
        self.assertNotIn('dual_active', out)
        self.assertEqual(out['road_view']['frame'], wide.frame)
        self.assertEqual(len(out['road_view']['detections']), 1)
        self.assertEqual(len(out['road_view']['lanes_pixels']), 2)
        self.assertEqual(out['wide_view']['detections'], [])

  def test_parked_preview_never_has_lanes_or_contacts(self):
    worker = DualCamera(None, None, clock=lambda: 1.01)
    f = Future()
    f.set_result([box(0)])
    job = Job(f, 1., None, None, 1., False, True, {'frame': 1, 'capture_ns': 11, 'jpeg':'AA=='})
    result = worker.finish(job, {'frame': 1, 'detections': [], 'measurements': []})
    self.assertEqual(result['road_view']['lanes_pixels'], [])
    self.assertEqual(result['measurements'], [])

  def test_stale_road_and_other_session_never_reused(self):
    frame = {'source_frame_id': 10, 'session': 's', 'native_comparison': {'lanes_pixels':[]}}
    adapter = AdaptedPreview(NS(frame=frame))
    for session, key in (('s', 11), ('r', 10), ('s', 10)):
      adapter.road = (session, key, {'frame':key})
      self.assertEqual('road_view' in adapter.with_lanes({'frame':frame})['frame'], (session, key)==('s',10))

  def test_camera_request_does_not_enable_dual(self):
    relay = Relay(b'q'*32, clock_ns=lambda: 1_000_000_000, parked=lambda: True)
    body = dumps({'request_id':'1'*32, 'session':relay.session, 'dual_capable':True, 'pair_entry':True, 'road_view':True})
    relay.exchange(body, mac(relay.key, body))
    self.assertFalse(relay.dual)
    self.assertGreater(relay.display_until, 1_000_000_000)
    self.assertFalse(relay.receipt.pairs)

  def test_no_wide_fallback_or_old_restore_handler(self):
    html = split_markup("roadCtx.drawImage(image,0,0,width,height);()=>updateAction('rollback')")
    self.assertNotIn('roadCtx.drawImage', html)
    self.assertIn('n16ConfirmRestore', html)


  def test_smooth_stream_never_multiplies_detection(self):
    from .transport import detector_packet, Receiver
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      receiver = Receiver(b'a'*32, root=root)
      receiver.session='current'
      detected = []
      for fid in range(1, 21):
        frame = dict(frame=fid, capture_ns=1000000000+fid*50000000, width=384,height=240,jpeg='YQ==')
        packet = dict(cameras=dict(wide=frame,road=dict(frame,jpeg='Yg==')),road_view=True,dual_camera=False)
        detector = detector_packet(packet)
        if 'road' in detector['cameras']:
          detected.append(fid)
        receiver.publish_video(packet,frame['capture_ns']+1,1.)
        video=json.loads((root/'video.json').read_bytes())
        self.assertEqual(video['road_video']['frame'],fid)
        self.assertEqual(video['road_video']['jpeg'],'Yg==')
        self.assertEqual(video['frame']['jpeg'],'YQ==')
        both=dict(packet,dual_camera=True)
        self.assertIs(detector_packet(both),both)
      self.assertEqual(detected,[4,8,12,16,20])
      for fid in (21,22,23):
        frame=dict(frame,frame=fid,capture_ns=1000000000+fid*50000000)
        wrong=dict(frame)
        if fid==21:
          wrong['frame']-=1
        elif fid==22:
          wrong['capture_ns']-=8000001
        receiver.publish_video(dict(cameras=dict(wide=frame,road=wrong),road_view=fid!=23),frame['capture_ns']+1,1.)
        self.assertNotIn('road_video',json.loads((root/'video.json').read_bytes()))


class RecoveryTest(unittest.TestCase):
  def setUp(self):
    d = tempfile.TemporaryDirectory()
    self.addCleanup(d.cleanup)
    self.root = Path(d.name).resolve()
    self.pin = dict(id='20261218-152500-ddbb1122', saved=123, version='2026.12.17.19',
                    comma='a'*40, jetson='b'*40, comma_hash='1'*64, jetson_hash='2'*64)
    cp.store(self.root/'checkpoint.json', self.pin)

  def test_pin_is_not_update_history(self):
    cp.store(self.root/'update-history.json',{'previous':'c'*40})
    self.assertEqual(cp.pinned(self.root), self.pin)
    self.assertEqual(update.status(self.root)['checkpoint']['comma'], 'a'*40)
    cp.store(self.root/'checkpoint.json', dict(self.pin,id='../other'))
    self.assertIsNone(cp.pinned(self.root))
    self.assertFalse(update.status(self.root)['rollback_available'])

  def test_invalid_digest_blocked(self):
    folder=self.root/'checkpoints'/self.pin['id']
    folder.mkdir(parents=True)
    cp.store(folder/'state.json',{'source':self.pin['comma']})
    with self.assertRaises(ValueError):
      cp.record(self.root,self.pin,'comma')

  @unittest.skipUnless(shutil.which('git'), 'Requires Git')
  def test_comma_switch_only_after_boot_and_never_at_booking(self):
    repo = self.root / 'repo'
    repo.mkdir()
    (self.root/'link.key').write_bytes(b'k'*32)
    entry = self.root / 'checkpoints' / self.pin['id']
    entry.mkdir(parents=True)
    with patch.object(cp, 'REPO', repo), patch.object(cp, 'COMMA', self.root), patch.object(cp, 'boot', return_value='one') as boot:
      cp.git('init', '-b', 'carrot-wip-hybrid')
      def commit(code):
        (repo / 'file').write_text(code)
        cp.git('add', 'file')
        cp.git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-m', code)
        return cp.clean_head()
      saved = commit('saved')
      pack = entry / 'source.pack'
      pack.write_bytes(subprocess.check_output(['git','pack-objects','--stdout','--all'], cwd=repo, input=b''))
      state = dict(device='comma', source=saved, tree=cp.git('rev-parse', 'HEAD^{tree}'),
                   pack_size=pack.stat().st_size, pack_sha256=cp.digest(pack), id=self.pin['id'])
      cp.store(entry/'state.json', state)
      pin = dict(self.pin, comma=saved, comma_hash=cp.digest(entry / 'state.json'))
      cp.store(self.root/'checkpoint.json', pin)
      new = commit('latest')
      (self.root/'enabled').write_text('1')
      q=dict(pin=pin,token='a'*32,action='reserve')
      with patch.object(cp, 'git', side_effect=AssertionError), patch.object(cp, 'checkout', side_effect=AssertionError):
        self.assertEqual(cp.reserve_comma(q)['state'],'scheduled')
        self.assertEqual(cp.reserve_comma(q)['state'],'scheduled')
        self.assertFalse(cp.activate(self.root,'comma'))
        for action in ('commit', 'prepare', 'finish', 'abort'):
          with self.assertRaises(ValueError):
            cp.reserve_comma(dict(q,action=action))
        with self.assertRaises(ValueError):
          cp.reserve_comma(dict(q,action='cancel',token='b'*32))
        cp.reserve_comma(dict(q,action='cancel'))
        boot.return_value='two'
        self.assertFalse(cp.activate(self.root, 'comma'))
      self.assertEqual(cp.clean_head(), new)
      q['token']='c'*32
      cp.reserve_comma(q)
      boot.return_value='three'
      self.assertTrue(cp.activate(self.root,'comma'))
      self.assertEqual(cp.clean_head(), saved)
      self.assertFalse(cp.activate(self.root,'comma'))
      self.assertEqual((repo/'file').read_text(), 'saved')
      self.assertEqual((self.root/'enabled').read_text(),'1')

  @unittest.skipUnless(cp.os.name == 'posix','Symlinked release')
  def test_jetson_request_while_driving_never_switches_or_reboots(self):
    old, target = [self.root/'releases'/n for n in ('old','saved')]
    old.mkdir(parents=True)
    target.mkdir()
    cp.store(old/'manifest.json',dict(source_commit='c'*40))
    cp.store(target/'manifest.json',dict(source_commit=self.pin['jetson']))
    (self.root/'current').symlink_to(old)
    (self.root/'install.json').symlink_to('current/manifest.json')
    (self.root/'link.key').write_bytes(b'k'*32)
    entry=self.root/'checkpoints'/self.pin['id']
    (entry/'source').mkdir(parents=True)
    f=entry/'source/manifest.json'
    f.write_text('{}')
    cp.store(entry/'state.json',dict(source=self.pin['jetson'],device='jetson',id=self.pin['id'],files={'source/manifest.json':cp.digest(f)}))
    pin=dict(self.pin,jetson_hash=cp.digest(entry/'state.json'))
    cp.store(self.root/'checkpoint.json',pin)
    def peer(root,p,t,a):
      return dict(token=t,id=p['id'],state='scheduled' if a=='reserve' else 'cancelled')
    with (patch.object(cp,'boot',return_value='one') as boot, patch.object(cp,'peer',side_effect=peer),
          patch.object(cp,'destination',return_value=target),patch.object(update,'verify_release'),
          patch.object(update,'parked',side_effect=AssertionError),patch.object(update,'restart_release',side_effect=AssertionError)):
      with patch.object(cp, 'peer', side_effect=OSError('link lost')), patch.object(cp.time, 'sleep'):
        with self.assertRaises(ValueError):
          cp.schedule(self.root,pin['id'])
      pending = cp.ticket(self.root)
      self.assertEqual(pending['state'], 'requesting')
      boot.return_value = 'one-restarted'
      self.assertFalse(cp.activate(self.root,'jetson'))
      cp.schedule(self.root,pin['id'])
      self.assertEqual(cp.ticket(self.root)['token'], pending['token'])
      self.assertEqual(update.status(self.root)['restore_reservation'],'scheduled')
      self.assertFalse(cp.activate(self.root,'jetson'))
      self.assertTrue(update.automatic(self.root))
      cp.schedule(self.root,pin['id'],True)
      boot.return_value='two'
      self.assertFalse(cp.activate(self.root,'jetson'))
      cp.schedule(self.root,pin['id'])
      self.assertEqual((self.root/'current').resolve(),old)
      boot.return_value='three'
      with patch.object(update,'switch',side_effect=OSError('failed switch')):
        with self.assertRaises(OSError):
          cp.activate(self.root,'jetson')
      self.assertTrue(update.automatic(self.root))
      self.assertEqual((self.root/'current').resolve(),old)
      cp.schedule(self.root,pin['id'])
      boot.return_value='four'
      self.assertTrue(cp.activate(self.root,'jetson'))
      self.assertEqual((self.root/'current').resolve(),target)
      self.assertFalse(update.automatic(self.root))
      self.assertFalse(cp.activate(self.root,'jetson'))

  def test_changed_pin_and_bad_signature_block_startup(self):
    (self.root/'link.key').write_bytes(b'x'*32)
    job = dict(device='comma', token='e'*32, boot='old', pin=self.pin)
    with patch.object(cp, 'boot', return_value='new'),patch.object(cp,'comma_at_boot',side_effect=AssertionError):
      cp.persist(self.root,job,'scheduled')
      cp.store(self.root/'checkpoint.json',dict(self.pin, comma='d'*40))
      with self.assertRaises(ValueError):
        cp.activate(self.root,'comma')
      self.assertEqual(cp.ticket(self.root)['state'],'failed')
      cp.store(self.root/cp.TICKET,dict(job,state='scheduled',mac='0'*64))
      with self.assertRaises(ValueError):
        cp.activate(self.root,'comma')


  def test_authenticated_booking_not_replayable(self):
    r=Relay(b'k'*32,clock_ns=lambda:5_000_000_000)
    q={'session':r.session,'nonce':'b'*32,'at':4_999_000_000}
    raw=dumps(q)
    with patch.object(cp,'local_restore',return_value={'state':'prepared'}) as call:
      with self.assertRaises(ValueError):
        cp.handle(r,raw,mac(r.key,raw))
      for fields in ({'session':'old'},{'at':1},{'at':5_000_000_001}):
        bad=dumps(dict(q,**fields))
        with self.assertRaises(ValueError):
          cp.handle(r,bad,mac(r.key,cp.DOMAIN+bad))
      cp.handle(r,raw,mac(r.key,cp.DOMAIN+raw))
      with self.assertRaises(ValueError):
        cp.handle(r,raw,mac(r.key,cp.DOMAIN+raw))
      call.assert_called_once()

  @unittest.skipUnless(shutil.which('git'), 'Git is installed on the comma')
  def test_git_roundtrip_refuses_dirty_and_colliding_untracked_files(self):
    repo=self.root
    with patch.object(cp,'REPO',repo):
      cp.git('init','-b','carrot-wip-hybrid')
      def commit(msg):
        cp.git('add','-A')
        cp.git('-c','user.name=Test','-c','user.email=test@example.invalid','commit','-m',msg)
        return cp.clean_head()
      (repo/'code').write_text('first')
      (repo/'older').write_text('keep')
      saved=commit('one')
      (repo/'code').write_text('second')
      (repo/'older').unlink()
      latest=commit('two')
      (repo/'local-only').write_text('untouched')
      (repo/'older').write_text('collision')
      with self.assertRaises(subprocess.CalledProcessError):
        cp.checkout(latest,saved,lambda:None)
      self.assertEqual((repo/'older').read_text(),'collision')
      (repo/'older').unlink()
      (repo/'code').write_text('changed')
      with self.assertRaises(ValueError):
        cp.checkout(latest,saved,lambda:None)
      (repo/'code').write_text('second')
      cp.checkout(latest,saved,lambda:None)
      self.assertEqual((repo/'code').read_text(),'first')
      self.assertEqual(cp.clean_head(),saved)
      cp.checkout(saved,latest,lambda:None)
      self.assertEqual((repo/'code').read_text(),'second')
      self.assertEqual((repo/'local-only').read_text(),'untouched')
