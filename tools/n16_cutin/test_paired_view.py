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
from .comma import Relay
from .dual import DualCamera, Job
from .observe import ViewBudget, finish_frame, wide_display
from .test_cutin import sample, box
from .viewer import AdaptedPreview, split_markup
from .wire import dumps, mac


class DisplayTest(unittest.TestCase):
  def test_pressure_only_affects_additional_display(self):
    budget = ViewBudget()
    detector = NS(wide=object())
    view = {'road_view': True}
    self.assertIs(budget.select(detector, view, 39., 1.), detector)
    self.assertIsNot(budget.select(detector, {'view_paused':True}, 45., 2.), detector)
    self.assertIsNot(budget.select(detector, view, 39., 2.74), detector)
    self.assertIs(budget.select(detector, view, 39., 2.75), detector)
    self.assertIsNot(budget.select(detector, view, None, 3.), detector)
    self.assertIs(budget.select(detector, dict(view, dual_camera=True), 46., 3.1), detector)
    self.assertIs(budget.select(detector, view, 40., 3.2), detector)
    self.assertIsNot(budget.select(detector, view, 46., 4.), detector)
    self.assertIs(budget.select(detector, {}, 48., 4.1), detector)
    detector.wide = None
    self.assertIs(budget.select(detector, view, 46., 5.), detector)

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
  def test_saved_tree_prepare_switch_abort_and_finish(self):
    repo = self.root / 'repo'
    repo.mkdir()
    entry = self.root / 'checkpoints' / self.pin['id']
    entry.mkdir(parents=True)
    relay = NS(session='usb')
    with (patch.object(cp, 'REPO', repo), patch.object(cp, 'PARAMS', self.root),
          patch.object(cp, 'COMMA', self.root), patch.object(cp, 'parked_comma') as guard):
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
                   pack_sha256=cp.digest(pack), id=self.pin['id'])
      cp.store(entry / 'state.json', state)
      pin = dict(self.pin, comma=saved, comma_hash=cp.digest(entry / 'state.json'))
      cp.store(self.root / 'checkpoint.json', pin)
      new = commit('latest')
      (self.root / 'GitCommit').write_text(new)
      (self.root / 'enabled').write_text('1')
      def request(action, token='a'*32):
        return cp.restore_locked(relay, dict(pin=pin, token=token, action=action))
      self.assertEqual(request('prepare')['head'], new)
      with self.assertRaises(ValueError):
        request('commit', 'b'*32)
      guard.side_effect = ValueError('ignition')
      with self.assertRaises(ValueError):
        request('commit')
      self.assertEqual(cp.clean_head(), new)
      guard.side_effect = None
      self.assertEqual(request('commit')['head'], saved)
      self.assertEqual(request('abort')['head'], new)
      self.assertEqual(request('prepare')['state'], 'prepared')
      self.assertEqual(request('commit')['head'], saved)
      self.assertEqual(request('finish')['state'], 'reboot')
      self.assertEqual((repo / 'file').read_text(), 'saved')
      self.assertEqual((self.root / 'enabled').read_text(), '1')
      with self.assertRaises(ValueError):
        request('abort')

  @unittest.skipUnless(cp.os.name == 'posix', 'The Jetson uses symbolic links')
  def test_jetson_compensates_on_switch_failure(self):
    old, target = [self.root / 'releases' / name for name in ('old', 'saved')]
    old.mkdir(parents=True)
    target.mkdir()
    (self.root / 'current').symlink_to(old)
    cp.store(self.root / 'link.json', {'session': 'usb'})
    events = []
    def peer(root, pin, token, action):
      events.append(action)
      if action == 'commit':
        return dict(state='committed', head=self.pin['comma'])
      return dict(state='prepared' if action=='prepare' else 'cancelled',head='f'*40)
    with (patch.object(cp,'RUNTIME',self.root), patch.object(update,'ROOT',self.root),
          patch.object(update,'stable_parked'), patch.object(update, 'parked'),
          patch.object(cp,'destination',return_value=target), patch.object(update,'verify_release'),
          patch.object(cp,'peer',side_effect=peer), patch.object(update,'restart_release') as restart):
      with self.assertRaises(ValueError):
        cp.restore(self.root, self.pin['id'])
      self.assertEqual(events, ['prepare', 'commit', 'abort'])
      self.assertEqual((self.root/'current').resolve(), old)
      self.assertTrue(update.automatic(self.root))
      restart.assert_not_called()

  def test_authenticated_parked_request_not_replayable(self):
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
