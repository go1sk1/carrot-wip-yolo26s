"""Synchronized capture fixtures. No sockets, subscribed data or private training files required."""
import ast
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.common.internal_identity import CD210, INTERNAL_BY_HASH, internal_output_sha
from openpilot.selfdrive.turnlab import inference, observations as obs, runtime, turn_observer as check
from openpilot.selfdrive.ui import steering_badge

MS = obs.MS
START = 100_000 * MS
CFG = dict(left_kph=60, right_kph=40, sha256='f' * 64)


def sample(position, side):
  t = np.arange(33) * .125
  position.t = t.tolist()
  position.x = (t * 5.).tolist()
  position.y = (side * (.45 * t ** 2)).tolist()


class Messages(dict):
  @classmethod
  def make(cls, sha, side, *, real=False):
    if real:
      from openpilot.cereal import messaging
      sm = cls({k: getattr(messaging.new_message(k), k) for k in obs.TOPICS})
    else:
      sm = cls({k: NS() for k in obs.TOPICS})
      sm['modelV2'] = NS(position=NS(), meta=NS(laneChangeState=NS(raw=0)), laneLines=[NS() for _ in range(4)])
      sm['deviceState'].thermalStatus = NS(raw=0)
    sm.valid = dict.fromkeys(obs.TOPICS, True)
    sm.alive = dict.fromkeys(obs.TOPICS, True)
    sm.updated = dict.fromkeys(obs.TOPICS, True)
    sm['deviceState'].memoryUsagePercent = 45
    cs, cc, md = sm['carState'], sm['carControl'], sm['modelV2']
    cs.canValid, cs.canTimeout, cs.latEnabled, cc.latActive = True, False, True, True
    cs.steeringPressed = cs.gasPressed = cs.brakePressed = cs.steerFaultTemporary = cs.steerFaultPermanent = cs.standstill = False
    cs.vEgo, cs.yawRate, cs.steeringAngleDeg, cs.aEgo = 5., -.15 * side, -68. * side, 0.
    cs.leftBlinker, cs.rightBlinker = side < 0, side > 0
    md.meta.cutinModelSha256 = sha
    md.modelExecutionTime = .023
    sample(md.position, side)
    if real:
      md.init('laneLines', 4)
    md.laneLineProbs = [.05, .95, .95, .05]
    md.laneLineStds = [.2] * 4
    for i, line in enumerate(md.laneLines):
      line.x = np.arange(33, dtype=float).tolist()
      line.y = [3.4 * (i - 1.5)] * 33
    return sm

  def tick(self, seq, lag=22, skew=0):
    stamp = START + seq * 50 * MS
    self.logMonoTime = dict.fromkeys(obs.TOPICS, stamp + lag * MS)
    md = self['modelV2']
    road, wide = self['roadCameraState'], self['wideRoadCameraState']
    road.frameId = md.frameId = 100 + seq
    wide.frameId = md.frameIdExtra = 900 + seq
    road.timestampEof = md.timestampEof = stamp
    wide.timestampEof = stamp + skew * MS
    return stamp


class Camera:
  def __init__(self):
    self.buf = NS(width=1928, height=1208, stride=2048, uv_offset=1208 * 2048,
                  data=np.arange(2048 * 1208, dtype=np.uint8))

  def set(self, wide):
    self.buf.frame_id = self.frame_id = wide.frameId
    self.timestamp_sof = wide.timestampEof - 15 * MS
    self.timestamp_eof = wide.timestampEof

  def is_connected(self):
    return True

  def recv(self, _):
    return self.buf


def replay(cfg, net, sha, side, *, real=False, last=16, reader_fn=None):
  """100 Hz car history and 20 Hz dual-camera samples, with unique frame numbers."""
  camera, sm = Camera(), Messages.make(sha, side, real=real)
  reader = obs.ReadOnly(cfg, net, lambda: now)
  records = []
  for seq in range(last + 1):
    md = sm['modelV2']
    stamp = sm.tick(seq)
    camera.set(sm['wideRoadCameraState'])
    if seq == 0:
      now = stamp + 25 * MS
      assert reader.collect(sm, camera) is None
      for step in range(-90, 0):
        reader.history.add(obs.sensor_row(sm['carState'], stamp + step * 10 * MS))
    for step in range(-1 if seq == 0 else -3, 2):
      ts = stamp + step * 10 * MS
      if ts > reader.history.last:
        reader.history.add(obs.sensor_row(sm['carState'], ts))
    now = stamp + 25 * MS
    sm.logMonoTime['carState'] = now - 4 * MS
    if reader_fn:
      reader_fn(seq, reader, sm, camera)
    native_before = list(md.position.y)
    data = reader.collect(sm, camera)
    assert list(md.position.y) == native_before
    if data is not None:
      records.append(data)
  return reader, sm, records


class TestObservation(unittest.TestCase):

  def test_steering_trend_suppresses_a_reduction_but_keeps_stable_large_gaps(self):
    for side in (-1, 1):
      x = np.zeros(408)
      x[:12] = [5., .15 * side, 37. * side, side, 5., .15 * side, 48. * side, side, 5., .15 * side, 68. * side, side]
      ctx = np.array([-.3 * side, 1., -68. * side, 0., 0.])
      path = np.column_stack((np.arange(1, 7) * 2.5, side * .1 * np.arange(1., 7.) ** 2))
      saved = path.copy()
      alt = path - np.array([0., .65 * side])
      reader = check.Observer()
      for seq in range(4):
        t = START + 200 * MS * seq
        result = reader.observe(t, t, t + 15 * MS, t + 25 * MS, x, ctx, path, alt, alt, matched=True)
        self.assertEqual(check.shadow_path(path, result, side)[1], 0.)
      self.assertEqual(result["reason"], "winding")
      # An easing wheel can start winding in again before crossing 10 deg in 250 ms.
      x[2], x[6] = 65. * side, 60. * side
      for seq in range(4, 7):
        t = START + 250 * MS * seq
        result = reader.observe(t, t, t + 15 * MS, t + 25 * MS, x, ctx, path, alt, alt, matched=True)
      self.assertEqual(result["reason"], "winding")
      self.assertEqual(check.shadow_path(path, result, side)[1], 0.)
      reader.reset()
      x[6] = x[10]
      for seq in range(4, 7):
        t = START + 200 * MS * seq
        result = reader.observe(t, t, t + 15 * MS, t + 25 * MS, x, ctx, path, alt, alt, matched=True)
      self.assertEqual(result["proposal"], check.OVER)
      self.assertGreater(result["sustained_m"], check.LARGE_GAP_M)
      copied, shift = check.shadow_path(path, result, side)
      self.assertEqual(shift, -check.MAX_SHIFT_M)
      self.assertFalse(np.shares_memory(path, copied))
      np.testing.assert_array_equal(path, saved)
  def test_all_internal_models_and_local_fallback(self):
    self.assertEqual(set(INTERNAL_BY_HASH.values()), {'cd210', 'scarab', 'k-model'})
    for sha in INTERNAL_BY_HASH:
      small = NS(model_sha256=sha)
      self.assertEqual(internal_output_sha(small), sha)
      self.assertEqual(internal_output_sha(NS(active=False, small=small)), sha)
      self.assertFalse(internal_output_sha(NS(active=True, small=small, model_sha256=sha)))
    for unknown in (None, '', 3, 'd' * 64, 'cd210'):
      self.assertFalse(internal_output_sha(NS(model_sha256=unknown)))

  def test_both_sides_and_signs(self):
    for sha, graph in INTERNAL_BY_HASH.items():
      for side in (-1, 1):
        for mode in (-1, 0, 1):
          def predict(net, f, pair, *, with_wheel):
            self.assertFalse(with_wheel)
            p = pair.copy()
            p[:, :, 1] += side * mode * .55
            return p, p, np.zeros((1, 6))
          with patch.object(inference, 'predict', predict):
            reader, sm, records = replay(CFG, None, sha, side)
          self.assertEqual(len(records), 5)
          self.assertFalse(any(runtime.badge(x, 'boot') for x in records[:3]))
          last = records[-1]
          event = runtime.badge(last, 'boot')
          self.assertEqual(last['source'], graph)
          self.assertFalse(last['steering_request'] or last['sent_to_planner'])
          self.assertEqual(last['vote']['proposal'], mode)
          if not mode:
            self.assertEqual(event, {})
            self.assertEqual(last['native'], last['shadow'])
            continue
          self.assertGreater(last['peak_m'] * mode, 0.)
          self.assertLessEqual(abs(last['peak_m']), .15)
          self.assertNotEqual(last['native'], last['shadow'])
          self.assertEqual(event['mode'], mode)
          self.assertIs(event['sent'], False)
          ui = NS(sm=sm, started_time=1.)
          now = reader.now()
          self.assertEqual(steering_badge._mode(ui, event, 'boot', now, now), mode)
          self.assertIsNone(steering_badge._mode(ui, event, 'boot', now + 285 * MS, now + 285 * MS))
          for change in [dict(peak_m=0.), dict(peak_m=mode * -.01), dict(shadow=last['native']), dict(guide=4),
                         dict(sent_to_planner=True), dict(steering_request=True), dict(lateral_active=False)]:
            self.assertFalse(runtime.badge(dict(last, **change), 'boot'))
          for change in [dict(reason='waiting'), dict(proposal=0), dict(count=2), dict(raw=-mode), dict(confirmed=0)]:
            self.assertFalse(runtime.badge(dict(last, vote=dict(last['vote'], **change)), 'boot'))

  def test_sampling_rejects_unsafe_or_unmatched_inputs(self):
    scenarios = {
      'sync': lambda s: setattr(s['wideRoadCameraState'], 'frameId', 1),
      'resources': lambda s: setattr(s['deviceState'].thermalStatus, 'raw', 2),
      'can': lambda s: s.valid.update(carState=False),
      'lane_change': lambda s: setattr(s['modelV2'].meta.laneChangeState, 'raw', 2),
      'model': lambda s: s.alive.update(modelV2=False),
      'speed_or_indicator': lambda s: setattr(s['carState'], 'vEgo', 12.),
      'owner': lambda s: setattr(s['modelV2'].meta, 'cutinModelSha256', 'd' * 64),
    }
    for reason, change in scenarios.items():
      def block(seq, reader, sm, camera):
        change(sm)
      reader, _, records = replay(CFG, None, CD210, 1, last=0, reader_fn=block)
      self.assertEqual(reader.reason, reason)
      self.assertFalse(records)

  def test_invalid_pair_frame_and_phase(self):
    with self.assertRaises(ValueError):
      obs.read_image(NS(frame_id=7), 8)
    good = NS(canValid=True, canTimeout=False, steeringAngleDeg=10., yawRate=.1, leftBlinker=True,
              rightBlinker=False, vEgo=10., aEgo=0.)
    self.assertEqual(obs.sensor_row(good, START)[1:5], (10., -.1, -10., -1))
    good.canTimeout = True
    with self.assertRaises(ValueError):
      obs.sensor_row(good, START)
    self.assertTrue(check.eligible(float(np.float32(40 / 3.6)), 1))
    self.assertTrue(check.eligible(60 / 3.6, -1))
    self.assertFalse(check.eligible(40.01 / 3.6, 1))
    self.assertFalse(check.eligible(60.01 / 3.6, -1))

  def test_no_write_path_to_driving_services(self):
    base = Path(obs.__file__).parent
    for p in (base / 'runtime.py', base / 'observations.py', base / 'turn_observer.py',
              base / 'inference.py', base / 'path_audit.py', base / 'paired_heading.py'):
      tree = ast.parse(p.read_text(encoding='utf8'))
      for n in ast.walk(tree):
        if isinstance(n, ast.Attribute):
          self.assertNotIn(n.attr, ('PubMaster', 'pub_sock', 'send', 'put_bool', 'publish', 'set_curvature'))
    for f in ('plannerd.py', 'lib/lateral_planner.py', 'lib/longitudinal_planner.py'):
      code = (base.parent / 'controls' / f).read_text(encoding='utf8')
      self.assertNotIn('turn_observer', code)
      if f == 'lib/longitudinal_planner.py':
        self.assertNotIn('turnlab', code)
      else:
        self.assertIn('turnlab', code)

  def test_no_persistent_activity_on_reset(self):
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'hud'
      runtime.replace(path, {'mode': 1})
      runtime.replace(path, {})
      self.assertEqual(json.loads(path.read_bytes()), {})
      self.assertEqual(list(path.parent.iterdir()), [path])

  def test_control_badge_requires_current_native_control_provenance(self):
    sm=Messages.make(CD210,1)
    sm.tick(1)
    now=sm.logMonoTime['modelV2']
    trace=NS(active=True,status='control_target',side=1,mode=1,frame=sm['modelV2'].frameId,
             modelMonoTime=now,pathPeakM=.15,curvatureDelta=.0001,weight='a'*64)
    sm['controlsState']=NS(turnlabAssist=trace)
    sm.valid['controlsState']=sm.alive['controlsState']=True
    sm.logMonoTime['controlsState']=now
    ui=NS(sm=sm,started_time=1.)
    self.assertEqual(steering_badge.control_current(ui,now),2)
    for key,bad in (('active',False),('frame',trace.frame+1),('modelMonoTime',now-1),
                    ('curvatureDelta',-.0001),('weight',''),('status','proposal')):
      before=getattr(trace,key); setattr(trace,key,bad)
      self.assertIsNone(steering_badge.control_current(ui,now))
      setattr(trace,key,before)
    sm['carState'].steeringPressed=True
    self.assertIsNone(steering_badge.control_current(ui,now))

  def test_control_cadence_preserves_the_original_confirmation_time(self):
    def enable(seq,reader,sm,camera):
      reader.period_ns=45*MS
      reader.min_evidence_ns=330*MS
    def prediction(_,features,pair,*,with_wheel):
      self.assertFalse(with_wheel)
      out=pair.copy()
      out[:,:,1]+=.72
      return out,out,None
    with patch.object(inference,'predict',prediction):
      _,_,records=replay(CFG,None,CD210,1,last=20,reader_fn=enable)
    proposals=[r for r in records if r['vote']['proposal']]
    self.assertTrue(proposals)
    self.assertTrue(all(r['evidence_ns']>=330*MS for r in proposals))
    self.assertTrue(all(not r['vote']['proposal'] for r in records if r['evidence_ns']<330*MS))
