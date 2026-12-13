"""Synthetic calibrated road scenes through the actual mailbox, hook and clipped control target."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from test_application import lateral_pipeline
from test_cutin import consume, planner
from test_track import BASE, CONFIG, HASHES, Subscriber, add_sources, jetson, native_model, raw_packet, source_path, vehicle
from test_track import setup as setup
from openpilot.cereal import log
from openpilot.selfdrive.modeld.sidevision_track.control import LateralAssist, LongitudinalAssist
from openpilot.selfdrive.modeld.sidevision_track.geometry import CAMERAS, Geometry
from openpilot.selfdrive.navigation.map_client import MapInput


def scene(kind, curve, sensor, drift, frame, stamp):
  # Project analytic ground curves into sensor pixels, before the production
  # Jetson downsampling/packing. A single stripe has no matching road edges.
  sw, sh, focal = CAMERAS[sensor]
  w, h = (472, 267) if sensor == 'os04c10' else (526, 330)
  rows, cols = np.indices((h, w))
  x = (focal*h/sh*1.2) / np.maximum(rows-h/2, 1)
  y = (cols-w/2)*x/(focal*w/sw)
  path = curve*x*x/2
  valid = (rows > h/2) & (x >= 3) & (x <= 45)
  road = valid.copy()
  # The near-to-far stripe gap changes with the slope of the visible paint.
  line = y - path - drift*(x-10.)/4
  paint = np.zeros_like(valid)
  if kind == 'arc':
    sign, radius = np.sign(curve), 1./abs(curve)
    angle = np.arctan2(x, radius-sign*y)
    stripe_radius = radius-1.65-drift*(angle-.5)
    paint = np.abs(np.hypot(x, radius-sign*y)-stripe_radius) < .07
  elif kind in ('left_edge', 'right_edge', 'edge_switch', 'edge_gap', 'edge_wide'):
    # No paint. Only one measured transition in the otherwise continuous road mask.
    edge = 2. if kind == 'edge_wide' else 1.4
    road &= (line < edge) if kind == 'right_edge' else (line > -edge)
    if kind == 'edge_switch':
      road = valid & np.where(x < 11., line > -edge, line < edge)
    if kind == 'edge_gap':
      road |= valid & (np.abs(x-11.) < 1.)
  elif kind in ('both', 'unmarked', 'split', 'blocked'):
    line = y - path - drift
    if kind == 'both':
      paint = np.abs(np.abs(line)-1.8) < .08
    else:
      road &= np.abs(line) < 1.65
      if kind == 'split':
        road |= x > 11.
      if kind == 'blocked':
        road &= np.abs(x-10.) > .6
  elif kind.startswith('wide_'):
    # Full-width pavement without observable road edges. Only one guidance
    # stripe is painted, with a break in the middle of the intersection.
    left, right = np.abs(line+1.65) < .07, np.abs(line-1.65) < .07
    gap = {'wide_near': 8., 'wide_middle': 10.2}.get(kind, 11.)
    paint = (right if kind == 'wide_right' else left) & (np.abs(x-gap) > .9)
    if kind == 'wide_switch':
      paint = (left & (x < 10.1)) | (right & (x > 11.9))
    if kind == 'wide_island':
      road &= np.abs(x-11.) > .7
    if kind == 'wide_fragment':
      paint &= x < 10.1
    if kind == 'wide_crosswalk':
      paint |= np.abs(x-11.) < .35
  elif kind in ('left', 'right', 'partial', 'swap', 'extra', 'crosswalk', 'dark'):
    left, right = np.abs(line+1.65) < .07, np.abs(line-1.65) < .07
    paint = right if kind == 'right' else left
    if kind == 'partial':
      paint |= right & (x < 9.)
    if kind == 'swap':
      paint = (left & (x < 9.)) | (right & (x >= 9.))
    if kind == 'extra':
      paint |= np.abs(line+1.) < .07
    if kind == 'crosswalk':
      paint |= np.abs(x-10.) < .4
    if kind == 'dark':
      road[:] = False
  masks = np.stack((road, valid & paint))
  packet = {'session': 'test', 'source_frame_id': frame, 'source_timestamp_eof_ns': stamp, 'width': w, 'height': h, 'detections': []}
  return jetson.pack_packet(packet, masks, HASHES, False)


def sample(setup, i, *, sign=-1, mode='atc', kind='left', drift=None, curve=None, sensor='ox03c10',
           route=44, speed=5., fault='', y=None, interval_ms=70, age_ms=100, gas=False, long_active=True, braking=False):
  ingress, hook, _ = setup
  curve = sign*.012 if curve is None else curve
  stamp, fid = BASE + i*interval_ms*1_000_000, 100+i
  now = stamp + age_ms*1_000_000
  add_sources(ingress.cache, fid, stamp, curvature=-curve if fault == 'source' else curve, sensor=sensor)
  if kind == 'arc':
    # A 90-degree corner, followed by a decreasing x horizon. Only the
    # first forward part may supply a local tangent to this observation.
    a = np.arange(33)*1.5*abs(curve)
    arc = {'x': (np.sin(a)/abs(curve)).tolist(), 'y': ((1.-np.cos(a))/curve).tolist(), 'z': [0.]*33}
    ingress.cache.models[fid]['value']['position'] = arc
  packet = scene(kind, curve, sensor, sign*.2 if drift is None else drift, fid, stamp)
  if y is not None:
    packet['detections'] = raw_packet(fid, stamp, curvature=curve, object_y=y, sensor=sensor)['detections']
    if fault == 'pedestrian':
      packet['detections'][0]['class_id'] = 0
  ingress.accept(packet, CONFIG['token'], now)
  model = native_model(stamp+50_000_000, curve)
  if kind == 'arc':
    model.position = arc
  sm = Subscriber(stamp+50_000_000, vehicle(speed))
  sm['modelV2'] = model
  sm['carState'].gasPressed = gas
  sm['carControl'].longActive = long_active
  opts = {}
  if braking:
    cs = sm['carState']
    cs.brakePressed = cs.latEnabled = cs.canValid = True
    sm['selfdriveState'].active = sm['selfdriveState'].enabled = False
    sm['onroadEvents'] = [log.OnroadEvent.new_message(name='pedalPressed', userDisable=True, noEntry=True)]
    opts['always_lateral'] = True
  direction = 'left' if sign < 0 else 'right'
  if mode == 'driver':
    cs = sm['carState']
    cs.canValid = True
    cs.leftBlinker, cs.rightBlinker = sign < 0, sign > 0
    cs.turnSignalDriverValid = True
    cs.turnSignalDriverDirection = 1 if sign < 0 else 2
    cs.blinkerLever = 2
    cs.steeringAngleDeg = -sign * 45.
    sm['livePose'] = log.LivePose.new_message(inputsOK=True, sensorsOK=True, posenetOK=True,
                                             angularVelocityDevice={'z': sign*.12, 'valid': True})
    sm.valid['livePose'] = sm.alive['livePose'] = True
    sm.logMonoTime['livePose'] = now-50_000_000
    cs.leftBlinkerStalkCount, cs.rightBlinkerStalkCount = 255, 0
    model.meta.desire = 'turnLeft' if sign < 0 else 'turnRight'
    sm['carrotMan'] = NS(atcType='none', xTurnInfo=-1)
    sm.valid['carrotMan'] = sm.alive['carrotMan'] = True
    sm.logMonoTime['carrotMan'] = now-50_000_000
  if 'atc' in mode:
    model.meta.desire = 'turnLeft' if sign < 0 else 'turnRight'
    sm['carrotMan'] = NS(atcType='turn '+direction, xTurnInfo=1 if sign < 0 else 2, xDistToTurn=5.)
    sm.valid['carrotMan'] = sm.alive['carrotMan'] = True
    sm.logMonoTime['carrotMan'] = now-50_000_000
    opts['atc_active'] = fault != 'cancel'
    if fault == 'stale':
      sm.logMonoTime['carrotMan'] = now-350_000_000
    if fault == 'near_expiry':
      sm.logMonoTime['carrotMan'] = now-330_000_000
    if fault == 'desire':
      model.meta.desire = 'none'
    if fault == 'fork':
      sm['carrotMan'].atcType = 'fork left'
    if fault == 'far':
      sm['carrotMan'].xDistToTurn = 55
  if 'noo' in mode:
    import time
    mono = time.monotonic()
    if fault == 'conflict':
      direction = 'right' if sign < 0 else 'left'
    step = NS(type='turn', modifier=direction, distance=5.)
    sm['navRoute'] = NS(carrotRouteId=route, carrotRouteSource='carrot_navi')
    sm['navInstructionCarrot'] = NS(carrotRouteId=route, allManeuvers=[step])
    sm.recv_time = {'navRoute': mono-.05, 'navInstructionCarrot': mono-.05}
    sm.valid.update(navRoute=True, navInstructionCarrot=True)
    runner = NS(views={'nav_map': None, 'navigation': None}, active=True)
    nav = MapInput()
    nav.client = NS(is_connected=lambda: True, recv=lambda _: None)
    nav.image = np.ones((256, 256), np.uint8)
    nav.image_time, nav.route_time = mono-.1, route
    inputs = nav.update(runner, sm, speed)
    assert inputs['navigation'][15 if direction == 'left' else 10] == 1
    opts.update(runner=runner, inputs=inputs, map_input=nav)
    if fault == 'map':
      nav.image_time = mono-1.
    if fault == 'route':
      sm['navInstructionCarrot'].carrotRouteId += 1
    if fault == 'missing':
      opts['inputs'] = {}
    if fault == 'fallback':
      runner.active = False
    if fault == 'invalid_command':
      inputs['navigation'][-1] = np.nan
    if fault == 'multiple':
      inputs['navigation'][8] = 1
    if fault == 'later':
      step.modifier = 'straight'
    if fault == 'straight':
      step.modifier = 'straight'
      inputs['navigation'][:] = 0.
      inputs['navigation'][8] = 1.
    if fault == 'map_expiring':
      nav.image_time = mono-.45
  if fault == 'current':
    model.position = source_path(-curve)
  if fault == 'shift':
    model.position = source_path(3*curve)
  if fault == 'driver':
    sm['carState'].steeringPressed = True
  if fault == 'blinker':
    sm['carState'].rightBlinker = sign < 0
    sm['carState'].leftBlinker = sign > 0
  if fault == 'change':
    model.meta.laneChangeState = 'laneChangeStarting'
  before = (model.action.to_dict(), model.position.to_dict(), model.meta.to_dict())
  hook.update(model, sm, True, now, **opts)
  assert (model.action.to_dict(), model.position.to_dict(), model.meta.to_dict()) == before
  return model, sm, now, opts


def final_target(model, sm, now):
  base = model.action.desiredCurvature
  holder = NS(sidevision_track=LateralAssist(), desired_curvature=base, sm=sm)
  code, ns = lateral_pipeline()
  ns.update(self=holder, model_v2=model, CS=sm['carState'], CC=sm['carControl'], lp=NS(roll=0.),
            new_desired_curvature=base, track_clock_ns=lambda: now)
  exec(code, ns)
  return holder.sidevision_track.application.value


@pytest.mark.parametrize('mode', ['native', 'atc', 'noo', 'atc_noo'])
@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('kind,frames', [('both', 3), ('left', 4), ('right', 4), ('partial', 4), ('unmarked', 5)])
def test_visual_turn_changes_post_limit_target(setup, mode, sign, kind, frames):
  for i in range(frames):
    model, sm, now, _ = sample(setup, i, mode=mode, sign=sign, kind=kind)
    track = model.sidevisionTrack
    expected = i == frames-1 and not (mode == 'native' and kind == 'unmarked')
    assert track.lateralActive == expected, (track.lateralReason, setup[1].policy.steering.estimate)
  with log.ModelDataV2.from_bytes(model.to_bytes()) as decoded:
    report = final_target(decoded, sm, now)
    assert report['applied'] == expected
    if expected:
      assert report['requestReason'].startswith(mode+'_turn_')
      assert sign*report['deltaValue'] > 0.
      assert abs(report['deltaValue'])*sm['carState'].vEgo**2 <= .0030001
      assert not track.longitudinalActive


@pytest.mark.parametrize('sensor', CAMERAS)
@pytest.mark.parametrize('sign,kind', [(-1, 'left'), (1, 'right')])
def test_inside_stripe_without_opposite_paint_or_road_edges(setup, sign, kind, sensor):
  for i in range(4):
    model, sm, now, _ = sample(setup, i, sensor=sensor, sign=sign, kind=kind)
  assert model.sidevisionTrack.lateralReason == f'atc_turn_{kind}_line_assist'
  assert sign*final_target(model, sm, now)['deltaValue'] > 0.


@pytest.mark.parametrize('mode', ['native', 'noo'])
def test_shallow_bend_and_true_straight(setup, mode):
  for i in range(4):
    model, sm, now, _ = sample(setup, i, kind='both', mode=mode, curve=-.001)
  # A near NOO turn without an established turn must not promote a shallow bend.
  assert final_target(model, sm, now)['applied'] == (mode == 'native')
  for i in range(4, 8):
    model, sm, now, _ = sample(setup, i, kind='both', mode=mode, curve=0.)
  assert not model.sidevisionTrack.active


@pytest.mark.parametrize('mode,fault', [
  ('atc', 'driver'), ('atc', 'blinker'), ('atc', 'cancel'), ('atc', 'desire'), ('atc', 'fork'),
  ('atc', 'stale'), ('atc', 'far'), ('atc', 'change'), ('atc', 'source'), ('atc', 'current'), ('atc', 'shift'),
  ('atc_noo', 'conflict'), ('noo', 'map'), ('noo', 'route'), ('noo', 'invalid_command'),
  ('noo', 'multiple'), ('noo', 'later'), ('noo', 'missing'), ('noo', 'fallback'), ('atc_noo', 'straight'),
])
def test_interrupts_cancel_without_carrying_evidence_to_recovery(setup, mode, fault):
  for i in range(4):
    model, sm, now, _ = sample(setup, i, mode=mode)
  assert final_target(model, sm, now)['applied']
  model, sm, now, _ = sample(setup, 4, mode=mode, fault=fault)
  assert not final_target(model, sm, now)['applied']
  for i in range(5, 9):
    model, _, _, _ = sample(setup, i, mode=mode)
    assert model.sidevisionTrack.lateralActive == (i == 8)


@pytest.mark.parametrize('mode', ['atc', 'noo', 'atc_noo'])
@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('side', ['left', 'right'])
@pytest.mark.parametrize('kph,curve', [(18., .012), (35., .012), (45., .012), (60., .008)])
def test_wide_guided_turn_uses_only_visible_stripe(setup, mode, sign, side, kph, curve):
  for i in range(4):
    model, sm, now, _ = sample(setup, i, mode=mode, sign=sign, kind='wide_'+side, speed=kph/3.6, curve=sign*curve)
    assert model.sidevisionTrack.lateralActive == (i == 3), model.sidevisionTrack.lateralReason
    assert model.sidevisionTrack.curveSpeedActive == (i == 3 and kph >= 35.)
  result = final_target(model, sm, now)
  if kph > 35.:
    assert abs(model.sidevisionTrack.curvatureDelta) * (kph/3.6)**2 <= .150001
    value, used = LongitudinalAssist().apply(1., model, sm['carState'], now, active=True, healthy=True, dt=.05)
    assert used and value < 0.
  assert result['requestReason'] == f'{mode}_turn_{side}_line_assist'
  assert result['applied'] and sign*result['deltaValue'] > 0.
  assert abs(result['deltaValue'])*(kph/3.6)**2 <= .003001


def test_dashed_guide_remains_measured_as_gap_moves_through_preview(setup):
  bounds = [(8., 13.), (8., 12.), (7., 12.), (8., 12.)]
  for i, kind in enumerate(('wide_left', 'wide_middle', 'wide_near', 'left')):
    model, sm, now, _ = sample(setup, i, kind=kind)
    estimate = setup[1].policy.steering.estimate
    assert estimate.kind == 'left'
    assert estimate.stripe_distances[::2] == pytest.approx(bounds[i])
    assert model.sidevisionTrack.lateralActive == (i == 3)
  assert final_target(model, sm, now)['applied']
  model, sm, now, _ = sample(setup, 4, kind='open')
  assert not final_target(model, sm, now)['applied']
  assert setup[1].policy.corridor_count == 0


@pytest.mark.parametrize('mode', ['atc', 'noo', 'atc_noo'])
@pytest.mark.parametrize('sign,kind', [(-1, 'left_edge'), (1, 'right_edge'), (-1, 'unmarked'), (1, 'unmarked')])
@pytest.mark.parametrize('kph', [18., 35., 45.])
def test_confirmed_road_edges_inform_speed_without_paint(setup, mode, sign, kind, kph):
  for i in range(5):
    model, sm, now, _ = sample(setup, i, mode=mode, sign=sign, kind=kind, speed=kph/3.6)
    track = model.sidevisionTrack
    assert track.lateralActive == (i == 4), track.lateralReason
    assert track.curveSpeedActive == (i == 4 and kph >= 35.), track.lateralReason
  assert track.lateralReason == f'{mode}_turn_{kind}_assist'
  assert sign*final_target(model, sm, now)['deltaValue'] > 0.
  value, used = LongitudinalAssist().apply(1., model, sm['carState'], now, active=True, healthy=True, dt=.05)
  assert used == (kph >= 35.)
  assert value == pytest.approx(-.025 if used else 1.)


@pytest.mark.parametrize('kind,frames', [('both', 3), ('wide_left', 4), ('left_edge', 5), ('unmarked', 5)])
@pytest.mark.parametrize('mode,fault', [('atc', 'near_expiry'), ('noo', 'map_expiring')])
def test_curve_speed_requires_fresh_guidance_and_current_motion(setup, kind, frames, mode, fault):
  for i in range(frames):
    model, sm, now, _ = sample(setup, i, mode=mode, kind=kind, speed=12.5, fault=fault)
  cs, t = sm['carState'], model.sidevisionTrack
  assert t.curveSpeedActive and t.longitudinalActive and t.lateralActive
  assert now < t.guidanceExpiryNs < t.validUntilNs
  assert final_target(model, sm, now)['applied']
  assert not final_target(model, sm, t.guidanceExpiryNs)['applied']
  control = LongitudinalAssist()
  assert control.apply(1., model, cs, now, active=True, healthy=True, dt=.05)[1]
  assert control.apply(1., model, cs, t.guidanceExpiryNs, active=True, healthy=True, dt=.05) == (1., False)
  for field, value in [('vEgo', 5.), ('brakePressed', True), ('gasPressed', True), ('steeringPressed', True), ('rightBlinker', True)]:
    changed = vehicle(12.5)
    setattr(changed, field, value)
    assert LongitudinalAssist().apply(1., model, changed, now, active=True, healthy=True, dt=.05) == (1., False)
  model.meta.laneChangeState = 'preLaneChange'
  assert LongitudinalAssist().apply(1., model, cs, now, active=True, healthy=True, dt=.05) == (1., False)


def test_guided_centered_curve_can_slow_without_requesting_a_steering_change(setup):
  for i in range(3):
    model, sm, now, opts = sample(setup, i, mode='atc_noo', kind='both', speed=9.6, drift=0.)
  track = model.sidevisionTrack
  assert track.lateralReason == 'visual_path_centered'
  assert not track.lateralActive and track.curvatureDelta == 0. and track.curveSpeedActive
  sm['carControl'].longActive = False
  setup[1].update(model, sm, True, now+10_000_000, **opts)
  assert not track.active and not track.curveSpeedActive


@pytest.mark.parametrize('mode', ['native', 'atc', 'noo', 'atc_noo'])
@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('speed', [5., 9.1, 12.5])
def test_two_line_turn_uses_corrected_curvature_for_deceleration(setup, mode, sign, speed):
  for i in range(3):
    model, sm, now, opts = sample(setup, i, mode=mode, sign=sign, kind='both', speed=speed)
    if i < 2:
      assert not model.sidevisionTrack.longitudinalActive
  for tick in (now, now+10_000_000):
    setup[1].update(model, sm, True, tick, **opts)
    assert final_target(model, sm, tick)['applied']
    track = model.sidevisionTrack
    target = abs(model.action.desiredCurvature + track.curvatureDelta)**-.5
    assert track.longitudinalActive == (speed > target)
    assert track.curveSpeedActive == track.longitudinalActive
    assert not track.steeringSpeedLimited
    if speed == 9.1:
      assert target < speed < abs(model.action.desiredCurvature)**-.5
    assert track.accelerationLimit == pytest.approx(max(-.5, min(0., target-speed)), abs=1e-6)
    value, used = LongitudinalAssist().apply(1., model, sm['carState'], tick, active=True, healthy=True, dt=.05)
    assert used == (speed > target)
    if used:
      assert -.025 <= value < 0.
    else:
      assert value == 1.


@pytest.mark.parametrize('mode', ['atc', 'noo', 'atc_noo'])
def test_guided_turn_keeps_confirmed_cutin_independent_of_curve_speed(setup, mode):
  for i in range(3):
    model, sm, now, _ = sample(setup, i, mode=mode, kind='both', speed=12.5, curve=-.009, y=1.95-.22*i)
  assert final_target(model, sm, now)['applied']
  assert model.sidevisionTrack.reason == 'confirmed_cutin'
  assert not model.sidevisionTrack.curveSpeedActive
  value, used = LongitudinalAssist().apply(1., model, sm['carState'], now, active=True, healthy=True, dt=.05)
  assert used and value < 0.


@pytest.mark.parametrize('mode', ['atc', 'noo', 'atc_noo'])
@pytest.mark.parametrize('kind,frames', [('both', 3), ('left', 4), ('right', 4), ('wide_left', 4), ('wide_right', 4),
                                         ('left_edge', 5), ('unmarked', 5)])
def test_guided_steering_and_curve_speed_continue_across_35(setup, mode, kind, frames):
  speed = 35./3.6
  above = float(np.nextafter(np.float32(speed), np.float32(np.inf)))
  for i in range(frames):
    model, sm, now, opts = sample(setup, i, kind=kind, mode=mode, speed=speed)
  assert final_target(model, sm, now)['applied']
  assert not model.sidevisionTrack.steeringSpeedLimited and model.sidevisionTrack.curveSpeedActive
  # The car can cross the speed boundary between inference and control.
  sm['carState'].vEgo = above
  with log.ModelDataV2.from_bytes(model.to_bytes()) as decoded:
    report = final_target(decoded, sm, now+5_000_000)
    assert report['applied'] and report['deltaValue'] < 0.
    assert LongitudinalAssist().apply(1., decoded, sm['carState'], now+5_000_000, active=True, healthy=True, dt=.05)[1]
  setup[1].update(model, sm, True, now+10_000_000, **opts)
  assert model.sidevisionTrack.lateralActive and model.sidevisionTrack.curveSpeedActive
  for i, kph in enumerate((36., 39., 45., 40., 36., 35., 34.), frames):
    model, sm, now, _ = sample(setup, i, kind=kind, mode=mode, speed=kph/3.6)
    track = model.sidevisionTrack
    assert track.lateralActive and track.curveSpeedActive
    assert abs(track.curvatureDelta)*sm['carState'].vEgo**2 <= .150001
    assert final_target(model, sm, now)['deltaValue'] < 0.
    assert LongitudinalAssist().apply(1., model, sm['carState'], now, active=True, healthy=True, dt=.05)[1]


@pytest.mark.parametrize('mode', ['atc', 'noo', 'atc_noo'])
@pytest.mark.parametrize('sign', [-1, 1])
def test_guided_outputs_recheck_speed_at_control_and_stop_on_intervention(setup, mode, sign):
  for i in range(3):
    model, sm, now, _ = sample(setup, i, mode=mode, kind='both', speed=12.5, sign=sign)
  track, cs = model.sidevisionTrack, sm['carState']
  assert track.lateralActive and track.curveSpeedActive
  base = model.action.desiredCurvature
  # Check the same request at successively higher consumer speeds. The speed
  # envelope must shrink even before modeld publishes another observation.
  for speed in (12.5, 15., 18.):
    cs.vEgo = speed
    assist = LateralAssist()
    assist.delta = track.curvatureDelta
    value = assist.apply(base, model, cs, now, active=True, healthy=True, dt=.01)
    assert 0. < sign*(value-base)*speed**2 <= .150001
    assert abs(value-base) <= .25*abs(base)
    assert LongitudinalAssist().apply(0., model, cs, now, active=True, healthy=True, dt=.05)[1]
  for field, value in [('vEgo', 0.), ('steeringPressed', True), ('brakePressed', True), ('gasPressed', True)]:
    changed = vehicle(12.5)
    setattr(changed, field, value)
    value = assist.apply(base, model, changed, now, active=True, healthy=True, dt=.01)
    if field == 'gasPressed':
      assert 0. < sign*(value-base)*changed.vEgo**2 <= .150001
    else:
      assert value == base and assist.delta == 0.
    assert LongitudinalAssist().apply(0., model, changed, now, active=True, healthy=True, dt=.05) == (0., False)


@pytest.mark.parametrize('mode', ['native', 'atc', 'noo', 'atc_noo'])
@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('long_active', [False, True])
def test_gas_keeps_visual_steering_across_frames_and_blocks_curve_speed(setup, mode, sign, long_active):
  # The pedal and carControl may arrive in either order. Exercise both.
  for i in range(4):
    model, sm, now, _ = sample(setup, i, mode=mode, sign=sign, kind='both', speed=12.5, gas=True, long_active=long_active)
    track = model.sidevisionTrack
    assert track.lateralActive == (i >= 2)
    assert not track.longitudinalActive and not track.curveSpeedActive and track.accelerationLimit == 0.
  report = final_target(model, sm, now)
  assert report['applied'] and sign*report['deltaValue'] > 0.
  assert report['requestReason'].startswith(mode+'_turn_')
  assert not final_target(model, sm, track.validUntilNs)['applied']


@pytest.mark.parametrize('sign', [-1, 1])
def test_atc_gas_transition_preserves_evidence_but_never_reuses_a_braking_frame(setup, sign):
  p = planner()
  for i in range(3):
    model, sm, now, _ = sample(setup, i, kind='both', sign=sign, speed=12.5)
  assert final_target(model, sm, now)['applied'] and consume(p, sm, now, .2)['applied']
  # Pedal down and up between model messages. The old curve cap stays retired.
  sm['carState'].gasPressed = True
  assert final_target(model, sm, now+1)['applied']
  stopped = consume(p, sm, now+1, .2)
  assert not stopped['applied'] and stopped['reason'] == 'driver_override' and p.output_a_target == .2
  sm['carState'].gasPressed = False
  assert not consume(p, sm, now+2, .2)['applied']
  # A sustained press must not restart the three-image steering confirmation.
  for i in (3, 4):
    model, sm, now, _ = sample(setup, i, kind='both', sign=sign, speed=12.5, gas=True, long_active=False)
    assert final_target(model, sm, now)['applied']
    assert not model.sidevisionTrack.longitudinalActive and not consume(p, sm, now, .2)['applied']
  model, sm, now, _ = sample(setup, 5, kind='both', sign=sign, speed=12.5)
  assert final_target(model, sm, now)['applied'] and not consume(p, sm, now, .2)['applied']
  model, sm, now, _ = sample(setup, 6, kind='both', sign=sign, speed=12.5)
  assert final_target(model, sm, now)['applied'] and consume(p, sm, now, .2)['applied']


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('guard', ['steeringPressed', 'brakePressed', 'disengage', 'lat_inactive', 'invalid'])
def test_gas_does_not_keep_steering_through_a_veto(setup, sign, guard):
  for i in range(3):
    model, sm, now, opts = sample(setup, i, sign=sign, kind='both', speed=12.5)
  assert final_target(model, sm, now)['applied']
  sm['carState'].gasPressed = True
  if guard == 'disengage':
    # AlwaysLateral may leave the underlying steering controller on.
    sm['selfdriveState'].active = False
  elif guard == 'lat_inactive':
    sm['carControl'].latActive = False
  elif guard == 'invalid':
    sm.valid['carState'] = False
  else:
    setattr(sm['carState'], guard, True)
  # Veto the already published request before the next model cycle.
  assert not final_target(model, sm, now+1)['applied']
  setup[1].update(model, sm, True, now+2, **opts)
  assert not model.sidevisionTrack.active and setup[1].policy.corridor_count == 0


def test_unguided_single_stripe_keeps_speed_cutoff_and_rearms_on_fresh_frames(setup):
  for i in range(4):
    model, sm, now, opts = sample(setup, i, mode='native', kind='left', speed=5.)
  assert final_target(model, sm, now)['applied'] and model.sidevisionTrack.steeringSpeedLimited
  sm['carState'].vEgo = 12.5
  assert final_target(model, sm, now+5_000_000)['reason'] == 'turn_steering_speed'
  setup[1].update(model, sm, True, now+10_000_000, **opts)
  assert not model.sidevisionTrack.active
  for i in range(4, 8):
    model, sm, now, _ = sample(setup, i, mode='native', kind='left', speed=5.)
    assert model.sidevisionTrack.lateralActive == (i == 7)


@pytest.mark.parametrize('kind', ['open', 'wide_fragment', 'wide_switch', 'wide_island', 'wide_crosswalk',
                                  'edge_switch', 'edge_gap', 'edge_wide'])
@pytest.mark.parametrize('speed', [5., 9., 12.5])
def test_open_intersection_requires_consistent_paint(setup, kind, speed):
  for i in range(6):
    model, _, _, _ = sample(setup, i, mode='atc_noo', kind=kind, speed=speed)
    assert not model.sidevisionTrack.active


@pytest.mark.parametrize('speed', [9.6, 12.5])
@pytest.mark.parametrize('fault', ['driver', 'change', 'blinker', 'conflict', 'map', 'pedestrian', 'car'])
@pytest.mark.parametrize('kind', ['wide_left', 'left_edge'])
def test_interruption_stops_single_boundary_steering_and_speed_requests(setup, fault, kind, speed):
  for i in range(5):
    model, sm, now, _ = sample(setup, i, kind=kind, mode='atc_noo', speed=speed)
  assert final_target(model, sm, now)['applied']
  assert model.sidevisionTrack.curveSpeedActive
  model, sm, now, _ = sample(setup, 5, kind=kind, mode='atc_noo', speed=speed,
                              fault=fault, y=0. if fault in ('pedestrian', 'car') else None)
  assert not final_target(model, sm, now)['applied']
  assert not model.sidevisionTrack.curveSpeedActive
  assert setup[1].policy.corridor_count == 0


@pytest.mark.parametrize('kind', ['left', 'right', 'left_edge', 'right_edge', 'unmarked'])
def test_ordinary_driving_does_not_use_guided_speed_fallback(setup, kind):
  for i in range(5):
    model, _, _, _ = sample(setup, i, mode='native', kind=kind, speed=12.)
    assert not model.sidevisionTrack.active


@pytest.mark.parametrize('kind', ['both', 'wide_left', 'left_edge', 'unmarked'])
@pytest.mark.parametrize('fault', ['current', 'source', 'conflict', 'map', 'driver'])
def test_turn_corrections_clear_when_the_turn_is_no_longer_confirmed(setup, kind, fault):
  for i in range(5):
    model, _, _, _ = sample(setup, i, mode='atc_noo', kind=kind, speed=12.5)
  assert model.sidevisionTrack.curveSpeedActive and model.sidevisionTrack.lateralActive
  model, sm, now, _ = sample(setup, 5, mode='atc_noo', kind=kind, speed=12.5, fault=fault)
  assert not model.sidevisionTrack.active and not model.sidevisionTrack.curveSpeedActive
  assert LongitudinalAssist().apply(1., model, sm['carState'], now, active=True, healthy=True, dt=.05) == (1., False)


@pytest.mark.parametrize('kind', ['open', 'split', 'blocked', 'swap', 'extra', 'crosswalk', 'dark'])
def test_ambiguous_surface_or_unreliable_paint_cannot_authorize_a_turn(setup, kind):
  for i in range(6):
    model, _, _, _ = sample(setup, i, kind=kind)
    assert not model.sidevisionTrack.lateralActive


@pytest.mark.parametrize('kind', ['left', 'unmarked'])
@pytest.mark.parametrize('fault', ['pedestrian', 'car', 'stationary'])
def test_weak_evidence_suppressed_for_traffic_or_standstill(setup, kind, fault):
  speed = 0. if fault == 'stationary' else 5.
  for i in range(6):
    model, _, _, _ = sample(setup, i, kind=kind, fault=fault, speed=speed,
                             y=0. if fault in ('pedestrian', 'car') else None)
    assert not model.sidevisionTrack.lateralActive


@pytest.mark.parametrize('kind', ['left', 'right'])
def test_parallel_single_stripe_has_no_assumed_lane_width(setup, kind):
  for i in range(6):
    model, _, _, _ = sample(setup, i, kind=kind, drift=0.)
    assert not model.sidevisionTrack.lateralActive


def test_no_old_evidence_on_route_or_visible_side_change_or_duplicates(setup):
  for i in range(4):
    model, sm, now, opts = sample(setup, i, mode='noo')
  assert model.sidevisionTrack.lateralActive
  model, sm, now, opts = sample(setup, 4, mode='noo', route=45)
  for _ in range(10):
    setup[1].update(model, sm, True, now, **opts)
    assert not model.sidevisionTrack.lateralActive
  assert setup[1].policy.corridor_count == 1
  for i in range(5, 9):
    model, sm, now, opts = sample(setup, i, mode='noo', route=45, kind='right')
    assert model.sidevisionTrack.lateralActive == (i == 8)
  # Fresh model tick with the same stamped packet, after changing lanes.
  model.meta.laneChangeState = 'preLaneChange'
  setup[1].update(model, sm, True, now, **opts)
  assert not model.sidevisionTrack.lateralActive
  assert setup[1].policy.corridor_count == 0


def test_turn_map_or_guide_expiry_never_extends_an_observation_or_erases_a_cutin(setup):
  for i in range(3):
    model, sm, now, _ = sample(setup, i, kind='both', y=1.95-.22*i, fault='near_expiry')
  track = model.sidevisionTrack
  assert track.lateralActive and track.longitudinalActive and track.reason == 'confirmed_cutin'
  assert track.guidanceExpiryNs == now+20_000_000 < track.validUntilNs
  report = final_target(model, sm, now)
  assert report['requestReason'] == 'atc_turn_lane_assist' and report['applied']
  expired = final_target(model, sm, track.guidanceExpiryNs)
  assert not expired['applied'] and expired['reason'] == 'guidance_expired'
  controller = LongitudinalAssist()
  result, used = controller.apply(1., model, sm['carState'], track.guidanceExpiryNs, active=True, healthy=True, dt=.05)
  assert used and result < 0.
  assert not controller.apply(1., model, sm['carState'], track.validUntilNs, active=True, healthy=True, dt=.05)[1]


def test_lane_correction_cannot_continue_on_a_lost_camera_lease(setup):
  for i in range(4):
    model, sm, now, opts = sample(setup, i)
  assert model.sidevisionTrack.lateralActive
  expired = model.sidevisionTrack.validUntilNs
  assert not final_target(model, sm, expired)['applied']
  setup[1].update(model, sm, True, expired, **opts)
  assert not model.sidevisionTrack.lateralActive
  assert setup[1].policy.corridor_count == 0


@pytest.mark.parametrize('sign', [-1, 1])
def test_native_direction_mismatch_and_offset_that_softens_a_turn(setup, sign):
  for i in range(4):
    model, sm, now, _ = sample(setup, i, sign=sign, curve=-sign*.012)
    assert not model.sidevisionTrack.lateralActive
  for i in range(4, 8):
    model, sm, now, _ = sample(setup, i, sign=sign, kind='both', drift=-sign*.20)
  report = final_target(model, sm, now)
  assert report['applied'] and 0 < report['finalValue']*sign < report['nativeValue']*sign


@pytest.mark.parametrize('sensor', CAMERAS)
def test_row_projection_matches_full_calibrated_projection(sensor):
  size = (472, 267) if sensor == 'os04c10' else (526, 330)
  for rpy in ([0., 0., 0.], [.055, -.02, .07], [-.02, .1, -.05]):
    geometry = Geometry({'rpy': rpy, 'height': 1.2, 'sensor': sensor}, *size)
    for normal in [(0., 1., 0.), (-.6, .8, .04), (.6, .8, -.04)]:
      for d, pixel in geometry.cross_section(11., -.5, .05, normal):
        assert pixel == pytest.approx(geometry.project(11.+d*normal[0], -.5+d*normal[1], .05+d*normal[2]))


@pytest.mark.parametrize('interrupt', ['none', 'driver', 'desire', 'change', 'route', 'gap', 'receipt'])
@pytest.mark.parametrize('speed', [5., 9., 12.5])
def test_poll_gap_is_never_a_new_visual_observation(setup, interrupt, speed):
  # 20 Hz model polls, 6.7 Hz camera deliveries, 130 ms processing latency.
  for i in range(4):
    n = i+1 if i == 3 and interrupt == 'gap' else i
    model, sm, now, opts = sample(setup, n, interval_ms=150, age_ms=190 if i == 3 and interrupt == 'receipt' else 130,
                                 mode='atc_noo', speed=speed, route=55 if i == 3 and interrupt == 'route' else 44)
    if i == 3:
      assert model.sidevisionTrack.lateralActive == (interrupt == 'none')
      over_target = speed**2 * abs(model.action.desiredCurvature + model.sidevisionTrack.curvatureDelta) > 1.
      assert model.sidevisionTrack.curveSpeedActive == (interrupt == 'none' and over_target)
      break
    assert not model.sidevisionTrack.lateralActive
    setup[1].update(model, sm, True, now+50_000_000, **opts)
    assert not model.sidevisionTrack.lateralActive
    if i == 2:
      if interrupt == 'driver':
        sm['carState'].steeringPressed = True
      if interrupt == 'desire':
        model.meta.desire = 'none'
      if interrupt == 'change':
        model.meta.laneChangeState = 'preLaneChange'
    setup[1].update(model, sm, True, now+100_000_000, **opts)
    assert not model.sidevisionTrack.active
    assert not setup[1].policy.corridor_count


@pytest.mark.parametrize('fault', ['missing', 'map', 'fallback', 'later', 'straight'])
def test_missing_or_conflicting_noo_guidance_cannot_reenter_as_basic_turn(setup, fault):
  for i in range(5):
    model, sm, now, _ = sample(setup, i, mode='noo', fault=fault)
    assert not final_target(model, sm, now)['applied']


def test_noo_map_deadline_rechecked_at_final_consumer(setup):
  for i in range(4):
    model, sm, now, _ = sample(setup, i, mode='noo', fault='map_expiring')
  assert final_target(model, sm, now)['applied']
  t = model.sidevisionTrack
  assert now < t.guidanceExpiryNs < t.validUntilNs
  assert final_target(model, sm, t.guidanceExpiryNs)['reason'] == 'guidance_expired'


def test_side_object_well_clear_of_projected_turn_is_not_a_direction_hint(setup):
  for i in range(4):
    model, sm, now, _ = sample(setup, i, y=2.75)
  assert model.sidevisionTrack.lateralReason == 'atc_turn_left_line_assist'
  assert final_target(model, sm, now)['deltaValue'] < 0


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('radius', [18., 20., 22., 25.])
@pytest.mark.parametrize('drift', [-1., 0., 1.])
def test_turn_arc_tracks_only_an_actual_change_of_perpendicular_gap(setup, sign, radius, drift):
  for i in range(4):
    model, sm, now, _ = sample(setup, i, kind='arc', sign=sign, sensor='os04c10', curve=sign/radius, drift=drift)
  report = final_target(model, sm, now)
  if drift == 0.:
    assert not report['applied'] and report['requestReason'] == 'visual_path_centered'
  else:
    assert report['applied'] and sign*drift*report['deltaValue'] > 0.
  assert report['finalValue']*sign > 0.


@pytest.mark.parametrize('change', ['driver', 'opposite', 'hazards', 'lane_change'])
def test_final_controller_rechecks_intervention_after_last_visual_update(setup, change):
  for i in range(4):
    model, sm, now, _ = sample(setup, i)
  cs = sm['carState']
  assist = LateralAssist()
  assert assist.apply(-.012, model, cs, now, active=True, healthy=True, dt=.01) < -.012
  if change == 'driver':
    cs.steeringPressed = True
  if change in ('opposite', 'hazards'):
    cs.rightBlinker = True
    cs.leftBlinker = change == 'hazards'
  if change == 'lane_change':
    model.meta.laneChangeState = 'preLaneChange'
  assert assist.apply(-.012, model, cs, now+10_000_000, active=True, healthy=True, dt=.01) == -.012
  assert assist.delta == 0.
  report = final_target(model, sm, now+10_000_000)
  assert report['reason'] == ('driver_override' if change == 'driver' else 'maneuver_conflict')


@pytest.mark.parametrize('sign', [-1, 1])
def test_inside_stripe_leaving_the_field_of_view_abstains(setup, sign):
  for i in range(5):
    model, sm, now, _ = sample(setup, i, kind='arc', sign=sign, sensor='os04c10', curve=sign/13., drift=-1.)
    assert not model.sidevisionTrack.lateralActive
  assert not final_target(model, sm, now)['applied']
