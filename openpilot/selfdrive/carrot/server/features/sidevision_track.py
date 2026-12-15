"""Private-USB ingress for explicitly armed closed-track assistance sessions."""
import asyncio
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext, suppress
import hmac
import json
import math
import re
import sys
from threading import Thread
import time

from aiohttp import WSMsgType, web

from openpilot.common.sidevision_viewer import is_usb_peer
from openpilot.selfdrive.modeld.sidevision_track.ingress import Ingress
from openpilot.selfdrive.modeld.sidevision_track.application import ApplicationCache
from openpilot.selfdrive.modeld.sidevision_track.automatic import AutomaticAdmission
from openpilot.selfdrive.modeld.sidevision_track.runtime import (MAX_BYTES, SourceCache, atomic_json, clock_ns, config_id, configuration,
                                                                driver_turn_enabled, read_observation)
from openpilot.selfdrive.modeld.sidevision_track.session import Sessions, authenticate, pairing_facts, stationary_facts, strength_facts
from openpilot.selfdrive.modeld.sidevision_track.strength import DEFAULTS, levels, saved_levels
from openpilot.common.sidevision_sources import SourceReader, TelemetryReader

OBSERVATION_STREAM = 'sidevision-observation-stream-v1'
IDLE_PROTOCOL = 'sidevision-idle-v1'
USB_HOST, USB_PORT = '192.168.60.1', 7018


# The USB thread shares the Carrot Web interpreter with UI and recorder work.
# Each file/socket syscall can yield the GIL. Repeated 5 ms reacquisitions
# can exhaust the remaining camera lease even for a small mailbox write.
OBSERVATION_SWITCH_S = .00025


@contextmanager
def observation_timeslice():
  """Shorten interpreter contention only during synchronous observation work."""
  previous = sys.getswitchinterval()
  if previous <= OBSERVATION_SWITCH_S:
    yield
    return
  # This process-wide hint never spans an await or a blocking source wait.
  sys.setswitchinterval(OBSERVATION_SWITCH_S)
  try:
    yield
  finally:
    if sys.getswitchinterval() == OBSERVATION_SWITCH_S:
      sys.setswitchinterval(previous)


def input_timeslice(ingress):
  # Nonblocking msgq polls and status reads share the listener's event loop.
  # A message already in the socket waits for the current callback to finish.
  return observation_timeslice() if getattr(ingress, 'usb_listening', False) else nullcontext()


def decision_fields(track):
  # Only the diagnostic counters in SourceCache consume this copy. The
  # recorder retains the full track. Unarmed ticks have no decision to count.
  session = track.sessionId
  if not session:
    return {}
  return {'sessionId': session, 'decisionMonoTime': track.decisionMonoTime, 'validUntilNs': track.validUntilNs,
          'lateralActive': track.lateralActive, 'longitudinalActive': track.longitudinalActive,
          'reason': track.reason, 'lateralReason': track.lateralReason}


def poll_sources(ingress):
  reader = getattr(ingress, 'source_reader', None)
  if reader is None:
    return
  for service, stamp, valid, value in reader.drain(clock_ns()):
    if service == 'roadCameraState':
      compact = {'frameId': int(value.frameId), 'timestampEof': int(value.timestampEof), 'sensor': str(value.sensor)}
    elif service == 'modelV2':
      # Reuse the existing non-conflating subscriber. Optional timing must
      # never affect the exact-source cache or the observation lease.
      if isinstance(getattr(ingress, 'application', None), ApplicationCache):
        try:
          ingress.application.observe_model(value, valid)
          ingress.application.observe_lane(stamp, valid, value.meta)
        except Exception:
          pass
      from openpilot.selfdrive.modeld.sidevision_track.native_road import boundaries
      position = value.position
      compact = {'frameId': int(value.frameId), 'timestampEof': int(value.timestampEof),
                 'position': {'x': list(position.x), 'y': list(position.y), 'z': list(position.z)},
                 'boundaries': boundaries(value), 'track': decision_fields(value.sidevisionTrack)}
    else:
      compact = {'calStatus': str(value.calStatus), 'rpyCalib': list(value.rpyCalib), 'height': list(value.height)}
    ingress.cache.add(service, stamp, valid, compact)


async def refresh_sources(ingress, packet):
  """Drain queued evidence; briefly await this exact model if still publishing."""
  if getattr(ingress, 'source_reader', None) is None:
    return
  fid = packet.get('source_frame_id') if isinstance(packet, dict) else None
  stamp = packet.get('source_timestamp_eof_ns') if isinstance(packet, dict) else None
  now = clock_ns()
  until = min(now + 40_000_000, stamp + 200_000_000) if type(stamp) is int else now
  while True:
    with observation_timeslice():
      poll_sources(ingress)
    if type(fid) is not int or type(stamp) is not int or stamp > now or clock_ns() >= until:
      return
    missing = [rows for rows in (ingress.cache.cameras, ingress.cache.models) if fid not in rows]
    if not missing or any(rows and next(reversed(rows)) > fid for rows in missing):
      return  # A skipped source frame is never substituted with a nearby one.
    await asyncio.sleep(.003)


# Keep all admission signals on the original SubMaster with its live flags
# and receive timestamps. Only optional diagnostics skip rate tracking.
ADMISSION = ('carState', 'selfdriveState', 'carControl')
TELEMETRY = ('controlsState', 'longitudinalPlan', 'onroadEvents', 'cameraOdometry', 'livePose', 'radarState')


def observe_health(ingress, service, stamp, valid, value):
  try:
    ingress.application.observe_health(service, stamp, valid, value)
  except Exception:
    pass  # Optional telemetry must never reset the live source cache.


def collect_diagnostics(ingress, telemetry):
  for service, stamp, valid, value in telemetry.drain():
    if service in ('controlsState', 'longitudinalPlan'):
      ingress.application.add('lateral' if service == 'controlsState' else 'longitudinal',
                              stamp, valid, value.sidevisionApplication)
    else:
      observe_health(ingress, service, stamp, valid, value)


def collect_ready(ingress, sm, telemetry, fields):
  poll_sources(ingress)
  sm.update(0)
  for service in ADMISSION:
    if not sm.updated[service]:
      continue
    value = sm[service]
    if service == 'selfdriveState':
      observe_health(ingress, service, sm.logMonoTime[service], sm.valid[service], value)
    values = {key: str(value.gearShifter) if key == 'gearShifter' else getattr(value, key) for key in fields[service]}
    received_ns = clock_ns()-int(max(0.,time.monotonic()-sm.recv_time[service])*1e9)
    ingress.automatic.add(service, sm.logMonoTime[service], received_ns, sm.valid[service], sm.alive[service], values)
    if service == 'carState':
      try:
        ingress.application.observe_car(sm.logMonoTime[service], sm.valid[service], values['canValid'], values['canTimeout'])
      except Exception:
        pass  # Keep optional diagnostic failures separate from source availability.
      numbers = {'vEgo': float(values['vEgo']), 'aEgo': float(value.aEgo), 'steeringAngleDeg': float(value.steeringAngleDeg)}
      ingress.application.vehicle = {'mono_ns':int(sm.logMonoTime[service]), 'valid':bool(sm.valid[service]),
        **{key:v if math.isfinite(v) else None for key,v in numbers.items()}}
  collect_diagnostics(ingress, telemetry)


async def collect(ingress):
  from .sidevision_maintenance import FIELDS
  sm = telemetry = None
  next_session_check = 0
  while True:
    try:
      now = clock_ns()
      if now >= next_session_check:
        next_session_check = now+100_000_000
        try:
          with input_timeslice(ingress):
            ingress.session(now)
        except (OSError, ValueError, TypeError):
          if ingress.reason != 'session_not_armed':
            ingress.invalidate('session_not_armed')
      if sm is None:
        from openpilot.cereal import messaging
        sm = messaging.SubMaster(list(ADMISSION))
        telemetry = TelemetryReader(messaging, TELEMETRY)
        ingress.cache = SourceCache()
        ingress.source_reader = SourceReader(messaging)
      with input_timeslice(ingress):
        collect_ready(ingress, sm, telemetry, FIELDS)
      await asyncio.sleep(.01)
    except asyncio.CancelledError:
      if getattr(ingress, 'source_reader', None) is not None:
        ingress.source_reader.close()
        ingress.source_reader = None
      raise
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
      ingress.invalidate('session_or_sources_unavailable')
      if getattr(ingress, 'source_reader', None) is not None:
        ingress.source_reader.close()
        ingress.source_reader = None
      sm = telemetry = None
      await asyncio.sleep(.25)


async def serve_usb(ingress, stop):
  """Offer only authenticated observations on the cable, only during an arm."""
  app = web.Application(client_max_size=MAX_BYTES)
  app['sidevision_track_ingress'] = ingress
  app.router.add_get('/api/sidevision/track/observations', observation_stream)
  runner = web.AppRunner(app, access_log=None, shutdown_timeout=.2)
  await runner.setup()
  site = None
  try:
    while not stop.is_set():
      try:
        with input_timeslice(ingress):
          ingress.session(clock_ns())
        armed = True
      except (OSError, TypeError, ValueError):
        armed = False
      if armed and site is None:
        candidate = web.TCPSite(runner, USB_HOST, USB_PORT, backlog=2)
        try:
          await candidate.start()
        except OSError:
          # USB can appear after Carrot Web. HTTP remains available while
          # the address is absent or the port is occupied.
          await candidate.stop()
        else:
          site = candidate
          ingress.usb_listening = True
      elif not armed and site is not None:
        ingress.usb_listening = False
        await site.stop()
        site = None
      with suppress(TimeoutError):
        await asyncio.wait_for(stop.wait(), .5)
  finally:
    ingress.usb_listening = False
    await runner.cleanup()


async def input_loop(ingress, ready):
  # All cereal sockets, source history and incoming frames have one owner.
  # No Web UI rendering, route queries or recording work runs on this loop.
  stop = asyncio.Event()
  ingress.input_loop = asyncio.get_running_loop()
  collector = asyncio.create_task(collect(ingress))
  ready.set_result(stop)
  try:
    await serve_usb(ingress, stop)
  finally:
    collector.cancel()
    with suppress(asyncio.CancelledError):
      await collector
    with ingress.mailbox_lock:
      ingress.invalidate('web_server_stopped')


async def on_input_loop(ingress, operation):
  loop = getattr(ingress, 'input_loop', None)
  if loop is None or loop is asyncio.get_running_loop():
    return await operation
  if not loop.is_running():
    operation.close()
    raise web.HTTPServiceUnavailable(text='Observation worker unavailable')
  return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(operation, loop))


async def lifecycle(app):
  ingress = Ingress()
  ingress.application = ApplicationCache()
  ingress.automatic = AutomaticAdmission()
  app['sidevision_track_ingress'] = ingress
  ready = Future()
  thread = Thread(target=asyncio.run, args=(input_loop(ingress, ready),), name='sidevision-usb', daemon=True)
  thread.start()
  stop = await asyncio.wait_for(asyncio.wrap_future(ready), 3.)
  try:
    yield
  finally:
    if ingress.input_loop.is_running():
      ingress.input_loop.call_soon_threadsafe(stop.set)
    await asyncio.to_thread(thread.join, 2.)


def observation_peer(request):
  local = request.transport.get_extra_info('sockname') if request.transport else None
  if not is_usb_peer(request.remote, local[0] if local else None):
    raise web.HTTPForbidden(text='Private USB link required')
  ingress = request.app['sidevision_track_ingress']
  token = request.headers.get('Authorization', '').removeprefix('Bearer ')
  try:
    config, arm = ingress.session(clock_ns())
  except (OSError, ValueError, TypeError):
    raise web.HTTPForbidden(text='Session not armed') from None
  if not token.isascii() or not hmac.compare_digest(token, config['token']):
    raise web.HTTPForbidden(text='Invalid pairing key')
  if request.headers.get('X-Sidevision-Session', arm['epoch']) != arm['epoch']:
    raise web.HTTPForbidden(text='Session changed')
  return ingress, token, arm['epoch']


async def reject_observation(ingress, token, epoch, packet, reason):
  # A delayed upload from a previous arm must not clear a new session's mailbox.
  with ingress.mailbox_lock, observation_timeslice():
    config, current = ingress.session(clock_ns())
    if current['epoch'] != epoch or not hmac.compare_digest(token, config['token']):
      raise PermissionError('session_changed')
    if not re.fullmatch(r'[a-z][a-z0-9_]{0,79}', reason):
      reason = 'observation_rejected'
    ingress.invalidate(reason)
    return ingress.record_delivery(packet, clock_ns(), False)


async def ingest(ingress, token, epoch, raw, started):
  packet, waited = None, 0
  expiry = {}
  checked = None
  try:
    packet = json.loads(raw)
    before = clock_ns()
    await refresh_sources(ingress, packet)
    refreshed = clock_ns()
    with ingress.mailbox_lock, observation_timeslice():
      now = clock_ns()
      waited = now - before
      checked = now
      ingress.accept(packet, token, now, expected_epoch=epoch, clock=clock_ns, expiry=expiry)
      result = ingress.last_delivery
  except PermissionError:
    raise
  except (OSError, ValueError, TypeError, KeyError, RecursionError) as error:
    reason = str(error) if isinstance(error, ValueError) else 'observation_rejected'
    result = await reject_observation(ingress, token, epoch, packet, 'invalid_observation_payload' if packet is None else reason)
  stamp = packet.get('source_timestamp_eof_ns') if isinstance(packet, dict) else None
  # All three times use this device's boot clock. Rejection cleanup can take
  # several milliseconds and must not be attributed to transport or binding.
  timing = {}
  if checked is not None and type(stamp) is int and 0 < stamp < 2**64:
    timing = {'ingress_age_ms': (started-stamp)/1e6, 'check_age_ms': (checked-stamp)/1e6,
              'decode_dispatch_ms': (before-started)/1e6, 'refresh_ms': (refreshed-before)/1e6, 'mailbox_wait_ms': (checked-refreshed)/1e6}
  finished = clock_ns()
  if not result['accepted'] and result['reason'] == 'stale_or_future_source':
    timing.update(expiry)
  if result['accepted'] and 'published_age_ms' in result:
    # Independent upper bound on visibility. Never reinterpret a committed
    # input as rejected because ACK handling was descheduled.
    timing['commit_return_age_ms'] = (finished-stamp)/1e6
  return {**result, 'session_id': epoch,
          'source_timestamp_ns': stamp if type(stamp) is int and 0 < stamp < 2**64 else None,
          'source_wait_ms': waited / 1e6, 'handler_ms': (finished - started) / 1e6, **timing}


async def observation(request):
  started = clock_ns()
  ingress, token, epoch = observation_peer(request)
  if request.content_type != 'application/json':
    raise web.HTTPBadRequest(text='JSON required')
  raw = bytearray()
  try:
    # Bound the entire upload, including requests from older HTTP peers.
    async with asyncio.timeout(.1):
      async for block in request.content.iter_chunked(4096):
        raw.extend(block)
        if len(raw) > MAX_BYTES:
          raise ValueError('oversized_observation')
  except (TimeoutError, OSError, ValueError) as error:
    reason = 'observation_upload_timeout' if isinstance(error, TimeoutError) else 'invalid_observation_payload'
    try:
      delivery = await on_input_loop(ingress, reject_observation(ingress, token, epoch, None, reason))
    except (OSError, ValueError, TypeError):
      raise web.HTTPForbidden(text='Session changed') from None
  else:
    try:
      delivery = await on_input_loop(ingress, ingest(ingress, token, epoch, raw, started))
    except (OSError, ValueError, TypeError):
      raise web.HTTPForbidden(text='Session changed') from None
  return web.json_response(delivery, status=200 if delivery['accepted'] else 400, headers={'Cache-Control': 'no-store'})


async def observation_stream(request):
  """One serial stream per arm. Commands and status remain separate HTTP requests."""
  ingress, token, epoch = observation_peer(request)
  if request.headers.get('X-Sidevision-Session') != epoch:
    raise web.HTTPForbidden(text='Session required')
  ws = web.WebSocketResponse(compress=False, max_msg_size=MAX_BYTES+1, receive_timeout=3., timeout=.2,
                             protocols=(IDLE_PROTOCOL,))
  await ws.prepare(request)
  try:
    async for message in ws:
      if message.type != WSMsgType.BINARY or len(message.data) > MAX_BYTES:
        break
      started = clock_ns()
      # Recheck on each message before decoding, and again inside accept after
      # awaiting the exact source. No new arm can inherit this connection.
      with observation_timeslice():
        config, arm = ingress.session(started)
      if arm['epoch'] != epoch or not hmac.compare_digest(token, config['token']):
        break
      # During primary-model startup the GPU may remain unavailable for many
      # seconds. A negotiated idle marker is never an observation or an ACK.
      # Retain the receive timeout for abandoned connections and legacy peers.
      if ws.ws_protocol == IDLE_PROTOCOL and message.data == b'IDLE':
        continue
      delivery = await ingest(ingress, token, epoch, message.data, started)
      await ws.send_json(delivery)
  except (OSError, ValueError, TypeError, TimeoutError):
    pass
  finally:
    await ws.close()
  return ws


async def cutin_camera_match(ingress, frame, stamp):
  row = ingress.cache.cameras.get(frame)
  return (row and row['valid'] and row['value']['timestampEof'] == stamp
          and 0 < stamp <= row['mono_ns'] and 0 <= clock_ns() - stamp <= 1_500_000_000)


async def cutin_display(request):
  """Paired, display-only observation. Never arm, write or clear the control mailbox."""
  local = request.transport.get_extra_info('sockname') if request.transport else None
  if not is_usb_peer(request.remote, local[0] if local else None) or request.headers.get('Origin'):
    raise web.HTTPForbidden()
  ingress = request.app['sidevision_track_ingress']
  try:
    authenticate(configuration(ingress.config_path), request.headers.get('Authorization', '').removeprefix('Bearer '))
  except (ValueError, TypeError, OSError):
    raise web.HTTPForbidden() from None
  if request.content_type != 'application/json' or not 0 < (request.content_length or 0) <= 256:
    raise web.HTTPBadRequest()
  try:
    body = json.loads(await asyncio.wait_for(request.content.readexactly(request.content_length), .4))
    approach = isinstance(body, dict) and body.get('stage') == 'approach'
    if not isinstance(body, dict) or set(body) != ({'frame', 'stamp', 'stage'} if approach else {'frame', 'stamp'}):
      raise ValueError
    frame, stamp = body['frame'], body['stamp']
    if type(frame) is not int or type(stamp) is not int or not await on_input_loop(ingress, cutin_camera_match(ingress, frame, stamp)):
      raise ValueError
  except (ValueError, TimeoutError, asyncio.IncompleteReadError):
    raise web.HTTPBadRequest() from None
  # Do not accept a late or legacy viewer marker after cut-in detection was disabled.
  try:
    try:
      _, arm = ingress.session(clock_ns())
    except (ValueError, FileNotFoundError):
      active = saved_levels(ingress.config_path, configuration(ingress.config_path))
    else:
      active = levels(arm.get('strength', DEFAULTS))
    if not active.get('entry', True):
      raise web.HTTPConflict()
  except (ValueError, OSError, TypeError):
    raise web.HTTPConflict() from None
  if approach:
    from openpilot.selfdrive.modeld.sidevision_track.notice import APPROACH_NS
    if not 0 <= clock_ns() - stamp < APPROACH_NS:
      raise web.HTTPBadRequest()
    atomic_json(ingress.runtime/'display-approach.json', stamp)
  else:
    atomic_json(ingress.runtime/'display-cutin.json', stamp)
  return web.json_response({'protocol': 'sidevision-track-session-v2'})


async def status(request):
  ingress = request.app['sidevision_track_ingress']
  params = request.app.get('params') or getattr(request.app.get('realtime_broker'), 'params', None)
  device = {'is_offroad':params.get_bool('IsOffroad'), 'is_onroad':params.get_bool('IsOnroad')} if params is not None else {}
  route = params.get('CurrentRoute') if params is not None and device.get('is_onroad') else None
  if isinstance(route, bytes):
    route = route.decode('utf-8', errors='replace')
  data = await on_input_loop(ingress, status_data(ingress, device, route))
  return web.Response(body=status_bytes(data), content_type='application/json', headers={'Cache-Control': 'no-store'})


def status_bytes(data):
  # Existing viewers enforce 16 KiB. Trim optional history before it can
  # interfere with the session status and the active observation transport.
  data = dict(data)
  health = data.get('comma_status')
  if health:
    data['comma_status'] = health = dict(health)
  raw = json.dumps(data, separators=(',', ':')).encode()
  if len(raw) > 16384 and health and 'recent_lane_changes' in health:
    # The newest phase is useful for USB pacing. Always prefer the fault
    # timeline over optional maneuver history at the viewer's size limit.
    health['recent_lane_changes'] = health['recent_lane_changes'][-1:]
    health['history_trimmed'] = True
    raw = json.dumps(data, separators=(',', ':')).encode()
    if len(raw) > 16384:
      del health['recent_lane_changes']
      raw = json.dumps(data, separators=(',', ':')).encode()
  if len(raw) > 16384 and health:
    for key in ('recent_pose_faults', 'recent_can_faults', 'recent_events', 'recent_handoffs'):
      if key in health:
        health[key] = health[key][-2:]
    health['history_trimmed'] = True
    raw = json.dumps(data, separators=(',', ':')).encode()
    if len(raw) > 16384:
      del data['comma_status']
      raw = json.dumps(data, separators=(',', ':')).encode()
  return raw


async def status_data(ingress, device, route):
  with input_timeslice(ingress):
    return status_snapshot(ingress, device, route)


def status_snapshot(ingress, device, route):
  now_ns = clock_ns()
  # Same boot clock as camera EOF. Only a lower bound for post-outage
  # observations, never a substitute for the ingress freshness checks.
  result = {'armed': False, 'configured': False, 'control_request': False, 'status_mono_ns': now_ns}
  if getattr(ingress, 'usb_listening', False):
    result['observation_stream'] = OBSERVATION_STREAM
    result['input_timing_version'] = 1
    result['observation_max_fps'] = 20  # Camera-time cut-in and steering evidence.
  result['last_delivery'] = getattr(ingress, 'last_delivery', None)
  result['application'] = (getattr(ingress, 'application', None) or ApplicationCache()).snapshot(now_ns)
  if isinstance(getattr(ingress, 'application', None), ApplicationCache):
    result['comma_status'] = ingress.application.health_snapshot(now_ns)
  epoch = ingress.boot_id+':'+route if isinstance(route,str) and 0<len(route)<=128 else None
  result['automatic_admission'] = (getattr(ingress, 'automatic', None) or AutomaticAdmission()).snapshot(now_ns, device, epoch)
  strength = result['strength'] = {'version': 1, 'saved': None, 'session': None,
                                   'editable': result['automatic_admission'].get('strength_ready') is True}
  try:
    config = configuration(ingress.config_path)
    result.update(configured=config['enabled'], config_id=config_id(config))
    result['driver_turn'] = {'version': 1, 'enabled': driver_turn_enabled(ingress.config_path),
                             'editable': strength['editable']}
    if 'road_engine' not in config['perception_sha256']:
      strength['entry_supported'] = True
    strength['saved'] = saved_levels(ingress.config_path, config)
  except (OSError, ValueError, TypeError):
    pass
  try:
    _, arm = ingress.session(now_ns)
    result.update(armed=True, manual_session=arm['expires_ns'] is None,
                  expires_in_s=None if arm['expires_ns'] is None else max(0., (arm['expires_ns']-now_ns)/1e9), source_age_ms=None,
                  session_id=arm['epoch'], session_issued_ns=arm['issued_ns'])
    strength['session'] = levels(arm.get('strength', DEFAULTS))
    try:
      observation, _ = read_observation(ingress.runtime, arm)
      result['source_age_ms'] = (now_ns-observation['timestamp_ns'])/1e6
    except (OSError, ValueError, KeyError, TypeError):
      pass
    timing = ingress.delivery_timing(arm['epoch'])
    if timing:
      result['application']['delivery_timing'] = timing
    summary = ingress.cache.decision_summary(arm['epoch'])
    if summary:
      result['application']['model_decisions'] = summary
      result['application']['observation_supply'] = dict(ingress.cache.supply)
    newest = next(reversed(ingress.cache.models.values()), None)
    if newest and newest['valid'] and 0 <= now_ns-newest['mono_ns'] <= 200_000_000:
      track = newest['value'].get('track', {})
      result['latest_request'] = {'model_frame_id':newest['value']['frameId'], 'model_timestamp_ns':newest['value']['timestampEof'],
                                  'published_mono_ns':newest['mono_ns'], 'request':track}
      if track.get('active') and now_ns < track.get('validUntilNs', 0):
        result.update(control_request=True, lateral_request=track.get('lateralActive', False),
                      longitudinal_request=track.get('longitudinalActive', False), request_reason=track.get('reason', ''))
  except (OSError, ValueError, KeyError, TypeError):
    pass
  return dict(protocol='sidevision-track-session-v2', mode='closed-track-research', reason=ingress.reason, **result)


async def parked(request, *, pairing=False, strength=False):
  # Use the same serialized broker read as the maintenance endpoint. Do not
  # accept the Jetson/browser's claim that the car is stopped or disengaged.
  from .sidevision_maintenance import poll_snapshot
  broker = request.app.get('realtime_broker')
  lock = request.app.get('realtime_broker_poll_lock')
  if broker is None or lock is None:
    raise ValueError('fresh_vehicle_state_required')
  async with lock:
    task = asyncio.create_task(asyncio.to_thread(poll_snapshot, broker, '0'*32))
    try:
      facts = await asyncio.shield(task)
    except asyncio.CancelledError:
      try:
        await task
      finally:
        raise
  if strength:
    strength_facts(facts)
  else:
    (pairing_facts if pairing else stationary_facts)(facts)


async def command(request):
  local = request.transport.get_extra_info('sockname') if request.transport else None
  if not is_usb_peer(request.remote, local[0] if local else None):
    raise web.HTTPForbidden(text='Private USB link required')
  if request.content_type != 'application/json':
    raise web.HTTPBadRequest(text='JSON required')
  ingress = request.app['sidevision_track_ingress']
  try:
    async def body():
      raw = bytearray()
      async for block in request.content.iter_chunked(1024):
        raw.extend(block)
        if len(raw) > 4096:
          raise ValueError('oversized_command')
      return json.loads(raw)
    packet = await asyncio.wait_for(body(), .5)
    if (not isinstance(packet, dict) or packet.get('schema') != 1 or
        not isinstance(packet.get('nonce'), str) or not re.fullmatch('[0-9a-f]{32}', packet['nonce'])):
      raise ValueError('invalid_session_command')
    action = packet.get('action')
    extra = {'pair': {'perception_sha256'}, 'arm': {'seconds'}, 'disarm': set(),
             'strength': {'expected', 'levels'}, 'driver_turn': {'expected', 'enabled'}}
    if action not in extra or set(packet) != {'schema', 'nonce', 'action'} | extra[action]:
      raise ValueError('invalid_session_command')
    sessions = Sessions(ingress)
    if action != 'pair':
      authenticate(configuration(ingress.config_path), request.headers.get('Authorization', '').removeprefix('Bearer '))
    if action in ('pair', 'arm'):
      await parked(request, pairing=action == 'pair')
    elif action in ('strength', 'driver_turn'):
      await parked(request, strength=True)
    result = {'protocol': 'sidevision-track-session-v2', 'nonce': packet['nonce'], 'ok': True}
    if action == 'pair':
      result['configuration'] = sessions.pair(packet['perception_sha256'])
    elif action == 'arm':
      arm = sessions.arm(request.headers.get('Authorization', '').removeprefix('Bearer '), packet['seconds'], clock_ns())
      result['duration_s'] = None if arm['expires_ns'] is None else (arm['expires_ns']-arm['issued_ns'])/1e9
    elif action == 'driver_turn':
      result['enabled'] = sessions.set_driver_turn(request.headers.get('Authorization', '').removeprefix('Bearer '),
                                                   packet['expected'], packet['enabled'])
    elif action == 'strength':
      result['saved'] = sessions.set_strength(request.headers.get('Authorization', '').removeprefix('Bearer '),
                                             packet['expected'], packet['levels'])
    else:
      sessions.disarm()
    return web.json_response(result, headers={'Cache-Control': 'no-store'})
  except PermissionError:
    raise web.HTTPForbidden(text='Invalid pairing key') from None
  except (TimeoutError, OSError, ValueError, TypeError, KeyError) as exc:
    messages = {
      'vehicle_ignition_required': '차량 신호가 없습니다. 차량에 연결하고 시동을 켠 뒤 정차·주행보조 해제 상태에서 보조를 시작하세요.',
      'fresh_vehicle_state_required': '최신 차량 신호를 확인할 수 없습니다. 시동과 콤마 차량 연결을 확인하세요.',
      'stationary_vehicle_required': '차량을 완전히 정차하고 가속페달에서 발을 뗀 뒤 다시 시도하세요.',
      'disengaged_controls_required': '주행보조를 해제한 뒤 다시 시도하세요.',
      'park_required': 'P단에 놓고 완전히 정차한 뒤 주행보조를 해제해 주세요.',
      'invalid_driver_turn': '사거리 회전 보정 설정을 확인해 주세요.',
      'driver_turn_changed': '다른 화면에서 사거리 회전 보정을 변경했습니다. 최신 설정을 확인해 주세요.',
      'invalid_strength': '강도 설정을 확인할 수 없습니다. 기본값으로 복원해 주세요.',
      'strength_changed': '다른 화면에서 강도를 변경했습니다. 최신 설정을 확인해 주세요.',
    }
    code = str(exc) if str(exc) in messages else 'invalid_session_command'
    return web.json_response({'protocol': 'sidevision-track-session-v2', 'ok': False, 'error_code': code,
                             'error': messages.get(code, '트랙 보조 요청을 확인할 수 없습니다. 연결과 설정을 확인해 주세요.')}, status=400,
                             headers={'Cache-Control': 'no-store'})


def register(app):
  app.cleanup_ctx.append(lifecycle)
  app.router.add_post('/api/sidevision/track/observation', observation)
  app.router.add_post('/api/sidevision/track/cutin-display', cutin_display)
  app.router.add_get('/api/sidevision/track/status', status)
  app.router.add_post('/api/sidevision/track/session', command)
