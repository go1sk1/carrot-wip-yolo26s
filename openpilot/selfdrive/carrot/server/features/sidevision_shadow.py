"""Receive-only exact-frame context for Jetson parallel-decision research.

No publisher, Params writes, model replacement, control request, or CAN access.
Subscriptions run only while a viewer requests context, in one event-loop task.
"""
import asyncio
from collections import OrderedDict, deque
from contextlib import suppress
import json
import math
import time
import uuid
from openpilot.common.sidevision_sources import SourceReader, TelemetryReader

try:
  from openpilot.selfdrive.carrot.realtime.shadow_json_pyx import encode_finite
except ImportError:
  encode_finite = None

SCHEMA = 'sidevision-shadow-context-v1'
SERVICES = ('carState', 'roadCameraState', 'liveCalibration', 'modelV2')
AUXILIARY = ('carControl', 'carOutput', 'controlsState', 'longitudinalPlan', 'lateralPlan', 'selfdriveState', 'radarState')
GROUPS = ('position', 'velocity', 'acceleration', 'orientation', 'orientationRate')


class ContextCache:
  def __init__(self):
    self.epoch = uuid.uuid4().hex
    self.route = None
    self.models = OrderedDict()
    self.cameras = OrderedDict()
    self.cars = deque(maxlen=300)
    self.calibration = deque(maxlen=40)
    self.telemetry = {name: deque(maxlen=160) for name in AUXILIARY}
    self.resolved = {}
    self.last_request = -1e9
    self.error = None
    self.polls = 0

  def reset(self, route=None):
    self.models.clear(); self.cameras.clear(); self.cars.clear(); self.calibration.clear()
    for rows in self.telemetry.values(): rows.clear()
    self.resolved.clear()
    self.route = route
    self.epoch = uuid.uuid4().hex

  def capture(self, service, mono, valid, reader):
    # Cereal supplies immutable readers backed by the original event. Keep
    # only bounded references on this loop. Most packets are never requested.
    if service == 'modelV2':
      index = {'frameId': int(reader.frameId), 'timestampEof': int(reader.timestampEof)}
      self.add(service, mono, valid, index, reader=reader)
    elif service == 'carState' or service in AUXILIARY:
      self.add(service, mono, valid, None, reader=reader)
    else:
      self.add(service, mono, valid, compact(service, reader))

  def add(self, service, mono, valid, value, *, reader=None):
    item = {'mono':int(mono), 'valid':bool(valid), 'value':value}
    if reader is not None:
      item['reader'] = reader
    if service in self.telemetry:target = self.telemetry[service]
    elif service == 'carState':target = self.cars
    elif service == 'liveCalibration':target = self.calibration
    else:
      target = self.models if service == 'modelV2' else self.cameras
      fid = int(value['frameId'])
      # Newest invalid samples overwrite old ones; a frame is never repaired.
      target[fid] = item
      target.move_to_end(fid)
      while len(target) > 160:target.popitem(last=False)
      return
    if target and mono <= target[-1]['mono']:
      if mono == target[-1]['mono']:target.pop()
      else:target.clear()
    target.append(item)

  @staticmethod
  def preceding(rows, timestamp):
    return next((item for item in reversed(rows) if item['mono'] <= timestamp), None)

  def resolve(self, service, item):
    if 'reader' not in item:
      return item['value']
    # Memoize one immutable source per service. A replacement with the same
    # ID or timestamp is a different row. Never memoize validity or age.
    previous = self.resolved.get(service)
    if previous is not None and previous[0] is item:
      return previous[1]
    result = compact(service, item['reader'])
    self.resolved[service] = (item, result)
    return result

  def snapshot(self, frame_id, now_ns):
    result = {'schema':SCHEMA, 'vehicle_control_enabled':False, 'epoch':self.epoch,
              'route_id':self.route, 'source_now_ns':int(now_ns), 'frame_id':frame_id,
              'available':False, 'reason':self.error or 'exact_frame_unavailable'}
    m, camera = self.models.get(frame_id), self.cameras.get(frame_id)
    if not m or not camera:return result
    timestamp = int(camera['value']['timestampEof'])
    if abs(int(m['value']['timestampEof'])-timestamp) > 1_000_000:
      return {**result,'reason':'camera_model_timestamp_mismatch'}
    car = self.preceding(self.cars, timestamp)
    cal = self.preceding(self.calibration, timestamp)
    if not car or not cal:return {**result,'reason':'preceding_context_unavailable'}
    if not all(item['valid'] for item in (m,camera,car,cal)):
      return {**result,'reason':'invalid_source_message'}
    if not 0 <= now_ns-timestamp <= 700_000_000:
      return {**result,'reason':'stale_or_future_frame'}
    if not 0 <= m['mono']-timestamp <= 250_000_000 or timestamp-car['mono'] > 100_000_000:
      return {**result,'reason':'stale_or_future_context'}
    if timestamp-cal['mono'] > 1_000_000_000:
      return {**result,'reason':'stale_calibration'}
    cv = cal['value']
    if cv.get('calStatus') != 'calibrated':return {**result,'reason':'calibration_not_valid'}
    rpy, heights = cv.get('rpyCalib',[]), cv.get('height',[])
    if (len(rpy)!=3 or len(heights)!=1 or not all(math.isfinite(x) and abs(x)<.3 for x in rpy)
        or not math.isfinite(heights[0]) or not .5<=heights[0]<=2.5):
      return {**result,'reason':'invalid_calibration'}
    # Resolve only the exact, validated frame and the selected preceding
    # samples. Never use the latest model as a replacement for a missing one.
    selected = self.resolve('modelV2', m)
    model = {k:selected[k] for k in (*GROUPS,'action')}
    model.update({k:selected[k] for k in ('sidevisionTrack', 'leadsV3', 'laneLines', 'roadEdges',
                                         'laneLineProbs', 'roadEdgeStds', 'meta') if k in selected})
    model.update(mono=m['mono'],timestamp=timestamp)
    result.update(available=True,reason='exact_frame',timestamp_ns=timestamp,
      source_frame_age_ms=(now_ns-timestamp)/1e6,
      source_valid=dict.fromkeys(SERVICES,True),
      state={'frame_id':frame_id,'timestamp':timestamp,'model':model,'car':self.resolve('carState', car),
             'alignment':{'model':'same_frame','model_publish_delay_ms':(m['mono']-timestamp)/1e6,
                          'car_age_ms':(timestamp-car['mono'])/1e6}},
      calibration={'valid':True,'rpy':rpy,'height_m':heights[0],
                   'calibration_mono_ns':cal['mono'],'sensor':camera['value'].get('sensor')})
    result['native_telemetry'] = {}
    for name, rows in self.telemetry.items():
      item = self.preceding(rows, now_ns)
      if item is not None:
        result['native_telemetry'][name] = {
          'mono_ns':item['mono'], 'valid':item['valid'], 'age_ms':(now_ns-item['mono'])/1e6,
          'offset_from_camera_ms':(item['mono']-timestamp)/1e6,
          'value':self.resolve(name, item),
          'alignment':'latest published sample at capture; full-rate chronology remains in original rlog',
        }
    return result


def xyz_series(series):
  # XYZTData consists exclusively of Float32 lists. Match to_dict()'s
  # schema order and distinguish absent lists from explicitly empty ones.
  return {name: list(series._get(name)) for name in series.schema.non_union_fields if series._has(name)}


def compact(service, value):
  if service == 'carState':
    result = {k:getattr(value,k) for k in ('vEgo','aEgo','steeringAngleDeg','brakePressed','gasPressed',
                                         'leftBlinker','rightBlinker','steeringPressed','steeringTorque',
                                         'standstill','canValid','canTimeout')}
    result['gearShifter'] = str(value.gearShifter)
    return result
  if service == 'roadCameraState':
    return {'frameId':int(value.frameId),'timestampEof':int(value.timestampEof),'sensor':str(value.sensor)}
  if service == 'liveCalibration':
    return {'calStatus':str(value.calStatus),'rpyCalib':list(value.rpyCalib),'height':list(value.height)}
  if service in AUXILIARY:
    return value.to_dict()
  result = {'frameId':int(value.frameId),'timestampEof':int(value.timestampEof),'action':value.action.to_dict()}
  result.update({k:xyz_series(getattr(value,k)) for k in GROUPS})
  for name in ('sidevisionTrack', 'leadsV3', 'laneLines', 'roadEdges', 'laneLineProbs', 'roadEdgeStds', 'meta'):
    item = getattr(value, name)
    if name in ('laneLines', 'roadEdges'):
      result[name] = [xyz_series(line) for line in item]
    elif name in ('laneLineProbs', 'roadEdgeStds'):
      result[name] = list(item)
    elif name == 'leadsV3':
      result[name] = [lead.to_dict() for lead in item]
    else:
      result[name] = item.to_dict()
  return result


def json_safe(value):
  if isinstance(value, float) and not math.isfinite(value): return None
  if isinstance(value, dict): return {k:json_safe(v) for k,v in value.items()}
  if isinstance(value, (tuple, list)): return [json_safe(v) for v in value]
  return value


def encode_context(value):
  # The optional recorder shares a Python process with the observation
  # listener. Avoid a second recursive traversal of every finite telemetry
  # array. Preserve null for non-finite sensor values and strict JSON.
  if encode_finite is not None and value.get('available'):
    encoded = encode_finite(value)
    if encoded is not None:
      return encoded
  try:
    return json.dumps(value, allow_nan=False, separators=(',', ':'))
  except ValueError:
    # As before, only the model and auxiliary telemetry allow nulls.
    # A non-finite ego state must still fail the request.
    if not value.get('available'):
      raise
    state = dict(value['state'], model=json_safe(value['state']['model']))
    telemetry = {key: dict(row, value=json_safe(row['value'])) for key, row in value['native_telemetry'].items()}
    return json.dumps(dict(value, state=state, native_telemetry=telemetry), allow_nan=False, separators=(',', ':'))


async def collect(app, cache):
  telemetry = None
  sources = None
  while True:
    try:
      if time.monotonic()-cache.last_request > 5:
        if telemetry is not None:
          sources.close()
          sources = None
          telemetry = None;cache.reset()
        await asyncio.sleep(.1);continue
      params = app.get('params')
      if params is None or not params.get_bool('IsOnroad'):
        if sources is not None:
          sources.close()
          sources = None
          telemetry = None
        if cache.route is not None or cache.models or cache.cars:cache.reset()
        cache.error = 'comma_offroad'
        await asyncio.sleep(.1);continue
      route = params.get('CurrentRoute')
      if isinstance(route,bytes):route=route.decode('utf-8',errors='replace')
      if route != cache.route:
        if sources is not None:
          sources.close()
          sources = None
          telemetry = None
        cache.reset(route)
      if telemetry is None:
        from openpilot.cereal import messaging
        telemetry = TelemetryReader(messaging, ('carState', *AUXILIARY))
        sources = SourceReader(messaging)
      for service, stamp, valid, value in sources.drain(time.monotonic_ns()):
        cache.capture(service, stamp, valid, value)
      for service, stamp, valid, value in telemetry.drain():
        cache.capture(service, stamp, valid, value)
      cache.polls += 1;cache.error = None
      await asyncio.sleep(.015)
    except asyncio.CancelledError:
      if sources is not None:
        sources.close()
      raise
    except Exception as exc:
      cache.reset();cache.error = type(exc).__name__+': '+str(exc)[:150]
      if sources is not None:
        sources.close()
        sources = None
      telemetry = None
      await asyncio.sleep(1)


async def lifecycle(app):
  cache = ContextCache();app['sidevision_shadow_cache']=cache
  task = asyncio.create_task(collect(app,cache))
  yield
  task.cancel()
  with suppress(asyncio.CancelledError):await task


async def context(request):
  from aiohttp import web
  cache = request.app['sidevision_shadow_cache']
  cache.last_request = time.monotonic()
  try:
    fid = int(request.query.get('frame_id','-1'))
    if not -1 <= fid <= 0xffffffff:raise ValueError('invalid_frame_id')
    result = cache.snapshot(fid,time.monotonic_ns())
    return web.json_response(result,dumps=encode_context,headers={'Cache-Control':'no-store'})
  except (ValueError,TypeError,KeyError) as exc:
    return web.json_response({'schema':SCHEMA,'available':False,'reason':str(exc)[:150]},status=400)


def register(app):
  app.cleanup_ctx.append(lifecycle)
  app.router.add_get('/api/sidevision/shadow_context',context)
