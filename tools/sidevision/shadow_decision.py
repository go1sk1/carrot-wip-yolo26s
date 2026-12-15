"""Parallel decision comparison. This module never publishes control messages.

The replay is evaluated at the source frame, not offered as a current command.
Published model.action is a separate reference; its private raw action head and
controller history are not available through this read-only context endpoint.
"""
import asyncio
from collections import Counter
import json
import math
from pathlib import Path
import time
import numpy as np
import aiohttp
from .core import sha256
from .control_adapter import adapt, SCHEMA as REPLAY_SCHEMA
from .control_replay import native_functions, native_output
from .neural_features import frame_features
from .shadow_model import ShadowModel

SCHEMA = 'sidevision-shadow-decision-v1'
CONTEXT_SCHEMA = 'sidevision-shadow-context-v1'


def unavailable(reason, **extra):
    return {'schema':SCHEMA,'available':False,'vehicle_control_enabled':False,
            'reason':reason,'review_reasons':[],**extra}


def verify_context(packet, row):
    if packet.get('schema') != CONTEXT_SCHEMA or packet.get('vehicle_control_enabled') is not False:
        raise ValueError('context_schema_mismatch')
    if packet.get('available') is not True:
        raise ValueError('context_'+str(packet.get('reason','unavailable'))[:160])
    if type(row.get('source_frame_id')) is not int or packet.get('frame_id') != row['source_frame_id']:
        raise ValueError('context_frame_mismatch')
    if row.get('route_id') and packet.get('route_id') != row['route_id']:
        raise ValueError('context_route_mismatch')
    if not packet.get('route_id') or not isinstance(packet.get('epoch'),str):
        raise ValueError('context_identity_missing')
    timestamp = packet['timestamp_ns']
    expected = row.get('source_timestamp_eof_ns')
    if expected is not None and abs(expected-timestamp) > 1_000_000:
        raise ValueError('context_timestamp_mismatch')
    age = (packet['source_now_ns']-timestamp)/1e6
    if not math.isfinite(age) or not 0 <= age <= 700:
        raise ValueError('context_stale_or_future')
    if not all(packet.get('source_valid',{}).get(k) is True for k in ('carState','roadCameraState','liveCalibration','modelV2')):
        raise ValueError('context_invalid_source')
    if packet['state'].get('frame_id') != row['source_frame_id'] or packet['state'].get('timestamp') != timestamp:
        raise ValueError('context_nested_identity_mismatch')
    model = packet['state']['model']
    if model.get('timestamp') != timestamp:
        raise ValueError('context_model_timestamp_mismatch')
    for group in ('position','velocity','acceleration','orientation','orientationRate'):
        series = model[group]
        for key in ('x','y','z','t'):
            values = np.asarray(series[key])
            if values.shape != (33,) or not np.isfinite(values).all():
                raise ValueError('context_invalid_native_'+group)
        from .control_adapter import TIMES
        if not np.allclose(series['t'],TIMES,atol=1e-5,rtol=0):
            raise ValueError('context_native_time_grid_changed')
    for key in ('desiredAcceleration','desiredCurvature','desiredVelocity'):
        if not math.isfinite(model['action'][key]):raise ValueError('context_invalid_action')
    return age


def compare(model, packet, row, masks, functions):
    age = verify_context(packet,row)
    geometry = {**packet['calibration'],'width':row['width'],'height':row['height']}
    if geometry.get('sensor') not in ('ar0231','ox03c10'):
        raise ValueError('unsupported_camera_sensor')
    values = frame_features(packet['state'],row['detections'],masks,geometry,row['width'],row['height'])
    begin = time.perf_counter()
    plan, coefficients = model.predict(values)
    source = packet['state']['model']
    original = native_output(source)
    timestamp = packet['timestamp_ns']
    # Pure historical frame-time replay, including the original rejection rules.
    # This clock is explicit and is NEVER the current camera/control deadline.
    fingerprint = model.sha256
    replay = {'schema':REPLAY_SCHEMA,'frame_id':row['source_frame_id'],'timestamp_ns':timestamp,
              'perception_fingerprint':fingerprint,'base_plan':values['base_plan'].tolist(),'plan':plan.tolist()}
    params = {'lat_action_t':.25,'long_action_t':.5,'stopping_speed':.05}
    changed, status = adapt(original,replay,simulation=True,frame_id=row['source_frame_id'],
        timestamp_ns=timestamp,now_ns=timestamp,fingerprint=fingerprint,v_ego=packet['state']['car']['vEgo'],
        get_accel=functions['get_accel_from_plan'],get_curvature=functions['get_curvature_from_plan'],**params)
    def action(output):
        p = output['plan'][0]
        from .control_adapter import TIMES
        a, stop, speed_now, max_speed = functions['get_accel_from_plan'](p[:,3],p[:,6],TIMES,action_t=.5,vEgoStopping=.05)
        curvature = functions['get_curvature_from_plan'](p[:,11],p[:,14],TIMES,packet['state']['car']['vEgo'],.25)
        return {'acceleration_mps2':float(a),'curvature_per_m':float(curvature),
                'speed_now_mps':float(speed_now),'plan_max_speed_mps':float(max_speed),'should_stop':bool(stop)}
    baseline, candidate = action(original), action(changed)
    delta = {k:candidate[k]-baseline[k] for k in ('acceleration_mps2','curvature_per_m')}
    delta['lateral_acceleration_mps2'] = delta['curvature_per_m']*max(2.5,packet['state']['car']['vEgo'])**2
    published = source['action']
    result = {'schema':SCHEMA,'available':True,'vehicle_control_enabled':False,
        'accuracy_approved':False,'model_sha256':model.sha256,'source_frame_id':row['source_frame_id'],
        'source_timestamp_ns':timestamp,'source_frame_age_ms':age,'context_epoch':packet['epoch'],
        'comparison_timing':'historical_source_frame_not_current_action',
        'within_200ms_at_source':age <= 200,
        'reason':status['reason'],'candidate_compared':status['replay_applied'],
        'native_plan_baseline':baseline,'native_plan_candidate':candidate,'delta':delta,
        'published_model_action':published,'example_delays_s':params,
        'scope':'Native plan helper difference at fixed example delays; not exact planner/controller output or closed-loop simulation.',
        'native_helpers_source':'ajouatom/openpilot@4e9f9869a8d187e4ff371767512745558129d288',
        'candidate_plan':plan.tolist(),'baseline_plan':values['base_plan'].tolist(),
        'coefficients':coefficients.tolist(),'cpu_compute_ms':(time.perf_counter()-begin)*1000,
        'review_reasons':[]}
    if not status['replay_applied'] and status['reason'] != 'zero_residual':
        result['review_reasons'].append('fusion_numerical_rejection')
    return result


class ShadowDecision:
    def __init__(self, config_path, args):
        path = Path(config_path)
        config = json.loads(path.read_text(encoding='utf-8'))
        if config.get('schema') != 1 or config.get('mode') != 'parallel-only':
            raise ValueError('invalid_shadow_configuration')
        if getattr(args, 'native_road', False):
            raise ValueError('legacy_shadow_requires_independent_masks')
        self.identities = {key:sha256(getattr(args,key)) for key in ('engine','road_engine','profile')}
        if config['perception_sha256'] != self.identities:
            raise ValueError('shadow_perception_version_changed')
        model_path = path.parent/config['model_file']
        if model_path.resolve().parent != path.parent.resolve():raise ValueError('invalid_shadow_model_path')
        self.model = ShadowModel(model_path,config['model_sha256'])
        self.functions = native_functions()
        self.endpoint = args.endpoint
        self.http = None
        self.last = None
        self.disagreement = 0
        self.counts = Counter()
        self.last_result = unavailable('waiting_for_camera')

    async def start(self):
        self.http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=.06))

    async def close(self):
        if self.http:await self.http.close()

    async def evaluate(self, row, masks, executor):
        start = time.monotonic()
        try:
            if masks is None:raise ValueError('road_masks_unavailable')
            fid = row.get('source_frame_id')
            if type(fid) is not int:raise ValueError('source_frame_mapping_unavailable')
            async with self.http.get(self.endpoint+'/api/sidevision/shadow_context',params={'frame_id':fid}) as response:
                if response.status != 200:raise ValueError('context_http_'+str(response.status))
                raw = bytearray()
                async for block in response.content.iter_chunked(8192):
                    raw.extend(block)
                    if len(raw) > 128*1024:raise ValueError('context_too_large')
                packet = json.loads(raw)
            verify_context(packet,row)
            key = (row['session'],packet['epoch'],packet['route_id'])
            stamp = packet['timestamp_ns']
            if self.last and self.last[0] == key:
                if fid <= self.last[1] or stamp <= self.last[2]:raise ValueError('duplicate_or_reordered_context')
                if stamp-self.last[2] > 1_000_000_000:self.disagreement = 0
            else:self.disagreement = 0
            self.last = (key,fid,stamp)
            result = await asyncio.get_running_loop().run_in_executor(executor,compare,self.model,packet,row,masks,self.functions)
            changed = result['candidate_compared'] and max(abs(result['delta']['acceleration_mps2']),abs(result['delta']['lateral_acceleration_mps2'])) > .08
            self.disagreement = self.disagreement+1 if changed else 0
            if self.disagreement == 3:
                result['review_reasons'].append('fusion_persistent_decision_disagreement')
            # Exact source context travels with candidate clips for reproducibility.
            result['source_context'] = packet
            result['perception_sha256'] = self.identities
            result['training_domain_matches_live'] = False
        except asyncio.CancelledError:raise
        except Exception as exc:
            self.disagreement = 0
            result = unavailable(str(exc)[:200] or type(exc).__name__)
        result['total_extra_ms'] = (time.monotonic()-start)*1000
        self.counts[result['reason']] += 1
        self.last_result = result
        return result

    def status(self):
        return {'enabled':True,'mode':'parallel-only','vehicle_control_enabled':False,
                'model_sha256':self.model.sha256,'counts':dict(self.counts),
                'last_reason':self.last_result['reason']}


def compact_result(result):
    return {k:v for k,v in result.items() if k not in ('source_context','candidate_plan','baseline_plan','coefficients')}
