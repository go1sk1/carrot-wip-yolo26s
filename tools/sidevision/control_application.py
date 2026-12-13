"""Display/log freshness for controller-confirmed target changes. Never controls."""
import copy
import csv
import io
import json
import math

SCHEMA = 'sidevision-control-application-v1'
MAX_AGE_MS = 750.


def source_cache_snapshot(value):
    if not isinstance(value, dict):
        return None
    flags = ('camera_present', 'camera_valid', 'model_present', 'model_valid')
    ids = ('latest_camera_frame_id', 'latest_model_frame_id')
    if (any(type(value.get(k)) is not bool for k in flags)
        or any(value.get(k) is not None and (type(value[k]) is not int or not 0 <= value[k] < 2**32) for k in ids)):
        return None
    return {k:value.get(k) for k in (*flags, *ids)}


def source_path_snapshot(value):
    """Bounded native readiness diagnostics; never used to authorize control."""
    if not isinstance(value, dict) or type(value.get('ready')) is not bool:
        return None
    counts = ('input_points', 'forward_points', 'discarded_initial_points')
    distances = ('first_x_m', 'last_x_m')
    if (any(type(value.get(k)) is not int or not 0 <= value[k] <= 33 for k in counts)
        or value['input_points'] != 33 or not 1 <= value['forward_points']
        or value['forward_points']+value['discarded_initial_points'] > 33
        or any(type(value.get(k)) not in (int, float) or not math.isfinite(value[k]) or abs(value[k]) > 10000 for k in distances)):
        return None
    return {k:value[k] for k in ('ready', *counts, *distances)}


def input_snapshot(delivery, session_id, now, *, connected, armed):
    result = {'fresh':False, 'reason':'observation_unavailable' if armed else 'session_not_armed',
              'source_age_ms':None, 'freshness_limit_ms':200}
    if not connected:
        result['reason'] = 'connection_or_timeout'
        return result
    if not armed or not session_id or not isinstance(delivery,dict) or delivery.get('session_id') != session_id:
        return result
    received = delivery.get('received_monotonic_s')
    if type(received) not in (int,float) or not math.isfinite(received) or not 0 <= now-received <= 1.5:
        return result
    result.update(fresh=True, age_ms=(now-received)*1000, accepted=delivery.get('accepted') is True,
                  reason=delivery.get('reason','observation_rejected'))
    transport, rtt = delivery.get('transport'), delivery.get('round_trip_ms')
    if transport in ('websocket', 'http') and type(rtt) in (int, float) and 0 <= rtt <= 5000:
        result.update(transport=transport, round_trip_ms=rtt)
    age = delivery.get('source_age_ms')
    estimate = delivery.get('estimated_arrival_ms')
    if type(estimate) in (int,float) and 0 <= estimate <= 5000:
        result['estimated_arrival_ms'] = estimate
    if type(age) in (int,float) and math.isfinite(age) and -5000 <= age <= 60000:
        result['source_age_ms'] = age
        # source_age_ms can include rejection cleanup. Show only an
        # ordered pair of times measured by the same native clock.
        ingress, checked = delivery.get('ingress_age_ms'), delivery.get('check_age_ms')
        if (type(ingress) in (float, int) and type(checked) in (float, int)
                and 0 <= ingress <= checked <= age):
            result.update(ingress_age_ms=ingress, check_age_ms=checked)
    path = source_path_snapshot(delivery.get('source_path'))
    if path is not None:
        result['source_path'] = path
    cache = source_cache_snapshot(delivery.get('source_cache'))
    if cache is not None:
        result['source_cache'] = cache
    return result


def _notice_label(notice):
    # Pair the cause with the applied event. Neither a later request nor a
    # simultaneous lane-entry badge identifies why acceleration was reduced.
    label, display = notice['label'], notice.get('display_label')
    if label == '끼어들기 감속 반영':
        return '끼어들기 감속'
    if label == 'YOLO 가속 완화 반영' and display in ('커브 가속 완화', '끼어들기 감속'):
        return display
    if label == 'YOLO 조향·가속 완화 반영' and display in ('YOLO 조향·커브 가속 완화', '끼어들기 감속'):
        return display
    return label


TURN_LABELS = ('좌회전 보정', '우회전 보정')
SPEED_LABELS = ('끼어들기 감속', '커브 가속 완화', 'YOLO 가속 반영', 'YOLO 감속 반영', 'YOLO 가속 완화 반영', 'YOLO 감속 완화 반영')


def _applied_badges(notice, elapsed_s):
    # The native side retains a compatible combined label for old viewers.
    # Direction belongs to the applied maneuver, never the sign of a new delta.
    label = _notice_label(notice)
    age = notice['age_ms'] + elapsed_s * 1000
    result = {}
    turn, turn_age = notice.get('turn_label'), notice.get('turn_age_ms')
    speed, speed_age = notice.get('speed_label'), notice.get('speed_age_ms')
    if (turn in TURN_LABELS and type(turn_age) in (int, float) and 0 <= turn_age < 3000
            and (label.startswith('YOLO 조향') or label in SPEED_LABELS)):
        label, age = turn, turn_age + elapsed_s * 1000
        if speed in SPEED_LABELS and type(speed_age) in (int, float) and 0 <= speed_age < 3000:
            speed_age += elapsed_s * 1000
            if age >= 3000:
                label, age = speed, speed_age
            elif speed_age < 3000:
                result.update(speed_label=speed, speed_age_ms=speed_age)
    detection = notice.get('cutin_age_ms')
    if (type(detection) in (int, float) and 0 <= detection < 3000
            and (label in TURN_LABELS or label.startswith(('YOLO ', '커브 ')))):
        detection += elapsed_s * 1000
        if detection < 3000:
            if age >= 3000:
                label, age = '끼어들기 감지', detection
            else:
                result['cutin_age_ms'] = detection
    if age < 3000:
        return dict(result, session_id=notice['session_id'], label=label, age_ms=age)
    return None


def snapshot(remote, elapsed_s, connected):
    value = remote.get('application')
    if not connected or not isinstance(value, dict) or value.get('schema') != SCHEMA:
        return {'schema':SCHEMA, 'available':False, 'reason':'connection_or_native_telemetry_unavailable',
                'physical_effect_attributed':False}
    result = copy.deepcopy(value)
    result.update(available=True, physical_effect_attributed=False, session_id=remote.get('session_id'), armed=remote.get('armed') is True)
    # The event may fall between consecutive polls. Age it from the original
    # comma sample, with no extension for repeated GETs or reconnects.
    notice = result.pop('notice', None)
    if (isinstance(notice, dict) and result['armed'] and result['session_id']
            and notice.get('session_id') == result['session_id'] and isinstance(notice.get('label'), str)
            and type(notice.get('age_ms')) in (int, float) and 0 <= notice['age_ms'] < 3000 and 0 <= elapsed_s <= 1.5):
        badges = _applied_badges(notice, elapsed_s)
        if badges:
            result['notice'] = badges
    for axis in ('lateral','longitudinal'):
        item = result.setdefault(axis, {})
        sample = item.get('sample') or {}
        age = item.get('age_ms')
        age = age+max(0.,elapsed_s)*1000 if type(age) in (float,int) and math.isfinite(age) else None
        session = sample.get('sessionId','')
        matches = session == remote.get('session_id') if remote.get('armed') else session == ''
        item.update(age_ms=age, fresh=bool(item.get('fresh') and age is not None and 0<=age<=MAX_AGE_MS and matches))
    vehicle = result.get('vehicle')
    if isinstance(vehicle,dict):
        age = vehicle.get('age_ms')
        age = age+max(0.,elapsed_s)*1000 if type(age) in (float,int) and math.isfinite(age) else None
        vehicle.update(age_ms=age, fresh=bool(vehicle.get('fresh') and age is not None and 0<=age<=MAX_AGE_MS))
    return result


def csv_blocks(path):
    """A bounded-memory snapshot of viewer-observed samples, not full-rate rlog."""
    columns=('axis','scope','sampleMonoTime','sessionId','modelFrameId','modelTimestampNs','sourceFrameId',
             'sourceTimestampNs','requested','requestedValue','valid','nativeValue','finalValue','deltaValue',
             'applied','reason','requestReason','speedMps','lateralAccelerationDelta','observedSeconds',
             'appliedSeconds','peakAbsDelta','sampleCount','appliedSampleCount','fresh_at_receipt')
    strength_columns = [group+'_'+axis for group in ('saved','session') for axis in ('steering','curve','cutin')]
    output=io.StringIO();writer=csv.writer(output);writer.writerow([*columns,*strength_columns])
    yield b'\xef\xbb\xbf'+output.getvalue().encode('utf-8');output.seek(0);output.truncate(0)
    previous={}
    paths=sorted(path.parent.glob('track-events.*.jsonl'))+[path]
    for current in paths:
        if current.is_symlink() or not current.is_file():continue
        with current.open('rb') as stream:
            remaining=__import__('os').fstat(stream.fileno()).st_size
            while remaining>0:
                line=stream.readline(min(remaining,128*1024+1));remaining-=len(line)
                if not line:break
                if len(line)>128*1024:raise ValueError('Oversized journal line')
                if not line.endswith(b'\n'):continue
                try:row=json.loads(line)
                except (ValueError,UnicodeError):continue
                if not isinstance(row,dict) or row.get('kind')!='control_application':continue
                value=row.get('application',{})
                for axis in ('lateral','longitudinal'):
                    item=value.get(axis,{})
                    sample=item.get('sample') or {};stamp=sample.get('sampleMonoTime')
                    if sample.get('formatVersion')!=1 or type(stamp) is not int or stamp==previous.get(axis):continue
                    previous[axis]=stamp
                    strength = row.get('strength') or {}
                    same_session = bool(sample.get('sessionId')) and sample.get('sessionId') == value.get('session_id')
                    fields = []
                    for group in ('saved','session'):
                        levels = strength.get(group) if isinstance(strength,dict) and (group=='saved' or same_session) else None
                        for key in ('steering','curve','cutin'):
                            level = levels.get(key) if isinstance(levels,dict) else None
                            fields.append({-1:'약',0:'기본',1:'강'}.get(level) if type(level) is int else None)
                    writer.writerow([axis,sample.get('scope'),*[sample.get(key) for key in columns[2:-1]],
                                     item.get('fresh') is True,*fields])
                if output.tell()>=64*1024:
                    yield output.getvalue().encode('utf-8');output.seek(0);output.truncate(0)

    if output.tell():yield output.getvalue().encode('utf-8')
