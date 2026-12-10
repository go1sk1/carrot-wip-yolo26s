"""Display/log freshness for controller-confirmed target changes. Never controls."""
import copy
import csv
import io
import json
import math

SCHEMA = 'sidevision-control-application-v1'
MAX_AGE_MS = 750.


def snapshot(remote, elapsed_s, connected):
    value = remote.get('application')
    if not connected or not isinstance(value, dict) or value.get('schema') != SCHEMA:
        return {'schema':SCHEMA, 'available':False, 'reason':'connection_or_native_telemetry_unavailable',
                'physical_effect_attributed':False}
    result = copy.deepcopy(value)
    result.update(available=True, physical_effect_attributed=False, session_id=remote.get('session_id'), armed=remote.get('armed') is True)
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
    output=io.StringIO();writer=csv.writer(output);writer.writerow(columns)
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
                    writer.writerow([axis,sample.get('scope'),*[sample.get(key) for key in columns[2:-1]],item.get('fresh') is True])
                if output.tell()>=64*1024:
                    yield output.getvalue().encode('utf-8');output.seek(0);output.truncate(0)

    if output.tell():yield output.getvalue().encode('utf-8')
