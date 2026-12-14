"""Fetch closed comma rlogs asynchronously; immutable supplements bind to events."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import time
import urllib.parse
import urllib.request
import zipfile
from contextlib import closing
from functools import lru_cache
from .core import immutable_digest as sha256, io_checkpoint
from .learning_events import publish_archive, read_event, write_json
from .spool_lock import copying, event_lock

SCHEMA='sidevision-rlogs-v1'
MAX_BYTES=512*1024**2
_verified={}


def read_bundle(path):
    path=Path(path);s=path.stat();key=(str(path.absolute()),s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    if key in _verified:return _verified[key]
    with zipfile.ZipFile(path) as z:
        infos=z.infolist();names=[i.filename for i in infos]
        if len(names)>6 or len(set(names))!=len(names) or sum(i.file_size for i in infos)>MAX_BYTES:
            raise ValueError('Invalid rlog bundle size')
        if 'rlogs.json' not in names or z.getinfo('rlogs.json').file_size>65536:raise ValueError('Missing rlog manifest')
        meta=json.loads(z.read('rlogs.json'))
        if meta.get('schema')!=SCHEMA or not re.fullmatch('[a-f0-9]{64}',meta.get('event_sha256','')):
            raise ValueError('Invalid rlog identity')
        route=meta.get('route_id','')
        if not re.fullmatch('[A-Za-z0-9_-]{1,96}',route):raise ValueError('Invalid route')
        if set(names)!=set(meta['files'])|{'rlogs.json'}:raise ValueError('Rlog member mismatch')
        for info in infos:
            name=info.filename
            if info.is_dir() or stat.S_ISLNK(info.external_attr>>16) or info.flag_bits&1:raise ValueError('Unsafe rlog member')
            if name=='rlogs.json':continue
            p=PurePosixPath(name)
            if len(p.parts)!=3 or p.parts[0]!='logs' or not re.fullmatch(re.escape(route)+r'--[0-9]{1,6}',p.parts[1]) or p.parts[2] not in ('rlog','rlog.zst','rlog.bz2'):
                raise ValueError('Unsafe rlog path')
            item=meta['files'][name]
            if info.file_size!=item['bytes'] or not 0<info.file_size<=256*1024**2:raise ValueError('Rlog size mismatch')
            digest=hashlib.sha256()
            with z.open(name) as src:
                while chunk:=src.read(1024*1024):
                    io_checkpoint(active=True)
                    digest.update(chunk)
            if digest.hexdigest()!=item['sha256']:raise ValueError('Rlog hash mismatch')
        if len(_verified)>256:_verified.clear()
        _verified[key]=meta
        return meta


def validate_package(path):
    with zipfile.ZipFile(path) as z:log_bundle='rlogs.json' in z.namelist()
    if log_bundle:return read_bundle(path)
    return read_event(path)[0]


def copying_packages(spool, *, inspect_event=None):
    """Release the current record even if a transfer fails or stops early."""
    return closing(_leased_packages(Path(spool), inspect_event))


def _leased_packages(spool, inspect_event=None):
    # Keep each event leased through verification of all its ready supplements.
    # Only use paths from the on-disk snapshot, never paths supplied by metadata.
    logs={p.name:p for p in sorted((spool/'rlogs').glob('*.zip'))}
    for event in sorted(spool.glob('*.zip')):
        with copying(spool,event) as ready:
            if not ready:continue
            # An unreadable event must not unwind the generator after the USB
            # consumer skips it. Leave unlinked supplements in the final pass.
            meta = inspect_event(event) if inspect_event else None
            if inspect_event and meta is None:continue
            yield event
            if not logs:continue
            if meta is None:meta=event_manifest(event)
            if meta.get('recording_mode')=='continuous':
                linked=[f"{meta.get('route_id')}--{i}.zip" for i in meta.get('source_segments',[])]
            else:
                linked=[sha256(event)+'.zip']
            for name in linked:
                path=logs.pop(name,None)
                if path is None:continue  # Already copied for another event.
                with copying(spool,path) as locked:
                    if locked:yield path
    # Retain support for standalone supplements and interrupted exports.
    for path in logs.values():
        with copying(spool,path) as locked:
            if locked:yield path


def bundle(event, logs, destination):
    metadata,_,_=read_event(event)
    result={'schema':SCHEMA,'event_sha256':sha256(event),'route_id':metadata['route_id'],
            'source_segments':metadata.get('source_segments',[]),'files':{},'created_utc_s':time.time(),
            'log_kind':'unaltered original comma rlog; full segments including boundary neighbors'}
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    pending=destination.with_suffix('.pending')
    # A power interruption must not permanently block all subsequent retries.
    # Retain the interrupted file and create the next attempt separately.
    if pending.exists() or pending.is_symlink():
        pending=destination.with_name(destination.stem+f'.{time.time_ns()}.pending')
    with zipfile.ZipFile(pending,'x',compression=zipfile.ZIP_STORED) as z:
        for item,path in logs:
            name=f"logs/{item['segment']}/{item['name']}"
            if path.stat().st_size!=item['bytes'] or sha256(path)!=item['sha256']:raise ValueError('Downloaded rlog changed')
            z.write(path,name);result['files'][name]={'bytes':item['bytes'],'sha256':item['sha256']}
        z.writestr('rlogs.json',json.dumps(result,indent=2))
    read_bundle(pending);publish_archive(pending, destination)
    return destination


@lru_cache(maxsize=1024)
def _manifest(path, size, modified, changed):
    with zipfile.ZipFile(path) as archive:
        item=archive.getinfo('event.json')
        if item.file_size>65536:raise ValueError('Oversized event manifest')
        value=json.loads(archive.read(item))
    if value.get('schema')!='sidevision-review-event-v1' or not 0<value.get('frames',0)<=110:
        raise ValueError('Invalid event identity')
    # The index and log worker only need ownership and display fields. Large
    # per-frame file tables stay in the archive and are checked by read_event.
    return {key:value[key] for key in ('schema','frames','recording_mode','session','created_utc',
                                        'route_id','source_segments') if key in value}


def event_manifest(path):
    path=Path(path);info=path.stat()
    if path.is_symlink():raise ValueError('Linked event refused')
    return _manifest(str(path),info.st_size,info.st_mtime_ns,info.st_ctime_ns)


def capture(event, spool, endpoint, _segment=None):
    event,spool=Path(event),Path(spool);meta=event_manifest(event)
    route=meta.get('route_id');segments=meta.get('source_segments',[])
    if not route or not segments:raise ValueError('콤마 시험 브랜치의 주행/구간 정보가 없어 원본 rlog 연결 대기 중입니다.')
    if not re.fullmatch('[A-Za-z0-9_-]{1,96}',route):raise ValueError('Invalid event route')
    if any(type(i)is not int or not 0<=i<=100000 for i in segments) or max(segments)-min(segments)>2:raise ValueError('Invalid event segment range')
    continuous=meta.get('recording_mode')=='continuous'
    if continuous and _segment is None:
        results=[capture(event,spool,endpoint,_segment=i) for i in segments]
        return {'state':'complete','bundles':[r['bundle'] for r in results],'segments':[f'{route}--{i}' for i in segments]}
    if _segment is not None:
        if not continuous or _segment not in segments:raise ValueError('Invalid continuous segment')
        segments=[_segment]
    digest=sha256(event)
    out=spool/'rlogs'/((f'{route}--{_segment}' if continuous else digest)+'.zip')
    if out.is_file():
        existing=read_bundle(out)
        if existing['route_id']!=route or (not continuous and existing['event_sha256']!=digest):raise ValueError('Conflicting rlog archive retained')
        if continuous and {Path(n).parts[1] for n in existing['files']}!={f'{route}--{_segment}'}:raise ValueError('Wrong continuous rlog coverage')
        return {'state':'complete','bundle':str(out)}
    parsed=urllib.parse.urlsplit(endpoint)
    if parsed.scheme not in ('http','https') or parsed.username or parsed.query or parsed.fragment:raise ValueError('Invalid comma endpoint')
    neighbors=0 if continuous else 1
    query=urllib.parse.urlencode({'route':route,'first':max(0,min(segments)-neighbors),'last':max(segments)+neighbors})
    with urllib.request.urlopen(endpoint+'/api/sidevision/rlogs?'+query,timeout=30) as response:
        catalog=json.loads(response.read(65537))
    if catalog.get('schema')!='sidevision-rlog-catalog-v1' or catalog.get('route_id')!=route:raise ValueError('Invalid comma log catalog')
    entries=catalog['segments'];wanted=[x for x in entries if x.get('exists')]
    if not set(segments).issubset({x['index'] for x in wanted}):raise ValueError('해당 원본 rlog 구간을 아직 찾지 못했습니다.')
    if any(not x.get('closed') for x in wanted):raise ValueError('콤마가 rlog 구간을 기록 중입니다. 구간 종료 후 자동 재시도합니다.')
    if not wanted or len(wanted)>5 or sum(x['bytes'] for x in wanted)>MAX_BYTES-65536:raise ValueError('Rlog bundle exceeds bound')
    needed=sum(x['bytes'] for x in wanted)
    from .storage_policy import configuration
    policy=configuration(spool)
    floor=max(4096,policy['reserve_mb'])*1024**2
    if shutil.disk_usage(spool).free-needed*2<floor:raise OSError('원본 rlog 저장 공간 정리를 기다립니다.')
    logs=[]
    for item in wanted:
        if (type(item.get('index'))is not int or not max(0,min(segments)-neighbors)<=item['index']<=max(segments)+neighbors
            or item.get('segment')!=f"{route}--{item['index']}" or item.get('name') not in ('rlog','rlog.zst','rlog.bz2')
            or not re.fullmatch('[a-f0-9]{64}',item.get('sha256','')) or not 0<item['bytes']<=256*1024**2):raise ValueError('Invalid source log metadata')
        target=spool/'rlog-cache'/item['segment']/item['name'];target.parent.mkdir(parents=True,exist_ok=True)
        if not target.is_file() or sha256(target)!=item['sha256']:
            pending=target.with_name(target.name+f'.{time.time_ns()}.download')
            url=endpoint+'/api/dashcam/replay-source/'+urllib.parse.quote(item['segment'],safe='')+'/rlog'
            total=0;started=time.monotonic()
            with urllib.request.urlopen(url,timeout=30) as response,pending.open('xb') as dst:
                while chunk:=response.read(1024*1024):
                    total+=len(chunk)
                    if total>item['bytes']:raise ValueError('Rlog is larger than finalized catalog')
                    dst.write(chunk)
                    # Bound USB/network and flash pressure independently of inference.
                    wait=total/(2*1024**2)-(time.monotonic()-started)
                    if wait>0:time.sleep(min(wait,.5))
            if total!=item['bytes'] or sha256(pending)!=item['sha256']:raise ValueError('Original rlog SHA256 mismatch')
            if target.exists():raise FileExistsError('Conflicting cached rlog preserved')
            pending.replace(target)
        logs.append((item,target))
    bundle(event,logs,out)
    return {'state':'complete','bundle':str(out),'segments':[x['segment'] for x in wanted]}


def scan(spool, endpoint):
    from .storage_policy import WRITE_HEADROOM, maintain
    maintain(spool,WRITE_HEADROOM,max_records=1)
    return _scan_locked(spool,endpoint)


def _scan_locked(spool, endpoint):
    spool=Path(spool);results=[]
    for event in sorted(spool.glob('*.zip')):
        try:
            deletion=spool/'record-deletions'/(sha256(event)+'.json')
            if deletion.is_file():
                results.append({'event':event.name,'state':'retired','reason':'사용자가 요청한 기록 정리 중입니다.'})
                continue
            record=spool/'usb-retirements'/(sha256(event)+'.json')
            retired=json.loads(record.read_text()) if record.is_file() else {}
            if retired.get('usb_verified') is True and retired.get('event_sha256')==sha256(event):
                result={'state':'usb_archived','reason':'검증된 USB 복사본이 있어 젯슨 자료 정리 중입니다.'}
            else:
                # A slow network copy leases only this immutable event, so FIFO
                # can reclaim other completed recordings without dropping frames.
                with event_lock(spool,sha256(event)) as locked:
                    if not locked:
                        results.append({'event':event.name,'state':'waiting','reason':'기록 정리 작업 후 다시 시도합니다.'})
                        continue
                    with event.open('rb'):
                        result=capture(event,spool,endpoint)
        except Exception as exc:result={'state':'waiting','reason':str(exc)[:250]}
        results.append({'event':event.name,**result})
    write_json(spool/'rlog-status.json',{'checked_utc_s':time.time(),'events':results})
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--spool',type=Path,required=True);p.add_argument('--endpoint',default='http://192.168.60.1:7000');p.add_argument('--once',action='store_true')
    a=p.parse_args();a.spool.mkdir(parents=True,exist_ok=True)
    while True:
        scan(a.spool,a.endpoint)
        if a.once:break
        time.sleep(30)
