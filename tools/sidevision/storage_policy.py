"""Explicit owner policy for closed recording archives, never models or settings."""
import json
import re
import shutil
import time
import zipfile
from pathlib import Path

from .rlog_capture import event_manifest, read_bundle
from .spool_lock import event_lock, spool_lock
from .usb_retention import identity, needed_cache, save


def configuration(spool):
    path=Path(spool).parent/'sessions/recording-storage.json'
    default=dict(schema=1,delete_after_usb=False,delete_oldest=False,reserve_mb=4096)
    try:
        if path.is_symlink() or path.stat().st_size>4096:return default
        value=json.loads(path.read_text())
        if (value.get('schema')!=1 or any(type(value.get(k)) is not bool for k in ('delete_after_usb','delete_oldest'))
                or type(value.get('reserve_mb')) is not int or not 1024<=value['reserve_mb']<=16384):return default
        return {k:value[k] for k in default}
    except (OSError,ValueError,TypeError):return default


def file_unused(path):
    import os
    if os.name=='nt':return True
    import subprocess
    result=subprocess.run(['fuser',str(path)],check=False,capture_output=True,text=True,timeout=5)
    return result.returncode==1 and not result.stdout.strip() and not result.stderr.strip()


def checked_event(spool,name):
    if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}\.zip',name):
        raise ValueError('잘못된 주행 기록 이름입니다.')
    path=Path(spool)/name
    item=identity(path,spool)
    event_manifest(path)
    return path,item


def resume_deletion(spool,path,record):
    if record.get('schema')!='sidevision-record-deletion-v1':raise ValueError('Invalid deletion journal')
    released=0;deleted=0
    for item in record['files']:
        relative=Path(item['path'])
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Invalid deletion path')
        target=Path(spool)/relative
        if not target.exists():continue
        if identity(target,spool)!=item:raise ValueError('기록이 변경돼 보존했습니다.')
        if not file_unused(target):raise ValueError('기록을 사용 중입니다. 잠시 후 다시 시도하세요.')
    for item in record['files']:
        target=Path(spool)/item['path']
        if not target.exists():continue
        if identity(target,spool)!=item or not file_unused(target):raise ValueError('Changed or busy recording retained')
        target.unlink();deleted+=1;released+=item['bytes']
        record.setdefault('deleted',[]).append(item['path']);record['released_bytes']=record.get('released_bytes',0)+item['bytes']
        save(path,record)
    record.update(state='complete',completed_utc_s=time.time());save(path,record)
    return dict(deleted_files=deleted,released_bytes=released,deleted_name=record['event_name'])


def _delete_locked(spool,name,expected=None,reason='manual'):
    _,item=checked_event(spool,name)
    with event_lock(spool,item['sha256'],exclusive=True) as locked:
        if not locked:raise ValueError('원본 로그를 복사 중입니다. 잠시 후 다시 시도하세요.')
        return _delete_event_leased(spool,name,expected,reason)


def _delete_event_leased(spool,name,expected=None,reason='manual'):
    spool=Path(spool);event,event_id=checked_event(spool,name);digest=event_id['sha256'];meta=event_manifest(event)
    if expected is not None and expected!=digest:raise ValueError('선택한 기록이 변경됐습니다. 다시 선택해 주세요.')
    files=[]
    continuous=meta.get('recording_mode')=='continuous'
    logs=[spool/'rlogs'/(f"{meta['route_id']}--{i}.zip") for i in meta.get('source_segments',[])] if continuous else [spool/'rlogs'/(digest+'.zip')]
    for logs_path in logs:
        if not logs_path.exists():continue
        bundle=read_bundle(logs_path)
        if bundle['route_id']!=meta.get('route_id') or not continuous and bundle['event_sha256']!=digest:
            raise ValueError('Linked rlog identity changed')
        if continuous and any(needed_cache(spool,Path(n).parts[1],digest) for n in bundle['files']):continue
        for n,info in bundle['files'].items():
            segment=Path(n).parts[1]
            raw=spool/'rlog-cache'/segment/Path(n).parts[2]
            if raw.exists() and not needed_cache(spool,segment,digest):
                item=identity(raw,spool)
                if item['sha256']!=info['sha256']:raise ValueError('Original log cache changed')
                files.append(item)
        files.append(identity(logs_path,spool))
    # The immutable candidate is last; interrupted work has a durable tombstone.
    files.append(event_id)
    for item in files:
        if not file_unused(spool/item['path']):raise ValueError('기록을 사용 중입니다. 잠시 후 다시 시도하세요.')
    record=dict(schema='sidevision-record-deletion-v1',state='deleting',event_name=name,event_sha256=digest,
                reason=reason,created_utc_s=time.time(),files=files,deleted=[],released_bytes=0)
    path=spool/'record-deletions'/(digest+'.json')
    save(path,record)
    return resume_deletion(spool,path,record)


def delete_event(spool,name,expected):
    if not isinstance(expected,str) or not re.fullmatch('[a-f0-9]{64}',expected):raise ValueError('기록 검증값이 필요합니다.')
    with spool_lock(spool,exclusive=True) as locked:
        if not locked:raise ValueError('기록 복사 작업 중입니다. 잠시 후 다시 시도하세요.')
        result=_delete_locked(spool,name,expected,'manual')
    update_notice(spool,'manual',result['released_bytes'],1)
    return result


def update_notice(spool,reason,released,count):
    path=Path(spool)/'storage-notice.json'
    save(path,dict(schema=1,reason=reason,released_bytes=released,deleted_records=count,utc_s=time.time()))


def closed_journals(spool):
    sessions=Path(spool).parent/'sessions'
    return sorted(p for p in sessions.glob('*/track-events.*.jsonl')
                  if re.fullmatch(r'\d{8}T\d{6}-[a-f0-9]{8,64}',p.parent.name)
                  and re.fullmatch(r'track-events\.\d{16,22}\.jsonl',p.name) and not p.parent.is_symlink())


def delete_journal(spool,path,expected=None):
    path=Path(path)
    if path not in closed_journals(spool):raise ValueError('Only closed controller journals can retire')
    item=identity(path,Path(spool).parent)
    if expected is not None and item['sha256']!=expected:raise ValueError('Journal changed')
    if not file_unused(path):raise ValueError('Journal is in use')
    if identity(path,Path(spool).parent)!=item:raise ValueError('Journal changed')
    path.unlink()
    return dict(deleted_files=1,released_bytes=item['bytes'])


def maintain(spool,needed=0):
    spool=Path(spool);policy=configuration(spool);reserve=policy['reserve_mb']*1024**2
    free=shutil.disk_usage(spool).free;deleted=0;released=0;waiting=[]
    if not policy['delete_oldest'] or free-needed>=reserve:return status(spool)
    update_notice(spool,'low_space',0,0)
    with spool_lock(spool,exclusive=True) as locked:
        if not locked:return status(spool,waiting='기록 복사 작업이 끝나면 오래된 기록을 정리합니다.')
        for pending in sorted((spool/'record-deletions').glob('*.json')):
            try:
                record=json.loads(pending.read_text())
                if record.get('state')!='complete':
                    result=resume_deletion(spool,pending,record);released+=result['released_bytes'];deleted+=1
            except (OSError,ValueError) as error:waiting.append(str(error)[:180])
        # Names start with immutable UTC capture time; creation order is stable after copies.
        units=sorted([*spool.glob('*.zip'),*closed_journals(spool)],key=lambda p:(p.stat().st_mtime_ns,p.name))
        for event in units:
            if shutil.disk_usage(spool).free-needed>=reserve+128*1024**2:break
            try:
                result=(_delete_locked(spool,event.name,reason='low_space_oldest_first') if event.suffix=='.zip'
                        else delete_journal(spool,event))
                released+=result['released_bytes'];deleted+=1
            except (zipfile.BadZipFile,KeyError,TypeError,AttributeError):
                # An unrelated or interrupted archive cannot authorize
                # deletion, and must not block every subsequent candidate.
                waiting.append('검증할 수 없는 기록은 보존했습니다.')
            except (OSError,ValueError,RuntimeError) as error:waiting.append(str(error)[:180])
    update_notice(spool,'low_space_cleanup' if deleted else 'low_space_blocked',released,deleted)
    return status(spool,waiting=waiting[0] if waiting else '')


def status(spool,waiting=''):
    spool=Path(spool);policy=configuration(spool);disk=shutil.disk_usage(spool);notice=None
    try:
        path=spool/'storage-notice.json'
        if not path.is_symlink() and path.stat().st_size<=65536:notice=json.loads(path.read_text())
    except (OSError,ValueError):pass
    return dict(schema='sidevision-recording-storage-v1',policy=policy,free_bytes=disk.free,total_bytes=disk.total,
                low_space=disk.free<policy['reserve_mb']*1024**2,notice=notice,waiting=waiting)
