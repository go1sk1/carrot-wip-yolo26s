"""Delete local candidates only after the complete USB pair is durable/verified.

USB verification holds only the event lease. Durable per-event records allow an
interrupted deletion to resume. Original comma logs and USB files are untouched.
"""
import json
import os
import re
from pathlib import Path
import shutil
import stat
import subprocess
import time
import zipfile

from .core import sha256, io_checkpoint
from .usb_activity import BackupPaused
from .learning_events import read_event
from .rlog_capture import read_bundle
from .spool_lock import event_lock, source_lock, spool_lock


def identity(path, root):
    path=Path(path).absolute();root=Path(root).absolute()
    if root not in path.parents:raise ValueError('Outside candidate storage')
    for p in [path,*path.parents]:
        if p.is_symlink():raise ValueError('Symlink retained: '+str(p))
    s=path.stat()
    if not stat.S_ISREG(s.st_mode) or s.st_nlink!=1:raise ValueError('Non-regular or shared file retained')
    return {'path':path.relative_to(root).as_posix(),'inode':s.st_ino,'device':s.st_dev,
            'bytes':s.st_size,'mtime_ns':s.st_mtime_ns,'links':s.st_nlink,'sha256':sha256(path)}


def save(path, record):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_symlink() or path.parent.is_symlink():raise ValueError('Unsafe retirement record')
    tmp=path.with_name(path.name+f'.{time.time_ns()}.pending')
    with tmp.open('x',encoding='utf-8') as f:
        json.dump(record,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
    tmp.replace(path)
    if os.name!='nt':
        fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)


def sync_usb(mount):
    # Flush the filesystem's data and directory entries before retiring sources.
    if os.name!='nt':subprocess.run(['sync','-f',str(mount)],check=True,timeout=60)


def usb_pair(mount, event_hash, logs_hash):
    event=Path(mount)/f'sidevision-event-{event_hash}.zip'
    logs=Path(mount)/f'sidevision-rlogs-{logs_hash}.zip'
    for path,digest in ((event,event_hash),(logs,logs_hash)):
        if path.is_symlink() or not path.is_file() or sha256(path)!=digest:
            raise ValueError('USB pair is missing or changed; local files retained')
        with path.open('r+b') as f:os.fsync(f.fileno())
    metadata,_,_=read_event(event);bundle=read_bundle(logs)
    if bundle['event_sha256']!=event_hash or bundle['route_id']!=metadata['route_id']:
        raise ValueError('USB event and rlog do not match')
    expected={f"{metadata['route_id']}--{i}" for i in metadata.get('source_segments',[])}
    present={Path(name).parts[1] for name in bundle['files']}
    if not expected or not expected.issubset(present):raise ValueError('USB rlog coverage is incomplete')
    sync_usb(mount)
    return bundle


def needed_cache(spool, segment, retiring_event, *, duplicate_only=False):
    route,number=segment.rsplit('--',1);number=int(number)
    skipped_retiring=False
    for event in Path(spool).glob('*.zip'):
        if event.is_symlink():return True
        try:
            from .rlog_capture import event_manifest
            # Most archives are unrelated. Read the tiny manifest first,
            # then hash only a potential owner of this exact log segment.
            meta=event_manifest(event)
            neighbors=0 if meta.get('recording_mode')=='continuous' else 1
            if meta.get('route_id')!=route or not any(abs(number-i)<=neighbors for i in meta.get('source_segments',[])):
                continue
            if not skipped_retiring and sha256(event)==retiring_event:
                skipped_retiring=True
                continue
            return True
        except zipfile.BadZipFile:
            # Only the expendable download cache can have two independently
            # verified replacements. Never relax shared archive retention.
            if not duplicate_only:return True
        except BackupPaused:raise
        except Exception:return True  # Unknown input cannot authorize cache deletion.
    return False


def resume(record, record_path, spool, mount):
    with event_lock(spool,record['event_sha256'],exclusive=True) as locked:
        if not locked:raise RuntimeError('원본 로그 복사 중인 기록을 보존합니다.')
        return _resume_leased(record,record_path,spool,mount)


def _resume_leased(record, record_path, spool, mount):
    if record.get('schema') not in ('sidevision-usb-retirement-v1','sidevision-usb-retirement-v2') or record.get('usb_verified') is not True:
        raise ValueError('Invalid retirement record')
    if record['schema']=='sidevision-usb-retirement-v2':
        continuous_pair(mount,record['event_sha256'],record['logs_sha256s'])
    else:usb_pair(mount,record['event_sha256'],record['logs_sha256'])
    # Never hold the archive lock while reading or flushing the USB volume.
    # Serialize just local changes and reference checks with FIFO/manual deletion.
    io_checkpoint(fresh=True)
    with spool_lock(spool,exclusive=True) as locked:
        if not locked:raise RuntimeError('다른 기록 정리 작업이 끝나면 다시 확인합니다.')
        return _retire_local(record,record_path,spool)


def _retire_local(record,record_path,spool):
    deleted=0;released=0;deferred=[]
    for item in record['files']:
        relative=Path(item['path'])
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Invalid retirement path')
        path=Path(spool)/relative
        if path.is_symlink() or path.exists() and identity(path,spool)!=item:
            raise ValueError('Local source changed; retained')
    for item in record['files']:
        relative=Path(item['path'])
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Invalid retirement path')
        path=Path(spool)/relative
        if path.is_symlink():raise ValueError('Changed source is a symlink')
        if not path.exists():continue
        if relative.parts[0]=='rlog-cache' and needed_cache(spool,relative.parts[1],record['event_sha256']):
            deferred.append(item['path']);continue
        if record['schema']=='sidevision-usb-retirement-v2' and relative.parts[0]=='rlogs' and needed_cache(spool,relative.stem,record['event_sha256']):
            deferred.append(item['path']);continue
        if identity(path,spool)!=item:raise ValueError('Local source changed; retained')
        if os.name!='nt':
            used=subprocess.run(['fuser',str(path)],capture_output=True,text=True,timeout=10)
            if used.returncode!=1 or used.stdout.strip() or used.stderr.strip():
                raise RuntimeError('Local file is in use or usage check failed; retained')
        io_checkpoint()
        path.unlink();deleted+=1;released+=item['bytes']
        record.setdefault('deleted',[]).append(item['path'])
        record['deleted_bytes']=record.get('deleted_bytes',0)+item['bytes']
        save(record_path,record)
    record.update(state='cache_deferred' if deferred else 'complete',deferred_cache=deferred,
                  after_free_bytes=shutil.disk_usage(spool).free,checked_utc_s=time.time())
    save(record_path,record)
    return deleted,released


def continuous_pair(mount,event_hash,logs_hashes):
    if not 1<=len(logs_hashes)<=3 or any(not re.fullmatch('[a-f0-9]{64}',d) for d in [event_hash,*logs_hashes]):
        raise ValueError('Invalid continuous USB identity')
    event=Path(mount)/f'sidevision-event-{event_hash}.zip'
    paths=[event,*[Path(mount)/f'sidevision-rlogs-{d}.zip' for d in logs_hashes]]
    for path,digest in zip(paths,[event_hash,*logs_hashes]):
        if path.is_symlink() or not path.is_file() or sha256(path)!=digest:raise ValueError('USB copy missing or changed')
        with path.open('r+b') as f:os.fsync(f.fileno())
    meta,_,_=read_event(event);bundles=[read_bundle(p) for p in paths[1:]]
    expected={f"{meta['route_id']}--{i}" for i in meta.get('source_segments',[])}
    present={Path(n).parts[1] for b in bundles for n in b['files']}
    if not expected or not expected.issubset(present) or any(b['route_id']!=meta['route_id'] for b in bundles):
        raise ValueError('Continuous USB rlog coverage is incomplete')
    sync_usb(mount)
    return meta,bundles


def _retire_continuous_leased(event,spool,mount,record_path,event_hash):
    from .rlog_capture import event_manifest
    meta=event_manifest(event)
    logs=[Path(spool)/'rlogs'/f"{meta['route_id']}--{i}.zip" for i in meta.get('source_segments',[])]
    if not logs or any(not p.is_file() for p in logs):raise ValueError('원본 rlog 구간의 USB 복사를 기다립니다.')
    hashes=[sha256(p) for p in logs];_,bundles=continuous_pair(mount,event_hash,hashes)
    files=[]
    for bundle in bundles:
        for n,info in bundle['files'].items():
            parts=Path(n).parts;raw=Path(spool)/'rlog-cache'/parts[1]/parts[2]
            if raw.exists():
                item=identity(raw,spool)
                if item['sha256']!=info['sha256']:raise ValueError('Cached log changed')
                files.append(item)
    files.extend(identity(p,spool) for p in logs);files.append(identity(event,spool))
    record=dict(schema='sidevision-usb-retirement-v2',usb_verified=True,state='retiring',event_sha256=event_hash,
                logs_sha256s=hashes,usb_root=str(mount),files=files,deleted=[],deleted_bytes=0,created_utc_s=time.time())
    save(record_path,record)
    return _resume_leased(record,record_path,spool,mount)


def _trim_one_cache(spool, mount, archive, policy):
    """Reclaim one redundant download, keeping both complete ZIP copies."""
    from .storage_policy import configuration, file_unused
    segment = archive.stem
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,96}--[0-9]{1,6}',segment):return 0
    if archive.is_symlink() or archive.parent.is_symlink():return 0
    bundle = read_bundle(archive)
    if len(bundle['files']) != 1 or bundle['route_id'] != segment.rsplit('--',1)[0]:return 0
    name, info = next(iter(bundle['files'].items()))
    if Path(name).parts[:2] != ('logs',segment):return 0
    raw = spool/'rlog-cache'/segment/Path(name).name
    if not raw.is_file():return 0
    event = bundle['event_sha256']
    journal = spool/'record-deletions'/(event+'.json')
    if (journal.parent.is_symlink() or journal.is_symlink() or not journal.is_file()
            or journal.stat().st_size>65536):return 0
    entry = json.loads(journal.read_text())
    filename = entry['event_name']
    if (entry.get('schema')!='sidevision-record-deletion-v1' or entry.get('state')!='complete'
            or entry.get('reason')!='low_space_oldest_first' or entry.get('event_sha256')!=event
            or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}\.zip',filename)
            or filename not in entry['deleted'] or (spool/filename).exists()):return 0
    cached = identity(raw,spool)
    if cached['sha256']!=info['sha256'] or cached['bytes']!=info['bytes']:return 0
    local = identity(archive,spool)
    target = Path(mount)/('sidevision-rlogs-'+local['sha256']+'.zip')
    if target.is_symlink() or not target.is_file():return 0
    # Flush the directory entry, then read back the USB bytes without a
    # polling cache. The lease protects the paired ZIP throughout this check.
    sync_usb(mount)
    if sha256(target)!=local['sha256']:return 0
    io_checkpoint(fresh=True)
    with spool_lock(spool,exclusive=True) as locked:
        if (not locked or configuration(spool)!=policy or (spool/filename).exists()
                or needed_cache(spool,segment,None,duplicate_only=True)
                or identity(archive,spool)!=local or identity(raw,spool)!=cached
                or not file_unused(raw)):return 0
        io_checkpoint()
        raw.unlink()
        return cached['bytes']


def trim_duplicate_cache(spool, mount):
    """Only after USB export, under the owner's two existing cleanup options."""
    from .storage_policy import configuration, CLEANUP_MARGIN
    policy = configuration(spool)
    # Build room for the next drive while parked, before the recorder stalls.
    threshold = policy['reserve_mb']*1024**2 + 1024**3 - CLEANUP_MARGIN
    if (not policy['delete_after_usb'] or not policy['delete_oldest']
            or shutil.disk_usage(spool).free >= threshold):return 0, 0
    count = released = 0
    for archive in sorted((spool/'rlogs').glob('*.zip')):
        io_checkpoint()
        if shutil.disk_usage(spool).free >= threshold + CLEANUP_MARGIN:break
        with source_lock(spool,archive,exclusive=True) as locked:
            if not locked:continue
            try:
                size = _trim_one_cache(spool,mount,archive,policy)
            except (FileNotFoundError,zipfile.BadZipFile,ValueError,KeyError,TypeError,AttributeError):
                continue  # Missing or inconclusive evidence cannot authorize removal.
            if size:
                count+=1
                released+=size
    return count, released


def retire_verified(spool, mount):
    from .storage_policy import configuration
    spool=Path(spool);records=spool/'usb-retirements'
    deleted=0;released=0;waiting=[]
    if not configuration(spool)['delete_after_usb']:
        return dict(deleted_local_files=0,deleted_local_bytes=0,retained=[],
                    duplicate_cache_files=0,duplicate_cache_bytes=0)
    # Retry incomplete transactions first; the USB pair is rechecked each time.
    for record_path in sorted(records.glob('*.json')):
        io_checkpoint()
        if not configuration(spool)['delete_after_usb']:break
        try:
            record=json.loads(record_path.read_text())
            if record.get('state')=='complete':continue
            n,b=resume(record,record_path,spool,mount);deleted+=n;released+=b
        except BackupPaused:raise
        except Exception as e:waiting.append({'record':record_path.name,'reason':str(e)[:200]})
    for event in sorted(spool.glob('*.zip')):
        io_checkpoint()
        try:
            from .rlog_capture import event_manifest
            continuous=event_manifest(event).get('recording_mode')=='continuous'
            if not configuration(spool)['delete_after_usb']:break
            event_hash=sha256(event);record_path=records/(event_hash+'.json')
            if record_path.exists():continue
            with event_lock(spool,event_hash,exclusive=True) as locked:
                if not locked:raise RuntimeError('복사 중인 기록은 보존합니다.')
                if not event.is_file() or sha256(event)!=event_hash:continue
                if continuous:
                    n,b=_retire_continuous_leased(event,spool,mount,record_path,event_hash);deleted+=n;released+=b
                    continue
                logs=spool/'rlogs'/(event_hash+'.zip')
                if not logs.is_file():
                    waiting.append({'event':event.name,'reason':'원본 rlog 복사가 완료될 때까지 젯슨에 보관합니다.'});continue
                logs_hash=sha256(logs);metadata=usb_pair(mount,event_hash,logs_hash)
                cache=[]
                for name,info in metadata['files'].items():
                    parts=Path(name).parts;path=spool/'rlog-cache'/parts[1]/parts[2]
                    if path.exists():
                        item=identity(path,spool)
                        if item['sha256']!=info['sha256']:raise ValueError('Cached original log changed')
                        cache.append(item)
                # Event is removed last. The durable record prevents its rlog worker
                # from reconstructing an archive after an interrupted retirement.
                record={'schema':'sidevision-usb-retirement-v1','usb_verified':True,'state':'retiring',
                        'event_sha256':event_hash,'logs_sha256':logs_hash,'usb_root':str(mount),
                        'before_free_bytes':shutil.disk_usage(spool).free,'files':cache+[identity(logs,spool),identity(event,spool)],
                        'deleted':[],'deleted_bytes':0,'created_utc_s':time.time()}
                save(record_path,record)
                n,b=_resume_leased(record,record_path,spool,mount);deleted+=n;released+=b
        except BackupPaused:raise
        except Exception as e:waiting.append({'event':event.name,'reason':str(e)[:200]})
    cache_files,cache_bytes=trim_duplicate_cache(spool,mount)
    deleted+=cache_files;released+=cache_bytes
    if deleted:
        from .storage_policy import update_notice
        update_notice(spool,'usb_verified',released,deleted)
    return {'deleted_local_files':deleted,'deleted_local_bytes':released,'retained':waiting,
            'duplicate_cache_files':cache_files,'duplicate_cache_bytes':cache_bytes}
