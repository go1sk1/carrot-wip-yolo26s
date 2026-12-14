"""Copy review packages and bounded diagnostics; preserve unrelated USB files."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import time
import zipfile
import zlib

from .core import immutable_digest as sha256, io_checkpoint
from .usb_activity import BackupPaused, backup_window
from .learning_events import write_json
from .rlog_capture import copying_packages, event_manifest, validate_package
from .spool_lock import source_lock, transfer_lock
from .diagnostics import export_snapshot

DIAGNOSTIC_INTERVAL = 300
_diagnostic_exports={}


class _CheckedSource:
    def __init__(self, stream):
        self.stream = stream

    def read(self, size):
        io_checkpoint(active=True)
        return self.stream.read(size)


def _publish_copy(source, temp, target, digest):
    # Only discard this attempt's own exclusive temporary file on a pause.
    # Existing partial files and the original always remain untouched.
    created = None
    try:
        io_checkpoint(active=True)
        with source.open('rb') as src, temp.open('xb') as dst:
            created = os.fstat(dst.fileno())
            shutil.copyfileobj(_CheckedSource(src), dst, 1024*1024)
            dst.flush()
            os.fsync(dst.fileno())
        if sha256(temp) != digest:
            raise ValueError('USB 복사 후 SHA256 불일치')
        io_checkpoint(fresh=True)
        if target.exists() or target.is_symlink():
            raise ValueError('USB 대상이 바뀌어 기존 파일을 보존합니다.')
        temp.rename(target)
    except BackupPaused:
        if created is not None and not temp.is_symlink() and temp.is_file():
            current = temp.stat()
            if current.st_nlink == 1 and os.path.samestat(current, created):
                temp.unlink()
        raise


def checked_mount(volume):
    """Mount removable data under writable /run on protected Carrot systems."""
    device=Path(volume['device'])
    if getattr(os,'geteuid',lambda:-1)()!=0:
        subprocess.run(['udisksctl','mount','--block-device',str(device),'--options','nosuid,nodev,noexec'],
                       check=True,capture_output=True,text=True,timeout=20)
    else:
        info=device.lstat()
        if not stat.S_ISBLK(info.st_mode):raise ValueError('USB source is not a block device')
        # Recheck the UUID before using the device name, which hotplug can reuse.
        uuid=subprocess.run(['blkid','-s','UUID','-o','value',str(device)],check=True,capture_output=True,text=True,timeout=5).stdout.strip()
        if uuid!=volume['uuid']:raise ValueError('USB device identity changed')
        base=Path('/run/sidevision-usb')
        base.mkdir(mode=0o700,exist_ok=True)
        for p in (base,*base.parents):
            s=p.lstat()
            if stat.S_ISLNK(s.st_mode) or not stat.S_ISDIR(s.st_mode) or s.st_uid!=0:
                raise ValueError('Unsafe USB mount parent')
        if base.stat().st_mode & 0o077:raise ValueError('Unsafe USB mount permissions')
        target=base/uuid
        target.mkdir(mode=0o700,exist_ok=True)
        s=target.lstat()
        if not stat.S_ISDIR(s.st_mode) or s.st_uid!=0 or s.st_mode & 0o077:
            raise ValueError('Unsafe USB mount directory')
        if target.is_mount() or any(target.iterdir()):raise ValueError('USB mount directory already occupied')
        if device.lstat().st_rdev!=info.st_rdev:raise ValueError('USB device changed before mount')
        subprocess.run(['mount','-o','rw,nosuid,nodev,noexec',str(device),str(target)],
                       check=True,capture_output=True,text=True,timeout=20)
    check=subprocess.run(['findmnt','-J','-S',str(device),'-o','TARGET,SOURCE,FSTYPE,OPTIONS'],
                         check=True,capture_output=True,text=True,timeout=5)
    filesystems=json.loads(check.stdout).get('filesystems',[])
    if not filesystems:raise OSError('USB mount could not be verified')
    for fs in filesystems:
        if fs.get('fstype') and fs['fstype'] not in ('vfat','exfat','ext4','ntfs','ntfs3','fuseblk'):
            raise ValueError('Unexpected mounted USB filesystem')
        if 'ro' in fs.get('options','').split(','):raise OSError('USB mounted read-only')
    return [fs['target'] for fs in filesystems]


def usb_volumes(tree):
    """Only filesystems below a USB transport disk, never a system mount."""
    found=[]
    def walk(node, usb=False, system=False):
        usb=usb or node.get('tran')=='usb'
        mounts=node.get('mountpoints') or []
        system=system or any(m in ('/','/boot','/boot/efi','/run/carrot-data') for m in mounts)
        children=node.get('children',[])
        if usb and not system and node.get('type') in ('part','disk') and not children and node.get('fstype') in ('vfat','exfat','ext4','ntfs','ntfs3') and not node.get('ro'):
            name=node.get('path','');uid=node.get('uuid','') or ''
            if re.fullmatch(r'/dev/[a-zA-Z0-9]+',name) and re.fullmatch(r'[a-zA-Z0-9-]{4,80}',uid):
                found.append({'device':name,'uuid':uid,'filesystem':node['fstype'],
                              'mounts':[m for m in mounts if m]})
        for child in children:walk(child,usb,system)
    # A root filesystem anywhere on a disk excludes the whole disk.
    def has_system(n):
        return any(m in ('/','/boot','/boot/efi','/run/carrot-data') for m in (n.get('mountpoints') or [])) or any(has_system(c) for c in n.get('children',[]))
    for disk in tree.get('blockdevices',[]):walk(disk,False,has_system(disk))
    return found


def safe_directory(root, parts):
    root=Path(root)
    if root.is_symlink() or not root.is_dir():raise ValueError('USB mount is not a regular directory')
    current=root
    for part in parts:
        current=current/part
        if current.is_symlink():raise ValueError('USB destination contains a symlink')
        current.mkdir(exist_ok=True)
    return current


def export_to(spool, mount, device_id='jetson'):
    with transfer_lock(spool,exclusive=True) as locked:
        if not locked:return {'copied':0,'destination':str(mount),'state':'waiting','reason':'로그 또는 Drive 작업이 끝나면 다시 시도합니다.'}
        return _export_locked(spool,mount,device_id)


def _export_locked(spool, mount, device_id='jetson'):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',device_id):raise ValueError('Invalid device label')
    destination=safe_directory(mount,[])
    completed=0
    invalid = []

    def inspect(path, reader=event_manifest):
        # Isolate format errors only. I/O, mount, destination and sync failures
        # still abort the volume. Never move or delete a failed source.
        try:
            meta = reader(path)
            if meta.get('recording_mode') == 'continuous':
                segments = meta.get('source_segments', [])
                if not isinstance(segments, list) or any(type(i) is not int for i in segments):
                    raise ValueError('Invalid continuous segments')
            return meta
        except (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, EOFError,
                ValueError, KeyError, AttributeError, TypeError, IndexError,
                OverflowError, RuntimeError) as error:
            invalid.append({'path':path.relative_to(spool).as_posix(),
                            'error':type(error).__name__})
            return None

    with copying_packages(spool, inspect_event=inspect) as sources:
        for source in sources:
            io_checkpoint()
            digest=sha256(source)
            kind='rlogs' if source.parent.name=='rlogs' else 'event'
            # User requested the volume root, without a Sidevision subdirectory.
            target=destination/(f'sidevision-{kind}-{digest}.zip')
            if target.is_symlink():raise ValueError('USB target is a symlink')
            if target.exists():
                if sha256(target)==digest:continue
                raise ValueError('USB에 같은 이름의 손상된 파일이 있습니다. 기존 파일은 보존합니다.')
            package=inspect(source, validate_package)
            if package is None:continue
            # Every supported package is <=512 MiB; explicitly guard FAT32's limit.
            if source.stat().st_size >= 4*1024**3:raise ValueError('FAT32 single-file limit exceeded')
            if shutil.disk_usage(destination).free < source.stat().st_size+64*1024**2:
                raise OSError('USB 여유 공간이 부족합니다.')
            temporary=target.with_suffix('.copying')
            # Interrupted copies stay on USB for inspection. Use a unique retry path.
            if temporary.exists() or temporary.is_symlink():temporary=destination/(target.stem+f'.{time.time_ns()}.copying')
            _publish_copy(source, temporary, target, digest)
            # Exclusive creation never follows a USB-supplied symlink or overwrites
            # another user's file (this service may mount storage as root).
            receipt=target.with_suffix('.verified.json')
            if not receipt.exists() and not receipt.is_symlink():
                with receipt.open('x',encoding='utf-8') as out:
                    json.dump({'source_sha256':digest,'bytes':target.stat().st_size,
                        'copied_utc_s':time.time(),'schema':package['schema'],
                        'log_kind':package.get('log_kind','received candidate frames')},out)
                    out.flush();os.fsync(out.fileno())
            completed+=1
    from .usb_retention import retire_verified
    retirement=retire_verified(spool,destination)
    from .storage_policy import closed_journals, configuration, delete_journal_leased
    journal_files=journal_bytes=0
    for source in closed_journals(spool):
        # Keep the same lease through verification and optional local removal.
        io_checkpoint()
        with source_lock(spool,source,exclusive=True) as locked:
            if not locked or not source.is_file():continue
            if source.is_symlink():raise ValueError('Linked control journal refused')
            digest=sha256(source);target=destination/f'sidevision-control-{digest}.jsonl'
            if source.is_symlink() or target.is_symlink():raise ValueError('Linked control journal refused')
            if not target.exists():
                if shutil.disk_usage(destination).free<source.stat().st_size+64*1024**2:raise OSError('USB 여유 공간이 부족합니다.')
                temp=destination/(target.name+f'.{time.time_ns()}.copying')
                _publish_copy(source, temp, target, digest)
                completed+=1
            if sha256(target)!=digest:raise ValueError('USB control journal changed; local retained')
            if configuration(spool)['delete_after_usb']:
                from .usb_retention import sync_usb
                sync_usb(destination)
                io_checkpoint(fresh=True)
                result=delete_journal_leased(spool,source,digest);journal_files+=1;journal_bytes+=result['released_bytes']
    retirement['deleted_local_files']=retirement.get('deleted_local_files',0)+journal_files
    retirement['deleted_local_bytes']=retirement.get('deleted_local_bytes',0)+journal_bytes
    result = {'copied':completed, 'destination':str(destination), **retirement,
              'invalid_packages':len(invalid), 'invalid_examples':invalid[:32]}
    if invalid:
        result.update(state='partial', reason=f'검증할 수 없는 원본 {len(invalid)}개를 보존하고 나머지 파일을 처리했습니다.')
    return result


def scan(spool, device_id, auto_mount=False):
    # Without NAME or --tree, lsblk JSON is flat: a partition has TRAN=null
    # and loses its USB parent, so an inserted FAT32 stick is silently skipped.
    raw=subprocess.run(['lsblk','-J','-p','--tree','-o','NAME,PATH,TYPE,TRAN,FSTYPE,UUID,RO,MOUNTPOINTS'],check=True,capture_output=True,text=True,timeout=10)
    results=[]
    volumes=usb_volumes(json.loads(raw.stdout))
    for key in list(_diagnostic_exports):
        if key not in {v['uuid'] for v in volumes}:del _diagnostic_exports[key]
    for volume in volumes:
        try:
            with backup_window(spool):
                mounts=volume['mounts']
                if not mounts and auto_mount:
                    mounts=checked_mount(volume)
                if not mounts:raise OSError('USB가 마운트되지 않았습니다.')
                cached=_diagnostic_exports.get(volume['uuid'])
                if cached and time.monotonic()-cached[0]<DIAGNOSTIC_INTERVAL:diagnostic=cached[1]
                else:
                    try:
                        machine=Path('/etc/machine-id').read_bytes()
                        import hashlib
                        diagnostic=export_snapshot(Path(spool).parent/'diagnostics',mounts[0],hashlib.sha256(machine).hexdigest()[:12])
                        _diagnostic_exports[volume['uuid']]=(time.monotonic(),diagnostic)
                    except BackupPaused:raise
                    except Exception as error:diagnostic={'state':'waiting','reason':str(error)[:250]}
                io_checkpoint()
                result=export_to(spool,mounts[0],device_id)
                results.append({'uuid':volume['uuid'],'state':'complete','diagnostics':diagnostic,**result})
        except BackupPaused as pause:
            results.append({'uuid':volume['uuid'],'state':'waiting_vehicle','reason':str(pause)})
        except Exception as e:
            detail=(e.stderr or e.stdout or str(e)) if isinstance(e,subprocess.CalledProcessError) else str(e)
            results.append({'uuid':volume['uuid'],'state':'waiting','reason':str(detail).strip()[:300]})
    write_json(Path(spool)/'usb-status.json',{'checked_utc_s':time.time(),'volumes':results,'state':'waiting_for_usb' if not results else 'checked'})
    return results


def manual_pass(spool, device_id, auto_mount):
    from .usb_activity import stationary
    if not stationary():
        return {'state':'park_required'}
    # Each explicit request should include the latest diagnostics, even if
    # the previous manual transfer was less than five minutes ago.
    _diagnostic_exports.clear()
    try:
        results = scan(spool, device_id, auto_mount)
    except Exception as error:
        write_json(spool/'usb-status.json',{'state':'waiting','reason':str(error)[:300]})
        return {'state':'failed'}
    if not results:
        return {'state':'no_usb'}
    copied = sum(row.get('copied', 0) for row in results)
    if any(row['state']=='waiting_vehicle' for row in results):
        state = 'park_required'
    elif all(row['state']=='waiting' for row in results):
        state = 'failed'
    elif any(row['state']!='complete' or row.get('diagnostics',{}).get('state')=='waiting' for row in results):
        state = 'partial'
    else:
        state = 'complete'
    return {'state':state, 'copied':copied}


def serve_manual(spool, device_id, auto_mount, *, stop=None):
    """One pass per explicit viewer request. Do not queue overlapping clicks."""
    from concurrent.futures import ThreadPoolExecutor
    import pwd
    import socket
    from .usb_activity import endpoint, peer_uid

    allowed = {os.geteuid()}
    if os.geteuid()==0:
        allowed.add(pwd.getpwnam('jetlink').pw_uid)
    future = None
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as server, ThreadPoolExecutor(max_workers=1) as worker:
        server.bind(endpoint(spool))
        server.listen(4)
        if stop is not None:
            server.settimeout(.1)
        while stop is None or not stop.is_set():
            try:
                client, _ = server.accept()
            except socket.timeout:
                continue
            with client:
                try:
                    client.settimeout(.5)
                    if peer_uid(client) not in allowed:
                        continue
                    command = client.recv(32)
                    if command not in (b'status', b'start'):
                        continue
                    started = False
                    if command==b'start' and (future is None or future.done()):
                        future = worker.submit(manual_pass, spool, device_id, auto_mount)
                        started = True
                    if future is None:
                        result = {'state':'idle'}
                    elif started or not future.done():
                        result = {'state':'running'}
                    elif future.exception():
                        result = {'state':'failed'}
                    else:
                        result = future.result()
                    client.sendall(json.dumps({**result,'started':started}).encode())
                except OSError:
                    # A page may close while the accepted transfer continues.
                    continue


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spool',type=Path,required=True)
    p.add_argument('--device-id',default='jetson');p.add_argument('--auto-mount',action='store_true')
    args=p.parse_args();args.spool.mkdir(parents=True,exist_ok=True)
    serve_manual(args.spool,args.device_id,args.auto_mount)


if __name__=='__main__':main()
