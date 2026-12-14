"""Bounded SSD journal capture and two verified USB diagnostic snapshots.

Only this application's named log segments rotate. Candidate videos/rlogs are
independent. A journal cursor advances only after the record is fsynced.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import uuid
import zipfile

from .spool_lock import spool_lock
from .core import io_checkpoint

ROOT=Path('/run/carrot-data/sidevision-learning/diagnostics')
LIMIT=64*1024**2-65536
PART=2*1024**2
PATTERN=re.compile(r'events-[0-9]{20}-[a-f0-9]{8}\.jsonl')
UNITS=('carrot-jetlink.service','sidevision-review-bootstrap.service','sidevision-review-firstboot.service',
       'sidevision-review-diagnostics.service','sidevision-review-observer.service',
       'sidevision-review-usb.service','sidevision-review-rlogs.service','sidevision-review-drive.service')
_states={}
JOURNAL_SELECTION = 4
KERNEL_RE = re.compile(r'usb|xhci|xusb|dwc3|type.?c|over.?current|under.?voltage|brown.?out|thermal|throttl|out of memory|oom-kill|killed process|nvme.*(?:error|timeout|reset)|I/O error',re.I)


def wanted_journal(entry):
    if entry.get('_SYSTEMD_UNIT') in UNITS or entry.get('UNIT') in UNITS:
        return True
    message=entry.get('MESSAGE','')
    if isinstance(message,list):
        message=bytes(message).decode('utf-8',errors='replace')
    if entry.get('_TRANSPORT')!='kernel':
        return False
    try:
        kernel_error=0<=int(entry.get('PRIORITY',7))<=3
    except (ValueError,TypeError):
        kernel_error=False
    # Retain unexpected hardware errors as well as known USB/power messages.
    return kernel_error or bool(KERNEL_RE.search(str(message)))


def clean(value):
    if isinstance(value,dict):
        return {str(k):('[redacted]' if re.search(r'password|passphrase|token|secret|authorization|private.?key',str(k),re.I)
                        else clean(v)) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [clean(v) for v in value[:100]]
    if isinstance(value,str):
        value=re.sub(r'-----BEGIN [^-]*PRIVATE KEY-----.*', '[redacted private key]',value,flags=re.S)
        value=re.sub(r'(?i)(Bearer\s+)\S+',r'\1[redacted]',value)
        value=re.sub(r'(?i)((?:password|passphrase|token|secret|authorization|psk)[\w-]*[\s\"\x27]*[:=][\s\"\x27]*)[^\s,\"\x27}]+',r'\1[redacted]',value)
        value=re.sub(r'(https?://)[^/\s:@]+:[^/\s@]+@',r'\1[redacted]@',value)
        return value[:12000]
    return value


def emit(event, **fields):
    if os.environ.get('SIDEVISION_DIAGNOSTICS')=='1':
        print(json.dumps(clean({'sidevision_event':event,**fields}),ensure_ascii=False,default=str),flush=True)


def status_event(path,value):
    if os.environ.get('SIDEVISION_DIAGNOSTICS')!='1':return
    def stable(v):
        if isinstance(v,dict):
            # A new diagnostic ZIP must not itself create another log snapshot.
            return {k:stable({n:x[n] for n in ('state','reason') if n in x} if k=='diagnostics' and isinstance(x,dict) else x)
                    for k,x in v.items() if k not in ('checked_utc_s','copied_utc_s','after_free_bytes','before_free_bytes')}
        if isinstance(v,list):return [stable(x) for x in v]
        return v
    signature=json.dumps(stable(value),sort_keys=True,default=str)
    name=str(path)
    if _states.get(name)!=signature:
        if len(_states)>128:_states.clear()
        _states[name]=signature;emit('status_changed',component=Path(path).name,status=value)


def safe_file(path):
    for p in (path,*path.parents):
        if p.is_symlink():raise ValueError('Diagnostic symlink refused')
    if path.exists() and (not path.is_file() or path.stat().st_nlink!=1):
        raise ValueError('Shared or non-file diagnostic path')


def durable_json(path,value):
    tmp=path.with_suffix('.new');safe_file(path);safe_file(tmp)
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False);f.flush();os.fsync(f.fileno())
    tmp.replace(path)
    sync_directory(path.parent)


def sync_directory(path):
    if os.name!='nt':
        fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)


class Store:
    def __init__(self,root=ROOT,limit=LIMIT,part=PART):
        self.root=Path(root);self.limit=limit;self.part=min(part,limit)
        for p in (self.root,*self.root.parents):
            if p.is_symlink():raise ValueError('Diagnostic directory is a symlink')
        self.root.mkdir(parents=True,exist_ok=True);self.current=None

    def files(self):
        files=sorted(p for p in self.root.iterdir() if PATTERN.fullmatch(p.name))
        for p in files:safe_file(p)
        return files

    def append(self,event,**fields):
        row=clean({'utc':datetime.now(timezone.utc).isoformat(),'monotonic_s':time.monotonic(),
                   'event':event,**fields})
        data=(json.dumps(row,ensure_ascii=False,default=str)+'\n').encode()
        if len(data)>min(16384,self.part):
            row={'event':'oversized_record','original_event':event,'truncated':True,
                 'preview':data.decode('utf-8')[:max(64,min(2000,self.part//8))]}
            data=(json.dumps(row,ensure_ascii=False)+'\n').encode()
        if len(data)>self.part:raise ValueError('Diagnostic segment size too small')
        with spool_lock(self.root,exclusive=True) as locked:
            if not locked:raise BlockingIOError('Diagnostic snapshot busy')
            files=self.files();total=sum(p.stat().st_size for p in files)
            while files and total+len(data)>self.limit:
                old=files.pop(0);safe_file(old);size=old.stat().st_size
                old.unlink();total-=size
                if old==self.current:self.current=None
            if self.current is None or not self.current.exists() or self.current.stat().st_size+len(data)>self.part:
                while len(files)>=32:
                    old=files.pop(0);safe_file(old);old.unlink()
                self.current=self.root/f'events-{time.time_ns():020d}-{uuid.uuid4().hex[:8]}.jsonl'
                mode='xb'
            else:mode='ab'
            safe_file(self.current)
            with self.current.open(mode) as f:f.write(data);f.flush();os.fsync(f.fileno())
            sync_directory(self.root)
        return row

    def journal(self,entry,boot_id):
        message=entry.get('MESSAGE','')
        if isinstance(message,list):message=bytes(message).decode('utf-8',errors='replace')
        try:message=json.loads(message)
        except (TypeError,ValueError):pass
        self.append('journal',boot_id=entry.get('_BOOT_ID',boot_id),
                    unit=entry.get('_SYSTEMD_UNIT') or entry.get('UNIT'),
                    transport=entry.get('_TRANSPORT'),
                    realtime_us=entry.get('__REALTIME_TIMESTAMP'),monotonic_us=entry.get('__MONOTONIC_TIMESTAMP'),
                    priority=entry.get('PRIORITY'),pid=entry.get('_PID'),message=message)
        if entry.get('__CURSOR'):
            durable_json(self.root/'cursor.json',{'cursor':entry['__CURSOR'],'boot_id':boot_id,
                                                'selection_version':JOURNAL_SELECTION})

    def snapshot(self):
        with spool_lock(self.root,exclusive=True) as locked:
            if not locked:raise BlockingIOError('Diagnostic writer busy')
            files={p.name:p.read_bytes() for p in self.files()}
        return files


def verify_archive(path,device):
    safe_file(path)
    with zipfile.ZipFile(path) as z:
        infos=z.infolist()
        if len(infos)>100 or sum(i.file_size for i in infos)>LIMIT+65536:raise ValueError('Diagnostic ZIP exceeds limits')
        if len({i.filename for i in infos})!=len(infos):raise ValueError('Duplicate ZIP entry')
        manifest=json.loads(z.read('diagnostics.json'))
        if manifest.get('schema')!='sidevision-diagnostics-v1' or manifest.get('device')!=device:
            raise ValueError('Existing USB file belongs to another source')
        if hashlib.sha256(json.dumps(manifest['files'],sort_keys=True).encode()).hexdigest()!=manifest.get('snapshot_sha256'):
            raise ValueError('Diagnostic snapshot identity mismatch')
        if set(z.namelist())!=set(manifest['files'])|{'diagnostics.json'}:raise ValueError('Diagnostic manifest mismatch')
        for name,digest in manifest['files'].items():
            io_checkpoint(active=True)
            if not PATTERN.fullmatch(name) or hashlib.sha256(z.read(name)).hexdigest()!=digest:
                raise ValueError('Diagnostic checksum mismatch')
        return manifest


def export_snapshot(root,mount,device):
    root,mount=Path(root),Path(mount)
    if not root.is_dir():return {'state':'not_configured'}
    if not re.fullmatch('[a-f0-9]{12}',device):raise ValueError('Invalid diagnostic device ID')
    for p in (mount,*mount.parents):
        if p.is_symlink():raise ValueError('USB directory symlink')
    io_checkpoint()
    files=Store(root).snapshot()
    if not files:return {'state':'waiting_for_logs'}
    hashes={n:hashlib.sha256(b).hexdigest() for n,b in files.items()}
    digest=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    slots=[mount/f'sidevision-diagnostics-{device}-{slot}.zip' for slot in ('A','B')]
    existing={}
    for p in slots:
        safe_file(p)
        if p.exists():
            metadata=verify_archive(p,device);existing[p]=metadata
            owner=p.with_suffix('.copy-owner.json');safe_file(owner)
            if owner.is_file() and not p.with_suffix('.copying').exists():
                proof=json.loads(owner.read_text());stat=p.stat()
                if proof=={'schema':'sidevision-diagnostic-copy-v1','device':device,
                           'inode':stat.st_ino,'filesystem':stat.st_dev,'file':p.with_suffix('.copying').name}:
                    owner.unlink()
            if metadata['snapshot_sha256']==digest:
                from .usb_retention import sync_usb
                sync_usb(mount)
                return {'state':'complete','file':p.name,'snapshot_sha256':digest}
    target=next((p for p in slots if p not in existing),None)
    if target is None:target=min(slots,key=lambda p:existing[p]['created_utc_s'])
    before=target.stat() if target.exists() else None
    # Keep the previous completed slot throughout a failed/interrupted write.
    temporary=target.with_suffix('.copying');safe_file(temporary)
    owner=target.with_suffix('.copy-owner.json');safe_file(owner)
    if temporary.exists():
        proof=json.loads(owner.read_text()) if owner.is_file() else {}
        stat=temporary.stat()
        if proof!={'schema':'sidevision-diagnostic-copy-v1','device':device,
                   'inode':stat.st_ino,'filesystem':stat.st_dev,'file':temporary.name}:
            raise ValueError('Unowned incomplete USB file retained')
        mode='r+b'
    else:
        if owner.exists():raise ValueError('Orphan USB copy ownership record retained')
        mode='x+b'
    metadata={'schema':'sidevision-diagnostics-v1','device':device,'snapshot_sha256':digest,
              'created_utc_s':time.time(),'files':hashes,'ssd_limit_bytes':LIMIT,
              'note':'Bounded history; last records before abrupt power loss may be absent.'}
    io_checkpoint(active=True)
    with temporary.open(mode) as output:
        stat=os.fstat(output.fileno())
        if mode=='x+b':
            with owner.open('x',encoding='utf-8') as f:
                json.dump({'schema':'sidevision-diagnostic-copy-v1','device':device,
                           'inode':stat.st_ino,'filesystem':stat.st_dev,'file':temporary.name},f)
                f.flush();os.fsync(f.fileno())
        output.seek(0);output.truncate()
        with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_STORED) as z:
            for name,data in files.items():
                io_checkpoint()
                z.writestr(name,data)
            z.writestr('diagnostics.json',json.dumps(metadata))
        output.flush();os.fsync(output.fileno())
    verify_archive(temporary,device)
    with temporary.open('r+b') as f:os.fsync(f.fileno())
    from .usb_retention import sync_usb
    sync_usb(mount)
    safe_file(target)
    now=target.stat() if target.exists() else None
    identify=lambda s:None if s is None else (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_nlink)
    if identify(now)!=identify(before):raise ValueError('USB diagnostic target changed')
    io_checkpoint(fresh=True)
    temporary.replace(target);sync_usb(mount)
    safe_file(owner);owner.unlink();sync_usb(mount)
    return {'state':'complete','file':target.name,'snapshot_sha256':digest}


def run(root=ROOT):
    store=Store(root)
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    cursor_path=store.root/'cursor.json'
    previous=json.loads(cursor_path.read_text()) if cursor_path.is_file() else {}
    store.append('capture_started',boot_id=boot,previous_boot_id=previous.get('boot_id'),
                 limit_bytes=store.limit,units=UNITS,kernel_usb_power=True)
    resume=previous.get('cursor') if previous.get('boot_id')==boot and previous.get('selection_version')==JOURNAL_SELECTION else None
    command=['journalctl','--no-pager','--follow','--no-tail','--output=json','--all']
    # Unit-only filtering loses the controller failure immediately before
    # LIBUSB_ERROR_NO_DEVICE. Select units OR relevant kernel messages below.
    command+=['--after-cursor',resume] if resume else ['--boot=0']
    # stdout is JSON; errors go to this unit's journal and are captured on restart.
    child=subprocess.Popen(command,stdout=subprocess.PIPE,text=True,encoding='utf-8',errors='replace')
    stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True;child.terminate()
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    try:
        for line in child.stdout:
            try:entry=json.loads(line)
            except ValueError:store.append('journal_parse_error',message=line);continue
            if not wanted_journal(entry):continue
            while True:
                try:store.journal(entry,boot);break
                except BlockingIOError:time.sleep(.1)
        code=child.wait(timeout=5)
        if code and not stopping:
            # Stale cursors are possible because the original journal is volatile.
            durable_json(cursor_path,{'boot_id':boot,'cursor':None})
            store.append('journal_reader_failed',exit_code=code)
            raise RuntimeError('Journal reader stopped; restart from current boot')
    finally:
        if child.poll() is None:child.terminate();child.wait(timeout=5)
        store.append('capture_stopped',boot_id=boot,requested=stopping)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=ROOT)
    run(parser.parse_args().root)
