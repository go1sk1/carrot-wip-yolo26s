"""On-demand, fixed-path read-only startup/service evidence for the phone viewer."""
import json
import os
from pathlib import Path
import re
import subprocess
from uuid import UUID

UNIT='sidevision-review-observer.service'
PROPERTIES=('MainPID','NRestarts','Result','ExecMainCode','ExecMainStatus',
            'MemoryCurrent','MemoryPeak','MemoryHigh','MemoryMax','ActiveState','SubState')


def read_bounded(path,limit=4096):
    if path.is_symlink():raise ValueError('Linked diagnostic file refused')
    with path.open('rb') as stream:data=stream.read(limit+1)
    if len(data)>limit:raise ValueError('Oversized diagnostic file')
    return data


def schedule_probe(directory,identity,clock):
    result={'file_state':'not_configured','lock_exists':None,'identity_matches':None,
            'owner_alive':None,'age_ms':None,'frames':None,'enabled':None}
    if directory is None:return result
    directory=Path(directory)
    # The caller supplies the observer's fixed runtime argument, not a URL parameter.
    try:
        if directory.is_symlink():raise ValueError('Linked runtime directory')
        lock=directory/'sidevision-priority.lock'
        result['lock_exists']=lock.is_file() and not lock.is_symlink()
        raw=json.loads(read_bounded(directory/'sidevision-window.json'))
        if not isinstance(raw,dict):raise ValueError('Invalid schedule object')
        result['file_state']='readable'
        result['identity_matches']=raw.get('schedule_id')==identity
        from .viewer_diagnostics import finite
        updated=finite(raw.get('updated'))
        result['age_ms']=None if updated is None else round((clock()-updated)*1000)
        result['frames']=finite(raw.get('frames'))
        result['enabled']=raw.get('enabled') if type(raw.get('enabled')) is bool else None
        pid=raw.get('owner_pid')
        if type(pid) is int and pid>0:
            try:os.kill(pid,0);result['owner_alive']=True
            except ProcessLookupError:result['owner_alive']=False
            except PermissionError:pass
    except FileNotFoundError:result['file_state']='missing'
    except PermissionError:result['file_state']='permission_denied'
    except (OSError,ValueError,TypeError):result['file_state']='unreadable'
    return result


def service_probe(run=subprocess.run):
    try:
        result=run(['systemctl','show',UNIT,'--no-pager','--property='+','.join(PROPERTIES)],
                   text=True,capture_output=True,timeout=2,check=False)
        if result.returncode or len(result.stdout)>16384:return {'available':False}
        data={k:v for line in result.stdout.splitlines() if '=' in line
              for k,v in [line.split('=',1)] if k in PROPERTIES}
        return {'available':True,**data}
    except (OSError,subprocess.TimeoutExpired):return {'available':False}


def memory_events(path=Path('/sys/fs/cgroup/system.slice')/UNIT/'memory.events'):
    try:
        data=read_bounded(path).decode()
        return {parts[0]:int(parts[1]) for line in data.splitlines()
                if len(parts:=line.split())==2 and parts[0] in ('high','max','oom','oom_kill','oom_group_kill')}
    except (OSError,ValueError,UnicodeError):return {}


def normalized_boot_id(value):
    if not isinstance(value,str):return None
    try:return UUID(value.strip()).hex
    except (ValueError,AttributeError):return None


def recent_events(root,boot_id=None):
    from .diagnostics import clean,PATTERN
    if boot_id is None:
        try:boot_id=read_bounded(Path('/proc/sys/kernel/random/boot_id'),100).decode().strip()
        except (OSError,ValueError):return []
    # proc exposes a hyphenated UUID; journald's _BOOT_ID is 32 hex digits.
    # They identify the same boot, but must be normalized before comparison.
    boot_id=normalized_boot_id(boot_id)
    if boot_id is None:return []
    directory=Path(root)/'diagnostics'
    if directory.is_symlink():return []
    try:files=sorted(p for p in directory.iterdir() if PATTERN.fullmatch(p.name))[-2:]
    except OSError:return []
    events=[]
    for path in files:
        try:
            if path.is_symlink():continue
            with path.open('rb') as stream:
                size=os.fstat(stream.fileno()).st_size
                start=max(0,size-65536);stream.seek(start);raw=stream.read(65536)
            lines=raw.splitlines()
            if start:lines=lines[1:]
            for line in lines:
                try:row=json.loads(line)
                except (ValueError,UnicodeError):continue
                if not isinstance(row,dict) or normalized_boot_id(row.get('boot_id'))!=boot_id:continue
                message=row.get('message','')
                # Snapshot payloads are archive data, not service errors. Never
                # recursively include previous snapshots in the next capture.
                if isinstance(message,dict) and message.get('sidevision_event')=='viewer_snapshot':continue
                if not isinstance(message,str):message=json.dumps(message,ensure_ascii=False)
                if row.get('unit')!=UNIT and not (row.get('transport')=='kernel' and re.search(r'oom|out of memory|killed process',message,re.I)):continue
                events.append({'utc':str(row.get('utc',''))[:40],'pid':str(row.get('pid',''))[:20],
                               'message':str(clean(message))[:800]})
        except (OSError,ValueError):continue
    return events[-20:]


def update_probe(root):
    """Report deployment progress without boot IDs, job IDs, commands or credentials."""
    try:
        value = json.loads(read_bounded(Path(root)/'app-updater'/'selection.json',65536))
        if not isinstance(value,dict):return {'available':False}
        completion = value.get('completion')
        completion = completion if isinstance(completion,dict) else {}
        result = {'available':True,'transaction':bool(value.get('transaction')),
                  'comma_command_acknowledged':bool(completion.get('comma_command'))}
        for name,item in [('selected',value.get('active')),('completion_version',completion.get('version'))]:
            if isinstance(item,str) and re.fullmatch(r'[0-9]{4}\.[0-9]{2}\.[0-9]{2}\.[0-9]{1,8}',item):
                result[name] = item
        for key in ('stage','error'):
            code = completion.get(key)
            if isinstance(code,str) and re.fullmatch('[a-z][a-z_]{0,47}',code):
                result[key] = code
        return result
    except (OSError,ValueError,TypeError,RecursionError):
        return {'available':False}


def collect(observer,root,clock):
    return {'raw_schedule':schedule_probe(getattr(observer.args,'cooperative_schedule',None),
                                         getattr(observer.args,'cooperative_id',None),clock),
            'service':service_probe(),'memory_events':memory_events(),'recent_service_events':recent_events(root),
            'update_progress':update_probe(root)}
