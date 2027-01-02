"""Optional Turn Lab reader and private atomic files. Never a message publisher."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import stat
import time

ROOT = Path('/data/k5-turnlab')
HUD = Path('/dev/shm/carrot-turnlab.json')
LIMIT_BYTES = 4*1024*1024
HIDE = frozenset(('history','image_wait','resources','camera','driver','steering','car_control','model','not_internal',
                  'sync','expired','owner','can','recent_override','lateral_inactive','speed_or_indicator',
                  'road','invalid','unwinding','release','lane_change','missing','clock','winding','weak_motion'))


def boot_id():
    from uuid import UUID
    return str(UUID(Path('/proc/sys/kernel/random/boot_id').read_text().strip()))


def encode(record):
    return json.dumps(record,allow_nan=False,separators=(',',':')).encode()+b'\n'


def badge(record,boot):
    """A positive value denotes a sampled path turning further, never a steering command."""
    vote = record['vote']
    from .assist_contract import evidence_source,record_side
    side=record_side(record)
    if (not record['lateral_active'] or record['sent_to_planner'] or record['steering_request']
            or vote['reason'] in HIDE or side not in (-1,1)):
        return {}
    mode = vote['proposal']
    if (type(mode)!=int or mode not in (-1,1) or mode!=vote['confirmed'] or mode!=vote['raw']
            or vote['count']<3 or not 0.<mode*record['peak_m']<=.15 or vote['reason']!='shadow'
            or not evidence_source(record) or record['native']==record['shadow']):
        return {}
    shift_um = round(1e6*record['peak_m'])
    if not 0<mode*shift_um<=150000:
        return {}
    return dict(schema=2,shift_um=shift_um,boot=boot,frame=record['frame'],capture=record['capture_ns'],
                decision=record['decision_ns'],side=side,model=record['source'],
                indicator=record['indicator'],direction_inferred=record.get('direction_inferred',False),
                mode=mode,sent=False)


def replace(path,value):
    """Publish one complete owner-only message. Do not buffer or flush twice."""
    raw = encode(value)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0)
    tmp = path.parent / ('.turnlab-' + os.urandom(12).hex())
    fd = os.open(tmp, flags, 0o600)
    try:
        try:
            if os.write(fd, raw) != len(raw):
                raise OSError('short private write')
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def display_snapshot(record,boot,features=None):
    # A viewer failure must not interrupt the observer or its existing assist mailbox.
    from .assist_contract import VIEW
    try:
        value=dict(schema=1,boot=boot,record=record) if record else {}
        if record and features is not None:
            from .diagnostics import pack_features
            value['inputs']=pack_features(features)
        replace(VIEW,value)
        return True
    except (OSError,ValueError,TypeError):
        return False


def append(root,record,*,stream_name='comparisons'):
    if stream_name not in ('comparisons','path-audit'):
        raise ValueError('comparison stream')
    path = root/(stream_name+'.jsonl')
    data = encode(record)
    if len(data)>4096:
        raise ValueError('comparison size')
    try:
        st = path.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_nlink!=1 or st.st_uid!=os.getuid() or st.st_mode&0o077:
            raise ValueError('comparison permissions')
        if st.st_size+len(data)>LIMIT_BYTES:
            os.replace(path,root/(stream_name+'.previous.jsonl'))
    except FileNotFoundError:
        pass
    with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_APPEND|os.O_NOFOLLOW,0o600),'ab') as stream:
        stream.write(data)


def audit_step(root,audit,reader,record,sm):
    """Only run after the original observer completed its mailbox and HUD work."""
    try:
        control = None
        if sm.updated['controlsState'] and sm.valid['controlsState'] and sm.alive['controlsState']:
            state = sm['controlsState']
            control = int(sm.logMonoTime['controlsState']),state.turnlabAssist,state
        result = audit.update(reader.history,reader.owner,reader.blocked_until,record,control)
        if result is not None:
            append(root,result,stream_name='path-audit')
    except (OSError,ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError,RuntimeError):
        audit.counts['errors'] += 1
        audit.reset()


@contextmanager
def exclusive(root, *, create=False):
    import fcntl
    if not root.is_absolute() or root.resolve()!=root:
        raise ValueError('private directory path')
    if create:
        root.mkdir(mode=0o700,exist_ok=True)
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid!=os.getuid() or info.st_mode & 0o077:
        raise ValueError('private directory permissions')
    flags = os.O_CREAT|os.O_WRONLY|os.O_NOFOLLOW|os.O_NONBLOCK
    with os.fdopen(os.open(root/'observer.lock',flags,0o600),'wb') as handle:
        st = os.fstat(handle.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_uid!=os.getuid() or st.st_nlink!=1 or st.st_mode & 0o077:
            raise ValueError('lock permissions')
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'profile-transaction.json').exists():
            from .profile_history import recover
            recover(root)
        yield


def run(root,display):
    from openpilot.cereal import messaging
    from msgq.visionipc import VisionIpcClient, VisionStreamType
    from .inference import load
    from .observations import CarSamples, ReadOnly, TOPICS, clock
    from . import assist_contract, path_audit
    with exclusive(root):
        cfg,net = load(root)
        try:
            assist_cfg = assist_contract.profile(root)
        except (OSError,ValueError,TypeError,KeyError):
            assist_cfg = None
        boot = boot_id()
        # Wake directly for a model, instead of waiting up to another CAN cycle.
        # Non-conflated intermediate car observations are still drained below.
        sm = messaging.SubMaster([*TOPICS,'controlsState'],
                                 poll=['carState','modelV2'] if assist_cfg else 'carState')
        reader = ReadOnly(cfg,net,period_ns=45_000_000 if assist_cfg else 165_000_000,
                          min_evidence_ns=assist_contract.MIN_EVIDENCE_NS if assist_cfg else 90_000_000,
                          assist=bool(assist_cfg))
        if assist_cfg:
            reader.samples=CarSamples(messaging)
        audit = path_audit.PathAudit(boot,cfg['sha256']) if assist_cfg else None
        client = VisionIpcClient('camerad',VisionStreamType.VISION_STREAM_WIDE_ROAD,True)
        shown = 0
        previous = 0
        candidate_count = control_count = 0
        model_outcomes = Counter()
        last_control = None
        queued = False
        replace(display,{})
        display_snapshot(None,boot)
        if assist_cfg:
            replace(assist_contract.REQUEST,{})
        while True:
            sm.update(100)
            try:
                record = reader.collect(sm,client)
            except (ValueError,ArithmeticError,AttributeError,IndexError,TypeError,BufferError,RuntimeError):
                reader.reset('invalid',clear=True)
                record = None
            now = clock()
            if sm.updated['modelV2']:
                model_outcomes[reader.reason] += 1
            if record:
                if assist_cfg:
                    proposal = assist_contract.request(record,boot,assist_cfg,now=now)
                    # This process is the sole writer. Clear a previous request
                    # once, and publish eligible results ahead of display I/O.
                    if proposal or queued:
                        replace(assist_contract.REQUEST,proposal)
                    queued = bool(proposal)
                    candidate_count += queued
                    record = dict(record,candidate_queued=queued,request_checked_ns=now,submitted_ns=clock() if queued else 0)
                    # Never send learning diagnostics to the planner or control.
                    try:
                        record = path_audit.with_learning(record,reader.readout)
                    except (ValueError,TypeError,IndexError,AttributeError,ArithmeticError):
                        audit.counts['errors'] += 1
                value = badge(record,boot)
                replace(display,value)
                shown = now if value else 0
                append(root,record)
                # Display-only paired paths; never consumed by a controller.
                display_snapshot(record,boot,reader.features)
            elif shown and (reader.reason in HIDE or now-shown>=285_000_000):
                replace(display,{})
                shown = 0
            if queued and record is None and reader.reason in HIDE:
                replace(assist_contract.REQUEST,{})
                queued = False
            if assist_cfg:
                # After the request, before the next SubMaster.update().
                try:
                    reader.complete_road()
                except (ValueError,ArithmeticError,AttributeError,IndexError,TypeError,BufferError,RuntimeError):
                    reader.reset('invalid',clear=True)
            if audit is not None:
                audit_step(root,audit,reader,record,sm)
            if assist_cfg and sm.updated['controlsState']:
                try:
                    trace = sm['controlsState'].turnlabAssist
                    key = (int(trace.modelMonoTime),int(trace.frame))
                    if trace.active and trace.weight == cfg['sha256'] and key != last_control:
                        last_control = key
                        control_count += 1
                except (AttributeError,TypeError,ValueError):
                    pass
            if now-previous>5_000_000_000:
                replace(root/'status.json',dict(schema=1,role='closed_course' if assist_cfg else 'observe',weight=cfg['sha256'],
                        boot=boot,at=now,model=reader.owner,reason=reader.reason,
                        left_kph=reader.left,right_kph=reader.right,sent_to_planner=bool(assist_cfg and queued),
                        candidate_requests=candidate_count,observed_control_frames=control_count,
                        model_outcomes=dict(model_outcomes),path_audit=dict(audit.counts) if audit else None))
                previous = now


def main():
    # A missing/malformed private file disables this optional reader for this session.
    os.nice(10)
    try:
        run(ROOT,HUD)
    except Exception as exc:
        print('TurnLab observer unavailable:',type(exc).__name__,flush=True)
        while True:
            time.sleep(30)


if __name__=='__main__':
    main()
