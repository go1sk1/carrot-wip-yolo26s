"""One local Carrot Web request. Never accept a model upload or publish vehicle data."""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
import secrets
import sys
import time

from . import inference, paired_models as mobile, profile_history as history, profile_inbox as inbox, runtime

PROTOCOL = 'carrot-turnlab-models-v1'
CHALLENGE = 'confirm-model.json'
LIFETIME = 60
STOPPED = {'turnlabd','plannerd','controlsd','selfdrived'}


class Refused(ValueError):
    pass


def clock():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def require_parked(sm, params, now):
    # Control publications normally cease offroad. Require the manager to
    # positively identify each stopped publisher, in addition to physical ignition.
    if not params.get_bool('IsOffroad') or params.get_bool('IsOnroad') or params.get_bool('ControlsReady'):
        raise Refused('offroad')
    for name,age in (('pandaStates',400),('deviceState',1400),('managerState',1400)):
        if not sm.valid[name] or not 0 < sm.logMonoTime[name] <= now <= sm.logMonoTime[name]+age*1_000_000:
            raise Refused('signals')
    if sm['deviceState'].started or not len(sm['pandaStates']):
        raise Refused('offroad')
    for panda in sm['pandaStates']:
        if str(panda.pandaType)=='unknown' or panda.ignitionLine or panda.ignitionCan or panda.controlsAllowed:
            raise Refused('offroad')
    stopped = {p.name for p in sm['managerState'].processes if not p.running and not p.shouldBeRunning}
    if not STOPPED <= stopped:
        raise Refused('offroad')
    for name in ('carControl','selfdriveState'):
        if sm.logMonoTime[name] and now-sm.logMonoTime[name] < 1_500_000_000:
            raise Refused('offroad')


class Parked:
    def __init__(self):
        from openpilot.cereal import messaging
        from openpilot.common.params import Params
        self.params = Params()
        self.sm = messaging.SubMaster(['deviceState','pandaStates','managerState','carControl','selfdriveState'])
        deadline = clock()+2_500_000_000
        while clock() < deadline:
            self.sm.update(100)
            if all(self.sm.logMonoTime[name] for name in ('deviceState','pandaStates','managerState')):
                break
        self()

    def __call__(self):
        self.sm.update(0)
        require_parked(self.sm,self.params,clock())


def pending(root,boot):
    try:
        entry = json.loads(inference._private(root/CHALLENGE,2048))
    except FileNotFoundError:
        return None
    if entry['boot'] == boot and 0 < entry['expires']-clock() <= LIFETIME*10**9:
        return entry
    return None


def process(root,request,boot,guard=Parked):
    action = request.get('action')
    if action not in ('list','prepare','confirm','cancel','bind','bindconfirm','authorize','signed'):
        raise Refused('invalid')
    # Subscribe and collect fresh ignition evidence *before* taking the reader lock.
    check = guard() if action in ('prepare','confirm','signed') else None
    with runtime.exclusive(root), inbox.exclusive(root):
        if action == 'list':
            return mobile.listing(root)
        if action == 'authorize':
            return mobile.authorize(root,request,boot,clock())
        if action == 'signed':
            return mobile.select(root,request,boot,check)
        if action in ('prepare','confirm') and mobile.phone(root):
            raise Refused('pair_required')
        entry = pending(root,boot)
        if action == 'bind':
            if entry:
                raise Refused('pending')
            if not (root/mobile.TRUST).is_file():
                raise Refused('no_cloud')
            mobile.public(request['key'])
            ident=mobile.sha(mobile.binary(request['key']))
            ticket=secrets.token_hex(16)
            runtime.replace(root/CHALLENGE,dict(boot=boot,ticket=ticket,pair=request['key'],
                            target=ident,ms=time.time_ns()//1_000_000,code=f'{secrets.randbelow(1000000):06d}',
                            expires=clock()+LIFETIME*10**9))
            return dict(ticket=ticket,expires_in=LIFETIME,fingerprint=ident)
        if action == 'prepare':
            if entry:
                raise Refused('pending')
            row = history.validated(root,request['revision'],request['target'])
            check()
            ticket = secrets.token_hex(16)
            runtime.replace(root/CHALLENGE,dict(boot=boot,ticket=ticket,revision=request['revision'],
                            target=row['id'],ms=row['ms'],code=f'{secrets.randbelow(1000000):06d}',
                            expires=clock()+LIFETIME*10**9))
            return dict(ticket=ticket,expires_in=LIFETIME)
        if not entry or not secrets.compare_digest(entry['ticket'],request['ticket']):
            raise Refused('expired')
        # One attempt per challenge. Codes never appear in the URL, history,
        # stdout, diagnostics, or any response. The code is bound to one target.
        (root/CHALLENGE).unlink()
        if action == 'cancel':
            return dict(cancelled=True)
        if ('pair' in entry) != (action == 'bindconfirm'):
            raise Refused('invalid')
        if not secrets.compare_digest(entry['code'],request['code']):
            raise Refused('wrong_code')
        if action == 'bindconfirm':
            return mobile.provision(root,entry['pair'])
        def recheck():
            if clock() >= entry['expires']:
                raise Refused('expired')
            check()
        return mobile.listing(root,history.activate(root,entry['revision'],entry['target'],recheck))


def reply(request,root=runtime.ROOT,guard=Parked):
    try:
        if not (root/'observer.json').is_file():
            raise Refused('missing')
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        value = process(root,request,boot,guard)
    except Refused as exc:
        value = dict(error=str(exc))
    except BlockingIOError:
        value = dict(error='busy')
    except history.PendingApproval:
        value = dict(error='approval')
    except history.Outdated:
        value = dict(error='outdated')
    except Exception:
        value = dict(error='invalid')
    return dict(protocol=PROTOCOL,**value)


def main():
    with contextlib.redirect_stdout(sys.stderr):
        raw = sys.stdin.buffer.read((12<<20)+1)
        request = json.loads(raw) if len(raw) <= 12<<20 else {}
        # Listing and cancellation require no vehicle signals. Only changing
        # the actual steering profile uses the existing parked guard above.
        result = reply(request)
    sys.stdout.buffer.write(runtime.encode(result))


if __name__ == '__main__':
    main()
