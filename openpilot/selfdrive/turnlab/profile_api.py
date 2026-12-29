"""One local Carrot Web request. Only paired phones may forward PC-sealed models."""
from __future__ import annotations

import contextlib
import json
import secrets
import sys
import time

from . import inference, paired_models as mobile, profile_history as history, profile_inbox as inbox, runtime
from .pairing import PairGuard

PROTOCOL = 'carrot-turnlab-models-v1'
CHALLENGE = 'confirm-model.json'
LIFETIME = 60
STOPPED = {'turnlabd','plannerd','controlsd','selfdrived'}


Refused = mobile.Refused


def clock():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def require_parked(sm, params, now):
    # Control publications normally cease offroad. Require the manager to
    # positively identify each stopped publisher, in addition to physical ignition.
    if not params.get_bool('IsOffroad') or any(params.get_bool(k) for k in
            ('IsOnroad','ControlsReady','IsEngaged','DoReboot','DoShutdown','DoUninstall')):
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

    def reboot(self):
        self()
        self.params.put_bool('DoReboot',True)


def pending(root,boot):
    try:
        entry = json.loads(inference._private(root/CHALLENGE,2048))
    except FileNotFoundError:
        return None
    if entry['boot'] == boot and 0 < entry['expires']-clock() <= LIFETIME*10**9:
        return entry
    return None


def process(root,request,boot,guard=Parked,pair_guard=PairGuard):
    action = request.get('action')
    if action not in ('list','prepare','confirm','cancel','bind','bindconfirm','authorize','signed','reboot',
                      'prepare_delete','delete_confirm','delete_signed'):
        raise Refused('invalid')
    if action in ('prepare','authorize') and request.get('on_reboot') is not True:
        raise Refused('upgrade')
    # The observer owns observer.lock throughout its session. A queue is a
    # single metadata update and never touches its two live configuration files.
    with inbox.exclusive(root):
        if (root/history.JOURNAL).exists():
            with runtime.exclusive(root):
                pass  # recover an interrupted offline transaction, never a live one
        if action == 'reboot':
            if not history.consume_reboot(root,boot,request['ticket'],clock()):
                raise Refused('expired')
            # No deferred power request. Recheck fresh signals at the write.
            guard().reboot()
            return dict(reboot_requested=True)
        if action == 'list':
            return mobile.listing(root)
        if action == 'authorize':
            return mobile.authorize(root,request,boot,clock())
        if action in ('signed', 'delete_signed'):
            return mobile.select(root, request, boot, clock, deleting=action == 'delete_signed')
        if action == 'prepare_delete' and (request['key'] or mobile.phone(root)):
            return mobile.authorize(root, request, boot, clock(), deleting=True)
        if action in ('prepare','confirm','delete_confirm') and mobile.phone(root):
            raise Refused('pair_required')
        entry = pending(root,boot)
        if action == 'bind':
            if entry:
                raise Refused('pending')
            if not (root/mobile.TRUST).is_file():
                raise Refused('no_cloud')
            mobile.public(request['key'])
            ident=mobile.sha(mobile.binary(request['key']))
            parked=pair_guard()
            display=parked()
            ticket=secrets.token_hex(16)
            runtime.replace(root/CHALLENGE,dict(boot=boot,ticket=ticket,pair=request['key'],display=display,
                            target=ident,ms=time.time_ns()//1_000_000,code=f'{secrets.randbelow(1000000):06d}',
                            expires=clock()+LIFETIME*10**9))
            return dict(ticket=ticket,expires_in=LIFETIME,fingerprint=ident,display=display)
        if action == 'prepare_delete':
            if entry:
                raise Refused('pending')
            revision, target = request['revision'], request['target']
            row = history.deletion_candidate(root, revision, target)
            challenge = dict(ticket=secrets.token_hex(16), operation='delete', target=target, revision=revision)
            runtime.replace(root/CHALLENGE, dict(boot=boot, ms=row['ms'], code=f'{secrets.randbelow(1000000):06d}',
                                                 expires=clock()+LIFETIME*10**9, **challenge))
            return dict(challenge, expires_in=LIFETIME)
        if action == 'prepare':
            if entry:
                raise Refused('pending')
            row = history.validated(root,request['revision'],request['target'])
            ticket = secrets.token_hex(16)
            runtime.replace(root/CHALLENGE,dict(boot=boot,ticket=ticket,revision=request['revision'],on_reboot=True,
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
        if (('pair' in entry) != (action == 'bindconfirm') or
                (entry.get('operation') == 'delete') != (action == 'delete_confirm')):
            raise Refused('invalid')
        if not secrets.compare_digest(entry['code'],request['code']):
            raise Refused('wrong_code')
        if action == 'bindconfirm':
            parked = pair_guard()
            def recheck_pair():
                if parked() != entry.get('display') or clock() >= entry['expires']:
                    raise Refused('expired')
            return mobile.provision(root,entry['pair'],recheck_pair)
        def recheck():
            if clock() >= entry['expires']:
                raise Refused('expired')
        if action == 'delete_confirm':
            return mobile.listing(root, history.remove(root, entry['revision'], entry['target'], recheck))
        if entry.get('on_reboot') is not True:
            raise Refused('upgrade')
        return mobile.listing(root,history.schedule(root,entry['revision'],entry['target'],boot,recheck))


def reply(request,root=runtime.ROOT,guard=Parked,pair_guard=PairGuard):
    try:
        if not (root/'observer.json').is_file():
            raise Refused('missing')
        boot = runtime.boot_id()
        value = process(root,request,boot,guard,pair_guard)
    except Refused as exc:
        value = dict(error=str(exc))
    except BlockingIOError:
        value = dict(error='busy')
    except history.PendingApproval:
        value = dict(error='approval')
    except history.Protected:
        value = dict(error='protected')
    except history.Outdated:
        value = dict(error='outdated')
    except Exception:
        value = dict(error='invalid')
    return dict(protocol=PROTOCOL,**value)


def main():
    with contextlib.redirect_stdout(sys.stderr):
        raw = sys.stdin.buffer.read((12<<20)+1)
        request = json.loads(raw) if len(raw) <= 12<<20 else {}
        # Only phone enrollment and an explicit reboot read vehicle signals.
        result = reply(request)
    sys.stdout.buffer.write(runtime.encode(result))


if __name__ == '__main__':
    main()
