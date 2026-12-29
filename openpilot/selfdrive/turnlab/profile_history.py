"""Hold the inbox lock for registrations. Only offline writers may move live pointers."""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import stat
import time

from . import assist_contract, inference, profile_inbox as inbox, runtime

HISTORY = 'history.json'
REMOVING = '.removing-profile'
JOURNAL = 'profile-transaction.json'
FILES = ('assist.json', HISTORY, 'observer.json')
MAX_MODELS = 1024
LIMIT = 256 << 10


def _sync_dir(root):
    fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(path, data):
    if data is None:
        path.unlink(missing_ok=True)
    else:
        runtime.replace(path, data)
        with path.open('rb') as stream:
            os.fsync(stream.fileno())


def _read(root, name):
    try:
        return json.loads(inference._private(root/name, LIMIT))
    except FileNotFoundError:
        if (root/name).is_symlink():
            raise ValueError('linked profile')
        return None


def recover(root):
    """Roll back an interrupted update before any new owner or observer takes the lock."""
    before = _read(root, JOURNAL)
    if not isinstance(before,dict) or not before or not set(before) <= set(FILES):
        raise ValueError('profile journal')
    for name in FILES:
        if name in before:
            _write(root/name, before[name])
    _sync_dir(root)
    (root/JOURNAL).unlink()
    _sync_dir(root)


def commit(root, changes, check=None):
    # The journal is durable before either pointer changes. Assist consumers fail
    # closed until all new files have been synced and the journal is removed.
    if not changes or not set(changes) <= set(FILES):
        raise ValueError('profile files')
    before = {name: _read(root,name) for name in changes}
    if len(runtime.encode(before)) > LIMIT or len(runtime.encode(changes)) > LIMIT:
        raise ValueError('profile storage')
    try:
        _write(root/JOURNAL,before)
        _sync_dir(root)
        if check:
            check()
        for name in FILES:
            if name in changes:
                _write(root/name,changes[name])
        _sync_dir(root)
        if check:
            check()
    except Exception:
        if (root/JOURNAL).exists():
            recover(root)
        raise
    (root/JOURNAL).unlink()
    _sync_dir(root)


def register(entries,digest,*,approved=False,legacy_ms=None):
    """Activation, re-installation and speed edits never reorder original registrations."""
    for row in entries:
        if row['id'] == digest:
            if approved:
                row['approved'] = True
            return
    if len(entries) >= MAX_MODELS:
        raise ValueError('profile history full')
    entries.append(dict(id=digest,ms=legacy_ms if legacy_ms is not None else time.time_ns()//1_000_000,
                        legacy=legacy_ms is not None,approved=approved))


def entries_for(root,observer):
    history = _read(root,HISTORY)
    if history is None:
        rows = []
    else:
        if not isinstance(history,dict) or history.get('schema') != 1:
            raise ValueError('history format')
        rows = history['entries']
        if not isinstance(rows,list) or not 1 <= len(rows) <= MAX_MODELS:
            raise ValueError('history count')
        seen = set()
        for item in rows:
            if (not isinstance(item,dict) or set(item) != {'id','ms','approved','legacy'} or
                    not re.fullmatch('[0-9a-f]{64}',item['id']) or item['id'] in seen or
                    type(item['ms']) is not int or not 0 < item['ms'] < 10**13 or
                    type(item['approved']) is not bool or type(item['legacy']) is not bool):
                raise ValueError('history record')
            seen.add(item['id'])
    if observer:
        digest = observer['sha256']
        # Only the actual registered profile is grandfathered. Never import
        # arbitrary files, unapproved PC candidates, or an orphaned upload.
        if not any(row['id'] == digest for row in rows):
            try:
                ms = (root/(digest+'.npz')).lstat().st_mtime_ns // 1_000_000
            except FileNotFoundError:
                ms = (root/'observer.json').lstat().st_mtime_ns // 1_000_000
            register(rows,digest,legacy_ms=ms)
        if (root/'assist.json').exists():
            cfg = _read(root,'assist.json')
            if cfg.get('sha256') == digest:
                assist_contract.profile(root)
                register(rows,digest,approved=True)
    return rows


def history(rows):
    return {'schema':1,'entries':rows}


def readable(path):
    try:
        st = path.lstat()
        return (stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_uid == os.getuid()
                and not st.st_mode & 0o077 and 1 <= st.st_size <= 8<<20)
    except OSError:
        return False


def catalog(root):
    observer = inference.settings(root)
    rows = entries_for(root,observer)
    assist = _read(root,'assist.json')
    if assist is not None:
        # An owner may be between configure and configure_assist. Do not
        # silently authorize a newly uploaded network, or repair a bad binding.
        if assist['sha256'] != observer['sha256']:
            raise PendingApproval()
        assist = assist_contract.profile(root)
    models = [dict(row,available=readable(root/(row['id']+'.npz'))) for row in reversed(rows)]
    # The web helper is capped at 256 KiB. Reserve room for the offer and
    # envelope and give newest/current first choice of the detail budget.
    for row in models:
        if row['available']:
            row['bytes'] = (root/(row['id']+'.npz')).lstat().st_size
    budget = 235000 - len(runtime.encode(models))
    for row in sorted(models, key=lambda r: r['id'] not in (observer['sha256'], rows[-1]['id'])):
        if row['available'] and budget > 0:
            info = inbox.describe(root, row['id'], row['bytes'])
            if info:
                budget -= len(runtime.encode(info))+16
                if budget >= 0:
                    row['details'] = info
    pc, pc_error = inbox.preview(root, {row['id'] for row in rows})
    saved = _read(root,HISTORY) or {}
    queue = saved.get('queue')
    state = [observer,assist,models,pc,pc_error,queue]
    rev = hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest()
    return dict(revision=rev,current=observer['sha256'],latest=rows[-1]['id'],
                queued=queue['target'] if queue else None,failed=saved.get('failed'),
                assisted=assist is not None,models=models,pc=pc,pc_error=pc_error)


class Protected(ValueError):
    pass


class PendingApproval(ValueError):
    pass


class Outdated(ValueError):
    pass


def validated(root,revision,target,*,promote=False,offer=None):
    data = catalog(root)
    # Selecting the active profile again is an authenticated cancellation.
    if data['revision'] != revision or (data['current'] == target and not data['queued']):
        raise Outdated()
    if offer and not any(row['id'] == target for row in data['models']):
        info, payload = offer
        if target != info['id']:
            raise Outdated()
        inference.load_model(root, data['current'])
        inbox.validate(root, info, payload, keep=promote)
        return info
    if data['pc'] and data['pc']['id'] == target:
        # A confirmed PC choice is the owner's review of this exact digest.
        # Never auto-approve an unregistered file or an ordinary history row.
        info, payload = inbox.read(root)
        if info != data['pc']:
            raise Outdated()
        inference.load_model(root, data['current'])
        inbox.validate(root, info, payload, keep=promote)
        return info
    chosen = next((row for row in data['models'] if row['id']==target),None)
    if not chosen or not chosen['available'] or (data['assisted'] and not chosen['approved']):
        raise ValueError('ineligible model')
    inference.load_model(root,target)
    return chosen


def _save_history(root, saved):
    # No transaction journal while driving. Even a brief journal would make
    # a newly started assist consumer reject the still-active profile.
    if len(runtime.encode(saved)) > LIMIT:
        raise ValueError('profile storage')
    _write(root/HISTORY,saved)
    _sync_dir(root)


def deletion_candidate(root, revision, target):
    """Never infer a deletable path from a client-supplied file name."""
    if not isinstance(target, str) or not re.fullmatch('[0-9a-f]{64}', target):
        raise ValueError('target')
    data = catalog(root)
    if revision != data['revision']:
        raise Outdated()
    if target in (data['current'], data['latest'], data['queued']):
        raise Protected()
    row = next((row for row in data['models'] if row['id'] == target), None)
    if not row:
        raise Outdated()
    return row


def _owned_files(root, target):
    # A missing file can have a stale registration. Never follow links or
    # remove unrelated bytes from the private profile directory.
    files = []
    weights = root/(target+'.npz')
    if os.path.lexists(weights):
        payload = inference._private(weights, inbox.MAX_BYTES)
        if hashlib.sha256(payload).hexdigest() != target:
            raise ValueError('model contents')
        files.append(weights)
    description = root/(target+'.training.json')
    if os.path.lexists(description):
        info = json.loads(inference._private(description, inbox.HEADER))
        inbox.validate_info(info, len(payload) if files else info['bytes'])
        if info['id'] != target:
            raise ValueError('description contents')
        files.append(description)
    return files


def recover_removal(root):
    """The atomic history replacement decides whether to restore or finish.
    Called under pc-inbox.lock, including before another import of this digest.
    """
    stage = root/REMOVING
    st = stage.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise ValueError('removal directory')
    files = list(stage.iterdir())
    if files:
        target = files[0].name.partition('.')[0]
        if (not re.fullmatch('[0-9a-f]{64}', target)
                or any(p.name not in (target+'.npz', target+'.training.json') or not readable(p) for p in files)):
            raise ValueError('removal contents')
        if set(_owned_files(stage, target)) != set(files):
            raise ValueError('staged file mismatch')
        rows = entries_for(root, None)
        if not rows:
            raise ValueError('missing history')
        restore = any(r['id'] == target for r in rows)
        if any(os.path.lexists(root/p.name) for p in files):
            raise ValueError('removal collision')
        for p in files:
            if restore:
                p.rename(root/p.name)
            else:
                p.unlink()
        _sync_dir(stage)
    stage.rmdir()
    _sync_dir(root)


def remove(root, revision, target, check):
    # Keep both live configuration files and every unrelated queue field
    # intact. In particular, never open the live profile transaction journal.
    deletion_candidate(root, revision, target)
    saved = _read(root, HISTORY)
    if not saved or not any(row['id'] == target for row in saved['entries']):
        raise Outdated()
    if (saved.get('queue') or {}).get('previous') == target:
        raise Protected()
    files = _owned_files(root, target)
    rows = entries_for(root, inference.settings(root))
    saved['entries'] = [row for row in rows if row['id'] != target]
    if saved.get('failed') == target:
        saved.pop('failed')
    if not saved['entries']:
        raise Protected()
    check()
    stage = root/REMOVING
    stage.mkdir(mode=0o700)
    try:
        for path in files:
            path.rename(stage/path.name)
        _sync_dir(stage)
        _sync_dir(root)
        check()
        _save_history(root, saved)
    finally:
        recover_removal(root)
    return dict(catalog(root), deleted=target)


def schedule(root,revision,target,boot,check,*,offer=None):
    chosen = validated(root,revision,target,promote=True,offer=offer)
    old = inference.settings(root)
    rows = entries_for(root,old)
    incoming = 'format' in chosen
    if incoming:
        inbox.remember(root, chosen)
        register(rows, target, approved=(root/'assist.json').exists())
        # Importing an older GitHub version for the first time must not make
        # it the latest. Compare training dates, never the time of a rollback.
        if offer:
            added = rows.pop()
            for pos, row in enumerate(rows):
                file = root/(row['id']+'.npz')
                info = inbox.describe(root,row['id'],file.lstat().st_size) if readable(file) else None
                if info and info['ms'] > chosen['ms']:
                    rows.insert(pos,added)
                    break
            else:
                rows.append(added)
    saved = history(rows)
    ticket = None
    if target != old['sha256']:
        ticket = secrets.token_hex(16)
        saved['queue'] = dict(boot=boot,target=target,previous=old['sha256'],
                              assisted=(root/'assist.json').exists(),
                              reboot=hashlib.sha256(ticket.encode()).hexdigest(),
                              expires=time.clock_gettime_ns(time.CLOCK_BOOTTIME)+60*10**9)
    check()
    _save_history(root,saved)
    if incoming and (not offer or (inbox.preview(root,set())[0] or {}).get('id') == target):
        # The new history is already durable. Even if interrupted, catalog()
        # never offers a registered digest a second time.
        try:
            (root/inbox.PENDING).unlink(missing_ok=True)
            _sync_dir(root)
        except OSError:
            pass
    return dict(catalog(root),reboot_ticket=ticket)


def consume_reboot(root,boot,ticket,now):
    """The ticket is returned only to the client that just authorized this queue."""
    saved = _read(root,HISTORY)
    queue = (saved or {}).get('queue')
    if (not queue or queue['boot'] != boot or not 0 < queue['expires']-now <= 60*10**9
            or not secrets.compare_digest(queue.get('reboot',''),hashlib.sha256(ticket.encode()).hexdigest())):
        return False
    del queue['reboot']
    _save_history(root,saved)
    return True


def apply_on_boot(root=runtime.ROOT):
    """Manager only, before any observer, planner or controller is prepared."""
    boot = runtime.boot_id()
    with runtime.exclusive(root), inbox.exclusive(root,timeout=1.5):
        saved = _read(root,HISTORY)
        queue = (saved or {}).get('queue')
        if not queue or queue['boot'] == boot:
            return False
        target = queue['target']
        try:
            old = inference.settings(root)
            rows = entries_for(root,old)
            assisted = (root/'assist.json').exists()
            if (not re.fullmatch('[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}',queue['boot'])
                    or queue['previous'] != old['sha256'] or queue['assisted'] is not assisted
                    or not any(row['id'] == target and (not assisted or row['approved']) for row in rows)):
                raise ValueError('stale selection')
            inference.load_model(root,target)
            changes = {'observer.json':dict(old,sha256=target),HISTORY:history(rows)}
            if assisted:
                changes['assist.json'] = dict(assist_contract.profile(root),sha256=target)
        except Exception:
            # Never retry rejected bytes on some later boot without new approval.
            saved.pop('queue')
            saved['failed'] = target
            _save_history(root,saved)
            raise
        commit(root,changes)
        return True
