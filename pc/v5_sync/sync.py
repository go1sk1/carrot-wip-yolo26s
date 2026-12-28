"""K5 TurnLab companion. Publish only the trainer-selected, completed private v5.

One scheduled iteration. No server, credential database or steering assignment.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import time

KST = timezone(timedelta(hours=9))
SESSION = re.compile(r'\d{8}-\d{6}-\d{6}')
SHA = re.compile('[a-f0-9]{64}')
PROTOCOL = 'turnlab-pc-v1'
REMOTE = ('cd /data/openpilot && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 '
          '/usr/local/venv/bin/python3 -B -m openpilot.selfdrive.turnlab.profile_inbox')
MAX = 8 << 20


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def plain(path):
    require(path.is_absolute() and path.resolve() == path and not path.is_symlink()
            and not path.is_junction(), 'linked_path')
    return path


def read(path, limit=MAX, expected=None):
    item = plain(path).lstat()
    require(stat.S_ISREG(item.st_mode) and item.st_nlink == 1 and 0 < item.st_size <= limit, 'file')
    with path.open('rb') as stream:
        data = stream.read(limit+1)
    require(len(data) == item.st_size and (expected is None or sha(data) == expected), 'hash')
    return data


def encode(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n').encode()


def score(store, folder, rec, source, training):
    tag = rec.get('balance')
    if tag is None:
        return 0, None
    session, digest = rec['result'], rec['sha256']
    require(tag['format'] == 'v5-balance-1' and tag['courses'] > 0, 'balance_format')
    output = store/'실측가상비교'/session/digest
    splits = folder/'분리검증'/digest
    if 'layout' in tag:
        # TurnLab can re-evaluate identical weights while keeping the original files.
        # Both evidence directories must come from the pointer's exact revision.
        require(tag['layout'] == 'folds-2', 'balance_layout')
        output = plain(output)/'folds-2'
        splits = plain(splits)/'folds-2'
    files = tag['files']
    require(set(files) == {'평가.json', '회전별비교.csv', 'v5균형학습.html'}, 'balance_files')
    report = json.loads(read(output/'평가.json', 32 << 20, files['평가.json']))
    for name in ('회전별비교.csv', 'v5균형학습.html'):
        read(output/name, 128 << 20, files[name])
    require(report['session'] == session and report['merged'] == digest and report['source'] == source
            and report['parent'] == folder.name and report['previous'] == tag['previous']
            and report['bytes'] == rec['bytes'], 'report')
    if 'layout' in tag:
        basis = report.get('fold_basis')
        require(isinstance(basis, dict) and isinstance(tag.get('basis'), str) and tag['basis']
                and basis.get('method') == tag['basis'], 'balance_basis')
    receipt = json.loads(read(splits/'목록.json', 1 << 20, tag['validation']))
    folds = receipt['folds']
    require(receipt['session'] == session and receipt['source'] == source and receipt['model'] == digest
            and receipt['base'] == folder.name and 3 <= len(folds) <= 5, 'validation')
    for i in range(1, len(folds)+1):
        fold = folds[str(i)]
        require(fold['excluded'] and not set(fold['train']).intersection(fold['excluded']), 'fold_overlap')
        read(splits/f'group-{i}.npz', MAX, fold['sha256'])
    values = report['recorded']['scores']['joint']['all']['values']
    if 'library' in report:
        library = report['library']
        require(library['sha256'] == tag['library'] and library['courses'] == tag['courses']
                and library['frames'] == tag['frames'], 'course_manifest')
        training.update(frames=library['frames'], holdout=report['holdout']['courses'],
                        original=report['original_roads'])
    joint = report['recorded']['scores']['joint']
    if 'left' in joint and 'right' in joint:
        training.update(left=joint['left']['turns'], right=joint['right']['turns'])
    for name in ('lateral3', 'wheel1'):
        if all(name in values[k] for k in ('previous','merged')):
            training[name] = [values[k][name] for k in ('previous', 'merged')]
    if 'virtual' in report:
        virtual = report['virtual']['scores']['joint']['all']['values']
        training['virtual3'] = [virtual[k]['position3'] for k in ('previous','merged')]
    return tag['courses'], dict(previous=tag['previous'], before=values['previous']['position3'],
                                after=values['merged']['position3'])


def offers(store):
    base = plain(store/'경로재학습')
    if not base.is_dir():
        return
    progress = store.parent/'가상비교상태.json'
    job = json.loads(read(progress, 64 << 10)) if progress.exists() else {}
    for session in base.iterdir():
        if not SESSION.fullmatch(session.name) or not session.is_dir():
            continue
        for folder in plain(session).iterdir():
            if not SHA.fullmatch(folder.name) or not folder.is_dir():
                continue
            path = plain(folder)/'current-v5.json'
            if not path.is_file():
                continue
            blob = read(path, 64 << 10)
            rec = json.loads(blob)
            require(rec['format'] == 5 and rec['parent_sha256'] == folder.name and
                    rec['result'] == session.name and SHA.fullmatch(rec['sha256']), 'pointer')
            # The automatic job can publish an intermediate, ordinary v5
            # before fitting the 1,200-course model in the same session.
            if job.get('result') == session.name and job.get('action') in ('run', 'balance', 'restore'):
                if job.get('state') != 'done' or job.get('motion') != rec['sha256'] or job.get('parent') != folder.name:
                    continue
            created = datetime.fromisoformat(rec['created'])
            if created.tzinfo is None:
                created = created.replace(tzinfo=KST)
            yield int(created.timestamp()*1000), path, blob, rec


def packet(store, offer):
    ms, pointer, blob, rec = offer
    folder, digest = pointer.parent, rec['sha256']
    if folder.name == '이전-v5':
        require(pointer.name == digest+'.json' and SHA.fullmatch(digest) and
                folder.parent.name == rec['parent_sha256'], 'archived_pointer')
        folder = folder.parent
    session = store/'학습결과'/rec['result']
    source = read(session/'summary.json', 128 << 20)
    summary = json.loads(source)
    require(summary['automatic'] is True and summary['manual'] is True and summary['assist'] == 0
            and summary['folds'] and summary['routes'] >= 2 and summary['turns'] == rec['turns']
            and summary['samples'] == rec['manual'] and 0 < rec['paired'] <= rec['manual']
            and all(not r.get('frames') or r.get('mode') == '조향 보조 꺼짐' for r in summary['records']),
            'training_source')
    base = summary['models']['결합']
    require(base['file'] == 'fusion.npz', 'base')
    read(session/'fusion.npz', MAX, base['sha256'])
    parent = base['sha256']
    analysis = session/'AI분석'/'analysis.json'
    if analysis.exists():
        study = json.loads(read(analysis, 32 << 20))
        require(study['automatic'] is True and study['assist'] == 0 and study['source_version'] == summary['version']
                and study['turns'] == rec['turns'], 'study')
        if study['candidate'] == '결합':
            entry = study['weights']['결합']
            require(entry['file'] == 'fusion_candidate.npz', 'candidate')
            parent = entry['sha256']
            read(analysis.parent/'fusion_candidate.npz', MAX, parent)
    require(parent == folder.name, 'parent')
    data = read(folder/f'fusion_path_{digest}.npz', MAX, digest)
    require(len(data) == rec['bytes'], 'length')
    training = {name:rec[name] for name in ('views','epochs','manual') if name in rec}
    courses, comparison = score(store, folder, rec, sha(source), training)
    info = dict(format=5, id=digest, bytes=len(data), ms=ms, drives=rec['drives'], turns=rec['turns'],
                paired=rec['paired'], courses=courses, comparison=comparison, training=training)
    require(read(pointer, 64 << 10) == blob, 'changed')
    return encode(info)+data


def host(addr):
    if not re.fullmatch(r'(?:[A-Za-z0-9][A-Za-z0-9-]{0,62}\.)+local', addr):
        ip = ipaddress.IPv4Address(addr)
        require(ip.is_private and not ip.is_loopback and not ip.is_unspecified, 'address')
    return addr


def command(cfg, addr, relay):
    name = cfg['ssh_host']
    require(re.fullmatch('[A-Za-z0-9][A-Za-z0-9._-]{0,80}', name), 'host')
    config = Path(cfg['ssh_config'])
    require(config.is_absolute() and config.is_file(), 'ssh_config')
    exe = Path(os.environ['SystemRoot'])/'System32'/'OpenSSH'/'ssh.exe'
    opts = ['BatchMode=yes', 'StrictHostKeyChecking=yes', 'UpdateHostKeys=no', 'IdentitiesOnly=yes',
            'ForwardAgent=no', 'PasswordAuthentication=no', 'ConnectTimeout=4', 'ConnectionAttempts=1',
            'ServerAliveInterval=5', 'ServerAliveCountMax=2', 'ControlMaster=no',
            'HostKeyAlias='+host(cfg['pin_alias']), 'HostName='+host(addr)]
    if not relay:
        opts.append('ProxyJump=none')
    return [str(exe), '-T', '-F', str(config)] + [x for opt in opts for x in ('-o', opt)] + [name, REMOTE]


def send(cfg, raw):
    routes = [(a, False) for a in cfg['direct']]
    if cfg.get('relay'):
        routes.append((cfg['relay'], True))
    for addr, relay in routes:
        try:
            reply = subprocess.run(command(cfg, addr, relay), input=raw, capture_output=True, timeout=24,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except subprocess.TimeoutExpired:
            continue
        if reply.returncode == 255:
            continue
        require(reply.returncode == 0 and len(reply.stdout) <= 1024, 'device_version')
        result = json.loads(reply.stdout)
        require(result.get('protocol') == PROTOCOL, 'device_version')
        require('error' not in result, 'busy' if result.get('error') == 'busy' else 'device_rejected')
        require(result['packet'] == sha(raw) and result['result'] in ('current', 'ready', 'registered', 'older'),
                'receipt')
        return result['result']
    raise ConnectionError('device_unreachable')


def write_status(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            tmp.write(encode(value))
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(name, path)
        finally:
            name.unlink(missing_ok=True)


def run(home, state, *, force=False, inspect=False, deliver=send):
    cfg = json.loads(read(home/'자동수집.json', 64 << 10))
    store = plain(Path(cfg['store']))
    require(store == home/'자동수집', 'store')
    offer = max(offers(store), default=None, key=lambda item: item[0])
    if not offer:
        return {'status': 'waiting'}
    ms, _, blob, rec = offer
    remote = state.with_name('publisher.dpapi')
    identity = sha(blob + encode([cfg['pin_alias'], cfg['ssh_host'], 'details-1', remote.is_file()]))
    now = int(time.time())
    if not force and not inspect and state.exists():
        prior = json.loads(read(state, 4096))
        checked = prior.get('sent', 0)
        if prior.get('status') == 'older':
            checked = prior.get('checked', checked)
        if prior.get('source') == identity and 0 <= now-checked < 86400:
            return prior
    raw = packet(store, offer)
    if inspect:
        return json.loads(raw.partition(b'\n')[0])
    cloud = {}
    if remote.is_file():
        # Publish before trying local routes. An unavailable car can receive
        # this version through the phone independently of the PC.
        from publisher import publish
        cloud = dict(commit=publish(remote, raw))
        if cloud['commit'] == 'older':
            # A newer signed result is already available to the phone. Do not
            # put an older model in the device inbox, even if it is empty.
            return dict(status='older', source=identity, id=rec['sha256'], ms=ms, checked=now)
        if re.fullmatch('[0-9a-f]{40}',cloud['commit']):
            header, payload = raw.split(b'\n',1)
            raw = encode(dict(json.loads(header),commit=cloud['commit'])) + payload
    try:
        result = deliver(cfg, raw)
    except (OSError, ValueError, subprocess.SubprocessError):
        if not cloud:
            raise
        return dict(status='github_ready',source=identity,id=rec['sha256'],ms=ms,**cloud)
    return dict(status=result, source=identity, id=rec['sha256'], ms=ms, sent=now, **cloud)


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    parser = argparse.ArgumentParser()
    parser.add_argument('--home', type=Path, default=Path(r'E:\K5-TurnLab'))
    parser.add_argument('--inspect', action='store_true', help='verify locally only')
    parser.add_argument('--force', action='store_true', help='retry even if already acknowledged')
    args = parser.parse_args()
    state = Path(__file__).with_name('status.json')
    try:
        result = run(args.home, state, force=args.force, inspect=args.inspect)
    except Exception as exc:
        reason = str(exc) if isinstance(exc, (ConnectionError, ValueError)) else type(exc).__name__
        result = dict(status='retry', error=reason if re.fullmatch('[a-zA-Z_]{1,42}', reason) else 'invalid',
                      at=int(time.time()))
    if not args.inspect and (not state.exists() or read(state, 4096) != encode(result)):
        write_status(state, result)
    if sys.stdout is not None:
        print(json.dumps(result))
    return int(result.get('status') == 'retry')


if __name__ == '__main__':
    sys.exit(main())
