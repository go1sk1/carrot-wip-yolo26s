"""Versioned perception data for signed viewer updates; no driving model writes.

The stable manager owns the update lock. New engines are built outside models/;
the directory swap and cooperative pins share a recoverable journal. Boot calls
recover before preparing either observation or primary services.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import urllib.request
import uuid

SCHEMA = 'sidevision-perception-release-v1'
MAX_MODEL_BYTES = 128 << 20
VERSION = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z')
SHA = re.compile(r'[0-9a-f]{64}\Z')
ENGINE = 'yolo26s-fp16.plan'


def plain(path):
    path = Path(path).absolute()
    for part in (path, *path.parents):
        if part.is_symlink() or getattr(part, 'is_junction', lambda: False)():
            raise ValueError('Linked perception update path')
    if path.is_file() and path.stat().st_nlink != 1:
        raise ValueError('Shared perception update file')
    return path


def sha(path):
    result = hashlib.sha256()
    with plain(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''): result.update(block)
    return result.hexdigest()


def read(path):
    with plain(path).open('rb') as stream: raw = stream.read((1 << 20) + 1)
    if len(raw) > 1 << 20: raise ValueError('Oversized perception record')
    return json.loads(raw)


def durable(path, value):
    path = plain(path)
    raw = json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()
    pending = plain(path.with_name(path.name + '.' + uuid.uuid4().hex + '.pending'))
    with pending.open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    os.replace(pending, path)
    sync(path.parent)


def sync(path):
    if os.name != 'nt':
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(descriptor)
        finally: os.close(descriptor)


def validate_spec(spec, checked_url):
    if not isinstance(spec, dict) or spec.get('schema') != SCHEMA:
        raise ValueError('Invalid perception release')
    common = {'schema', 'version', 'sequence', 'kind', 'profile', 'validation'}
    kind = spec.get('kind')
    expected = common | ({'artifact', 'metadata'} if kind == 'detector' else set())
    if kind not in ('rules', 'detector') or set(spec) != expected:
        raise ValueError('Unknown perception payload fields')
    if not VERSION.fullmatch(spec.get('version', '')) or type(spec.get('sequence')) is not int or spec['sequence'] < 1:
        raise ValueError('Invalid perception version')
    profile = spec.get('profile', {})
    if (set(profile) != {'schema', 'revision', 'active_model', 'rules', 'history'}
            or profile['schema'] != 'sidevision-profile-v1' or profile['active_model'] is not None
            or type(profile['revision']) is not int or profile['revision'] < 1 or profile['history'] != []):
        raise ValueError('Only portable inference rules are accepted')
    rules = profile['rules']
    required = {'vehicle_duplicate_filter', 'vehicle_duplicate_iou'}
    if (set(rules) not in (required, required | {'car_truck_tie'})
            or type(rules['vehicle_duplicate_filter']) is not bool
            or type(rules['vehicle_duplicate_iou']) not in (int, float)
            or not .5 <= rules['vehicle_duplicate_iou'] <= 1):
        raise ValueError('Invalid inference rules')
    # The stable updater is independent of the active app's import path.
    if 'car_truck_tie' in rules:
        tie = rules['car_truck_tie']
        limits = {'min_width': (64, 256), 'min_aspect': (1.1, 1.4), 'max_aspect': (1.25, 1.6),
                  'min_car_score': (.35, .55), 'max_gap': (.01, .10)}
        if (not isinstance(tie, dict) or set(tie) != set(limits)
                or any(type(tie[k]) not in (int, float) or not lo <= tie[k] <= hi
                       for k, (lo, hi) in limits.items())
                or tie['min_aspect'] >= tie['max_aspect']):
            raise ValueError('Invalid car/truck tie profile')
    proof = spec.get('validation', {})
    if (set(proof) != {'passed', 'report_sha256', 'scope'} or proof['passed'] is not True
            or not SHA.fullmatch(proof.get('report_sha256', ''))
            or not isinstance(proof.get('scope'), str) or not 1 <= len(proof['scope']) <= 1000):
        raise ValueError('A signed validation decision is required')
    if kind == 'detector':
        artifact = spec['artifact']
        if (set(artifact) != {'url', 'bytes', 'sha256'} or type(artifact['bytes']) is not int
                or not 0 < artifact['bytes'] <= MAX_MODEL_BYTES or not SHA.fullmatch(artifact.get('sha256', ''))):
            raise ValueError('Invalid detector artifact')
        checked_url(artifact['url'])
        meta = spec['metadata']
        if (meta.get('imgsz') != 640 or meta.get('end2end') is not True or meta.get('opset') != 17
                or meta.get('classes') != [0, 1, 2, 3, 5, 7] or meta.get('conf') != .25
                or meta.get('onnx_sha256') != artifact['sha256'] or not SHA.fullmatch(meta.get('model_sha256', ''))):
            raise ValueError('Unsupported detector contract')
        names = meta.get('names')
        if (not isinstance(names, dict) or len(names) not in (80, 81)
                or set(names) != {str(i) for i in range(len(names))}
                or any(not isinstance(v, str) or not 1 <= len(v) <= 40 for v in names.values())
                or any(names.get(str(i)) != n for i, n in [(0,'person'),(1,'bicycle'),(2,'car'),(3,'motorcycle'),(5,'bus'),(7,'truck')])):
            raise ValueError('Detector class identities changed')
    return spec


def paths(root):
    return plain(Path(root)/'app-updater'), plain(Path(root)/'models')


def tree_hashes(directory):
    result = {}
    total = 0
    for path in sorted(plain(directory).rglob('*')):
        plain(path)
        if path.is_file():
            total += path.stat().st_size
            if total > 2 << 30: raise ValueError('Oversized model directory')
            result[path.relative_to(directory).as_posix()] = sha(path)
        elif not path.is_dir(): raise ValueError('Unexpected model directory entry')
    return result


def downloaded(root, spec, checked_url, progress=None):
    """Bounded streaming download; model data never enters the small code envelope."""
    base, _ = paths(root)
    cache = plain(base/'perception-downloads'); cache.mkdir(exist_ok=True)
    artifact = spec['artifact']; target = plain(cache/(artifact['sha256']+'.onnx'))
    if target.exists():
        if target.stat().st_size == artifact['bytes'] and sha(target) == artifact['sha256']: return target
        raise ValueError('Cached detector integrity mismatch')
    checked_url(artifact['url'])
    temporary = plain(cache/(uuid.uuid4().hex+'.partial'))
    try:
        with urllib.request.urlopen(artifact['url'], timeout=20) as response, temporary.open('xb') as stream:
            checked_url(response.url); count = 0
            while True:
                block = response.read(min(65536, artifact['bytes'] + 1 - count))
                if not block: break
                count += len(block)
                if count > artifact['bytes']: raise ValueError('Oversized detector download')
                stream.write(block)
                if progress: progress(count, artifact['bytes'])
            stream.flush(); os.fsync(stream.fileno())
        if count != artifact['bytes'] or sha(temporary) != artifact['sha256']:
            raise ValueError('Detector checksum/size mismatch')
        temporary.rename(target); sync(cache)
        return target
    finally:
        if temporary.exists(): temporary.unlink()


def build_and_check(root, source, stage, gate, progress=None):
    unit = 'sidevision-model-build-'+uuid.uuid4().hex
    report = stage/'device-validation.json'
    command = ['systemd-run', '--unit='+unit, '--wait', '--collect', '--pipe',
        '--property=MemoryMax=4G', '--property=RuntimeMaxSec=1800', '--property=Nice=10',
        '--working-directory='+str(source), str(Path(root)/'venv/bin/python'), '-B', '-m',
        'tools.sidevision.perception_benchmark', '--candidate', str(stage/'models'),
        '--baseline', str(Path(root)/'models'), '--report', str(report)]
    gate()
    with (stage/'build.log').open('xb') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            until = time.monotonic()+1810
            while process.poll() is None:
                gate()
                if time.monotonic() > until: raise TimeoutError('Detector build timed out')
                if progress: progress()
                time.sleep(.5)
            if process.returncode: raise RuntimeError('Detector build/benchmark failed')
        except BaseException:
            subprocess.run(['systemctl', 'stop', unit], timeout=20, check=False, capture_output=True)
            process.wait(timeout=30)
            raise
    gate()
    proof = read(report)
    if (proof.get('passed') is not True or proof.get('candidate_sha256') != sha(stage/'models'/ENGINE)
            or proof.get('baseline_sha256') != sha(Path(root)/'models'/ENGINE)):
        raise ValueError('Invalid target-device validation receipt')


def installed(root, spec):
    # A later code release can carry the same cumulative snapshot for users
    # who skipped the first rollout. Only skip a byte-identical selection.
    _, current = paths(root)
    receipt = current/'perception-version.json'
    if not receipt.exists(): return False
    record = read(receipt)
    if record['sequence'] != spec['sequence']: return False
    expected = hashlib.sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if (record.get('spec_sha256') != expected or record['engine_sha256'] != sha(current/ENGINE)
            or record['profile_sha256'] != sha(current/'profile.json')):
        raise ValueError('Conflicting or changed perception snapshot')
    return True


def stage(root, source, spec, checked_url, gate, progress=None, builder=build_and_check):
    validate_spec(spec, checked_url)
    base, current = paths(root)
    version_file = current/'perception-version.json'
    if version_file.exists() and spec['sequence'] <= read(version_file)['sequence']:
        raise ValueError('Perception sequence must advance; use explicit rollback')
    # Reserve a snapshot, space for rollback, plus any engine build and download.
    size = sum(plain(p).stat().st_size for p in current.rglob('*') if p.is_file())
    required = 2 * size + (256 << 20)
    if spec['kind'] == 'detector':
        required += 2 * spec['artifact']['bytes'] + (1 << 30)
    if shutil.disk_usage(base).free < required:
        raise ValueError('Insufficient storage for perception update and recovery')
    artifact = downloaded(root, spec, checked_url) if spec['kind'] == 'detector' else None
    gate(); original = tree_hashes(current)
    staging = plain(base/'perception-staging'); staging.mkdir(exist_ok=True)
    target = plain(staging/uuid.uuid4().hex); target.mkdir()
    shutil.copytree(current, target/'models')
    if tree_hashes(current) != original or tree_hashes(target/'models') != original:
        raise ValueError('Installed model changed during staging')
    durable(target/'models/profile.json', spec['profile'])
    if artifact:
        shutil.copyfile(artifact, target/'models/yolo26s.onnx')
        durable(target/'models/model-meta.json', spec['metadata'])
        builder(root, source, target, gate, progress)
    gate()
    durable(target/'models/perception-version.json', {
        'version':spec['version'], 'sequence':spec['sequence'], 'kind':spec['kind'],
        'engine_sha256':sha(target/'models'/ENGINE), 'profile_sha256':sha(target/'models/profile.json'),
        'spec_sha256':hashlib.sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest(),
        'validation':spec['validation']})
    durable(target/'receipt.json', {'installed_before':original, 'files':tree_hashes(target/'models')})
    return target


def swap(root, stage, before_app, after_app):
    base, current = paths(root)
    journal = base/'perception-transaction.json'
    if journal.exists(): raise ValueError('Pending model transaction requires recovery')
    stage = plain(stage)
    if not (base/'perception-staging') in stage.parents: raise ValueError('Unexpected model stage')
    receipt = read(stage/'receipt.json')
    if tree_hashes(current) != receipt['installed_before'] or tree_hashes(stage/'models') != receipt['files']:
        raise ValueError('Model contents changed before activation')
    backups = plain(base/'perception-backups'); backups.mkdir(exist_ok=True)
    backup = plain(backups/uuid.uuid4().hex)
    cooperative = plain(Path(root)/'cooperative-config.json')
    before = read(cooperative) if cooperative.exists() else None
    after = None
    if before is not None:
        if (before.get('schema') != 1 or before.get('control_enabled') is not False
                or set(before.get('models', {})) not in ({ENGINE}, {ENGINE, 'yolop-fp16.plan'})
                or any(value != sha(current/name) for name,value in before['models'].items())):
            raise ValueError('Installed cooperative pins differ')
        expected_identity = hashlib.sha256(json.dumps({'sources':before['sources'], 'models':before['models']}, sort_keys=True).encode()).hexdigest()
        if before.get('identity') != expected_identity: raise ValueError('Cooperative identity differs')
        after = json.loads(json.dumps(before)); after['models'][ENGINE] = sha(stage/'models'/ENGINE)
        after['identity'] = hashlib.sha256(json.dumps({'sources':after['sources'], 'models':after['models']}, sort_keys=True).encode()).hexdigest()
        if before == after:
            # Rule updates never rewrite the user's original configuration bytes.
            before = after = None
    record = {'schema':1, 'before_app':before_app, 'after_app':after_app,
        'backup':backup.name, 'stage':stage.name, 'cooperative_before':before,
        'cooperative_after':after, 'files_before':receipt['installed_before']}
    durable(journal, record)
    current.rename(backup); sync(backups); sync(Path(root))
    (stage/'models').rename(current); sync(Path(root))
    if after is not None: durable(cooperative, after)
    return record


def rollback_stage(root, target_app):
    base, current = paths(root)
    history = base/'perception-history.json'
    record = read(history).get(target_app) if history.exists() else None
    if record is None: return None
    if not re.fullmatch('[0-9a-f]{32}', record.get('backup', '')): raise ValueError('Invalid model backup')
    backup = plain(base/'perception-backups'/record['backup'])
    if tree_hashes(backup) != record['files']: raise ValueError('Previous model changed')
    staging = plain(base/'perception-staging'); staging.mkdir(exist_ok=True)
    target = plain(staging/uuid.uuid4().hex); target.mkdir()
    shutil.copytree(backup, target/'models')
    durable(target/'receipt.json', {'installed_before':tree_hashes(current), 'files':record['files']})
    return target


def settle(root, commit):
    base, current = paths(root); journal = base/'perception-transaction.json'
    if not journal.exists(): return False
    record = read(journal)
    if (record.get('schema') != 1 or not re.fullmatch('[0-9a-f]{32}', record.get('backup', ''))
            or not re.fullmatch('[0-9a-f]{32}', record.get('stage', ''))):
        raise ValueError('Invalid perception recovery journal')
    backup = plain(base/'perception-backups'/record['backup'])
    if commit:
        if not backup.is_dir() or tree_hashes(backup) != record['files_before']:
            raise ValueError('Model rollback snapshot missing')
        receipt = read(base/'perception-staging'/record['stage']/'receipt.json')
        if tree_hashes(current) != receipt['files']:
            raise ValueError('Installed perception data changed before commit')
        if record['cooperative_after'] is not None and read(Path(root)/'cooperative-config.json') != record['cooperative_after']:
            raise ValueError('Cooperative pins changed before commit')
        history_path = base/'perception-history.json'
        history = read(history_path) if history_path.exists() else {}
        history[record['before_app']] = {'backup':backup.name, 'files':record['files_before']}
        durable(history_path, history)
    else:
        if backup.exists():
            if tree_hashes(backup) != record['files_before']: raise ValueError('Recovery snapshot changed')
            if current.exists():
                rejected = plain(base/'perception-staging'/('rejected-'+uuid.uuid4().hex))
                current.rename(rejected)
            backup.rename(current); sync(Path(root))
        elif tree_hashes(current) != record['files_before']:
            raise ValueError('Original model snapshot unavailable')
        if record['cooperative_before'] is not None:
            durable(Path(root)/'cooperative-config.json', record['cooperative_before'])
    journal.unlink(); sync(base)
    return True


def recover(root):
    base, _ = paths(root); journal = base/'perception-transaction.json'
    if not journal.exists(): return False
    record = read(journal); selection = read(base/'selection.json')
    committed = selection.get('active') == record['after_app'] and not selection.get('transaction')
    return settle(root, committed)


def status(root):
    _, current = paths(root)
    path = current/'perception-version.json'
    return read(path) if path.exists() else {'version':'기본 모델', 'sequence':0}
