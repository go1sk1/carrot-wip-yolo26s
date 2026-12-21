"""Reconcile patch releases only when the signed pair, wire format and web literals agree.

Data only. Never import either branch's code, unpack archives into the checkout or run a web build.
"""
import ast
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

MODEL = 'openpilot/selfdrive/modeld/'
HEADS = MODEL + 'parallax/heads/'
CARD = HEADS + 'model_card.json'
WEIGHTS = HEADS + 'parallax_v4.npz'
STANDARD = MODEL + 'model_catalog/parallax-release.json'
NOO = MODEL + 'model_catalog/noo-release.json'
PROFILE = MODEL + 'model_catalog/parallax-optimized.json'
OBSERVER = 'tools/n16_cutin/observe.py'
CATALOG = 'openpilot/common/big_model_catalog.py'
WIRE = 'third_party/jetlink/jetlink/parallax_wire.py'
SESSION = 'third_party/jetlink/jetlink/server/session.py'
KEY = 'tools/jetlink/release-signing-public.pem'
WEB = 'openpilot/selfdrive/carrot/web/'
LIBRARY = WEB + 'src/features/tools/model_library.js'
TOOLS = WEB + 'js/generated/tools.js'
ASSETS = WEB + 'generated/asset-manifest.json'
TRUSTED_KEY = b"""-----BEGIN PUBLIC KEY-----
MCowBQYDK2VwAyEAEhNI8j6VWOnj0/JAD+CbNLSnJVZUzCgqWmE57QO8YOw=
-----END PUBLIC KEY-----
"""
PLANS = {
    'third_party/jetlink/jetlink/turn.plan': '08ab0ace378b356ce5be641ebb69d8a49d21daac6ded7f6a01b7378487c95d17',
    'third_party/jetlink/jetlink/curb.plan': 'bd124ad673fd65e27f062a288253e376b1b76881077120119097f21ee0711aad',
}


class ReleaseError(ValueError):
    """A fixed diagnostic safe for a GitHub Actions annotation."""


def require(condition, reason):
    if not condition:
        raise ReleaseError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items), 'duplicate JSON field')
    return obj


def parse(data):
    return json.loads(data.decode('utf-8'), object_pairs_hook=unique)


def replace(data, old, new, count=1):
    require(data.count(old) == count, 'missing, edited or ambiguous release marker')
    return data.replace(old, new)


def verify_signature(release):
    """Use the maintenance trust root even when a branch contains a different key."""
    unsigned = dict(release)
    signature = base64.b64decode(unsigned.pop('signature'), validate=True)
    payload = json.dumps(unsigned, sort_keys=True, separators=(',', ':')).encode()
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        (work / 'key.pem').write_bytes(TRUSTED_KEY)
        (work / 'signature').write_bytes(signature)
        (work / 'payload').write_bytes(payload)
        cmd = ['openssl', 'pkeyutl', '-verify', '-pubin', '-inkey', 'key.pem', '-rawin',
               '-in', 'payload', '-sigfile', 'signature']
        require(subprocess.run(cmd, cwd=work, capture_output=True, env={'PATH': '/usr/bin:/bin'},
                               timeout=10).returncode == 0, 'invalid Jetlink release signature')


def manifest(data):
    release = parse(data)
    verify_signature(release)
    host, bundle = release['source_commit'], release['bundle']
    require(set(release) == {'format', 'source_commit', 'runtime', 'bundle', 'model', 'storage_format', 'signature'}
            and release['format'] == release['storage_format'] == 1 and
            release['runtime'] == {'arch': 'aarch64', 'l4t': '36.4.7', 'tensorrt': '10.3.0'},
            'changed host format or runtime')
    require(re.fullmatch('[a-f0-9]{40}', host) and re.fullmatch('[a-f0-9]{64}', bundle['sha256'])
            and type(bundle['size']) is int and 0 < bundle['size'] <= 200 << 20
            and bundle['url'] == f'https://upload.shind0.synology.me/models/jetlink-host-{host}/precompiled-runtime.tar.gz',
            'unexpected host package')
    return release


def verify_archive(file, release, expected, noo):
    """Inspect regular members after authenticating the complete bytes. Do not extract or execute."""
    spec = release['bundle']
    require(file.stat().st_size == spec['size'], 'host package length')
    with file.open('rb') as stream:
        require(hashlib.file_digest(stream, 'sha256').hexdigest() == spec['sha256'], 'host package digest')
    found = {}
    with tarfile.open(file, 'r|gz') as archive:
        total = 0
        for i, member in enumerate(archive):
            total += member.size
            require(i < 4000 and total <= 512 << 20, 'host package size limit')
            name = member.name
            if name not in expected and name not in PLANS and name != 'SOURCE_COMMIT':
                continue
            require(member.isfile() and name not in found, 'unexpected host package entry')
            with archive.extractfile(member) as stream:
                if name == 'SOURCE_COMMIT':
                    require(member.size <= 64, 'host identity size')
                    found[name] = stream.read().strip().decode('ascii')
                else:
                    found[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    required = {**expected, 'SOURCE_COMMIT': release['source_commit']}
    if noo:
        required.update(PLANS)
    require(found == required, 'wrong host role, protocol, policy, weights or NOO engines')


def check_packages(releases, expected):
    # The URL consists only of a fixed HTTPS origin and a signed hexadecimal commit.
    # The child does not inherit a publishing credential, curl configuration or redirects.
    with tempfile.TemporaryDirectory() as folder:
        for role, release in enumerate(releases):
            package = Path(folder) / str(role)
            spec = release['bundle']
            subprocess.run(['curl', '-q', '-fsS', '--proto', '=https', '--max-filesize', str(spec['size']),
                            '--connect-timeout', '12', '--max-time', '95', '--retry', '1', '--output', str(package),
                            spec['url']], check=True, timeout=205, env={'PATH': '/usr/bin:/bin'})
            verify_archive(package, release, expected, bool(role))


def web_strings(original, incoming, key):
    """Only plain quoted text. Require identical surrounding JS including every other key."""
    pattern = re.compile(rb'(?m)^ *' + key + rb': ("[^"\\\x00-\x1f]+"),$')
    old, = pattern.findall(original)
    new, = pattern.findall(incoming)
    for literal in (old, new):
        require(isinstance(json.loads(literal), str) and len(literal) <= 2048 and
                not any(char in literal for char in (b'<', b'>', b'\xe2\x80\xa8', b'\xe2\x80\xa9')),
                'unsupported web text')
    return old, new


def update_web(base, local, upstream, old_label, new_label):
    results = {}
    for lang in ('ko', 'zh'):
        path = WEB + 'js/translations/' + lang + '.js'
        before, after, ours = base(path), upstream(path), local(path)
        check = before
        for key in (b'model_library_px_changes', b'model_library_px_summary'):
            old, new = web_strings(before, after, key)
            marker = key + b': '
            check = replace(check, marker + old, marker + new)
            ours = replace(ours, marker + old, marker + new)
        require(check == after, 'translation changes beyond Parallax text')
        results[path] = ours

    original, incoming = base(LIBRARY), upstream(LIBRARY)
    require(original == local(LIBRARY), 'model library source diverged')
    source = replace(original, old_label, new_label)
    before = replace(base(TOOLS), old_label, new_label)
    merged = replace(local(TOOLS), old_label, new_label)
    for key in (b'px_changes', b'px_summary'):
        old, new = web_strings(original, incoming, key)
        source = replace(source, key + b': ' + old, key + b': ' + new)
        before = replace(before, key + b':' + old, key + b':' + new)
        merged = replace(merged, key + b':' + old, key + b':' + new)
    require(source == incoming and before == upstream(TOOLS), 'web bundle differs from source text changes')

    def assets(read, data):
        raw = read(ASSETS)
        entry, = [item for item in parse(raw)['assets'] if item['id'] == 'tools.runtime']
        require(entry['path'] == 'js/generated/tools.js' and entry['hash'] == digest(read(TOOLS)),
                'tools asset hash mismatch')
        return replace(raw, entry['hash'].encode(), digest(data).encode())

    require(assets(base, before) == upstream(ASSETS), 'unrelated asset edits')
    results[TOOLS] = merged
    results[ASSETS] = assets(local, merged)
    return results


def patch_version(read):
    card = parse(read(CARD))
    version = card['name']
    require(re.fullmatch(r'V4\.2\.(?:0|[1-9][0-9]?)', version), 'not a V4.2 patch')
    sha = digest(read(WEIGHTS))
    require(card['id'] == sha[:12] and parse(read(HEADS + 'parallax_v4.json'))['sha256'] == sha,
            'model card or head hash mismatch')
    return version.encode(), sha.encode()


def release_pair(read):
    require(read(KEY).strip() == TRUSTED_KEY.strip(), 'changed release trust root')
    a, b = (manifest(read(path)) for path in (STANDARD, NOO))
    require(a['source_commit'] != b['source_commit'] and a['bundle']['sha256'] != b['bundle']['sha256']
            and a['model'] == b['model'], 'hosts must be distinct and share the graph')
    return a, b


def update_hosts(local, previous, current, old, new):
    standard, noo = (item['source_commit'].encode() for item in previous)
    next_standard, next_noo = (item['source_commit'].encode() for item in current)
    observer = local(OBSERVER)
    markers = (b"PARALLAX_HOST = '%s'\nNOO_V8_HOST = '%s'\n")
    # Keep the previous authenticated pair for a staged update, separate from active pins.
    prior = b"PARALLAX_PREVIOUS_HOSTS = ('%s', '%s')\n" % (standard, noo)
    pattern = rb"(?m)^PARALLAX_PREVIOUS_HOSTS = \('[a-f0-9]{40}', '[a-f0-9]{40}'\)\n"
    if b'PARALLAX_PREVIOUS_HOSTS' in observer:
        previous_line, = re.findall(pattern, observer)
        observer = replace(observer, previous_line, prior)
        require(observer.count(b'*PARALLAX_PREVIOUS_HOSTS,') == 1, 'staged host list detached')
    else:
        observer = replace(observer, b'*PARALLAX_412_HOSTS,', b'*PARALLAX_PREVIOUS_HOSTS, *PARALLAX_412_HOSTS,')
        observer = replace(observer, markers % (standard, noo), markers % (standard, noo) + prior)
    observer = replace(observer, markers % (standard, noo), markers % (next_standard, next_noo))
    catalog = replace(local(CATALOG), old, new)
    for expr, before, after in (
        (b"release.get('source_commit') == '%s'", noo, next_noo),
        (b"release['bundle'].get('sha256') == '%s'", previous[1]['bundle']['sha256'].encode(),
         current[1]['bundle']['sha256'].encode()),
    ):
        catalog = replace(catalog, expr % before, expr % after)
    profile = local(PROFILE)
    require(parse(profile)['model'] == {k: current[0]['model'][k] for k in ('sha256', 'size')},
            'incompatible optimized profile')
    def tag(v):
        return b'parallax-' + v.lower().replace(b'.', b'') + b'-bsd-parallel-fp16-01'
    return {CATALOG: catalog, OBSERVER: observer, PROFILE: replace(profile, tag(old), tag(new))}


def reconcile(base, local, upstream):
    """Return precise replacements and a signed package inspection plan for a compatible patch."""
    old, before = patch_version(base)
    new, after = patch_version(upstream)
    require(int(new[5:]) > int(old[5:]) and before != after, 'expected a forward patch with fresh weights')
    for path in (CARD, KEY, STANDARD, NOO, WEIGHTS, HEADS + 'parallax_v4.json', HEADS + 'v4.py',
                 MODEL + 'model_catalog/parallax.json'):
        require(local(path) == base(path), 'locally modified release input ' + path)
    previous, current = release_pair(base), release_pair(upstream)
    require(previous[0]['model'] == current[0]['model'] and
            not {p['source_commit'] for p in previous} & {p['source_commit'] for p in current},
            'changed graph or reused host')
    require(digest(base(SESSION)) == digest(upstream(SESSION)) ==
            'b699312036446b4b63d0070db69a1da828a6cd0bbb36652a4ff0a330af2a050a',
            'dual protocol session changed')
    require(base(MODEL + 'model_catalog/parallax.json') == upstream(MODEL + 'model_catalog/parallax.json'),
            'camera contract changed')
    graph = parse(upstream(MODEL + 'model_catalog/parallax.json'))
    require((graph['sha256'], graph['nbytes']) == (current[0]['model']['sha256'], current[0]['model']['size']),
            'signed graph and camera spec differ')
    results = update_hosts(local, previous, current, old, new)
    old_tag, new_tag = (v[1:].replace(b'.', b'') for v in (old, new))

    def wire(data):
        data = replace(data, old, new, 2)
        for prefix in (b'carrot_parallax_v', b'carrot_springbock_noo_v8_px'):
            data = replace(data, prefix + old_tag + b'_bsd', prefix + new_tag + b'_bsd')
        return replace(data, b"WEIGHTS_SHA = '" + before + b"'", b"WEIGHTS_SHA = '" + after + b"'")

    require(wire(base(WIRE)) == upstream(WIRE), 'wire changes beyond release constants')
    results[WIRE] = replace(wire(local(WIRE)), old.lower(), new.lower())
    for path, count in ((MODEL + 'modeld.py', 1), ('tools/jetlink/test_model_library.py', 2),
                        (HEADS + 'v4.py', 2), (MODEL + 'jetlink/contracts.py', 2), (MODEL + 'jetlink/noo_v8.py', 1)):
        require(replace(base(path), old, new, count) == upstream(path), 'non-version edits to ' + path)
        if local(path) != base(path):
            results[path] = replace(local(path), old, new, count)

    def label(version, sha):
        return b'Jetson Parallax ' + version + ' · '.encode() + sha[:12] + ' · '.encode()

    results.update(update_web(base, local, upstream, label(old, before), label(new, after)))
    path = MODEL + 'parallax/README.md'
    def split(data):
        title, blank, intro, rest = data.split(b'\n', 3)
        require(not blank and title.startswith(b'# Parallax ') and intro.startswith(b'[Upstream '),
                'Parallax introduction changed structure')
        return title + b'\n\n' + intro + b'\n', rest

    header, body = split(base(path))
    next_header, next_body = split(upstream(path))
    ours, rest = split(local(path))
    require(header == ours and body == next_body and next_header.startswith(b'# Parallax ' + new + b' '),
            'overlap outside the release introduction')
    rest = replace(rest, old, new)
    results[path] = next_header + replace(rest, b'carrot_parallax_v' + old_tag + b'_bsd',
                                          b'carrot_parallax_v' + new_tag + b'_bsd', 2)
    for path, count in (('docs/carrot_parallax_guide.ko.md', 1), ('tools/n16_cutin/README.md', 5)):
        results[path] = replace(local(path), old, new, count)
    for path, content in results.items():
        if path.endswith('.py'):
            ast.parse(content)
        if path.endswith('.json'):
            parse(content)
    expected = {path: digest(upstream(path)) for path in (WIRE, SESSION, WEIGHTS, HEADS + 'v4.py')}
    return results, current, expected
