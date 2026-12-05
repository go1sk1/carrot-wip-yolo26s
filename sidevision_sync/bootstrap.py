"""Import the owner's exact CD210 Git history once; never execute that tree."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath

import merge as m

BRANCH = 'cd210-native-research'


def read_manifest(path):
    body = json.loads(path.read_text(encoding='utf-8'))
    if body['branch'] != BRANCH:
        raise m.Held('Unexpected bootstrap branch')
    for key in ('base', 'head', 'tree', 'maintenance_before'):
        m.sha(body[key])
    if not body['commits'] or len(set(body['commits'])) != len(body['commits']):
        raise m.Held('Missing or duplicate original commits')
    for commit in body['commits']:
        m.sha(commit)
    paths = set()
    for row in body['files']:
        p = PurePosixPath(row['path'])
        if p.is_absolute() or '..' in p.parts or '\\' in row['path'] or str(p) != row['path'] or row['path'] in paths:
            raise m.Held('Invalid or duplicate bootstrap file path')
        if row['mode'] not in ('100644', '100755'):
            raise m.Held('Bootstrap requires regular source files')
        paths.add(row['path'])
    if not paths:
        raise m.Held('Empty bootstrap change list')
    return body


def validate_files(repo, body):
    if not m.ancestor(repo, body['base'], body['head']):
        raise m.Held('CD210 history does not descend from the recorded baseline')
    commits = set(m.git(repo, 'rev-list', body['head'], '^'+body['base']).splitlines())
    if commits != set(body['commits']):
        raise m.Held('Original commit set differs from the handoff')
    if m.git(repo, 'rev-parse', body['head']+'^{tree}') != body['tree']:
        raise m.Held('CD210 tree differs from the handoff')
    if m.changed(repo, body['base'], body['head']) != {r['path'] for r in body['files']}:
        raise m.Held('CD210 changed paths differ from the handoff')
    for row in body['files']:
        for ref, field in ((body['base'], 'before'), (body['head'], 'sha256')):
            entry = m.entry(repo, ref, row['path'])
            if not entry:
                if row[field] is not None:
                    raise m.Held('Missing bootstrap file: '+row['path'])
                continue
            mode, kind, blob = entry.split('\t', 1)[0].split()
            if kind != 'blob' or mode != row['mode']:
                raise m.Held('Bootstrap file mode differs: '+row['path'])
            data = m.git(repo, 'cat-file', 'blob', blob, check=False)
            if data.returncode or hashlib.sha256(data.stdout).hexdigest() != row[field]:
                raise m.Held('Bootstrap file hash differs: '+row['path'])


def import_bundle(repo, bundle, body):
    if bundle.stat().st_size > 8*1024*1024 or hashlib.sha256(bundle.read_bytes()).hexdigest() != body['bundle_sha256']:
        raise m.Held('Original Git bundle checksum differs')
    repo.mkdir(parents=True, exist_ok=False)
    m.git(repo, 'init', '-q')
    m.git(repo, 'remote', 'add', 'origin', m.URL)
    m.git(repo, 'config', 'remote.origin.promisor', 'true')
    m.git(repo, 'config', 'remote.origin.partialclonefilter', 'blob:none')
    m.git(repo, 'fetch', '--no-tags', '--no-recurse-submodules', '--filter=blob:none', '--depth=512', 'origin', body['base'])
    heads = m.git(repo, 'bundle', 'list-heads', str(bundle.resolve())).splitlines()
    if heads != [body['head']+' refs/heads/'+BRANCH]:
        raise m.Held('Original bundle has unexpected heads')
    m.git(repo, 'bundle', 'verify', str(bundle.resolve()))
    m.git(repo, 'fetch', '--no-tags', '--no-recurse-submodules', str(bundle.resolve()),
          'refs/heads/'+BRANCH+':refs/remotes/bootstrap/'+BRANCH)
    if m.git(repo, 'rev-parse', 'refs/remotes/bootstrap/'+BRANCH) != body['head']:
        raise m.Held('Imported commit differs from the original device commit')
    validate_files(repo, body)


def publish_original(repo, body, askpass):
    existing = m.git(repo, 'ls-remote', '--exit-code', m.URL, 'refs/heads/'+BRANCH, check=False)
    if existing.returncode == 0:
        rows = existing.stdout.decode().splitlines()
        if len(rows) != 1 or rows[0].split()[1] != 'refs/heads/'+BRANCH:
            raise m.Held('Ambiguous public CD210 branch')
        current = m.sha(rows[0].split()[0])
        if current == body['head']:
            return {'state':'already_imported', 'head':current}
        m.git(repo, 'fetch', '--no-tags', '--no-recurse-submodules', m.URL, current)
        if m.ancestor(repo, body['head'], current):
            return {'state':'already_advanced', 'head':current}
        raise m.Held('Existing CD210 branch has unrelated history; leave it unchanged')
    if existing.returncode != 2:
        raise m.Held('Cannot read the public CD210 branch')
    if not os.environ.get('UPSTREAM_SYNC_TOKEN'):
        raise m.Held('Missing existing sync credential')
    env = dict(os.environ, GIT_ASKPASS=str(askpass.resolve()), GIT_TERMINAL_PROMPT='0')
    # A racing writer is protected by ordinary fast-forward rules. No forced
    # update, policy change, alternate credential or fallback API is used.
    m.git(repo, 'push', '--porcelain', m.URL, body['head']+':refs/heads/'+BRANCH, env=env)
    if m.tip(repo, m.URL, BRANCH) != body['head']:
        raise m.Held('Public CD210 head changed during import')
    return {'state':'imported', 'head':body['head']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    body = read_manifest(args.manifest)
    if (os.environ.get('GITHUB_REPOSITORY') != m.REPOSITORY
            or os.environ.get('GITHUB_REF') != 'refs/heads/sync-maintenance'
            or os.environ.get('GITHUB_EVENT_NAME') != 'push'
            or os.environ.get('GITHUB_EVENT_BEFORE') != body['maintenance_before']):
        raise m.Held('Original import is restricted to its one-time maintenance push')
    try:
        import_bundle(args.repo, args.bundle, body)
        result = publish_original(args.repo, body, Path(__file__).with_name('askpass.sh'))
        m.report(result, args.report)
        return 0
    except m.Held as error:
        m.report({'state':'held', 'reason':str(error), 'action':'No fallback or forced update'}, args.report)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
