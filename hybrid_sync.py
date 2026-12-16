"""Keep carrot-wip-hybrid on the clean upstream lineage without checking out candidate code."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

REPO = 'go1sk1/carrot-wip-yolo26s'
ORIGIN = 'https://github.com/' + REPO + '.git'
UPSTREAM = 'https://github.com/ajouatom/openpilot.git'
SOURCE, TARGET = 'carrot-wip', 'carrot-wip-hybrid'
BASE = 'c05440c4f45ce72fc77c1cca6fdf06f3070c8807'
RESET = '45a8547219c265be372a825dfa6bdec00aedd4ba'


def git(repo, *args, auth=False):
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0', LC_ALL='C')
    if auth:
        env['GIT_ASKPASS'] = str(Path(__file__).with_name('askpass.sh').resolve())
    else:
        env.pop('UPSTREAM_SYNC_TOKEN', None)
    return subprocess.check_output(['git', '-C', str(repo), *args], env=env)


def oid(b):
    s = b.decode('ascii').strip()
    if not re.fullmatch('[a-f0-9]{40}', s):
        raise ValueError('Invalid object ID')
    return s


def tip(repo, url, branch):
    ref = 'refs/heads/' + branch
    raw, name = git(repo, 'ls-remote', '--exit-code', '--refs', url, ref).split()
    if name.decode() != ref:
        raise ValueError('Unexpected ref')
    return oid(raw)


def tree(repo, rev):
    return oid(git(repo, 'rev-parse', rev + '^{tree}'))


def changes(repo, base, rev):
    data = git(repo, 'diff-tree', '-r', '--no-commit-id', '--no-renames',
               '--raw', '--no-abbrev', '-z', base, rev).split(b'\0')
    return {p: header for header, p in zip(data[::2], data[1::2])}


def plan(repo, source, target, base_sha=BASE, reset_sha=RESET):
    for old, new in [(base_sha, source), (reset_sha, target), (base_sha, reset_sha)]:
        git(repo, 'merge-base', '--is-ancestor', old, new)
    if tree(repo, reset_sha) != tree(repo, base_sha):
        raise ValueError('Reset anchor is not the original source tree')
    base = oid(git(repo, 'merge-base', '--all', source, target))
    git(repo, 'merge-base', '--is-ancestor', base_sha, base)
    current = tree(repo, target)
    if base == source:
        return dict(state='unchanged', source=source, target=target, tree=current)
    if current == tree(repo, base):
        result = tree(repo, source)
    else:
        ours = changes(repo, base, target)
        theirs = changes(repo, base, source)
        overlap = set(ours) & set(theirs)
        if any(ours[k] != theirs[k] for k in overlap):
            raise ValueError('A customized file changed upstream. Review before merging.')
        result = oid(git(repo, 'merge-tree', '--write-tree', target, source))
        if changes(repo, base, result) != {**theirs, **ours}:
            raise ValueError('Unexpected additions, removals or file modes')
    return dict(state='candidate', source=source, target=target, tree=result)


def inspect(repo):
    git(repo, 'init', '-q', '--bare')
    git(repo, 'remote', 'add', 'origin', ORIGIN)
    git(repo, 'config', 'remote.origin.promisor', 'true')
    git(repo, 'config', 'remote.origin.partialclonefilter', 'blob:none')
    git(repo, 'fetch', '-q', '--filter=blob:none', '--no-tags', '--no-recurse-submodules',
        'origin', *['refs/heads/' + b + ':refs/remotes/origin/' + b for b in (SOURCE, TARGET)])
    source, target = [oid(git(repo, 'rev-parse', 'refs/remotes/origin/' + b)) for b in (SOURCE, TARGET)]
    if tip(repo, UPSTREAM, SOURCE) != source:
        raise ValueError('Mirror is behind or upstream moved. Retry after mirror sync.')
    return plan(repo, source, target)


def publish(repo, actual, expected):
    if actual != expected or actual['state'] != 'candidate':
        raise ValueError('The checked candidate changed or is absent')
    source, target, result = (actual[k] for k in ('source', 'target', 'tree'))
    commit = oid(git(repo, '-c', 'user.name=Carrot upstream sync', '-c',
                     'user.email=41898282+github-actions[bot]@users.noreply.github.com',
                     'commit-tree', result, '-p', target, '-p', source, '-m',
                     'Sync ajouatom/carrot-wip ' + source[:12] + ' into ' + TARGET))
    if (tip(repo, UPSTREAM, SOURCE), tip(repo, ORIGIN, SOURCE), tip(repo, ORIGIN, TARGET)) != (source, source, target):
        raise ValueError('Source or destination advanced during verification')
    git(repo, 'push', '--porcelain', ORIGIN, commit + ':refs/heads/' + TARGET, auth=True)
    if tip(repo, ORIGIN, TARGET) != commit:
        raise ValueError('Published head readback mismatch')
    return commit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    if os.environ.get('GITHUB_REPOSITORY') != REPO or os.environ.get('GITHUB_REF') != 'refs/heads/sync-maintenance':
        raise SystemExit('Unexpected workflow repository or branch')
    with tempfile.TemporaryDirectory(prefix='hybrid-bare-') as repo:
        report = inspect(repo)
        if args.publish:
            verified = json.loads(os.environ['VERIFIED_PLAN'])
            report['published'] = publish(repo, report, verified)
        data = json.dumps(report, separators=(',', ':'))
        print(data)
        if 'GITHUB_OUTPUT' in os.environ:
            with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as out:
                out.write('plan=' + data + '\nstate=' + report['state'] + '\n')
        if 'GITHUB_STEP_SUMMARY' in os.environ:
            with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as out:
                out.write('## carrot-wip-hybrid\n\n' + data + '\n')


if __name__ == '__main__':
    main()
