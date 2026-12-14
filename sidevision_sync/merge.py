"""Trusted merge/publish controller. Never executes code from the merged tree.

The validation runner is a separate, unprivileged GitHub job. The publisher
reconstructs its tree, checks both public tips again and uses a non-force push.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
import sys

REPOSITORY = 'go1sk1/carrot-wip-yolo26s'
URL = 'https://github.com/' + REPOSITORY + '.git'
UPSTREAM_URL = 'https://github.com/ajouatom/openpilot.git'
SOURCE = 'carrot-wip'
TARGET = 'carrot-wip-hybrid'
# Last verified split release before the rename. This includes the original CD210 history.
TARGET_BASELINES = {TARGET: '017059628f54e95b84d6703785407f34781170c2'}
BASELINE_SOURCE = '66a728aee7393cac5cf8188ecb82279dfb8aa0ae'
HEX = re.compile(r'[0-9a-f]{40}\Z')
SPARSE = '''/*
!/*/
/openpilot/
/opendbc_repo/
/msgq_repo/
/rednose_repo/
/tinygrad_repo/tinygrad/
/teleoprtc_repo/teleoprtc/
/tools/jetlink/
/tools/sidevision_track/
/site_scons/site_tools/
/tools/signal_validation/
/tools/native_cpu/
/third_party/jetlink/
!*.onnx
/openpilot/selfdrive/modeld/models/driving_supercombo.onnx
!*.thneed
!*.dlc
!*.mp4
!*.hevc
!*.rlog
!*.pkl
!*.pt
!*.bin
!*.a
!*.so
!*.o
'''


class Held(RuntimeError):
    """Keep the previously published target unchanged."""


def git(repo, *args, check=True, env=None, timeout=240):
    process = subprocess.run(
        ['git', '-c', 'core.hooksPath=/dev/null', '-c', 'commit.gpgSign=false',
         '-c', 'merge.renormalize=false', '-c', 'credential.helper=',
         '-C', str(repo), *args], capture_output=True, env=env, timeout=timeout)
    if check and process.returncode:
        # Never print a credential, complete environment or credential helper.
        raise Held('git ' + args[0] + ' failed: ' + process.stderr.decode('utf-8', 'replace')[-3000:])
    return process if not check else process.stdout.decode('utf-8').strip()


def sha(value):
    if not isinstance(value, str) or not HEX.fullmatch(value):
        raise Held('Invalid SHA in merge contract')
    return value


def target_branch(value):
    if value not in TARGET_BASELINES:
        raise Held('Only explicitly configured custom branches can be updated')
    return value


def tip(repo, url, branch):
    rows = git(repo, 'ls-remote', '--exit-code', url, 'refs/heads/' + branch).splitlines()
    if len(rows) != 1 or rows[0].split()[1] != 'refs/heads/' + branch:
        raise Held('Missing or ambiguous remote branch: ' + branch)
    return sha(rows[0].split()[0])


def ancestor(repo, older, newer):
    result = git(repo, 'merge-base', '--is-ancestor', sha(older), sha(newer), check=False)
    if result.returncode not in (0, 1):
        raise Held('Cannot prove ancestry; history is incomplete')
    return result.returncode == 0


def changed(repo, before, after):
    data = git(repo, 'diff', '--name-only', '-z', before, after)
    return set(data.split('\0')) - {''}


def entry(repo, tree, path):
    # Literal pathspecs also protect unusual filenames from wildcard matching.
    return git(repo, 'ls-tree', '-z', tree, '--', ':(literal)' + path)


def blob_lines(repo, tree, path):
    row = entry(repo, tree, path)
    if not row:
        return Counter()
    meta = row.split('\t', 1)[0].split()
    if meta[:2] != ['100644', 'blob'] and meta[:2] != ['100755', 'blob']:
        raise Held('Overlapping non-regular file requires review: ' + path)
    raw = git(repo, 'cat-file', 'blob', meta[2], check=False)
    if raw.returncode or b'\0' in raw.stdout or len(raw.stdout) > 2_000_000:
        raise Held('Overlapping binary/large file requires review: ' + path)
    try:
        return Counter(line.strip() for line in raw.stdout.decode('utf-8').splitlines() if line.strip())
    except UnicodeError as error:
        raise Held('Overlapping non-UTF8 file requires review: ' + path) from error


def preservation(repo, base, source, target, tree):
    custom, incoming = changed(repo, base, target), changed(repo, base, source)
    exact, overlap = [], []
    for path in sorted(custom - incoming):
        if entry(repo, target, path) != entry(repo, tree, path):
            raise Held('Custom feature changed unexpectedly: ' + path)
        exact.append(path)
    for path in sorted(incoming - custom):
        if entry(repo, source, path) != entry(repo, tree, path):
            raise Held('Upstream-only change was not retained: ' + path)
    for path in sorted(custom & incoming):
        if entry(repo, target, path) == entry(repo, source, path):
            continue
        old, ours, theirs, merged = [blob_lines(repo, ref, path) for ref in (base, target, source, tree)]
        # Retain BOTH additions and removals from the custom delta, and the
        # upstream delta. Ambiguous overlapping edits require human review.
        for required, observed in ((ours-old, merged-theirs), (old-ours, theirs-merged),
                                   (theirs-old, merged-ours), (old-theirs, ours-merged)):
            if required - observed:
                raise Held('Overlapping feature delta requires review: ' + path)
        overlap.append(path)
    return {'custom_files_exact': exact, 'overlap_deltas_retained': overlap,
            'upstream_only_files': sorted(incoming - custom)}


def merge_candidate(repo, source, target, enforce_baseline=True, branch=TARGET):
    branch = target_branch(branch)
    source, target = sha(source), sha(target)
    if enforce_baseline:
        for expected, current in ((TARGET_BASELINES[branch], target), (BASELINE_SOURCE, source)):
            if not ancestor(repo, expected, current):
                raise Held('Verified history was reset; manual review required')
    base = sha(git(repo, 'merge-base', source, target))
    if ancestor(repo, source, target):
        tree, state = sha(git(repo, 'rev-parse', target + '^{tree}')), 'unchanged'
    else:
        result = git(repo, 'merge-tree', '--write-tree', target, source, check=False)
        if result.returncode:
            # No ours/theirs strategy, reset, commit, branch update or retry.
            raise Held('Merge conflict: ' + result.stdout.decode('utf-8', 'replace')[-4000:])
        tree, state = sha(result.stdout.decode().splitlines()[0]), 'candidate'
    guard = preservation(repo, base, source, target, tree)
    return {'source': source, 'target': target, 'tree': tree, 'base': base, 'state': state,
            'branch': branch, 'preservation': guard}


def fetch_repo(path, branch=TARGET):
    branch = target_branch(branch)
    path.mkdir(parents=True, exist_ok=False)
    git(path, 'init', '-q')
    git(path, 'remote', 'add', 'origin', URL)
    git(path, 'config', 'remote.origin.promisor', 'true')
    git(path, 'config', 'remote.origin.partialclonefilter', 'blob:none')
    # Bounded history, deepen only if the fixed verified ancestors are absent.
    refs = [f'+refs/heads/{b}:refs/remotes/origin/{b}' for b in (SOURCE, branch)]
    git(path, 'fetch', '--filter=blob:none', '--no-tags', '--no-recurse-submodules', '--depth=512', 'origin', *refs)
    for depth in (0, 2048, 8192):
        if depth:
            git(path, 'fetch', '--filter=blob:none', '--no-tags', '--no-recurse-submodules', '--deepen='+str(depth), 'origin', *refs)
        if all(git(path, 'cat-file', '-e', x+'^{commit}', check=False).returncode == 0
               for x in (TARGET_BASELINES[branch], BASELINE_SOURCE)):
            return
    raise Held('Cannot find verified history in bounded fetch')


def prepare(repo, checkout=False, branch=TARGET):
    branch = target_branch(branch)
    fetch_repo(repo, branch)
    source = sha(git(repo, 'rev-parse', 'refs/remotes/origin/'+SOURCE))
    target = sha(git(repo, 'rev-parse', 'refs/remotes/origin/'+branch))
    if tip(repo, UPSTREAM_URL, SOURCE) != source:
        raise Held('Fork source differs from upstream; wait for the next mirror run')
    result = merge_candidate(repo, source, target, branch=branch)
    if checkout and (result['state'] == 'candidate' or os.environ.get('GITHUB_EVENT_NAME') != 'schedule'):
        config_dir = repo/'.git/info'
        config_dir.mkdir(exist_ok=True)
        (config_dir/'sparse-checkout').write_text(SPARSE, encoding='utf-8')
        git(repo, 'config', 'core.sparseCheckout', 'true')
        git(repo, 'config', 'core.sparseCheckoutCone', 'false')
        commit = make_commit(repo, result)
        git(repo, 'checkout', '--detach', commit)
    return result


def make_commit(repo, result):
    if result['state'] == 'unchanged':
        return result['target']
    env = dict(os.environ, GIT_AUTHOR_NAME='Sidevision upstream sync',
               GIT_AUTHOR_EMAIL='sidevision-sync@users.noreply.github.com',
               GIT_COMMITTER_NAME='Sidevision upstream sync',
               GIT_COMMITTER_EMAIL='sidevision-sync@users.noreply.github.com')
    return sha(git(repo, 'commit-tree', result['tree'], '-p', result['target'], '-p', result['source'],
                   '-m', 'Merge verified carrot-wip updates into '+target_branch(result['branch'])+'\n\nUpstream: '+result['source'], env=env))


def verify_contract(actual, expected):
    if target_branch(actual['branch']) != target_branch(expected['branch']):
        raise Held('Validated target branch differs from publication target')
    for name in ('source', 'target', 'tree'):
        if sha(actual[name]) != sha(expected[name]):
            raise Held('Validated '+name+' changed; keep target and retry next schedule')
    if expected['state'] not in ('candidate','unchanged') or actual['state'] != expected['state']:
        raise Held('No matching validated candidate to publish')


def publish(repo, expected, askpass, branch=TARGET):
    branch = target_branch(branch)
    if target_branch(expected['branch']) != branch:
        raise Held('Validation belongs to a different target branch')
    actual = prepare(repo, checkout=False, branch=branch)
    verify_contract(actual, expected)
    commit = make_commit(repo, actual)
    for url, checked_branch, expected_sha in ((URL, branch, actual['target']), (URL, SOURCE, actual['source']),
                                             (UPSTREAM_URL, SOURCE, actual['source'])):
        if tip(repo, url, checked_branch) != expected_sha:
            raise Held('Branch changed before publication; defer to next run')
    if not os.environ.get('UPSTREAM_SYNC_TOKEN'):
        raise Held('Missing existing sync credential; no changes made')
    env = dict(os.environ, GIT_ASKPASS=str(askpass.resolve()), GIT_TERMINAL_PROMPT='0')
    # A normal push must descend from the old target. A concurrent writer makes
    # it non-fast-forward; there is no force push or fallback API.
    git(repo, 'push', '--porcelain', URL, commit+':refs/heads/'+branch, env=env)
    if tip(repo, URL, branch) != commit:
        raise Held('Post-push tip changed; inspect the published commit')
    actual['published_commit'] = commit
    actual['publication'] = 'merged' if actual['state'] == 'candidate' else 'already_current_verified'
    return actual


def report(body, path):
    path.write_text(json.dumps(body, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(body, ensure_ascii=False))
    summary = os.environ.get('GITHUB_STEP_SUMMARY')
    if summary:
        with open(summary, 'a', encoding='utf-8') as stream:
            stream.write('\n## Sidevision automatic merge\n\n```json\n'+json.dumps(body,ensure_ascii=False,indent=2)+'\n```\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'publish'])
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--checkout', action='store_true')
    parser.add_argument('--branch', choices=sorted(TARGET_BASELINES), default=TARGET)
    args = parser.parse_args()
    if os.environ.get('GITHUB_REPOSITORY') != REPOSITORY or os.environ.get('GITHUB_REF') != 'refs/heads/sync-maintenance':
        raise Held('This controller only runs on the trusted sync-maintenance branch')
    try:
        if args.mode == 'prepare':
            body = prepare(args.repo, args.checkout, branch=args.branch)
        else:
            expected = {k: os.environ.get('VALIDATED_'+k.upper(), '') for k in ('source','target','tree','state','branch')}
            body = publish(args.repo, expected, Path(__file__).with_name('askpass.sh'), branch=args.branch)
        report(body, args.report)
        if args.mode == 'prepare' and os.environ.get('GITHUB_OUTPUT'):
            with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as out:
                for k in ('source','target','tree','state','branch'): out.write(k+'='+body[k]+'\n')
        return 0
    except (Held, subprocess.TimeoutExpired) as error:
        report({'state':'held', 'reason':str(error),
                'publication_mode':args.mode == 'publish',
                'action':'Inspect the failure; no fallback or force update will be attempted'}, args.report)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
