"""Keep carrot-wip-hybrid on the clean upstream lineage without checking out candidate code."""
import argparse
import ast
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

REPO = 'go1sk1/carrot-wip-yolo26s'
ORIGIN = 'https://github.com/' + REPO + '.git'
UPSTREAM = 'https://github.com/ajouatom/openpilot.git'
SOURCE, TARGET = 'carrot-wip', 'carrot-wip-hybrid'
BASE = 'c05440c4f45ce72fc77c1cca6fdf06f3070c8807'
RESET = '45a8547219c265be372a825dfa6bdec00aedd4ba'

# Trusted reference, independent of both moving branch tips. Never import candidate code.
# Preserves the 319d1463 ATC and vturn code and adds the reviewed web/USB HUD helper.
RESTORED = '0d0f568a3b97f3c26b7a39619af06369e56c36c3'
REGISTRY = 'openpilot/common/params_keys.h'
SETTINGS = 'openpilot/selfdrive/carrot_settings.json'
DESIRE = 'openpilot/selfdrive/controls/lib/desire_helper.py'
LABELS = 'openpilot/selfdrive/carrot/deceleration_source.py'
HUD = 'openpilot/selfdrive/ui/onroad/hud_renderer.py'
MICI = 'openpilot/selfdrive/ui/mici/onroad/hud_renderer.py'
PROTECTED = (REGISTRY, SETTINGS, DESIRE, LABELS, HUD, MICI)
ATC_MENU = {
    'AtcPreLaneChange': ('ATC_GENERAL',),
    'VehicleNaviAtcPreLaneChange': ('ATC_VNAVI', 'VNAVI_TBT'),
}


class ProtectionError(ValueError):
    """Review this change before permitting a hybrid publication."""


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


def protected_blobs(repo, rev):
    blobs = {}
    for record in git(repo, 'ls-tree', '-z', rev, '--', *PROTECTED).split(b'\0'):
        if record:
            meta, path = record.split(b'\t', 1)
            mode, kind, sha = meta.split()
            if (mode, kind) == (b'100644', b'blob'):
                blobs[path.decode()] = oid(sha)
    missing = set(PROTECTED) - blobs.keys()
    if missing:
        raise ProtectionError('ATC/vturn protection: missing or non-regular file ' + ', '.join(sorted(missing)))
    return blobs


def atc_settings(text):
    data = json.loads(text)
    [card] = [item for item in data['menu'] if item['id'] == 'ATC']
    selected = {}
    for key, groups in ATC_MENU.items():
        group = card
        for name in groups:
            [group] = [item for item in group['groups'] if item['id'] == name]
        if group['params'].count(key) != 1:
            raise ValueError('Missing or duplicate ATC menu entry')
        [setting] = [item for item in data['params'] if item['name'] == key]
        selected[key] = setting
    return selected


def protected_parts(path, text):
    """Compare just the reviewed portions when the surrounding file has evolved."""
    if path == SETTINGS:
        return atc_settings(text)
    if path == REGISTRY:
        return [line.strip() for line in text.splitlines() if any(f'"{key}"' in line for key in ATC_MENU)]

    module = ast.parse(text)
    if path == LABELS:
        # Includes the slot list, vturn label mapping and source normalization.
        return ast.dump(module)
    if path == DESIRE:
        owner = 'DesireHelper'
        methods = {'__init__', '_update_params_periodic', '_atc_pre_lane_direction', '_city_pre_lane_direction',
                   '_update_atc_blinker', 'update'}
        constants = {'ATC_DASHED_CONFIRM_S', 'ATC_PRE_LANE_SOLID_HOLD_S', 'ATC_PRE_LANE_MAX_DIST_M',
                     'CITY_PRE_LANE_MAX_DIST_M', 'ATC_LANE_CHANGE_TYPES'}
    else:
        owner = 'HudRenderer'
        methods = {'_draw_carrot_speed_panel' if path == HUD else '_draw_set_speed'}
        constants = {'CURVE_SLOT_LABELS'}
    [cls] = [node for node in module.body if isinstance(node, ast.ClassDef) and node.name == owner]
    parts = [ast.dump(node) for node in cls.body if getattr(node, 'name', None) in methods]
    for node in module.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and any(
                isinstance(v, ast.Name) and isinstance(v.ctx, ast.Store) and v.id in constants for v in ast.walk(node)):
            parts.append(ast.dump(node))
        if path in (HUD, MICI):
            if isinstance(node, ast.ClassDef) and node.name == 'SetSpeedOverride':
                parts.append(ast.dump(node))
            if isinstance(node, ast.ImportFrom):
                parts.extend((node.level, node.module, alias.asname) for alias in node.names if alias.name in constants)
    return parts


def read_protected(repo, path, sha):
    if int(git(repo, 'cat-file', '-s', sha)) > 1024 * 1024:
        raise ValueError('Oversized protected file')
    return protected_parts(path, git(repo, 'cat-file', 'blob', sha).decode())


def protect(repo, rev):
    expected = protected_blobs(repo, RESTORED)
    actual = protected_blobs(repo, rev)
    for path in PROTECTED:
        if actual[path] == expected[path]:
            continue
        try:
            if read_protected(repo, path, actual[path]) == read_protected(repo, path, expected[path]):
                continue
        except (ValueError, SyntaxError, KeyError, TypeError, AttributeError, RecursionError):
            raise ProtectionError('ATC/vturn protection: invalid content in ' + path) from None
        raise ProtectionError('ATC/vturn protection: review changes in ' + path)


def plan(repo, source, target, base_sha=BASE, reset_sha=RESET):
    for old, new in [(base_sha, source), (reset_sha, target), (base_sha, reset_sha)]:
        git(repo, 'merge-base', '--is-ancestor', old, new)
    if tree(repo, reset_sha) != tree(repo, base_sha):
        raise ValueError('Reset anchor is not the original source tree')
    base = oid(git(repo, 'merge-base', '--all', source, target))
    git(repo, 'merge-base', '--is-ancestor', base_sha, base)
    current = tree(repo, target)
    # Check even an unchanged head or a reset to an upstream-identical tree.
    protect(repo, current)
    if base == source:
        return {'state': 'unchanged', 'source': source, 'target': target, 'tree': current}
    if current == tree(repo, base):
        result = tree(repo, source)
    else:
        ours = changes(repo, base, target)
        theirs = changes(repo, base, source)
        overlap = set(ours) & set(theirs)
        conflicts = sorted(k for k in overlap if ours[k] != theirs[k])
        if conflicts:
            # Include every affected area even when a protected HUD file also changed.
            # Quote untrusted paths so a filename cannot add a runner command or a new line.
            protected = any(path.encode() in conflicts for path in PROTECTED)
            reason = 'ATC/vturn protection' if protected else 'Hybrid protection'
            paths = [json.dumps(k.decode('utf-8', 'surrogateescape')) for k in conflicts[:50]]
            if len(conflicts) > len(paths):
                paths.append(f'... and {len(conflicts) - len(paths)} more')
            raise ProtectionError(f'{reason}: review {len(conflicts)} overlapping file(s) '
                                  f'({target[:12]} vs {source[:12]}): ' + ', '.join(paths))
        result = oid(git(repo, 'merge-tree', '--write-tree', target, source))
        if changes(repo, base, result) != {**theirs, **ours}:
            raise ValueError('Unexpected additions, removals or file modes')
    protect(repo, result)
    return {'state': 'candidate', 'source': source, 'target': target, 'tree': result}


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
    protect(repo, result)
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
        try:
            report = inspect(repo)
            report['atc_vturn_reference'] = RESTORED
            if args.publish:
                verified = json.loads(os.environ['VERIFIED_PLAN'])
                report['published'] = publish(repo, report, verified)
        except ProtectionError as exc:
            if 'GITHUB_STEP_SUMMARY' in os.environ:
                with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as out:
                    out.write(f'## Hybrid publication blocked\n\n    {exc}\n')
            raise SystemExit(str(exc)) from None
        print('ATC and vturn checks passed for both HUDs and ATC profiles against ' + RESTORED)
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
