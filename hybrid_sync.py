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
# Use a reviewed hybrid merge with the upstream mirror as its second parent.
RESTORED = '72ef2075190e57c55c8125fdd5960002aa91fa7c'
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


def git(repo, *args, auth=False, index=None, data=None):
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0', LC_ALL='C')
    if auth:
        env['GIT_ASKPASS'] = str(Path(__file__).with_name('askpass.sh').resolve())
    else:
        env.pop('UPSTREAM_SYNC_TOKEN', None)
    if index is not None:
        env['GIT_INDEX_FILE'] = index
    return subprocess.check_output(['git', '-C', str(repo), *args], env=env, input=data)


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


class OverlapError(ValueError):
    """Fixed review reason safe for the log. Never include candidate file contents."""


def store_unique(parts, name, value):
    if name in parts:
        raise OverlapError('Ambiguous definition')
    parts[name] = value


def python_units(data):
    """Keep each function intact, including its decorators and nested definitions."""
    # Respect Python's source encoding rules as well as the UTF-8 diff.
    module = ast.parse(data)
    if ast.dump(module) != ast.dump(ast.parse(data.decode('utf-8'))):
        raise OverlapError('Ambiguous Python source encoding')
    compile(module, '<hybrid>', 'exec', dont_inherit=True)  # validate scope rules, never execute
    parts = {}

    def visit(body, scope):
        other = []
        for node in body:
            if isinstance(node, ast.ClassDef):
                nested, node.body = node.body, []
                visit(nested, scope + (node.name,))
                name = node.name
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = node.name
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                name = node.target.id
            else:
                # Imports, control flow and dynamic bindings stay together.
                other.append(ast.dump(node))
                continue
            store_unique(parts, scope + (name,), (type(node).__name__, ast.dump(node)))
        parts[scope + ('',)] = tuple(other)

    visit(module.body, ())
    return parts


def strict_object(pairs):
    obj = {}
    for key, value in pairs:
        store_unique(obj, key, value)
    return obj


def settings_units(data):
    catalog = json.loads(data.decode(), object_pairs_hook=strict_object)
    parts = {}
    for section, identity in [('params', 'name'), ('menu', 'id')]:
        for entry in catalog.pop(section):
            # Treat a complete menu card as one unit, including all of its groups.
            key = entry[identity]
            if not isinstance(key, str) or not key:
                raise OverlapError('Missing entry name')
            store_unique(parts, (section, key), json.dumps(entry, sort_keys=True, allow_nan=False))
    parts[()] = json.dumps(catalog, sort_keys=True, allow_nan=False)
    return parts


def registry_units(data):
    rows, context = {}, []
    for line in data.decode().splitlines():
        match = re.fullmatch(r'\s*\{"([A-Za-z0-9_]+)",\s*\{[^{}]*\}\},\s*(?://.*)?', line)
        if match:
            store_unique(rows, match[1], line)
        else:
            context.append(line)
    rows[''] = tuple(context)
    return rows


def verify_units(reader, base, local, upstream, merged):
    original, custom, incoming, result = map(reader, (base, local, upstream, merged))
    if original.keys() - incoming.keys():
        raise OverlapError('Upstream removed or renamed a definition')
    expected = dict(custom)
    for key, value in incoming.items():
        if original.get(key) == value:
            continue
        if not key or (reader is python_units and key[-1] == '' and key in original):
            raise OverlapError('Unexpected change outside named definitions')
        if reader is python_units:
            if key in original and (value[0] == 'ClassDef' or value[0] != original[key][0]):
                raise OverlapError('Changed class header or definition type')
            for depth in range(1, len(key)):
                parent = key[:depth]
                if parent in original and original[parent] != custom.get(parent):
                    raise OverlapError('Changed enclosing class')
        if custom.get(key) not in (original.get(key), value):
            raise OverlapError('Both sides changed the same definition')
        expected[key] = value
    if result != expected:
        raise OverlapError('Combined definitions do not match both inputs')
    # Every retained definition must also keep its relative order on each side.
    for side in (custom, incoming):
        if [k for k in side if k in result] != [k for k in result if k in side]:
            raise OverlapError('Unexpected reordering')


def edit_ranges(repo, base, side, lines):
    """Read zero-context ranges from two blob IDs, independent of checkout attributes."""
    diff = git(repo, 'diff', '--no-color', '--no-ext-diff', '--no-textconv', '--no-indent-heuristic',
               '--unified=0', base, side, '--')
    for match in re.finditer(rb'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@', diff, re.M):
        first, count, start, added = map(int, match.groups(b'1'))
        first -= int(count > 0)
        start -= int(added > 0)
        yield first, first + count, tuple(lines[start:start + added])


def combine(lines, edits):
    result, cursor = [], 0
    for start, end, replacement in edits:
        if start < cursor or end > len(lines):
            raise OverlapError('Overlapping replacements')
        result.extend(lines[cursor:start])
        result.extend(replacement)
        cursor = end
    result.extend(lines[cursor:])
    return b''.join(result)


def resolve_overlap(repo, path, ours, theirs):
    """Return the exact diff-tree record for a verified three-way edit, or hold."""
    before, mode, base, local, action = ours.split()
    prior, newmode, old, upstream, op = theirs.split()
    if (action != b'M' or op != b'M' or before != prior or before != b':' + mode or
            mode != newmode or mode not in (b'100644', b'100755') or base != old):
        raise OverlapError('Not a regular edit')
    name = path.decode()
    if len(path) > 240 or not re.fullmatch(r'[a-zA-Z0-9_./-]+', name):
        raise OverlapError('Unusual path')
    if name == REGISTRY:
        reader = registry_units
    elif name == SETTINGS:
        reader = settings_units
    elif name.endswith('.py') and name.startswith(('openpilot/', 'tools/', 'third_party/jetlink/')):
        reader = python_units
    elif name.startswith('docs/') and name.endswith('.md'):
        reader = None
    else:
        raise OverlapError('Unsupported file type')

    ids = [oid(x) for x in (base, local, upstream)]
    if any(int(git(repo, 'cat-file', '-s', sha)) > 1024 * 1024 for sha in ids):
        raise OverlapError('Oversized file')
    data = [git(repo, 'cat-file', 'blob', sha) for sha in ids]
    edits = []
    lines = data[0].splitlines(keepends=True)
    for sha, content in zip(ids, data):
        content.decode('utf-8')
        if b'\0' in content or b'\r' in content or not content.endswith(b'\n'):
            raise OverlapError('Expected newline-terminated UTF-8')
        if sha != ids[0]:
            patch = list(edit_ranges(repo, ids[0], sha, content.splitlines(keepends=True)))
            if combine(lines, patch) != content:
                raise OverlapError('Incomplete patch')
            edits.append(patch)
    left, right = edits
    # A shared insertion point is only safe when distinct named units can be checked.
    both = set(left) & set(right)
    if reader is None and {a for a, b, _ in left if a == b} & {a for a, b, _ in right if a == b}:
        raise OverlapError('Ambiguous document ordering')
    ordered = sorted(left + [edit for edit in right if edit not in both], key=lambda h: h[:2])
    merged = combine(lines, ordered)
    if len(merged) > 1024 * 1024 or re.search(rb'^(<<<<<<<|=======|>>>>>>>)(?: |$)', merged, re.M):
        raise OverlapError('Invalid merge output')
    if reader:
        verify_units(reader, *data, merged)
    sha = oid(git(repo, 'hash-object', '-w', '--stdin', data=merged))
    return b' '.join((before, mode, base, sha.encode(), action))


def merge_checked(repo, base, target, source, expected, resolved):
    try:
        raw = git(repo, 'merge-tree', '--write-tree', '--name-only', '--no-messages', '-z', target, source)
    except subprocess.CalledProcessError as exc:
        if exc.returncode != 1:
            raise
        raw = exc.output
        if not raw.rstrip(b'\0').count(b'\0'):
            raise ProtectionError('Git reported a conflict without a path') from exc
    root, *conflicts = raw.rstrip(b'\0').split(b'\0')
    result = oid(root)
    if conflicts:
        if not set(conflicts) <= resolved.keys():
            raise ProtectionError('Unexpected structural conflict in Git merge')
        # Replace only known conflict entries in a disposable index. Never check out candidate code.
        with tempfile.TemporaryDirectory() as temp:
            index = str(Path(temp) / 'index')
            git(repo, 'read-tree', result, index=index)
            records = []
            for path in conflicts:
                _, mode, _, sha, _ = resolved[path].split()
                records.append(mode + b' ' + sha + b'\t' + path + b'\0')
            git(repo, 'update-index', '-z', '--index-info', index=index, data=b''.join(records))
            # Unrelated blobs may be absent in a blob:none fetch. Only the freshly
            # written blobs above are substituted, and we check every tree entry below.
            result = oid(git(repo, 'write-tree', '--missing-ok', index=index))
    if changes(repo, base, result) != expected:
        raise ProtectionError('Git merge differs from the independently verified edits or file modes')
    return result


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
    resolved = {}
    ours = changes(repo, base, target)
    theirs = changes(repo, base, source)
    # If upstream adopted a hybrid file verbatim, it disappears from the local
    # diff. Do not silently let a later upstream change replace or delete it.
    reviewed = changes(repo, RESTORED + '^2', RESTORED)
    converged = (theirs.keys() - ours.keys()) & reviewed.keys()
    overlap = ours.keys() & theirs.keys()
    conflicts = sorted(k for k in overlap if ours[k] != theirs[k])
    if conflicts or converged:
        if len(conflicts) + len(converged) > 50:
            raise ProtectionError('Review bulk overlap of more than 50 files')
        held = {path: 'Upstream changed a previously adopted hybrid file' for path in sorted(converged)}
        for path in conflicts:
            try:
                resolved[path] = resolve_overlap(repo, path, ours[path], theirs[path])
            except OverlapError as exc:
                held[path] = str(exc)
            except (ValueError, SyntaxError, KeyError, TypeError, AttributeError, RecursionError):
                # Parser errors can quote arbitrary strings from the incoming source.
                held[path] = 'Invalid or ambiguous content'
        if held:
            # Include every affected area even when a protected HUD file also changed.
            # Quote untrusted paths so a filename cannot add a runner command or a new line.
            protected = any(path.encode() in held for path in PROTECTED)
            reason = 'Hybrid protection (includes ATC/vturn protection paths)' if protected else 'Hybrid protection'
            paths = [json.dumps(k.decode('utf-8', 'surrogateescape')) + ' (' + detail + ')'
                     for k, detail in held.items()]
            raise ProtectionError(f'{reason}: review {len(held)} overlapping file(s), {len(resolved)} auto-merged '
                                  f'({target[:12]} vs {source[:12]}): ' + ', '.join(paths))
    if not ours:
        result = tree(repo, source)
    else:
        result = merge_checked(repo, base, target, source, {**theirs, **ours, **resolved}, resolved)
    protect(repo, result)
    report = {'state': 'candidate', 'source': source, 'target': target, 'tree': result}
    if resolved:
        report['auto_merged'] = [path.decode() for path in resolved]
    return report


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
