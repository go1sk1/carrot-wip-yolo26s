"""Keep carrot-wip-hybrid on the clean upstream lineage without checking out candidate code."""
import argparse
import ast
import json
from functools import lru_cache
import os
import re
import subprocess
import tempfile
import tarfile
from pathlib import Path

import parallax_sync as px

REPO = 'go1sk1/carrot-wip-yolo26s'
ORIGIN = 'https://github.com/' + REPO + '.git'
UPSTREAM = 'https://github.com/ajouatom/openpilot.git'
SOURCE, TARGET = 'carrot-wip', 'carrot-wip-hybrid'
BASE = 'c05440c4f45ce72fc77c1cca6fdf06f3070c8807'
RESET = '45a8547219c265be372a825dfa6bdec00aedd4ba'

# Trusted reference, independent of both moving branch tips. Never import candidate code.
# Use a reviewed hybrid merge with the upstream mirror as its second parent.
RESTORED = 'd2c68f3235e5234dec6d0454055d594fc6d5f382'
REGISTRY = 'openpilot/common/params_keys.h'
SETTINGS = 'openpilot/selfdrive/carrot_settings.json'
DESIRE = 'openpilot/selfdrive/controls/lib/desire_helper.py'
LABELS = 'openpilot/selfdrive/carrot/deceleration_source.py'
HUD = 'openpilot/selfdrive/ui/onroad/hud_renderer.py'
MICI = 'openpilot/selfdrive/ui/mici/onroad/hud_renderer.py'
LAUNCH = 'launch_chffrplus.sh'
SCHEMA = 'openpilot/cereal/log.capnp'
FEATURES = 'openpilot/selfdrive/carrot/server/features/__init__.py'
PROCESSES = 'openpilot/system/manager/process_config.py'
N16_RELEASE = 'openpilot/selfdrive/modeld/jetlink/host_release.json'
SPRING_RELEASE = 'openpilot/selfdrive/modeld/model_catalog/springbock-release.json'
PARALLAX_RELEASES = {
    'openpilot/selfdrive/modeld/model_catalog/parallax-release.json': 'PARALLAX_HOST',
    'openpilot/selfdrive/modeld/model_catalog/noo-release.json': 'NOO_V8_HOST',
}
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


def feature_units(module):
    """Treat each feature import and its matching register(app) call as ordered entries."""
    parts, imports, calls = {}, set(), set()
    for node in module.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module is None:
            for alias in node.names:
                if alias.asname or alias.name in ('*', 'web', 'app', 'register_all'):
                    raise OverlapError('Unexpected feature import')
                imports.add(alias.name)
                store_unique(parts, ('import', alias.name), ast.dump(alias))
        elif isinstance(node, ast.FunctionDef) and node.name == 'register_all':
            body, node.body = node.body, []
            store_unique(parts, (), ast.dump(node))
            for stmt in body:
                match stmt:
                    case ast.Expr(ast.Call(func=ast.Attribute(value=ast.Name(id=name), attr='register'),
                                           args=[ast.Name(id='app')], keywords=[])):
                        calls.add(name)
                        store_unique(parts, ('register', name), ast.dump(stmt))
                    case _:
                        raise OverlapError('Unexpected feature registration')
        elif (isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == 'aiohttp'
              and len(node.names) == 1 and node.names[0].name == 'web' and not node.names[0].asname):
            store_unique(parts, ('import', 'web'), ast.dump(node))
        else:
            raise OverlapError('Unexpected feature registry structure')
    if not imports or imports != calls or ('import', 'web') not in parts or () not in parts:
        raise OverlapError('Unpaired feature import or registration')
    return parts


def process_units(parts, node):
    """Keep every process constructor, command, predicate and flag together."""
    if not isinstance(node.value, ast.List) or not node.value.elts:
        raise OverlapError('Unexpected process list')
    entries, node.value.elts = node.value.elts, []
    for item in entries:
        match item:
            case ast.Call(func=ast.Name(id=kind), args=[ast.Constant(value=str(name)), *_]) if name and kind in (
                    'PythonProcess', 'NativeProcess', 'DaemonProcess', 'CutinObserverProcess'):
                store_unique(parts, ('<process>', name), ('Call', ast.dump(item)))
            case _:
                raise OverlapError('Ambiguous process name or constructor')


def fixture_extension(name, base, local, upstream, merged):
    """Only allow new constant mock attributes, leaving the complete local fixture intact."""
    def fixture(data):
        for node in ast.parse(data).body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return node

    original, custom, incoming, result = map(fixture, (base, local, upstream, merged))
    if not all((original, custom, incoming, result)):
        return False
    if not any(isinstance(d, ast.Attribute) and d.attr == 'fixture' and isinstance(d.value, ast.Name)
               and d.value.id == 'pytest' for d in original.decorator_list):
        return False
    # A replacement or a use of an existing attribute cannot be mistaken for an addition.
    existing = {n.attr for f in (original, custom) for n in ast.walk(f) if isinstance(n, ast.Attribute)}

    def strip(node):
        kept, additions, bound = [], {}, set()
        for stmt in node.body:
            match stmt:
                case ast.Assign(targets=[ast.Attribute(value=ast.Name(id=obj), attr=attr)], value=ast.Constant()) \
                        if attr not in existing and not attr.startswith('__'):
                    if obj not in bound:
                        raise OverlapError('Unbound fixture object')
                    store_unique(additions, (obj, attr), ast.dump(stmt))
                case _:
                    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                        bound.add(stmt.targets[0].id)
                    kept.append(stmt)
        node.body = kept
        return additions

    added = strip(incoming)
    if not added or added != strip(result):
        return False

    def binding(func, receiver):
        matches = [n for n in func.body if isinstance(n, ast.Assign) and len(n.targets) == 1
                   and isinstance(n.targets[0], ast.Name) and n.targets[0].id == receiver]
        if len(matches) != 1:
            raise OverlapError('Ambiguous fixture object')
        return ast.dump(matches[0])

    for obj, _ in added:
        if binding(original, obj) != binding(custom, obj):
            return False
    return ast.dump(original) == ast.dump(incoming) and ast.dump(custom) == ast.dump(result)


def python_units(data, path=None):
    """Keep each function intact, including its decorators and nested definitions."""
    # Respect Python's source encoding rules as well as the UTF-8 diff.
    module = ast.parse(data)
    if ast.dump(module) != ast.dump(ast.parse(data.decode('utf-8'))):
        raise OverlapError('Ambiguous Python source encoding')
    compile(module, '<hybrid>', 'exec', dont_inherit=True)  # validate scope rules, never execute
    if path == FEATURES:
        return feature_units(module)
    parts = {}

    def visit(body, scope):
        other = []
        for node in body:
            if (not scope and isinstance(node, (ast.Import, ast.ImportFrom))
                    and getattr(node, 'module', None) != '__future__'
                    and all(a.name != '*' and (a.asname or '.' not in a.name) for a in node.names)):
                # Bind explicit imports in the same namespace as functions and constants.
                for alias in node.names:
                    source = (getattr(node, 'level', None), getattr(node, 'module', None), ast.dump(alias))
                    store_unique(parts, (alias.asname or alias.name,), ('Import', source))
                continue
            if isinstance(node, ast.ClassDef):
                nested, node.body = node.body, []
                visit(nested, scope + (node.name,))
                name = node.name
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = node.name
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if path == PROCESSES and not scope and name == 'procs':
                    process_units(parts, node)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                name = node.target.id
            else:
                # Implicit imports, control flow and dynamic bindings stay together.
                other.append(ast.dump(node))
                continue
            store_unique(parts, scope + (name,), (type(node).__name__, ast.dump(node)))
        parts[scope + ('',)] = tuple(other)

    visit(module.body, ())
    return parts


def launch_units(data):
    """Only the flat, column-zero function style of the device launcher is supported."""
    if b'<<' in data:
        raise OverlapError('Unsupported shell redirection')
    parts, context, body = {}, [], []
    name = None
    for line in data.split(b'\n'):
        start = re.fullmatch(rb'function ([a-zA-Z_][a-zA-Z_0-9]*) \{', line)
        if name is None and start:
            name = start[1]
            context.append((name,))
        elif name is None:
            context.append(line)
        elif line == b'}':
            store_unique(parts, name, tuple(body))
            name, body = None, []
        elif line and not line.startswith((b' ', b'\t')):
            raise OverlapError('Ambiguous shell function boundary')
        else:
            body.append(line)
    if name or not parts:
        raise OverlapError('Invalid launcher structure')
    # No startup files, environment hooks or candidate execution. Do not log diagnostics.
    try:
        check = subprocess.run(['/bin/bash', '--noprofile', '--norc', '-n'], input=data,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               env={'LC_ALL': 'C'}, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        raise OverlapError('Shell syntax check unavailable') from None
    if check.returncode:
        raise OverlapError('Invalid shell syntax')
    parts[b''] = tuple(context)
    return parts


def schema_units(data):
    """Read the restricted log.capnp dialect. Unions and groups share their struct's ordinals."""
    parts, preamble, stack, names, ordinals, ids = {}, [], [], set(), {}, set()
    ident = r'[a-zA-Z][a-zA-Z0-9_]*'
    header = re.compile(rf'(enum|struct) ({ident})(\(Key, Value\))?(?: @(0x[0-9a-f]{{16}}))? *\{{')
    group = re.compile(rf'(?:({ident}) *:(?:group|union)|union) *\{{')
    qualified = rf'{ident}(?:\.{ident})*'
    wire_type = rf'(?:{qualified}|List\({qualified}\)|List\(List\({qualified}\)\)|Map\(Text, (?:Text|Data)\))'
    field = re.compile(r'([a-z][a-zA-Z0-9_]*) *@(0|[1-9][0-9]{0,4})'
                       rf'(?: *: *({wire_type}(?: *= *(?:-?[0-9]+|true|false))?))? *;')
    for raw in data.decode().split('\n'):
        line = raw.partition('#')[0].strip()
        if not line:
            continue
        scope, owner, kind = stack[-1] if stack else ((), (), None)
        if line == '}' and stack:
            stack.pop()
        elif match := header.fullmatch(line):
            if match[4]:
                if match[4] in ids:
                    raise OverlapError('Duplicate schema ID')
                ids.add(match[4])
            key = scope + (match[2],)
            store_unique(parts, key, line)
            ordinals[key] = set()
            stack.append((key, key, match[1]))
        elif kind == 'struct' and (match := group.fullmatch(line)):
            key = scope + (match[1] or '<union>',)
            if (scope, key[-1]) in names:
                raise OverlapError('Ambiguous schema group name')
            names.add((scope, key[-1]))
            store_unique(parts, key, line)
            stack.append((key, owner, kind))
        elif stack and (match := field.fullmatch(line)):
            name, number, typ = match[1], int(match[2]), match[3]
            if (kind == 'struct') != bool(typ) or number > 65535:
                raise OverlapError('Invalid schema field')
            name_key = (scope[:-1] if scope[-1] == '<union>' else scope, name)
            if name_key in names or number in ordinals[owner]:
                raise OverlapError('Duplicate schema field name or ordinal')
            names.add(name_key)
            ordinals[owner].add(number)
            parts[owner + (number,)] = (scope, name, typ)
        elif not stack and not parts and line.endswith(';'):
            preamble.append(line)
        else:
            raise OverlapError('Unsupported schema syntax')
        if len(stack) > 32:
            raise OverlapError('Excessive nesting in schema')
    if stack or not parts or any(numbers != set(range(len(numbers))) for numbers in ordinals.values()):
        raise OverlapError('Incomplete schema or missing ordinal')
    parts[()] = tuple(preamble)
    return parts


def check_schema_change(key, old, new):
    # A new field can claim an explicitly reserved Event slot, never an active wire ID.
    if key[:-1] == ('Event',) and isinstance(key[-1], int):
        slot = re.fullmatch(r'customReserved([0-9]+)', old[1])
        if (slot and old[2] == 'Custom.CustomReserved' + slot[1] and old[0] == new[0] == ('Event', '<union>')
                and new[1] != old[1] and re.fullmatch(r'Custom\.[A-Z][a-zA-Z0-9]*', new[2])):
            return
    raise OverlapError('Upstream changed a schema declaration or active field')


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


def verify_units(reader, base, local, upstream, merged, path=''):
    data = (base, local, upstream, merged)
    if reader is python_units:
        original, custom, incoming, result = (reader(d, path) for d in data)
    else:
        original, custom, incoming, result = map(reader, data)
    if original.keys() - incoming.keys():
        raise OverlapError('Upstream removed or renamed a definition')
    expected = dict(custom)
    local_names = None
    for key, value in incoming.items():
        if original.get(key) == value:
            continue
        if not key or (reader is python_units and key[-1] == '' and key in original):
            raise OverlapError('Unexpected change outside named definitions')
        if reader is schema_units and key in original:
            check_schema_change(key, original[key], value)
        if reader is python_units and path != FEATURES:
            if value[0] == 'Import':
                if local_names is None:
                    nodes = list(ast.walk(ast.parse(local)))
                    if any(isinstance(n, ast.alias) and n.name == '*' for n in nodes):
                        raise OverlapError('Ambiguous wildcard import')
                    local_names = {n.id for n in nodes if isinstance(n, ast.Name)}
                    local_names.update(n.asname or n.name.split('.')[0] for n in nodes if isinstance(n, ast.alias))
                if key in original or (key not in custom and key[0] in local_names):
                    raise OverlapError('Import changed or shadows a local name')
            if key in original and (value[0] == 'ClassDef' or value[0] != original[key][0]):
                raise OverlapError('Changed class header or definition type')
            for depth in range(1, len(key)):
                parent = key[:depth]
                if parent in original and original[parent] != custom.get(parent):
                    raise OverlapError('Changed enclosing class')
        if custom.get(key) not in (original.get(key), value):
            if (reader is python_units and len(key) == 1 and value[0] == 'FunctionDef' and
                    Path(path).name.startswith('test_') and fixture_extension(key[0], *data)):
                expected[key] = result[key]
                continue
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


def python_lines(repo, ids, data):
    """Compare uniform CRLF and LF sources without changing any Python tokens."""
    for i, content in enumerate(data):
        if b'\r' not in content:
            continue
        normalized = content.replace(b'\r\n', b'\n')
        if b'\r' in normalized or normalized.replace(b'\n', b'\r\n') != content:
            raise OverlapError('Mixed Python line endings')
        if ast.dump(ast.parse(content)) != ast.dump(ast.parse(normalized)):
            raise OverlapError('Line endings changed Python definitions')
        data[i] = normalized
        ids[i] = oid(git(repo, 'hash-object', '-w', '--stdin', data=normalized))


def combine_imports(lines, left, right):
    """Only join additions to the same one-line explicit import. verify_units checks the bindings."""
    imported = re.compile(rb'(from [a-zA-Z_][.a-zA-Z_0-9]* import )([a-zA-Z_]\w*(?:, [a-zA-Z_]\w*)*)\n')
    replacements = {(a, b): pos for pos, (a, b, _) in enumerate(left) if b == a + 1}
    remaining = []
    for start, end, incoming in right:
        pos = replacements.get((start, end))
        if pos is None or len(incoming) != 1 or len(left[pos][2]) != 1:
            remaining.append((start, end, incoming))
            continue
        local, = left[pos][2]
        matches = [imported.fullmatch(row) for row in (lines[start], local, incoming[0])]
        if not all(matches) or len({m[1] for m in matches}) != 1 or matches[0][1] == b'from __future__ import ':
            raise OverlapError('Overlapping replacements')
        original, ours, theirs = (m[2].split(b', ') for m in matches)
        n = len(original)
        if (ours[:n] != original or theirs[:n] != original or
                set(ours[n:]) & set(theirs[n:]) or len(ours) == n or len(theirs) == n):
            raise OverlapError('Ambiguous import changes')
        line = matches[0][1] + b', '.join(ours + theirs[n:]) + b'\n'
        left[pos] = (start, end, (line,))
    return remaining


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
    if name == LAUNCH:
        reader = launch_units
    elif name == SCHEMA:
        reader = schema_units
    elif name == REGISTRY:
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
    if reader is python_units:
        python_lines(repo, ids, data)
    edits = []
    lines = data[0].splitlines(keepends=True)
    for index, (sha, content) in enumerate(zip(ids, data)):
        content.decode('utf-8')
        if b'\0' in content or b'\r' in content or not content.endswith(b'\n'):
            raise OverlapError('Expected newline-terminated UTF-8')
        if index:
            patch = list(edit_ranges(repo, ids[0], sha, content.splitlines(keepends=True)))
            if combine(lines, patch) != content:
                raise OverlapError('Incomplete patch')
            edits.append(patch)
    left, right = edits
    # A shared insertion point is only safe when distinct named units can be checked.
    both = set(left) & set(right)
    if reader is None and {a for a, b, _ in left if a == b} & {a for a, b, _ in right if a == b}:
        raise OverlapError('Ambiguous document ordering')
    right = [edit for edit in right if edit not in both]
    if reader is python_units and name != FEATURES:
        right = combine_imports(lines, left, right)
    ordered = sorted(left + right, key=lambda h: h[:2])
    merged = combine(lines, ordered)
    if len(merged) > 1024 * 1024 or re.search(rb'^(<<<<<<<|=======|>>>>>>>)(?: |$)', merged, re.M):
        raise OverlapError('Invalid merge output')
    if reader:
        verify_units(reader, *data, merged, name)
    sha = oid(git(repo, 'hash-object', '-w', '--stdin', data=merged))
    return b' '.join((before, mode, base, sha.encode(), action))


def merge_checked(repo, base, target, source, expected, resolved, refreshed=()):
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
    if not set(conflicts) <= resolved.keys():
        raise ProtectionError('Unexpected structural conflict in Git merge')
    # Verified release outputs include derived hashes and hybrid-only pins.
    # All other paths must still match the independent three-way calculation.
    replacements = set(conflicts) | set(refreshed)
    if replacements:
        with tempfile.TemporaryDirectory() as temp:
            index = str(Path(temp) / 'index')
            git(repo, 'read-tree', result, index=index)
            records = []
            for path in sorted(replacements):
                _, mode, _, sha, _ = resolved[path].split()
                records.append(mode + b' ' + sha + b'\t' + path + b'\0')
            git(repo, 'update-index', '-z', '--index-info', index=index, data=b''.join(records))
            # Unrelated blobs may be absent in a blob:none fetch. Only the freshly
            # written blobs above are substituted, and we check every tree entry below.
            result = oid(git(repo, 'write-tree', '--missing-ok', index=index))
    if changes(repo, base, result) != expected:
        raise ProtectionError('Git merge differs from the independently verified edits or file modes')
    return result


def release_edits(repo, base, target, source, ours, theirs):
    """Prepare narrowly scoped, signed patch changes without trusting a candidate checkout."""
    roots = (px.CARD, px.WEIGHTS, px.STANDARD, px.NOO)
    if not all(path.encode() in theirs for path in roots):
        if px.OBSERVER.encode() in ours and px.WEIGHTS.encode() in theirs:
            raise ProtectionError('Parallax release: wait for the model card and both signed hosts')
        return {}, None

    @lru_cache(None)
    def read(ref, path):
        raw = git(repo, 'ls-tree', '-z', ref, '--', path)
        mode = b'100755' if path == px.MODEL + 'modeld.py' else b'100644'
        if not raw.startswith(mode + b' blob ') or raw.split(b'\t', 1)[1] != path.encode() + b'\0':
            raise ProtectionError('Parallax release: missing or unexpected mode for ' + path)
        sha = oid(raw.split(b'\t', 1)[0].split()[-1])
        limit = 8 << 20 if path == px.WEIGHTS else 1 << 20
        if int(git(repo, 'cat-file', '-s', sha)) > limit:
            raise ProtectionError('Parallax release: oversized file ' + path)
        return git(repo, 'cat-file', 'blob', sha)

    try:
        edits, hosts, expected = px.reconcile(lambda p: read(base, p), lambda p: read(target, p),
                                             lambda p: read(source, p))
    except (ValueError, KeyError, IndexError, TypeError, SyntaxError, RecursionError) as exc:
        # Only report static messages from our verifier, never source-derived parser errors.
        reason = str(exc) if isinstance(exc, px.ReleaseError) else 'invalid release content'
        raise ProtectionError('Parallax release: ' + reason) from None
    # A signed bundle for a different line of development is not enough.
    for host in hosts:
        ref = host['source_commit']
        for parent, child in ((base, ref), (ref, source)):
            try:
                git(repo, 'merge-base', '--is-ancestor', parent, child)
            except subprocess.CalledProcessError:
                raise ProtectionError('Parallax host outside the incoming history') from None
        for path in expected:
            if read(ref, path) != read(source, path):
                raise ProtectionError('Parallax host source mismatch: ' + path)

    records = {}
    for name, content in edits.items():
        path = name.encode()
        if path not in ours:
            raise ProtectionError('Parallax release: missing hybrid delta for ' + name)
        if name in (px.OBSERVER, px.CATALOG, px.PROFILE, 'docs/carrot_parallax_guide.ko.md',
                    'tools/n16_cutin/README.md') and path in theirs:
            raise ProtectionError('Parallax release: upstream also edited ' + name)
        old_mode, mode, old, _, op = ours[path].split()
        if op not in (b'A', b'M') or (op == b'M' and old_mode != b':' + mode):
            raise ProtectionError('Parallax release: unexpected file operation')
        if path in theirs:
            original, incoming, prior, _, action = theirs[path].split()
            if (original, incoming, prior, action) != (old_mode, mode, old, b'M'):
                raise ProtectionError('Parallax release: changed path or permissions')
        if (len(content) > 1 << 20 or not content.endswith(b'\n') or b'\0' in content or
                re.search(rb'^(<<<<<<<|=======|>>>>>>>)(?: |$)', content, re.M)):
            raise ProtectionError('Parallax release: invalid generated file')
        content.decode('utf-8')
        sha = oid(git(repo, 'hash-object', '-w', '--stdin', data=content))
        records[path] = b' '.join((old_mode, mode, old, sha.encode(), op))
    return records, (hosts, expected)


def verify_host_pins(repo, changed, result):
    """A release can invalidate hybrid-only installers without a single overlapping path."""
    def read(path):
        info = git(repo, 'ls-tree', '-z', result, '--', path)
        if not info.startswith(b'100644 blob '):
            raise ProtectionError('Jetlink release: missing or non-regular file ' + path)
        sha = oid(info.split(b'\t', 1)[0].split()[-1])
        if int(git(repo, 'cat-file', '-s', sha)) > 1024 * 1024:
            raise ProtectionError('Jetlink release: oversized file ' + path)
        return git(repo, 'cat-file', 'blob', sha)

    def pins(path, *keys):
        values = {}
        for node in ast.parse(read(path)).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in keys:
                    store_unique(values, name, ast.literal_eval(node.value))
        return tuple(values[name] for name in keys)

    for path in (N16_RELEASE, SPRING_RELEASE, *PARALLAX_RELEASES):
        if path.encode() not in changed:
            continue
        try:
            manifest = json.loads(read(path), object_pairs_hook=strict_object)
            host = manifest['source_commit']
            if not re.fullmatch('[a-f0-9]{40}', host):
                raise ValueError
            if path == N16_RELEASE:
                hosts, = pins('tools/n16_cutin/bootstrap.py', 'N16_HOSTS')
                if isinstance(hosts, tuple) and host in hosts:
                    continue
            elif path in PARALLAX_RELEASES:
                # These share an ONNX but have different USB capabilities.
                expected, = pins('tools/n16_cutin/observe.py', PARALLAX_RELEASES[path])
                model, = pins('tools/n16_cutin/wire.py', 'PARALLAX')
                if host == expected and manifest['model']['sha256'] == model and re.fullmatch('[a-f0-9]{64}', model):
                    continue
            else:
                model, size = manifest['model']['sha256'], manifest['bundle']['size']
                prepare = pins('tools/jetlink/prepare_springbok.py', 'HOST', 'MODEL')
                viewer = pins('tools/n16_cutin/viewer.py', 'SPRINGBOK_HOST', 'SPRINGBOK_SHA', 'SPRINGBOK_BUNDLE_SIZE')
                if prepare == (host, model) and viewer == (host, model, size):
                    continue
        except ProtectionError:
            raise
        except (ValueError, SyntaxError, KeyError, TypeError, RecursionError):
            pass  # A parser error may contain untrusted input.
        raise ProtectionError('Jetlink release: review host compatibility and hybrid pins for ' + path)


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
    if len(conflicts) + len(converged) > 50:
        raise ProtectionError('Review bulk overlap of more than 50 files')
    refreshed, packages = release_edits(repo, base, target, source, ours, theirs)
    resolved.update(refreshed)
    if conflicts or converged:
        held = {path: 'Upstream changed a previously adopted hybrid file' for path in sorted(converged)}
        for path in conflicts:
            if path in refreshed:
                continue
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
            raise ProtectionError(f'{reason}: review {len(held)} overlapping file(s), {len(overlap & resolved.keys())} auto-merged '
                                  f'({target[:12]} vs {source[:12]}): ' + ', '.join(paths))
    if not ours:
        result = tree(repo, source)
    else:
        result = merge_checked(repo, base, target, source, {**theirs, **ours, **resolved}, resolved, refreshed)
    protect(repo, result)
    verify_host_pins(repo, theirs, result)
    report = {'state': 'candidate', 'source': source, 'target': target, 'tree': result}
    if packages:
        try:
            px.check_packages(*packages)
        except (ValueError, OSError, EOFError, tarfile.TarError, subprocess.SubprocessError):
            raise ProtectionError('Parallax release: cannot verify both signed host packages') from None
        report['verified_hosts'] = [item['source_commit'] for item in packages[0]]
        report['updated_pins_and_docs'] = sorted(p.decode() for p in refreshed.keys() - overlap)
    if resolved:
        report['auto_merged'] = sorted(path.decode() for path in overlap & resolved.keys())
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
