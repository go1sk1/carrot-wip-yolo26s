"""Public N16 SSD inputs. The immutable, unprovisioned base is never a live disk."""
from hashlib import sha256
from pathlib import Path
import ast
import json
import re

REPO = 'go1sk1/carrot-wip-yolo26s'
BRANCH = 'jetson-updates'
BASE = '2026.12.19.01'
BASE_SHA = '534868a966437dd6b4ac8b60bb109c131d4c300e375cec4630b496addd4aab5f'
BASE_ZST = 'cbf374fa4b02f74e3501d962d8ad9fc98ba4faf3ba84a476fb596adf39fd46f4'
BASE_SETUP = 'e0b7e04c856a0d9c93f38eb6cfad7b4bec40bfdab5d0dcbfe19364a58e3aa6e8'
BASE_COMMIT = '77d42897c40111b1240d68d504d8330285072456'
MODEL = '01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a'
ENGINE = '6d92d8853731f78395f1ff8f0f2fe0406f6072ef88cae725f057ba6653d67033'
VIEWER = '2026.12.16.16'
SIZE = 40 << 30
FRAME = 64 << 20
ROOT = Path(__file__).resolve().parents[2]
SSD = ROOT / 'updates/ssd'
CHANNEL = ROOT / 'updates/n16-cutin/channel.json'
DOWNLOAD = f'https://github.com/{REPO}/releases/download/'
TAG = f'https://github.com/{REPO}/releases/tag/'


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    with Path(path).open('rb') as stream:
        import hashlib
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    Path(path).write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode())


def numbers(version):
    require(re.fullmatch(r'20\d\d\.\d\d\.\d\d\.\d{2,4}', version), 'Invalid version')
    return tuple(map(int, version.split('.')))


def validate(channel):
    require(channel['schema'] == 1 and channel['model'] == MODEL and channel['engine_sha256'] == ENGINE,
            'Incompatible engine or model. Qualify a new public base first.')
    require(numbers(channel['version']) > numbers(BASE), 'Not an upgrade')
    require(re.fullmatch('[a-f0-9]{40}', channel['source_commit']), 'Invalid source')
    files = channel['files']
    require(isinstance(files, dict) and 20 <= len(files) <= 256, 'Invalid source file count')
    for name, value in files.items():
        require(re.fullmatch(r'tools/n16_cutin/[a-zA-Z_0-9-]+\.(py|js|css|md|sh)', name) and
                re.fullmatch('[0-9a-f]{64}', value), f'Invalid source member {name!r}')
    for name in ('__init__', 'bootstrap', 'viewer', 'update', 'wire', 'proxy', 'observe', 'transport',
                 'network', 'usb_session', 'detector', 'consumer', 'comma'):
        require(f'tools/n16_cutin/{name}.py' in files, f'Incomplete release, missing {name}')
    return channel


def check_member(name, expected, data):
    require(0 < len(data) <= 1024 * 1024 and sha256(data).hexdigest() == expected, f'Wrong source {name}')
    if name.endswith('.py'):
        ast.parse(data, filename=name, feature_version=(3, 10))
    if name.endswith('/update.py'):
        for text in (ENGINE, VIEWER, f'{BRANCH}/updates/n16-cutin/channel.json'):
            require(text.encode() in data, 'Unsupported updater or signed viewer')
    if name.endswith('/wire.py'):
        require(MODEL.encode() in data, 'Incompatible driving model')
