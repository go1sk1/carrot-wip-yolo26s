"""Device-local cache of a validated camera adapter, checked in its own process."""
import hashlib
import json
import os
from pathlib import Path
import platform
import stat
import struct
import sys
import tempfile

CACHE = Path('/data/jetlink-warp-cache')
MAGIC = b'JETLINK-WARP\x00\x01'
MAX_PAYLOAD = 64 * 1024 * 1024
MAX_HEADER = 16 * 1024
CACHE_REJECTED = 75


class CachedWarpRejected(Exception):
  """Retry compilation in a fresh process, never in a failed cached GPU context."""


def source_digest(groups):
  digest = hashlib.sha256()
  for label, root in groups:
    files = sorted(root.rglob('*.py')) if root.is_dir() else [root]
    if not files:
      raise ValueError('Camera adapter source identity unavailable')
    for path in files:
      name = str(path.relative_to(root)) if root.is_dir() else path.name
      digest.update((label + '/' + name.replace('\\', '/') + '\0').encode())
      digest.update(hashlib.sha256(path.read_bytes()).digest())
  return digest.hexdigest()


def runtime_identity(width, height):
  import numpy as np
  import tinygrad
  from openpilot.selfdrive.modeld.jetlink.link import SPEC
  from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
  from openpilot.system.hardware import HARDWARE

  modeld = Path(__file__).resolve().parents[1]
  openpilot = modeld.parents[1]
  sources = [('jetlink', modeld / 'jetlink'), ('tinygrad', Path(tinygrad.__file__).resolve().parent),
             ('transforms', openpilot / 'common/transformations'),
             ('nv12', openpilot / 'system/camerad/cameras/nv12_info.py')]
  sources += [(p.name, p) for p in sorted(modeld.glob('*.py'))]
  system = {}
  for name in ('/VERSION', '/etc/os-release', '/sys/firmware/devicetree/base/model',
               '/sys/class/kgsl/kgsl-3d0/gpu_model'):
    path = Path(name)
    system[name] = path.read_text().strip('\0\n') if path.is_file() else None
  return {'camera': [width, height, *get_nv12_info(width, height)], 'spec': SPEC.to_dict(),
          'device': HARDWARE.get_device_type(), 'kernel': list(platform.uname()[2:5]),
          'python': sys.version, 'numpy': np.__version__, 'system': system,
          'environment': {k: os.environ.get(k) for k in ('DEV', 'WARP_DEV', 'QCOM', 'BEAM', 'JIT', 'IMAGE', 'NOOPT', 'FLOAT16')},
          'sources': source_digest(sources)}


def identity_digest(identity):
  return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read_entry(path, identity):
  # Check integrity and identity before deserializing any executable. Only the
  # service user's regular, private file is eligible. A partial write is a miss.
  try:
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_BINARY', 0))
    with os.fdopen(fd, 'rb') as stream:
      info = os.fstat(stream.fileno())
      if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_PAYLOAD + MAX_HEADER + len(MAGIC) + 4:
        return None
      if hasattr(os, 'getuid') and (info.st_uid != os.getuid() or info.st_mode & 0o022):
        return None
      if stream.read(len(MAGIC)) != MAGIC:
        return None
      length, = struct.unpack('!I', stream.read(4))
      if not 0 < length <= MAX_HEADER:
        return None
      header = json.loads(stream.read(length))
      payload = stream.read(MAX_PAYLOAD + 1)
    if (not isinstance(header, dict) or header.get('identity') != identity_digest(identity) or
        not 0 < len(payload) <= MAX_PAYLOAD or header.get('sha256') != hashlib.sha256(payload).hexdigest()):
      return None
    proof = header.get('proof')
    from openpilot.selfdrive.modeld.jetlink.warp import validation_matrices
    if (not isinstance(proof, list) or len(proof) != len(validation_matrices()) or
        any(not isinstance(p, str) or len(p) != 64 or any(c not in '0123456789abcdef' for c in p) for p in proof)):
      return None
    return payload, proof
  except (OSError, ValueError, TypeError, struct.error):
    return None


def write_entry(path, identity, payload, proof):
  if not 0 < len(payload) <= MAX_PAYLOAD:
    raise ValueError('Camera adapter exceeds cache limit')
  header = json.dumps({'identity': identity_digest(identity), 'sha256': hashlib.sha256(payload).hexdigest(),
                       'proof': proof}, separators=(',', ':'), allow_nan=False).encode()
  if len(header) > MAX_HEADER:
    raise ValueError('Camera adapter proof exceeds cache limit')
  path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
  fd, name = tempfile.mkstemp(prefix='.warp-', dir=path.parent)
  temporary = Path(name)
  try:
    with os.fdopen(fd, 'wb') as stream:
      stream.write(MAGIC + struct.pack('!I', len(header)) + header + payload)
      stream.flush()
      os.fsync(stream.fileno())
    os.replace(temporary, path)
  finally:
    temporary.unlink(missing_ok=True)


def validation_fingerprints(adapter):
  """Run all 27 original geometry probes on the restored GPU executable."""
  import numpy as np
  from tinygrad import Tensor
  from openpilot.selfdrive.modeld.jetlink.link import SPEC
  from openpilot.selfdrive.modeld.jetlink.warp import validation_matrices

  rng = np.random.default_rng(7527)
  frames = {key: Tensor(rng.integers(0, 256, adapter.size, dtype=np.uint8), device='QCOM').realize()
            for key in ('frame', 'big_frame')}
  proof = []
  try:
    for matrix in validation_matrices():
      adapter.transforms['tfm'][:] = matrix
      adapter.transforms['big_tfm'][:] = np.asarray(matrix) * np.array([[1.01, 1, 1], [1, .99, 1], [1, 1, 1]])
      actual = adapter.run_warp(**adapter.inputs, **frames).numpy()
      if actual.shape != SPEC.warped_shape or actual.dtype != np.uint8:
        raise ValueError('Cached camera adapter output contract mismatch')
      proof.append(hashlib.sha256(actual.tobytes()).hexdigest())
  finally:
    for matrix in adapter.transforms.values():
      matrix[:] = np.eye(3, dtype=np.float32)
  return proof


def prepare_cached(width, height, target, *, rebuild=False, cache=CACHE, identity=None, factory=None, validate=validation_fingerprints):
  if factory is None:
    from openpilot.selfdrive.modeld.jetlink.model import Warp
    factory = Warp
  try:
    identity = runtime_identity(width, height) if identity is None else identity
    path = cache / f'warp-v1-{width}x{height}.bin'
  except (OSError, ValueError):
    path = None  # Identity or persistent storage is optional; keep the original preparation path.
  entry = read_entry(path, identity) if path is not None and not rebuild else None
  if entry is not None:
    payload, proof = entry
    try:
      restored = factory(width, height, prepared=payload)
      if validate(restored) != proof:
        raise ValueError('Cached camera adapter pixels changed')
    except Exception as exc:
      raise CachedWarpRejected('Cached camera adapter rejected; rebuilding in a fresh process') from exc
    target.write_bytes(payload)
    return 'reused'

  adapter = factory(width, height)
  adapter.save_prepared(target, width, height)
  if path is not None:
    # Retain the existing cold-build and serialization checks. Additionally
    # require exact parity for every geometry probe before making it reusable.
    payload = target.read_bytes()
    proof = validate(adapter)
    if validate(factory(width, height, prepared=payload)) != proof:
      raise ValueError('Prepared camera adapter serialization changed pixels')
    try:
      write_entry(path, identity, payload, proof)
    except (OSError, ValueError):
      return 'prepared-without-cache'  # Full disk/read-only storage must not block the adapter.
  return 'prepared' if path is not None else 'prepared-without-cache'
