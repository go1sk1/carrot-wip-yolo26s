"""Optional comma-local openpilot 1.0 policy. Build before manager, never in modeld."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

from openpilot.common import sidevision_split as split
from openpilot.selfdrive.modeld.cheddar_model import CheddarModelState
from openpilot.selfdrive.modeld.cheddar_runtime import ARCHIVE_SHA256, ensure_runtime
from openpilot.selfdrive.modeld.helpers import MODELS_DIR, get_tg_input_devices

MODEL = MODELS_DIR / 'scarab.onnx'
CACHE = MODELS_DIR / '.cheddar-runtime'
ARTIFACT = CACHE / 'scarab.pkl'
CAMERAS = ((1344, 760), (1928, 1208))


def digest(path):
  with path.open('rb') as stream:
    return hashlib.file_digest(stream, 'sha256').hexdigest()


def device():
  return get_tg_input_devices('openpilot.selfdrive.modeld.modeld', False)['WARP_DEV']


def fingerprint():
  # A changed compiler, worker ABI or GPU backend must not reuse an old JIT.
  base = Path(__file__).parent
  parts = [split.SCARAB_SHA256, ARCHIVE_SHA256, device(), sys.implementation.cache_tag]
  for name in ('scarab.py', 'cheddar_runtime.py', 'cheddar_adapter.py', 'generic_model_runtime.py', 'precompiled_artifact.py'):
    parts.append(digest(base / name))
  return hashlib.sha256('|'.join(parts).encode()).hexdigest()


def verified():
  try:
    fields = ARTIFACT.with_suffix('.sha256').read_text().split()
    return len(fields) == 2 and fields[0] == fingerprint() and fields[1] == digest(ARTIFACT)
  except (OSError, UnicodeError):
    return False


def prepare():
  if digest(MODEL) != split.SCARAB_SHA256:
    raise ValueError('Scarab ONNX checksum mismatch')
  if verified():
    return
  CACHE.mkdir(parents=True, exist_ok=True)
  backend = device()
  if backend == 'CPU' and sys.platform != 'darwin':
    backend = 'CPU:LLVM'
  env = os.environ | {'DEV': backend, 'IMAGE': '1', 'FLOAT16': '1', 'NOLOCALS': '1',
                      'JIT_BATCH_SIZE': '0', 'OPENPILOT_HACKS': '1'}
  with tempfile.TemporaryDirectory(dir=CACHE, prefix='build-scarab-') as tmp:
    output = Path(tmp) / 'scarab.pkl'
    command = [sys.executable, '-m', 'openpilot.selfdrive.modeld.cheddar_runtime', '--scarab', '--onnx', str(MODEL),
               '--output', str(output), '--camera-resolutions', *(f'{w}x{h}' for w, h in CAMERAS)]
    subprocess.run(command, env=env, check=True)
    marker = output.with_suffix('.sha256')
    marker.write_text(f'{fingerprint()} {digest(output)}\n')
    os.replace(output, ARTIFACT)
    os.replace(marker, ARTIFACT.with_suffix('.sha256'))


class ScarabModelState(CheddarModelState):
  scarab = True

  def run(self, bufs, transforms, inputs, prepare_only):
    try:
      return super().run(bufs, transforms, inputs, prepare_only)
    except Exception:
      # Do not publish a rejected frame or change policy inside a live loop.
      self.close()
      split.reject_scarab('inference')
      raise


def load(width, height):
  if (width, height) not in CAMERAS or not verified():
    raise ValueError('Scarab build missing, unsupported or changed')
  return ScarabModelState(width, height, ARTIFACT)


def prepare_selected():
  if split.local_id() != split.SCARAB:
    return
  try:
    prepare()
    ensure_runtime(ARTIFACT.parent / '.cheddar-runtime')
    # Exercise both camera layouts off the live path, including state feedback
    # and the worker's finite-output checks. No messages are published here.
    for width, height in CAMERAS:
      probe = load(width, height)
      probe.close()
  except Exception:
    traceback.print_exc()
    split.reject_scarab('build')


if __name__ == '__main__':
  prepare_selected()
