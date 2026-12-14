"""Hybrid driving selection. Only launch accepts a choice for this boot."""
import json
import os
from pathlib import Path
import time

from openpilot.common import big_model_catalog as catalog

PREFERENCE_FILE = 'hybrid-selection.json'
EXTERNAL_MODE = 'jetson-driving-v1'
MODE = 'comma-local-yolo-v1'
MODEL_SHA256 = 'f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5'
LOCAL_ID = 'comma-internal'
NAME = '콤마 내장 주행 모델'
STATUS = Path('/dev/shm/carrot-local-drive.json')


def report_local_output(frame_id, eof):
  try:
    tmp = STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(mode=MODE, pid=os.getpid(), frame=int(frame_id), eof=int(eof), updated=time.monotonic())))
    os.replace(tmp, STATUS)
  except (OSError, ValueError, TypeError):
    pass


def local_running():
  try:
    status = json.loads(STATUS.read_text())
    if (status['mode'] == MODE and type(status['pid']) is int and status['pid'] > 0
        and 0 <= time.monotonic()-status['updated'] < 2.5
        and 0 <= time.monotonic_ns()-status['eof'] < 2_500_000_000):
      os.kill(status['pid'], 0)
      return True
  except (OSError, ValueError, KeyError, TypeError, OverflowError):
    pass
  return False


def selected():
  key = catalog.read_json(catalog.storage() / PREFERENCE_FILE).get('selected')
  return key if isinstance(key, str) and key in catalog.available() else LOCAL_ID


@catalog.synchronized
def freeze_boot():
  path = catalog.storage() / catalog.HYBRID_BOOT_FILE
  boot = catalog.boot_id()
  if catalog.read_json(path).get('boot') != boot:
    catalog.atomic_json(path, {'boot': boot, 'selected': selected()})
  return catalog.hybrid_external() or LOCAL_ID


def valid_choice(key):
  return isinstance(key, str) and (key == LOCAL_ID or key in catalog.available())


@catalog.synchronized
def select(key):
  if not valid_choice(key):
    raise ValueError('unknown_model')
  catalog.atomic_json(catalog.storage() / PREFERENCE_FILE, {'selected': key})


def library(*, editable=False):
  external = catalog.hybrid_external()
  effective, pending = external or LOCAL_ID, selected()
  entries = catalog.available()
  result = {
    'mode': EXTERNAL_MODE if external else MODE,
    'selected': pending, 'effective': effective,
    'effective_name': entries[external]['name'] if external else NAME,
    'sha256': catalog.model_spec(external)['sha256'] if external else MODEL_SHA256,
    'local_running': local_running(), 'effective_noo': catalog.noo(external) if external else False,
    'reboot_required': pending != effective, 'internal': NAME, 'read_only': not editable,
  }
  if editable:
    result['models'] = [{'id': LOCAL_ID, 'name': NAME, 'noo': False, 'internal': True}] + [
      {'id': key, 'name': entry['name'], 'noo': catalog.noo(key), 'jetson_only': True,
       'research': bool(entry.get('research')), 'jetson_sha256': catalog.model_spec(key)['sha256']} for key, entry in entries.items()]
  return result


if __name__ == '__main__':
  print(freeze_boot())
