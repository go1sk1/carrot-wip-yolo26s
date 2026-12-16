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
SCARAB = 'scarab'
SCARAB_NAME = 'Scarab · openpilot 1.0 (콤마 내장)'
SCARAB_SHA256 = '586696c9557db8523c1bf47d21e6dcb6bfd7a6076eab39e550dbaa21cf80840c'
NAME = '콤마 내장 주행 모델'
STATUS = Path('/dev/shm/carrot-local-drive.json')


def report_local_output(frame_id, eof):
  try:
    tmp = STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps({'mode': MODE, 'pid': os.getpid(), 'frame': int(frame_id),
                               'eof': int(eof), 'updated': time.monotonic()}))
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
  return key if valid_choice(key) else LOCAL_ID


def local_id():
  # External Jetson models retain the original CD210 fallback.
  data = catalog.read_json(catalog.storage() / catalog.HYBRID_BOOT_FILE)
  return SCARAB if data.get('boot') == catalog.boot_id() and data.get('selected') == SCARAB else LOCAL_ID


@catalog.synchronized
def reject_scarab(reason):
  # Quarantine only this boot. Never overwrite the owner's next-boot preference.
  path = catalog.storage() / catalog.HYBRID_BOOT_FILE
  if local_id() == SCARAB:
    catalog.atomic_json(path, {'boot': catalog.boot_id(), 'selected': LOCAL_ID, 'scarab_error': reason})


@catalog.synchronized
def freeze_boot():
  path = catalog.storage() / catalog.HYBRID_BOOT_FILE
  boot = catalog.boot_id()
  if catalog.read_json(path).get('boot') != boot:
    catalog.atomic_json(path, {'boot': boot, 'selected': selected()})
  return catalog.hybrid_external() or local_id()


def valid_choice(key):
  return isinstance(key, str) and (key in (LOCAL_ID, SCARAB) or key in catalog.available())


@catalog.synchronized
def select(key):
  if not valid_choice(key):
    raise ValueError('unknown_model')
  catalog.atomic_json(catalog.storage() / PREFERENCE_FILE, {'selected': key})


def library(*, editable=False):
  external = catalog.hybrid_external()
  effective, pending = external or local_id(), selected()
  boot = catalog.read_json(catalog.storage() / catalog.HYBRID_BOOT_FILE)
  scarab = effective == SCARAB
  entries = catalog.available()
  result = {
    'mode': EXTERNAL_MODE if external else MODE,
    'selected': pending, 'effective': effective,
    'effective_name': entries[external]['name'] if external else SCARAB_NAME if scarab else NAME,
    'sha256': catalog.model_spec(external)['sha256'] if external else SCARAB_SHA256 if scarab else MODEL_SHA256,
    'scarab_sha256': SCARAB_SHA256,
    'springbok_sha256': catalog.model_spec('springbok')['sha256'] if 'springbok' in entries else None,
    'scarab_error': boot.get('scarab_error') if boot.get('boot') == catalog.boot_id() else None,
    'local_running': local_running(), 'effective_noo': catalog.noo(external) if external else False,
    'reboot_required': pending != effective, 'internal': SCARAB_NAME if scarab else NAME, 'read_only': not editable,
  }
  if editable:
    result['models'] = [
      {'id': LOCAL_ID, 'name': NAME, 'noo': False, 'internal': True},
      {'id': SCARAB, 'name': SCARAB_NAME, 'noo': False, 'internal': True, 'sha256': SCARAB_SHA256},
    ] + [
      {'id': key, 'name': entry['name'], 'noo': catalog.noo(key), 'jetson_only': True,
       'research': bool(entry.get('research')), 'jetson_sha256': catalog.model_spec(key)['sha256']} for key, entry in entries.items()]
  return result


if __name__ == '__main__':
  print(freeze_boot())
