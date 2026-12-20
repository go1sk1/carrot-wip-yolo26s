"""Compatibility model library for the preserved Jetson viewer.

Selections use the upstream boot-frozen big-model catalog. The default remains N16.
"""

from openpilot.common import big_model_catalog as catalog
from openpilot.selfdrive.modeld.cheddar_runtime import MODEL_SHA256 as SCARAB_SHA256
from tools.n16_cutin.wire import supported  # noqa: TID251  Shared comma/Jetson model identities.

EXTERNAL_MODE = 'jetson-driving-v1'
LOCAL_MODE = 'comma-local-yolo-v1'
SCARAB_NAME = 'Scarab (comma) + Jetson YOLO26s'


def output_sha256(model, local_scarab):
  """Use the owner of this completed inference, never a pending selection."""
  if local_scarab:
    return SCARAB_SHA256 if getattr(model, 'model_sha256', None) == SCARAB_SHA256 else ''
  client = getattr(model, 'client', None)
  if getattr(model, 'active', False) is True and getattr(client, 'jetson', False) is True:
    sha = getattr(getattr(client, 'spec', None), 'sha256', None)
    return sha if supported(sha) else ''
  return ''


def valid_choice(key):
  return isinstance(key, str) and (key == 'scarab' or key in catalog.available())


def select(key, *, guard=None):
  if not valid_choice(key):
    raise ValueError('unknown_model')
  if key == 'scarab':
    catalog.select_scarab_yolo(guard=guard)
  else:
    catalog.select(key, guard=guard)


def library(*, editable=False):
  entries = catalog.available()
  active = catalog.effective_id()
  pending = catalog.preferences()['selected']
  local = catalog.scarab_yolo()
  failed = local and catalog.internal_id() != 'scarab'
  if local:
    active = 'scarab'
  if catalog.scarab_yolo(pending=True):
    pending = 'scarab'
  result = {
    'mode': LOCAL_MODE if local else EXTERNAL_MODE,
    'scarab_sha256': SCARAB_SHA256,
    'scarab_error': failed,
    'selected': pending,
    'effective': active,
    'effective_name': SCARAB_NAME if local else catalog.catalog()[active]['name'],
    'sha256': SCARAB_SHA256 if local else catalog.model_spec(active)['sha256'],
    'effective_noo': not local and catalog.noo(active),
    'reboot_required': pending != active,
    'internal': '콤마 기본 제어',
    'local_running': local and not failed,
    'read_only': not editable,
  }
  if editable:
    result['models'] = [
      {
        'id': key,
        'name': value['name'],
        'noo': catalog.noo(key),
        'jetson_only': True,
        'research': bool(value.get('research')),
        'jetson_sha256': catalog.model_spec(key)['sha256'],
      }
      for key, value in entries.items()
    ]
    result['models'].append(scarab_entry())
  return result


def scarab_entry():
  return {'id': 'scarab', 'name': SCARAB_NAME, 'noo': False, 'internal': True, 'sha256': SCARAB_SHA256, 'jetson_bytes': None}
