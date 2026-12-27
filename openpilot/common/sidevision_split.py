"""Compatibility model library for the preserved Jetson viewer.

Selections use the upstream boot-frozen big-model catalog. The default remains N16.
"""

from openpilot.common import big_model_catalog as catalog
from openpilot.selfdrive.modeld.cheddar_runtime import MODEL_SHA256 as SCARAB_SHA256
from openpilot.common.internal_identity import CD210, INTERNAL_BY_HASH

LOCAL_MODELS = tuple(INTERNAL_BY_HASH)
EXTERNAL_MODELS = frozenset({
  '01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a',
  '833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432',
  '74830595ed4276e9b897b3a38bb214f93fa58e684e1d1ccd3ee47241813e8be9',
})

EXTERNAL_MODE = 'jetson-driving-v1'
LOCAL_MODE = 'comma-local-yolo-v1'
# The preserved viewer uses 'comma-internal' for its built-in CD210 row.
LOCAL = {'comma-internal': ('cd210', 'CD210 (comma)', CD210),
         'scarab': ('scarab', 'Scarab (comma, openpilot 1.0)', SCARAB_SHA256)}
LOCAL_KEYS = {model: key for key, (model, _, _) in LOCAL.items()}


def output_sha256(model, local_model):
  """Use the owner of this completed inference, never a pending selection."""
  if local_model:
    key = LOCAL_KEYS.get(local_model)
    expected = LOCAL[key][2] if key else None
    return expected if expected and getattr(model, 'model_sha256', None) == expected else ''
  client = getattr(model, 'client', None)
  if getattr(model, 'active', False) is True and getattr(client, 'jetson', False) is True:
    sha = getattr(getattr(client, 'spec', None), 'sha256', None)
    return sha if isinstance(sha, str) and sha in EXTERNAL_MODELS else ''
  return ''


def valid_choice(key):
  return isinstance(key, str) and (key in LOCAL or key in catalog.available())


def select(key, *, guard=None):
  if not valid_choice(key):
    raise ValueError('unknown_model')
  if key in LOCAL:
    catalog.select_local_yolo(LOCAL[key][0], guard=guard)
  else:
    catalog.select(key, guard=guard)


def library(*, editable=False):
  entries = catalog.available()
  active = catalog.effective_id()
  pending = catalog.preferences()['selected']
  local = catalog.local_yolo()
  failed = local is not None and catalog.internal_id() != local
  active = LOCAL_KEYS.get(local, active)
  pending = LOCAL_KEYS.get(catalog.local_yolo(pending=True), pending)
  result = {
    'mode': LOCAL_MODE if local else EXTERNAL_MODE,
    'scarab_sha256': SCARAB_SHA256,
    'cd210_sha256': CD210,
    'scarab_error': failed and local == 'scarab',
    'selected': pending,
    'effective': active,
    'effective_name': LOCAL[active][1] if local else catalog.catalog()[active]['name'],
    'sha256': LOCAL[active][2] if local else catalog.model_spec(active)['sha256'],
    'effective_noo': not local and catalog.noo(active),
    'reboot_required': pending != active,
    'internal': '콤마 기본 제어',
    'local_running': local is not None and not failed,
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
    result['models'].extend(local_entries())
  return result


def local_entries():
  return [{'id': key, 'name': name, 'noo': False, 'internal': True, 'sha256': sha, 'jetson_bytes': None}
          for key, (_, name, sha) in LOCAL.items()]
