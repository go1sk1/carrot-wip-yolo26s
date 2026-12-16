"""Compatibility model library for the preserved Jetson viewer.

Selections use the upstream boot-frozen big-model catalog. The default remains N16.
"""

from openpilot.common import big_model_catalog as catalog

EXTERNAL_MODE = 'jetson-driving-v1'


def valid_choice(key):
  return isinstance(key, str) and key in catalog.available()


def select(key):
  if not valid_choice(key):
    raise ValueError('unknown_model')
  catalog.select(key)


def library(*, editable=False):
  entries = catalog.available()
  active = catalog.effective_id()
  pending = catalog.preferences()['selected']
  result = {
    'mode': EXTERNAL_MODE,
    'selected': pending,
    'effective': active,
    'effective_name': entries[active]['name'],
    'sha256': catalog.model_spec(active)['sha256'],
    'effective_noo': catalog.noo(active),
    'reboot_required': pending != active,
    'internal': '콤마 기본 제어',
    'local_running': False,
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
  return result
