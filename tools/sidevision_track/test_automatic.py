import pytest

from openpilot.selfdrive.modeld.sidevision_track.automatic import AutomaticAdmission

BASE = 10_000_000_000


def ready():
  cache = AutomaticAdmission()
  values = {
    'carState': {'vEgo': 0.0, 'gasPressed': False, 'canValid': True, 'canTimeout': False},
    'carControl': {'enabled': False, 'latActive': False, 'longActive': False},
    'selfdriveState': {'enabled': False, 'active': False},
  }
  for name, row in values.items():
    cache.add(name, BASE, BASE, True, True, row)
  return cache


def test_automatic_admission_never_guesses_stationary_or_engagement():
  cache = ready()
  device = {'is_offroad': False, 'is_onroad': True}
  assert cache.snapshot(BASE + 100_000_000, device, 'boot:route')['arm_ready']
  assert not cache.snapshot(BASE + 300_000_000, device, 'boot:route')['arm_ready']
  assert not cache.snapshot(BASE + 100_000_000, device, None)['arm_ready']
  assert not AutomaticAdmission().snapshot(BASE, device, 'boot:route')['arm_ready']
  offroad = cache.snapshot(BASE, {'is_offroad': True, 'is_onroad': False}, None)
  assert offroad['pair_ready'] and not offroad['arm_ready']


@pytest.mark.parametrize(
  ('service', 'field', 'value'),
  [
    ('carState', 'vEgo', 0.2),
    ('carState', 'gasPressed', True),
    ('carState', 'canValid', False),
    ('carState', 'canTimeout', True),
    ('carControl', 'enabled', True),
    ('carControl', 'latActive', True),
    ('carControl', 'longActive', True),
    ('selfdriveState', 'enabled', True),
    ('selfdriveState', 'active', True),
  ],
)
def test_automatic_admission_reuses_authoritative_manual_checks(service, field, value):
  cache = ready()
  cache.rows[service][4][field] = value
  result = cache.snapshot(BASE + 100_000_000, {'is_offroad': False, 'is_onroad': True}, 'boot:route')
  assert not result['arm_ready']


def test_invalid_can_source_cannot_admit_automatic_session():
  cache = ready()
  row = cache.rows['carState']
  cache.rows['carState'] = (*row[:2], False, *row[3:])
  assert not cache.snapshot(BASE, {'is_offroad': False, 'is_onroad': True}, 'boot:route')['arm_ready']
