"""Closed-track response presets. No gains or actuator values come from a peer."""
from .runtime import atomic_json, config_id, read_json

AXES = ('steering', 'curve', 'cutin')
DEFAULTS = dict.fromkeys(AXES, 0)


def levels(value):
  if (not isinstance(value, dict) or value.keys() != DEFAULTS.keys()
      or any(type(v) is not int or v not in (-1, 0, 1) for v in value.values())):
    raise ValueError('invalid_strength')
  return dict(value)


def saved_levels(config_path, config):
  try:
    data = read_json(config_path.with_name('strength.json'), 1024)
  except FileNotFoundError:
    return DEFAULTS.copy()
  if (not isinstance(data, dict) or data.keys() != {'schema', 'config_id', 'levels'}
      or type(data['schema']) is not int or data['schema'] != 1 or not isinstance(data['config_id'], str)):
    raise ValueError('invalid_strength')
  # A new pairing or perception identity must never inherit a stronger preset.
  return levels(data['levels']) if data['config_id'] == config_id(config) else DEFAULTS.copy()


def save_levels(config_path, config, expected, proposed):
  new = levels(proposed)
  try:
    current = saved_levels(config_path, config)
  except ValueError:
    # Recovery of damaged settings is restricted to an explicit reset.
    if expected is not None or new != DEFAULTS:
      raise ValueError('invalid_strength') from None
  else:
    if levels(expected) != current:
      raise ValueError('strength_changed')
  atomic_json(config_path.with_name('strength.json'), {'schema': 1, 'config_id': config_id(config), 'levels': new})
  return new


def response_scale(level):
  # Only the rate of approach to an already admitted, bounded target varies.
  # The zero-filled field in old logs takes the original, bit-exact path.
  if type(level) is int and level == 1:
    return 1.10
  if type(level) is int and level == -1:
    return .90
  return 1.
