"""Closed-track response presets. No gains or actuator values come from a peer."""
from .runtime import atomic_json, config_id, read_json

AXES = ('steering', 'curve', 'cutin')
DEFAULTS = dict.fromkeys(AXES, 0)
# The full preference belongs to a native-road pairing. Legacy YOLOP clients keep their three fields.
ENTRY_DEFAULTS = {'entry': True, 'sensitivity': 0, 'side_percent': 25}
NATIVE_DEFAULTS = {**DEFAULTS, **ENTRY_DEFAULTS}


def pairing_levels(config, value):
  native = 'road_engine' not in config['perception_sha256']
  if native:
    return {**ENTRY_DEFAULTS, **value}
  if 'entry' in value:
    raise ValueError('invalid_strength')
  return value


def levels(value):
  if (not isinstance(value, dict) or value.keys() not in (DEFAULTS.keys(), NATIVE_DEFAULTS.keys())
      or any(type(value[k]) is not int or value[k] not in (-1, 0, 1) for k in AXES)):
    raise ValueError('invalid_strength')
  if 'entry' in value and (type(value['entry']) is not bool or type(value['sensitivity']) is not int
                           or value['sensitivity'] not in (-1, 0, 1) or type(value['side_percent']) is not int
                           or not 25 <= value['side_percent'] <= 100):
    raise ValueError('invalid_strength')
  return dict(value)


def saved_levels(config_path, config):
  try:
    data = read_json(config_path.with_name('strength.json'), 1024)
  except FileNotFoundError:
    return pairing_levels(config, DEFAULTS.copy())
  if (not isinstance(data, dict) or data.keys() != {'schema', 'config_id', 'levels'}
      or type(data['schema']) is not int or data['schema'] != 1 or not isinstance(data['config_id'], str)):
    raise ValueError('invalid_strength')
  # A new pairing or perception identity must never inherit a stronger preset.
  return pairing_levels(config, levels(data['levels']) if data['config_id'] == config_id(config) else DEFAULTS.copy())


def save_levels(config_path, config, expected, proposed):
  new = levels(proposed)
  if new.keys() != pairing_levels(config, new).keys():
    raise ValueError('invalid_strength')
  try:
    current = saved_levels(config_path, config)
  except ValueError:
    # Recovery of damaged settings is restricted to an explicit reset.
    if expected is not None or new != pairing_levels(config, DEFAULTS):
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
