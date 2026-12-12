"""Session operations shared by the private-USB viewer API and local tools."""
import hmac
import secrets
import uuid

from .runtime import atomic_json, config_id, configuration, finite, validate_configuration


def stationary_facts(body):
  """Require current original vehicle facts even while offroad is reported."""
  if body.get('device') == {'is_offroad': True, 'is_onroad': False}:
    raise ValueError('vehicle_ignition_required')
  services = body.get('services', {})
  for name in ('carState', 'selfdriveState', 'carControl'):
    row = services.get(name, {})
    if not all(row.get(key) is True for key in ('subscribed', 'seen', 'valid', 'alive')):
      raise ValueError('fresh_vehicle_state_required')
    if any(not finite(row.get(key)) or not 0 <= row[key] < 250 for key in ('receive_age_ms', 'event_age_ms')):
      raise ValueError('fresh_vehicle_state_required')
  car = services['carState']['values']
  if (not finite(car.get('vEgo')) or not 0 <= car['vEgo'] <= .1 or car.get('gasPressed') is not False
      or car.get('canValid') is not True or car.get('canTimeout') is not False):
    raise ValueError('stationary_vehicle_required')
  for name, fields in (('selfdriveState', ('enabled', 'active')), ('carControl', ('enabled', 'latActive', 'longActive'))):
    if any(services[name]['values'].get(key) is not False for key in fields):
      raise ValueError('disengaged_controls_required')


def pairing_facts(body):
  # Pairing stores identities and disarms; it cannot authorize control. The
  # device facts come from the comma's local Params, never the browser/Jetson.
  if body.get('device') == {'is_offroad': True, 'is_onroad': False}:
    return
  stationary_facts(body)


def authenticate(config, token):
  if not isinstance(token, str) or not token.isascii() or not hmac.compare_digest(token, config['token']):
    raise PermissionError('invalid_pairing_key')


class Sessions:
  def __init__(self, ingress):
    self.ingress = ingress

  def disarm(self):
    with self.ingress.mailbox_lock:
      (self.ingress.runtime/'arm.json').unlink(missing_ok=True)
      self.ingress.invalidate('session_disarmed')

  def pair(self, hashes):
    config = validate_configuration({'schema': 1, 'enabled': True, 'token': secrets.token_hex(32), 'perception_sha256': hashes})
    self.disarm()
    atomic_json(self.ingress.config_path, config)
    return config

  def arm(self, token, seconds, now_ns):
    config = configuration(self.ingress.config_path)
    authenticate(config, token)
    if (seconds is not None and (type(seconds) is not int or seconds <= 0)) or not config['enabled']:
      raise ValueError('invalid_or_disabled_session')
    self.disarm()
    arm = {'schema': 1, 'boot_id': self.ingress.boot_id, 'epoch': uuid.uuid4().hex, 'config_id': config_id(config),
           'issued_ns': now_ns, 'expires_ns': None if seconds is None else now_ns+seconds*1_000_000_000}
    atomic_json(self.ingress.runtime/'arm.json', arm)
    return arm
