"""Read-only automatic-session admission hints; POST checks remain authoritative."""

from .session import pairing_facts, stationary_facts, strength_facts


class AutomaticAdmission:
  def __init__(self):
    self.rows = {}

  def add(self, service, mono, received, valid, alive, values):
    self.rows[service] = (mono, received, valid, alive, values)

  def snapshot(self, now_ns, device, epoch):
    services = {}
    for name in ('carState', 'selfdriveState', 'carControl'):
      mono, received, valid, alive, values = self.rows.get(name, (0, 0, False, False, {}))
      services[name] = {
        'subscribed': bool(mono),
        'seen': bool(mono),
        'valid': bool(valid),
        'alive': bool(alive),
        'receive_age_ms': (now_ns - received) / 1e6 if received else None,
        'event_age_ms': (now_ns - mono) / 1e6 if mono else None,
        'values': values,
      }
    body = {'device': device, 'services': services}
    result = {'pair_ready': False, 'arm_ready': False, 'vehicle_epoch': epoch, 'reason': 'fresh_vehicle_state_required'}
    try:
      strength_facts(body)
      result['strength_ready'] = True
    except ValueError:
      result['strength_ready'] = False
    try:
      pairing_facts(body)
      result['pair_ready'] = True
      stationary_facts(body)
      if device == {'is_offroad': False, 'is_onroad': True} and epoch:
        result.update(arm_ready=True, reason='stationary_disengaged')
    except ValueError as exc:
      result['reason'] = str(exc)
    return result
