"""Vehicle admission for an explicit next-boot driving-model change."""
import math

ERRORS = {
  'fresh_vehicle_state_required': '최신 차량 상태를 확인할 수 없습니다. 콤마 연결을 확인하세요.',
  'stationary_vehicle_required': '차량을 완전히 정차하고 가속페달에서 발을 떼세요.',
  'disengaged_controls_required': '주행보조를 해제한 뒤 다시 시도하세요.',
  'model_selection_changed': '모델 선택 또는 콤마 부팅 상태가 바뀌었습니다. 새로 확인해 주세요.',
  'reboot_in_progress': '이미 재부팅을 요청했습니다. 기기가 다시 연결될 때까지 기다리세요.',
}


def vehicle_facts(body):
  # Only comma-local Params may establish Offroad. No browser speed/flags.
  if body.get('device') == {'is_offroad': True, 'is_onroad': False}:
    return 'offroad'
  services = body.get('services', {})
  for name in ('carState', 'selfdriveState', 'carControl'):
    row = services.get(name, {})
    if not all(row.get(key) is True for key in ('subscribed', 'seen', 'valid', 'alive')):
      raise ValueError('fresh_vehicle_state_required')
    for key in ('receive_age_ms', 'event_age_ms'):
      age = row.get(key)
      if type(age) not in (int, float) or not math.isfinite(age) or not 0 <= age < 250:
        raise ValueError('fresh_vehicle_state_required')
  car = services['carState'].get('values', {})
  speed = car.get('vEgo')
  if (type(speed) not in (int, float) or not math.isfinite(speed) or abs(speed) >= .01
      or car.get('gasPressed') is not False or car.get('canValid') is not True or car.get('canTimeout') is not False):
    raise ValueError('stationary_vehicle_required')
  for name, keys in (('selfdriveState', ('enabled', 'active')), ('carControl', ('enabled', 'latActive', 'longActive'))):
    if any(services[name].get('values', {}).get(key) is not False for key in keys):
      raise ValueError('disengaged_controls_required')
  return 'stationary_disengaged'
