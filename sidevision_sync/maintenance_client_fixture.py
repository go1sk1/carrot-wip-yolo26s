"""Frozen public Jetson .12 client contract. Test fixture; never installed.
Source: go1sk1/carrot-jetson-yolo26s @ 7dc6ec3a7362bd27ed8250da8b3c658146bdca91
Original mobile_manager.py SHA256: 771b7523f06e90ace2e3b9fa85d575ba80b21f70c9eb6209709a44b4ef846bf4
"""
import math
import time

def maintenance_sample():
    raise AssertionError("Tests must supply an isolated vehicle-state sample")

class UpdateBlocked(RuntimeError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)

def vehicle_signal_problem(name, row):
    """Explain the failed original fact; diagnostics never substitute a value."""
    labels = {'carState': '차량 속도', 'selfdriveState': '주행보조 상태', 'carControl': '제어 상태'}
    if not isinstance(row, dict):
        return labels[name] + ': 상태 응답 형식 오류'
    reasons = []
    if row.get('subscribed') is False:
        reasons.append('콤마 수신 항목 누락 — sidevision-review 업데이트 필요')
    elif row.get('seen') is not True:
        reasons.append('아직 수신하지 못함')
    else:
        if row.get('valid') is not True:
            reasons.append('콤마가 유효하지 않은 신호로 보고함')
        if row.get('alive') is not True:
            reasons.append('수신 중단')
        for key, label in [('receive_age_ms', '마지막 수신'), ('event_age_ms', '신호 생성')]:
            value = row.get(key)
            if type(value) not in (int, float) or not math.isfinite(value):
                reasons.append(label + ' 시각 없음')
            elif not 0 <= value < 250:
                reasons.append(label + ' 경과 ' + format(value, '.1f') + 'ms')
    return labels[name] + ' (' + name + '): ' + ', '.join(reasons or ['상태를 확인할 수 없음'])

def maintenance_facts(body, nonce):
    """Require original healthy signals; missing/ambiguous fields never mean stopped."""
    if not isinstance(body, dict) or body.get('schema') != 'sidevision-maintenance-v1' or body.get('nonce') != nonce:
        raise UpdateBlocked('invalid_vehicle_state', '차량 상태 응답을 확인할 수 없습니다.')
    device = body.get('device', {})
    if not isinstance(device, dict):
        device = {}
    if device.get('is_offroad') is True and device.get('is_onroad') is False:
        return 'offroad'
    # Onroad means the vehicle runtime is active, not that it is moving.
    # Fresh original vehicle facts decide parked admission independently.
    services = body.get('services', {})
    if not isinstance(services, dict):
        raise UpdateBlocked('invalid_vehicle_state', '차량 상태 응답을 확인할 수 없습니다.')
    failures = []
    for name in ('carState', 'selfdriveState', 'carControl'):
        row = services.get(name, {})
        if not isinstance(row, dict):
            failures.append(vehicle_signal_problem(name, row))
            continue
        ages = [row.get('receive_age_ms'), row.get('event_age_ms')]
        if (any(row.get(key) is not True for key in ('seen', 'valid', 'alive')) or
                any(type(age) not in (int, float) or not math.isfinite(age) or not 0 <= age < 250 for age in ages)):
            failures.append(vehicle_signal_problem(name, row))
    if failures:
        raise UpdateBlocked('stale_vehicle_state', '차량 상태 확인 실패 — ' + '; '.join(failures))
    car = services['carState'].get('values', {})
    if not isinstance(car, dict):
        raise UpdateBlocked('invalid_vehicle_state', '차량 속도·기어 응답을 확인할 수 없습니다.')
    speed = car.get('vEgo')
    speed_known = type(speed) in (int, float) and math.isfinite(speed)
    if speed is not None and not speed_known:
        raise UpdateBlocked('invalid_vehicle_speed', '차량 속도 값이 유효하지 않습니다.')
    # Preserve the existing near-zero tolerance. A Park signal never overrides
    # positive or reverse motion reported by the same current carState event.
    if speed_known and abs(speed) >= .01:
        raise UpdateBlocked('vehicle_moving', '차량이 움직이고 있습니다. 완전히 정지해 주세요.')
    zero_speed = speed_known and abs(speed) < .01
    park = car.get('gearShifter') == 'park'
    if not zero_speed and not park:
        raise UpdateBlocked('stationary_unconfirmed', '속도 0 또는 P단 정차가 확인되지 않습니다.')
    if park and not speed_known and car.get('standstill') is not True:
        raise UpdateBlocked('stationary_unconfirmed', 'P단이지만 정지 상태를 함께 확인할 수 없습니다.')
    if car.get('gasPressed') is not False:
        raise UpdateBlocked('accelerator_pressed', '가속페달에서 발을 떼어 주세요.')
    for name, fields in [('selfdriveState', ('enabled', 'active')),
                         ('carControl', ('enabled', 'latActive', 'longActive'))]:
        values = services[name].get('values', {})
        if not isinstance(values, dict) or any(values.get(key) is not False for key in fields):
            raise UpdateBlocked('assistance_engaged', '주행보조를 해제한 뒤 업데이트를 눌러 주세요.')
    return 'parked_gear' if park else 'stationary_speed'

class MaintenanceGate:
    def __init__(self, sample=maintenance_sample, clock=time.monotonic, sleep=time.sleep):
        self.sample, self.clock, self.sleep = sample, clock, sleep
        self.last = None

    def __call__(self):
        start = self.clock()
        # Re-establish a continuous 3-second stationary interval after a slow
        # download/staging interval. Every destructive step also re-reads facts.
        hold = self.last is None or start - self.last > 1
        try:
            while True:
                mode = self.sample()
                now = self.clock()
                if not hold or now - start >= 3:
                    self.last = now
                    return mode
                self.sleep(.2)
        except BaseException:
            self.last = None
            raise
