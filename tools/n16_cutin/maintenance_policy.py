"""User policy: maintenance admission does not inspect vehicle/link state.

This module affects administrative jobs only. Driving-result validation remains
in each project's consumer. File integrity, authentication and exclusive jobs
are still required.
"""
import time

MODE = 'maintenance_unchecked'


class NoVehicleGate:
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self):
        return MODE


def configure_mobile(manager):
    manager.maintenance_sample = lambda *a, **k: MODE
    manager.park_sample = lambda *a, **k: MODE
    manager.parked_sample = lambda *a, **k: MODE
    manager.manual_update_mode = lambda *a, **k: MODE
    manager.offroad = lambda *a, **k: None
    manager.MaintenanceGate = NoVehicleGate
    manager.PARK_HOLD_S = 0


def configure_update(namespace):
    if namespace.get('_unconditional_maintenance'):
        return
    namespace['_unconditional_maintenance'] = True
    namespace['parking_state'] = lambda *a, **k: True
    namespace['parked'] = lambda *a, **k: None
    namespace['stable_parked'] = lambda *a, **k: None
    namespace['car_in_park'] = lambda *a, **k: True
    namespace['auto_position'] = lambda *a, **k: (MODE, 'maintenance')
    namespace['stable_auto'] = lambda *a, **k: None
    namespace['host_parked'] = lambda *a, **k: ('maintenance', time.monotonic_ns())
    original = namespace['status']

    def status(*args, **kwargs):
        value = original(*args, **kwargs)
        value['restore_ready'] = bool(value.get('checkpoint'))
        value['maintenance_condition_checks'] = False
        value['activation_policy'] = 'maintenance_unchecked'
        value['automatic']['activation_policy'] = 'maintenance_unchecked'
        value['automatic']['message'] = '관리 작업은 콤마 연결·시동·주행보조 조건 확인 없이 실행합니다.'
        return value

    namespace['status'] = status

