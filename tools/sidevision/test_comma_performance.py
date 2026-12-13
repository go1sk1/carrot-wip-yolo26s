import base64
import json
import struct
from pathlib import Path

import pytest

from . import comma_performance as m


def packet(**patch):
    body = {'version': 1, 'sent': 1000.5, 'received': {'deviceState': 1000.3},
            'events': {'deviceState': 'YQ==', 'navRoute': 'PRIVATE'},
            'valid': {'deviceState': True}, 'alive': {'deviceState': True},
            'external_compute_label': 'jetSON', 'vehicle_network_address': 'PRIVATE'}
    body.update(patch)
    return struct.pack('<d', 20.0) + json.dumps(body).encode()


def test_reads_only_fresh_comma_event():
    def decode(body):
        assert body == b'a'
        return 7, {'comma_cpu_mean_percent': 42}
    assert m.snapshot(packet(), 20.4, decode) == (7, {
        'comma_cpu_mean_percent': 42, 'jetson_inference_active': True})
    assert m.snapshot(packet(external_compute_label=''), 20.4, decode)[1]['jetson_inference_active'] is False
    assert m.snapshot(packet(external_compute_label=None), 20.4, decode)[1]['jetson_inference_active'] is None


@pytest.mark.parametrize('data,now', [
    (packet(), 21.01), (packet(), 19.9), (packet(version=True),20.1),
    (packet(received={'deviceState': 900}), 20.1),
    (packet(valid={'deviceState': False}),20.1),
    (packet(alive={'deviceState': False}),20.1),
    (packet(events={'deviceState':'YQ==' * 4000}),20.1),
    (b'x' * (m.MAX_PACKET+20),20.1)])
def test_invalid_never_reaches_decoder(data, now):
    assert m.snapshot(data, now, lambda b: pytest.fail('Unexpected decode')) is None


def test_does_not_follow_links_or_open_fifo_as_snapshot(tmp_path):
    import os
    p = tmp_path / 'snapshot'
    p.write_bytes(packet())
    assert m.read_packet(p) == packet()
    q = tmp_path / 'link'
    q.symlink_to(p)
    with pytest.raises(OSError):
        m.read_packet(q)
    fifo = tmp_path / 'fifo'
    os.mkfifo(fifo)
    assert m.read_packet(fifo) == b''


def test_decode_via_deployed_cereal_when_fixture_available():
    import os
    location = os.environ.get('COMMA_PERFORMANCE_SCHEMA')
    if not location:
        pytest.skip('Exact deployed schema location not provided')
    import capnp
    schema = Path(location)
    root = schema.parents[2]
    log = capnp.load(str(schema), imports=[str(schema.parent), str(root/'opendbc_repo/opendbc/car')])
    evt = log.Event.new_message(logMonoTime=7, valid=True)
    data = evt.init('deviceState')
    data.cpuUsagePercent = [100, 50, 20, 0]
    data.cpuTempC = [72.5, 68]
    data.gpuTempC = [64]
    data.maxTempC = 72.5
    data.memoryUsagePercent = 45
    data.freeSpacePercent = 27
    data.gpuUsagePercent = 18
    data.fanSpeedPercentDesired = 40
    data.thermalStatus = 'yellow'
    raw = evt.to_bytes()
    answer = m.decode_event(log.Event, raw)
    assert answer[0] == 7
    assert answer[1]['comma_cpu_per_core_percent'] == [100, 50, 20, 0]
    assert answer[1]['comma_cpu_mean_percent'] == 42.5
    assert answer[1]['comma_max_temp_c'] == 72.5
    assert answer[1]['comma_thermal_state'] == 'yellow'
    encoded = base64.b64encode(raw).decode()
    snap = m.snapshot(packet(events={'deviceState': encoded}), 20.1, lambda raw: m.decode_event(log.Event, raw))
    assert snap[1]['jetson_inference_active']
    evt = log.Event.new_message(logMonoTime=8, valid=False)
    evt.init("deviceState")
    assert m.decode_event(log.Event, evt.to_bytes()) is None


def test_core_history_joins_real_source_clocks_and_keeps_missing_samples_explicit():
    history = m.CoreHistory()
    fault = 2800 * 10**9
    for n in (-5, -4, -3, 1, 2, 4, 5):
        history.add(dict(device_mono_ns=fault+n*500_000_000,
                         comma_cpu_per_core_percent=[100, 98, 100, 100, 83, 44, 88, 47],
                         comma_cpu_temp_c=[49, 350, 'bad'], network_address='private'), 300.+n/2)
    status = dict(recent_pose_faults=[dict(source='odometry', mono_ns=fault, age_ms=35000)],
                  recent_events=[dict(mono_ns=fault+20_000_000, age_ms=34980, codes=['locationdTemporaryError/softDisable'])])
    result = history.snapshot(335., status)
    assert not result['recent'] and not result['fresh'] and not history.overloaded(335.)
    window, = result['fault_windows']
    assert window['codes'] == ['locationdTemporaryError/softDisable']
    assert [r['offset_ms'] for r in window['samples']] == [-2520, -2020, -1520, 480, 980, 1980, 2480]
    assert window['gaps_ms'] == [[-1520, 480]]
    assert window['samples'][0]['cpu_temp_c'] == [49, None, None]
    assert 'private' not in json.dumps(result)
    assert m.CoreHistory().snapshot(335., status)['fault_windows'][0]['gaps_ms'] == [[-3000, 3000]]


def test_cpu_pressure_needs_fresh_complete_core_data_and_expires_across_boot():
    history = m.CoreHistory()
    for n, cpu in enumerate(([100, 98, 100, 90, 90, 80, 80, 60], [100, 100, 100, 100, 0, 0, 0, 0],
                             [100, 100, 100, 100, True, 100, 100, 100], [100, 98, 100, 100, 83, 44, 88, 47])):
        sample = dict(device_mono_ns=100+n, comma_cpu_per_core_percent=cpu)
        history.add(sample, 10+n)
        assert history.overloaded(10+n) is (n == 3)
    history.add(sample, 15.)
    assert not history.overloaded(15.)
    history.add(dict(device_mono_ns=10, comma_cpu_per_core_percent=[31, 32]), 17.)
    assert len(history.rows) == 1 and not history.overloaded(17.)
    assert not history.snapshot(17., {'recent_pose_faults':[dict(mono_ns=10, age_ms=90000)]})['fault_windows'][0]['samples']
