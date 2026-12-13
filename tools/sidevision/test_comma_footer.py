import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer

from . import wifi_view


def test_comma_footer_api_allowlist_and_expiry():
    sample = {'received': 4.5, 'row': {
        'comma_cpu_mean_percent': 67.6, 'comma_cpu_peak_core_percent': 94,
        'comma_gpu_percent': 0, 'comma_memory_percent': 46, 'comma_max_temp_c': 49.1,
        'vehicle_network_address': 'private', 'raw': 'never forward',
    }}
    row = wifi_view.comma_display(sample, 5)
    assert row == {'age_ms': 500, 'temperature_c': 49.1, 'cpu_percent': 67.6,
                   'cpu_peak_percent': 94, 'gpu_percent': 0, 'ram_percent': 46}
    assert wifi_view.comma_display(sample, 12) == {}
    assert wifi_view.comma_display(sample, 4) == {}
    sample['row'].update(comma_thermal_state='yellow', comma_fan_target_percent=56, comma_disk_free_percent=31)
    assert wifi_view.comma_display(sample, 5) == dict(row, thermal_state='yellow', fan_target_percent=56, disk_free_percent=31)
    sample['row'].update(comma_thermal_state='private', comma_fan_target_percent=150, comma_disk_free_percent=-1)
    assert wifi_view.comma_display(sample, 5) == row


def test_viewer_starts_one_worker_and_exposes_live_fields(tmp_path):
    async def run():
        metrics = {'sidevision_event': 'comma_performance',
                   'comma_cpu_mean_percent': 61, 'comma_cpu_peak_core_percent': 92}
        process = SimpleNamespace(stdout=asyncio.StreamReader(), returncode=None)
        process.stdout.feed_data(json.dumps(metrics).encode() + b'\n')
        stopped = asyncio.Event()

        def terminate():
            process.returncode = 0
            stopped.set()
        process.terminate = terminate

        async def wait():
            await stopped.wait()
            return process.returncode
        process.wait = wait

        async def start(*args, **kwargs):
            assert '--interval' in args and kwargs['stdout'] == asyncio.subprocess.PIPE
            return process

        async def no_periodic(*args):
            await asyncio.Event().wait()

        class Preview:
            async def next_snapshot(self, *args):
                return {'fresh': True}

        with patch.object(asyncio, 'create_subprocess_exec', start), \
             patch('tools.sidevision.viewer_monitor.periodic_snapshots', no_periodic), \
             patch('tools.sidevision.app_update_ui.add_routes'), \
             patch('tools.sidevision.mobile_setup_ui.add_routes'):
            app = wifi_view.application(Preview(), lambda: {}, tmp_path, diagnostics=lambda: {})
            async with TestClient(TestServer(app)) as http:
                for _ in range(10):
                    frame = await (await http.get('/api/frame')).json()
                    if frame['comma_hardware']:
                        break
                    await asyncio.sleep(.01)
                assert frame['comma_hardware']['cpu_percent'] == 61
                assert frame['comma_hardware']['cpu_peak_percent'] == 92
                page = await (await http.get('/')).text()
                assert page.index('id="hardware"') < page.index('id="commaHardware"')
            assert stopped.is_set()
    asyncio.run(run())
