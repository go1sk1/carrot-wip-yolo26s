"""Execute only in the unprivileged, network-isolated arm64 guest."""
import asyncio
import json
import os
from pathlib import Path
import platform
import sys

if __name__ == '__main__':
    version, commit = sys.argv[1:]
    assert __debug__ and os.geteuid() == 1000 and platform.machine() == 'aarch64'
    root = Path('/run/carrot-data/n16-cutin')
    sys.path.insert(0, '/usr/lib/carrot-jetlink-storage')
    import first_update as first
    calls = []
    def local(url, limit):
        calls.append(url)
        if url.startswith(first.CHANNEL + '?'):
            return Path('/tmp/channel.json').read_bytes()
        prefix = first.RAW + commit + '/'
        assert url.startswith(prefix)
        return (Path('/tmp/release') / url[len(prefix):]).read_bytes()

    assert not (root / first.DONE).exists() and root.parent.is_mount()
    preloaded = json.loads((root / 'install.json').read_bytes())
    assert preloaded['component_version'] == first.MIN_VERSION == version
    assert preloaded['source_commit'] == commit and os.access(root / 'current/manifest.json', os.R_OK)
    first.verify((root / 'current').resolve(), preloaded)
    assert first.provision(root, local)
    assert len(calls) == 2 and all(url.startswith(first.CHANNEL + '?') for url in calls)
    print('ARM64 validated preinstalled files, two channel checks, zero source downloads')
    assert not first.provision(root, None)
    assert (root / 'install.json').readlink() == Path('current/manifest.json')
    assert json.loads((root / first.DONE).read_bytes())['source_commit'] == commit
    os.chdir(root / 'current')
    sys.path.insert(0, str(root / 'current'))
    from tools.n16_cutin import bootstrap, detector, network, observe, proxy, transport, update, usb_session, viewer
    from aiohttp.test_utils import make_mocked_request
    assert observe.load_schema().Event
    assert usb_session.jetson_session() is None
    update.verify_release((root / 'current').resolve(), update.installed())
    assert update.installed()['source_commit'] == commit
    assert update.status()['installed'] == version and not update.automatic()
    assert not update.status()['rollback_available']
    assert not (root / 'link.key').exists() and not (root / 'checkpoint.json').exists()
    assert 'n16-cutin-viewer.service' in bootstrap.UNITS
    for name in bootstrap.UNITS:
        config = bootstrap.unit(name.removeprefix('n16-cutin-').removesuffix('.service'))
        command = next(line[10:] for line in config.splitlines() if line.startswith('ExecStart='))
        assert os.access(command.split()[0], os.X_OK)
        if ' -m tools.n16_cutin.' in command:
            module = command.split(' -m ')[1].split()[0].replace('.', '/')
            assert Path(module + '.py').is_file()

    async def ui_check():
        app = viewer.application()
        app.freeze()
        for path in ['/', '/api/update', '/n16-cutin/status.css', '/n16-cutin/status.js']:
            response = await app._handle(make_mocked_request('GET', path, app=app))
            assert response.status == 200, (path, response.status)
            if path == '/api/update':
                info = json.loads(response.text)
                assert info['installed'] == version and not info['automatic']['enabled']
            if path == '/':
                assert '/n16-cutin/status.js' in response.text
            print('ARM64 GET', path, response.status)

    asyncio.run(ui_check())

    import unittest
    from tools.n16_cutin.test_management import ManagementTest
    cases = ['test_noo_status_requires_current_boot_exact_graph_and_fresh_private_reply',
             'test_noo_fallback_only_for_plain_read_of_unknown_catalog_entry']
    result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(ManagementTest(name) for name in cases))
    assert result.wasSuccessful() and result.testsRun == len(cases) and not result.skipped
    print('ARM64 passed NOO v8 status and read-only model compatibility tests')
    print('ARM64', version, commit, 'USB waiting, no GPU or vehicle test')
