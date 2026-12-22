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
    def local(url, limit):
        if url.startswith(first.CHANNEL + '?'):
            return Path('/tmp/channel.json').read_bytes()
        prefix = first.RAW + commit + '/'
        assert url.startswith(prefix)
        return (Path('/tmp/release') / url[len(prefix):]).read_bytes()

    assert not (root / first.DONE).exists() and root.parent.is_mount()
    assert first.provision(root, local)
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
    print('ARM64', version, commit, 'USB waiting, no GPU or vehicle test')
