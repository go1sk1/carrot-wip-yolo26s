"""Produce a single first-boot installer and, optionally, a complete ZIP for disconnected installation PCs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import zipfile

from common import (BASE, BASE_SETUP, BASE_SHA, BASE_ZST, DOWNLOAD, SSD, TAG,
                    digest, read, require, save)

HERE = Path(__file__).resolve().parent
VERSION = '2026.12.22.09'
PREFIX = f'YOLO-SSD-{VERSION}/'
SETUP = f'YOLO-SSD-Setup-{VERSION}.zip'
IMAGE = f'YOLO-N16-Public-{BASE}.img.zst'
REL = f'ssd-{VERSION}'
OUT = SSD / VERSION


def replace(text, old, new):
    require(old in text, 'Missing template field ' + old)
    return text.replace(old, new)


def checks(files):
    return ''.join(f'{sha256(data).hexdigest()}  {name}\n' for name, data in sorted(files.items())).encode()


def bundle(work):
    delta, report = read(work / 'delta.json'), read(work / 'verified.json')
    channel = read(work / 'live/channel.json')
    require(report['preloaded'] and report['first_boot_pending'] and
            report['version'] == VERSION == channel['version'] and
            report['source_commit'] == channel['source_commit'] and
            report['files'] == len(channel['files']), 'Unverified preloaded release')
    base = SSD / BASE / f'YOLO-SSD-Setup-{BASE}.zip'
    require(digest(base) == BASE_SETUP and report['arm64_viewer'] and
            digest(work / 'first-update.bin') == delta['overlay_sha256'], 'Missing verified inputs')
    with zipfile.ZipFile(base) as z:
        require(z.testzip() is None and len(z.namelist()) == 52, 'Unexpected original installer')
        files = {name.split('/', 1)[1]: z.read(name) for name in z.namelist()}
    del files['SHA256SUMS.txt']
    release = json.loads(files['support/release.json'])
    require(release['compressed_sha256'] == BASE_ZST and release['image_sha256'] == BASE_SHA, 'Base mismatch')
    release.update(delta)
    base_comma = release['comma_commit']
    release.update(version=VERSION, setup_revision=2, factory_detector=VERSION, base_detector=BASE,
                   jetson_commit=report['source_commit'], comma_commit=report['source_commit'],
                   detector_source_files=report['files'], viewer_adapter_version=VERSION,
                   first_update_required=True,
                   first_update_min_version=VERSION, first_update_channel='jetson-updates/updates/n16-cutin/channel.json',
                   first_update_retry_seconds=30, first_update_starts_detector=True,
                   first_update_tested_version=report['version'], first_update_tested_commit=report['source_commit'],
                   overlay_file='support/first-update.bin')
    files['support/release.json'] = (json.dumps(release, indent=2) + '\n').encode()
    files['support/first-update.bin'] = (work / 'first-update.bin').read_bytes()
    py = (HERE / 'prepare.py').read_text(encoding='utf8')
    for field, value in [('IMAGE_SHA256', delta['image_sha256']), ('OVERLAY_SHA256', delta['overlay_sha256']),
                         ('VERSION', VERSION)]:
        py = replace(py, '@' + field + '@', value)
    files['support/prepare.py'] = py.encode()
    for name in ['support/launcher.ps1', 'support/write_ssd.ps1']:
        text = replace(files[name].decode(), BASE_SHA, delta['image_sha256'])
        text = text.replace(BASE, VERSION).replace(f'YOLO-N16-Public-{VERSION}.img.zst', IMAGE)
        if name.endswith('launcher.ps1'):
            text = replace(text, '콤마의 carrot-wip-hybrid도 ' + VERSION + ' 지원 버전으로 업데이트해야 합니다.',
                           '젯슨 첫 부팅에 인터넷이 필요합니다. 핫스팟이나 유선랜을 준비하세요.')
            text = replace(text, '3. 집에서 젯슨을 켜고 최초 설치가 끝날 때까지 전원을 유지합니다.',
                           '3. 인터넷에 연결하고 젯슨의 첫 업데이트가 끝날 때까지 전원을 유지하세요.')
            text = replace(text, '4. 01을 다시 실행', '4. 첫 업데이트 후 뷰어가 시작됩니다. 01을 다시 실행')
        files[name] = text.encode()
    guide = files['먼저읽기.txt'].decode()
    guide = replace(guide, 'YOLO26s · N16 Nav  |  Jetson SSD 배포판 ' + BASE,
                    'YOLO26s · N16 Nav  |  Jetson SSD 첫 부팅 업데이트판 ' + VERSION +
                    '\n\n젯슨을 처음 켤 때 인터넷이 필요합니다. 온라인 확인과 설치가 끝나야 뷰어와 감지기가 시작됩니다.'
                    '\nPC에 이미지가 이미 있어도 젯슨의 첫 연결은 필요합니다. 첫 설치를 마치면 인터넷 없이도 부팅됩니다.')
    guide = replace(guide, '지원 시작 커밋은 ' + base_comma + '입니다.',
                    '콤마는 최신 호환 버전으로 업데이트하세요. 젯슨 최초 설치는 콤마 없이도 가능합니다.')
    guide = replace(guide, f'YOLO-SSD-Setup-{BASE}.zip', SETUP)
    guide = replace(guide, '같은 폴더의 이미지로 바로 진행합니다.',
                    '같은 폴더의 기본 이미지를 사용합니다.\n  01에서 12월 19일 기본 이미지에 감지기와 뷰어 연결 프로그램 ' + VERSION + ' 및 첫 부팅 기능을 적용합니다.')
    guide = replace(guide, '먼저 차량 밖에서 안정적인 전원을 연결합니다.',
                    '먼저 차량 밖에서 설치 때 등록한 핫스팟이나 인터넷이 되는 유선랜과 안정적인 전원을 연결합니다.\n'
                    '  젯슨이 GitHub에서 최신 호환 버전을 확인합니다. 같은 버전이면 SSD의 파일을 검증하고 새 버전이 있으면 설치합니다.\n'
                    '  실패하면 약 30초 후 다시 시도합니다. 전원을 껐다 켜도 완료될 때까지 이어서 시도합니다.\n'
                    '  확인이 끝나기 전에는 뷰어가 열리지 않습니다. 오래 걸리면 인터넷과 핫스팟 설정을 확인하세요.\n'
                    '  완료 후 뷰어가 자동으로 시작됩니다. 첫 설치에 콤마 연결이나 수동 업데이트는 필요 없습니다.')
    guide = replace(guide, '주행 모델은 N16 Nav로 맞추세요.',
                    '기본 주행 모델은 N16 Nav입니다. 콤마의 실제 주행 모델은 이 설치기로 변경되지 않습니다.')
    guide = replace(guide, '뷰어의 감지기 ' + BASE, '뷰어 설정 → 업데이트에서 감지기 ' + VERSION + ' 이상')
    guide = replace(guide, '감지기 자동 업데이트는 꺼져 있습니다.', '첫 설치 이후의 정기 자동 업데이트는 기본적으로 꺼져 있습니다.')
    guide = replace(guide, 'public-' + BASE, 'public-' + VERSION)
    guide = replace(guide, '압축본·40GiB 전체 이미지·GPT·파일시스템·모델·서명 및 ARM64 가상 환경의 뷰어 응답을 확인했습니다.',
                    '40GiB 이미지, GPT, 파일시스템, 모델과 엔진, 첫 업데이트와 ARM64 가상 환경의 뷰어 응답을 확인했습니다.')
    files['먼저읽기.txt'] = guide.encode()
    files['SHA256SUMS.txt'] = checks(files)
    OUT.mkdir(exist_ok=True)
    setup = OUT / SETUP
    with zipfile.ZipFile(setup, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, data in files.items():
            z.writestr(PREFIX + name, data)
    with zipfile.ZipFile(setup) as z:
        require(z.testzip() is None and len(z.infolist()) == len(files) and
                all(z.read(PREFIX + k) == v for k, v in files.items()), 'Installer mismatch')
    parts = files['support/parts.json']
    (OUT / 'parts.json').write_bytes(parts)
    release.update(setup_file=SETUP, setup_bytes=setup.stat().st_size, setup_sha256=digest(setup),
                   download_url=DOWNLOAD + REL + '/' + SETUP, release_url=TAG + REL,
                   parts='parts.json', parts_sha256=sha256(parts).hexdigest(),
                   part_count=len(json.loads(parts)), base_release=TAG + 'ssd-' + BASE)
    save(OUT / 'manifest.json', release)
    asset_names = [SETUP, 'manifest.json', 'parts.json']
    (OUT / 'SHA256SUMS.txt').write_bytes(checks({f: (OUT / f).read_bytes() for f in asset_names}))
    save(OUT / 'verification.json', report)
    print(SETUP, len(files), 'entries', release['setup_sha256'])


def offline(base, dest):
    require(base.stat().st_size == read(OUT / 'manifest.json')['compressed_bytes'], 'Invalid base length')
    with zipfile.ZipFile(OUT / SETUP) as setup, zipfile.ZipFile(dest, 'x', allowZip64=True) as out:
        for info in setup.infolist():
            out.writestr(info.filename, setup.read(info), compress_type=zipfile.ZIP_DEFLATED)
        with base.open('rb') as raw, out.open(PREFIX + IMAGE, 'w', force_zip64=True) as entry:
            h = sha256()
            while data := raw.read(64 << 20):
                entry.write(data)
                h.update(data)
            require(h.hexdigest() == BASE_ZST, 'Wrong base image')
    print('Full kit', dest, dest.stat().st_size, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('work', type=Path)
    parser.add_argument('--offline', type=Path, nargs=2, metavar=('BASE_ZST', 'OUTPUT_ZIP'))
    args = parser.parse_args()
    if args.offline:
        offline(*args.offline)
    else:
        bundle(args.work)
