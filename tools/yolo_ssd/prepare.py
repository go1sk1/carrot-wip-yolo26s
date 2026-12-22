"""Reconstruct the first-boot SSD from the public base and a hash-pinned APP/DATA overlay."""
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import shutil
import struct
import sys

BASE = 'YOLO-N16-Public-2026.12.19.01.img.zst'
BASE_ZST = 'cbf374fa4b02f74e3501d962d8ad9fc98ba4faf3ba84a476fb596adf39fd46f4'
BASE_DISK = '534868a966437dd6b4ac8b60bb109c131d4c300e375cec4630b496addd4aab5f'
DISK = '@IMAGE_SHA256@'
OVERLAY = '@OVERLAY_SHA256@'
VERSION = '@VERSION@'
BLOCK = 65536
SIZE = 40 << 30


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    h = sha256()
    with path.open('rb') as source:
        while data := source.read(8 << 20):
            h.update(data)
    return h.hexdigest()


def changes(path):
    require(0 < path.stat().st_size <= 64 << 20 and not path.is_symlink(), '패치 크기가 올바르지 않습니다.')
    data = path.read_bytes()
    require(sha256(data).hexdigest() == OVERLAY and len(data) % (BLOCK + 8) == 0, '패치 검증 실패')
    previous = -1
    for pos in range(0, len(data), BLOCK + 8):
        offset, = struct.unpack_from('<Q', data, pos)
        require(offset % BLOCK == 0 and offset > previous and
                (3188736 * 512 <= offset and offset + BLOCK <= 50329600 * 512 or
                 50331648 * 512 <= offset and offset + BLOCK <= 83884032 * 512), '패치 범위 오류')
        previous = offset
        yield offset, data[pos + 8:pos + 8 + BLOCK]


def reconstruct(reader, out, patches):
    original, result = sha256(), sha256()
    pos = 0
    item = next(patches, None)
    while data := reader.read(4 << 20):
        end = pos + len(data)
        require(end <= SIZE and len(data) % BLOCK == 0, '이미지 크기 오류')
        original.update(data)
        if item and item[0] < end:
            data = bytearray(data)
            while item and item[0] < end:
                start = item[0] - pos
                require(0 <= start <= len(data) - BLOCK, '블록 위치 오류')
                data[start:start + BLOCK] = item[1]
                item = next(patches, None)
        out.write(data)
        result.update(data)
        pos = end
        if not pos % (4 << 30):
            print(f'  {100 * pos // SIZE}%', flush=True)
    require(pos == SIZE and item is None and original.hexdigest() == BASE_DISK and result.hexdigest() == DISK,
            '원본 또는 완성 이미지의 SHA-256 검증 실패')


def prepare(root, verify_only=False):
    from compression import zstd
    support = root / 'support'
    release = json.loads((support / 'release.json').read_bytes())
    require(release['edition'] == 'public-usb' and release['format'] == 2 and release['control_enabled'] is False
            and release['version'] == VERSION and release['image_file'] == BASE and release['image_bytes'] == SIZE
            and release['compressed_sha256'] == BASE_ZST and release['image_sha256'] == DISK
            and release['factory_detector'] == VERSION == release['viewer_adapter_version']
            and release['setup_revision'] == 2 and release['detector_automatic_updates'] is False
            and release['first_update_required'] is True and release['overlay_sha256'] == OVERLAY,
            '다른 배포판이 섞여 있습니다. 새 폴더에 다시 풀어 주세요.')
    source, target, tmp = root / BASE, root / 'prepared.img', root / 'prepared.img.partial'
    if not verify_only and (target.exists() or target.is_symlink()):
        require(not target.is_symlink() and target.stat().st_size == SIZE and digest(target) == DISK,
                '기존 prepared.img가 다른 이미지입니다. 새 폴더에 설치본을 따로 풀어 주세요.')
        print('IMAGE_READY: 기존 첫 부팅 업데이트 이미지 검증 완료', flush=True)
        return
    if not verify_only:
        require(not tmp.exists() and not tmp.is_symlink(), '이전 작업이 중단되었습니다. 새 폴더에서 진행하세요.')
        require(shutil.disk_usage(root).free >= SIZE + (1 << 30), '41GiB 이상 여유 공간이 필요합니다.')
    if not source.is_file():
        runpy.run_path(str(support / 'download.py'))['assemble'](root, release)
    print('1/3 압축 이미지와 첫 부팅 패치 검증 중', flush=True)
    require(not source.is_symlink() and source.stat().st_size == release['compressed_bytes']
            and digest(source) == BASE_ZST, '압축 이미지 검증 실패')
    patches = iter(list(changes(support / 'first-update.bin')))
    print('2/3 압축 해제 및 감지기·뷰어와 첫 부팅 업데이트 기능 적용 중', flush=True)
    with zstd.open(source, 'rb') as reader, (open(os.devnull, 'wb') if verify_only else tmp.open('xb')) as out:
        reconstruct(reader, out, patches)
        if not verify_only:
            out.flush()
            os.fsync(out.fileno())
    print('3/3 40GiB 원본과 완성 이미지 SHA-256 일치', flush=True)
    if verify_only:
        print('VERIFIED', DISK, SIZE, flush=True)
    else:
        tmp.rename(target)
        print('IMAGE_READY: 준비 완료. 젯슨을 처음 켤 때 인터넷에 연결하세요.', flush=True)


if __name__ == '__main__':
    prepare(Path(__file__).resolve().parents[1], sys.argv[1:] == ['--verify-only'])
