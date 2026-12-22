"""Build the first-boot installer overlay from two verified images without uploading another 10 GB."""
from hashlib import sha256
from pathlib import Path
import argparse
import struct
from common import BASE_SHA, SIZE, digest, read, require, save

BLOCK = 65536
APP_START = 3188736 * 512
APP_END = 50329600 * 512
DATA_START = 50331648 * 512
DATA_END = 83884032 * 512


def scan(work, original):
    image, index = work / 'working.img', work / 'blocks.bin'
    patch = work / 'first-update.bin'
    require(image.is_file() and image.resolve() == image and image.stat().st_size == SIZE, 'Invalid work image')
    if not original:
        require(read(work / 'verified.json')['arm64_viewer'] and
                digest(index) == read(work / 'base-ok.json')['blocks'], 'Base or test record missing')
    h = sha256()
    count = 0
    with image.open('rb') as src, (index if original else patch).open('xb') as out:
        checks = b'' if original else index.read_bytes()
        while data := src.read(4 << 20):
            h.update(data)
            view = memoryview(data)
            for i in range(0, len(data), BLOCK):
                block = view[i:i + BLOCK]
                checksum = sha256(block).digest()
                if original:
                    out.write(checksum)
                else:
                    pos = count * 32
                    if checks[pos:pos + 32] != checksum:
                        offset = count * BLOCK
                        require(APP_START <= offset and offset + BLOCK <= APP_END or
                                DATA_START <= offset and offset + BLOCK <= DATA_END, 'Change outside APP or DATA')
                        out.write(struct.pack('<Q', offset))
                        out.write(block)
                count += 1
            if src.tell() % (4 << 30) == 0:
                print('Scanned GiB', src.tell() >> 30, 'bytes written', out.tell(), flush=True)
    require(count * BLOCK == SIZE, 'Wrong disk size')
    if original:
        require(h.hexdigest() == BASE_SHA, 'Unverified base')
        save(work / 'base-ok.json', dict(sha256=h.hexdigest(), blocks=digest(index), mtime=image.stat().st_mtime_ns))
    else:
        require(0 < patch.stat().st_size <= 64 << 20, 'Invalid overlay size')
        save(work / 'delta.json', dict(image_sha256=h.hexdigest(), overlay_sha256=digest(patch),
             overlay_bytes=patch.stat().st_size, base_image_sha256=BASE_SHA))
        print(read(work / 'delta.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('work', type=Path)
    parser.add_argument('--original', action='store_true')
    args = parser.parse_args()
    scan(args.work, args.original)
