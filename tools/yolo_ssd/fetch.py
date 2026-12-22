"""Download hash-pinned public files, then decode directly into a sparse work image."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from compression import zstd
from hashlib import sha256
from pathlib import Path
import os
import shutil
import time
import urllib.request

from common import (BASE, BASE_SHA, BASE_ZST, CHANNEL, DOWNLOAD, FRAME, REPO, SIZE, SSD,
                    check_member, digest, read, require, save, validate)


def fetch(url, path, limit, expected):
    partial = path.with_suffix(path.suffix + '.tmp')
    if path.is_file() and digest(path) == expected:
        return
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'YOLO-public-image', 'Accept-Encoding': 'identity'})
            with urllib.request.urlopen(req, timeout=120) as src, partial.open('wb') as dst:
                require(src.status == 200 and src.url.startswith('https://'), 'Unexpected HTTPS response')
                while block := src.read(2 << 20):
                    require(dst.tell() + len(block) <= limit, 'Oversized asset')
                    dst.write(block)
            require(digest(partial) == expected, f'Invalid SHA-256 for {path.name}')
            partial.replace(path)
            return
        except (OSError, EOFError, ValueError):
            partial.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def sources(work):
    c = validate(read(CHANNEL))
    path = work / 'release'
    (path / 'tools/n16_cutin').mkdir(parents=True, exist_ok=True)

    def get(pair):
        name, checksum = pair
        file = path / name
        fetch(f'https://raw.githubusercontent.com/{REPO}/{c["source_commit"]}/{name}', file, 1 << 20, checksum)
        check_member(name, checksum, file.read_bytes())

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(get, c['files'].items()))
    save(work / 'channel.json', c)
    print(c['version'], c['source_commit'], len(c['files']), 'files verified', flush=True)


class Parts:
    """One continuous Zstandard frame across verified GitHub asset boundaries."""
    def __init__(self, work):
        self.path = work / 'part'
        file = SSD / BASE / 'parts.json'
        require(digest(file) == 'd729235702563e972ee1873ce36e8efcb60df867d6096f8780f2d9507b48fd37',
                'Wrong base index')
        self.parts = iter(read(file))
        self.src = None
        self.sha = sha256()

    def read(self, count):
        while True:
            if self.src is None:
                part = next(self.parts, None)
                if not part:
                    return b''
                print('Downloading', part['name'], flush=True)
                fetch(DOWNLOAD + 'ssd-' + BASE + '/' + part['name'], self.path, part['size'], part['sha256'])
                self.src = self.path.open('rb')
            block = self.src.read(count)
            if block:
                self.sha.update(block)
                return block
            self.src.close()
            self.src = None
            self.path.unlink()

    def seekable(self):
        return False

    def readable(self):
        return True


def decode(work):
    parts = Parts(work)
    zero = bytes(1 << 20)
    h = sha256()
    output = work / 'working.img'
    print('Initial free GiB', shutil.disk_usage(work).free >> 30, flush=True)
    with zstd.ZstdFile(parts, 'rb') as src, output.open('xb') as dst:
        while block := src.read(FRAME):
            require(len(block) == FRAME and dst.tell() + FRAME <= SIZE, 'Invalid disk length')
            h.update(block)
            view = memoryview(block)
            for offset in range(0, FRAME, len(zero)):
                if block.startswith(zero, offset):
                    dst.seek(len(zero), 1)
                else:
                    dst.write(view[offset:offset + len(zero)])
        dst.truncate()
        dst.flush()
        os.fsync(dst.fileno())
    require(parts.sha.hexdigest() == BASE_ZST and h.hexdigest() == BASE_SHA and output.stat().st_size == SIZE,
            'Base image does not match public release')
    print('Verified public 40 GiB image', h.hexdigest(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('work', type=Path)
    parser.add_argument('--source-only', action='store_true')
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    sources(args.work / "live")
    if not args.source_only:
        decode(args.work)
