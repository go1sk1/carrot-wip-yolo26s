"""Inspect the published setup ZIP and stream the complete offline kit through its installed reconstruction code."""
from compression import zstd
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
import zipfile


class CheckedReader:
    def __init__(self, src, parts):
        self.src = src
        self.sha = sha256()
        self.size = 0
        self.parts = parts
        self.index = 0
        self.current = sha256()
        self.offset = 0

    def read(self, count):
        data = self.src.read(count)
        self.size += len(data)
        self.sha.update(data)
        rest = memoryview(data)
        while rest:
            part = self.parts[self.index]
            n = min(part['size'] - self.offset, len(rest))
            self.current.update(rest[:n])
            self.offset += n
            rest = rest[n:]
            if self.offset == part['size']:
                assert self.current.hexdigest() == part['sha256']
                self.offset = 0
                self.current = sha256()
                self.index += 1
        return data

    def readable(self):
        return True

    def seekable(self):
        return False


def check(setup, extracted, offline):
    assert __debug__
    prefix = extracted.name + '/'
    with zipfile.ZipFile(setup) as small, zipfile.ZipFile(offline) as full:
        rel = json.loads(small.read(prefix + 'support/release.json'))
        image = prefix + rel['image_file']
        files = small.namelist()
        assert len(set(files)) == len(files) == 53 and full.namelist() == files + [image]
        for name in files:
            assert name.startswith(prefix) and '..' not in name
            assert small.read(name) == full.read(name) == (extracted / name[len(prefix):]).read_bytes()
        for line in small.read(prefix + 'SHA256SUMS.txt').decode().splitlines():
            sha, name = line.split('  ', 1)
            assert sha256(small.read(prefix + name)).hexdigest() == sha
        lib = extracted / 'support'
        impl = runpy.run_path(str(lib / 'prepare.py'))
        assert impl['DISK'] == rel['image_sha256'] and impl['OVERLAY'] == rel['overlay_sha256']
        assert rel['first_update_required'] and not rel['detector_automatic_updates']
        parts = json.loads((lib / 'parts.json').read_bytes())
        with full.open(image) as src, open(os.devnull, 'wb') as target:
            checked = CheckedReader(src, parts)
            with zstd.ZstdFile(checked, 'rb') as stream:
                impl['reconstruct'](stream, target, impl['changes'](lib / 'first-update.bin'))
            assert checked.index == len(parts) == 19 and checked.size == rel['compressed_bytes'] and not src.read(1)
            assert checked.sha.hexdigest() == rel['compressed_sha256']
        print('PASS', json.dumps(dict(offline_entries=len(full.namelist()), setup_entries=len(files),
              compressed_bytes=checked.size, verified_base_parts=checked.index, image_bytes=rel['image_bytes'],
              image_sha256=rel['image_sha256'], version=rel['version'], first_update_required=True)))


if __name__ == '__main__':
    check(*(Path(name).resolve(strict=True) for name in sys.argv[1:]))
