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
    def __init__(self, src, parts, archive_hash):
        self.archive_hash = archive_hash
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
        self.archive_hash.update(data)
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
        assert rel['factory_detector'] == rel['version'] == rel['viewer_adapter_version'] == impl['VERSION']
        assert rel['jetson_commit'] == rel['first_update_tested_commit'] and rel['setup_revision'] == 2
        assert rel['detector_source_files'] >= 20 and rel['first_update_min_version'] == rel['version']
        parts = json.loads((lib / 'parts.json').read_bytes())
        # The final entry is an uncompressed ZIP64 member. Hash its exact header, data
        # and trailer as well as checking the embedded SSD without another 10 GB pass.
        archive_hash = sha256()
        assert full.getinfo(image).compress_type == zipfile.ZIP_STORED
        with full.open(image) as src, open(os.devnull, 'wb') as target:
            offset = full.fp.tell()
            assert 0 < offset < 64 << 20
            with offline.open('rb') as raw:
                archive_hash.update(raw.read(offset))
            checked = CheckedReader(src, parts, archive_hash)
            with zstd.ZstdFile(checked, 'rb') as stream:
                impl['reconstruct'](stream, target, impl['changes'](lib / 'first-update.bin'))
            assert checked.index == len(parts) == 19 and checked.size == rel['compressed_bytes'] and not src.read(1)
            assert checked.sha.hexdigest() == rel['compressed_sha256']
        with offline.open('rb') as raw:
            raw.seek(offset + checked.size)
            assert 0 < offline.stat().st_size - raw.tell() < 1 << 20
            archive_hash.update(raw.read())
        print('PASS', json.dumps(dict(offline_sha256=archive_hash.hexdigest(), offline_bytes=offline.stat().st_size,
              offline_entries=len(full.namelist()), setup_entries=len(files),
              compressed_bytes=checked.size, verified_base_parts=checked.index, image_bytes=rel['image_bytes'],
              image_sha256=rel['image_sha256'], version=rel['version'], first_update_required=True)))


if __name__ == '__main__':
    check(*(Path(name).resolve(strict=True) for name in sys.argv[1:]))
