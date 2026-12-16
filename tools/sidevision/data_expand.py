"""Manual growth of the protected Orin SSD. No caller-selected device or size."""
import binascii
import fcntl
import hashlib
import json
import os
import shutil
import stat
import struct
import subprocess
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

DATA = Path('/run/carrot-data')
DISK = Path('/dev/nvme0n1')
PART = Path('/dev/nvme0n1p17')
SYS = Path('/sys/block/nvme0n1')
SFDISK = '/usr/sbin/sfdisk'
RESIZEPART = '/usr/bin/resizepart'
RESIZEFS = '/usr/sbin/resize2fs'
SECTOR = 512
IMAGE = 40 << 21  # sectors in the original 40 GiB SSD image
START = 24 << 21
ORIGINAL = IMAGE - 2048 - START
# SHA-256 of the 128 GPT entries on the released HotspotLocked and Split images.
# Normalizing ONLY the end LBA of p17 pins every other entry, GUID, flag and name.
FACTORY = 'e70036ed32dcfcac498f3b78427a2bd17b4f97bbcabc99968df26c9deb6bf49e'
UNSUPPORTED = '지원하는 캐롯 젯슨 NVMe SSD 구성이 아닙니다. 파티션을 변경하지 않습니다.'
CHECK = 'SSD 구성이나 파일 시스템을 확인할 수 없습니다. 추가 작업을 중단했습니다.'
BUSY = 'USB 백업이나 업데이트가 끝난 뒤 다시 확인하세요.'
POWER = '젯슨 입력 전원을 확인하세요. 전압이 불안정하거나 측정되지 않습니다.'
RECHECK = '저장 공간 상태가 바뀌었습니다. 다시 확인하세요.'


def require(ok, message=CHECK):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def number(path):
    return int(path.read_text().strip())


def command(*args, stdin=None, passed=(), timeout=15):
    # Fixed binaries in the read-only system. Never inherit a shell or user PATH.
    return subprocess.run(args, check=True, pass_fds=passed, input=stdin, text=True,
                          capture_output=True, timeout=timeout, env={
                              'PATH': '/usr/sbin:/usr/bin:/sbin:/bin', 'LC_ALL': 'C'
                          }).stdout.strip()


def power():
    inputs = [p.with_name(p.name.replace('_label', '_input'))
              for p in Path('/sys/bus/i2c/drivers/ina3221').glob('*/hwmon/hwmon*/in*_label')
              if p.read_text().strip() == 'VDD_IN']
    require(len(inputs) == 1 and 4750 <= number(inputs[0]) <= 5250, POWER)


def device():
    require(os.uname().machine == 'aarch64' and
            '# R36 (release), REVISION: 4.7' in Path('/etc/nv_tegra_release').read_text(), UNSUPPORTED)
    require(all(stat.S_ISBLK(p.lstat().st_mode) for p in (DISK, PART, Path('/dev/nvme0n1p1'))), UNSUPPORTED)
    require(os.stat('/').st_dev == os.stat('/dev/nvme0n1p1').st_rdev and
            number(SYS/'nvme0n1p1/ro') == 1 and os.statvfs('/').f_flag & os.ST_RDONLY, UNSUPPORTED)
    require(DATA.is_mount() and DATA.resolve() == DATA and
            DATA.stat().st_dev == PART.stat().st_rdev == os.stat('/opt/carrot-jetlink').st_dev and
            not os.statvfs(DATA).f_flag & os.ST_RDONLY, UNSUPPORTED)
    require(command('/usr/bin/findmnt', '-n', '-o', 'SOURCE,FSTYPE,FSROOT', '-T', DATA).split()
            == [str(PART), 'ext4', '/'], UNSUPPORTED)
    require(number(SYS/'queue/logical_block_size') == SECTOR and number(SYS/'ro') == 0 and
            number(SYS/PART.name/'ro') == 0 and number(SYS/PART.name/'start') == START and
            not any((SYS/PART.name/'holders').iterdir()), UNSUPPORTED)
    require(number(Path('/sys/fs/ext4')/PART.name/'errors_count') == 0)
    return number(SYS/'size'), number(SYS/PART.name/'size')


def filesystem():
    fields = dict(line.split(':', 1) for line in command('/usr/sbin/tune2fs', '-l', PART).splitlines() if ':' in line)
    require(fields['Filesystem volume name'].strip() == 'CARROTDATA' and
            fields['Filesystem state'].strip() == 'clean' and int(fields['Block size']) == 4096 and
            {'has_journal', 'extent', '64bit', 'resize_inode'} <= set(fields['Filesystem features'].split()))
    return int(fields['Block count']) * 8, fields['Filesystem UUID'].strip()


def read_table(fd, size):
    front = os.pread(fd, 34 * SECTOR, 0)
    require(len(front) == 34 * SECTOR)
    alternate = struct.unpack_from('<Q', front, SECTOR + 32)[0]
    require(alternate in (IMAGE - 1, size - 1) and alternate < size, UNSUPPORTED)
    tail = os.pread(fd, 33 * SECTOR, (alternate - 32) * SECTOR)
    if alternate != size - 1:
        # Some writers leave both GPT copies at the image boundaries. A stale
        # second table or nonempty metadata area at the SSD end is ambiguous.
        require(os.pread(fd, 33 * SECTOR, (size - 33) * SECTOR) == bytes(33 * SECTOR), UNSUPPORTED)
    return front + tail


def layout(table, size):
    require(IMAGE <= size <= 1 << 32 and len(table) == 67 * SECTOR, UNSUPPORTED)
    require(table[510:512] == b'\x55\xaa' and table[450] == 0xee and not any(table[462:510])
            and struct.unpack_from('<I', table, 454)[0] == 1
            and struct.unpack_from('<I', table, 458)[0] in (IMAGE - 1, size - 1), UNSUPPORTED)
    first = table[512:1024]
    last = table[-512:]
    entries = table[1024:34*512]
    require(entries == table[34*512:-512] and first[56:72] == last[56:72])
    end = struct.unpack_from('<Q', first, 32)[0]
    require(end in (IMAGE - 1, size - 1))
    for header, current, other, position in ((first, 1, end, 2), (last, end, 1, end-32)):
        require(header[:8] == b'EFI PART' and struct.unpack_from('<II', header, 8) == (65536, 92))
        require(not any(header[20:24]) and not any(header[92:]))
        require(binascii.crc32(header[:16] + bytes(4) + header[20:92]) == struct.unpack_from('<I', header, 16)[0])
        require(struct.unpack_from('<QQQQ', header, 24) == (current, other, 34, end-33))
        require(struct.unpack_from('<QIII', header, 72) == (position, 128, 128, binascii.crc32(entries)))
    target = (size - 33) // 2048 * 2048 - START
    offset = 16 * 128 + 40
    count = struct.unpack_from('<Q', entries, offset)[0] + 1 - START
    require(count in (ORIGINAL, target) and START + count <= end - 33, UNSUPPORTED)
    normalized = bytearray(entries)
    struct.pack_into('<Q', normalized, offset, START + ORIGINAL - 1)
    require(digest(normalized) == FACTORY, UNSUPPORTED)
    return count, target


def write_end(disk, length, passed=()):
    command(SFDISK, '--no-reread', '--no-tell-kernel', '--wipe', 'never',
            '--wipe-partitions', 'never', '-N', '17', disk, passed=passed,
            stdin=f'start={START}, size={length}\n', timeout=None)


def rehearse(table, size, target):
    # Only the two metadata regions occupy memory in this sparse anonymous file.
    fd = os.memfd_create('carrot-data-preview')
    try:
        os.ftruncate(fd, size * SECTOR)
        end = struct.unpack_from('<Q', table, 544)[0]
        os.pwrite(fd, table[:34*512], 0)
        os.pwrite(fd, table[34*512:], (end-32)*512)
        write_end('/proc/self/fd/'+str(fd), target, (fd,))
        result = read_table(fd, size)
        require(layout(result, size) == (target, target) and result[:446] == table[:446]
                and result[568:584] == table[568:584] and struct.unpack_from('<Q', result, 544)[0] == size - 1)
        return result
    finally:
        os.close(fd)


@dataclass(frozen=True)
class Plan:
    size: int
    table: bytes
    length: int
    kernel: int
    filesystem: int
    uuid: str
    target: int
    boot: str

    @property
    def state(self):
        if self.filesystem == self.target:
            return 'full'
        if self.length == self.target:
            return 'resume'
        return 'ready' if self.target - self.length >= 2048 * 1024 else 'small'

    @property
    def revision(self):
        return digest(self.table + f'{self.size}:{self.kernel}:{self.filesystem}:{self.uuid}:{self.boot}'.encode())

    def describe(self):
        return dict(state=self.state, current=self.filesystem*SECTOR, target=self.target*SECTOR,
                    revision=self.revision, free=shutil.disk_usage(DATA).free)


def inspect(fd):
    size, kernel = device()
    require(os.fstat(fd).st_rdev == DISK.stat().st_rdev and IMAGE <= size <= 1 << 32, UNSUPPORTED)
    table = read_table(fd, size)
    length, target = layout(table, size)
    fs, identity = filesystem()
    require(kernel in (ORIGINAL, target) and ORIGINAL <= fs <= kernel <= length <= target)
    return Plan(size, table, length, kernel, fs, identity, target,
                Path('/proc/sys/kernel/random/boot_id').read_text().strip())


def backup(plan):
    # This is a recovery record, never an automatic rollback: shrinking the
    # partition after online filesystem growth could truncate live data.
    folder = DATA/'partition-backups'
    for path in (DATA, folder):
        if path == folder:
            path.mkdir(mode=0o700, exist_ok=True)
        s = path.lstat()
        require(stat.S_ISDIR(s.st_mode) and s.st_uid == 0 and not s.st_mode & 0o022
                and s.st_dev == DATA.stat().st_dev)
    name = folder/(digest(plan.table) + '.json')
    record = json.dumps(dict(schema=1, sectors=plan.size, sector_size=512, fs_uuid=plan.uuid,
        sha256=digest(plan.table), first34=plan.table[:34*512].hex(), backup33=plan.table[34*512:].hex(),
        backup_lba=struct.unpack_from('<Q', plan.table, 544)[0]-32,
        warning='Metadata only. Never restore a smaller partition over a grown filesystem.'),
        sort_keys=True).encode()
    if not name.exists():
        temp = folder/('.'+os.urandom(16).hex())
        with temp.open('xb') as f:
            try:
                f.write(record)
                f.flush()
                os.fsync(f.fileno())
                os.replace(temp, name)
            finally:
                temp.unlink(missing_ok=True)
    s = name.lstat()
    require(stat.S_ISREG(s.st_mode) and s.st_uid == 0 and s.st_nlink == 1 and
            s.st_size == len(record) and name.read_bytes() == record)
    for directory in (folder, DATA):
        fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def apply(fd, plan, predicted, gate):
    backup(plan)
    require(inspect(fd) == plan, RECHECK)
    gate()
    if plan.length < plan.target:
        write_end(DISK, plan.target)
        os.fsync(fd)
    # A partially completed operation must be resumed from measured facts.
    # No GPT rewrite if only the kernel or the filesystem needs to catch up.
    require(read_table(fd, plan.size) == predicted)
    size, kernel = device()
    require(size == plan.size and kernel in (plan.kernel, plan.target))
    if kernel < plan.target:
        try:
            command(RESIZEPART, DISK, '17', str(plan.target))
        except subprocess.CalledProcessError:
            if device() != (plan.size, plan.target):
                raise ValueError('파티션 크기가 변경됐습니다. 젯슨을 재부팅하고 확장 가능 여부를 다시 확인하세요.')
    current = inspect(fd)
    require(current.kernel == current.length == current.target == plan.target and
            current.uuid == plan.uuid and current.filesystem == plan.filesystem and current.table == predicted)
    gate()
    command(RESIZEFS, PART, timeout=None)
    with PART.open('rb', buffering=0) as stream:
        os.fsync(stream.fileno())
    final = inspect(fd)
    require(final.state == 'full' and final.uuid == plan.uuid and final.table == predicted and
            final.target == plan.target)
    return dict(final.describe(), state='complete')


def maintain(root, manager, version, expected=None):
    """Called by the verified setup helper. Preview has no disk mutation."""
    with ExitStack() as stack:
        try:
            stack.enter_context(manager.update_lock(root))
            stack.enter_context(manager.update_lock(root, viewer=True))
            stack.enter_context(manager.idle_backup(root))
            disk = stack.enter_context(DISK.open('rb', buffering=0))
            fd = disk.fileno()
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(BUSY) from exc
        state = manager.state(root)
        require(state.get('active') == version and not state.get('transaction')
                and not manager.completion_pending(state) and not manager.pending_install(root)
                and not manager.park_target(root), BUSY)
        manager.require_setup_boot(root)
        plan = inspect(fd)
        if plan.state in ('full', 'small'):
            return plan.describe()
        require(all(os.access(p, os.X_OK) for p in (SFDISK, RESIZEPART, RESIZEFS, '/usr/bin/systemd-run')), UNSUPPORTED)
        require(shutil.disk_usage(DATA).free >= 8 << 20, '파티션 표를 백업할 여유 공간이 부족합니다.')
        if expected is not None:
            require(expected == plan.revision, RECHECK)
        predicted = rehearse(plan.table, plan.size, plan.target) if plan.length < plan.target else plan.table

        def sample():
            power()
            return manager.park_sample(allow_offroad=True)

        if expected is None:
            sample()
            return plan.describe()
        gate = manager.MaintenanceGate(sample=sample)
        gate()
        return apply(fd, plan, predicted, gate)
