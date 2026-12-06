"""Non-GPU hardware sampling and bounded, USB-exportable viewer snapshots."""
import asyncio
import base64
import hashlib
import json
import logging
import sys
from pathlib import Path
import time
import uuid

from .diagnostics import Store, clean

class HardwareSampler:
    def __init__(self, proc=Path('/proc/stat'), thermal=Path('/sys/class/thermal'), meminfo=Path('/proc/meminfo'), gpu_paths=None):
        self.proc, self.thermal = Path(proc), Path(thermal)
        self.previous = None
        self.meminfo=Path(meminfo)
        self.gpu_paths=[Path(p) for p in (gpu_paths if gpu_paths is not None else (
            '/sys/devices/platform/17000000.gpu/load',
            '/sys/devices/platform/bus@0/17000000.gpu/load',
            '/sys/devices/17000000.ga10b/load',
            '/sys/devices/platform/17000000.ga10b/load',
            '/sys/class/devfreq/17000000.gpu/device/load'))]

    def sample(self):
        cpu = None
        try:
            line = self.proc.read_text().splitlines()[0].split()
            if line[0] != 'cpu': raise ValueError('Missing aggregate CPU')
            values = [int(x) for x in line[1:9]]  # guest already counted in user/nice
            if len(values) != 8 or min(values) < 0: raise ValueError('Invalid CPU counters')
            current = (sum(values), values[3] + values[4])
            if self.previous:
                total, idle = (current[i] - self.previous[i] for i in (0, 1))
                if total > 0 and 0 <= idle <= total:
                    cpu = round(100 * (total - idle) / total, 1)
            self.previous = current
        except (OSError, ValueError, IndexError):
            self.previous = None
        temperatures = []
        try:
            zones = list(self.thermal.glob('thermal_zone*'))[:64]
        except OSError:
            zones = []
        for zone in zones:
            try:
                kind = (zone/'type').read_text().strip().lower()
                if not any(name in kind for name in ('cpu', 'gpu', 'soc', 'tj')): continue
                value = int((zone/'temp').read_text()) / 1000
                if -20 <= value <= 150: temperatures.append(value)
            except (OSError, ValueError): pass
        memory={'ram_percent':None,'ram_used_bytes':None,'ram_total_bytes':None}
        try:
            values={line.split(':')[0]:int(line.split()[1])*1024 for line in self.meminfo.read_text().splitlines() if line.startswith(('MemTotal:','MemAvailable:'))}
            total,available=values['MemTotal'],values['MemAvailable']
            if not 0<=available<=total or total<=0:raise ValueError('Invalid memory counters')
            memory={'ram_percent':round(100*(total-available)/total,1),'ram_used_bytes':total-available,'ram_total_bytes':total}
        except (OSError,ValueError,KeyError,IndexError):pass
        gpu=None;gpu_source=None
        for path in self.gpu_paths:
            try:
                load=int(path.read_text().strip())
                if 0<=load<=1000:gpu=round(load/10,1);gpu_source=str(path)
                break
            except FileNotFoundError:continue
            except (OSError,ValueError):break
        return {**memory,'gpu_percent':gpu,'gpu_source':gpu_source,'cpu_percent':cpu, 'temperature_c':round(max(temperatures),1) if temperatures else None,
                'temperature_basis':'maximum CPU/GPU/SoC junction zone', 'sampled_monotonic_s':time.monotonic()}


class JournalSink:
    """Use the existing privileged journal collector; never chmod SSD folders."""
    def append(self,event,**fields):
        print(json.dumps({'sidevision_event':event,**fields},ensure_ascii=False),file=sys.stdout,flush=True)


def save_snapshot(root, value):
    # Same redacted JSON as the viewer API. Split to preserve the full snapshot
    # inside the existing 16 KiB record bound, 64 MiB SSD and A/B USB rotation.
    raw = json.dumps(clean(value),ensure_ascii=False,allow_nan=False,sort_keys=True).encode()
    if len(raw) > 262144: raise ValueError('Viewer diagnostic snapshot exceeds 256 KiB')
    digest = hashlib.sha256(raw).hexdigest()
    encoded = base64.b64encode(raw).decode('ascii')
    chunks = [encoded[i:i+8000] for i in range(0,len(encoded),8000)]
    store = root if isinstance(root,(Store,JournalSink)) else Store(root)
    snapshot_id = uuid.uuid4().hex
    for i, chunk in enumerate(chunks):
        store.append('viewer_snapshot', snapshot_id=snapshot_id, snapshot_sha256=digest, part=i, parts=len(chunks),
                     encoding='base64-utf8-json', data=chunk)
    return digest


async def periodic_snapshots(collect, root, status, interval=300, clock=time.monotonic, sleep=asyncio.sleep):
    store = JournalSink()
    due = clock()  # first snapshot immediately, then every five monotonic minutes
    while True:
        await sleep(max(0,due-clock()))
        try:
            value = await collect()
            digest = await asyncio.to_thread(save_snapshot,store,value)
            status.update(state='submitted_to_diagnostic_collector',last_saved_utc_s=time.time(),snapshot_sha256=digest,error=None)
        except Exception as error:
            status.update(state='failed',error=str(error)[:200])
            logging.exception('Periodic viewer diagnostic snapshot failed')
        due = max(due + interval, clock() + 1)
