"""Record only numeric health fields from an existing JetLink HUD snapshot.

Runs in a separate, low-priority process with the host's existing Cap'n Proto
runtime. No network, USB IO, actuation, raw capture, or Sidevision GPU access.
"""
import argparse
import base64
import binascii
import json
import os
from pathlib import Path
import stat
import struct
import time

PACKET = Path('/dev/shm/carrot-jetlink-hud.packet')
HOST = Path('/opt/carrot-jetlink/current')
HEADER = struct.Struct('<d')
MAX_PACKET = 512 * 1024
MAX_EVENT = 8 * 1024
STATE = ('green', 'yellow', 'red', 'danger')


def number(value, lower, upper):
    if type(value) in (int, float) and lower <= value <= upper:
        return round(value, 2)
    return None


def values(seq, lower, upper):
    if len(seq) > 32:
        return []
    return [number(v, lower, upper) for v in seq]


def decode_event(event, raw):
    with event.from_bytes(raw, traversal_limit_in_words=2048, nesting_limit=12) as msg:
        if msg.which() != 'deviceState' or not msg.valid or msg.logMonoTime <= 0:
            return None
        d = msg.deviceState
        cpu = values(d.cpuUsagePercent, 0, 100)
        usable = cpu and all(v is not None for v in cpu)
        state = str(d.thermalStatus)
        maximum = number(d.maxTempC, 1, 160)
        if not usable and maximum is None:
            return None
        return int(msg.logMonoTime), {
            'comma_cpu_per_core_percent': cpu,
            'comma_cpu_mean_percent': round(sum(cpu) / len(cpu), 2) if usable else None,
            'comma_cpu_peak_core_percent': max(cpu) if usable else None,
            'comma_cpu_temp_c': values(d.cpuTempC, 1, 160),
            'comma_gpu_temp_c': values(d.gpuTempC, 1, 160),
            'comma_max_temp_c': maximum,
            'comma_memory_percent': number(d.memoryUsagePercent, 0, 100),
            'comma_disk_free_percent': number(d.freeSpacePercent, 0, 100),
            'comma_gpu_percent': number(d.gpuUsagePercent, 0, 100),
            'comma_fan_target_percent': number(d.fanSpeedPercentDesired, 0, 100),
            'comma_thermal_state': state if state in STATE else None,
        }


def snapshot(data, now, decode):
    if not HEADER.size < len(data) <= MAX_PACKET + HEADER.size:
        return None
    stamp, = HEADER.unpack_from(data)
    if not 0 <= now - stamp <= 1:
        return None
    packet = json.loads(data[HEADER.size:])
    if type(packet) is not dict or type(packet.get('version')) is not int or packet['version'] != 1:
        return None
    for flag in ('valid', 'alive'):
        obj = packet.get(flag)
        if type(obj) is not dict or obj.get('deviceState') is not True:
            return None
    received, events = packet.get('received'), packet.get('events')
    sent = packet.get('sent')
    if type(received) is not dict or type(events) is not dict:
        return None
    rx = received.get('deviceState')
    if type(sent) not in (float, int) or type(rx) not in (float, int):
        return None
    if not 0 <= sent - rx <= 3:
        return None
    encoded = events.get('deviceState')
    if type(encoded) is not str or len(encoded) > ((MAX_EVENT + 2) // 3) * 4:
        return None
    body = base64.b64decode(encoded, validate=True)
    if len(body) > MAX_EVENT:
        return None
    answer = decode(body)
    if answer is None:
        return None
    identity, row = answer
    label = packet.get('external_compute_label')
    return identity, {**row, 'jetson_inference_active': label == 'jetSON' if type(label) is str else None}


def read_packet(path):
    # Only the existing regular, bounded snapshot. Never follow a link or block
    # on a FIFO/device placed in this shared directory.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    with os.fdopen(fd, 'rb') as stream:
        st = os.fstat(stream.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid():
            return b''
        if not HEADER.size < st.st_size <= MAX_PACKET + HEADER.size:
            return b''
        return stream.read(MAX_PACKET + HEADER.size + 1)


def collect(once=False, interval=10):
    import capnp
    root = HOST.resolve(strict=True)
    cereal = root / 'openpilot/cereal'
    schema = capnp.load(str(cereal / 'log.capnp'), imports=[
        str(cereal), str(root / 'opendbc_repo/opendbc/car')])
    os.nice(5)
    last = None
    while True:
        try:
            result = snapshot(read_packet(PACKET), time.monotonic(), lambda data: decode_event(schema.Event, data))
        except (OSError, ValueError, OverflowError, TypeError, RecursionError, binascii.Error, capnp.KjException, struct.error):
            result = None
        if result is not None and result[0] != last:
            last, metrics = result
            print(json.dumps({'sidevision_event': 'comma_performance', 'schema': 1, **metrics},
                             allow_nan=False, separators=(',', ':')), flush=True)
        if once:
            return
        time.sleep(interval)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--interval', type=int, choices=(2, 10), default=10)
    args = parser.parse_args()
    collect(args.once, args.interval)
