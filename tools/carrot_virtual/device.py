"""Transient, unprivileged bench processes. Stdlib only until GPU mode is requested.

This file runs in memory over two owner-authenticated SSH sessions. No route
files, parameters, CAN, message bus, live inference sockets or recording paths.
"""
import base64
import hashlib
import hmac
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import select
import socket
import struct
import sys
import threading
import time

COMMA = "192.168.60.1"
ROOT = Path("/run/carrot-data/sidevision-learning")
N16 = "01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a"
SIZE = struct.Struct("!II")
MAX = 2 << 20
CLOCK = time.monotonic
MODES = ("link", "yolo", "n16")


def check_state(state, nonce):
    flags = state.get("device") or {}
    if (state.get("schema") != "sidevision-maintenance-v1" or state.get("nonce") != nonce
            or flags.get("is_offroad") is not True or flags.get("is_onroad") is not False
            or state.get("services") != {}):
        raise ValueError("offroad_required")


def offroad():
    nonce = secrets.token_hex(16)
    conn = http.client.HTTPConnection(COMMA, 7000, timeout=.45)
    start = CLOCK()
    try:
        conn.request("GET", "/api/sidevision/maintenance?nonce="+nonce, headers={"Cache-Control":"no-cache"})
        answer = conn.getresponse()
        raw = answer.read(16385)
        if answer.status != 200 or len(raw) > 16384 or CLOCK()-start > .5:
            raise ValueError("stale_status")
        check_state(json.loads(raw), nonce)
    finally:
        conn.close()


class Gate:
    """Fail closed on the first bad sample, even if the GPU is still loading."""
    def __init__(self):
        self.last = 0
        self.deadline = CLOCK()+600
        self.stop = threading.Event()
        self.ready = threading.Event()

    def watch(self):
        try:
            start = CLOCK()
            while not self.stop.is_set():
                offroad()
                self.last = CLOCK()
                if self.last-start >= 3:
                    self.ready.set()
                if self.last >= self.deadline:
                    break
                self.stop.wait(.25)
        except Exception:
            pass
        self.stop.set()
        self.ready.set()

    def start(self):
        threading.Thread(target=self.watch, daemon=True).start()
        self.ready.wait(5)
        self.check()

    def check(self):
        if self.stop.is_set() or not self.ready.is_set() or CLOCK()-self.last >= 1 or CLOCK() >= self.deadline:
            raise ValueError("offroad_required")


def exact(stream, n):
    data = bytearray()
    while len(data) < n:
        chunk = stream.recv(n-len(data))
        if not chunk:
            raise EOFError()
        data.extend(chunk)
    return bytes(data)


def packet(key, tag, seq, body):
    if not 0 < len(body) <= MAX:
        raise ValueError("frame_size")
    raw = SIZE.pack(seq, len(body))+body
    return hmac.digest(key, tag+raw, "sha256")+raw


def receive(stream, key, tag, seq):
    sig = exact(stream, 32)
    prefix = exact(stream, SIZE.size)
    ident, size = SIZE.unpack(prefix)
    if ident != seq or not 0 < size <= MAX:
        raise ValueError("sequence_or_size")
    body = exact(stream, size)
    if not hmac.compare_digest(sig, hmac.digest(key, tag+prefix+body, "sha256")):
        raise ValueError("session_mismatch")
    return body


def metrics(previous):
    current = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    result = {}
    if previous:
        total = sum(current)-sum(previous)
        if total > 0:
            idle = sum(current[3:5])-sum(previous[3:5])
            result["cpu"] = round(100*(1-idle/total), 1)
    previous[:] = current
    info = {ln.split(":")[0]: int(ln.split()[1]) for ln in Path("/proc/meminfo").read_text().splitlines()
            if ln.startswith(("MemTotal:", "MemAvailable:"))}
    result["ram"] = round(100*(1-info["MemAvailable"]/info["MemTotal"]), 1)
    temps = []
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            name = (zone/"type").read_text().lower()
            if any(k in name for k in ("cpu", "gpu", "soc", "tj-", "cluster")):
                t = float((zone/"temp").read_text())/1000
                if 0 < t < 140:
                    temps.append(t)
        except (ValueError, OSError):
            continue
    if temps:
        result["temp"] = round(max(temps), 1)
    for path in [Path("/sys/devices/platform/bus@0/17000000.gpu/load"),
                 Path("/sys/devices/17000000.gpu/load"), Path("/sys/class/devfreq/17000000.gpu/device/load")]:
        try:
            v = float(path.read_text())/10
            if 0 <= v <= 100:
                result["gpu"] = round(v, 1)
                break
        except (ValueError, OSError):
            continue
    if result.get("temp", 0) >= 85 or result["ram"] > 94:
        raise ValueError("resource_limit")
    return result


class Health:
    def __init__(self):
        self.prev = []
        self.data = metrics(self.prev)
        self.at = CLOCK()

    def get(self):
        if CLOCK()-self.at >= .5:
            self.data = metrics(self.prev)
            self.at = CLOCK()
        return self.data


def n16_input(cv, frame, out):
    """Two copies of one view, no camera calibration. For GPU load only."""
    img = cv.resize(frame, (512, 256))
    yuv = cv.cvtColor(img, cv.COLOR_BGR2YUV_I420)
    y = yuv[:256]
    for c in range(4):
        out[:, c] = y[c % 2::2, c // 2::2]
    out[:, 4:] = yuv[256:].reshape(2, 128, 256)


class Gpu:
    def __init__(self, mode, gate):
        self.engines = []
        self.gate = gate
        self.drive = None
        self.road = None
        self.mode = mode
        try:
            self.prepare()
        except BaseException:
            self.close()
            raise

    def prepare(self):
        # Load only the owner-installed, signed observation release. Standalone engines.
        import importlib.util
        spec = importlib.util.spec_from_file_location("bench_update_reader", ROOT/"app-updater/app_updater.py")
        updater = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(updater)
        target, release = updater.verified_folder(ROOT, updater.selected(ROOT))
        if release.get("vehicle_control_enabled") is not False or release.get("local_baseline"):
            raise ValueError("missing_profile")
        sys.path.insert(0, str(target))
        from tools.sidevision import cooperative, native_trt, road
        from tools.sidevision.trt_backend import TrtEngine
        import cv2
        import numpy as np
        cv2.setNumThreads(1)
        self.cv, self.np, self.native, self.seg = cv2, np, native_trt, road
        models = ROOT/"models"
        cfg = cooperative.load_config(ROOT, verify_models=True)
        if not cfg:
            raise ValueError("missing_profile")
        self.meta = json.loads((models/"model-meta.json").read_text())
        self.size = native_trt.detector_size(self.meta)

        def engine(path):
            self.gate.check()
            item = TrtEngine(str(path))
            self.engines.append(item)
            for name in item.inputs:
                item.host_input(name).fill(0)
            item.warm()
            return item

        self.det = engine(models/"yolo26s-fp16.plan")
        if self.det.input_shapes != {"images":(1,3,*native_trt.input_shape(self.size))}:
            raise ValueError("invalid_detector")
        rp = models/"yolop-fp16.plan"
        # Some app versions use only the comma road prediction.
        if rp.is_file() and not rp.is_symlink():
            if ("yolop-fp16.plan" in cfg["models"] or
                cooperative.digest(rp) == "8409e5d993f41ea85abc704a21fb7f3970186b5033b36decea95ba4376b47244"):
                self.road = engine(rp)
        if self.mode == "n16":
            free = int(next(s.split()[1] for s in Path("/proc/meminfo").read_text().splitlines()
                            if s.startswith("MemAvailable:")))
            if free < 2600*1024:
                raise ValueError("resource_limit")
            for root in (Path("/opt/carrot-jetlink/cache/engines"), Path("/opt/carrot-jetlink/current/cache/engines")):
                for plan in sorted(root.glob(N16[:16]+".*.plan")):
                    meta = json.loads(plan.with_suffix(".json").read_text())
                    if meta.get("spec", {}).get("sha256") != N16 or plan.is_symlink():
                        continue
                    if meta.get("imported_plan_sha256") and cooperative.digest(plan) != meta["imported_plan_sha256"]:
                        continue
                    self.drive = engine(plan)
                    if self.drive.input_shapes.get("new_img") != (2, 6, 128, 256):
                        raise ValueError("invalid_n16")
                    self.drive.host_input("traffic_convention").flat[0] = 1
                    return
            raise ValueError("missing_n16")

    def run(self, jpeg):
        cv, np = self.cv, self.np
        frame = cv.imdecode(np.frombuffer(jpeg, np.uint8), cv.IMREAD_COLOR)
        if frame is None or frame.shape[0] > 1280 or frame.shape[1] > 2048:
            raise ValueError("bad_image")
        start = CLOCK()
        result = {}
        if self.drive:
            n16_input(cv, frame, self.drive.host_input("new_img"))
            values = self.drive.run()
            for name, value in values.items():
                if name.startswith("next_") and name[5:] in self.drive.inputs:
                    np.copyto(self.drive.host_input(name[5:]), value)
            if not np.isfinite(values["outputs"]).all():
                raise ValueError("invalid_n16")
            result["n16_ms"] = round((CLOCK()-start)*1000, 3)
        self.gate.check()
        a = CLOCK()
        _, tx = self.native.prepare(frame, self.size, out=self.det.host_input("images"))
        boxes = self.native.decode(next(iter(self.det.run().values())), tx, self.meta)
        result["yolo_ms"] = round((CLOCK()-a)*1000, 3)
        result["boxes"] = boxes[:64]
        if self.road:
            self.gate.check()
            a = CLOCK()
            key = next(iter(self.road.inputs))
            _, tx = self.seg.prepare(frame, "yolop", self.road.input_shapes[key][2:], out=self.road.host_input(key))
            y = self.road.run()
            masks = self.seg.decode(y["road"], y["lane"], tx, "yolop")
            result["road_ms"] = round((CLOCK()-a)*1000, 3)
            result["masks"] = [base64.b64encode(cv.imencode(".png", cv.resize(mask.astype(np.uint8)*255,
                (320, 192), interpolation=cv.INTER_NEAREST))[1]).decode() for mask in masks]
        result["compute_ms"] = round((CLOCK()-start)*1000, 3)
        return result

    def close(self):
        for item in reversed(self.engines):
            item.close()
        self.engines.clear()


def usb_ip():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect((COMMA, 7000))
        ip = probe.getsockname()[0]
    if not re.fullmatch(r"192\.168\.60\.\d{1,3}", ip) or ip in (COMMA, "192.168.60.0", "192.168.60.255"):
        raise ValueError("no_usb")
    return ip


def output(value):
    sys.stdout.write(json.dumps(value, allow_nan=False, separators=(",", ":"))+"\n")
    sys.stdout.flush()


def stopped(stream, gate, watch_stdin=False):
    # Wake for a state change or disconnect even when playback is paused.
    start = CLOCK()
    while CLOCK()-start < 90:
        gate.check()
        ready = select.select([stream, sys.stdin] if watch_stdin else [stream], [], [], .2)[0]
        if watch_stdin and sys.stdin in ready:
            return True
        if stream in ready:
            return False
    return True


def virtual_state(frame):
    """Only numerical observations. No CAN frames, controls, session IDs or GPS."""
    car = frame.get("car", {})
    radar = frame.get("radar", {})
    def target(t):
        return [t["d"], t["y"], t["dv"]] if t else None
    return {"fid":frame["fid"], "speed":car.get("speed"), "angle":car.get("angle"),
            "left":car.get("left"), "right":car.get("right"), "brake":car.get("brake"),
            "lead":target(radar.get("lead")), "has_radar":"radar" in frame,
            "crossing":bool(frame.get("cutin") or radar.get("risk")),
            "points":[target(p) for p in frame.get("tracks", [])[:128]]}


def encode_frame(frame):
    data = json.dumps(virtual_state(frame), allow_nan=False, separators=(",", ":")).encode("ascii")
    return struct.pack("!I", len(data))+data+frame["jpeg"]


def decode_frame(raw):
    n, = struct.unpack("!I", raw[:4])
    if not 0 < n <= 16384 or len(raw) <= n+4:
        raise ValueError("invalid_frame")
    info = json.loads(raw[4:4+n])
    if type(info.get("fid")) is not int or len(info["points"]) > 128:
        raise ValueError("invalid_frame")
    return info, raw[n+4:]


def preview(info):
    """Read-only display logic shared by PC and the separate Jetson process."""
    lead = info["lead"]
    if info["crossing"]:
        status = "entry"
    elif not info["has_radar"]:
        status = "unavailable"
    elif not lead:
        status = "clear"
    elif lead[0] > 0 and lead[2] < -.2 and lead[0] / -lead[2] <= 5:
        status = "closing"
    else:
        status = "lead"
    return dict(status=status, source=info["fid"], points=len(info["points"]))



def jetson(key, mode):
    gate = Gate()
    gpu = None
    try:
        address = usb_ip()
        gate.start()
        health = Health()
        if mode != "link":
            gpu = Gpu(mode, gate)
        gate.check()
        with socket.socket() as listener:
            listener.bind((address, 0))
            listener.listen(1)
            output(dict(ready=True, ip=address, port=listener.getsockname()[1], mode=mode,
                        road=bool(gpu and gpu.road)))
            if stopped(listener, gate, True):
                return
            conn, peer = listener.accept()
        with conn:
            if peer[0] != COMMA:
                raise ValueError("wrong_peer")
            conn.settimeout(3)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for seq in range(12000):
                if stopped(conn, gate, True):
                    return
                payload = receive(conn, key, b"image", seq)
                gate.check()
                conn.sendall(packet(key, b"ack", seq, b"ok"))
                info, jpeg = decode_frame(payload)
                value = gpu.run(jpeg) if gpu else {}
                value["preview"] = preview(info)
                value["jetson"] = health.get()
                gate.check()
                conn.sendall(packet(key, b"result", seq, json.dumps(value, allow_nan=False).encode()))
    finally:
        gate.stop.set()
        if gpu:
            gpu.close()


def roundtrip(conn, key, seq, frame):
    start = CLOCK()
    conn.sendall(packet(key, b"image", seq, frame))
    if receive(conn, key, b"ack", seq) != b"ok":
        raise ValueError("bad_ack")
    ack = CLOCK()
    raw = receive(conn, key, b"result", seq)
    end = CLOCK()
    result = json.loads(raw)
    result.update(usb_ms=round(1000*(ack-start), 3), total_ms=round(1000*(end-start), 3))
    return result


def comma(key, config):
    host = config["ip"]
    if not re.fullmatch(r"192\.168\.60\.\d{1,3}", host) or not 1024 <= config["port"] <= 65535:
        raise ValueError("no_usb")
    health = Health()
    with socket.create_connection((host, config["port"]), timeout=4, source_address=(COMMA, 0)) as conn:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        output(dict(ready=True))
        start = CLOCK()
        for seq in range(12000):
            ready = select.select([sys.stdin, conn], [], [], 90)[0]
            if not ready or conn in ready or CLOCK()-start >= 600:
                return
            line = sys.stdin.buffer.readline(3*MAX)
            if not line:
                return
            message = json.loads(line)
            if message["seq"] != seq:
                raise ValueError("sequence_or_size")
            frame = base64.b64decode(message["frame"], validate=True)
            result = roundtrip(conn, key, seq, frame)
            if result["preview"]["source"] != message["fid"]:
                raise ValueError("sequence_or_size")
            result.update(comma=health.get(), seq=seq, fid=message["fid"])
            output(result)


def run():
    # Reserve the SSH stdout pipe for protocol data, including during TensorRT startup.
    saved = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = os.fdopen(saved, "w", buffering=1, encoding="utf-8")
    config = json.loads(sys.stdin.buffer.readline(2048))
    key = bytes.fromhex(config.pop("key"))
    if len(key) != 32 or config.get("mode") not in MODES:
        raise ValueError("invalid_config")
    if config["role"] == "jetson":
        jetson(key, config["mode"])
    elif config["role"] == "comma":
        comma(key, config)


if __name__ == "__main__":
    try:
        run()
    except EOFError:
        pass
    except Exception as exc:
        reason = str(exc) if re.fullmatch("[a-z_0-9]{1,40}", str(exc)) else type(exc).__name__
        output({"error":reason})
