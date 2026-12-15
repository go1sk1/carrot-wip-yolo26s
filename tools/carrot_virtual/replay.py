"""Deterministic virtual clock for the two replay roles. No control outputs."""
import bisect
import csv
import io
import json
import secrets
import device
import statistics

from drive import LIMIT_MS, number


def crossing(a, b):
    """An observation about a measured point, not the vehicle footprint or its intent."""
    if not a or not b:
        return False
    if a["id"] != b["id"] or not (a["radar"] and b["radar"]):
        return False
    return (0 < b["d"] <= 55 and abs(a["d"]-b["d"]) < 7 and a["y"]*b["y"] > 0
            and 1.8 <= abs(a["y"]) <= 4.5 and abs(b["y"]) < 1.8 and .25 <= abs(a["y"]-b["y"]) < 1.8)


def observations(drive):
    for i, f in enumerate(drive.frames):
        j = drive.at(f["t"]-.35)
        if not .25 <= f["t"]-drive.times[j] <= .55:
            continue
        prior = {v["id"]:v for v in drive.frames[j].get("tracks", []) if v["id"] is not None}
        if any(crossing(prior.get(p["id"]), p) for p in f.get("tracks", [])):
            f["cutin"] = True
            if not any(abs(drive.times[ix]-f["t"]) < .6 and lab == "진입 후보" for ix, lab in drive.events):
                drive.events.append((i, "진입 후보"))
    drive.events.sort()
    # Two in-memory endpoints exchange the exact same authenticated message
    # bodies as the USB bench. The virtual clock below is independent of CPU cost.
    key = secrets.token_bytes(32)
    for seq, f in enumerate(drive.frames):
        message = device.packet(key, b"image", seq, device.encode_frame(f))
        body = device.receive(Buffer(message), key, b"image", seq)
        info, _ = device.decode_frame(body)
        reply = device.packet(key, b"result", seq, json.dumps(device.preview(info)).encode())
        answer = json.loads(device.receive(Buffer(reply), key, b"result", seq))
        if answer["source"] != f["fid"]:
            raise ValueError("모의 응답과 녹화 프레임이 다릅니다.")
        f["preview"] = answer["status"]


class Buffer(io.BytesIO):
    def recv(self, size):
        return self.read(size)


def signal(f):
    key = f.get("preview") or device.preview(device.virtual_state(f))["status"]
    return {"entry":"진입 후보", "unavailable":"레이더 없음", "closing":"앞차 접근",
            "lead":"앞차 추적", "clear":"앞차 없음"}[key]


class Simulation:
    """A pause, backward seek or replay always gives the same causal output."""
    def __init__(self, drive, delay=80, loss=0):
        if not 0 <= delay <= 500 or loss not in (0, 5, 10, 20):
            raise ValueError("invalid link profile")
        self.drive, self.delay, self.loss = drive, delay, loss
        self.arrivals = []
        self.source = []
        self.dropped = []
        drops = 0
        for i, f in enumerate(drive.frames):
            if loss and (i+1) % loss == 0:
                drops += 1
            else:
                self.arrivals.append(f["t"]+delay/1000)
                self.source.append(i)
            self.dropped.append(drops)

    def result(self, i, now=None):
        now = self.drive.times[i] if now is None else now
        at = bisect.bisect_right(self.arrivals, now+1e-10)-1
        out = dict(index=None, age=None, state="대기", dropped=self.dropped[i],
                   accepted=at+1 if self.delay < LIMIT_MS else 0, arrived=at+1)
        if at >= 0:
            j = self.source[at]
            age = round(1000*(now-self.drive.times[j]), 5)
            out["age"] = age
            if age >= LIMIT_MS:
                out["state"] = "만료"
            else:
                out.update(index=j, state="유효")
        return out


def report(path, sim, samples, mode):
    """No image bytes, keys, addresses, session identifiers or absolute paths."""
    fields = ["seconds", "frame", "speed_kmh", "actual_accel_mps2", "steering_deg", "blinker_left",
              "blinker_right", "brake_pressed", "recorded_assist", "recorded_torque", "recorded_accel_mps2",
              "lead_m", "lead_relative_mps", "recorded_tracks", "recorded_boxes", "source_observation",
              "sim_delay_ms", "sim_drop_every_n", "sim_dropped", "sim_status", "sim_frame", "sim_age_ms",
              "sim_observation", "received_recorded_torque", "received_recorded_accel_mps2", "bench_mode", "usb_ms", "total_ms", "pc_ms", "yolo_ms", "road_ms", "n16_ms",
              "bench_boxes", "jet_cpu_pct", "jet_gpu_pct", "jet_ram_pct", "jet_temp_c",
              "comma_cpu_pct", "comma_ram_pct", "comma_temp_c"]
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        w = csv.writer(file)
        w.writerow(fields)
        for i, f in enumerate(sim.drive.frames):
            a, ctl = f.get("car", {}), f.get("ctl", {})
            lead = f.get("radar", {}).get("lead") or {}
            s = sim.result(i)
            j = s["index"]
            received = sim.drive.frames[j].get("ctl", {}) if j is not None else {}
            b = samples.get(i, {})
            row = [round(f["t"], 6), f["fid"], None if a.get("speed") is None else round(a["speed"]*3.6, 2),
                   a.get("accel"), a.get("angle"), a.get("left"), a.get("right"), a.get("brake"),
                   ctl.get("enabled"), ctl.get("torque") if ctl.get("lateral") else None,
                   ctl.get("accel") if ctl.get("longitudinal") else None, lead.get("d"), lead.get("dv"),
                   len(f["tracks"]) if "tracks" in f else None, len(f["boxes"]) if "boxes" in f else None, signal(f),
                   sim.delay, sim.loss, bool(sim.loss and (i+1)%sim.loss == 0), s["state"],
                   sim.drive.frames[j]["fid"] if j is not None else None, s["age"],
                   signal(sim.drive.frames[j]) if j is not None else None,
                   received.get("torque") if received.get("lateral") else None,
                   received.get("accel") if received.get("longitudinal") else None, mode if b else None]
            row += [number(b.get(k), 0) for k in ("usb_ms", "total_ms", "pc_ms", "yolo_ms", "road_ms", "n16_ms")]
            row.append(len(b["boxes"]) if "boxes" in b else None)
            for name, keys in (("jetson", ("cpu", "gpu", "ram", "temp")), ("comma", ("cpu", "ram", "temp"))):
                row += [number(b.get(name, {}).get(k), 0) for k in keys]
            w.writerow(row)


def summary(samples):
    if not samples:
        return "측정 대기"
    values = sorted(x["total_ms"] for x in samples.values())
    return f"{len(values)}장  ·  중앙 {statistics.median(values):.1f} ms  ·  P95 {values[(95*len(values)-1)//100]:.1f} ms"
