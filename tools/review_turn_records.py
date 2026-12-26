"""Read Jetson turn records locally. Print aggregates only, never send data."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import zlib

import numpy as np

from tools.replay_steering import distance_error, integrate, local_path
from yolop.turn_records import ROOT, read_records, recordings

KST = timezone(timedelta(hours=9))


def daytime(t):
    return 8 <= datetime.fromtimestamp(t // 1_000_000_000, KST).hour < 17


def identity(relay, v):
    return (relay, v["session"], v["model_id"], v["model_frame_id"],
            v.get("source_timestamp_ns", v.get("timestamp_ns")))


def _score(samples, frames, applied, metres):
    """Interpolate measured camera motion to exposure. Do not score across gaps."""
    series = defaultdict(dict)
    for key, sample in samples.items():
        p, t = sample.get("motion"), sample.get("pose_ns")
        if (sample.get("valid") is True and sample.get("gear") == "drive" and p and
                type(t) is int and abs(key[-1]-t) <= 100_000_000):
            series[key[:3]][t] = (p[0], p[1], p[5])
    errors = defaultdict(list)
    timelines = {}
    for name, poses in series.items():
        t = np.array(sorted(poses), dtype=np.int64)
        timelines[name] = t, np.array([poses[q] for q in t], dtype=float)
    for key, data in frames.items():
        model, result = data["model"], data["result"]
        if key[:3] not in timelines or not result.get("path_correction"):
            continue
        t, v = timelines[key[:3]]
        stamp = key[4]
        i = int(np.searchsorted(t, stamp, side="right"))-1
        if i < 0 or i+1 >= len(t):
            continue
        tt = (t[i:i+101]-stamp) * 1.e-9
        vv = v[i:i+101].copy()
        gaps = np.flatnonzero(np.diff(tt) > .12)
        if len(gaps):
            n = int(gaps[0])+1
            tt, vv = tt[:n], vv[:n]
        if len(tt) < 2 or not np.isfinite(vv).all():
            continue
        vv[0] += (vv[1]-vv[0]) * (-tt[0]/(tt[1]-tt[0]))
        tt[0] = 0.
        observed = local_path(integrate(tt, *vv.T), 0)
        path = np.column_stack((model["path_x"], model["path_y"])).astype(float)
        shifted = path.copy()
        delta = result["path_correction"]["delta_y"]
        shifted[:, 1] += np.asarray(delta)
        before, after = (distance_error(observed, line, metres) for line in (path, shifted))
        if before is not None and after is not None:
            errors["requests"].append((abs(before), abs(after)))
            if key in applied:
                errors["published"].append((abs(before), abs(after)))
    return {k: dict(n=len(values), native_median_m=round(float(np.median(np.array(values)[:, 0])), 4),
                    proposal_median_m=round(float(np.median(np.array(values)[:, 1])), 4))
            for k, values in errors.items()}



def _followup(samples, applied):
    """Count subsequent observations separately. No causal attribution to the MPC."""
    series = defaultdict(list)
    for key, s in samples.items():
        if s.get("valid") is True and s.get("gear") == "drive":
            series[key[:3]].append((key[-1], s))
    times = {}
    for name, values in series.items():
        values.sort(key=lambda item: item[0])
        times[name] = [stamp for stamp, _ in values]
    result = Counter()
    for key, receipt in applied.items():
        begin = receipt["timestamp_ns"]
        end = begin + 250_000_000
        name = key[:3]
        i = bisect_right(times.get(name, []), key[-1])
        observed = set()
        for stamp, s in series[name][i:i+8]:
            if stamp > end:
                break
            if begin < s.get("car_ns", 0) <= end:
                if s.get("wheel") is not None:
                    observed.add("wheel_angle")
                if s.get("pressed") or s.get("brake") or s.get("gas"):
                    observed.add("driver_input")
            if begin < s.get("control_ns", 0) <= end:
                if s.get("lat_active") is True and s.get("requested") is not None:
                    observed.add("lateral_command")
                elif s.get("lat_active") is False:
                    observed.add("lateral_inactive")
            if begin < s.get("output_ns", 0) <= end and s.get("output") is not None:
                observed.add("car_output")
        if not observed:
            observed.add("no_followup")
        result.update(observed)
    return result


def review(directory=ROOT, after_ns=0, limit_files=32):
    paths = list(recordings(directory))
    selected = [p for p in paths if daytime(int(p.name[5:24])) and
                p.stat().st_mtime_ns >= after_ns][-limit_files:]
    frames, acks, receipts, samples = {}, {}, {}, {}
    vetoes, planner_holds = {}, Counter()
    issues, counts, holds, authority, published, actions = (Counter() for _ in range(6))
    last_ns = 0
    gaps = defaultdict(lambda: [0, 0])
    source_errors = Counter()
    for path in selected:
        try:
            for row in read_records(path):
                at = row["at_ns"]
                if at < after_ns or not daytime(at):
                    continue
                last_ns = max(at, last_ns)
                relay, kind, data = row["relay_id"], row["kind"], row["data"]
                gaps[relay][0] = max(gaps[relay][0], row.get("dropped", 0))
                gaps[relay][1] = max(gaps[relay][1], row.get("errors", 0))
                if kind == "trace":
                    source_errors[relay] = max(source_errors[relay], data.get("errors", 0))
                    for s in data.get("samples", []):
                        samples[identity(relay, s)] = {k:s[k] for k in (
                            "motion", "pose_ns", "valid", "gear", "priority", "model_ms", "wheel", "pressed",
                            "brake", "gas", "lat_active", "requested", "output", "output_ns", "car_ns", "control_ns"
                        ) if k in s}
                    r = data.get("receipt")
                    if r and r["stage"] == "lateralPlan":
                        receipts[(identity(relay, r), r["candidate_sequence"])] = r
                    v = data.get("veto")
                    if v and v["stage"] == "lateralHold" and v.get("hold") in (
                            "response_mismatch", "response_unavailable", "native_bounds"):
                        vetoes[(identity(relay, v), v["candidate_sequence"])] = v
                elif kind == "ack":
                    acks[(identity(relay, data), data["sequence"])] = data
                elif kind == "frame":
                    m, result = data["model"], data["result"]
                    key = identity(relay, m)
                    if result.get("hold") != "gpu_budget" and (
                            identity(relay, result) != key or result["wide_frame_id"] != m["wide_frame_id"] or
                            result.get("always_lateral", False) is not m.get("always_lateral", False)):
                        issues["frame_mismatch"] += 1
                        continue
                    # Keep full paths only for requests. A part can contain thousands of
                    # masks, JPEG strips and four arrays of lane estimates.
                    if not result.get("path_correction"):
                        m = dict(active=m["active"], always_lateral=m.get("always_lateral", False))
                        result = dict(hold=result.get("hold"), guide=bool(result.get("guide")),
                                      calibrated_projection=bool(result.get("calibrated_projection")))
                    frames[key] = dict(model=m, result=result)
        except EOFError:
            issues["partial_tail"] += 1
        except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, zlib.error):
            issues["damaged_part"] += 1
    applied = {}
    for key, item in frames.items():
        m, result = item["model"], item["result"]
        mode = "always_lateral" if m.get("always_lateral") else "active" if m["active"] else "inactive"
        authority[mode] += 1
        if result.get("calibrated_projection"):
            counts["verified_geometry"] += 1
        if result.get("guide"):
            counts["guide"] += 1
        if result.get("hold"):
            holds[result["hold"]] += 1
            continue
        if not result.get("path_correction"):
            issues["missing_request"] += 1
            continue
        counts["requested"] += 1
        actions[mode] += 1
        ref = key, result["sequence"]
        ack, receipt = acks.get(ref), receipts.get(ref)
        if ack is not None and ack["accepted"] is True:
            counts["relay_accepted"] += 1
        elif ack is not None and ack["accepted"] is False:
            counts["relay_rejected"] += 1
        else:
            counts["relay_unknown"] += 1
        veto = vetoes.get(ref)
        if receipt and veto:
            issues["conflicting_decisions"] += 1
            continue
        event = receipt or veto
        if not event:
            continue
        stamp = event.get("timestamp_ns")
        if (event.get("always_lateral") is not m.get("always_lateral", False) or
                event.get("mode") != result["path_correction"]["mode"] or
                type(stamp) is not int or not 0 <= stamp - key[-1] <= 200_000_000 or
                (ack is not None and ack["accepted"] is not True)):
            issues["receipt_mismatch" if receipt else "veto_mismatch"] += 1
        elif receipt:
            applied[key] = receipt
            published[mode] += 1
        else:
            planner_holds[veto["hold"]] += 1
    model_ms = [s["model_ms"] for s in samples.values() if s.get("model_ms") is not None]
    return dict(files=len(selected), total_files=len(paths),
                last_kst=datetime.fromtimestamp(last_ns*1.e-9, KST).isoformat() if last_ns else None,
                motion_samples=len(samples), frames=len(frames), authority=authority, holds=holds,
                priority=Counter(s["priority"] for s in samples.values() if s.get("priority")),
                diagnostics=dict(dropped=sum(x[0] for x in gaps.values()), errors=sum(x[1] for x in gaps.values()),
                                 source_errors=sum(source_errors.values())),
                counts=counts, requests_by_authority=actions, published_by_authority=published,
                published=len(applied), planner_holds=planner_holds,
                unconfirmed=counts["requested"]-len(applied)-sum(planner_holds.values()),
                model_p95_ms=round(float(np.percentile(model_ms, 95)), 3) if model_ms else None,
                model_over_50_ms=sum(x >= 50. for x in model_ms), issues=issues,
                observations_within_250ms=_followup(samples, applied),
                local_error_10m=_score(samples, frames, applied, 10.))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    parser.add_argument("--after-ns", type=int, default=0, help="Jetson Unix time in ns")
    parser.add_argument("--limit-files", type=int, default=32)
    args = parser.parse_args()
    if args.limit_files < 1:
        parser.error("limit-files must be positive")
    print(json.dumps(review(args.directory, args.after_ns, args.limit_files), indent=2, ensure_ascii=False))
