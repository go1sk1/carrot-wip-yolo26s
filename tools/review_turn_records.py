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


def _future_wheel(rows, samples):
    """Compare estimates to a later observation, not to an actuator target."""
    series = defaultdict(list)
    for key, sample in samples.items():
        t, w = sample.get("car_ns"), sample.get("wheel")
        if (sample.get("valid") is True and sample.get("gear") == "drive" and
                type(t) is int and abs(t-key[-1]) <= 150_000_000 and
                type(w) in (int,float) and np.isfinite(w) and abs(w)<=1100.):
            series[key[:3]].append((t,w,sample))
    axes = {}
    for name, values in series.items():
        values.sort(key=lambda v:v[0])
        axes[name] = [v[0] for v in values]
    errors = defaultdict(list)
    for key, data in rows.items():
        if data.get("trend_support") != "supported" or not data.get("sensor_times_ok"):
            continue
        lag = data.get("lateral_delay_s")
        if lag is None or not .01<=lag<=1. or data.get("native_deg") is None or data.get("comparison_deg") is None:
            continue
        a = axes.get(key[:3],[])
        before = samples[key].get("car_ns")
        if type(before) is not int:
            continue
        when = data["model_ns"]+round(1.e9*lag)
        left, right = bisect_right(a, before)-1, bisect_right(a, when)
        if left<0 or right>=len(a) or a[left]!=before or right<=left:
            continue
        span = series[key[:3]][left:right+1]
        if (any(not 0<b[0]-v[0]<=90_000_000 for v,b in zip(span,span[1:])) or
                any(v[2].get("authority") != data.get("authority") for v in span)):
            continue
        p, q = span[-2:]
        observed = p[1]+(q[1]-p[1])*(when-p[0])/(q[0]-p[0])
        group = "driver_input" if any(v[2].get("pressed") or v[2].get("gas") or v[2].get("brake")
                                       for v in span) else "no_driver_input"
        errors[group].append((abs(observed-data["native_deg"]),abs(observed-data["comparison_deg"])))
    result = {}
    for group, values in errors.items():
        a, b = np.array(values).T
        result[group] = dict(n=len(a), model_mae_deg=round(float(a.mean()),4),
                             comparison_mae_deg=round(float(b.mean()),4),
                             closer=int((a>b).sum()), further=int((a<b).sum()))
    return result


def _front_sample(sample):
    """Keep one confirmed native front-radar observation, never a prediction."""
    from yolop.fusion import _front, _matched
    if (sample.get("valid") is not True or sample.get("gear") != "drive" or
            sample.get("vehicle_hold") or type(sample.get("published_ns")) is not int):
        return None
    try:
        stamp = sample["published_ns"]
        linked = _matched(sample["vehicle"], stamp)
        radar, plan = linked["radarState"], linked["longitudinalPlan"]
        lead = radar["lead"]
        if radar.get("fault") is not False or not lead or lead.get("fcw"):
            return None
        front = _front(lead, radar, plan, sample["speed"])
        if (not front or front["basis"] != "front_track" or
                not stamp <= front["ns"] <= stamp+100_000_000 or
                not .2 < front["distance_m"] <= 300.):
            return None
        return (front["ns"], lead["radarTrackId"], front["distance_m"])
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
        return None


def _future_gap(rows, samples):
    """Score only uninterrupted observations of the same measured front ID.

    Track clocks can differ from model clocks. Never fill missing objects,
    mix filtered and raw ranges or interpolate across a selection change.
    """
    runs = defaultdict(list)
    for key, sample in samples.items():
        runs[key[:3]].append((key, sample.get("front_sample")))
    errors, skipped = [], Counter()
    for line in runs.values():
        line.sort(key=lambda point:point[0][-1])
        for i, (key, start) in enumerate(line):
            data = rows.get(key)
            if data is None or data.get("estimated_gap_1s_m") is None:
                continue
            if (not start or data.get("front_basis") != "front_track" or
                    data.get("front_ns") != start[0] or data.get("lead_state") != "on_path" or
                    data.get("relative_speed_gap_1s_m") is None or data.get("constant_accel_gap_1s_m") is None):
                skipped["no_raw_pair"] += 1
                continue
            target = start[0]+1_000_000_000
            before, prev = start, key[-1]
            for other, current in line[i+1:i+41]:
                if (not current or current[1]!=start[1] or not 0<other[-1]-prev<=90_000_000 or
                        not 0<current[0]-before[0]<=120_000_000):
                    skipped["selection_or_gap"] += 1
                    break
                if current[0] >= target:
                    alpha = (target-before[0])/(current[0]-before[0])
                    observed = before[2]+alpha*(current[2]-before[2])
                    errors.append([abs(observed-data[k]) for k in (
                        "relative_speed_gap_1s_m", "constant_accel_gap_1s_m", "estimated_gap_1s_m")])
                    break
                before, prev = current, other[-1]
            else:
                skipped["end_of_run"] += 1
    summary = dict(n=len(errors), excluded=skipped)
    if errors:
        a, b, combined = np.array(errors).T
        summary.update(relative_speed_mae_m=round(float(a.mean()),4),
                       planned_speed_and_lead_accel_mae_m=round(float(b.mean()),4),
                       combined_mae_m=round(float(combined.mean()),4),
                       combined_p95_m=round(float(np.percentile(combined,95)),4))
    return summary


def _accel_sample(s):
    """Keep physical acceleration, permission clocks and independent horizons."""
    from yolop.fusion import _matched
    try:
        if (s.get("valid") is not True or s.get("gear")!="drive" or s.get("long_active") is not True or
                s.get("vehicle_hold") or s.get("gas") is not False or s.get("brake") is not False or
                any(type(s.get(k)) is not int or s[k]<=0 for k in ("car_ns","control_ns","published_ns")) or
                max(abs(s[k]-s["published_ns"]) for k in ("car_ns","control_ns"))>50_000_000):
            return None
        vehicle = s["vehicle"]
        value = vehicle["car"]["aEgo"]
        if type(value) not in (float,int) or not -20.<=value<=20.:
            return None
        clocks = vehicle.get("accel_timing",{})
        horizons = tuple(x if type(x) in (float,int) and .01<=x<=2.05 else None
                         for x in (clocks.get("plan_horizon_s"),clocks.get("actuator_s")))
        if horizons == (None,None):
            return None
        links = _matched(vehicle, s["published_ns"])
        plan = links.get("longitudinalPlan",{})
        seen = links.get("controlsState",{}).get("longitudinal_ns")
        stamp = plan.get("ns") if plan.get("ns")==seen else None
        return s["car_ns"], s["control_ns"], value, horizons, stamp, plan.get("aTarget")
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None


def _future_accel(rows, samples):
    """Retrospective comparison only. Do not cross a pedal input or missed frame."""
    runs = defaultdict(list)
    for key, sample in samples.items():
        runs[key[:3]].append((key, sample.get("accel_sample")))
    metrics = ("plan_horizon_s", "actuator_s")
    errors, excluded = defaultdict(list), defaultdict(Counter)
    for line in runs.values():
        line.sort(key=lambda item:item[0][-1])
        for i, (key, start) in enumerate(line):
            item = rows.get(key)
            if not item or not item.get("long_active") or not item.get("seen_by_controller"):
                continue
            if (not start or start[4] is None or item.get("native_mps2") is None or
                    start[5]!=item["native_mps2"] or not item.get("sensor_times_ok")):
                for label in metrics:
                    excluded[label]["unmatched_or_inactive"] += 1
                continue
            for index,label in enumerate(metrics):
                delay = start[3][index]
                if delay is None:
                    excluded[label]["missing_setting"] += 1
                    continue
                target = start[4]+round(delay*1.e9)
                before = start
                if target<=before[0]:
                    excluded[label]["timing"] += 1
                    continue
                for _,current in line[i+1:i+61]:
                    if (not current or current[3][index]!=delay or
                            not 0<current[0]-before[0]<=90_000_000 or
                            not 0<current[1]-before[1]<=90_000_000):
                        excluded[label]["intervention_or_gap"] += 1
                        break
                    if current[0]>=target:
                        alpha = (target-before[0])/(current[0]-before[0])
                        observed = before[2]+alpha*(current[2]-before[2])
                        comparison = item.get("comparison_mps2")
                        errors[label].append((delay, abs(observed-start[5]),
                            None if comparison is None else abs(observed-comparison),
                            comparison is not None and comparison!=start[5]))
                        break
                    before = current
                else:
                    excluded[label]["end_of_run"] += 1
    result = {}
    for label in metrics:
        values = errors[label]
        if not values and not excluded[label]:
            continue
        stats = result[label] = dict(n=len(values), excluded=excluded[label])
        if not values:
            continue
        stats.update(min_s=min(r[0] for r in values), max_s=max(r[0] for r in values),
                     native_mae_mps2=round(sum(r[1] for r in values)/len(values),5))
        paired = [row for row in values if row[2] is not None]
        stats.update(paired=len(paired),changed=sum(r[3] for r in paired))
        if paired:
            stats.update(native_paired_mae_mps2=round(sum(r[1] for r in paired)/len(paired),5),
                         comparison_mae_mps2=round(sum(r[2] for r in paired)/len(paired),5))
    return result


def _comparisons(rows, samples, frames, applied, issues):
    """Count independently matched diagnostic values, never as publications."""
    counters, sensors, guides, lead, basis, modes = (Counter() for _ in range(6))
    change, longitudinal = [], []
    aligned, trend, front = {}, Counter(), Counter()
    for key, fields in rows.items():
        wide, data = fields
        s = samples.get(key)
        if not s:
            issues["comparison_unmatched"] += 1
            continue
        if (data.get("kind") != "comparison" or type(data.get("model_ns")) is not int or
                data["model_ns"] != s.get("published_ns") or type(wide) is not int or
                wide != s.get("wide_frame_id") or data.get("timestamp_ns") != key[-1] or
                data.get("model_frame_id") != key[3] or data.get("authority") != s.get("authority") or
                data.get("long_active") is not s.get("long_active") or
                not 0 < key[-1] <= data["model_ns"] <= key[-1]+250_000_000):
            issues["comparison_mismatch"] += 1
            continue
        if data.get("frame_observed") and (key not in frames or frames[key]["model"].get("wide_frame_id") != wide):
            issues["comparison_missing_frame"] += 1
            continue
        aligned[key] = data
        trend[data.get("trend_support") or "unknown"] += 1
        counters["samples"] += 1
        if data.get("front_basis"):
            front[data["front_basis"]] += 1
        if data.get("estimated_gap_1s_m") is not None:
            counters["predicted_gap"] += 1
        modes[data.get("authority") or "inactive"] += 1
        if key in applied:
            counters["with_publication"] += 1
        for name in ("frame_observed","driver","long_active","sensor_times_ok","control_saturated"):
            if data.get(name) is True:
                counters[name] += 1
        if data.get("vehicle_hold"):
            counters["vehicle_hold"] += 1
        sensors.update(data["links"])
        guides[data["guide"]] += 1
        lead[data["lead_state"]] += 1
        basis[data["basis"]] += 1
        if data.get("seen_by_controller"):
            counters["plan_seen_by_controller"] += 1
        for field, name in (("control_deg","control_angle"),("comparison_deg","angle"),
                            ("comparison_mps2","acceleration")):
            if data.get(field) is not None:
                counters[name] += 1
        if data["guide"] != "model" and data.get("comparison_deg") is not None and data.get("native_deg") is not None:
            change.append(abs(data["comparison_deg"]-data["native_deg"]))
        if data.get("native_mps2") is not None and data.get("comparison_mps2") is not None:
            longitudinal.append(abs(data["comparison_mps2"]-data["native_mps2"]))
    def p95(values):
        return round(float(np.percentile(values, 95)), 5) if values else None
    return dict(counts=counters, links=sensors, guides=guides, lead=lead, acceleration=basis, authority=modes,
                front=front, trend=trend, measured_at_lag=_future_wheel(aligned, samples),
                same_radar_at_1s=_future_gap(aligned, samples),
                measured_acceleration=_future_accel(aligned, samples),
                abs_angle_difference_p95_deg=p95(change), abs_acceleration_difference_p95_mps2=p95(longitudinal))


def _compact(data):
    c = data["comparison"]
    keep = ("kind","model_frame_id","timestamp_ns","model_ns","authority","long_active","driver",
            "sensor_times_ok","frame_observed","vehicle_hold","control_saturated","control_deg","guide",
            "links","comparison_deg","native_deg","trend_support","lateral_delay_s")
    selected = {k:c.get(k) for k in keep}
    selected["lead_state"] = c["lead"]["state"]
    selected["front_basis"] = c["lead"].get("front",{}).get("basis")
    selected["front_ns"] = c["lead"].get("front",{}).get("ns")
    for name in ("basis","native_mps2","comparison_mps2","seen_by_controller","estimated_gap_1s_m",
                 "constant_accel_gap_1s_m","relative_speed_gap_1s_m"):
        selected[name] = c["longitudinal"].get(name)
    if (not isinstance(c.get("links"), list) or not all(isinstance(k,str) for k in c["links"]) or
            not all(isinstance(selected[k], str) for k in ("lead_state","basis","guide")) or
            (selected["front_ns"] is not None and type(selected["front_ns"]) is not int) or
            selected["front_basis"] not in (None,"front_track","radar","selection_only") or
            selected["trend_support"] not in (None,"model","supported","unsupported","unavailable") or
            selected["authority"] not in (None, "active", "always_lateral") or
            any(v is not None and (type(v) not in (float,int) or not np.isfinite(v))
                for v in (selected[k] for k in ("control_deg","native_deg","comparison_deg",
                                               "native_mps2","comparison_mps2","lateral_delay_s","estimated_gap_1s_m",
                                               "constant_accel_gap_1s_m","relative_speed_gap_1s_m")))):
        raise ValueError("invalid comparison")
    return data["wide_frame_id"], selected


def review(directory=ROOT, after_ns=0, limit_files=32):
    paths = list(recordings(directory))
    selected = [p for p in paths if daytime(int(p.name[5:24])) and
                p.stat().st_mtime_ns >= after_ns][-limit_files:]
    frames, acks, receipts, samples = {}, {}, {}, {}
    comparisons = {}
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
                        saved = samples[identity(relay, s)] = {k:s[k] for k in (
                            "published_ns", "wide_frame_id", "authority", "long_active",
                            "motion", "pose_ns", "valid", "gear", "priority", "model_ms", "wheel", "pressed",
                            "brake", "gas", "lat_active", "requested", "output", "output_ns", "car_ns", "control_ns"
                        ) if k in s}
                        saved["front_sample"] = _front_sample(s)
                        saved["accel_sample"] = _accel_sample(s)
                    r = data.get("receipt")
                    if r and r["stage"] == "lateralPlan":
                        receipts[(identity(relay, r), r["candidate_sequence"])] = r
                    v = data.get("veto")
                    if v and v["stage"] == "lateralHold" and v.get("hold") in (
                            "response_mismatch", "response_unavailable", "native_bounds",
                            "vehicle_intervention", "vehicle_inconsistent", "turn_evaluation"):
                        vetoes[(identity(relay, v), v["candidate_sequence"])] = v
                elif kind == "comparison":
                    try:
                        comparisons[identity(relay, data)] = _compact(data)
                    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
                        issues["comparison_invalid"] += 1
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
                        m = dict(wide_frame_id=m["wide_frame_id"], active=m["active"], always_lateral=m.get("always_lateral", False))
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
        context = result.get("context", [])
        evaluation = isinstance(context, list) and len(context) == 3 and any(context)
        if evaluation:
            counts["evaluation_requests"] += 1
            for flag, name in zip(context, ("unguided", "pedal", "launch")):
                if flag:
                    counts["evaluation_"+name] += 1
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
            if evaluation:
                issues["unexpected_evaluation_publication"] += 1
            applied[key] = receipt
            published[mode] += 1
        else:
            planner_holds[veto["hold"]] += 1
    model_ms = [s["model_ms"] for s in samples.values() if s.get("model_ms") is not None]
    publication_ns = [s["published_ns"]-key[-1] for key,s in samples.items()
                      if type(s.get("published_ns")) is int and 0 < key[-1] <= s["published_ns"]]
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
                publication_samples=len(publication_ns),
                publication_p95_ms=round(float(np.percentile(publication_ns,95))*1.e-6,3) if publication_ns else None,
                publication_over_50_ms=sum(x >= 50_000_000 for x in publication_ns),
                comparisons=_comparisons(comparisons, samples, frames, applied, issues),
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
