"""Synchronized K5 turn analysis on Jetson. No authority, messaging or CAN.

All geometric results here are left-positive. Native desiredCurvature and
camera/model y are right-positive, radar yRel is already left-positive.
Comparison values are not requests. Only the C3X can validate a live plan.
"""
from __future__ import annotations

import math
from statistics import median

import numpy as np

from .planning import MODES
from .vehicle import number


def identity(value):
    return tuple(value[k] for k in ("session", "model_id", "model_frame_id", "wide_frame_id", "timestamp_ns"))


def _n(value, lower=-1.e5, upper=1.e5):
    return type(value) in (float, int) and math.isfinite(value) and lower <= value <= upper


def _matched(vehicle, stamp):
    return {k:r for k,r in vehicle.get("matched", {}).items()
            if type(r.get("model_ns")) is int and r["model_ns"] == stamp and
            type(r.get("ns")) is int and stamp <= r["ns"] <= stamp+100_000_000}


def _path(m):
    x, y = np.asarray(m["path_x"], float), np.asarray(m["path_y"], float)
    if (x.ndim != 1 or not 5 <= len(x) <= 64 or y.shape != x.shape or
            not np.isfinite((x, y)).all() or np.any(np.diff(x) < 1.e-5)):
        return None
    return x, y


def _observed(frame, sample):
    if not frame:
        return None, None, None
    m, result = frame["model"], frame["result"]
    if identity(m) != identity(sample) or (result.get("hold") != "gpu_budget" and
                                            identity(result) != identity(sample)):
        raise ValueError("fusion identity mismatch")
    if m.get("active") is not (sample.get("authority") == "active") or (
            m.get("always_lateral") is not (sample.get("authority") == "always_lateral")):
        raise ValueError("fusion authority mismatch")
    path = _path(m)
    line, support = frame.get("guide"), result.get("guide")
    if (not path or not line or not support or result.get("calibrated_projection") is not True or
            result.get("guide_reason") or result.get("alignment", {}).get("ready") is not True or
            not m.get("can_valid") or not m.get("calibrated") or m.get("lane_change")):
        return path, None, result.get("hold")
    x, y = path
    gx, gy, margin = (np.asarray(line[k], float) for k in ("x", "y", "margin"))
    mode = support["mode"]
    cap, gain, _, minimum, threshold = MODES[mode]
    quality = support["confidence"]
    if (not _n(quality, threshold, 1.) or not _n(support["width"], 2.6, 4.25) or
            not minimum <= support["bands"] <= 21 or gx.ndim != 1 or not minimum <= len(gx) <= 21 or
            gx.shape != gy.shape or gx.shape != margin.shape or np.min(margin) < 1.02 or
            not np.isfinite((gx,gy,margin)).all() or np.any(np.diff(gx) < .1) or gx[0] < x[0] or gx[-1] > x[-1]):
        return path, None, result.get("hold")
    # Fit one small change to the native curvature, using only observed
    # cross-sections. Linearised normal displacement is .5*s^2 * dk.
    # The taper and lateral caps are shared with the live guide modes.
    arcs = np.r_[0., np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    tangents = np.gradient(x, arcs)
    s = np.interp(gx, x, arcs)
    tangent = np.interp(gx, x, tangents)
    fade = np.clip(np.minimum(gx-max(5.,gx[0]), gx[-1]-gx)/3., 0., 1.)
    delta = gy-np.interp(gx,x,y)
    residual = np.clip(delta*gain*quality,-cap,cap)*fade
    if (np.count_nonzero(fade > 0.) < 3 or np.min(tangent) < .5 or
            np.max(abs(residual)) < .002 or np.any(abs(residual)+.95 > margin)):
        return path, None, result.get("hold")
    basis = .5*s*s
    weight = fade
    k = float(np.sum(weight*basis*residual*tangent) / np.sum(weight*basis*basis))
    if not math.isfinite(k) or np.any(k*residual < -1.e-7):
        return path, None, result.get("hold")
    return path, dict(mode=mode, width=support["width"], x=gx, delta=residual, dk=k,
                      confidence=quality, offset=support["offset"]), result.get("hold")


def _motion(sample, vehicle, speed):
    candidates = {}
    model = vehicle.get("angle_model", {})
    slope, zero = model.get("deg_per_inv_m"), model.get("zero_deg")
    measured = sample.get("wheel")
    if _n(slope, 100., 20000.) and _n(zero) and _n(measured, -1100.,1100.):
        candidates["wheel"] = (measured-zero)/slope
    current = vehicle.get("controlsState", {}).get("curvature")
    if _n(current,-.5,.5):
        # Same wheel as above. Keep for diagnostics without double counting.
        candidates["controller"] = -current
    if speed >= 2.:
        yaw, motion = sample.get("yaw"), sample.get("motion")
        if _n(yaw,-1.5,1.5):
            candidates["car_yaw"] = yaw/speed
        if motion and len(motion) == 6 and _n(motion[5],-1.5,1.5):
            candidates["camera_yaw"] = motion[5]/speed
    values = [candidates[k] for k in ("wheel" if "wheel" in candidates else "controller",
                                       "car_yaw", "camera_yaw") if k in candidates]
    estimate = median(values) if values else None
    return {k:number(v) for k,v in candidates.items()}, estimate, max(values)-min(values) if len(values)>1 else None


def _front(lead, radar, plan, ego):
    """Check the exact K5 selection and optional fast-radar refresh."""
    mask = plan.get("fastLeadMask", 0)
    if (plan.get("hasLead") is not True or lead.get("radar") is not True or
            plan.get("radar_ns") != radar.get("ns") or mask not in (0,1,2,3)):
        return None
    if mask in (0,2):
        return dict(basis="radar",ns=radar["ns"],distance_m=lead["dRel"],relative_mps=lead["vRel"],
                    speed_mps=lead.get("vLeadK"),accel_mps2=lead.get("aLeadK"))
    selected = lead.get("radarTrackId")
    if not _n(selected,0.,1.e15) or plan.get("fastLeadTrackId") != selected:
        return None
    point = plan.get("front_measurement")
    if not point:
        # The plan still names this object, but its updated range was not
        # observed by this subscriber. Do not reuse the previous range.
        return dict(basis="selection_only")
    t = point.get("ns")
    if (type(t) is not int or t!=plan.get("tracks_ns") or point.get("track_id")!=selected or
            not radar["ns"] <= t <= min(plan["ns"],radar["ns"]+150_000_000) or
            not _n(point.get("delay_s"),0.,1.) or not _n(point.get("dRel"),.2,300.) or
            not _n(point.get("aLead"),-20.,20.) or not _n(point.get("vRel"),-100.,100.)):
        return None
    distance = point["dRel"] + point["vRel"]*point["delay_s"]
    dt = (t-radar["ns"])*1.e-9
    expected = lead["dRel"]+lead["vRel"]*dt
    dv = abs(lead["vRel"]-point["vRel"])
    # Same distance and velocity continuity envelope as FastRadarOverlay.
    if (distance<=.2 or dv>5. or ego+point["vRel"]<-.5 or
            abs(distance-expected)>1.5+.2*max(abs(lead["vRel"]),abs(point["vRel"]))):
        return None
    return dict(basis="front_track",ns=t,distance_m=number(distance),relative_mps=point["vRel"],
                speed_mps=number(ego+point["vRel"]),accel_mps2=point["aLead"],
                time_shift_ms=number(dt*1.e3))


def _project_gap(plan, front, speed):
    """Two one-second distance scenarios along the K5's planned speed curve."""
    values = plan.get("speeds", ())
    if (len(values)!=17 or not all(_n(x,0.,85.) for x in values) or abs(values[0]-speed)>1. or
            not _n(front.get("speed_mps"),-.5,85.) or not _n(front.get("accel_mps2"),-15.,10.)):
        return {}
    # K5 LongitudinalPlanner interpolates its MPC onto T_IDXS[:17].
    distance = 0.
    for i, (v0, v1) in enumerate(zip(values,values[1:])):
        start, end = 10.*(i/32.)**2, 10.*((i+1)/32.)**2
        dt = min(1.,end)-start
        distance += dt*(v0+.5*(v1-v0)*dt/(end-start))
        if end>=1.:
            break
    u = max(0.,front["speed_mps"])
    a = front["accel_mps2"]
    duration = min(1.,-u/a) if a<0. else 1.
    base = front["distance_m"]-distance
    accel_gap = base+duration*(u+.5*a*duration)
    relative_gap = front["distance_m"]+front["relative_mps"]
    # Retain both scenarios and their separation. The midpoint is for
    # replay and display only, even when both forecasts agree.
    return dict(ego_plan_1s_m=number(distance),constant_speed_gap_1s_m=number(base+u),
                constant_accel_gap_1s_m=number(accel_gap), relative_speed_gap_1s_m=number(relative_gap),
                estimated_gap_1s_m=number(.5*(relative_gap+accel_gap)),
                gap_spread_1s_m=number(abs(relative_gap-accel_gap)))


def _lead(radar, plan, path, corridor, velocity, vision):
    if not radar or radar.get("fault") is not False:
        return dict(state="unavailable")
    lead = radar.get("lead")
    if not lead:
        return dict(state="none")
    d, offset, relative, lateral = (lead.get(k) for k in ("dRel", "dPath", "vRel", "yRel"))
    if not (_n(d,.5,300.) and _n(relative,-100.,100.) and _n(offset,-100.,100.) and _n(lateral,-100.,100.)):
        return dict(state="invalid")
    result = dict(state="unverified",distance_m=d,lateral_m=lateral,d_path_m=offset,relative_mps=relative,
                  radar=lead.get("radar") is True,lead_mps=lead.get("vLead"),
                  closing_s=number(d/-relative) if relative < -.1 else None)
    if vision and _n(vision.get("x"),1.52,301.52) and _n(vision.get("prob"),.5,1.):
        # Same K5 camera to radar longitudinal offset as the installed RadarD.
        result["vision_range_difference_m"] = number(d-(vision["x"]-1.52))
    if not path:
        return result
    x,y = path
    q = d+1.52
    if q < x[0] or q > x[-1]:
        return result
    # Compare the selected lead against the observed road section too.
    # A lead's direction must never be treated as an exit or steering target.
    cy = float(np.interp(q,x,y))
    gate = 1.30
    if corridor is not None and corridor["x"][0] <= q <= corridor["x"][-1]:
        cy += float(np.interp(q,corridor["x"],corridor["delta"]))
        gate = min(gate,.5*corridor["width"]-.20)
        result["wide_supported"] = True
    result["path_error_m"] = number(lateral-cy)
    if abs(lateral-cy)>gate or abs(offset)>gate or velocity+relative < -.5:
        result["state"]="outside_or_opposing"
    else:
        front = _front(lead, radar, plan, velocity)
        if front:
            result.update(state="on_path",front=front)
    return result


def _longitudinal(plan, lead, k, target, speed, measured):
    """Kinematic checks alongside the native aTarget. Never a pedal request."""
    a = plan.get("aTarget")
    if not _n(a,-20.,20.):
        return dict(native_mps2=None, comparison_mps2=None, basis="no_matching_plan")
    result = dict(native_mps2=a, comparison_mps2=a, basis="native")
    if _n(measured,-20.,20.):
        result["measured_difference_mps2"]=number(measured-a)
    if plan.get("fcw") or plan.get("shouldStop"):
        return dict(result, basis="native_stop")
    # An increase in curvature implies a lower speed at the original
    # lateral acceleration. This comparison never raises native acceleration.
    if speed>=2. and .01<=abs(k)<abs(target) and k*target>0.:
        same_load_speed = speed*math.sqrt(abs(k/target))
        result["equal_lateral_load_mps"] = number(same_load_speed)
        if a>0.:
            result.update(comparison_mps2=0.,basis="curve")
    front = lead.get("front") or {}
    if lead.get("state")=="on_path" and front.get("basis") in ("radar","front_track"):
        result.update(_project_gap(plan,front,speed))
        if not _n(plan.get("desiredDistance"),0.,200.):
            return result
        room = front["distance_m"]-plan["desiredDistance"]
        closing = -front["relative_mps"]
        result["gap_margin_m"] = number(room)
        if closing>.1 and room>.5:
            # Constant-speed lead, constant ego acceleration. This is a
            # diagnostic only, without braking delay or a traction guarantee.
            required = -closing*closing/(2.*room)
            result["constant_lead_mps2"] = number(required)
            if required < result["comparison_mps2"]:
                # Stay inside the native acceleration trajectory. Do not
                # replace the native planner with a constant-velocity forecast.
                trajectory = [v for v in plan.get("accels",()) if _n(v,-20.,20.)]
                floor = min([a, *trajectory])
                if floor < result["comparison_mps2"]:
                    result.update(comparison_mps2=number(max(required,floor)),basis="lead")
        elif closing>.1 and room<=.5:
            result.update(comparison_mps2=None,basis="no_gap_margin")
    return result


def _wheel_trend(sample, vehicle, fresh):
    """Extrapolate a measured wheel rate for one measured actuator lag.

    This is a consistency check in the recorded data, not a steering target.
    The estimate can be strongly influenced by driver steering.
    """
    delay = vehicle.get("liveDelay", {})
    lag = delay.get("lateralDelay")
    wheel, rate = sample.get("wheel"), sample.get("rate")
    if (not fresh or delay.get("state") != "estimated" or not _n(lag,.01,1.) or
            not _n(wheel,-1100.,1100.) or not _n(rate,-1500.,1500.)):
        return None
    horizon = lag+(sample["published_ns"]-sample["car_ns"])*1.e-9
    if not .01 <= horizon <= 1.05:
        return None
    predicted = wheel+rate*horizon
    return number(predicted) if abs(predicted)<=1100. else None


def calculate(sample, frame=None):
    """Evaluate a recorded frame. No authority is created or forwarded."""
    stamp = sample["published_ns"]
    if (sample.get("valid") is not True or sample.get("gear") != "drive" or
            not _n(sample.get("speed"),0.,85.) or not _n(sample.get("model_curvature"),-.5,.5) or
            type(stamp) is not int or not 0 < sample["timestamp_ns"] <= stamp <= sample["timestamp_ns"]+250_000_000):
        return None
    vehicle = sample.get("vehicle")
    if not vehicle:
        return None
    speed = sample["speed"]
    reports = _matched(vehicle, stamp)
    path, corridor, hold = _observed(frame, sample)
    if not frame and "path_mm" in vehicle:
        x, y = vehicle["path_mm"]
        path = _path(dict(path_x=np.asarray(x, float)*.001, path_y=np.asarray(y, float)*.001))
    curvatures, sensed, spread = _motion(sample,vehicle,speed)
    controls = reports.get("controlsState", {})
    lateral = controls.get("lateral", {})
    car, act = vehicle.get("car",{}), vehicle.get("actuators",{})
    # Snapshot times and linked publication clocks have different meanings.
    # A valid link alone does not prove that the controller used this plan.
    fresh = all(type(sample.get(field)) is int and 0 < sample[field] and
                abs(stamp-sample[field]) <= 50_000_000 for field in ("car_ns","control_ns"))
    disturbed = (sample.get("vehicle_hold") or controls.get("forceDecel") or
                 controls.get("parallaxSteeringActive") or lateral.get("saturated") or
                 car.get("vehicleSensorsInvalid") or car.get("stockAeb") or car.get("espActive"))
    k = -sample["model_curvature"]
    change, support = 0., "model"
    if corridor is not None and speed >= 2. and sensed is not None and spread is not None:
        # Decrease the contribution of the observed corridor with disagreement
        # in actual yaw. Do not pin a developing turn to the current curvature.
        confidence = max(0.,1.-spread*speed/.15)
        cap = min(.004,.20/(speed*speed))
        change = max(-cap,min(cap,corridor["dk"]*confidence))
        if (k*(k+change)<=0. or abs(change)<1.e-6 or
                sample.get("priority") or disturbed or not fresh):
            change = 0.
        else:
            support = corridor["mode"]
    target = k+change
    angle_model = vehicle.get("angle_model",{})
    slope, zero = angle_model.get("deg_per_inv_m"), angle_model.get("zero_deg")
    def degrees(curvature):
        if _n(slope,100.,20000.) and _n(zero) and curvature is not None:
            value = zero+curvature*slope
            if abs(value)<=1100.:
                return number(value)
        return None
    native_deg, observed_deg = degrees(k), degrees(target)
    trend = _wheel_trend(sample, vehicle, fresh)
    agreement = "model"
    if change:
        # A guide may add a small residual only when the measured trend
        # extends at least that far in the same direction. Keep the raw value
        # for comparisons even when the native model remains the result.
        if None in (trend, native_deg, observed_deg):
            agreement = "unavailable"
        elif (trend-observed_deg)*change < 0.:
            agreement = "unsupported"
        else:
            agreement = "supported"
        if agreement != "supported":
            target, support = k, "model"
    plan = reports.get("longitudinalPlan",{})
    vision = vehicle.get("vision_leads") or [None]
    lead = _lead(reports.get("radarState"),plan,path,corridor if support != "model" else None,speed,vision[0])
    for flag in ("stockSccLeadUnavailable", "stockSccLeadFrozen", "stockSccLeadInvalid"):
        if car.get(flag) and lead.get("state") == "on_path":
            lead["state"] = "unverified"
    if (not fresh or disturbed) and lead.get("state") == "on_path":
        lead["state"] = "unverified"
    if lead.get("state") != "on_path":
        lead.pop("front", None)
    longitudinal = _longitudinal(plan,lead,k,target,speed,car.get("aEgo"))
    longitudinal["seen_by_controller"] = bool(plan and controls and plan["ns"] == controls.get("longitudinal_ns"))
    if not fresh or disturbed:
        longitudinal.update(comparison_mps2=None, basis="inputs_held")
    wheels = vehicle.get("wheels",{})
    wh = [v for v in wheels.values() if _n(v,0.,100.)]
    result = dict(kind="comparison", model_frame_id=sample["model_frame_id"], model_ns=stamp,
                  timestamp_ns=sample["timestamp_ns"], speed_kph=number(speed*3.6),
                  authority=sample.get("authority"), long_active=sample.get("long_active") is True,
                  model_k=number(k), sensed_k=number(sensed), component_k=curvatures, spread_k=number(spread),
                  comparison_k=number(target), lateral_mps2=number(speed*speed*target),
                  wheel_deg=sample.get("wheel"), native_deg=native_deg, comparison_deg=degrees(target),
                  trend_deg=trend, observed_deg=observed_deg, trend_support=agreement,
                  wheel_speed_mps=number(median(wh)) if len(wh)==4 else None,
                  model_accel_mps2=vehicle.get("model",{}).get("desiredAcceleration"),
                  measured_accel_mps2=car.get("aEgo"), sensor_times_ok=fresh, vehicle_hold=sample.get("vehicle_hold"),
                  control_deg=degrees(-controls["desiredCurvature"]) if _n(controls.get("desiredCurvature"),-.5,.5) else None,
                  control_saturated=lateral.get("saturated"), measured_eps_torque=car.get("steeringTorqueEps"),
                  steering_rate_dps=sample.get("rate"), car_torque=car.get("steeringTorque"),
                  control_accel_mps2=act.get("accel"), output_accel_mps2=vehicle.get("carOutput",{}).get("accel"),
                  lateral_delay_s=vehicle.get("liveDelay",{}).get("lateralDelay"),
                  lane_lines=reports.get("lateralPlan",{}).get("lanes"), lane_width_m=reports.get("lateralPlan",{}).get("width"),
                  guide_width_m=corridor["width"] if corridor else None,
                  guide_offset_m=corridor["offset"] if corridor else None,
                  guide_confidence=corridor["confidence"] if corridor else None,
                  frame_observed=frame is not None, native_path=path is not None,
                  ramp=car.get("vehicleNaviCurveIsRamp"), turn=sample.get("turn"),
                  signed_radius_m=number(1./target) if abs(target)>=.001 else None,
                  actual_torque=sample.get("output"), requested_torque=sample.get("torque"),
                  guide=support, hold=hold, lead=lead, longitudinal=longitudinal,
                  links=sorted(reports), driver=bool(sample.get("pressed") or sample.get("gas") or sample.get("brake")))
    return result


def guide_points(view):
    line = view.get("guide") if isinstance(view, dict) else view
    if line is None:
        return None
    return dict(x=line.x.tolist(), y=line.center.tolist(), margin=line.clearance.tolist())


class ComparisonWorker:
    """Independent, bounded, best-effort analysis. No path to the relay."""
    def __init__(self, viewer, recorder):
        import threading
        from collections import OrderedDict
        from queue import Queue
        self.viewer, self.recorder = viewer, recorder
        self.frames = OrderedDict()
        self.last = self.relay = None
        self.queue = Queue(maxsize=32)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="vehicle-comparison", daemon=True)
        self.done = self.dropped = self.errors = 0

    def start(self):
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=2.)

    def put(self, kind, relay, *args):
        from queue import Full
        import time
        try:
            self.queue.put_nowait((time.monotonic(),kind,relay,args))
        except Full:
            self.dropped += 1

    def _run(self):
        from queue import Empty
        import os
        try:
            if hasattr(os,"nice"):
                os.nice(8)
        except OSError:
            pass
        while not self.stop.is_set() or not self.queue.empty():
            try:
                item = self.queue.get(timeout=.15)
            except Empty:
                continue
            try:
                self._consume(*item)
            except Exception:
                self.errors += 1
            finally:
                self.queue.task_done()

    def _consume(self, at, kind, relay, args):
        import time
        if self.relay != relay:
            self.frames.clear()
            self.relay, self.last = relay, None
        if kind == "frame":
            m, result, guide = args
            self.frames[identity(m)] = dict(model=m, result=result, guide=guide_points(guide))
            while len(self.frames) > 24:
                self.frames.popitem(last=False)
            return
        samples, source_now = args
        for sample in samples:
            try:
                key = identity(sample)
                if (not 0 < key[-1] <= source_now or
                        (self.last is not None and key[0] == self.last[0] and key[-1] <= self.last[-1])):
                    continue
                self.last = key
                result = calculate(sample, self.frames.pop(key,None))
                if not result:
                    continue
                self.done += 1
                row = dict(zip(("session","model_id","model_frame_id","wide_frame_id","timestamp_ns"),key))
                row.update(comparison=result)
                self.recorder.put("comparison", relay, row)
                age = (source_now-key[-1])*1.e-9 + (time.monotonic()-at)
                if 0. <= age <= .5:
                    # Keep the source clock out of display freshness calculations.
                    self.viewer.update(comparison=result, comparison_at=at-(source_now-key[-1])*1.e-9,
                                       comparison_relay=relay)
            except Exception:
                self.errors += 1

    def report(self):
        return dict(done=self.done,dropped=self.dropped,errors=self.errors)
