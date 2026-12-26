"""Read-only K5 measurements, associated by C3X monotonic time.

No control socket, vehicle bus, actuator or Param writes. Radar and plans
may follow a model. Keep a short, bounded diagnostic window separately
from the live camera transport and the lateral planner.
"""
from __future__ import annotations

from collections import OrderedDict
import math


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        return None
    return round(float(value), 8)


def fields(obj, keys):
    out = {}
    for name in keys.split():
        x = getattr(obj, name, None)
        if type(x) is bool:
            out[name] = x
        elif (v := number(x)) is not None:
            out[name] = v
    return out


def first(values):
    return number(values[0]) if values is not None and len(values) else None


def live(sm, name, now, ms):
    return (sm.alive.get(name, False) and sm.valid.get(name, False) and
            0 < sm.logMonoTime.get(name, 0) <= now <= sm.logMonoTime[name]+ms*1_000_000)


class AngleModel:
    """Current K5 geometry and timing for comparisons only."""
    def __init__(self):
        self.model = self.params = self.identity = None
        self.checked = 0
        self.front_delay = self.actuator_s = self.plan_horizon_s = None

    def _clear(self):
        self.model = self.params = self.identity = None
        self.front_delay = self.actuator_s = self.plan_horizon_s = None

    def update(self, params, now):
        if now < self.checked:
            return
        self.checked = now + 1_000_000_000
        try:
            from openpilot.cereal import car
            from openpilot.selfdrive.controls.lib.steer_ratio import resolve_vehicle_model_steer_ratio
            from opendbc.car.vehicle_model import VehicleModel
            raw = params.get("CarParams", block=False)
            if not raw:
                self._clear()
                return
            if self.model is None or raw != self.identity:
                with car.CarParams.from_bytes(raw) as cp:
                    if cp.notCar or cp.carFingerprint != "KIA_K5_DL3_24":
                        self._clear()
                        return
                    self.model = VehicleModel(cp)
                    self.identity = raw
                    self.front_delay = number(cp.radarDelay)
                    self.actuator_s = number(getattr(cp, "longitudinalActuatorDelay", None))
            self.params = (resolve_vehicle_model_steer_ratio, params.get_float("SteerRatioRate"),
                           params.get_float("CustomSR"))
        except Exception:
            self._clear()
            return
        # The fork uses a configurable MPC sample time. This is separate
        # from CarParams' nominal delay and neither is a measured response.
        try:
            from openpilot.common.realtime import DT_MDL
            delay = params.get_float("LongActuatorDelay")
            self.plan_horizon_s = number(.01*delay+DT_MDL) if 0. <= delay <= 200. else None
        except Exception:
            self.plan_horizon_s = None

    def coefficients(self, lp, speed):
        # VehicleModel is affine in curvature at fixed speed, roll and geometry.
        # Never transfer CarParams (firmware, VIN, etc.) across the link.
        if not self.model or not self.params or not 1. <= speed <= 65./3.6:
            return None
        if not (lp.valid and lp.sensorValid and lp.posenetValid and lp.angleOffsetValid and lp.steerRatioValid
                and getattr(lp,"angleOffsetAverageValid",True) and getattr(lp,"stiffnessFactorValid",True)):
            return None
        choose, rate, custom = self.params
        sr = choose(lp.steerRatio, rate, custom)
        if not (1. < sr < 50. and .1 <= lp.stiffnessFactor < 10. and abs(lp.roll) < .5 and
                abs(lp.angleOffsetDeg) < 20.):
            return None
        self.model.update_geometry(getattr(lp, "centerToFrontRatio", 0.))
        self.model.update_params(lp.stiffnessFactor, sr)
        def angle(k):
            return math.degrees(self.model.get_steer_from_curvature(k, speed, lp.roll))+lp.angleOffsetDeg
        zero = angle(0.)
        scale = (angle(.01)-zero)*100.
        if not 100. < scale < 20000. or not math.isfinite(zero):
            return None
        return dict(steer_ratio=number(sr), zero_deg=number(zero), deg_per_inv_m=number(scale))


def vehicle_snapshot(sm, now, angle=None):
    """Only motion, lane, scene, control and health data used by this analysis."""
    car, control, md = (sm[k] for k in ("carState", "carControl", "modelV2"))
    result = {}
    timing = fields(angle, "actuator_s plan_horizon_s")
    if timing:
        result["accel_timing"] = {k:v for k,v in timing.items() if type(v) is float and .01 <= v <= 2.05}
    result["car"] = fields(car, "vEgoRaw vEgoCluster aEgo steeringTorque steeringTorqueEps steeringCurvature "
        "steeringAngleOffsetDeg gas brake brakeLights brakeHoldActive parkingBrake regenBraking "
        "steerFaultTemporary steerFaultPermanent vehicleSensorsInvalid espActive espDisabled "
        "stockAeb stockFcw stockSccFault stockFcaFault stockFcaFaultConfirmed accFaulted canTimeout standstill "
        "stockSccLeadUnavailable stockSccLeadFrozen stockSccLeadInvalid paddleStopActive softHoldActive "
        "leftLatDist rightLatDist leftLongDist rightLongDist leftLaneLine rightLaneLine leftRearLatDist "
        "rightRearLatDist leftRearLongDist rightRearLongDist turnSignalDriverValid turnSignalDriverDirection "
        "vehicleNaviAvailable vehicleNaviActive speedBumpDistance schoolZoneActive gearStep "
        "leftBlindspot rightBlindspot vCruise pcmCruiseGap speedLimit speedLimitDistance "
        "vehicleNaviCurveIsRamp vehicleNaviCurveDistance vehicleNaviCurveCurvature vehicleNaviCurveTargetSpeed "
        "vehicleNaviCurveRouteActive vehicleNaviTurnDistance vehicleNaviTurnInfo vehicleNaviJunctionDistance "
        "vehicleNaviCurrentLane vehicleNaviLaneCount naviMotorway naviRoundabout naviTunnel "
        "vehicleNaviJunctionType vehicleNaviJunctionSide vehicleNaviCurveRoadAllowed vehicleNaviCurveSpeed")
    # The vehicle may provide only lane types. A missing CAN observation
    # must not be interpreted as a measured lane position of zero.
    lane_at = int(getattr(car, "laneLineInfoMonoTime", 0))
    if 0 < lane_at <= now <= lane_at+250_000_000:
        result["lane_info_ns"] = lane_at
    touch = getattr(car, "steeringTouch", None)
    if touch is not None and touch.available and touch.valid and 0 < touch.sampleMonoTime <= now <= touch.sampleMonoTime+150_000_000:
        result["touch"] = bool(touch.touched)
    result["wheels"] = fields(getattr(car, "wheelSpeeds", None), "fl fr rl rr")
    result["cruise"] = fields(getattr(car, "cruiseState", None), "enabled available speed standstill")
    result["actuators"] = fields(control.actuators, "steeringAngleDeg torque curvature accel aTarget jerk parallaxActive")
    result["model"] = fields(md.action, "desiredCurvature desiredAcceleration desiredVelocity shouldStop")
    result["model"].update(fields(md, "frameDropPerc frameAge"))
    # Keep the native local path even when the optional wide image is skipped.
    # These are vehicle-relative coordinates in mm, never map locations.
    position = getattr(md, "position", None)
    if position is not None and 5 <= len(position.x) == len(position.y) <= 33:
        x, y = tuple(position.x), tuple(position.y)
        if (all(-600. < p < 600. for p in (*x,*y)) and all(b-a>1.e-5 for a,b in zip(x,x[1:]))):
            result["path_mm"] = [[round(p*1000) for p in x], [round(-p*1000) for p in y]]
    if live(sm,"navInstruction",now,2500):
        nav = sm["navInstruction"]
        modifier = str(nav.maneuverModifier)
        if str(nav.maneuverType) == "turn" and modifier in ("left", "right"):
            result["navigation"] = dict(turn=modifier, distance_m=number(nav.maneuverDistance),
                                        ns=int(sm.logMonoTime["navInstruction"]))
    for key in ("velocity", "acceleration", "orientationRate"):
        series = getattr(md, key, None)
        if series is not None:
            result["model"][key] = [first(getattr(series, axis, None)) for axis in ("x", "y", "z")]
    if len(getattr(md, "laneLineProbs", ())) == 4:
        result["lane_prob"] = list(map(number, md.laneLineProbs))
    result["vision_leads"] = []
    for i, lead in enumerate(getattr(md, "leadsV3", ())):
        if i >= 3:
            break
        vision = {key:first(getattr(lead, key, None)) for key in ("x","y","v","a","xStd","yStd","vStd")}
        vision.update(fields(lead, "prob probTime"))
        result["vision_leads"].append(vision)
    optional = (
        ("controlsState", 60, "curvature desiredCurvature forceDecel activeLaneLine parallaxSteeringActive"),
        ("liveParameters", 250, "valid sensorValid posenetValid angleOffsetValid steerRatioValid steerRatio "
                                "stiffnessFactor angleOffsetDeg roll centerToFrontRatio posenetSpeed gyroBias "
                                "stiffnessFactorValid angleOffsetAverageValid angleOffsetFastStd steerRatioStd"),
        ("liveDelay", 500, "lateralDelay lateralDelayEstimate lateralDelayEstimateStd validBlocks"),
        ("liveTorqueParameters", 1500, "liveValid useParams latAccelFactorFiltered latAccelOffsetFiltered "
                                       "frictionCoefficientFiltered calPerc"),
        ("carrotMan", 500, "vTurnSpeed xDistToTurn xTurnInfo externalRouteActive vehicleNaviAtcActive"),
        ("carOutput", 100, ""),
        ("livePose", 110, "inputsOK sensorsOK posenetOK"),
    )
    for name, age, keys in optional:
        if not live(sm, name, now, age):
            continue
        obj = sm[name]
        entry = result[name] = fields(obj, keys)
        entry["ns"] = int(sm.logMonoTime[name])
        if name == "liveDelay":
            entry["state"] = str(getattr(obj, "status", "unknown"))[:16]
        elif name == "carOutput":
            entry.update(fields(obj.actuatorsOutput, "steeringAngleDeg torque curvature accel"))
        elif name == "livePose":
            for source in ("accelerationDevice", "angularVelocityDevice", "velocityDevice"):
                value = getattr(obj, source, None)
                if value is not None and value.valid:
                    entry[source] = fields(value, "x y z")
        elif name == "liveParameters" and angle is not None:
            try:
                calibration = angle.coefficients(obj, car.vEgo)
                if calibration:
                    result["angle_model"] = calibration
            except Exception:
                pass
    return result


def _lead(lead):
    if lead is None or not lead.status:
        return None
    return fields(lead, "dRel yRel dPath vRel vLead vLeadK vLat aRel aLeadK aLead modelProb radar fcw radarTrackId")


def _radar(value):
    err = getattr(value, "radarErrors", None)
    if err is not None:
        # Current car.capnp uses an error struct. Some past logs used a list.
        flags = fields(err, "canError radarUnavailableTemporary radarUnavailable wrongConfig radarFault")
        if any(flags.values()) or (not flags and hasattr(err, "__len__") and len(err)):
            return dict(fault=True)
    return dict(fault=False, lead=_lead(getattr(value, "leadOne", None)),
                second=_lead(getattr(value, "leadTwo", None)),
                left=_lead(getattr(value, "leadLeft", None)), right=_lead(getattr(value, "leadRight", None)))


def _longitudinal(value):
    data = fields(value, "aTarget aTargetBase jTargetNow vTargetNow shouldStop fcw allowThrottle allowBrake "
                         "desiredDistance tFollow hasLead fastLeadTrackId fastLeadMask")
    for key in ("speeds", "accels", "jerks"):
        curve = getattr(value, key, ())
        if 0 < len(curve) <= 33:
            data[key] = list(map(number, curve))
    data["source"] = str(value.longitudinalPlanSource)[:32]
    data["trigger"] = str(value.planningTrigger)[:32]
    data["radar_ns"] = int(getattr(getattr(value, "deprecated", None), "radarStateMonoTime", 0))
    data["tracks_ns"] = int(getattr(value, "liveTracksMonoTime", 0))
    return data


def _lateral(value):
    return dict(valid=bool(value.mpcSolutionValid), lanes=bool(value.useLaneLines),
                width=number(value.laneWidth), curvature=first(value.curvatures))


def _controls(value):
    data = fields(value, "curvature desiredCurvature forceDecel activeLaneLine parallaxSteeringActive")
    data["longitudinal_ns"] = int(value.longitudinalPlanMonoTime)
    state = getattr(value, "lateralControlState", None)
    if state is not None and state.which() in ("angleState", "pidState", "torqueState"):
        data["lateral"] = fields(getattr(state, state.which()), "active output saturated actualLateralAccel "
                                 "desiredLateralAccel desiredLateralJerk steeringAngleDesiredDeg")
    data.update(fields(value, "upAccelCmd uiAccelCmd ufAccelCmd"))
    return data


# Each clock is a field in the installed K5 fork. The control state reports
# the last model seen, NOT a receipt that YOLOP steering actually took effect.
LINKS = {"radarState": ("mdMonoTime", _radar),
         "longitudinalPlan": ("modelMonoTime", _longitudinal),
         "lateralPlan": ("modelMonoTime", _lateral),
         "controlsState": ("lateralPlanMonoTime", _controls)}


def _track_confirmation(reports, history, delay):
    """Retain only the front object used by the K5 long plan, if identical."""
    radar, plan = (reports.get(k,{}) for k in ("radarState","longitudinalPlan"))
    selected = radar.get("lead") or {}
    stamp = plan.get("tracks_ns")
    track = plan.get("fastLeadTrackId")
    if (plan.get("fastLeadMask") not in (1,3) or selected.get("radar") is not True or
            track is None or track<0 or selected.get("radarTrackId") != track or
            plan.get("radar_ns") != radar.get("ns") or stamp not in history or
            not radar["ns"] <= stamp <= min(plan["ns"],radar["ns"]+150_000_000)):
        return
    data = history[stamp]
    errors = fields(data.errors,"canError radarFault wrongConfig radarUnavailableTemporary")
    if any(errors.values()) or not 1 <= len(data.points) <= 128:
        return
    points = [pt for pt in data.points if int(pt.trackId)==track]
    if len(points)!=1 or not points[0].measured or str(points[0].radarSource)!="frontRadar":
        return
    values = fields(points[0],"dRel vRel yRel aRel aLead jLead yvRel")
    if (not all(k in values for k in ("dRel","vRel","aLead","jLead")) or
            delay is None or not 0.<=delay<=1.):
        return
    plan["front_measurement"] = dict(values,ns=stamp,track_id=int(track),delay_s=delay)


class SignalWindow:
    def __init__(self):
        self.pending = OrderedDict()
        self.plans = {}
        self.tracks = OrderedDict()
        self.errors = 0
        self.version = None
        self.last = 0

    def clear(self):
        self.pending.clear()
        self.plans.clear()
        self.tracks.clear()
        self.version, self.last = None, 0

    def update(self, sm, now, sample=None, angle=None):
        """Read only the small set of matched reports for the previous 100 ms."""
        if sample is not None:
            version = sample["session"], sample["model_id"]
            stamp = sample["published_ns"]
            if version != self.version or stamp <= self.last:
                self.clear()
            self.version, self.last = version, stamp
            try:
                sample["vehicle"] = vehicle_snapshot(sm, now, angle)
            except Exception:
                self.errors += 1
                sample["vehicle"] = {}
            self.pending[stamp] = sample
        if not self.pending:
            return ()
        if sm.updated.get("liveTracks") and live(sm, "liveTracks", now, 100):
            self.tracks[int(sm.logMonoTime["liveTracks"])] = sm["liveTracks"]
            while len(self.tracks)>6:
                self.tracks.popitem(last=False)
        for name, (key, read) in LINKS.items():
            if not sm.updated.get(name) or not live(sm, name, now, 100):
                continue
            try:
                value = sm[name]
                ref, at = int(getattr(value, key)), int(sm.logMonoTime[name])
                if ref not in self.pending or not ref <= at <= ref+100_000_000:
                    continue
                vehicle = self.pending[ref]["vehicle"]
                if name in vehicle.get("matched", {}) and vehicle["matched"][name]["ns"] >= at:
                    continue
                linked = dict(read(value), ns=at, model_ns=ref)
                vehicle.setdefault("matched", {})[name] = linked
                if name == "longitudinalPlan":
                    self.plans.setdefault(ref, {})[at] = linked
            except Exception:
                self.errors += 1
        ready = []
        while self.pending and (now-next(iter(self.pending)) >= 100_000_000 or len(self.pending) > 4):
            ref, completed = self.pending.popitem(last=False)
            # Some K5 models produce multiple longitudinal updates. Prefer
            # the update actually seen by the last matched control cycle.
            plans = self.plans.pop(ref, {})
            linked = completed["vehicle"].get("matched", {})
            used = linked.get("controlsState", {}).get("longitudinal_ns")
            if used in plans:
                linked["longitudinalPlan"] = plans[used]
            try:
                _track_confirmation(linked, self.tracks, getattr(angle,"front_delay",None))
            except Exception:
                self.errors += 1
            ready.append(completed)
        return ready


def vehicle_hold(sm, now):
    """Negative checks only. Never supply steering or acceleration authority."""
    cs = sm["carState"]
    if (not live(sm, "livePose", now, 110) or not sm["livePose"].angularVelocityDevice.valid or
            not live(sm, "carState", now, 50) or not live(sm, "controlsState", now, 50)):
        return "vehicle_inconsistent"
    if any(getattr(cs, flag, False) for flag in ("vehicleSensorsInvalid", "espActive", "espDisabled",
            "stockAeb", "stockFcw", "brakeHoldActive", "parkingBrake", "stockFcaFaultConfirmed",
            "paddleStopActive", "steerFaultTemporary", "steerFaultPermanent")):
        return "vehicle_intervention"
    if (getattr(sm["controlsState"], "parallaxSteeringActive", False) or
            getattr(sm["controlsState"], "forceDecel", False)):
        return "vehicle_intervention"
    if not all(math.isfinite(x) for x in (cs.steeringAngleDeg, cs.steeringRateDeg, cs.steeringTorque,
                                           cs.steeringTorqueEps, cs.yawRate, cs.vEgo, cs.aEgo)):
        return "vehicle_inconsistent"
    # K5 CAN yaw is left-positive. The device Z axis and native curvature
    # are right-positive. Do not force a correction against a clear
    # disagreement, or mix a new vehicle state with an old frame.
    pose = sm["livePose"]
    controls = sm["controlsState"]
    state = getattr(controls, "lateralControlState", None)
    if state is not None and state.which() in ("angleState", "pidState", "torqueState"):
        if getattr(state, state.which()).saturated:
            return "vehicle_intervention"
    if live(sm,"liveDelay",now,500) and str(getattr(sm["liveDelay"],"status","")) == "invalid":
        return "vehicle_inconsistent"
    rates = (cs.yawRate, -pose.angularVelocityDevice.z, -controls.curvature*cs.vEgo)
    if not all(math.isfinite(v) for v in rates) or (min(rates) < -.08 and max(rates) > .08):
        return "vehicle_inconsistent"
    if live(sm, "radarState", now, 100):
        radar = sm["radarState"]
        if (int(radar.mdMonoTime) == int(sm.logMonoTime["modelV2"]) and
                radar.leadOne.status and radar.leadOne.fcw):
            return "vehicle_intervention"
    return None


class _Snapshot(dict):
    """Keep the immutable Cap'n Proto readers in use at the original wake."""
    def __init__(self, sm):
        super().__init__(sm.data if hasattr(sm, "data") else sm)
        self.alive = sm.alive.copy()
        self.valid = sm.valid.copy()
        self.logMonoTime = sm.logMonoTime.copy()
        self.updated = sm.updated.copy()


class SignalSampler:
    """Bounded diagnostic work, outside the camera and model reply paths."""
    def __init__(self, source):
        from queue import Queue
        import threading
        self.queue = Queue(maxsize=8)
        self.source = source
        self.generation = self.current = 0
        self.thread = threading.Thread(target=self._run, name="vehicle-observer", daemon=True)

    def post(self, sm, now, approaching):
        if not self.source.relay.trace_enabled:
            self.generation += 1
            return
        try:
            # Publishing a pair wakes the HTTP server. Give the small native
            # reply priority over Python field extraction and serialization.
            due = now+4_000_000 if sm.updated.get("modelV2") else now
            self.queue.put_nowait((self.generation, due, _Snapshot(sm), now, approaching))
        except Exception:
            self.source.relay.motion_errors += 1

    def _run(self):
        import os
        from queue import Empty
        from .protocol import source_clock_ns
        try:
            if hasattr(os,"nice"):
                os.nice(8)
        except OSError:
            pass
        stop = self.source.stop
        while not stop.is_set():
            try:
                generation, due, sm, now, approaching = self.queue.get(timeout=.2)
            except Empty:
                continue
            try:
                if stop.wait(max(0.,(due-source_clock_ns())*1.e-9)):
                    break
                if generation != self.generation:
                    continue
                if generation != self.current:
                    self.source.signals.clear()
                    self.source.trace_until = 0
                    self.current = generation
                if source_clock_ns()-now > 100_000_000:
                    self.source.relay.motion_errors += 1
                    continue
                self.source.trace_motion(sm, now, approaching)
            except Exception:
                self.source.relay.motion_errors += 1
            finally:
                self.queue.task_done()
