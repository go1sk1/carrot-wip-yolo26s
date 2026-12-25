from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .adjacent import HALF_CAR, MIN_FORWARD_MPS, boundaries, limited_expiry, radar_match
from .data import CutIn, finite


def select_requests(events):
    """Prefer full observations. Do not arbitrate competing single-sensor candidates."""
    dual = [e for e in events if e.evidence["source"] == "dual"]
    return dual or (events if len(events) == 1 else [])


@dataclass
class Joint:
    """A real pair of observations. A continuation never replaces this evidence."""
    frame: int
    distance: float
    lat: float
    forward: float
    relative: float
    lateral: float
    confidence: float
    approaching: bool
    source: str = ""
    gaps: int = 0
    last_ns: int = 0
    last_stamp: int = 0
    last_y: float = 0.


@dataclass
class History:
    side: str
    radar_id: int
    first_ns: int
    first_inner: float
    first_outer: float
    origin: float
    margin: float
    inner: float
    outer: float
    at: int
    stamp: int
    x: float
    radar_origin: float
    count: int = 0
    outside_hits: int = 1
    scans: int = 1
    rate: float = 0.
    consecutive: int = 1
    joint: Joint | None = None

    def evidence(self, x, y, inner, outer):
        return dict(radar_id=self.radar_id, stamp_ns=self.stamp, first_ns=self.first_ns, scans=self.scans,
                    first_inner=self.first_inner, first_outer=self.first_outer, origin=self.origin,
                    inner=inner, outer=outer, x=x, y=y)


class CutInDetector:
    def __init__(self, cfg, continuity=True):
        self.cfg = cfg
        self.continuity = continuity
        self.history = {}
        self.visible = set()

    def clear(self):
        self.history.clear()
        self.visible.clear()

    def _continue(self, key, h, tracks, lane, m, events):
        # Exactly one missing observation, never an association failure or a
        # disagreement. Do not extrapolate a missing object into the tracker.
        a = h.joint
        if (a is None or lane.confidence < .70 or m.model_frame_id != a.frame+a.gaps+1 or
                m.timestamp_ns-(a.last_ns or h.at) < 10_000_000):
            return
        anchor = dict(anchor_frame_id=a.frame, anchor_ns=h.at, anchor_stamp_ns=h.stamp)
        try:
            if m.timestamp_ns > limited_expiry(anchor, m, self.cfg):
                return
        except ValueError:
            return
        dt = (m.timestamp_ns-h.at)/1e9
        sign = 1 if h.side == "left" else -1
        t = next((t for t in tracks if t.id == key), None)
        point = next((p for p in m.radar if p[0] == h.radar_id), None)
        repeated = (m.radar_stamp_ns == h.stamp and not a.gaps and t is not None and
                    point is not None and (h.radar_id,a.relative,a.lateral) in m.radar_motion and
                    abs(point[1]-a.distance-a.relative*dt) < .01 and
                    abs(point[2]-a.lat-a.lateral*dt) < .01)
        if repeated:
            # radar_at projects a previous measurement to the new exposure.
            # It adds no evidence. Only the current box can sustain this target.
            point = None
        if (t is None) == (point is None):
            return
        source = "camera" if t else "radar"
        if a.source and source != a.source:
            return
        if ((m.radar and not m.radar_motion) or
                (not repeated and m.radar_stamp_ns and m.radar_stamp_ns <= (a.last_stamp or h.stamp))):
            return
        if t:
            if (not t.observed or t.timestamp_ns != m.timestamp_ns or t.hits < self.cfg.min_track_hits or
                    not finite(t.x,t.y,t.vx,t.vy,t.confidence) or t.confidence < max(.70,self.cfg.min_confidence) or
                    not -4.5 <= sign*t.vy < -.10):
                return
            x, y, forward = t.x, t.y, t.vx
            x0, y0 = h.x, h.margin+HALF_CAR+h.inner
        else:
            _, x, y = point
            match = radar_match(m,x,y)
            if not match or match[0] != h.radar_id:
                return
            forward = match[3]
            vy = next(v for tid,_,v in m.radar_motion if tid == h.radar_id)
            if sign*vy > .15:
                return
            x0, y0 = a.distance, sign*a.lat
        expected_x = x0 + (a.forward-m.speed_mps + m.yaw_rate*y)*dt
        # A filtered track velocity can lag a sudden association change.
        measured_forward = m.speed_mps+(x-x0)/dt-m.yaw_rate*y
        center = sign*y
        if (not 1.5 <= forward <= 55. or abs(forward-a.forward) > 3. or
                measured_forward < MIN_FORWARD_MPS or abs(measured_forward-a.forward) > 4. or
                abs(x-expected_x) > max(.65, .045*x) or not .025 <= y0-center <= .12+4.5*dt or
                (a.gaps and center >= a.last_y)):
            return
        # Include unqualified/oncoming candidates in the veto, even if they
        # would have failed the normal dual-direction check.
        def nearby(px,py):
            return (min(abs(px-x),abs(px-expected_x)) <= max(2.,min(4.,.16*x)) and
                    min(abs(py-y),abs(sign*py-y0)) <= 1.)
        if (any(o.id != key and nearby(o.x,o.y) for o in tracks) or
                any(tid != h.radar_id and nearby(d,lat) for tid,d,lat in m.radar)):
            return
        measured = boundaries(lane,m,x,y)
        if measured is None:
            return
        side,_,inner,outer = measured
        margin = center-HALF_CAR-inner
        if (side != h.side or abs(h.inner-inner) > .20 or abs(h.outer-outer) > .30 or
                not inner+.05 <= center <= outer-.65 or margin >= y0-HALF_CAR-h.inner):
            return
        a.source, a.gaps, a.last_ns, a.last_y = source, a.gaps+1, m.timestamp_ns, center
        a.last_stamp = m.radar_stamp_ns or a.last_stamp
        self.history[key] = h
        if t:
            self.visible.add(key)
        # The missing sensor cannot create an approach or increment the dual
        # confirmation count. A new request requires an observed crossing.
        entered = -.8 < margin <= -.08
        continuing = h.count >= self.cfg.cutin_confirm_frames and margin <= .20 and h.rate < -.15
        if (not a.approaching or h.count < self.cfg.cutin_confirm_frames-1 or
                not (entered or continuing)):
            return
        proof = h.evidence(x,y,inner,outer)
        proof.update(anchor, source=source, stamp_ns=0 if t else m.radar_stamp_ns)
        events.append(CutIn(key,side,x,max(0.,m.speed_mps-forward),
                            min(a.confidence,lane.confidence,t.confidence if t else 1.),entered,proof))

    def update(self, tracks, lane, model, conflicts=()):
        c = self.cfg
        self.visible.clear()
        if (not c.cutin_enabled or not c.cutin_speed_ok(model.speed_mps) or
                model.lane_change or model.turn != "none" or abs(model.yaw_rate) > .15 or
                not model.can_valid or model.radar_fault or lane is None or lane.confidence < .55):
            self.clear()
            return []
        # If two camera tracks could claim the same radar return, neither qualifies.
        matches = {t.id: radar_match(model,t.x,t.y) for t in tracks if t.observed}
        counts = Counter(r[0] for r in matches.values() if r is not None)
        previous, self.history = self.history, {}
        events = []
        for t in tracks:
            match = matches.get(t.id)
            if (match is None or counts[match[0]] != 1 or t.timestamp_ns != model.timestamp_ns or
                    not finite(t.x,t.y,t.vx,t.vy,t.confidence) or t.confidence < c.min_confidence):
                continue
            tid, distance, lat, forward = match
            if (t.hits > 1 and (t.vx < MIN_FORWARD_MPS or abs(t.vx-forward) > 6. or
                                abs(t.vy) > min(6., max(1.5, forward)))):
                continue
            measured = boundaries(lane,model,t.x,t.y)
            if measured is None:
                continue
            side,sign,inner,outer = measured
            center = sign*t.y
            radar_vx,radar_vy = next((vx,vy) for rid,vx,vy in model.radar_motion if rid == tid)
            if (not inner+.05 <= center <= outer-.65 or
                    not inner-.25 <= sign*lat <= outer-.35 or
                    sign*radar_vy > .5 or sign*t.vy > .5):
                continue
            margin = center - HALF_CAR - inner
            h = previous.get(t.id)
            if h is None:
                # A track from two lanes away must first establish a new
                # history wholly inside the immediate neighbour, on both sensors.
                if margin >= .15 and sign*lat >= inner+.65:
                    self.history[t.id] = History(side,tid,model.timestamp_ns,inner,outer,center,
                                                 margin,inner,outer,model.timestamp_ns,model.radar_stamp_ns,t.x,sign*lat)
                continue
            dt = (model.timestamp_ns-h.at)/1e9
            gap = h.joint if h.joint and h.joint.gaps else None
            if (gap and (model.model_frame_id != gap.frame+gap.gaps+1 or
                         model.radar_stamp_ns <= max(h.stamp,gap.last_stamp) or
                         model.timestamp_ns <= gap.last_ns)):
                continue
            if (h.side != side or tid != h.radar_id or not .01 <= dt <= min(.20 if gap else .12,c.track_timeout_ms/1000) or
                    model.radar_stamp_ns < h.stamp or abs(inner-h.inner) > .5 or abs(outer-h.outer) > .60 or
                    abs(margin-h.margin) > min(.8, .20+5.*dt) or
                    abs(t.x-h.x-(forward-model.speed_mps)*dt) > max(1.2,.08*distance)):
                continue
            fresh = model.radar_stamp_ns > h.stamp
            if not fresh and h.joint:
                continue
            h.consecutive = (1 if gap else h.consecutive+1) if fresh else 0
            h.joint = None
            if fresh:
                h.scans += 1
            rate = .5*h.rate + .5*(margin-h.margin)/dt
            if fresh and margin >= .15 and sign*lat >= inner+.65:
                h.outside_hits += 1
            stable = (h.scans >= 4 and h.outside_hits >= 3 and t.hits >= c.min_track_hits and
                      model.timestamp_ns-h.first_ns >= 200_000_000)
            if stable:
                self.visible.add(t.id)
            entered = -.8 < margin < -.05
            predicted = rate < -.15 and margin < .6 and margin + rate*c.cutin_prediction_s < -.05
            # The target itself must move inwards, not just the projected lane line.
            inward = h.origin - center >= .18 and sign*lat <= h.origin-.10
            credible = stable and inward and (entered or predicted)
            h.count = h.count+1 if credible and fresh else 0
            if (self.continuity and stable and h.consecutive >= 2 and min(t.confidence,lane.confidence) >= .70 and
                    min(t.vx,forward) >= 1.5 and abs(t.vx-forward) <= 3. and
                    abs(t.x-distance) <= min(1.5,.10*distance) and abs(t.y-lat) <= .40):
                approaching = (credible and h.radar_origin-sign*lat >= .10 and
                               sign*radar_vy <= .15 and sign*t.vy < -.10 and rate < -.15)
                h.joint = Joint(model.model_frame_id, distance, lat, forward, radar_vx, radar_vy,
                                min(t.confidence,lane.confidence), approaching)
            h.margin,h.at,h.rate = margin,model.timestamp_ns,rate
            h.inner,h.outer,h.x,h.stamp = inner,outer,t.x,model.radar_stamp_ns
            self.history[t.id] = h
            if h.count >= c.cutin_confirm_frames:
                proof = h.evidence(t.x,t.y,inner,outer)
                proof["source"] = "dual"
                events.append(CutIn(t.id,side,t.x,max(0.,model.speed_mps-forward),
                                    min(t.confidence,lane.confidence),entered,proof))
        for key,h in previous.items():
            if key not in self.history and h.joint and h.radar_id not in conflicts:
                self._continue(key,h,tracks,lane,model,events)
        return events
