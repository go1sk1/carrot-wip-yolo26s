"""Read-only C3X turn comparison. No planner, transport or control publication API."""
from __future__ import annotations

import math
import numpy as np

from .learned import trajectory

LEFT_KPH = 60
RIGHT_KPH = 40
MIN_KPH = 7.2
MIN_EVIDENCE_NS = 90_000_000
MAX_GAP_NS = 260_000_000
UNDER, OVER, KEEP = 1, -1, 0
MAX_SHIFT_M = .15

# Comparison-only uncertainty checks. No control gains or steering limits.
WHEEL_WINDOW_S = .25
RAPID_WINDING_DEG_S = 40.
ENTRY_S = 1.
LARGE_GAP_M = 2.*MAX_SHIFT_M


def measured_offset(reference, distance, speed, yaw, side):
    """Signed normal offset if current speed and yaw persisted to this station.

    Use only as a consistency check, never as a replacement trajectory.
    The half-angle expression stays precise at very low curvature.
    """
    center,normal = reference
    theta = distance*yaw/speed
    if abs(theta)<1.e-6:
        travel = np.array([distance,.5*distance*theta])
    else:
        scale = distance/theta
        travel = scale*np.array([math.sin(theta),2.*math.sin(.5*theta)**2])
    return float(side*((travel-center)@normal))


def eligible(speed, indicator, left=LEFT_KPH, right=RIGHT_KPH):
    if (indicator not in (-1,1) or not math.isfinite(speed) or type(left)!=int or type(right)!=int
            or not 8<=left<=LEFT_KPH or not 8<=right<=RIGHT_KPH):
        return False
    # TurnLab vehicle state and local paths are right-positive.
    cap = (left if indicator<0 else right)/3.6
    # The CAN sample is float32. Include e.g. the representation of 40/3.6.
    return MIN_KPH/3.6<=speed<=max(cap,float(np.float32(cap)))


def point(path,distance):
    """Interpolate at arc length in metres, never extrapolate into an unobserved exit."""
    path = np.asarray(path,dtype=float)
    if path.shape!=(6,2) or not np.isfinite(path).all() or not 0.<distance<=12.:
        return None
    # Six segments fit in a single pass. Validate the tail even if the
    # station is in the first segment, just as for the full cumulative grid.
    x=y=arc=0.
    point_at=None
    for u,v in path.tolist():
        dx,dy=u-x,v-y
        length=math.sqrt(dx*dx+dy*dy)
        end=arc+length
        if length<=.02 or not math.isfinite(end) or end<=arc:
            return None
        if point_at is None and distance<=end:
            point_at=(u,v) if distance==end else (x+dx/(end-arc)*(distance-arc),y+dy/(end-arc)*(distance-arc))
        x,y,arc=u,v,end
    return None if point_at is None else np.asarray(point_at)


def geometry(comma,distance):
    p,back = point(comma,distance),point(comma,distance-1.)
    if p is None or back is None:
        return None
    t = p-back
    length=np.linalg.norm(t)
    if length<.8:
        return None
    return p,np.array([-t[1],t[0]])/length


def turn_side(indicator,speed,yaw,hand,comma,curvature=0.):
    """Keep the real lamp separate from a direction corroborated by native motion.

    All arguments use the existing right-positive local frame. No learned input
    or car signal is rewritten when the lamps are off.
    """
    if indicator in (-1,1):
        return int(indicator)
    if indicator!=0 or not np.isfinite((speed,yaw,hand,curvature)).all() or speed<2.:
        return 0
    side=1 if yaw>.045 and hand>15. else -1 if yaw<-.045 and hand<-15. else 0
    if not side or side*curvature<=0.:
        return 0
    station=min(12.,1.7*speed)
    reference=geometry(comma,station)
    previous=point(comma,station-1.) if station>=4.5 else None
    if (reference is None or previous is None or side*reference[0][1]<=0.
            or side*(reference[0][1]-previous[1])<=0.):
        return 0
    return side


def current_side(cs,md):
    """Freshness/authority remain the caller's responsibility. Hazards never opt in."""
    try:
        if cs.leftBlinker and cs.rightBlinker:
            return 0
        indicator=int(cs.rightBlinker)-int(cs.leftBlinker)
        if indicator:
            return indicator
        t,x,y=[np.asarray(list(v),float) for v in (md.position.t,md.position.x,md.position.y)]
        times=np.arange(33,dtype=float)**2*(10./1024.)
        if (any(v.shape!=(33,) for v in (t,x,y)) or not np.isfinite((t,x,y)).all()
                or not np.array_equal(t,times) or md.meta.laneChangeState.raw!=0):
            return 0
        native=np.column_stack([np.interp(np.arange(1,7)*.5,t,q-q[0]) for q in (x,y)])
        return turn_side(0,float(cs.vEgo),-float(cs.yawRate),-float(cs.steeringAngleDeg),
                         native,float(md.action.desiredCurvature))
    except (AttributeError,ValueError,TypeError,IndexError):
        return 0


def offset(comma,path,distance,side):
    reference = geometry(comma,distance)
    p = point(path,distance)
    if reference is None or p is None or side not in (-1,1):
        return None
    c,normal = reference
    return float(side*((p-c)@normal))


def _body_gap(reference, distance, path, side):
    """Measure a body-centre arc along the native path's normal."""
    p = point(path,distance)
    if p is None:
        return None
    center,normal = reference
    return side*float((p-center)@normal)


def model_path_support(md, native, independent, paired, side, speed, yaw, hand, mode, station):
    """Extra corroboration for missing lanes/edges. Never infer a straight road from missing data."""
    if (side not in (-1,1) or mode not in (UNDER,OVER) or not 4.5<=station<=12.
            or not np.isfinite((speed,yaw,hand,station)).all() or speed<2.
            or abs(station-min(12.,1.7*speed))>.001 or side*yaw<=.045 or side*hand<=15.):
        return False
    try:
        t=np.asarray(list(md.position.t),float)
        std=np.asarray(list(md.position.yStd),float)
        curvature=float(md.action.desiredCurvature)
    except (AttributeError,TypeError,ValueError):
        return False
    # The model reports position uncertainty on its own time grid. Require
    # the first half-second to be resolved within the maximum path edit.
    if (t.shape!=(33,) or std.shape!=(33,) or not np.isfinite([t,std]).all()
            or not 0<=t[0]<=.01 or t[-1]<3. or np.any(np.diff(t)<=0.)
            or np.any(std<=0.) or np.max(std[t<=.5])>MAX_SHIFT_M or np.interp(.5,t,std)>MAX_SHIFT_M
            or not math.isfinite(curvature) or side*curvature<=0.):
        return False
    # Compare in metres along the native path, never in pixels from cameras
    # with different intrinsics. The measured body-centre arc supplies a
    # separate sign check, independent of either learned prediction.
    body=trajectory.baseline(np.array([[speed,yaw,hand,0.]]))
    for distance in (.5*station,station):
        ref=geometry(native,distance)
        if ref is None or side*ref[0][1]<=0. or side*ref[1][0]>=0.:
            return False
        for path,threshold in ((independent,.18),(paired,.09),(body,0.)):
            p=point(path,distance)
            if p is None or side*p[1]<=0.:
                return False
            gap=mode*side*float((p-ref[0])@ref[1])
            if gap<=(threshold if distance==station else 0.):
                return False
    return True


def _end_change(previous, recent):
    # End slope of the quadratic through three equally spaced readings,
    # expressed as a change per quarter-second window.
    return recent+.5*(recent-previous)


def _opposes(gaps, raw):
    # Use all three observations and the latest quarter-second trend.
    first, earlier, now = gaps
    return max(raw*g for g in (first, earlier, now, now+now-earlier))<0.


def _motion_hold(reference, distance, comma, x, context, side, raw, support):
    """Veto conflicting motion only. Never negate, rescale or accumulate a vote."""
    history = np.asarray(x[:12],float).reshape(3,4)
    speed,yaw = history[-1,:2]
    previous,change = side*np.diff(history[:,2])
    limit = WHEEL_WINDOW_S*RAPID_WINDING_DEG_S
    entering = context[1]<ENTRY_S
    weak = support<LARGE_GAP_M
    # Preserve the original CAN arithmetic at the 10 degree boundary. A
    # float32 difference can round up to the limit before promotion. A
    # wider calculation may veto a vote too, but cannot undo a prior veto.
    can_change = side*(float(x[10])-x[6])
    can_previous = side*(x[6]-x[2])
    winding = change>=limit
    if raw==OVER and (can_change>=limit or (can_previous<0.<can_change and can_change-can_previous>=limit)
                      or winding or (previous<0.<change and change-previous>=limit)):
        return 'winding'
    outside = (raw==UNDER and (winding or entering or (weak and can_change>=limit))
               and measured_offset(reference,distance,speed,yaw,side)<-LARGE_GAP_M)
    if outside and weak:
        return 'weak_motion'
    if not (outside or weak):
        return None

    # Two models can share a misplaced native reference. Compare the same
    # body-centre arc used by training, at exactly the same station and normal.
    current = trajectory.baseline(history)
    now = _body_gap(reference,distance,current,side)
    if now is None or (outside and now<=-support):
        return 'weak_motion'
    if not weak:
        return None

    # A small outward vote during turn-in can oppose increasing steering.
    growing = (raw==OVER and entering and change>0. and side*(yaw-history[1,1])>0.)
    if growing and _end_change(previous,change)>=limit:
        return 'winding'
    sustained = growing and previous+change>=2.*limit and change>=.5*limit
    if not sustained and raw*now>=0.:
        return None
    past = trajectory.baseline(history[:2])
    earlier = _body_gap(reference,distance,past,side)
    if earlier is None:
        return 'weak_motion'
    trend = now-earlier
    if sustained and trend>0. and now+2.*trend>=0.:
        return 'winding'

    # Away from rapid wind-in, only use a steady, strictly opposing sign
    # at both half and full distance. A small or uncertain gap alone is
    # insufficient to discard a useful correction.
    if raw*now>=0. or abs(trend)>.5*MAX_SHIFT_M:
        return None
    start = trajectory.baseline(history[:1])
    first = _body_gap(reference,distance,start,side)
    if first is None:
        return 'weak_motion'
    if abs(earlier-first)>.5*MAX_SHIFT_M or not _opposes((first,earlier,now),raw):
        return None
    near = geometry(comma,.5*distance)
    if near is None:
        return 'weak_motion'
    gaps = [_body_gap(near,.5*distance,p,side) for p in (start,past,current)]
    if None in gaps or _opposes(gaps,raw):
        return 'weak_motion'
    return None


def shadow_path(comma, vote, side):
    """Return a detached six-point comparison path and signed peak shift.

    Use only lateral agreement at a common arc length, with a raised-cosine
    taper. The native time grid, speed prediction and planner stay independent.
    Recompute the achieved displacement on this polyline when evaluating it.
    """
    out = np.array(comma, dtype=float, copy=True)
    kind = vote.get('proposal')
    if (out.shape != (6,2) or not np.isfinite(out).all() or side not in (-1,1)
            or kind not in (UNDER,OVER) or vote.get('reason')!='shadow'
            or kind!=vote.get('confirmed') or vote.get('count',0)<3):
        return out,0.
    distance = vote.get('station',0.)
    support = min(kind*vote.get('independent_m',0.),kind*vote.get('joint_m',0.))
    if not (4.5<=distance<=12. and .09<support<math.inf):
        return out,0.
    ref = geometry(out,distance)
    if ref is None:
        return out,0.
    # Only repeated large discrepancies earn a larger share of the gap.
    # The upper bound is unchanged and the value is used only on the copy.
    sustained = min(support,max(0.,vote.get('sustained_m',0.)))
    amount = kind*min(MAX_SHIFT_M,.25*support+.25*max(0.,sustained-LARGE_GAP_M))
    arc = np.linalg.norm(np.diff(np.vstack(([0.,0.],out)),axis=0),axis=1).cumsum()
    scale = .5-.5*np.cos(np.pi*np.clip(arc/distance,0.,2.))
    out += np.outer(scale,ref[1]*(side*amount))
    return out,float(amount)


class Observer:
    """Classify a path discrepancy from currently available signals only.

    The label is a logged hypothesis. It does not grant steering authority.
    Timestamp gaps, opposite indications and lost evidence reset confirmation.
    """
    def __init__(self,left=LEFT_KPH,right=RIGHT_KPH,max_gap_ns=MAX_GAP_NS):
        self.left,self.right = left,right
        self.max_gap_ns = max_gap_ns
        self.reset()

    def reset(self):
        self.last = self.start = self.count = 0
        self.key = None
        self.support = []

    def _hold(self,reason):
        self.reset()
        return dict(reason=reason,raw=KEEP,confirmed=KEEP,proposal=KEEP,count=0)

    def observe(self,stamp,model_stamp,published,decision,x,context,comma,independent,joint,*,matched,curvature=0.):
        if (not matched or min(stamp,model_stamp)<=0 or abs(stamp-model_stamp)>8_000_000
                or published<max(stamp,model_stamp) or published-model_stamp>=50_000_000
                or decision<published or decision-min(stamp,model_stamp)>200_000_000):
            return self._hold('sync')
        if (np.shape(x)!=(408,) or np.shape(context)!=(5,) or not np.isfinite(x).all()
                or not np.isfinite(context).all()):
            return self._hold('missing')
        v,yaw,hand,indicator = map(float,x[8:12])
        side=turn_side(indicator,v,yaw,hand,comma,curvature)
        if not eligible(v,side,self.left,self.right):
            return self._hold('speed_or_indicator')
        station = min(12.,1.7*v)
        if station<4.5 or side*yaw<=.045 or side*hand<=15.:
            return self._hold('motion')
        check = geometry(comma,station)
        if check is None or side*check[0][1]<=0.:
            return self._hold('reference')
        a = offset(comma,independent,station,side)
        b = offset(comma,joint,station,side)
        if a is None or b is None or abs(a)<=.18 or abs(b)<=.09 or a*b<=0.:
            return self._hold('agreement')
        raw = UNDER if b>0. else OVER
        key = (side,raw,indicator)
        if self.last and stamp<=self.last:
            return self._hold('clock')
        if self.key!=key or stamp-self.last>self.max_gap_ns:
            self.count,self.start = 0,stamp
            self.support = []
        self.support = self.support[-2:]+[min(abs(a),abs(b))]
        self.count += 1
        self.key,self.last = key,stamp
        stable = self.count>=3 and stamp-self.start>=MIN_EVIDENCE_NS
        result = dict(raw=raw,confirmed=raw if stable else KEEP,station=station,
                      independent_m=a,joint_m=b,count=self.count,proposal=KEEP,
                      sustained_m=min(self.support) if stable else 0.)
        # Near release, an intersection followed by another bend can look like
        # excess steering. Suppress this phase without reading the future angle.
        # Use the fixed CAN history windows regardless of camera cadence.
        if not stable:
            reason = 'waiting'
        elif -side*context[0]>=1.1 or -side*context[2]-side*hand>=30.:
            reason = 'release'
        elif side*(hand-x[2])<0. or side*(hand-x[6])<0.:
            reason = 'unwinding'
        else:
            reason = _motion_hold(check,station,comma,x,context,side,raw,min(abs(a),abs(b)))
            if reason is None:
                reason = 'shadow'
                result['proposal'] = raw
        return dict(result,reason=reason)
