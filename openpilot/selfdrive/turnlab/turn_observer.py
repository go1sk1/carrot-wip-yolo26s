"""Read-only C3X turn comparison. No planner, transport or control publication API."""
from __future__ import annotations

from functools import lru_cache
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
_MODEL_TIMES = np.arange(33,dtype=float)**2*(10./1024.)
_TIMES = np.arange(1,7)*.5
_GRID = tuple(_MODEL_TIMES.tolist())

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


def _stations(path, distance, *, earlier=None):
    """Resolve one or two ordered stations in a single validated pass."""
    path = np.asarray(path,dtype=float)
    if path.shape!=(6,2) or not 0.<distance<=12. or (earlier is not None and not 0.<earlier<distance):
        return None
    # Every segment, including those beyond the station, must make
    # finite forward progress. The length check rejects NaN and infinity.
    x=y=arc=0.
    end_point=previous=None
    for u,v in path.tolist():
        dx,dy=u-x,v-y
        length=math.sqrt(dx*dx+dy*dy)
        end=arc+length
        if length<=.02 or not math.isfinite(end) or end<=arc:
            return None
        if earlier is not None and previous is None and earlier<=end:
            previous=(u,v) if earlier==end else (x+dx/(end-arc)*(earlier-arc),y+dy/(end-arc)*(earlier-arc))
        if end_point is None and distance<=end:
            end_point=(u,v) if distance==end else (x+dx/(end-arc)*(distance-arc),y+dy/(end-arc)*(distance-arc))
        x,y,arc=u,v,end
    if end_point is None or (earlier is not None and previous is None):
        return None
    return end_point,previous


def point(path,distance):
    """Interpolate at arc length in metres, never extrapolate into an unobserved exit."""
    pair=_stations(path,distance)
    return None if pair is None else np.asarray(pair[0])


def _reference(comma,distance):
    pair=_stations(comma,distance,earlier=distance-1.)
    if pair is None:
        return None
    p,previous=pair
    p=np.asarray(p)
    tangent=p-previous
    length=np.linalg.norm(tangent)
    if length<.8 or not math.isfinite(length):
        return None
    return (p,np.array([-tangent[1],tangent[0]])/length),previous


def geometry(comma,distance):
    result=_reference(comma,distance)
    return None if result is None else result[0]


def offsets(comma,independent,joint,distance,side):
    """The two models must agree at the very same point and normal."""
    reference=geometry(comma,distance)
    if reference is None or side not in (-1,1):
        return None,None
    return _body_gap(reference,distance,independent,side),_body_gap(reference,distance,joint,side)


def turn_side(indicator,speed,yaw,hand,comma,curvature=0.):
    """Keep the real lamp separate from a direction corroborated by native motion.

    All arguments use the existing right-positive local frame. No learned input
    or car signal is rewritten when the lamps are off.
    """
    if indicator in (-1,1):
        return int(indicator)
    if indicator!=0 or not all(map(math.isfinite,(speed,yaw,hand,curvature))) or speed<2.:
        return 0
    side=1 if yaw>.045 and hand>15. else -1 if yaw<-.045 and hand<-15. else 0
    if not side or side*curvature<=0.:
        return 0
    station=min(12.,1.7*speed)
    pair=_stations(comma,station,earlier=station-1.) if station>=4.5 else None
    if pair is None:
        return 0
    end,previous=pair
    if side*end[1]<=0. or side*(end[1]-previous[1])<=0.:
        return 0
    # Direction needs the tangent length check, but never its unit normal.
    length=math.hypot(end[0]-previous[0],end[1]-previous[1])
    if abs(length-.8)<1.e-12:
        length=np.linalg.norm(np.asarray(end)-previous)
    return side if math.isfinite(length) and length>=.8 else 0


@lru_cache(maxsize=1)
def _project(times,x,y):
    # Only cache pure geometry by the complete numeric input. No frame ID,
    # sensor state, permission, request or controller decision is a cache key.
    if times!=_GRID or len(x)!=33 or len(y)!=33:
        raise ValueError('native controller time grid')
    xy=np.asarray((x,y),float)
    if xy.shape!=(2,33) or not np.isfinite(xy).all():
        raise ValueError('native model grid')
    six=np.array([np.interp(_TIMES,_MODEL_TIMES,q-q[0]) for q in xy]).T
    six.setflags(write=False)
    return six


def native_points(position):
    return _project(tuple(position.t),tuple(position.x),tuple(position.y))


@lru_cache(maxsize=1)
def _motion_path(speed,yaw):
    path=trajectory.baseline(np.array([[speed,yaw,0.,0.]]))
    path.setflags(write=False)
    return path


def current_side(cs,md):
    """Freshness/authority remain the caller's responsibility. Hazards never opt in."""
    try:
        if cs.leftBlinker and cs.rightBlinker:
            return 0
        indicator=int(cs.rightBlinker)-int(cs.leftBlinker)
        if indicator:
            return indicator
        # Skip grid conversion when the measured turn already fails the same thresholds.
        yaw,hand=-float(cs.yawRate),-float(cs.steeringAngleDeg)
        if not ((yaw>.045 and hand>15.) or (yaw<-.045 and hand<-15.)):
            return 0
        if md.meta.laneChangeState.raw!=0:
            return 0
        native=native_points(md.position)
        return turn_side(0,float(cs.vEgo),yaw,hand,native,float(md.action.desiredCurvature))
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
            or not all(map(math.isfinite,(speed,yaw,hand,station))) or speed<2.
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
            or not 0<=t[0]<=.01 or t[-1]<3. or (t[1:]<=t[:-1]).any()
            or (std<=0.).any() or std[t<=.5].max()>MAX_SHIFT_M or np.interp(.5,t,std)>MAX_SHIFT_M
            or not math.isfinite(curvature) or side*curvature<=0.):
        return False
    # Compare in metres along the native path, never in pixels from cameras
    # with different intrinsics. The measured body-centre arc supplies a
    # separate sign check, independent of either learned prediction.
    body=_motion_path(float(speed),float(yaw))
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
    steps=out.copy()
    steps[1:]-=out[:-1]
    arc=np.sqrt((steps*steps).sum(axis=1)).cumsum()
    scale=.5-.5*np.cos(np.pi*(arc/distance).clip(0.,2.))
    out+=scale[:,None]*(ref[1]*(side*amount))
    return out,float(amount)


def supported_path(comma, vote, side, independent, paired, speed, yaw, *, plan=None):
    """Fit the approach to the current common evidence, at 0.5 and 1 s.

    A gap at 1.7 s is not a measurement of curvature at the car. Require
    support from the two learned trajectories and the independent body arc
    at their own arc lengths. Keep the far gap, signed budget, normal and
    exit taper. An earlier rise must also fit the current lane plan.
    """
    out,amount=shadow_path(comma,vote,side)
    if not amount:
        return out,amount
    d=vote['station']
    if (not math.isfinite(speed) or not math.isfinite(yaw) or speed<2. or side*yaw<=.045
            or abs(d-min(12.,1.7*speed))>.001):
        raise ValueError('invalid approach motion')
    native=np.asarray(comma,float)
    (x,y),(u,v)=native[:2].tolist()
    a=math.hypot(x,y)
    step=math.hypot(u-x,v-y)
    b=a+step
    if not 1.<a<d or side*y<=0.:
        return out,amount
    # At the first two knots the normal of the 1 m trailing tangent is
    # exactly the chord normal when that chord is at least one metre long.
    use_second=b<d and side*v>0. and step>=1. and side*(v-y)>0.
    sign=side*vote['proposal']
    first=out[0]-native[0]
    size=math.hypot(*first)
    cap=size
    second_cap=abs(amount)*math.sin(.5*math.pi*b/d) if use_second else 0.
    second_points=[]
    for path in (independent,paired,_motion_path(float(speed),float(yaw))):
        stations=_stations(path,b,earlier=a) if use_second else _stations(path,a)
        if stations is None:
            raise ValueError('missing approach trajectory')
        if use_second:
            (px,py),near=stations
            second_points.append((px,py))
            gap=sign*((py-v)*(u-x)-(px-u)*(v-y))/step
            second_cap=min(second_cap,max(0.,gap))
        else:
            near=stations[0]
        gap=sign*((near[1]-y)*x-(near[0]-x)*y)/a
        cap=min(cap,max(0.,gap))
    if use_second:
        second=out[1]-native[1]
        old=math.hypot(*second)
        if old>1.e-8:
            # A disagreement at 0.5 s vetoes any increase at 1 s. Preserve
            # reductions if the evidence at 1 s is also weak.
            if not cap:
                second_cap=min(second_cap,old)
            if plan is not None and second_cap>old:
                ref=geometry(plan,b)
                if ref is None or any(sign*float((p-ref[0])@ref[1])+.000031<second_cap
                                      for p in second_points[:2]):
                    raise ValueError('native plan already accounts for approach')
            out[1]=native[1]+second*(second_cap/old)
            cap=min(cap,second_cap)
    if cap<size:
        out[0]=native[0]+first*(cap/size)
    return out,amount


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
        a = _body_gap(check,station,independent,side)
        b = _body_gap(check,station,joint,side)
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
