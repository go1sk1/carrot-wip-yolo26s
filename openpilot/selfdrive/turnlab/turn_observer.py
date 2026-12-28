"""Read-only C3X turn comparison. No planner, transport or control publication API."""
from __future__ import annotations

import math
import numpy as np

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
    q = np.vstack(([0.,0.],path))
    ds = np.linalg.norm(np.diff(q,axis=0),axis=1)
    s = np.r_[0.,ds.cumsum()]
    if s[-1]<distance or ds.min()<=.02:
        return None
    return np.array([np.interp(distance,s,v) for v in q.T])


def geometry(comma,distance):
    p,back = point(comma,distance),point(comma,distance-1.)
    if p is None or back is None:
        return None
    t = p-back
    if np.linalg.norm(t)<.8:
        return None
    return p,np.array([-t[1],t[0]])/np.linalg.norm(t)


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
        # During entry or a rapid change of lock the measured turn is still
        # developing. A steady, established bend does not need this extra veto.
        change = side*(hand-x[6])
        previous = side*(x[6]-x[2])
        threshold = WHEEL_WINDOW_S*RAPID_WINDING_DEG_S
        winding = change>=threshold
        # Catch a return to increasing lock before the mean rate crosses
        # the limit. Compare equal CAN windows, independent of camera cadence.
        reapplying = previous<0.<change and change-previous>=threshold
        if not stable:
            reason = 'waiting'
        elif -side*context[0]>=1.1 or -side*context[2]-side*hand>=30.:
            reason = 'release'
        elif side*(hand-x[2])<0. or side*(hand-x[6])<0.:
            reason = 'unwinding'
        elif raw==OVER and (winding or reapplying):
            reason = 'winding'
        elif (raw==UNDER and (winding or context[1]<ENTRY_S) and min(abs(a),abs(b))<LARGE_GAP_M
                and measured_offset(check,station,v,yaw,side)<-LARGE_GAP_M):
            reason = 'weak_motion'
        else:
            reason = 'shadow'
            result['proposal'] = raw
        return dict(result,reason=reason)
