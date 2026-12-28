"""PC consistency check on a detached path, without an actuator interface.

At 20 Hz the three-sample vote can be established in 100 ms. Use elapsed
capture time and check whether current motion contradicts the proposal. The
reference v5 observer is unmodified. Only its existing suggestions can pass.
"""
from __future__ import annotations

import math
import numpy as np

import course_run
import turn_observer as reference


REV='entry-2'
# Two intervals of the fastest nominal (about 5 Hz) scheduled observer.
WINDOW_NS=330_000_000
LIMIT=reference.MAX_SHIFT_M
CONFLICT=2.*LIMIT


def check(vote,start_ns,stamp,x,native,context):
    """Return an independent decision. No future samples or driver labels."""
    if vote.get('reason')!='shadow':
        return vote
    def hold(why):
        return dict(vote,proposal=reference.KEEP,reason=why)
    if (np.shape(x)!=(408,) or np.shape(context)!=(5,) or not np.isfinite(x).all()
            or not np.isfinite(context).all() or x[11] not in (-1.,1.)):
        return hold('invalid')
    side=int(x[11])
    speed,yaw=map(float,x[8:10])
    if (side not in (-1,1) or not reference.eligible(speed,side)
            or not start_ns or stamp<=start_ns):
        return hold('invalid')
    distance=vote['station']
    geom=reference.geometry(native,distance)
    if geom is None:
        return hold('geometry')
    sign=vote['proposal']
    agreement=sign*reference.measured_offset(geom,distance,speed,yaw,side)
    margin=min(sign*vote['independent_m'],sign*vote['joint_m'])
    if not math.isfinite(agreement) or not math.isfinite(margin):
        return hold('invalid')
    winding=side*(x[10]-x[6])
    rapid=abs(winding)>=reference.WHEEL_WINDOW_S*reference.RAPID_WINDING_DEG_S
    if sign>0 and agreement < -CONFLICT and margin<.18 and not rapid:
        return hold('conflict')
    if stamp-start_ns<WINDOW_NS:
        # A falling wheel angle after its recent peak is the first indication
        # of a release even if the net change over a quarter second is positive.
        release=(sign>0 and agreement<0. and -side*context[2]>side*x[10])
        shock=(rapid and agreement<0. and stamp-start_ns<WINDOW_NS//2)
        entry=(sign<0 and winding>0. and margin<.18)
        if release or shock or entry:
            return hold('short')
    return vote


def shadow_path(native,vote,side):
    """Only scale an existing detached proposal. Keep the reference taper."""
    path,amount=reference.shadow_path(native,vote,side)
    if not amount:
        return path,amount
    sign=vote['proposal']
    # Compare the existing taper with half the smallest disagreement over
    # three consecutive votes. Bound the new peak independently at 15 cm.
    common=float(vote.get('sustained_m',0.))
    if not math.isfinite(common) or common<=0.:
        return np.array(native,dtype=float,copy=True),0.
    peak=min(LIMIT,.50*common)
    if peak<=abs(amount):
        return path,amount
    native=np.asarray(native,dtype=float)
    return native+(path-native)*(peak/abs(amount)),sign*peak

class EntryCheck:
    """Hold only a detached positive proposal during the same conflicting episode."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.key=None
        self.last=0
        self.hold=False
        self.line_start=0
        self.line_count=0

    def assess(self,vote,start,stamp,x,context,scene,native):
        if (not start or start>stamp or vote.get('raw')!=reference.UNDER or
                vote.get('station')!=12. or np.shape(scene)!=(8,) or
                np.shape(x)!=(408,) or np.shape(context)!=(5,) or
                not np.isfinite(scene).all() or not np.isfinite(context).all() or not np.isfinite(x).all() or
                x[11] not in (-1.,1.) or not reference.eligible(x[8],x[11])):
            self.reset()
            return vote
        key=(start,int(x[11]))
        if self.key!=key or not 0<stamp-self.last<=reference.MAX_GAP_NS:
            self.reset()
        self.key=key
        self.last=stamp
        geom=reference.geometry(native,vote['station'])
        if geom is None:
            self.reset()
            return vote
        arc=reference.measured_offset(geom,vote['station'],float(x[8]),float(x[9]),key[1])
        if not math.isfinite(arc) or arc>=0.:
            self.hold=False
        elif (vote.get('proposal')==reference.UNDER and vote.get('reason')=='shadow'
                and scene[6]==3. and 0.<=context[1]<2*reference.WHEEL_WINDOW_S
                and arc< -reference.MAX_SHIFT_M):
            self.hold=True
        # Discard the early edge-only hold when marked lines support the
        # current scene for the normal three observations and time window.
        if self.hold and scene[6] in (1.,2.) and 0.<scene[5]<=1. and 0.<=scene[7]<=.2:
            if not self.line_count:
                self.line_start=stamp
            self.line_count+=1
            if self.line_count>=3 and stamp-self.line_start>=reference.MIN_EVIDENCE_NS:
                self.hold=False
        else:
            self.line_count=self.line_start=0
        if self.hold and vote.get('proposal')==reference.UNDER:
            return dict(vote,proposal=reference.KEEP,reason='entry_conflict')
        return vote


def elapsed(vote,start,last,stamp):
    """Isolate the 330 ms confirmation time only. No implied vehicle authority."""
    if not vote.get('proposal'):
        return vote
    if not start or last!=stamp or stamp-start<WINDOW_NS:
        return dict(vote,proposal=reference.KEEP,reason='short')
    return vote
