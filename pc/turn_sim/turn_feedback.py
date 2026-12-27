"""PC only. Fit the break in the painted median of a level, symmetric X junction.
The tracker never receives a lane graph, map pose, scoring error, or reference run.
"""
from __future__ import annotations

from collections import deque
import math

import numpy as np

from sim_models import FPS
from sim_world import BASE, REAR

# Fixed simulator rig on level ground, including the settled chassis above the road.
HEIGHT = 1.75
PITCH = math.radians(.5)
PREVIEW_MARGIN = .16  # metres of lateral freedom for the one-second predictor


def stripe(rgb, half_fov, near):
    """Ground distance to a median endpoint and lateral offset left of the camera."""
    h,w = rgb.shape[:2]
    f = .5*w/math.tan(math.radians(half_fov))
    red,green,blue = rgb[h//2:,:w//2].transpose(2,0,1)
    y,x = np.nonzero((red>165) & (green>145) & (blue<120))
    offset = HEIGHT*(w/2-x-.5)/(y+.5+f*math.tan(PITCH))
    # Separate the straight stripe from isolated edge pixels and transverse markings.
    valid = (offset>1.) & (offset<7.)
    if valid.sum() < 14:
        return None
    middle = float(np.median(offset[valid]))
    rows = np.unique(y[abs(offset-middle)<.4])
    pieces = np.split(rows,np.flatnonzero(np.diff(rows)>1)+1)
    longest = max(pieces,key=len)
    if len(longest)<8:
        return None
    edge = longest[0] if near else longest[-1]+1
    distance = HEIGHT*f/(edge+f*math.tan(PITCH))
    if not ((4 < distance < 16) if near else (22 < distance < 65)):
        return None
    return float(distance),middle


def median_gap(road,wide):
    before = stripe(wide,60,True)
    after = stripe(road,20,False)
    if before is None or after is None or abs(before[1]-after[1]) > .5:
        return None
    a,offset = before
    b,_ = after
    if not 14 < b-a < 50:
        return None
    return a,b,offset


class TurnFeedback:
    """Camera observations on approach, then inertial tracking of the measured arc."""
    def __init__(self, sign):
        self.sign = sign  # intended left/right movement, same lane rank on departure
        self.xy = np.zeros(2)
        self.previous = None
        self.samples = deque(maxlen=40)
        self.fit = None

    def update(self,velocity,heading,road,wide):
        v = np.asarray(velocity,dtype=float).copy()
        if not np.isfinite(v).all() or not math.isfinite(heading):
            self.fit = self.previous = None
            self.samples.clear()
            return
        if self.previous is not None:
            self.xy += (v+self.previous)/ (2.*FPS)
        self.previous = v
        if abs(heading) > math.radians(.25):
            return
        observation = median_gap(road,wide)
        if observation is None:
            return
        near,far,offset = observation
        # The cross street bisects the unpainted gap. Preserve the observed lane offset.
        self.samples.append((self.xy[0]+near,(far-near)/2+self.sign*offset))
        if len(self.samples)<8:
            return
        values = np.asarray(self.samples)
        entry,radius = np.median(values,axis=0)
        support = (abs(values[:,0]-entry)<.5) & (abs(values[:,1]-radius)<.65)
        if support.mean()>=.8 and 5.<radius<30.:
            self.fit = (float(entry),float(radius))

    def command(self,raw,heading,speed):
        if raw is None or self.fit is None or not np.isfinite([raw,heading,speed]).all() or speed<1.:
            return raw,None
        entry,r = self.fit
        c,s = math.cos(heading),math.sin(heading)
        # Mirror right turns into a left-handed arc for projection, then mirror back.
        x = self.xy[0]-entry-REAR*c
        y = self.sign*(self.xy[1]-REAR*s)
        length = math.pi*r/2
        station = x if x<0 else length+y-r if y>=r else r*math.atan2(x,r-y)
        look = max(3.2,.8*speed)
        distance = station+look
        angle = min(max(distance/r,0.),math.pi/2)
        dx = r*math.sin(angle)+min(distance,0.)-x
        dy = self.sign*(r*(1.-math.cos(angle))+max(distance-length,0.)-y)
        lateral = dy*c-dx*s
        square = dx*dx+dy*dy
        if square<1. or square>4*look*look:
            return raw,None
        # Keep learned steering unchanged inside the measured preview corridor.
        def steering(aim):
            return math.degrees(math.atan2(2*BASE*aim,square))
        lower,upper = steering(lateral-PREVIEW_MARGIN),steering(lateral+PREVIEW_MARGIN)
        target = min(upper,max(lower,raw))
        return target,dict(radius=round(r,3),samples=len(self.samples),
                           point=[round(dx*c+dy*s-REAR,4),round(-lateral,4)],
                           raw=round(raw,3),delta=round(target-raw,3))
