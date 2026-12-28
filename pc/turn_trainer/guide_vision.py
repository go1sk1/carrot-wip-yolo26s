"""Ground-plane image features for the PC-only synthetic camera experiment.

Calibration contains the virtual camera intrinsics and pitch, never the road
centre, upcoming shape, turn direction, radius or target path.
"""
from __future__ import annotations
import math
from functools import lru_cache

import numpy as np


GRID=80
STEP=.25
STATIONS=np.array([1.8,2.6,3.4,4.2,5.,6.,7.,8.,9.5,11.,13.,15.,18.,21.],np.float32)
SIGMA=.45+.017*STATIONS**2
SENSORS=6
PIXELS=2
WORLD='projection-1'


@lru_cache(maxsize=18)
def lookup(pitch,height=1.75):
    """Fixed stereo-free pinhole projections in a forward/right vehicle frame."""
    p=math.radians(pitch)
    x,y=np.meshgrid(1.5+(np.arange(GRID*2)+.5)*STEP/2,
                    (np.arange(GRID*2)-GRID+.5)*STEP/2,indexing='ij')
    z=x*math.cos(p)+height*math.sin(p)
    r=(height*math.cos(p)-x*math.sin(p))/z
    def indices(wide):
        f=320/math.tan(math.radians(60 if wide else 20))
        u=320+f*y/z
        v=200+f*r
        good=(u>=0.)&(u<640.)&(v>=0.)&(v<400.)
        return np.where(good,640*v.astype(int)+u.astype(int),-1)
    both=[indices(w) for w in (False,True)]
    # Prefer the narrower lens for distant markings but preserve wide coverage.
    use=(both[0]>=0)&(x>5.)
    return np.where(use,both[0],both[1]),use


def project(normal,wide,pitch,height=1.75):
    if (not -3<=pitch<=4. or not .65<height<2.5 or wide.shape!=(400,640,3) or normal.shape!=wide.shape
            or normal.dtype!=np.uint8 or wide.dtype!=np.uint8):
        raise ValueError('가상 카메라 해상도 또는 기울기 불일치')
    ids,use=lookup(round(pitch,3),round(height,3))
    def luma(image):
        # Green includes high contrast in both white and yellow paint.
        return image[:,:,1].reshape(-1)[ids]
    y=np.where(use,luma(normal),luma(wide))
    y[ids<0]=0
    patch=y.reshape(GRID,2,GRID,2)
    maximum=patch.max(axis=(1,3))
    minimum=patch.min(axis=(1,3))
    return np.stack((minimum,maximum))


def causal(v,yaw,steer,indicator,old_yaw,old_steer):
    """SI units and steering-wheel degrees. Inputs positive for left bends."""
    v=max(float(v),1.)
    state=np.array([v/9.-.7,-float(indicator),-yaw/v*14.,-steer/170.,
                    (old_yaw-yaw)/.25,(old_steer-steer)/110.],np.float32)
    if not np.isfinite(state).all() or indicator not in (-1,0,1):
        raise ValueError('이전 차량 운동 신호가 없습니다.')
    return np.clip(state,-2.,2.)


def scale(pixels):
    a=pixels.astype(np.float32)
    return (a-78.)/76.


def label(route,pt,hd,at):
    """Offline loss only. Never used by the CNN or the feedback inference loop."""
    angle=np.interp(at+STATIONS,route.s,route.angle)
    middle=route.point(at+STATIONS)-np.asarray(pt)
    c,s=math.cos(hd),math.sin(hd)
    right=(s*middle[:,0]-c*middle[:,1])
    forward=(c*middle[:,0]+s*middle[:,1])
    return np.stack((right/SIGMA,(forward-STATIONS)/SIGMA,
                     np.sin(hd-angle),np.cos(hd-angle)-1.)).astype(np.float32)


def sight(route,at):
    """Nominal in-lane marking coverage. Only a synthetic supervisory label."""
    c=route.c
    d=at+STATIONS
    mask=(d>=0.)&(d<c.length)
    if c.marks==2:
        sparse=mask
    elif c.marks==3:
        sparse=mask&(d>.28*c.length)&(d<.70*c.length)
    else:
        sparse=np.zeros(len(d),bool)
    return (~sparse).astype(np.float32)


def unpack(z):
    a=z[...,0,:]*SIGMA
    b=z[...,1,:]*SIGMA+STATIONS
    return np.stack((b,a),axis=-1)
