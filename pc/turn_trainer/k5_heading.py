"""Evaluate the native 33-point heading reference for two independent paths.

Only for the private K5 auxiliary solve. The native planner still computes
its original reference with yaw_from_path_no_scipy. Keep the regression
against that implementation when its smoothing or gradients change.
"""
from __future__ import annotations

import numpy as np

_KERNEL = {w:np.ones(w)/w for w in (5,7,9)}
_EDGE = {w:np.arange(-(w//2),33+w//2).clip(0,32) for w in _KERNEL}


def _smooth(series,window):
    pad = window//2
    padded = np.take(series,_EDGE[window],axis=-1)
    rows = padded.reshape(-1,padded.shape[-1])
    return np.array([np.convolve(r,_KERNEL[window],mode='same')[pad:-pad]
                     for r in rows]).reshape(series.shape)


def _derivatives(xy,s):
    # Each path has its own nonuniform arc lengths. Reuse its three-point
    # coefficients for both axes and both derivatives. As in np.gradient,
    # the two end points use one-sided first differences.
    d = np.diff(s,axis=-1)[:,None,:]
    if (d<=0.).any() or not np.isfinite(d).all():
        raise ValueError('invalid arc lengths')
    left,right = d[:,:,:-1],d[:,:,1:]
    a = -right/(left*(left+right))
    b = (right-left)/(left*right)
    c = left/(right*(left+right))
    uniform = (d==d[:,:,:1]).all(axis=(1,2))

    def gradient(x):
        out = np.empty_like(x)
        out[:,:,1:-1] = a*x[:,:,:-2]+b*x[:,:,1:-1]+c*x[:,:,2:]
        for i,equal in enumerate(uniform):
            if not equal:
                continue
            out[i,:,1:-1] = (x[i,:,2:]-x[i,:,:-2])/(2.*d[i,0,0])
        out[:,:,0] = (x[:,:,1]-x[:,:,0])/d[:,:,0]
        out[:,:,-1] = (x[:,:,-1]-x[:,:,-2])/d[:,:,-1]
        return out

    first = gradient(xy)
    return first,gradient(first)


def pair(native,proposed,speed):
    """Same five-point window, two rad/s limit and unaligned initial yaw."""
    v = np.asarray(speed,float)
    if (v.shape!=(33,) or native.shape!=(33,3) or proposed.shape!=(33,3)
            or not np.isfinite(v).all()):
        raise ValueError('heading grid')
    slow = v[0]<=6.
    coords = np.stack((native[:,:2].T,proposed[:,:2].T)).astype(float,order='C',copy=False)
    delta = np.diff(coords,axis=-1)
    dx,dy = delta[:,0],delta[:,1]
    ds = np.sqrt(dx*dx+dy*dy)
    ds[ds<.05] = .05
    s = np.zeros((2,33),float)
    s[:,1:] = np.cumsum(ds,axis=-1)
    first,second = _derivatives(_smooth(coords,9 if slow else 5),s)
    x,y = first[:,0],first[:,1]
    x2,y2 = second[:,0],second[:,1]
    yaw = np.arctan2(y,x)
    if (abs(yaw[:,1:]-yaw[:,:-1])>=np.pi).any():
        yaw = np.unwrap(yaw,axis=-1)
    denom = (x*x+y*y)**1.5
    denom[denom<1.e-9] = 1.e-9
    rate = ((x*y2-y*x2)/denom)*v
    if slow:
        rate = _smooth(rate,7)
    if not np.isfinite(yaw).all() or not np.isfinite(rate).all():
        raise ValueError('invalid path derivatives')
    angle = yaw.astype(np.float32)
    rates = np.clip(rate,-2.,2.).astype(np.float32)
    return (angle[0],rates[0]),(angle[1],rates[1])


# assist_contract.approach_grid, d40b3daf. See K5_NOTICES.txt.
TIMES = np.arange(33,dtype=float)**2*(10./1024.)
PATH_TIMES = np.arange(1,7)*.5
SHIFT_TIMES = np.r_[0.,PATH_TIMES,4.]
# Time knots are identical on every validated native frame. Interpolate the
# signed displacement along the common normal with zero initial slope. Straight
# chords imply an instantaneous heading step followed by zero curvature.
_INTERVAL=np.searchsorted(SHIFT_TIMES,TIMES,side='right').clip(1,len(SHIFT_TIMES)-1)-1
_WIDTH=np.diff(SHIFT_TIMES)
_H=_WIDTH[_INTERVAL]
_U=((TIMES-SHIFT_TIMES[_INTERVAL])/_H).clip(0.,1.)
_C0=(1.+2.*_U)*(1.-_U)**2
_C1=_U*(1.-_U)**2*_H
_C2=_U**2*(_U-1.)*_H


def approach_grid(delta):
    """Shape-preserving Hermite interpolation of a detached 6-point edit."""
    values=np.sqrt(np.einsum('ij,ij->i',delta,delta))
    slopes=(values[1:]-values[:-1])/_WIDTH
    a,b=slopes[:-1],slopes[1:]
    # Steffen's monotone derivatives, with zero slopes at both endpoints.
    chord=(a*_WIDTH[1:]+b*_WIDTH[:-1])/(_WIDTH[1:]+_WIDTH[:-1])
    rate=np.zeros(8)
    rate[1:-1]=(np.sign(a)+np.sign(b))*np.minimum(np.minimum(abs(a),abs(b)),.5*abs(chord))
    i=_INTERVAL
    left,right=values[i],values[i+1]
    sample=_C0*left+(1.-_C0)*right+_C1*rate[i]+_C2*rate[i+1]
    weight=np.divide(sample-left,right-left,out=1.-_C0,where=right!=left).clip(0.,1.)
    return (1.-weight[:,None])*delta[i]+weight[:,None]*delta[i+1]
