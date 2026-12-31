"""Offline 32-stage K5 lateral MPC. Fixed-size buffers, no device I/O."""
from __future__ import annotations

import ctypes as ct
import hashlib
import os
from pathlib import Path
from threading import local
import weakref

import numpy as np

import k5_control as k

SHA256 = 'ce8025484d879bf07d402e078d8f1f7c4c75ad53d32a15a4cd63a19b9e9cfcc5'
COSTS = (2.5, .07, .7, .06, 7.)
STEPS = 32
SIZE = (STEPS+1)*4+STEPS
_tls = local()


def _dll():
    if os.name != 'nt' or ct.sizeof(ct.c_void_p)!=8:
        raise OSError('K5 경로 재생은 Windows x64에서 실행하세요.')
    path = Path(__file__).absolute().parent/'native_lateral'/'K5Lateral.dll'
    if (path.is_symlink() or path.parent.is_junction() or path.parent.is_symlink()
            or path.stat().st_size > 4<<20 or hashlib.sha256(path.read_bytes()).hexdigest()!=SHA256):
        raise ValueError('K5 경로 계산기 무결성 오류')
    # Absolute path, dependencies from System32 only.
    lib = ct.CDLL(str(path),winmode=0x800)
    data = ct.POINTER(ct.c_double)
    lib.k5_create.argtypes = [data]
    lib.k5_create.restype = ct.c_void_p
    lib.k5_free.argtypes = [ct.c_void_p]
    lib.k5_free.restype = None
    lib.k5_solve.argtypes = [ct.c_void_p]+[data]*5
    lib.k5_solve.restype = ct.c_int
    return lib


def _ptr(a):
    return a.ctypes.data_as(ct.POINTER(ct.c_double))


class Lateral:
    """One independent solver per thread. Every call supplies its own x/u history."""

    def __init__(self):
        self.lib = _dll()
        self.capsule = self.lib.k5_create(_ptr(np.asarray(COSTS,float)))
        if not self.capsule:
            raise RuntimeError('K5 경로 계산기 초기화 실패')
        self.close = weakref.finalize(self, self.lib.k5_free, self.capsule)

    def solve(self, previous, x0, params, refs):
        fields = tuple(np.require(x,dtype=np.float64,requirements=['C','A','E'])
                       for x in (previous,x0,params,refs))
        if (not self.close.alive or tuple(x.shape for x in fields)!=((SIZE,),(4,),(33,2),(33,3))
                or not all(np.isfinite(x).all() and abs(x).max()<1.e7 for x in fields)
                or (fields[2][:,0]<1.).any() or (fields[2][:,0]>100.).any()
                or (fields[2][:,1]<0.).any() or (fields[2][:,1]>k.BASE).any()):
            raise ValueError('K5 경로 계산 입력 오류')
        output = np.empty(SIZE+1)
        status = self.lib.k5_solve(self.capsule,*map(_ptr,fields),_ptr(output))
        if status or not np.isfinite(output).all() or not 0.<=output[-1]<=1.e6:
            raise ArithmeticError('K5 경로 계산 결과 무효')
        return output[:-1],float(output[-1])


def solve(previous, x0, params, refs):
    if not hasattr(_tls,'solver'):
        _tls.solver = Lateral()
    try:
        return _tls.solver.solve(previous,x0,params,refs)[0]
    except ArithmeticError:
        _tls.solver.close()
        del _tls.solver
        raise


def states(iterate):
    return iterate[:132].reshape(33,4)


def parameters(v, ratio=0.):
    """LateralGeometry.update keeps centerToFront / rear stiffness constant."""
    center = k.FRONT
    if .3<ratio<.7 and abs(ratio-k.FRONT/k.BASE)>1.e-7:
        center = k.BASE*ratio
    factor = np.maximum(0., k.BASE-center-k.FRONT*1689./(k.BASE*k.CR)*v**2)
    return np.column_stack((v,factor))


def samples(iterate, v):
    x = states(iterate)[:17]
    return np.asarray([x[:,2],x[:,3]/np.maximum(v[:17],6.),x[:,0]],dtype='f').astype(float)
