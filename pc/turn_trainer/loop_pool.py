"""Parallelize only virtual cars. One process owns learning, checkpointing and stop state."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor,TimeoutError
from concurrent.futures.process import BrokenProcessPool
import ctypes
import multiprocessing
import os
import time

import loop_road as road
import loop_store as store


def system_times():
    if os.name!='nt':
        return None
    idle,kernel,user=(ctypes.c_uint64() for _ in range(3))
    if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle),ctypes.byref(kernel),ctypes.byref(user)):
        return None
    return idle.value,kernel.value+user.value


def capacity(old,now,current,logical,free):
    """Keep three logical CPUs in reserve. On a saturated host use one priority-15 lane."""
    if not old or not now or free<4<<30 or logical<6:
        return 1
    idle,total=now[0]-old[0],now[1]-old[1]
    if total<=0 or not 0<=idle<=total:
        return 1
    maximum=min(4,logical//3)
    slots=logical*idle/total
    if slots<2.2:
        return 1
    if slots>=4.25:
        return min(maximum,current+1)
    if slots<3.:
        return max(1,min(maximum,current-1))
    return min(current,maximum)


def simulate(c,net,other,rate):
    """Separate process receives an immutable copy and no path to the home directory."""
    scene=road.prepare(c)
    if scene is None:
        return None
    if other is None:
        score,records,_=road.trial(scene,net,learning=True,teacher_rate=rate)
        return score,records
    old,_,a=road.trial(scene,net)
    new,_,b=road.trial(scene,other)
    return old,new,a,b


class Pool:
    def __init__(self,signal):
        self.signal=signal
        self.previous=system_times()
        self.width=1
        self.pool=None
        self.blocked=0.

    def adjust(self):
        now=system_times()
        if os.name=='nt':
            info=(ctypes.c_uint64*8)()
            info[0]=64
            free=info[2] if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)) else 0
        else:
            free=0
        self.width=capacity(self.previous,now,self.width,os.cpu_count() or 1,free)
        self.previous=now
        if time.monotonic()<self.blocked:
            self.width=1
        if self.width>1 and self.pool is None:
            try:
                self.pool=ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),
                                              initializer=store.training_priority)
            except (OSError,RuntimeError):
                self.fallback()
        self.signal.parallel=self.width

    def fallback(self):
        self.close()
        self.width=1
        self.signal.parallel=1
        self.blocked=time.monotonic()+600.

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True,cancel_futures=True)
            self.pool=None

    def group(self,cases,net,other,rate):
        self.signal.check()
        if self.width>1 and self.pool:
            try:
                items=[self.pool.submit(simulate,c,net,other,rate) for c in cases]
                values=[]
                for f in items:
                    while True:
                        self.signal.check()
                        try:
                            values.append(f.result(timeout=.6))
                            break
                        except TimeoutError:
                            if f.done():
                                values.append(f.result())
                                break
                return values
            except (BrokenProcessPool,OSError):
                # No child publishes anything, so the same uncommitted jobs can safely retry.
                self.fallback()
        result=[]
        for c in cases:
            scene=road.prepare(c)
            if scene is None:
                result.append(None)
            elif other is None:
                score,records,_=road.trial(scene,net,learning=True,teacher_rate=rate,check=self.signal.check)
                result.append((score,records))
            else:
                a,_,ta=road.trial(scene,net,check=self.signal.check)
                b,_,tb=road.trial(scene,other,check=self.signal.check)
                result.append((a,b,ta,tb))
        return result
