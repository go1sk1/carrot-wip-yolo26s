"""Job-local desktop acceleration policy for recorded turns only."""
from contextvars import ContextVar
from functools import wraps
import os
from statistics import median
from time import perf_counter
import numpy as np

_current = ContextVar('turn_compute', default=None)


def current():
    return _current.get()


def session(function):
    """A background import and a foreground session must never share device buffers."""
    @wraps(function)
    def run(*args, **kwargs):
        if current() is not None:
            return function(*args, **kwargs)
        token = _current.set(Job())
        try:
            return function(*args, **kwargs)
        finally:
            _current.reset(token)
    return run


class DeviceFailure(Exception):
    """Only accelerator failures are eligible for a fresh fit on the CPU."""


def faster(cpu, gpu):
    return gpu < .9*cpu


class Job:
    def __init__(self):
        self.allow = os.environ.get('K5_TURN_DEVICE','auto').lower() == 'auto'
        self.video = None if self.allow else False
        self.engine = None
        self.enabled = None if self.allow else False
        self.events = dict(video_gpu=0,video_cpu=0,cnn_gpu=0,cnn_cpu=0)
        self.start = perf_counter()

    def report(self):
        e = self.events.copy()
        e['device_mode'] = 'auto' if self.allow else 'cpu'
        e['elapsed_s'] = round(perf_counter()-self.start,3)
        name = 'GPU + CPU' if e['cnn_gpu'] else 'CPU'
        video = '영상 GPU' if e['video_gpu'] else ('영상 CPU' if e['video_cpu'] else '학습자료 재사용')
        e['label'] = f'회전 학습 {name} · {video}'
        return e

    def decode(self, read, selected, stop):
        # Materialize only the requested, downsampled turn. A failed GPU call
        # must never leak a partial prefix into a subsequent software decode.
        def fetch(accelerated):
            start = perf_counter()
            rows = list(read(accelerated))
            if [i for i,_ in rows] != sorted(selected):
                raise ValueError('광각 표본 번호 누락')
            return rows,perf_counter()-start

        if self.video is not False and len(selected) >= 8:
            cpu = None
            if self.video is None:
                cpu,tc = fetch(False)
            try:
                frames,tg = fetch(True)
                if cpu is not None:
                    if not all(np.array_equal(a,b) for (_,a),(_,b) in zip(cpu,frames)):
                        raise ValueError('디코딩 결과 불일치')
                    self.video = faster(tc,tg)
                    self.events['video_test_ms'] = [round(1000*t,2) for t in (tc,tg)]
                if self.video:
                    self.events['video_gpu'] += 1
                    return frames
            except stop:
                raise
            except Exception as exc:
                self.video = False
                self.events['video_fallback'] = type(exc).__name__
            if cpu is not None:
                self.events['video_cpu'] += 1
                return cpu
        self.events['video_cpu'] += 1
        return read(False)

    def disable(self, reason):
        self.events['cnn_fallback'] = reason
        self.engine = None
        self.enabled = False

    def prepare(self, images, stats, net, reference):
        if self.enabled is False or len(images) < 64:
            return
        try:
            if self.engine is None:
                from gpu_conv import Convolutions
                self.engine = Convolutions()
                self.events['gpu'] = self.engine.name
            gpu = self.engine
            data = gpu.dataset(images,stats)
            if self.enabled is None:
                # Test the same mirrored/non-mirrored training inputs and adjoint
                # before any update. Include command and read-back costs.
                n = len(images)
                order = np.r_[np.arange(64),n+np.arange(64)]
                delta = np.random.default_rng(91).normal(0,.01,(128*72,4)).astype(np.float32)
                def device():
                    return gpu.forward(data,order,net),gpu.backward(data,delta)
                def host():
                    return reference(order,delta)
                a,da = host()
                b,db = device()
                if (not np.allclose(a,b,atol=1.e-5,rtol=1.e-5)
                        or any(not np.allclose(da[k],db[k],atol=5.e-5,rtol=1.e-4) for k in da)):
                    self.disable('numeric_check')
                    return
                def measure(call):
                    t = perf_counter()
                    call()
                    return (perf_counter()-t)*1000
                pairs = [(measure(host),measure(device)) for _ in range(3)]
                cpu_ms,gpu_ms = map(median,zip(*pairs))
                self.events['cnn_test_ms'] = [round(t,3) for t in (cpu_ms,gpu_ms)]
                if not faster(cpu_ms,gpu_ms):
                    self.disable('cpu_faster')
                    return
                self.enabled = True
            return gpu,data
        except Exception as exc:
            self.disable(type(exc).__name__)
            return None


def compute(call,*args):
    try:
        result = call(*args)
        arrays = result.values() if isinstance(result,dict) else (result,)
        if not all(np.isfinite(x).all() for x in arrays):
            raise ArithmeticError('nonfinite')
        return result
    except Exception as exc:
        raise DeviceFailure(type(exc).__name__) from exc
