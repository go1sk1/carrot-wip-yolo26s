from collections import defaultdict, deque
from contextlib import contextmanager
from time import perf_counter_ns

import numpy as np


class Profiler:
    def __init__(self, window=1000):
        self.samples = defaultdict(lambda: deque(maxlen=window))

    @contextmanager
    def stage(self, name):
        start = perf_counter_ns()
        try:
            yield
        finally:
            self.samples[name].append((perf_counter_ns() - start) / 1e6)

    def report(self):
        return {name: {"samples": len(values), "p50_ms": float(np.percentile(values, 50)),
                       "p95_ms": float(np.percentile(values, 95)), "max_ms": float(max(values))}
                for name, values in self.samples.items() if values}

