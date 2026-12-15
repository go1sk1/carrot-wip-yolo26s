"""Keep optional observation off the GPU used by the driving model.

Separate CUDA processes compete even when the observer has a positive CPU
nice value. There is currently no validated cross-process GPU scheduler.
Unknown/stale ownership therefore cannot authorize an optional inference.
"""
import time


class GpuAdmission:
    TTL = 2.5

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.checked_at = None
        self.allowed = False
        self.reason = '주행모델의 GPU 사용 상태 확인 중입니다.'

    def update(self, model):
        self.checked_at = self.clock()
        self.allowed = False
        self.reason = '주행모델의 GPU 사용 상태를 확인할 수 없어 관측 추론을 보류합니다.'
        if not isinstance(model, dict) or model.get('ok') is not True:
            return
        link = model.get('jetlink')
        if not isinstance(link, dict) or link.get('fresh') is not True:
            return
        # Reserve the GPU through reconnect/loading as well as active inference;
        # a momentary loss of USB must not start a 700 ms CUDA cold start.
        if link.get('label') == 'jetSON' and link.get('state') not in ('absent', 'disconnected'):
            self.reason = '젯슨 주행모델을 우선하여 YOLO 관측 추론을 보류합니다.'
            return
        if link.get('active'):
            return
        # Only an explicit, fresh absence permits an independent GPU observer.
        if link.get('state') in ('absent', 'disconnected'):
            self.allowed = True
            self.reason = ''

    def can_run(self):
        return (self.allowed and self.checked_at is not None
                and 0 <= self.clock() - self.checked_at <= self.TTL)

    def blocked_reason(self):
        if self.checked_at is None or self.clock() - self.checked_at > self.TTL:
            return '주행모델 상태가 갱신되지 않아 관측 추론을 보류합니다.'
        return self.reason
