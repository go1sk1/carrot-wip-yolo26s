"""Jetson-only CPU inference for the compact observer. No PC inference fallback."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
import platform
import numpy as np

from .features import FEATURE_COUNT, HORIZON, Reject, baseline
from .sample import sample

DIGEST = '75f41ee83376403eecdd1564f410f5a01f96ec144eb8f4be52cec2a67b8ba3d3'


def require_jetson():
  try:
    model = Path('/proc/device-tree/model').read_bytes().rstrip(b'\x00')
    compatible = Path('/proc/device-tree/compatible').read_bytes().split(b'\x00')
  except OSError as exc:
    raise RuntimeError('Jetson device tree unavailable') from exc
  if (platform.machine() != 'aarch64' or b'Jetson' not in model or
      not any(c.startswith(b'nvidia,tegra') for c in compatible)):
    raise RuntimeError('Only a Jetson may run the observer')
  return model.decode('ascii', 'replace')


class Observer:
  def __init__(self):
    self.device = require_jetson()
    data = Path(__file__).with_name('student.npz').read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
      raise ValueError('Unexpected model weights')
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
      self.weights = {k:f[k] for k in f.files}
    self.last_ns = self.last_frame = -1

  def predict(self, x):
    x = np.asarray(x, dtype=np.float32)
    if x.shape != (FEATURE_COUNT,) or not np.isfinite(x).all():
      raise Reject('invalid features')
    w = self.weights
    z = np.clip((x - w['mean']) / w['std'], -6., 6.)
    for i in range(3):
      z = z @ w[f'w{i}'] + w[f'b{i}']
      if i != 2:
        z = z / (1 + np.exp(-np.clip(z, -40, 40)))
    path = z[:12] * w['scale'] + baseline(x)
    prob = np.exp(z[12:] - z[12:].max())
    result = np.r_[path, prob / prob.sum()]
    if not np.isfinite(result).all():
      raise Reject('invalid prediction')
    return result

  def observe(self, frame, elapsed_ns):
    # The SSH request is locally timed. Source timestamps are compared only on their own clock.
    if not 0 <= elapsed_ns < 250_000_000 or frame.get('backend') != 'baseOnly':
      raise Reject('transport age or incompatible backend')
    t, seq = frame['now'], frame['frame']
    if not (type(t) is int and type(seq) is int and t > self.last_ns and seq > self.last_frame and
            0 <= t - frame['camera_ns'] < 200_000_000 and frame['valid'] is True):
      raise Reject('stale or invalid source')
    self.last_ns, self.last_frame = t, seq
    x = sample(t, frame['cs'], frame['imu'], frame['history'], frame['pos'], frame['session'], frame['points'])
    pred = self.predict(x)
    return {'observer_only':True, 'frame':seq, 't_s':HORIZON.tolist(), 'x_m':pred[:4].tolist(),
            'y_right_m':pred[4:8].tolist(), 'v_m_s':pred[8:12].tolist(), 'other_left_right':pred[12:].tolist()}
