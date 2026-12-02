"""Explicit desktop simulation hook. Never active on comma hardware."""
import json
import os
from pathlib import Path
import time

from openpilot.selfdrive.modeld.sidevision_adapter import adapt
from openpilot.selfdrive.controls.lib.drive_helpers import get_accel_from_plan, get_curvature_from_plan


class ReplayHook:
  def __init__(self, directory):
    self.directory = Path(directory)
    manifest = json.loads((self.directory / 'manifest.json').read_text())
    if manifest['mode'] != 'offline-control-replay':
      raise ValueError('Not a Sidevision desktop replay')
    self.fingerprint = manifest['perception_fingerprint']
    self.last_frame = -1
    self.status = {'vehicle_control_enabled': False, 'replay_applied': False}

  @classmethod
  def optional(cls, simulation):
    directory = os.environ.get('SIDEVISION_REPLAY_DIR')
    if not simulation or not directory:
      return None
    from openpilot.system.hardware import TICI
    if TICI:
      return None
    return cls(directory)

  def apply(self, output, frame_id, timestamp_ns, v_ego, lat_action_t, long_action_t, stopping_speed):
    try:
      if frame_id <= self.last_frame:
        self.status = {'vehicle_control_enabled': False, 'replay_applied': False, 'reason': 'nonmonotonic_frame'}
        return output
      self.last_frame = frame_id
      path = self.directory / (str(int(frame_id)) + '.json')
      if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
        packet = None
      else:
        packet = json.loads(path.read_text())
      changed, self.status = adapt(output, packet, simulation=True,
        frame_id=frame_id, timestamp_ns=timestamp_ns, now_ns=time.monotonic_ns(),
        fingerprint=self.fingerprint, v_ego=v_ego, lat_action_t=lat_action_t,
        long_action_t=long_action_t, stopping_speed=stopping_speed,
        get_accel=get_accel_from_plan, get_curvature=get_curvature_from_plan)
      return changed
    except (OSError, ValueError, TypeError, KeyError):
      self.status = {'vehicle_control_enabled': False, 'replay_applied': False, 'reason': 'candidate_read_failed'}
      return output
