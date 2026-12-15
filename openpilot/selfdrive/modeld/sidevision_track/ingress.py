"""Private-USB observation mailbox, independent of the web framework."""
from contextlib import suppress
import hmac
import os
import secrets
import time
from pathlib import Path
from threading import RLock

from .geometry import Geometry, Masks
from .mailbox_io import mailbox_files
from .runtime import CONFIG, MAX_AGE_NS, RUNTIME, SCHEMA, SourceCache, armed, atomic_json, configuration, read_json


class Ingress:
  def __init__(self, config_path=CONFIG, runtime=RUNTIME, boot_id=None):
    self.config_path, self.runtime = Path(config_path), Path(runtime)
    self.boot_id = boot_id or Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    self.cache, self.last, self.reason = SourceCache(), None, 'session_not_armed'
    self.last_delivery = None
    self.timing_epoch, self.timing = None, {}
    # Session changes on the UI thread and final mailbox publication must
    # never interleave. No network or source wait is allowed under this lock.
    self.mailbox_lock = RLock()
    self.files = None

  def record_delivery(self, packet, now_ns, accepted):
    packet = packet if isinstance(packet, dict) else {}
    stamp, fid = packet.get('source_timestamp_eof_ns'), packet.get('source_frame_id')
    self.last_delivery = self._receipt(stamp, fid, now_ns, accepted, self.reason)
    return self.last_delivery

  def _receipt(self, stamp, fid, now_ns, accepted, reason):
    return {'accepted': accepted, 'reason': reason, 'received_ns': now_ns,
      'source_frame_id': fid if type(fid) is int and 0 <= fid < 2**32 else None,
      'source_age_ms': (now_ns-stamp)/1e6 if type(stamp) is int and 0 < stamp < 2**64 else None,
      'freshness_limit_ms': MAX_AGE_NS//1_000_000, 'source_cache': self.cache.availability(fid)}

  def session(self, now_ns):
    if self.files is not None and self.files is not os:
      config, arm = self.files.session(self.config_path)
    else:
      config = configuration(self.config_path)
      arm = read_json(self.runtime/'arm.json', 4096)
    if not armed(config, arm, now_ns, self.boot_id):
      raise ValueError('session_not_armed')
    if self.files is None:
      self.files = mailbox_files(self.runtime)
    return config, arm

  def invalidate(self, reason):
    with self.mailbox_lock:
      self.reason = reason
      for name in ('commit.json', 'observation.json'):
        with suppress(FileNotFoundError):
          (self.runtime/name).unlink()

  def delivery_timing(self, epoch):
    with self.mailbox_lock:
      return dict(self.timing) if epoch == self.timing_epoch else {}

  def accept(self, packet, token, now_ns, *, expected_epoch=None, clock=None, expiry=None):
    with self.mailbox_lock:
      return self._accept(packet, token, now_ns, expected_epoch, clock, expiry)

  def _accept(self, packet, token, now_ns, expected_epoch, clock, expiry):
    cpu_start = time.thread_time_ns()
    config, arm = self.session(now_ns)
    if not isinstance(token, str) or not token.isascii() or not hmac.compare_digest(token, config['token']):
      raise PermissionError('invalid_pairing_key')
    if expected_epoch is not None and arm['epoch'] != expected_epoch:
      raise PermissionError('session_changed')
    try:
      if (not isinstance(packet, dict) or packet.get('schema') != SCHEMA or packet.get('simulation') is not False
          or packet.get('perception_sha256') != config['perception_sha256']
          or not isinstance(packet.get('session'), str) or not 1 <= len(packet['session']) <= 64):
        raise ValueError('invalid_observation_identity')
      bound = self.cache.bind(packet, now_ns)
      geometry = Geometry(bound['calibration'], packet['width'], packet['height'])
      from openpilot.selfdrive.modeld.sidevision_track.native_road import SOURCE
      if 'road_engine' not in config['perception_sha256']:
        if packet.get('road_source') != SOURCE or packet.get('masks') is not None or 'boundaries' in packet:
          raise ValueError('invalid_road_source')
        # Only the exact local model bound to this frame may provide boundaries.
        model = self.cache.models[packet['source_frame_id']]['value']
        bound.update(road_source=SOURCE, boundaries=model.get('boundaries', {}))
      else:
        if 'road_source' in packet:
          raise ValueError('invalid_road_source')
        Masks(packet['masks'])
      # Validate all numeric/box/track fields before making a new mailbox visible.
      from openpilot.selfdrive.modeld.sidevision_track.policy import validate_detections
      validate_detections(packet['detections'], geometry)
      key = (arm['epoch'], packet['session'])
      fid, stamp = packet['source_frame_id'], bound['timestamp_ns']
      if self.last and self.last[0] == key and (fid <= self.last[1] or stamp <= self.last[2]):
        raise ValueError('duplicate_or_reordered_observation')
      result = {k: packet[k] for k in ('schema', 'simulation', 'session', 'source_frame_id', 'width', 'height', 'detections')}
      result['masks'] = packet.get('masks')
      result.update(bound, received_ns=now_ns, epoch=arm['epoch'], config_id=arm['config_id'])
      if arm['epoch'] != self.timing_epoch:
        self.timing_epoch = arm['epoch']
        self.timing = {'mailbox_io': 'standard' if self.files is os else 'tmpfs-v1',
                       'session_io': 'paired-v1' if getattr(self.files, 'session_io', None) is not None else 'python-v1',
                       'published': 0, 'less_than_50ms_left': 0, 'less_than_10ms_left': 0, 'expired_before_publish': 0,
                       'expired_at_publish': 0}

      # Binding, mask validation and serialization all spend the same camera
      # lease. Recheck after the complete write and before making it visible.
      phase = 'validation'
      validated = None

      def current(*, published=False):
        at = clock() if clock is not None else now_ns
        if arm['expires_ns'] is not None and at >= arm['expires_ns']:
          raise ValueError('session_not_armed')
        if not 0 <= at-stamp < MAX_AGE_NS:
          self.timing['expired_at_publish' if published else 'expired_before_publish'] += 1
          # Per-request only. Never attribute exception cleanup or the ACK
          # timestamp to validation, file staging or commit authorization.
          if expiry is not None and 0 <= now_ns-stamp < MAX_AGE_NS <= at-stamp:
            expiry.update(expired_phase=phase, expired_age_ms=(at-stamp)/1e6)
            # Only on an actual failed check. Wall time includes scheduling,
            # I/O and interpreter waits. No extra work before a live commit.
            self.timing['last_expired'] = {'frame_id': fid, 'phase': phase, 'elapsed_ms': round((at-now_ns)/1e6, 3),
                                           'thread_cpu_ms': round((time.thread_time_ns()-cpu_start)/1e6, 3)}
            # Split the failed attempt at the same boundary as a success.
            # Neither duration includes invalidation or claims publication.
            expiry['validation_ms'] = ((at if validated is None else validated)-now_ns)/1e6
            if validated is not None:
              expiry['stage_ms'] = (at-validated)/1e6
          raise ValueError('stale_or_future_source')
        return at

      # Stage a packet with no epoch. Even a legacy consumer cannot treat
      # these bytes as an armed observation before the final check.
      validated = current()
      phase = 'observation'
      candidate = dict(result, generation=secrets.token_hex(16))
      del candidate['epoch']
      digest = atomic_json(self.runtime/'observation.json', candidate, before_replace=current, seal=True, io=self.files)
      reason = 'receiving' if bound['path_ready'] else 'source_path_waiting'
      receipt = self._receipt(stamp, fid, now_ns, True, reason)
      receipt['source_path'] = dict(bound['source_path'])
      receipt['validation_ms'] = (validated-now_ns)/1e6

      phase = 'commit'
      def authorize():
        # Recheck the boot-bound arm after both writes. The marker rename is
        # the only commit point. A later scheduling or ACK delay cannot turn
        # an already committed result into a rejection.
        live_arm = read_json(self.runtime/'arm.json', 4096) if self.files is os else self.files.current_arm()
        if live_arm != arm:
          raise ValueError('session_not_armed')
        at = current(published=True)
        receipt['published_age_ms'] = (at-stamp)/1e6
        receipt['stage_ms'] = (at-validated)/1e6

      atomic_json(self.runtime/'commit.json', {'epoch': arm['epoch'], 'sha256': digest}, before_replace=authorize, io=self.files)
      age_ms = receipt['published_age_ms']
      self.timing['published'] += 1
      self.timing['less_than_50ms_left'] += int(age_ms > 150)
      self.timing['less_than_10ms_left'] += int(age_ms > 190)
      self.last = (key, fid, stamp)
      self.reason, self.last_delivery = reason, receipt
      return result
    except OSError:
      self.invalidate('observation_unavailable')
      raise
    except (KeyError, ValueError, TypeError, IndexError, OverflowError) as exc:
      self.invalidate(str(exc)[:100])
      self.record_delivery(packet, now_ns, False)
      raise ValueError(self.reason) from exc
