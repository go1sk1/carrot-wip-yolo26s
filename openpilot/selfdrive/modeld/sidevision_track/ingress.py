"""Private-USB observation mailbox, independent of the web framework."""
from contextlib import suppress
import hmac
from pathlib import Path
from threading import RLock

from .geometry import Geometry, Masks
from .runtime import CONFIG, MAX_AGE_NS, RUNTIME, SCHEMA, SourceCache, armed, atomic_json, config_id, configuration, read_json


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

  def record_delivery(self, packet, now_ns, accepted):
    packet = packet if isinstance(packet, dict) else {}
    stamp, fid = packet.get('source_timestamp_eof_ns'), packet.get('source_frame_id')
    self.last_delivery = {'accepted': accepted, 'reason': self.reason, 'received_ns': now_ns,
      'source_frame_id': fid if type(fid) is int and 0 <= fid < 2**32 else None,
      'source_age_ms': (now_ns-stamp)/1e6 if type(stamp) is int and 0 < stamp < 2**64 else None,
      'freshness_limit_ms': MAX_AGE_NS//1_000_000, 'source_cache': self.cache.availability(fid)}
    return self.last_delivery

  def session(self, now_ns):
    config = configuration(self.config_path)
    arm = read_json(self.runtime/'arm.json', 4096)
    if not armed(config, arm, now_ns, self.boot_id):
      raise ValueError('session_not_armed')
    return config, arm

  def invalidate(self, reason):
    with self.mailbox_lock:
      self.reason = reason
      with suppress(FileNotFoundError):
        (self.runtime/'observation.json').unlink()

  def delivery_timing(self, epoch):
    with self.mailbox_lock:
      return dict(self.timing) if epoch == self.timing_epoch else {}

  def accept(self, packet, token, now_ns, *, expected_epoch=None, clock=None):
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
      Masks(packet['masks'])
      # Validate all numeric/box/track fields before making a new mailbox visible.
      from openpilot.selfdrive.modeld.sidevision_track.policy import validate_detections
      validate_detections(packet['detections'], geometry)
      key = (arm['epoch'], packet['session'])
      fid, stamp = packet['source_frame_id'], bound['timestamp_ns']
      if self.last and self.last[0] == key and (fid <= self.last[1] or stamp <= self.last[2]):
        raise ValueError('duplicate_or_reordered_observation')
      result = {k: packet[k] for k in ('schema', 'simulation', 'session', 'source_frame_id', 'width', 'height', 'masks', 'detections')}
      result.update(bound, received_ns=now_ns, epoch=arm['epoch'], config_id=config_id(config))
      if arm['epoch'] != self.timing_epoch:
        self.timing_epoch = arm['epoch']
        self.timing = {'published': 0, 'less_than_50ms_left': 0, 'less_than_10ms_left': 0, 'expired_before_publish': 0,
                       'expired_at_publish': 0}

      # Binding, mask validation and serialization all spend the same camera
      # lease. Recheck after the complete write and before making it visible.
      def current(*, published=False):
        at = clock() if clock is not None else now_ns
        if arm['expires_ns'] is not None and at >= arm['expires_ns']:
          raise ValueError('session_not_armed')
        if not 0 <= at-stamp < MAX_AGE_NS:
          self.timing['expired_at_publish' if published else 'expired_before_publish'] += 1
          raise ValueError('stale_or_future_source')
        return at

      current()
      atomic_json(self.runtime/'observation.json', result, before_replace=current)
      # The OS can also deschedule us inside rename. Never ACK a late
      # result. modeld checks timestamp_ns independently on every read.
      age = current(published=True)-stamp
      self.timing['published'] += 1
      self.timing['less_than_50ms_left'] += int(MAX_AGE_NS-age < 50_000_000)
      self.timing['less_than_10ms_left'] += int(MAX_AGE_NS-age < 10_000_000)
      self.last = (key, fid, stamp)
      self.reason = 'receiving' if bound['path_ready'] else 'source_path_waiting'
      self.record_delivery(packet, now_ns, True)
      self.last_delivery['published_age_ms'] = age/1e6
      self.last_delivery['source_path'] = dict(bound['source_path'])
      return result
    except (KeyError, ValueError, TypeError, IndexError, OverflowError) as exc:
      self.invalidate(str(exc)[:100])
      self.record_delivery(packet, now_ns, False)
      raise ValueError(self.reason) from exc
