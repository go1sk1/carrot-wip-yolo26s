"""Private-USB observation mailbox, independent of the web framework."""
from contextlib import suppress
import hmac
from pathlib import Path

from .geometry import Geometry, Masks
from .runtime import CONFIG, RUNTIME, SCHEMA, SourceCache, armed, atomic_json, config_id, configuration, read_json


class Ingress:
  def __init__(self, config_path=CONFIG, runtime=RUNTIME, boot_id=None):
    self.config_path, self.runtime = Path(config_path), Path(runtime)
    self.boot_id = boot_id or Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    self.cache, self.last, self.reason = SourceCache(), None, 'session_not_armed'
    self.last_delivery = None

  def record_delivery(self, packet, now_ns, accepted):
    packet = packet if isinstance(packet, dict) else {}
    stamp, fid = packet.get('source_timestamp_eof_ns'), packet.get('source_frame_id')
    self.last_delivery = {'accepted': accepted, 'reason': self.reason, 'received_ns': now_ns,
      'source_frame_id': fid if type(fid) is int and 0 <= fid < 2**32 else None,
      'source_age_ms': (now_ns-stamp)/1e6 if type(stamp) is int and 0 < stamp < 2**64 else None,
      'freshness_limit_ms': 200}
    return self.last_delivery

  def session(self, now_ns):
    config = configuration(self.config_path)
    arm = read_json(self.runtime/'arm.json', 4096)
    if not armed(config, arm, now_ns, self.boot_id):
      raise ValueError('session_not_armed')
    return config, arm

  def invalidate(self, reason):
    self.reason = reason
    with suppress(FileNotFoundError):
      (self.runtime/'observation.json').unlink()

  def accept(self, packet, token, now_ns):
    config, arm = self.session(now_ns)
    if not isinstance(token, str) or not token.isascii() or not hmac.compare_digest(token, config['token']):
      raise PermissionError('invalid_pairing_key')
    try:
      if (not isinstance(packet, dict) or packet.get('schema') != SCHEMA or packet.get('simulation') is not False
          or packet.get('perception_sha256') != config['perception_sha256']
          or not isinstance(packet.get('session'), str) or not 1 <= len(packet['session']) <= 64):
        raise ValueError('invalid_observation_identity')
      bound = self.cache.bind(packet, now_ns)
      geometry = Geometry(bound['calibration'], packet['width'], packet['height'])
      Masks(packet['masks'])
      detections = packet['detections']
      if not isinstance(detections, list) or len(detections) > 100:
        raise ValueError('invalid_detections')
      # Validate all numeric/box/track fields before making a new mailbox visible.
      from openpilot.selfdrive.modeld.sidevision_track.policy import TrackPolicy
      checker = TrackPolicy()
      checked = {**packet, **bound}
      checker.observe_objects(checked, geometry, Masks(packet['masks']), {'speed': 1., 'curvature': 0.})
      key = (arm['epoch'], packet['session'])
      fid, stamp = packet['source_frame_id'], bound['timestamp_ns']
      if self.last and self.last[0] == key and (fid <= self.last[1] or stamp <= self.last[2]):
        raise ValueError('duplicate_or_reordered_observation')
      result = {k: packet[k] for k in ('schema', 'simulation', 'session', 'source_frame_id', 'width', 'height', 'masks', 'detections')}
      result.update(bound, received_ns=now_ns, epoch=arm['epoch'], config_id=config_id(config))
      # Never expose a partial JSON record to the real-time consumer.
      atomic_json(self.runtime/'observation.json', result)
      self.last, self.reason = (key, fid, stamp), 'receiving'
      self.record_delivery(packet, now_ns, True)
      return result
    except (KeyError, ValueError, TypeError, IndexError, OverflowError) as exc:
      self.invalidate(str(exc)[:100])
      self.record_delivery(packet, now_ns, False)
      raise ValueError(self.reason) from exc
