"""Real-time paths must keep file, image and alert semantics under load."""
import base64
import json
import math
import os
import random
from types import SimpleNamespace

import pytest

from openpilot.cereal import log
from openpilot.selfdrive.modeld.sidevision_track.application import ApplicationCache
from openpilot.selfdrive.modeld.sidevision_track.geometry import Masks
from openpilot.selfdrive.modeld.sidevision_track.runtime import atomic_json, read_json


def test_recovered_soft_disable_prompt_survives_status_poll_without_claiming_disengagement():
  cache = ApplicationCache()
  state = log.SelfdriveState.new_message(enabled=True, active=True, state='enabled')
  cache.observe_selfdrive(100, True, state)
  state.alertType = 'locationdTemporaryError/softDisable'
  state.alertStatus = 'userPrompt'
  for t in (110, 120, 130):
    cache.observe_selfdrive(t, True, state)
  state.alertStatus = 'normal'
  state.alertType = ''
  cache.observe_selfdrive(140, True, state)
  status = cache.health_snapshot(150)
  assert status['selfdrive']['active'] and not status['selfdrive']['alert_type']
  row, = status['recent_handoffs']
  assert row['alert_type'] == 'locationdTemporaryError/softDisable' and row['mono_ns'] == 110
  assert row['enabled'] and not (row['critical'] or row['soft_disabling'] or row['disabled'])


def test_no_duplicate_handoff_when_soft_disable_prompt_lingers_after_recovery():
  cache = ApplicationCache()
  state = log.SelfdriveState.new_message(enabled=True, state='softDisabling', alertStatus='userPrompt',
                                         alertType='locationdTemporaryError/softDisable')
  cache.observe_selfdrive(100, True, state)
  state.state = 'enabled'
  cache.observe_selfdrive(120, True, state)
  state.alertType = 'laneChange/warning'
  cache.observe_selfdrive(130, True, state)
  row, = cache.health_snapshot(150)['recent_handoffs']
  assert row['soft_disabling'] and not row['disabled']


@pytest.mark.parametrize('width', [80, 81, 157, 320])
def test_packed_horizontal_neighbors_never_wrap_or_miss_a_byte_boundary(width):
  height = 49
  rng = random.Random(width)
  layers = {k: rng.randbytes((width * height + 7) // 8) for k in ('road', 'lane')}
  masks = Masks(dict(width=width, height=height, **{k: base64.b64encode(v) for k, v in layers.items()}))
  geometry = SimpleNamespace(width=width * 2, height=height * 2)
  for name, bits in layers.items():
    for row in range(height):
      line = [bool(bits[i // 8] & (1 << (i % 8))) for i in range(row * width, (row + 1) * width)]
      for x in range(width):
        expected = any(line[max(x - 1, 0):x + 2])
        assert masks.at(name, x * 2 + .5, row * 2 + .5, geometry) is expected
        assert masks.at(name, x * 2, row * 2, geometry) is expected
    for bad in (-1., math.inf, -math.inf, math.nan, False, None, '0'):
      assert not masks.at(name, bad, 0., geometry) and not masks.at(name, 0., bad, geometry)
    assert not masks.at(name, geometry.width, 0., geometry) and not masks.at(name, 0., geometry.height, geometry)


def test_snapshot_limits_replacement_and_symlink_refusal(tmp_path):
  path = tmp_path / 'mailbox' / 'observation.json'
  atomic_json(path, {'a': 1})
  assert read_json(path, 7) == {'a': 1}
  with pytest.raises(ValueError, match='oversized_file'):
    read_json(path, 6)
  atomic_json(path, {'a': 2})
  assert read_json(path) == {'a': 2}
  link = tmp_path / 'link'
  link.symlink_to(path)
  with pytest.raises(ValueError, match='symlink_refused'):
    read_json(link)
  path.unlink()
  with pytest.raises(FileNotFoundError):
    read_json(path)


@pytest.mark.skipif(not hasattr(os, 'O_NOFOLLOW'), reason='Linux mailbox')
def test_partial_snapshot_cannot_authorize_valid_prefix(tmp_path, monkeypatch):
  path = tmp_path / 'arm.json'
  path.write_bytes(b'{"enabled":true} trailing junk')
  monkeypatch.setattr(os, 'read', lambda fd, size: b'{"enabled":true}')
  with pytest.raises(ValueError):
    read_json(path)


@pytest.mark.skipif(not hasattr(os, 'O_NOFOLLOW'), reason='Linux mailbox')
def test_failed_write_cannot_publish_partial_or_touch_unrelated_file(tmp_path, monkeypatch):
  path, pending, other = (tmp_path / name for name in ('observation.json', 'observation.pending', 'other'))
  path.write_bytes(b'{}')
  other.write_bytes(b'keep')
  pending.symlink_to(other)
  with pytest.raises(OSError):
    atomic_json(path, {'n': 1}, before_replace=lambda: None)
  assert other.read_bytes() == b'keep' and read_json(path) == {}
  pending.unlink(missing_ok=True)
  monkeypatch.setattr(os, 'write', lambda fd, data: len(data) - 1)
  with pytest.raises(OSError):
    atomic_json(path, {'n': 1}, before_replace=lambda: None)
  assert not pending.exists() and json.loads(path.read_bytes()) == {}


@pytest.mark.parametrize('invalid', [None, 77, 'a' * 63, 'a' * 65, 'A' * 64, 'a' * 63 + '\n', '0' * 64 + '\n', '１' * 64])
def test_session_and_model_hashes_still_require_64_lowercase_hex_characters(invalid):
  from openpilot.selfdrive.modeld.sidevision_track.runtime import validate_configuration
  from test_track import CONFIG
  with pytest.raises(ValueError, match='invalid_pairing_key'):
    validate_configuration(dict(CONFIG, token=invalid))
  for key in CONFIG['perception_sha256']:
    hashes = dict(CONFIG['perception_sha256'], **{key: invalid})
    with pytest.raises(ValueError, match='invalid_perception_identity'):
      validate_configuration(dict(CONFIG, perception_sha256=hashes))
