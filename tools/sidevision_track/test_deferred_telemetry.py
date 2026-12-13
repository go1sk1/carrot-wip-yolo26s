"""CPU regressions for the two read-only diagnostics paths."""
import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

from test_track import setup as setup

from openpilot.cereal import log
from openpilot.selfdrive.modeld.sidevision_track.application import ApplicationCache


def feature(name):
  path = Path(__file__).resolve().parents[2] / 'openpilot/selfdrive/carrot/server/features' / (name + '.py')
  spec = importlib.util.spec_from_file_location(name, path)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def reader(service, **values):
  event = log.Event.new_message(valid=True)
  event.init(service).from_dict(values)
  with log.Event.from_bytes(event.to_bytes()) as msg:
    return getattr(msg, service)


def test_unused_control_ticks_are_never_serialized():
  cache = ApplicationCache()
  calls = []

  class Sample:
    def to_dict(self):
      calls.append(self)
      return {'formatVersion': 1, 'sampleMonoTime': 50, 'valid': True}

  old, latest = Sample(), Sample()
  for i in range(49):
    cache.add('lateral', i, True, old)
  cache.add('lateral', 51, True, latest)
  assert not calls
  result = cache.snapshot(52)
  assert result['lateral']['fresh'] and result['lateral']['sample']['sampleMonoTime'] == 50
  assert calls == [latest]
  assert not cache.snapshot(1_000_000_000)['lateral']['fresh']


def test_deferred_context_matches_full_context_and_never_uses_future_samples(monkeypatch):
  api = feature('sidevision_shadow')
  eager, lazy = api.ContextCache(), api.ContextCache()
  eager.epoch = lazy.epoch
  stamp = 2_000_000_000
  samples = [
    ('modelV2', stamp + 50_000_000, reader('modelV2', frameId=1, timestampEof=stamp, action={'desiredAcceleration': -.5})),
    ('roadCameraState', stamp, reader('roadCameraState', frameId=1, timestampEof=stamp)),
    ('liveCalibration', stamp-1, reader('liveCalibration', calStatus='calibrated', rpyCalib=[0., 0., 0.], height=[1.2])),
    ('carState', stamp-2, reader('carState', vEgo=5.)),
    ('controlsState', stamp + 20, reader('controlsState', sidevisionApplication={'sampleCount': 7})),
    ('controlsState', stamp + 200_000_000, reader('controlsState', sidevisionApplication={'sampleCount': 8})),
  ]
  for name, t, value in samples:
    eager.add(name, t, True, api.compact(name, value))
    lazy.capture(name, t, True, value)
  del value, samples
  calls = []
  compact = api.compact

  def record(service, value):
    calls.append(service)
    return compact(service, value)

  monkeypatch.setattr(api, 'compact', record)
  assert not lazy.snapshot(1, stamp + 700_000_001)['available']
  assert not lazy.snapshot(2, stamp + 100_000_000)['available']
  assert not calls
  result = lazy.snapshot(1, stamp + 100_000_000)
  assert result['available'] and result == eager.snapshot(1, stamp + 100_000_000)
  assert result['native_telemetry']['controlsState']['value']['sidevisionApplication']['sampleCount'] == 7
  assert calls == ['modelV2', 'carState', 'controlsState']
  later = lazy.snapshot(1, stamp + 101_000_000)
  assert later == eager.snapshot(1, stamp + 101_000_000)
  assert later['source_frame_age_ms'] == 101
  assert calls == ['modelV2', 'carState', 'controlsState']
  assert lazy.snapshot(1, stamp + 700_000_001)['reason'] == 'stale_or_future_frame'
  # A corrected sample with the very same timestamp must evict the old value.
  lazy.capture('controlsState', stamp + 20, False, reader('controlsState', sidevisionApplication={'sampleCount': 8}))
  revised = lazy.snapshot(1, stamp + 102_000_000)['native_telemetry']['controlsState']
  assert revised['value']['sidevisionApplication']['sampleCount'] == 8
  assert not revised['valid']
  assert calls[-1] == 'controlsState' and len(calls) == 4
  lazy.capture('modelV2', stamp + 50_000_000, True, reader('modelV2', frameId=1, timestampEof=stamp, action={'desiredAcceleration': 1.}))
  assert lazy.snapshot(1, stamp + 103_000_000)['state']['model']['action']['desiredAcceleration'] == 1.
  assert len(calls) == 5 and calls[-1] == 'modelV2'
  lazy.capture('modelV2', stamp+60_000_000, False, reader('modelV2', frameId=1, timestampEof=stamp))
  assert not lazy.snapshot(1, stamp + 100_000_000)['available']
  lazy.reset('next')
  assert not lazy.models and not lazy.resolved and not any(lazy.telemetry.values())


def test_status_has_current_camera_clock_and_original_session(setup, monkeypatch):
  api = feature('sidevision_track')
  ingress, _, arm = setup
  monkeypatch.setattr(api, 'clock_ns', lambda: arm['issued_ns'] + 100_000_000)
  status = asyncio.run(api.status_data(ingress, {'is_offroad': False, 'is_onroad': True}, 'route-a'))
  assert status['armed'] and status['session_id'] == arm['epoch']
  assert status['status_mono_ns'] == arm['issued_ns'] + 100_000_000


def test_shadow_context_avoids_recopying_finite_arrays_and_stays_strict(monkeypatch):
  api = feature('sidevision_shadow')
  original = api.json_safe
  calls = []

  def safe(value):
    calls.append(value)
    return original(value)

  monkeypatch.setattr(api, 'json_safe', safe)
  value = reader('modelV2', position={'x': [0.0, 0.125, 0.5]})
  model = api.compact('modelV2', value)
  aux = {'value': {'a': 0.5}}
  sample = {'available': True, 'state': {'model': model, 'car': {'vEgo': 10.}}, 'native_telemetry': {'controlsState': aux}}
  assert json.loads(api.encode_context(sample)) == sample
  assert not calls
  model['position']['x'] += [float('nan'), float('inf'), -float('inf')]
  aux['value']['a'] = float('nan')
  result = json.loads(api.encode_context(sample))
  assert result['state']['model']['position']['x'] == [0., .125, .5, None, None, None]
  assert result['native_telemetry']['controlsState']['value']['a'] is None and calls
  sample['state']['car']['vEgo'] = float('nan')
  with pytest.raises(ValueError):
    api.encode_context(sample)


def test_telemetry_only_reader_keeps_timestamps_and_diagnostics():
  from types import SimpleNamespace

  from openpilot.common.sidevision_sources import SOURCE_SERVICES, TelemetryReader

  api = feature('sidevision_track')
  updates = {}

  class Poller:
    def poll(self, timeout):
      assert timeout == 0
      return list(updates)

  def subscribe(service, *, poller, conflate):
    assert isinstance(poller, Poller) and conflate
    updates[service] = None
    return service

  messages = SimpleNamespace(Poller=Poller, sub_sock=subscribe, recv_one_or_none=lambda name: updates.pop(name))
  for service in SOURCE_SERVICES:
    with pytest.raises(ValueError):
      TelemetryReader(messages, ('carState', service))
  telemetry = TelemetryReader(messages, api.TELEMETRY)
  assert set(updates) == set(api.TELEMETRY)
  assert set(api.ADMISSION) == {'carState', 'carControl', 'selfdriveState'}
  assert not set(updates).intersection(api.ADMISSION)
  for i, service in enumerate(('controlsState', 'longitudinalPlan', 'livePose', 'cameraOdometry')):
    event = log.Event.new_message(logMonoTime=100+i, valid=i % 2 == 0)
    event.init(service)
    with log.Event.from_bytes(event.to_bytes()) as message:
      updates[service] = message
  app = ApplicationCache()
  api.collect_diagnostics(SimpleNamespace(application=app), telemetry)
  assert app.samples['lateral'][:2] == (100, True)
  assert app.samples['longitudinal'][:2] == (101, False)
  assert app.health['pose']['mono_ns'] == 102
  assert app.health['odometry']['mono_ns'] == 103
  assert not app.health['odometry']['valid']
  assert list(telemetry.drain()) == []
