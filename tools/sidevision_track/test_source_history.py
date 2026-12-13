"""Batched source delivery must retain exact camera/model pairs under load."""
import asyncio
from collections import deque
import importlib.util
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

from openpilot.cereal import log
from openpilot.common.sidevision_sources import SOURCE_SERVICES, SourceReader
from test_track import BASE, CONFIG, add_sources, raw_packet, source_path
from test_track import setup as setup


def api():
  path = Path(__file__).resolve().parents[2] / 'openpilot/selfdrive/carrot/server/features/sidevision_track.py'
  spec = importlib.util.spec_from_file_location('source_history_api', path)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


class Messages:
  def __init__(self):
    self.queues = {name: deque() for name in SOURCE_SERVICES}
    self.options = []
    self.closed = []

  def sub_sock(self, service, *, conflate):
    self.options.append((service, conflate))
    return SimpleNamespace(name=service, close=lambda: self.closed.append(service))

  def recv_one_or_none(self, socket):
    queue = self.queues[socket.name]
    return queue.popleft() if queue else None

  def frame(self, fid, stamp):
    for service, mono in [('roadCameraState', stamp+1_000_000), ('modelV2', stamp+40_000_000)]:
      event = log.Event.new_message(logMonoTime=mono, valid=True)
      value = event.init(service)
      value.frameId, value.timestampEof = fid, stamp
      if service == 'modelV2':
        value.position = source_path()
      else:
        value.sensor = 'ox03c10'
      self.queues[service].append(event)


def test_burst_preserves_every_original_pair_and_timestamp(setup, monkeypatch):
  ingress, _, _ = setup
  feature = api()
  messages = Messages()
  ingress.source_reader = SourceReader(messages)
  now = BASE + 180_000_000
  monkeypatch.setattr(feature, 'clock_ns', lambda: now)
  add_sources(ingress.cache, 0, BASE)
  for fid in range(1, 4):
    messages.frame(fid, BASE + (fid-1)*50_000_000)
  feature.poll_sources(ingress)
  assert all(not conflate for _, conflate in messages.options)
  for fid in range(1, 4):
    stamp = BASE + (fid-1)*50_000_000
    result = ingress.accept(raw_packet(fid, stamp), CONFIG['token'], now)
    assert result['timestamp_ns'] == stamp
  # Retaining a source never makes an expired input valid.
  with pytest.raises(ValueError, match='stale_or_future_source'):
    ingress.accept(raw_packet(3, BASE+100_000_000), CONFIG['token'], BASE+301_000_000)


def test_reader_bounds_each_drain_and_discards_old_publications():
  messages = Messages()
  reader = SourceReader(messages)
  for fid in range(150):
    messages.frame(fid, BASE)
  first = list(reader.drain(BASE+180_000_000))
  assert len(first) == 2*reader.MAX_BATCH
  assert len(messages.queues['modelV2']) == 150-reader.MAX_BATCH
  assert not list(reader.drain(BASE+3_000_000_000))
  # The producer may publish after the collector samples its clock. Those
  # fresh publications must survive, even though this batch began earlier.
  assert len(list(reader.drain(BASE-1))) == 2*(150-2*reader.MAX_BATCH)
  reader.close()
  assert set(messages.closed) == set(SOURCE_SERVICES)
  reader.close()
  assert len(messages.closed) == len(SOURCE_SERVICES)


def test_reader_releases_native_subscriptions_without_close_on_repeated_route_changes():
  class SubSocket:
    pass

  messages = SimpleNamespace(sub_sock=lambda _name, **_kwargs: SubSocket())
  for _ in range(3):
    reader = SourceReader(messages)
    refs = [weakref.ref(s) for s in reader.sockets.values()]
    reader.close()
    reader.close()
    assert not reader.sockets and all(ref() is None for ref in refs)


def test_newly_published_exact_model_is_drained_before_ingress(setup, monkeypatch):
  ingress, _, _ = setup
  feature = api()
  messages = Messages()
  ingress.source_reader = SourceReader(messages)
  now = [BASE+100_000_000]
  monkeypatch.setattr(feature, 'clock_ns', lambda: now[0])
  add_sources(ingress.cache, 1, BASE)
  ingress.cache.models.pop(1)
  calls = []

  async def publish(_seconds):
    calls.append(True)
    now[0] += 3_000_000
    messages.frame(1, BASE)

  monkeypatch.setattr(feature.asyncio, 'sleep', publish)
  packet = raw_packet(1, BASE)
  asyncio.run(feature.refresh_sources(ingress, packet))
  assert len(calls) == 1
  assert ingress.accept(packet, CONFIG['token'], now[0])['timestamp_ns'] == BASE


@pytest.mark.parametrize('age_ms,advanced,expected_waits', [(190, False, 4), (100, True, 0), (250, False, 0)])
def test_missing_exact_model_cannot_wait_past_lease_or_use_a_newer_frame(setup, monkeypatch, age_ms, advanced, expected_waits):
  ingress, _, _ = setup
  feature = api()
  ingress.source_reader = SourceReader(Messages())
  now = [BASE+age_ms*1_000_000]
  monkeypatch.setattr(feature, 'clock_ns', lambda: now[0])
  add_sources(ingress.cache, 1, BASE)
  ingress.cache.models.pop(1)
  if advanced:
    add_sources(ingress.cache, 2, BASE+50_000_000)
  waits = []

  async def tick(_seconds):
    waits.append(True)
    now[0] += 3_000_000

  monkeypatch.setattr(feature.asyncio, 'sleep', tick)
  packet = raw_packet(1, BASE)
  asyncio.run(feature.refresh_sources(ingress, packet))
  assert len(waits) == expected_waits
  with pytest.raises(ValueError, match='source_frame_unavailable'):
    ingress.accept(packet, CONFIG['token'], now[0])
  assert not (ingress.runtime/'observation.json').exists()
  assert ingress.last_delivery['source_cache']['camera_present']
  assert not ingress.last_delivery['source_cache']['model_present']
  assert ingress.last_delivery['source_cache']['latest_model_frame_id'] == (2 if advanced else None)
