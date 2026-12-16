"""Replicate independent V2 sockets at the real publisher boundary."""
from itertools import permutations
from types import SimpleNamespace

import pytest

from openpilot.selfdrive.carrot import carrot_navi_cereal as wire
from openpilot.selfdrive.carrot.carrot_navi_control import parse_carrot_navi_control
from openpilot.selfdrive.navigation.source import RouteSource

STREAMS = ('navigation_status', 'guidance_current', 'guidance_next', 'route')


def snapshot(updated, package='com.nhn.android.nmap', absent_next=False):
  values = {
    'route': {'polyline': [{'lat': 37 + i * .00001, 'lon': 127.0} for i in range(248)],
              'polyline_offset': 0, 'polyline_index': 1, 'polyline_total': 248},
    'guidance_current': {'turn_type': 12, 'distance_m': 70},
    'guidance_next': None if absent_next else {'turn_type': 13, 'distance_m': 200},
    'navigation_status': {'guidance_active': True, 'off_route': False, 'route_present': True, 'source_package': package},
  }
  items = {k: {'sequence': 2 if k in updated else 1, 'source_timestamp_ms': 2000 if k in updated else 1000,
               'received_mono_ns': 2_000_000_000 if k in updated else 1_000_000_000, 'present': v is not None, 'value': v}
           for k, v in values.items()}
  return {'generation': 100 + len(updated), 'session_id': 'same', 'connected': True, 'items': items}


class Playback:
  def __init__(self, snapshots):
    self.current, *self.pending = snapshots
    self.now = 2.0
    self.waits = []
    self.sent = []
    self.published = 0

  def cereal_snapshot(self):
    return self.current

  def wait_for_state_change(self, timeout):
    self.waits.append(timeout)
    if self.pending:
      self.now += min(.005, timeout)
      self.current = self.pending.pop(0)
      return True
    self.now += timeout
    return False

  def record_cereal_publish(self):
    self.published += 1

  def send(self, name, message):
    assert name == 'carrotNavi'
    self.sent.append(message.carrotNavi)

  def publish(self, monkeypatch):
    monkeypatch.setattr(wire, 'time', SimpleNamespace(monotonic=lambda: self.now, monotonic_ns=lambda: round(self.now * 1e9)))
    fake = SimpleNamespace(PubMaster=lambda _: self, new_message=lambda *a, **kw: SimpleNamespace())
    publisher = wire.CarrotNaviCerealPublisher(self, fake, params=object())
    publisher.publish_once()
    assert self.published == 1
    return parse_carrot_navi_control(self.sent[0])


@pytest.mark.parametrize('package', ['com.nhn.android.nmap', 'com.skt.tmap.ku'])
@pytest.mark.parametrize('absent_next', [False, True])
def test_arrival_orders(monkeypatch, package, absent_next):
  for order in permutations(STREAMS):
    rx = Playback([snapshot(order[:i], package, absent_next) for i in range(1, 5)])
    control = rx.publish(monkeypatch)
    source = RouteSource()
    source.select(False, control)
    assert source.model_guidance_allowed and len(control.route.polyline) == 248, order
    for field in ('route', 'guidanceCurrent', 'guidanceNext', 'navigationStatus'):
      assert rx.sent[0][field]['meta']['sourceTimestampMillis'] == 2000
    assert rx.now <= 2 + wire.PUBLISH_COALESCE_SECONDS


def test_incomplete_still_rejected(monkeypatch):
  partial = snapshot(['guidance_current'])
  rx = Playback([partial])
  control = rx.publish(monkeypatch)
  assert not control.noo_snapshot_coherent
  assert rx.sent[0]['route']['meta']['sourceTimestampMillis'] == 1000
  assert rx.now == pytest.approx(2 + wire.PUBLISH_COALESCE_SECONDS)
  rx = Playback([partial])
  rx.now = 2.5
  assert not rx.publish(monkeypatch).noo_snapshot_coherent
  assert not rx.waits


@pytest.mark.parametrize('event', ['disconnect', 'off_route', 'stop', 'clear', 'legacy', 'other'])
def test_no_defer_for_stopped_or_unrelated_sources(monkeypatch, event):
  data = snapshot(['route'])
  status = data['items']['navigation_status']['value']
  if event == 'disconnect':
    data['connected'] = False
  elif event == 'off_route':
    status['off_route'] = True
  elif event == 'stop':
    status['guidance_active'] = False
  elif event == 'clear':
    data['items']['route'].update(present=False, value=None)
  elif event == 'legacy':
    del data['items']['route']['value']['polyline_total']
  else:
    status['source_package'] = 'other'
  rx = Playback([data])
  rx.publish(monkeypatch)
  assert not rx.waits


def test_new_session_and_disconnect_interrupt_wait(monkeypatch):
  for connected in (False, True):
    changed = {'generation': 120, 'connected': connected, 'items': {}, 'session_id': 'other' if connected else ''}
    rx = Playback([snapshot(['navigation_status']), changed])
    control = rx.publish(monkeypatch)
    assert control is None or not control.route.polyline
    assert len(rx.waits) == 1
    assert rx.sent[0]['sessionId'] == changed['session_id']


def test_repeated_wakes_cannot_extend_deadline(monkeypatch):
  samples = [snapshot(['route']) for _ in range(18)]
  for i, data in enumerate(samples):
    data['items']['route']['received_mono_ns'] += i * 5_000_000
  rx = Playback(samples)
  assert not rx.publish(monkeypatch).noo_snapshot_coherent
  assert rx.now == pytest.approx(2 + wire.PUBLISH_COALESCE_SECONDS)
  assert rx.pending


def test_receiver_events_do_not_publish_intermediate_turn(monkeypatch):
  from openpilot.selfdrive.carrot.carrot_navi import CATALOG, CarrotNaviReceiver

  receiver = CarrotNaviReceiver()
  receiver.control_connected()
  query = {'type': 'requirements_query', 'protocol_version': 2, 'app_version': 'CommaPatch-0.9.41',
           'catalog_revision': 1, 'streams': [{'kind': kind, 'name': name, 'schema_version': 1} for kind, name in CATALOG]}
  manifest = receiver.negotiate(query, 'CommaPatch-0.9.41')
  streams = {s['name']: s for s in manifest['streams'] if s['kind'] == 'json'}
  session = manifest['session_id']
  clock = SimpleNamespace(value=2_000_000_000)
  fake_time = SimpleNamespace(monotonic_ns=lambda: clock.value, time_ns=lambda: clock.value, time=lambda: clock.value / 1e9)
  monkeypatch.setattr(wire, 'time', fake_time)
  monkeypatch.setattr('openpilot.selfdrive.carrot.carrot_navi.time', fake_time)

  def write(name, seq):
    value = snapshot(STREAMS, absent_next=True)['items'][name]['value']
    envelope = {'type': 'item_update', 'protocol_version': 2, 'session_id': session, 'manifest_revision': manifest['revision'],
                'schema_version': 1, 'kind': 'json', 'name': name, 'stream_handle': streams[name]['stream_handle'],
                'sequence': seq, 'source_timestamp_ms': seq * 1000, 'sent_at_ms': seq * 1000 + 1,
                'present': value is not None, 'value': value, 'reason': 'source_absent'}
    receiver.record_json(session, name, envelope, '127.0.0.1')

  for name in STREAMS:
    write(name, 1)
  clock.value += 1_000_000_000
  write('guidance_current', 2)
  raw = wire.build_carrot_navi_payload(receiver.cereal_snapshot(), publish_mono_ns=clock.value)
  assert not parse_carrot_navi_control(raw).noo_snapshot_coherent
  waiting = iter(['navigation_status', 'guidance_next', 'route'])
  wait = receiver.wait_for_state_change

  def receive_next(timeout):
    clock.value += 4_000_000
    write(next(waiting), 2)
    return wait(timeout)

  monkeypatch.setattr(receiver, 'wait_for_state_change', receive_next)
  sink = Playback([{}])
  messaging = SimpleNamespace(PubMaster=lambda _: sink, new_message=lambda *a, **kw: SimpleNamespace())
  publisher = wire.CarrotNaviCerealPublisher(receiver, messaging, params=object())
  publisher.publish_once()
  assert len(sink.sent) == 1
  control = parse_carrot_navi_control(sink.sent[0])
  assert control.noo_snapshot_coherent and len(control.route.polyline) == 248
  assert sink.sent[0]['route']['meta']['sourceTimestampMillis'] == 2000
