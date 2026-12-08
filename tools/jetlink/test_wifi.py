import json
import os
from pathlib import Path
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import wifi_protocol as protocol
import wifi_apply as host
import wifi_publisher as sender


def config(owner='a', password='synthetic pass'):
  return dict(version=1, owner=owner * 64, onroad=False,
              profiles=[dict(id='12345678-1234-1234-1234-123456789abc',
                             ssid=' synthetic:한글 wifi ', security='wpa-psk',
                             password=password, hidden=False, active=True)])


def test_private_channel_excludes_credentials_from_update_control(tmp_path, monkeypatch):
  monkeypatch.setattr(protocol, 'PACKET', tmp_path/'wifi.packet')
  monkeypatch.setattr(protocol, 'CONTROL', tmp_path/'control.json')
  value = config()
  value['jetson_release'] = {'synthetic': True}
  protocol.receive(json.dumps(value).encode())
  assert protocol.read_packet()[1] == value
  control = json.loads(protocol.CONTROL.read_text(encoding='utf-8'))
  assert set(control) == {'onroad', 'received', 'jetson_release'}
  if sys.platform != 'win32':
    assert protocol.PACKET.stat().st_mode & 0o777 == 0o600
  monkeypatch.setattr(protocol.time, 'monotonic', lambda: control['received'] + 16)
  assert protocol.read_packet() is None


@pytest.mark.parametrize('change', [dict(ssid='a\n[wifi-security]'), dict(password='bad\nsecret'),
                                  dict(security='wpa-eap'), dict(hidden=1), dict(id='../../x')])
def test_invalid_or_unsupported_profiles_are_rejected(change):
  value = config()
  value['profiles'][0].update(change)
  with pytest.raises(ValueError):
    protocol.validate(value)


def test_move_to_another_comma_and_password_change_preserves_manual_profiles(tmp_path):
  manual = tmp_path/'personal.nmconnection'
  manual.write_text('untouched')
  calls = []
  run = lambda *args: calls.append(args)
  first = host.install(config(), tmp_path, run)
  path = next(tmp_path.glob('carrot-usb-*'))
  assert 'ssid=\\ssynthetic:한글\\swifi\\s' in path.read_text(encoding='utf-8')
  host.install(config(password='changed synthetic'), tmp_path, run)
  assert 'psk=changed\\ssynthetic' in path.read_text(encoding='utf-8')
  second = host.install(config('b'), tmp_path, run)
  assert first != second and not path.exists()
  assert ('connection', 'delete', 'uuid', first[0]) in calls
  assert manual.read_text(encoding='utf-8') == 'untouched'
  count = len(calls)
  host.install(config('b'), tmp_path, run)
  assert len(calls) == count  # Periodic retransmission does not reconnect/rewrite.


def test_open_and_sae_and_psk_hex():
  for security, password in [('open', ''), ('sae', 'short'), ('wpa-psk', 'f' * 64)]:
    value = config(password=password)
    value['profiles'][0]['security'] = security
    protocol.validate(value)
    _, data = host.render(value['owner'], value['profiles'][0], 100)
    assert ('[wifi-security]' in data) == (security != 'open')


def test_sender_uses_saved_secrets_and_excludes_hotspot(monkeypatch):
  uid = config()['profiles'][0]['id']
  hotspot = '22345678-1234-1234-1234-123456789abc'
  def nm(*args):
    if args[-1] == '--active':
      return uid
    if args[-1] == 'show':
      return f'{hotspot}:802-11-wireless\n{uid}:802-11-wireless'
    if args[-1] == hotspot:
      return 'hotspot\nap\nno\nwpa-psk\nsynthetic'
    assert '--show-secrets' in args
    return 'phone\ninfrastructure\nno\nwpa-psk\nsynthetic'
  monkeypatch.setattr(sender, 'nm', nm)
  profiles = sender.collect()
  assert len(profiles) == 1 and profiles[0]['id'] == uid


def test_connected_wifi_is_not_interrupted():
  calls = []
  def nm(*args):
    calls.append(args)
    return 'wlan0:wifi:connected'
  assert host.connect(['synthetic'], nm) == 'connected'
  assert len(calls) == 1


def test_comma_active_network_change_is_applied():
  calls = []
  def nm(*args):
    calls.append(args)
    if args[-1] == 'status':
      return 'wlan0:wifi:connected'
    if args[-1] == '--active':
      return 'previous'
    return ''
  assert host.connect(['new', 'previous'], nm, preferred='new') == 'connected'
  assert ('--wait', '12', 'connection', 'up', 'uuid', 'new') in calls


def test_unavailable_network_retries_without_leaking_output():
  def nm(*args):
    if args[0] == '--wait':
      raise RuntimeError('NetworkManager operation failed')
    return 'wlan0:wifi:disconnected'
  assert host.connect(['synthetic'], nm) == 'retrying'


def test_bootstrap_can_stage_before_model_and_fails_closed(tmp_path, monkeypatch):
  import update_host as update
  import hud_protocol
  control = tmp_path/'control.json'
  real_read = Path.read_text
  monkeypatch.setattr(Path, 'read_text', lambda p, *a, **k:
    real_read(control) if p.name == 'carrot-jetlink-bootstrap.json' else real_read(p, *a, **k))
  monkeypatch.setattr(hud_protocol, 'read_snapshot', lambda: pytest.fail('fresh bootstrap must win'))
  calls = []
  monkeypatch.setattr(update, 'stage_manifest', calls.append)
  for onroad in (True, None, False):
    control.write_text(json.dumps(dict(received=time.monotonic(), onroad=onroad, jetson_release={'pin': 1})))
    update.automatic_stage()
  assert calls == [{'pin': 1}]


def test_failed_profile_load_is_retried(tmp_path):
  def fail(*args):
    raise RuntimeError('synthetic failure')
  with pytest.raises(RuntimeError):
    host.install(config(), tmp_path, fail)
  assert not list(tmp_path.glob('carrot-usb-*'))
  calls = []
  host.install(config(), tmp_path, lambda *args: calls.append(args))
  assert len(calls) == 1


def test_recovery_without_usb_uses_saved_client_and_retries(tmp_path):
  ids = host.install(config(), tmp_path, lambda *a: '')
  calls = []
  def nm(*args):
    calls.append(args)
    if args[-1] == 'status':
      return 'wlan0:wifi:disconnected'
    return ''
  worker = host.Worker(tmp_path, nm)
  assert worker.step(None, 0) == 'connected'
  assert ('--wait', '12', 'connection', 'up', 'uuid', ids[0]) in calls
  count = len(calls)
  worker.step(None, 2)
  assert len(calls) == count
  worker.step(None, 30)
  assert len(calls) > count


def test_bad_usb_password_recovers_previous_profile_without_persisting(tmp_path):
  host.install(config(), tmp_path, lambda *a: '')
  original = next(tmp_path.glob('*.nmconnection')).read_text(encoding='utf-8')
  def nm(*args):
    if args[0] == '--wait':
      raise RuntimeError('failed')
    return 'wlan0:wifi:disconnected' if args[-1] == 'status' else ''
  worker = host.Worker(tmp_path, nm, lambda: pytest.fail('unverified credentials saved'))
  assert worker.step((0, config(password='bad replacement')), 0) == 'retrying'
  assert next(tmp_path.glob('*.nmconnection')).read_text(encoding='utf-8') == original


def test_worker_restart_recovers_interrupted_profile_replacement(tmp_path):
  ids = host.install(config(), tmp_path, lambda *a: '')
  path = next(tmp_path.glob('*.nmconnection'))
  original = path.read_text(encoding='utf-8')
  (tmp_path / '.carrot-wifi-rollback.json').write_text(json.dumps({'old': {path.name: original}, 'new': [path.name]}))
  path.write_text('interrupted replacement')
  worker = host.Worker(tmp_path, lambda *a: 'wlan0:wifi:connected')
  assert worker.step(None, 0) == 'connected'
  assert path.read_text(encoding='utf-8') == original
  assert host.saved_ids(tmp_path) == ids
  assert not (tmp_path / '.carrot-wifi-rollback.json').exists()


def test_empty_usb_profile_set_does_not_erase_recovery_network(tmp_path):
  ids = host.install(config(), tmp_path, lambda *a: '')
  value = config(); value['profiles'] = []
  worker = host.Worker(tmp_path, lambda *a: 'wlan0:wifi:connected')
  assert worker.step((0, value), 0) == 'connected'
  assert host.saved_ids(tmp_path) == ids


def test_damaged_recovery_journal_does_not_block_saved_network(tmp_path):
  ids = host.install(config(), tmp_path, lambda *a: '')
  (tmp_path / '.carrot-wifi-rollback.json').write_text('{torn')
  worker = host.Worker(tmp_path, lambda *a: 'wlan0:wifi:connected')
  assert worker.step(None, 0) == 'connected'
  assert host.saved_ids(tmp_path) == ids
  assert (tmp_path / '.carrot-wifi-rollback.invalid').exists()


@pytest.mark.parametrize('raw,expected', [(True, True), (False, False), (b'0', False),
                                         (b'1', True), ('0', False), ('1', True), (None, None), ('', None)])
def test_typed_and_legacy_road_state(raw, expected):
  assert sender.road_state(raw) is expected


def test_stale_sender_buffer_is_never_forwarded(monkeypatch):
  from types import SimpleNamespace
  class Socket:
    def __init__(self, packet):
      self.packet = packet
    def recv(self, size):
      if self.packet is None:
        raise BlockingIOError()
      data, self.packet = self.packet, None
      return data
  publisher = object.__new__(protocol.Publisher)
  publisher.socket = Socket(protocol.HEADER.pack(time.monotonic() - 10) + b'stale')
  client = SimpleNamespace(t=SimpleNamespace(send=lambda *a: pytest.fail('stale packet sent')))
  publisher.send(client)


def test_server_accepts_provisioning_without_engine(tmp_path, monkeypatch):
  from types import SimpleNamespace
  from server import CarrotSession
  monkeypatch.setattr(protocol, 'PACKET', tmp_path/'wifi.packet')
  monkeypatch.setattr(protocol, 'CONTROL', tmp_path/'control.json')
  session = object.__new__(CarrotSession)
  session.last_seq = 0
  session.handle(SimpleNamespace(msg_type=protocol.MESSAGE, seq=1, payload=memoryview(json.dumps(config()).encode())))
  assert protocol.read_packet()[1] == config()
  # Replaying an earlier USB sequence cannot overwrite the current owner.
  session.handle(SimpleNamespace(msg_type=protocol.MESSAGE, seq=1, payload=memoryview(json.dumps(config('b')).encode())))
  assert protocol.read_packet()[1]['owner'] == 'a' * 64


def _exercise_installer_hotspot(tmp_path, starts_visible):
  keyfile = tmp_path/'carrot-setup.nmconnection'
  uid = '12345678-1234-1234-1234-123456789abc'
  # Match the unchanged installer format before the worker configures retries.
  old_profile = (f'[connection]\nid=carrot-setup\nuuid={uid}\ntype=wifi\nautoconnect=true\n'
                 '[wifi]\nmode=infrastructure\nssid=Synthetic\\shotspot\n'
                 '[wifi-security]\nkey-mgmt=wpa-psk\npsk=test\\spassword\n'
                 '[ipv4]\nmethod=auto\n[ipv6]\nmethod=auto\n')
  profile = old_profile.replace('autoconnect=true\n', 'autoconnect=true\nautoconnect-retries=0\n')
  keyfile.write_text(old_profile, encoding='utf-8')
  (tmp_path/'stale.nmconnection').write_text('incomplete unrelated profile', encoding='utf-8')
  calls = []
  loaded = active = False
  visible = starts_visible
  def nm(*args):
    nonlocal loaded, active
    calls.append(args)
    if args == ('-t', '-f', 'UUID', 'connection', 'show'):
      return uid if loaded else ''
    if args == ('connection', 'load', str(keyfile)):
      loaded = True
      return ''
    if args[:2] == ('connection', 'modify'):
      assert loaded
      assert args == ('connection', 'modify', 'uuid', uid, 'connection.autoconnect', 'true',
                      'connection.autoconnect-retries', '0')
      keyfile.write_text(profile, encoding='utf-8')
      return ''
    if args[-1] == '--active':
      return uid if active else ''
    if args[-1] == 'status':
      return 'wlan0:wifi:' + ('connected' if active else 'disconnected')
    if args == ('radio', 'wifi', 'on'):
      return ''
    if args == ('--wait', '12', 'connection', 'up', 'uuid', uid):
      assert loaded
      if not visible:
        raise RuntimeError('synthetic unavailable hotspot')
      active = True
      return ''
    raise AssertionError(args)

  saves = []
  worker = host.Worker(tmp_path, nm, lambda: saves.append(True))
  assert worker.step(None, 0) == ('connected' if starts_visible else 'retrying')
  assert saves == [True]
  visible = True
  assert worker.step(None, 30) == 'connected'
  # The phone hotspot drops. A fresh attempt fails, but the following one
  # recovers automatically without another USB packet or changing the PSK.
  visible = active = False
  assert worker.step(None, 60) == 'retrying'
  visible = True
  assert worker.step(None, 90) == 'connected'
  assert calls.count(('connection', 'load', str(keyfile))) == 1
  assert saves == [True]
  assert keyfile.read_text(encoding='utf-8') == profile


def test_installer_hotspot_visible_before_jetson_boot(tmp_path):
  _exercise_installer_hotspot(tmp_path, starts_visible=True)


def test_installer_hotspot_appears_after_jetson_boot(tmp_path):
  _exercise_installer_hotspot(tmp_path, starts_visible=False)


@pytest.mark.parametrize('name, contents', [
  ('carrot-setup.nmconnection', 'incomplete registered keyfile'),
  ('renamed.nmconnection', '[connection]\nid=carrot-setup\ntype=wifi\nuuid=bad\n[wifi]\nmode=infrastructure\n'),
])
def test_damaged_registered_profile_never_falls_back(tmp_path, name, contents):
  (tmp_path/name).write_text(contents, encoding='utf-8')
  worker = host.Worker(tmp_path, lambda *a: pytest.fail('unexpected NetworkManager operation'))
  assert worker.step((0, config()), 0) == 'retrying'
