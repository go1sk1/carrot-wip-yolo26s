"""Exercise a disposable owner pin and nonce. No device, network peer or live checkout."""
from contextlib import closing
import hashlib
import http.client
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch, Mock

from tools.paired_maintenance import checkpoint as ck, server
from tools.paired_maintenance.wire import dumps, mac, verify


class TestMaintenance(unittest.TestCase):
  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.root = Path(tmp.name).resolve()
    self.now = 22_000_000_000
    self.key = os.urandom(32)
    (self.root / 'link.key').write_bytes(self.key)
    self.session = server.Session(self.key, lambda: False, lambda: self.now)
    self.pin = dict(id='20261213-100000-deadbeef', comma='c' * 40, jetson='a' * 40,
                    jetson_hash='b' * 64, saved=333, version='2026.12.13.01')
    p = self.root / 'checkpoints' / self.pin['id']
    p.mkdir(parents=True)
    pack = b'test archive'
    (p / 'source.pack').write_bytes(pack)
    state = dumps(dict(id=self.pin['id'], source=self.pin['comma'], device='comma',
                       pack_size=len(pack), pack_sha256=hashlib.sha256(pack).hexdigest()))
    self.pin['comma_hash'] = hashlib.sha256(state).hexdigest()
    (p / 'state.json').write_bytes(state)
    (self.root / 'checkpoint.json').write_bytes(dumps(self.pin))
    for target, value in [('COMMA', self.root), ('boot', lambda: 'test-boot')]:
      control = patch.object(ck, target, value)
      control.start()
      self.addCleanup(control.stop)

  def request(self, action='reserve', **kw):
    req = dict(nonce='1' * 32, token='2' * 32, action=action, session=self.session.session, at=self.now, pin=self.pin)
    req.update(kw)
    raw = dumps(req)
    return raw, mac(self.key, ck.DOMAIN + raw)

  def test_handshake_contains_no_camera_or_control(self):
    req = dumps(dict(request_id='a' * 32, snapshot=True, settings={'ignored': True}))
    with self.assertRaises(ValueError):
      self.session.exchange(req, '0' * 64)
    data, sig = self.session.exchange(req, mac(self.key, req))
    self.assertTrue(verify(self.key, data, sig))
    self.assertFalse(verify(self.key, ck.DOMAIN + data, sig))
    value = json.loads(data)
    self.assertEqual(value['checkpoint_id'], self.pin['id'])
    self.assertEqual(value['session'], self.session.session)
    self.assertIsNone(value['snapshot'])
    self.assertFalse(value['control_enabled'] or value['live_control'] or value['live_settings'])
    self.assertEqual(value['application'], {})
    self.assertEqual(value['receipt'], {})
    self.assertEqual(ck.ticket(self.root), {})

  @unittest.skipUnless(os.name == 'posix', 'existing Linux owner locks')
  def test_only_pinned_reservation_and_cancel(self):
    with patch.object(ck, 'git', side_effect=AssertionError('live checkout')):
      body, sig = self.request()
      answer, signature = ck.handle(self.session, body, sig)
      self.assertTrue(verify(self.key, ck.DOMAIN + answer, signature))
      self.assertEqual(json.loads(answer)['state'], 'scheduled')
      self.assertFalse(ck.activate(self.root, 'comma'))
      with self.assertRaises(ValueError):
        ck.handle(self.session, body, sig)
      self.now += 1000
      invalid = self.request(pin=dict(self.pin, comma='a' * 40))
      self.assertIn('error', json.loads(ck.handle(self.session, *invalid)[0]))
      self.assertEqual(ck.ticket(self.root)['state'], 'scheduled')
      self.now += 1000
      self.assertEqual(json.loads(ck.handle(self.session, *self.request('cancel'))[0])['state'], 'cancelled')
      self.assertEqual(ck.pinned(self.root), self.pin)

  def test_no_wrong_session_unsigned_future_or_stale_requests(self):
    for change in [dict(session='different'), dict(at=self.now + 1), dict(at=self.now - 3_000_000_000), dict(nonce='test')]:
      with self.assertRaises(ValueError):
        ck.handle(self.session, *self.request(**change))
    raw, _ = self.request()
    with self.assertRaises(ValueError):
      ck.handle(self.session, raw, mac(self.key, raw))
    self.assertEqual(ck.ticket(self.root), {})

  def test_network_scope(self):
    sock = Mock()
    sock.getsockname.return_value = server.HOST, server.PORT
    peer = ('192.168.60.2', 1171)
    self.assertTrue(server.authorized_peer(sock, peer, {}))
    self.assertFalse(server.authorized_peer(sock, ('127.0.0.1', 80), {}))
    for key in ('Origin', 'X-N16-USB'):
      self.assertFalse(server.authorized_peer(sock, peer, {key: ''}))
    sock.getsockname.return_value = '127.0.0.1', 81
    self.assertFalse(server.authorized_peer(sock, peer, {}))

  def test_transport_and_authentication(self):
    with server.Server(('127.0.0.1', 0), self.session) as service:
      worker = threading.Thread(target=service.serve_forever, kwargs={'poll_interval': .02}, daemon=True)
      worker.start()
      def send(key, route=server.POLL):
        req = dumps(dict(request_id='a' * 32, snapshot=False))
        with closing(http.client.HTTPConnection(*service.server_address, timeout=1)) as client:
          client.request('POST', route, req, {'X-N16-MAC': mac(key, req)})
          response = client.getresponse()
          payload = response.read()
          if response.status == 200:
            self.assertTrue(verify(self.key, payload, response.getheader('X-N16-MAC')))
            self.assertEqual(response.getheader('Cache-Control'), 'no-store')
          return response.status
      try:
        self.assertEqual(send(self.key), 403)
        with patch.object(server, 'authorized_peer', return_value=True):
          self.assertEqual(send(self.key), 200)
          self.assertEqual(send(os.urandom(32)), 400)
          self.assertEqual(send(self.key, server.RESTORE), 400)
          self.assertEqual(send(self.key, '/invalid'), 404)
      finally:
        service.shutdown()
        worker.join(1)
