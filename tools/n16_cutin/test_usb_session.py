"""USB installation, authentication, expiry, and reconnect checks without a vehicle."""
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest  # noqa: TID251  Standalone test harness.
from unittest.mock import patch  # noqa: TID251

from . import usb_session as usb  # noqa: TID251  Standalone Jetson package.
from .comma import Relay  # noqa: TID251  Standalone Jetson package.
from .transport import Receiver  # noqa: TID251  Standalone Jetson package.
from .wire import dumps, mac, verify  # noqa: TID251  Standalone Jetson package.


@unittest.skipUnless(sys.platform == 'linux', 'Linux private sockets')
class TestUsb(unittest.TestCase):
  def setUp(self):
    temp = tempfile.TemporaryDirectory()
    self.addCleanup(temp.cleanup)
    self.root = Path(temp.name)
    self.addr = b'\0n16-test-' + os.urandom(16)
    self.clock = 4.
    self.inbox = usb.Inbox(self.addr, clock=lambda: self.clock)
    self.addCleanup(self.inbox.close)
    self.tx = Relay(None, target=self.root / 'input', control_path=self.root / 'enabled', parked=lambda: True)
    self.tx.inbox = self.inbox
    self.secret = os.urandom(32)

  def announce(self, secret):
    self.assertTrue(usb.announce(secret, self.addr))
    self.assertEqual(self.inbox.poll(), secret)

  def test_no_saved_state_or_unauthenticated_mode(self):
    self.assertFalse(self.tx.enabled())
    body = dumps({'request_id': 'a' * 32})
    for public in (False, True):
      with self.assertRaises(ValueError):
        self.tx.exchange(body, mac(self.secret, body), usb=public)
    self.announce(self.secret)
    for key in (bytes(32), os.urandom(32)):
      with self.assertRaises(ValueError):
        self.tx.exchange(body, mac(key, body), usb=True)
    with self.assertRaises(ValueError):
      self.tx.exchange(body, mac(self.secret, body))
    self.assertFalse(list(self.root.iterdir()))

  def test_private_packet_permissions_age_and_length(self):
    packet = self.root / 'ram'
    def read():
      return usb.jetson_session(packet, lambda: self.clock)
    self.assertIsNone(read())
    packet.write_bytes(usb.HEADER.pack(self.clock) + dumps({'version': 1, usb.FIELD: self.secret.hex()}))
    packet.chmod(0o644)
    self.assertIsNone(read())
    packet.chmod(0o600)
    self.assertEqual(read(), self.secret)
    link = self.root / 'symlink'
    link.symlink_to(packet)
    self.assertIsNone(usb.jetson_session(link, lambda: self.clock))
    self.clock += usb.MAX_AGE
    self.assertIsNone(read())
    for bad in ['aa', ' ' * 64, 'x' * 64, None]:
      packet.write_bytes(usb.HEADER.pack(self.clock) + dumps({'version': 1, usb.FIELD: bad}))
      self.assertIsNone(read())

  def test_disconnected_or_foreign_local_sender(self):
    self.assertFalse(usb.announce(self.secret, self.addr + b'missing'))
    with patch.object(usb, 'same_user', return_value=False):
      self.assertFalse(usb.announce(self.secret, self.addr))
    self.assertIsNone(self.inbox.poll())
    with patch.object(usb, 'same_user', side_effect=[True, False]):
      self.assertTrue(usb.announce(self.secret, self.addr))
      self.assertIsNone(self.inbox.poll())

  def test_replug_revokes_old_mac_and_camera_grants(self):
    self.announce(self.secret)
    body = dumps({'request_id': 'b' * 32})
    self.tx.checkpoint_id = 'private'
    answer, sig = self.tx.exchange(body, mac(self.secret, body), usb=True)
    self.assertTrue(verify(self.secret, answer, sig))
    before = self.tx.session
    self.assertIsNone(json.loads(answer)['checkpoint_id'])
    self.tx.receipt.issued[42] = (5, 'wide')
    self.tx.target.write_bytes(b'pending')
    self.clock += usb.MAX_AGE
    with self.assertRaises(ValueError):
      self.tx.exchange(body, mac(self.secret, body), usb=True)
    other = os.urandom(32)
    self.announce(other)
    next_body = dumps({'request_id': 'c' * 32})
    with self.assertRaises(ValueError):
      self.tx.exchange(next_body, mac(self.secret, next_body), usb=True)
    self.tx.exchange(next_body, mac(other, next_body), usb=True)
    self.assertNotEqual(before, self.tx.session)
    self.assertFalse(self.tx.receipt.issued)
    self.assertFalse(self.tx.target.exists())

  def test_cable_only(self):
    for local, remote, expected in [('192.168.60.1', '192.168.60.2', True), ('192.168.60.1', '192.168.60.255', False),
                                    ('192.168.60.1', '192.168.55.9', False), ('192.168.1.10', '192.168.60.2', False)]:
      with patch.object(socket, 'socket') as sock:
        sock.getsockname.return_value = (local, 7018)
        sock.getpeername.return_value = (remote, 30000)
        self.assertEqual(usb.cable_peer(sock), expected)
    with self.assertRaises(OSError):
      usb.connect_usb('127.0.0.1', 7018, .05)
    with patch('tools.n16_cutin.network.ROOT', self.root), self.assertRaises(OSError):
      usb.connect_usb(usb.HOST, 7018, .05)

  def test_missing_session_withdraws_stale_input(self):
    rx = Receiver(None, root=self.root)
    (self.root / 'input.packet').write_bytes(b'pending')
    with patch.object(usb, 'jetson_session', return_value=None):
      self.assertGreater(rx.step(), 0)
    self.assertIsNone(rx.connection)
    self.assertFalse((self.root / 'input.packet').exists())
    self.assertFalse(json.loads((self.root / 'link.json').read_bytes())['connected'])

  def test_missing_cable_and_missing_session_have_distinct_private_safe_reports(self):
    from . import network
    from .viewer_bridge import Bridge
    rx = Receiver(None, root=self.root)
    link = self.root / 'link.json'
    net = self.root / 'usb.json'
    def read(name):
      return json.loads(link.read_bytes()) if name == 'link.json' else {}
    bridge = Bridge(None, read, self.root)
    with patch.object(usb, 'jetson_session', return_value=None), patch.object(network, 'STATUS', net):
      rx.step()
      for state, age, expected in (('configured', 0, 'configured'), ('waiting', 0, 'waiting'),
                                   ('configured', 3, 'unknown'), ('hidden-name', 0, 'unknown')):
        net.write_bytes(dumps(dict(updated=rx.clock()-age, state=state, interfaces=['private-address'])))
        row = bridge.input_diagnostics()['n16']
        self.assertFalse(row['connected'])
        self.assertEqual(row['connection'], dict(stage='session_wait', usb_network=expected,
                                                consecutive_failures=1, last_success_s_ago=None))
        self.assertNotIn(b'private-address', dumps(row))
        self.assertNotIn(b'hidden-name', dumps(row))
      link.write_bytes(dumps(dict(connected=True, updated=rx.clock())))
      self.assertEqual(bridge.input_diagnostics()['n16']['connection'], {})

  def test_reconnect_reports_only_stage_and_elapsed_time(self):
    from .viewer_bridge import connection_diagnostic
    rx = Receiver(self.secret, root=self.root)
    with patch.object(rx, 'exchange', return_value=dict(parked=False, state='receiving')):
      rx.step()
    rx.next_poll = 0.
    for error, stage in ((ConnectionRefusedError, 'service_refused'), (TimeoutError, 'timeout'), (OSError, 'exchange')):
      with patch.object(rx, 'post', side_effect=error('private-address')):
        rx.step()
      raw = (self.root/'link.json').read_bytes()
      self.assertNotIn(b'private-address', raw)
      result = connection_diagnostic(json.loads(raw))
      self.assertEqual(result['stage'], stage)
      self.assertIsNotNone(result['last_success_s_ago'])
    for signature, stage in (('invalid', 'response_rejected'), (mac(self.secret, b'{}'), 'response_format')):
      with patch.object(rx, 'post'), patch.object(rx, 'connection') as conn:
        reply = conn.getresponse.return_value
        reply.read.return_value, reply.status, reply.getheader.return_value = b'{}', 200, signature
        rx.step()
      self.assertEqual(json.loads((self.root/'link.json').read_bytes())['failure_stage'], stage)

  def test_authentication_isolated_from_saved_pair(self):
    self.tx.key = os.urandom(32)
    self.tx.checkpoint_id = 'private'
    self.announce(self.secret)
    body = dumps({'request_id': 'd' * 32})
    with self.assertRaises(ValueError):
      self.tx.exchange(body, mac(self.tx.key, body), usb=True)
    raw, sig = self.tx.exchange(body, mac(self.tx.key, body))
    self.assertTrue(verify(self.tx.key, raw, sig))
    self.assertEqual(json.loads(raw)['checkpoint_id'], 'private')
