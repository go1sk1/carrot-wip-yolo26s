"""Run only inside an isolated Linux network namespace with a synthetic CDC-NCM sysfs tree."""

# ruff: noqa: C408, TID251  # Same standalone environment as the Jetson receiver.
import json
import socket
import tempfile
import time
import os
import threading
import subprocess
from pathlib import Path as P
from unittest.mock import patch
from tools.n16_cutin import usb_session as usb, comma, network, transport
from tools.n16_cutin.wire import dumps, mac
import wifi_publisher as publisher
import wifi_protocol as protocol


def check():
  assert os.readlink('/proc/1/ns/net') != os.readlink('/proc/self/ns/net')
  assert socket.if_nameindex() == [(1, 'lo')]

  def ip(*args):
    subprocess.run(['ip', *args], check=True)

  ip('link', 'set', 'lo', 'up')
  ip('addr', 'add', '192.168.60.2/24', 'dev', 'lo')
  ip('addr', 'add', '192.168.60.1/32', 'dev', 'lo')
  ip('route', 'replace', 'table', 'local', 'local', '192.168.60.1', 'dev', 'lo', 'src', '192.168.60.2')
  with tempfile.TemporaryDirectory() as d:
    top = P(d)
    net = top / 'class/net/lo'
    net.mkdir(parents=True)
    gadget = top / 'usb/1-1/1-1:1.0'
    gadget.mkdir(parents=True)
    (top / 'cdc_ncm').mkdir()
    (gadget / 'driver').symlink_to(top / 'cdc_ncm')
    (gadget.parent / 'idVendor').write_text('1209')
    (gadget.parent / 'idProduct').write_text('0001')
    (net / 'device').symlink_to(gadget)
    (net / 'ifindex').write_text('1')
    protocol.PACKET = top / 'private.packet'
    protocol.CONTROL = top / 'public.json'
    receiver_root = top / 'rx'
    receiver_root.mkdir()
    tx = comma.Relay(None, target=top / 'obs', control_path=top / 'enabled', parked=lambda: True)
    tx.inbox = usb.Inbox()
    rx = transport.Receiver(None, root=receiver_root)
    stopper = threading.Event()
    thread = threading.Thread(target=comma.serve, args=(tx, stopper), daemon=True)
    thread.start()
    fresh = usb.jetson_session
    basic = {'version': 1, 'owner': 'f' * 64, 'profiles': [], 'onroad': False}
    try:
      with patch.object(network, 'ROOT', net.parent), patch.object(usb, 'jetson_session', lambda: fresh(protocol.PACKET)):
        assert rx.step() > 0 and rx.connection is None
        assert json.loads(publisher.private_payload(basic)) == basic
        prior = session = None
        for cycle in range(2):
          token = os.urandom(32)
          payload = publisher.private_payload(basic, token)
          protocol.receive(payload)
          assert fresh(protocol.PACKET) == token
          assert token.hex() not in protocol.CONTROL.read_text()
          for _ in range(50):
            if tx.inbox.current() == token:
              break
            time.sleep(0.01)
          assert tx.inbox.current() == token
          if cycle:
            try:
              tx.exchange(dumps({'request_id': 'a' * 32}), mac(prior, dumps({'request_id': 'a' * 32})), usb=True)
            except ValueError:
              pass
            else:
              raise AssertionError('old session accepted')
            time.sleep(0.26)
          rx.step()
          result = json.loads((receiver_root / 'link.json').read_bytes())
          assert result['connected'] and result['parked'] and not result['control_enabled']
          assert rx.session != session and rx.session == tx.session
          session = tx.session
          assert rx.connection.sock.getsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, 32).rstrip(b'\0') == b'lo'
          assert rx.connection.sock.getsockname()[0] == '192.168.60.2'
          time.sleep(0.004)
          now = tx.clock_ns()
          tx.publish(
            dict(
              sent=now * 1e-9,
              version=1,
              n16_ready=False,
              preview_only=True,
              cameras={'wide': dict(frame=cycle + 1, capture_ns=now - 1000000, capture_time=(now - 1000000) * 1e-9, width=384, height=240, jpeg='YQ==')},
              dual_camera=False,
              road_stream=False,
              road_view=False,
            ),
            {},
            {},
          )
          result = rx.exchange()
          assert (receiver_root / 'video.json').exists()
          for enabled in (True, False):
            (receiver_root / 'settings.json').write_bytes(
              dumps(dict(id=os.urandom(16).hex(), enabled=enabled, expected=not enabled, session=session, sample_ns=result['control_sample_ns']))
            )
            result = rx.exchange()
            assert result['settings_ack']['ok'] and tx.enabled() is enabled and result['control_enabled'] is enabled
          assert token.hex().encode() not in b''.join(f.read_bytes() for f in receiver_root.iterdir())
          assert not tx.target.exists()
          prior = token
          print('PASS', cycle + 1, 'bulk packet, USB-bound TCP, HMAC, video, settings on/off, no control sample, no credentials in status')
        protocol.PACKET.unlink()
        time.sleep(0.26)
        assert rx.step() > 0 and rx.key is None and not (receiver_root / 'input.packet').exists()
        assert not any(top.rglob('*.key'))
        print('PASS disconnected, two independent sessions, no persistent pairing files')
    finally:
      rx.close()
      stopper.set()
      thread.join(2)
      tx.inbox.close()


if __name__ == '__main__':
  check()
