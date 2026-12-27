"""Compatibility endpoint for the existing paired owner recovery button.

The legacy exchange supplies just a session and time for signing a recovery
ticket. No frames, measurements, controls or remote settings are accepted.
"""
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import secrets
import threading
import time

from . import checkpoint
from .wire import dumps, mac, read_key, verify

HOST = '192.168.60.1'
PORT = 7018
POLL = '/n16-cutin/exchange'
RESTORE = '/n16-cutin/checkpoint'
# The installed viewer expects a supported protocol identity even on an idle link.
LEGACY_PROTOCOL = '01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a'


def elapsed():
  return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


class Session:
  def __init__(self, key, offroad, clock=elapsed):
    self.key = key
    self.clock_ns = clock
    self.session = secrets.token_hex(16)
    self.lock = threading.Lock()
    self.last_recovery = 0
    self.offroad = offroad

  def exchange(self, raw, signature):
    if not verify(self.key, raw, signature):
      raise ValueError('authentication')
    query = json.loads(raw)
    identity = query.get('request_id') if isinstance(query, dict) else None
    if not isinstance(identity, str) or not re.fullmatch('[a-f0-9]{32}', identity):
      raise ValueError('request identity')
    pin = checkpoint.pinned(checkpoint.COMMA)
    result = dumps(dict(schema='n16-cutin-link-v1', request_id=identity, session=self.session,
                        model=LEGACY_PROTOCOL, driving_model=None, now_ns=self.clock_ns(),
                        snapshot=None, snapshot_seq=0, camera_polled=False, camera_unchanged=True,
                        checkpoint_id=(pin or {}).get('id'), parked=bool(self.offroad()),
                        control_enabled=False, live_control=False, live_settings=False,
                        application={}, receipt={}))
    return result, mac(self.key, result)


def authorized_peer(sock, client, headers):
  return (sock.getsockname()[0] == HOST and client[0].startswith('192.168.60.')
          and 'Origin' not in headers and 'X-N16-USB' not in headers)


class Handler(BaseHTTPRequestHandler):
  timeout = .5
  protocol_version = 'HTTP/1.1'
  disable_nagle_algorithm = True

  def log_message(self, *_):
    pass

  def do_POST(self):
    if self.path not in (POLL, RESTORE):
      self.send_error(404)
      return
    if not authorized_peer(self.connection, self.client_address, self.headers):
      self.send_error(403)
      return
    try:
      size = int(self.headers.get('Content-Length', '-1'))
      if (not 0 < size <= 8192 or 'Transfer-Encoding' in self.headers
          or len(self.headers.get_all('Content-Length', [])) != 1 or len(self.headers.get_all('X-N16-MAC', [])) != 1):
        raise ValueError('framing')
      body = self.rfile.read(size)
      if len(body) != size:
        raise ValueError('request size')
      signature = self.headers['X-N16-MAC']
      session = self.server.session
      if self.path == RESTORE:
        reply, signature = checkpoint.handle(session, body, signature)
      else:
        reply, signature = session.exchange(body, signature)
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
      self.send_error(400)
      return
    self.send_response(200)
    self.send_header('Content-Type', 'application/json')
    self.send_header('Content-Length', str(len(reply)))
    self.send_header('Cache-Control', 'no-store')
    self.send_header('X-N16-MAC', signature)
    self.end_headers()
    self.wfile.write(reply)


class Server(ThreadingHTTPServer):
  def __init__(self, address, session):
    self.session = session
    self.slots = threading.BoundedSemaphore(2)
    super().__init__(address, Handler)

  def process_request(self, request, client_address):
    if not self.slots.acquire(blocking=False):
      request.close()
      return
    try:
      super().process_request(request, client_address)
    except Exception:
      self.slots.release()
      raise

  def process_request_thread(self, request, client_address):
    try:
      super().process_request_thread(request, client_address)
    finally:
      self.slots.release()


def main():
  from openpilot.common.params import Params
  params = Params()
  key = read_key(checkpoint.plain(checkpoint.COMMA / 'link.key'))
  session = Session(key, lambda: params.get_bool('IsOffroad') and not params.get_bool('IsOnroad'))
  while True:
    try:
      with Server((HOST, PORT), session) as server:
        server.serve_forever()
    except OSError as exc:
      if exc.errno != errno.EADDRNOTAVAIL:
        raise
      time.sleep(5)


if __name__ == '__main__':
  main()
