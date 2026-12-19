"""Short lived USB session authentication for installations without a saved device pair.

The existing private Jetlink bulk worker is the only source of session material.
The HTTP exchange never returns it. Keep credential-bearing packets out of logs.
"""
from __future__ import annotations

import ipaddress
import json
import os
from pathlib import Path
import socket
import stat
import struct
import time

PACKET = Path('/dev/shm/carrot-jetlink-wifi.packet')
LOCAL = b'\0carrot.n16.usb.v1'
FIELD = 'n16_usb_v1'
MAX_AGE = 12.0
HOST = '192.168.60.1'
HEADER = struct.Struct('<d')
CREDENTIALS = struct.Struct('3i')


def same_user(sock):
  identity = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, CREDENTIALS.size)
  return CREDENTIALS.unpack(identity)[1] == os.geteuid()


def announce(secret, address=LOCAL):
  """Local delivery only, once per provisioning heartbeat. Never block modeld."""
  try:
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as peer:
      peer.settimeout(.025)
      peer.connect(address)
      if same_user(peer):
        return peer.send(secret) == 32
  except OSError:
    pass
  return False


class Inbox:
  """Local comma endpoint. No filesystem socket, temporary key file or open TCP bootstrap."""
  def __init__(self, address=LOCAL, clock=time.monotonic):
    self.clock = clock
    self.latest = None
    self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
      self.sock.bind(address)
      self.sock.listen(4)
      self.sock.setblocking(False)
    except BaseException:
      self.sock.close()
      raise

  def poll(self):
    for _ in range(4):
      try:
        conn, _ = self.sock.accept()
      except BlockingIOError:
        break
      with conn:
        conn.settimeout(.025)
        try:
          if same_user(conn):
            data = conn.recv(33)
            if len(data) == 32:
              self.latest = (self.clock(), data)
        except OSError:
          pass
    return self.current()

  def current(self):
    stamp = self.latest
    if stamp is None or not 0 <= self.clock() - stamp[0] < MAX_AGE:
      return None
    return stamp[1]

  def close(self):
    self.sock.close()
    self.latest = None


def jetson_session(packet=PACKET, clock=time.monotonic):
  """Read only the extra field from a fresh, private, same-user Jetlink RAM packet."""
  try:
    fd = os.open(packet, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
      info = os.fstat(fd)
      if (info.st_uid != os.geteuid() or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
          or stat.S_IMODE(info.st_mode) != 0o600 or not HEADER.size < info.st_size <= 16384 + HEADER.size):
        return None
      data = stream.read(16384 + HEADER.size + 1)
    if len(data) != info.st_size or not 0 <= clock() - HEADER.unpack_from(data)[0] < MAX_AGE:
      return None
    value = json.loads(data[HEADER.size:])
    if not isinstance(value, dict) or value.get('version') != 1:
      return None
    field = value.get(FIELD)
    if isinstance(field, str) and len(field) == 64:
      secret = bytes.fromhex(field)
      if len(secret) == 32:
        return secret
  except (OSError, ValueError, TypeError, struct.error):
    pass
  return None


def cable_peer(sock):
  source = ipaddress.IPv4Address(sock.getpeername()[0])
  return sock.getsockname()[0] == HOST and source in ipaddress.IPv4Network('192.168.60.0/24') and 2 <= source.packed[-1] < 255


def connect_usb(host, port, timeout):
  from .network import ROOT, identity  # noqa: TID251  Standalone Jetson package.
  if host != HOST or port != 7018:
    raise OSError('Unexpected USB destination')
  devices = [(net, attr) for net in ROOT.iterdir() if (attr := identity(net)) is not None]
  if len(devices) != 1:
    raise OSError('Waiting for one comma USB interface')
  net, attr = devices[0]
  sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
  try:
    sock.settimeout(timeout)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, net.name.encode('ascii') + b'\0')
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.connect((host, port))
    if identity(net) != attr or not sock.getsockname()[0].startswith('192.168.60.'):
      raise OSError('USB interface changed')
    return sock
  except BaseException:
    sock.close()
    raise
