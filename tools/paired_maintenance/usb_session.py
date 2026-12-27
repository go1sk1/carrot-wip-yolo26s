"""Private, same-UID provisioning for an optional legacy USB peer."""
import os
import socket
import struct

LOCAL = b'\0carrot.n16.usb.v1'
FIELD = 'n16_usb_v1'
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
