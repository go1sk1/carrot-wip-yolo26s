"""Ephemeral connection metadata for the Jetson viewer, never a control input."""
from ipaddress import IPv4Address, IPv4Network
import time

SCHEMA = "sidevision-viewer-v1"
MAX_ADDRESSES = 4
LEASE_SECONDS = 12.0
USB_NETWORK = IPv4Network("192.168.60.0/24")
LOCAL_NETWORKS = tuple(IPv4Network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10"))


def is_usb_peer(remote, local):
  try:
    address = IPv4Address(remote)
    return local == '192.168.60.1' and address in USB_NETWORK and address not in (
      USB_NETWORK.network_address, USB_NETWORK.broadcast_address, IPv4Address('192.168.60.1'))
  except (ValueError, TypeError):
    return False


def wifi_address(value):
  if not isinstance(value, str) or len(value) > 15:
    raise ValueError("Invalid Wi-Fi address")
  address = IPv4Address(value)
  if address in USB_NETWORK or not any(address in net for net in LOCAL_NETWORKS):
    raise ValueError("Not a local Wi-Fi address")
  return str(address)


def parse_announcement(value):
  if not isinstance(value, dict) or set(value) != {"schema", "port", "wifi_ipv4"} or value["schema"] != SCHEMA:
    raise ValueError("Invalid viewer announcement")
  port, addresses = value["port"], value["wifi_ipv4"]
  if type(port) is not int or not 1024 <= port <= 65535:
    raise ValueError("Invalid viewer port")
  if not isinstance(addresses, list) or len(addresses) > MAX_ADDRESSES:
    raise ValueError("Invalid Wi-Fi addresses")
  return port, tuple(dict.fromkeys(wifi_address(address) for address in addresses))


class ViewerRegistry:
  def __init__(self, clock=time.monotonic):
    self.clock = clock
    self.received = None
    self.port = 8787
    self.addresses = ()

  def receive(self, value):
    port, addresses = parse_announcement(value)
    self.port, self.addresses, self.received = port, addresses, self.clock()

  def snapshot(self):
    age = None if self.received is None else self.clock() - self.received
    fresh = age is not None and 0 <= age < LEASE_SECONDS
    state = "waiting" if age is None else "expired" if not fresh else "ready" if self.addresses else "wifi_disconnected"
    return {"schema": SCHEMA, "state": state,
            "port": self.port, "wifi_ipv4": list(self.addresses) if fresh else [],
            "age_seconds": age if fresh else None}
