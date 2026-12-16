"""Restore only the verified comma CDC-NCM companion link after boot/rebind."""

import ipaddress
import json
from pathlib import Path
import re
import subprocess
import time

ROOT = Path('/sys/class/net')
ADDRESS = '192.168.60.2/24'
STATUS = Path('/run/n16-cutin-network/status.json')


def identity(net):
  try:
    if not re.fullmatch(r'[A-Za-z0-9_.:-]{1,30}', net.name):
      return None
    device = (net / 'device').resolve(strict=True)
    usb = device.parent
    if ((usb / 'idVendor').read_text().strip(), (usb / 'idProduct').read_text().strip()) != ('1209', '0001'):
      return None
    if (device / 'driver').resolve(strict=True).name != 'cdc_ncm':
      return None
    index = int((net / 'ifindex').read_text())
    return (index, device) if index > 0 else None
  except (OSError, ValueError):
    return None


def configure(net, run=subprocess.run):
  before = identity(net)
  if before is None:
    return False
  value = run(['ip', '-j', 'address', 'show', 'dev', net.name], capture_output=True, text=True, check=True, timeout=2)
  rows = json.loads(value.stdout)
  if not rows or rows[0].get('ifindex') != before[0] or identity(net) != before:
    return False
  value = rows[0]
  has_address = False
  for entry in value.get('addr_info', []):
    if entry.get('family') != 'inet':
      continue
    address = ipaddress.IPv4Address(entry['local'])
    if address in ipaddress.IPv4Network('192.168.60.0/24') and str(address) not in ('192.168.60.0', '192.168.60.1', '192.168.60.255'):
      has_address = True
  if 'UP' not in value.get('flags', []):
    run(['ip', 'link', 'set', 'dev', net.name, 'up'], check=True, timeout=2)
  # Never replace/delete a user's address, DNS, gateway or Wi-Fi profile.
  if not has_address and identity(net) == before:
    run(['ip', 'address', 'add', ADDRESS, 'dev', net.name], check=True, timeout=2)
  return True


def main():
  status = Path('/proc/self/status').read_text()
  effective = int(status.split('CapEff:')[1].splitlines()[0].strip(), 16)
  if not effective & (1 << 12):
    raise PermissionError('Network administration service required')
  while True:
    connected = []
    for net in ROOT.iterdir():
      try:
        if configure(net):
          connected.append(net.name)
      except (OSError, ValueError, subprocess.SubprocessError):
        pass  # A hot-unplug/rebind is retried; no other interface is modified.
    body = {'updated': time.monotonic(), 'interfaces': connected, 'state': 'configured' if connected else 'waiting'}
    tmp = STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps(body))
    tmp.replace(STATUS)
    time.sleep(0.3)


if __name__ == '__main__':
  main()
