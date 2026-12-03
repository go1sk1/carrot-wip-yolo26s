"""Bounded background discovery for the offroad Jetson QR dialog."""
import json
import math
import threading
import time
import urllib.error
import urllib.request

from openpilot.common.sidevision_viewer import LEASE_SECONDS, SCHEMA, parse_announcement

STATUS_URL = "http://127.0.0.1:7000/api/sidevision/viewer"


def parse_status(value):
  if not isinstance(value, dict) or value.get("schema") != SCHEMA:
    raise ValueError("Invalid viewer status")
  state = value.get("state")
  if state not in ("ready", "waiting", "expired", "wifi_disconnected"):
    raise ValueError("Invalid viewer state")
  port, addresses = parse_announcement({k: value.get(k) for k in ("schema", "port", "wifi_ipv4")})
  if state == "ready":
    age = value.get("age_seconds")
    if type(age) not in (float, int) or not math.isfinite(age) or not 0 <= age < LEASE_SECONDS or not addresses:
      raise ValueError("Expired viewer address")
    return state, tuple(f"http://{address}:{port}/" for address in addresses)
  if addresses:
    raise ValueError("Inactive viewer has addresses")
  return state, ()


def fetch_status():
  opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
  request = urllib.request.Request(STATUS_URL, headers={"Accept": "application/json"})
  # Never follow a redirect away from the local Carrot server.
  class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
      return None
  opener.add_handler(NoRedirect())
  with opener.open(request, timeout=1.5) as response:
    data = response.read(4097)
    if response.status != 200 or len(data) > 4096:
      raise ValueError("Invalid viewer response")
    return parse_status(json.loads(data))


class ViewerPoller:
  def __init__(self, fetch=fetch_status, clock=time.monotonic):
    self._fetch, self._clock = fetch, clock
    self._stop = threading.Event()
    self._lock = threading.Lock()
    self._thread = None
    self._result = ("checking", ())
    self._received = None

  def start(self):
    if self._thread is not None:
      return
    self._thread = threading.Thread(target=self._run, name="jetson-qr-discovery", daemon=True)
    self._thread.start()

  def _run(self):
    while not self._stop.is_set():
      try:
        result = self._fetch()
      except (OSError, ValueError, TypeError):
        result = ("unavailable", ())
      with self._lock:
        self._result, self._received = result, self._clock()
      if self._stop.wait(2.0):
        break

  def snapshot(self):
    with self._lock:
      if self._stop.is_set():
        return "closed", ()
      if self._received is not None and not 0 <= self._clock() - self._received < 4.0:
        return "expired", ()
      return self._result

  def stop(self):
    # No join on the render thread. Any outstanding local request times out.
    self._stop.set()
