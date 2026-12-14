"""Private USB network, device telemetry and HUD. No driving-model RPC."""
import fcntl
import gc
import json
import logging
import os
from pathlib import Path
import sys
import time


from openpilot.common.jetlink_peer import classify_auto_peer
from openpilot.common.jetson_model import is_jetson
from openpilot.selfdrive.modeld.jetlink import VENDOR
from openpilot.common.jetlink_status import LINK_STATUS as STATUS
from openpilot.common.sidevision_split import MODE
from openpilot.selfdrive.modeld.jetlink.compat import ProtocolChoice
from openpilot.selfdrive.modeld.jetlink.mobile import transport_mode, setup_gadget, MobileCable, AutoTransport, MobileLinkError
from openpilot.selfdrive.modeld.jetlink.power import UsbInputPower
from openpilot.selfdrive.modeld.jetlink.startup import (CAPABILITY as BOOT_UPDATE_CAPABILITY, wait_for_boot_update,
                                                       RuntimeHandoff, ConnectionStartup)
from jetlink.client import JetlinkClient
from jetlink.transport.base import LinkError, LinkTimeout
from jetlink.transport.ffs import FfsTransport

GADGET = '/sys/kernel/config/usb_gadget/jetlink'
ROLE = Path('/sys/class/power_supply/usb/typec_mode')
DATA_ROLE = Path('/sys/class/usbpd/usbpd0/current_dr')
TRANSPORT_MODE = 'usb'
SESSION_MODE = 'usb'
ACTIVE_UDC = None
SESSION_DETACHED = False
log = logging.getLogger('carrot.jetlink')
LAST_STATUS_EVENT = None
sys.path.insert(0, str(VENDOR.parents[1] / 'tools/jetlink'))
from hud_protocol import Publisher, HUD_MESSAGE
from hud_wifi import publisher as display_publisher, USB_CAPABILITY as HUD_USB_CAPABILITY
from hud_navi import MESSAGE as NAVI_MESSAGE
from wifi_protocol import CAPABILITY as WIFI_CAPABILITY, Publisher as WifiPublisher


class UnsafeCleanupError(LinkError):
  pass


def publish_hud(client, publisher):
  # Packet construction/Cap'n Proto encoding is in the publisher child. These
  # scopes measure only snapshot access and synchronous writes on the USB owner.
  metrics = dict(display_snapshot_read_ms=0., display_hud_send_ms=0., display_media_read_ms=0.,
                 display_media_send_ms=0., display_hud_bytes=0, display_media_bytes=0)
  if publisher is not None:
    started = time.monotonic()
    try:
      packet = publisher.packet()
    except Exception:
      log.exception('display snapshot unavailable')
      return metrics
    ready = time.monotonic()
    metrics['display_snapshot_read_ms'] = (ready - started) * 1000
    if packet:
      client.t.send(HUD_MESSAGE, client._next_seq(), [packet])
      metrics['display_hud_bytes'] = len(packet)
    sent = time.monotonic()
    metrics['display_hud_send_ms'] = (sent - ready) * 1000
    # At most one small fragment per display cycle. No video
    # decoding or unbounded stream draining occurs on the USB owner's thread.
    media = publisher.media_packet()
    ready = time.monotonic()
    metrics['display_media_read_ms'] = (ready - sent) * 1000
    if media:
      client.t.send(NAVI_MESSAGE, client._next_seq(), [media])
      metrics['display_media_bytes'] = len(media)
    metrics['display_media_send_ms'] = (time.monotonic() - ready) * 1000
  return metrics


def host_attached():
  global SESSION_DETACHED
  attached = _role_attached()
  if attached and ACTIVE_UDC is not None:
    try:
      attached = (Path('/sys/class/udc') / ACTIVE_UDC / 'state').read_text().strip() == 'configured'
    except OSError:
      # A selected active session must not treat unknown controller presence
      # as a working cable. Startup arbitration uses the transport's checks.
      attached = False
  if not attached and ACTIVE_UDC is not None:
    SESSION_DETACHED = True
  return attached


def _role_attached():
  if TRANSPORT_MODE == 'auto':
    try:
      return DATA_ROLE.read_text().strip() == 'ufp'
    except FileNotFoundError:
      # Older systems have no data-role attribute. Never substitute the power
      # role when a present attribute reports dfp or is unreadable.
      pass
    except OSError:
      return False
  try:
    if TRANSPORT_MODE in ('ios', 'android'):
      return DATA_ROLE.read_text().strip() == 'ufp'
    # CC orientation alone also detects eGPU/hub cables. Require the peer to
    # be a source/host: never seize the existing eGPU's USB role.
    return ROLE.read_text().strip().startswith('Source attached')
  except OSError:
    return False


def publish(status, **extra):
  global LAST_STATUS_EVENT
  record = dict(state=status, updated=time.monotonic(), model='comma-internal', mode=MODE, sha256=None,
                transport=SESSION_MODE if TRANSPORT_MODE == 'auto' else TRANSPORT_MODE,
                configured_transport=TRANSPORT_MODE, **extra)
  temporary = STATUS.with_suffix('.tmp')
  temporary.write_text(json.dumps(record))
  os.replace(temporary, STATUS)
  preparation = extra.get('preparation') or {}
  peer = extra.get('peer') or {}
  event = dict(state=status, stage=preparation.get('stage'), detail=str(extra.get('error') or '')[:300],
               message=str(preparation.get('message') or '')[:300], transport=record['transport'],
               host=peer.get('carrot_host'), source_commit=peer.get('carrot_source_commit'),
               loaded_sha256=peer.get('loaded'), requested_sha256=None)
  if event != LAST_STATUS_EVENT:
    from openpilot.common.swaglog import cloudlog
    # SwagLogger treats the presence of "error" as ERROR, even an empty string.
    severity = {'error': True} if status in ('retrying', 'blocked') else {}
    cloudlog.event('jetlinkConnectionState', **event, **severity)
    LAST_STATUS_EVENT = event


class CarrotTransport(FfsTransport):
  def _configured(self):
    deadline = getattr(self, '_probe_deadline', None)
    if deadline is not None and time.monotonic() >= deadline:
      raise LinkTimeout('Auto USB discovery deadline expired')
    return super()._configured()

  def _write_timeout(self, default=None):
    timeout = super()._write_timeout(default)
    deadline = getattr(self, '_probe_deadline', None)
    if deadline is not None:
      remaining = deadline - time.monotonic()
      if remaining <= 0:
        raise LinkTimeout('Auto USB discovery deadline expired')
      return remaining if timeout is None else min(timeout, remaining)
    return timeout

  def recv(self, timeout=None):
    deadline = getattr(self, '_probe_deadline', None)
    if deadline is not None:
      remaining = deadline - time.monotonic()
      if remaining <= 0:
        raise LinkTimeout('Auto USB discovery deadline expired before HELLO receive')
      timeout = remaining if timeout is None else min(timeout, remaining)
    return super().recv(timeout)

  def _wait_for_host_ready(self):
    deadline = getattr(self, '_probe_deadline', None)
    if deadline is not None and time.monotonic() >= deadline:
      return False
    return super()._wait_for_host_ready()

  def close(self):
    reader = getattr(self, '_reader', None)
    watchdog = getattr(getattr(self, '_write_guard', None), 'thread', None)
    gadget = getattr(self, 'gadget', None)
    super().close()
    if getattr(getattr(self, '_aio_reader', None), 'context', None) is not None:
      raise UnsafeCleanupError('FunctionFS AIO cleanup incomplete; refusing to rebind')
    if any(thread is not None and thread.is_alive() for thread in (reader, watchdog)):
      raise UnsafeCleanupError('FunctionFS cleanup left an active reader/watchdog; refusing to rebind')
    if gadget is not None:
      try:
        bound = (Path(gadget) / 'UDC').read_text().strip()
      except OSError as exc:
        raise UnsafeCleanupError(f'Cannot verify FunctionFS controller cleanup: {exc}') from exc
      if bound:
        raise UnsafeCleanupError(f'FunctionFS controller remains bound to {bound}; refusing to rebind')

  def _widen_affinity(self):
    os.sched_setaffinity(0, set(range(min(4, os.cpu_count() or 1))))

  def _raise_reader_priority(self):
    # The short USB receive/copy worker is realtime, below modeld/DM.
    # Display workers remain normal priority. Existing camera/control/sensor
    # placements and priorities are untouched.
    os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(1))


def serve_auxiliary(client, peer, wifi):
  """A slow or absent auxiliary device cannot delay the local driving loop."""
  from openpilot.common.params import Params
  from blink_protocol import Sender as BlinkerSender
  params = Params()
  publisher = display_publisher(client, peer, Publisher)
  blinker = None
  last_state = last_status = -10.
  connected = None
  try:
    blinker = BlinkerSender(client, peer)
    while host_attached():
      now = time.monotonic()
      if now - last_state >= (.2 if blinker.enabled else 1.):
        client.last_state = client.state()
        last_state = time.monotonic()
        current = bool(client.last_state.get('carrot_hud_connected'))
        if current != connected:
          params.put_bool_nonblocking('ClusterHudConnected', current)
          connected = current
      if now - last_status >= 1.:
        confirmed = (peer.get('sidevision_mode') == MODE and client.last_state.get('sidevision_mode') == MODE
                     and client.last_state.get('loaded', False) is None)
        publish('auxiliary' if confirmed else 'incompatible', peer=peer, telemetry=client.last_state,
                telemetry_updated=last_state, navigation_tail=getattr(publisher, 'tail_stats', {}))
        last_status = now
      if blinker.enabled:
        blinker.send(client)
      if wifi is not None:
        wifi.send(client)
      if peer.get(HUD_USB_CAPABILITY) is True:
        publish_hud(client, publisher)
      time.sleep(max(.001, .05 - (time.monotonic() - now)))
  finally:
    close_resources(blinker, publisher)


def main():
  global TRANSPORT_MODE, SESSION_MODE, ACTIVE_UDC, SESSION_DETACHED
  logging.basicConfig(level=logging.INFO)
  TRANSPORT_MODE = transport_mode()
  SESSION_MODE = TRANSPORT_MODE
  ACTIVE_UDC, SESSION_DETACHED = None, False
  protocol = ProtocolChoice()
  if TRANSPORT_MODE in ('ios', 'android'):
    if protocol.version != 3:
      raise ValueError('Phone Jetlink mode requires protocol 3')
    protocol.automatic = False
  # Collect between USB sessions.
  gc.disable()
  # The manager forks us with its large, long-lived Python object graph.
  # Session cleanup must not dirty all those shared pages on the first plug-in.
  # Freeze only once, before creating any USB session; new session cycles still
  # participate in the existing between-session collections below.
  gc.freeze()
  os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
  os.sched_setaffinity(0, set(range(min(4, os.cpu_count() or 1))))
  lock = open('/dev/shm/carrot-jetlink.lock', 'w')
  fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  peer = None
  owner = cable = None
  cleanup_error = None
  usb_probes = 0
  usb_mode = None
  tcp_seen = False
  mobile_unavailable = False
  startup = ConnectionStartup()
  usb_power = UsbInputPower()
  try:
    while True:
      usb_power.step()
      if cleanup_error:
        publish('blocked', peer=None, error=cleanup_error)
        time.sleep(1)
        continue
      if SESSION_DETACHED or not host_attached():
        from openpilot.common.params import Params
        road_params = Params()
        startup.absent(offroad=road_params.get_bool('IsOffroad'), onroad=road_params.get_bool('IsOnroad'))
        if owner is not None or cable is not None:
          cleanup_error = close_resources(cable, owner)
          owner = cable = None
        peer = None
        SESSION_MODE = TRANSPORT_MODE
        usb_probes, usb_mode, tcp_seen = 0, None, False
        mobile_unavailable = False
        ACTIVE_UDC, SESSION_DETACHED = None, False
        # Forget a previous host's wire choice after a physical detach.
        protocol = ProtocolChoice()
        if TRANSPORT_MODE in ('ios', 'android'):
          protocol.automatic = False
        if cleanup_error:
          continue
        hint = {}
        if TRANSPORT_MODE in ('auto', 'ios', 'android'):
          hint['preparation'] = {'stage': 'usb-role', 'message': 'Phone must host USB; use a powered USB 3 hub or adapter'}
        publish('waiting', peer=peer, **hint)
        time.sleep(1)
        continue
      client = None
      wifi = None
      transport = None
      preparing = False
      startup.begin(time.monotonic())
      try:
        publish('connecting', peer=peer, protocol=protocol.version)
        gc.collect()
        if owner is None:
          # Optional iOS networking must not make existing bulk USB depend on
          # NCM, dnsmasq or a firewall backend. Cleanup is verified below first.
          publish('connecting', peer=peer, preparation={'stage': 'usb-setup'})
          setup_gadget('usb' if mobile_unavailable else TRANSPORT_MODE)
          udc = next(Path('/sys/class/udc').iterdir()).name
          owner = CarrotTransport('/dev/ffs-jetlink', gadget=GADGET, udc=udc)
          if TRANSPORT_MODE in ('auto', 'ios') and not mobile_unavailable:
            cable = MobileCable(owner)
            publish('connecting', peer=peer, preparation={'stage': 'network-setup'})
            cable.start()
            if TRANSPORT_MODE == 'auto':
              log.warning('%s', AutoTransport.diagnostic)
        else:
          udc = owner.bound_udc
        transport = owner
        if TRANSPORT_MODE == 'auto' and usb_mode is not None:
          SESSION_MODE = usb_mode
        elif TRANSPORT_MODE in ('auto', 'ios') and not mobile_unavailable:
          limit = 2 if protocol.automatic else 1
          arbitration = (AutoTransport(owner, cable, allow_usb=not tcp_seen,
                                       grace=AutoTransport.RETRY_GRACE if usb_probes >= limit else None)
                         if TRANSPORT_MODE == 'auto' else None)
          while host_attached():
            try:
              if arbitration is not None:
                transport, SESSION_MODE = arbitration.accept(timeout=1.)
                if transport is owner and usb_probes >= limit:
                  usb_probes = 0
                if transport is not owner:
                  # A decisive dial locks this attachment to NCM even if its
                  # HELLO fails or the App takes a long time to redial.
                  tcp_seen = True
              else:
                transport = cable.accept(timeout=1.)
              break
            except (TimeoutError, LinkTimeout):
              message = ''
              if arbitration:
                message = ('NCM selected; waiting for the App to redial, without USB probing' if tcp_seen else
                           arbitration.fallback_diagnostic if usb_probes >= limit else arbitration.diagnostic)
              hint = {'preparation': {'stage': 'transport-selection', 'message': message}} if arbitration else {}
              publish('connecting', peer=None, protocol=protocol.version, **hint)
          else:
            raise LinkError('Cable disconnected before a transport was selected')
        wire_protocol = protocol
        if session_mode() == 'ios':
          if not protocol.automatic and protocol.version != 3:
            raise ValueError('Selected iOS cable requires protocol 3')
          wire_protocol = ProtocolChoice('3')
        transport.protocol_version = wire_protocol.version
        client = JetlinkClient(transport, name='carrot-sidevision-local')
        if TRANSPORT_MODE == 'auto' and transport is owner and usb_mode is None and not mobile_unavailable:
          usb_probes += 1
          publish('connecting', peer=None, preparation={'stage': 'usb-probe',
                  'message': f'Bounded USB HELLO probe {usb_probes}/{limit}, protocol {wire_protocol.version} (3 seconds); failure re-enumerates NCM'})
          peer = probe_usb(client, wire_protocol)
        else:
          peer = greet(client, wire_protocol)
        preparing = True
        if TRANSPORT_MODE == 'auto':
          selected = classify_auto_peer(peer, 'tcp' if transport is not owner else 'usb')
          if selected is None and transport is owner and legacy_usb_peer(peer):
            selected = 'usb'
          if selected is None:
            raise ValueError('Unrecognized Jetlink App HELLO on the selected auto transport')
          SESSION_MODE = selected
          if transport is owner:
            usb_mode = selected
        speed = (Path('/sys/class/udc') / udc / 'current_speed').read_text().strip()
        validate_speed(speed, TRANSPORT_MODE, peer=peer, selected=session_mode())
        ACTIVE_UDC = udc
        if peer.get(WIFI_CAPABILITY) is True:
          wifi = WifiPublisher()
          # Provision Wi-Fi for signed updates during USB startup.
          wifi.send(client, initial=True)
        wait_for_boot_update(client, peer, wifi, host_attached, publish)
        if not is_jetson(peer):
          raise LinkError('A Jetson companion is required')
        startup.ready_once = True
        serve_auxiliary(client, peer, wifi)
      except RuntimeHandoff as exc:
        log.info('%s', exc)
        publish('connecting', peer=peer, preparation={'stage': 'runtime-handoff'})
      except UnsafeCleanupError as exc:
        log.exception('Jetlink constructor cleanup was unsafe')
        cleanup_error = f'Unsafe Jetlink cleanup; restart/reboot offroad before retrying: {exc}'[:300]
        publish('blocked', peer=None, error=cleanup_error)
      except MobileLinkError as exc:
        log.exception('Jetlink cable setup failed')
        if TRANSPORT_MODE == 'auto' and not mobile_unavailable:
          mobile_unavailable = True
          error = str(exc) if '[adb-handoff:' in str(exc) else f'iOS/NCM unavailable; retrying bulk USB after verified cleanup: {exc}'
          publish('retrying', peer=None, error=error[:300])
        else:
          publish('retrying', peer=None, error=str(exc)[:300])
      except Exception as exc:
        if startup.waiting(exc, now=time.monotonic(), preparing=preparing):
          log.info('Waiting for initial Jetlink handshake: %s', exc)
          publish('connecting', peer=peer, error=str(exc)[:300], preparation={'stage': 'waiting-host'})
        else:
          log.exception('Jetlink connection failed')
          publish('retrying', peer=peer, error=str(exc)[:300])
      finally:
        ACTIVE_UDC = None
        if client is not None and client.last_state is not None and 'carrot_hud_connected' in client.last_state:
          from openpilot.common.params import Params
          try:
            Params().put_bool_nonblocking('ClusterHudConnected', False)
          except Exception:
            log.exception('Jetlink HUD cleanup failed')
        cleanup_error = close_resources(wifi, client) or cleanup_error
        if client is None and transport is not owner:
          cleanup_error = close_resources(transport) or cleanup_error
        if TRANSPORT_MODE not in ('auto', 'ios'):
          if client is None:
            cleanup_error = close_resources(owner) or cleanup_error
          owner = None
        elif transport is owner or cable is None or getattr(cable, 'listener', None) is None:
          # Failed startup is not a valid persistent listener. Do not retry a
          # gadget whose cleanup could not prove the previous owner is gone.
          cleanup_error = close_resources(cable, owner) or cleanup_error
          cable = owner = None
        peer = None
        SESSION_MODE = TRANSPORT_MODE
      time.sleep(2)
  finally:
    close_resources(cable, owner)
    publish('stopped')


def close_resources(*resources):
  """Log every cleanup failure; caller must block rather than reclaim unsafely."""
  failures = []
  for resource in resources:
    if resource is not None:
      try:
        resource.close()
      except Exception as exc:
        log.exception('Jetlink %s cleanup failed', type(resource).__name__)
        failures.append(f'{type(resource).__name__}: {exc}')
  return ('Unsafe Jetlink cleanup; restart/reboot offroad before retrying: ' + '; '.join(failures))[:300] if failures else None


def session_mode():
  return SESSION_MODE if TRANSPORT_MODE == 'auto' else TRANSPORT_MODE


def legacy_usb_peer(peer):
  if not (isinstance(peer, dict) and type(peer.get('protocol')) is int and peer['protocol'] in (2, 3)):
    return False
  # The signed-update bootstrap intentionally has no inference backend/device.
  # It must reach Wi-Fi provisioning and wait_for_boot_update before model setup.
  if peer.get('carrot_host') == 'jetson' and (peer.get(BOOT_UPDATE_CAPABILITY) is True or peer.get('sidevision_mode') == MODE):
    return True
  return (peer.get('carrot_host') in (None, 'jetson') and peer.get('backend') == 'trt'
          and isinstance(peer.get('device'), str) and 'orin' in peer['device'].lower())


def probe_usb(client, protocol, timeout=3.):
  """Bound endpoint readiness, every write and HELLO receive; never parallel TCP."""
  client.t._probe_deadline = time.monotonic() + timeout
  try:
    return greet(client, protocol, timeout=timeout)
  finally:
    client.t._probe_deadline = None


def validate_speed(speed, mode, peer=None, selected=None):
  accepted = ('super-speed', 'super-speed-plus')
  phone_or_mac = mode in ('ios', 'android')
  if mode == 'auto':
    path = 'tcp' if selected == 'ios' else 'usb'
    phone_or_mac = classify_auto_peer(peer, path) is not None
  if phone_or_mac:
    accepted += ('high-speed',)
  if speed not in accepted:
    raise RuntimeError(f'Unsupported USB speed {speed!r} for {mode}; use a USB 3 data cable')
  if mode == 'auto' and speed == 'high-speed':
    log.warning('Recognized %s App is using USB 2; real-time throughput is not guaranteed', selected)


def greet(client, protocol, timeout=None):
  try:
    return client.hello() if timeout is None else client.hello(timeout=timeout)
  except LinkError:
    attempted = protocol.version
    protocol.handshake_failed()
    log.warning('Jetlink HELLO failed using protocol %d; next fresh session will use %d',
                attempted, protocol.version)
    raise


if __name__ == '__main__':
  main()
