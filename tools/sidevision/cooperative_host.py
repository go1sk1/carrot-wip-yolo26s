"""USB companion for the signed SSD bootstrap. No driving engine or model cache."""
import json
import logging
from pathlib import Path
import re
import runpy
import sys
import threading
import time
from types import SimpleNamespace


SOURCES = {
    'tools/jetlink/server.py': '43e6b6629b8659f37bef8fa15fc4f4077bb881c1b9c8ca483ab51ae9a254800c',
    'third_party/jetlink/jetlink/server/session.py': '975e36a680fe57a1ed6e865c3bba119903508a0ed21032d83b77295580998591',
}


def handoff_status(addon, root, config, digest):
    """Refuse unmatched transport and runtime helpers."""
    if config.get('sources') != SOURCES:
        return None, 'runtime_mismatch'
    try:
        selection = addon/'app-updater/selection.json'
        if selection.is_symlink() or not selection.is_file() or selection.stat().st_size > 65536:
            return None, 'selection_unavailable'
        selected = selection.read_bytes()
        state = json.loads(selected)
        version = state['active']
        if state.get('transaction') or not re.fullmatch(r'[0-9]{4}\.[0-9]{2}\.[0-9]{2}\.[0-9]{1,6}', version):
            return None, 'selection_unavailable'
        # Compare bytes only. Never import code or accept launch paths from
        # mutable updater state, and never change the original runtime pins.
        for name in ('cooperative_host.py', 'gpu_schedule.py'):
            relative = Path('tools/sidevision')/name
            active = addon/'app-updater/releases'/version/relative
            if (active.is_symlink() or not active.is_file() or active.stat().st_size > 256 * 1024
                    or digest(active) != digest(addon/relative)):
                return None, 'helper_mismatch'
        # Attribute a version only to a pair with matching bytes at boot.
        # Never report a version just because an update was selected later.
        if selected != selection.read_bytes():
            return None, 'selection_unavailable'
    except (OSError, ValueError, TypeError, KeyError):
        return None, 'selection_unavailable'
    return version, 'verified'


def companion_type(runtime, publish):
    """Use only the installed display/health transport. Reject all model RPCs."""
    protocol = runtime.P
    allowed = {protocol.Msg.HELLO_REQ, protocol.Msg.STATE_REQ, protocol.Msg.PING,
               protocol.Msg.SHUTDOWN_REQ, runtime.WIFI_MESSAGE, runtime.HUD_MESSAGE,
               runtime.NAVI_MESSAGE, runtime.BLINKER_BEGIN, runtime.BLINKER_DATA}

    class Companion(runtime.CarrotSession):
        paired = False

        def handle(self, msg):
            if msg.msg_type not in allowed:
                self._error(msg.seq, 'unsupported', 'Driving inference runs on comma')
                return
            if msg.msg_type == protocol.Msg.HELLO_REQ:
                self.paired = False
                publish(False)
            elif not self.paired and msg.msg_type != protocol.Msg.STATE_REQ:
                self._error(msg.seq, 'incompatible', 'Update comma first')
                return
            super().handle(msg)

        def on_hello(self, msg):
            from tools.sidevision.gpu_schedule import MODE
            try:
                offer = json.loads(bytes(msg.payload)).get('client') or {}
                self.paired = offer.get('name') == 'carrot-sidevision-local'
            except (ValueError, AttributeError):
                self._error(msg.seq, 'incompatible', 'Invalid peer')
                return
            # Do not advertise the engine or the model library to an older peer.
            reply = {'protocol': self.t.protocol_version, 'carrot_host': 'jetson',
                     'carrot_source_commit': (runtime.ROOT/'SOURCE_COMMIT').read_text().strip(),
                     'sidevision_mode': MODE, 'loaded': None, 'frames_served': 0,
                     'engine_state': 'disabled', 'sleep_after': 0., 'telemetry': self.telemetry.read(),
                     runtime.HUD_CAPABILITY: True, runtime.HUD_USB_CAPABILITY: True,
                     runtime.NAVI_CAPABILITY: True, runtime.PUMP_CAPABILITY: True,
                     runtime.WIFI_CAPABILITY: True}
            if self.paired and self.blinker.supported():
                reply[runtime.BLINKER_CAPABILITY] = True
            runtime.Session._send_json(self, protocol.Msg.HELLO_RESP, msg.seq, reply)

        def on_state(self, msg):
            from tools.sidevision.gpu_schedule import MODE
            self._send_json(protocol.Msg.STATE_RESP, msg.seq, {
                **self.telemetry.read(), 'loaded': None, 'frames_served': 0,
                'engine_state': 'disabled', 'sidevision_mode': MODE if self.paired else None})
            publish(self.paired)

        def close(self):
            try:
                publish(False)
            finally:
                super().close()

    return Companion


def usb_loop(runtime, publish):
    # Keep the existing gadget, HUD, power and telemetry contracts. Never run
    # server.main, EngineHost, an engine preloader or a control socket.
    from jetlink.server.telemetry import pick_source
    from jetlink.transport.base import LinkError
    session_type = companion_type(runtime, publish)
    host = SimpleNamespace(telemetry=pick_source('usb'), lock=threading.Lock(), session=None,
                           cache=SimpleNamespace(root=Path('/opt/carrot-jetlink/cache')))
    opener = runtime.server._usb_opener(SimpleNamespace(vid=0x1209, pid=0x0001, usb_timeout_ms=2000))
    while True:
        transport = opener()
        if transport is None:
            time.sleep(.5)
            continue
        try:
            session = session_type(transport, host)
            try:
                session.serve_forever()
            finally:
                session.close()
        except LinkError as error:
            logging.info('USB disconnected: %s', error)
        finally:
            if getattr(transport, '_desynced', False):
                transport.drain(runtime.server.DRAIN_TIMEOUT)
            transport.close()


def main():
    addon = Path(__file__).resolve().parents[2]
    root = Path('/opt/carrot-jetlink/current').resolve()
    sys.path.insert(0, str(addon))
    from tools.sidevision.cooperative import digest, load_config
    from tools.sidevision.gpu_schedule import publish_link
    config = load_config(addon, verify_models=True)
    if not config:
        raise RuntimeError('Verified YOLO configuration required')
    revision, status = handoff_status(addon, root, config, digest)
    if status != 'verified':
        raise RuntimeError('Unverified USB companion: ' + status)
    sys.path[:0] = [str(root/'tools/jetlink'), str(root/'third_party/jetlink'), str(root)]
    from boot_update import wait_for_runtime
    wait_for_runtime()
    runtime = SimpleNamespace(**runpy.run_path(str(root/'tools/jetlink/server.py')))
    from blink_driver import prepare_optional
    prepare_optional()
    runtime.health_worker()
    def publish(connected):
        publish_link(Path('/run/carrot-jetlink'), config['identity'], revision, connected)
    publish(False)
    print('Sidevision USB companion', revision, 'driving engine disabled', flush=True)
    usb_loop(runtime, publish)


if __name__ == '__main__':
    main()
