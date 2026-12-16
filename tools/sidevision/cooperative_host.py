"""USB companion. Only an explicit, pinned Jetson boot can open a driving engine."""
import json
import logging
from pathlib import Path
import re
import runpy
import sys
import threading
import time
from types import SimpleNamespace


# Boot helpers run outside the app package. Keep this allowlist in sync
# with driving_models.py and the signed model specs on comma.
DRIVING = {
    '9fcb367ed46e9da9fb73dfbd6c9ebf73a7fc6457dd5bafcb15b5fd96e816bbcc': ('2fded84a84b10ffebf898a7c3f467b741997cd19', 120823231),  # CD210
    '01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a': ('0cb67d46cc4ac448326cc9b272ebfebdc6fde797', 814591107),  # N16 Nav
    '35976b11be3904eb78e32f7dc55a6abf8e9433ac5aa391a1998f1e9ce001b199': ('18de2568b022cff450f9bbe8e1dbc67c43c27815', 768750198),  # Flip Flop
    '6274eb4a3f3eb7ad1ab341d222bbba2ba709b06645dbbd15ac4971d6cb22ab21': ('cda6a9f2bbb352edd28241eb7891ccc11f2c8fda', 792305602),  # Light speed
    '909a140019050a9d7f00db22dd4f4085928d2af9474a82244672ddab964f95a8': ('7c6be06a5b67b49f48b4a68a5a73336ff199c529', 768749892),  # Light speed 2
    '833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432': ('50a1d0adbb54fd89f256709e95b017ccb05b8b3f', 766137036),  # Springbok 32768
}
SOURCES = {
    'tools/jetlink/server.py': '43e6b6629b8659f37bef8fa15fc4f4077bb881c1b9c8ca483ab51ae9a254800c',
    'third_party/jetlink/jetlink/server/session.py': '975e36a680fe57a1ed6e865c3bba119903508a0ed21032d83b77295580998591',
}

TRT = 'third_party/jetlink/jetlink/server/backends/trt'
BACKEND = {
    'engine.py': '44cfa18fa841bf83c70dfeab0e53debf07675c9c7d5ff23838d86eb509762c6e',
    'cudart.py': 'd4079ec3bebb889b4b2b7dce3bd5629f64e357733d75d35e2cf3fa7eb5836db1',
    'device_state.py': '80cd6159dc6ab9ec3559f4556986752d49dd670ef6d6f6c5d8ab863fa84dfa4b',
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


def stream_probe(engine):
    # Do not import TensorRT, create a CUDA context or touch another stream.
    # The module is already loaded by this engine on the inference thread.
    trt = sys.modules.get('jetlink.server.backends.trt.engine')
    if trt is None or type(engine) is not getattr(trt, 'TrtEngine', None):
        return None
    if not hasattr(engine, 'device_state'):
        return None
    if engine.device_state is None:
        # This pinned run() used cudaStreamSynchronize before returning.
        return lambda: True
    # With GPU recurrence, the reply event precedes trailing D2D copies.
    # Never synchronize or spin for the observer on the driving path.
    runtime = getattr(getattr(trt, 'cudart', None), '_rt', None)
    if not callable(getattr(runtime, 'cudaStreamQuery', None)):
        return None
    def ready():
        status, = runtime.cudaStreamQuery(engine.stream)
        if status == runtime.cudaError_t.cudaErrorNotReady:
            return False
        trt.cudart.check((status,))
        return True
    return ready


def install_schedule(session, protocol, schedule, verified):
    """Only a reviewed synchronous reply can hand back the idle GPU early."""
    original = session._infer
    if not verified:
        def scheduled(self, loaded, msg):
            return schedule.run(lambda:original(self, loaded, msg))
        session._infer = scheduled
        return

    send = session._send
    active = threading.local()

    def scheduled(self, loaded, msg):
        # The pinned Session serializes inferences under host.lock. Progress
        # traffic from another thread must never release the driving lock.
        probe = stream_probe(loaded.engine) if getattr(loaded, 'sha256', None) in DRIVING else None
        if probe is None:
            return schedule.run(lambda:original(self, loaded, msg))
        active.request = (self, msg.seq)
        try:
            return schedule.run(lambda:original(self, loaded, msg), stream_ready=probe)
        finally:
            active.request = None

    def reply(self, msg_type, seq, parts=(), flags=0):
        req = getattr(active, 'request', None)
        if (req is not None and req[0] is self and req[1] == seq
                and msg_type == protocol.Msg.INFER_RESP and len(parts) >= 2):
            # This confirms output validation and queue feedback. A reply
            # event alone cannot prove completion of device-state copies.
            try:
                ok = protocol.unpack_infer_resp(parts[0])[1] == protocol.Status.OK
            except Exception:
                ok = False
            if ok:
                schedule.begin_reply()
        return send(self, msg_type, seq, parts, flags)

    session._send = reply
    session._infer = scheduled


def start_engine(runtime, config, revision, sha):
    """Reuse the signed host's loader and session, never preload another pin."""
    from tools.sidevision.cooperative import digest
    from tools.sidevision.gpu_schedule import PrimarySchedule
    server = runtime.server
    backend = server.select('trt', 'auto')
    cache = server.EngineCache(Path('/opt/carrot-jetlink/cache'), backend)
    host = server.EngineHost(cache, server.pick_source(backend.name))
    schedule = PrimarySchedule('/run/carrot-jetlink', identity=config['identity'])
    schedule.host_revision = revision
    try:
        verified = all(digest(runtime.ROOT/TRT/name) == expected for name, expected in BACKEND.items())
    except (OSError, ValueError):
        verified = False
    schedule.handoff_status = 'verified' if verified else 'backend_mismatch'
    install_schedule(runtime.Session, runtime.P, schedule, verified)
    if cache.last_loaded() == (sha, 4):
        host.preload()
    return host


def companion_type(runtime, publish, activate=None):
    """Bind the first valid mode to this boot, including reconnects."""
    from tools.sidevision.gpu_schedule import EXTERNAL_MODE, MODE
    pinned = None
    engine = None
    protocol = runtime.P
    allowed = {protocol.Msg.HELLO_REQ, protocol.Msg.STATE_REQ, protocol.Msg.PING,
               protocol.Msg.SHUTDOWN_REQ, runtime.WIFI_MESSAGE, runtime.HUD_MESSAGE,
               runtime.NAVI_MESSAGE, runtime.BLINKER_BEGIN, runtime.BLINKER_DATA}

    class Companion(runtime.CarrotSession):
        paired = False
        driving = None

        def _send_json(self, msg_type, seq, obj, flags=0):
            if self.driving and msg_type in (protocol.Msg.HELLO_RESP, protocol.Msg.STATE_RESP):
                obj = {**obj, 'sidevision_mode': EXTERNAL_MODE}
            return super()._send_json(msg_type, seq, obj, flags)

        def handle(self, msg):
            if msg.msg_type == protocol.Msg.HELLO_REQ:
                self.driving = None
                self.paired = False
                publish(False)
                return super().handle(msg)
            if self.driving:
                # Installation belongs to the signed boot updater, never a
                # live upload, library deletion, or a different engine request.
                if msg.msg_type in (protocol.Msg.UPLOAD_CHUNK, protocol.Msg.UPLOAD_DONE, runtime.LIBRARY_REQUEST):
                    return self._error(msg.seq, 'unsupported', 'Boot updater only')
                return super().handle(msg)
            if msg.msg_type not in allowed:
                self._error(msg.seq, 'unsupported', 'Driving inference runs on comma')
                return
            if not self.paired and msg.msg_type != protocol.Msg.STATE_REQ:
                self._error(msg.seq, 'incompatible', 'Update comma first')
                return
            super().handle(msg)

        def on_engine_req(self, msg):
            request = json.loads(bytes(msg.payload))
            if (not self.driving or not isinstance(request, dict) or request.get('sha256') != self.driving
                    or request.get('nbytes') != DRIVING[self.driving][1] or request.get('frame_skip') != 4):
                return self._error(msg.seq, 'incompatible', 'Model differs from boot selection')
            return super().on_engine_req(msg)

        def on_hello(self, msg):
            nonlocal pinned, engine
            try:
                offer = json.loads(bytes(msg.payload)).get('client') or {}
                name = offer.get('name')
                if not isinstance(name, str):
                    raise ValueError('Invalid client')
            except (ValueError, AttributeError):
                return self._error(msg.seq, 'incompatible', 'Invalid peer')
            if name.startswith('carrot-sidevision-external:'):
                sha = name.split(':', 1)[1]
                if (activate is None or sha not in DRIVING or pinned not in (None, sha)
                        or (runtime.ROOT/'SOURCE_COMMIT').read_text().strip() != DRIVING[sha][0]):
                    return self._error(msg.seq, 'incompatible', 'Reboot both devices with the selected model')
                pinned = sha
                if engine is None:
                    engine = activate(sha)
                self.host = engine
                # CarrotSession wrapped the USB placeholder's raw sensors before
                # the engine was selected. Use the engine's bounded background
                # cache for board sensors only. HUD and blinker status stay live.
                self.telemetry.original = engine.telemetry
                self.driving = sha
                super().on_hello(msg)
                publish(True, external=True)
                return
            if pinned not in (None, MODE):
                return self._error(msg.seq, 'incompatible', 'Reboot Jetson to return to local driving')
            self.paired = name == 'carrot-sidevision-local'
            if self.paired:
                pinned = MODE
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
            if self.driving:
                return super().on_state(msg)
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


def usb_loop(runtime, publish, activate):
    # Keep the existing USB, HUD, power and telemetry contracts.
    from jetlink.server.telemetry import pick_source
    from jetlink.transport.base import LinkError
    session_type = companion_type(runtime, publish, activate)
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
    def publish(connected, *, external=False):
        publish_link(Path('/run/carrot-jetlink'), config['identity'], revision, connected, external=external)
    publish(False)
    print('Sidevision USB companion', revision, 'waiting for boot selection', flush=True)
    usb_loop(runtime, publish, lambda sha: start_engine(runtime, config, revision, sha))


if __name__ == '__main__':
    main()
