"""Run the unchanged Carrot server with opt-in primary-priority GPU scheduling."""
import json
import os
from pathlib import Path
import re
import runpy
import sys
import threading


# The boot helper also runs on preloads without a driving_models module.
# Only the reviewed model files and this exact synchronous Session path
# may hand off before the CPU-only reply. Other hosts retain full locking.
MODELS = frozenset((
    '9fcb367ed46e9da9fb73dfbd6c9ebf73a7fc6457dd5bafcb15b5fd96e816bbcc',  # CD210
    '35976b11be3904eb78e32f7dc55a6abf8e9433ac5aa391a1998f1e9ce001b199',  # Flip Flop
    '6274eb4a3f3eb7ad1ab341d222bbba2ba709b06645dbbd15ac4971d6cb22ab21',  # Light speed
    '01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a',  # N16 Nav
    '909a140019050a9d7f00db22dd4f4085928d2af9474a82244672ddab964f95a8',  # Light speed 2
))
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
    """A rollback or partially installed helper pair keeps the original policy."""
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
    try:
        supported = all(digest(root/TRT/name) == expected for name, expected in BACKEND.items())
    except (OSError, ValueError):
        supported = False
    return version, 'verified' if supported else 'backend_mismatch'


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
        probe = stream_probe(loaded.engine) if getattr(loaded, 'sha256', None) in MODELS else None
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


def main():
    server=Path('/opt/carrot-jetlink/current/tools/jetlink/server.py')
    root=server.resolve().parents[2]
    addon=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(addon))
    try:
        from tools.sidevision.cooperative import digest, load_config
        from tools.sidevision.gpu_schedule import PrimarySchedule
        config=load_config(addon,verify_models=True)
        if not config:raise ValueError('Cooperative observation is disabled')
        sys.path[:0]=[str(root/'tools/jetlink'),str(root/'third_party/jetlink'),str(root)]
        from jetlink.server.session import Session
        schedule=PrimarySchedule('/run/carrot-jetlink',identity=config['identity'])
        from jetlink import protocol
        schedule.host_revision, schedule.handoff_status = handoff_status(addon, root, config, digest)
        install_schedule(Session, protocol, schedule, schedule.handoff_status == 'verified')
    except Exception as error:
        print('Sidevision scheduling unavailable; starting original server: '+str(error),flush=True)
        os.execv(sys.executable,[sys.executable,str(server),*sys.argv[1:]])
    sys.argv=[str(server),*sys.argv[1:]]
    runpy.run_path(str(server),run_name='__main__')


if __name__=='__main__':main()
