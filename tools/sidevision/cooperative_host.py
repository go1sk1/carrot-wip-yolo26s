"""Run the unchanged Carrot server with opt-in primary-priority GPU scheduling."""
import os
from pathlib import Path
import runpy
import sys
import threading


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
        active.request = (self, msg.seq)
        try:
            return schedule.run(lambda:original(self, loaded, msg))
        finally:
            active.request = None

    def reply(self, msg_type, seq, parts=(), flags=0):
        req = getattr(active, 'request', None)
        if (req is not None and req[0] is self and req[1] == seq
                and msg_type == protocol.Msg.INFER_RESP and len(parts) >= 2):
            # In the pinned source this point follows synchronous engine.run,
            # the complete output checks and queue feedback. No CUDA follows.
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
        from tools.sidevision.cooperative import load_config
        from tools.sidevision.gpu_schedule import PrimarySchedule
        config=load_config(addon,verify_models=True)
        if not config:raise ValueError('Cooperative observation is disabled')
        sys.path[:0]=[str(root/'tools/jetlink'),str(root/'third_party/jetlink'),str(root)]
        from jetlink.server.session import Session
        schedule=PrimarySchedule('/run/carrot-jetlink',identity=config['identity'])
        from tools.sidevision.driving_models import SOURCES
        from jetlink import protocol
        install_schedule(Session, protocol, schedule, config['sources'] == SOURCES)
    except Exception as error:
        print('Sidevision scheduling unavailable; starting original server: '+str(error),flush=True)
        os.execv(sys.executable,[sys.executable,str(server),*sys.argv[1:]])
    sys.argv=[str(server),*sys.argv[1:]]
    runpy.run_path(str(server),run_name='__main__')


if __name__=='__main__':main()
