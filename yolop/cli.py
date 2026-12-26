from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path

from .config import Config


def main(argv=None):
    parser = argparse.ArgumentParser(prog="yolop-project")
    sub = parser.add_subparsers(dest="command", required=True)
    key = sub.add_parser("keygen")
    key.add_argument("--output", required=True)
    show = sub.add_parser("config")
    show.add_argument("--config")
    build = sub.add_parser("build-engine")
    build.add_argument("--onnx", required=True)
    build.add_argument("--sha256", required=True)
    build.add_argument("--output", required=True)
    for name in ("serve", "jetson", "comma"):
        p = sub.add_parser(name)
        p.add_argument("--config")
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--port", type=int, default=7028 if name == "comma" else 8792)
        if name != "serve":
            p.add_argument("--key", required=True)
        if name == "jetson":
            p.add_argument("--comma", default="192.168.60.1")
            p.add_argument("--comma-port", type=int, default=7028)
            p.add_argument("--engine", required=True)
            p.add_argument("--calibration", required=True)
        if name == "comma":
            p.add_argument("--result", default="/dev/shm/yolop-result.json")
    args = parser.parse_args(argv)
    if args.command == "keygen":
        from .protocol import create_key
        create_key(args.output)
        return
    if args.command == "build-engine":
        from .tensorrt_backend import build_engine
        print(json.dumps(build_engine(args.onnx, args.output, args.sha256), indent=2))
        return
    cfg = Config.load(args.config)
    if args.command == "config":
        print(json.dumps(cfg.to_dict(), indent=2))
        return
    if args.command == "comma":
        from .comma_source import CommaSource
        from .protocol import load_key
        from .relay import Relay, make_server
        owner = Path("/dev/shm/yolop-owner.json") if args.host == "192.168.60.1" else None
        profile = Path("/data/yolop-project/calibration.json")
        approval = json.loads(profile.read_bytes()) if owner and profile.is_file() else None
        relay = Relay(cfg, args.result, args.config, application_path="/dev/shm/yolop-application.json",
                      owner_path=owner, approved_profile=approval)
        source = CommaSource(relay)
        server = make_server(relay, load_key(args.key), (args.host, args.port))
        relay.invalidate()
        thread = threading.Thread(target=source.run, daemon=True)
        thread.start()
        try:
            server.timeout = .5
            while thread.is_alive():
                server.handle_request()
            raise RuntimeError("comma camera source stopped")
        finally:
            source.stop.set()
            relay.invalidate()
            if owner is not None:
                owner.unlink(missing_ok=True)
            server.server_close()
        return
    from .viewer import ViewerState, make_viewer
    state = ViewerState(cfg)
    server = make_viewer(state, (args.host, args.port))
    if args.command == "serve":
        try:
            server.serve_forever()
        finally:
            server.server_close()
        return
    from .wide_pose import WidePose
    from .protocol import load_key
    from .tensorrt_backend import TensorRTBackend, select_engine
    from .transport import Client, Worker
    from .vision import Perception
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    backend = TensorRTBackend(select_engine(args.engine))
    # Initialize TensorRT buffers before subscribing to live camera traffic.
    backend(np.zeros(backend.shape, np.float32))
    alignment = WidePose(args.calibration)
    perception = Perception(backend, {"wide": alignment.base}, cfg)
    perception.alignment = alignment
    state.update(alignment=alignment.report(), segmentation_only=backend.segmentation_only)
    client = Client(args.comma, args.comma_port, load_key(args.key))
    from .turn_records import TurnRecorder
    recorder = TurnRecorder().start()
    worker = Worker(cfg, perception, client, state, settings_path=args.config, recorder=recorder)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        worker.run()
    except KeyboardInterrupt:
        pass
    finally:
        worker.stop.set()
        recorder.close()
        server.shutdown()
        server.server_close()
        backend.close()
