"""Bench transport tests use only private process pipes and local loopback."""
import ast
import base64
import json
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import patch

import device


class Isolation(unittest.TestCase):
    def test_real_state_required(self):
        good = dict(schema="sidevision-maintenance-v1", nonce="a", services={},
                    device={"is_offroad":True, "is_onroad":False})
        device.check_state(good, "a")
        for change in (dict(nonce="b"), dict(schema="unknown"), dict(services=None), dict(services={"carState":{}}),
                       dict(device={}), dict(device={"is_offroad":True, "is_onroad":True}),
                       dict(device={"is_offroad":1, "is_onroad":False}),
                       dict(device={"is_offroad":False, "is_onroad":True})):
            with self.assertRaises(ValueError):
                device.check_state({**good, **change}, "a")

    def test_watchdog_failure_is_latched(self):
        gate = device.Gate()
        with patch.object(device, "offroad", side_effect=TimeoutError):
            with self.assertRaises(ValueError):
                gate.start()
        gate.last = time.monotonic()
        with self.assertRaises(ValueError):
            gate.check()

    def test_uninitialized_and_stale(self):
        gate = device.Gate()
        with self.assertRaises(ValueError):
            gate.check()
        gate.ready.set()
        gate.last = time.monotonic()-1.5
        with self.assertRaises(ValueError):
            gate.check()

    def test_minimal_input(self):
        f = dict(jpeg=b"image", fid=9, gps="location", ctl={"torque": 1.}, car={"speed":17, "angle":.2})
        data, raw = device.decode_frame(device.encode_frame(f))
        self.assertEqual(raw, f["jpeg"])
        self.assertEqual(data["speed"],17)
        self.assertEqual(data["angle"],.2)
        for k in ("ctl", "torque", "gps", "can", "location", "session"):
            self.assertNotIn(k, json.dumps(data))

    def test_worker_scope(self):
        tree = ast.parse(Path(device.__file__).read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for mod in n.names:
                    self.assertNotIn(mod.name.split(".")[0], ["openpilot","cereal","subprocess","can","panda"])
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                self.assertNotIn(n.func.attr, ["write_text","write_bytes","unlink","system","popen","publish"])
                if n.func.attr == "request":
                    self.assertEqual(n.args[0].value, "GET")

    def test_n16_layout(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy only needed for the GPU layout fixture")
        a = np.arange(384*512, dtype=np.int32).reshape(384,512) % 256
        class CV:
            COLOR_BGR2YUV_I420 = 1
            @staticmethod
            def resize(frame, size):
                assert size == (512,256)
                return frame
            @staticmethod
            def cvtColor(frame, mode):
                return a
        out = np.empty((2,6,128,256), np.uint8)
        device.n16_input(CV, None, out)
        np.testing.assert_array_equal(out[0], out[1])
        for j in range(4):
            np.testing.assert_array_equal(out[0,j], a[j%2:256:2,j//2::2])
        np.testing.assert_array_equal(out[0,4:].reshape(-1),a[256:].reshape(-1))


class Wire(unittest.TestCase):
    def setUp(self):
        self.key = secrets.token_bytes(32)

    def test_modified_packet_rejected(self):
        pack = device.packet(self.key,b"image",0,b"data")
        for args in ((self.key,b"image",1,pack), (bytes(32),b"image",0,pack),
                     (self.key,b"ack",0,pack), (self.key,b"image",0,pack[:-1]+b"!")):
            k, role, n, raw = args
            a, b = socket.socketpair()
            with a,b:
                a.sendall(raw)
                a.shutdown(socket.SHUT_WR)
                with self.assertRaises(ValueError):
                    device.receive(b,k,role,n)

    def test_limit_and_truncated(self):
        for payload in (b"", bytes(device.MAX+1)):
            with self.assertRaises(ValueError):
                device.packet(self.key,b"image",1,payload)
        a, b = socket.socketpair()
        with a,b:
            a.sendall(b"partial")
            a.shutdown(socket.SHUT_WR)
            with self.assertRaises(EOFError):
                device.receive(b,self.key,b"image",0)

    def test_ack_result(self):
        errors = []
        a, b = socket.socketpair()
        with a,b:
            a.settimeout(3)
            b.settimeout(3)
            def worker():
                try:
                    for n in range(20):
                        raw = device.receive(a,self.key,b"image",n)
                        state, _ = device.decode_frame(raw)
                        a.sendall(device.packet(self.key,b"ack",n,b"ok"))
                        a.sendall(device.packet(self.key,b"result",n,json.dumps(device.preview(state)).encode()))
                except Exception as e:
                    errors.append(e)
            t = threading.Thread(target=worker)
            t.start()
            for n in range(20):
                f = dict(fid=n+100, jpeg=b"a"*45000)
                res = device.roundtrip(b, self.key, n, device.encode_frame(f))
                self.assertGreaterEqual(res["total_ms"],res["usb_ms"])
                self.assertEqual(res["source"],n+100)
            t.join(timeout=2)
        self.assertFalse(errors)
        self.assertFalse(t.is_alive())

    @unittest.skipUnless(sys.platform.startswith("linux"), "Remote workers use Linux file descriptors")
    def test_two_linux_processes(self):
        # The fixture binds only loopback. No test mode exists in either deployed worker.
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from urllib.parse import urlparse,parse_qs
        transition = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):
                pass
            def do_GET(self):
                u = urlparse(self.path)
                if u.path != "/api/sidevision/maintenance":
                    self.send_error(404)
                    return
                low = not transition.is_set()
                body = dict(schema="sidevision-maintenance-v1",nonce=parse_qs(u.query)["nonce"][0],
                            services={},device=dict(is_offroad=low,is_onroad=not low))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

        server = HTTPServer(("127.0.0.1",0),Handler)
        t = threading.Thread(target=server.serve_forever,daemon=True)
        t.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        code = Path(device.__file__).read_text("utf8")
        code = code.replace('"192.168.60.1"', '"127.0.0.1"').replace(r"192\.168\.60\.", r"127\.0\.0\.")
        code = code.replace("COMMA, 7000", "COMMA, "+str(server.server_port))
        code = code.replace("address = usb_ip()", 'address = "127.0.0.2"')
        workers = []
        def send(p, value):
            p.stdin.write(json.dumps(value).encode()+b"\n")
            p.stdin.flush()
        def start(role, **cfg):
            p = subprocess.Popen([sys.executable, "-B", "-u", "-c", code],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            workers.append(p)
            send(p, dict(key=self.key.hex(),role=role,mode="link",**cfg))
            data = json.loads(p.stdout.readline())
            self.assertTrue(data.get("ready"),data)
            return p, data
        try:
            jet, cfg = start("jetson")
            com, _ = start("comma",ip=cfg["ip"],port=cfg["port"])
            for i in range(50):
                f = dict(fid=i+1000, car={"speed":11.5}, jpeg=b"z"*32000,cutin=i==3)
                send(com,dict(seq=i,fid=f["fid"],frame=base64.b64encode(device.encode_frame(f)).decode()))
                ans = json.loads(com.stdout.readline())
                self.assertEqual(ans["preview"]["source"],f["fid"])
                self.assertEqual(ans["preview"]["status"],"entry" if i==3 else "unavailable")
                self.assertIn("ram",ans["jetson"])
                self.assertIn("ram",ans["comma"])
                self.assertGreaterEqual(ans["total_ms"],ans["usb_ms"])
            transition.set()
            jet.wait(4)
            com.wait(4)
            self.assertEqual(json.loads(jet.stdout.readline())["error"], "offroad_required")
        finally:
            for p in workers:
                if p.poll() is None:
                    p.terminate()
                p.wait(3)
                for stream in (p.stdin,p.stdout,p.stderr):
                    stream.close()


if __name__ == "__main__":
    unittest.main()
