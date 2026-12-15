"""A single outstanding recorded image. Two SSH channels, no installed daemons."""
from __future__ import annotations
import base64
import hashlib
import ipaddress
import json
from pathlib import Path
import secrets
import shlex
import time

import device


def trusted_address(value):
    ip = ipaddress.IPv4Address(value.strip())
    if not any(ip in ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")):
        raise ValueError("젯슨의 로컬 네트워크 IPv4 주소를 입력하세요.")
    return str(ip)


def endpoint(host, user, key_path, confirm, jump=None, port=22):
    import paramiko
    if not Path(key_path).is_file():
        raise ValueError(f"{user} 로그인 키 파일을 선택하세요.")

    class Verify(paramiko.MissingHostKeyPolicy):
        def missing_host_key(self, client, hostname, key):
            fingerprint = base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip("=")
            if not confirm(user, host, fingerprint):
                raise ValueError("기기 지문을 확인하지 않아 연결을 중지했습니다.")

    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(Verify())
    try:
        sock = None
        if jump:
            sock = jump.get_transport().open_channel("direct-tcpip", (host, port), ("127.0.0.1", 0), timeout=8)
        client.connect(host, port=port, username=user, key_filename=str(key_path), timeout=7, auth_timeout=8,
                       banner_timeout=8, channel_timeout=8, allow_agent=False, look_for_keys=False, sock=sock)
        return client
    except BaseException:
        client.close()
        raise


ERRORS = dict(offroad_required="콤마의 오프로드 상태가 유지되지 않거나 확인할 수 없습니다.",
              resource_limit="기기 온도 또는 메모리 여유를 확인하세요.",
              missing_n16="설치된 N16 엔진을 찾지 못했습니다. YOLO 또는 통신만 선택하세요.",
              missing_profile="젯슨의 인식 프로필을 확인할 수 없습니다.",
              no_usb="젯슨과 콤마 사이 USB 네트워크를 확인하세요.",
              FileNotFoundError="기기의 설치 파일이 없습니다. 통신 시험만 선택해 보세요.",
              ModuleNotFoundError="젯슨에서 필요한 인식 모듈을 찾지 못했습니다.",
              ChannelException="젯슨을 통한 콤마 SSH 접속이 허용되지 않았습니다.",
              AuthenticationException="기기에서 SSH 키를 승인하지 않았습니다.",
              BadHostKeyException="저장된 기기 지문과 다릅니다. 연결을 취소했습니다.",
              TimeoutError="기기 응답 시간이 초과되었습니다.")


def reason(exc):
    if isinstance(exc, ValueError) and not isinstance(exc, (json.JSONDecodeError, UnicodeError)):
        return ERRORS.get(str(exc), str(exc)[:135])
    return ERRORS.get(type(exc).__name__, "기기 연결 중단 · "+type(exc).__name__)


class Worker:
    def __init__(self, client, source, config):
        role = config["role"]
        exe = "python3" if role == "comma" else str(device.ROOT/"venv/bin/python")
        if role == "jetson" and config["mode"] == "link":
            exe = "python3"
        command = "exec env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "+exe+" -B -u -c "+shlex.quote(source)
        self.channel = client.get_transport().open_session(timeout=8)
        self.channel.settimeout(10)
        self.channel.exec_command(command)
        self.buffer = bytearray()
        self.send(config)

    def send(self, data):
        self.channel.sendall(json.dumps(data, separators=(",", ":"), allow_nan=False).encode()+b"\n")

    def read(self, timeout, stop):
        deadline = time.monotonic()+timeout
        self.channel.settimeout(.3)
        try:
            while b"\n" not in self.buffer:
                if stop.is_set():
                    raise EOFError()
                if time.monotonic() >= deadline:
                    raise TimeoutError()
                if self.channel.recv_stderr_ready():
                    self.channel.recv_stderr(32768)
                try:
                    part = self.channel.recv(65536)
                except TimeoutError:
                    continue
                if not part:
                    raise EOFError()
                self.buffer.extend(part)
                if len(self.buffer) > 512*1024:
                    raise ValueError("기기의 응답이 너무 큽니다.")
            line, _, self.buffer = self.buffer.partition(b"\n")
            data = json.loads(line)
            if "error" in data:
                raise ValueError(ERRORS.get(data["error"], "기기 시험을 중단했습니다 · "+str(data["error"])[:40]))
            return data
        finally:
            self.channel.settimeout(8)


class Connection:
    def __init__(self, stop):
        self.stop = stop
        self.clients, self.workers = [], []
        self.seq = 0

    def connect(self, opt, confirm, status):
        host = trusted_address(opt["host"])
        key = secrets.token_hex(32)
        mode = opt["mode"]
        source = Path(device.__file__).with_name("device.py").read_text("utf8")
        status("젯슨 SSH 확인 중")
        j = endpoint(host, "jetlink", opt["jetkey"], confirm)
        self.clients.append(j)
        if self.stop.is_set():
            raise EOFError()
        status("USB 경유 콤마 SSH 확인 중")
        c = endpoint(device.COMMA, "comma", opt["comkey"], confirm, j, opt["port"])
        self.clients.append(c)
        if self.stop.is_set():
            raise EOFError()
        status("오프로드 3초 확인 및 시험 준비 중")
        self.jet = Worker(j, source, dict(role="jetson", key=key, mode=mode))
        self.workers.append(self.jet)
        hello = self.jet.read(70, self.stop)
        if hello.get("ready") is not True or hello["mode"] != mode:
            raise ValueError("젯슨이 준비되지 않았습니다.")
        self.com = Worker(c, source, dict(role="comma", key=key, mode=mode, ip=hello["ip"], port=hello["port"]))
        self.workers.append(self.com)
        if self.com.read(10, self.stop).get("ready") is not True:
            raise ValueError("콤마가 준비되지 않았습니다.")
        return ("USB 왕복" if mode == "link" else
                ("N16 부하 · " if mode == "n16" else "")+"YOLO26s"+(" · YOLOP" if hello.get("road") else ""))

    def check(self):
        if any(w.channel.closed or w.channel.exit_status_ready() or w.channel.recv_ready() for w in self.workers):
            if self.jet.channel.recv_ready():
                self.jet.read(1, self.stop)
            if self.com.channel.recv_ready():
                self.com.read(1, self.stop)
            raise ValueError("시험 연결이 끝났습니다. 오프로드 상태와 연결 시간을 확인하세요.")

    def sample(self, frame):
        start = time.monotonic()
        self.com.send(dict(frame=base64.b64encode(device.encode_frame(frame)).decode(), seq=self.seq, fid=frame["fid"]))
        try:
            result = self.com.read(7, self.stop)
        except EOFError:
            if self.jet.channel.recv_ready():
                self.jet.read(1, self.stop)
            raise
        if result.get("seq") != self.seq or result.get("fid") != frame["fid"]:
            raise ValueError("시험 프레임의 순서가 바뀌었습니다.")
        self.seq += 1
        result["pc_ms"] = round((time.monotonic()-start)*1000, 3)
        return result

    def close(self):
        for worker in reversed(self.workers):
            try:
                worker.channel.shutdown_write()
                worker.channel.close()
            except Exception:
                pass
        for client in reversed(self.clients):
            client.close()
