"""One-shot viewer IP discovery when requested by the current Wi-Fi hotspot host."""
import asyncio
from ipaddress import IPv4Address, IPv4Network
import json
import re
import socket
import subprocess

from aiohttp import web

PORT = 48787
MAGIC = b"CARROT_JETSON_VIEWER_V1"
PRIVATE = tuple(map(IPv4Network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")))
USB = IPv4Network("192.168.60.0/24")


def read(args):
    data = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=1.5,
                          check=True).stdout
    if len(data) > 65536:
        raise ValueError("Oversize network status")
    return data.decode("utf-8")


def wifi_link(remote, command=read):
    peer = IPv4Address(remote)
    if peer in USB or not any(peer in block for block in PRIVATE):
        return None
    values = command(["nmcli", "-t", "-e", "no", "-f", "DEVICE,TYPE,STATE", "device", "status"])
    eligible = {p[0] for p in (line.split(":", 2) for line in values.splitlines()[:64])
                if len(p) == 3 and re.fullmatch(r"[a-zA-Z0-9_.-]{1,15}", p[0])
                and p[1] == "wifi" and p[2] in {"connected", "connected (externally)"}}
    if len(eligible) != 1:
        return None
    dev = next(iter(eligible))
    if dev.startswith("-"):
        return None
    # Some iproute2 versions omit "dev" from JSON when it is supplied as a selector.
    # Keep the exact per-route interface and gateway checks using unfiltered output.
    routes = json.loads(command(["ip", "-j", "-4", "route", "show", "default"]))
    if not isinstance(routes, list) or not any(
        r.get("dev") == dev and r.get("dst") == "default" and r.get("gateway") == remote for r in routes
    ):
        return None
    addresses = json.loads(command(["ip", "-j", "-4", "address", "show", "dev", dev]))
    candidates = set()
    for interface in addresses:
        if interface.get("ifname") != dev or interface.get("operstate") != "UP":
            continue
        for entry in interface.get("addr_info", []):
            if entry.get("family") != "inet" or entry.get("scope") != "global" or entry.get("preferred_life_time") == 0:
                continue
            local = IPv4Address(entry["local"])
            prefix = entry["prefixlen"]
            if type(prefix) is not int or not 1 <= prefix <= 30 or local in USB:
                continue
            net = IPv4Network((local, prefix), strict=False)
            if local != peer and peer in net and any(local in block for block in PRIVATE):
                candidates.add(str(local))
    return next(iter(candidates)) if len(candidates) == 1 else None


def send(source, remote):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.settimeout(.5)
        s.bind((source, 0))
        s.sendto(MAGIC, (remote, PORT))


def current_link(remote):
    try:
        return wifi_link(remote)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError):
        return None


def add_routes(app):
    active = None
    busy = False

    async def broadcast(source, remote):
        end = asyncio.get_running_loop().time() + 90
        await asyncio.sleep(2)
        while asyncio.get_running_loop().time() < end:
            if await asyncio.to_thread(current_link, remote) != source:
                break
            try:
                await asyncio.to_thread(send, source, remote)
            except OSError:
                break
            await asyncio.sleep(2)

    async def start(request):
        nonlocal active, busy
        # Custom header prevents cross-site simple POSTs. Do not trust proxy headers.
        if (request.headers.get("X-Carrot-Viewer-Test") != "hotspot-v1" or
                request.headers.get("Origin") != f"{request.scheme}://{request.host}"):
            return web.json_response({"error": "젯슨 설정 화면에서 다시 눌러 주세요."}, status=403)
        if busy or (active is not None and not active.done()):
            return web.json_response({"error": "이미 테스트 중이에요. 앱에서 젯슨 찾기를 눌러 주세요."}, status=409)
        busy = True
        try:
            remote = request.remote or ""
            source = await asyncio.to_thread(current_link, remote)
            local = request.transport.get_extra_info("sockname") if request.transport else None
            if not source or not local or local[0] != source:
                return web.json_response({"error": "핫스팟을 켠 휴대폰에서 젯슨의 핫스팟 IP로 설정 화면을 열어 주세요."}, status=403)
            try:
                await asyncio.to_thread(send, source, remote)
            except OSError:
                return web.json_response({"error": "핫스팟 연결은 확인했지만 테스트 신호를 보내지 못했어요. Wi-Fi 연결을 확인한 뒤 다시 눌러 주세요."}, status=503)
            active = asyncio.create_task(broadcast(source, remote))
            return web.json_response({"seconds": 90})
        finally:
            busy = False

    async def cleanup(_):
        if active and not active.done():
            active.cancel()
            await asyncio.gather(active, return_exceptions=True)

    app.router.add_post("/api/viewer-hotspot/test", start)
    app.on_cleanup.append(cleanup)
