"""Read-only viewer discovery, announced only on the existing private USB link."""
import asyncio
from ipaddress import IPv4Address
import json

from aiohttp import web
from openpilot.common.sidevision_viewer import USB_NETWORK, ViewerRegistry


def is_usb_peer(remote, local):
  try:
    address = IPv4Address(remote)
    return local == "192.168.60.1" and address in USB_NETWORK and address not in (
      USB_NETWORK.network_address, USB_NETWORK.broadcast_address, IPv4Address("192.168.60.1"))
  except (ValueError, TypeError):
    return False


async def bounded_body(request):
  data = bytearray()
  async for chunk in request.content.iter_chunked(1024):
    data.extend(chunk)
    if len(data) > 4096:
      raise web.HTTPRequestEntityTooLarge(max_size=4096, actual_size=len(data))
  return data


def register(app):
  registry = ViewerRegistry()

  async def status(request):
    return web.json_response(registry.snapshot(), headers={"Cache-Control": "no-store"})

  async def announce(request):
    local = request.transport.get_extra_info("sockname") if request.transport else None
    if not is_usb_peer(request.remote, local[0] if local else None):
      raise web.HTTPForbidden(text="Viewer announcements require the private USB link")
    if request.content_type != "application/json":
      raise web.HTTPBadRequest(text="JSON required")
    try:
      body = await asyncio.wait_for(bounded_body(request), timeout=2)
      registry.receive(json.loads(body))
    except (ValueError, UnicodeError, TypeError, asyncio.TimeoutError):
      raise web.HTTPBadRequest(text="Invalid viewer announcement") from None
    return web.json_response({"ok": True}, headers={"Cache-Control": "no-store"})

  app.router.add_get("/api/sidevision/viewer", status)
  app.router.add_post("/api/sidevision/viewer", announce)
