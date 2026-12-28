"""Local read-only comparison page, available without Jetson or a camera stream."""
from pathlib import Path

from aiohttp import web

from openpilot.selfdrive.turnlab.viewer import Feed,PROTOCOL

ASSETS=Path(__file__).resolve().parents[3]/'turnlab'


async def info(request):
    return web.json_response(dict(protocol=PROTOCOL,page='/turnlab/',read_only=True),
                             headers={'Cache-Control':'no-store'})


async def state(request):
    feed=request.app.get('turnlab_view_feed')
    if feed is None:
        feed=Feed();request.app['turnlab_view_feed']=feed
    return web.json_response(feed.snapshot(),headers={'Cache-Control':'no-store'})


async def page(request):
    return web.FileResponse(ASSETS/'viewer.html',headers={'Cache-Control':'no-store',
        'Content-Security-Policy':"default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'self'"})


async def asset(request):
    name=request.match_info['name']
    if name not in ('viewer.mjs','viewer.css'):
        raise web.HTTPNotFound()
    response=web.FileResponse(ASSETS/name,headers={'Cache-Control':'no-store'})
    response.content_type='text/javascript' if name.endswith('.mjs') else 'text/css'
    return response


def register(app):
    app.router.add_get('/api/turnlab/info',info)
    app.router.add_get('/api/turnlab/state',state)
    app.router.add_get('/turnlab/',page)
    app.router.add_get('/turnlab/assets/{name}',asset)
