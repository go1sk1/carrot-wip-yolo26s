"""Local Android emulator fixture. This process never touches the device's private files."""
from pathlib import Path
import sys

from aiohttp import web

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'openpilot/selfdrive/turnlab/tests'))
import viewer_fixture


def app():
    result = viewer_fixture.app()
    older,latest = 'a'*64,'b'*64
    pending = None
    current = latest

    async def models(request):
        nonlocal pending,current
        if request.headers.get('Origin') != 'http://'+request.host:
            raise web.HTTPForbidden()
        data = await request.json()
        base = {'protocol':'carrot-turnlab-models-v1'}
        action = data['action']
        if action=='prepare':
            if data['target'] not in (older,latest) or data['revision']!=current or data['target']==current:
                return web.json_response(dict(base,error='outdated'))
            pending = data['target']
            return web.json_response(dict(base,ticket='c'*32,expires_in=60))
        if action in ('cancel','confirm'):
            target,pending = pending,None
            if not target or data['ticket'] != 'c'*32:
                return web.json_response(dict(base,error='expired'))
            if action=='cancel':
                return web.json_response(dict(base,cancelled=True))
            if data['code']!='012345':
                return web.json_response(dict(base,error='wrong_code'))
            current = target
        rows = [dict(id=latest,ms=1798427700000,approved=True,available=True,legacy=False),
                dict(id=older,ms=1798415160000,approved=True,available=True,legacy=True)]
        return web.json_response(dict(base,current=current,latest=latest,assisted=True,models=rows,revision=current))

    async def reset(_request):
        nonlocal current,pending
        current,pending=latest,None
        return web.json_response({'fixture':True})
    result.router.add_post('/api/turnlab/models',models)
    result.router.add_get('/__fixture/reset',reset)
    return result


if __name__=='__main__':
    web.run_app(app(),host='127.0.0.1',port=7000)
