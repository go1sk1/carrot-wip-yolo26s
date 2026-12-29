"""Local Android emulator fixture. This process never touches the device's private files."""
import base64
import hashlib
import json
from pathlib import Path
import sys

from aiohttp import web

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'openpilot/selfdrive/turnlab/tests'))
import viewer_fixture


def app():
    result = viewer_fixture.app()
    older,latest = 'a'*64,'b'*64
    pending = None
    current = older
    queued = None
    ticket = None
    parked = False
    ready = True
    public = None
    description = None
    enrollment = None

    async def models(request):
        nonlocal pending,current,ready,description,latest,queued,ticket
        if request.headers.get('Origin') != 'http://'+request.host:
            raise web.HTTPForbidden()
        data = await request.json()
        base = {'protocol':'carrot-turnlab-models-v1'}
        action = data['action']
        if enrollment:
            base.update(cloud=True,binding=None)
            if action=='bind':
                if enrollment=='drive':
                    return web.json_response(dict(base,error='park_required'))
                key=base64.b64decode(data['key'],validate=True)
                pending='phone'
                return web.json_response(dict(base,ticket='f'*32,display=enrollment,
                                              fingerprint=hashlib.sha256(key).hexdigest(),expires_in=60))
            if action in ('cancel','bindconfirm'):
                assert pending=='phone' and data['ticket']=='f'*32
                pending=None
                if action=='cancel':
                    return web.json_response(dict(base,cancelled=True))
                # Never issue actual credentials from the loopback test.
                return web.json_response(dict(base,error='expired' if enrollment=='drive' else 'wrong_code'))
        if action in ('prepare','authorize'):
            assert data['on_reboot'] is True
        if action=='reboot':
            if not ticket or data['ticket']!=ticket:
                return web.json_response(dict(base,error='expired'))
            ticket=None
            if not parked:
                return web.json_response(dict(base,error='offroad'))
            current,queued=queued,None
            return web.json_response(dict(base,reboot_requested=True))
        if public:
            from cryptography.hazmat.primitives import hashes,serialization
            from cryptography.hazmat.primitives.asymmetric import padding
            base.update(binding=hashlib.sha256(public).hexdigest(),cloud=True)
            if action=='authorize':
                assert data['key']==base['binding'] and data['revision']==current
                pending=data['target']
                return web.json_response(dict(base,ticket='d'*32))
            if action=='signed':
                packet=base64.b64decode(data['packet'],validate=True)
                challenge='\n'.join(('carrot-select-v1','d'*32,current,pending,hashlib.sha256(packet).hexdigest()))
                serialization.load_der_public_key(public).verify(base64.b64decode(data['signature']),
                    challenge.encode(),padding.PKCS1v15(),hashes.SHA256())
                if ready:
                    commit,_,header,_=packet.split(b'\n',3)
                    description=dict(json.loads(header),commit=commit.decode())
                    assert pending==description['id']
                    latest=pending
                else:
                    assert pending in (older,latest) and not packet
                queued,pending,ready=pending,None,False
            elif action!='list':
                return web.json_response(dict(base,error='pair_required'))
        if action=='prepare':
            if data['target'] not in (older,latest) or data['revision']!=current or (data['target']==current and not queued):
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
            queued = target
            ready = False
        if action in ('confirm','signed'):
            if queued==current:
                queued=None
            ticket='e'*32 if queued else None
            base['reboot_ticket']=ticket
        rows = [dict(id=latest,ms=1798427700000,approved=True,available=True,legacy=False),
                dict(id=older,ms=1798415160000,approved=True,available=True,legacy=True)]
        pc = dict(id=latest,format=5,ms=1798427700000,drives=3,turns=15,courses=1200,paired=546,bytes=514571,
                  commit='c'*40,training=dict(views=353819,epochs=115,frames=319619,holdout=144,
                      left=8,right=7,lateral3=[0.665,0.644],wheel1=[16.262,15.865],virtual3=[1.938,1.836]),
                  comparison=dict(previous=older,before=1.53,after=1.48))
        if description:
            pc=description
        rows[0].update(bytes=pc['bytes'],details=pc)
        rows[1].update(bytes=487344)
        return web.json_response(dict(base,current=current,queued=queued,latest=older if ready else latest,assisted=True,
                                      pc=pc if ready and not public else None,models=rows[1:] if ready else rows,revision=current))

    async def reset(_request):
        nonlocal current,pending,ready,public,description,latest,queued,ticket,parked,enrollment
        current,pending,ready=older,None,True
        enrollment=None
        queued,ticket,parked=None,None,False
        latest,public,description='b'*64,None,None
        return web.json_response({'fixture':True})
    async def paired(request):
        nonlocal public,ready
        await reset(request)
        public=base64.urlsafe_b64decode(request.match_info['key'])
        if request.query.get('history'):
            ready=False
        return web.json_response({'fixture':True})
    async def power(request):
        nonlocal parked,current,queued,ticket
        if request.match_info['mode']=='parked':
            parked=True
        elif request.match_info['mode']=='restart' and queued:
            current,queued,ticket=queued,None,None
        return web.json_response(dict(current=current,queued=queued,parked=parked))
    async def enroll(request):
        nonlocal enrollment
        enrollment=request.match_info['mode']
        return web.json_response(dict(fixture=True))
    result.router.add_get('/__fixture/enroll/{mode:park|offroad|drive}',enroll)
    result.router.add_get('/__fixture/power/{mode}',power)
    result.router.add_get('/__fixture/paired/{key}',paired)
    result.router.add_post('/api/turnlab/models',models)
    result.router.add_get('/__fixture/reset',reset)
    return result


if __name__=='__main__':
    web.run_app(app(),host='127.0.0.1',port=7000)
