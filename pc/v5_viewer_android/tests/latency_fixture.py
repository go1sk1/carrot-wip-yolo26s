"""Loopback-only phone test. A frame costs 60 ms each way, plus local processing."""
import asyncio
import json
import time
from aiohttp import web

PROTOCOL='carrot-turnlab-view-v1'
HOP=.060


def sample(t):
    stamp=int(t*1e9)
    number=int(t*20)
    data=dict(frame=number,model_ns=stamp-25_000_000,capture_ns=stamp-60_000_000,
              source='cd210',native=[[i*5,.01*i] for i in range(1,7)],proposed=None,
              proposal=0,peak_m=0,reason='comparison_waiting')
    v=dict(speed_kph=30+number%100/10,steering_deg=(number%41)-20,lat_active=True,
           override=False,stamp_ns=stamp-15_000_000,valid_for_ms=85)
    return dict(protocol=PROTOCOL,boot='synthetic-latency',fixture=True,state='native',
                valid_for_ms=240,age_ms=60,applied_for_ms=0,data=data,vehicle=v,
                events=dict(schema=1,at_ns=stamp,carState=[]),comparison=dict(padding='x'*4800))


def app():
    server=web.Application()
    mode='snapshot'

    async def setup(request):
        nonlocal mode
        mode=request.match_info['name']
        return web.json_response(dict(mode=mode))

    async def info(_):
        return web.json_response(dict(protocol=PROTOCOL,read_only=True))

    async def state(_):
        await asyncio.sleep(HOP)
        s=sample(time.monotonic())
        await asyncio.sleep(HOP)
        return web.json_response(s)

    async def stream(request):
        if mode!='stream':
            raise web.HTTPNotFound()
        await asyncio.sleep(HOP)
        begin=time.monotonic()
        response=web.StreamResponse(headers={'Content-Type':'application/x-ndjson'})
        await response.prepare(request)
        log=request.headers.get('X-Turnlab-Journal')=='1'
        try:
            await asyncio.sleep(HOP)
            while time.monotonic()-begin<30:
                t=time.monotonic()-HOP
                full=sample(t)
                small={k:v for k,v in full.items() if k not in ('events','comparison')}
                packet=json.dumps([int((t-begin)*1000),small])+'\n'
                await response.write(packet.encode())
                if log:
                    await response.write((json.dumps(full)+'\n').encode())
                await asyncio.sleep(.05)
        except (ConnectionResetError,ConnectionError):
            pass
        return response

    server.router.add_get('/__fixture/latency/{name:snapshot|stream}',setup)
    server.router.add_get('/api/turnlab/info',info)
    server.router.add_get('/api/turnlab/state',state)
    server.router.add_get('/api/turnlab/stream',stream)
    return server


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=7000)
    web.run_app(app(),host='127.0.0.1',port=parser.parse_args().port)
