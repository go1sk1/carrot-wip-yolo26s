"""Loopback phone test. Use 5 ms each way for local motion and Park, 60 ms for slow links."""
import asyncio
import json
import time
from aiohttp import web

PROTOCOL='carrot-turnlab-view-v1'
HOP=.060


def sample(t):
    stamp=int(t*1e9)
    number=int(t*20)
    model=number*50_000_000
    vehicle=int(t*100)
    data=dict(frame=number,model_ns=model-25_000_000,capture_ns=model-60_000_000,
              source='cd210',native=[[i*5,.01*i] for i in range(1,7)],proposed=None,
              proposal=0,peak_m=0,reason='comparison_waiting')
    v=dict(speed_kph=30+vehicle%100/10,steering_deg=(vehicle%41)-20,lat_active=True,
           override=False,stamp_ns=vehicle*10_000_000-10_000_000,valid_for_ms=90-(stamp//1_000_000)%10)
    age=60+(stamp-model)//1_000_000
    return dict(protocol=PROTOCOL,boot='synthetic-latency',fixture=True,state='native',
                valid_for_ms=300-age,age_ms=age,applied_for_ms=0,data=data,vehicle=v,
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
        if mode=='snapshot':
            raise web.HTTPNotFound()
        hop=.005 if mode in ('park','motion') else HOP
        await asyncio.sleep(hop)
        begin=time.monotonic()
        response=web.StreamResponse(headers={'Content-Type':'application/x-ndjson'})
        await response.prepare(request)
        log=request.headers.get('X-Turnlab-Journal')=='1'
        fast=mode in ('stream','park','motion','legacy20') and request.headers.get('X-Turnlab-Instruments')=='1'
        realtime=fast and mode!='legacy20' and request.headers.get('X-Turnlab-Meter-Ms')=='10'
        period=.010 if realtime else .020 if fast else .050
        last=None
        try:
            await asyncio.sleep(hop)
            deadline=time.monotonic()
            while time.monotonic()-begin<30:
                t=time.monotonic()-hop
                full=sample(t)
                if mode=='park':
                    full['vehicle'].update(speed_kph=0,steering_deg=-.7,lat_active=False,override=False)
                small={k:v for k,v in full.items() if k not in ('events','comparison')}
                lightweight=fast and last==full['data']['frame']
                last=full['data']['frame']
                if lightweight:
                    small.update(state='instruments',data=None,valid_for_ms=0)
                packet=json.dumps([int((t-begin)*1000),small])+'\n'
                await response.write(packet.encode())
                if log and not lightweight:
                    await response.write((json.dumps(full)+'\n').encode())
                deadline+=period
                now=time.monotonic()
                if deadline<now:
                    deadline=now+period
                await asyncio.to_thread(time.sleep,deadline-now)
        except (ConnectionResetError,ConnectionError):
            pass
        return response

    server.router.add_get('/__fixture/latency/{name:snapshot|stream|classic|park|motion|legacy20}',setup)
    server.router.add_get('/api/turnlab/info',info)
    server.router.add_get('/api/turnlab/state',state)
    server.router.add_get('/api/turnlab/stream',stream)
    return server


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=7000)
    web.run_app(app(),host='127.0.0.1',port=parser.parse_args().port)
