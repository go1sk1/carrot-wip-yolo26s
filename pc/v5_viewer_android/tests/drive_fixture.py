"""Loopback-only synthetic trajectory with higher-frequency publications for the receipt exercise."""
import math
import time
from aiohttp import web

last=0
epoch=time.monotonic_ns()//10_000_000*10_000_000


async def state(request):
    global last
    now=time.monotonic_ns()
    t=now//10_000_000*10_000_000
    since=max(t-200_000_000,last)
    last=t
    frame=(t-epoch)//50_000_000+1000
    stamp=epoch+(frame-1000)*50_000_000-30_000_000
    active=(frame//80)%2==1
    events=dict(at_ns=t,schema=1,limited=[],carState=[],carControl=[],controlsState=[],carOutput=[])
    native=[[k*2.5,.004*(k*2.5)**2] for k in range(1,7)]
    proposed=[[x,y+.075*math.sin(math.pi*x/17)**2] for x,y in native]
    for k in range(since+10_000_000,t+1,10_000_000):
        events['carState'].append([k,5.,.0,-65.,.0,-.04,.0,.1,False,False,False,False,False,True,True,False,False])
        events['carControl'].append([k,True,True,True,.008,.15,-65.,0.])
        events['carOutput'].append([k,.008,.15,31,-65.,0.])
        r=[k,.0081 if active else .008,.008,active,'control_target' if active else 'ready']
        if active:r.extend([frame,stamp,.008,.0001,.075,1,1,0,True,'a'*64])
        events['controlsState'].append(r)
    return web.json_response(dict(protocol='carrot-turnlab-view-v1',fixture=True,boot='synthetic-drive',
            enabled=True,state='applied' if active else 'proposal',reason='shadow',age_ms=65,valid_for_ms=210,
            applied_for_ms=95 if active else 0,vehicle=dict(speed_kph=18.,steering_deg=-65.,lat_active=True,override=False),
            data=dict(frame=frame,source='cd210',model_ns=stamp,capture_ns=stamp-30_000_000,native=native,proposed=proposed,
                proposal=1,side=1,peak_m=.075,indicator=0,direction_inferred=True,reason='shadow',weight='a'*64),
            events=events,comparison=dict(guide=1,candidate_queued=True,inputs=None,mpc=None)))


async def info(request):
    return web.json_response(dict(protocol='carrot-turnlab-view-v1',page='/turnlab/',read_only=True))


if __name__=='__main__':
    app=web.Application()
    app.router.add_get('/api/turnlab/info',info);app.router.add_get('/api/turnlab/state',state)
    web.run_app(app,host='127.0.0.1',port=7000,print=None)
