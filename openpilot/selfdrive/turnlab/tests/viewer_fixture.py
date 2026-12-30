"""Loopback-only, explicitly labelled synthetic display fixtures. Never imports messaging."""
import argparse
import importlib.util
from pathlib import Path
import time

from aiohttp import web

from openpilot.selfdrive.turnlab import viewer
import test_assist


def app():
    fixture=Path(__file__).resolve().parents[2]/'carrot/server/features/turnlab.py'
    spec=importlib.util.spec_from_file_location('turnlab_fixture_routes',fixture)
    routes=importlib.util.module_from_spec(spec);spec.loader.exec_module(routes)
    result=web.Application();routes.register(result)
    state={'mode':'proposal','requests':0,'frozen':None}
    class Feed:
        def snapshot(self):
            state['requests']+=1
            now=time.monotonic_ns()
            if state['mode']=='error':raise web.HTTPServiceUnavailable()
            if state['mode']=='frozen' and state['frozen']:
                output=dict(state['frozen']);age=(now-output['data']['capture_ns'])/1e6
                output.update(age_ms=round(age),valid_for_ms=max(0,int(300-age)))
                return output
            cfg,rec,_,_=test_assist.fixture(1,1,20/3.6)
            capture=now-60_000_000;rec.update(capture_ns=capture,model_ns=capture,published_ns=now-30_000_000,
                                          decision_ns=now-10_000_000,frame=int(now//50_000_000))
            rec.update(indicator=0,turn_side=1,direction_inferred=True,yaw_rate=.15,model_curvature=.01)
            data=viewer.paired(dict(schema=1,boot='synthetic-fixture',record=rec),cfg,'synthetic-fixture',now,'cd210')
            output=dict(protocol=viewer.PROTOCOL,fixture=True,boot='synthetic-fixture',enabled=True,
                        state='applied' if state['mode']=='applied' else 'proposal',reason='shadow',
                        age_ms=60,valid_for_ms=240,applied_for_ms=100,data=data,
                        vehicle=dict(speed_kph=20.,steering_deg=-65.,lat_active=state['mode']!='idle',override=False))
            if state['mode']=='road':
                # Older devices supplied both identical paths when evidence was missing.
                data.update(proposed=data['native'],proposal=0,peak_m=0.,reason='road',
                            side=-1,indicator=-1,direction_inferred=False)
                output.update(state='native',reason='road')
                output['vehicle'].update(left=True,right=False)
            state['frozen']=output
            if state['mode']=='waiting':output.update(state='waiting',data=None,reason='model',valid_for_ms=0)
            return output
    result['turnlab_view_feed']=Feed()
    async def mode(request):
        name=request.match_info['mode']
        if name not in ('proposal','applied','waiting','error','frozen','idle','road'):raise web.HTTPNotFound()
        state['mode']=name
        return web.json_response({'fixture':True,'mode':name})
    async def stats(request):return web.json_response(dict(requests=state['requests'],mode=state['mode'],fixture=True))
    async def index(request):return web.Response(text='<html><title>CarrotPilot</title><a href="/turnlab/">v5 경로 비교</a></html>',content_type='text/html')
    result.router.add_get('/__fixture/mode/{mode}',mode);result.router.add_get('/__fixture/stats',stats)
    result.router.add_get('/',index)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=7000)
    args=parser.parse_args();web.run_app(app(),host='127.0.0.1',port=args.port,print=None)
