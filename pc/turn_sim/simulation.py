"""Paired evaluation at 20 Hz, isolated from the real car and the training process."""
from __future__ import annotations

import base64
import csv
from datetime import datetime
from io import BytesIO
import json
import math
from pathlib import Path
import tempfile
import os

import numpy as np
from PIL import Image
from sim_models import CARROT, ENGINE, COMMA_SHA, FPS, Comma, Learned
from sim_world import (SIZE, WIDTH, APPROACH, RATIO, Route, environment, reset, corner_for,
                       follow, actuator, world_xy)

from turn_feedback import TurnFeedback

VERSION = '1.3.0'
NAMES = {'shared':'같은 장면', 'comma':'콤마 주행', 'before':'재학습 전',
         'learned':'자동학습', 'tracked':'자동학습 보정'}
SIDES = {1:'좌회전', -1:'우회전'}


def snapshot(wide):
    buf = BytesIO()
    Image.fromarray(wide).save(buf,'JPEG',quality=74)
    return base64.b64encode(buf.getvalue()).decode('ascii')


def path_points(position, heading, forecast):
    if forecast is not None:
        return world_xy(position,heading,forecast).round(4).tolist()


def measure(rows, end):
    """Match identical frames and future endpoints, through the connector only."""
    errors = []
    for i,row in enumerate(rows):
        if not (-5 <= row['s'] <= end and i + 3*FPS < len(rows)):
            continue
        if row['comma'] is None or row['learned'] is None:
            continue
        actual = np.array([rows[i+dt*FPS]['xy'] for dt in (1,2,3)])
        err = np.array([np.linalg.norm(np.array(row[k])[1::2]-actual,axis=1)
                        for k in ('comma','learned')])
        row['errors'] = err.round(4).tolist()
        errors.append(err)
    if not errors:
        raise ValueError('세 예측 시점이 모두 있는 비교 표본이 없습니다.')
    return dict(count=len(errors), error=np.mean(errors,axis=0).round(4).tolist())


def trial(env, sign, speed, kind, models, switch, partial, progress, check, preview=None,corner=10.):
    road,wide = reset(env,sign)
    route = Route(env,sign,corner)
    comma,learned = models
    comma.reset()
    learned.reset()
    learned.original = kind=='before'
    last = 0.
    tracker = TurnFeedback(sign) if kind=='tracked' else None
    rows, images = [],[]
    start = None if kind == 'shared' else switch
    status = '시간 초과'
    cancelled = False
    limit = int(FPS*(APPROACH+(route.end-route.start+18)/speed+3))
    for tick in range(limit):
        check()
        if tick % 10 == 0:
            progress(tick/limit, f'{SIDES[sign]}  ·  {NAMES[kind]}   {tick/FPS:.1f}초')
        car = env.agent
        hd = float(car.heading_theta)
        yaw = math.remainder(hd-last,2*math.pi)*FPS
        last = hd
        pos = np.asarray(car.position,dtype=float)
        v = float(car.speed_km_h)/3.6
        steer = float(car.steering * car.max_steering)
        station,dev = route.nearest(pos)
        s = station-route.start
        if kind=='shared' and start is None and (
                (partial and hd*sign >= math.radians(20)) or (not partial and s >= -2.)):
            start = tick
        active = kind!='shared' and tick>=switch
        # A single rising desire pulse. Cancel from measured heading alone,
        # without disclosing the map radius or time to the end of the bend.
        cancelled |= sign*hd>=math.radians(85)
        signal = sign if tick/FPS>=2.5 and not cancelled else 0
        img = wide.perceive(to_float=False)
        narrow = road.perceive(to_float=False)
        c,scene = comma.run(narrow,img,signal)
        a,wheel = learned.run(tick,img,v,yaw,steer*RATIO,signal,scene)
        images.append(snapshot(img))
        target = follow(c if kind=='comma' else a) if active else route.guide(pos,hd,v)
        feedback = None
        if tracker:
            tracker.update(car.velocity,hd,narrow,img)
            if active:
                target,feedback = tracker.command(target,hd,v)
                if feedback:
                    feedback['point'] = world_xy(pos,hd,np.array(feedback['point'])).round(4).tolist()
        rows.append(dict(t=tick/FPS, xy=pos.round(5).tolist(), hd=round(hd,6), kph=round(v*3.6,3),
                         s=round(float(s),4), dev=round(dev,4), signal=signal, active=active,
                         wheel=round(steer*RATIO,2), target=None if target is None else round(target,3),
                         comma=path_points(pos,hd,c), learned=path_points(pos,hd,a), feedback=feedback,
                         predicted_wheel=None if wheel is None else wheel.round(3).tolist()))
        if preview:
            preview(kind,tick,rows,images,route)
        if target is None or v < 1.:
            status = '경로 짧음' if target is None else '저속 중단'
            break
        if dev > 5 or abs(hd) > math.radians(140):
            status = '경로 이탈'
            break
        exit_distance = max(11.,3.2*speed) if kind=='shared' else 10.
        if station >= route.end + exit_distance:
            status = ('진출 완료' if dev <= WIDTH/2 and abs(hd-sign*math.pi/2) < math.radians(15)
                      else '진출 오차')
            break
        throttle = float(np.clip((speed-v)*.8, -1,1))
        _,_,done,truncated,details = env.step([actuator(target,steer)/car.max_steering,throttle])
        if done or truncated:
            status = ('도로 이탈' if details.get('out_of_road') else '충돌' if details.get('crash')
                      else '시간 초과' if truncated else '환경 종료')
            break
    if start is None or start >= len(rows):
        raise ValueError('교차로 진입 전에 시험이 끝났습니다.')
    maximum = max(r['dev'] for r in rows[start:])
    if kind=='shared':
        valid = status=='진출 완료' and maximum<=WIDTH/2
        scores = measure(rows, route.end-route.start) if valid else dict(count=0,error=None)
        scores.update(valid=valid,maximum=maximum)
    else:
        scores = dict(maximum=maximum, outside=round(sum(r['dev']>WIDTH/2 for r in rows[start:])/FPS,2),
                      first_outside=next((r['t'] for r in rows[start:] if r['dev']>WIDTH/2),None),
                      final_heading=round(math.degrees(rows[-1]['hd']),1))
        if tracker:
            fits = [r['feedback'] for r in rows if r['feedback']]
            scores.update(estimated_radius=fits[0]['radius'] if fits else None,
                          observations=fits[0]['samples'] if fits else 0,
                          active=len(rows)-start, supported=len(fits),
                          corrections=sum(abs(f['delta'])>.001 for f in fits))
    turning = [r['kph'] for r in rows if 0<=r['s']<=route.end-route.start]
    scores.update(entry_kph=rows[start]['kph'],turn_min_kph=min(turning,default=None),
                  turn_max_kph=max(turning,default=None))
    result = dict(rows=rows, photos=images, start=start, status=status, scores=scores)
    return result, route


def compare(sign, kph, models, partial, loop, progress, check, live=None, layout='auto'):
    speed = kph/3.6
    corner = corner_for(sign,kph,layout)
    env = environment(sign,speed,corner)
    data = {}
    def preview(kind,tick,rows,images,route):
        live(sign,kind,tick,rows,images,route,data)
    try:
        trained = 'path' in models[1].net
        kinds = (['shared','comma','before','learned'] if trained else
                 ['shared','comma','learned','tracked']) if loop else ['shared']
        for j,kind in enumerate(kinds):
            sync = data.get('shared',{}).get('start')
            data[kind],route = trial(env,sign,speed,kind,models,sync,partial,
                                     lambda f,s:progress((j+f)/len(kinds),s),check,preview if live else None,corner)
            if trained:
                verify_unassisted(data[kind],kind)
            if j:
                for a,b in zip(data['shared']['rows'][:sync+1],data[kind]['rows'][:sync+1],strict=True):
                    if math.dist(a['xy'],b['xy'])>.02 or abs(a['hd']-b['hd'])>.002:
                        raise ValueError('반복 시험의 출발 궤적이 다릅니다.')
        data.update(name=SIDES[sign], sign=sign, radius=round(route.radius,1), kph=kph,
                    entry_x=float(route.center[0,0]+route.start),corner=corner,
                    demand=round(speed**2/route.radius,2),
                    center=route.center[::6].round(3).tolist())
        return data
    finally:
        env.close()


def verify_unassisted(case,kind):
    """Reconstruct every steering target from the recorded raw one-second point."""
    for row in case['rows']:
        if row['feedback'] is not None:
            raise ValueError('재학습 비교에 조향 보정이 사용되었습니다.')
        if not row['active']:
            continue
        c,s = math.cos(row['hd']),math.sin(row['hd'])
        raw = row['comma' if kind=='comma' else 'learned']
        if raw is None:
            if row['target'] is not None:
                raise ValueError('예측 없이 목표 조향이 지정되었습니다.')
            continue
        xy = np.array(raw)
        path = (xy-row['xy'])@np.array([[c,s],[s,-c]])
        expected = follow(path)
        target = row['target']
        if (expected is None)!=(target is None) or (expected is not None and abs(expected-target)>.03):
            raise ValueError('기록된 예측 위치와 실제 목표 조향이 다릅니다.')


def run(choice, onnx, signs, kph, partial, loop, out, progress=lambda f,s:None,check=lambda:None,
        live=None,layout='auto'):
    if not signs or any(sign not in SIDES for sign in signs):
        raise ValueError('방향과 시험 속도를 확인하세요.')
    for sign in signs:
        corner_for(sign,kph,layout)
    progress(0.,'모델 두 개의 SHA-256 확인 중')
    models = Comma(onnx,SIZE),Learned(choice)
    if ('path' in models[1].net)!=(choice.key=='path'):
        raise ValueError('모델 형식과 시험 설정이 다릅니다.')
    meta = dict(version=VERSION,carrot=CARROT,engine=ENGINE,comma_sha256=COMMA_SHA,
                learned_sha256=choice.digest,model=choice.label,file=choice.file.name,
                result=choice.folder.name,status=choice.status,turnlab=choice.version,
                samples=choice.samples,turns=choice.turns, kph=kph, fps=FPS,layout=layout,
                motion='motion' in models[1].net,paired=False,
                retrained=choice.key=='path',parent_sha256=choice.parent_sha256,views=choice.views,
                controller='raw_1s' if choice.key=='path' or not loop else 'raw_and_camera',
                handoff='20° 회전 후' if partial else '교차로 2 m 전', loop=loop)
    scenarios = []
    for i,sign in enumerate(signs):
        check()
        progress(i/len(signs),SIDES[sign]+'  ·  MetaDrive 사거리 준비 중')
        scenarios.append(compare(sign,kph,models,partial,loop,
                                 lambda f,s:progress((i+f)/len(signs),s),check,live,layout))
    check()
    progress(.99,'재생 화면과 비교표 저장 중')
    return save(out,meta,scenarios)


def save(out,meta,scenarios):
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.sim-',dir=out) as temp:
        tmp = Path(temp)
        js = json.dumps(dict(meta=meta,scenarios=scenarios),ensure_ascii=False,
                        allow_nan=False,separators=(',',':')).replace('<','\\u003c')
        page = Path(__file__).with_name('replay.html').read_text(encoding='utf8')
        (tmp/'시뮬레이션.html').write_text(page.replace('/*RUN_DATA*/',js),encoding='utf8')
        summary = {s['name']:{k:dict(result=s[k]['status'],**s[k]['scores']) for k in NAMES if k in s}
                   for s in scenarios}
        roads = {s['name']:{k:s[k] for k in ('radius','entry_x','corner','demand','kph')} for s in scenarios}
        (tmp/'summary.json').write_text(json.dumps(dict(meta=meta,runs=summary,roads=roads),ensure_ascii=False,
                                                   allow_nan=False,indent=2),encoding='utf8')
        with (tmp/'비교.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            w = csv.writer(stream)
            w.writerow(['방향','시험','시각_s','모델로 조향','속도_kmh','위치X_m','위치Y_m','차체각_좌양수_deg',
                        '회전시점부터_m','중심선거리_m','모의핸들각_좌양수_deg','목표앞바퀴각_deg','학습예측핸들각_0.5s_deg']
                       + [f'{m}_{t}초위치오차_m' for m in ('콤마','자동학습') for t in (1,2,3)]
                       + ['관측반경_m','관측수','보정전앞바퀴각_deg','앞바퀴보정량_deg'])
            for scenario in scenarios:
                for key,label in NAMES.items():
                    if key not in scenario:
                        continue
                    if key=='learned' and meta.get('retrained'):
                        label = '재학습 후'
                    for r in scenario[key]['rows']:
                        w.writerow([scenario['name'],label,r['t'],int(r['active']),r['kph'],*r['xy'],
                                    round(math.degrees(r['hd']),3),r['s'],r['dev'],r['wheel'],r['target'],
                                    (r['predicted_wheel'] or [''])[0]] + sum(r.get('errors',[[None]*6]),[])
                                   + [(r['feedback'] or {}).get(k) for k in ('radius','samples','raw','delta')])
        target = out / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        os.rename(tmp,target)
    return target/'시뮬레이션.html'
