"""PC-only steering timing and hybrid comparison. No control interface."""
from __future__ import annotations

import csv

import numpy as np
import turn_scene
from trajectory import TIMES


STEP_DEG = 5.
GAP_DEG = 10.
CANDIDATE = '회전 부족 후보'
KEEP = '기본 유지'
UNKNOWN = '비교 보류'


def movements(start, wheel):
    """Describe each half-second, including release through centre."""
    result=[]
    for target in wheel:
        delta = abs(target)-abs(start)
        if start*target<0 and min(abs(start),abs(target))>=STEP_DEG:
            action='방향 전환'
        elif delta>=STEP_DEG:
            action='감기'
        elif delta<=-STEP_DEG:
            action='풀기'
        else:
            action='유지'
        result.append(dict(action=action,delta=round(float(target-start),2)))
        start=target
    return result


def compare(hybrid, manual, fold, x, scene, base, prediction):
    """Diagnostic at two consecutive forecast horizons, independent of truth.

    Manual logs have no active steering request. The synchronized model
    forecast is a reference only. A missing comparison never yields a gap.
    """
    def skip(reason):
        return dict(status=UNKNOWN,reason=reason)
    def keep(reason):
        return dict(status=KEEP,reason=reason)
    if not manual or not fold or prediction is None:
        return skip('주행 분리 검증 필요')
    if not hybrid:
        return skip('기본 브랜치 미확인')
    if (base is None or len(base)<2 or len(prediction)<2 or
            not np.isfinite([base[:2],prediction[:2]]).all()):
        return skip('동시 기록 또는 환산각 부족')
    if (not np.isfinite(scene).all() or scene[2]!=1 or scene[6] not in (1,3)
            or not .2<=scene[5]<=1 or not 0<=scene[7]<=.2):
        return skip('가감속 또는 양쪽 도로 관측 부족')
    # Inputs have right-positive yaw/steer. Reference and prediction are left-positive.
    side = np.sign(-x[10])
    if (not np.isfinite(x[:12]).all() or not 1.<=x[8]<=50./3.6 or abs(x[10])<GAP_DEG
            or -side*x[9]<.05 or side*scene[3]<.0015 or side*scene[4]<0):
        return keep('회전 방향 또는 속도 조건 미충족')
    current = -side*x[10]
    baseline = side*np.asarray(base[:2])
    driver = side*np.asarray(prediction[:2])
    if min(baseline)<GAP_DEG or min(driver)<GAP_DEG:
        return keep('방향 불일치 또는 작은 각도')
    if (current+side*x[6]<=-STEP_DEG or np.any(np.diff(np.r_[current,driver])<=-STEP_DEG)
            or driver[-1]<current):
        return keep('핸들 복귀 중 또는 복귀 예상')
    gap=driver-baseline
    if np.any(gap<GAP_DEG):
        return keep('지속적인 부족 근거 없음')
    return dict(status=CANDIDATE,reason='같은 방향의 각도 차이가 두 시점 모두 기준 이상',
                gap=[round(float(a),2) for a in gap])


def describe(s):
    a,b,measured,near,far,q,source,age = s['scene']
    angles = s['wheel_predictions']
    prediction = angles['fusion']
    anchor = float(-s['x'][10])
    decision = compare(s.get('hybrid',False),s['manual'],s['fold'],s['x'],s['scene'],
                       angles.get('comma'),prediction)
    # Assess a flag only after it has been produced. Never use the actual
    # manoeuvre direction, time from entry or future measurement in compare().
    if decision['status']==CANDIDATE:
        actual,base = s['wheel_deg'][:2],angles['comma'][:2]
        decision['confirmed'] = bool(np.all(np.sign(anchor)*(actual-base)>=GAP_DEG))
    return dict(accel=round(float(a),3),earlier=round(float(b),3),measured=bool(measured),
                source=turn_scene.SOURCES[int(source)],quality=round(float(q),3),
                age_ms=round(float(age*1000),1) if q else None,
                near=round(float(near),6) if q else None,far=round(float(far),6) if q else None,
                anchor=round(anchor,2),hybrid=bool(s.get('hybrid')),decision=decision,
                predicted=movements(anchor,prediction),actual=movements(s['wheel_now'],s['wheel_deg']))


def summarize(samples):
    rows=[s['review'] for s in samples]
    checked=[s['review'] for s in samples if s['fold']]
    flagged=[r for r in checked if r['decision']['status']==CANDIDATE]
    agreement=[sum(r['predicted'][i]['action']==r['actual'][i]['action'] for r in checked)
               for i in range(len(TIMES))]
    return dict(branch=turn_scene.BRANCH,frames=len(rows),held_out=len(checked),
                hybrid=sum(r['hybrid'] for r in rows),measured=sum(r['measured'] for r in rows),
                geometry=sum(r['near'] is not None for r in rows),
                sources={name:sum(r['source']==name for r in rows) for name in turn_scene.SOURCES},
                step_deg=STEP_DEG,gap_deg=GAP_DEG,step_agreement=agreement,
                candidates=len(flagged),confirmed=sum(r['decision']['confirmed'] for r in flagged),
                kept=sum(r['decision']['status']==KEEP for r in checked),
                unknown=sum(r['decision']['status']==UNKNOWN for r in checked),
                reference='modelV2 equivalent steering, not controller output',control=False)


def export(out, info, samples):
    ids={r['key']:r['id'] for r in info['records']}
    with (out/'감기풀기.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['회전 번호','광각 프레임','진입 기준 초','검증 그룹','속도 km/h','최근 가속도 m/s²',
                         '이전 가속도 m/s²','가감속 출처','도로 기준','곡률 신뢰도','관측 경과 ms',
                         '2~12m 곡률 1/m','6~20m 곡률 1/m','구간 끝 초','실측 동작','실측 변화 °',
                         '결합 동작','결합 변화 °','실측 핸들각 °','결합 핸들각 °','기본 모델 환산 °',
                         'hybrid 확인','프레임 판정','판정 사유','부족 후보 차이 °','실측도 두 시점 부족','부호 기준'])
        for s in samples:
            r=s['review']
            d=r['decision']
            for i,horizon in enumerate(TIMES):
                truth,pred=r['actual'][i],r['predicted'][i]
                angle=s['wheel_predictions']['comma'][i]
                writer.writerow([ids[s['key']],s['frame'],s['sec'],s['fold'],s['kph'],r['accel'],r['earlier'],
                                 'aEgo' if r['measured'] else '속도 차분',r['source'],r['quality'],r['age_ms'],
                                 r['near'],r['far'],horizon,truth['action'],truth['delta'],pred['action'],pred['delta'],
                                 round(float(s['wheel_deg'][i]),2),round(float(s['wheel_predictions']['fusion'][i]),2),
                                 round(float(angle),2) if np.isfinite(angle) else None,r['hybrid'],d['status'],d['reason'],
                                 d['gap'][i] if 'gap' in d and i<2 else None,d.get('confirmed'),'좌 + / 우 −'])
