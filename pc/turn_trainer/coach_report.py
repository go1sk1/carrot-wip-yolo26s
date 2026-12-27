"""Static local report. Generated text is always escaped and cannot run as code."""
import csv
from html import escape



NAMES={'all':'전체','left':'좌회전','right':'우회전','below20':'20 km/h 미만','from20':'20 km/h 이상',
       'under85':'85도 미만','85to100':'85~100도','over100':'100도 초과',
       'through30':'평균 30 km/h 이하','over30':'평균 30 초과~50 km/h'}
SPATIAL={'lateral_m':'옆방향','equal_distance_m':'동일 거리','longitudinal_m':'진행 방향','span_m':'공통 길이'}


def write(out,r):
    p=r['plan']
    rows=[]
    for label,models in [('기준',r['baseline']),('후보',r['tuned'])]:
        for name,model in models.items():
            rows.append(('개발용 주행',label,name,model))
    dev_rows=len(rows)
    if r['holdout']:
        for key,label in [('base','기준'),('tuned','후보')]:
            for name,model in r['holdout_models'][key].items():
                rows.append(('별도 주행',label,name,model))
    with (out/'개선비교.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['자료','유형','모델','조건','회전 수','1초 오차 m','2초 오차 m','3초 오차 m',
                    '1초 핸들각 MAE °','2초 핸들각 MAE °','3초 핸들각 MAE °']+
                   [f'{sec}초 {title} m' for title in SPATIAL.values() for sec in (1,2,3)]+
                   [f'{sec}초 {title} 시점' for title in ('같은 방향','반대 방향','반대 부호 전체')
                    for sec in (1,2,3)])
        for group,label,name,row in rows:
            for key,title in NAMES.items():
                w.writerow([group,label,name,title,row[key]['turns'],*(row[key]['errors_m'] or ['']*3),
                            *(row[key].get('wheel_mae_deg') or ['']*3),
                            *[v for k in (*SPATIAL,'same','opposite','opposite_any')
                              for v in (row[key].get(k) or ['']*3)]])

    def table(key,selected):
        body=[]
        for _,kind,model,row in selected:
            cell=row[key]
            values=[]
            for field in ('lateral_m','wheel_mae_deg','equal_distance_m','longitudinal_m','errors_m','span_m'):
                z=cell[field][-1] if cell.get(field) else None
                values.append('—' if z is None else f'{z:.1f}°' if field=='wheel_mae_deg' else f'{z:.3f} m')
            values.extend(str(cell[k][-1]) if cell.get(k) else '—' for k in ('same','opposite'))
            body.append(f'<tr><td>{kind} · {model}</td><td>{cell["turns"]}건</td>'+
                        ''.join(f'<td>{v}</td>' for v in values)+'</tr>')
        return ('<div class="scroll"><table><thead><tr><th>구분 · 3초</th><th>회전</th><th>옆방향</th>'
                '<th>핸들각</th><th>동일 거리</th><th>진행 방향</th><th>위치</th><th>공통 길이</th>'
                '<th>같은 방향</th><th>반대 방향</th>'
                '</tr></thead><tbody>'+''.join(body)+'</tbody></table></div>')

    held=r['holdout']
    if held:
        drives=held['base']['drives']
        changes=[]
        for key,title,unit in [('lateral_m','옆방향','m'),('wheel_mae_deg','핸들각','°'),
                               ('equal_distance_m','동일 거리','m')]:
            values=[held[k]['all'].get(key) for k in ('base','tuned')]
            if all(v and v[-1] is not None for v in values):
                changes.append(title+' '+ ' → '.join(f'{v[-1]:.3f}{unit}' for v in values))
        summary=f'별도 주행 {drives}개 · 3초 오차 변화　'+'　/　'.join(changes)
        details=(f"<p>비교 대상은 기준 {r['reference']}와 재학습 {r['candidate']}입니다.</p>"
                 +table('all',rows[dev_rows:]))
    else:
        summary='별도 검증에는 유효한 주행 3개와 비교 가능한 경로가 필요합니다. 현재는 후보만 저장했습니다.'
        details=''
    dev=r['baseline']['MLP']['drives']
    parts=''.join('<h3>'+NAMES[key]+'</h3>'+table(key,rows[:dev_rows]) for key in ('all','left','right','through30','over30'))
    settings=r['settings']
    m,g=settings['MLP'],settings['CNN+GRU']
    notes=('기존 조향 보조가 포함된 회전 '+str(r['assist'])+'건이 있습니다.' if r['assist'] else
           '조향 보조가 꺼진 기록으로 학습했습니다.')
    page=f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline'">
<title>K5 · AI 분석과 개선 실험</title>
<style>
body{{margin:0;background:#eef4f6;color:#13343e;font:15px/1.7 "Malgun Gothic",sans-serif}}
main{{margin:auto;max-width:920px;padding:16px}}header{{background:#113c45;color:white}}
header main{{display:flex;justify-content:space-between;gap:14px;flex-wrap:wrap}}h1{{font-size:26px;margin:14px 0 6px}}
h2{{font-size:19px;margin:0 0 10px}}h3{{font-size:16px;margin:16px 0 3px}}
section{{margin:14px 0;padding:20px;border:1px solid #dae5e8;border-radius:12px;background:white}}
p{{margin:5px 0;overflow-wrap:anywhere}}small{{color:#506b73}}.scroll{{overflow:auto}}b{{color:#0f746b}}
table{{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}}
th,td{{padding:8px;border-bottom:1px solid #dce6ea}}th{{background:#edf4f6}}tr td:first-child,th:first-child{{text-align:left}}
.banner{{background:#e3f3ef;padding:10px 14px;border-radius:8px}}.tip{{color:#855412;background:#fff3dc;padding:9px}}
</style><header><main><strong>K5 / TURN LAB &nbsp; · &nbsp; AI 분석</strong>{r['when']}</main></header>
<main><h1>{r['status']}</h1><p class="banner">{summary}</p>
<p>원본 모델을 유지했습니다. 후보 네 개는 PC에만 보관하며 젯슨에 전송하거나 적용하지 않습니다.</p>
<section><h2>AI 분석과 제안</h2>
<small>OpenAI Responses API · {escape(r['api_model'])} · {'기존 제안 재사용, 새 호출 없음' if r['reused_plan'] else '새 분석'} ·
원 요청 입력 {int(r['api']['input_tokens']):,} 토큰 · 출력 {int(r['api']['output_tokens']):,} 토큰</small>
<p>{escape(p['analysis'])}</p>
<h3>MLP</h3><p>{escape(p['mlp_reason'])}</p>
<small>은닉 유닛 {m['size']}개 · 학습 {m['steps']}회 · 영상 가중치 {m['vision']}</small>
<h3>CNN+GRU</h3><p>{escape(p['gru_reason'])}</p>
<small>학습 {g['epochs']}에포크 · 학습률 {g['rate']} · 영상 가중치 {g['vision']}</small>
<p class="tip">{notes} AI의 원인 분석은 가설이며 아래 수치는 PC에서 실제로 다시 학습해 측정한 값입니다.</p></section>
<section><h2>따로 남긴 주행에서의 결과</h2>{details}
<p>개발용 주행에서 3초 옆방향·핸들각·동일 거리 오차의 순위 합이 가장 작은 모델을 각 설정에서 고릅니다. 동점은 옆방향, 동일 거리 순으로 비교합니다. 핸들각은 수동 기록에서만 평가합니다. 별도 주행은 선택에 쓰지 않습니다.</p>
<p>옆방향은 실측 이동 방향에 수직인 오차입니다. 동일 거리 오차는 기준과 후보 8개 경로 및 실측이 공통으로 도달한 길이를 10등분해 비교합니다. API 분석 전에는 기준 4개를 사용해 공통 길이가 달라질 수 있습니다.</p>
<small>개발 및 별도 주행에서 각각 3초 주요 오차가 하나 이상 줄어야 합니다. 세 지표와 기존 위치 오차를 전체 1·2·3초와 좌우별 3초에서 확인하고 하나라도 악화되면 개선 판정을 보류합니다.
실측 핸들각과 예측각의 크기가 모두 10° 이상인 시점에서 같은 방향과 반대 방향을 셉니다. 같은 방향이 줄거나 반대 방향이 늘면 개선 판정을 보류합니다. 실측 10° 이상에서 작은 반대 부호도 별도로 확인합니다.
같은 교차로가 다른 주행에 포함될 수 있습니다. 검증 결과가 차량 제어 성능을 보장하지 않습니다.</small></section>
<section><h2>개발용 주행 {dev}개 · 조건별 오차</h2>
<p>주행을 나누어 검증한 값으로 각 회전에 같은 비중을 줍니다. 작을수록 기록에 가깝습니다. 검증할 수 없는 값은 —로 표시합니다.</p>{parts}</section>
<p>차량 MLP는 MLP 설정에서 영상 비중을 0으로 두고, 결합 모델은 두 MLP의 비중을 학습 주행 안에서 정합니다. 수동운전 이력이 있으면 회전 진행량과 핸들 복귀에 따른 경로와 각도도 학습합니다. 네 후보 파일은 검증 후 전체 자료로 다시 학습한 결과입니다. <a href="개선비교.csv">1·2·3초, 속도와 각도별 결과 CSV</a></p>
</main></html>"""
    (out/'개선결과.html').write_text(page,encoding='utf-8')
