"""Static local report. Generated text is always escaped and cannot run as code."""
import csv
from html import escape



NAMES={'all':'전체','left':'좌회전','right':'우회전','below20':'20 km/h 미만','from20':'20 km/h 이상',
       'under85':'85도 미만','85to100':'85~100도','over100':'100도 초과'}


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
                    '1초 핸들각 MAE °','2초 핸들각 MAE °','3초 핸들각 MAE °'])
        for group,label,name,row in rows:
            for key,title in NAMES.items():
                w.writerow([group,label,name,title,row[key]['turns'],*(row[key]['errors_m'] or ['']*3),
                            *(row[key].get('wheel_mae_deg') or ['']*3)])

    def table(key,selected):
        body=[]
        for _,kind,model,row in selected:
            cell=row[key]
            errors=cell['errors_m']
            values=[f'{v:.3f} m' for v in errors] if errors else ['—']*3
            values+=[f'{v:.1f}°' for v in cell['wheel_mae_deg']] if cell.get('wheel_mae_deg') else ['—']*3
            body.append(f'<tr><td>{kind} · {model}</td><td>{cell["turns"]}건</td>'+
                        ''.join(f'<td>{v}</td>' for v in values)+'</tr>')
        return ('<div class="scroll"><table><thead><tr><th>구분</th><th>회전</th><th>1초</th>'
                '<th>2초</th><th>3초</th><th>핸들 1초</th><th>핸들 2초</th><th>핸들 3초</th>'
                '</tr></thead><tbody>'+''.join(body)+'</tbody></table></div>')

    held=r['holdout']
    if held:
        drives=held['base']['drives']
        a=held['base']['all']['errors_m'][-1]
        b=held['tuned']['all']['errors_m'][-1]
        diff='같았습니다' if a==b else f'{abs(a-b):.3f} m '+('작았습니다' if a>b else '컸습니다')
        summary=f'별도 주행 {drives}개에서 후보의 3초 오차가 기준보다 {diff}.' if a!=b else '별도 주행에서 두 모델의 3초 오차가 같았습니다.'
        details=(f"<p>비교 대상은 기준 {r['reference']}와 재학습 {r['candidate']}입니다.</p>"
                 +table('all',rows[dev_rows:]))
    else:
        summary='별도 검증을 위해 유효한 주행 3개가 필요합니다. 현재는 후보만 저장했습니다.'
        details=''
    dev=r['baseline']['MLP']['drives']
    parts=''.join('<h3>'+NAMES[key]+'</h3>'+table(key,rows[:dev_rows]) for key in ('all','left','right'))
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
<p>개발용 주행에서 3초 오차가 가장 작은 기준과 후보를 각각 한 개씩 골랐습니다. 선택 과정에서 이 별도 주행의 오차를 사용하지 않았습니다.</p>
<small>두 자료에서 모두 3초 위치 오차가 줄고 1·2초 및 방향별 3초 오차가 악화되지 않아야 개선으로 표시합니다.
수동 조향의 핸들각 절대 오차도 전체 1·2·3초 및 좌우별 3초에서 증가하면 개선으로 보지 않습니다.
같은 교차로가 다른 주행에 포함될 수 있습니다. 검증 결과가 차량 제어 성능을 보장하지 않습니다.</small></section>
<section><h2>개발용 주행 {dev}개 · 조건별 오차</h2>
<p>주행을 나누어 검증한 값으로 각 회전에 같은 비중을 줍니다. 작을수록 기록에 가깝습니다. 검증할 수 없는 값은 —로 표시합니다.</p>{parts}</section>
<p>차량 MLP는 MLP 설정에서 영상 비중을 0으로 두고, 결합 모델은 두 MLP의 비중을 학습 주행 안에서 정합니다. 네 후보 파일은 검증 후 전체 자료로 다시 학습한 결과입니다. 속도와 각도별 결과는 개선비교.csv에 있습니다.</p>
</main></html>"""
    (out/'개선결과.html').write_text(page,encoding='utf-8')
