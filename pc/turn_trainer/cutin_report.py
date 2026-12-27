"""Local reports and numeric exports. No CDN, scripts, API keys or remote images."""
import csv
from html import escape

import numpy as np
import coach
import cutin_models as models
import cutin_tracks as tracks
from cutin_tracks import LABELS, HORIZONS

GROUP=('학습','개발 검증','별도 평가')
STYLE="""
*{box-sizing:border-box}body{margin:0;background:#f1f5f6;color:#18353c;font:15px/1.65 'Malgun Gothic',sans-serif;word-break:keep-all}
main{max-width:1130px;margin:auto;padding:0 24px 60px}header{background:#123942;color:white;padding:34px 0}
header main{padding-bottom:0}header b{color:#85e3ce;letter-spacing:2px;font-size:13px}h1{font-size:31px;margin:8px 0}
h2{font-size:20px;margin:0 0 10px}h3{font-size:16px}p{margin:6px 0;color:#506870}header p{color:#ccdfdf}
section,article,aside{background:white;border:1px solid #d9e4e6;border-radius:14px;padding:22px 24px;margin:19px 0}
aside{color:#80460d;background:#fff6e5;border-color:#f4deb9}article{margin:0;padding:16px 20px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin:19px 0}
strong{display:block;font-size:26px;color:#00756d}table{font-variant-numeric:tabular-nums;border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}
th,td{text-align:right;padding:9px 11px;border-bottom:1px solid #e1e9eb}th{background:#edf4f5;color:#516972}
td:first-child,th:first-child{text-align:left}tr:hover{background:#eff9f6}.wrap{overflow:auto;margin:12px 0}
a{color:#076860;font-weight:bold;text-decoration-thickness:1px;text-underline-offset:4px}summary{cursor:pointer;font-weight:bold}
em{font-style:normal;background:#d6f4eb;color:#03645e;border-radius:6px;padding:5px 10px;font-weight:bold}
small{font-size:13px;color:#5e737d}.warn{color:#a65a0b}details{max-height:410px;overflow:auto}
"""


def html(path,title,when,body):
    path.write_text(f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>{escape(title)} · K5</title><style>{STYLE}</style><body><header><main>
<b>K5 &nbsp; / &nbsp; TURN LAB &nbsp; + &nbsp; CUT-IN</b><h1>{escape(title)}</h1>
<p>{escape(when)} &nbsp; · &nbsp; PC 녹화 평가 &nbsp; · &nbsp; 차량 전송 없음</p></main></header>
<main>{body}<small>점수는 이 녹화에 한정됩니다. 실제 조향이나 감속에 사용하는 모델이 아닙니다.</small>
</main></body></html>""",encoding='utf-8')


def fmt(value):
    return '—' if value is None else f'{value*100:.1f}%'


def table(head,rows):
    line=lambda v,tag:'<tr>'+''.join(f'<{tag}>{escape(str(t))}</{tag}>' for t in v)+'</tr>'
    return '<div class="wrap"><table><thead>'+line(head,'th')+'</thead><tbody>'+''.join(line(row,'td') for row in rows)+'</tbody></table></div>'


def grid(pairs):
    return '<div class="grid">'+''.join(f'<article>{k}<strong>{v:,}</strong></article>' for k,v in pairs)+'</div>'


def csv_file(path,head,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(head)
        writer.writerows(rows)


def comparison(work,sets):
    labels={'all':'전체','left':'왼쪽','right':'오른쪽','reviewed':'직접 확인'}
    head=['설정','모델','자료','방향','초','진입 적중','비진입 적중','오탐','미탐','재현율','정밀도','F1','브라이어 점수']
    rows=[]
    for label,group in sets:
        for name,info in group.items():
            for k,part in [('holdout','별도 평가'),('dev','개발 검증')]:
                if not info[k]:
                    continue
                for side,sub in labels.items():
                    for m in info[k][side] or []:
                        rows.append([label,name,part,sub,m['seconds'],m['tp'],m['tn'],m['fp'],m['fn'],
                                     m['recall'],m['precision'],m['f1'],m['brier']])
    csv_file(work/'성능비교.csv',head,rows)
    body='<section><h2>진입 시점별 비교</h2><p>예측값이 50% 이상이면 진입으로 셉니다. 한 장면에 시점이 여러 개 있을 수 있습니다. 브라이어 점수는 예측 확률과 실제 표시의 제곱 오차 평균으로, 낮을수록 좋습니다.</p>'
    if not rows:
        body+='<aside>평가할 다른 주행이 부족합니다. 점수를 매기지 않았습니다.</aside>'
    elif any(r[2]=='별도 평가' and r[3]=='전체' and r[4]==2 and r[5]+r[8]==0 for r in rows):
        body+='<aside>별도 평가에 진입 장면이 없습니다. 비진입 시점의 오탐만 확인할 수 있습니다. 진입 재현율과 F1은 판정 보류입니다.</aside>'
    for part in ('별도 평가','개발 검증'):
        for side in labels.values():
            shown=[r[:2]+[r[4],r[5],r[7],r[8],fmt(r[9]),fmt(r[10]),fmt(r[11]),r[12]]
                   for r in rows if r[2]==part and r[3]==side]
            if not shown:
                continue
            block=table(['설정','모델','초','적중','오탐','미탐','재현율','정밀도','F1','브라이어'],shown)
            title=part+' · '+side
            body+=f'<h3>{title}</h3>{block}' if part=='별도 평가' and side=='전체' else f'<details><summary>{title}</summary>{block}</details>'
    body+='<p><a href="성능비교.csv">성능비교.csv 열기</a> &nbsp; · &nbsp; 분모가 없으면 — 로 표시합니다.</p></section>'
    rows=[[label,k,f"{v['bytes']/1024:.1f}",v['parameters'],f"{v['pc_ms']:.3f}"] for label,group in sets for k,v in group.items()]
    if rows:
        body+='<section><h2>예측 모델 크기와 PC 속도</h2>'+table(['설정','모델','저장 파일 KiB','학습 계수','차량 한 대 중앙값 ms'],rows)+'<p>차량을 찾은 뒤 입력 네 장을 준비한 상태에서 측정했습니다. 검출과 추적 시간은 별도입니다.</p></section>'
    return body


def write(work,info,records,data):
    from cutin import REPORT
    c=info['counts']
    body=grid([('사용 구간',info['segments']),('광각 프레임',c['frames']),('진입 표시',c['enter']),
               ('비진입 표시',c['pass']),('확인 필요',c['review'])])
    body+=f"""<aside><b>자동 분류는 검토 전 추정입니다.</b> {len(records):,}개 장면 중 직접 검토한 표시는 {c['verified']:,}개입니다.
차량 상자와 경계가 겹친 뒤 2초 안에 같은 차량의 중심이 두 번 연속 차로 안으로 들어와야 진입 후보로 남깁니다. 전후로 레이더 관측이 충분하면 같은 대상이 안쪽으로 이동했는지도 확인합니다. 오르막, 가림, 차선 오차, 자차 차선 변경으로 판정이 달라질 수 있습니다.
학습기에서 ‘장면 검토’를 열어 진입 순간을 바로잡거나 제외할 수 있습니다.</aside>"""
    held=[r for r in records if not r['manual'] and r.get('evidence') in tracks.HOLD_REASONS]
    body+='<section><h2>진입 후보 재확인</h2>'
    body+=f"<p>판정 보류 {len(held)}건 · 레이더 이동까지 일치한 자동 후보 {c.get('paired',0)}건. 보류한 장면은 양쪽 학습과 평가에서 모두 뺐습니다. 직접 검토한 표시는 우선합니다.</p>"
    if held:
        body+=table(['번호','방향','보류 근거'],[[r['event']+1,'왼쪽' if r['side']<0 else '오른쪽',escape(r['reason'])] for r in held])
    body+='<p>추가 관측은 정답 표시를 확인할 때만 사용합니다. 예측에는 경계를 넘기 전까지의 네 장만 씁니다.</p></section>'
    body+='<section><h2>학습에 사용한 기록</h2>'
    body+=f"<p>주행 {info['drives']}회 · 차선과 보정값이 있는 화면 {c['lanes']:,}장 · 검출 상자 {c['boxes']:,}개 · 예측 시점 {info['samples']:,}개 · 레이더 대응 {c['radar']:,}개</p>"
    if info['splits']:
        body+=table(['구분','주행','장면','예측 시점','진입 주행','진입 장면','2초 내 진입 시점'],
                    [[GROUP[i],s['drives'],s['events'],s['samples'],s.get('positive_drives','—'),
                      s.get('positive_events','—'),s['positive']] for i,s in enumerate(info['splits'])])
    if not info['models']:
        body+='<p class="warn">학습 가능한 진입 및 비진입 시점이 모두 필요합니다. 자료를 더 모으거나 장면을 확인하세요.</p>'
    elif not models.choice(info['models']) or not models.sufficient(info['models'][models.MLP]['holdout']):
        body+='<p class="warn">개발 검증 또는 별도 평가에 두 종류의 사례가 충분하지 않아 개선 판정을 보류합니다.</p>'
    body+='<p>주행 단위로 학습·검증·평가를 분리합니다. 직접 확인 항목은 장면 검토에서 사용자가 표시한 사례입니다.</p></section>'
    det=info['detector']
    body+='<section><h2>차량 검출기 비교</h2>'
    if det['sha256']:
        ms=lambda x: '—' if x is None else f'{x:.2f}'
        body+=table(['모델','파일 크기','PC 중앙값 ms'],
                    [['YOLO26s · ONNX',f"{det['teacher_bytes']/1048576:.2f} MiB",ms(det['teacher_median_ms'])],
                     ['경량 검출기 · NPZ',f"{det['bytes']/1024:.1f} KiB",ms(det['student_median_ms'])]])
        body+=f"<p>경량 검출기는 {det['train']}장으로 학습하고 다른 주행의 {det['test']}장으로 대조했습니다. 동일한 광각 화면에 각 검출기를 따로 실행했습니다.</p>"
        if det['agreement']:
            a=det['agreement']
            body+=f"<p>YOLO 상자 {det['boxes']:,}개 중 일치 {a['tp']:,}개 · 누락 {a['fn']:,}개 · 추가 {a['fp']:,}개</p>"
            body+=f"<p><em>YOLO 대비 재현율 {fmt(a['recall'])}</em> &nbsp; 정밀도 {fmt(a['precision'])} · F1 {fmt(a['f1'])}</p>"
    else:
        body+='<p>학습 가능한 차량 상자가 부족합니다.</p>'
    body+='<p>YOLO26s는 학습용 기준입니다. 상자 겹침 비율 50%를 기준으로 한 일치도이며 실제 정답률과 다를 수 있습니다. 아래 예측 모델은 YOLO 추적 자료를 사용합니다. 젯슨 부하와 실차 정확도는 측정하지 않았습니다.</p></section>'
    if info['models']:
        body+=comparison(work,[('기본',info['models'])])
        with np.load(work/'probabilities.npz',allow_pickle=False) as f:
            preds=[f[models.STEMS[k]] for k in models.MODELS]
        csv_file(work/'진입확률.csv',['장면','구분','관측번호','방향','직접검토','예측초','표시','MLP','CNN+GRU'],
                 ([int(ev)+1,GROUP[data['split'][j]],int(data['tick'][j])+1,'좌' if data['side'][j]<0 else '우',
                   int(data['manual'][j]),h,data['y'][j,k],*[round(float(a[j,k]),5) for a in preds]]
                  for j,ev in enumerate(data['event']) for k,h in enumerate(HORIZONS)))
        body+='<section><h2>예측 상세</h2><a href="진입확률.csv">장면별 진입 확률 열기</a> &nbsp; · &nbsp; 학습기에서 AI 분석이 끝나면 개선 결과를 따로 열 수 있습니다.</section>'
    rows=[[r['event']+1,'왼쪽' if r['side']<0 else '오른쪽',LABELS[r['weak']],LABELS[r['label']],
           '직접' if r['manual'] else '자동',GROUP[r['split']],r['samples'],r.get('reason',''),
           r['confirmation']+1 if r.get('confirmation') is not None else ''] for r in records]
    head=['번호','방향','자동 분류','사용 표시','표시 출처','자료','예측 시점','자동 판정 근거','자동 확인 장면 내 번호']
    csv_file(work/'장면목록.csv',head,rows)
    body+=f'<section><details><summary>장면 목록 · {len(records)}건</summary>'+table(head,rows)+'</details>'
    if info['notes']:
        body+='<details><summary>제외 및 확인 기록</summary>'+''.join('<p>'+escape(str(n))+'</p>' for n in info['notes'])+'</details>'
    body+='</section>'
    html(work/REPORT,'측면 끼어들기 학습 결과',info['when'],body)


def improvement(work,result):
    plan=result['plan']
    body=f"<section><h2>{escape(result['status'])}</h2>"
    for key,name in [('analysis','해석'),('mlp_reason','MLP'),('gru_reason','CNN+GRU')]:
        body+=f'<h3>{name}</h3><p>{escape(plan[key])}</p>'
    body+='<p>API에는 학습과 개발 검증의 집계만 전달했습니다. 평가용 주행은 제안과 선택에서 제외했습니다.</p></section>'
    body+='<aside>자동 표시가 포함되어 있습니다. 개발 검증과 별도 평가에서 평균 브라이어 점수가 모두 감소하고 각 구간 오탐과 미탐이 늘지 않을 때만 후보 개선으로 표시합니다.</aside>'
    body+='<section><h2>다시 학습한 설정</h2>'+table(['후보','반복','학습률','영상 배율','은닉 폭'],
          [[k,x['epochs'],x['rate'],round(x['gain'],3),x.get('width',20)] for k,x in result['settings'].items()])+'</section>'
    body+=comparison(work,[('기본',result['baseline']),('후보',result['models'])])
    receipt=result['api']
    body+=f"<p>API 입력 {int(receipt['input_tokens'])} · 출력 {int(receipt['output_tokens'])} 토큰 · "+('저장한 제안 재사용' if result['reused_plan'] else '새 분석')+'</p>'
    html(work/coach.REPORT,'끼어들기 예측 재학습 비교',result['when'],body)
