"""Local, self-contained Korean comparison and a machine-readable per-turn export."""
from __future__ import annotations

import csv
from pathlib import Path
import json

import balance_publish as publish
import balance_scores as score
import balance_roads


def render(stage,report):
    with (stage/publish.CSV).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['검증 자료','회전 번호','모델','시점 수','1초 위치 m','3초 위치 m','3초 횡오차 m',
                         '동일 거리 m','관측 거리 횡오차 m','1초 핸들각 °','관측 거리 유효 수','각도 유효 수'])
        for group,title in (('recorded','수동 회전 중'),('virtual','검증 전용 도로')):
            data=report[group]['scores']['by_id']
            for id_,row in sorted(data.items(),key=lambda q:int(q[0])):
                name=str(int(id_)) if group=='recorded' else balance_roads.roads('hold')[int(id_)].name
                for key,label in score.NAMES.items():
                    writer.writerow([title,name,label,row['rows'],
                                     *(row['values'][key][dim] for dim in score.DIMENSIONS),
                                     row['counts']['station'],row['counts']['wheel1']])
    template=Path(__file__).with_name('balance_report.html').read_text(encoding='utf8')
    token='/*RESULT*/'
    if template.count(token)!=1:
        raise ValueError('v5 학습 비교 화면을 열 수 없습니다.')
    payload=json.dumps(report,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    (stage/publish.HTML).write_text(template.replace(token,payload),encoding='utf8')
