"""Local comparison movie and clickable event list for a completed PC replay."""

from __future__ import annotations

import json
from collections import deque
from fractions import Fraction
from html import escape
from pathlib import Path

import av
import cv2
import numpy as np

from .recording import pictures

PANEL = 640
INK, PAPER = (34, 26, 17), (250, 246, 233)
MINT, GOLD, MUTED = (171, 230, 69), (55, 191, 255), (178, 164, 141)
TIME_BASE = Fraction(1, 90000)


def label(canvas, text, pos, color=PAPER, scale=0.55, thickness=1):
  cv2.putText(canvas, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw(image, data, scene, summary, decisions, trails):
  """Left is projected road context from the log. Right is the PC observation."""
  h, w = image.shape[:2]
  height = int(round(PANEL * h / w / 2)) * 2
  canvas = np.full((height + 116, PANEL * 2, 3), INK, dtype=np.uint8)
  left = canvas[58:-58, :PANEL]
  right = canvas[58:-58, PANEL:]
  left[:] = cv2.resize(image, (PANEL, height), interpolation=cv2.INTER_LINEAR)
  if scene.lane and not data['hold']:
    for curve, col in ((scene.lane.left, MINT), (scene.lane.right, MINT), (scene.lane.path, (255, 182, 68))):
      pts = np.array([(round(x * PANEL), round(y * height)) for y, x, _ in curve], np.int32)
      cv2.polylines(left, [pts], False, col, 2, cv2.LINE_AA)
  right[:] = left
  label(canvas, '01   /   ' + summary['reference'] + '    ROAD & PATH', (22, 36), MINT, 0.61, 2)
  sw, sh = summary['input_size']
  label(canvas, f'02   /   YOLO26s    {sw} x {sh}', (PANEL + 22, 36), PAPER, 0.61, 2)
  bottom = height + 94
  label(canvas, f"F{data['frame']}     {data['seconds']:06.2f} s", (22, bottom), PAPER, 0.61, 2)
  if data['speed_mps'] is not None:
    label(canvas, f"{3.6 * data['speed_mps']:.0f} km/h", (324, bottom), MUTED)
  status, color, priority = 'OBSERVING', MUTED, 0
  if data['hold']:
    status, color = 'HOLD   /   ' + data['hold'], GOLD
  for key in trails.keys() - {t['id'] for t in data['tracks']}:
    del trails[key]
  for track in data['tracks']:
    key, state = track['id'], track['state']
    side = track['side'].upper()
    x1, y1, x2, y2 = [round(v * (height if i % 2 else PANEL)) for i, v in enumerate(track['box'])]
    inner = x1 if side == 'RIGHT' else x2
    past = trails.setdefault(key, deque(maxlen=25))
    past.append((inner, y2))
    if state == 'confirmed':
      accepted = decisions.get((key, data['index']), False)
      action, col, rank = ('ENTRY', MINT, 4) if accepted else ('UNVERIFIED', GOLD, 3)
    elif state in ('approach', 'entering'):
      action, col, rank = state.upper(), GOLD, 2
    else:
      action, col, rank = state.upper(), MUTED, 0
    if rank > priority:
      status, color, priority = f'{side}   /   {action}     #{key}', col, rank
    cv2.rectangle(right, (x1, y1), (x2, y2), col, 2 if rank else 1, cv2.LINE_AA)
    if rank:
      cv2.polylines(right, [np.asarray(past, dtype=np.int32)], False, col, 2, cv2.LINE_AA)
      cv2.circle(right, (inner, y2), 4, col, -1, cv2.LINE_AA)
      title = f'#{key} {action}'
      tx = min(x1, PANEL - 154)
      ty = max(y1, 24)
      cv2.rectangle(right, (tx, ty - 23), (tx + 151, ty), INK, -1)
      label(right, title, (tx + 4, ty - 6), col, 0.47)
  cv2.line(canvas, (PANEL, 0), (PANEL, len(canvas)), INK, 3)
  label(canvas, status, (PANEL + 22, bottom), color, 0.6, 2)
  progress = int((PANEL * 2 - 1) * data['index'] / max(1, summary['decoded'] - 1))
  cv2.line(canvas, (0, len(canvas) - 2), (progress, len(canvas) - 2), MINT, 3)
  return canvas


def _decisions(events, rows):
  """Link the observer's latched frames to the event review without looking ahead."""
  verdicts = {(e['track'], e['observer']['index']): e['result'] == 'confirmed' for e in events if 'observer' in e}
  accepted, table = set(), {}
  for row in rows:
    for track in row['tracks']:
      key = track['id']
      location = key, row['index']
      if verdicts.get(location):
        accepted.add(key)
      if track['state'] != 'confirmed':
        accepted.discard(key)
      elif key in accepted:
        table[location] = True
  return table


def render(video, recording, directory: Path, summary):
  data = json.loads((directory / 'events.json').read_text(encoding='utf-8'))
  with (directory / 'frames.jsonl').open(encoding='utf-8') as timeline:
    rows = {row['index']: row for row in map(json.loads, timeline)}
  decisions = _decisions(data['events'], rows.values())
  trails = {}
  stream = None
  with av.open(str(directory / 'compare.mp4'), 'w', options={'movflags': '+faststart'}) as dest:
    for index, frame in pictures(video, recording):
      if index.index not in rows:
        continue
      row = rows[index.index]
      image = draw(frame.to_ndarray(format='bgr24'), row, recording.scene(index), summary, decisions, trails)
      if stream is None:
        stream = dest.add_stream('libx264', rate=Fraction(20, summary['stride']))
        stream.width, stream.height = image.shape[1], image.shape[0]
        stream.pix_fmt = 'yuv420p'
        stream.codec_context.time_base = TIME_BASE
        stream.codec_context.thread_count = 2
        stream.options = {'crf': '19', 'preset': 'veryfast', 'g': '20', 'bf': '0'}
      picture = av.VideoFrame.from_ndarray(image, format='bgr24')
      picture.pts = round(row['seconds'] * 90000)
      picture.time_base = TIME_BASE
      dest.mux(stream.encode(picture))
    dest.mux(stream.encode())
  write_page(directory, summary, data)


def write_page(directory, summary, data):
  confirmed = [e for e in data['events'] if e['result'] == 'confirmed']
  held = [e for e in data['events'] if 'observer' in e and e['result'] != 'confirmed']
  reasons = {
    'weak_center_motion': '차량 중심 이동 부족',
    'weak_corner_motion': '안쪽 모서리 이동 부족',
    'outside_unverified': '최근 차선 밖 이력 부족',
    'sustained_entry': '차선 안쪽으로 이동 확인',
  }

  def item(e):
    t = e['observer']
    side = '오른쪽' if e['side'] == 'right' else '왼쪽'
    head = f'<button data-at="{t["seconds"]}"><b>{t["seconds"]:.2f}초 · {side} #{e["track"]}</b>'
    return head + f'<span>{escape(reasons.get(e["reason"], e["reason"]))} · F{t["frame"]}</span></button>'

  def group(items):
    return ''.join(map(item, items)) or '<p>해당 사건 없음</p>'

  title = f"{escape(summary['reference'])} · 구간 {summary['segment']} · " + ' × '.join(map(str, summary['input_size']))
  page = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>YOLO26s 끼어들기 검토</title>
<style>
*{{box-sizing:border-box}} body{{background:#101923;color:#e8edf1;margin:0 auto;padding:3vw;max-width:1360px;font:16px/1.6 system-ui,sans-serif}}
header,b,a{{color:#71e2bd}}h1{{font-size:clamp(21px,3vw,32px);margin:6px 0 18px}}video{{display:block;width:100%;background:black}}
p,span{{color:#b7c4cf}}main{{display:grid;grid-template-columns:1fr 1fr;gap:24px}}h2{{font-size:19px}}
button{{display:flex;gap:5px 16px;flex-wrap:wrap;width:100%;cursor:pointer;text-align:left;font:inherit;border:0;background:#1b2b39;padding:13px;margin:5px 0}}
button:hover,button:focus{{background:#2b4254}} section+section b{{color:#ffcb77}}a{{margin-right:16px}}@media(max-width:760px){{main{{display:block}}}}
</style><header>YOLO26s　/　{title}</header><h1>끼어들기 감지 검토</h1>
<video id="movie" controls muted playsinline preload="metadata" src="compare.mp4"></video>
<p>왼쪽은 주행 로그의 차선과 예상 경로, 오른쪽은 같은 영상에서 추적한 차량입니다. 점은 차량의 안쪽 하단 모서리입니다.
사건을 선택하면 해당 시점 2초 전부터 재생합니다.</p>
<main><section><h2>진입 확인 {len(confirmed)}건</h2>{group(confirmed)}</section>
<section><h2>추가 검토 {len(held)}건</h2>{group(held)}</section></main>
<p>원본 {summary['decoded']:,}장 중 {summary['inferred']:,}장 추론, {summary['held']:,}장 보류,
{summary['decoded'] - summary['inferred'] - summary['held']:,}장 간격 설정으로 생략.
판정은 PC에서 재생한 결과이며 차량 제어와 연결되지 않습니다.</p>
<a href="events.json">사건과 보류 사유</a><a href="frames.jsonl">프레임별 관찰 기록</a><a href="summary.json">검증 정보</a>
<script>const movie=document.querySelector('video');document.querySelectorAll('button').forEach(button=>
button.onclick=()=>{{movie.currentTime=Math.max(0,Number(button.dataset.at)-2);movie.play()}})</script></html>"""
  (directory / 'index.html').write_text(page, encoding='utf-8')
