"""Offroad-only display of the nonce for a requested local profile change."""
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import re
import stat
import time

import pyray as rl

from openpilot.system.ui.lib.application import FontWeight, TextAlignment, gui_app
from openpilot.system.ui.widgets.label import gui_label

CHALLENGE = Path('/data/k5-turnlab/confirm-model.json')


def read_challenge(now):
  if not CHALLENGE.exists() or CHALLENGE.resolve() != CHALLENGE:
    return None
  with os.fdopen(os.open(CHALLENGE, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), 'rb') as stream:
    st = os.fstat(stream.fileno())
    if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077
        or st.st_nlink != 1 or not 0 < st.st_size <= 2048):
      return None
    item = json.loads(stream.read(2049))
  if (item['boot'] != Path('/proc/sys/kernel/random/boot_id').read_text().strip()
      or not 0 < item['expires'] - now <= 60_000_000_000 or not re.fullmatch('[0-9]{6}',item['code'])
      or not re.fullmatch('[a-f0-9]{64}',item['target'])):
    return None
  date = datetime.fromtimestamp(item['ms']/1000, timezone(timedelta(hours=9))).strftime('%Y.%m.%d  %H:%M:%S')
  return date, item['target'][:8], item['code'], item['expires'], 'pair' in item


class TurnLabConfirmation:
  def __init__(self):
    self.next_check = 0
    self.item = None

  def render(self, started):
    if started:
      self.item = None
      return
    now = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    if now >= self.next_check:
      self.next_check = now + 300_000_000
      try:
        self.item = read_challenge(now)
      except (OSError, TypeError, KeyError, ValueError, OverflowError):
        self.item = None
    if not self.item or self.item[3] <= now:
      return
    date, digest, code, expires, pairing = self.item
    seconds = math.ceil((expires-now)/1e9)
    scale = min(gui_app.width/536.0, gui_app.height/216.0)
    width = 400*scale
    x = (gui_app.width-width)/2
    bounds = rl.Rectangle(x, 6*scale, width, 86*scale)
    rl.draw_rectangle_rounded(bounds, 0.22, 8, rl.Color(10, 36, 54, 255))
    title = f"조향보조 휴대폰 등록  ·  {digest}" if pairing else f"조향 학습 결과 변경  ·  {date}  ·  {digest}"
    note = "휴대폰 식별자가 같을 때만 승인하세요. 기존 등록은 교체됩니다." if pairing else "대상이 일치할 때만 앱에 번호를 입력하세요"
    lines = ((title, 14, 11, 19),
             (f"{code[:3]}  {code[3:]}    ({seconds}초)", 26, 31, 32),
             (note, 13, 64, 20))
    for text, size, y, height in lines:
      gui_label(rl.Rectangle(x, y*scale, width, height*scale), text, int(size*scale), rl.WHITE,
                font_weight=FontWeight.BOLD, alignment=TextAlignment.CENTER)
