"""Local confirmation. Only a phone registration can appear in Park with ignition on."""
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import re
import stat
import time
from typing import NamedTuple

import pyray as rl

from openpilot.selfdrive.turnlab import pairing, profile_inbox
from openpilot.system.ui.lib.application import FontWeight, TextAlignment, gui_app
from openpilot.system.ui.widgets.label import gui_label

CHALLENGE = Path('/data/k5-turnlab/confirm-model.json')


class Challenge(NamedTuple):
  date: str
  digest: str
  code: str
  expires: int
  ticket: str
  display: str  # model, delete, offroad, or park


def read_challenge(now):
  if not CHALLENGE.exists() or CHALLENGE.resolve() != CHALLENGE:
    return None
  with os.fdopen(os.open(CHALLENGE, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), 'rb') as stream:
    st = os.fstat(stream.fileno())
    if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077
        or st.st_nlink != 1 or not 0 < st.st_size <= 2048):
      return None
    raw = stream.read(2049)
    if len(raw) != st.st_size:
      return None
    item = json.loads(raw)
  if (not isinstance(item, dict) or type(item['expires']) is not int or type(item['ms']) is not int
      or item['boot'] != Path('/proc/sys/kernel/random/boot_id').read_text().strip()
      or not 0 < item['expires'] - now <= 60_000_000_000 or not re.fullmatch('[0-9]{6}',item['code'])
      or not re.fullmatch('[a-f0-9]{64}',item['target']) or not re.fullmatch('[a-f0-9]{32}', item['ticket'])):
    return None
  display = 'model'
  if item.get('operation') == 'delete':
    if 'pair' in item or 'on_reboot' in item or not re.fullmatch('[a-f0-9]{64}', item['revision']):
      return None
    display = 'delete'
  elif 'pair' in item:
    display = item.get('display', 'offroad')
    if (display not in ('park', 'offroad') or 'revision' in item or 'on_reboot' in item
        or not isinstance(item['pair'], str) or pairing_id(item['pair']) != item['target']):
      return None
  date = datetime.fromtimestamp(item['ms']/1000, timezone(timedelta(hours=9))).strftime('%Y.%m.%d  %H:%M:%S')
  return Challenge(date, item['target'][:8], item['code'], item['expires'], item['ticket'], display)


def pairing_id(key):
  from openpilot.selfdrive.turnlab.paired_models import binary, sha
  return sha(binary(key))


class TurnLabConfirmation:
  def __init__(self):
    self.next_check = 0
    self.item = None
    self.revoking = None
    self.sent = False

  def _revoke(self, now):
    # Do not race another request replacing this file, or wait for the writer.
    with profile_inbox.exclusive(CHALLENGE.parent):
      current = read_challenge(now)
      if current and current.display in ('park', 'offroad') and current.ticket == self.revoking:
        CHALLENGE.unlink()
      self.revoking = None

  def _visible(self, state, now):
    if self.revoking:
      self._revoke(now)
    if now >= self.next_check:
      self.next_check = now + 200_000_000
      self.item = read_challenge(now)
    item = self.item
    if not item or item.expires <= now:
      return None
    if item.display in ('model', 'delete'):
      return None if state.started or state.ignition else item
    sm = state.sm
    if item.display == 'park' and 'carState' not in sm.services:
      # Native C3 normally leaves carState to Rust. Subscribe once on demand.
      from openpilot.selfdrive.ui.native_host import add_services
      add_services(sm, ['carState'])
      return None
    try:
      if pairing.mode(sm, time.monotonic_ns()) == item.display:
        ss = sm['selfdriveState']
        if item.display == 'park' and (str(ss.alertStatus) == 'critical' or str(ss.alertSize) == 'full'):
          return None
        return item
    except pairing.Refused:
      pass
    self.revoking, self.item = item.ticket, None
    self._revoke(now)
    return None

  def update(self, state, rendered, native=None, impact=False):
    now = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    try:
      item = self._visible(state, now)
    except (OSError, TypeError, KeyError, ValueError, OverflowError, AttributeError, RuntimeError, RecursionError):
      self.item = item = None
    if native is not None:
      if not rendered and item and item.display == 'park':
        native.pairing(int(item.digest, 16), int(item.code), (item.expires - now) // 1_000_000)
        self.sent = True
      elif self.sent:
        native.pairing(0, 0, 0)
        self.sent = False
    if not rendered or not item or (state.started and impact):
      return
    gui_app.private_frame = True
    self._draw(item, now)

  @staticmethod
  def _draw(item, now):
    date, digest, code, expires, _, display = item
    pairing = display in ('park', 'offroad')
    seconds = math.ceil((expires-now)/1e9)
    scale = min(gui_app.width/536.0, gui_app.height/216.0)
    width = 400*scale
    x = (gui_app.width-width)/2
    offset = 46 if display == 'park' else 0
    bounds = rl.Rectangle(x, (6+offset)*scale, width, 86*scale)
    rl.draw_rectangle_rounded(bounds, 0.22, 8, rl.Color(10, 36, 54, 255))
    title = f"조향보조 휴대폰 등록  ·  {digest}" if pairing else f"조향 학습 결과 변경  ·  {date}  ·  {digest}"
    note = "휴대폰 식별자가 같을 때만 승인하세요. 기존 등록은 교체됩니다." if pairing else "대상이 일치할 때만 앱에 번호를 입력하세요"
    if display == 'delete':
      title = f"콤마 보관 모델 삭제  ·  {date}  ·  {digest}"
      note = "이 버전을 콤마에서 삭제할 때만 앱에 번호를 입력하세요."
    lines = ((title, 14, 11, 19),
             (f"{code[:3]}  {code[3:]}    ({seconds}초)", 26, 31, 32),
             (note, 13, 64, 20))
    for text, size, y, height in lines:
      gui_label(rl.Rectangle(x, (y+offset)*scale, width, height*scale), text, int(size*scale), rl.WHITE,
                font_weight=FontWeight.BOLD, alignment=TextAlignment.CENTER)
