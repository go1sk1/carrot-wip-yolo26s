"""Map the preserved viewer's controls to the authenticated measurement connection."""

from __future__ import annotations

import asyncio
from pathlib import Path
import secrets
import time

from .wire import atomic, dumps


class Bridge:
  cutin_managed = True

  def __init__(self, legacy, read, root):
    self.legacy, self.read, self.root = legacy, read, Path(root)

  def __getattr__(self, name):
    return getattr(self.legacy, name)

  def link(self):
    value = self.read('link.json')
    if not 0 <= time.monotonic() - value.get('updated', -10.0) < 2.0:
      return {}
    return value

  def status(self):
    value = self.legacy.status()
    link = self.link()
    if not link:
      return value
    live = link.get('connected') is True
    native = link.get('application', {})
    age = native.get('age_ms', 10000.0)
    if type(age) not in (int, float):
      age = 10000.0
    age += (time.monotonic() - link['updated']) * 1000 + link.get('roundtrip_ms', 0.0)
    available = live and 0 <= age < 200.0 and native.get('supported') is True
    applied = available and native.get('applied') is True and native.get('long_active') is True
    levels = {'steering': 0, 'curve': 0, 'cutin': link.get('strength', 0), 'entry': True, 'sensitivity': 0, 'side_percent': 25}
    strength = {'available': live, 'binding': link.get('session'), 'levels': levels}
    value.update(
      supported=True,
      connected=live,
      paired=live,
      armed=live and link.get('control_enabled') is True,
      session_id=link.get('session'),
      automatic={'enabled': link.get('control_enabled') is True, 'phase': 'connected' if live else 'waiting', 'error': ''},
      strength=strength,
      control_request=applied,
      lateral_request=False,
      longitudinal_request=applied,
      error='',
    )
    value['application'] = dict(
      value.get('application', {}),
      available=available,
      reason=native.get('reason', 'native_waiting'),
      n16_cutin=native,
      longitudinal={'applied': bool(applied), 'before': native.get('beforeAcceleration'), 'after': native.get('afterAcceleration')},
      input={'fresh': available, 'freshness_limit_ms': 200, 'source_age_ms': age},
    )
    return value

  async def send_setting(self, setting):
    command = dict(id=secrets.token_hex(16), **setting)
    atomic(self.root / 'settings.json', dumps(command))
    for _ in range(45):
      await asyncio.sleep(0.08)
      ack = self.link().get('settings_ack', {})
      if ack.get('id') == command['id']:
        if not ack.get('ok'):
          raise ValueError(ack.get('error', '설정 반영 실패'))
        return self.status()
    raise ValueError('콤마가 설정을 확인하지 못했습니다')

  async def command(self, action):
    if action == 'pair':
      if not self.link().get('connected'):
        raise ValueError('콤마 연결 대기 중입니다')
      return self.status()
    if action in ('arm', 'disarm'):
      return await self.send_setting({'enabled': action == 'arm'})
    raise ValueError('지원하지 않는 요청입니다')

  async def set_automatic(self, enabled):
    return await self.send_setting({'enabled': bool(enabled)})

  async def set_strength(self, binding, expected, levels):
    current = self.status().get('strength') or {}
    if binding != current.get('binding') or expected != current.get('levels') or not isinstance(levels, dict):
      raise ValueError('최신 설정을 다시 읽어 주세요')
    level = levels.get('cutin')
    if type(level) is not int or level not in (-1, 0, 1):
      raise ValueError('잘못된 끼어들기 감속 강도입니다')
    return await self.send_setting({'strength': level})
