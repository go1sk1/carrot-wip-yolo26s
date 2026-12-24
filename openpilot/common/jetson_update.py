"""Parked, serialized Git fast-forward with a durable, verifiable receipt."""

import asyncio
from ipaddress import IPv4Address, IPv4Network
import json
import os
from pathlib import Path
import re
import time

from openpilot.common.async_process import prepare_repo, run_locked_thread, run_process
from openpilot.common.git_build_outputs import STATUS_ARGS, has_local_changes
from openpilot.common.repo_update import repo_lock


def boot_id():
  return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def private_peer(remote, local, origin):
  try:
    address = IPv4Address(remote)
    network = IPv4Network('192.168.60.0/24')
    return (
      not origin
      and local == '192.168.60.1'
      and address in network
      and address not in (network.network_address, network.broadcast_address, IPv4Address('192.168.60.1'))
    )
  except (TypeError, ValueError):
    return False


class PullJob:
  def __init__(self, gate, prepare, repo='/data/openpilot', receipt='/data/sidevision-update.json'):
    self.gate, self.prepare, self.repo, self.receipt = gate, prepare, repo, Path(receipt)
    self.task = None
    try:
      self.value = json.loads(self.receipt.read_text())
      if not isinstance(self.value, dict):
        raise ValueError('Invalid receipt')
    except FileNotFoundError:
      self.value = {}
    if self.value.get('state') == 'running':
      self.value = {**self.value, 'state': 'interrupted', 'error': 'Git Pull이 중단됐습니다. 정차 후 다시 시도합니다.'}

  def save(self, **fields):
    value = {**self.value, **fields}
    pending = self.receipt.with_suffix('.pending')
    with pending.open('w', encoding='utf-8') as stream:
      json.dump(value, stream, ensure_ascii=False, allow_nan=False)
      stream.flush()
      os.fsync(stream.fileno())
    os.replace(pending, self.receipt)
    if os.name != 'nt':
      fd = os.open(self.receipt.parent, os.O_RDONLY | os.O_DIRECTORY)
      try:
        os.fsync(fd)
      finally:
        os.close(fd)
    self.value = value

  async def git(self, *args):
    rc, output = await run_process(['git', *args], cwd=self.repo, timeout=120)
    if rc:
      raise ValueError(output[-500:] or 'Git 명령 실패')
    return output

  async def modified(self):
    status = await self.git(*STATUS_ARGS)
    return bool(status) and await run_locked_thread(has_local_changes, self.repo, status)

  async def stopped(self):
    start = time.monotonic()
    while True:
      await self.gate()
      if time.monotonic() - start >= 3:
        return
      await asyncio.sleep(0.2)

  async def status(self):
    result = dict(self.value)
    if result.get('state') == 'complete':
      # An old receipt cannot attest to another boot, checkout or later pull.
      try:
        if (
          result.get('boot_id') != boot_id()
          or await self.git('rev-parse', 'HEAD') != result.get('target')
          or await self.git('symbolic-ref', '--short', 'HEAD') != result.get('branch')
          or await self.modified()
        ):
          raise ValueError('콤마의 부팅 또는 소스가 변경되어 Git Pull을 다시 확인합니다.')
        result['verified'] = True
      except (OSError, ValueError, TimeoutError) as error:
        result.update(state='unverified', verified=False, error=str(error))
    return result

  async def start(self, request_id, version):
    if self.task and not self.task.done():
      if (self.value.get('request_id'), self.value.get('version')) != (request_id, version):
        raise ValueError('다른 업데이트가 진행 중입니다.')
      return
    if self.value.get('request_id') == request_id and self.value.get('version') != version:
      raise ValueError('업데이트 요청 식별자가 다릅니다.')
    if self.value.get('request_id') == request_id and (await self.status()).get('verified') is True:
      return
    await self.gate()
    # No await between checking the slot again and assigning it.
    if self.task and not self.task.done():
      raise ValueError('업데이트가 진행 중입니다.')
    self.value = {'request_id': request_id, 'version': version, 'boot_id': boot_id()}
    self.save(state='running', phase='waiting_vehicle', error=None)
    self.task = asyncio.create_task(self.run())

  async def run(self):
    try:
      with repo_lock():
        await self.stopped()
        await prepare_repo(self.repo)
        branch = await self.git('symbolic-ref', '--short', 'HEAD')
        before = await self.git('rev-parse', 'HEAD')
        if await self.modified():
          raise ValueError('콤마에 수정된 소스가 있어 자동 Git Pull을 중단했습니다.')
        self.save(phase='fetching', branch=branch)
        rc, output, target = await run_locked_thread(self.prepare, self.repo)
        if rc or not re.fullmatch('[0-9a-f]{40,64}', target):
          raise ValueError(output[-500:] or '원격 업데이트 확인 실패')
        # Download may take minutes. Acquire fresh stationary facts again.
        await self.stopped()
        if await self.git('symbolic-ref', '--short', 'HEAD') != branch:
          raise ValueError('콤마 브랜치가 변경됐습니다.')
        if await self.git('rev-parse', 'HEAD') != before or await self.modified():
          raise ValueError('업데이트 확인 중 콤마의 소스가 변경되어 Git Pull을 중단했습니다.')
        self.save(phase='applying', target=target)
        await self.gate()
        await self.git('merge', '--ff-only', '--no-autostash', target)
        if await self.git('rev-parse', 'HEAD') != target or await self.modified():
          raise ValueError('Git Pull 후 원격 커밋과 일치하지 않습니다.')
        await self.gate()
        self.save(state='complete', phase='verified', head=target, error=None)
    except asyncio.CancelledError:
      self.save(state='interrupted', error='Git Pull 확인이 중단됐습니다.')
      raise
    except Exception as error:
      self.save(state='failed', error=str(error)[-500:])
