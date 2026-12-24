"""Exercise the normal Git checks with actual tracked blobs and regenerated assets."""
import asyncio
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from openpilot.common import git_build_outputs as outputs
from openpilot.common import jetson_update, repo_update, startup_recovery
from openpilot.selfdrive.carrot.server.services.git_config import prepare_git_pull

ROOT = Path(__file__).resolve().parents[3]
DBC = Path('opendbc_repo/opendbc/dbc')
RADAR = DBC / 'hyundai_canfd_corner_radar_180_generated.dbc'
FONTS = Path('openpilot/selfdrive/assets/fonts')


def git(repo, *args):
  return subprocess.check_output(['git', '-C', str(repo), *args]).decode().strip()


def changed(repo):
  return outputs.has_local_changes(repo, git(repo, *outputs.STATUS_ARGS))


def original(name):
  return subprocess.check_output(['git', '-C', str(ROOT), 'show', f'HEAD:{name}'])


@pytest.fixture
def dbcs(tmp_path):
  from opendbc_repo.opendbc.dbc.generator.generator import create_dbc
  source = tmp_path / 'hyundai'
  source.mkdir()
  radar = 'hyundai_canfd_corner_radar_180'
  script = ROOT / DBC / 'generator/hyundai' / (radar + '.py')
  shutil.copyfile(script, source / script.name)
  subprocess.run([sys.executable, source / script.name], check=True)
  shutil.copyfile(script.with_name('hyundai_canfd.dbc'), source / 'hyundai_canfd.dbc')
  for name in (radar, 'hyundai_canfd'):
    create_dbc(str(source), name + '.dbc', str(tmp_path))
  return {DBC / f.name: f.read_bytes() for f in tmp_path.glob('*_generated.dbc')}


@pytest.fixture
def device(tmp_path, monkeypatch, dbcs):
  monkeypatch.setenv('GIT_CONFIG_GLOBAL', '/dev/null')
  monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
  monkeypatch.setattr(repo_update, 'LOCK_PATH', str(tmp_path / 'pull.lock'))
  seed = tmp_path / 'upstream'
  repo = tmp_path / 'comma'
  git(tmp_path, 'init', '-q', '-b', 'carrot-wip-hybrid', str(seed))
  git(seed, 'config', 'user.name', 'Pull test')
  git(seed, 'config', 'user.email', 'pull@example.invalid')
  for name in dbcs:
    (seed / name).parent.mkdir(parents=True, exist_ok=True)
    (seed / name).write_bytes(original(name))
  (seed / 'source.py').write_text('old\n')
  git(seed, 'add', '.')
  git(seed, 'commit', '-qm', 'initial')
  git(tmp_path, 'clone', '-q', str(seed), str(repo))
  (seed / 'source.py').write_text('new\n')
  git(seed, 'commit', '-qam', 'update')
  for name, data in dbcs.items():
    (repo / name).write_bytes(data)
  (repo / 'local.txt').write_text('untracked\n')
  return repo


def test_reproduce_all_six_files(tmp_path, dbcs, monkeypatch):
  from openpilot.selfdrive.assets.fonts import process
  monkeypatch.setattr(process, 'FONT_DIR', tmp_path)
  codepoints, _ = process._char_sets()
  for face in ('Pretendard-Medium', 'Pretendard-SemiBold'):
    process._process_font(ROOT / FONTS / (face + '.ttf'), codepoints)
    for suffix in ('.fnt', '.png'):
      name = FONTS / (face + suffix)
      dbcs[name] = (tmp_path / name.name).read_bytes()
  assert len(dbcs) == 6
  assert {str(name): (git(ROOT, 'rev-parse', f'HEAD:{name}'), hashlib.sha256(data).hexdigest())
          for name, data in dbcs.items()} == outputs._OUTPUTS


def job_for(repo, prepare=prepare_git_pull):
  async def parked():
    pass
  job = jetson_update.PullJob(parked, prepare, str(repo), repo.parent / 'receipt.json')
  job.stopped = parked  # Only skip the three-second dwell in these local Git tests.
  return job


async def run(job):
  await job.start('a' * 32, 'manual')
  await job.task
  return await job.status()


def test_viewer_fast_forward_keeps_outputs_and_rechecks_receipt(device, dbcs):
  assert git(device, 'status', '--porcelain', '-uno')
  assert not changed(device)
  status = asyncio.run(run(job_for(device)))
  assert status['verified'] and status['head'] == git(device.parent / 'upstream', 'rev-parse', 'HEAD')
  assert (device / 'source.py').read_text() == 'new\n'
  assert (device / 'local.txt').read_text() == 'untracked\n'
  assert all((device / name).read_bytes() == data for name, data in dbcs.items())
  assert asyncio.run(job_for(device).status())['verified']
  (device / RADAR).write_bytes(dbcs[RADAR] + b' ')
  assert asyncio.run(job_for(device).status())['state'] == 'unverified'


def test_generated_files_do_not_bypass_vehicle_gate(device):
  before = git(device, 'rev-parse', 'HEAD')
  job = job_for(device)
  calls = []

  async def check_gate():
    calls.append(True)
    if len(calls) == 2:  # Vehicle state changed after the fetch.
      raise ValueError('no longer parked')

  job.gate = check_gate
  result = asyncio.run(run(job))
  assert result['state'] == 'failed' and result['error'] == 'no longer parked'
  assert git(device, 'rev-parse', 'HEAD') == before


def test_clean_pull_still_invalidates_receipt_on_branch_or_boot_change(device, monkeypatch):
  git(device, 'restore', '--', str(DBC))
  assert not changed(device)
  job = job_for(device)
  assert asyncio.run(run(job))['verified']
  git(device, 'switch', '-qc', 'different-branch')
  assert asyncio.run(job.status())['state'] == 'unverified'
  git(device, 'switch', '-q', 'carrot-wip-hybrid')
  monkeypatch.setattr(jetson_update, 'boot_id', lambda: 'different-boot')
  assert asyncio.run(job.status())['state'] == 'unverified'


def test_startup_recovery_fast_forward_keeps_outputs(device, dbcs):
  with repo_update.repo_lock():
    assert startup_recovery.pull_current_branch(device) == (git(device.parent / 'upstream', 'rev-parse', 'HEAD'), True)
  assert all((device / name).read_bytes() == data for name, data in dbcs.items())


@pytest.mark.parametrize('case', ['source', 'hand-edited', 'staged', 'deleted', 'rename', 'mode', 'link', 'unknown-base'])
def test_real_edits_still_block_before_fetch(device, case):
  path = device / RADAR
  if case == 'source':
    (device / 'source.py').write_text('local\n')
  elif case == 'hand-edited':
    path.write_bytes(path.read_bytes() + b'\n')
  elif case == 'staged':
    git(device, 'add', str(RADAR))
  elif case == 'deleted':
    path.unlink()
  elif case == 'rename':
    git(device, 'mv', str(RADAR), 'another_generated.dbc')
  elif case == 'mode':
    path.chmod(0o755)
  elif case == 'link':
    path.rename(device / 'copy')
    path.symlink_to(device / 'copy')
  elif case == 'unknown-base':
    data = path.read_bytes()
    path.write_bytes(b'another baseline\n')
    git(device, '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-qam', 'new baseline')
    path.write_bytes(data)
  before = git(device, 'rev-parse', 'HEAD'), git(device, 'diff', '--binary', 'HEAD'), git(device, 'write-tree')
  assert changed(device)
  result = asyncio.run(run(job_for(device, lambda _: pytest.fail('must not fetch'))))
  assert result['state'] == 'failed' and '수정된 소스' in result['error']
  assert before == (git(device, 'rev-parse', 'HEAD'), git(device, 'diff', '--binary', 'HEAD'), git(device, 'write-tree'))


def test_edit_during_fetch_blocks_merge(device):
  def prepare(repo):
    result = prepare_git_pull(repo)
    (device / RADAR).write_bytes(b'local edit')
    return result

  before = git(device, 'rev-parse', 'HEAD')
  assert asyncio.run(run(job_for(device, prepare)))['state'] == 'failed'
  assert git(device, 'rev-parse', 'HEAD') == before
  assert (device / RADAR).read_bytes() == b'local edit'


def test_overlapping_incoming_change_does_not_override_local_output(device, dbcs):
  upstream = device.parent / 'upstream'
  (upstream / RADAR).write_bytes(b'new remote baseline')
  git(upstream, 'commit', '-qam', 'replace generated file')
  git(device, 'config', 'merge.autoStash', 'true')
  before = git(device, 'rev-parse', 'HEAD')
  assert asyncio.run(run(job_for(device)))['state'] == 'failed'
  assert git(device, 'rev-parse', 'HEAD') == before and (device / RADAR).read_bytes() == dbcs[RADAR]
  assert not git(device, 'stash', 'list')
