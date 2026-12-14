"""JS-61 and JS-62 late arrivals, current session snapshots and USB loop scheduling."""
import asyncio
import json
import os
import sys
from types import SimpleNamespace

import pytest

from openpilot.selfdrive.modeld.sidevision_track import mailbox_io
from openpilot.selfdrive.modeld.sidevision_track.runtime import atomic_json, read_observation
from test_source_history import api
from test_track import BASE, CONFIG, add_sources, raw_packet
from test_track import setup as setup


@pytest.fixture(params=['python', 'native'])
def reader(setup, request):
  if sys.platform != 'linux':
    pytest.skip('Linux mailbox')
  ingress, _, arm = setup
  files = ingress.files = mailbox_io.MailboxFiles(ingress.runtime)
  if request.param == 'python':
    files.session_io = None
  elif files.session_io is None:
    pytest.skip('build with scons -f tools/sidevision_track/SConstruct')
  return ingress, arm


@pytest.mark.parametrize('frame,arrival,check,phase,expiry', [
  # JS-61 CD210
  (6499, 191808, 192708, 'validation', 200399),
  (6529, 151627, 200441, None, None),
  (6570, 184695, 192965, 'commit', 202108),
  (6601, 143419, 149886, 'commit', 201598),
  (6659, 197812, 199712, 'validation', 203338),
  (6691, 187089, 192609, 'validation', 207235),
  (6786, 148872, 150903, 'commit', 225351),
  # JS-62 N16. The other three frames were never sent.
  (7019, 192148, 194411, 'validation', 201290),
  (7036, 203723, 204731, None, None),
  (7042, 217866, 219774, None, None),
  (7066, 193884, 195298, 'observation', 201258),
  (7078, 205258, 209147, None, None),
  (7101, 194577, 199782, 'validation', 201422),
  (7107, 190125, 193211, 'validation', 212532),
  (7122, 219416, 221352, None, None),
  (7127, 242315, 243488, None, None),
])
def test_cd210_and_n16_deadlines_and_next_frame(reader, monkeypatch, frame, arrival, check, phase, expiry):
  ingress, arm = reader
  feature = api()
  add_sources(ingress.cache, frame, BASE)
  # Arrival, check and expiry are the reported ages in us. Intermediate
  # successful writes are simulated, not estimates of the original phases.
  marks = [arrival, check, check]
  if phase in ('observation', 'commit'):
    marks.append(check+100)
  if phase == 'commit':
    marks.append(check+200)
  if expiry:
    marks.append(expiry)
  times = iter(marks)
  monkeypatch.setattr(feature, 'clock_ns', lambda: BASE + next(times, marks[-1]+1)*1000)
  raw = json.dumps(raw_packet(frame, BASE))
  result = asyncio.run(feature.ingest(ingress, CONFIG['token'], arm['epoch'], raw, BASE+arrival*1000))
  assert not result['accepted'] and result['reason'] == 'stale_or_future_source'
  assert (result['ingress_age_ms'], result['check_age_ms']) == (arrival/1000, check/1000)
  assert result.get('expired_phase') == phase
  assert result.get('expired_age_ms') == (expiry/1000 if expiry else None)
  assert not list(ingress.runtime.glob('*.pending'))
  assert not any((ingress.runtime/name).exists() for name in ('observation.json', 'commit.json'))
  stamp = BASE + 150_000_000
  add_sources(ingress.cache, frame+1, stamp)
  monkeypatch.setattr(feature, 'clock_ns', lambda: stamp+199_999_999)
  raw = json.dumps(raw_packet(frame+1, stamp))
  result = asyncio.run(feature.ingest(ingress, CONFIG['token'], arm['epoch'], raw, stamp+120_000_000))
  assert result['accepted'] and read_observation(ingress.runtime, arm)[0]['source_frame_id'] == frame+1
  status = asyncio.run(feature.status_data(ingress, {}, None))
  mode = 'paired-v1' if ingress.files.session_io else 'python-v1'
  assert status['application']['delivery_timing']['session_io'] == mode
  assert CONFIG['token'] not in str(status)


@pytest.mark.parametrize('target', ['config', 'arm'])
def test_read_both_files_fresh_and_refuse_truncated_or_unsafe_paths(reader, target):
  ingress, arm = reader
  path, value = (ingress.config_path, CONFIG) if target == 'config' else (ingress.files.arm, arm)
  def check():
    return ingress.session(BASE)
  assert check() == (CONFIG, arm)
  data = json.dumps(value).encode()
  path.write_bytes(data.ljust(4096))
  assert check() == (CONFIG, arm)
  path.write_bytes(data.ljust(4096)+b'x')
  with pytest.raises(ValueError, match='oversized_file'):
    check()
  path.write_bytes(data[:-1])
  with pytest.raises(ValueError):
    check()
  path.unlink()
  with pytest.raises(FileNotFoundError):
    check()
  os.mkfifo(path)
  with pytest.raises(ValueError, match='not_regular_file'):
    check()
  path.unlink()
  other = path.with_name('alternate')
  atomic_json(other, value)
  path.symlink_to(other)
  with pytest.raises(ValueError, match='symlink_refused'):
    check()
  path.unlink()
  atomic_json(path, dict(value, enabled=False) if target == 'config' else dict(value, boot_id='previous'))
  with pytest.raises(ValueError, match='session_not_armed'):
    check()
  atomic_json(path, value)
  assert check() == (CONFIG, arm)


def test_change_between_stream_auth_and_validation_does_not_reuse_config(reader, monkeypatch):
  ingress, arm = reader
  feature = api()
  add_sources(ingress.cache, 8, BASE)
  monkeypatch.setattr(feature, 'clock_ns', lambda: BASE+120_000_000)
  assert ingress.session(BASE) == (CONFIG, arm)
  async def change(*_):
    atomic_json(ingress.config_path, dict(CONFIG, enabled=False))
  monkeypatch.setattr(feature, 'refresh_sources', change)
  with pytest.raises(ValueError, match='session_not_armed'):
    asyncio.run(feature.ingest(ingress, CONFIG['token'], arm['epoch'], json.dumps(raw_packet(8, BASE)), BASE+100_000_000))
  assert not (ingress.runtime/'commit.json').exists()


@pytest.mark.parametrize('failure', ['missing', 'changed', 'link', 'oversize'])
def test_final_arm_check_cannot_reuse_initial_bytes(reader, monkeypatch, failure):
  ingress, arm = reader
  add_sources(ingress.cache, 10, BASE)
  path = ingress.files.arm
  write = ingress.files.write
  def change(fd, data):
    result = write(fd, data)
    if (ingress.runtime/'commit.pending').exists():
      if failure == 'missing':
        path.unlink()
      elif failure == 'changed':
        atomic_json(path, dict(arm, epoch='b'*32))
      elif failure == 'link':
        path.rename(ingress.runtime/'old')
        path.symlink_to(ingress.runtime/'old')
      else:
        path.write_bytes(json.dumps(arm).encode().ljust(4097))
    return result
  monkeypatch.setattr(ingress.files, 'write', change)
  with pytest.raises((ValueError, OSError)):
    ingress.accept(raw_packet(10, BASE), CONFIG['token'], BASE+145_000_000)
  assert not ingress.last and not (ingress.runtime/'commit.json').exists()
  assert not (ingress.runtime/'observation.json').exists()


def test_native_binary_exactness_and_path_validation(tmp_path):
  native = pytest.importorskip('openpilot.selfdrive.modeld.sidevision_track._session_io_pyx')
  config, arm = os.fsencode(tmp_path/'config'), os.fsencode(tmp_path/'arm')
  for size in (0, 1, 4095, 4096):
    a = bytes(range(256))*16
    b = a[::-1]
    (tmp_path/'config').write_bytes(a[:size])
    (tmp_path/'arm').write_bytes(b[:size])
    assert native.session_bytes(config, arm) == (a[:size], b[:size])
    assert native.tmpfs_arm_bytes(arm) == b[:size]
  for args in [(config+b'\x00', arm), (config, arm+b'\x00tail')]:
    with pytest.raises(ValueError, match='null'):
      native.session_bytes(*args)
  with pytest.raises(ValueError, match='null'):
    native.tmpfs_arm_bytes(arm+b'\x00')


@pytest.mark.parametrize('active', [True, False])
def test_status_and_nonblocking_polls_restore_web_interval_even_on_error(setup, monkeypatch, active):
  ingress, _, _ = setup
  feature = api()
  ingress.usb_listening = active
  original = sys.getswitchinterval()
  expected = min(original, feature.OBSERVATION_SWITCH_S) if active else original
  observed = []
  def fail(*args):
    observed.append(sys.getswitchinterval())
    raise RuntimeError('simulated read error')
  monkeypatch.setattr(feature, 'status_snapshot', fail)
  with pytest.raises(RuntimeError, match='simulated'):
    asyncio.run(feature.status_data(ingress, {}, None))
  assert sys.getswitchinterval() == original
  with pytest.raises(RuntimeError, match='simulated'), feature.input_timeslice(ingress):
    feature.collect_ready(ingress, SimpleNamespace(update=fail), None, {})
  assert observed == [expected, expected]
  assert sys.getswitchinterval() == original


def test_stream_status_and_immediate_disarm_use_current_files(reader, monkeypatch):
  import socket
  import aiohttp
  from test_observation_stream import PATH, headers, isolated
  from openpilot.selfdrive.modeld.sidevision_track.session import Sessions
  ingress, arm = reader
  feature = api()
  mode = 'paired-v1' if ingress.files.session_io else 'python-v1'

  async def run():
    with socket.socket() as sock:
      sock.bind(('127.0.0.1', 0))
      port = sock.getsockname()[1]
    async with isolated(feature, ingress, monkeypatch, port) as client, aiohttp.ClientSession() as session:
      for _ in range(100):
        if getattr(ingress, 'usb_listening', False):
          break
        await asyncio.sleep(.01)
      async with session.ws_connect(f'http://127.0.0.1:{port}'+PATH, headers=headers(arm)) as ws:
        await ws.send_bytes(json.dumps(raw_packet(1, BASE)).encode())
        assert (await ws.receive_json(timeout=1.))['accepted']
        status = await (await client.get('/api/sidevision/track/status')).json()
        assert status['application']['delivery_timing']['session_io'] == mode
        assert status['session_id'] == arm['epoch']
        Sessions(ingress).disarm()
        await ws.send_bytes(json.dumps(raw_packet(2, BASE+1)).encode())
        assert (await ws.receive(timeout=1.)).type == aiohttp.WSMsgType.CLOSE
        assert not (ingress.runtime/'commit.json').exists()

  asyncio.run(run())
