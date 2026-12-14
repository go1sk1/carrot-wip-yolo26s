"""Production mailbox operations, JS-60 deadlines and revocation under load."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys

import pytest

from test_source_history import api
from test_track import BASE, CONFIG, add_sources, raw_packet
from test_track import setup as setup
from openpilot.selfdrive.modeld.sidevision_track import mailbox_io
from openpilot.selfdrive.modeld.sidevision_track.runtime import MAX_BYTES, atomic_json, read_json, read_observation


@pytest.fixture(params=['standard', 'tmpfs'])
def writer(setup, request):
  ingress, _, arm = setup
  if request.param == 'tmpfs':
    if sys.platform != 'linux':
      pytest.skip('Linux tmpfs operations')
    # Force the same functions on pytest's private directory. The system
    # selector never enables them for a general-purpose directory.
    ingress.files = mailbox_io.MailboxFiles(ingress.runtime)
  else:
    ingress.files = os
  return ingress, arm


def test_unverified_storage_is_never_selected(tmp_path, monkeypatch):
  assert mailbox_io.mailbox_files(tmp_path) is os
  assert mailbox_io.mailbox_files(Path('/dev/shm/..')) is os
  monkeypatch.setattr(Path, 'read_text', lambda *args: 'unrecognized')
  assert mailbox_io.mailbox_files(Path('/dev/shm/sidevision-track')) is os


@pytest.mark.parametrize('frame,check,validated,staged,committed,phase', [
  # For a commit expiry only the final age is in the report. Use an
  # intermediate, still fresh write time to reach that same final check.
  (4724, 149292, 150267, 151000, 209553, 'commit'),
  (4777, 161627, 199362, 199800, 201637, 'commit'),
  (4883, 169386, 171473, 200812, None, 'observation'),
  (4627, 189384, 202192, None, None, 'validation'),
])
def test_js60_expiry_and_immediate_recovery(writer, monkeypatch, frame, check, validated, staged, committed, phase):
  ingress, arm = writer
  feature = api()
  add_sources(ingress.cache, frame, BASE)
  marks = [check]*3 + [t for t in (validated, staged, committed) if t is not None]
  end = marks[-1]
  times = iter(marks)
  monkeypatch.setattr(feature, 'clock_ns', lambda: BASE + 1000*next(times, end+3000))
  raw = json.dumps(raw_packet(frame, BASE))
  reply = asyncio.run(feature.ingest(ingress, CONFIG['token'], arm['epoch'], raw, BASE + check*1000))
  assert not reply['accepted'] and reply['expired_age_ms'] == end/1000 and reply['expired_phase'] == phase
  assert not list(ingress.runtime.glob('*.pending'))
  assert not any((ingress.runtime/p).exists() for p in ('observation.json','commit.json'))
  timing = ingress.delivery_timing(arm['epoch'])
  assert timing['mailbox_io'] == ('standard' if ingress.files is os else 'tmpfs-v1')
  failed = timing['last_expired']
  assert failed['elapsed_ms'] == (end-check)/1000 and failed['phase'] == phase
  assert failed['frame_id'] == frame and failed['thread_cpu_ms'] >= 0
  assert not ingress.delivery_timing('another-epoch')
  # Same payload class, new exact source. A failed attempt cannot be reused.
  stamp = BASE+100_000_000
  add_sources(ingress.cache, frame+1, stamp)
  monkeypatch.setattr(feature, 'clock_ns', lambda: stamp+check*1000)
  raw = json.dumps(raw_packet(frame+1, stamp))
  reply = asyncio.run(feature.ingest(ingress, CONFIG['token'], arm['epoch'], raw, stamp+check*1000))
  assert reply['accepted'] and 'expired_phase' not in reply
  data, marker = read_observation(ingress.runtime, arm)
  assert data['source_frame_id'] == frame+1
  assert marker['sha256'] == hashlib.sha256((ingress.runtime/'observation.json').read_bytes()).hexdigest()
  assert not (ingress.runtime/'observation.json').stat().st_mode & 0o077
  assert not (ingress.runtime/'commit.json').stat().st_mode & 0o077


@pytest.mark.parametrize('fault', ['rearm','short_write','marker_error','failed_read','symlink'])
def test_never_replay_publication_after_failure(writer, monkeypatch, fault):
  ingress, arm = writer
  io = ingress.files
  root = ingress.runtime
  add_sources(ingress.cache, 1, BASE)
  packet = raw_packet(1, BASE)
  original = io.write
  calls = []

  def write(fd, data):
    calls.append(len(data))
    if fault == 'short_write':
      return original(fd, data[:-1])
    result = original(fd, data)
    if len(calls) == 2:
      if fault == 'rearm':
        atomic_json(root/'arm.json', dict(arm, epoch='a'*32))
      elif fault == 'failed_read':
        (root/'arm.json').unlink()
      elif fault == 'marker_error':
        raise OSError('failed during marker write')
    return result

  if fault == 'symlink':
    (root/'observation.pending').symlink_to(root/'arm.json')
  monkeypatch.setattr(io, 'write', write)
  with pytest.raises((OSError, ValueError)):
    ingress.accept(packet, CONFIG['token'], BASE+100_000_000)
  assert len(calls) == {'short_write':1, 'symlink':0}.get(fault, 2)
  assert not ingress.last and not list(root.glob('*.pending'))
  assert not (root/'commit.json').exists() and not (root/'observation.json').exists()
  if fault == 'symlink':
    assert read_json(root/'arm.json') == arm


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux tmpfs operations')
def test_arm_limits_links_and_non_regular_files(tmp_path):
  files = mailbox_io.MailboxFiles(tmp_path)
  arm = tmp_path/'arm.json'
  with pytest.raises(FileNotFoundError):
    read_json(arm,4096,io=files)
  arm.write_bytes(b'{}'+b' '*4094)
  assert read_json(arm,4096,io=files) == {}
  arm.write_bytes(b'{}'+b' '*4095)
  with pytest.raises(ValueError, match='oversized_file'):
    read_json(arm,4096,io=files)
  arm.unlink()
  os.mkfifo(arm)
  with pytest.raises(ValueError, match='not_regular_file'):
    read_json(arm,4096,io=files)
  arm.unlink()
  arm.symlink_to(tmp_path/'other')
  with pytest.raises(ValueError, match='symlink_refused'):
    read_json(arm,4096,io=files)
  with pytest.raises(ValueError, match='invalid_mailbox_path'):
    files.open(tmp_path/'unrelated',os.O_RDONLY)
  with pytest.raises(ValueError, match='invalid_mailbox_path'):
    files.replace(tmp_path/'observation.pending',arm)
  with pytest.raises(ValueError, match='oversized_file'):
    files.write(-1,bytes(MAX_BYTES+1))
  with pytest.raises(ValueError, match='oversized_file'):
    files.read(-1,4098)


@pytest.mark.parametrize('age', [199999999,200000000,200000001])
def test_full_deadline_at_final_check(writer, age):
  ingress, arm = writer
  add_sources(ingress.cache, 1, BASE)
  packet = raw_packet(1, BASE)
  times = iter([BASE+172_000_000, BASE+173_000_000, BASE+age])
  def send():
    ingress.accept(packet, CONFIG['token'], BASE+170_000_000, clock=lambda:next(times))
  if age < 200000000:
    send()
    assert read_observation(ingress.runtime,arm)[0]['source_frame_id'] == 1
  else:
    with pytest.raises(ValueError, match='stale_or_future_source'):
      send()
    assert not (ingress.runtime/'commit.json').exists() and not (ingress.runtime/'observation.json').exists()
