"""Prepare the optional camera adapter without sharing modeld's tinygrad state."""
from concurrent.futures import Future, InvalidStateError
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

from openpilot.selfdrive.modeld.jetlink.warp_cache import CACHE_REJECTED, CachedWarpRejected, prepare_cached

PREPARE_TIMEOUT = 60
MAX_PREPARE_WALL = 180


def runqueue_wait(process, elapsed):
  """Only credit time the low-priority worker was runnable but not scheduled."""
  pid = getattr(process, 'pid', None)
  if not isinstance(pid, int) or pid <= 0:
    return 0.
  try:
    cpu, waited, switches = map(int, Path(f'/proc/{pid}/schedstat').read_text().split())
    # Reject missing accounting, invalid samples and implausible durations.
    # schedstat reports the main thread in ns. I/O and sleep earn no credit.
    if min(cpu, waited, switches) <= 0 or cpu + waited > (elapsed + .1) * 1e9:
      return 0.
    return min(waited * 1e-9, elapsed)
  except (OSError, ValueError, OverflowError):
    return 0.


def run_preparation(command, directory, env, output, cancelled, started):
  # A cache rejection and its isolated retry share both deadlines.
  credit = 0.
  for rebuild in (False, True):
    previous_credit = credit
    process = None
    try:
      if cancelled.is_set():
        raise InterruptedError('Jetlink adapter preparation cancelled')
      elapsed = time.monotonic() - started
      if elapsed > min(PREPARE_TIMEOUT + credit, MAX_PREPARE_WALL):
        raise TimeoutError('Jetlink adapter preparation timed out')
      process = subprocess.Popen(command + (['--rebuild'] if rebuild else []),
                                 cwd=directory, env=env, stdout=output, stderr=subprocess.STDOUT)
      while process.poll() is None:
        if cancelled.wait(.05):
          raise InterruptedError('Jetlink adapter preparation cancelled')
        elapsed = time.monotonic() - started
        if elapsed > MAX_PREPARE_WALL:
          raise TimeoutError('Jetlink adapter preparation timed out')
        if elapsed > PREPARE_TIMEOUT + credit:
          # Sample only at a deadline. Repeated samples are cumulative for
          # this PID, so never add the same scheduling delay twice.
          credit = previous_credit + runqueue_wait(process, elapsed)
          if elapsed > PREPARE_TIMEOUT + credit:
            raise TimeoutError('Jetlink adapter preparation timed out')
      if not process.returncode:
        return
      if not rebuild and process.returncode == CACHE_REJECTED:
        continue
      output.seek(0)
      raise RuntimeError('Jetlink adapter preparation failed: ' + output.read().decode(errors='replace')[-2000:])
    finally:
      if process is not None and process.poll() is None:
        process.kill()
        process.wait()


class WarpPreparation:
  def __init__(self, width, height):
    self.future = Future()
    self.cancelled = threading.Event()
    self.thread = threading.Thread(target=self._prepare, args=(width, height), name='jetlink-prepare', daemon=True)
    self.thread.start()

  def _prepare(self, width, height):
    try:
      # Do not inherit modeld's realtime policy/core for the supervisor or compiler.
      if hasattr(os, 'sched_setscheduler'):
        os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
        os.sched_setaffinity(0, {0, 1, 2})
      started = time.monotonic()
      with tempfile.TemporaryDirectory(prefix='jetlink-warp-', dir='/dev/shm' if sys.platform == 'linux' else None) as directory:
        target = Path(directory) / 'warp.pkl'
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(Path(p or '.').resolve()) for p in sys.path))
        # This adapter always targets the local QCOM GPU, regardless of any
        # unrelated default-device discovery or optional external model backend.
        env.update(DEV='QCOM', WARP_DEV='QCOM')
        with (Path(directory) / 'prepare.log').open('w+b') as output:
          run_preparation([sys.executable, '-m', __name__, str(width), str(height), str(os.getpid()), str(target)],
                          directory, env, output, self.cancelled, started)
        self.future.set_result((target.read_bytes(), time.monotonic() - started))
    except InvalidStateError:
      pass  # Disconnected after preparation finished, before delivery.
    except Exception as exc:
      try:
        self.future.set_exception(exc)
      except InvalidStateError:
        pass
  def close(self):
    self.cancelled.set()
    self.future.cancel()


def main():
  import ctypes
  import signal
  width, height, parent = map(int, sys.argv[1:4])
  # A manager/modeld restart must not leave an orphan GPU compiler running.
  if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
    raise RuntimeError('Jetlink preparation parent unavailable')
  os.nice(19)
  try:
    result = prepare_cached(width, height, Path(sys.argv[4]), rebuild='--rebuild' in sys.argv[5:])
    from openpilot.common.swaglog import cloudlog
    cloudlog.warning('Jetlink camera adapter cache: %s', result)
  except CachedWarpRejected as exc:
    print(str(exc), file=sys.stderr, flush=True)
    raise SystemExit(CACHE_REJECTED) from exc


if __name__ == '__main__':
  main()
