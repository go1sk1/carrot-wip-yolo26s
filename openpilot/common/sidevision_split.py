"""Status only. Model selection and actuation never depend on this file."""
import json
import os
from pathlib import Path
import time

MODE = 'comma-local-yolo-v1'
MODEL_SHA256 = 'f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5'
LOCAL_ID = 'comma-internal'
NAME = '콤마 내장 주행 모델'
STATUS = Path('/dev/shm/carrot-local-drive.json')


def report_local_output(frame_id, eof):
  try:
    tmp = STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(mode=MODE, pid=os.getpid(), frame=int(frame_id), eof=int(eof), updated=time.monotonic())))
    os.replace(tmp, STATUS)
  except (OSError, ValueError, TypeError):
    pass


def local_running():
  try:
    status = json.loads(STATUS.read_text())
    if (status['mode'] == MODE and type(status['pid']) is int and status['pid'] > 0
        and 0 <= time.monotonic()-status['updated'] < 2.5
        and 0 <= time.monotonic_ns()-status['eof'] < 2_500_000_000):
      os.kill(status['pid'], 0)
      return True
  except (OSError, ValueError, KeyError, TypeError, OverflowError):
    pass
  return False


def library():
  return {'mode': MODE, 'selected': LOCAL_ID, 'effective': LOCAL_ID, 'effective_name': NAME, 'sha256': MODEL_SHA256,
          'local_running': local_running(), 'effective_noo': False, 'reboot_required': False,
          'internal': NAME, 'read_only': True}
