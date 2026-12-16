"""Run on the Jetson. Uses an existing, host-key-pinned SSH account to read comma telemetry."""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import select
import subprocess
import sys
import time
from .runtime import Observer, Reject


def receive(fd, deadline):
  line = bytearray()
  while len(line) < 262144:
    remaining = (deadline - time.monotonic_ns()) * 1e-9
    if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
      raise TimeoutError('No fresh sample')
    chunk = os.read(fd, 8192)
    if not chunk:
      raise ConnectionError('Source disconnected')
    line.extend(chunk)
    if b'\n' in chunk:
      if len(line)>262144 or not line.endswith(b'\n') or line.count(b'\n')!=1:
        raise ConnectionError('Invalid stream')
      return json.loads(line)
  raise ConnectionError('Oversized sample')


def live(observer, host):
  if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.@-]{0,150}', host):
    raise ValueError('Expected a comma SSH alias')
  args = ['ssh', '-T', '-oBatchMode=yes', '-oStrictHostKeyChecking=yes', '-oForwardAgent=no',
          '-oClearAllForwardings=yes', '-oConnectTimeout=5', host,
          'cd /data/openpilot && python3 -Bu -m tools.jetlink.noo_student.comma']
  with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as child:
    try:
      first = True
      while True:
        start = time.monotonic_ns()
        nonce = secrets.token_hex(16)
        child.stdin.write((nonce + '\n').encode())
        target = start + (10_000_000_000 if first else 250_000_000)
        token, frame = receive(child.stdout.fileno(), target)
        if token != nonce or not isinstance(frame, dict):
          raise ConnectionError('Response identity mismatch')
        first = False
        try:
          result = observer.observe(frame, time.monotonic_ns() - start)
          if time.monotonic_ns()-start >= 250_000_000:
            raise Reject('expired before output')
        except (ValueError, TypeError, KeyError, IndexError, OverflowError):
          result = {'observer_only':True,'available':False}
        print(json.dumps(result, allow_nan=False), flush=True)
        time.sleep(max(0., .1 - (time.monotonic_ns()-start)*1e-9))
    finally:
      child.terminate()
      try:
        child.wait(timeout=2)
      except subprocess.TimeoutExpired:
        child.kill()


def main():
  parser = argparse.ArgumentParser()
  modes = parser.add_mutually_exclusive_group(required=True)
  modes.add_argument('--comma', help='Existing known SSH host for comma')
  modes.add_argument('--replay', action='store_true', help='Read offline feature vectors as JSON lines on stdin')
  args = parser.parse_args()
  observer = Observer()
  if args.replay:
    for line in sys.stdin:
      print(json.dumps({'observer_only':True, 'offline':True, 'prediction':observer.predict(json.loads(line)).tolist()},
                       allow_nan=False), flush=True)
  else:
    live(observer, args.comma)


if __name__ == '__main__':
  main()
