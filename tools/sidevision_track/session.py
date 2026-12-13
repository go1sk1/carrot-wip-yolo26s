#!/usr/bin/env python3
"""Configure, arm, inspect or stop a closed-track session on the comma."""
import argparse
import json
from pathlib import Path
import secrets
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from openpilot.selfdrive.modeld.sidevision_track.runtime import (
  CONFIG, RUNTIME, armed, atomic_json, clock_ns, config_id, configuration, read_json,
)
from openpilot.selfdrive.modeld.sidevision_track.strength import saved_levels


def stationary(car_state, selfdrive_state):
  return (not selfdrive_state.enabled and not selfdrive_state.active and 0 <= car_state.vEgo <= .1
          and not car_state.gasPressed)


def check_stationary():
  from openpilot.cereal import messaging
  sm = messaging.SubMaster(['carState', 'selfdriveState'])
  for _ in range(20):
    sm.update(100)
    if sm.all_checks(['carState', 'selfdriveState']):
      if stationary(sm['carState'], sm['selfdriveState']):
        return
      raise ValueError('Stop the vehicle and disengage before arming/configuring')
  raise ValueError('Fresh carState and selfdriveState are required (ignition on, assistance disengaged)')


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('action', choices=('configure', 'arm', 'disarm', 'status', 'disable'))
  parser.add_argument('--identities', type=Path, help='Jetson identity JSON, contains no pairing key')
  parser.add_argument('--bridge-output', type=Path, default=Path('/data/sidevision-track/track-bridge.json'))
  parser.add_argument('--seconds', type=int, help='Optional timer; omitted means manual stop for this boot')
  args = parser.parse_args()
  if args.action in ('disarm', 'disable'):
    for name in ('arm.json', 'commit.json', 'observation.json'):
      (RUNTIME/name).unlink(missing_ok=True)
    if args.action == 'disable':
      config = configuration()
      config['enabled'] = False
      atomic_json(CONFIG, config)
    print('Sidevision track assistance stopped; native driving policy retained.')
    return
  boot_id = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
  if args.action == 'configure':
    if args.identities is None:
      parser.error('--identities is required')
    check_stationary()
    value = read_json(args.identities, 4096)
    config = {'schema': 1, 'enabled': True, 'token': secrets.token_hex(32), 'perception_sha256': value['perception_sha256']}
    # Validate before replacing an existing pairing or clearing its session.
    candidate = CONFIG.with_suffix('.candidate')
    atomic_json(candidate, config)
    try:
      configuration(candidate)
    finally:
      candidate.unlink(missing_ok=True)
    (RUNTIME/'arm.json').unlink(missing_ok=True)
    (RUNTIME/'commit.json').unlink(missing_ok=True)
    (RUNTIME/'observation.json').unlink(missing_ok=True)
    atomic_json(CONFIG, config)
    atomic_json(args.bridge_output, {'schema': 1, 'token': config['token'], 'perception_sha256': config['perception_sha256']})
    print('Configured. Copy the private bridge-output file to Jetson; its key is not printed.')
  elif args.action == 'arm':
    if args.seconds is not None and args.seconds <= 0:
      parser.error('--seconds must be positive when supplied')
    check_stationary()
    config, now_ns = configuration(), clock_ns()
    if not config['enabled']:
      raise ValueError('Track configuration is disabled')
    strength = saved_levels(CONFIG, config)
    (RUNTIME/'commit.json').unlink(missing_ok=True)
    (RUNTIME/'observation.json').unlink(missing_ok=True)
    atomic_json(RUNTIME/'arm.json', {'schema': 1, 'boot_id': boot_id, 'epoch': uuid.uuid4().hex, 'strength': strength,
      'config_id': config_id(config), 'issued_ns': now_ns,
      'expires_ns': None if args.seconds is None else now_ns+args.seconds*1_000_000_000})
    print('Closed-track assistance started; '+('manual stop for this boot.' if args.seconds is None else f'timer {args.seconds}s.'))
  else:
    try:
      config, arm, now_ns = configuration(), read_json(RUNTIME/'arm.json'), clock_ns()
      value = {'armed': armed(config, arm, now_ns, boot_id), 'manual_session': arm['expires_ns'] is None,
               'expires_in_s': None if arm['expires_ns'] is None else max(0., (arm['expires_ns']-now_ns)/1e9)}
    except (OSError, ValueError, KeyError):
      value = {'armed': False}
    print(json.dumps(value))


if __name__ == '__main__':
  main()
