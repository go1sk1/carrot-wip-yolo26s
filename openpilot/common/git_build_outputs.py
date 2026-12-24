"""Read-only checks for tracked build outputs in guarded fast-forward updates."""

import hashlib
from pathlib import Path
import stat

# Stable field positions, literal filenames and no index refresh during receipt polling.
STATUS_ARGS = ('--no-optional-locks', 'status', '--porcelain=v2', '-z', '--no-renames', '--untracked-files=no', '--ignore-submodules=none')

# (Git blob in the checkout, SHA-256 of the independently reproduced build).
# Reproduce both sides with test_git_build_outputs.py before adding any new pair.
# Never run a checkout's generators, reset files or mark them assume-unchanged on a pull.
_DBC = 'opendbc_repo/opendbc/dbc/'
_FONT = 'openpilot/selfdrive/assets/fonts/'
_OUTPUTS = {
  _FONT + 'Pretendard-Medium.fnt': (
    '3663794594f7f7585f2f81a3b2ecdfa79a1dac12', '345f8f0d366f0d2ad9ca338023d773a74a2a6380355bf5dc09fbc23590af4df7',
  ),
  _FONT + 'Pretendard-Medium.png': (
    'e811c2444f7aff31c53826a1c191049292cb635a', '64bc89378b35c6ce30856ae74169e40c35a9a1806fa5360f756d7e20f0934e7d',
  ),
  _FONT + 'Pretendard-SemiBold.fnt': (
    '651bb6d4ed0c42be37235ca6e900bebc1ed467cd', 'b1f9fbbb1a2ebe2914136b808595fdd4a6a49ebf04ac96e771ef3c5d9e15462e',
  ),
  _FONT + 'Pretendard-SemiBold.png': (
    '303ed920d6e3d8d86cfc161f9416e44fea4313b9', '8b0adff33608b83af5cad084e3c6b0375563d7bb8230569c5a09ac6b2854ba9f',
  ),
  _DBC + 'hyundai_canfd_corner_radar_180_generated.dbc': (
    'a78803a8ce289b1679656c1229f5c0ddae85fa2f', '5af5acf71dc94f332549b56ff30b0ee930552c5360ace1e0336eecf5f2f330aa',
  ),
  _DBC + 'hyundai_canfd_generated.dbc': (
    '66e2f8065d5daccc30003362c45acd47001f0fdf', '4900af7363ff0e8772f19c29864f603f94fbdf37afa8c00e15791cf4da56b934',
  ),
}


def has_local_changes(repo: str | Path, status: str) -> bool:
  """Only accept plain, unstaged content changes to an exact known input/output pair."""
  if not status:
    return False
  if not status.endswith('\0'):
    return True

  root = Path(repo).resolve(strict=True)
  for record in status[:-1].split('\0'):
    # Porcelain v2: 1 XY sub mH mI mW hH hI path. Reject renames, conflicts,
    # staged edits, deletions, symlinks, mode changes and unknown records.
    fields = record.split(' ', 8)
    if len(fields) != 9 or fields[:6] != ['1', '.M', 'N...', '100644', '100644', '100644']:
      return True
    head, index, name = fields[6:]
    expected = _OUTPUTS.get(name)
    if expected is None or head != index or head != expected[0]:
      return True
    path = root / name
    mode = path.lstat().st_mode
    if not stat.S_ISREG(mode) or mode & 0o111 or path.resolve(strict=True) != path:
      return True
    with path.open('rb') as stream:
      if hashlib.file_digest(stream, 'sha256').hexdigest() != expected[1]:
        return True
  return False
