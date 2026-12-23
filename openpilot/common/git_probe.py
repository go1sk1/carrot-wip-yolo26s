"""Compare remote commits without invalidating the device updater's .git timestamp guard."""
from collections.abc import Awaitable, Callable
from pathlib import Path
import re
import tempfile

Git = Callable[..., Awaitable[tuple[int, str]]]
_oid = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
_last: tuple[str, str, int, int] | None = None


class ProbeError(Exception):
  pass


class MissingBranch(ProbeError):
  pass


async def compare_remote(git: Git, head: str, remote: str, branch: str, network_timeout: float) -> tuple[str, int, int]:
  """Return a freshly advertised tip and exact ahead/behind counts. Never use a stale tracking ref."""
  global _last
  ref = f"refs/heads/{branch}"
  rc, output = await git(["ls-remote", "--exit-code", "--refs", "--", remote, ref], timeout=network_timeout)
  if rc == 2:
    raise MissingBranch("Remote branch not found")
  if rc:
    raise ProbeError(output or "Remote check failed")
  tips = []
  for line in output.splitlines():
    oid, sep, name = line.partition("\t")
    if sep and name == ref:
      tips.append(oid)
  if len(tips) != 1 or not _oid.fullmatch(tips[0]) or not _oid.fullmatch(head):
    raise ProbeError("Invalid branch response")
  tip = tips[0]
  if head == tip:
    return tip, 0, 0
  if _last is not None and _last[:2] == (head, tip):
    return tip, _last[2], _last[3]

  compare = ["rev-list", "--left-right", "--count", f"{head}...{tip}"]
  rc, counts = await git(compare)
  if rc:
    # Even --no-write-fetch-head can touch objects, remote refs and reflogs.
    # Borrow local objects read-only and fetch only the missing history in a
    # private bare repository. No checkout, index or active ref is updated.
    rc, common = await git(["rev-parse", "--path-format=absolute", "--git-common-dir"])
    if rc or not Path(common).is_absolute():
      raise ProbeError("Cannot locate Git objects")
    root = Path(common)
    with tempfile.TemporaryDirectory(prefix="carrot-probe-") as name:
      probe = Path(name)
      rc, _ = await git(["init", "--bare", "--quiet", "--template=", name])
      if rc:
        raise ProbeError("Cannot create temporary Git repository")
      (probe / "objects/info").mkdir(exist_ok=True)
      (probe / "objects/info/alternates").write_text(f"{root / 'objects'}\n")
      (probe / "HEAD").write_text(f"{head}\n")
      if (root / "shallow").is_file():
        (probe / "shallow").write_bytes((root / "shallow").read_bytes())
      prefix = [f"--git-dir={name}", "--bare", "-c", f"include.path={root / 'config'}"]
      rc, _ = await git([*prefix, "fetch", "--quiet", "--no-tags", "--no-recurse-submodules", "--no-auto-maintenance",
                         "--filter=tree:0", "--refmap=", "--", remote, ref], timeout=network_timeout)
      if rc or (probe / "FETCH_HEAD").read_text().split("\t", 1)[0] != tip:
        raise ProbeError("Could not confirm remote commit")
      rc, counts = await git([*prefix, *compare])
  parts = counts.split()
  if rc or len(parts) != 2 or not all(x.isdigit() for x in parts):
    raise ProbeError("Cannot compare Git commits")
  ahead, behind = map(int, parts)
  _last = head, tip, ahead, behind
  return tip, ahead, behind
