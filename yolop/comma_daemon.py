"""Optional openpilot manager process. Only listens on the private USB endpoint."""
import errno
import os
import time
from pathlib import Path

ROOT = Path("/data/yolop-project")


def main():
    from .cli import main as cli
    from .config import Config
    from .protocol import atomic_json

    os.umask(0o077)
    os.nice(8)
    key, config = ROOT / "link.key", ROOT / "settings.json"
    if not config.exists():
        atomic_json(config, Config().to_dict())
    while key.is_file():
        try:
            cli(["comma", "--host", "192.168.60.1", "--key", str(key), "--config", str(config)])
            return
        except OSError as exc:
            if exc.errno not in (errno.EADDRNOTAVAIL, errno.EADDRINUSE, errno.ENETDOWN):
                raise
            time.sleep(2)


if __name__ == "__main__":
    main()
