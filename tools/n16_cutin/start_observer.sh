#!/bin/sh
# Start a transient observer only. Nothing in this script is installed at boot.
set -eu
root=/run/carrot-data/n16-cutin
python=/opt/carrot-jetlink/venv/bin/python
engine="$root/models/cutin-384x256.plan"
cd "$root/source"
test "$(pwd -P)" = "$root/source"
test -x "$python" && test -r "$engine" && test -r tools/n16_cutin/observe.py || exit 1
exec sudo -n systemd-run --unit=n16-cutin-observer --collect --service-type=exec \
  -p User=jetlink -p WorkingDirectory="$root/source" -p UMask=0077 \
  -p RuntimeDirectory=n16-cutin -p RuntimeDirectoryMode=0700 \
  -p ProtectSystem=strict -p ProtectHome=yes -p NoNewPrivileges=yes \
  -p PrivateNetwork=yes -p RestrictAddressFamilies=AF_UNIX -p ReadOnlyPaths=/dev/shm \
  -p InaccessiblePaths=-/run/carrot-data/sidevision-learning \
  -p ReadWritePaths=/run/n16-cutin -p LimitCORE=0 -p OOMScoreAdjust=700 \
  -p CPUWeight=10 -p Nice=15 -p CPUQuota=75% -p MemoryMax=1400M -p TasksMax=64 \
  -p Environment=OPENBLAS_NUM_THREADS=1 -p Environment=OMP_NUM_THREADS=1 \
  -p Environment=CUDA_CACHE_DISABLE=1 -p Restart=no \
  "$python" -B -m tools.n16_cutin.observe --engine "$engine" --camera wide
