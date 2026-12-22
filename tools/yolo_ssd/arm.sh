#!/usr/bin/env bash
set -euo pipefail
source_dir=$(dirname "$(realpath "$0")")
test "$(readlink /proc/self/ns/mnt)" != "$(readlink /proc/1/ns/mnt)"
test "$(readlink /proc/self/ns/net)" != "$(readlink /proc/1/ns/net)"
for part in app data; do
  mountpoint -q "$part"
  device=$(findmnt --target "$part" -no SOURCE)
  [[ "$device" =~ ^/dev/loop[0-9]+p(1|17)$ ]]
  test "$(blockdev --getro "$device")" = 1
  mount -o remount,bind,ro,nodev,nosuid,exec "$part"
done
mount -t tmpfs -o size=128m,nodev,nosuid tmpfs app/run
mount -t tmpfs -o size=128m,nodev,nosuid,mode=1777 tmpfs app/tmp
mount -t tmpfs -o size=2m,nosuid tmpfs app/dev
mount -t proc -o ro,nosuid,nodev,noexec proc app/proc
for n in null random urandom zero; do
  touch "app/dev/$n"
  mount --bind "/dev/$n" "app/dev/$n"
done
mkdir -p app/run/carrot-data app/dev/shm
ip link set lo up
mount --bind "$PWD/data" app/run/carrot-data
mount --bind "$PWD/data/runtime" app/opt/carrot-jetlink
# Only this tmpfs copy is provisioned. The disk remains read-only and fresh.
mount -t tmpfs -o size=128m,nodev,nosuid tmpfs app/run/carrot-data/n16-cutin
cp -a data/n16-cutin/. app/run/carrot-data/n16-cutin/
chown 1000:1000 app/run/carrot-data/n16-cutin
chmod 700 app/run/carrot-data/n16-cutin
cp -r "$4/release" app/tmp/release
install -m644 "$4/channel.json" app/tmp/channel.json
chmod -R a+rX app/tmp/release
install -m755 "$1" app/run/arm
install -m644 "$source_dir/arm_test.py" app/tmp/arm_test.py
env -i PATH=/usr/sbin:/usr/bin:/sbin:/bin OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1 PYTHONUNBUFFERED=1 \
  chroot --userspec=1000:1000 app /run/arm -cpu max /opt/carrot-jetlink/venv/bin/python -B /tmp/arm_test.py "$2" "$3"
