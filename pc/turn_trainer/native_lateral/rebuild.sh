#!/usr/bin/env bash
# Ubuntu 24.04, gcc/g++-mingw-w64-x86-64-win32, cmake and ninja-build.
# Rebuild in a NEW directory. Never overwrite the distributed DLL.
set -euo pipefail
export LC_ALL=C
test "$#" = 1 || { echo "usage: bash rebuild.sh NEW_WORK_DIRECTORY" >&2; exit 2; }
cd "$(dirname "$(realpath "$0")")"
work=$(realpath -m "$1")
mkdir -m 700 "$work"
SRC="$work/acados"
BUILD="$work/build"
OUTPUT="$work/K5Lateral.dll"
get_source() {
  local repo=$1 revision=$2 digest=$3 dest=$4 file="$work/$(basename "$1").tar.gz"
  if [ -n "$SOURCE_CACHE" ]; then
    cp "$SOURCE_CACHE/$(basename "$file")" "$file"
  else
    curl -fLsS --proto '=https' "https://codeload.github.com/$repo/tar.gz/$revision" -o "$file"
  fi
  printf '%s  %s\n' "$digest" "$file" | sha256sum -c -
  mkdir -p "$dest"
  tar -xzf "$file" --strip-components=1 -C "$dest"
}
SOURCE_CACHE=$(printenv SOURCE_CACHE || true)
get_source acados/acados 8af9b0ad180940ef611884574a0b27a43504311d \
    9cce8de9812ddb43aac62c8e18dc26980f7d5abfaeb3cd1d84e220abcdfa778f "$SRC"
get_source giaf/blasfeo edf92b396adddd9e548b9786f87ad290a0971329 \
    84825c30e0a68eca6da8d4009f157f4278ef0f607347af853eb49a331b67ac0d "$SRC/external/blasfeo"
get_source giaf/hpipm 7f8e8de828be86b6ae3d373e8e56f9f3b1fd45aa \
    8a19f998fbcf4d5ec68dbcc9e42bfe668feef873bb26e094990c766e4b54f505 "$SRC/external/hpipm"
CC=$(command -v x86_64-w64-mingw32-gcc-win32)
CXX=$(command -v x86_64-w64-mingw32-g++-win32)
cmake -S "$SRC" -B "$BUILD" -G Ninja -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_SYSTEM_PROCESSOR=x86_64 \
 -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
 -DCMAKE_RC_COMPILER="$(command -v x86_64-w64-mingw32-windres)" \
 -DCMAKE_AR="$(command -v x86_64-w64-mingw32-ar)" -DCMAKE_RANLIB="$(command -v x86_64-w64-mingw32-ranlib)" \
 -DBUILD_SHARED_LIBS=OFF -DACADOS_WITH_QPOASES=OFF -DACADOS_WITH_OPENMP=OFF \
 -DBLASFEO_TARGET=GENERIC -DHPIPM_TARGET=GENERIC -DTARGET=GENERIC \
 -DACADOS_INSTALL_DIR="$work/install" -DCMAKE_INSTALL_PREFIX="$work/install" -DCMAKE_BUILD_TYPE=Release \
 -DCMAKE_C_FLAGS="-Wno-implicit-function-declaration -Wno-incompatible-pointer-types"
cmake --build "$BUILD" --target acados -j 4
"$CC" -std=c11 -O2 -shared -s -static-libgcc -Wl,--image-base,0x2df9a0000,--no-insert-timestamp,--exclude-all-symbols \
  -I. -I"$SRC" -I"$SRC/external" -I"$SRC/interfaces" -I"$SRC/external/blasfeo/include" -I"$SRC/external/hpipm/include" \
  -DALIGNMENT=64 -DMEASURE_TIMINGS -Wl,--wrap=clock_gettime timer_win.c k5_lateral.c acados_solver_lat.c lat_cost/*.c lat_model/*.c \
  -Wl,--start-group "$BUILD/acados/acados.lib" "$BUILD/external/hpipm/hpipm.lib" \
  "$BUILD/external/blasfeo/blasfeo.lib" -Wl,--end-group -lm -o "$OUTPUT"
x86_64-w64-mingw32-objdump -p "$OUTPUT" | grep -E 'DLL Name|k5_'
sha256sum "$OUTPUT" K5Lateral.dll
cmp "$OUTPUT" K5Lateral.dll
