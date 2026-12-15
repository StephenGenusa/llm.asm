#!/usr/bin/env bash
# Build NASM 2.16.03 into .tools/nasm (repo-local, not installed system-wide).
# The bare-metal sources need NASM 2.16; Ubuntu 22.04/24.04 ship 2.15.05.
# The bare-metal helper scripts (buildusb-writeusb.sh, scripts/baremetal/*) pick it
# up automatically; for make, run:  export PATH="$PWD/.tools/nasm/bin:$PATH"
set -euo pipefail
VER=2.16.03
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="$REPO/.tools/nasm"
if [[ -x $PREFIX/bin/nasm ]] && "$PREFIX/bin/nasm" -v | grep -q " $VER "; then
  echo "NASM $VER already in $PREFIX"; exit 0
fi
WORK="$REPO/scratch/nasm-build-$VER"
mkdir -p "$WORK"
cd "$WORK"
[[ -f nasm-$VER.tar.xz ]] || curl -fL -o "nasm-$VER.tar.xz" "https://www.nasm.us/pub/nasm/releasebuilds/$VER/nasm-$VER.tar.xz"
rm -rf "nasm-$VER"; tar xf "nasm-$VER.tar.xz"
cd "nasm-$VER"
./configure --prefix="$PREFIX" >/dev/null
make -j"$(nproc)" >/dev/null
make install >/dev/null 2>&1 || install -D -m755 nasm ndisasm -t "$PREFIX/bin"
"$PREFIX/bin/nasm" -v
echo "Installed in $PREFIX/bin. For make: export PATH=\"$PREFIX/bin:\$PATH\""
