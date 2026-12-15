#!/usr/bin/env bash
# Build what is STAGED in git (the index, not the working tree) for one or more
# bare-metal configurations, to check a commit builds before making it.
#
#   scripts/baremetal/verify_staged.sh "nvidia-ad10x" "nvidia-ga10x" "nvidia-ad10x DIAG=1"
#
# Each argument is TARGET plus optional make variables. The tree is checked out to
# scratch/staged-tree; models/ and the NVIDIA open-gpu-kernel-modules checkout are
# linked in from the working tree. Environment: FIRMWARE (GSP firmware),
# TEST_MODEL (asmbin for the build's test manifest).
set -euo pipefail
[[ $# -ge 1 ]] || { sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
R="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
D="$R/scratch/staged-tree"
G="${FIRMWARE:-$HOME/.cache/llm.asm/firmware/610.43.02/gsp_ga10x.bin}"
M="${TEST_MODEL:-$R/models/qwen3-0.6b-q8_0.asmbin}"
for n in "$R/.tools/nasm/bin" "$R/scratch/nasm/bin"; do [[ -x $n/nasm ]] && { export PATH="$n:$PATH"; break; }; done

rm -rf "$D"; mkdir -p "$D"
git -C "$R" checkout-index -a --prefix="$D/"
ln -s "$R/models" "$D/models"
mkdir -p "$D/00-engine/baremetal/build"
for x in "$R"/00-engine/baremetal/build/open-gpu-kernel-modules-*; do [[ -e $x ]] && ln -s "$x" "$D/00-engine/baremetal/build/"; done

for t in "$@"; do
  # shellcheck disable=SC2086  # $t is "TARGET [VAR=value ...]"
  if ! make -s -C "$D/00-engine/baremetal" qwen35-efi build/BOOTX64.EFI TARGET=$t \
        FIRMWARE="$G" GSP_FIRMWARE="$G" MODEL="$M" >"$D/build.log" 2>&1; then
    tail -20 "$D/build.log"; echo "FAIL: $t"; exit 1
  fi
  echo "ok: $t (diag dump in EFI: $(grep -ac 'DIAG: photograph' "$D/00-engine/baremetal/build/BOOTX64_QWEN35.EFI" || true))"
done
