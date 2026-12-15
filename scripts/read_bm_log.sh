#!/usr/bin/env bash
# Print the bare-metal boot log that the llm.asm UEFI OS saved in the UEFI
# variable LlmAsmLog (00-engine/baremetal/bmlog.inc), after rebooting into Linux.
#
#   scripts/read_bm_log.sh            print the log (and save a copy under ./scratch)
#   scripts/read_bm_log.sh --raw      write the raw text to stdout only
#   sudo scripts/read_bm_log.sh --clear   delete the variable from NVRAM
#
# The variable holds a 32-byte header ('LLMLOG01', bytes logged, flush number,
# head bytes, skipped flag), the first bytes of the boot, and the newest bytes.
set -euo pipefail
VAR=${BMLOG_VAR:-/sys/firmware/efi/efivars/LlmAsmLog-4c4c4d41-534d-4c4f-4721-6c6f67210001}

if [[ -z ${BMLOG_VAR:-} && ! -d /sys/firmware/efi/efivars ]]; then
    echo "error: no /sys/firmware/efi/efivars (not booted with UEFI?)" >&2
    exit 1
fi
if [[ ! -e $VAR ]]; then
    echo "No LlmAsmLog variable: the bare-metal OS saved no log (or it was cleared)." >&2
    exit 1
fi
if [[ ${1:-} == --clear ]]; then
    chattr -i "$VAR" 2>/dev/null || true
    rm -f "$VAR"
    echo "LlmAsmLog deleted."
    exit 0
fi

python3 -I - "$VAR" "${1:-}" <<'EOF'
import os, struct, sys, time
path, mode = sys.argv[1], sys.argv[2]
data = open(path, 'rb').read()[4:]          # efivarfs prefixes the 4-byte attributes
if len(data) < 32 or data[:8] != b'LLMLOG01':
    sys.exit("LlmAsmLog has an unknown format")
total, flush = struct.unpack_from('<QQ', data, 8)
head, skipped = struct.unpack_from('<II', data, 24)
body = data[32:]
text = body[:head].decode('latin1')
if skipped:
    text += f"\n[... {total - (len(body))} bytes not kept ...]\n"
text += body[head:].decode('latin1')
if mode == '--raw':
    sys.stdout.write(text)
    sys.exit()
print(f"LlmAsmLog: flush #{flush}, {total} bytes logged, {len(body)} kept"
      + (" (middle skipped)" if skipped else ""))
print("-" * 72)
print(text)
os.makedirs('scratch', exist_ok=True)
out = time.strftime('scratch/bmlog-%Y%m%d-%H%M%S.txt')
open(out, 'w').write(text)
print("-" * 72)
print(f"saved a copy to {out}")
EOF
