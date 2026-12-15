#!/usr/bin/env bash
# Render the bare-metal chat pane on the host, with no hardware or QEMU.
#
#   scripts/baremetal/chat_render/run.sh [OUTDIR]     (default: scratch/chat_render)
#
# harness.asm assembles the real console.inc (glyph, fonts, scrolling), os/theme.inc
# and os/wm_split.inc (chat log, scrollback) as a Linux x86-64 program that draws into
# a 1280x800 RAM framebuffer. It prints 300 numbered lines (some wrapping), then dumps
# a PPM after each step: live, PgUp, PgUp, output while scrolled, Home, PgDn, End,
# and PgUp in the large font. With ffmpeg installed each frame is also cropped to the
# chat pane as a PNG.
#
# Everything else the chat code calls is stubbed automatically: the script assembles,
# collects the undefined symbols and adds each as a 4 KiB zeroed variable (data-like
# names) or a function returning 0, until it assembles. Edit harness.asm's _start to
# script other scenarios.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
B="$REPO/00-engine/baremetal"
OUT="$(realpath -m "${1:-$REPO/scratch/chat_render}")"
for n in "$REPO/.tools/nasm/bin" "$REPO/scratch/nasm/bin"; do [[ -x $n/nasm ]] && { export PATH="$n:$PATH"; break; }; done
mkdir -p "$OUT"; cd "$OUT"
rm -f ./*.ppm ./*.png

cp "$HERE/harness.asm" .
# The loader's %defines and macros (everything before its entry point).
awk 'NR > 1 && /^entry:/ {exit} NR > 1 {print}' "$B/loader.asm" > macros.inc
printf 'font:\n%%include "font8x8.inc"\n' > fontdata.inc

# Variables (zeroed 4 KiB) vs functions (return 0) for the auto-stubs.
DATA=" fb stride width height fb_size cursor_x cursor_y background foreground scroll_top vp_x0 vp_x1 vp_y1 tui_active font_scale chat_font draw_enabled serial_present efi_conout_en chat_log_head chat_log_count chat_view_off chat_sb_line chat_sb_col chat_sb_saved chat_log_seq chat_view_anchor wm_cur_ctag os_theme wm_focus agent_effort agent_tools_on q35_hud_metrics "
: > stubs.inc
for _ in $(seq 30); do
  if out=$(nasm -f elf64 -I"$B/" -I"$B/os/" harness.asm -o harness.o 2>&1); then break; fi
  syms=$(grep -oE "symbol \`[A-Za-z0-9_.]+' not defined" <<<"$out" | sed -E "s/symbol \`(.*)' not defined/\1/" | sort -u)
  [[ -n $syms ]] || { echo "$out" >&2; exit 1; }
  for s in $syms; do
    if [[ $DATA == *" $s "* || $s =~ ^(k_|th_|wm_[a-z]+_(sel|mode|app|ms|tick)$) ]]; then
      printf 'section .bss\n%s: resb 4096\nsection .text\n' "$s" >> stubs.inc
    else
      printf '%s:\n    xor eax,eax\n    ret\n' "$s" >> stubs.inc
    fi
  done
done
ld -o harness harness.o
./harness
if command -v ffmpeg >/dev/null; then
  for f in *.ppm; do ffmpeg -loglevel error -y -i "$f" -vf crop=780:720:0:50 "${f%.ppm}.png"; done
fi
echo "Frames in $OUT:"; ls "$OUT" | grep -E '\.(ppm|png)$' | sed 's/^/  /'
