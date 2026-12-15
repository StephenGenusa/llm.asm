#!/usr/bin/env bash
# Boot a bare-metal llm.asm image in QEMU (no GPU): q35 + OVMF + KVM.
#
#   scripts/qemu/boot.sh IMAGE [OUTDIR]          (runs in the foreground)
#
# IMAGE  a .img from `make usb-img` / buildusb-writeusb.sh --build-only (attached as a
#        USB stick) or a .iso from `make iso` (attached as a CD).
# OUTDIR gets serial.sock + serial.log (COM1), mon.sock (QEMU monitor) and vars.fd
#        (default: scratch/qemu-run). Read serial.sock while the guest runs, e.g. with
#        serial_cmds.py, or the guest stalls on serial output.
#
# Environment:
#   USBDEVS       extra USB devices on the xHCI controller
#                 (default: "-device usb-kbd,bus=xhci.0"; e.g. a keyboard behind a hub:
#                 "-device usb-hub,bus=xhci.0,port=1,id=h -device usb-kbd,bus=xhci.0,port=1.2")
#   DISPLAY_MODE  gtk opens a window (default: none = headless)
#   MEM           guest RAM (default 16G)
#   FWD           host port forwarded to guest :8080 (default 18080)
#   OVMF_CODE, OVMF_VARS   firmware files (default: /usr/share/OVMF/OVMF_{CODE,VARS}_4M.fd)
set -euo pipefail
[[ $# -ge 1 ]] || { sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IMG="$(realpath "$1")"
if [[ $IMG == *.img ]]; then
  BOOTDEV="-device qemu-xhci,id=bootxhci -drive if=none,id=usbstick,format=raw,readonly=on,file=$IMG -device usb-storage,bus=bootxhci.0,drive=usbstick,bootindex=1"
else
  BOOTDEV="-drive if=none,id=cd,format=raw,readonly=on,media=cdrom,file=$IMG -device ide-cd,drive=cd,bootindex=1"
fi
OUT="$(realpath -m "${2:-$REPO/scratch/qemu-run}")"
OVMF_CODE="${OVMF_CODE:-/usr/share/OVMF/OVMF_CODE_4M.fd}"
OVMF_VARS="${OVMF_VARS:-/usr/share/OVMF/OVMF_VARS_4M.fd}"
mkdir -p "$OUT"
cp "$OVMF_VARS" "$OUT/vars.fd"
rm -f "$OUT/mon.sock" "$OUT/serial.sock" "$OUT/serial.log"
exec qemu-system-x86_64 \
  -machine q35,accel=kvm -cpu host -m "${MEM:-16G}" -smp 2 \
  -display "${DISPLAY_MODE:-none}" -vga std \
  -chardev "socket,id=ser0,path=$OUT/serial.sock,server=on,wait=off,logfile=$OUT/serial.log" \
  -serial chardev:ser0 \
  -device qemu-xhci,id=xhci ${USBDEVS:--device usb-kbd,bus=xhci.0} \
  -monitor "unix:$OUT/mon.sock,server,nowait" \
  -no-reboot \
  -drive "if=pflash,unit=0,format=raw,readonly=on,file=$OVMF_CODE" \
  -drive "if=pflash,unit=1,format=raw,file=$OUT/vars.fd" \
  $BOOTDEV \
  -netdev "user,id=n0,hostfwd=tcp:127.0.0.1:${FWD:-18080}-:8080" \
  -device e1000,netdev=n0,mac=52:54:00:12:34:56
