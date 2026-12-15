#!/usr/bin/env bash
# Boot an image in QEMU with a given USB topology, print the xHCI keyboard driver's
# "USB:" report, type "help" on the emulated keyboard and check the shell ran it.
#
#   scripts/qemu/usb_kbd_test.sh IMAGE NAME ["USBDEVS"]
#
# NAME names the run directory (scratch/qemu-usb-NAME). USBDEVS as in boot.sh, e.g.
#   direct keyboard     "-device usb-kbd,bus=xhci.0"
#   behind a hub        "-device usb-hub,bus=xhci.0,port=1,id=h -device usb-kbd,bus=xhci.0,port=1.2"
#   no keyboard         "-device usb-mouse,bus=xhci.0"
# Without a GPU the boot ends at the m0> shell, which is all this needs.
set -euo pipefail
[[ $# -ge 2 ]] || { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
IMG="$(realpath "$1")"; NAME=$2
R="$REPO/scratch/qemu-usb-$NAME"; rm -rf "$R"
USBDEVS="${3:--device usb-kbd,bus=xhci.0}" "$HERE/boot.sh" "$IMG" "$R" >/dev/null 2>&1 &
QPID=$!
trap 'kill $QPID 2>/dev/null || true' EXIT
for _ in $(seq 20); do [[ -S $R/serial.sock ]] && break; sleep 1; done
for _ in $(seq 300); do
  grep -aq "m0>" "$R/serial.log" 2>/dev/null && break
  python3 -I "$HERE/serial_cmds.py" "$R/serial.sock" >/dev/null 2>&1 || sleep 1   # drain
done
python3 -I "$HERE/serial_cmds.py" "$R/serial.sock" pci >/dev/null
for k in h e l p ret; do python3 -I "$HERE/monitor.py" "$R/mon.sock" "sendkey $k" >/dev/null; done
sleep 3
python3 -I "$HERE/serial_cmds.py" "$R/serial.sock" >/dev/null
usb=$(tr -d '\r' < "$R/serial.log" | grep -aE '^USB:' | tr '\n' '|')
ran=$(tr -d '\r' < "$R/serial.log" | grep -ac '^help memmap' || true)
echo "[$NAME] ${usb:-no USB: line}  typed-help-ran=$ran"
python3 -I "$HERE/monitor.py" "$R/mon.sock" quit >/dev/null 2>&1 || true
wait $QPID 2>/dev/null || true
