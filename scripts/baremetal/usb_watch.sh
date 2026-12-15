#!/usr/bin/env bash
# Show which USB port each keyboard is on, live, as you replug it (Linux sysfs).
# Useful to map the motherboard's sockets to xHCI root ports and hubs, which is what
# the bare-metal driver's "USB: ... p4:K p6.3:K" line reports.
#
#   scripts/baremetal/usb_watch.sh [VID:PID] [SECONDS]
#
# Without VID:PID it follows every USB boot keyboard (HID class 3/1/1). Ctrl+C stops.
# sysfs names read BUS-PORT[.HUBPORT...]: 1-4 is root port 4 on bus 1; 1-6.3 is port 3
# of a hub on root port 6.
want=""; [[ ${1:-} == *:* ]] && { want=$1; shift; }
end=$((SECONDS + ${1:-3600}))
last=""
while (( SECONDS < end )); do
  cur=""
  for intf in /sys/bus/usb/devices/*:*; do
    [[ -f $intf/bInterfaceClass ]] || continue
    dev=$(dirname "$(readlink -f "$intf")")
    id="$(cat "$dev/idVendor" 2>/dev/null):$(cat "$dev/idProduct" 2>/dev/null)"
    if [[ -n $want ]]; then
      [[ $id == "$want" ]] || continue
    else
      [[ $(cat "$intf/bInterfaceClass")$(cat "$intf/bInterfaceSubClass")$(cat "$intf/bInterfaceProtocol") == 030101 ]] || continue
    fi
    name=$(basename "$dev"); port=${name#*-}
    if [[ $port == *.* ]]; then where="root port ${port%%.*}, behind hub port(s) ${port#*.}"
    else where="root port $port (direct)"; fi
    line="$name  $id  $(cat "$dev/product" 2>/dev/null || echo '?'): $where"
    [[ $cur == *"$line"* ]] || cur+="$line"$'\n'
  done
  [[ -z $cur ]] && cur="(no matching keyboard plugged in)"$'\n'
  if [[ $cur != "$last" ]]; then echo "--- $(date +%T)"; printf '%s' "$cur"; last=$cur; fi
  sleep 1
done
