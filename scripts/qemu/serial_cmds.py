#!/usr/bin/env python3
"""Type shell commands into the QEMU serial socket, draining output so the guest never stalls.
usage: serial_cmds.py SOCK 'cmd1' 'cmd2' ...   (waits for the next 'm0> ' after each)
With no commands it just drains for a second. QEMU's serial socket must be read while the guest
writes, or the guest stalls: keep calling this (or another reader) during a boot."""
import socket, sys, time
s = socket.socket(socket.AF_UNIX); s.connect(sys.argv[1]); s.settimeout(0.2)
buf = b""
def pump(sec):
    global buf
    end = time.time() + sec
    while time.time() < end:
        try:
            d = s.recv(65536)
            if d: buf += d
        except socket.timeout:
            pass
for cmd in sys.argv[2:]:
    n = buf.count(b"m0> "); t = time.time()
    for ch in cmd + "\r":
        s.send(ch.encode()); pump(0.05)
    while buf.count(b"m0> ") <= n and time.time() - t < 120:
        pump(0.3)
    print(f"{cmd}: {time.time()-t:.1f}s", flush=True)
pump(1); s.close()
