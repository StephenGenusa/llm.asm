#!/usr/bin/env python3
"""Send one command to a QEMU HMP monitor socket and print the reply.
usage: monitor.py SOCK 'screendump /abs/path.ppm' | 'sendkey ret' | 'quit'"""
import socket, sys, time

s = socket.socket(socket.AF_UNIX)
s.connect(sys.argv[1])
s.settimeout(2)
def drain():
    buf = b""
    try:
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
    except socket.timeout:
        pass
    return buf.decode(errors="replace")
drain()  # banner
s.sendall(sys.argv[2].encode() + b"\n")
time.sleep(0.5)
print(drain())
