#!/usr/bin/env python3
"""Run one config K times on the first N ids; print cosine of each run vs run 0.
usage: repeat.py EXE MODEL N CHUNK(0=default) K [extra...]"""
import array, math, subprocess, sys, tempfile, os
exe, model, n, c, k = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]); extra = sys.argv[6:]
base = [exe, "-m", model, "--gpu", "0", "--max-seq", "8192"] + extra
ids = subprocess.check_output(base + ["--tokenize", "-p", " List the prime numbers below twenty and explain your method." * 200], timeout=120).split()[:n]
def cos(a, b): return sum(x*y for x, y in zip(a, b)) / math.sqrt(sum(x*x for x in a) * sum(y*y for y in b))
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "ids.u32"); open(p, "wb").write(array.array("I", map(int, ids)).tobytes())
    x = [] if c == "0" else ["--prefill-chunk", c]
    runs = [array.array("f", subprocess.check_output(base + x + ["--input-ids", p, "--dump-logits"], timeout=1800)) for _ in range(k)]
print(f"N={n} chunk={c}: " + " ".join(f"{cos(r, runs[0]):.5f}" for r in runs[1:]) + ("  (bit-identical)" if all(r == runs[0] for r in runs[1:]) else ""))
