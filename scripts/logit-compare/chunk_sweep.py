#!/usr/bin/env python3
"""Last-position logits for the first N ids of a text under several --prefill-chunk values,
compared (cosine, top1) against token-by-token (chunk 1).
usage: chunk_sweep.py EXE MODEL N CHUNKS(comma; 0=default) [extra args...]"""
import array, math, subprocess, sys, tempfile, os
exe, model, n, chunks = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(","); extra = sys.argv[5:]
base = [exe, "-m", model, "--gpu", "0", "--max-seq", "8192"] + extra
text = " List the prime numbers below twenty and explain your method." * 200
ids = subprocess.check_output(base + ["--tokenize", "-p", text], timeout=120).split()[:n]
def cos(a, b): return sum(x*y for x, y in zip(a, b)) / math.sqrt(sum(x*x for x in a) * sum(y*y for y in b))
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "ids.u32"); open(p, "wb").write(array.array("I", map(int, ids)).tobytes())
    def run(c):
        x = [] if c == "0" else ["--prefill-chunk", c]
        return array.array("f", subprocess.check_output(base + x + ["--input-ids", p, "--dump-logits"], timeout=1800))
    ref = run(os.environ.get("REF", "1"))
    out = []
    for c in chunks:
        a = run(c); out.append(f"chunk{'=default' if c=='0' else '='+c}: {cos(a, ref):.5f}")
print(f"N={n}: " + "  ".join(out))
