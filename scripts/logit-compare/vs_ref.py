#!/usr/bin/env python3
"""Cosine of native last-position logits vs llama.cpp reference for the first N ids.
usage: vs_ref.py EXE MODEL REF REFMODEL LLAMADIR N CHUNKS [extra native args...]"""
import array, math, subprocess, sys, tempfile, os
exe, model, ref, refmodel, llamadir, n, chunks = sys.argv[1:8]; extra = sys.argv[8:]; n = int(n)
base = [exe, "-m", model, "--gpu", "0", "--max-seq", "8192"] + extra
ids = subprocess.check_output(base + ["--tokenize", "-p", " List the prime numbers below twenty and explain your method." * 200], timeout=120).split()[:n]
raw = array.array("I", map(int, ids)).tobytes()
R = array.array("f", subprocess.check_output([ref, refmodel], input=raw, cwd=llamadir, stderr=subprocess.DEVNULL, timeout=1800))
def cos(a, b): return sum(x*y for x, y in zip(a, b)) / math.sqrt(sum(x*x for x in a) * sum(y*y for y in b))
top = lambda v: max(range(len(v)), key=v.__getitem__)
out = []
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "ids.u32"); open(p, "wb").write(raw)
    for c in chunks.split(","):
        x = [] if c == "0" else ["--prefill-chunk", c]
        a = array.array("f", subprocess.check_output(base + x + ["--input-ids", p, "--dump-logits"], timeout=1800))
        out.append(f"c{c}={cos(a, R):.4f}{'' if top(a)==top(R) else '(top1 differs)'}")
print(f"N={n}: " + "  ".join(out))
