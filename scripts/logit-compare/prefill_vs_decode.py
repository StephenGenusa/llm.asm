#!/usr/bin/env python3
"""Compare last-position logits: batched prefill vs --prefill-chunk 1 (token by token).
usage: prefill_vs_decode.py EXE MODEL [--ple PLE] [--extra ARG ...] -- TEXT"""
import array, math, subprocess, sys, tempfile, os
args = sys.argv[1:]; sep = args.index("--"); text = " ".join(args[sep+1:]); args = args[:sep]
exe, model = args[0], args[1]; extra = args[2:]
base = [exe, "-m", model, "--gpu", "0", "--max-seq", "8192"] + extra
ids = subprocess.check_output(base + ["--tokenize", "-p", text], timeout=120).split()
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "ids.u32"); open(p, "wb").write(array.array("I", map(int, ids)).tobytes())
    def run(chunk):
        x = [] if chunk is None else ["--prefill-chunk", str(chunk)]
        return array.array("f", subprocess.check_output(base + x + ["--input-ids", p, "--dump-logits"], timeout=1800))
    a, b = run(None), run(1)
cos = sum(x*y for x, y in zip(a, b)) / math.sqrt(sum(x*x for x in a) * sum(y*y for y in b))
ta = max(range(len(a)), key=a.__getitem__); tb = max(range(len(b)), key=b.__getitem__)
print(f"{len(ids)} tokens: cosine {cos:.6f}  top1 batched={ta} token-by-token={tb}  maxabs diff {max(abs(x-y) for x,y in zip(a,b)):.3f}")
