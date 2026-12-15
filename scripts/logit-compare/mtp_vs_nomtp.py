#!/usr/bin/env python3
"""Qwen4 + PLE: prompt logits with MTP vs --no-mtp (should be bit-identical), and MTP run-to-run.
usage: mtp_vs_nomtp.py EXE MODEL PLE_GGUF"""
import array, subprocess, sys, tempfile, os
exe, model, ple = sys.argv[1:4]
base = [exe, "-m", model, "--gpu", "0", "--ple-gguf", ple, "--prefill-chunk", "9"]
ids = subprocess.check_output(base + ["--tokenize", "-p", "List the prime numbers below twenty and explain your method."], timeout=120).split()
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "i.u32"); open(p, "wb").write(array.array("I", map(int, ids)).tobytes())
    run = lambda *x: array.array("f", subprocess.check_output(base + list(x) + ["--input-ids", p, "--dump-logits"], timeout=900))
    a, b, a2 = run(), run("--no-mtp"), run()
d = max(abs(x - y) for x, y in zip(a, b))
print(f"{len(ids)} tokens: MTP run repeat identical={a == a2}; MTP vs --no-mtp: {'bit-identical' if a == b else f'max |diff| {d:.4f}'}")
