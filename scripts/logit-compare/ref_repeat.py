#!/usr/bin/env python3
"""Run the llama.cpp reference (tests/reference_logits.cpp) K times on the first N ids; print the
cosine of each run vs run 0 (checks that the reference itself is deterministic).
usage: ref_repeat.py EXE REF REFMODEL LLAMADIR N K [extra tokenizer args...]"""
import array, math, subprocess, sys
exe, ref, refmodel, llamadir, n, k = sys.argv[1:7]; extra = sys.argv[7:]
ids = subprocess.check_output([exe, "-m", refmodel, "--tokenize", "-p", " List the prime numbers below twenty and explain your method." * 200] + extra, timeout=120).split()[:int(n)]
raw = array.array("I", map(int, ids)).tobytes()
runs = [array.array("f", subprocess.check_output([ref, refmodel], input=raw, cwd=llamadir, stderr=subprocess.DEVNULL, timeout=1800)) for _ in range(int(k))]
cos = lambda a, b: sum(x*y for x, y in zip(a, b)) / math.sqrt(sum(x*x for x in a) * sum(y*y for y in b))
print(f"ref N={n}: " + " ".join(f"{cos(r, runs[0]):.5f}" for r in runs[1:]))
