#!/usr/bin/env python3
"""Print a GGUF file's metadata and tensor-type summary without loading the weights.

usage: gguf_info.py FILE.gguf [...] [--tensors [PREFIX]]

Skips the tokenizer vocabulary and chat template (too long to be useful). With --tensors
it also lists each tensor's name, type and shape, optionally only those starting with PREFIX.
"""
import collections
import struct
import sys

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
         10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
         17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
         23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16"}
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def rd(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]


def rstr(f):
    return f.read(rd(f, "Q")).decode("utf-8", "replace")


def rval(f, t):
    if t in SCALARS:
        return rd(f, SCALARS[t])
    if t == 8:
        return rstr(f)
    if t == 9:
        at, n = rd(f, "I"), rd(f, "Q")
        vals = [rval(f, at) for _ in range(n)]
        return vals if n <= 8 else f"[{n} x {vals[0]!r}, ...]"
    raise ValueError(f"unknown GGUF value type {t}")


def main(argv):
    files = [a for a in argv if not a.startswith("--")]
    show = "--tensors" in argv
    prefix = ""
    if show:
        i = argv.index("--tensors")
        if i + 1 < len(argv) and not argv[i + 1].endswith(".gguf"):
            prefix = argv[i + 1]
            files.remove(prefix)
    if not files:
        print(__doc__.strip())
        return 1
    for path in files:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                print(f"{path}: not a GGUF file")
                continue
            version, n_tensors, n_kv = rd(f, "I"), rd(f, "Q"), rd(f, "Q")
            print(f"===== {path}\n  GGUF v{version}, {n_tensors} tensors, {n_kv} metadata keys")
            for _ in range(n_kv):
                key = rstr(f)
                val = rval(f, rd(f, "I"))
                if key.startswith("tokenizer.ggml.") or "chat_template" in key:
                    continue
                print(f"  {key} = {val}")
            counts = collections.Counter()
            tensors = []
            for _ in range(n_tensors):
                name = rstr(f)
                dims = [rd(f, "Q") for _ in range(rd(f, "I"))]
                ttype = TYPES.get(rd(f, "I"), "?")
                rd(f, "Q")  # data offset
                counts[ttype] += 1
                tensors.append((name, ttype, dims))
            print("  tensor types:", ", ".join(f"{t} x{n}" for t, n in counts.most_common()))
            if show:
                for name, ttype, dims in tensors:
                    if name.startswith(prefix):
                        print(f"    {name:48} {ttype:8} {dims}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
