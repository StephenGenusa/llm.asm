#!/usr/bin/env python3
"""GPU hardware parity & VRAM reduction test for --kv-q8 vs --kv-fp16.

Exercises:
  1. --chat /stats reports strictly smaller reserved KV cache bytes under --kv-q8.
  2. Short prompt (vector decode path: k_qk_norm_rope_kv_q8 + k_attn_gate_256_q8):
     logit cosine similarity >= 0.999, identical top-1 token, and exact 16-token
     greedy generation match.
  3. Long prompt (>= 64 tokens, SIMT 256 prefill path: k_attn_gate_256_prefill_q8):
     logit cosine similarity >= 0.999 and identical top-1 token.
  4. Very long prompt (> 300 tokens, striped decode path: k_attn_gate_256_stripes_q8):
     logit cosine similarity >= 0.999, identical top-1 token, and factual recall.
"""
import argparse
import math
import re
import struct
import subprocess


def run_qwen35(bin_path, model, gpu, extra_args, stdin_text=None, binary=False):
    cmd = [str(bin_path), "-m", str(model), "--gpu", str(gpu), *extra_args]
    res = subprocess.run(
        cmd,
        input=stdin_text,
        capture_output=True,
        text=not binary,
        timeout=120,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout!r}\nSTDERR:\n{res.stderr!r}"
        )
    return res.stdout, res.stderr


def dump_logits(bin_path, model, gpu, extra_args):
    raw, _ = run_qwen35(
        bin_path, model, gpu, [*extra_args, "--dump-logits"], binary=True
    )
    assert len(raw) > 0 and len(raw) % 4 == 0, f"Unexpected logit byte count: {len(raw)}"
    return struct.unpack(f"<{len(raw) // 4}f", raw)


def cosine_sim(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def argmax(vals):
    return max(range(len(vals)), key=lambda i: vals[i])


def parse_cache_bytes(stats_out):
    m = re.search(r"cache bytes reserved\s*=\s*(\d+)", stats_out)
    assert m, f"Could not parse cache bytes from /stats output: {stats_out!r}"
    return int(m.group(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("binary")
    ap.add_argument("model")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    # 1. Verify Q8_0 KV reduces reserved cache bytes vs FP16
    s16, _ = run_qwen35(
        args.binary, args.model, args.gpu,
        ["--kv-fp16", "--max-seq", "4096", "--chat"],
        stdin_text="/stats\n/quit\n",
    )
    sq8, _ = run_qwen35(
        args.binary, args.model, args.gpu,
        ["--kv-q8", "--max-seq", "4096", "--chat"],
        stdin_text="/stats\n/quit\n",
    )
    b16 = parse_cache_bytes(s16)
    bq8 = parse_cache_bytes(sq8)
    print(f"CACHE BYTES @4096: FP16={b16}  Q8={bq8}  saved={b16 - bq8}")
    assert bq8 < b16, f"Expected Q8 cache bytes ({bq8}) < FP16 ({b16})"

    # 2. Short prompt parity (vector decode path)
    short_prompt = "The capital of France is"
    l_s16 = dump_logits(
        args.binary, args.model, args.gpu,
        ["--kv-fp16", "--raw", "--max-seq", "1024", "-p", short_prompt],
    )
    l_sq8 = dump_logits(
        args.binary, args.model, args.gpu,
        ["--kv-q8", "--raw", "--max-seq", "1024", "-p", short_prompt],
    )
    c_short = cosine_sim(l_s16, l_sq8)
    print(f"SHORT LOGITS: cos={c_short:.6f} top1 fp16={argmax(l_s16)} q8={argmax(l_sq8)}")
    assert c_short >= 0.999, f"Short logit cosine too low: {c_short}"
    assert argmax(l_s16) == argmax(l_sq8), "Short prompt top-1 mismatch"

    out_f16, _ = run_qwen35(
        args.binary, args.model, args.gpu,
        ["--kv-fp16", "--raw", "--max-seq", "1024", "-p", short_prompt, "-n", "16", "--temp", "0"],
    )
    out_q8, _ = run_qwen35(
        args.binary, args.model, args.gpu,
        ["--kv-q8", "--raw", "--max-seq", "1024", "-p", short_prompt, "-n", "16", "--temp", "0"],
    )
    print("SHORT FP16:", repr(out_f16.strip()))
    print("SHORT Q8:  ", repr(out_q8.strip()))
    assert out_q8.strip() == out_f16.strip(), (
        f"Short greedy mismatch:\nFP16={out_f16!r}\nQ8  ={out_q8!r}"
    )

    # 3. Long prompt (>= 64 tokens -> exercises k_attn_gate_256_prefill_q8)
    long_prompt = (
        "Let us carefully review the architecture of a bare-metal x86-64 operating system "
        "written in pure NASM assembly with zero libc and hand-assembled GPU SASS kernels. "
    ) * 6 + "In summary, the primary advantage of pure assembly is"
    l_l16 = dump_logits(
        args.binary, args.model, args.gpu,
        ["--kv-fp16", "--raw", "--max-seq", "2048", "-p", long_prompt],
    )
    l_lq8 = dump_logits(
        args.binary, args.model, args.gpu,
        ["--kv-q8", "--raw", "--max-seq", "2048", "-p", long_prompt],
    )
    c_long = cosine_sim(l_l16, l_lq8)
    print(f"LONG PREFILL LOGITS: cos={c_long:.6f} top1 fp16={argmax(l_l16)} q8={argmax(l_lq8)}")
    assert c_long >= 0.999, f"Long prefill logit cosine too low: {c_long}"
    assert argmax(l_l16) == argmax(l_lq8), "Long prefill top-1 mismatch"

    # 4. Very long prompt (> 300 tokens -> exercises k_attn_gate_256_stripes_q8 on decode!)
    stripe_prompt = (
        "Section check: memory layout uses 16-byte aligned blocks of 32 int8 values followed by "
        "one FP32 scale per block so every attention head stays aligned across positions. "
    ) * 18 + "Question: how many int8 values are in each block? Answer:"
    l_st16 = dump_logits(
        args.binary, args.model, args.gpu,
        ["--kv-fp16", "--raw", "--max-seq", "2048", "-p", stripe_prompt],
    )
    l_stq8 = dump_logits(
        args.binary, args.model, args.gpu,
        ["--kv-q8", "--raw", "--max-seq", "2048", "-p", stripe_prompt],
    )
    c_stripe = cosine_sim(l_st16, l_stq8)
    print(f"STRIPE LOGITS: cos={c_stripe:.6f} top1 fp16={argmax(l_st16)} q8={argmax(l_stq8)}")
    assert c_stripe >= 0.999, f"Striped logit cosine too low: {c_stripe}"
    assert argmax(l_st16) == argmax(l_stq8), "Striped prompt top-1 mismatch"

    out_sq8, _ = run_qwen35(
        args.binary, args.model, args.gpu,
        ["--kv-q8", "--raw", "--max-seq", "2048", "-p", stripe_prompt, "-n", "12", "--temp", "0"],
    )
    print("STRIPE Q8:", repr(out_sq8.strip()))
    assert "32" in out_sq8, f"Striped decode Q8 lost factual recall: {out_sq8!r}"

    print("ALL GPU Q8_0 KV PARITY TESTS PASS")


if __name__ == "__main__":
    main()
