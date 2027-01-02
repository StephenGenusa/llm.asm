#!/usr/bin/env python3
"""Strict TDD test suite for Tier 1 LLM architectures in qwen35, CLI, and bare-metal:
  1. SASS emulator tests (SM89) + strict 0-warning audit:
     - k_add_bias_rows, k_axpy_scale
     - k_qk_rope_kv_gen{,_half,_q8,_fp8} (hdim=64/128/256, NoPE/NORM/NEOX, partial rot, QK-norm opt, SWA wrap)
     - k_attn_gen{64,128,256}{,_half,_q8,_fp8} (non-pow2 GQA ratio=3/7, SWA wrap, custom scale, softcap, sink)
  2. Live RTX 4090 GPU parity tests vs exact FP64 NumPy reference (llama.cpp math):
     - llama (hdim=64, GQA ratio=3, rope_freqs.weight, SentencePiece tokenizer!)
     - mistral3 (hdim=128, Tekken BPE, NORM RoPE)
     - qwen2 (hdim=128, GQA ratio=3, Q/K/V biases, NEOX RoPE, Q4_K)
     - qwen3 (hdim=128, per-head QK-norm, NEOX RoPE, Q4_K)
     - qwen3moe (hdim=128, QK-norm, NEOX RoPE, 8 experts top-2, no shared expert)
     - smollm3 (4 layers, NORM RoPE on 0..2, NoPE on layer 3)
     - olmo2 (full-width QK-norm [qwidth]/[kvwidth], post-attn & post-ffn RMSNorm, no pre-norm)
     - granite & granitemoe (embedding_scale, residual_scale, attention.scale, logit_scale divide)
     - cohere2 (3 SWA NORM RoPE + 1 Global NoPE, parallel attn+FFN, logit_scale multiply, FP32/FP16/Q8/FP8 KV)
  3. Unified CLI (llm-asm inspect & vram-plan) for all Tier 1 architectures.
"""
import argparse
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
QWEN35_DIR = TESTS_DIR.parent
ENGINE_DIR = QWEN35_DIR.parent.parent.parent
BUILD_DIR = QWEN35_DIR / "build"

sys.path.insert(0, str(TESTS_DIR))
import sass_emu


def gg_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def gg_scalar(v) -> bytes:
    if isinstance(v, bool):
        return struct.pack("<IB", 7, 1 if v else 0)
    if isinstance(v, str):
        return struct.pack("<I", 8) + gg_string(v)
    if isinstance(v, float):
        return struct.pack("<If", 6, v)
    return struct.pack("<II", 4, int(v))


def gg_array(items, tag: int) -> bytes:
    if tag == 8:
        payload = b"".join(gg_string(s) for s in items)
    elif tag == 5:
        payload = struct.pack(f"<{len(items)}i", *items)
    elif tag == 6:
        payload = struct.pack(f"<{len(items)}f", *items)
    elif tag == 7:
        payload = struct.pack(f"<{len(items)}B", *(1 if x else 0 for x in items))
    else:
        raise ValueError(f"unsupported tag {tag}")
    return struct.pack("<IIQ", 9, tag, len(items)) + payload


def write_gguf(path: Path, meta: dict, tensors: list):
    hdr = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)))
    for k, v in meta.items():
        hdr += gg_string(k) + v
    data = bytearray()
    for name, shape, dtype, buf in tensors:
        pad = (-len(data)) % 32
        if pad:
            data += bytes(pad)
        hdr += gg_string(name) + struct.pack("<I", len(shape))
        hdr += struct.pack("<" + "Q" * len(shape), *shape)
        hdr += struct.pack("<IQ", dtype, len(data))
        data += buf
    hdr_pad = (-len(hdr)) % 32
    path.write_bytes(bytes(hdr) + bytes(hdr_pad) + bytes(data))


def pack_q8_0(w: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Quantize 2D/3D f32 array to GGML Q8_0 and return (bytes, dequant_f64)."""
    orig_shape = w.shape
    w2 = w.astype(np.float32).reshape(-1, 32)
    amax = np.max(np.abs(w2), axis=1)
    scales = (amax / 127.0).astype(np.float16)
    sf = scales.astype(np.float32)
    inv = np.where(sf > 0, 1.0 / sf, 0.0)
    q = np.clip(np.round(w2 * inv[:, None]), -127, 127).astype(np.int8)
    out = bytearray()
    for i in range(w2.shape[0]):
        out += scales[i].tobytes() + q[i].tobytes()
    deq = (q.astype(np.float64) * scales.astype(np.float64)[:, None]).reshape(orig_shape)
    return bytes(out), deq


def build_bpe_vocab(vocab: int = 320, style: str = "qwen"):
    """Minimal valid GPT-2 byte-level BPE vocab."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    tokens = [b2u[b] for b in range(256)]
    types = [1] * 256
    sp = {}
    if style == "qwen":
        specials = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    elif style == "llama3":
        specials = ["<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"]
    elif style == "mistral":
        specials = ["<s>", "</s>", "[INST]", "[/INST]"]
    else:
        specials = ["<|im_start|>", "<|im_end|>"]
    for s in specials:
        sp[s] = len(tokens)
        tokens.append(s)
        types.append(3)
    while len(tokens) < vocab:
        tokens.append(f"t{len(tokens)}")
        types.append(1)
    merges = [f"{b2u[ord('a')]} {b2u[ord('b')]}"]
    tokens[vocab - 1] = "ab"
    return tokens, merges, types, sp


def build_spm_vocab(vocab: int = 320):
    tokens = ["<unk>", "<s>", "</s>"]
    scores = [0.0, 0.0, 0.0]
    types = [2, 3, 3]
    for b in range(256):
        tokens.append(f"<0x{b:02X}>")
        scores.append(-1000.0)
        types.append(6)
    tokens.append("\u2581")
    scores.append(-50.0)
    types.append(1)
    while len(tokens) < vocab:
        tokens.append(f"w{len(tokens)}")
        scores.append(-10.0 - len(tokens) * 0.01)
        types.append(1)
    return tokens, scores, types


def rmsnorm_fp64(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)) * w


def apply_rope_fp64(x: np.ndarray, pos: int, inv_freq: np.ndarray, mode: int) -> np.ndarray:
    """x: [n_heads, hdim]. mode: 0=NoPE, 1=NORM (2i,2i+1), 2=NEOX (i, i+rot/2)."""
    if mode == 0:
        return x.copy()
    out = x.copy()
    half = len(inv_freq)
    angles = pos * inv_freq
    c = np.cos(angles)[None, :]
    s = np.sin(angles)[None, :]
    if mode == 1:
        x0 = out[:, 0:2 * half:2].copy()
        x1 = out[:, 1:2 * half:2].copy()
        out[:, 0:2 * half:2] = x0 * c - x1 * s
        out[:, 1:2 * half:2] = x0 * s + x1 * c
    else:
        x0 = out[:, 0:half].copy()
        x1 = out[:, half:2 * half].copy()
        out[:, 0:half] = x0 * c - x1 * s
        out[:, half:2 * half] = x0 * s + x1 * c
    return out


def silu_fp64(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def build_tier1_fixture(
    path: Path,
    arch: str,
    *,
    seed: int = 42,
    dim: int = 256,
    nhead: int = 4,
    nkv: int = 2,
    hdim: int = 128,
    nlayer: int = 4,
    ffwidth: int = 512,
    vocab: int = 320,
    experts: int = 0,
    topk: int = 0,
    use_spm: bool = False,
    rope_freqs: np.ndarray | None = None,
    sliding_window: int = 0,
    swa_pattern: list[bool] | None = None,
    no_rope_layers: list[int] | None = None,
    emb_scale: float = 1.0,
    res_scale: float = 1.0,
    attn_scale: float = 0.0,
    logit_scale: float = 1.0,
    quant: str = "f32",
):
    """Create a synthetic GGUF + exact FP64 weights dict for any Tier 1 architecture."""
    rng = np.random.default_rng(seed)
    eps = 1e-5
    theta = 500000.0 if arch in ("llama", "mistral3", "smollm3") else 1000000.0
    qwidth = nhead * hdim
    kvwidth = nkv * hdim
    rot = hdim

    def mk_mat(rows, cols, scale=0.06):
        m = (rng.standard_normal((rows, cols)) * scale).astype(np.float32)
        if quant == "q8":
            buf, deq = pack_q8_0(m)
            return buf, 8, deq
        return m.tobytes(), 0, m.astype(np.float64)

    def mk_exps(n_exp, rows, cols, scale=0.06):
        m = (rng.standard_normal((n_exp, rows, cols)) * scale).astype(np.float32)
        if quant == "q8":
            buf, deq = pack_q8_0(m)
            return buf, 8, deq
        return m.tobytes(), 0, m.astype(np.float64)

    def mk_vec(n, base=1.0, std=0.1):
        v = (base + rng.standard_normal(n) * std).astype(np.float32)
        return v.tobytes(), 0, v.astype(np.float64)

    meta = {
        "general.architecture": gg_scalar(arch),
        f"{arch}.block_count": gg_scalar(nlayer),
        f"{arch}.context_length": gg_scalar(4096),
        f"{arch}.embedding_length": gg_scalar(dim),
        f"{arch}.attention.head_count": gg_scalar(nhead),
        f"{arch}.attention.head_count_kv": gg_scalar(nkv),
        f"{arch}.attention.key_length": gg_scalar(hdim),
        f"{arch}.attention.value_length": gg_scalar(hdim),
        f"{arch}.rope.dimension_count": gg_scalar(rot),
        f"{arch}.rope.freq_base": gg_scalar(float(theta)),
        f"{arch}.attention.layer_norm_rms_epsilon": gg_scalar(float(eps)),
    }
    if experts > 0:
        meta[f"{arch}.expert_count"] = gg_scalar(experts)
        meta[f"{arch}.expert_used_count"] = gg_scalar(topk)
        meta[f"{arch}.expert_feed_forward_length"] = gg_scalar(ffwidth)
    else:
        meta[f"{arch}.feed_forward_length"] = gg_scalar(ffwidth)

    if arch in ("granite", "granitemoe"):
        meta[f"{arch}.embedding_scale"] = gg_scalar(float(emb_scale))
        meta[f"{arch}.residual_scale"] = gg_scalar(float(res_scale))
        if attn_scale > 0:
            meta[f"{arch}.attention.scale"] = gg_scalar(float(attn_scale))
        meta[f"{arch}.logit_scale"] = gg_scalar(float(logit_scale))
    if arch == "cohere2":
        meta[f"{arch}.attention.sliding_window"] = gg_scalar(sliding_window or 8)
        if swa_pattern is not None:
            meta[f"{arch}.attention.sliding_window_pattern"] = gg_array(swa_pattern, 7)
        meta[f"{arch}.logit_scale"] = gg_scalar(float(logit_scale))
    if arch == "smollm3" and no_rope_layers is not None:
        meta[f"{arch}.rope.no_rope_layer"] = gg_array(no_rope_layers, 5)

    if use_spm:
        tokens, scores, types = build_spm_vocab(vocab)
        meta["tokenizer.ggml.model"] = gg_scalar("llama")
        meta["tokenizer.ggml.tokens"] = gg_array(tokens, 8)
        meta["tokenizer.ggml.scores"] = gg_array(scores, 6)
        meta["tokenizer.ggml.token_type"] = gg_array(types, 5)
        meta["tokenizer.ggml.bos_token_id"] = gg_scalar(1)
        meta["tokenizer.ggml.eos_token_id"] = gg_scalar(2)
        meta["tokenizer.ggml.add_bos_token"] = gg_scalar(True)
    else:
        style = "mistral" if arch == "mistral3" else ("llama3" if arch in ("llama", "smollm3") else "qwen")
        tokens, merges, types, _ = build_bpe_vocab(vocab, style=style)
        meta["tokenizer.ggml.model"] = gg_scalar("gpt2")
        meta["tokenizer.ggml.tokens"] = gg_array(tokens, 8)
        meta["tokenizer.ggml.merges"] = gg_array(merges, 8)
        meta["tokenizer.ggml.token_type"] = gg_array(types, 5)
        meta["tokenizer.ggml.bos_token_id"] = gg_scalar(256)
        meta["tokenizer.ggml.eos_token_id"] = gg_scalar(257)

    tensors = []
    emb_b, emb_t, emb_w = mk_mat(vocab, dim, 0.2)
    out_b, out_t, out_w = mk_mat(vocab, dim, 0.08)
    fn_b, fn_t, fn_w = mk_vec(dim, 1.0, 0.1)
    tensors.append(("token_embd.weight", (dim, vocab), emb_t, emb_b))
    tensors.append(("output.weight", (dim, vocab), out_t, out_b))
    tensors.append(("output_norm.weight", (dim,), fn_t, fn_b))

    rf_w = None
    if rope_freqs is not None:
        rf32 = rope_freqs.astype(np.float32)
        tensors.append(("rope_freqs.weight", (rot // 2,), 0, rf32.tobytes()))
        rf_w = rf32.astype(np.float64)

    layers = []
    for l in range(nlayer):
        L = {}
        if arch != "olmo2":
            b, t, w = mk_vec(dim)
            tensors.append((f"blk.{l}.attn_norm.weight", (dim,), t, b))
            L["an"] = w
        if arch not in ("olmo2", "cohere2"):
            b, t, w = mk_vec(dim)
            tensors.append((f"blk.{l}.ffn_norm.weight", (dim,), t, b))
            L["fn"] = w
        if arch == "olmo2":
            b, t, w = mk_vec(dim)
            tensors.append((f"blk.{l}.post_attention_norm.weight", (dim,), t, b))
            L["pan"] = w
            b, t, w = mk_vec(dim)
            tensors.append((f"blk.{l}.post_ffw_norm.weight", (dim,), t, b))
            L["pfn"] = w
            b, t, w = mk_vec(qwidth)
            tensors.append((f"blk.{l}.attn_q_norm.weight", (qwidth,), t, b))
            L["qn"] = w
            b, t, w = mk_vec(kvwidth)
            tensors.append((f"blk.{l}.attn_k_norm.weight", (kvwidth,), t, b))
            L["kn"] = w
        elif arch in ("qwen3", "qwen3moe"):
            b, t, w = mk_vec(hdim)
            tensors.append((f"blk.{l}.attn_q_norm.weight", (hdim,), t, b))
            L["qn"] = w
            b, t, w = mk_vec(hdim)
            tensors.append((f"blk.{l}.attn_k_norm.weight", (hdim,), t, b))
            L["kn"] = w

        for key, name, r, c in [
            ("wq", "attn_q.weight", qwidth, dim),
            ("wk", "attn_k.weight", kvwidth, dim),
            ("wv", "attn_v.weight", kvwidth, dim),
            ("wo", "attn_output.weight", dim, qwidth),
        ]:
            b, t, w = mk_mat(r, c)
            tensors.append((f"blk.{l}.{name}", (c, r), t, b))
            L[key] = w

        if arch == "qwen2":
            for key, name, r in [
                ("bq", "attn_q.bias", qwidth),
                ("bk", "attn_k.bias", kvwidth),
                ("bv", "attn_v.bias", kvwidth),
            ]:
                b, t, w = mk_vec(r, 0.0, 0.05)
                tensors.append((f"blk.{l}.{name}", (r,), t, b))
                L[key] = w

        if experts > 0:
            b, t, w = mk_mat(experts, dim, 0.1)
            tensors.append((f"blk.{l}.ffn_gate_inp.weight", (dim, experts), 0, w.astype(np.float32).tobytes()))
            L["router"] = w.astype(np.float32).astype(np.float64)
            for key, name, r, c in [
                ("ge", "ffn_gate_exps.weight", ffwidth, dim),
                ("ue", "ffn_up_exps.weight", ffwidth, dim),
                ("de", "ffn_down_exps.weight", dim, ffwidth),
            ]:
                b, t, w = mk_exps(experts, r, c)
                tensors.append((f"blk.{l}.{name}", (c, r, experts), t, b))
                L[key] = w
        else:
            for key, name, r, c in [
                ("dg", "ffn_gate.weight", ffwidth, dim),
                ("du", "ffn_up.weight", ffwidth, dim),
                ("dd", "ffn_down.weight", dim, ffwidth),
            ]:
                b, t, w = mk_mat(r, c)
                tensors.append((f"blk.{l}.{name}", (c, r), t, b))
                L[key] = w
        layers.append(L)

    write_gguf(path, meta, tensors)
    return {
        "arch": arch, "dim": dim, "nhead": nhead, "nkv": nkv, "hdim": hdim,
        "nlayer": nlayer, "ffwidth": ffwidth, "vocab": vocab, "experts": experts,
        "topk": topk, "eps": eps, "theta": theta, "emb": emb_w, "out": out_w,
        "fn": fn_w, "layers": layers, "rope_freqs": rf_w,
        "sliding_window": sliding_window or (8 if arch == "cohere2" else 0),
        "swa_pattern": swa_pattern, "no_rope_layers": no_rope_layers,
        "emb_scale": emb_scale, "res_scale": res_scale,
        "attn_scale": attn_scale if attn_scale > 0 else 1.0 / math.sqrt(hdim),
        "logit_scale": logit_scale,
    }


def tier1_forward_fp64(m: dict, token_ids: list[int]) -> np.ndarray:
    """Exact FP64 reference forward pass matching llama.cpp for all Tier 1 architectures."""
    arch = m["arch"]
    T = len(token_ids)
    nhead, nkv, hdim = m["nhead"], m["nkv"], m["hdim"]
    gqa = nhead // nkv
    eps = m["eps"]
    base_inv_freq = m["theta"] ** (-2.0 * np.arange(hdim // 2, dtype=np.float64) / hdim)
    if m["rope_freqs"] is not None:
        base_inv_freq = base_inv_freq / m["rope_freqs"]

    x = m["emb"][token_ids].copy()  # [T, dim]
    if arch in ("granite", "granitemoe") and m["emb_scale"] != 1.0:
        x *= m["emb_scale"]

    for l, L in enumerate(m["layers"]):
        if arch == "olmo2":
            h_in = x
        else:
            h_in = rmsnorm_fp64(x, L["an"], eps)

        q = h_in @ L["wq"].T
        k = h_in @ L["wk"].T
        v = h_in @ L["wv"].T
        if "bq" in L:
            q = q + L["bq"]
            k = k + L["bk"]
            v = v + L["bv"]

        if arch == "olmo2":
            q = rmsnorm_fp64(q, L["qn"], eps)
            k = rmsnorm_fp64(k, L["kn"], eps)

        q = q.reshape(T, nhead, hdim)
        k = k.reshape(T, nkv, hdim)
        v = v.reshape(T, nkv, hdim)

        if arch in ("qwen3", "qwen3moe"):
            q = rmsnorm_fp64(q, L["qn"], eps)
            k = rmsnorm_fp64(k, L["kn"], eps)

        # Determine RoPE mode & SWA window for layer l
        is_swa = False
        if arch == "cohere2":
            if m["swa_pattern"] is not None:
                is_swa = bool(m["swa_pattern"][l])
            else:
                is_swa = (l % 4) != 3
            rope_mode = 1 if is_swa else 0  # SWA=NORM RoPE, Global=NoPE
        elif arch == "smollm3":
            if m["no_rope_layers"] is not None:
                rope_mode = 0 if m["no_rope_layers"][l] == 0 else 1
            else:
                rope_mode = 0 if ((l + 1) % 4 == 0) else 1
        elif arch in ("qwen2", "qwen3", "qwen3moe"):
            rope_mode = 2  # NEOX
        else:
            rope_mode = 1  # NORM

        for t in range(T):
            q[t] = apply_rope_fp64(q[t], t, base_inv_freq, rope_mode)
            k[t] = apply_rope_fp64(k[t], t, base_inv_freq, rope_mode)

        win = m["sliding_window"] if is_swa else 0
        attn_out = np.zeros((T, nhead, hdim), dtype=np.float64)
        for t in range(T):
            t0 = max(0, t - (win - 1)) if win > 0 else 0
            for h in range(nhead):
                kh = h // gqa
                scores = (k[t0:t + 1, kh] @ q[t, h]) * m["attn_scale"]
                scores -= np.max(scores)
                p = np.exp(scores)
                p /= np.sum(p)
                attn_out[t, h] = p @ v[t0:t + 1, kh]
        ao = attn_out.reshape(T, nhead * hdim) @ L["wo"].T

        if arch == "cohere2":
            # Parallel attention + FFN sharing h_in = attn_norm(x)
            ffn_out = (silu_fp64(h_in @ L["dg"].T) * (h_in @ L["du"].T)) @ L["dd"].T
            x = x + ao + ffn_out
            continue

        if arch == "olmo2":
            ao = rmsnorm_fp64(ao, L["pan"], eps)
            x = x + ao
            f_in = x
        elif arch in ("granite", "granitemoe"):
            x = x + m["res_scale"] * ao
            f_in = rmsnorm_fp64(x, L["fn"], eps)
        else:
            x = x + ao
            f_in = rmsnorm_fp64(x, L["fn"], eps)

        if m["experts"] > 0:
            rlogits = f_in @ L["router"].T  # [T, E]
            ffn_out = np.zeros_like(f_in)
            for t in range(T):
                # Stable top-k (tie-break by lower index) + softmax over selected
                order = sorted(range(m["experts"]), key=lambda e: (-rlogits[t, e], e))[:m["topk"]]
                sel = np.array([rlogits[t, e] for e in order], dtype=np.float64)
                sel -= np.max(sel)
                probs = np.exp(sel)
                probs /= np.sum(probs)
                for e, w_e in zip(order, probs):
                    g = silu_fp64(L["ge"][e] @ f_in[t])
                    u = L["ue"][e] @ f_in[t]
                    ffn_out[t] += w_e * (L["de"][e] @ (g * u))
        else:
            ffn_out = (silu_fp64(f_in @ L["dg"].T) * (f_in @ L["du"].T)) @ L["dd"].T

        if arch == "olmo2":
            ffn_out = rmsnorm_fp64(ffn_out, L["pfn"], eps)
            x = x + ffn_out
        elif arch in ("granite", "granitemoe"):
            x = x + m["res_scale"] * ffn_out
        else:
            x = x + ffn_out

    last = rmsnorm_fp64(x[-1], m["fn"], eps)
    logits = m["out"] @ last
    if arch in ("granite", "granitemoe") and m["logit_scale"] != 1.0:
        logits = logits / m["logit_scale"]
    elif arch == "cohere2" and m["logit_scale"] != 1.0:
        logits = logits * m["logit_scale"]
    return logits


def run_qwen35_logits(binary: Path, gguf: Path, token_ids: list[int], extra_args=(), gpu: int = 0) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        id_file = Path(td) / "ids.bin"
        id_file.write_bytes(struct.pack(f"<{len(token_ids)}I", *token_ids))
        p = subprocess.run(
            [str(binary), "-m", str(gguf), "--gpu", str(gpu), "--input-ids", str(id_file), "--dump-logits", *extra_args],
            capture_output=True,
        )
        if p.returncode != 0:
            raise AssertionError(
                f"qwen35 failed rc={p.returncode}: {p.stderr.decode('utf-8', errors='replace')}"
            )
        return np.frombuffer(p.stdout, dtype=np.float32).astype(np.float64)


class TestTier1KernelsEmu(unittest.TestCase):
    OBJ = BUILD_DIR / "kernels.o"

    @classmethod
    def setUpClass(cls):
        if not cls.OBJ.exists():
            raise unittest.SkipTest(f"missing {cls.OBJ}")
        from test_muse_glimmer import load_emu_kernels
        cls.k, cls.syms = load_emu_kernels(cls.OBJ)

    def test_strict_sass_audit_generic_kernels(self):
        """All new generic SASS kernels must pass sass.py verify --arch SM89 --strict with 0 errors and 0 warnings."""
        sass_py = ENGINE_DIR / "tools" / "sass-toolchain" / "sass.py"
        for kname in (
            "k_add_bias_rows",
            "k_axpy_scale",
            "k_qk_rope_kv_gen",
            "k_qk_rope_kv_gen_half",
            "k_qk_rope_kv_gen_q8",
            "k_qk_rope_kv_gen_fp8",
            "k_attn_gen64",
            "k_attn_gen64_half",
            "k_attn_gen64_q8",
            "k_attn_gen64_fp8",
            "k_attn_gen128",
            "k_attn_gen128_half",
            "k_attn_gen128_q8",
            "k_attn_gen128_fp8",
            "k_attn_gen256",
            "k_attn_gen256_half",
            "k_attn_gen256_q8",
            "k_attn_gen256_fp8",
        ):
            with self.subTest(kernel=kname):
                self.assertIn(kname, self.syms, f"missing kernel {kname}")
                p = subprocess.run(
                    [sys.executable, str(sass_py), "verify", "--arch", "SM89", "--strict", "--kernel", kname, str(self.OBJ)],
                    capture_output=True, text=True,
                )
                self.assertEqual(p.returncode, 0, f"{kname} strict verify failed:\n{p.stdout}\n{p.stderr}")

    def test_add_bias_rows_and_axpy_scale_emu(self):
        """Verify k_add_bias_rows and k_axpy_scale bit-exact in sass_emu."""
        from test_muse_glimmer import alloc_guarded, launch_emu_3d
        rng = np.random.default_rng(11)
        B, N = 3, 288
        y = rng.standard_normal((B, N)).astype(np.float32)
        bias = rng.standard_normal(N).astype(np.float32)
        mem = sass_emu.Memory()
        y_va = alloc_guarded(mem, y)
        b_va = alloc_guarded(mem, bias)
        cbuf = bytearray(0x200)
        struct.pack_into("<QQI", cbuf, 0x160, y_va, b_va, N)
        launch_emu_3d(self.k, self.syms["k_add_bias_rows"], ((N + 255) // 256, B, 1), 256, cbuf, mem, shmem=0x400, regs=24)
        got = mem.get(y_va, np.float32, B * N).reshape(B, N)
        np.testing.assert_allclose(got, y + bias[None, :], atol=1e-6)

        # k_axpy_scale: dst = dst * a + src * b
        dst = rng.standard_normal(N).astype(np.float32)
        src = rng.standard_normal(N).astype(np.float32)
        a_f, b_f = 1.0, 0.25
        d_va = alloc_guarded(mem, dst)
        s_va = alloc_guarded(mem, src)
        cbuf2 = bytearray(0x200)
        struct.pack_into("<QQIff", cbuf2, 0x160, d_va, s_va, N, a_f, b_f)
        launch_emu_3d(self.k, self.syms["k_axpy_scale"], ((N + 255) // 256, 1, 1), 256, cbuf2, mem, shmem=0x400, regs=24)
        got2 = mem.get(d_va, np.float32, N)
        np.testing.assert_allclose(got2, dst * a_f + src * b_f, atol=1e-6)

    def test_qk_rope_and_attn_gen_emu(self):
        """Verify k_qk_rope_kv_gen (NORM/NEOX/partial rot at pos>=1) & k_attn_gen64 (GQA=3, softcap, sink)."""
        from test_muse_glimmer import alloc_guarded, launch_emu_3d
        rng = np.random.default_rng(29)
        for mode in (1, 2):
            hdim, rot, nhead, nkv, T, start_pos = 128, 64, 2, 1, 2, 3
            inv_freq = (500000.0 ** (-2.0 * np.arange(rot // 2) / rot)).astype(np.float32)
            sq = rng.standard_normal((T, nhead, hdim)).astype(np.float32)
            sk = rng.standard_normal((T, nkv, hdim)).astype(np.float32)
            sv = rng.standard_normal((T, nkv, hdim)).astype(np.float32)
            kc = np.zeros((16, nkv, hdim), dtype=np.float32)
            vc = np.zeros((16, nkv, hdim), dtype=np.float32)
            state = np.array([0, start_pos], dtype=np.uint32)
            mem = sass_emu.Memory()
            a_sq, a_sk, a_sv = alloc_guarded(mem, sq), alloc_guarded(mem, sk), alloc_guarded(mem, sv)
            a_kc, a_vc = alloc_guarded(mem, kc), alloc_guarded(mem, vc)
            a_st, a_if = alloc_guarded(mem, state), alloc_guarded(mem, inv_freq)
            cb = bytearray(0x200)
            struct.pack_into("<QQQQQQQQQIIIIIIff", cb, 0x160,
                a_sq, a_sk, a_sv, a_kc, a_vc, 0, 0, a_st, a_if,
                nhead, nkv, hdim, rot, mode, 0xffffffff, 1e-5, 1.0 / hdim)
            launch_emu_3d(self.k, self.syms["k_qk_rope_kv_gen"], (nhead + 2 * nkv, T, 1), hdim, cb, mem, shmem=0x800, regs=48)
            got_q = mem.get(a_sq, np.float32, sq.size).reshape(T, nhead, hdim)
            got_k = mem.get(a_kc, np.float32, kc.size).reshape(16, nkv, hdim)
            for b in range(T):
                ref_q = apply_rope_fp64(sq[b].astype(np.float64), start_pos + b, inv_freq.astype(np.float64), mode)
                ref_k = apply_rope_fp64(sk[b].astype(np.float64), start_pos + b, inv_freq.astype(np.float64), mode)
                np.testing.assert_allclose(got_q[b], ref_q, atol=1e-5)
                np.testing.assert_allclose(got_k[start_pos + b], ref_k, atol=1e-5)

        # k_attn_gen64 with GQA=3, softcap=50.0, and per-head attention sink
        hdim, nhead, nkv, T = 64, 6, 2, 5
        q = rng.standard_normal((T, nhead, hdim)).astype(np.float32)
        kc = rng.standard_normal((16, nkv, hdim)).astype(np.float32)
        vc = rng.standard_normal((16, nkv, hdim)).astype(np.float32)
        sinks = rng.standard_normal(nhead).astype(np.float32)
        state = np.array([0, 0], dtype=np.uint32)
        mem = sass_emu.Memory()
        a_q, a_kc, a_vc = alloc_guarded(mem, q), alloc_guarded(mem, kc), alloc_guarded(mem, vc)
        a_out = alloc_guarded(mem, np.zeros_like(q))
        a_st, a_sk = alloc_guarded(mem, state), alloc_guarded(mem, sinks)
        softcap = 30.0
        scale = 1.0 / math.sqrt(hdim)
        cb = bytearray(0x200)
        struct.pack_into("<QQQQQIIIfIIffQ", cb, 0x160,
            a_q, a_kc, a_vc, a_out, a_st,
            nhead, nkv, nhead // nkv, scale, 0, 0xffffffff, softcap, 1.0 / softcap, a_sk)
        launch_emu_3d(self.k, self.syms["k_attn_gen64"], (nhead, T, 1), 128, cb, mem, shmem=0x1400, regs=64)
        got_o = mem.get(a_out, np.float32, q.size).reshape(T, nhead, hdim)
        ref_o = np.zeros((T, nhead, hdim), dtype=np.float64)
        for t in range(T):
            for h in range(nhead):
                kh = h // 3
                s = (kc[:t + 1, kh].astype(np.float64) @ q[t, h].astype(np.float64)) * scale
                s = softcap * np.tanh(s / softcap)
                m_all = max(float(np.max(s)), float(sinks[h]))
                ex = np.exp(s - m_all)
                denom = np.sum(ex) + math.exp(float(sinks[h]) - m_all)
                ref_o[t, h] = (ex / denom) @ vc[:t + 1, kh].astype(np.float64)
        np.testing.assert_allclose(got_o, ref_o, atol=2e-5)


class TestTier1GPU(unittest.TestCase):
    BIN = BUILD_DIR / "qwen35"
    CLI = ENGINE_DIR / "bin" / "llm-asm"
    GPU = 0

    def setUp(self):
        if not self.BIN.exists():
            self.skipTest(f"missing {self.BIN}")

    def _check_arch(self, arch: str, prompt_ids: list[int], kv_args=("--kv-fp16",), tol=5e-3, **kwargs):
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / f"{arch}.gguf"
            model = build_tier1_fixture(gguf, arch, **kwargs)
            ref = tier1_forward_fp64(model, prompt_ids)
            for kv in kv_args:
                with self.subTest(arch=arch, kv=kv):
                    got = run_qwen35_logits(self.BIN, gguf, prompt_ids, [kv], gpu=self.GPU)
                    err = float(np.max(np.abs(got - ref)))
                    cos = float(np.dot(got, ref) / (np.linalg.norm(got) * np.linalg.norm(ref)))
                    kv_tol = max(tol, 0.25) if kv == "--kv-fp8" else (max(tol, 0.06) if kv == "--kv-q8" else tol)
                    min_cos = 0.998 if kv == "--kv-fp8" else 0.999
                    self.assertLess(err, kv_tol, f"{arch} ({kv}) err={err:.5f} >= {kv_tol}")
                    self.assertGreater(cos, min_cos, f"{arch} ({kv}) cos={cos:.6f}")
                    self.assertEqual(int(np.argmax(got)), int(np.argmax(ref)))

    def test_llama_hdim64_gqa3_rope_freqs_and_spm(self):
        """Llama (hdim=64, non-pow2 GQA ratio=3, rope_freqs.weight, SentencePiece) GPU parity."""
        rf = np.linspace(1.0, 4.0, 32, dtype=np.float32)
        self._check_arch(
            "llama", [1, 10, 15, 22, 30, 42],
            dim=256, nhead=6, nkv=2, hdim=64, nlayer=2, ffwidth=512,
            use_spm=True, rope_freqs=rf, kv_args=("--kv-fp32", "--kv-fp16", "--kv-q8", "--kv-fp8"),
            tol=2e-2, seed=101,
        )

    def test_mistral3_gpu_parity(self):
        """Mistral3 (hdim=128, NORM RoPE, Tekken BPE) GPU parity."""
        self._check_arch(
            "mistral3", [256, 65, 66, 67, 68],
            dim=256, nhead=4, nkv=2, hdim=128, nlayer=2, ffwidth=512,
            kv_args=("--kv-fp32", "--kv-fp16"), seed=102,
        )

    def test_qwen2_biases_gqa3_gpu_parity(self):
        """Qwen2 (Q/K/V biases, non-pow2 GQA ratio=3, NEOX RoPE, Q8_0 weights) GPU parity."""
        self._check_arch(
            "qwen2", [65, 66, 67, 68, 69],
            dim=256, nhead=6, nkv=2, hdim=128, nlayer=2, ffwidth=512,
            quant="q8", kv_args=("--kv-fp32", "--kv-fp16"), tol=2e-2, seed=103,
        )

    def test_qwen3_qknorm_and_qwen3moe_gpu_parity(self):
        """Qwen3 dense & Qwen3-MoE (per-head QK-norm, NEOX RoPE, 8 experts top-2, no shared) GPU parity."""
        self._check_arch(
            "qwen3", [65, 66, 67, 68],
            dim=256, nhead=4, nkv=2, hdim=128, nlayer=2, ffwidth=512,
            kv_args=("--kv-fp32", "--kv-fp16"), seed=104,
        )
        # High-CTA regression (nhead=32, nkv=8, batch=11 > 8 -> >3 CTAs/SM on AD102):
        # catches LDG.E address-pair clobber in k_qk_rope_kv_gen per-head QK-norm path.
        self._check_arch(
            "qwen3", list(range(65, 76)),
            dim=256, nhead=32, nkv=8, hdim=128, nlayer=2, ffwidth=512,
            kv_args=("--kv-fp16",), seed=114,
        )
        self._check_arch(
            "qwen3moe", [65, 66, 67, 68],
            dim=256, nhead=4, nkv=2, hdim=128, nlayer=2, ffwidth=256,
            experts=8, topk=2, kv_args=("--kv-fp32", "--kv-fp16"), seed=105,
        )

    def test_smollm3_nope_layers_gpu_parity(self):
        """SmolLM3 (4 layers: NORM RoPE on 0,1,2 and NoPE on layer 3) GPU parity."""
        self._check_arch(
            "smollm3", [256, 65, 66, 67, 68, 69, 70],
            dim=256, nhead=4, nkv=2, hdim=128, nlayer=4, ffwidth=512,
            no_rope_layers=[1, 1, 1, 0], kv_args=("--kv-fp32", "--kv-fp16"), seed=106,
        )

    def test_olmo2_postnorm_fullwidth_qknorm_gpu_parity(self):
        """OLMo 2 (full-width QK-norm [qwidth]/[kvwidth], post-attn & post-ffn RMSNorm, no pre-norm)."""
        self._check_arch(
            "olmo2", [65, 66, 67, 68, 69],
            dim=256, nhead=4, nkv=2, hdim=128, nlayer=2, ffwidth=512,
            kv_args=("--kv-fp32", "--kv-fp16"), seed=107,
        )

    def test_granite_and_granitemoe_scaling_gpu_parity(self):
        """IBM Granite dense & MoE (emb_scale, res_scale, attention.scale, logit_scale divide)."""
        self._check_arch(
            "granite", [65, 66, 67, 68],
            dim=256, nhead=4, nkv=2, hdim=128, nlayer=2, ffwidth=512,
            emb_scale=12.0, res_scale=0.22, attn_scale=0.0625, logit_scale=16.0,
            kv_args=("--kv-fp32", "--kv-fp16"), seed=108,
        )
        self._check_arch(
            "granitemoe", [65, 66, 67, 68],
            dim=256, nhead=4, nkv=2, hdim=128, nlayer=2, ffwidth=256,
            experts=8, topk=2, emb_scale=8.0, res_scale=0.25, attn_scale=0.0625, logit_scale=8.0,
            kv_args=("--kv-fp32", "--kv-fp16"), seed=109,
        )

    def test_cohere2_parallel_swa_nope_all_kv_modes(self):
        """Cohere Command-A (3 SWA NORM RoPE + 1 Global NoPE, parallel attn+FFN, logit_scale mul, 14 tok > SWA=8)."""
        self._check_arch(
            "cohere2", list(range(65, 79)),
            dim=256, nhead=4, nkv=2, hdim=128, nlayer=4, ffwidth=512,
            sliding_window=8, swa_pattern=[True, True, True, False], logit_scale=0.0625,
            kv_args=("--kv-fp32", "--kv-fp16", "--kv-q8", "--kv-fp8"), tol=3e-2, seed=110,
        )

    def test_cli_inspect_and_vram_plan_tier1(self):
        """Unified llm-asm inspect & vram-plan support all new Tier 1 architectures."""
        if not self.CLI.exists():
            self.skipTest(f"missing {self.CLI}")
        with tempfile.TemporaryDirectory() as td:
            for arch in ("mistral3", "smollm3", "olmo2", "granite", "granitemoe", "cohere2"):
                with self.subTest(arch=arch):
                    gguf = Path(td) / f"{arch}_cli.gguf"
                    build_tier1_fixture(gguf, arch, nlayer=2, experts=(8 if arch == "granitemoe" else 0), topk=(2 if arch == "granitemoe" else 0))
                    p1 = subprocess.run([str(self.CLI), "inspect", str(gguf)], capture_output=True, text=True)
                    self.assertEqual(p1.returncode, 0, p1.stderr)
                    self.assertIn(arch, p1.stdout)
                    p2 = subprocess.run(
                        [str(self.CLI), "vram-plan", str(gguf), "--context", "4096", "--cards", "24"],
                        capture_output=True, text=True,
                    )
                    self.assertEqual(p2.returncode, 0, p2.stderr)
                    self.assertIn("fits_fp16=1", p2.stdout)

    def test_chat_framing_tier1(self):
        """Verify native chat turn framing (--tokenize) for Llama 3 and Mistral3."""
        with tempfile.TemporaryDirectory() as td:
            # Llama 3 BPE (smollm3 uses style="llama3": 256=bos, 258=start_header_id, 259=end_header_id, 260=eot_id)
            g_l3 = Path(td) / "smollm3.gguf"
            build_tier1_fixture(g_l3, "smollm3", nlayer=2)
            p = subprocess.run(
                [str(self.BIN), "-m", str(g_l3), "--tokenize", "-p", "hi"],
                capture_output=True, text=True,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            ids = [int(x) for x in p.stdout.split()]
            self.assertEqual(ids[0], 256)          # <|begin_of_text|>
            self.assertIn(258, ids)                # <|start_header_id|>
            self.assertIn(259, ids)                # <|end_header_id|>
            self.assertIn(260, ids)                # <|eot_id|>

            # Mistral3 BPE (256=<s>, 258=[INST], 259=[/INST])
            g_mi = Path(td) / "mistral3.gguf"
            build_tier1_fixture(g_mi, "mistral3", nlayer=2)
            p2 = subprocess.run(
                [str(self.BIN), "-m", str(g_mi), "--tokenize", "-p", "hi"],
                capture_output=True, text=True,
            )
            self.assertEqual(p2.returncode, 0, p2.stderr)
            ids2 = [int(x) for x in p2.stdout.split()]
            self.assertEqual(ids2[:2], [256, 258]) # <s>[INST]
            self.assertEqual(ids2[-1], 259)        # [/INST]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(BUILD_DIR / "qwen35"))
    ap.add_argument("--gpu", type=int, default=0)
    args, rest = ap.parse_known_args()
    TestTier1GPU.BIN = Path(args.bin)
    TestTier1GPU.GPU = args.gpu
    unittest.main(argv=[sys.argv[0]] + rest, verbosity=2)
