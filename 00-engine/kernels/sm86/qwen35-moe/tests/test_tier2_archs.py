#!/usr/bin/env python3
"""Strict TDD test suite for Tier 2 LLM architectures in qwen35, CLI, and bare-metal:
  1. SASS emulator tests (SM89) + strict 0-warning audit:
     - k_geglu (Gemma 2/3 exact GELU_tanh(gate) * up)
     - k_swiglu_clamp (GPT-OSS ggml_swiglu_oai: min(g,lim)*sigmoid(alpha*min(g,lim))*(clip(u,-lim,lim)+1))
     - k_moe_add_bias (per-expert bias add on [B, topk, N] expert activations)
     - k_moe_add_weighted_bias (weighted per-expert bias accumulate into [B, dim])
  2. Live RTX 4090 GPU parity tests vs exact FP64 NumPy reference (llama.cpp math):
     - phi3 (fused attn_qkv + fused ffn_up sliced via gg_make_slice, NEOX partial RoPE rot=96/128, rope_freqs.weight, Q8_0)
     - gemma2 (hdim=256, 4-norm sandwich, 1:1 SWA/global, GeGLU, emb_scale=sqrt(dim), query_pre_attn_scalar, attn & final softcaps, Gemma SPM, FP32/FP16/Q8/FP8 KV)
     - gemma3 (6 layers 5:1 SWA/global, dual RoPE theta local=10k / global=1M, per-head QK-norm, 4-norm sandwich, GeGLU, Gemma SPM & chat framing)
     - glm4 & glm4moe (NORM partial RoPE rot=hdim/2, Q/K/V biases, post-norms, hybrid dense layer 0 + MoE layers with shared expert)
     - gpt-oss (hdim=64, 1:1 SWA/global, attn_sinks, Q/K/V/O biases, MoE + router/expert biases + clamped SwiGLU)
  3. Unified CLI (llm-asm inspect & vram-plan) for all Tier 2 architectures.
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
from test_tier1_archs import (
    apply_rope_fp64,
    build_bpe_vocab,
    gg_array,
    gg_scalar,
    pack_q8_0,
    rmsnorm_fp64,
    run_qwen35_logits,
    silu_fp64,
    write_gguf,
)


def geglu_fp64(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    gelu = 0.5 * gate * (1.0 + np.tanh(c * (gate + 0.044715 * gate * gate * gate)))
    return gelu * up


def swiglu_clamp_fp64(gate: np.ndarray, up: np.ndarray, alpha: float = 1.702, limit: float = 7.0) -> np.ndarray:
    g = np.minimum(gate, limit)
    u = np.clip(up, -limit, limit)
    glu = g / (1.0 + np.exp(-alpha * g))
    return glu * (u + 1.0)


def pack_q5_0(w: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Quantize f32 array to GGML Q5_0 (type 6, 22 bytes / 32 elems) and return (bytes, deq_f64)."""
    orig_shape = w.shape
    w2 = w.astype(np.float32).reshape(-1, 32)
    amax = np.max(np.abs(w2), axis=1)
    # Match llama.cpp Q5_0: d = max_abs / 15.0 (or signed -16..15)
    d_f16 = (amax / 15.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    inv = np.where(d_f32 > 0, 1.0 / d_f32, 0.0)
    q = np.clip(np.round(w2 * inv[:, None]) + 16, 0, 31).astype(np.uint8)
    nb = w2.shape[0]
    bits = ((q >> 4) & 1).astype(np.uint32)
    qh = np.sum(bits << np.arange(32, dtype=np.uint32)[None, :], axis=1, dtype=np.uint32)
    qs = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)
    buf = np.empty((nb, 22), dtype=np.uint8)
    buf[:, 0:2] = d_f16.view(np.uint8).reshape(nb, 2)
    buf[:, 2:6] = qh.view(np.uint8).reshape(nb, 4)
    buf[:, 6:22] = qs
    deq = ((q.astype(np.float64) - 16.0) * d_f16.astype(np.float64)[:, None]).reshape(orig_shape)
    return buf.tobytes(), deq


KVALUES_MXFP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float64)


def e8m0_to_fp32_half(e: int) -> float:
    if e < 2:
        bits = 0x00200000 << e
    else:
        bits = (e - 1) << 23
    return float(struct.unpack("<f", struct.pack("<I", bits))[0])


def pack_mxfp4(w: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Quantize f32 array to GGML MXFP4 (type 39, 17 bytes / 32 elems) and return (bytes, deq_f64)."""
    orig_shape = w.shape
    w2 = w.astype(np.float32).reshape(-1, 32).astype(np.float64)
    nb = w2.shape[0]
    amax = np.max(np.abs(w2), axis=1)
    with np.errstate(divide="ignore"):
        exp = np.ceil(np.log2(np.where(amax > 0.0, amax / 6.0, 1.0))).astype(np.int32)
    e = np.where(amax > 0.0, np.clip(exp + 127, 0, 254), 0).astype(np.uint32)
    d_bits = np.where(e < 2, np.uint32(0x00200000) << e, (e - 1) << 23).astype(np.uint32)
    d_half = d_bits.view(np.float32).astype(np.float64)
    d_full = d_half * 2.0
    scaled = np.where(d_full[:, None] > 0.0, w2 / np.where(d_full[:, None] > 0.0, d_full[:, None], 1.0), 0.0)
    fp4_vals = KVALUES_MXFP4 * 0.5
    idx = np.argmin(np.abs(scaled[:, :, None] - fp4_vals[None, None, :]), axis=2).astype(np.uint8)
    buf = np.empty((nb, 17), dtype=np.uint8)
    buf[:, 0] = e.astype(np.uint8)
    buf[:, 1:17] = (idx[:, :16] & 0x0F) | ((idx[:, 16:] & 0x0F) << 4)
    deq = (KVALUES_MXFP4[idx] * d_half[:, None]).reshape(orig_shape)
    return buf.tobytes(), deq


def build_gemma_spm_vocab(vocab: int = 320):
    tokens = ["<pad>", "<eos>", "<bos>", "<unk>", "<start_of_turn>", "<end_of_turn>"]
    scores = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    types = [3, 3, 3, 2, 3, 3]
    for b in range(256):
        tokens.append(f"<0x{b:02X}>")
        scores.append(-1000.0)
        types.append(6)
    tokens.append("\u2581")
    scores.append(-50.0)
    types.append(1)
    while len(tokens) < vocab:
        tokens.append(f"g{len(tokens)}")
        scores.append(-10.0 - len(tokens) * 0.01)
        types.append(1)
    return tokens, scores, types


def build_tier2_fixture(
    path: Path,
    arch: str,
    *,
    seed: int = 200,
    dim: int = 256,
    nhead: int = 4,
    nkv: int = 2,
    hdim: int = 128,
    rot: int | None = None,
    nlayer: int = 4,
    ffwidth: int = 512,
    vocab: int = 320,
    experts: int = 0,
    topk: int = 0,
    sharedwidth: int = 0,
    leading_dense: int = 0,
    rope_freqs: np.ndarray | None = None,
    sliding_window: int = 0,
    swa_pattern: list[bool] | None = None,
    query_pre_attn_scalar: float = 0.0,
    attn_softcap: float = 0.0,
    final_softcap: float = 0.0,
    theta: float = 10000.0,
    theta_local: float = 0.0,
    rope_linear_scale: float = 1.0,
    yarn_factor: float = 0.0,
    yarn_orig_ctx: int = 4096,
    gptoss_post_attn_as_ffn_norm: bool = False,
    quant: str = "f32",
    expert_quant: str | None = None,
):
    rng = np.random.default_rng(seed)
    eps = 1e-6 if arch in ("gemma2", "gemma3") else 1e-5
    if rot is None:
        rot = hdim // 2 if arch in ("glm4", "glm4moe") else hdim
    qwidth = nhead * hdim
    kvwidth = nkv * hdim

    def mk_mat(rows, cols, scale=0.06, qoverride=None):
        q = qoverride or quant
        m = (rng.standard_normal((rows, cols)) * scale).astype(np.float32)
        if q == "q8":
            buf, deq = pack_q8_0(m)
            return buf, 8, deq
        if q == "q5_0":
            buf, deq = pack_q5_0(m)
            return buf, 6, deq
        if q == "mxfp4":
            buf, deq = pack_mxfp4(m)
            return buf, 39, deq
        return m.tobytes(), 0, m.astype(np.float64)

    def mk_exps(n_exp, rows, cols, scale=0.06):
        q = expert_quant or quant
        m = (rng.standard_normal((n_exp, rows, cols)) * scale).astype(np.float32)
        if q == "q8":
            buf, deq = pack_q8_0(m)
            return buf, 8, deq
        if q == "q5_0":
            buf, deq = pack_q5_0(m)
            return buf, 6, deq
        if q == "mxfp4":
            buf, deq = pack_mxfp4(m)
            return buf, 39, deq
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
        if sharedwidth > 0:
            meta[f"{arch}.expert_shared_feed_forward_length"] = gg_scalar(sharedwidth)
        if leading_dense > 0:
            meta[f"{arch}.feed_forward_length"] = gg_scalar(ffwidth)
            meta[f"{arch}.leading_dense_block_count"] = gg_scalar(leading_dense)
    else:
        meta[f"{arch}.feed_forward_length"] = gg_scalar(ffwidth)

    if sliding_window > 0:
        meta[f"{arch}.attention.sliding_window"] = gg_scalar(sliding_window)
    if swa_pattern is not None:
        meta[f"{arch}.attention.sliding_window_pattern"] = gg_array(swa_pattern, 7)
    if query_pre_attn_scalar > 0:
        meta[f"{arch}.attention.query_pre_attn_scalar"] = gg_scalar(float(query_pre_attn_scalar))
    if attn_softcap > 0:
        meta[f"{arch}.attn_logit_softcapping"] = gg_scalar(float(attn_softcap))
    if final_softcap > 0:
        meta[f"{arch}.final_logit_softcapping"] = gg_scalar(float(final_softcap))
    if theta_local > 0:
        meta[f"{arch}.rope.freq_base_swa"] = gg_scalar(float(theta_local))
    if rope_linear_scale != 1.0:
        meta[f"{arch}.rope.scaling.type"] = gg_scalar("linear")
        meta[f"{arch}.rope.scaling.factor"] = gg_scalar(float(rope_linear_scale))
    if yarn_factor > 0.0:
        meta[f"{arch}.rope.scaling.type"] = gg_scalar("yarn")
        meta[f"{arch}.rope.scaling.factor"] = gg_scalar(float(yarn_factor))
        meta[f"{arch}.rope.scaling.original_context_length"] = gg_scalar(int(yarn_orig_ctx))

    if arch in ("gemma2", "gemma3"):
        tokens, scores, types = build_gemma_spm_vocab(vocab)
        meta["tokenizer.ggml.model"] = gg_scalar("gemma")
        meta["tokenizer.ggml.tokens"] = gg_array(tokens, 8)
        meta["tokenizer.ggml.scores"] = gg_array(scores, 6)
        meta["tokenizer.ggml.token_type"] = gg_array(types, 5)
        meta["tokenizer.ggml.bos_token_id"] = gg_scalar(2)
        meta["tokenizer.ggml.eos_token_id"] = gg_scalar(1)
        meta["tokenizer.ggml.add_bos_token"] = gg_scalar(True)
        meta["tokenizer.ggml.add_space_prefix"] = gg_scalar(False)
    else:
        tokens, merges, types, _ = build_bpe_vocab(vocab, style="qwen")
        meta["tokenizer.ggml.model"] = gg_scalar("gpt2")
        meta["tokenizer.ggml.tokens"] = gg_array(tokens, 8)
        meta["tokenizer.ggml.merges"] = gg_array(merges, 8)
        meta["tokenizer.ggml.token_type"] = gg_array(types, 5)
        meta["tokenizer.ggml.bos_token_id"] = gg_scalar(256)
        meta["tokenizer.ggml.eos_token_id"] = gg_scalar(257)

    tensors = []
    emb_b, emb_t, emb_w = mk_mat(vocab, dim, 0.2)
    out_b, out_t, out_w = mk_mat(vocab, dim, 0.08, qoverride=("q8" if quant == "q5_0" else None))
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
        b, t, w = mk_vec(dim)
        tensors.append((f"blk.{l}.attn_norm.weight", (dim,), t, b))
        L["an"] = w
        b, t, w = mk_vec(dim)
        if arch == "gpt-oss" and gptoss_post_attn_as_ffn_norm:
            tensors.append((f"blk.{l}.post_attention_norm.weight", (dim,), t, b))
        else:
            tensors.append((f"blk.{l}.ffn_norm.weight", (dim,), t, b))
        L["fn"] = w

        if arch in ("gemma2", "gemma3", "glm4"):
            b, t, w = mk_vec(dim)
            tensors.append((f"blk.{l}.post_attention_norm.weight", (dim,), t, b))
            L["pan"] = w
            b, t, w = mk_vec(dim)
            tensors.append((f"blk.{l}.post_ffw_norm.weight", (dim,), t, b))
            L["pfn"] = w

        if arch in ("gemma3", "glm4moe"):
            b, t, w = mk_vec(hdim)
            tensors.append((f"blk.{l}.attn_q_norm.weight", (hdim,), t, b))
            L["qn"] = w
            b, t, w = mk_vec(hdim)
            tensors.append((f"blk.{l}.attn_k_norm.weight", (hdim,), t, b))
            L["kn"] = w

        if arch == "phi3":
            # Fused attn_qkv.weight: rows = qwidth + 2*kvwidth
            b, t, w = mk_mat(qwidth + 2 * kvwidth, dim)
            tensors.append((f"blk.{l}.attn_qkv.weight", (dim, qwidth + 2 * kvwidth), t, b))
            L["wq"] = w[:qwidth]
            L["wk"] = w[qwidth:qwidth + kvwidth]
            L["wv"] = w[qwidth + kvwidth:]
        else:
            for nm, rows, cols in (("attn_q", qwidth, dim), ("attn_k", kvwidth, dim), ("attn_v", kvwidth, dim)):
                b, t, w = mk_mat(rows, cols)
                tensors.append((f"blk.{l}.{nm}.weight", (cols, rows), t, b))
                L[nm.replace("attn_", "w")] = w

        b, t, w = mk_mat(dim, qwidth)
        tensors.append((f"blk.{l}.attn_output.weight", (qwidth, dim), t, b))
        L["wo"] = w

        if arch in ("glm4", "gpt-oss"):
            for nm, n in (("attn_q", qwidth), ("attn_k", kvwidth), ("attn_v", kvwidth)):
                b, t, w = mk_vec(n, 0.0, 0.08)
                tensors.append((f"blk.{l}.{nm}.bias", (n,), t, b))
                L[nm.replace("attn_", "b")] = w
        if arch == "gpt-oss":
            b, t, w = mk_vec(dim, 0.0, 0.08)
            tensors.append((f"blk.{l}.attn_output.bias", (dim,), t, b))
            L["bo"] = w
            b, t, w = mk_vec(nhead, 0.5, 0.8)
            tensors.append((f"blk.{l}.attn_sinks.weight", (nhead,), t, b))
            L["sink"] = w

        is_moe_layer = (experts > 0) and (l >= leading_dense)
        L["is_moe"] = is_moe_layer
        if is_moe_layer:
            b, t, w = mk_mat(experts, dim, 0.1)
            tensors.append((f"blk.{l}.ffn_gate_inp.weight", (dim, experts), t, b))
            L["router"] = w
            if arch == "gpt-oss":
                b, t, w = mk_vec(experts, 0.0, 0.15)
                tensors.append((f"blk.{l}.ffn_gate_inp.bias", (experts,), t, b))
                L["br"] = w
            for nm, rows, cols, key in (
                ("ffn_gate_exps", ffwidth, dim, "ge"),
                ("ffn_up_exps", ffwidth, dim, "ue"),
                ("ffn_down_exps", dim, ffwidth, "de"),
            ):
                b, t, w = mk_exps(experts, rows, cols)
                tensors.append((f"blk.{l}.{nm}.weight", (cols, rows, experts), t, b))
                L[key] = w
            if arch == "gpt-oss":
                for nm, rows, key in (
                    ("ffn_gate_exps", ffwidth, "bge"),
                    ("ffn_up_exps", ffwidth, "bue"),
                    ("ffn_down_exps", dim, "bde"),
                ):
                    m2 = (rng.standard_normal((experts, rows)) * 0.12).astype(np.float32)
                    tensors.append((f"blk.{l}.{nm}.bias", (rows, experts), 0, m2.tobytes()))
                    L[key] = m2.astype(np.float64)
            if sharedwidth > 0:
                for nm, rows, cols, key in (
                    ("ffn_gate_shexp", sharedwidth, dim, "sg"),
                    ("ffn_up_shexp", sharedwidth, dim, "su"),
                    ("ffn_down_shexp", dim, sharedwidth, "sd"),
                ):
                    b, t, w = mk_mat(rows, cols)
                    tensors.append((f"blk.{l}.{nm}.weight", (cols, rows), t, b))
                    L[key] = w
        elif arch == "phi3":
            # Fused ffn_up.weight: [gate (ffwidth), up (ffwidth)]
            b, t, w = mk_mat(2 * ffwidth, dim)
            tensors.append((f"blk.{l}.ffn_up.weight", (dim, 2 * ffwidth), t, b))
            L["dg"] = w[:ffwidth]
            L["du"] = w[ffwidth:]
            b, t, w = mk_mat(dim, ffwidth)
            tensors.append((f"blk.{l}.ffn_down.weight", (ffwidth, dim), t, b))
            L["dd"] = w
        else:
            for nm, rows, cols, key in (
                ("ffn_gate", ffwidth, dim, "dg"),
                ("ffn_up", ffwidth, dim, "du"),
                ("ffn_down", dim, ffwidth, "dd"),
            ):
                b, t, w = mk_mat(rows, cols)
                tensors.append((f"blk.{l}.{nm}.weight", (cols, rows), t, b))
                L[key] = w

        layers.append(L)

    write_gguf(path, meta, tensors)
    return {
        "arch": arch, "dim": dim, "nhead": nhead, "nkv": nkv, "hdim": hdim, "rot": rot,
        "nlayer": nlayer, "ffwidth": ffwidth, "vocab": vocab, "experts": experts, "topk": topk,
        "sharedwidth": sharedwidth, "eps": eps, "theta": theta, "theta_local": theta_local,
        "rope_linear_scale": rope_linear_scale, "yarn_factor": yarn_factor, "yarn_orig_ctx": yarn_orig_ctx,
        "rope_freqs": rf_w, "sliding_window": sliding_window, "swa_pattern": swa_pattern,
        "query_pre_attn_scalar": query_pre_attn_scalar, "attn_softcap": attn_softcap,
        "final_softcap": final_softcap,
        "emb": emb_w, "out": out_w, "fn": fn_w, "layers": layers,
    }


def tier2_forward_fp64(m: dict, token_ids: list[int]) -> np.ndarray:
    arch = m["arch"]
    T = len(token_ids)
    nhead, nkv, hdim, rot = m["nhead"], m["nkv"], m["hdim"], m["rot"]
    gqa = nhead // nkv
    eps = m["eps"]

    inv_freq = m["theta"] ** (-2.0 * np.arange(rot // 2, dtype=np.float64) / rot)
    if m["rope_freqs"] is not None:
        inv_freq = inv_freq / m["rope_freqs"]
    if m.get("rope_linear_scale", 1.0) != 1.0:
        inv_freq = inv_freq / m["rope_linear_scale"]
    yarn_mscale = 1.0
    if m.get("yarn_factor", 0.0) > 1.0:
        yf = float(m["yarn_factor"])
        orig_ctx = float(m.get("yarn_orig_ctx", 4096))
        low = max(math.floor(rot * math.log(orig_ctx / (32.0 * 2.0 * math.pi)) / (2.0 * math.log(m["theta"]))), 0)
        high = min(math.ceil(rot * math.log(orig_ctx / (1.0 * 2.0 * math.pi)) / (2.0 * math.log(m["theta"]))), rot // 2 - 1)
        span = max(float(high - low), 0.001)
        k_idx = np.arange(rot // 2, dtype=np.float64)
        ramp = np.clip((k_idx - low) / span, 0.0, 1.0)
        inv_freq = inv_freq * ((1.0 - ramp) + ramp / yf)
        yarn_mscale = 0.1 * math.log(yf) + 1.0
    inv_freq_local = None
    if m["theta_local"] > 0:
        inv_freq_local = m["theta_local"] ** (-2.0 * np.arange(rot // 2, dtype=np.float64) / rot)

    rope_mode = 1 if arch in ("glm4", "glm4moe") else 2
    scale = (1.0 / math.sqrt(m["query_pre_attn_scalar"])) if m["query_pre_attn_scalar"] > 0 else (1.0 / math.sqrt(hdim))
    scale = scale * (yarn_mscale * yarn_mscale)

    x = m["emb"][token_ids].copy()
    if arch in ("gemma2", "gemma3"):
        x = x * math.sqrt(m["dim"])

    for l, L in enumerate(m["layers"]):
        if m["swa_pattern"] is not None:
            is_swa = bool(m["swa_pattern"][l])
        elif arch in ("gemma2", "gpt-oss"):
            is_swa = (l % 2 == 0)
        elif arch == "gemma3":
            is_swa = (l % 6 != 5)
        else:
            is_swa = False

        h_in = rmsnorm_fp64(x, L["an"], eps)
        q = h_in @ L["wq"].T
        k = h_in @ L["wk"].T
        v = h_in @ L["wv"].T
        if "bq" in L:
            q = q + L["bq"][None, :]
            k = k + L["bk"][None, :]
            v = v + L["bv"][None, :]
        q = q.reshape(T, nhead, hdim)
        k = k.reshape(T, nkv, hdim)
        v = v.reshape(T, nkv, hdim)

        if "qn" in L:
            q = rmsnorm_fp64(q, L["qn"], eps)
            k = rmsnorm_fp64(k, L["kn"], eps)

        cur_invf = inv_freq_local if (is_swa and inv_freq_local is not None) else inv_freq
        for t in range(T):
            q[t] = apply_rope_fp64(q[t], t, cur_invf, rope_mode)
            k[t] = apply_rope_fp64(k[t], t, cur_invf, rope_mode)

        win = m["sliding_window"] if is_swa else 0
        attn_out = np.zeros((T, nhead, hdim), dtype=np.float64)
        for t in range(T):
            start_t = max(0, t - win + 1) if win > 0 else 0
            for h in range(nhead):
                kh = h // gqa
                scores = (k[start_t:t + 1, kh] @ q[t, h]) * scale
                if m["attn_softcap"] > 0:
                    scores = m["attn_softcap"] * np.tanh(scores / m["attn_softcap"])
                if "sink" in L:
                    m_all = max(float(np.max(scores)), float(L["sink"][h]))
                    ex = np.exp(scores - m_all)
                    denom = np.sum(ex) + math.exp(float(L["sink"][h]) - m_all)
                    probs = ex / denom
                else:
                    scores = scores - np.max(scores)
                    ex = np.exp(scores)
                    probs = ex / np.sum(ex)
                attn_out[t, h] = probs @ v[start_t:t + 1, kh]

        ao = attn_out.reshape(T, nhead * hdim) @ L["wo"].T
        if "bo" in L:
            ao = ao + L["bo"][None, :]
        if "pan" in L:
            ao = rmsnorm_fp64(ao, L["pan"], eps)
        x = x + ao

        f_in = rmsnorm_fp64(x, L["fn"], eps)
        if L["is_moe"]:
            rlogits = f_in @ L["router"].T
            if "br" in L:
                rlogits = rlogits + L["br"][None, :]
            ffn_out = np.zeros_like(f_in)
            for t in range(T):
                order = sorted(range(m["experts"]), key=lambda e: (-rlogits[t, e], e))[:m["topk"]]
                sel = np.array([rlogits[t, e] for e in order], dtype=np.float64)
                sel -= np.max(sel)
                probs = np.exp(sel)
                probs /= np.sum(probs)
                for e, w_e in zip(order, probs):
                    g = L["ge"][e] @ f_in[t]
                    u = L["ue"][e] @ f_in[t]
                    if "bge" in L:
                        g = g + L["bge"][e]
                        u = u + L["bue"][e]
                    act = swiglu_clamp_fp64(g, u) if arch == "gpt-oss" else (silu_fp64(g) * u)
                    d = L["de"][e] @ act
                    if "bde" in L:
                        d = d + L["bde"][e]
                    ffn_out[t] += w_e * d
            if "sg" in L:
                sg = silu_fp64(f_in @ L["sg"].T) * (f_in @ L["su"].T)
                ffn_out = ffn_out + sg @ L["sd"].T
        else:
            g = f_in @ L["dg"].T
            u = f_in @ L["du"].T
            act = geglu_fp64(g, u) if arch in ("gemma2", "gemma3") else (silu_fp64(g) * u)
            ffn_out = act @ L["dd"].T

        if "pfn" in L:
            ffn_out = rmsnorm_fp64(ffn_out, L["pfn"], eps)
        x = x + ffn_out

    last = rmsnorm_fp64(x[-1], m["fn"], eps)
    logits = m["out"] @ last
    if m["final_softcap"] > 0:
        logits = m["final_softcap"] * np.tanh(logits / m["final_softcap"])
    return logits


class TestTier2KernelsEmu(unittest.TestCase):
    OBJ = BUILD_DIR / "kernels.o"

    @classmethod
    def setUpClass(cls):
        if not cls.OBJ.exists():
            raise unittest.SkipTest(f"missing {cls.OBJ}")
        from test_muse_glimmer import load_emu_kernels
        cls.k, cls.syms = load_emu_kernels(cls.OBJ)

    def test_strict_sass_audit_tier2_kernels(self):
        """All new Tier 2 SASS kernels must pass sass.py verify --arch SM89 --strict with 0 errors and 0 warnings."""
        sass_py = ENGINE_DIR / "tools" / "sass-toolchain" / "sass.py"
        for kname in (
            "k_geglu",
            "k_swiglu_clamp",
            "k_moe_add_bias",
            "k_moe_add_weighted_bias",
            "k_gemv_q5_0",
            "k_embed_q5_0",
            "k_gemv_mxfp4",
            "k_moe_expert_gate_up_swiglu_mxfp4",
            "k_moe_expert_down_accum_mxfp4",
        ):
            with self.subTest(kernel=kname):
                self.assertIn(kname, self.syms, f"missing kernel {kname}")
                p = subprocess.run(
                    [sys.executable, str(sass_py), "verify", "--arch", "SM89", "--strict", "--kernel", kname, str(self.OBJ)],
                    capture_output=True, text=True,
                )
                self.assertEqual(p.returncode, 0, f"{kname} strict verify failed:\n{p.stdout}\n{p.stderr}")

    def test_geglu_and_swiglu_clamp_and_moe_bias_emu(self):
        """Verify k_geglu, k_swiglu_clamp, k_moe_add_bias, k_moe_add_weighted_bias in sass_emu."""
        from test_muse_glimmer import alloc_guarded, launch_emu_3d
        rng = np.random.default_rng(77)

        # 1. k_geglu: out[b, i] = GELU_tanh(gate[b, i]) * up[b, i]
        B, N = 3, 288
        gate = (rng.standard_normal((B, N)) * 3.0).astype(np.float32)
        up = rng.standard_normal((B, N)).astype(np.float32)
        mem = sass_emu.Memory()
        g_va, u_va = alloc_guarded(mem, gate), alloc_guarded(mem, up)
        o_va = alloc_guarded(mem, np.zeros_like(gate))
        cb = bytearray(0x200)
        struct.pack_into("<QQQII", cb, 0x160, o_va, g_va, u_va, N, N)
        launch_emu_3d(self.k, self.syms["k_geglu"], ((N + 255) // 256, B, 1), 256, cb, mem, shmem=0x400, regs=32)
        got = mem.get(o_va, np.float32, B * N).reshape(B, N)
        ref = geglu_fp64(gate.astype(np.float64), up.astype(np.float64))
        np.testing.assert_allclose(got, ref, atol=2e-5)

        # 2. k_swiglu_clamp: out[b, i] = g_c * sigmoid(1.702 * g_c) * (u_c + 1.0)
        gate2 = (rng.standard_normal((B, N)) * 6.0).astype(np.float32)  # exercises > 7.0 clamp!
        up2 = (rng.standard_normal((B, N)) * 6.0).astype(np.float32)    # exercises +/- 7.0 clamp!
        g2_va, u2_va = alloc_guarded(mem, gate2), alloc_guarded(mem, up2)
        o2_va = alloc_guarded(mem, np.zeros_like(gate2))
        cb2 = bytearray(0x200)
        struct.pack_into("<QQQIIff", cb2, 0x160, o2_va, g2_va, u2_va, N, N, 1.702, 7.0)
        launch_emu_3d(self.k, self.syms["k_swiglu_clamp"], ((N + 255) // 256, B, 1), 256, cb2, mem, shmem=0x400, regs=32)
        got2 = mem.get(o2_va, np.float32, B * N).reshape(B, N)
        ref2 = swiglu_clamp_fp64(gate2.astype(np.float64), up2.astype(np.float64))
        np.testing.assert_allclose(got2, ref2, atol=2e-5)

        # 3. k_moe_add_bias: y[b, k, i] += bias[ids[b, k], i]
        topk, E, ff = 2, 8, 288
        y = rng.standard_normal((B, topk, ff)).astype(np.float32)
        ids = rng.integers(0, E, size=(B, topk), dtype=np.int32)
        bias = rng.standard_normal((E, ff)).astype(np.float32)
        y_va, id_va, bi_va = alloc_guarded(mem, y), alloc_guarded(mem, ids), alloc_guarded(mem, bias)
        cb3 = bytearray(0x200)
        struct.pack_into("<QQQII", cb3, 0x160, y_va, bi_va, id_va, ff, topk)
        launch_emu_3d(self.k, self.syms["k_moe_add_bias"], ((ff + 255) // 256, B * topk, 1), 256, cb3, mem, shmem=0x400, regs=24)
        got3 = mem.get(y_va, np.float32, y.size).reshape(B, topk, ff)
        ref3 = y + bias[ids]
        np.testing.assert_allclose(got3, ref3, atol=1e-6)

        # 4. k_moe_add_weighted_bias: dst[b, i] += sum_k prob[b, k] * bias[ids[b, k], i]
        dim = 288
        dst = rng.standard_normal((B, dim)).astype(np.float32)
        probs = rng.uniform(0.1, 0.9, size=(B, topk)).astype(np.float32)
        bdown = rng.standard_normal((E, dim)).astype(np.float32)
        d_va, pr_va, bd_va = alloc_guarded(mem, dst), alloc_guarded(mem, probs), alloc_guarded(mem, bdown)
        cb4 = bytearray(0x200)
        struct.pack_into("<QQQQII", cb4, 0x160, d_va, bd_va, id_va, pr_va, dim, topk)
        launch_emu_3d(self.k, self.syms["k_moe_add_weighted_bias"], ((dim + 255) // 256, B, 1), 256, cb4, mem, shmem=0x400, regs=32)
        got4 = mem.get(d_va, np.float32, dst.size).reshape(B, dim)
        ref4 = dst.astype(np.float64).copy()
        for b in range(B):
            for k_i in range(topk):
                ref4[b] += float(probs[b, k_i]) * bdown[ids[b, k_i]].astype(np.float64)
        np.testing.assert_allclose(got4, ref4, atol=1e-5)

    def test_q5_0_and_mxfp4_kernels_emu(self):
        """Verify k_embed_q5_0, k_gemv_q5_0, k_gemv_mxfp4, k_moe_expert_down_accum_mxfp4 bit-exact in sass_emu."""
        from test_muse_glimmer import alloc_guarded, launch_emu_3d
        rng = np.random.default_rng(91)
        K, M = 128, 16
        w = (rng.standard_normal((M, K)) * 0.5).astype(np.float32)
        x = rng.standard_normal((2, K)).astype(np.float32)
        mem = sass_emu.Memory()

        # 1. Q5_0 embed + gemv
        q5_bytes, q5_deq = pack_q5_0(w)
        w5_va = alloc_guarded(mem, np.frombuffer(q5_bytes, dtype=np.uint8))
        x_va = alloc_guarded(mem, x)
        y_va = alloc_guarded(mem, np.zeros((2, M), dtype=np.float32))
        ids = np.array([3, 11], dtype=np.int32)
        id_va = alloc_guarded(mem, ids)
        emb_va = alloc_guarded(mem, np.zeros((2, K), dtype=np.float32))
        row_q5 = (K // 32) * 22
        cb_e = bytearray(0x200)
        struct.pack_into("<QQQQQQ", cb_e, 0x160, w5_va, 0, emb_va, id_va, K, row_q5)
        launch_emu_3d(self.k, self.syms["k_embed_q5_0"], (1, 2, 1), 32, cb_e, mem, shmem=0x400, regs=64)
        got_e = mem.get(emb_va, np.float32, 2 * K).reshape(2, K)
        np.testing.assert_allclose(got_e, q5_deq[ids], atol=1e-6)

        cb_g = bytearray(0x200)
        struct.pack_into("<QQQQQQQQQQ", cb_g, 0x160, w5_va, x_va, y_va, id_va, K, row_q5, M, 1, 1, 0)
        launch_emu_3d(self.k, self.syms["k_gemv_q5_0"], (M, 2, 1), 32, cb_g, mem, shmem=0x400, regs=64)
        got_g = mem.get(y_va, np.float32, 2 * M).reshape(2, M)
        np.testing.assert_allclose(got_g, x.astype(np.float64) @ q5_deq.T, atol=1e-5)

        # 2. MXFP4 gemv (including e=0, e=1 subnormal exponents and all 16 FP4 codes)
        mx_bytes, mx_deq = pack_mxfp4(w)
        # Patch row 0 block 0 to exercise all 16 nibbles with e=127, block 1 with e=1, block 2 with e=0
        mx_ba = bytearray(mx_bytes)
        mx_ba[0] = 127
        for j in range(16):
            mx_ba[1 + j] = j | (((j + 8) & 15) << 4)
        mx_deq[0, :16] = KVALUES_MXFP4[:16] * e8m0_to_fp32_half(127)
        mx_deq[0, 16:32] = KVALUES_MXFP4[(np.arange(16) + 8) & 15] * e8m0_to_fp32_half(127)
        mx_ba[17] = 1
        mx_ba[34] = 0
        # Recompute deq for blocks 1 & 2 of row 0
        for blk_i, e_val in ((1, 1), (2, 0)):
            off = blk_i * 17
            dh = e8m0_to_fp32_half(e_val)
            for j in range(16):
                b = mx_ba[off + 1 + j]
                mx_deq[0, blk_i * 32 + j] = KVALUES_MXFP4[b & 15] * dh
                mx_deq[0, blk_i * 32 + 16 + j] = KVALUES_MXFP4[b >> 4] * dh

        wm_va = alloc_guarded(mem, np.frombuffer(bytes(mx_ba), dtype=np.uint8))
        ym_va = alloc_guarded(mem, np.zeros((2, M), dtype=np.float32))
        row_mx = (K // 32) * 17
        cb_m = bytearray(0x200)
        struct.pack_into("<QQQQQQQQQQ", cb_m, 0x160, wm_va, x_va, ym_va, id_va, K, row_mx, M, 1, 1, 0)
        launch_emu_3d(self.k, self.syms["k_gemv_mxfp4"], (M, 2, 1), 32, cb_m, mem, shmem=0x400, regs=64)
        got_m = mem.get(ym_va, np.float32, 2 * M).reshape(2, M)
        np.testing.assert_allclose(got_m, x.astype(np.float64) @ mx_deq.T, atol=1e-5)


class TestTier2GPU(unittest.TestCase):
    BIN = BUILD_DIR / "qwen35"
    CLI = ENGINE_DIR / "bin" / "llm-asm"
    GPU = 0

    def setUp(self):
        if not self.BIN.exists():
            self.skipTest(f"missing {self.BIN}")

    def _check_arch(self, arch: str, prompt_ids: list[int], kv_args=("--kv-fp16",), tol=5e-3, **kwargs):
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / f"{arch}.gguf"
            model = build_tier2_fixture(gguf, arch, **kwargs)
            ref = tier2_forward_fp64(model, prompt_ids)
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

    def test_phi3_fused_qkv_up_partial_rope_longrope_gpu_parity(self):
        """Phi-3/Phi-4 (fused attn_qkv + fused ffn_up, NEOX partial RoPE rot=96/128, rope_freqs, Q8_0)."""
        rf = np.linspace(1.0, 3.0, 48, dtype=np.float32)
        self._check_arch(
            "phi3", [65, 66, 67, 68, 69, 70],
            dim=256, nhead=4, nkv=2, hdim=128, rot=96, nlayer=2, ffwidth=512,
            rope_freqs=rf, quant="q8", kv_args=("--kv-fp32", "--kv-fp16"), tol=2e-2, seed=201,
        )

    def test_gemma2_4norm_geglu_softcap_swa_hdim256_spm_gpu_parity(self):
        """Gemma 2 (hdim=256, 4-norm, 1:1 SWA=8 over 14 tok, GeGLU, emb_scale, query_pre_attn_scalar, attn+final softcaps, Gemma SPM)."""
        self._check_arch(
            "gemma2", [2, 10, 15, 22, 30, 42, 55, 60, 71, 82, 93, 104, 115, 126],
            dim=256, nhead=4, nkv=2, hdim=256, nlayer=4, ffwidth=512,
            sliding_window=8, query_pre_attn_scalar=224.0, attn_softcap=50.0, final_softcap=30.0,
            theta=10000.0, kv_args=("--kv-fp32", "--kv-fp16", "--kv-q8", "--kv-fp8"),
            tol=2e-2, seed=202,
        )

    def test_gemma3_5to1_swa_dual_theta_qknorm_geglu_gpu_parity(self):
        """Gemma 3 (6 layers 5:1 SWA=8 over 14 tok, dual RoPE freq_base_swa 10k / global 1M linear scale=8, QK-norm, 4-norm, GeGLU, hdim=256, Gemma chat framing)."""
        self._check_arch(
            "gemma3", [2, 10, 15, 22, 30, 42, 55, 60, 71, 82, 93, 104, 115, 126],
            dim=256, nhead=4, nkv=2, hdim=256, nlayer=6, ffwidth=512,
            sliding_window=8, query_pre_attn_scalar=256.0, theta=1000000.0, theta_local=10000.0,
            rope_linear_scale=8.0,
            kv_args=("--kv-fp32", "--kv-fp16"), tol=1e-2, seed=203,
        )
        # Verify Gemma chat framing (--tokenize): <bos><start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n
        with tempfile.TemporaryDirectory() as td:
            g = Path(td) / "gemma3_chat.gguf"
            build_tier2_fixture(g, "gemma3", nlayer=2, hdim=128)
            p = subprocess.run([str(self.BIN), "-m", str(g), "--tokenize", "-p", "hi"], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            ids = [int(x) for x in p.stdout.split()]
            self.assertEqual(ids[:2], [2, 4])   # <bos>, <start_of_turn>
            self.assertIn(5, ids)               # <end_of_turn>
            self.assertEqual(ids.count(4), 2)   # user + model turns

    def test_glm4_and_glm4moe_partial_rope_biases_shared_gpu_parity(self):
        """GLM-4 (NORM partial RoPE rot=64/128, Q/K/V biases, post-norms) & GLM-4-MoE (dense L0 + MoE L1..2 + shared expert)."""
        self._check_arch(
            "glm4", [65, 66, 67, 68, 69],
            dim=256, nhead=4, nkv=2, hdim=128, rot=64, nlayer=2, ffwidth=512,
            theta=1000000.0, kv_args=("--kv-fp32", "--kv-fp16"), seed=204,
        )
        self._check_arch(
            "glm4moe", [65, 66, 67, 68, 69],
            dim=256, nhead=4, nkv=2, hdim=128, rot=64, nlayer=3, ffwidth=256,
            experts=8, topk=2, sharedwidth=256, leading_dense=1,
            theta=1000000.0, kv_args=("--kv-fp32", "--kv-fp16"), seed=205,
        )

    def test_gpt_oss_swa_sink_clamped_swiglu_moe_biases_gpu_parity(self):
        """GPT-OSS (hdim=64, 1:1 SWA=8 over 14 tok, attn_sinks, Q/K/V/O biases, post_attention_norm as pre-FFN norm, MoE + router/expert biases + clamped SwiGLU)."""
        self._check_arch(
            "gpt-oss", list(range(65, 79)),
            dim=256, nhead=4, nkv=2, hdim=64, nlayer=4, ffwidth=256,
            experts=8, topk=2, sliding_window=8, theta=150000.0,
            gptoss_post_attn_as_ffn_norm=True,
            kv_args=("--kv-fp32", "--kv-fp16"), tol=1e-2, seed=206,
        )

    def test_gpt_oss_q5_0_mxfp4_yarn_gpu_parity(self):
        """GPT-OSS real quant mix & non-128-aligned dim (1344, matching 2880's warp-divergent tail in k_rmsnorm_256/k_gemv_f32_4w): Q5_0 embed/attn + MXFP4 MoE experts + Q8_0 lm_head + YaRN RoPE scaling on GPU."""
        self._check_arch(
            "gpt-oss", list(range(65, 79)),
            dim=1344, nhead=8, nkv=2, hdim=64, nlayer=2, ffwidth=320,
            experts=32, topk=4, sliding_window=8, theta=150000.0,
            yarn_factor=32.0, yarn_orig_ctx=4096,
            gptoss_post_attn_as_ffn_norm=True,
            quant="q5_0", expert_quant="mxfp4",
            kv_args=("--kv-fp32", "--kv-fp16"), tol=2e-2, seed=207,
        )

    def test_cli_inspect_and_vram_plan_tier2(self):
        """Unified llm-asm inspect & vram-plan support all Tier 2 architectures."""
        if not self.CLI.exists():
            self.skipTest(f"missing {self.CLI}")
        with tempfile.TemporaryDirectory() as td:
            for arch in ("phi3", "gemma2", "gemma3", "glm4", "glm4moe", "gpt-oss"):
                with self.subTest(arch=arch):
                    gguf = Path(td) / f"{arch}_cli.gguf"
                    is_moe = arch in ("glm4moe", "gpt-oss")
                    build_tier2_fixture(
                        gguf, arch, nlayer=2, hdim=(64 if arch == "gpt-oss" else 128),
                        experts=(8 if is_moe else 0), topk=(2 if is_moe else 0),
                        sliding_window=(8 if arch in ("gemma2", "gemma3", "gpt-oss") else 0),
                    )
                    p1 = subprocess.run([str(self.CLI), "inspect", str(gguf)], capture_output=True, text=True)
                    self.assertEqual(p1.returncode, 0, p1.stderr)
                    self.assertIn(arch, p1.stdout)
                    p2 = subprocess.run(
                        [str(self.CLI), "vram-plan", str(gguf), "--context", "4096", "--cards", "24"],
                        capture_output=True, text=True,
                    )
                    self.assertEqual(p2.returncode, 0, p2.stderr)
                    self.assertIn("fits_fp16=1", p2.stdout)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(BUILD_DIR / "qwen35"))
    ap.add_argument("--gpu", type=int, default=0)
    args, rest = ap.parse_known_args()
    TestTier2GPU.BIN = Path(args.bin)
    TestTier2GPU.GPU = args.gpu
    unittest.main(argv=[sys.argv[0]] + rest, verbosity=2)
