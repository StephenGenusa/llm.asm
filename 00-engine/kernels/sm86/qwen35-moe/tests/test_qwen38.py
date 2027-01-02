#!/usr/bin/env python3
"""TDD test suite for full Qwen3.8 GPU & SASS support:
  1. SASS emulator tests:
     - k_delta_gates_log_precompute_2d & k_delta_gates_precompute_2d (Hv=48, fused & unfused)
     - End-to-end WY chunked DeltaNet (k_delta_chunk_prep + k_delta_chunk_state) with Hk=16, Hv=48
     - k_norm_quant256 at dim=5120
     - k_mtp_pack_eh_1 at dim=5120, batch=1..3
  2. Real GPU tests (Qwen3.8-27B geometry: dim=5120, Hk=16, Hv=48, untied lm_head, qwen35 arch):
     - Single-token & 64-token prefill forward logit parity vs FP64 NumPy reference
     - FP16, FP8, and Q8 KV cache modes
     - Launch trace check confirming Hv=48 dispatches WY chunked prefill (and Hv=32 stays 1D)
  3. Dense qwen35 NextN MTP tests on real GPU:
     - GGUF conventions: block_count=trunk+1, block_count=trunk, and stripped/missing MTP fallback
     - Exact token-for-token greedy AND sampled parity (--mtp vs --no-mtp) across single-token
       and multi-token prompts (both FP16 and FP8 KV)
     - Dim=5120, Hk=16, Hv=48 + NextN MTP parity
     - Verifies MTP actually drafts rounds (not silently skipped)
"""
import argparse
import math
import os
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
TRACE_CMP = ENGINE_DIR / "tools" / "trace" / "cmp.py"
BUILD_DIR = QWEN35_DIR / "build"

sys.path.insert(0, str(TESTS_DIR))
import sass_emu
import test_delta_wy as dwy


def gg_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def gg_scalar(v) -> bytes:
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
    else:
        raise ValueError(f"unsupported tag {tag}")
    return struct.pack("<IIQ", 9, tag, len(items)) + payload


def byte_vocab():
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    invisible = [b for b in range(256) if b not in visible]
    alphabet = {b: chr(b) for b in visible}
    alphabet.update({b: chr(256 + i) for i, b in enumerate(invisible)})
    tokens = [alphabet[b] for b in range(256)]
    tokens += ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "ab", "abc"]
    return tokens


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


def f32_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype=np.float32).tobytes()


def q8_0_encode(w: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Encode 2D float matrix [N, K] (K % 32 == 0) into GGUF Q8_0 bytes and return dequantized FP64."""
    N, K = w.shape
    assert K % 32 == 0
    nb = K // 32
    blocks = w.reshape(N, nb, 32).astype(np.float64)
    amax = np.max(np.abs(blocks), axis=-1)
    d = np.where(amax > 0, amax / 127.0, 0.0).astype(np.float16)
    d64 = d.astype(np.float64)
    inv_d = np.where(d64 > 0, 1.0 / d64, 0.0)
    q = np.clip(np.rint(blocks * inv_d[..., None]), -127, 127).astype(np.int8)
    out = bytearray(N * nb * 34)
    d_u8 = d.view(np.uint8).reshape(N, nb, 2)
    q_u8 = q.view(np.uint8).reshape(N, nb, 32)
    packed = np.concatenate([d_u8, q_u8], axis=-1)
    deq = (q.astype(np.float64) * d64[..., None]).reshape(N, K)
    return packed.tobytes(), deq


def rmsnorm_fp64(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)) * w


def silu_fp64(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def build_qwen38_dense_fixture(
    path: Path,
    *,
    dim: int = 5120,
    ff: int = 512,
    n_trunk: int = 2,
    full_interval: int = 2,
    n_heads: int = 8,
    n_kv: int = 4,
    hdim: int = 256,
    rope_dim: int = 64,
    hkey: int = 16,
    hvalue: int = 48,
    include_mtp: bool = False,
    block_count_includes_mtp: bool = True,
    strip_mtp_tensors: bool = False,
    include_shared_head_norm: bool = True,
    use_q8: bool = False,
    seed: int = 3800,
):
    """Build a synthetic dense qwen35/Qwen3.8 GGUF and return a dict of FP64 reference weights."""
    rng = np.random.default_rng(seed)
    tokens = byte_vocab()
    vocab = len(tokens)
    qwidth = n_heads * hdim
    kvwidth = n_kv * hdim
    keywidth = hkey * 128
    valuewidth = hvalue * 128
    convwidth = 2 * keywidth + valuewidth
    eps = 1e-6
    theta = 1e7

    block_count = n_trunk + (1 if (include_mtp and block_count_includes_mtp) else 0)
    params = {
        "block_count": block_count,
        "full_attention_interval": full_interval,
        "embedding_length": dim,
        "feed_forward_length": ff,
        "attention.head_count": n_heads,
        "attention.head_count_kv": n_kv,
        "attention.key_length": hdim,
        "attention.value_length": hdim,
        "rope.dimension_count": rope_dim,
        "rope.freq_base": float(theta),
        "attention.layer_norm_rms_epsilon": float(eps),
        "ssm.state_size": 128,
        "ssm.conv_kernel": 4,
        "ssm.group_count": hkey,
        "ssm.time_step_rank": hvalue,
        "ssm.inner_size": valuewidth,
    }
    if include_mtp:
        params["nextn_predict_layers"] = 1

    meta = {"qwen35." + k: gg_scalar(v) for k, v in params.items()}
    meta.update({
        "general.architecture": gg_scalar("qwen35"),
        "general.name": gg_scalar(f"Qwen3.8-synth-d{dim}-hv{hvalue}"),
        "tokenizer.ggml.tokens": gg_array(tokens, 8),
        "tokenizer.ggml.merges": gg_array(["a b", "ab c"], 8),
        "tokenizer.ggml.token_type": gg_array(
            [3 if 256 <= i < 260 else 1 for i in range(vocab)], 5
        ),
        "tokenizer.ggml.eos_token_id": gg_scalar(257),
    })

    tensors = []
    ref = {
        "dim": dim, "ff": ff, "n_trunk": n_trunk, "full_interval": full_interval,
        "n_heads": n_heads, "n_kv": n_kv, "hdim": hdim, "rope_dim": rope_dim,
        "hkey": hkey, "hvalue": hvalue, "eps": eps, "theta": theta,
        "layers": [],
    }

    def add_mat(name: str, shape_nk: tuple[int, int], scale: float = 0.05) -> np.ndarray:
        N, K = shape_nk
        # Use low-rank / sparse-friendly small values so FP32/FP16 sums stay well-conditioned
        w = (rng.standard_normal((N, K)) * (scale / math.sqrt(K))).astype(np.float32)
        if use_q8:
            raw, deq = q8_0_encode(w)
            tensors.append((name, (K, N), 8, raw))
            return deq
        tensors.append((name, (K, N), 0, f32_bytes(w)))
        return w.astype(np.float64)

    def add_vec(name: str, n: int, val=None) -> np.ndarray:
        if val is None:
            v = (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)
        else:
            v = np.asarray(val, dtype=np.float32)
        tensors.append((name, (n,), 0, f32_bytes(v)))
        return v.astype(np.float64)

    emb = (rng.standard_normal((vocab, dim)) * 0.25).astype(np.float32)
    tensors.append(("token_embd.weight", (dim, vocab), 0, f32_bytes(emb)))
    ref["emb"] = emb.astype(np.float64)

    lm_head = (rng.standard_normal((vocab, dim)) * (0.5 / math.sqrt(dim))).astype(np.float32)
    tensors.append(("output.weight", (dim, vocab), 0, f32_bytes(lm_head)))
    ref["lm_head"] = lm_head.astype(np.float64)

    ref["final_norm"] = add_vec("output_norm.weight", dim)

    total_blocks = n_trunk + (1 if (include_mtp and not strip_mtp_tensors) else 0)
    for l in range(total_blocks):
        p = f"blk.{l}."
        is_mtp_blk = l >= n_trunk
        is_full = is_mtp_blk or ((l + 1) % full_interval == 0)
        lref = {"full": is_full}
        lref["an"] = add_vec(p + "attn_norm.weight", dim)
        lref["pn"] = add_vec(p + "post_attention_norm.weight", dim)
        if not is_full:
            lref["qkv"] = add_mat(p + "attn_qkv.weight", (convwidth, dim), 0.25)
            lref["z"] = add_mat(p + "attn_gate.weight", (valuewidth, dim), 0.25)
            lref["alpha"] = add_mat(p + "ssm_alpha.weight", (hvalue, dim), 0.25)
            lref["beta"] = add_mat(p + "ssm_beta.weight", (hvalue, dim), 0.25)
            conv_w = (rng.standard_normal((convwidth, 4)) * 0.2).astype(np.float32)
            tensors.append((p + "ssm_conv1d.weight", (4, convwidth), 0, f32_bytes(conv_w)))
            lref["conv"] = conv_w.astype(np.float64)
            acoef = (-np.exp(rng.uniform(-1.5, 0.5, size=hvalue))).astype(np.float32)
            tensors.append((p + "ssm_a", (hvalue,), 0, f32_bytes(acoef)))
            lref["acoef"] = acoef.astype(np.float64)
            dt = rng.uniform(-1.0, 0.5, size=hvalue).astype(np.float32)
            tensors.append((p + "ssm_dt.bias", (hvalue,), 0, f32_bytes(dt)))
            lref["dt"] = dt.astype(np.float64)
            lref["sn"] = add_vec(p + "ssm_norm.weight", 128)
            lref["so"] = add_mat(p + "ssm_out.weight", (dim, valuewidth), 0.25)
        else:
            lref["wq"] = add_mat(p + "attn_q.weight", (2 * qwidth, dim), 0.25)
            lref["wk"] = add_mat(p + "attn_k.weight", (kvwidth, dim), 0.25)
            lref["wv"] = add_mat(p + "attn_v.weight", (kvwidth, dim), 0.25)
            lref["wo"] = add_mat(p + "attn_output.weight", (dim, qwidth), 0.25)
            lref["qn"] = add_vec(p + "attn_q_norm.weight", hdim)
            lref["kn"] = add_vec(p + "attn_k_norm.weight", hdim)
        lref["dg"] = add_mat(p + "ffn_gate.weight", (ff, dim), 0.25)
        lref["du"] = add_mat(p + "ffn_up.weight", (ff, dim), 0.25)
        lref["dd"] = add_mat(p + "ffn_down.weight", (dim, ff), 0.25)

        if is_mtp_blk:
            add_vec(p + "nextn.enorm.weight", dim)
            add_vec(p + "nextn.hnorm.weight", dim)
            add_mat(p + "nextn.eh_proj.weight", (dim, 2 * dim), 0.25)
            if include_shared_head_norm:
                add_vec(p + "nextn.shared_head_norm.weight", dim)
        else:
            ref["layers"].append(lref)

    write_gguf(path, meta, tensors)
    return len(tensors), ref


def forward_ref_fp64(ref: dict, token_ids: list[int]) -> np.ndarray:
    """Independent FP64 reference forward pass for dense qwen35/Qwen3.8."""
    T = len(token_ids)
    dim = ref["dim"]
    eps = ref["eps"]
    theta = ref["theta"]
    n_heads, n_kv, hdim, rope_dim = ref["n_heads"], ref["n_kv"], ref["hdim"], ref["rope_dim"]
    hkey, hvalue = ref["hkey"], ref["hvalue"]
    keywidth = hkey * 128
    valuewidth = hvalue * 128
    convwidth = 2 * keywidth + valuewidth
    gqa = n_heads // n_kv

    x = ref["emb"][token_ids].copy()  # [T, dim]
    inv_freq = 1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float64) / rope_dim))
    pos = np.arange(T, dtype=np.float64)[:, None]
    angles = pos * inv_freq[None, :]
    cos_a, sin_a = np.cos(angles), np.sin(angles)

    for lref in ref["layers"]:
        xn = rmsnorm_fp64(x, lref["an"], eps)
        if not lref["full"]:
            qkv_raw = xn @ lref["qkv"].T  # [T, convwidth]
            z = xn @ lref["z"].T          # [T, valuewidth]
            alpha = xn @ lref["alpha"].T  # [T, hvalue]
            beta = xn @ lref["beta"].T    # [T, hvalue]
            # Causal depthwise conv1d kernel=4 + SiLU
            conv_in = np.zeros((T + 3, convwidth), dtype=np.float64)
            conv_in[3:] = qkv_raw
            conv_out = np.zeros((T, convwidth), dtype=np.float64)
            for j in range(4):
                conv_out += conv_in[j:j + T] * lref["conv"][:, j][None, :]
            conv_out = silu_fp64(conv_out)
            q = conv_out[:, :keywidth].reshape(T, hkey, 128)
            k = conv_out[:, keywidth:2 * keywidth].reshape(T, hkey, 128)
            v = conv_out[:, 2 * keywidth:].reshape(T, hvalue, 128)
            # L2 normalize q and k per head
            q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + eps)
            k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + eps)
            # Gates
            sp = np.logaddexp(0.0, alpha + lref["dt"][None, :])
            g = np.exp(lref["acoef"][None, :] * sp)
            beta_sig = 1.0 / (1.0 + np.exp(-beta))
            S = np.zeros((hvalue, 128, 128), dtype=np.float64)
            out = np.zeros((T, hvalue, 128), dtype=np.float64)
            inv_s = 1.0 / math.sqrt(128.0)
            for t in range(T):
                for h in range(hvalue):
                    kh = h & (hkey - 1)
                    kt, qt = k[t, kh], q[t, kh]
                    pred = (S[h] @ kt) * g[t, h]
                    delta = (v[t, h] - pred) * beta_sig[t, h]
                    S[h] = S[h] * g[t, h] + delta[:, None] * kt[None, :]
                    out[t, h] = (S[h] @ qt) * inv_s
            out = rmsnorm_fp64(out, lref["sn"], eps) * silu_fp64(z.reshape(T, hvalue, 128))
            attn_out = out.reshape(T, valuewidth) @ lref["so"].T
        else:
            q_full = (xn @ lref["wq"].T).reshape(T, n_heads, 2, hdim)
            q = rmsnorm_fp64(q_full[:, :, 0, :], lref["qn"], eps)
            gate = q_full[:, :, 1, :]
            k = rmsnorm_fp64((xn @ lref["wk"].T).reshape(T, n_kv, hdim), lref["kn"], eps)
            v = (xn @ lref["wv"].T).reshape(T, n_kv, hdim)
            # Partial NeoX split-half RoPE on first rope_dim channels
            half = rope_dim // 2
            q1, q2 = q[:, :, :half].copy(), q[:, :, half:rope_dim].copy()
            q[:, :, :half] = q1 * cos_a[:, None, :] - q2 * sin_a[:, None, :]
            q[:, :, half:rope_dim] = q2 * cos_a[:, None, :] + q1 * sin_a[:, None, :]
            k1, k2 = k[:, :, :half].copy(), k[:, :, half:rope_dim].copy()
            k[:, :, :half] = k1 * cos_a[:, None, :] - k2 * sin_a[:, None, :]
            k[:, :, half:rope_dim] = k2 * cos_a[:, None, :] + k1 * sin_a[:, None, :]
            scale = 1.0 / math.sqrt(hdim)
            out = np.zeros((T, n_heads, hdim), dtype=np.float64)
            for h in range(n_heads):
                kvh = h // gqa
                scores = (q[:, h, :] @ k[:, kvh, :].T) * scale
                mask = np.triu(np.full((T, T), -1e30), k=1)
                scores = scores + mask
                scores -= np.max(scores, axis=-1, keepdims=True)
                probs = np.exp(scores)
                probs /= np.sum(probs, axis=-1, keepdims=True)
                out[:, h, :] = probs @ v[:, kvh, :]
            out = out * (1.0 / (1.0 + np.exp(-gate)))
            attn_out = out.reshape(T, n_heads * hdim) @ lref["wo"].T

        x = x + attn_out
        xn2 = rmsnorm_fp64(x, lref["pn"], eps)
        ffn_h = silu_fp64(xn2 @ lref["dg"].T) * (xn2 @ lref["du"].T)
        x = x + (ffn_h @ lref["dd"].T)

    x_final = rmsnorm_fp64(x[-1], ref["final_norm"], eps)
    return x_final @ ref["lm_head"].T


def load_emu_kernels(obj_path: Path):
    bin_path = obj_path.with_suffix(".q38.bin")
    dis_path = obj_path.with_suffix(".q38.dis")
    subprocess.run(["objcopy", "-O", "binary", "-j", ".rodata", str(obj_path), str(bin_path)], check=True)
    disasm = "/usr/local/cuda/bin/nvdisasm" if Path("/usr/local/cuda/bin/nvdisasm").exists() else "nvdisasm"
    with open(dis_path, "w") as f:
        subprocess.run([disasm, "-b", "SM89", str(bin_path)], stdout=f, check=True)
    nm_out = subprocess.check_output(["nm", "-n", str(obj_path)], text=True)
    syms = {}
    for line in nm_out.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] in ("R", "r"):
            syms[parts[2]] = int(parts[0], 16)
    k = sass_emu.Kernels()
    k.code = sass_emu.parse_dis(str(dis_path))
    return k, syms


def launch_emu_3d(k, entry, grid, block, cbuf, mem, shmem=0x400, regs=32):
    gx, gy, gz = grid
    for cz in range(gz):
        for cy in range(gy):
            for cx in range(gx):
                sass_emu.Cta(k, entry, (cx, cy, cz), grid, block, bytes(cbuf), mem, shmem, regs).run()


def alloc_guarded(mem, arr: np.ndarray) -> int:
    raw = np.ascontiguousarray(arr)
    size = (raw.nbytes + mem.PAGE - 1) // mem.PAGE * mem.PAGE
    va = mem.alloc(size, mem.PAGE) + size - raw.nbytes
    mem.put(va, raw)
    return va


def parse_tokens_stdout(stdout_text: str) -> list[int]:
    """Extract generated token IDs from `qwen35 --tokens` stdout (one ID per line)."""
    out = []
    for line in stdout_text.splitlines():
        s = line.strip()
        if s and s.isdigit():
            out.append(int(s))
    if not out:
        raise AssertionError(f"Could not parse token IDs from stdout:\n{stdout_text}")
    return out


class Qwen38SassEmuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obj = Path(os.environ.get("QWEN38_KERNELS_O", str(BUILD_DIR / "kernels.o")))
        cls.k, cls.syms = load_emu_kernels(cls.obj)

    def test_delta_gates_log_precompute_2d_hv48(self):
        self.assertIn("k_delta_gates_log_precompute_2d", self.syms)
        entry = self.syms["k_delta_gates_log_precompute_2d"]
        rng = np.random.default_rng(3801)
        T, Hv = 160, 48
        alpha = (rng.standard_normal((T, Hv)) * 2.0 - 2.0).astype(np.float32)
        beta = rng.standard_normal((T, Hv)).astype(np.float32)
        acoef = (-np.exp(rng.uniform(-1.0, 2.0, size=Hv))).astype(np.float32)
        dt_bias = rng.uniform(-1.0, 1.0, size=Hv).astype(np.float32)

        x64 = alpha.astype(np.float64) + dt_bias[None, :].astype(np.float64)
        ref_lg = acoef[None, :].astype(np.float64) * np.logaddexp(0.0, x64) * np.log2(np.e)
        ref_g = np.exp2(ref_lg)
        ref_b = 1.0 / (1.0 + np.exp(-beta.astype(np.float64)))

        for fused in (False, True):
            mem = sass_emu.Memory()
            sa_va = alloc_guarded(mem, np.zeros_like(alpha) if fused else alpha.copy())
            sb_va = alloc_guarded(mem, np.zeros_like(beta) if fused else beta.copy())
            ac_va = alloc_guarded(mem, acoef)
            dt_va = alloc_guarded(mem, dt_bias)
            lg_va = alloc_guarded(mem, np.zeros((T, Hv), dtype=np.float32))
            ab_va = alloc_guarded(mem, np.concatenate([alpha, beta], axis=1)) if fused else 0

            cbuf = bytearray(0x200)
            struct.pack_into("<QQQQIIQQ", cbuf, 0x160, sa_va, sb_va, ac_va, dt_va, T, Hv, lg_va, ab_va)
            launch_emu_3d(self.k, entry, ((T + 127) // 128, Hv, 1), 128, cbuf, mem, shmem=0x400, regs=32)

            got_g = mem.get(sa_va, np.float32, T * Hv).reshape(T, Hv)
            got_b = mem.get(sb_va, np.float32, T * Hv).reshape(T, Hv)
            got_lg = mem.get(lg_va, np.float32, T * Hv).reshape(T, Hv)
            self.assertLess(dwy.err(got_g, ref_g), 1e-5, f"fused={fused} g err")
            self.assertLess(dwy.err(got_b, ref_b), 1e-5, f"fused={fused} beta err")
            self.assertLess(dwy.err(got_lg, ref_lg), 1e-5, f"fused={fused} log2g err")

    def test_delta_gates_precompute_2d_hv48(self):
        self.assertIn("k_delta_gates_precompute_2d", self.syms)
        entry = self.syms["k_delta_gates_precompute_2d"]
        rng = np.random.default_rng(3802)
        T, Hv = 37, 48
        alpha = (rng.standard_normal((T, Hv)) * 2.0 - 2.0).astype(np.float32)
        beta = rng.standard_normal((T, Hv)).astype(np.float32)
        acoef = (-np.exp(rng.uniform(-1.0, 2.0, size=Hv))).astype(np.float32)
        dt_bias = rng.uniform(-1.0, 1.0, size=Hv).astype(np.float32)

        x64 = alpha.astype(np.float64) + dt_bias[None, :].astype(np.float64)
        ref_g = np.exp(acoef[None, :].astype(np.float64) * np.logaddexp(0.0, x64))
        ref_b = 1.0 / (1.0 + np.exp(-beta.astype(np.float64)))

        for fused in (False, True):
            mem = sass_emu.Memory()
            sa_va = alloc_guarded(mem, np.zeros_like(alpha) if fused else alpha.copy())
            sb_va = alloc_guarded(mem, np.zeros_like(beta) if fused else beta.copy())
            ac_va = alloc_guarded(mem, acoef)
            dt_va = alloc_guarded(mem, dt_bias)
            ab_va = alloc_guarded(mem, np.concatenate([alpha, beta], axis=1)) if fused else 0

            cbuf = bytearray(0x200)
            struct.pack_into("<QQQQIIQ", cbuf, 0x160, sa_va, sb_va, ac_va, dt_va, T, Hv, ab_va)
            launch_emu_3d(self.k, entry, ((T + 127) // 128, Hv, 1), 128, cbuf, mem, shmem=0x400, regs=32)

            got_g = mem.get(sa_va, np.float32, T * Hv).reshape(T, Hv)
            got_b = mem.get(sb_va, np.float32, T * Hv).reshape(T, Hv)
            self.assertLess(dwy.err(got_g, ref_g), 1e-5, f"fused={fused} g err")
            self.assertLess(dwy.err(got_b, ref_b), 1e-5, f"fused={fused} beta err")

    def test_wy_chunk_prep_and_state_hk16_hv48(self):
        # Verify WY chunk prep + state end-to-end on Hk=16, Hv=48 (testing representative heads 0, 17, 47)
        rng = np.random.default_rng(3803)
        T, Hk, Hv, D = 64, 16, 48, 128
        nC = T // 32
        q = rng.standard_normal((T, Hk, D)).astype(np.float32)
        k = rng.standard_normal((T, Hk, D)).astype(np.float32)
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        k /= np.linalg.norm(k, axis=-1, keepdims=True)
        v = (rng.standard_normal((T, Hv, D)) * 0.5).astype(np.float32)
        lg = rng.uniform(-1.5, -0.05, size=(T, Hv)).astype(np.float32)
        beta = rng.uniform(0.1, 0.9, size=(T, Hv)).astype(np.float32)
        S0 = (rng.standard_normal((Hv, D, D)) * 0.1).astype(np.float32)

        ref_out, ref_S = dwy.ref_recurrence(q, k, v, np.exp2(lg), beta, S0, np.float64)

        mem = sass_emu.Memory()
        q_va = alloc_guarded(mem, q)
        k_va = alloc_guarded(mem, k)
        v_va = alloc_guarded(mem, v)
        lg_va = alloc_guarded(mem, lg)
        b_va = alloc_guarded(mem, beta)
        rec_va = mem.alloc(Hv * nC * dwy.REC)
        s_va = alloc_guarded(mem, S0)
        out_va = alloc_guarded(mem, np.zeros((T, Hv, D), dtype=np.float32))

        prep_cb = bytearray(0x200)
        struct.pack_into("<QQQQQQIIII", prep_cb, 0x160, q_va, k_va, v_va, lg_va, b_va, rec_va, Hk, Hv, Hv * D, nC)
        state_cb = bytearray(0x200)
        struct.pack_into("<QQQII", state_cb, 0x160, rec_va, s_va, out_va, Hv * D, nC)

        # Emulate heads 0, 17, 47 (covers all 3 cyclic groups of Hk=16 within Hv=48!)
        for h in (0, 17, 47):
            for c in range(nC):
                sass_emu.Cta(self.k, self.syms["k_delta_chunk_prep"], (h, c, 0), (Hv, nC, 1), 128, bytes(prep_cb), mem, 0xAB00, 104).run()
            for vb in range(8):
                sass_emu.Cta(self.k, self.syms["k_delta_chunk_state"], (h, vb, 0), (Hv, 8, 1), 128, bytes(state_cb), mem, 0x8000, 128).run()

        got_out = mem.get(out_va, np.float32, T * Hv * D).reshape(T, Hv, D)
        got_S = mem.get(s_va, np.float32, Hv * D * D).reshape(Hv, D, D)
        for h in (0, 17, 47):
            self.assertLess(dwy.err(got_out[:, h, :], ref_out[:, h, :]), 2e-3, f"head {h} out err")
            self.assertLess(dwy.err(got_S[h], ref_S[h]), 2e-3, f"head {h} state err")

    def test_norm_quant256_dim5120(self):
        entry = self.syms["k_norm_quant256"]
        rng = np.random.default_rng(3804)
        dim = 5120
        eps = np.float32(1e-6)
        x = (rng.standard_normal(dim) * 1.5).astype(np.float32)
        w = (1.0 + 0.2 * rng.standard_normal(dim)).astype(np.float32)

        mem = sass_emu.Memory()
        x_va = alloc_guarded(mem, x)
        w_va = alloc_guarded(mem, w)
        y_va = alloc_guarded(mem, np.zeros(dim, dtype=np.float32))
        q_va = alloc_guarded(mem, np.zeros(dim, dtype=np.int8))
        sc_va = alloc_guarded(mem, np.zeros((dim // 32) * 2, dtype=np.float32))

        cbuf = bytearray(0x200)
        struct.pack_into("<QQQIffIQQ", cbuf, 0x160, x_va, w_va, y_va, dim, float(eps), 1.0 / dim, 0, q_va, sc_va)
        launch_emu_3d(self.k, entry, (1, 1, 1), 256, cbuf, mem, shmem=0x400, regs=56)

        got_y = mem.get(y_va, np.float32, dim)
        ref_y = rmsnorm_fp64(x.astype(np.float64), w.astype(np.float64), float(eps))
        self.assertLess(dwy.err(got_y, ref_y), 1e-5)

        got_q = mem.get(q_va, np.int8, dim).reshape(dim // 32, 32)
        got_ds = mem.get(sc_va, np.float32, (dim // 32) * 2).reshape(dim // 32, 2)
        deq = got_q.astype(np.float64) * got_ds[:, 0:1].astype(np.float64)
        self.assertLess(dwy.err(deq.reshape(dim), ref_y), 2e-2)

    def test_mtp_pack_eh_1_dim5120(self):
        self.assertIn("k_mtp_pack_eh_1", self.syms)
        entry = self.syms["k_mtp_pack_eh_1"]
        rng = np.random.default_rng(3805)
        dim, B = 5120, 3
        emb = rng.standard_normal((B, dim)).astype(np.float32)
        hid = rng.standard_normal((B, dim)).astype(np.float32)
        mem = sass_emu.Memory()
        e_va = alloc_guarded(mem, emb)
        h_va = alloc_guarded(mem, hid)
        d_va = alloc_guarded(mem, np.zeros((B, 2 * dim), dtype=np.float32))

        cbuf = bytearray(0x200)
        struct.pack_into("<QQQI", cbuf, 0x160, e_va, h_va, d_va, dim)
        launch_emu_3d(self.k, entry, ((dim + 255) // 256, 1, B), 256, cbuf, mem, shmem=0x400, regs=32)

        got = mem.get(d_va, np.float32, B * 2 * dim).reshape(B, 2 * dim)
        expected = np.concatenate([emb, hid], axis=1)
        np.testing.assert_array_equal(got, expected)


class Qwen38GpuAndTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exe = Path(os.environ.get("QWEN38_BIN", str(BUILD_DIR / "qwen35"))).resolve()
        cls.trace_exe = Path(os.environ.get("QWEN38_TRACE_BIN", str(BUILD_DIR / "qwen35-trace"))).resolve()
        cls.gpu = os.environ.get("QWEN38_GPU", "0")

    def test_dim5120_hv48_gpu_logits_single_and_prefill64(self):
        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "qwen38_d5120.gguf"
            count, ref = build_qwen38_dense_fixture(
                model, dim=5120, ff=512, n_trunk=2, full_interval=2,
                n_heads=8, n_kv=4, hdim=256, rope_dim=64, hkey=16, hvalue=48,
                include_mtp=False, seed=3810,
            )
            insp = subprocess.check_output([str(self.exe), "-m", str(model), "--inspect"], text=True).strip()
            self.assertEqual(insp, f"tensor count = {count}")

            # 1. Single-token GPU logits vs FP64 reference (FP16, FP8, Q8 KV)
            expected1 = forward_ref_fp64(ref, [65])
            for kv_flag, tol in (("--kv-fp16", 5e-3), ("--kv-fp8", 2e-2), ("--kv-q8", 2e-2)):
                out = subprocess.check_output(
                    [str(self.exe), "-m", str(model), "--gpu", self.gpu, kv_flag, "--token", "65", "--dump-logits"]
                )
                got = np.frombuffer(out, dtype=np.float32)
                max_err = float(np.max(np.abs(got - expected1)))
                self.assertTrue(np.all(np.isfinite(got)))
                self.assertLess(max_err, tol, f"single-token {kv_flag} max_err={max_err}")

            # 2. 64-token prefill GPU logits (triggers WY chunked DeltaNet on Hv=48!)
            ids = [65 + (i % 50) for i in range(64)]
            id_file = Path(td) / "ids64.u32"
            id_file.write_bytes(struct.pack(f"<{len(ids)}I", *ids))
            expected64 = forward_ref_fp64(ref, ids)
            out64 = subprocess.check_output(
                [str(self.exe), "-m", str(model), "--gpu", self.gpu, "--kv-fp16",
                 "--input-ids", str(id_file), "--dump-logits"]
            )
            got64 = np.frombuffer(out64, dtype=np.float32)
            max_err64 = float(np.max(np.abs(got64 - expected64)))
            self.assertTrue(np.all(np.isfinite(got64)))
            self.assertLess(max_err64, 5e-3, f"prefill64 Hv=48 max_err={max_err64}")

    def test_trace_hv48_dispatches_wy_and_hv32_stays_1d(self):
        if not self.trace_exe.exists():
            self.skipTest(f"{self.trace_exe} not built")
        with tempfile.TemporaryDirectory() as td:
            ids = [65 + (i % 40) for i in range(64)]
            ids_file = Path(td) / "ids64.u32"
            ids_file.write_bytes(struct.pack(f"<{len(ids)}I", *ids))

            # Hv=48 must dispatch 2D WY gates + chunk prep + chunk state
            m48 = Path(td) / "q38_hv48.gguf"
            build_qwen38_dense_fixture(m48, dim=5120, ff=256, n_trunk=2, full_interval=2,
                                       hkey=16, hvalue=48, seed=3811)
            d48 = Path(td) / "run48"
            d48.mkdir()
            subprocess.run(
                [str(self.trace_exe), "-m", str(m48), "--gpu", "0", "--input-ids", str(ids_file), "-n", "1"],
                cwd=str(d48), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            lst48 = subprocess.check_output(
                [sys.executable, str(TRACE_CMP), "--list", "--all", str(self.trace_exe), str(d48 / "trace.bin")], text=True
            )
            # With DELTA_WY_SM86 (Ada/WY trace): dispatches k_delta_gates_log_precompute_2d + chunk prep/state;
            # without it (Ampere trace): dispatches k_delta_gates_precompute_2d + k_delta128_prefill (never serial fallback!).
            if "k_delta_chunk_prep" in lst48:
                self.assertIn("k_delta_gates_log_precompute_2d", lst48)
                self.assertIn("k_delta_chunk_state", lst48)
            else:
                self.assertIn("k_delta_gates_precompute_2d", lst48)
                self.assertIn("k_delta128_prefill", lst48)

            # Hv=32 (existing Qwen3.5/Qwen4 power-of-2) must keep untouched 1D kernel
            m32 = Path(td) / "q35_hv32.gguf"
            build_qwen38_dense_fixture(m32, dim=2048, ff=256, n_trunk=2, full_interval=2,
                                       hkey=16, hvalue=32, seed=3812)
            d32 = Path(td) / "run32"
            d32.mkdir()
            subprocess.run(
                [str(self.trace_exe), "-m", str(m32), "--gpu", "0", "--input-ids", str(ids_file), "-n", "1"],
                cwd=str(d32), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            lst32 = subprocess.check_output(
                [sys.executable, str(TRACE_CMP), "--list", "--all", str(self.trace_exe), str(d32 / "trace.bin")], text=True
            )
            if "k_delta_chunk_prep" in lst32:
                self.assertIn("k_delta_gates_log_precompute ", lst32)
                self.assertNotIn("k_delta_gates_log_precompute_2d", lst32)
            else:
                self.assertIn("k_delta_gates_precompute ", lst32)
                self.assertNotIn("k_delta_gates_precompute_2d", lst32)

    def test_dense_nextn_mtp_conventions_and_exact_parity(self):
        with tempfile.TemporaryDirectory() as td:
            # 1. Convention A (block_count = trunk + 1), dim=5120, Hk=16, Hv=48, Q8 weights
            m_a = Path(td) / "q38_mtp_convA.gguf"
            build_qwen38_dense_fixture(
                m_a, dim=5120, ff=512, n_trunk=2, full_interval=2,
                n_heads=8, n_kv=4, hdim=256, rope_dim=64, hkey=16, hvalue=48,
                include_mtp=True, block_count_includes_mtp=True, use_q8=True, seed=3820,
            )
            # 2. Convention B (block_count = trunk, blk.2.nextn.* appended), dim=256, Hk=2, Hv=6
            m_b = Path(td) / "q38_mtp_convB.gguf"
            build_qwen38_dense_fixture(
                m_b, dim=256, ff=256, n_trunk=4, full_interval=4,
                n_heads=4, n_kv=2, hdim=128, rope_dim=64, hkey=2, hvalue=6,
                include_mtp=True, block_count_includes_mtp=False, use_q8=True, seed=3821,
            )
            # 3. Convention C (nextn_predict_layers=1 in metadata, but MTP tensors stripped)
            m_c = Path(td) / "q38_mtp_stripped.gguf"
            build_qwen38_dense_fixture(
                m_c, dim=256, ff=256, n_trunk=4, full_interval=4,
                n_heads=4, n_kv=2, hdim=128, rope_dim=64, hkey=2, hvalue=6,
                include_mtp=True, block_count_includes_mtp=False, strip_mtp_tensors=True, seed=3822,
            )
            # Stripped MTP file must load and generate cleanly as trunk-only
            r_c = subprocess.run(
                [str(self.exe), "-m", str(m_c), "--gpu", self.gpu, "--raw", "-p", "abc", "-n", "4", "--tokens"],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(len(parse_tokens_stdout(r_c.stdout)), 4)

            # Check exact greedy & sampled parity (--mtp vs --no-mtp) on both Convention A (dim=5120, Hv=48)
            # and Convention B (4-layer Hk=2, Hv=6) across FP16 and FP8 KV!
            for label, mpath, kv_modes in [
                ("convA_d5120_hv48", m_a, ("--kv-fp16", "--kv-fp8")),
                ("convB_4L_hv6", m_b, ("--kv-fp16", "--kv-fp8")),
            ]:
                for kv_flag in kv_modes:
                    for mode_name, extra in [
                        ("greedy_multi_tok", ["--raw", "-p", "hello world 123", "-n", "12", "--temp", "0"]),
                        ("greedy_1_tok", ["--raw", "-p", "a", "-n", "10", "--temp", "0"]),
                        ("sampled", ["--raw", "-p", "hello world 123", "-n", "12",
                                     "--temp", "0.7", "--top-k", "20", "--top-p", "0.95",
                                     "--seed", "42", "--repeat-penalty", "1.05"]),
                    ]:
                        base_cmd = [str(self.exe), "-m", str(mpath), "--gpu", self.gpu, kv_flag, "--tokens"] + extra
                        r_nomtp = subprocess.run(base_cmd + ["--no-mtp"], capture_output=True, text=True, check=True)
                        r_mtp = subprocess.run(base_cmd + ["--mtp"], capture_output=True, text=True, check=True)
                        t_nomtp = parse_tokens_stdout(r_nomtp.stdout)
                        t_mtp = parse_tokens_stdout(r_mtp.stdout)
                        self.assertEqual(t_mtp, t_nomtp, f"{label} {kv_flag} {mode_name} mismatch: {t_mtp} != {t_nomtp}")

            # Verify MTP actually executes draft rounds in --chat (/stats shows "MTP: X/Y" with Y > 0)
            # and survives /clear + a second turn cleanly!
            chat = subprocess.run(
                [str(self.exe), "-m", str(m_b), "--gpu", self.gpu, "--kv-fp16", "--mtp", "--chat", "-n", "8"],
                input=b"hello\n/stats\n/clear\nworld\n/stats\n/quit\n",
                capture_output=True, check=True,
            )
            combined = chat.stdout.decode("utf-8", errors="replace") + "\n" + chat.stderr.decode("utf-8", errors="replace")
            mtp_lines = [line for line in combined.splitlines() if "mtp_acc =" in line]
            # 3 lines: after turn 1 (/stats -> 7 rounds), after /clear (0 rounds), after turn 2 (/stats -> 7 rounds)
            self.assertGreaterEqual(len(mtp_lines), 3, f"Expected 3 mtp_acc lines in:\n{combined}")
            rounds = []
            for line in mtp_lines:
                after = line.split("mtp_acc =", 1)[1].split(",", 1)[0].strip()
                acc_s, rnd_s = [p.strip() for p in after.split("/")]
                rounds.append(int(rnd_s))
            self.assertGreater(rounds[0], 0, f"Turn 1 drafted 0 rounds: {mtp_lines[0]}")
            self.assertEqual(rounds[1], 0, f"/clear did not reset mtp_draft_rounds: {mtp_lines[1]}")
            self.assertGreater(rounds[2], 0, f"Turn 2 drafted 0 rounds: {mtp_lines[2]}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
