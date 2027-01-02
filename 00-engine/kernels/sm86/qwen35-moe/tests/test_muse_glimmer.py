#!/usr/bin/env python3
"""TDD test suite for full Muse-Glimmer (1.5-30B) GPU, CLI, and bare-metal support:
  1. SASS emulator tests:
     - k_logit_scale_softcap (normal, large ±1000 overflow-free, scale-only)
     - k_qk_norm_rope_norm_128 (+ _half, _q8, _fp8): contiguous Q/K/V, NORM interleaved
       RoPE vs NoPE, SWA ring-buffer wrap-around
     - k_attn_swa_128 (+ _half, _q8, _fp8): 16:1 GQA, contiguous sigmoid gate, global
       and SWA ring-buffer wrap-around
     - k_gemv_iq3s / k_gemv_iq3s_mmvq: exact GGML IQ3_S dequantization parity
  2. Real RTX 4090 GPU tests (synthetic 4-layer [SWA, SWA, SWA, Global] muse-glimmer GGUF):
     - Exact FP64 NumPy reference matching llama.cpp src/models/muse-glimmer.cpp
       (weightless embd_norm, 4-norm sandwich with 1e-5 / 1e-8, separate attn_gate,
       attn_q_norm=3.87 / attn_k_norm=1.0, NORM RoPE on SWA / NoPE on Global,
       SWA=8 ring-buffer wrap past pos=8, logit_scale + final_logit_softcapping=20.0)
     - 4D GGUF tensor descriptors (n_dims=4 with trailing 1s)
     - Single-token decode + 14-token prefill (crossing SWA window=8) across FP32, FP16,
       Q8, and SM89 FP8 (--kv-fp8) KV caches
     - Mixed UD-IQ4_XS quant mix: token_embd=IQ4_XS, attn_gate/ffn_down=IQ3_S,
       attn_q/k/v=Q5_K, ffn_gate/up=Q4_K, output=Q6_K
     - inkling2 tokenizer (3-digit number chunks, ignore_merges) & Muse Spark Open chat framing
  3. Unified CLI (llm-asm inspect & llm-asm vram-plan) on muse-glimmer GGUF.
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
BUILD_DIR = QWEN35_DIR / "build"

sys.path.insert(0, str(TESTS_DIR))
import sass_emu

# Exact GGML IQ3_S 512-entry magnitude codebook (MIT, llama.cpp ggml-common.h)
IQ3S_GRID = np.array([
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
], dtype=np.uint32)

KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float64,
)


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


def muse_vocab():
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    invisible = [b for b in range(256) if b not in visible]
    alphabet = {b: chr(b) for b in visible}
    alphabet.update({b: chr(256 + i) for i, b in enumerate(invisible)})
    tokens = [alphabet[b] for b in range(256)]
    # Add some ordinary multi-char tokens (including 3-digit & word tokens for inkling2 tests)
    extra_normal = ["12", "123", "45", "456", "Hello", "Ġworld", "system", "user", "assistant", "to", "=user", "=self"]
    tokens += extra_normal
    special_start = len(tokens)
    special = [
        "<|begin_of_text|>",  # +0
        "<|end_of_text|>",    # +1
        "<|eom|>",            # +2
        "<|eot|>",            # +3
        "<|start|>",          # +4
        "<|message|>",        # +5
    ]
    tokens += special
    types = [1] * special_start + [3] * len(special)
    merges = ["1 2", "12 3", "4 5", "45 6"]
    ids = {tok: special_start + i for i, tok in enumerate(special)}
    return tokens, types, merges, ids


def f32_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype=np.float32).tobytes()


def q8_0_encode(w: np.ndarray) -> tuple[bytes, np.ndarray]:
    N, K = w.shape
    nb = K // 32
    blocks = w.reshape(N, nb, 32).astype(np.float64)
    amax = np.max(np.abs(blocks), axis=-1)
    d = np.where(amax > 0, amax / 127.0, 0.0).astype(np.float16)
    d64 = d.astype(np.float64)
    inv_d = np.where(d64 > 0, 1.0 / d64, 0.0)
    q = np.clip(np.rint(blocks * inv_d[..., None]), -127, 127).astype(np.int8)
    packed = np.concatenate([d.view(np.uint8).reshape(N, nb, 2), q.view(np.uint8).reshape(N, nb, 32)], axis=-1)
    deq = (q.astype(np.float64) * d64[..., None]).reshape(N, K)
    return packed.tobytes(), deq


def iq4_xs_random(rng: np.random.Generator, N: int, K: int, scale: float = 0.04) -> tuple[bytes, np.ndarray]:
    """Generate valid random IQ4_XS blocks (type 23, 136 bytes / 256 elems) + exact FP64 dequant."""
    assert K % 256 == 0
    nb = K // 256
    out = bytearray()
    deq = np.zeros((N, K), dtype=np.float64)
    for r in range(N):
        for b in range(nb):
            d_f16 = np.float16(rng.uniform(scale * 0.5, scale * 1.5) / 128.0)
            d = float(d_f16)
            ls = rng.integers(0, 64, size=8, dtype=np.int32)
            scales_h = 0
            scales_l = bytearray(4)
            for ib in range(8):
                scales_h |= int((ls[ib] >> 4) & 3) << (2 * ib)
            for i in range(4):
                scales_l[i] = int((ls[2 * i] & 0xF) | ((ls[2 * i + 1] & 0xF) << 4))
            qs = rng.integers(0, 256, size=128, dtype=np.uint8)
            out += struct.pack("<HH", int(d_f16.view(np.uint16)), scales_h)
            out += bytes(scales_l)
            out += qs.tobytes()
            for ib in range(8):
                dl = d * float(ls[ib] - 32)
                for j in range(16):
                    byte = int(qs[ib * 16 + j])
                    deq[r, b * 256 + ib * 32 + j] = dl * KVALUES_IQ4NL[byte & 0xF]
                    deq[r, b * 256 + ib * 32 + 16 + j] = dl * KVALUES_IQ4NL[byte >> 4]
    return bytes(out), deq


def iq3_s_random(rng: np.random.Generator, N: int, K: int, scale: float = 0.04) -> tuple[bytes, np.ndarray]:
    """Generate valid random IQ3_S blocks (type 21, 110 bytes / 256 elems) + exact FP64 dequant."""
    assert K % 256 == 0
    nb = K // 256
    out = bytearray()
    deq = np.zeros((N, K), dtype=np.float64)
    for r in range(N):
        for b in range(nb):
            d_f16 = np.float16(rng.uniform(scale * 0.5, scale * 1.5) / 16.0)
            d = float(d_f16)
            qs = rng.integers(0, 256, size=64, dtype=np.uint8)
            qh = rng.integers(0, 256, size=8, dtype=np.uint8)
            signs = rng.integers(0, 256, size=32, dtype=np.uint8)
            scales = rng.integers(0, 256, size=4, dtype=np.uint8)
            out += struct.pack("<H", int(d_f16.view(np.uint16)))
            out += qs.tobytes() + qh.tobytes() + signs.tobytes() + scales.tobytes()
            # GGML dequantize_row_iq3_s exact formula:
            # 8 groups of 32 (ib32=0..7); each ib32 has 4 pairs of 4-element grids (l=0..3)
            for ib32 in range(8):
                sc_byte = int(scales[ib32 // 2])
                sc_nib = (sc_byte >> 4) if (ib32 & 1) else (sc_byte & 0xF)
                db = d * float(1 + 2 * sc_nib)
                qh_byte = int(qh[ib32])
                for l in range(4):
                    q_off = ib32 * 8 + l * 2
                    idx1 = int(qs[q_off]) | (((qh_byte >> (2 * l)) & 1) << 8)
                    idx2 = int(qs[q_off + 1]) | (((qh_byte >> (2 * l + 1)) & 1) << 8)
                    g1 = int(IQ3S_GRID[idx1])
                    g2 = int(IQ3S_GRID[idx2])
                    sgn = int(signs[ib32 * 4 + l])
                    base = b * 256 + ib32 * 32 + l * 8
                    for j in range(4):
                        mag = float((g1 >> (8 * j)) & 0xFF)
                        deq[r, base + j] = (-db if (sgn & (1 << j)) else db) * mag
                    for j in range(4):
                        mag = float((g2 >> (8 * j)) & 0xFF)
                        deq[r, base + 4 + j] = (-db if (sgn & (1 << (j + 4))) else db) * mag
    return bytes(out), deq


def q4_k_random(rng: np.random.Generator, N: int, K: int, scale: float = 0.04) -> tuple[bytes, np.ndarray]:
    """Generate valid random Q4_K blocks (type 12, 144 bytes / 256 elems) + exact FP64 dequant."""
    assert K % 256 == 0
    nb = K // 256
    out = bytearray()
    deq = np.zeros((N, K), dtype=np.float64)
    for r in range(N):
        for b in range(nb):
            d_f16 = np.float16(rng.uniform(scale * 0.4, scale * 1.2) / 30.0)
            dm_f16 = np.float16(rng.uniform(scale * 0.2, scale * 0.8) / 30.0)
            d, dm = float(d_f16), float(dm_f16)
            sc = rng.integers(1, 32, size=8, dtype=np.uint8)
            mn = rng.integers(0, 32, size=8, dtype=np.uint8)
            scales = bytearray(12)
            for j in range(4):
                scales[j] = int(sc[j] & 63)
                scales[j + 4] = int(mn[j] & 63)
                scales[j + 8] = int((sc[j + 4] & 15) | ((mn[j + 4] & 15) << 4))
                scales[j] |= int((sc[j + 4] >> 4) << 6)
                scales[j + 4] |= int((mn[j + 4] >> 4) << 6)
            qs = rng.integers(0, 256, size=128, dtype=np.uint8)
            out += struct.pack("<HH", int(d_f16.view(np.uint16)), int(dm_f16.view(np.uint16)))
            out += bytes(scales) + qs.tobytes()
            for j in range(4):
                d1, m1 = d * float(sc[2 * j]), dm * float(mn[2 * j])
                d2, m2 = d * float(sc[2 * j + 1]), dm * float(mn[2 * j + 1])
                base = b * 256 + j * 64
                for l in range(32):
                    byte = int(qs[j * 32 + l])
                    deq[r, base + l] = d1 * (byte & 0xF) - m1
                    deq[r, base + 32 + l] = d2 * (byte >> 4) - m2
    return bytes(out), deq


def q5_k_random(rng: np.random.Generator, N: int, K: int, scale: float = 0.04) -> tuple[bytes, np.ndarray]:
    """Generate valid random Q5_K blocks (type 13, 176 bytes / 256 elems) + exact FP64 dequant."""
    assert K % 256 == 0
    nb = K // 256
    d_f16 = rng.uniform(scale * 0.4, scale * 1.2, size=(N, nb)).astype(np.float16) / np.float16(32.0)
    dm_f16 = rng.uniform(scale * 0.2, scale * 0.8, size=(N, nb)).astype(np.float16) / np.float16(32.0)
    d = d_f16.astype(np.float64)
    dm = dm_f16.astype(np.float64)
    sc = rng.integers(1, 32, size=(N, nb, 8), dtype=np.uint8)
    mn = rng.integers(0, 32, size=(N, nb, 8), dtype=np.uint8)
    scales = np.zeros((N, nb, 12), dtype=np.uint8)
    for j in range(4):
        scales[..., j] = (sc[..., j] & 63) | ((sc[..., j + 4] >> 4) << 6)
        scales[..., j + 4] = (mn[..., j] & 63) | ((mn[..., j + 4] >> 4) << 6)
        scales[..., j + 8] = (sc[..., j + 4] & 15) | ((mn[..., j + 4] & 15) << 4)
    qh = rng.integers(0, 256, size=(N, nb, 32), dtype=np.uint8)
    qs = rng.integers(0, 256, size=(N, nb, 128), dtype=np.uint8)
    packed = np.concatenate([
        d_f16.view(np.uint8).reshape(N, nb, 2),
        dm_f16.view(np.uint8).reshape(N, nb, 2),
        scales,
        qh,
        qs,
    ], axis=-1)
    deq = np.zeros((N, nb, 256), dtype=np.float64)
    for j in range(4):
        d1 = (d * sc[..., 2 * j])[..., None]
        m1 = (dm * mn[..., 2 * j])[..., None]
        d2 = (d * sc[..., 2 * j + 1])[..., None]
        m2 = (dm * mn[..., 2 * j + 1])[..., None]
        q_slice = qs[..., j * 32:(j + 1) * 32]
        hi1 = ((qh >> (2 * j)) & 1) << 4
        hi2 = ((qh >> (2 * j + 1)) & 1) << 4
        deq[..., j * 64:j * 64 + 32] = d1 * ((q_slice & 0xF) | hi1).astype(np.float64) - m1
        deq[..., j * 64 + 32:j * 64 + 64] = d2 * ((q_slice >> 4) | hi2).astype(np.float64) - m2
    return packed.tobytes(), deq.reshape(N, K)


def q6_k_random(rng: np.random.Generator, N: int, K: int, scale: float = 0.04) -> tuple[bytes, np.ndarray]:
    """Generate valid random Q6_K blocks (type 14, 210 bytes / 256 elems) + exact FP64 dequant."""
    assert K % 256 == 0
    nb = K // 256
    ql = rng.integers(0, 256, size=(N, nb, 128), dtype=np.uint8)
    qh = rng.integers(0, 256, size=(N, nb, 64), dtype=np.uint8)
    sc = rng.integers(-32, 32, size=(N, nb, 16), dtype=np.int8)
    d_f16 = rng.uniform(scale * 0.4, scale * 1.2, size=(N, nb)).astype(np.float16) / np.float16(64.0)
    d = d_f16.astype(np.float64)
    packed = np.concatenate([
        ql,
        qh,
        sc.view(np.uint8),
        d_f16.view(np.uint8).reshape(N, nb, 2),
    ], axis=-1)
    deq = np.zeros((N, nb, 256), dtype=np.float64)
    is_idx = np.arange(32) // 16
    for half in range(2):
        ql_h = ql[..., half * 64:(half + 1) * 64]
        qh_h = qh[..., half * 32:(half + 1) * 32]
        sc_h = sc[..., half * 8:(half + 1) * 8].astype(np.float64)
        q1 = ((ql_h[..., 0:32] & 0xF) | (((qh_h >> 0) & 3) << 4)).astype(np.int32) - 32
        q2 = ((ql_h[..., 32:64] & 0xF) | (((qh_h >> 2) & 3) << 4)).astype(np.int32) - 32
        q3 = ((ql_h[..., 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int32) - 32
        q4 = ((ql_h[..., 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int32) - 32
        base = half * 128
        deq[..., base + 0:base + 32] = d[..., None] * sc_h[..., is_idx + 0] * q1
        deq[..., base + 32:base + 64] = d[..., None] * sc_h[..., is_idx + 2] * q2
        deq[..., base + 64:base + 96] = d[..., None] * sc_h[..., is_idx + 4] * q3
        deq[..., base + 96:base + 128] = d[..., None] * sc_h[..., is_idx + 6] * q4
    return packed.tobytes(), deq.reshape(N, K)


def rmsnorm_fp64(x: np.ndarray, w: np.ndarray | None, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    y = x / np.sqrt(ms + eps)
    return y if w is None else y * w


def sigmoid_fp64(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def silu_fp64(x: np.ndarray) -> np.ndarray:
    return x * sigmoid_fp64(x)


def rope_norm_fp64(x: np.ndarray, pos0: int, theta: float) -> np.ndarray:
    """LLAMA_ROPE_TYPE_NORM: consecutive pairs (2i, 2i+1)."""
    T, H, D = x.shape
    half = D // 2
    freqs = theta ** (-2.0 * np.arange(half, dtype=np.float64) / D)
    out = x.copy()
    for t in range(T):
        ang = (pos0 + t) * freqs
        c, s = np.cos(ang), np.sin(ang)
        x0 = x[t, :, 0::2]
        x1 = x[t, :, 1::2]
        out[t, :, 0::2] = x0 * c - x1 * s
        out[t, :, 1::2] = x0 * s + x1 * c
    return out


def muse_forward_fp64(model: dict, token_ids: list[int]) -> np.ndarray:
    """Exact FP64 reference matching llama.cpp src/models/muse-glimmer.cpp."""
    dim = model["dim"]
    nhead = model["nhead"]
    nkv = model["nkv"]
    hdim = model["hdim"]
    gqa = nhead // nkv
    eps = model["eps"]
    post_eps = 1e-8
    theta = model["theta"]
    window = model["sliding_window"]
    swa_pattern = model["swa_pattern"]

    x = model["embed"][token_ids].astype(np.float64)  # [T, dim]
    x = rmsnorm_fp64(x, None, eps)  # embd_norm (weightless RMSNorm!)
    T = len(token_ids)

    for il, L in enumerate(model["layers"]):
        inpSA = x.copy()
        cur = rmsnorm_fp64(x, L["attn_norm"], eps)
        attn_inp = cur

        Q = (cur @ L["wq"].T).reshape(T, nhead, hdim)
        K = (cur @ L["wk"].T).reshape(T, nkv, hdim)
        V = (cur @ L["wv"].T).reshape(T, nkv, hdim)

        Q = rmsnorm_fp64(Q, L["qn"], eps)
        K = rmsnorm_fp64(K, L["kn"], eps)

        is_swa = swa_pattern[il]
        if is_swa:
            Q = rope_norm_fp64(Q, 0, theta)
            K = rope_norm_fp64(K, 0, theta)

        scale = 1.0 / math.sqrt(hdim)
        attn_out = np.zeros((T, nhead, hdim), dtype=np.float64)
        for t in range(T):
            t_start = max(0, t - (window - 1)) if is_swa else 0
            for h in range(nhead):
                kh = h // gqa
                scores = (K[t_start:t + 1, kh, :] @ Q[t, h, :]) * scale
                scores = scores - np.max(scores)
                p = np.exp(scores)
                p /= np.sum(p)
                attn_out[t, h, :] = p @ V[t_start:t + 1, kh, :]

        gate = sigmoid_fp64(attn_inp @ L["attn_gate"].T)
        gated = attn_out.reshape(T, nhead * hdim) * gate
        o_out = gated @ L["wo"].T
        o_out = rmsnorm_fp64(o_out, L["post_attention_norm"], post_eps)
        ffn_inp = o_out + inpSA

        cur = rmsnorm_fp64(ffn_inp, L["ffn_norm"], eps)
        g = cur @ L["ffn_gate"].T
        u = cur @ L["ffn_up"].T
        ffn_out = (silu_fp64(g) * u) @ L["ffn_down"].T
        ffn_out = rmsnorm_fp64(ffn_out, L["post_ffw_norm"], post_eps)
        x = ffn_out + ffn_inp

    x_last = rmsnorm_fp64(x[-1:], model["output_norm"], eps)[0]
    logits = x_last @ model["lm_head"].T
    logits = logits * model["logit_scale"]
    cap = model["softcap"]
    if cap > 0.0:
        logits = cap * np.tanh(logits / cap)
    return logits


def build_muse_fixture(path: Path, quant_mode: str = "q4k", seed: int = 42,
                       dim: int = 256, ffwidth: int = 512, nhead: int = 4, nkv: int = 2,
                       hdim: int = 128, nlayer: int = 4, sliding_window: int = 8) -> dict:
    """Build a synthetic 4-layer [SWA, SWA, SWA, Global] muse-glimmer GGUF with n_dims=4."""
    rng = np.random.default_rng(seed)
    tokens, types, merges, sp_ids = muse_vocab()
    vocab = len(tokens)
    qwidth = nhead * hdim
    kvwidth = nkv * hdim
    eps = 1e-5
    theta = 500000.0
    logit_scale = 0.1961161345243454
    softcap = 20.0
    swa_pattern = [(i % 4) != 3 for i in range(nlayer)]

    meta = {
        "general.architecture": gg_scalar("muse-glimmer"),
        "general.name": gg_scalar("Muse-Glimmer-Synth-Test"),
        "general.alignment": gg_scalar(32),
        "muse-glimmer.block_count": gg_scalar(nlayer),
        "muse-glimmer.context_length": gg_scalar(4096),
        "muse-glimmer.embedding_length": gg_scalar(dim),
        "muse-glimmer.feed_forward_length": gg_scalar(ffwidth),
        "muse-glimmer.attention.head_count": gg_scalar(nhead),
        "muse-glimmer.attention.head_count_kv": gg_scalar(nkv),
        "muse-glimmer.attention.key_length": gg_scalar(hdim),
        "muse-glimmer.attention.value_length": gg_scalar(hdim),
        "muse-glimmer.rope.freq_base": gg_scalar(theta),
        "muse-glimmer.attention.layer_norm_rms_epsilon": gg_scalar(eps),
        "muse-glimmer.final_logit_softcapping": gg_scalar(softcap),
        "muse-glimmer.logit_scale": gg_scalar(logit_scale),
        "muse-glimmer.attention.sliding_window": gg_scalar(sliding_window),
        "muse-glimmer.attention.sliding_window_pattern": gg_array(swa_pattern, 7),
        "tokenizer.ggml.model": gg_scalar("gpt2"),
        "tokenizer.ggml.pre": gg_scalar("inkling2"),
        "tokenizer.ggml.tokens": gg_array(tokens, 8),
        "tokenizer.ggml.token_type": gg_array(types, 5),
        "tokenizer.ggml.merges": gg_array(merges, 8),
        "tokenizer.ggml.bos_token_id": gg_scalar(sp_ids["<|begin_of_text|>"]),
        "tokenizer.ggml.eos_token_id": gg_scalar(sp_ids["<|end_of_text|>"]),
        "tokenizer.ggml.eot_token_id": gg_scalar(sp_ids["<|eot|>"]),
        "tokenizer.ggml.add_bos_token": gg_scalar(True),
    }

    def make_mat(N: int, K: int, kind: str) -> tuple[int, bytes, np.ndarray]:
        if kind == "f32":
            w = rng.normal(0.0, 0.05, size=(N, K)).astype(np.float32)
            return 0, f32_bytes(w), w.astype(np.float64)
        if kind == "q8":
            w = rng.normal(0.0, 0.05, size=(N, K)).astype(np.float32)
            b, d = q8_0_encode(w)
            return 8, b, d
        if kind == "q4k":
            b, d = q4_k_random(rng, N, K)
            return 12, b, d
        if kind == "q5k":
            b, d = q5_k_random(rng, N, K)
            return 13, b, d
        if kind == "q6k":
            b, d = q6_k_random(rng, N, K)
            return 14, b, d
        if kind == "iq4xs":
            b, d = iq4_xs_random(rng, N, K)
            return 23, b, d
        if kind == "iq3s":
            b, d = iq3_s_random(rng, N, K)
            return 21, b, d
        raise ValueError(kind)

    tensors = []
    # Use 4D shapes (n_dims=4 with trailing 1s) matching real Muse-Glimmer GGUFs!
    def add_t(name: str, shape2d: tuple[int, ...], dtype: int, buf: bytes):
        shape4 = tuple(shape2d) + (1,) * (4 - len(shape2d))
        tensors.append((name, shape4, dtype, buf))

    emb_kind = "iq4xs" if quant_mode in ("ud_iq4xs", "iq4xs") else ("q4k" if quant_mode == "q4k" else "q8")
    if quant_mode in ("q4k", "ud_iq4xs"):
        lm_kind = "q4k"
    elif quant_mode in ("q5k", "q6k", "iq3s", "iq4xs"):
        lm_kind = quant_mode
    else:
        lm_kind = "q8"
    et, eb, edeq = make_mat(vocab, dim, emb_kind)
    lt, lb, ldeq = make_mat(vocab, dim, lm_kind)
    out_norm = rng.uniform(0.7, 1.3, size=(dim,)).astype(np.float32)

    add_t("token_embd.weight", (dim, vocab), et, eb)
    add_t("output.weight", (dim, vocab), lt, lb)
    add_t("output_norm.weight", (dim,), 0, f32_bytes(out_norm))

    layers_ref = []
    for i in range(nlayer):
        an = rng.uniform(0.7, 1.3, size=(dim,)).astype(np.float32)
        pan = rng.uniform(0.5, 1.1, size=(dim,)).astype(np.float32)
        fn = rng.uniform(0.7, 1.3, size=(dim,)).astype(np.float32)
        pfn = rng.uniform(0.5, 1.1, size=(dim,)).astype(np.float32)
        qn = np.full((hdim,), 3.87, dtype=np.float32)
        kn = np.full((hdim,), 1.0, dtype=np.float32)

        if quant_mode == "ud_iq4xs":
            k_q, k_kv, k_o, k_g, k_fg, k_fu, k_fd = "q4k", "q8", "q4k", "iq3s", "q4k", "q4k", "iq3s"
        elif quant_mode in ("q4k", "q5k", "q6k", "iq3s", "iq4xs"):
            k_q = k_kv = k_o = k_g = k_fg = k_fu = k_fd = quant_mode
        else:
            k_q = k_kv = k_o = k_g = k_fg = k_fu = k_fd = "q8"

        qt, qb, qd = make_mat(qwidth, dim, k_q)
        kt, kb, kd = make_mat(kvwidth, dim, k_kv)
        vt, vb, vd = make_mat(kvwidth, dim, k_kv)
        ot, ob, od = make_mat(dim, qwidth, k_o)
        gt, gb, gd = make_mat(qwidth, dim, k_g)
        fgt, fgb, fgd = make_mat(ffwidth, dim, k_fg)
        fut, fub, fud = make_mat(ffwidth, dim, k_fu)
        fdt, fdb, fdd = make_mat(dim, ffwidth, k_fd)

        add_t(f"blk.{i}.attn_norm.weight", (dim,), 0, f32_bytes(an))
        add_t(f"blk.{i}.post_attention_norm.weight", (dim,), 0, f32_bytes(pan))
        add_t(f"blk.{i}.ffn_norm.weight", (dim,), 0, f32_bytes(fn))
        add_t(f"blk.{i}.post_ffw_norm.weight", (dim,), 0, f32_bytes(pfn))
        add_t(f"blk.{i}.attn_q_norm.weight", (hdim,), 0, f32_bytes(qn))
        add_t(f"blk.{i}.attn_k_norm.weight", (hdim,), 0, f32_bytes(kn))
        add_t(f"blk.{i}.attn_q.weight", (dim, qwidth), qt, qb)
        add_t(f"blk.{i}.attn_k.weight", (dim, kvwidth), kt, kb)
        add_t(f"blk.{i}.attn_v.weight", (dim, kvwidth), vt, vb)
        add_t(f"blk.{i}.attn_output.weight", (qwidth, dim), ot, ob)
        add_t(f"blk.{i}.attn_gate.weight", (dim, qwidth), gt, gb)
        add_t(f"blk.{i}.ffn_gate.weight", (dim, ffwidth), fgt, fgb)
        add_t(f"blk.{i}.ffn_up.weight", (dim, ffwidth), fut, fub)
        add_t(f"blk.{i}.ffn_down.weight", (ffwidth, dim), fdt, fdb)

        layers_ref.append({
            "attn_norm": an.astype(np.float64),
            "post_attention_norm": pan.astype(np.float64),
            "ffn_norm": fn.astype(np.float64),
            "post_ffw_norm": pfn.astype(np.float64),
            "qn": qn.astype(np.float64),
            "kn": kn.astype(np.float64),
            "wq": qd, "wk": kd, "wv": vd, "wo": od, "attn_gate": gd,
            "ffn_gate": fgd, "ffn_up": fud, "ffn_down": fdd,
        })

    write_gguf(path, meta, tensors)
    return {
        "dim": dim, "ffwidth": ffwidth, "nhead": nhead, "nkv": nkv, "hdim": hdim,
        "eps": eps, "theta": theta, "sliding_window": sliding_window,
        "swa_pattern": swa_pattern, "logit_scale": logit_scale, "softcap": softcap,
        "embed": edeq, "lm_head": ldeq, "output_norm": out_norm.astype(np.float64),
        "layers": layers_ref, "sp_ids": sp_ids, "vocab": vocab,
    }


def run_qwen35_logits(bin_path: Path, model_path: Path, token_ids: list[int],
                      extra_args: list[str] | None = None, gpu: int = 0) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        ids_path = Path(td) / "ids.bin"
        ids_path.write_bytes(struct.pack(f"<{len(token_ids)}I", *token_ids))
        cmd = [
            str(bin_path), "-m", str(model_path), "--gpu", str(gpu),
            "--input-ids", str(ids_path), "--dump-logits",
            *(extra_args or []),
        ]
        p = subprocess.run(cmd, capture_output=True)
        if p.returncode != 0:
            raise AssertionError(f"qwen35 failed ({p.returncode}): {p.stdout.decode(errors='replace')} {p.stderr.decode(errors='replace')}")
        return np.frombuffer(p.stdout, dtype=np.float32)


def run_qwen35_tokens(bin_path: Path, model_path: Path, token_ids: list[int], n_gen: int,
                      extra_args: list[str] | None = None, gpu: int = 0) -> list[int]:
    with tempfile.TemporaryDirectory() as td:
        ids_path = Path(td) / "ids.bin"
        ids_path.write_bytes(struct.pack(f"<{len(token_ids)}I", *token_ids))
        cmd = [
            str(bin_path), "-m", str(model_path), "--gpu", str(gpu),
            "--input-ids", str(ids_path), "-n", str(n_gen), "--temp", "0", "--tokens",
            *(extra_args or []),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise AssertionError(f"qwen35 failed ({p.returncode}): {p.stdout} {p.stderr}")
        return [int(tok) for tok in p.stdout.strip().split() if tok.isdigit()].copy()


def load_emu_kernels(obj: Path):
    bin_path = obj.with_suffix(".muse.bin")
    dis_path = obj.with_suffix(".muse.dis")
    subprocess.run(["objcopy", "-O", "binary", "-j", ".rodata", str(obj), str(bin_path)], check=True)
    nvdisasm = "/usr/local/cuda/bin/nvdisasm" if Path("/usr/local/cuda/bin/nvdisasm").exists() else "nvdisasm"
    with open(dis_path, "w") as f:
        subprocess.run([nvdisasm, "-b", "SM89", str(bin_path)], stdout=f, check=True)
    nm_out = subprocess.check_output(["nm", "-n", str(obj)], text=True)
    syms = {}
    for line in nm_out.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] in ("R", "r"):
            syms[parts[2]] = int(parts[0], 16)
    k = sass_emu.Kernels()
    k.code = sass_emu.parse_dis(str(dis_path))
    return k, syms


def launch_emu_3d(k, entry, grid, block, cbuf, mem, shmem=0x400, regs=64):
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


class TestMuseGlimmerSASS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obj = BUILD_DIR / "kernels.o"
        if not cls.obj.exists():
            raise unittest.SkipTest(f"missing {cls.obj}")
        cls.k, cls.syms = load_emu_kernels(cls.obj)

    def test_logit_scale_softcap_emu(self):
        self.assertIn("k_logit_scale_softcap", self.syms)
        entry = self.syms["k_logit_scale_softcap"]
        vocab = 300
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 20.0, size=vocab).astype(np.float32)
        x[0], x[1], x[2], x[3] = 0.0, 1000.0, -1000.0, 5.0
        scale = np.float32(0.1961161345)
        softcap = np.float32(20.0)
        inv_softcap = np.float32(1.0 / 20.0)

        mem = sass_emu.Memory()
        va = alloc_guarded(mem, x)
        cbuf = bytearray(0x200)
        struct.pack_into("<QIfff", cbuf, 0x160, va, vocab, float(scale), float(softcap), float(inv_softcap))
        launch_emu_3d(self.k, entry, ((vocab + 255) // 256, 1, 1), 256, cbuf, mem, shmem=0x400, regs=32)
        got = mem.get(va, np.float32, vocab)
        ref = 20.0 * np.tanh((x.astype(np.float64) * float(scale)) / 20.0)
        self.assertTrue(np.all(np.isfinite(got)))
        self.assertLess(np.max(np.abs(got - ref)), 2e-5)

        va2 = alloc_guarded(mem, x)
        cbuf2 = bytearray(0x200)
        struct.pack_into("<QIfff", cbuf2, 0x160, va2, vocab, float(scale), 0.0, 0.0)
        launch_emu_3d(self.k, entry, ((vocab + 255) // 256, 1, 1), 256, cbuf2, mem, shmem=0x400, regs=32)
        got2 = mem.get(va2, np.float32, vocab)
        ref2 = x.astype(np.float64) * float(scale)
        self.assertLess(np.max(np.abs(got2 - ref2)), 1e-4)

    def test_qk_norm_rope_norm_128_and_swa_wrap_emu(self):
        self.assertIn("k_qk_norm_rope_norm_128", self.syms)
        self.assertIn("k_attn_swa_128", self.syms)
        rng = np.random.default_rng(11)
        nhead, nkv, hdim = 4, 2, 128
        gqa_shift = 1
        window = 8
        T_total = 12
        theta = 500000.0
        eps = 1e-5
        freq_step = np.float32(theta ** (-2.0 / hdim))

        Q_all = rng.normal(0.0, 0.5, size=(T_total, nhead, hdim)).astype(np.float32)
        K_all = rng.normal(0.0, 0.5, size=(T_total, nkv, hdim)).astype(np.float32)
        V_all = rng.normal(0.0, 0.5, size=(T_total, nkv, hdim)).astype(np.float32)
        G_all = rng.normal(0.0, 0.5, size=(T_total, nhead, hdim)).astype(np.float32)
        qn = np.full((hdim,), 3.87, dtype=np.float32)
        kn = np.full((hdim,), 1.0, dtype=np.float32)

        mem = sass_emu.Memory()
        sq_in = alloc_guarded(mem, Q_all)
        sk_in = alloc_guarded(mem, K_all)
        sv_in = alloc_guarded(mem, V_all)
        sq_out = alloc_guarded(mem, np.zeros_like(Q_all))
        k_cache = alloc_guarded(mem, np.zeros((window, nkv, hdim), dtype=np.float32))
        v_cache = alloc_guarded(mem, np.zeros((window, nkv, hdim), dtype=np.float32))
        qn_va = alloc_guarded(mem, qn)
        kn_va = alloc_guarded(mem, kn)
        state_va = alloc_guarded(mem, np.array([0, 0, 0, 0], dtype=np.uint32))
        sz_va = alloc_guarded(mem, G_all)
        out_va = alloc_guarded(mem, np.zeros_like(Q_all))

        cbuf_qk = bytearray(0x200)
        struct.pack_into(
            "<QQQQQQQQQIIIIffII", cbuf_qk, 0x160,
            sq_in, sk_in, sv_in, sq_out, k_cache, v_cache, qn_va, kn_va, state_va,
            nhead, nkv, 1, window - 1, eps, 1.0 / hdim,
            int(freq_step.view(np.uint32)), T_total,
        )
        launch_emu_3d(self.k, self.syms["k_qk_norm_rope_norm_128"], (nhead + 2 * nkv, T_total, 1), 128, cbuf_qk, mem, shmem=0x400, regs=48)

        mem.put(state_va, np.array([0, T_total - 1, 0, 0], dtype=np.uint32))
        sq_last = sq_out + (T_total - 1) * nhead * hdim * 4
        sz_last = sz_va + (T_total - 1) * nhead * hdim * 4
        out_last = out_va
        cbuf_attn = bytearray(0x200)
        struct.pack_into(
            "<QQQQQQIIIfII", cbuf_attn, 0x160,
            sq_last, k_cache, v_cache, sz_last, out_last, state_va,
            nhead, nkv, gqa_shift, 1.0 / math.sqrt(hdim), window, window - 1,
        )
        launch_emu_3d(self.k, self.syms["k_attn_swa_128"], (nhead, 1, 1), 128, cbuf_attn, mem, shmem=0x1400, regs=64)
        got = mem.get(out_last, np.float32, nhead * hdim).reshape(nhead, hdim)

        Q_ref = rope_norm_fp64(rmsnorm_fp64(Q_all.astype(np.float64), qn.astype(np.float64), eps), 0, theta)
        K_ref = rope_norm_fp64(rmsnorm_fp64(K_all.astype(np.float64), kn.astype(np.float64), eps), 0, theta)
        V_ref = V_all.astype(np.float64)
        ref = np.zeros((nhead, hdim), dtype=np.float64)
        t = T_total - 1
        t0 = t - (window - 1)
        for h in range(nhead):
            kh = h >> gqa_shift
            sc = (K_ref[t0:t + 1, kh, :] @ Q_ref[t, h, :]) / math.sqrt(hdim)
            sc -= np.max(sc)
            p = np.exp(sc)
            p /= np.sum(p)
            ref[h] = (p @ V_ref[t0:t + 1, kh, :]) * sigmoid_fp64(G_all[t, h].astype(np.float64))
        self.assertLess(np.max(np.abs(got - ref)), 2e-5)

    def test_gemv_iq3s_emu(self):
        self.assertIn("k_gemv_iq3s", self.syms)
        rng = np.random.default_rng(19)
        N, K = 8, 512
        w_bytes, w_deq = iq3_s_random(rng, N, K)
        x = rng.normal(0.0, 1.0, size=(K,)).astype(np.float32)

        mem = sass_emu.Memory()
        w_va = alloc_guarded(mem, np.frombuffer(w_bytes, dtype=np.uint8))
        x_va = alloc_guarded(mem, x)
        y_va = alloc_guarded(mem, np.zeros(N, dtype=np.float32))
        grid_va = alloc_guarded(mem, IQ3S_GRID)
        cbuf = bytearray(0x200)
        struct.pack_into("<QQQQIIIIII", cbuf, 0x160, w_va, x_va, y_va, grid_va, K, (K // 256) * 110, N, 1, 1, 0)
        launch_emu_3d(self.k, self.syms["k_gemv_iq3s"], (N, 1, 1), 32, cbuf, mem, shmem=0x400, regs=48)
        got = mem.get(y_va, np.float32, N)
        ref = w_deq @ x.astype(np.float64)
        self.assertLess(np.max(np.abs(got - ref)), 5e-5)


class TestMuseGlimmerGPU(unittest.TestCase):
    BIN = BUILD_DIR / "qwen35"
    CLI = ENGINE_DIR / "bin" / "llm-asm"
    GPU = 0

    def test_q4k_prefill_and_decode_past_swa_window_all_kv_modes(self):
        """14-token prompt crossing sliding_window=8 on Q4_K muse-glimmer across FP32/FP16/Q8/FP8 KV."""
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "muse_q4k.gguf"
            model = build_muse_fixture(gguf, quant_mode="q4k", seed=101, sliding_window=8)
            prompt = [model["sp_ids"]["<|begin_of_text|>"], 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77]
            ref_logits = muse_forward_fp64(model, prompt)

            for label, flags, tol in [
                ("fp32-exact", ["--kv-fp32", "--no-kq-gemm", "--prefill-hmma"], 5e-4),
                ("fp32-dp4a", ["--kv-fp32"], 2e-2),
                ("fp16", ["--kv-fp16"], 2e-2),
                ("q8", ["--kv-q8"], 3e-2),
                ("fp8", ["--kv-fp8"], 6e-2),
            ]:
                got = run_qwen35_logits(self.BIN, gguf, prompt, flags, gpu=self.GPU)
                err = float(np.max(np.abs(got - ref_logits)))
                self.assertLess(err, tol, f"KV={label} logit max err {err:.5f} >= {tol}")
                self.assertEqual(int(np.argmax(got)), int(np.argmax(ref_logits)), f"KV={label} argmax mismatch")

    def test_ud_iq4xs_mixed_quants_gpu_parity(self):
        """Exact Unsloth UD-IQ4_XS quant mix (IQ4_XS embd + IQ3_S gate/down + Q4_K + Q8_0)."""
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "muse_ud_iq4xs.gguf"
            model = build_muse_fixture(gguf, quant_mode="ud_iq4xs", seed=202, sliding_window=8)
            prompt = [model["sp_ids"]["<|begin_of_text|>"], 72, 101, 108, 108, 111, 32, 87, 111, 114, 108, 100]
            ref_logits = muse_forward_fp64(model, prompt)
            got = run_qwen35_logits(self.BIN, gguf, prompt, ["--kv-fp16"], gpu=self.GPU)
            err = float(np.max(np.abs(got - ref_logits)))
            self.assertLess(err, 2e-2, f"UD-IQ4_XS mixed logit err {err:.5f}")
            self.assertEqual(int(np.argmax(got)), int(np.argmax(ref_logits)))

    def test_iq4xs_full_gpu_parity(self):
        """AtomicChat / Christadelphian IQ4_XS quant mix (all linear projections IQ4_XS, incl. B=1 DP4A nblks%16!=0)."""
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "muse_iq4xs.gguf"
            model = build_muse_fixture(gguf, quant_mode="iq4xs", seed=303, sliding_window=8)
            prompt = [model["sp_ids"]["<|begin_of_text|>"], 65, 66, 67, 68, 69, 70, 71, 72, 73, 74]
            ref_logits = muse_forward_fp64(model, prompt)
            got_exact = run_qwen35_logits(self.BIN, gguf, prompt, ["--kv-fp16", "--prefill-hmma"], gpu=self.GPU)
            err_exact = float(np.max(np.abs(got_exact - ref_logits)))
            self.assertLess(err_exact, 1e-2, f"IQ4_XS FP32-fallback logit err {err_exact:.5f}")
            self.assertEqual(int(np.argmax(got_exact)), int(np.argmax(ref_logits)))
            got = run_qwen35_logits(self.BIN, gguf, prompt, ["--kv-fp16"], gpu=self.GPU)
            err = float(np.max(np.abs(got - ref_logits)))
            self.assertLess(err, 5e-2, f"IQ4_XS DP4A logit err {err:.5f}")
            self.assertEqual(int(np.argmax(got)), int(np.argmax(ref_logits)))
            # B=1 decode with ffwidth=4352 (nblks=17, non-multiple of 16) exercises warp-uniform loop in k_gemv_iq4xs_mmvq
            gguf_17 = Path(td) / "muse_iq4xs_17.gguf"
            model_17 = build_muse_fixture(gguf_17, quant_mode="iq4xs", seed=304, dim=256, ffwidth=4352, nlayer=1, sliding_window=8)
            ref_17 = muse_forward_fp64(model_17, [5])
            got_17 = run_qwen35_logits(self.BIN, gguf_17, [5], ["--kv-fp32"], gpu=self.GPU)
            err_17 = float(np.max(np.abs(got_17 - ref_17)))
            self.assertLess(err_17, 0.1, f"IQ4_XS B=1 nblks=17 DP4A logit err {err_17:.5f}")
            self.assertEqual(int(np.argmax(got_17)), int(np.argmax(ref_17)))

    def test_b1_decode_all_quants_non_pow2_nblks(self):
        """B=1 decode GEMV parity across Q8_0, Q4_K, Q5_K, Q6_K, IQ3_S, IQ4_XS with odd/non-pow2 nblks."""
        # dim=1280 (nblks=5, >=1024 so Q6_K also exercises 4-warp k_matvec_q6_k_q8_1_4w),
        # qwidth=512 (nblks=2), ffwidth=4352 (nblks=17 > 16, odd, %4==1).
        cases = [
            ("q8", 1280, 4352, 601, 2e-2),
            ("q4k", 1280, 4352, 602, 5e-2),
            ("q5k", 1280, 4352, 603, 5e-2),
            ("q6k", 1280, 4352, 604, 5e-2),
            ("iq3s", 1280, 4352, 605, 1e-2),
            ("iq4xs", 1280, 4352, 606, 2e-1),
            # nblks=3 (%4==3) and nblks=18 (%4==2, >16, matching real Muse-Glimmer dim=6656/ffwidth=19968)
            ("iq4xs", 768, 4608, 607, 2e-1),
        ]
        with tempfile.TemporaryDirectory() as td:
            for qmode, dim, ffw, seed, tol in cases:
                with self.subTest(quant=qmode, dim=dim, ffwidth=ffw):
                    gguf = Path(td) / f"muse_b1_{qmode}_{dim}_{ffw}.gguf"
                    model = build_muse_fixture(
                        gguf, quant_mode=qmode, seed=seed,
                        dim=dim, ffwidth=ffw, nlayer=2, sliding_window=8,
                    )
                    ref = muse_forward_fp64(model, [5])
                    got = run_qwen35_logits(self.BIN, gguf, [5], ["--kv-fp32"], gpu=self.GPU)
                    err = float(np.max(np.abs(got - ref)))
                    cos = float(np.dot(got, ref) / (np.linalg.norm(got) * np.linalg.norm(ref)))
                    self.assertLess(err, tol, f"{qmode} B=1 ({dim}x{ffw}) logit err {err:.5f} >= {tol}")
                    self.assertGreater(cos, 0.9995, f"{qmode} B=1 ({dim}x{ffw}) cos {cos:.6f} <= 0.9995")
                    self.assertEqual(int(np.argmax(got)), int(np.argmax(ref)), f"{qmode} B=1 argmax mismatch")

    def test_multistep_decode_crossing_swa_all_quants(self):
        """Prefill + 5 greedy B=1 decode steps crossing sliding_window=8 across all quant paths."""
        # 6 prompt tokens + 5 generated tokens -> positions 0..10 crossing sliding_window=8
        with tempfile.TemporaryDirectory() as td:
            for idx, qmode in enumerate(("q8", "q4k", "q5k", "q6k", "iq3s", "iq4xs", "ud_iq4xs")):
                with self.subTest(quant=qmode):
                    gguf = Path(td) / f"muse_dec_{qmode}.gguf"
                    model = build_muse_fixture(
                        gguf, quant_mode=qmode, seed=700 + idx,
                        dim=768, ffwidth=4352, nlayer=2, sliding_window=8,
                    )
                    prompt = [model["sp_ids"]["<|begin_of_text|>"], 65, 66, 67, 68, 69]
                    # Compute FP64 greedy reference for 5 steps
                    seq = list(prompt)
                    ref_gen = []
                    for _ in range(5):
                        logits = muse_forward_fp64(model, seq)
                        nxt = int(np.argmax(logits))
                        ref_gen.append(nxt)
                        seq.append(nxt)
                    got_gen = run_qwen35_tokens(self.BIN, gguf, prompt, 5, ["--kv-fp16"], gpu=self.GPU)
                    self.assertEqual(got_gen, ref_gen, f"{qmode} decode tokens {got_gen} != ref {ref_gen}")

    def test_inkling2_tokenizer_and_muse_chat_framing(self):
        """Verify inkling2 3-digit chunking and Muse Spark Open chat framing (--encode)."""
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "muse_tok.gguf"
            model = build_muse_fixture(gguf, quant_mode="q4k", seed=404, sliding_window=8)
            # 1) Raw inkling2 encode of "123456" -> ["123", "456"] (3-digit chunks, NOT single digits)
            p = subprocess.run(
                [str(self.BIN), "-m", str(gguf), "--raw", "--tokenize", "-p", "123456"],
                capture_output=True, text=True,
            )
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            ids = [int(x) for x in p.stdout.strip().split()]
            self.assertEqual(len(ids), 2, f"expected 2 3-digit tokens for '123456', got {ids}")

            # 2) Chat framing starts with <|begin_of_text|><|start|>user<|message|>...<|eot|><|start|>assistant
            p2 = subprocess.run(
                [str(self.BIN), "-m", str(gguf), "--tokenize", "-p", "Hi"],
                capture_output=True, text=True,
            )
            self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)
            cids = [int(x) for x in p2.stdout.strip().split()]
            sp = model["sp_ids"]
            self.assertEqual(cids[0], sp["<|begin_of_text|>"])
            self.assertEqual(cids[1], sp["<|start|>"])
            self.assertIn(sp["<|message|>"], cids)
            self.assertIn(sp["<|eot|>"], cids)

    def test_cli_inspect_and_vram_plan(self):
        """Verify llm-asm inspect and llm-asm vram-plan handle muse-glimmer GGUF."""
        if not self.CLI.exists():
            self.skipTest(f"missing {self.CLI}")
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "muse_cli.gguf"
            build_muse_fixture(gguf, quant_mode="q4k", seed=505, sliding_window=8)
            p1 = subprocess.run([str(self.CLI), "inspect", str(gguf)], capture_output=True, text=True)
            self.assertEqual(p1.returncode, 0, p1.stderr)
            self.assertIn("muse-glimmer", p1.stdout)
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
    TestMuseGlimmerGPU.BIN = Path(args.bin)
    TestMuseGlimmerGPU.GPU = args.gpu
    unittest.main(argv=[sys.argv[0]] + rest, verbosity=2)
