#!/usr/bin/env python3
"""Strict TDD test suite for Vision (VLM mmproj) SM89/SM86 SASS kernels:
  - k_gemm_f16_hmma_sm86  (64x64x32 HMMA F32-act x F16-wt -> F32 GEMM)
  - k_layernorm_rows      (2-pass warp-uniform per-row LayerNorm)
  - k_gelu_rows           (clamped tanh-approx GELU, 0 NaN on extremes)
  - k_vit_attn_bidir      (bidirectional 1-warp online-softmax attention, hdim <= 128, sep or fused QKV)
  - k_vit_rope_2d         (Qwen3-VL 2D NEOX rotary embeddings on Q & K)
  - k_vit_pool_gemma3     (Gemma 3 4x4 spatial avg pool + RMSNorm)
  + sass.py verify --arch SM89 --strict (0 errors, 0 warnings).
"""
import math
import struct
import subprocess
import sys
import unittest
from pathlib import Path
import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
QWEN35_DIR = TESTS_DIR.parent
ENGINE_DIR = QWEN35_DIR.parent.parent.parent
BUILD_DIR = QWEN35_DIR / "build"

sys.path.insert(0, str(TESTS_DIR))
import sass_emu
from test_muse_glimmer import alloc_guarded, launch_emu_3d, load_emu_kernels


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class TestVisionKernelsEmu(unittest.TestCase):
    OBJ = BUILD_DIR / "kernels.o"

    @classmethod
    def setUpClass(cls):
        if not cls.OBJ.exists():
            raise unittest.SkipTest(f"missing {cls.OBJ}")
        cls.k, cls.syms = load_emu_kernels(cls.OBJ)

    def test_strict_sass_audit_vision_kernels(self):
        sass_py = ENGINE_DIR / "tools" / "sass-toolchain" / "sass.py"
        # All 5 new kernels in kernels_vision.asm must pass --strict (0 errors, 0 warnings)
        for kname in (
            "k_layernorm_rows",
            "k_gelu_rows",
            "k_vit_attn_bidir",
            "k_vit_rope_2d",
            "k_vit_pool_gemma3",
        ):
            with self.subTest(kernel=kname):
                self.assertIn(kname, self.syms, f"missing kernel {kname}")
                p = subprocess.run(
                    [sys.executable, str(sass_py), "verify", "--arch", "SM89", "--strict", "--kernel", kname, str(self.OBJ)],
                    capture_output=True, text=True,
                )
                self.assertEqual(p.returncode, 0, f"{kname} strict verify failed:\n{p.stdout}\n{p.stderr}")
        # k_gemm_f16_hmma_sm86 shares EMIT_PF_HMMA_64x64_BK32_DB: must have 0 errors
        self.assertIn("k_gemm_f16_hmma_sm86", self.syms)
        p = subprocess.run(
            [sys.executable, str(sass_py), "verify", "--arch", "SM89", "--kernel", "k_gemm_f16_hmma_sm86", str(self.OBJ)],
            capture_output=True, text=True,
        )
        self.assertEqual(p.returncode, 0, f"k_gemm_f16_hmma_sm86 verify failed:\n{p.stdout}\n{p.stderr}")

    def test_gemm_f16_hmma_emu(self):
        """k_gemm_f16_hmma_sm86: Y[B, M] = X[B, K] @ W[M, K].T (W in FP16), both overwrite and add_res."""
        rng = np.random.default_rng(101)
        B, K, M = 68, 64, 128
        X = rng.normal(0, 0.5, size=(B, K)).astype(np.float32)
        W_f16 = rng.normal(0, 0.5, size=(M, K)).astype(np.float16)
        Y0 = rng.normal(0, 0.5, size=(B, M)).astype(np.float32)
        ref = X.astype(np.float64) @ W_f16.astype(np.float64).T

        mem = sass_emu.Memory()
        w_va = alloc_guarded(mem, W_f16)
        x_va = alloc_guarded(mem, X)
        y_va = alloc_guarded(mem, Y0.copy())
        cb = bytearray(0x200)
        # c0 ABI: Y_va, W_va, X_va, scale_va=0, M, K, W_row_stride=K*2, flags=0, B
        struct.pack_into("<QQQQIIIII", cb, 0x160, y_va, w_va, x_va, 0, M, K, K * 2, 0, B)
        launch_emu_3d(self.k, self.syms["k_gemm_f16_hmma_sm86"],
                      (M // 64, (B + 63) // 64, 1), 128, cb, mem, shmem=0x4000, regs=128)
        got = mem.get(y_va, np.float32, B * M).reshape(B, M)
        np.testing.assert_allclose(got, ref, atol=3e-2, rtol=1e-2)

        # flags=1 (add_res): Y += X @ W.T
        y2_va = alloc_guarded(mem, Y0.copy())
        struct.pack_into("<QQQQIIIII", cb, 0x160, y2_va, w_va, x_va, 0, M, K, K * 2, 1, B)
        launch_emu_3d(self.k, self.syms["k_gemm_f16_hmma_sm86"],
                      (M // 64, (B + 63) // 64, 1), 128, cb, mem, shmem=0x4000, regs=128)
        got2 = mem.get(y2_va, np.float32, B * M).reshape(B, M)
        np.testing.assert_allclose(got2, Y0 + ref, atol=3e-2, rtol=1e-2)

    def test_layernorm_rows_emu(self):
        """k_layernorm_rows: 2-pass LayerNorm with large DC offset & non-256-aligned D=288."""
        rng = np.random.default_rng(102)
        M, D = 4, 288
        eps = 1e-6
        X = (rng.normal(0, 1.0, size=(M, D)) + 150.0).astype(np.float32)
        W = rng.normal(1.2, 0.3, size=(D,)).astype(np.float32)
        B = rng.normal(0.0, 0.5, size=(D,)).astype(np.float32)
        mean = X.astype(np.float64).mean(axis=1, keepdims=True)
        var = ((X.astype(np.float64) - mean) ** 2).mean(axis=1, keepdims=True)
        ref = (X.astype(np.float64) - mean) / np.sqrt(var + eps) * W + B

        mem = sass_emu.Memory()
        x_va = alloc_guarded(mem, X)
        w_va = alloc_guarded(mem, W)
        b_va = alloc_guarded(mem, B)
        y_va = alloc_guarded(mem, np.zeros_like(X))
        cb = bytearray(0x200)
        struct.pack_into("<QQQQIII", cb, 0x160, x_va, w_va, b_va, y_va, D, f32_bits(eps), f32_bits(1.0 / D))
        launch_emu_3d(self.k, self.syms["k_layernorm_rows"], (M, 1, 1), 256, cb, mem, shmem=0x400, regs=40)
        got = mem.get(y_va, np.float32, M * D).reshape(M, D)
        np.testing.assert_allclose(got, ref, atol=2e-4)

    def test_gelu_rows_emu(self):
        """k_gelu_rows: tanh-approx GELU including extreme values (-100, +100) with 0 NaNs."""
        rng = np.random.default_rng(103)
        X = rng.normal(0, 2.5, size=(300,)).astype(np.float32)
        X[:6] = [-100.0, -25.0, -1.0, 0.0, 25.0, 100.0]
        c = math.sqrt(2.0 / math.pi)
        x64 = X.astype(np.float64)
        ref = 0.5 * x64 * (1.0 + np.tanh(c * (x64 + 0.044715 * x64 * x64 * x64)))

        mem = sass_emu.Memory()
        x_va = alloc_guarded(mem, X)
        cb = bytearray(0x200)
        struct.pack_into("<QI", cb, 0x160, x_va, len(X))
        launch_emu_3d(self.k, self.syms["k_gelu_rows"], ((len(X) + 255) // 256, 1, 1), 256, cb, mem, shmem=0x400, regs=24)
        got = mem.get(x_va, np.float32, len(X))
        self.assertFalse(np.isnan(got).any(), "k_gelu_rows produced NaN")
        np.testing.assert_allclose(got, ref, atol=2e-4, rtol=1e-4)

    def test_vit_attn_bidir_separate_and_fused_qkv_emu(self):
        """k_vit_attn_bidir: bidirectional online-softmax attention for both separate (Gemma3 hdim=72) & fused QKV (Qwen3-VL)."""
        rng = np.random.default_rng(104)

        # Case 1: Separate Q, K, V (Gemma 3 layout, hdim=72, H=2, M=12)
        M, H, hdim = 12, 2, 72
        D = H * hdim
        Q = rng.normal(0, 0.7, size=(M, D)).astype(np.float32)
        K = rng.normal(0, 0.7, size=(M, D)).astype(np.float32)
        V = rng.normal(0, 0.7, size=(M, D)).astype(np.float32)
        scale = 1.0 / math.sqrt(hdim)
        qh = Q.astype(np.float64).reshape(M, H, hdim).transpose(1, 0, 2)
        kh = K.astype(np.float64).reshape(M, H, hdim).transpose(1, 0, 2)
        vh = V.astype(np.float64).reshape(M, H, hdim).transpose(1, 0, 2)
        sc = (qh @ kh.transpose(0, 2, 1)) * scale
        sc -= sc.max(axis=-1, keepdims=True)
        p = np.exp(sc)
        p /= p.sum(axis=-1, keepdims=True)
        ref = (p @ vh).transpose(1, 0, 2).reshape(M, D)

        mem = sass_emu.Memory()
        q_va, k_va, v_va = alloc_guarded(mem, Q), alloc_guarded(mem, K), alloc_guarded(mem, V)
        o_va = alloc_guarded(mem, np.zeros((M, D), dtype=np.float32))
        cb = bytearray(0x200)
        struct.pack_into("<QQQQIIIII", cb, 0x160, q_va, k_va, v_va, o_va, M, H, hdim, D, f32_bits(scale))
        launch_emu_3d(self.k, self.syms["k_vit_attn_bidir"], (H, M, 1), 32, cb, mem, shmem=0x200, regs=48)
        got = mem.get(o_va, np.float32, M * D).reshape(M, D)
        np.testing.assert_allclose(got, ref, atol=3e-4)

        # Case 2: Fused [M, 3*D] QKV (Qwen3-VL layout, hdim=72, H=2, M=10)
        M2 = 10
        QKV = rng.normal(0, 0.7, size=(M2, 3 * D)).astype(np.float32)
        Q2, K2, V2 = QKV[:, :D], QKV[:, D : 2 * D], QKV[:, 2 * D :]
        qh2 = Q2.astype(np.float64).reshape(M2, H, hdim).transpose(1, 0, 2)
        kh2 = K2.astype(np.float64).reshape(M2, H, hdim).transpose(1, 0, 2)
        vh2 = V2.astype(np.float64).reshape(M2, H, hdim).transpose(1, 0, 2)
        sc2 = (qh2 @ kh2.transpose(0, 2, 1)) * scale
        sc2 -= sc2.max(axis=-1, keepdims=True)
        p2 = np.exp(sc2)
        p2 /= p2.sum(axis=-1, keepdims=True)
        ref2 = (p2 @ vh2).transpose(1, 0, 2).reshape(M2, D)

        mem2 = sass_emu.Memory()
        qkv_va = alloc_guarded(mem2, QKV)
        o2_va = alloc_guarded(mem2, np.zeros((M2, D), dtype=np.float32))
        cb2 = bytearray(0x200)
        struct.pack_into("<QQQQIIIII", cb2, 0x160, qkv_va, qkv_va + D * 4, qkv_va + 2 * D * 4, o2_va, M2, H, hdim, 3 * D, f32_bits(scale))
        launch_emu_3d(self.k, self.syms["k_vit_attn_bidir"], (H, M2, 1), 32, cb2, mem2, shmem=0x200, regs=48)
        got2 = mem2.get(o2_va, np.float32, M2 * D).reshape(M2, D)
        np.testing.assert_allclose(got2, ref2, atol=3e-4)

    def test_vit_rope_2d_emu(self):
        """k_vit_rope_2d: Qwen3-VL 2D NEOX rotary embeddings on Q and K (hdim=72, quarter=18)."""
        rng = np.random.default_rng(105)
        M, H, hdim = 8, 2, 72
        D = H * hdim
        half = hdim // 2      # 36
        quarter = hdim // 4   # 18
        QKV = rng.normal(0, 1.0, size=(M, 3 * D)).astype(np.float32)
        coords = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [0, 2], [0, 3], [1, 2], [1, 3]], dtype=np.uint32)
        inv_freq = (1.0 / (10000.0 ** (np.arange(0, quarter, dtype=np.float64) * 2.0 / half))).astype(np.float32)

        def ref_rope_2d(x_in):
            out = x_in.astype(np.float64).copy().reshape(M, H, hdim)
            for m in range(M):
                y, x = float(coords[m, 0]), float(coords[m, 1])
                ang = np.concatenate([y * inv_freq.astype(np.float64), x * inv_freq.astype(np.float64)])
                c, s = np.cos(ang), np.sin(ang)
                x0 = out[m, :, :half].copy()
                x1 = out[m, :, half:].copy()
                out[m, :, :half] = x0 * c - x1 * s
                out[m, :, half:] = x1 * c + x0 * s
            return out.reshape(M, D)

        ref_q = ref_rope_2d(QKV[:, :D])
        ref_k = ref_rope_2d(QKV[:, D : 2 * D])
        ref_v = QKV[:, 2 * D :].copy()

        mem = sass_emu.Memory()
        qkv_va = alloc_guarded(mem, QKV)
        co_va = alloc_guarded(mem, coords)
        if_va = alloc_guarded(mem, inv_freq)
        cb = bytearray(0x200)
        struct.pack_into("<QQQQIII", cb, 0x160, qkv_va, qkv_va + D * 4, co_va, if_va, H, hdim, 3 * D)
        launch_emu_3d(self.k, self.syms["k_vit_rope_2d"], (H, M, 1), 32, cb, mem, shmem=0x200, regs=48)
        got = mem.get(qkv_va, np.float32, M * 3 * D).reshape(M, 3 * D)
        np.testing.assert_allclose(got[:, :D], ref_q, atol=2e-4)
        np.testing.assert_allclose(got[:, D : 2 * D], ref_k, atol=2e-4)
        np.testing.assert_array_equal(got[:, 2 * D :], ref_v)

    def test_vit_pool_gemma3_emu(self):
        """k_vit_pool_gemma3: 4x4 spatial average pooling + RMSNorm (grid_s=8 -> 2x2=4 tokens, D=288)."""
        rng = np.random.default_rng(106)
        grid_s, pool_k, D = 8, 4, 288
        eps = 1e-6
        X = rng.normal(0, 1.5, size=(grid_s * grid_s, D)).astype(np.float32)
        W = rng.normal(1.5, 0.3, size=(D,)).astype(np.float32)
        out_s = grid_s // pool_k
        pooled = X.astype(np.float64).reshape(out_s, pool_k, out_s, pool_k, D).mean(axis=(1, 3)).reshape(out_s * out_s, D)
        rms = np.sqrt((pooled ** 2).mean(axis=1, keepdims=True) + eps)
        ref = pooled / rms * W

        mem = sass_emu.Memory()
        x_va = alloc_guarded(mem, X)
        w_va = alloc_guarded(mem, W)
        o_va = alloc_guarded(mem, np.zeros((out_s * out_s, D), dtype=np.float32))
        cb = bytearray(0x200)
        struct.pack_into("<QQQIIIII", cb, 0x160, x_va, w_va, o_va, D, grid_s, pool_k, f32_bits(eps), f32_bits(1.0 / D))
        launch_emu_3d(self.k, self.syms["k_vit_pool_gemma3"], (out_s * out_s, 1, 1), 256, cb, mem, shmem=0x400, regs=40)
        got = mem.get(o_va, np.float32, out_s * out_s * D).reshape(out_s * out_s, D)
        np.testing.assert_allclose(got, ref, atol=2e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
