#!/usr/bin/env python3
"""Host TDD tests for SM89/4090 GPU optimizations (k_matvec_q6_k_q8_1_4w parity + SM86/SM89 SASS verify)."""
import struct
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
QWEN35_DIR = TESTS_DIR.parent
BUILD_DIR = QWEN35_DIR / "build"
sys.path.insert(0, str(TESTS_DIR))
import sass_emu


def build_q6k_block(rng):
    """Build a deterministic 210-byte GGUF Q6_K block (ql[128], qh[64], scales[16], d_f16[2])."""
    ql = rng.integers(0, 256, size=128, dtype=np.uint8)
    qh = rng.integers(0, 256, size=64, dtype=np.uint8)
    sc = rng.integers(-64, 64, size=16, dtype=np.int8).view(np.uint8)
    d = np.array([rng.uniform(-0.25, 0.25)], dtype=np.float16).view(np.uint8)
    return np.concatenate([ql, qh, sc, d])


def build_q8_1_vec(K, rng):
    """Build Q8_1 quantized activation vector: xq[K] int8 + xds[K/32] {f32 d, f32 s_x8}."""
    xq = rng.integers(-120, 121, size=K, dtype=np.int8)
    n_sb = K // 32
    xds = np.zeros((n_sb, 2), dtype=np.float32)
    for b in range(n_sb):
        d = float(rng.uniform(0.01, 0.1))
        xds[b, 0] = d
        xds[b, 1] = float(np.sum(xq[b * 32 : (b + 1) * 32], dtype=np.int32)) * d / 8.0
    return xq, xds


def load_kernels_for_emu():
    obj = BUILD_DIR / "kernels.o"
    bin_path = BUILD_DIR / "sm89_test.bin"
    dis_path = BUILD_DIR / "sm89_test.dis"
    subprocess.run(["objcopy", "-O", "binary", "-j", ".rodata", str(obj), str(bin_path)], check=True)
    with open(dis_path, "w") as f:
        subprocess.run(["/usr/local/cuda/bin/nvdisasm", "-b", "SM89", str(bin_path)], stdout=f, check=True)
    nm_out = subprocess.check_output(["nm", "-n", str(obj)], text=True)
    syms = {}
    for line in nm_out.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] in ("R", "r"):
            syms[parts[2]] = int(parts[0], 16)
    k = sass_emu.Kernels()
    k.code = sass_emu.parse_dis(str(dis_path))
    return k, syms


def run_q6k_kernel(k, syms, name, W_bytes, xq, xds, M, K, add_res, grid_x, y_init):
    mem = sass_emu.Memory()
    y_va = mem.alloc(M * 4)
    w_va = mem.alloc(len(W_bytes))
    xq_va = mem.alloc(K)
    xds_va = mem.alloc(xds.nbytes)
    mem.put(y_va, y_init.astype(np.float32))
    mem.put(w_va, np.frombuffer(W_bytes, dtype=np.uint8))
    mem.put(xq_va, xq.view(np.uint8))
    mem.put(xds_va, xds.view(np.uint8))

    row_stride = (K // 256) * 210
    cbuf = bytearray(0x200)
    struct.pack_into("<Q", cbuf, 0x160, y_va)
    struct.pack_into("<Q", cbuf, 0x168, w_va)
    struct.pack_into("<Q", cbuf, 0x170, xq_va)
    struct.pack_into("<I", cbuf, 0x178, M)
    struct.pack_into("<I", cbuf, 0x17C, K)
    struct.pack_into("<I", cbuf, 0x180, row_stride)
    struct.pack_into("<I", cbuf, 0x184, add_res)
    struct.pack_into("<Q", cbuf, 0x188, xds_va)

    entry = syms[name]
    for cx in range(grid_x):
        sass_emu.Cta(k, entry, (cx, 0, 0), (grid_x, 1, 1), 128, bytes(cbuf), mem, 0x400, 48).run()
    return mem.get(y_va, np.float32, M).copy()


class Sm89OptimizationTests(unittest.TestCase):
    def test_q6k_4w_exported_and_matches_1w_on_sass_emu(self):
        k, syms = load_kernels_for_emu()
        self.assertIn("k_matvec_q6_k_q8_1", syms)
        self.assertIn("k_matvec_q6_k_q8_1_4w", syms)

        rng = np.random.default_rng(4090)
        M, K = 8, 1024
        n_blks = K // 256
        W_bytes = b"".join(build_q6k_block(rng).tobytes() for _ in range(M * n_blks))
        xq, xds = build_q8_1_vec(K, rng)

        for add_res in (0, 1):
            y_init = rng.uniform(-1.0, 1.0, size=M).astype(np.float32)
            y_1w = run_q6k_kernel(k, syms, "k_matvec_q6_k_q8_1", W_bytes, xq, xds, M, K, add_res, (M + 3) // 4, y_init)
            y_4w = run_q6k_kernel(k, syms, "k_matvec_q6_k_q8_1_4w", W_bytes, xq, xds, M, K, add_res, M, y_init)
            np.testing.assert_allclose(y_4w, y_1w, rtol=1e-5, atol=1e-5, err_msg=f"add_res={add_res}")


if __name__ == "__main__":
    unittest.main()
