"""TDD verification for SM89 native FP8 (E4M3) KV cache kernels & host dispatch."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

from sass_emu import Kernels, Memory, _e4m3_to_f16, _f32_to_e4m3_satfinite

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parents[4] / "tools"
SASS_VERIFY = TOOLS / "sass-toolchain" / "sass.py"
FP8_DEFINES = "-DQ4_RESIDENT_DECODE -DINDEXED_MTP -DADAPTIVE_MTP -DSASS_SM89_L2POL -DSASS_SM89_FP8"


def _put(mem, arr):
    p = mem.alloc(arr.nbytes)
    mem.put(p, arr)
    return p


def test_qk_norm_rope_kv_fp8(k, hdim, batch):
    """Compare k_qk_norm_rope_kv_fp8 against k_qk_norm_rope_kv (FP32) + E4M3 quantization."""
    rng = np.random.default_rng(100 + hdim + batch)
    nhead, nkv = 4, 2
    rope_dim = 64
    eps = 1e-6
    start_pos = 7
    max_seq = 16
    qwidth = nhead * hdim
    kvwidth = nkv * hdim
    freq_step = np.float32(10000.0 ** (-2.0 / rope_dim))

    sqkv = rng.standard_normal((batch, 2 * qwidth)).astype("<f4")
    sk = rng.standard_normal((batch, kvwidth)).astype("<f4") * 2.0
    sv = rng.standard_normal((batch, kvwidth)).astype("<f4") * 3.0
    qn = (1.0 + 0.1 * rng.standard_normal(hdim)).astype("<f4")
    kn = (1.0 + 0.1 * rng.standard_normal(hdim)).astype("<f4")
    state = np.array([0, start_pos, 0, 0], dtype="<u4")

    # Run FP32 reference kernel
    m_ref = Memory()
    sq_ref = m_ref.alloc(batch * qwidth * 4)
    kc_ref = m_ref.alloc(max_seq * kvwidth * 4)
    vc_ref = m_ref.alloc(max_seq * kvwidth * 4)
    args_ref = struct.pack(
        "<10Q4I3fI",
        _put(m_ref, sqkv), _put(m_ref, sk), _put(m_ref, sv),
        sq_ref, kc_ref, vc_ref,
        _put(m_ref, qn), _put(m_ref, kn),
        m_ref.alloc(256), _put(m_ref, state),
        nhead, nkv, hdim, rope_dim,
        eps, 1.0 / hdim, float(freq_step), batch,
    )
    k.launch("k_qk_norm_rope_kv", (nhead + 2 * nkv, batch), 128, args_ref, m_ref, regs=48, shmem=1024)
    q_ref = m_ref.get(sq_ref, "<f4", batch * qwidth)
    k_ref = m_ref.get(kc_ref, "<f4", max_seq * kvwidth).reshape(max_seq, kvwidth)
    v_ref = m_ref.get(vc_ref, "<f4", max_seq * kvwidth).reshape(max_seq, kvwidth)

    # Run FP8 E4M3 kernel with sentinel guard bytes around K/V cache
    m_fp8 = Memory()
    sq_fp8 = m_fp8.alloc(batch * qwidth * 4)
    kv_nbytes = max_seq * kvwidth
    kc_raw = m_fp8.alloc(kv_nbytes + 32)
    vc_raw = m_fp8.alloc(kv_nbytes + 32)
    kc_fp8 = kc_raw + 16
    vc_fp8 = vc_raw + 16
    m_fp8.write(kc_raw, b"\xa5" * (kv_nbytes + 32))
    m_fp8.write(vc_raw, b"\x5a" * (kv_nbytes + 32))
    args_fp8 = struct.pack(
        "<10Q4I3fI",
        _put(m_fp8, sqkv), _put(m_fp8, sk), _put(m_fp8, sv),
        sq_fp8, kc_fp8, vc_fp8,
        _put(m_fp8, qn), _put(m_fp8, kn),
        m_fp8.alloc(256), _put(m_fp8, state),
        nhead, nkv, hdim, rope_dim,
        eps, 1.0 / hdim, float(freq_step), batch,
    )
    k.launch("k_qk_norm_rope_kv_fp8", (nhead + 2 * nkv, batch), 128, args_fp8, m_fp8, regs=48, shmem=1024)

    # Q output must be bit-identical to FP32 kernel
    q_fp8 = m_fp8.get(sq_fp8, "<f4", batch * qwidth)
    assert np.array_equal(q_fp8.view(np.uint32), q_ref.view(np.uint32)), (
        f"Q mismatch for hdim={hdim} batch={batch}"
    )

    # Guard bytes untouched, written rows match exact E4M3 quantization of FP32 K and V
    kc_bytes = m_fp8.read(kc_raw, kv_nbytes + 32)
    vc_bytes = m_fp8.read(vc_raw, kv_nbytes + 32)
    assert kc_bytes[:16] == b"\xa5" * 16 and kc_bytes[-16:] == b"\xa5" * 16
    assert vc_bytes[:16] == b"\x5a" * 16 and vc_bytes[-16:] == b"\x5a" * 16

    k_got = np.frombuffer(kc_bytes[16:-16], dtype=np.uint8).reshape(max_seq, kvwidth)
    v_got = np.frombuffer(vc_bytes[16:-16], dtype=np.uint8).reshape(max_seq, kvwidth)
    for b in range(batch):
        pos = start_pos + b
        exp_k = _f32_to_e4m3_satfinite(k_ref[pos])
        exp_v = _f32_to_e4m3_satfinite(v_ref[pos])
        assert np.array_equal(k_got[pos], exp_k), f"K E4M3 mismatch hdim={hdim} pos={pos}"
        assert np.array_equal(v_got[pos], exp_v), f"V E4M3 mismatch hdim={hdim} pos={pos}"


def test_attn_gate_decode_fp8(k, hdim, stripes=False):
    """Compare k_attn_gate_{128,256,256_stripes}_fp8 against exact dequantized FP16 attention."""
    rng = np.random.default_rng(200 + hdim + int(stripes))
    nhead, nkv, gqa_shift = 4, 2, 1
    batch = 2
    start_pos = 37 if stripes else 11
    n_kv = start_pos + batch
    qwidth = nhead * hdim
    kvwidth = nkv * hdim
    scale = float(1.0 / np.sqrt(hdim))

    sq = rng.standard_normal((batch, qwidth)).astype("<f4")
    sqkv = rng.standard_normal((batch, 2 * qwidth)).astype("<f4")
    k_f32 = rng.standard_normal((n_kv, kvwidth)).astype("<f4") * 0.5
    v_f32 = rng.standard_normal((n_kv, kvwidth)).astype("<f4") * 0.5
    # Quantize K/V to E4M3 bytes, then dequantize to FP16 so the FP16 kernel sees the EXACT
    # same values that FP8 unpacks — isolating any addressing/unpacking bug to <1e-5!
    k_fp8 = _f32_to_e4m3_satfinite(k_f32)
    v_fp8 = _f32_to_e4m3_satfinite(v_f32)
    k_f16 = _e4m3_to_f16(k_fp8)
    v_f16 = _e4m3_to_f16(v_fp8)
    state = np.array([0, start_pos, 0, 0], dtype="<u4")

    def run_attn(kernel_name, k_arr, v_arr, use_stripes):
        m = Memory()
        out_va = m.alloc(batch * qwidth * 4)
        sv_va = m.alloc(batch * nhead * 32 * 1056) if use_stripes else 0
        sq_va = _put(m, sq)
        sqkv_va = _put(m, sqkv)
        base_args = struct.pack(
            "<6Q3If",
            sq_va, _put(m, k_arr), _put(m, v_arr), sqkv_va, out_va, _put(m, state),
            nhead, nkv, gqa_shift, scale,
        )
        if use_stripes:
            args = base_args + struct.pack("<Q", sv_va)
            k.launch(kernel_name, (nhead, batch, 8), 128, args, m, regs=56, shmem=1024)
            k.launch("k_attn_merge_stripes", (nhead, batch, 1), 256, args, m, regs=40, shmem=1024)
        else:
            k.launch(kernel_name, (nhead, batch, 1), 128, base_args, m, regs=48, shmem=0x1400)
        return m.get(out_va, "<f4", batch * qwidth)

    if stripes:
        ref = run_attn("k_attn_gate_256_stripes", k_f16, v_f16, True)
        got = run_attn("k_attn_gate_256_stripes_fp8", k_fp8, v_fp8, True)
    else:
        ref = run_attn(f"k_attn_gate_{hdim}_half", k_f16, v_f16, False)
        got = run_attn(f"k_attn_gate_{hdim}_fp8", k_fp8, v_fp8, False)

    # Identical dequantized FP16 values must produce bit-exact output!
    assert np.array_equal(got.view(np.uint32), ref.view(np.uint32)), (
        f"attn decode mismatch hdim={hdim} stripes={stripes} "
        f"max_diff={np.max(np.abs(got - ref))}"
    )


def test_attn_gate_prefill_fp8(k):
    """Compare k_attn_gate_256_prefill_fp8 against k_attn_gate_256_prefill_half on identical E4M3 values."""
    rng = np.random.default_rng(303)
    hdim, nhead, nkv, gqa_shift = 256, 4, 2, 1
    batch = 18  # non-multiple of 4 to test tail clamp!
    start_pos = 5
    n_kv = start_pos + batch
    qwidth = nhead * hdim
    kvwidth = nkv * hdim
    scale = float(1.0 / np.sqrt(hdim))

    sq = rng.standard_normal((batch, qwidth)).astype("<f4")
    sqkv = rng.standard_normal((batch, 2 * qwidth)).astype("<f4")
    k_fp8 = _f32_to_e4m3_satfinite(rng.standard_normal((n_kv, kvwidth)).astype("<f4") * 0.5)
    v_fp8 = _f32_to_e4m3_satfinite(rng.standard_normal((n_kv, kvwidth)).astype("<f4") * 0.5)
    k_f16 = _e4m3_to_f16(k_fp8)
    v_f16 = _e4m3_to_f16(v_fp8)
    state = np.array([0, start_pos, 0, 0], dtype="<u4")

    def run_pf(kernel_name, k_arr, v_arr):
        m = Memory()
        out_va = m.alloc(batch * qwidth * 4)
        args = struct.pack(
            "<6Q3IfI",
            _put(m, sq), _put(m, k_arr), _put(m, v_arr), _put(m, sqkv), out_va, _put(m, state),
            nhead, nkv, gqa_shift, scale, batch,
        )
        grid_y = (batch + 15) // 16
        k.launch(kernel_name, (nhead, grid_y, 1), 128, args, m, regs=128, shmem=1024)
        return m.get(out_va, "<f4", batch * qwidth)

    ref = run_pf("k_attn_gate_256_prefill_half", k_f16, v_f16)
    got = run_pf("k_attn_gate_256_prefill_fp8", k_fp8, v_fp8)
    assert np.array_equal(got.view(np.uint32), ref.view(np.uint32)), (
        f"attn prefill mismatch max_diff={np.max(np.abs(got - ref))}"
    )


def main():
    with tempfile.TemporaryDirectory(prefix="fp8_kv_") as tmp:
        d = Path(tmp)
        obj = d / "kernels.o"
        subprocess.run(
            ["make", "-s", "-C", str(ROOT), f"BUILD={d}", f"SASS_DEFINES={FP8_DEFINES}", str(obj)],
            check=True,
        )
        # Verify SM89 SASS encoding & hazard audit on all kernels including FP8 KV,
        # and enforce --strict (0 warnings, 0 errors) on all 4 new FP8 attention kernels.
        subprocess.run(
            [sys.executable, str(SASS_VERIFY), "verify", "--arch", "SM89", str(obj)],
            check=True,
        )
        subprocess.run(
            [
                sys.executable, str(SASS_VERIFY), "verify", "--arch", "SM89", "--strict",
                "--kernel", "k_attn_gate_128_fp8",
                "--kernel", "k_attn_gate_256_fp8",
                "--kernel", "k_attn_gate_256_stripes_fp8",
                "--kernel", "k_attn_gate_256_prefill_fp8",
                str(obj),
            ],
            check=True,
        )
        k = Kernels.from_object(obj, arch="SM89")
        for sym in (
            "k_qk_norm_rope_kv_fp8",
            "k_attn_gate_128_fp8",
            "k_attn_gate_256_fp8",
            "k_attn_gate_256_stripes_fp8",
            "k_attn_gate_256_prefill_fp8",
        ):
            assert sym in k.syms, f"missing FP8 KV kernel symbol: {sym}"

        test_qk_norm_rope_kv_fp8(k, hdim=128, batch=1)
        test_qk_norm_rope_kv_fp8(k, hdim=256, batch=1)
        test_qk_norm_rope_kv_fp8(k, hdim=256, batch=2)
        test_attn_gate_decode_fp8(k, hdim=128, stripes=False)
        test_attn_gate_decode_fp8(k, hdim=256, stripes=False)
        test_attn_gate_decode_fp8(k, hdim=256, stripes=True)
        test_attn_gate_prefill_fp8(k)
        print("FP8 KV SASS: all 5 SM89 E4M3 kernels verified bit-exact vs E4M3->FP16 reference!")


if __name__ == "__main__":
    main()
