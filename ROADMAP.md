# RTX 4090 (`AD102` / `SM89`) Maximization Roadmap

Target hardware: **NVIDIA GeForce RTX 4090** (`AD102`, `10de:2684`, `SM89`, 128 SMs, 72 MiB L2, 24 GiB GDDR6X, 1,008 GB/s) on both Linux-static (`00-engine/bin/qwen35`, `00-engine/bin/asm-llm-gpu`) and bare-metal Ring-0 UEFI (`TARGET=nvidia-ad10x`, `BOOTX64_QWEN35.EFI`).

---

## Completed Baseline (`origin/main` @ `ad9b73d`)

- [x] **Unified Linux SM89 + Bare-Metal AD102 UEFI Port:** Auto-detected `ADA_COMPUTE_A (0xC9C0)` / SASS `0x89` / `0xC7B5` DMA / R580–R610 ABI, AD102 GSP-RM boot + GR ctx + `MAIN` promotion, real 128-SM reporting (`gpu_sm_count`), and `gpu_strings.inc` (`RTX 4090 / AD102 / SM89`).
- [x] **Tier 1 & Tier 2 Self-Evolving Bare-Metal OS:** Persistent Tiny-C libraries (`#include "name.h"`, `/LLMASM/*.H`, `lib_selftest()`) and callable sandboxed tools (`on_tool`, `tool_out`, `tool_run`) — see [runs/TIER1_TIER2_PLAN.md](runs/TIER1_TIER2_PLAN.md).
- [x] **Default-Enabled Performance Stack (`ad9b73d`):**
  - `#538` single-pass top-k sampler (`+23.63%` sampled decode)
  - `#696` SM86 K-quant IMMA GEMM scheduling & Stream-K fixup (`+6.99%` `pp512`, `+3.00%` `pp128`)
  - `#662` `-DQ4_RESIDENT_DECODE` fused Q8 hyper-connection reads (`+4.06%` decode, Linux + bare-metal)
  - `#684` + `#410` `-DINDEXED_MTP -DADAPTIVE_MTP` auto-enabled on greedy FP16-KV Qwen4 CLI (`231.03 tok/s` stacked, 256/256 bit-exact parity)
  - `#661` (`serving-wide`, `+12.07%` 16-slot) and `#655` (`serving-slot-mtp`, `+32.13%` 2-slot) opt-in multi-request serving targets

---

## Active Roadmap (Prioritized by RTX 4090 Impact)

### 1. Batched `k_resident_hc_q8` (`SR_CTAID_Y` for `batch >= 1` MTP Verify & Prefill) — **DONE**
- **Result on RTX 4090 (`Qwen4-35B-A3B-UD-IQ4_XS + PLE`, `T=0`, 256/256 bit-exact parity vs `--no-mtp`):**
  - Code: `231.03 -> 252.24 tok/s` median (peak `257.99 tok/s`, **+9.18%** over `ad9b73d`, **+38.19%** over `--no-mtp`, **+45.0%** over pre-PR `main`)
  - Prose: `211.23 tok/s` median (`5/5` consecutive runs `205.6–211.8 tok/s`, max token gap `8.5–10.0 ms`)
  - `test_resident_decode.py` (`batch=1,2` on `sm86_emu` & `sass_emu`), `resident_chain.py`, SM86/SM89 `verify-sass` (0 errors), and bare-metal AD10X `qwen35_bm.bin` all pass.
- **Completed checklist:**
  - [x] Write failing SASS emulator unit tests covering `k_resident_hc_q8` at `batch = 1, 2` (bit-exact vs `k_gemv_q8_1w` + `k_hc_down_silu`) and host graph dispatch checks.
  - [x] Add `SR_CTAID_Y` batch indexing (`X += b * 32768`, `s_hc_lo += b * 1024`, `s_hc_inj += b * 16`) in `k_resident_hc_q8` and dispatch it in `emit_hc_read` across `dec_pool` and `mtp_verify_pool` (`grid_y = batch`).
  - [x] Verify `0` SM86/SM89 SASS errors, 256/256 bit-exact `--no-mtp` vs auto-MTP parity, and live RTX 4090 throughput.

### 2. Unlock Speculative MTP on Bare-Metal RTX 4090 (`BOOTX64_QWEN35.EFI`) — **DONE**
- **Result on RTX 4090 (`Qwen4-35B-A3B-UD-IQ4_XS + PLE`, `T=0.6`, `top-k=20`, `top-p=0.95`, `repeat-penalty=1.05`, `seed=42`, 256/256 bit-exact parity vs `--no-mtp`):**
  - Code `T=0.6`: `178.90 -> 240.76 tok/s` (**+34.58%**, +72.7% over pre-PR `139.44 tok/s`), 256/256 exact match
  - Prose `T=0.6`: `179.16 -> 195.64 tok/s` (**+9.20%**), 256/256 exact match
  - `test-adaptive-mtp` (exact sampled accept/reject/RNG+repeat-penalty parity/JSON-gate bypass), `test-gpu-sample`, `test-slot-sampling`, `native_sample_gate`, `native_sample_topk`, and full `TARGET=nvidia-ad10x` `BOOTX64_QWEN35.EFI` (`-Wall -Werror`) all pass.
  - Bonus Linux UX fix: added `madvise(MADV_WILLNEED)` in `gg_open_ple` to pre-warm the 2.5 GiB PLE shard asynchronously while weights upload, eliminating first-prompt page-fault stalls.
- **Completed checklist:**
  - [x] Lift the `GA10X`-only restriction on `GSQ_MMQ` / `MTP_K` in `00-engine/baremetal/qwen35/Makefile` to allow `TARGET=nvidia-ad10x` (and `DIAG=1`/`LOG=1`).
  - [x] Enable `-DINDEXED_MTP -DADAPTIVE_MTP` by default on bare-metal AD10X (`00-engine/baremetal/qwen35/Makefile`) with automatic fallback on Q8 KV (`kv_half=2`) and JSON-gated (`sample_gate != 0`) decoding.
  - [x] Implement exact **sampled K=1 speculative verification** (`sample t0 ~ p(logits[0]); if t0 == d1: accept & sample t1 ~ p(logits[1])` with identical RNG state & repeat-penalty history) so both Linux and bare-metal `T=0.6` chat get adaptive MTP with 100% bit-exact distribution & token parity.

### 3. 128-SM & 72 MiB L2 Microarchitecture Tuning (`SM89`) — **PHASE 1 DONE**
- **Completed & Verified on RTX 4090 (`-DSASS_SM89_L2POL`, enabled by default on Linux + bare-metal AD10X):**
  - [x] Verified exact SM89 `UMOV` + `desc[UR8]` (`L2::evict_first` + `LTC256B`) + `desc[UR4]` (`L2::evict_last`) encodings via `ptxas -arch=sm_89` and `nvdisasm -b SM89`; added round-trip decoding & tests to `00-engine/tools/sass-toolchain/` (`isa.py`, `codec.py`, `test_toolchain.py`).
  - [x] Scoped `SASS_SM89_L2POL` (`SM89_L2POL_ON`/`OFF`) strictly to prefill GEMMs (`kernels_prefill.asm`, `q8_imma.inc`, and the prefill half of `kq_imma.inc`, excluding decode GEMVs so zero `UMOV` or 256B over-fetch overhead hits decode).
  - [x] Live RTX 4090 3-round A/B results:
    - `Qwen4-35B-A3B` `pp128` (exact bare-metal `BM_PREFILL_STEP=128` chunk size): **`2348.95 -> 2456.33 tok/s` (+4.57%)**
    - `Qwen4-35B-A3B` `tg64`: **`182.18 -> 186.60 tok/s` (+2.43%)**
    - `Qwen3.5-9B` `pp128`: **`7800.32 -> 7888.70 tok/s` (+1.13%)**
    - `Qwen4-35B-A3B` Code `T=0` MTP: **`257.99 -> 258.02 tok/s` (+0.01%, 256/256 bit-exact parity)**
  - [x] Audited `Q4_DOWN_PAIR` + `Q4_WIDE_PLE` (`+0.58%` T=0 / `+0.21%` T=0.6) and confirmed `k_gemv_q8_dp4a_pair`, `k_matvec_q6_k_pair`, and `k_mv_q5kg_pair` are already active on SM86/SM89 `batch=2` MTP verify.
- **Next sub-items (optional deeper decode tuning):**
  - [ ] Profile remaining `batch=1`/`batch=2` decode hotspots on 128 SMs (`k_moe_gate_up_swiglu_iq4xs`, `k_moe_down_q4k_accum`, `k_delta128_fast`, `k_attn_gate_256_half`) for further fusion/occupancy wins.

### 4. SM89 Native FP8 Tensor Cores & FP8 KV Cache — **FP8 KV CACHE DONE**
- **Why:** Ada Lovelace (`SM89`) introduces native FP8 (`E4M3`/`E5M2`) Tensor Cores (`QMMA.16832`) and single-instruction `F2FP` E4M3/E5M2 pack/unpack, halving KV VRAM & bandwidth vs FP16 (1.00 B/elem vs 2.00 B/elem FP16 and 1.125 B/elem Q8_0) with zero scale overhead.
- **Completed & Verified on RTX 4090 (`-DSASS_SM89_FP8`, enabled on `TARGET=nvidia-ad10x` Linux & bare-metal EFI):**
  - [x] Add SM89 FP8 instruction encodings (`F2FP.SATFINITE.{E4M3,E5M2}.F32.PACK_AB_MERGE_C`, `F2FP.F16.{E4M3,E5M2}.UNPACK_B`) + NASM macros (`S_F2FP_E4M3_PACK`, `S_F2FP_E5M2_PACK`, `S_F2FP_E4M3_TO_F16X2`, `S_F2FP_E5M2_TO_F16X2`, `S_QMMA_16832_E4M3/E5M2`) and Ada-only round-trip tests in `00-engine/tools/sass-toolchain/` (`52/52` passing, verified against CUDA 13.2 `ptxas -arch=sm_89`).
  - [x] Implement 5 native SM89 FP8 (`E4M3`) KV kernels (`k_qk_norm_rope_kv_fp8`, `k_attn_gate_128_fp8`, `k_attn_gate_256_fp8`, `k_attn_gate_256_stripes_fp8`, `k_attn_gate_256_prefill_fp8`), `--kv-fp8` (`kv_half=3`) Linux CLI + AD10X bare-metal tight-VRAM preference over Q8_0, and fix FP16-only FlashAttention/QSA dispatch guards in `host_graph.asm` for both `--kv-q8` and `--kv-fp8`.
  - [x] Strict TDD: `tests/test_fp8_kv.py` verifies all 5 kernels bit-exact in `sass_emu` (`arch="SM89"`) + `sass.py verify --arch SM89` (254 kernels, 0 errors) while default SM86 stays clean (249 kernels, 0 errors).
  - [x] Live RTX 4090 benchmarks (`Qwen3.5-9B-Q4_K_M`, 64K ctx):
    - `--kv-fp8` beats `--kv-q8` across the board (`pp128 7816.89` vs `7717.15` **+1.29%**, `pp512 12470.60` vs `12240.56` **+1.88%**, `tg64 153.15` vs `151.62` **+1.01%** matching FP16 `153.22 tok/s` at half the KV VRAM)
    - 4K long-context prompt + 64 decode tok: **`2.338s -> 2.103s` (-10.05% wall time vs `--kv-fp16`)** with identical coherent output (`568/568` chars matching `--kv-q8` on 4K code, `5/5` exact token match vs `--kv-fp16` on `--token 9707` and `-p Hello`, and verified on `Qwen4-35B-A3B + PLE`).
- **Remaining (optional):**
  - [ ] Evaluate SM89 FP8 GEMM prefill kernels (`QMMA.16832`) if FP8 GGUF weight tensors are added.

### 5. Bare-Metal RTX 4090 OS & `00-engine` Quality Polish — **DONE**
- **Completed & Verified:**
  - [x] Fix `BUGS.md` `M8` (`00-engine/Makefile`: `test-cpu: linux` so `make -C 00-engine test-cpu` runs cleanly without `/mnt/ssd`), update GitHub About/Description and `README.md` for RTX 4090, and remove stale RTX 3090 HUD note in `00-engine/PORTING_SM89.md`.
  - [x] Fix `BUGS.md` `M2` (`00-engine/tools/sass-toolchain/sass.py`: added `--strict` warning-as-error mode and `--kernel NAME` filtering with unit tests in `test_toolchain.py` (`53/53`) and `--strict` zero-warning enforcement on all 4 new SM89 FP8 attention kernels in `test_fp8_kv.py`), `BUGS.md` `L1` (15-level pointer depth guard in `os/tiny_c.inc`), and stale Ampere-only banner strings in `boot-legacy/boot-iso/pid1_gpu_os.asm`.
  - [x] Tier 3 Tiny-C extensions (`00-engine/baremetal/os/tiny_c.inc`, `os/tiny_c_state.inc`, `os/os_data.inc`): full `struct` support (global/local structs, nested structs, struct arrays, `.` and `->`, `sizeof(struct T)`, `#include` library structs + `lib_selftest()`, safe struct-by-value assign diagnostics) plus 7 sandbox-checked pure-VM built-ins (`min`, `max`, Q16.16 `fp_mul`/`fp_div`, `atoi`, `strncmp`, `memcmp`), verified across all host bare-metal test suites and `TARGET=nvidia-ad10x` UEFI build (`-Wall -Werror`).
