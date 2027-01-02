<div align="center">

# llm.asm

### Beyond Linux. Beyond CUDA. Beyond the Operating System.

**An LLM-programmable Ring-0 AI operating system and GPU inference engine written in pure x86-64 NASM and hand-assembled NVIDIA Ada/Ampere (`SM89`/`SM86`) SASS, tuned for the RTX 4090.**  
Boots straight onto an **RTX 4090 (`AD102`, 24 GB)** from UEFI with **zero Linux, zero CUDA, zero `nvidia.ko`, and zero `libc`** (and ships static zero-`libc`/zero-`libcuda.so` Linux binaries measuring up to **258 tok/s** greedy / **241 tok/s** sampled on **`Qwen4-35B-A3B`** with adaptive K=1 MTP, `64K` context in 24 GB VRAM) while writing, verifying, and hot-reloading persistent Ring-0 Tiny-C apps, libraries, and callable tools in a split-pane framebuffer.

> **Extended RTX 4090 (`SM89`), Vision (`mmproj`) & Multi-Model Edition** built on [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) — adds native multimodal Vision (`gemma3` SigLIP & `qwen3vl_merger` in pure NASM + SASS), 19 LLM architectures & SentencePiece, native SM89 FP8 KV & `Q5_0`/`MXFP4` SASS, writable USB FAT32 persistence, a 31-model UEFI boot menu, and an expanded Tier 3 Tiny-C OS ([see full feature comparison](#what-this-edition-adds-over-upstream)).

[![Architecture](https://img.shields.io/badge/arch-x86--64%20NASM%20%2B%20SM89%2FSM86%20SASS-38bdf8?style=flat-square)](00-engine/)
[![Boot](https://img.shields.io/badge/boot-UEFI%20Ring--0%20%7C%20Zero%20Linux-4ade80?style=flat-square)](00-engine/baremetal/)
[![Dependencies](https://img.shields.io/badge/runtime%20deps-0%20libc%20%C2%B7%200%20CUDA%20%C2%B7%200%20Linux-22d3ee?style=flat-square)](CONTRIBUTING.md)
[![License: MITNC-1.0](https://img.shields.io/badge/license-MITNC--1.0-red?style=flat-square)](LICENSE)

[What This Fork Adds](#what-this-edition-adds-over-upstream) · [Flagship OS](#beyond-the-os-llm-programmable-bare-metal-ai) · [RTX 4090 Performance](#verified-rtx-4090-performance) · [Architecture](#boot-to-gpu-to-app-architecture) · [Quick Start](#quick-start) · [What Else Is in This Repo](#what-else-is-in-this-repo) · [Contributing](#contributing)

<!-- Drop upcoming bare-metal Qwen4-35B-A3B live coding & hot-reload demo video/GIF here -->
<img src="assets/llm-asm-qwen4-cyberpunk.png" alt="llm.asm running Qwen4-35B-A3B bare-metal on RTX 3090 with live cyberpunk theme and nvtop GPU HUD" width="900" />

<sub><i>Live <code>1280x800</code> UEFI GOP framebuffer of <code>llm.asm</code> running <code>Qwen4-35B-A3B</code> at <b>149.0 tok/s</b> (<code>PEAK 150.6</code>) with live <code>set_theme(preset=cyberpunk)</code> + <code>nvtop</code> GPU HUD, <code>22398 / 24576 MiB</code> VRAM, <code>x86-64 Ring0 (ZERO OS)</code>, and <code>192.168.1.204:8080 [e1000]</code>.</i></sub>

</div>

---

## What This Edition Adds Over Upstream

This repository extends [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) with production RTX 4090 (`SM89`) tuning, broad multi-architecture GGUF support, persistent bare-metal USB storage, and an expanded Ring-0 Tiny-C development environment — all while preserving zero `libc`, zero CUDA, and zero Linux dependencies:

| Area | Additions Beyond Upstream `alesha-pro/llm.asm` |
|---|---|
| **Native Vision (`mmproj` VLM)** | Zero-libc, PIC-safe **PNG (full RFC 1951 inflate + all 5 filters), BMP, and PPM** image decoder + bilinear resizer (`host_img.inc`), **6 hand-assembled SM86/SM89 vision SASS kernels** (`k_gemm_f16_hmma_sm86`, `k_layernorm_rows`, `k_gelu_rows`, `k_vit_attn_bidir`, `k_vit_rope_2d`, `k_vit_pool_gemma3`), and a unified **`mmproj` ViT pipeline** (`host_vision.inc`) supporting **`gemma3`** (SigLIP 896×896) and **`qwen3vl_merger`** (Qwen3.5/3.6/3.8/4 dynamic 2D RoPE + 2×2 merger) — kept in sync across Linux CLI (`--mmproj`, `--image`, `/image`, `/vision`) and Bare-Metal UEFI (auto-detected 2nd-shard `mmproj` in `ASMLMENU`, binary USB FAT32 `/IMAGES/` & `/SHOTS/` loading, `/image <file|clear>`, `/vision`). |
| **Models, Quants & Tokenizers** | **19 LLM architectures** (adds `Llama`, `Mistral3`, `Qwen2`, `Qwen3`/`Qwen3-MoE`, `SmolLM3`, `OLMo 2`, `Granite`/`Granite-MoE`, `Cohere2`, `Phi-3/4`, `Gemma 2/3`, `GLM-4`/`GLM-4-MoE`, `GPT-OSS`, `Qwen3.8`, and `Muse-Glimmer-1.5-30B`), native **SentencePiece (`LLAMA_VOCAB_TYPE_SPM`)**, `Q5_0`/`MXFP4`/`IQ3_S` SASS kernels, YaRN/linear RoPE, and **9 bare-metal chat templates** (Harmony, Mistral, Phi-4, Muse, Gemma, Llama 3, Qwen3/4, DeepSeek). |
| **Writable USB FAT32 Persistence** | Pure-NASM xHCI USB mass-storage + FAT16/FAT32 driver (`LLM_ASM_DATA` partition) with UEFI RTC timestamps for persistent apps & docs (`/LLMASM`), saved libraries (`/LLMASM/*.H`), compaction checkpoints & transcripts (`/CHATS`), reply/code exports (`/EXPORTS`), prompt files (`/PROMPTS`), binary images (`/IMAGES`, `/SHOTS`), `F12`/`/screenshot` BMPs (`/SHOTS`), persistent UEFI NVRAM boot logs, and a **31-model UEFI boot menu** (`1`–`9`, `a`–`v`, 2-column layout). |
| **Enhanced Tier 1–3 Tiny-C & Agent Tools** | `struct`, nested structs, struct arrays, and `sizeof`; self-authored `#include "name.h"` libraries (`lib_*` with `lib_selftest()` pre-commit verification); headless callable C tools (`tool_run` / `on_tool` / `tool_out`); incremental `app_patch`; `<os.h>` graphics, fixed-point trig/math, `snprintf`, and RTC builtins; `64 KiB` (`8,192`-op) sandbox; `doc_write`/`doc_read` notes; plus pure-ASM UDP DNS + `http_get`. |
| **RTX 4090 (`SM89`) Engine & Context** | Native SM89 **FP8 (`E4M3`) KV cache** (`--kv-fp8`), `Q8_0` KV auto-sizing, prefill-scoped 72 MiB L2 cache policies (`-DSASS_SM89_L2POL`), exact **sampled** K=1 MTP (`+34.6%` at `T=0.6`), batched `k_resident_hc_q8`, **`128K` context**, per-SKU SM count detection, and strict SM89 SASS auditing (`304` kernels / `84,794` slots / `0` errors). |
| **Bare-Metal UX, Compaction & API** | Anchored context compaction (`/compact`, auto-compact, VRAM `bm_prefix` snapshots), `/effort` thinking budgets, `/undo` & `/retry` hybrid KV rollback, `/system`, `/prompt`, `/export`, `/image`, `/vision`, live `/top-k`/`/top-p`/`/repeat-penalty`, prompt history & mid-line cursor editing; plus Linux CLI `--system`/`--system-file`/`-f`/`--stats`/`--mmproj`/`--image` and OpenAI HTTP `tools`/`tool_calls` & `response_format: json_object`. |

---

## Beyond the OS: LLM-Programmable Bare-Metal AI

Modern AI stacks pull in gigabytes of Linux, Python, PyTorch, CUDA runtime, and kernel drivers before generating a single token. **`llm.asm`** replaces the entire stack with bare metal: a UEFI Ring-0 executable in x86-64 assembly that brings up the GPU from cold silicon, runs a **35B Mixture-of-Experts model** locally, and lets the model modify the live OS and build native apps while you use it.

<table>
<tr>
<td width="50%" valign="top">

### Zero Stack, Cold Silicon to Tokens
- **No Linux, No CUDA, No `nvidia.ko`, No `libc`:** Pure UEFI x86-64 Ring-0 bootloader ([`loader.asm`](00-engine/baremetal/loader.asm)) initializes private page tables, PCIe BAR0, AD102 VBIOS `FWSEC-FRTS`, SEC2, R610 GSP-RM firmware, `GMMU v2`, and Ada `0xC9C0` Compute / `0xC7B5` DMA channels (with full Ampere `0xC7C0` support preserved).
- **Hand-Assembled `SM89`/`SM86` SASS:** **`84,794`** custom 128-bit instruction slots across **`304` kernels** with **`0` errors** across DP4A quantized GEMV (incl. `Q5_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`MXFP4` + dense `IQ3_S`), HMMA/IMMA Tensor Core prefill (`F16`/`BF16`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`), Vision ViT kernels (LayerNorm, tanh-GELU, bidirectional attention, 2D NEOX RoPE, 4×4 SigLIP pool + RMSNorm), prefill-scoped 72 MiB L2 cache policies (`-DSASS_SM89_L2POL`), native SM89 **FP8 (`E4M3`) KV cache** (`--kv-fp8`, `-DSASS_SM89_FP8`), batched `k_resident_hc_q8`, Gated DeltaNet recurrence (including 2D-grid WY chunked prefill for non-power-of-2 `Hv` such as `Hv=48`), general `hdim=64/128/256` GQA/SWA attention with NORM/NEOX/NoPE/linear/YaRN RoPE, attention sinks, logit softcapping, `GeGLU`, clamped `SwiGLU` (`swiglu_oai`), and MoE kernels ([`qwen35-moe/`](00-engine/kernels/sm86/qwen35-moe/)).
- **`64K`–`128K` Context in `24 GB` VRAM + Multi-Architecture Models & SentencePiece:** Runs **`Qwen4-35B-A3B`** (`UD-IQ4_XS` + PLE N-gram table, MTP `blk.40`, 4-stream Hyper-Connections, `64K` FP16 KV) with exact greedy **and sampled** K=1 speculative verification; **`Qwen3.5` / `Qwen3.8`** dense & MoE models (`dim <= 8192`, `Hv=48` WY DeltaNet, NextN `--mtp`); **`Muse-Glimmer-1.5-30B`** (`UD-Q4_K_XL` / `UD-IQ4_XS`, 39 SWA + 13 global NoPE, `inkling2`); and **15 general Tier 1 & Tier 2 LLM families** — **`Llama`**, **`Mistral3`**, **`Qwen2`**, **`Qwen3` / `Qwen3-MoE`**, **`SmolLM3`**, **`OLMo 2`**, **`Granite` / `Granite-MoE`**, **`Cohere2`**, **`Phi-3/4`**, **`Gemma 2/3`**, **`GLM-4` / `GLM-4-MoE`**, and **`GPT-OSS`** (`Q5_0` + `MXFP4` + YaRN + sinks + Harmony framing) — with native **SentencePiece (`LLAMA_VOCAB_TYPE_SPM`)** and GPT-2/Tekken/Harmony BPE tokenizers (up to `266,240` vocab), all bootable on a single USB drive with a **31-model UEFI boot menu** (`1`–`9`, `a`–`v`, automatic 2-column layout above 14 models).

</td>
<td width="50%" valign="top">

### LLM-Programmable Ring-0 OS & Agent Harness
- **Built-In Tier 1–3 Tiny C Compiler, Libraries & RAM-FS:** Compiles a Standard-C subset — including **`struct`**, `.`/`->`, nested structs, struct arrays, `sizeof(struct T)`, `<os.h>` canvas API (`pixel`/`line`/`circle`/`fill_circle`/`fill_tri`/`rgb`), fixed-point math (`sin256`/`cos256`/`atan2_256`/`isqrt`/`clamp`/`min`/`max`, Q16.16 `fp_mul`/`fp_div`), sandbox-checked strings/parsing (`atoi`/`itoa`/`snprintf`/`strncmp`/`memcmp`/`strcat`/`memcpy`), `rtc_hms`/`rtc_ymd`, `tool_out`, and `#include "name.h"` reusable libraries — in `<1 ms` directly in Ring-0 RAM into bounds-checked 8-byte bytecode inside a `64 KiB` code (`8,192` ops) / `32 KiB` data sandbox (`500,000`-step guard, [`tiny_c.inc`](00-engine/baremetal/os/tiny_c.inc), [`lib_fs.inc`](00-engine/baremetal/os/lib_fs.inc)).
- **Atomic Hot-Reload, Self-Authored Libraries & Callable Tools:** The model calls `app_write`, `app_patch`, `app_read`, `app_list`, and `app_run` across 16 app slots ([`app_fs.inc`](00-engine/baremetal/os/app_fs.inc)), authors and `lib_selftest()`-verifies reusable C libraries (`lib_write`/`lib_patch`/`lib_list`/`lib_read`/`lib_save`/`lib_load`/`lib_unload`/`lib_delete`, persisted to `/LLMASM/*.H` and loaded before apps on boot), and invokes its own C tools headlessly via `tool_run(name, arg)` (`int on_tool(char *arg)` + `tool_out(char *s)`). Compile or selftest failures never overwrite working code.
- **Non-Blocking Split-Pane UI (~22 Hz Live Loop):** Left pane holds persistent chat; right pane hosts the `nvtop` GPU HUD (`F1`), RAM-FS App Launcher (`F2`), or running C/Web apps (`F3`, `464x664`). [`wm_bg_pump`](00-engine/baremetal/os/wm_split.inc) ticks active apps at **~22 Hz** and dispatches keys **while Qwen4 generates tokens**.
- **Live Themes, Reasoning & Ring-0 `:8080` API:** `set_theme` repaints `1280x800` in `<2 ms`; `/effort off|low|high|xhigh` switches visible `[THINK]` reasoning with per-effort thinking-token budgets (`2048`/`4096`/`8192`) **without wiping KV cache**; the pure-NASM TCP/IPv4 stack serves an OpenAI HTTP/SSE API + editable Web UI on `:8080`.

</td>
</tr>
</table>

<table>
<tr>
<td align="center" width="50%">
<img src="assets/llm-asm-qwen4-cube3d.png" alt="Live 3D wireframe and golden inner cube hot-reloaded in Ring-0 by Qwen4-35B-A3B" width="440" />
<br />
<sub>Live 3D wireframe + golden inner cube hot-reloaded in Ring-0 at <b>138.8 tok/s</b> (<code>9.4K</code> ctx)</sub>
</td>
<td align="center" width="50%">
<img src="assets/llm-asm-qwen4-arkanoid.png" alt="Live 3-ball neon Arkanoid with dual lasers compiled by Tiny C in Ring-0" width="440" />
<br />
<sub>Live 3-ball neon Arkanoid with dual lasers compiled by Tiny C at <b>143.2 tok/s</b> (<code>6.5K</code> ctx)</sub>
</td>
</tr>
</table>

---

## Verified RTX 4090 Performance

All primary benchmarks below were measured on a single **NVIDIA GeForce RTX 4090 (`AD102`, `SM89`, 128 SMs, 72 MiB L2, 24 GB GDDR6X)** with zero `libc` and zero `libcuda.so`:

### Flagship on RTX 4090: `Qwen4-35B-A3B` (`UD-IQ4_XS` + PLE, Adaptive K=1 MTP, `64K` FP16 KV)

| Metric | Measured Result | Notes |
|---|---:|---|
| **Greedy Decode (`T=0`, Code)** | **`252.24 tok/s` median** | Peak **`258.02 tok/s`** (**+38.2%** vs `--no-mtp`, `256/256` bit-exact parity) |
| **Greedy Decode (`T=0`, Prose)** | **`211.23 tok/s` median** | `5/5` consecutive runs `205.6–211.8 tok/s` (max inter-token gap `8.5–10.0 ms`) |
| **Sampled Decode (`T=0.6`, Code)** | **`240.76 tok/s`** | `top-k=20, top-p=0.95, rp=1.05` (**+34.6%** vs `--no-mtp`, `256/256` exact parity) |
| **Sampled Decode (`T=0.6`, Prose)** | **`195.64 tok/s`** | Exact sampled K=1 verification (**+9.2%** vs `--no-mtp`, `256/256` exact parity) |
| **Raw Decode (`tg64`, `--no-mtp`)** | **`186.60 tok/s`** | Batched `k_resident_hc_q8` + single-pass top-k + SM89 prefill L2 policies |
| **Prompt Prefill (`pp128`)** | **`2,456.33 tok/s`** | **+4.57%** from prefill-scoped SM89 `L2::evict_first` + `LTC256B` (`BM_PREFILL_STEP=128`) |
| **Custom SM89 SASS Audit** | **`304` kernels · `84,794` slots · `0` errors** | Verified by [`sass.py verify --arch SM89`](00-engine/tools/sass-toolchain/sass.py) (`--strict` 0 warnings on FP8, Muse, Vision & Tier 1/2/Q5_0/MXFP4 kernels) |

### Additional Models Verified on RTX 4090 (`SM89`, 24 GB VRAM)

| Model | Quant | KV / Context | Decode | TTFT | Notes |
|---|---|---|---:|---:|---|
| **`GPT-OSS-20B`** (32-MoE top-4, 1:1 SWA=128, sinks, YaRN 128K) | `Q4_K_M` (`Q5_0`+`MXFP4`+`Q4_K`+`Q8_0`, `11.6 GB`) | `FP16` / **`128K`** | **`67.6 tok/s`** | **`143.0 ms`** | Native `Q5_0` & `MXFP4` SASS, `swiglu_oai`, Harmony `analysis`/`final` channels |
| **`Mistral-Small-3.2-24B-Instruct`** (`mistral3`, Tekken BPE) | `Q4_K_M` (`14.3 GB`) | `FP16` / **`64K`** | **`62.3 tok/s`** | **`45.0 ms`** | Native `[INST]` framing, NORM RoPE |
| **`Phi-4-14B`** (`phi3`, fused QKV + fused Gate/Up) | `Q4_K_M` (`8.9 GB`) | `FP16` / **`16K`** | **`95.8 tok/s`** | **`29.2 ms`** | `cl100k_base` BPE, NEOX partial RoPE |
| **`Qwen3-8B`** / **`Qwen2.5-7B-Instruct`** (`qwen3` / `qwen2`) | `Q8_0` (`8.7` / `8.1 GB`) | `FP16` / **`32K`** | **`102.3` / `108.2 tok/s`** | **`37.4` / `34.7 ms`** | Per-head QK-norm (`qwen3`), GQA=7 + QKV biases (`qwen2`) |
| **`Fimbulvetr-11B-v2`** (`llama`, Llama SentencePiece) | `Q4_K_M` (`6.5 GB`) | `FP16` / **`8K`** | **`120.8 tok/s`** | **`48.6 ms`** | Native score-ordered max-heap SPM BPE (`host_spm.inc`) |
| **`MedGemma-1.5-4B-it` + Vision** (`gemma3` + SigLIP `mmproj-F16`) | `Q4_K_M` (`2.5 GB`) + `mmproj` (`851 MB`) | `FP16` / **`128K`** | **`200.9 tok/s`** *(text `226.9`)* | **`43.5 ms`** *(text `9.5`)* | Full PNG decode + 896×896 27-layer SigLIP ViT + 4×4 pool + `vocab=262,208` Gemma SPM |
| **`Qwen3.5-9B` + Vision** (`qwen35` + `qwen3vl_merger` `mmproj-F16`) | `Q4_K_M` (`5.6 GB`) + `mmproj` (`852 MB`) | `FP16` / **`64K`** | **`152.3 tok/s`** | **`57.5 ms`** | Full BMP/PNG decode + 27-layer ViT + 2D NEOX RoPE + 2×2 spatial merger |
| **`Llama-3.2-3B-Instruct`** / **`granite-docling-258M`** (`llama`) | `Q4_K_M` / `BF16` | `FP16` / **`128K`** | **`332.7` / `315.3 tok/s`** | **`7.4` / `3.0 ms`** | Non-pow2 GQA=3, `hdim=64`, tied embeddings |
| **`Muse-Glimmer-1.5-30B`** (30B Dense, 52L: 39 SWA + 13 Global) | `UD-Q4_K_XL` (`15.7 GB`) | `FP16` / **`64K`** | **`55.1 tok/s`** | **`51.9 ms`** | `156 MiB` fixed SWA ring buffer; `53.9 tok/s` thinking / `53.5 tok/s` `--no-think` via `llm-asm run` |
| **`Muse-Glimmer-1.5-30B`** (30B Dense, mixed `IQ3_S` + `IQ4_XS` + `Q4_K`/`Q5_K`/`Q6_K`) | `UD-IQ4_XS` (`15.7 GB`) | `FP8` / **`128K`** | **`52.2 tok/s`** | **`85.0 ms`** | Native `k_gemv_iq3s` + DP4A `k_gemv_iq4xs_mmvq` + SM89 FP8 KV (`52.1 tok/s` at `64K` FP16) |
| **`Qwen3.8`** (`dim <= 8192`, `Hv=48` WY DeltaNet, `64+1` NextN `--mtp`) | Dense & MoE (`Q4_K`/`Q8_0`) | `FP16`/`FP8` / **`128K`** | Verified | — | 8/8 GPU & SASS parity ([`test_qwen38.py`](00-engine/kernels/sm86/qwen35-moe/tests/test_qwen38.py)); bare-metal VRAM/KV wired |

### Native SM89 FP8 (`E4M3`) KV Cache on RTX 4090 (`Qwen3.5-9B-Q4_K_M`, `64K` Context)

| KV Mode | Bytes/Elem | `pp128` | `pp512` | `tg64` | 4K Prompt + 64 Decode Wall Time |
|---|---:|---:|---:|---:|---:|
| **`--kv-fp8` (SM89 `E4M3`)** | **`1.00 B`** | **`7,816.89 tok/s`** | **`12,470.60 tok/s`** | **`153.15 tok/s`** | **`2.103 s` (-10.05% vs FP16)** |
| `--kv-q8` (`Q8_0`) | `1.125 B` | `7,717.15 tok/s` | `12,240.56 tok/s` | `151.62 tok/s` | `2.101 s` |
| `--kv-fp16` (`FP16`) | `2.00 B` | `7,888.70 tok/s` | `12,533.30 tok/s` | `153.22 tok/s` | `2.338 s` |

<details>
<summary><b>Upstream Reference Baseline (Single RTX 3090, Bare-Metal UEFI &amp; Linux Static ELF)</b></summary>

| Mode | Model | Quant | Context | Prefill | Decode | Notes |
|---|---|---|---:|---:|---:|---|
| **Bare-Metal UEFI** | `Qwen4-35B-A3B` | `UD-IQ4_XS` + PLE | **65,536** (FP16 KV) | `3,093 tok/s` (`pp512`) | **145–153.5 tok/s** | `22,398 / 24,576 MiB` VRAM, zero Linux |
| **Bare-Metal UEFI** | `Qwen3.5-35B-A3B` | `Q4_K_M` (`20.5 GiB`) | **65,536** (FP16 KV) | — | **194–226 tok/s** | Zero Linux / zero `nvidia.ko` |
| **Bare-Metal UEFI** | `Qwen3-0.6B` | `Q8_0` | 4,096 | — | **711.3 tok/s** | Zero Linux / zero `nvidia.ko` |
| **Linux Static ELF** | `Qwen3.5-35B-A3B` | `Q4_K_M` | **65,536** (FP16 KV) | **5,609.5 tok/s** (`pp512`) | **224.55 tok/s** (`tg64`) | `+46.3%` decode / `+9.8%` prefill vs `llama.cpp` |
| **Linux Static ELF** | `Qwen3.5-0.8B` | `Q8_0` | 8,192+ | **28,935.6 tok/s** (`pp512`) | **696.83 tok/s** (`tg64`) | `+66.8%` decode vs `llama.cpp` |

</details>

---

## Boot-to-GPU-to-App Architecture

```mermaid
flowchart LR
    UEFI["UEFI Ring-0 Boot<br/>(loader.asm + BlockIO >4 GiB)"] --> GPU["PCIe BAR0 + AD102/GA102 FWSEC<br/>R610 GSP-RM + GMMU v2 (0xC9C0/0xC7B5)"]
    GPU --> SASS["SM89/SM86 SASS Engine<br/>(bm_qwen35 + FP8 KV + L2 Pol + MTP)"]
    SASS --> HAL["hal/llm_ops.inc + chat_families.inc"]
    HAL --> AGENT["Agent Harness<br/>(/effort + Tool Loop + lib_* + tool_run)"]
    AGENT --> TINYC["Tier 1–3 Tiny C + Structs + RAM-FS<br/>(tiny_c.inc + lib_fs.inc + app_fs.inc)"]
    TINYC --> FB["1280x800 Split-Pane GOP FB<br/>(Chat + nvtop HUD + ~22 Hz App Canvas)"]
    HAL --> NET["Pure-ASM Ethernet / TCP/IPv4 (:8080)<br/>(OpenAI SSE + /health + /apps/* + Web UI)"]
```

<details>
<summary><b>Interactive OS Controls, Slash Commands &amp; Model Tools (Verified in <code>00-engine/baremetal/os/</code>)</b></summary>

#### Keyboard Controls (Active Even During Token Generation)
| Key | Action |
|---|---|
| `TAB` / `Ctrl+W` | Switch focus between Left Chat pane and Right Pane |
| `F1` | Switch Right Pane to live `nvtop` GPU HUD (temp, P-state, PCIe link, VRAM, tok/s sparkline) |
| `F2` | Switch Right Pane to RAM-FS App Launcher (`Up`/`Down` or `j`/`k` + `Enter`, or `1`–`9` to run) |
| `F3` | Switch Right Pane to active C / Web app (preloaded with built-in `sysmon` on boot) |
| `F12` | Save incremental `1280x800` framebuffer BMP screenshot to USB FAT32 (`/SHOTS/`) |
| `Up` / `Down` | Cycle 32-entry prompt history in the Chat input (preserves unsent draft) |
| `Left`/`Right`/`Home`/`End`/`Del`/`Ctrl+A`/`E`/`U`/`K` | Mid-line cursor editing in the Chat input (`PgUp`/`PgDn`/`Home`/`End` scroll chat history when scrolled or idle) |
| `ESC` | Stop active generation or return focus to Left Chat pane |

#### Slash Commands
- `/effort off|low|high|xhigh` · `/think` — Set native Qwen4 reasoning effort (`2048`/`4096`/`8192`-token thinking budget with automatic `</think>` cutoff) with live violet `[THINK]` streaming **while preserving the live KV cache**
- `/temp 0..2` · `/top-k [1..1000]` · `/top-p [0.01..1.0]` · `/repeat-penalty [0.5..2.0]` — Tune live sampling parameters without resetting the KV cache
- `/system [show|clear|<text>|load <file>]` · `/prompt <file>` — Set or load a custom system prompt (persists across `/clear` and `/compact`) or submit a multi-line UTF-8 prompt file from USB FAT32 (`/PROMPTS/` fallback supported)
- `/undo` · `/retry` — Roll back the last turn (replaying the exact saved token prefix for hybrid DeltaNet + KV models) or regenerate the last prompt without `/clear`
- `/image <file|clear>` · `/vision` — Load a binary `.png`/`.bmp`/`.ppm` from USB FAT32 (checks exact path, `/IMAGES/`, and `/SHOTS/`), encode on GPU via the attached `mmproj` shard, attach vision embeddings to the next user turn, or check vision status
- `/export [code] <file>` — Save the last assistant reply (or last Markdown fenced code block with `code`) to `/EXPORTS/<file>` (or explicit `/DIR/FILE`) on USB FAT32
- `/reset` — Factory reset: clears KV cache, chat log, custom system prompt, theme, RAM-FS apps, and Web UI; restores HUD, chat focus, default sampling, `effort=low`, and `tools=on`
- `/clear` — Reset KV cache and clear chat log (keeps custom `/system` prompt)
- `/checkpoint [list|save on|off|save <name>|load <name>|delete <name>]` · `/transcript save <name>` — Save, list, restore, or export compaction checkpoints (`.CHK`) and plain-text transcripts (`.TXT`) on the USB data partition (`/checkpoint save` defaults to `off`)
- `/tools` · `/apps` · `/hud` · `/focus` · `/stats` · `/net` · `/screenshot` · `/help` · `/shell` · `/reboot` · `/shutdown` (every TUI turn also prints `[tok | tok/s | ttft ms | ctx]`)

#### Built-In Agent Tools (`agent_harness.inc`)
- `inspect_os()` — Live theme, GPU telemetry, IP address, active pane/app, and installed apps
- `set_theme({...})` — Instant RAM palette update (`default`, `matrix`, `doom`, `cyberpunk`, `amber`, `solar`, or custom colors)
- `app_write(name, code, lang="c"|"web", open=true)` · `app_patch(name, find, replace, open=true)` · `app_read(name)` · `app_list()` · `app_run(name)` — Atomic Ring-0 C compile, in-place patch & hot-reload (`<os.h>` canvas `464x664`, including `pixel`, `line`, `circle`, `fill_circle`, `fill_tri`, `rgb`, `sin256`/`cos256`/`atan2_256`/`isqrt`/`clamp`, `snprintf`/`strcat`/`memcpy`, `rtc_hms`/`rtc_ymd`, `tool_out`, and `#include "name.h"`) or HTML/JS served at `GET /apps/<name>`
- `lib_list()` · `lib_read(name, api_only=false)` · `lib_write(name, code)` · `lib_patch(name, find, replace)` · `lib_save(name)` · `lib_load(name)` · `lib_unload(name)` · `lib_delete(name)` — Self-authored reusable Tiny-C libraries (16 slots, `8 KiB` each, `lib_selftest()` pre-commit verification gate, persisted in `/LLMASM/*.H` and loaded before apps on boot and `/reset`, discovered without invalidating `bm_prefix` prefix snapshots)
- `tool_run(name, arg="")` — Headlessly execute `int on_tool(char *arg)` of any compiled C app inside its live sandbox and capture `tool_out(char *s)` (up to `4 KiB`) back into `<tool_response>` without changing the right-pane UI
- `app_delete(name)` — Remove an app, the doc of its name and their saved files; the chat command `/delete name` does the same
- `app_rename(name, new_name)` — Rename an app, its doc and their saved files together (`/rename old > new`)
- `app_unload(name)` — Take a saved app and its doc out of RAM and keep the files (`/unload name`); `app_list()` shows what is saved, changed, or on the drive only
- `doc_write(name, text)` · `doc_read(name)` — Markdown notes the model keeps about its work (16 docs of up to `8 KiB`, listed by `app_list()`, saved to the drive as `NAME.MD` with the apps); [details](00-engine/baremetal/README.md#the-models-notes)
- `chat_list()` · `chat_read(name)` · `chat_save(name)` — List saved checkpoints/transcripts in `/CHATS` (with RTC date and preview), read a checkpoint non-destructively into the current chat, or save the current checkpoint; [details](00-engine/baremetal/README.md#saved-checkpoints--transcripts)
- `read_web_ui()` · `patch_web_ui(...)` — Live-edit the `:8080` Ring-0 Web Chat UI in RAM (`64 KiB` buffer)
- `http_get(url)` — Fetch a plain-`http://` page or LAN service (DNS from DHCP, no TLS) and read its status and the first `8 KiB` of the body; [limits](00-engine/baremetal/README.md#the-http_get-tool)

</details>

---

## Quick Start

### 1. Build the Zero-Linux Bare-Metal AI OS (UEFI USB / ISO for RTX 4090 / Ada)

```bash
# Build host dependencies (no gcc, clang, libc, or CUDA toolkit needed)
sudo apt-get install nasm binutils dosfstools mtools xorriso python3

git clone https://github.com/StephenGenusa/llm.asm.git && cd llm.asm

# Qwen4-35B-A3B (primary GGUF + PLE N-gram shard) -> bootable RTX 4090 UEFI USB image (with writable FAT32 data partition):
make -C 00-engine/baremetal usb-img \
  GGUF=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  PLE_GGUF=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  TARGET=nvidia-ad10x \
  DATA_MIB=256 \
  USB_OUT=llm-asm-4090-qwen4.img

# Or bootable UEFI ISO (use TARGET=nvidia-ga10x for Ampere RTX 30xx):
make -C 00-engine/baremetal iso \
  GGUF=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  PLE_GGUF=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  TARGET=nvidia-ad10x \
  ISO_OUT=llm-asm-4090-qwen4.iso

# Single-GGUF models (e.g. Qwen3.5-35B-A3B, Qwen3.8, or Muse-Glimmer-1.5-30B):
make -C 00-engine iso MODEL=/path/to/Qwen3.5-35B-A3B-Q4_K_M.gguf TARGET=nvidia-ad10x OUT=llm-asm-4090-35b.iso

# Multi-model bootable USB (up to 31 models with boot-time 1-9/a-v picker; 2nd shard auto-detects PLE or vision mmproj!):
bash 00-engine/baremetal/qwen35/pack_usb.sh \
  /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf llm-asm-4090-multi.img \
  00-engine/baremetal/build/BOOTX64_QWEN35.EFI 00-engine/baremetal/build/GSP.DAT \
  /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --add /path/to/Qwen3.5-9B-Q4_K_M.gguf /path/to/Qwen3.5-9B-mmproj-F16.gguf "Qwen3.5-9B (Vision)" \
  --add /path/to/medgemma-1.5-4b-it-Q4_K_M.gguf /path/to/medgemma-mmproj-F16.gguf "MedGemma-4B (Vision)" \
  --add /path/to/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf "" "Muse-Glimmer-1.5-30B" \
  --add /path/to/gpt-oss-20b-Q4_K_M.gguf "" "GPT-OSS-20B"

# Or build & flash up to 31 models directly with buildusb-writeusb.sh (comma list or --models-file):
./buildusb-writeusb.sh --models-file models.txt --target ad10x
```

Write the resulting ISO to a USB drive or attach it as a UEFI CD-ROM (`q35`, `OVMF`, VFIO GPU passthrough, system RAM as in the table below, standard VGA/GOP `1280x800` + optional COM1 serial). Supported Intel `e1000`/`e1000e` NICs (`8086:100E`, `10D3`, `100F`, `1004`) and Realtek RTL8168H/RTL8111H (`10EC:8168`, MAC XID `0x541`, [PHY caveat](00-engine/README.md#option-1-build--boot-the-zero-linux-uefi-iso-any-ampere-rtx-30xx--a-series)) expose `:8080` via DHCPv4 with a `192.168.1.250/24` fallback. Protected routes require the boot bearer token; see the [LAN console and API](00-engine/baremetal/README.md#lan-console-and-api).

**System RAM (bare metal and VMs).** The loader copies the whole GGUF, and the PLE shard if there is one, from the boot drive into system RAM before it starts the GPU, and they stay there. The `22 GB` VRAM figure does not include the PLE N-gram table: the engine reads it from system RAM.

| Model | Files held in RAM | Usable system RAM needed |
|---|---|---|
| `Qwen3.5` / `Qwen3.8` single GGUF (e.g. `35B-A3B` `Q4_K_M`, 20.5 GiB) | the GGUF, in one contiguous block | GGUF size + about 0.5 GiB (a 32 GB machine is fine for `35B-A3B`) |
| `Muse-Glimmer-1.5-30B` (`UD-Q4_K_XL` / `UD-IQ4_XS`, 15.7 GiB) | the GGUF, in one contiguous block | about 16.5 GiB (fits comfortably on a 24–32 GB machine; up to `128K` context in 24 GB VRAM) |
| `Qwen4-35B-A3B` `UD-IQ4_XS` + PLE | 19.1 GiB GGUF (one contiguous block) + 10.7 GiB PLE shard | about 30.4 GiB (31,100 MiB): a 32 GB machine fits if its firmware leaves that much free; 48 GB is the safe choice |

The PLE shard does not need one free block: when none is big enough, the loader takes it in pieces and maps them as one range. If the RAM is not there, the loader stops within seconds, before the long model read, and prints how much it needs and how much it found. (Checked in QEMU/OVMF: Qwen4 boots with 31,100 MiB of guest RAM, with the PLE shard in 9 pieces, and stops with the message at 31,000 MiB.)

### 2. Build Static Linux RTX 4090 GPU Binaries (Zero `libc`, Zero `libcuda.so`)

```bash
cd 00-engine
make TARGET=nvidia-ad10x linux         # Builds RTX 4090 SM89 binaries (incl. --kv-fp8, adaptive MTP, L2 policies)
make TARGET=nvidia-ad10x verify-sass   # Audits all 304 SM89 kernels (84,794 slots, 0 errors)
make verify-static                     # Verifies 0 dynamic libs, 0 libc, non-executable RW stack
make test-cpu                          # Runs HTTP server, CLI, and scheduler CPU test suites

# Run Qwen4-35B-A3B with default adaptive K=1 MTP, custom system prompt, and per-turn stats:
./bin/qwen35 -m /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple-gguf /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --gpu 0 \
  --system "Be concise." --stats --chat

# Run single-shot from files (-f / --prompt-file, --system-file) up to 128K context with SM89 FP8 KV:
./bin/qwen35 -m /path/to/Qwen3.5-9B-Q4_K_M.gguf --gpu 0 --kv-fp8 --max-seq 131072 \
  --system-file system.txt -f prompt.txt --stats

# Run Muse-Glimmer-1.5-30B (UD-Q4_K_XL or UD-IQ4_XS with IQ3_S) via unified llm-asm CLI up to 128K context:
./bin/llm-asm chat /path/to/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf -- --kv-fp16 --max-seq 65536 --no-think --stats

# Run multimodal Vision (PNG/BMP/PPM) on Qwen3.5/3.6/4 (qwen3vl_merger) or Gemma 3 / MedGemma (SigLIP):
./bin/qwen35 -m /path/to/Qwen3.5-9B-Q4_K_M.gguf --mmproj /path/to/mmproj-F16.gguf \
  --image photo.png --gpu 0 --stats -p "Describe this image."
./bin/qwen35 -m /path/to/medgemma-1.5-4b-it-Q4_K_M.gguf --mmproj /path/to/mmproj-F16.gguf \
  --gpu 0 --chat   # then use /image <path>, /image clear, and /vision interactively

# Run GPT-OSS-20B (Q5_0 + MXFP4 + YaRN + Harmony) or Llama / Mistral3 / Phi-4 directly on GPU:
./bin/qwen35 -m /path/to/gpt-oss-20b-Q4_K_M.gguf --gpu 0 --kv-fp16 --max-seq 131072 --stats -p "Explain YaRN RoPE."

# Or serve via OpenAI-compatible HTTP/1.1 + SSE API (with tools/tool_calls & response_format json_object):
./bin/llm-asm serve /path/to/model.gguf -- --port 8080
```

Opt-in multi-request serving builds are also available in `00-engine/kernels/sm86/qwen35-moe/`: `make serving-wide` (16-slot wide batch) and `make serving-slot-mtp` (2-slot K=1 MTP).

For **AMD Radeon AI PRO R9700** (RDNA 4, `gfx1201`), run `make -C kernels/gfx1201` from `00-engine/`. The standalone `asm-llm-rdna4` engine runs dense Qwen3 GGUF models on one GPU via Linux KFD. See the [R9700 guide](00-engine/kernels/gfx1201/README.md) for GPU selection, inference commands and verification.

### 3. Build Core Pure-ASM CPU, Bare-Metal CPU OS & Trainer Phases (`01`–`03`)

```bash
make all               # Builds Phase 1 (asm-llm, test_math), Phase 2 (asm-llm-os.elf), Phase 3 (asm-gpt-train)
```

---

## What Else Is in This Repo

Beyond the flagship bare-metal GPU OS, `llm.asm` spans seven zero-bloat low-level AI systems across bare metal, Ring `-1` hypervisors, Linux `6.12` eBPF, and pure x86-64 assembly:

| Module | What It Is | Stack & Size | Verified Highlights |
|---|---|---:|---|
| [`00-engine/`](00-engine/) | **Bare-Metal GPU OS & Static GPU Engines** | Pure x86-64 NASM + SM86/SM89 SASS (`BOOTX64_QWEN35.EFI` / `BOOTX64.EFI`) | Flagship UEFI AI OS (`Qwen4-35B-A3B` & `Qwen3.5-35B-A3B`), static Linux `/dev/nvidia*` engines, `llm-asm` CLI, epoll HTTP/SSE server, paged/radix scheduler, [`sass-toolchain`](00-engine/tools/sass-toolchain/), and Ada [`SM89` unified target](00-engine/PORTING_SM89.md) |
| [`01-qwen3-inference/`](01-qwen3-inference/) | **Qwen3-0.6B Linux CPU Engine** | **33.2 KB** (`33,248 B`) pure x86-64 NASM | `126.8 tok/s` peak on EPYC 7642 (`40T`), **`+18%..+36%` vs `llama.cpp` CPU**, `64/64` PyTorch greedy parity, supports `.asmbin` v1/v2 (`Q8_0`) & v4 (`Q4_0`/`Q4_K`), optional `AVX1=1` / `SSE2=1` fallbacks |
| [`02-baremetal-os/`](02-baremetal-os/) | **Bootable SMP CPU Bare-Metal OS** | **50 KB** (`50,668 B`) pure x86-64 NASM | `74–94 ms` cold boot, `134.9 tok/s` KVM (`16` vCPUs), Proxmox `0 GB` disk (`55.4 tok/s`), built-in [`usb2ps2.asm`](shared/usb/usb2ps2.asm) xHCI USB driver, `SSE2=1` / `AVX1=1` / `CHAT_SESSIONS=1..4` builds, `os-qwen35` for Qwen3.5-2B |
| [`03-minigpt-train/`](03-minigpt-train/) | **From-Scratch Mini-GPT Trainer + TUI** | **33.9 KB** (`33,872 B`) pure x86-64 NASM | `27,662 tok/s` training (`24T` EPYC 7642), `1.0000000000` gradient cosine across all 21 tensors vs PyTorch CPU, live `80x24` UTF-8 Braille TUI |
| [`04-ring1-kernel-surgeon/`](04-ring1-kernel-surgeon/) | **Ring `-1` AMD SVM Kernel Surgeon** | **75.4 KB** (`75,424 B`) NASM + freestanding zero-libc C | Type-1 hypervisor running `MiniCPM5-2B` across 24 NPT-isolated LAPIC cores to live-patch Linux Ring-0 `#PF`/`#DE`/`#UD` faults (`97.54%` pass@1, `0%` dangerous) |
| [`05-ebpf-jev/`](05-ebpf-jev/) | **Linux `6.12` eBPF LSM Recurrent Guard** | **21.3 KB** (`21,280 B`) INT8 RNN in eBPF C | `5.65 µs` median hook latency, `0` floats, `21,457` verified insns, `500/500` `0-LSB` parity, `h[32]` across `fork`/`exec`, atomic weight hot-swap |
| [`06-zero-app-os/`](06-zero-app-os/) | **Zero-App Ephemeral CPU OS** | **116 KB** (`119,256 B`, `19,363` lines NASM) | `0` preinstalled apps, `0` C, `0 GB` disk: `MiniCPM5-2B` generates x86-64 games (`uasm.asm`) into a Ring-3 `W^X/NX` sandbox + Ring-0 `#PF`/`#UD` self-healing ([ISO & weights](https://huggingface.co/alesha-pro/I-Deleted-Linux-ZeroApp-2B)) |
| [`shared/`](shared/) | **Shared x86-64 Assembly Core** | `12,323` lines across 14 NASM files | Reusable `math.asm`, `matmul.asm`, `matmul_sse2.asm`, `transformer.asm`, `tokenizer.asm`, `pretok.asm`, `threads.asm`, `usb2ps2.asm`, `ctxshift.asm`, and `syscalls.asm` |
| [`scripts/`](scripts/) & [`tests/`](tests/) | **Tooling, Exporters & QA Harnesses** | Python + Shell + C++ reference | `.asmbin` exporters, ISO/UEFI image builders, ISA profile checks (`check_isa.py`), differential parity & benchmark suites |

<details>
<summary><b>CPU Benchmarks, Bare-Metal CPU OS Screenshots, Braille TUI &amp; Build Quick Reference</b></summary>

#### `Qwen3-0.6B Q8_0` CPU Decode (AMD EPYC 7642, CPU-only, `.asmbin` v2 `613.66 MiB`, `pp34 / tg64`, 3-run avg)
| Threads | `llm.asm` (`FAST_Q8=0`) | `llama.cpp` (`Q8_0`) | **`llm.asm` (`FAST_Q8=1`)** | **vs `llama.cpp`** | **Bare-Metal OS KVM** |
|---:|---:|---:|---:|---:|---:|
| **1** | 7.18 tok/s | 16.63 tok/s | **20.70 tok/s** | **1.24x (+24.5%)** | **23.67 tok/s** |
| **4** | 28.12 tok/s | 51.08 tok/s | **69.24 tok/s** | **1.36x (+35.6%)** | **78.89 tok/s** |
| **8** | 53.09 tok/s | 80.79 tok/s | **103.64 tok/s** | **1.28x (+28.3%)** | **118.08 tok/s** |
| **16** | 77.50 tok/s | 103.03 tok/s | **121.86 tok/s** | **1.18x (+18.3%)** | **134.94 tok/s** |
| **40** | 98.50 tok/s | 105.08 tok/s | **125.86 tok/s** *(peak 126.81)* | **1.20x (+19.8%)** | — |

#### Phase 2 Bare-Metal CPU OS Captures
<table>
<tr>
<td align="center" width="50%">
<img src="assets/baremetal-vga.png" alt="Bare-Metal Qwen3-0.6B OS VGA Console" width="480" />
<br />
<sub><b>Phase 2:</b> QEMU KVM · AMD EPYC 7642 (16 vCPUs)</sub>
</td>
<td align="center" width="50%">
<img src="assets/proxmox-vm250-vga.png" alt="Proxmox VE VM 0 GB Disk Intel Xeon VGA Console" width="480" />
<br />
<sub><b>Phase 2:</b> Proxmox VE · Intel Xeon E5-2670 v3 (0 GB Disk)</sub>
</td>
</tr>
</table>

#### Phase 3 Live `80x24` UTF-8 Braille TUI (`build/asm-gpt-train`, Pure Assembly)
```text
╭──────────────────────────────────────────────────────────────────────────────╮
│ asm-gpt-train │ 100% Pure x86-64 Assembly (Zero libc, AVX2+FMA)              │
│ L=6 D=192 H=6 FF=512 V=65 │ params=2681664 │ B=16 T=128 │ threads=20         │
├──────────────────────────────────────────────────────────────────────────────┤
│ Loss Curve (0..400)    ⣿⣿⣿ train   ◆ val    best_val=1.8399                  │
│ 4.34 ┤◆   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │⡇                                                                      │
│ 3.61 ┤⢱   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │ ⢱                                                                     │
│ 2.87 ┤· ⠣⣀·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │    ⠑⠢⠤⣀◆                                                              │
│ 2.14 ┤·   ·   ·⠉⠉⠑⠒⠒⠢⠤⠤◆⠤⣀⣀⣀⡀⣀⣀◆  ·   · ◆ ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │                      ⠈  ⠉⠉⠉⠊⠉⠊⠒⠊⠒⠊⠒⠔⠒⠢⠤⠤⠔⠢◆⠤⠤⠤⢄⣀⣀⢄◆⣀⣀⣀⣀⡀⣀⣀⢀◆⡀ ⡀⢀   ⣀◆ │
│ 1.40 ┤·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ⠈  ⠁⠁⠈⠉⠈⠁⠉⠉⠉·⠈ │
│      └step 0 ───────────────────────── 200 ────────────────────────── 400    │
├──────────────────────────────────────────────────────────────────────────────┤
│ Step 400/400 [████████████████████████████] 100% │ elapsed 35.2s             │
│ loss=1.6604  val=1.8399  best=1.8399  gnorm=0.53  lr=0.000200  25470 tok/s   │
╰──────────────────────────────────────────────────────────────────────────────╯
```

#### Quick Per-Phase Commands
- **01 · Qwen3 CPU Inference:** `python3 scripts/export_weights.py --model-dir models/qwen3-0.6b-bf16 --out models/qwen3-0.6b-q8_0.asmbin --scale-dtype fp16 && ./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin --chat -t 16` → [01-qwen3-inference/README.md](01-qwen3-inference/README.md)
- **02 · Bare-Metal CPU OS:** `make os-run MODEL=models/qwen3-0.6b-q8_0.asmbin SMP=16` (`make os-iso` for hybrid BIOS+UEFI USB ISO; `make os-qwen35` for Qwen3.5-2B; `make BUILD=build-sse2 SSE2=1 os` for SSE2 baseline) → [02-baremetal-os/README.md](02-baremetal-os/README.md)
- **03 · Mini-GPT Trainer:** `./build/asm-gpt-train --data data/tinyshakespeare.txt --steps 400 --seq 128 -t 16 --save checkpoints/shakespeare.ckpt` → [03-minigpt-train/README.md](03-minigpt-train/README.md)
- **04 · Ring `-1` Kernel Surgeon:** `cd 04-ring1-kernel-surgeon && make hv && python3 verifier/kvm_verifier.py --selftest` → [04-ring1-kernel-surgeon/README.md](04-ring1-kernel-surgeon/README.md)
- **05 · Linux `6.12` eBPF LSM:** `cd 05-ebpf-jev && bash testbed/build.sh && testbed/run_vm.sh verify` → [05-ebpf-jev/README.md](05-ebpf-jev/README.md)
- **06 · Zero-App Ephemeral OS:** `cd 06-zero-app-os && make && make iso` → [06-zero-app-os/README.md](06-zero-app-os/README.md)

</details>

---

## Contributing

We keep `main` strictly focused on zero-bloat x86-64 assembly, hand-assembled GPU SASS, bare-metal OSes, hypervisors, and in-kernel ML with hard numerical verification. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) before opening a PR, or start with the [GPU porting guide](00-engine/PORTING_GPU.md) and [NVIDIA Ada (`sm89`) port notes](00-engine/PORTING_SM89.md).

**License:** [MIT + NO CLAUDE (`MITNC-1.0`)](LICENSE). Third-party contributions merged before the license change remain available under the original MIT License, see [`NOTICE`](NOTICE).
