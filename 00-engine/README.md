<div align="center">

# `llm.asm`

### Zero-Linux, Zero-CUDA, Zero-C, Zero-`libc` Bare-Metal GPU LLM Inference Engine & Bootable OS

**Pure x86-64 NASM + Hand-Assembled GPU Machine Code (`SM89`/`SM86` SASS), Tuned for RTX 4090**  
Built strictly with `nasm` + `ld -static -nostdlib` — no C/C++, no `libc`, no `libcuda.so`, no `nvcc`/`ptxas`, and in bare-metal mode **no Linux kernel and no `nvidia.ko`**.

![llm.asm running Qwen3.5-35B-A3B bare-metal on RTX 3090 with live nvtop GPU HUD](../assets/llm-asm-baremetal-35b.png)

*Live `1280x800` UEFI GOP framebuffer capture of `llm.asm` booting `Qwen3.5-35B-A3B` (`Q4_K_M`, 20.5 GiB, 64K FP16 KV context) straight from UEFI on an RTX 3090 at **194–226 tok/s** with live hardware temperature (`64 °C`), `P0` state, PCIe Gen3 x16 link, GPU compute sparkline, and GDDR6X memory telemetry — zero operating system underneath.*

</div>

---

## Why `llm.asm`?

Modern LLM inference stacks pull in gigabytes of Python, PyTorch, CUDA runtime, `libc`, and an entire Linux kernel just to stream tokens off a GPU. `llm.asm` strips the stack down to the bare silicon:

- **Zero-Linux Bootable UEFI OS (`BOOTX64_QWEN35.EFI` / `BOOTX64.EFI`):** Cold-boots an NVIDIA **RTX 4090 (`AD102`)** or Ampere GPU straight from UEFI (`ExitBootServices` → private GDT/IDT/CR3 → VBIOS `FWSEC-FRTS` → SEC2 `BooterLoad` → R610 GSP-RM → GMMU v2 → Ada `0xC9C0` / Ampere `0xC7C0` Compute + `0xC7B5` DMA channels), streams `>4 GiB` GGUF + PLE weights via `EFI_BLOCK_IO_PROTOCOL`, launches a split-pane `1280x800` TUI + live `nvtop`-style GPU HUD + Tier 1–3 Tiny-C LLM-programmable sandbox (`struct`, `#include "name.h"` libraries, `on_tool`/`tool_run`), and serves a **pure-NASM bare-metal LAN OpenAI HTTP/1.1 SSE API + embedded dark-mode Web Chat UI** over Intel `e1000` / Realtek `RTL8168H` (ARP, IPv4, ICMP, UDP/DHCPv4, TCPv4, HTTP/SSE on port `8080`).
- **Tuned for RTX 4090 (`SM89`, 128 SMs, 72 MiB L2):** Every GEMM, GEMV, IMMA/HMMA Tensor Core tile, DP4A quantized dot-product (incl. `Q5_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`MXFP4` and dense `IQ3_S`), prefill-scoped 72 MiB L2 cache policy (`-DSASS_SM89_L2POL`), native SM89 FP8 (`E4M3`) KV cache (`--kv-fp8`, `-DSASS_SM89_FP8`), batched `k_resident_hc_q8`, greedy + sampled adaptive K=1 MTP, Gated DeltaNet recurrence (including `Hv=48` 2D-grid WY prefill and `dim <= 8192` for Qwen3.8), general `hdim=64/128/256` GQA/SWA attention with NORM/NEOX/NoPE/linear/YaRN RoPE, attention sinks, logit softcap, `GeGLU`, clamped `SwiGLU` (`swiglu_oai`), and MoE router kernel is hand-assembled directly to 128-bit SASS machine code (`298` kernels / `83,966` instruction slots, **`0` errors** in `sass.py verify --arch SM89`). Supported across **19 GGUF architectures** (Qwen3.5/3.8/4, Muse-Glimmer, Llama, Mistral3, Qwen2/3/3-MoE, SmolLM3, OLMo 2, Granite/MoE, Cohere2, Phi-3/4, Gemma 2/3, GLM-4/MoE, GPT-OSS) with native SentencePiece (`LLAMA_VOCAB_TYPE_SPM`) + BPE tokenizers.
- **Also Runs Directly on Linux (Zero `libcuda.so`, Zero `libc`):** Single static binaries talking straight to `/dev/nvidia*` NVRM ioctls with an OpenAI-compatible `epoll` HTTP/1.1 + SSE server and unified `llm-asm` CLI.
- **Modular Hardware Target Architecture:** Clean separation between `baremetal/hal/gpu_ops.inc`, `baremetal/drivers/<vendor_arch>/`, `kernels/<isa>/`, and `targets/<target>.mk` so new GPUs (RTX 4090 SM89, RTX 5090 SM120, AMD RDNA3, Intel Arc) plug in without touching the boot loader, GGUF engine, or TUI/HUD.

---

## Verified Benchmarks (RTX 4090 24 GB & RTX 3090 Baseline)

| GPU / Mode | Model | Quant | Context | Prefill | Decode | Stack |
|---|---|---|---:|---:|---:|---|
| **RTX 4090 Linux Static (`SM89`)** | `Qwen4-35B-A3B` (`UD-IQ4_XS` + PLE) | Adaptive K=1 MTP | **65,536** (FP16 KV) | **2,456 tok/s** (`pp128`) | **252–258 tok/s** (`T=0`) · **241 tok/s** (`T=0.6`) | Pure NASM + SM89 SASS (`256/256` exact parity) |
| **RTX 4090 Linux Static (`SM89`)** | `Qwen3.5-9B` | `Q4_K_M` (`--kv-fp8`) | **65,536** (FP8 `E4M3` KV) | **12,471 tok/s** (`pp512`) | **153.15 tok/s** (`tg64`) | Native SM89 `F2FP.E4M3` (`50%` less KV VRAM, `-10.1%` 4K wall time) |
| **RTX 4090 Linux Static (`SM89`)** | `Muse-Glimmer-1.5-30B` (30B Dense, 39 SWA + 13 Global) | `UD-Q4_K_XL` / `UD-IQ4_XS` (`15.7 GB`) | **65,536** (FP16) · **131,072** (FP8) | — | **55.1 tok/s** (`Q4_K_XL`) · **52.2 tok/s** (`UD-IQ4_XS`) | `k_gemv_iq3s` + DP4A `IQ4_XS` + SWA ring buffer + `inkling2` (`51.9–85.0 ms` TTFT) |
| **RTX 4090 Linux Static (`SM89`)** | `GPT-OSS-20B` (32-MoE top-4, SWA=128, sinks, YaRN) | `Q4_K_M` (`Q5_0`+`MXFP4`, `11.6 GB`) | **131,072** (FP16 KV) | — | **67.6 tok/s** (`143.0 ms` TTFT) | Native `Q5_0` + `MXFP4` SASS + `swiglu_oai` + Harmony framing |
| **RTX 4090 Linux Static (`SM89`)** | `Mistral-Small-3.2-24B` · `Phi-4-14B` · `MedGemma-1.5-4B` | `Q4_K_M` | **16K–128K** (FP16 KV) | — | **62.3** · **95.8** · **226.9 tok/s** | General Tier 1/2 engine + SentencePiece (`vocab=262,208` Gemma3 SPM) |
| **RTX 3090 Bare-Metal UEFI** | `Qwen3.5-35B-A3B` (256-MoE + DeltaNet) | `Q4_K_M` (20.5 GiB) | **65,536** (FP16 KV) | — | **194–226 tok/s** | **0% Linux, 0% `nvidia.ko`, 0% CUDA, 0% C** |
| **RTX 3090 Bare-Metal UEFI** | `Qwen3-0.6B` (Dense) | `Q8_0` | 4,096 | — | **711.3 tok/s** | **0% Linux, 0% `nvidia.ko`, 0% CUDA, 0% C** |
| **RTX 3090 Linux Static** | `Qwen3.5-35B-A3B` (256-MoE + DeltaNet) | `Q4_K_M` | **65,536** (FP16 KV) | **5,610 tok/s** (`pp512`) | **224.55 tok/s** (`tg64`) | Pure NASM + `/dev/nvidia*` (8/8 wins vs `llama.cpp` CUDA) |

---

## Quickstart

### Prerequisites (Build Host)

```sh
# Ubuntu / Debian build dependencies (no gcc/clang/cuda needed to build binaries!)
sudo apt-get install nasm binutils dosfstools mtools xorriso python3
```

### Option 1: Build & Boot the Zero-Linux UEFI Image (RTX 4090 / Ada or RTX 30xx / Ampere)

```sh
cd 00-engine

# Build a bootable RTX 4090 UEFI USB image (with writable FAT32 data partition for /LLMASM & /CHATS):
make -C baremetal usb-img \
  GGUF=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  PLE_GGUF=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  TARGET=nvidia-ad10x DATA_MIB=256 USB_OUT=llm-asm-4090-qwen4.img

# Or build a single-GGUF UEFI bootable ISO (supports >4 GiB GGUF via BlockIO; use TARGET=nvidia-ga10x for Ampere):
make iso MODEL=/path/to/Qwen3.5-35B-A3B-Q4_K_M.gguf TARGET=nvidia-ad10x OUT=llm-asm-4090-35b.iso

# Flash to USB or attach as UEFI CD-ROM in Proxmox / QEMU (OVMF + VFIO GPU passthrough):
#   - Machine: q35, BIOS: OVMF (UEFI), RAM: GGUF size + PLE shard size + ~0.5 GiB (32 GiB is fine for Qwen3.5-35B-A3B;
#     Qwen4-35B-A3B + PLE needs ~30.4 GiB usable, see "System RAM" in the top-level README)
#   - Display: standard VGA/GOP (1280x800) + optional COM1 serial console
#   - Context length auto-scales (64K -> 32K -> 16K -> 8K -> 4K) to your GPU's real free VRAM (auto-preferring FP8 KV on AD10x when tight)!
```

In-OS commands inside the `llm.asm` TUI (works simultaneously via PS/2 keyboard / noVNC and COM1 serial):  
`/clear` (reset KV + DeltaNet) · `/think` (toggle thinking mode) · `/stats` · `/net` (NIC/IP/packet stats) · `/help` · `/shell` · `/reboot` · `/shutdown`

With a supported NIC, `llm.asm` runs DHCPv4 (falling back to `192.168.1.250/24`) and exposes port `8080` directly from Ring 0. Intel `e1000`/`e1000e` (`8086:100E`, `10D3`, `100F`, `1004`) are supported. The Realtek PCIe driver targets only `10EC:8168` with MAC XID `0x541` (RTL8168H/RTL8111H); other revisions and USB RTL8156 are not supported by it.
- `GET /` — embedded Web Chat UI
- `GET /health` — liveness check
- `GET /v1/models` and `POST /v1/chat/completions` (JSON or SSE) — protected by the boot bearer token

The listener uses plaintext HTTP. See the [LAN console and API](baremetal/README.md#lan-console-and-api) for authentication and CORS settings.

The Realtek driver reuses platform PHY tuning; it does not load `rtl8168h-2.fw`. Cold-boot link and DHCP on RTL8168H need validation on the target hardware. `make -C baremetal test-net` checks the driver and NIC HAL on Linux/x86-64 using RAM-backed registers and rings, not a real PHY.

### Option 2: Build & Run Static Linux Binaries (Zero `libc`, Zero `libcuda.so`)

```sh
cd 00-engine
make TARGET=nvidia-ad10x linux         # Builds RTX 4090 SM89 static binaries (incl. --kv-fp8, adaptive MTP, L2 policies)
make TARGET=nvidia-ad10x verify-sass   # Audits all 298 SM89 kernels (83,966 slots, 0 errors)
make verify-static                     # Proves 0 dynamic libraries / 0 libc / non-executable RW stack
make test-cpu                          # Runs HTTP server, CLI, and scheduler CPU test suites

# Inspect any GGUF & plan VRAM budget (CPU-only):
./bin/llm-asm inspect /path/to/model.gguf
./bin/llm-asm vram-plan /path/to/model.gguf --context 65536 --cards 24

# Launch OpenAI-compatible HTTP/1.1 + SSE server directly on GPU:
./bin/llm-asm serve /path/to/Qwen3.5-35B-A3B-Q4_K_M.gguf -- --port 8080

# Query with standard curl or OpenAI SDK:
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen35","messages":[{"role":"user","content":"Hello from Ring 0!"}],"max_tokens":64,"stream":true}'
```

---

## Repository Architecture

```text
00-engine/
├── Makefile                    # Unified build: make, make iso MODEL=... TARGET=..., make test-cpu
├── PORTING_GPU.md              # 1-page contributor guide for adding RTX 4090 / 5090 / AMD / Intel Arc
├── targets/                    # Plug-and-play hardware target manifests
│   ├── nvidia-ga10x.mk         # Production: NVIDIA Ampere SM86 (RTX 3060–3090 Ti, A40, A4000–A6000)
│   ├── nvidia-ad10x.mk         # Production (RTX 4090): NVIDIA Ada Lovelace SM89 (-DSASS_SM89_L2POL -DSASS_SM89_FP8)
│   ├── nvidia-gv100.mk         # Verified Linux-static: NVIDIA Volta SM70 (Tesla V100)
│   ├── nvidia-gm107.mk         # Verified Linux-static: NVIDIA Maxwell SM50 (Quadro K2200, GTX 750 Ti / 750)
│   ├── nvidia-gk210.mk         # In progress: NVIDIA Kepler SM37 (Tesla K80); kernel pack only (kernels/sm37/)
│   └── template.mk             # Blank manifest template for Blackwell / AMD RDNA3 / Intel Arc
├── baremetal/                  # Zero-Linux UEFI Bootable Inference OS (llm.asm)
│   ├── hal/
│   │   ├── gpu_ops.inc         # Stable 8-function bare-metal GPU driver HAL contract
│   │   └── net_ops.inc         # Stable PIC-safe bare-metal NIC driver HAL contract
│   ├── drivers/
│   │   ├── nvidia_ga10x/       # Ampere GA10x driver (PCI SKU table, FWSEC, R610 GSP, GMMU v2, C7C0/C7B5)
│   │   ├── net_e1000/          # Intel e1000/e1000e bare-metal polling NIC driver (64-bit DMA rings)
│   │   ├── net_rtl8168h/       # Realtek RTL8168H/RTL8111H polling NIC driver
│   │   └── template/           # Ready-to-fill contributor skeleton for new GPU families
│   ├── net/                    # Pure NASM TCP/IPv4 + OpenAI HTTP/1.1 SSE + Embedded Web Chat stack
│   │   ├── eth_arp.inc         # Ethernet II, ARP responder/cache, calibrated RDTSC clock & poller
│   │   ├── ipv4_icmp.inc       # IPv4 validation, RFC 1071 checksums, ICMP Echo responder (ping)
│   │   ├── udp_dhcp.inc        # UDP + DHCPv4 client (DISCOVER/OFFER/REQUEST/ACK + static fallback)
│   │   ├── tcp.inc             # 8-slot TCPv4 server (:8080), 24K RX reassembly, 16K sliding-window TX
│   │   ├── http_openai.inc     # HTTP/1.1, CORS, /health, /v1/models, /v1/chat/completions (SSE & JSON)
│   │   └── web_ui.inc          # Self-contained dark-mode llm.asm Web Chat UI served from Ring 0
│   ├── ui/tui_hud.inc          # 1280x800 split-pane TUI + live nvtop GPU HUD (vendor-agnostic)
│   ├── qwen35/                 # Bare-metal Qwen3.5 host, auto-VRAM context sizer & >4GB ISO packer
│   ├── boot-legacy/            # Legacy Linux PID-1 boot-iso & early boot-studio UI prototype
│   └── tests/                  # Offline Clang/R610 layout oracle + native NASM self-tests
├── kernels/                    # GPU ISA Kernel Packs (organized by target ISA)
│   └── sm86/                   # NVIDIA Ampere SM86 hand-assembled SASS backends
│       ├── dense/              # Dense Qwen3 (0.6B–32B) engine (`bin/asm-llm-gpu`, ~313 KB)
│       ├── qwen35-moe/         # Multi-arch GPU engine (`bin/qwen35`: Qwen3.5/3.8/4, Muse-Glimmer, Tier 1/2 LLMs, SPM, Q5_0/MXFP4)
│       ├── multi-arch/         # Llama 3 / Qwen2.5 / Qwen3 / Qwen3-30B-A3B (`bin/multi-arch`, ~309 KB)
│       ├── ops_pack.asm        # The op runtime's sm86 kernel pack (op x weight type -> kernel + arguments; ops_qwen35*.inc: Qwen3.5)
│       └── quant-lab/          # Q2_K/Q3_K/Q5_K/IQ4_NL/IQ4_XS microkernels & roofline lab
├── runtime/                    # Vendor-agnostic host runtime (pure NASM, 0 libc)
│   ├── cli/                    # Unified `llm-asm` CLI (`bin/llm-asm`, ~54 KB)
│   ├── http-server/            # Zero-libc epoll OpenAI HTTP/1.1 + SSE server (`bin/asm-llm-server`, ~49 KB)
│   ├── ops/                    # Op runtime: graph programs (Qwen3, Qwen2.5, Qwen3.5), kernel-pack rows, QMD encoder (`bin/asm-llm-ops`)
│   └── scheduler/              # Paged KV-cache, Radix Prefix-Cache, Continuous Batching, Speculative Decoding
├── tools/
│   └── sass-toolchain/         # Standalone SM86/SM89 SASS assembler, disassembler & scoreboard verifier
└── tests/                      # End-to-end integration tests
```

---

## Hardware Support Matrix & Contributing New GPUs

| Target (`TARGET=`) | GPU Family | ISA | Bare-Metal OS | Linux Static | Status |
|---|---|---|---|---|---|
| `nvidia-ga10x` | **RTX 3090 / 3090 Ti / 3080 Ti / 3080 / 3070 Ti / 3070 / 3060 Ti / 3060 / A40 / A4000–A6000** | `sm86` | Verified (RTX 3090) | Verified (RTX 3090) | **Production** |
| `nvidia-ad10x` | **RTX 4090 (`AD102`)** | `sm89` | Verified (RTX 4090, adaptive MTP + FP8 KV + L2 policies) | Verified (RTX 4090, `258 tok/s` Qwen4 + `--kv-fp8`) | **Production (RTX 4090)** |
| `nvidia-gv100` | **Tesla V100 / Titan V** | `sm70` | - | Verified (Tesla V100-SXM2, [`kernels/sm70/dense/`](kernels/sm70/dense/README.md)) | **Bare-metal Help Wanted** |
| `nvidia-gm107` | **Quadro K2200 / GTX 750 Ti / 750** | `sm50` | - | Verified (Quadro K2200, [`kernels/sm50/dense/`](kernels/sm50/dense/README.md)) | **Bare-metal Help Wanted** |
| `nvidia-gk210` | **Tesla K80** | `sm37` | — | — (kernel pack and host programs build; no driver path yet) | **In progress** ([`kernels/sm37/`](kernels/sm37/README.md)) |
| `nvidia-gb20x` | **RTX 5090 / 5090 Laptop / 5080** | `sm120` | Verified (RTX 5090: Qwen3.5-35B-A3B serving, [M5](PORTING_SM120.md)) | Verified (RTX 5090: `asm-llm-gpu`, `qwen35`; RTX 5090 Laptop: `qwen35` with Qwen3.5 and Qwen4) | **Verified on RTX 5090 and 5090 Laptop** ([`PORTING_SM120.md`](PORTING_SM120.md)); bare-metal on the Laptop GPU and the RTX 5080 untested |
| `amd-rdna3` | **RX 7900 XTX / XT (`gfx1100`)** | `rdna3` | — | Verified (RX 7900 XTX: dense Qwen3 and Qwen4-35B-A3B, [`kernels/gfx1100/`](kernels/gfx1100/README.md)) | **Bare-metal Help Wanted** |
| `intel-xe` | **Intel Arc (`Xe-HPG`)** | `xe` | — | — | **Help Wanted** |

For **AMD Radeon RX 6600** (`gfx1032`, RDNA 2) and **AMD Radeon AI PRO R9700** (`gfx1201`, RDNA 4) on Linux, build the standalone [`gfx1032`](kernels/gfx1032/README.md) (`make -C kernels/gfx1032`) or [`gfx1201`](kernels/gfx1201/README.md) (`make -C kernels/gfx1201`) engines from this directory. Both run through Linux KFD.

Want to boot `llm.asm` on your RTX 4090, AMD RDNA3, or Intel Arc?  
Read **[`PORTING_GPU.md`](PORTING_GPU.md)** — adding a new GPU family only requires implementing 1 target manifest, 8 HAL functions in `baremetal/drivers/<vendor_arch>/`, and an ISA kernel pack under `kernels/<isa>/`. The entire UEFI boot loader, >4 GiB BlockIO GGUF streamer, auto-VRAM context sizer, and `1280x800` TUI + `nvtop` HUD work out of the box.
