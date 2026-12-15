# Logit comparison tools

Small scripts that drive the Linux engine (`00-engine/kernels/sm86/qwen35-moe/build/qwen35`,
or any binary with the same CLI) and compare last-position logits (`--dump-logits`) between
configurations. They were written to chase two engine bugs on an RTX 4090:

- **Prefill nondeterminism:** a prefill chunk of more than 128 rows gives run-to-run different
  logits (Qwen4 even below that). The bare-metal engine works around it with 128-token steps
  (`BM_PREFILL_STEP` in `00-engine/baremetal/qwen35/bm_qwen35_main.asm`).
- **Qwen4 accuracy:** about 0.98 cosine vs llama.cpp, against 0.999 for Qwen3.5-9B.

All take the engine binary and model first and run on GPU 0.

| Script | Compares |
|---|---|
| `prefill_vs_decode.py EXE MODEL [args] -- TEXT` | default batched prefill vs token-by-token (`--prefill-chunk 1`) |
| `chunk_sweep.py EXE MODEL N CHUNKS [args]` | several `--prefill-chunk` sizes vs chunk 1 (or `REF=<chunk>`) on the first N ids |
| `repeat.py EXE MODEL N CHUNK K [args]` | K runs of one configuration vs the first (determinism) |
| `mtp_vs_nomtp.py EXE MODEL PLE` | Qwen4 prompt logits with MTP vs `--no-mtp` |
| `vs_ref.py EXE MODEL REF REFMODEL LLAMADIR N CHUNKS [args]` | engine vs the llama.cpp reference, per chunk size |
| `ref_repeat.py EXE REF REFMODEL LLAMADIR N K` | the llama.cpp reference against itself |
| `chat_replay.py MODEL REF REFMODEL LLAMADIR LIVE REPLAY...` | a 3-turn `--chat` session vs the same history replayed in one prefill, and vs llama.cpp |

`REF` is `tests/reference_logits.cpp` built against a llama.cpp build; run it with its
library directory as `LLAMADIR`. Pass extra engine flags (for example `--ple-gguf PLE` for
Qwen4, or `--no-mtp`) as the trailing arguments. To pin an option for the scripts that call
the engine several ways, wrap the binary in a two-line shell script, e.g.
`exec .../qwen35 --prefill-chunk 128 "$@"`.

Example: is a 300-token prefill deterministic at chunk 512 and at chunk 128?

```
E=00-engine/kernels/sm86/qwen35-moe/build/qwen35
scripts/logit-compare/repeat.py $E Qwen3.5-9B-Q8_0.gguf 300 512 4
scripts/logit-compare/repeat.py $E Qwen3.5-9B-Q8_0.gguf 300 128 4
```
