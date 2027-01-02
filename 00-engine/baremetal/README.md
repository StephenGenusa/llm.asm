# Bare-metal GPU OS and R610 firmware builders

The RTX 4090 (`AD102`, `TARGET=nvidia-ad10x`) and RTX 3090 (`GA102`, `TARGET=nvidia-ga10x`) paths boot from UEFI, start the signed GSP-RM firmware, create Ada/Ampere compute and DMA channels, and submit SM89/SM86 kernels for **Qwen3.5, Qwen3.8, Qwen4, Muse-Glimmer 1.5, and general Tier 1/2 GGUF LLM families** (`Llama`, `Mistral3`, `Qwen2/3/3-MoE`, `SmolLM3`, `OLMo 2`, `Granite/MoE`, `Cohere2`, `Phi-3/4`, `Gemma 2/3`, `GLM-4/MoE`, and `GPT-OSS` with `Q5_0`/`MXFP4`/YaRN + SentencePiece & BPE tokenizers), including multi-model USB images via `pack_usb.sh --add` / `buildusb-writeusb.sh --models-file` with a **31-model boot-time picker** (`1–9`, `a–v`, automatic 2-column layout above 14 models). `make qwen35-efi` builds `build/BOOTX64_QWEN35.EFI`. The root README records the hardware configurations, GGUF media commands and measured decode rates. [Hardware results and media instructions](../../README.md)

## LAN console and API

Connect to the IPv4 address and port printed by `/net`. Use the boot token in the built-in chat page at `/` or pass it in an `Authorization: Bearer <token>` header to `/v1/models`, `/v1/chat/completions`, `/screenshot`, `/apps/<name>` and `/preview` (`POST /v1/chat/completions` requires `Content-Type: application/json`; pass `NASMFLAGS=-DCORS_ALLOW_ANY` at build time if cross-origin browser access is needed). The HTTP Host must be `<appliance-ip>:8080`. `GET /health` returns `{"status":"ok"}`. `GET /screenshot` returns the screen as a BMP image (`curl -H "Authorization: Bearer <token>" http://<appliance-ip>:8080/screenshot -o screen.bmp`). Writable HTML, including the `patch_web_ui` preview, is sandboxed. The credential-entry page comes from the EFI image.

Only the local keyboard or serial console can enable remote tools with `/httptools on`. The local `/tools` permission must also be on. `/httptools off` or `/reset` disables remote tools again. The listener uses plaintext HTTP. [Security and disclosure policy](../../SECURITY.md)

### Chat completions request

`POST /v1/chat/completions` takes the OpenAI chat request. One request is served at a time and each one starts from an empty context, so send the whole conversation every time.

| Field | Accepted | Notes |
|---|---|---|
| `messages` | 1 to 64 messages (more are ignored) | Roles `system`, `developer` (same as `system`), `user`, `assistant`, `tool`. `content` is a string or a list of `{"type":"text","text":…}` parts. Other part types are skipped. |
| `stream` | `true` / `false` | Server-sent `chat.completion.chunk` events ending with `data: [DONE]`. |
| `stream_options` | `{"include_usage": true}` | Adds a last chunk with `usage` and an empty `choices`. |
| `max_tokens`, `max_completion_tokens` | 1 to 4096, default 1024 | Values outside the range are clamped. |
| `temperature` | 0 to 2 | 0 is greedy. Default: the console's `/temp` (0.6 at boot). |
| `top_p` | 0 to 1 | 0 is greedy. Default 0.95. |
| `top_k` | 1 to 1000 | Not an OpenAI field. Default 20. |
| `seed` | integer | Seeds the sampler for this request, so that it can be repeated. |
| `stop` | a string or up to 4 strings, each up to 63 bytes | The reply ends before the first one that turns up; it is not included. `finish_reason` is `stop`. |
| `n` | 1 | |
| `tools` | list of `{"type":"function","function":{…}}` | See below. |
| `tool_choice` | `"auto"`, `"none"` | |
| `response_format` | `{"type":"text"}`, `{"type":"json_object"}` | See below. |

A value outside these ranges returns 400 with `Unsupported or out-of-range parameter value`. That covers `n` above 1, `tool_choice` `"required"` or a named function, `response_format` `json_schema`, a fifth stop string, and `json_object` together with `tools`. Fields not in the table (`model`, `user`, `frequency_penalty`, `logprobs`, …) are ignored. `model` in the reply is always the loaded model.

The sampling fields apply to that request only. The console's settings are back afterwards.

`finish_reason` is `stop`, `length` (`max_tokens` reached, or a non-streamed reply over 32 KiB) or `tool_calls`.

**Tools.** The definitions are placed in the system turn in the Qwen tool format, after your own system message if there is one. When the model calls a tool, nothing runs on the appliance: the reply carries `message.tool_calls` (streaming: one `delta.tool_calls` chunk with the complete call) and `finish_reason` `tool_calls`. Run the tool yourself and send the conversation again with the assistant message, including its `tool_calls`, and a `{"role":"tool","content":…}` message with the result. A reply carries at most one call. If the model's call cannot be read as `{"name":…,"arguments":…}` it comes back as ordinary text. Sending `tools`, or any system message, also keeps the appliance's own tools (`/httptools on`) out of that request.

**JSON mode.** With `{"type":"json_object"}` the reply is one JSON object: tokens that would break JSON syntax are never picked, the model cannot stop before the object is closed, and thinking is skipped. Ask for JSON in the prompt as well, as it only constrains the syntax, and leave room in `max_tokens`: a reply that hits the limit is cut off mid-object.

**Size limits.** A request, headers included, is at most 24 KiB (413 beyond that). The decoded message text and the tool definitions share 16 KiB. Tool definitions, tool calls or tool results that do not fit return 400 with `Messages and tools do not fit the request buffer`; plain message text beyond the limit is cut off.

```sh
curl http://<appliance-ip>:8080/v1/chat/completions \
  -H "Authorization: Bearer <token>" -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Three primes as JSON, key \"primes\"."}],
       "response_format":{"type":"json_object"},"temperature":0,"max_tokens":200}'
```

With the OpenAI Python client, set `base_url="http://<appliance-ip>:8080/v1"` and `api_key="<token>"`.

## The `http_get` tool

On the Qwen image the model can fetch a URL: `http_get(url)` returns the status, the `Content-Type`, and the first 8 KiB of the body as text. It is for reading a page or a LAN service, not for downloads.

| | |
|---|---|
| URLs | `http://host[:port][/path][?query]`, at most 1024 bytes of printable ASCII. `https://` is refused with a message that says so: there is no TLS. |
| Host names | Resolved over UDP by the DNS server DHCP gave (`/net` shows it as `DNS=`), or by the gateway when there is none. IPv4 only. |
| Response | HTTP/1.0 and 1.1, with `Content-Length`, chunked, or read-until-close bodies. Bytes that are not valid UTF-8 are replaced with `?`. `"truncated": true` means the body was longer than what came back. |
| Redirects | Not followed. The status (301, 302, ...) and the `Location` header are returned, so the model can ask again. A redirect to `https://` ends there. |
| Never fetched | This machine's own address, loopback, `0.0.0.0`, multicast and broadcast, whether given as an address or reached through a name. Other LAN addresses are allowed: that is what the tool is for. |
| Who can use it | Only a turn typed at the local console. In a request that came over the `:8080` API the tool answers with an error, even with `/httptools on`, so that an API caller cannot use the appliance to reach the rest of the LAN. |
| Time | One fetch at a time, and the console does not respond until it is over. Worst case about 32 s: 6 s of DNS retries, 7 s connecting, 4 s sending the request, 15 s waiting for the reply. |

`make test-net` runs the host tests (`tests/native_dns.asm`, `tests/native_http_fetch.asm`): the real ARP, IPv4, UDP, DNS and TCP client code against a stub NIC that plays the DNS server and the web server. `make fuzz-replay` covers the reply and URL parsers (`fuzz_dns`, `fuzz_http_fetch`).

## The USB boot drive

On the Qwen image the OS can read and write the USB drive it was booted from, after ExitBootServices, with its own driver: USB mass storage (Bulk-Only Transport, SCSI) on the xHCI controller that also runs the keyboard. On top of that it reads and writes files on the drive's `LLM_ASM_DATA` partition (FAT16 or FAT32), leaving the EFI boot partition untouched; on older images or `--data-mib 0` images with no `LLM_ASM_DATA` partition it falls back to the boot partition.

| | |
|---|---|
| Which drive | The one the firmware loaded `BOOTX64.EFI` from. The loader reads the partition's GPT GUID (or MBR signature) and first block from the EFI device path before ExitBootServices; a drive is kept only if its partition table has that partition. Booted from a CD or the network, the first drive with an EFI System Partition (or, on an MBR disk, a FAT partition) is taken. Once the boot drive is verified, a valid `LLM_ASM_DATA` partition on that same GPT disk is used for files instead of the EFI boot partition. |
| Boot line | `USB: xHCI 7a60 spad 31 ports 26 p2:S p5:K`: `S` is the boot drive, `s` a drive that was refused. Then `DISK: <name>, <size> MiB, data partition at block <n> (<size> MiB, FAT32)` (or `boot partition at block <n>` when the image has no `LLM_ASM_DATA` partition, or `no files: <reason>` in place of the file system). The shell command `disk` prints the same, or why there is no drive. |
| Where it can be | On a root port (USB 2 or USB 3) or behind one USB 2 hub, on the **same xHCI controller as the USB keyboard or mouse**. A controller with no keyboard or mouse is shut down as before, and its drive with it: `disk` says so. Drives behind a USB 3 hub are not seen. |
| Drives | 512-byte blocks, LUN 0, Bulk-Only Transport. UAS-only devices and 4 KiB-block drives are refused. |
| Errors | A stalled transfer is cleared and the command sent again, up to 4 times. Data the drive's status says it left out does not count as moved: a short read or write is sent again, then fails. A drive that does not answer gets reset recovery; after two timeouts in a row, or a reset that fails, it is given up until the next boot. |
| Boot time | When the machine was booted from a USB partition and the drive is not found (other controller), the port scan waits up to 1.25 s longer for it. |

Tests: `make build/test_usb_msc && build/test_usb_msc` runs the driver against a simulated drive that stalls, fails, times out and answers wrongly, and the partition finder against GPT, MBR and unpartitioned disks. `make usb-msc-test USB_IMG=<image from make usb-img>` boots a copy of the image in QEMU (no GPU) seven ways: the stick on a SuperSpeed port, behind a hub with the keyboard, after an unrelated stick, on another controller, on a controller with no USB keyboard, with a refused stick on another controller, and plugged in after boot. Each case runs the test-only shell command `disktest` (write and read back 20 blocks in the gap before the first partition, make the drive stall, recover) and checks the blocks in the image file.

### The layout of the USB image

`qwen35/pack_usb.sh` (`make usb-img`, and `buildusb-writeusb.sh` at the top of the repository) makes a GPT disk with up to three partitions, found by their names:

| Name | Where | What |
|---|---|---|
| `LLM_ASM_ESP` | 1 MiB, 100 MiB long | FAT32 EFI system partition: the loader and `GSP.DAT`. |
| `LLM_ASM_DATA` | 104 MiB, `--data-mib` MiB long (`DATA_MIB=` for make; 256 unless given) | An empty FAT volume (FAT32 from 64 MiB, FAT16 under that) for what the OS saves. Type "basic data", so other systems mount it. `--data-mib 0` leaves it out; the smallest is 16. |
| `LLM_ASM_GGUF` | after it, to the end | The 4 KiB `ASMLGGUF`/`ASMLMENU` model table (up to **31 models**, selected at boot with `1–9` and case-insensitive `a–v`; switches automatically to a compact 2-column layout for 15–31 models so all entries fit on an 80×25 UEFI console) and the raw model payloads. |

The loader reads the partition table of each disk and takes the partition named `LLM_ASM_GGUF`, so the data partition can have any size without a loader built for it. Where no partition has that name (the DVD image, which has no GPT) it looks at 104 MiB as before. An image made with `--data-mib 0` is laid out as images were before the data partition existed. `buildusb-writeusb.sh` accepts comma-separated model lists or `--models-file <file>` (one model name or `.gguf` path per line, up to 31 models).

Tests: `make boot-menu-test` exercises `drivers/nvidia_ga10x/q35_menu.inc` natively across 1–31 models (`1–9`/`a–v`/`A–V`, 2-column 80×25 formatting, countdown pause/timeout, and OOB count clamping). `make pack-usb-test` builds images from stand-in files (up to 31 models and 32-model rejection) and reads them back with `sgdisk`, `fsck.fat`, mtools and by hand. `make data-part-test GGUF=...` packs a real image for each of four data partition sizes (256, 16, 1024, none) and boots it in QEMU, and boots one whose model partition has another name, which must be found at the fixed place.

### Files on the USB drive

`drivers/usb_storage/fat.inc` reads, writes, replaces, deletes and lists whole files with 8.3 names, in the root directory or one directory below it, on the `LLM_ASM_DATA` partition (or the boot partition if no `LLM_ASM_DATA` partition exists). Saved apps (below) sit on it.

| | |
|---|---|
| Volumes | FAT16 and FAT32 with 512-byte sectors, any cluster size, one or two FATs. FAT12, and FAT32 with only one active FAT, are refused. |
| Stays inside | The volume must lie inside its partition or it is not used, and no call reads or writes a sector outside the volume, whatever the FAT and the directories say: the model partition next to it cannot be reached. Chains that loop or point outside the volume end the call; none runs forever. |
| If the power goes | A file is written in full, and its clusters are in the FAT, before a directory entry names it. A replaced file keeps its old clusters until the entry names the new ones. So each file is whole, as before the call or as after it. What can be left over is clusters that belong to no file, a free count that is behind, a second FAT one sector behind the first, and, when a deleted file had a long name that spans two directory sectors, entries of that name with no file; `fsck.fat` puts those right without touching a file, and the OS works on such a volume as it is. A call reports success only after the drive has confirmed it wrote out what it held (drives without that command hold nothing back). |
| Needs room | Replacing a file needs free space for the new copy while the old one is still there. |
| Timestamps | On the Qwen EFI image, `drivers/usb_storage/rtc.inc` snapshots `EFI_RUNTIME_SERVICES->GetTime()` once before ExitBootServices and advances `[fat_stamp]` via monotonic RDTSC seconds whenever an entry is written (updating `WrtTime`/`WrtDate`, `LstAccDate`, and `CrtTime`/`CrtDate` on creation). Falls back to `2026-01-01 0:00` if no valid RTC is available. |
| Not done | Long file names (their entries are skipped, and deleted with their file), deeper directories, removing a directory, the volume's "dirty" flag. |

Tests: `make rtc-test` verifies UEFI `EFI_TIME` validation, leap-year/calendar math across `1980..2107`, rollovers, clamping, and register preservation. `make fat-test` (needs `mkfs.fat`, `fsck.fat` and mtools) runs the driver in a Linux process over volumes that `mkfs.fat` made. `fsck.fat` and mtools judge what it wrote, and it reads what they wrote. It covers every file size around the sector and cluster edges, fragmented files and free space, full disk and full directory, a power cut after every possible number of blocks written (new file, replace, delete, new directory, directory growth), every single read or write error, damaged boot sectors, FATs and directories, 400 randomly damaged volumes per FAT type, and it checks throughout that no transfer left the partition. In QEMU, `make usb-msc-test` also runs the test-only command `fattest`, then checks the image's boot partition with `fsck.fat` and mtools and boots the stick again.

### The model's notes

The model can write Markdown down and read it back (`os/doc_fs.inc`): what an app does, what is left to do. Without this it had no way to keep plain text, only C and web apps.

| | |
|---|---|
| Tools | `doc_write(name, text)` writes or replaces a doc. `doc_read(name)` returns it. `app_list()` answers `{"apps":[...],"docs":[{"name":...},...]}`. |
| Names | 1 to 31 printable ASCII characters without `<`, `>`, `"` and `\`. A doc with the name of an app is that app's notes; a doc needs no app. |
| Limits | 16 docs, 8191 bytes each. A refused write (no text, too long, bad name, a 17th doc) changes nothing. |
| Lifetime | RAM, until they are saved: `/save` and `app_save` write them to the drive with the apps, and they are loaded at the next start (Saved apps, below). On an image without the drive they are gone at power off. |

Tests: `make doc-fs-test` runs the registry in a Linux process. `make app-store-test` saves and loads docs over the real FAT driver, with mtools and `fsck.fat` reading what was saved. `make app-save-test` runs the test-only shell command `doctest` in QEMU over two boots: the tools are called as the model would, the doc is saved with its app, read from the image with mtools, and must be back at the next boot together with a `.MD` file written from the host.

### Saved apps

Apps live in RAM (`os/app_fs.inc`). `os/app_store.inc` keeps them on the `LLM_ASM_DATA` partition (or the boot partition on images without one), in the directory `/LLMASM`, so that what the model wrote yesterday is there today without modifying the EFI boot partition. Qwen EFI image only.

| | |
|---|---|
| Saving | The chat command `/save` saves every app, doc, and library. The model has `app_save(name)` (saves the app and doc of that name; without a name: all apps, docs, and libraries) and `lib_save(name)`. Nothing is saved by itself. The built-in `sysmon` is left out of "every app" while it is unchanged, so a copy on the drive cannot hide a newer release's version. |
| Loading | Every start of the agent screen, and `/reset`, runs a strict two-pass boot loader: Pass 1 loads all `/LLMASM/*.H` libraries into `os/lib_fs.inc`, and Pass 2 loads and compiles `.C`/`.HTM` apps (able to `#include` saved libraries) and `.MD` docs. `app_load(name)` reloads one app/doc; `lib_load(name)` reloads one `.H` library. |
| What a file is | The app's source, under one line with its name: `// llm.asm app: <name>` in `NAME.C`, `<!-- llm.asm app: <name> -->` in `NAME.HTM`. No compiled code is stored: C apps are compiled again when loaded, so every saved app can be read and changed, here or on another computer. A `.C` or `.HTM` file without that line is an app too, named as the file is, so an app can be written on a PC and copied to `/LLMASM`. One that does not compile is loaded with its error, for the model to read and repair. |
| Docs | A doc (The model's notes, above) is its text under one line, `<!-- llm.asm doc: <name> -->`, in `NAME.MD`: `SNAKE.MD` beside `SNAKE.C`. A `.MD` file without that line is a doc too, named as the file is, so notes can be written on another computer. A `.MD` file that is empty, or holds more than 8191 bytes of text, is not loaded. |
| What is saved | With a drive in use, `app_list()` compares RAM with the drive, writing nothing: each app and doc has `"saved":"yes"`, `"no"`, or `"changed"` (it differs from its file), and `"not_loaded"` lists the app and doc files whose app or doc is not in RAM, as `{"name":...,"kind":"c"|"web"|"doc"}` (the first 24). When the drive does not read, the list comes without these. |
| Deleting | The chat command `/delete name` and the tool `app_delete(name)` remove everything that belongs to a name: the app and the doc in RAM, and on the drive `NAME.C`, `NAME.HTM` and `NAME.MD`. A file is removed only when it is that name's: one whose first line names something else stays. The drive goes first; when it fails, RAM is left as it was and the reason is given. The answer says what was removed (`{"ok":true,"name":...,"app":true,"doc":true,"files":2}`). Without a drive in use, only RAM is cleared. The built-in `sysmon` can be deleted and is back at the next start. |
| Unloading | `/unload name` and the tool `app_unload(name)` take the app and the doc of a name out of RAM and keep their files, to make room: RAM holds 16 apps and 16 docs, the drive as many as fit. Only what is on the drive as it is in RAM can leave; otherwise nothing does and the answer says to save or delete it first. `app_list()` then shows it under `"not_loaded"`, and `app_load(name)` brings it back. |
| Renaming | `/rename old > new` and the tool `app_rename(name, new_name)` give the app and the doc of a name another one, in RAM and on the drive. The new name must be free: no app or doc in RAM has it and no file is where one of its three would be. What was saved is saved again under the new name, from RAM (so a change not yet saved is saved by it), and then the old files are removed; what was not saved stays unsaved. If the new files cannot be written, the old names come back and nothing is left under the new one. Something that is on the drive only is loaded first. |
| File names | The app's name in upper case when it is 1 to 8 of `a-z 0-9 _ -`; otherwise four characters of it and four hex digits of a hash of it (`Self Test` is `SELF0416.C`). A file that names another app is never overwritten: the save is refused and says to pick another name. |
| Limits | Names of 1 to 31 printable ASCII characters without `<` and `>`. C and web apps. At most 16 apps, as in RAM. The same drive limits as above: the stick must be on the keyboard's USB controller, and writing a new image to the stick erases the saved apps and docs with the rest of the drive. |

Tests: `make app-store-test` runs it in a Linux process over the real FAT driver and volumes from `mkfs.fat`, with a stand-in for the app registry; mtools and `fsck.fat` read what it saved, and it loads files they put there. `make app-save-test USB_IMG=...` boots a USB image three times in QEMU and runs the shell command `apptest` (test builds only), which starts the registry as the agent screen does and calls the agent's own tools: write and save; found at the next boot and `app_load`; edited from the host and loaded again. Not yet run on real hardware, and `/save` itself has no automatic test (it calls the same routine as `app_save` without a name).

### Context compaction

On the Qwen EFI image, `os/compaction.inc` compacts the live conversation before the VRAM-bounded context window (`2K`–`64K`) overflows, instead of silently resetting to empty state. Because Qwen3.5/3.6/4 combine Gated DeltaNet recurrent layers with full-attention KV layers, compaction generates a structured summary inside the live window (`no_think=1`, tools disabled, temperature `0.2`), calls `llm_hal_reset`, and re-prefills the system prompt, a deterministic RAM-FS anchor (`Apps in RAM` / `Docs in RAM` rebuilt from `app_fs` and `doc_fs` when `/tools` is ON; omitted in pure-chat mode when `/tools` is OFF), the `<compacted-summary>` block, and (when `max_seq >= 4096` and total tokens stay within 60% of `max_seq`) the last user/assistant exchange verbatim.

| | |
|---|---|
| Manual | `/compact` compacts on demand; `/compact <focus>` steers what the summary preserves (e.g. `/compact keep the snake collision math`). |
| Automatic | On by default (`/compact auto on|off` toggles, `/compact auto` shows state). Triggers before a turn at `min(80% of max_seq, max_seq - 1536)` (floored at `max_seq / 2`, so `2048`-token windows trigger at `1024` rather than resetting every turn). |
| Top bar | `CTX pos/maxK` turns amber at ≥ 75% and red at ≥ 90%. |
| Tool budgeting | Large tool payloads (`app_read`, `doc_read`, `read_web_ui`, `chat_read`, `http_get`) are budgeted to `clamp(ctx_max - ctx_pos - 256, 256, 15872)` bytes with UTF-8-safe truncation and explicit `"truncated":true,"shown_bytes":N,"total_bytes":M` JSON metadata, and `<tool_response>` token injection clamps to remaining context headroom. |
| Fallbacks | If remaining headroom is too tight, the model returns empty text, or `Esc` cancels compaction, the OS falls back to resetting with the deterministic app/doc anchor and last-turn tail and reports `[compacted (state only): ...]`. |
| Prefix snapshot | `qwen35/bm_prefix.inc` snapshots the DeltaNet linear-layer states, Qwen4 PLE/HC history, and `head_in` at the largest 128-token chunk boundary inside the system prompt using optional leftover VRAM (falls back cleanly to cold prefill on OOM). On `/compact`, `/clear`, or matching stateless HTTP turns, full-attention KV rows `0..N-1` stay intact and the snapshot is restored in one GPU copy graph. |
| Q8_0 KV auto-sizing | `qwen35/bm_qwen35_main.asm` keeps exact FP16 KV whenever 64K fits; on tight VRAM (e.g. 35B MoE on 24 GB) when Q8_0 KV (`9/8` bytes/elem, 43.75% smaller than FP16) unlocks a larger power-of-2 `max_seq` (or saves headroom at the 2K floor), it automatically switches to Q8_0 KV (`kv_half = 2`). |

Tests: `make compaction-test` (`tests/native_compaction.asm`, `tests/test_compaction.py`) runs `os/compaction.inc`, `os/chat_families.inc`, `os/doc_fs.inc`, and `hal/llm_ops.inc` in a Linux process against a mock HAL engine (17 cases covering thresholds across `2K..64K`, budget math, `/compact` parsing, deterministic anchors, tail clamping/rollback, `Esc`/empty/no-headroom fallbacks, repeated compaction, checkpoint restore, rolling `latest` auto-save, and guard bands). `make bm-prefix-test` (`tests/native_bm_prefix.asm`, `tests/test_bm_prefix.py`) tests the prefix snapshot controller for both Qwen3.5/3.6 and Qwen4 (+/- MTP).

### Saved checkpoints & transcripts

`os/chat_store.inc` persists compaction checkpoints (`.CHK`) and plain-text human transcripts (`.TXT`) in `/CHATS` on the `LLM_ASM_DATA` partition (or the boot partition when no data partition exists), kept separate from `/LLMASM` so boot never auto-loads old chats into the 16-slot `doc_fs` RAM table. Qwen EFI image only.

| | |
|---|---|
| Formats | A checkpoint (`NAME.CHK`) stores `<!-- llm.asm chat: <name> -->` followed by the compacted handoff summary (up to `12 KiB`). A human transcript (`NAME.TXT`) stores `# llm.asm transcript: <name>` followed by chronological plain text extracted from `chat_log_buf` with internal color tags stripped (up to `64 KiB`). Both receive real UEFI RTC FAT timestamps via `rtc.inc`. |
| Slash commands | `/checkpoint` or `/checkpoint list` lists saved entries (`name`, `YYYY-MM-DD HH:MM`, size, kind, 1-line goal preview). `/checkpoint save <name>` saves the current checkpoint (running compaction first if none exists yet). `/checkpoint save on\|off` toggles rolling `latest` auto-save on every compaction (**off** by default; `/compact auto` stays **on** by default). `/checkpoint load <name>` resets KV and restores the checkpoint via `compact_restore_checkpoint` (reusing `bm_prefix` when available). `/checkpoint delete <name>` removes saved files matching that name. `/transcript save <name>` writes a plain-text transcript. |
| Model tools | `chat_list()` returns saved checkpoints and transcripts with dates, byte sizes, and previews. `chat_read(name)` reads a checkpoint non-destructively into the current conversation without resetting KV. `chat_save(name)` saves the current checkpoint to `/CHATS`. Destructive session switching (`/checkpoint load`) stays user-initiated. |
| File names & safety | Same 8.3 mapping (`1..8` of `a-z 0-9 _ -` uppercased, else 4 sanitized chars + 4-hex FNV-1a hash) and clash protection as `os/app_store.inc`: a file whose header names another checkpoint is never overwritten, loaded, or deleted under the wrong name. |

Tests: `make chat-store-test` (`tests/native_chat_store.asm`, `tests/test_chat_store.py`) runs `os/chat_store.inc` over the real FAT driver on `mkfs.fat` FAT32 volumes with `fsck.fat -n` and `mtools` verification (9 cases covering defaults, 8.3 mapping/validation, save/load/overwrite, clash protection, timestamps/previews, delete, ring-wrapped `chat_log` extraction, and command parsing). `make agent-harness-test` (`tests/native_agent_harness.asm`, `tests/test_agent_harness.py`) verifies JSON-escaped `chat_list`, `chat_read`, `chat_save`, `app_patch`, thinking-budget enforcement, and `k_agent_sys_prompt` tool documentation.

### Agent reasoning budget, incremental patching, Tiny-C builtins & SM detection

| | |
|---|---|
| Thinking-token budget | `os/agent_harness.inc` enforces a per-step thinking budget (`low` = `2048`, `high` = `4096`, `xhigh` = `8192`, clamped to `<= max_gen_per_step / 2`). If the model stays inside `<think>` past the budget, the harness injects a concise wrap-up nudge + `</think>\n` so the remaining step budget is preserved for tool calls and the visible reply instead of hitting `[token limit reached]` mid-thought. |
| Incremental `app_patch` | `app_patch(name, find, replace, open=true)` performs an exact first-match substring replacement on an existing C or web app in RAM, recompiles/validates atomically, and returns an error without modifying the app if `find` is missing or empty—avoiding full-file rewrites on iterative edits. |
| Tiny-C `<os.h>` builtins | `os/tiny_c.inc`, `os/wm_split.inc`, and `drivers/usb_storage/rtc.inc` provide clipped/step-bounded graphics (`pixel`, `line`, `circle`, `fill_circle`, `fill_tri`, `rgb`), integer fixed-point math (`sin256`, `cos256`, `atan2_256`, `isqrt`, `clamp`), sandbox-checked strings/buffers (`strcat`, overlap-safe `memcpy`, variadic `snprintf` with `%d/%i/%u/%x/%X/%c/%s/%%` and width/`0`/`-` flags), and 1-second UEFI wall-clock helpers (`rtc_hms`, `rtc_ymd`). |
| Bare-metal repeat penalty | `qwen35/bm_qwen35_main.asm` sets a mild default `repeat_penalty = 1.05` (`BM_DEF_REPEAT_PEN`) over the last 64 tokens to break repetitive reasoning loops while preserving normal code generation. |
| Per-SKU SM count | `drivers/nvidia_ga10x/pci_ids.inc` and `drivers/nvidia_ad10x/pci_ids.inc` carry per-SKU SM counts (`GPU_PCI_SM_COUNT`), propagated from `ga10x_probe.inc` through `q35_env+240` (`ENV_SM_COUNT`) into `gpu_sm_count`. RTX 4090 (`AD102`) exposes all 128 SMs while RTX 30xx SKUs (`<= 84` SMs) keep their existing dispatch paths unchanged. |

### Self-authored Tiny-C libraries & callable agent tools

| | |
|---|---|
| RAM library registry (`os/lib_fs.inc`) | 16 dedicated library slots (`8191` B max each, canonical names stripping optional `.h`/`.H`, automatic `// @desc:` 1-line summary extraction, and compact `lib_fs_extract_api` signature extraction for `lib_read(name, api_only=true)`). |
| `#include "name.h"` & capacity (`os/tiny_c.inc`) | Recursive `#include "name.h"` up to depth 4 with automatic `#pragma once` idempotence / cycle prevention (`tc_inc_seen`), self-include blocking during edits (`tc_inc_deny_mask`), and bumped compiler capacity (`8,192` ops / `64 KiB` bytecode per slot, `128` functions, `128` `#define`s). `#include <os.h>` remains optional; both apps and libraries call built-in `<os.h>` functions directly without prototypes. |
| Pre-commit `lib_selftest()` gate | `lib_write(name, code)` and `lib_patch(name, find, replace)` compile into scratch buffers and execute optional `int lib_selftest()` inside the Tiny-C sandbox (`500,000`-step budget). Compile errors, non-zero return codes, or runtime faults reject the write atomically without touching any existing library. |
| USB persistence (`/LLMASM/*.H`) | `os/app_store.inc` persists libraries as `/LLMASM/<8.3>.H` (`// llm.asm lib: <name>` header or headerless host `.H` files) with 8.3 clash protection, `lib_save(name)`, `lib_load(name)`, `lib_unload(name)` (refuses unsaved/changed libraries), `lib_delete(name)`, and strict two-pass boot loading (Pass 1 loads all `.H` libraries before Pass 2 compiles `.C` apps). |
| Post-prefix discovery | `k_agent_sys_prompt` stays constant across runtime library additions so `bm_prefix` snapshots remain valid. `lib_list()`, `inspect_os()`, `compact_build_anchor` (`Libs in RAM: ...`), and a compact post-prefix context note on fresh sessions expose active libraries on demand. |
| Callable agent tools (`tool_run`) | Any compiled C app defining `int on_tool(char *arg)` can be invoked headlessly via `tool_run(name, arg="")`. `tiny_c_exec_tool` places `arg` non-destructively at `align_up(TC_META_DATA_END, 8)` in the app's live data sandbox (preserving globals across calls), captures `tool_out(char *s)` (up to `4 KiB`, bounds-checked and step-budgeted) back into JSON `<tool_response>` with context budgeting, and leaves `wm_right_mode`, `wm_active_app`, and `AM_STATUS` untouched on transient faults. `app_list()` reports `"tool":true` and compaction anchors tag `[tool]`. |

Tests: `make lib-fs-test` (6 cases), `make agent-harness-test` (34 cases covering `lib_*`, `lib_selftest()` gate, `tool_run`, `app_patch`, budgeting, and thinking-budget cutoff), `make compaction-test` (19 cases including `Libs in RAM` and `[tool]` anchors), `make app-store-test` (64 cases including two-pass `.H` boot loading, clash guards, and `lib_unload`), `make sm-count-test`, `tests/test_tiny_c.py` (including `#include`, `lib_selftest()`, `on_tool`/`tool_out`, and `>4096`-op capacity), and `build/test_wm_abi`.

### SM86 Qwen4 GSQ-RCO

For the full IQ3_S first split (including block 40) and its BF16 PLE companion,
build with `make qwen35-efi TARGET=nvidia-ga10x GGML_COMMON=/absolute/path/to/ggml-common.h SASS_DEFINES="-DGSQ_MMQ -DMTP_K=3"`.
Use the same flags for `iso` or `usb-img` with `GGUF` and `PLE_GGUF`. The bridge
has no command-line parser: explicitly setting K (1, 2 or 3) requests MTP
and starts the UI at temperature zero. A nonzero temperature uses regular
sampling. Omit `-DMTP_K=3` for trunk-only GSQ. This profile caps FP16 KV at
8192 tokens for QSA and rollback headroom. A successful build does not
validate token parity or throughput on hardware.

## Historical M0 firmware tests

M0 boots a hand-built AMD64 PE32+ EFI application, loads the Qwen3 ASML v2 model and the GA10x R610 ELF from the boot volume, exits firmware boot services and accepts commands over COM1. Both the El Torito DVD and GPT USB images passed on Q35/KVM with OVMF, 4 GiB of guest RAM and standard VGA. The guest and native test executable run the same NASM firmware-data and page-table code.

| Verified item | Result |
| --- | --- |
| EFI executable | 32,256 bytes, subsystem 10, three sections, DIR64 relocation, empty import directory |
| `MODEL.DAT` | 643,469,504 bytes, ASML v2, CRC32 `2e1495b4` |
| `GSP.DAT` | 84,277,400 bytes, RISC-V ELF64, release `610.43.02`, CRC32 `0def2d78` |
| CPU mappings | 32 GiB synthetic UC aperture, USB controller BAR at `0x800000000`, high virtual alias of the live GOP framebuffer |
| Guest firmware rehearsal | 20,563 allocated frames, 41 leaf tables, one middle and one root. The guest compared all 84,226,048 firmware image bytes after walking the tables. |
| Shutdown and restart | ACPI S5 on both media. Keyboard-controller reset followed by a second complete USB boot. |
| Rejection case | A one-byte model change produced CRC32 `5e65dfb5`. The loader halted before handoff. |

These M0 transcripts cover Q35/OVMF and the native firmware-data tests. The VBIOS fixture uses a synthetic chained ROM and the R610 driver’s FRTS declarations.

## Build and reproduce

Run these commands in this directory on x86-64 Linux. The EFI build uses NASM's flat binary output. Host tools are Python 3.10+, GNU binutils, dosfstools, mtools, gdisk, xorriso, QEMU/KVM, OVMF and Clang. The media build requires about 4 GiB of temporary disk space, plus space for the NVIDIA reference checkout. QEMU uses one vCPU and a private copy of the 4 MiB VARS file for each boot.

```sh
make boot
make verify NVIDIA=/path/to/open-gpu-kernel-modules-610.43.02
```

Set `MODEL=/path/to/qwen3-0.6b-q8_0-fp16s.asmbin` and `FIRMWARE=/path/to/gsp_ga10x.bin` on the make command line if needed. The Makefile defaults match the verification machine. The manifest generator checks pinned SHA-256 digests before calculating CRC32. The FAT alias names in the table identify the original files on both media. The large El Torito FAT image contains the EFI executable and both payloads.

For the ABI oracle, use the official source release below. The repository's generated headers are part of the reference input. `make verify` builds a native NASM executable, a shared library from the same objects, and host-only Clang references. The test programs read local files and operate on ordinary memory. [NVIDIA open GPU kernel modules 610.43.02](https://github.com/NVIDIA/open-gpu-kernel-modules/tree/610.43.02)

```sh
mkdir -p build
curl -fsSL https://codeload.github.com/NVIDIA/open-gpu-kernel-modules/tar.gz/refs/tags/610.43.02 |
  tar -xz -C build
make verify
```

Build products are `build/BOOTX64.EFI`, `build/baremetal-m0.iso` and `build/baremetal-m0.img`. The image files contain the model and firmware. Git ignores all three.

## Shell and evidence

`help` lists commands. `memmap` prints the retained EFI descriptor stride, version, type, physical start and page count. `pci` prints packed segment/BDF, device/vendor, BARs and reported memory lengths. `acpi`, `pat` and `payload` show discovery results, cache registers and recomputed CRC32 values. `selftest` tests a high GPU-sized CPU mapping, a high GOP alias, the allocator, a recoverable CPU breakpoint, firmware Radix3 and small/large GPU page translations. `reboot` resets the guest. `shutdown` uses its ACPI S5 controls.

| Evidence | Contents |
| --- | --- |
| [EFI image and media](evidence/image.txt) | PE header dump, section table, media catalog, partition table, sizes and digests |
| [Optical serial transcript](evidence/boot-iso.txt) | OVMF DVD selection, shell commands, complete EFI map and ACPI shutdown |
| [USB serial transcript](evidence/boot-img.txt) | OVMF USB selection, actual high BAR mapping, shell commands and shutdown |
| [Restart transcript](evidence/boot-reboot.txt) | Two USB boots in one QEMU process |
| [Damaged payload](evidence/boot-corrupt.txt) | Expected and observed CRC32 after a controlled one-byte change |
| [Native verification](evidence/offline.txt) | Clang offsets, vendor wire helpers, full-record comparisons, real firmware reconstruction and UVM entry comparisons |

The serial capture removes OVMF screen-control escapes and carriage returns. [Architecture and assembly interfaces](ARCHITECTURE.md)

## Read-only GPU probe

`make nvprobe` builds `build/nvprobe/BOOTX64.EFI` from `tests/nvprobe.asm`, audits it with `tests/test_nvprobe_ro.py`, and packages `build/nvprobe/nvprobe.iso` (El Torito) and `build/nvprobe/nvprobe.img` (GPT USB disk). It stays in firmware boot services, reads PCI display controllers via `EFI_PCI_IO_PROTOCOL`, and for vendor `10de` reads 11 read-only GB20x BAR0 status/pointer registers (zero PCI config writes, zero MMIO writes, zero port I/O, zero storage protocols). [Probe transcripts and binary audit](evidence/nvprobe.txt).

## GB202 GSP boot and M1 RM objects (BM-B)

`make bmb TARGET=nvidia-gb20x BMB_STEP=<2|3|4|6|7|8> [BMB_FW=610]` builds `build/bmb-<fw>-s<step>/BOOTX64.EFI` from `drivers/nvidia_gb20x/bmb.asm`, reusing `drivers/nvidia_ga10x/r610_rpc.asm`, `radix3.asm`, and `r610_structs.inc`. Each step image carries a hard MMIO write allow-list audited by `make bmb-audit-all` (`tests/bmb_audit.py`). S7 boots GSP-RM via FSP chain of trust, keeps a 64 KiB RAM log while BAR1 is virtual, and runs B10 GSP unload + B11 halt + B12 bus-master disable on every exit path. S8 (M1) allocates RM client, device, subdevice, and VAS objects over GSP RPC. `tests/bmb_sim_suite.py` exercises every boot, timeout, and failure-unload path in QEMU against a simulated GPU behind QEMU's `edu` device.

### M2 (S9: compute/copy channels, hello kernel, DMA copy)

`make bmb BMB_STEP=9` adds `drivers/nvidia_gb20x/bmb_m2.inc`: golden-context promotion, external VAS user GPFIFO channels (`0xCEC0` compute and `0xCAB5` copy), VRAM page tables, SM120 hello kernel dispatch (sharing `00-engine/kernels/sm86/dense/hello_kernel.inc`), and CE DMA copy roundtrip with full channel teardown and clean GSP unload. Proven end-to-end on a physical RTX 5090 (GB202, GSP firmware `610.43.02`, boot S9x: compute token `0x40000002`, copy token `0x40000003`, SM120 hello `256/256`, CE copy `256/256`, clean unload code `360`, 0 Xids; earlier `S9c`-`S9r` comments in `bmb_m2.inc` document prior bring-up milestones). `make bmb-audit-all` audits S9 alongside S2-S8, and `make bmb-sim-m2` runs the blob-free QEMU/OVMF M2 simulation cases.

Run `make m3hw-audit` in this directory to build and audit the S9 M3 EFI with a synthetic GGUF manifest. The target writes `build/bmb-610-s9-m3hw-audit/BOOTX64.EFI` and needs no GPU, firmware blobs, model download, or boot media.
