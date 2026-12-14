# cohere-transcribe-vk (`ct2vk`)

An open-source, zero-dependency, out-of-the-box local speech-to-text inference engine for [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (and architecture-driven `2.0-nano` support), written in **pure C11 + Vulkan 1.3 Compute** with all 19 SPIR-V shaders embedded directly in the binary.

**Official Positioning:** Targets **all consumer GPUs with Vulkan 1.3** — first-class tuning for Intel Core Ultra / Arc unified-memory platforms, natively compatible with AMD RDNA and NVIDIA Vulkan, and architected for **Linux & Windows parity** (Linux fully verified in v1; Windows Win32 PAL slot reserved for Milestone M5).

## Highlights & Verified v1 Measurements

Measured end-to-end on **Intel Arc Pro 140T (Mesa 26.3.1 ANV, Linux)** with **zero PyTorch / Python / C++ runtime**:

| Metric | Verified Result |
| --- | --- |
| **Runtime Dependencies** | `libvulkan.so.1`, `libm`, `libc` only (no `libstdc++`, Python, CUDA, or oneAPI) |
| **Binary Footprint** | `ct2vk` CLI+server: **244 KB** · `libct2vk.so`: **214 KB** (all 19 SPIR-V shaders embedded) |
| **Quantized Model (`.ct2vk`)** | **1.254 GB** (`Q4_G32` calibration-free RTN + `W8A8` LM Head + `F16` embeddings) |
| **11-Clip Accuracy vs PyTorch BF16** | **`0.00%` drift (`0/301` edits, 11/11 EXACT)** across EN, ZH, 29.3s long, code-switch, and 10 dB noise |
| **End-to-End Speed (11 clips, 159.6 s)** | **18–30.5× real-time** (`3.2s` EN in `179 ms`, `4.8s` ZH in `252 ms`, `11.0s` EN in `461 ms`, `29.3s` EN in `1.36 s`) |
| **`>35s` Energy-Valley Chunking** | `40.8s` clip auto-split into 2 chunks in **`1.91–1.95 s`** (`21×` real-time) |
| **OpenAI HTTP (`curl -F`) / UDS IPC** | HTTP overhead **`~11 ms`** (zero `100-continue` stall) · UDS raw PCM16 overhead **`0.3–0.7 ms`** |
| **Cold Load / Idle Auto-Reload** | **`~370–390 ms`** (with `--idle-unload-sec` freeing GPU/RAM when idle) |
| **Shader Portability** | Pure **Vulkan 1.3 Core** (`DP4A` + `FP16`), `0:0` register spills on Mesa ANV, zero `CoopMat` / `BF16` extensions required |

> **Platform Verification Status:** Fully end-to-end verified on Linux + Intel Arc Pro 140T (Mesa ANV). AMD RDNA / NVIDIA Vulkan GPUs are supported architecturally via Vulkan 1.3 core shaders, discrete staging memory pools, and adaptive subgroup-width GEMV dispatch (`16`/`32`/`64` lanes), though not yet benchmarked on those GPUs. All OS primitives are isolated under `engine/pal/`; `engine/pal/pal_win32.c` is compile-checked and reserved for Milestone M5 native Windows verification.

## Quick Start (Linux)

### 1. Build

Requires a C11 compiler (`gcc`/`clang`), `cmake`, `ninja`, `glslangValidator`, `libvulkan`, and Khronos `Vulkan-Headers` in `third_party/vulkan-headers`:

```bash
git clone --depth 1 https://github.com/KhronosGroup/Vulkan-Headers.git third_party/vulkan-headers
cmake -B build -G Ninja
cmake --build build
```

This builds:
- `build/ct2vk` — standalone CLI & HTTP/UDS server (`244 KB`)
- `build/libct2vk.so` / `build/libct2vk_core.a` — pure C11 library exporting strictly the 10 `CT2VK_API` symbols in [`include/ct2vk.h`](include/ct2vk.h)

### 2. Convert Official Weights to `.ct2vk` (One-Time Offline Step)

Python is only needed once to pack Hugging Face weights into the deterministic `.ct2vk` single-file format (`~1.254 GB`):

```bash
uv run --project python python tools/convert_ct2vk.py \
  --model-dir /path/to/CohereLabs/cohere-transcribe-2.0 \
  --output data/models/cohere-transcribe-2.0-q4g32.ct2vk
```

### 3. CLI Usage

```bash
# Inspect detected Vulkan 1.3 GPUs and memory mode (UMA vs Discrete)
./build/ct2vk info

# Transcribe a 16 kHz mono WAV file (plain text or JSON)
./build/ct2vk transcribe -m data/models/cohere-transcribe-2.0-q4g32.ct2vk -l auto input.wav
./build/ct2vk transcribe -m data/models/cohere-transcribe-2.0-q4g32.ct2vk -l zh --json input.wav

# Support clean vs verbatim style (--verbatim is default)
./build/ct2vk transcribe -m data/models/cohere-transcribe-2.0-q4g32.ct2vk -l en --clean input.wav

# Benchmark end-to-end RTF and decoder throughput
./build/ct2vk bench -m data/models/cohere-transcribe-2.0-q4g32.ct2vk --wav input.wav -l en
```

Supported language codes (`-l`): `auto` (multilingual) plus all 14 official languages (`ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh`). Audio longer than 35 seconds is automatically split at official energy valleys and stitched seamlessly.

### 4. Local Service (OpenAI HTTP + Low-Latency UDS + Idle Unload)

Start the daemon with both an OpenAI-compatible HTTP endpoint and a binary Unix Domain Socket (with automatic model unloading after 10 minutes of inactivity and transparent reload on the next request):

```bash
./build/ct2vk serve \
  -m data/models/cohere-transcribe-2.0-q4g32.ct2vk \
  --host 127.0.0.1 --port 8178 \
  --uds /run/user/$(id -u)/ct2vk.sock \
  --idle-unload-sec 600
```

Query via standard `curl` / OpenAI SDK:

```bash
curl -sS http://127.0.0.1:8178/health
curl -sS http://127.0.0.1:8178/v1/models

curl -sS -X POST http://127.0.0.1:8178/v1/audio/transcriptions \
  -F "file=@input.wav" \
  -F "language=auto" \
  -F "response_format=verbose_json"
```

Supported HTTP options:
- `POST /v1/audio/transcriptions` accepts `multipart/form-data` (`file`, `language`, `response_format` in `json|text|verbose_json`, `style` in `verbatim|clean`) or raw `audio/wav` / `application/octet-stream` body with query params (`?language=en&response_format=json`).
- Handles `Expect: 100-continue` immediately and recovers automatically from `VK_ERROR_DEVICE_LOST` (GPU reset / suspend-resume).

#### Binary UDS Protocol (Sub-Millisecond IPC for Desktop Dictation)

Connect to `--uds <path>`, send a 24-byte little-endian header followed by raw 16 kHz mono PCM16LE bytes, and read back a `uint32` byte length + UTF-8 JSON payload:

```c
typedef struct {
    char     magic[4];   /* "CTVK" */
    uint32_t version;    /* 1 */
    uint32_t pcm_bytes;  /* even byte count of raw 16 kHz mono PCM16LE */
    uint32_t flags;      /* bit 0: 1 = clean, 0 = verbatim */
    char     lang[8];    /* NUL-padded language code, e.g. "auto", "zh", "en" */
} uds_req_hdr_t;
```

#### `systemd --user` Template

A ready-to-use user service unit is provided at [`packaging/ct2vk.service`](packaging/ct2vk.service):

```bash
install -Dm755 build/ct2vk ~/.local/bin/ct2vk
install -Dm644 packaging/ct2vk.service ~/.config/systemd/user/ct2vk.service
systemctl --user daemon-reload
systemctl --user enable --now ct2vk.service
```

### 5. Embedding the C11 Library (`libct2vk`)

```c
#include "ct2vk.h"

ct2vk_model_t*   model   = NULL;
ct2vk_session_t* session = NULL;
ct2vk_model_opts_t mopts = { .device_index = -1 };
ct2vk_model_load("cohere-transcribe-2.0-q4g32.ct2vk", &mopts, &model);
ct2vk_session_create(model, &session);

ct2vk_transcribe_opts_t topts = { .language = "auto", .style = CT2VK_STYLE_VERBATIM, .max_tokens = 512 };
ct2vk_result_t res;
if (ct2vk_transcribe_pcm16(session, pcm16_samples, num_samples, &topts, &res) == CT2VK_OK) {
    printf("%s (%.1f ms)\n", res.text, res.total_ms);
    ct2vk_result_free(&res);
}

ct2vk_session_free(session);
ct2vk_model_free(model);
```

## Verification Suites

```bash
# M1: Format, SHA-256, WAV/Mel parity, >35s chunker, SPM tokenizer
uv run --project python python tools/verify_m1_parity.py

# M3: Zero-PyTorch 11-clip + >35s public-ABI E2E accuracy & speed suite
uv run --project python python tools/verify_m3_e2e.py

# M4: Live libct2vk.so ctypes ABI, CLI, OpenAI HTTP, UDS binary IPC, idle unload/reload & SIGTERM
python3 tools/verify_m4_service.py
```

## Repository Layout

- [`include/ct2vk.h`](include/ct2vk.h) — Public pure-C11 ABI (`libct2vk`).
- [`engine/pal/`](engine/pal/) — Strict OS abstraction layer (`pal_linux.c`, reserved `pal_win32.c`); zero OS headers outside this directory.
- [`engine/format/`](engine/format/) — `.ct2vk` v1 binary loader, SHA-256 verifier, 256-byte alignment & SWAR contract checks.
- [`engine/audio/`](engine/audio/) — Zero-dependency WAV parser, FP32/FP64-accurate Log-Mel spectrogram, and official `>35s` energy-valley chunker.
- [`engine/tokenizer/`](engine/tokenizer/) — Embedded SentencePiece decoder & chunk stitcher.
- [`engine/vk/`](engine/vk/) — Vulkan 1.3 device selector, multi-slab UMA/discrete memory pool, and sliced compute command dispatcher.
- [`engine/shaders/`](engine/shaders/) — 19 GLSL 450 Vulkan 1.3 compute shaders (compiled at build time into embedded C SPIR-V headers).
- [`engine/model/`](engine/model/) — 48-layer Conformer Encoder, 8-layer GQA Decoder with KV-cache, and `ct2vk_*` public API.
- [`cli/`](cli/) — Standalone `ct2vk` CLI (`info`/`transcribe`/`bench`/`serve`) + OpenAI HTTP & UDS binary server.
- [`tools/`](tools/) — Offline `.ct2vk` converter (`convert_ct2vk.py`), SPIR-V header generator (`spv_to_header.py`), and M1–M4 verification suites.
- [`packaging/ct2vk.service`](packaging/ct2vk.service) — `systemd --user` service template.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Complete v1 technical specification and design decisions.
- [`bench/`](bench/) & [`results/`](results/) — Hardware microbenchmarks and recorded measurements.
