# cohere-transcribe-vk (`ct2vk`)

An open-source, zero-dependency, full-stack local speech-to-text system for [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2.15B params, plus architecture-driven `2.0-nano` support):

1. **Core Inference Engine (`ct2vk` / `libct2vk`)** — Pure **C11 + Vulkan 1.3 Compute** with all **23 SPIR-V shaders embedded directly in a 381 KB binary**, delivering **24–40× sustained (up to ~45× cool) real-time transcription at `0.00%` accuracy drift** on a 68 GB/s integrated GPU, with zero Python, CUDA, ROCm, oneAPI, or `libstdc++` runtime dependencies.
2. **Desktop Push-to-Talk Dictation Frontend & QML HUD ([`frontend/`](frontend/))** — Native C11 dictation daemon (`ct2vk-dictate`) featuring sub-millisecond binary UDS IPC, **in-speech adaptive VAD + background `ct2vk` overlap**, speculative short-speech preview, optional **single-shot global LLM consolidation**, focus-guarded verified clipboard paste, and a non-focusing Quickshell/Omarchy QML HUD + top-bar waveform indicator.
3. **Agent-Ready GPU Optimization Playbook ([`docs/GPU_OPTIMIZATION_PLAYBOOK.md`](docs/GPU_OPTIMIZATION_PLAYBOOK.md))** — Every hardware discovery, shader technique, dispatch optimization, and verified dead-end documented so **your AI coding agent can autonomously retune and scale this engine to your own NVIDIA, AMD, or Intel GPU**.

---

## Verified Measurements (Intel Arc Pro 140T, Mesa 26.3.1 ANV, Linux)

Measured end-to-end with **zero PyTorch / Python / C++ runtime** on ThinkPad T14p Gen 3 (Intel Core Ultra 9 285H + Arc Pro 140T UMA, `~68 GB/s` DRAM read):

| Metric | Verified Result |
| --- | --- |
| **Runtime Dependencies** | `libvulkan.so.1`, `libm`, `libc`, `libpthread` only (no `libstdc++`, Python, CUDA, or oneAPI) |
| **Binary Footprint** | `ct2vk` CLI + HTTP/UDS server: **381 KB** · `libct2vk.so`: **359 KB** (23 SPIR-V shaders embedded) |
| **Quantized Model (`.ct2vk`)** | **1.254 GB** (`Q4_G32` calibration-free RTN + `W8A8` LM Head + `F16` embeddings) |
| **11-Clip Accuracy vs PyTorch BF16** | **`0.00%` drift (`0/301` edits, 11/11 EXACT)** across EN, ZH, 29.6s long, code-switch, and 10 dB noise |
| **End-to-End Speed (11-clip back-to-back burst)** | **24–40× sustained real-time** (up to **~42–45×** cool single-clip on 24–30s audio): `3.2s` EN in **`133 ms`** (`24.3×`), `4.8s` ZH in **`159 ms`** (`30.1×`), `11.0s` EN in **`366 ms`** (`30.2×`), `24.3s` ZH+EN in **`621 ms`** (`39.1×`), `29.3s` EN in **`739 ms`** (`39.6×`, `366 tok/s`) |
| **`>35s` Energy-Valley Chunking** | `40.8s` clip auto-split into 2 chunks in **`1.69 s`** (`24.2×` real-time, with CPU-GPU Mel prefetch overlap) |
| **OpenAI HTTP / Binary UDS IPC** | HTTP multipart overhead **`~11 ms`** (zero `100-continue` stall) · UDS raw PCM16 overhead **`0.3–0.7 ms`** |
| **Cold Load / Idle Auto-Reload** | **`~370–390 ms`** (10-thread parallel zero-copy UMA upload; `--idle-unload-sec` frees RAM/VRAM when idle) |
| **Cross-GPU Portability** | Pure **Vulkan 1.3 Core** baseline (`DP4A` + `FP16` + adaptive `16/32/64` subgroup dispatch) + optional `VK_KHR_cooperative_matrix` fast path |

> **Platform Status:** End-to-end verified on Linux + Intel Arc Pro 140T (Mesa ANV) on both the Cooperative Matrix and pure Vulkan 1.3 fallback paths. AMD RDNA and NVIDIA Vulkan GPUs run out of the box via the pure Vulkan 1.3 Core shaders, discrete staging memory pool, and adaptive subgroup paths — and are prime targets for the Agent Optimization Playbook below. OS calls are strictly isolated in [`engine/pal/`](engine/pal/) (`pal_win32.c` stub reserved for Milestone M5 Windows bring-up).

---

## How We Optimized It — & How to Hand It to Your AI Agent

If you have a **different GPU** (NVIDIA RTX 30/40/50, AMD RDNA2/3/4 discrete or APU, Intel Arc discrete, etc.), you do not need to settle for generic portable shader speeds. **Part of this repository's open-source mission is shipping the exact Roofline + kernel optimization playbook so your own AI coding agent can specialize the engine for your silicon while staying locked to `0.00%` accuracy drift.**

### Optimization Map (Engine + Frontend)

| Layer | What We Built | Where It Lives | How Your Agent Can Retune It for Another GPU |
| --- | --- | --- | --- |
| **Quantization & Layout** | Calibration-free RTN `W4A8_G32` + `W8A8` LM Head + `F16` embed (`0.00%` drift); offline dual layouts (`[K, N/8]` for GEMM, `[N, K/8]` for GEMV); load-time `Q+K+V` & `Gate+Up` fusion | [`tools/convert_ct2vk.py`](tools/convert_ct2vk.py), [`engine/model/graph_encoder.c`](engine/model/graph_encoder.c) | Keep format & quantization math fixed (`0.00%` drift; never apply SmoothQuant to `Q4_G32` or 4-bit to `lm_head`). |
| **Encoder GEMM** | Zero-spill (`0:0`) `BM=64×BN=64×BK=32` double-buffered `uvec4` DP4A GEMM (`8.75 KiB` SLM, `1 barrier/BK`, fused bias + `0.5×` Macaron residual) | [`engine/shaders/gemm_w4a8_g32_dp4a.comp`](engine/shaders/gemm_w4a8_g32_dp4a.comp) | On NVIDIA/AMD dGPUs (more registers & SLM), benchmark `BM=128×BN=128` DP4A vs `16×16×32`/`16×16×16` `CoopMat`/WMMA in [`bench/`](bench/). |
| **Encoder Attention** | Optional `8×8×16` `VK_KHR_cooperative_matrix` FlashAttention-2 with **block-local softmax** (`p = exp(s - rmax)` preventing FP16 subnormal FTZ) + pure Vulkan 1.3 fallback | [`engine/shaders/enc_attn_coopmat.comp`](engine/shaders/enc_attn_coopmat.comp), [`engine/vk/vk_ctx.c`](engine/vk/vk_ctx.c) | **Huge win on NVIDIA & AMD RDNA3/4:** add `16×16×16 F16→F32` CoopMat probe in `vk_ctx.c` + matching FlashAttention-2 shader (keep block-local softmax!). |
| **Decoder `M=1` GEMV** | Zero-SLM 2-row/subgroup unsigned-4-bit DP4A GEMV with shared `bias8 = 8*sum(a)` (>2× fewer unpack ops, bit-identical in `int32`), adaptive `16/32/64` subgroup width | [`engine/shaders/gemv_w4a8_g32_dp4a.comp`](engine/shaders/gemv_w4a8_g32_dp4a.comp), [`engine/shaders/gemv_w8a8_dp4a.comp`](engine/shaders/gemv_w8a8_dp4a.comp) | On wide dGPUs (`40–128` SMs/CUs), test `1` row/subgroup or K-split for small `N=1024`, and benchmark `Wave32` vs `Wave64` on AMD. |
| **Decoder Attention & Batching** | Packed `FP16` KV cache + Split-K Flash-Decoding + fused reduce+INT8 quant + GPU-batched multi-token decode (`8` + `12` tok/fence) with `State[1]` post-EOS early exit | [`engine/shaders/dec_attn.comp`](engine/shaders/dec_attn.comp), [`dec_attn_reduce_quant.comp`](engine/shaders/dec_attn_reduce_quant.comp), [`engine/model/graph_decoder.c`](engine/model/graph_decoder.c) | On `300–1000+ GB/s` dGPUs, raise `batch` (`16–32` tok/fence) and `num_splits` (`16–32`) to eliminate host fence bubbles and saturate SMs. |
| **Host Dispatch & Memory** | 4096-entry persistent `VkDescriptorSet` cache, double-buffered async command buffers, 4-layer WDDM-safe flush slicing, 10-thread zero-copy UMA load vs 32 MiB discrete staging ring | [`engine/vk/vk_dispatch.c`](engine/vk/vk_dispatch.c), [`engine/vk/vk_mem.c`](engine/vk/vk_mem.c) | On PCIe dGPUs, ping-pong `64–128 MiB` staging buffers for faster cold load; enable multi-threaded `>35s` Mel prefetch (`!is_uma`). |
| **Frontend UX Latency Hiding** | Binary UDS IPC (`0.3–0.7 ms`), in-speech adaptive VAD + background `ct2vk` overlap, speculative short-speech preview, single-shot global LLM consolidation, focus-guarded verified paste, non-focusing QML HUD | [`frontend/pipeline.c`](frontend/pipeline.c), [`frontend/postprocess.c`](frontend/postprocess.c), [`frontend/client.c`](frontend/client.c), [`frontend/hud/`](frontend/hud/) | Adapt only 3 desktop hooks (`capture_start`, `focused_window`, `clipboard`/`paste_into`) in `frontend/client.c` to port to GNOME/KDE/macOS/Windows. |

### Hand This Directly to Your AI Coding Agent

Clone the repo on your target GPU machine and paste the kickoff prompt from **[`docs/GPU_OPTIMIZATION_PLAYBOOK.md`](docs/GPU_OPTIMIZATION_PLAYBOOK.md)** into Claude Code, Codex, Antigravity, or Cursor:

> Read `README.md`, `docs/ARCHITECTURE.md`, and `docs/GPU_OPTIMIZATION_PLAYBOOK.md`. Measure my GPU with `./build/ct2vk info`, `./build/vk_bench`, and `verify_m3_e2e.py`, identify my active Roofline bottleneck, prototype candidate kernel/dispatch optimizations in `bench/` (256 MiB cold-cache ring + numerical parity) while respecting all documented dead-ends, integrate behind capability probes in `engine/vk/vk_ctx.c` without breaking the pure Vulkan 1.3 fallback, and verify `0.00%` drift across `verify_m3_e2e.py` and `verify_m4_service.py`.

See **[`docs/GPU_OPTIMIZATION_PLAYBOOK.md`](docs/GPU_OPTIMIZATION_PLAYBOOK.md)** for the full vendor tuning matrix (NVIDIA / AMD / Intel dGPU / Metal/CUDA), register-spill workflow, verified dead-ends, and exact 6-step agent loop.

---

## Quick Start — Core Engine (`ct2vk`)

### 1. Build (Linux)

Requires a C11 compiler (`gcc`/`clang`), `cmake`, `ninja`, `glslangValidator`, `libvulkan`, and Khronos `Vulkan-Headers` in `third_party/vulkan-headers`:

```bash
git clone --depth 1 https://github.com/KhronosGroup/Vulkan-Headers.git third_party/vulkan-headers
cmake -B build -G Ninja
cmake --build build
```

This builds:
- `build/ct2vk` — standalone CLI & HTTP/UDS server (`381 KB`)
- `build/libct2vk.so` / `build/libct2vk_core.a` — pure C11 library exporting strictly the 10 `CT2VK_API` symbols in [`include/ct2vk.h`](include/ct2vk.h)
- `build/vk_bench` — standalone cold-cache Vulkan hardware Roofline microbenchmark suite

### 2. Convert Official Weights to `.ct2vk` (One-Time Offline Step)

Python is only needed once to pack Hugging Face weights into the deterministic `.ct2vk` single-file format (`~1.254 GB`):

```bash
uv run --project python python tools/convert_ct2vk.py \
  --model-dir /path/to/CohereLabs/cohere-transcribe-2.0 \
  --output data/models/cohere-transcribe-2.0-q4g32.ct2vk
```

### 3. CLI Usage

```bash
# Inspect detected Vulkan 1.3 GPUs, UMA vs Discrete mode, and optional CoopMat/BF16 support
./build/ct2vk info

# Transcribe a 16 kHz mono WAV file (plain text or JSON)
./build/ct2vk transcribe -m data/models/cohere-transcribe-2.0-q4g32.ct2vk -l auto input.wav
./build/ct2vk transcribe -m data/models/cohere-transcribe-2.0-q4g32.ct2vk -l zh --json input.wav

# Clean vs verbatim style (--verbatim is default)
./build/ct2vk transcribe -m data/models/cohere-transcribe-2.0-q4g32.ct2vk -l en --clean input.wav

# Benchmark end-to-end RTF and decoder throughput
./build/ct2vk bench -m data/models/cohere-transcribe-2.0-q4g32.ct2vk --wav input.wav -l en
```

Supported language codes (`-l`): `auto` (multilingual) plus all 14 official languages (`ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh`). Audio longer than 35 seconds is automatically split at official energy valleys and stitched seamlessly.

### 4. Local Service (OpenAI HTTP + Binary UDS + Idle Unload)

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

- `POST /v1/audio/transcriptions` accepts `multipart/form-data` (`file`, `language`, `response_format` in `json|text|verbose_json`, `style` in `verbatim|clean`) or raw `audio/wav` / `application/octet-stream` body with query params.
- Handles `Expect: 100-continue` immediately and recovers automatically from `VK_ERROR_DEVICE_LOST` (GPU reset / suspend-resume).

#### Binary UDS Protocol (Sub-Millisecond IPC)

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

---

## Quick Start — Desktop Dictation Frontend & QML HUD ([`frontend/`](frontend/))

The bundled [`frontend/`](frontend/) (`ct2vk-dictate`) turns `ct2vk serve` into a zero-friction, IME-safe desktop push-to-talk dictation experience:

```text
Hold Right Alt (F13) ─► ct2vk-dictate daemon (PipeWire PCM16LE + 25 Hz HUD meter)
                          ├─ Adaptive VAD + background ct2vk UDS overlap (0.3–0.7 ms IPC)
                          ├─ Speculative short-speech pause preview
                          └─ Release ─► tail ASR ─► optional single-shot global LLM polish
                                      ─► verified wl-copy/wl-paste ─► focus-guarded Ctrl+V / Ctrl+Shift+V
```

```bash
# Build & run C11 unit tests
make -C frontend test

# Run fully offline headless regression tests (built-in mock ct2vk UDS + inert desktop stubs)
python3 frontend/test_batch_headless.py
python3 frontend/test_batch_headless.py --focus-change
python3 frontend/test_batch_headless.py --stale-clipboard
```

See [`frontend/README.md`](frontend/README.md) and [`frontend/DESIGN.md`](frontend/DESIGN.md) for installation (`./frontend/install.sh`), Omarchy/Quickshell QML HUD details, Hyprland keybindings, and how to adapt the 3 desktop hooks to GNOME, KDE, macOS, or Windows.

---

## Verification Suites

```bash
# M1: Format, SHA-256, WAV/Mel parity, >35s chunker, SPM tokenizer
uv run --project python python tools/verify_m1_parity.py

# M3: Zero-PyTorch 11-clip + >35s public-ABI E2E accuracy & speed suite
uv run --project python python tools/verify_m3_e2e.py \
  --model data/models/cohere-transcribe-2.0-q4g32.ct2vk

# M4: Live libct2vk.so ctypes ABI, CLI, OpenAI HTTP, UDS binary IPC, idle unload/reload & SIGTERM
python3 tools/verify_m4_service.py

# Frontend: C self-tests + offline headless integration + offscreen QML HUD verification
make -C frontend test
python3 frontend/test_batch_headless.py
python3 -B frontend/test_hud_render.py  # Requires Quickshell + Omarchy shell kit
```

---

## Repository Layout

- [`include/ct2vk.h`](include/ct2vk.h) — Public pure-C11 ABI (`libct2vk`).
- [`engine/pal/`](engine/pal/) — Strict OS abstraction layer (`pal_linux.c`, reserved `pal_win32.c`); zero OS headers outside this directory.
- [`engine/format/`](engine/format/) — `.ct2vk` v1 binary loader, SHA-256 verifier, 256-byte alignment & SWAR contract checks.
- [`engine/audio/`](engine/audio/) — Zero-dependency WAV parser, multi-threaded FP64-accurate Log-Mel spectrogram, and official `>35s` energy-valley chunker.
- [`engine/tokenizer/`](engine/tokenizer/) — Embedded SentencePiece decoder & chunk stitcher.
- [`engine/vk/`](engine/vk/) — Vulkan 1.3 device selector, CoopMat/subgroup capability probe, multi-slab UMA/discrete memory pool, persistent descriptor cache, and async sliced dispatcher.
- [`engine/shaders/`](engine/shaders/) — 23 GLSL 460 Vulkan 1.3 compute shaders (compiled at build time into embedded C SPIR-V headers).
- [`engine/model/`](engine/model/) — 48-layer Conformer Encoder, 8-layer GQA Decoder with FP16 KV cache & batched decode, and `ct2vk_*` public API.
- [`cli/`](cli/) — Standalone `ct2vk` CLI (`info`/`transcribe`/`bench`/`serve`) + OpenAI HTTP & binary UDS server.
- [`frontend/`](frontend/) — Native C11 push-to-talk dictation daemon (`ct2vk-dictate`), VAD overlap pipeline, optional global LLM post-processing, Omarchy/Quickshell QML HUD & bar icon, systemd templates, and offline/offscreen test suites.
- [`docs/GPU_OPTIMIZATION_PLAYBOOK.md`](docs/GPU_OPTIMIZATION_PLAYBOOK.md) — Agent-executable GPU porting & optimization manual (Roofline method, vendor tuning matrix, dead-ends, kickoff prompt).
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Complete v1 technical specification and `.ct2vk` binary format contract.
- [`docs/RESEARCH_AND_DIRECTION.md`](docs/RESEARCH_AND_DIRECTION.md) — Initial hardware Roofline and quantization sweep record.
- [`bench/`](bench/) & [`results/`](results/) — Cold-cache hardware microbenchmark suite (`vk_bench`) and recorded measurements.
- [`tools/`](tools/) — Offline `.ct2vk` converter (`convert_ct2vk.py`), SPIR-V header generator (`spv_to_header.py`), and M1–M4 verification suites.
- [`packaging/ct2vk.service`](packaging/ct2vk.service) — `systemd --user` service template.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE). Model weights (`CohereLabs/cohere-transcribe-2.0`) are distributed separately by Cohere Labs under Apache-2.0.
