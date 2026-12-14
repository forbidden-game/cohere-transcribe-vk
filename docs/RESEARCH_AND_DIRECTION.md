# Project Direction, Measured Findings & Next-Session Handoff

> **Date:** 2026-12-14  
> **Superseded by:** [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) (v1 architecture decisions locked and verified via `W4A8_G32` benchmarks & 11-clip accuracy check).  
> **Scope of this document:** Historical record of the initial hardware & model measurements and open questions prior to locking v1 architecture.

---

## 1. Vision & Direction (Big Picture)

We want to build and open-source an **out-of-the-box local ASR inference engine and service** for [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Apache 2.0), specifically crafted for the **Linux + Mesa Vulkan 1.3+ + Intel Core Ultra / Arc unified-memory** hardware/software stack — so anyone running on this hardware/OS stack can install and use it out of the box with zero CUDA / oneAPI / Python runtime dependencies.

### Target Use Case
- **Primary workload:** Desktop real-time dictation / voice input (interactive single-utterance transcription, mostly 2–20s, occasionally longer up to ~40–100s; not high-concurrency server batching).
- **Engineering standards:**
  - Clean modular architecture with strict separation of concerns.
  - Strict Git discipline (Conventional Commits, atomic commits, `-Wall -Wextra -Werror`, zero secrets/personal recordings or build artifacts committed).
  - Data-driven optimization: measure real hardware Roofline and real quantization drift before committing to a format or kernel.

---

## 2. Verified Hardware & Model Findings

Everything below was **directly measured or parsed** on the target workstation (`ThinkPad T14p Gen 3`, Arch Linux / Omarchy, Mesa `26.3.1` ANV).

### 2.1 Target Hardware Profile

| Component | Measured Specification |
| :--- | :--- |
| CPU | Intel Core Ultra 9 285H: 6 P-cores (5.4 GHz) + 8 E-cores (4.5 GHz) + 2 LP-E cores (2.5 GHz); ISA: `avx2, fma, f16c, avx_vnni` (no AVX-512 / AMX / BF16) |
| GPU | Intel Arc Pro 140T (Arrow Lake-P, Xe-LPG+, 8 Xe-cores w/ XMX), 2350 MHz boost, Mesa 26.3.1 ANV, Vulkan 1.4.363 |
| Memory | 30 GiB unified RAM; Vulkan single heap `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT` (`23.12 GiB` size, `11.85 GiB` budget); `maxComputeSharedMemorySize = 48 KiB` |
| Hardware Matrix Modes (`vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`) | Exactly 4 subgroup-scope modes: `8×8×16 F16→F32`, `8×8×16 BF16→F32`, `8×8×32 I8→I32`, `8×8×32 U8→I32`; plus `DP4A` (`dotPacked4x8EXT`) |
| Sustained Streaming Read Bandwidth | CPU OpenMP STREAM (512 MiB): `42.99 GB/s` read / `31.87 GB/s` copy<br>GPU Vulkan (256 MiB): **`63–69 GB/s`** read / `55–65 GB/s` copy (`HOST_COHERENT` ≈ `HOST_CACHED`) |

### 2.2 Arc 140T Vulkan Microbenchmark Findings (`bench/`, `results/arc140t_microbench.csv`)

All 10 compute shaders passed CPU numerical verification (`max_abs_err <= 5e-6` for BF16/W8A16/W8A8/GEMVs; RTZ vs RNE rounding diff `0.37%` for W4A16) and used **256 MiB rotating weight ring buffers** to prevent false L2 cache hits.

Key hardware truths discovered via `INTEL_DEBUG=cs` disassembly + GPU hardware timestamps:
1. **ANV emits real hardware `dpas.8x8` systolic matrix instructions** for both `BF16` and `INT8`.
2. **Register spills kill CoopMat throughput:** Default `GRF = 128` in ANV; `2×2` accumulators with unrolled `BK = 64` caused `51–145` spills/fills per loop (`0.3–0.6 TFLOPS`). Reducing accumulator pressure to `1×2` eliminated spills completely (`0:0 spills:fills`).
3. **Never use `gl_CooperativeMatrixLayoutColumnMajor` for weights:** Pre-transposing weights offline to **`RowMajor [K, N]`** (and `[K, N/8]` for W4) gave an immediate **3×–5× speedup** over `ColumnMajor`.
4. **Decoder `M=1` Subgroup GEMV (`8 layers + LM Head`, cold-cache streaming):**
   - `BF16 GEMV` (already saturates `67 GB/s` on LM Head): **`4.54–5.16 ms/tok`** (`194–220 tok/s`, 100 tok ≈ `454–516 ms`)
   - `W8A16 GEMV`: **`3.34 ms/tok`** (`300 tok/s`, `1.55×`)
   - `W4A16 G64 GEMV`: **`2.60–2.79 ms/tok`** (`359–385 tok/s`, `1.85×`)
   - **`W4A8 DP4A GEMV`**: **`2.28 ms/tok`** (`439 tok/s`, **`2.27×`** faster than BF16)
5. **Encoder 48-layer Core GEMMs (initial `BM=16/32` shaders, cold-cache streaming):**
   - **Short audio (`2s`, `M=25`):** `W8A16` (`100.5 ms`) and `W4A16 G64` (`111.9 ms`) already run **~20×+ faster than PyTorch CPU** (`~2–4s`).
   - **Medium/long audio (`20s–35s`, `M=250–438`):** `W8A8` (`8×8×32` INT8 CoopMat) leads (`1.39×–3.14×` vs same-tile BF16), and dynamic per-token activation quantization adds only `2–10 ms` total across all 48 layers.
   - **Further optimization headroom:** Current `BM=16, BK=16` shaders still have high barrier ratio and low M-reuse; tuning zero-spill `BM=32/64, BK=32` tiles with packed SLM stores should push Encoder throughput significantly higher.
6. **Laptop thermal/TDP throttling is real:** Sustained back-to-back long-audio dispatches showed throughput tapering from ~1.4 to ~0.9 TFLOPS, making memory-traffic / energy reduction (`J / audio-sec`) practically valuable even when RAM capacity (30 GiB) is plentiful.

### 2.3 Exact Model Manifest & Outlier X-Ray (`python/inspect_manifest.py`, `results/tensor_manifest.json`)

Parsed directly from `CohereLabs/cohere-transcribe-2.0` (`model.safetensors`, `1,827` tensors, **`2,147.30 M` params**, `4.295 GB` BF16):

| Component | Params (M) | Share | BF16 Size | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `encoder.ffn.{gate,up,down}` (48L × 2 SwiGLU) | 1,416.44 | **65.96%** | 2,832.9 MB | Largest compression target |
| `encoder.self_attn.{qkv,out}` (48L) | 314.63 | 14.65% | 629.3 MB | 8 heads, `head_dim=160`, QK-Norm + RoPE |
| `encoder.conv.{pw1,pw2}` (48L) | 236.11 | 11.00% | 472.2 MB | Standard `1×1` GEMMs |
| `decoder.{ffn,self_attn,cross_attn}` (8L) | 134.22 | 6.25% | 268.4 MB | GQA 8Q/4KV, `head_dim=128`; Cross-KV cached once |
| `decoder.embed_lmhead` (tied, vocab 16,384) | 16.78 | 0.78% | 33.6 MB | Single tensor |
| `aux_ctc` (L8 80ms CTC + L24 10ms Boundary) | 21.24 | 0.99% | 42.5 MB | Only needed for word timestamps / forced alignment |
| `encoder.pre_encode` (Conv2D + out proj) | 5.38 | 0.25% | 10.8 MB | Sensitive acoustic frontend — keep BF16 |
| `encoder_bridge` (`1280 → 1024`) | 1.31 | 0.06% | 2.6 MB | Bridges Encoder to Decoder cross-attention |
| `encoder.conv.dw` + `bn` + all `norm` / `qk_norm` | 1.15 | 0.05% | 2.3 MB | Fold 48 `BatchNorm` into `depthwise_conv` offline; FP32 norm reduction |

Key structural facts verified from `transformers 5.27.1` source (`cohere_asr_v2`):
- **All core GEMM `K` dims (`1024, 1280, 3072, 3840, 4096`) are divisible by 32, 64, and 128** — zero K-tail handling needed for `8×8×32` INT8 CoopMat or `G32`/`G64`/`G128` group quantization.
- **Activation outlier X-ray from `fp8_scales.safetensors` (432 scalars):**
  - **100% of the top 18 activation outliers are in `feed_forward{1,2}.down_proj`** (median `~75`, P90 `~1,150`, max **`22,644.18`** at Layer 45 and `2,460–5,281` at Layers 5–10).
  - All other projections (`qkv`, `gate`, `up`, `o`, `pw1`) have tame activations (median `2.1–8.8`, max `13.5–30.7`).
  - Because SwiGLU computes `SiLU(x W_g) * (x W_u) @ W_d`, diagonal channel smoothing `s` can be absorbed **mathematically identically offline** into `up_proj` (`/ s`) and `down_proj` (`* s`) with **zero runtime overhead**.
- **Exact frontend & decoding details verified:**
  - Mel frontend: 16 kHz mono, `dither=1e-5` (seeded by sample length), `preemphasis=0.97`, `n_fft=512`, `win_length=400` (`hann_window(..., periodic=False)`), `hop_length=160`, Slaney 128-bin filterbank, `log(mel + 2^-24)`, per-utterance mean/std norm (`eps=1e-5`).
  - Long-audio (>35s) energy split: 5s lookback window with 1600-sample RMS minimum search (`_split_audio_chunks_energy`).
  - `rms_norm_eps = 2.44140625e-10` (`1e-6 / 4096`).
  - Macaron Conformer FFN residual scale = `0.5`.
  - Exact Decoder prompt token IDs:
    - `zh/clean`: `[13764, 7, 4, 5, 222, 50]` | `zh/verbatim`: `[13764, 7, 4, 5, 221, 50]`
    - `en/clean`: `[13764, 7, 4, 5, 222, 62]` | `en/verbatim`: `[13764, 7, 4, 5, 221, 62]`
    - `auto/clean`: `[13764, 7, 4, 5, 222, 21]` | `auto/verbatim`: `[13764, 7, 4, 5, 221, 21]`
    - `eos_token_id = 3`, `pad_token_id = 2`, `bos_token_id = 4`.
- **PyTorch CPU thread affinity tip:** Pinning to P+E cores (`taskset -c 0-13 OMP_NUM_THREADS=14`, avoiding the 2 slow 2.5 GHz LP-E cores) accelerates PyTorch CPU BF16 reference runs from ~1.5× to **~4.6× real-time** (~8.5s for 39.6s audio).

### 2.4 Offline Quantization & 10ms Alignment Sweep (`python/quant_sweep.py`, `results/quant_sweep.json`)

Evaluated across 7 public regression clips (Mandarin short/med/10dB-noisy, English short/disfluency/29.3s 50-word FLEURS, 24.3s Mandarin+English code-switch). **Caveat:** 7 clips is a small initial probe; broader evaluation is recommended before locking a final aggressive 4-bit profile.

| Config | Est. Size | zhCER | enWER | MixMER | Noisy | Drift vs BF16 | Align sMAE | Align P95 | F1@10ms | F1@20ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BF16_reference` | 4.29 GB | 5.88% | 0.00% | 7.27% | 0.00% | 0.00% | 0.0 ms | 0.0 ms | 100.0% | 100.0% |
| `W8A16_all_core` | 2.20 GB | 5.88% | 0.00% | 7.27% | 0.00% | **0.00%** | 0.1 ms | 2.7 ms | 98.1% | 100.0% |
| `W8A8_naive_enc` | 2.20 GB | 5.88% | 0.00% | 7.27% | 0.00% | 0.00% | 1.1 ms | 15.6 ms | 96.3% | 98.1% |
| `W8A8_smooth_swiglu` | 2.20 GB | 5.88% | 0.00% | 7.27% | 0.00% | **0.00%** | 0.5 ms | 11.6 ms | 96.1% | 97.9% |
| `W6_G64_all_core` | 1.73 GB | 8.82% | 0.00% | 7.27% | 0.00% | 0.56% | 1.6 ms | 10.1 ms | 95.7% | 97.5% |
| `W5_G64_all_core` | 1.47 GB | 8.82% | 0.00% | 7.27% | 0.00% | 0.56% | 1.8 ms | 13.0 ms | 94.8% | 98.2% |
| `W4_G64_dec_only` | 4.10 GB | 8.82% | 0.00% | 7.27% | 0.00% | 0.56% | 0.0 ms | 0.0 ms | 100.0% | 100.0% |
| `W4_G64_all_RTN` | 1.21 GB | 8.82% | 0.00% | 7.27% | 0.00% | 0.56% | 4.7 ms | 32.4 ms | 86.5% | 93.3% |
| `W4_G32_all_RTN` | 1.27 GB | 5.88% | 0.00% | 7.27% | 0.00% | **0.00%** | 3.9 ms | 29.9 ms | 87.1% | 93.6% |
| `W4_G64_all_MSEclip` | 1.21 GB | 11.76% | 0.00% | 7.27% | 0.00% | 1.12% | 2.3 ms | 23.1 ms | 95.7% | 96.6% |
| `MixB (L0-23 W8 + L24-47 FFN W4 + DecW4)` | 1.83 GB | 8.82% | 0.00% | 7.27% | 0.00% | 0.56% | 0.2 ms | 4.1 ms | 97.5% | 99.3% |

Additional qualitative sanity check (not stored in repo for privacy):
- Tested 1 real 39.6s conversational Mandarin utterance (~160 chars) comparing cloud `qwen-audio-3.1-asr-flash` vs local `Cohere 2.0` (`BF16`, `W8A16`, `W4_G32`, `W4_G64`): all four Cohere precision levels produced **0.00% drift from BF16**, and matched Qwen word-for-word except ITN formatting (`一百` vs `100`) and punctuation width.
- Independent quantization architecture review via OMP (`openai-codex/gpt-6.3-astra`) also emphasized:
  1. Decouple **file container**, **quantization math**, and **GPU physical layout** (avoid GGUF super-block runtime layouts, but do NOT dismiss low-bit quantization).
  2. Separate **Encoder GEMM** (`RowMajor` CoopMat) and **Decoder `M=1` GEMV** (`Subgroup GEMV` / `DP4A`) kernels and layouts — Decoder repeated reads can exceed 50% of end-to-end DRAM traffic.
  3. If 10ms alignment (`aux_ctc`) is ever enabled, Encoder Layers 0–23 must stay at W8/BF16 because Layer 8 feeds 80ms CTC and Layer 24 feeds the 10ms boundary head.

---

## 3. Open Design Questions (To Discuss & Decide Next)

These decisions are **intentionally left open** for the next session in this repository:

1. **Implementation language:** Strong leaning toward **pure C11/C17 + GLSL Compute Shaders** (zero `libstdc++`, native Vulkan C API, clean static embedding into C desktop tools like `eipi10-asr`, embedded SPIR-V headers), vs minimal C++20. Confirm final choice.
2. **Feature scope for v1:**
   - Whether to omit 10ms word-level timestamps & forced alignment (`aux_ctc`) in v1 (keeping architecture extensible to add it later).
   - Whether to include >35s energy-valley chunking in v1 (observation from user's recent 100 local dictation utterances: median `11.4s`, P75 `22.7s`, P95 `45.7s`, **11/100 > 35s**, max `102.3s`).
   - Whether to support `cohere-transcribe-2.0-nano` (450M) via the same engine/format.
3. **Out-of-the-box service architecture:**
   - Which interfaces to expose in v1: OpenAI-compatible HTTP (`POST /v1/audio/transcriptions`, `GET /health`), low-latency Unix Domain Socket (raw 16kHz PCM in → JSON out), CLI (`transcribe` / `serve` / `info`), and/or embeddable C library (`libct2vk.a` + `ct2vk.h`).
   - Request concurrency policy (e.g., single serialized GPU queue for predictable low latency and bounded VRAM), audio input formats (`PCM16LE`, `WAV`, `Ogg/Opus`?), and packaging (`systemd --user`, Arch `PKGBUILD`).
4. **Custom `.ct2vk` weight format & default quantization profile:**
   - Candidate formats to support cleanly: `BF16` (validation baseline), `I8_SYM_CHANNEL` (`W8A16` & `W8A8_smooth`), and `I4_SYM_G32`/`G64` (`W4A16` / `W4A8 DP4A`).
   - Whether to run a larger Mandarin/code-switch accuracy check before setting `W4_G32` vs `W8A16` / `W8A8_smooth` as the default open-source profile.
5. **Hardware portability scope:**
   - Focus v1 strictly on Intel Arc (`VK_KHR_cooperative_matrix` + `VK_KHR_shader_bfloat16`), or also include an `FP16` CoopMat fallback path for AMD RDNA3/4 and NVIDIA Vulkan GPUs.
6. **Open-source metadata:**
   - Final repo/binary name (`cohere-transcribe-vk` / `ct2vk`), license (Apache-2.0 recommended to match upstream weights), and how users obtain `.ct2vk` weights (local converter script vs pre-converted Hub release).
