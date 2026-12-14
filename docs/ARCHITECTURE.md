# cohere-transcribe-vk — Architecture Specification (v1)

> **Status:** Locked v1 architecture blueprint, grounded in measured hardware benchmarks (`results/arc140t_microbench.csv`), exact checkpoint manifest (`results/tensor_manifest.json`), and 11-clip quantization verification (`results/w4a8_g32_verify.json`).

---

## 1. Mission, Positioning & Scope

### 1.1 Official Positioning
An open-source, zero-dependency, out-of-the-box local speech-to-text inference infrastructure for the **`CohereLabs/cohere-transcribe-2.0`** model family (`2.0` 2.1B and `2.0-nano` 450M), targeting **all consumer GPUs with Vulkan 1.3**:

- **Hardware target:** Intel Core Ultra / Arc (Arrow Lake, Lunar Lake, Battlemage, Alchemist) prioritized for first-class tuning, while remaining natively compatible with **AMD RDNA** and **NVIDIA Vulkan** GPUs via standard Vulkan 1.3 compute primitives.
- **OS parity:** **Linux and Windows hold equal architectural status.** Core engine, compute shaders, C ABI, and `.ct2vk` weight files contain **zero OS-specific or vendor-specific lock-in**.
- **Bring-up order:** v1 is implemented, tuned, and end-to-end verified on **Linux (Intel Arc 140T / Mesa ANV)** first; Windows support is cleanly isolated behind the Platform Abstraction Layer (`engine/pal/pal_win32.c` stub reserved in v1, to be filled and verified on Windows hardware next).

### 1.2 v1 Feature Scope (Intentional Discipline)

| In Scope for v1 (Daily Production Use) | Explicitly Deferred (Post-v1) |
| :--- | :--- |
| Complete transcription for `cohere-transcribe-2.0` (and architecture-driven support for `2.0-nano`) | 10ms word-level timestamps & forced alignment (`aux_ctc`, L8/L24 hooks) |
| Multilingual (`auto` + all official language tokens) & style (`clean` / `verbatim`) | Multi-codec audio decoding (`FLAC`, `MP3`, `Ogg/Opus`) |
| `>35s` official energy-valley long-audio chunking & stitching | Token-by-token streaming output & mid-flight cancellation |
| Input formats: `16 kHz mono PCM16LE / FP32` + standard `16 kHz mono WAV` | High-concurrency server batching / multi-GPU scheduling |
| **Library-first C11 ABI** (`libct2vk` + `ct2vk.h`), **CLI** (`transcribe` / `serve` / `info` / `bench`), **OpenAI-compatible local HTTP server** + **UDS raw PCM endpoint** | Windows `pal_win32.c` runtime validation & installer packaging |

---

## 2. Verified Hardware & Quantization Foundation

### 2.1 The Greatest-Common-Denominator Breakthrough: Pure Vulkan 1.3 `W4A8_G32 DP4A`

Microbenchmarking on the target Intel Arc Pro 140T (`Mesa 26.3.1 ANV`, `68.6–69.6 GB/s` streaming DRAM read) uncovered a decisive architectural win: **a zero-spill (`0:0`) pure Vulkan 1.3 core `W4A8_G32 DP4A` kernel outperforms `BF16`, `W8A8`, and `W4A8` Cooperative Matrix shaders by ~2× while requiring ZERO `VK_KHR_cooperative_matrix` and ZERO `VK_KHR_shader_bfloat16` extensions.**

#### Encoder 48-Layer Core GEMMs (`bench/shaders/gemm_w4a8_g32_dp4a.comp`, cold-cache 256 MiB ring)

| Audio (`M`) | `BF16 CoopMat` | `W8A8 CoopMat (+q)` | `W4A8_CM32 1×1 (+q)` | **`W4A8_G32 DP4A (+q)`** | Speedup vs BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **2s (`25`)** | 133.9–151.8 ms | 121.7–155.4 ms | 168.1 ms | **`86.7–109.7 ms`** | **1.4–1.5×** |
| **5s (`63`)** | 180.4–317.8 ms | 182.3–316.8 ms | 231.5 ms | **`119.5–127.3 ms`** | **1.5–2.5×** |
| **10s (`125`)** | 309.4–342.2 ms | 313.8–369.6 ms | 316.0 ms | **`171.7–179.4 ms`** | **1.8–1.9×** |
| **15s (`188`)** | 429.0–490.9 ms | 413.2–632.8 ms | 479.2 ms | **`225.7–267.3 ms`** | **1.8–1.9×** |
| **20s (`250`)** | 555.9–693.9 ms | 521.2–556.3 ms | 510.2 ms | **`266.3–370.1 ms`** | **1.9–2.1×** |
| **35s (`438`)** | 916.6–1184.3 ms | 803.1–1105.2 ms | 916.4 ms | **`434.7–473.0 ms`** (`3.80–4.04 TOPS`) | **2.1–2.5×** |

*(Ranges reflect cool vs back-to-back thermally warmed laptop runs on ThinkPad T14p Gen 3; `INTEL_DEBUG=cs` confirmed `0:0 spills:fills` on `gemm_w4a8_g32_dp4a.comp` (`SIMD8`, 686 insns) and `gemv_w4a8_g32_dp4a.comp` (`SIMD16`, 101 insns).)*

#### Decoder `M=1` Core GEMVs (8 Layers + LM Head, cold-cache streaming)

| Kernel | `LM Head` Bandwidth | Per-Token Latency | Throughput | 100 Tokens | Speedup vs BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `BF16 GEMV` | 69.7 GB/s | 4.40–4.42 ms/tok | 227 tok/s | 440 ms | 1.00× |
| `W8A16 GEMV` | 64.8–65.6 GB/s | 2.95–3.36 ms/tok | 297–340 tok/s | 295–336 ms | 1.31–1.50× |
| `W4A8 G64 DP4A` (bit-shift) | 46.5–50.1 GB/s | 2.14–2.52 ms/tok | 397–467 tok/s | 214–252 ms | 1.75–2.06× |
| **`W4A8 G32 SWAR`** (`uvec4`) | **66.2–66.6 GB/s** | **1.60–1.82 ms/tok** | **549–627 tok/s** | **160–182 ms** | **2.42–2.77×** |

With Decoder 8 layers in `W4A8_G32 SWAR` (`~1.45 ms/tok`) + `lm_head` in `W8A8 DP4A` (`~0.26 ms/tok`), projected Decoder speed is **`~1.71 ms/tok` (`~585 tok/s`)**.

**Cross-OS & Cross-GPU Consequence:** Because `GL_EXT_integer_dot_product` (`dotPacked4x8EXT`) + `float16_t` + subgroup arithmetic are **Vulkan 1.3 core capabilities**, the exact same peak-performance kernels run across Linux Mesa ANV, Windows Intel `igvk64.dll` (completely avoiding Windows Intel CoopMat TDR crashes), AMD RADV/Adrenalin, and NVIDIA Vulkan with zero vendor-specific shader forks.

### 2.2 Verified 11-Clip Quantization Accuracy (`results/w4a8_g32_verify.json`)

Evaluated across all **11 clips** in `results/bf16_reference.json` (Mandarin short/medium/29.6s long concat, English short/disfluency/29.3s FLEURS, 24.3s zh-en code-switch, 10dB noisy Mandarin, 29.3s 10dB noisy English; 301 total reference units):

| Config | Est. Size (w/o `aux_ctc`) | zhCER | enWER | MixMER | Noisy | AllER | Drift vs BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BF16_reference` | 4.25 GB | 9.62% | 0.00% | 7.27% | 0.00% | 4.71% | `0.00% (0/301)` |
| `W4A8_G32_nosmooth_lmQ4` | 1.21 GB | 9.62% | 1.28% | 7.27% | 0.00% | 5.05% | `0.33% (1/301)` |
| `W4A8_G32_smooth050_lmF16` | 1.23 GB | 12.50% | 0.00% | 7.27% | 0.00% | 5.72% | `1.00% (3/301)` |
| **`W4A8_G32_nosmooth_lmW8`** | **`1.22 GB`** | **`9.62%`** | **`0.00%`** | **`7.27%`** | **`0.00%`** | **`4.71%`** | **`0.00% (0/301)`** |
| **`W4A8_G32_nosmooth_lmF16`** | **`1.23 GB`** | **`9.62%`** | **`0.00%`** | **`7.27%`** | **`0.00%`** | **`4.71%`** | **`0.00% (0/301)`** |

**Key findings locked into v1:**
1. **Do NOT apply SmoothQuant to `Q4_G32`:** Scaling outlier channels in `down_proj` by `s = 50–1000×` blows up one channel inside each 32-element 4-bit group and crushes the other 31 channels to zero (`0.00% → 1.00–1.66%` drift). Calibration-free **data-free RTN `W4A8_G32`** achieves **0.00% drift (`0/301`)**!
2. **Keep `lm_head` at `W8` (per-channel INT8) and `embed_tokens` at `F16`:** Quantizing `lm_head` to 4-bit caused the single observed drift (`1/301`); keeping `lm_head` at `W8A8` (`16.8 MB`) eliminates it completely (`0/301`) while keeping Decoder throughput near `~585 tok/s`.

---

## 3. Software Architecture & Module Layout

Implementation language: **Pure C11 (`-std=c11 -Wall -Wextra -Werror`) + GLSL 460 Compute Shaders** compiled at build time into embedded C SPIR-V headers (zero `libstdc++`, zero runtime shader compiler, clean static/shared linking on GCC/Clang/MSVC).

```text
cohere-transcribe-vk/
├── include/
│   └── ct2vk.h                  # Stable C11 public ABI (Model / Session / Info / Error codes)
├── engine/
│   ├── pal/                     # Platform Abstraction Layer (~250 LOC total)
│   │   ├── pal.h                # mmap, mutex/thread, monotonic clock, TCP/UDS sockets
│   │   ├── pal_linux.c          # POSIX / Linux implementation (v1 verified)
│   │   └── pal_win32.c          # Win32 stub slot (reserved for Windows bring-up)
│   ├── vk/                      # Cross-vendor Vulkan 1.3 runtime
│   │   ├── vk_ctx.h / .c        # Instance/device init, capability probe (vk_caps), DEVICE_LOST recovery
│   │   ├── vk_mem.h / .c        # UMA zero-copy vs Discrete staging upload + static scratch Arena
│   │   └── vk_dispatch.h / .c   # Bounded cmd-buffer slicing (<50-100ms per submit for WDDM TDR & UI smoothness)
│   ├── format/
│   │   └── ct2vk_file.h / .c    # Single-file .ct2vk mmap parser, header/SHA-256 validation, tensor lookup
│   ├── audio/
│   │   ├── wav.h / .c           # Minimal RIFF/WAV 16kHz mono PCM16/F32 reader
│   │   ├── chunker.h / .c       # Official >35s energy-valley RMS chunker (5s lookback, 1600-sample window)
│   │   └── mel.h / .c           # PyTorch-exact 128-bin log-mel frontend (uses embedded fb + hann window)
│   ├── tokenizer/
│   │   └── spm.h / .c           # SentencePiece detokenizer + official language/style prompt builder
│   ├── model/
│   │   ├── graph_encoder.c      # Pre-encode Conv2D + 48L Macaron Conformer + encoder_bridge
│   │   ├── graph_decoder.c      # Cross-KV precompute + 8L GQA Transformer + W8A8 LM head + greedy loop
│   │   └── ct2vk_api.c          # Public API entrypoints & session lifecycle
│   └── shaders/                 # Embedded SPIR-V compute kernels (compiled via glslangValidator -> .h)
├── cli/
│   ├── main.c                   # CLI router: transcribe | serve | info | bench
│   └── server.c                 # OpenAI-compatible HTTP (/v1/audio/transcriptions, /health) + UDS raw PCM
├── tools/
│   ├── convert_ct2vk.py         # Deterministic safetensors -> .ct2vk converter (Q4_G32 default + F16 debug)
│   └── dump_layer_refs.py       # PyTorch intermediate layer reference dumper for bit-level C/Vulkan bring-up
├── tests/                       # C unit & numerical parity tests (Mel, Chunker, SWAR, Encoder, Decoder, E2E)
├── bench/                       # Existing hardware microbenchmark suite (kept intact)
└── python/                      # Existing offline research & accuracy verification scripts
```

### 3.1 Cross-OS & Cross-GPU Design Invariants
1. **Zero OS leakage outside `engine/pal/`:** No `<unistd.h>`, `<sys/mman.h>`, `<pthread.h>`, `<sys/socket.h>`, or `<windows.h>` anywhere outside `engine/pal/`.
2. **Vulkan 1.3 Core Capability Floor:**
   - Required: Vulkan 1.3, `shaderInt8`, `shaderFloat16`, `storageBuffer8BitAccess`, `storageBuffer16BitAccess`, `shaderIntegerDotProduct` (`integerDotProduct4x8BitPackedSignedAccelerated` or software-emulated fallback), `subgroupArithmetic`.
   - Optional (never required): `VK_EXT_memory_budget` (honored when present), `VK_KHR_cooperative_matrix`, `VK_KHR_shader_bfloat16` (logged in `ct2vk info`, not required by v1 Q4 kernels).
3. **Unified vs Discrete Memory (`vk_mem.c`):**
   - At init, probe memory types for `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`.
   - **UMA path (Intel Core Ultra / Arc iGPU, AMD APU):** Direct persistent-mapped zero-copy buffers (`memcpy` from `mmap`'d `.ct2vk` directly into device-local weight buffers, zero staging overhead).
   - **Discrete GPU path (Arc A/B-series, AMD/NV dGPU):** Reusable 32 MiB host-visible staging ring copies weights once at load time into `DEVICE_LOCAL` VRAM; per-utterance I/O (Mel input `<2 MB`, token output `<8 KB`) transfers through a tiny persistent staging slice.
   - **Static Scratch Arena:** All per-request activations, attention buffers, and Decoder KV cache live in one pre-allocated session arena (`<128 MiB` for max 35s chunk) — **zero per-request `vkAllocateMemory` calls**, preventing fragmentation and WDDM paging jitter.
4. **Bounded GPU Command Submission (`vk_dispatch.c`):**
   - Never submit all 48 Conformer layers in one monolithic `vkQueueSubmit`.
   - Flush in slices of **4–6 Encoder layers** (`~35–60 ms` per submit on 35s audio). This guarantees `<100 ms` GPU preemption latency — preventing **Windows WDDM 2-second TDR resets** AND keeping **Wayland/Windows desktop compositors smooth** during transcription.
5. **Resilience:** `VK_ERROR_DEVICE_LOST` surfaces cleanly as `CT2VK_ERR_DEVICE_LOST` and supports clean device/session rebuild without wedging `ct2vk serve`.

---

## 4. `.ct2vk` v1 Single-File Binary Container Specification

A single self-contained, little-endian, versioned binary file (`.ct2vk`) embeds **all hyperparameters, mel filterbank/window, tokenizer vocabulary, prompt table, and 256-byte-aligned tensors** so deployment requires exactly one model file and one binary.

### 4.1 File Layout

```text
+-------------------------------------------------------------------+ offset 0
| Header (512 bytes fixed, padded to 512B)                          |
|   magic[8]             = "CT2VK001"                               |
|   format_version       = 1 (uint32)                               |
|   flags                = bitmask (e.g. HAS_AUX_CTC=0)             |
|   quant_profile        = 1 (Q4_G32_LMW8) | 2 (F16_REF)            |
|   header_crc32 / payload_sha256[32]                               |
|   Encoder hyperparams  (n_layers=48, d_model=1280, n_heads=8,     |
|                         d_ff=3840, conv_k=9, sub_ch=256,          |
|                         sub_factor=8, n_mels=128, rms_eps,        |
|                         rope_theta=10000.0, ffn_res_scale=0.5)    |
|   Decoder hyperparams  (n_layers=8, d_model=1024, n_heads=8,      |
|                         n_kv_heads=4, head_dim=128, d_ff=3072,    |
|                         vocab_size=16384, max_pos=4096,           |
|                         pad=2, eos=3, bos=4, start=13764,         |
|                         rms_eps, rope_theta=10000.0)              |
|   Mel frontend params  (sample_rate=16000, n_fft=512, win=400,    |
|                         hop=160, preemph=0.97, dither=1e-5,       |
|                         log_zero_guard=2^-24, max_chunk_s=35.0)   |
|   Section offsets/sizes: meta_offset, meta_size,                  |
|                          tensor_dir_offset, tensor_count,         |
|                          data_offset (256B aligned)               |
+-------------------------------------------------------------------+ meta_offset
| Metadata Blob (Tokenizer pieces + Prompt Table)                   |
|   - Vocab table: vocab_size entries of (uint16 byte_len, UTF-8)   |
|     + special/control token flags                                 |
|   - Language prompt table: N entries of (lang_code[8],            |
|     clean_prompt_len, clean_ids[8], verbatim_prompt_len,          |
|     verbatim_ids[8])                                              |
+-------------------------------------------------------------------+ tensor_dir_offset
| Tensor Directory (tensor_count x 128-byte fixed entries)          |
|   name[64]             # Canonical short tensor key               |
|   dtype                # CT2VK_DTYPE_* enum (uint32)              |
|   ndim                 # 1..4 (uint32)                            |
|   shape[4]             # Logical dimensions (uint32[4])           |
|   data_offset          # Byte offset relative to file start (256B)|
|   data_bytes           # Exact byte length of primary payload     |
|   scale_offset         # Byte offset of scale payload (0 if none) |
|   scale_bytes          # Byte length of scale payload             |
+-------------------------------------------------------------------+ data_offset (256B aligned)
| Raw Tensor Payloads (every tensor & scale array 256B aligned)     |
+-------------------------------------------------------------------+ EOF
```

> **Extensibility guarantee:** Because every tensor is indexed by canonical name and dtype in the directory, `cohere-transcribe-2.0-nano` (fewer layers/smaller dims), future `Q8` profiles, and future `aux_ctc` alignment weights fit the exact same `.ct2vk` v1 container without changing the binary format.

### 4.2 Tensor Dtypes & Bit-Level Packing Contracts

| Dtype Enum | Logical Shape | Physical Storage | Used For |
| :--- | :--- | :--- | :--- |
| `CT2VK_DTYPE_F32` (0) | Arbitrary | Standard little-endian `float32` | All `RMSNorm` / `qk_norm` weights, biases, `featurizer.fb` (`[128,257]`), `featurizer.window` (`[400]`), folded `conv.dw` + `bn` weights & biases |
| `CT2VK_DTYPE_F16` (1) | `[N, K]` or 4D | IEEE-754 `float16` | `pre_encode.conv.*`, `pre_encode.out`, `encoder_bridge`, `embed_tokens` (`[16384, 1024]`), and optional unquantized `F16_REF` bring-up validation files |
| `CT2VK_DTYPE_Q8_CH_K4` (2) | `[N, K]` | `int8_t W[N, K]` + `float32 sW[N]` | `lm_head` (`[16384, 1024]`, `16.8 MB`) — direct `uvec4` DP4A GEMV |
| `CT2VK_DTYPE_Q4_G32_N8` (3) | `[N, K]` | `uint32 W_packed[K, N/8]` (SWAR along `N`) + `float16 sW[K/32, N]` | All 48L Encoder core GEMMs (`q/k/v/o`, `ffn{1,2}.{gate,up,down}`, `conv.{pw1,pw2}`) |
| `CT2VK_DTYPE_Q4_G32_K8` (4) | `[N, K]` | `uint32 W_packed[N, K/8]` (SWAR along `K`) + `float16 sW[N, K/32]` | All 8L Decoder core GEMVs (`self_attn.{q,k,v,o}`, `cross_attn.{q,k,v,o}`, `ffn.{gate,up,down}`) |

#### Exact SWAR Interleaved Nibble Contract (Shared by `convert_ct2vk.py` and GLSL)
For any 8 consecutive symmetric 4-bit quantized weights `q[0..7] ∈ [-7, +7]`, encode `u[i] = q[i] + 8 ∈ [1, 15]` into one little-endian `uint32 p`:
```c
// byte b (0..3): low nibble = u[b], high nibble = u[b + 4]
uint32_t p = 0;
for (int b = 0; b < 4; ++b) {
    p |= ((uint32_t)(q[b] + 8) | ((uint32_t)(q[b + 4] + 8) << 4u)) << (b * 8u);
}
```
GPU branchless 3-instruction unpack back to two packed `int8x4` (`uint32`) words `(q0,q1,q2,q3)` and `(q4,q5,q6,q7)`:
```glsl
uint lo4 = ((p & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
uint hi4 = (((p >> 4u) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
```
- **Offline folding performed during conversion (`convert_ct2vk.py`):**
  1. Fuse all 48 `encoder.layers.i.conv.batch_norm` (`weight, bias, running_mean, running_var`, `eps=1e-5`) mathematically identically into `encoder.layers.i.conv.depthwise_conv.{weight, bias}` (`F32`).
  2. Emit `embed_tokens` (`F16`) and `lm_head` (`Q8_CH_K4`) from the tied `token_embedding.weight` tensor.
  3. Omit `aux_ctc.*` in v1 default conversion (`~1.22 GB` total `.ct2vk` file size).

---

## 5. Compute Graph & Execution Pipeline

### 5.1 CPU Audio Frontend (`engine/audio/`)
1. **Input validation:** Accept `16 kHz mono` `int16_t` / `float32` PCM or `WAV` (reject unsupported sample rates / channels with explicit error codes in v1).
2. **Long-audio energy-valley chunking (`>35.0s`):**
   - Utterances `<= 560,000` samples (`35.0s`) pass through untouched.
   - Utterances `> 560,000` samples search the 5-second lookback window `[max_end - 80,000, max_end]` with a `1,600`-sample (`0.1s`) RMS sliding window, cut at the minimum-energy valley, and repeat for the remainder; decoded chunk strings are joined cleanly.
3. **Exact PyTorch Mel Frontend:**
   - Optional deterministic dither (`1e-5`, disabled or matched to reference during parity tests), pre-emphasis (`0.97`), 512-point real FFT (`win_length=400`, `hop_length=160`, center-padded reflect/zero matching PyTorch `stft`), embedded `featurizer.window` (`[400]`) and `featurizer.fb` (`[128, 257]`), `log(mel + 2^-24)`, per-utterance mean/std normalization (`eps=1e-5`, unbiased=False).

### 5.2 Vulkan GPU Compute Graph (`engine/model/` & `engine/shaders/`)

All inter-layer residual streams run in **`FP32`** (guaranteed numerical stability across 48 layers and zero `BF16` extension dependency; total activation footprint at `T=438` is only `438 × 1280 × 4 = 2.2 MB`).

#### Encoder Pass (once per audio chunk, `T = ceil(T_mel / 8) <= 438`)
1. **`pre_encode` (8× Conv2D subsampling):**
   - `conv.0` (`1→256`, `3×3`, `stride=2`, `SiLU`) → `conv.2` (DW `256`, `3×3`, `stride=2`) + `conv.3` (PW `256→256`, `SiLU`) → `conv.5` (DW `256`, `3×3`, `stride=2`) + `conv.6` (PW `256→256`, `SiLU`) → flatten `[T, 4096]` → `out` (`4096→1280`, `F16` GEMM + bias).
2. **48 × Macaron Conformer Block (`d_model=1280, d_ff=3840, n_heads=8, head_dim=160`):**
   - **FFN1 (`×0.5` residual):** `RMSNorm(eps=2.44140625e-10)` → `quant_act_i8` → `gate_proj` & `up_proj` (`W4A8_G32 DP4A` + bias) → fused `SiLU(gate) * up` + `quant_act_i8` → `down_proj` (`W4A8_G32 DP4A` + bias) → `x += 0.5 * out`.
   - **Self-Attention:** `RMSNorm` → `quant_act_i8` → `q/k/v` (`W4A8_G32 DP4A`) → `QK-Norm` (`head_dim=160`) + `RoPE(theta=10000)` → fused Flash/tiled multi-head self-attention (`T <= 438`) → `quant_act_i8` → `o_proj` (`W4A8_G32 DP4A` + bias) → `x += out`.
   - **Conformer Conv Module:** `RMSNorm` → `quant_act_i8` → `pw1` (`1280→2560`, `W4A8_G32 DP4A` + bias) → `GLU` (`[T, 1280]`) → folded `DepthwiseConv1D(k=9, same pad)` + `SiLU` → `quant_act_i8` → `pw2` (`1280→1280`, `W4A8_G32 DP4A` + bias) → `x += out`.
   - **FFN2 (`×0.5` residual):** Identical structure to FFN1.
   - **Command-buffer flush boundary:** Every 4–6 layers (`vk_dispatch.c`).
3. **`encoder.final_norm` + `encoder_bridge` (`1280→1024`, `F16` GEMM) → `enc_out [T, 1024]`.**

#### Decoder Pass (Autoregressive Greedy Decode, 8 Layers)
1. **Cross-Attention K/V Precomputation (once per chunk):**
   - For all 8 Decoder layers: `cross_attn.k_proj` (`[1024, 1024]`) + `k_norm` (`head_dim=128`) and `cross_attn.v_proj` (`[1024, 1024]`) run on `enc_out [T, 1024]` using `W4A8_G32 DP4A` GEMM and populate the static Cross-KV cache (`8 × 2 × 438 × 1024 × 2 B = 14.3 MB` in `F16`).
2. **Prompt Prefill (6 tokens) & Token Loop (`M = 1`):**
   - Prompt tokens (`[13764, 7, 4, 5, style_id, lang_id]`, read from `.ct2vk` prompt table) are fed sequentially via the same `M=1` path (`6 × ~1.8 ms ≈ 11 ms`, keeping the Decoder shader set minimal!).
   - Per token step (`pos = 0..max_tokens-1`):
     - `embed_tokens` lookup (`F16 → F32`).
     - 8 × Decoder Layer (`d_model=1024, n_heads=8, n_kv_heads=4, head_dim=128, d_ff=3072`):
       - **Self-Attention (GQA 8Q/4KV):** `RMSNorm` → `quant_act_i8` → `q/k/v` (`W4A8_G32 SWAR GEMV`) → `QK-Norm` + `RoPE(pos)` → append Self-KV cache → causal GQA attention → `quant_act_i8` → `o_proj` → residual.
       - **Cross-Attention (8Q/8KV):** `RMSNorm` → `quant_act_i8` → `q_proj` (`W4A8_G32 SWAR GEMV`) → `q_norm` → attend over cached Cross-K/V → `quant_act_i8` → `o_proj` → residual.
       - **SwiGLU FFN:** `RMSNorm` → `quant_act_i8` → `gate`/`up` (`W4A8_G32 SWAR GEMV`) → fused `SiLU(gate) * up` + `quant_act_i8` → `down_proj` (`W4A8_G32 SWAR GEMV`) → residual.
     - `final_norm` → `quant_act_i8` → `lm_head` (`W8A8 DP4A GEMV`, `1024→16384`) → GPU `argmax` (returns single `uint32_t token_id` — zero 64 KB logits readback!).
     - Stop when `token_id == eos_token_id (3)` or `pos >= max_tokens`.

---

## 6. Public C11 ABI & Out-of-the-Box Interfaces

### 6.1 Core C Library (`include/ct2vk.h`)

```c
typedef struct ct2vk_model   ct2vk_model_t;    // Immutable loaded weights + Vulkan device/pipelines
typedef struct ct2vk_session ct2vk_session_t;  // Mutable scratch arena + KV cache (not concurrently re-entrant)

typedef enum {
    CT2VK_OK = 0,
    CT2VK_ERR_INVALID_ARG = -1,
    CT2VK_ERR_IO = -2,
    CT2VK_ERR_BAD_FORMAT = -3,
    CT2VK_ERR_VULKAN = -4,
    CT2VK_ERR_DEVICE_LOST = -5,
    CT2VK_ERR_OOM = -6,
    CT2VK_ERR_UNSUPPORTED_AUDIO = -7,
} ct2vk_status_t;

typedef enum {
    CT2VK_STYLE_CLEAN = 0,
    CT2VK_STYLE_VERBATIM = 1,
} ct2vk_style_t;

typedef struct {
    int32_t  device_index;    // -1 = auto-select best Vulkan 1.3 GPU (prefer Intel Arc / discrete)
    uint32_t max_audio_sec;   // default 35 (per-chunk GPU arena cap)
    uint32_t flags;           // e.g. CT2VK_INIT_VERIFY_SHA256
} ct2vk_model_opts_t;

typedef struct {
    const char*   language;    // "auto", "zh", "en", ... (NULL -> "auto")
    ct2vk_style_t style;       // CLEAN or VERBATIM
    uint32_t      max_tokens;  // 0 -> model default (512 per chunk)
} ct2vk_transcribe_opts_t;

typedef struct {
    char*    text;             // UTF-8 null-terminated, freed via ct2vk_result_free()
    uint32_t token_count;
    uint32_t chunk_count;
    double   audio_sec;
    double   encode_ms;
    double   decode_ms;
    double   total_ms;
} ct2vk_result_t;

ct2vk_status_t ct2vk_model_load(const char* path, const ct2vk_model_opts_t* opts, ct2vk_model_t** out_model);
void           ct2vk_model_free(ct2vk_model_t* model);

ct2vk_status_t ct2vk_session_create(ct2vk_model_t* model, ct2vk_session_t** out_session);
void           ct2vk_session_free(ct2vk_session_t* session);

ct2vk_status_t ct2vk_transcribe_f32(ct2vk_session_t* s, const float* pcm16k, size_t n_samples,
                                    const ct2vk_transcribe_opts_t* opts, ct2vk_result_t* out_res);
ct2vk_status_t ct2vk_transcribe_pcm16(ct2vk_session_t* s, const int16_t* pcm16k, size_t n_samples,
                                      const ct2vk_transcribe_opts_t* opts, ct2vk_result_t* out_res);
ct2vk_status_t ct2vk_transcribe_wav(ct2vk_session_t* s, const uint8_t* wav_bytes, size_t wav_len,
                                    const ct2vk_transcribe_opts_t* opts, ct2vk_result_t* out_res);
void           ct2vk_result_free(ct2vk_result_t* res);
```

### 6.2 CLI & Local Service (`ct2vk`)
- `ct2vk info` — Lists detected Vulkan 1.3 devices, driver version, UMA/Discrete memory budget, `DP4A` / `CoopMat` / `BF16` capabilities, and selected execution path.
- `ct2vk transcribe -m model.ct2vk -l auto [--verbatim] input.wav` — Prints transcript (+ optional `--json` with latency breakdown).
- `ct2vk bench -m model.ct2vk [-d 10.0]` — End-to-end synthetic & WAV throughput/latency benchmark.
- `ct2vk serve -m model.ct2vk --host 127.0.0.1 --port 8178 [--uds /run/user/$UID/ct2vk.sock] [--idle-unload-sec 0]`
  - **Serialized single-GPU-queue worker** (predictable low latency, bounded RAM, zero VRAM contention).
  - **OpenAI-compatible HTTP:** `POST /v1/audio/transcriptions` (`multipart/form-data` WAV + `language` + `response_format=json|text`), `GET /v1/models`, `GET /health`.
  - **Low-latency Local UDS (`pal_linux.c`):** Length-prefixed header (`lang`, `style`, `pcm16_bytes`) + raw 16 kHz `PCM16LE` → UTF-8 JSON response, avoiding WAV/multipart overhead for desktop dictation apps.

---

## 7. Verification Strategy & Implementation Milestones

Every milestone requires hard automated verification before moving forward:

| Milestone | Deliverables | Acceptance Gate |
| :--- | :--- | :--- |
| **M1: Converter & Frontend** | `tools/convert_ct2vk.py` (`Q4_G32_LMW8` + `F16_REF`), `engine/format/`, `engine/audio/` (`wav`, `chunker`, `mel`), `engine/tokenizer/` | `.ct2vk` round-trip checksum & header test; C Mel output matches PyTorch `processor` (`max_abs_err < 1e-4`); >35s chunk cut points match official `_split_audio_chunks_energy` exactly. |
| **M2: Vulkan Runtime & Encoder** | `engine/pal/pal_linux.c` (+ `pal_win32.c` stub), `engine/vk/`, Encoder shaders + `graph_encoder.c` | `pre_encode` and 48L Encoder outputs match PyTorch `F16_REF` (`cosine_sim > 0.9999`) and PyTorch `W4A8_G32` (`cosine_sim > 0.999`); `0:0` spills verified on hot GEMM/GEMV shaders. |
| **M3: Decoder & E2E Engine** | Decoder shaders + `graph_decoder.c` + `include/ct2vk.h` (`libct2vk.a/.so`) | Greedy token IDs match PyTorch on all 11 clips in `results/bf16_reference.json` (`<= 0.5%` drift vs PyTorch BF16); 10s audio E2E `< 350 ms`, 35s audio E2E `< 900 ms` on Arc 140T. |
| **M4: CLI, Service & Polish** | `cli/main.c`, `cli/server.c` (OpenAI HTTP + UDS), `ct2vk info`, `systemd --user` unit template | Clean `-Wall -Wextra -Werror` C11 build; ASan/UBSan pass on CPU/API layer; live OpenAI `curl` & UDS dictation smoke test; >35s long-clip E2E test passes cleanly. |
| **M5: Windows & Multi-GPU (Next)** | Fill `engine/pal/pal_win32.c`, MSVC/Clang-CL CI build, Windows `igvk64.dll` + AMD/NV validation | Real Windows hardware test confirming zero TDR resets and numerical parity. |
