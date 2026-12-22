# GPU Porting & Optimization Playbook (Agent-Executable Guide)

> **Purpose:** This document captures **every hardware, numerical, kernel, pipeline, and UX optimization** we used to push `CohereLabs/cohere-transcribe-2.0` (`2.15B` params) to **24–40× sustained / up to ~45× real-time at `0.00%` accuracy drift** on a 68 GB/s integrated GPU (Intel Arc Pro 140T) — packaged so **you or your AI coding agent** can systematically retune `cohere-transcribe-vk` for **your own GPU** (NVIDIA RTX, AMD RDNA2/3/4, Intel Arc discrete, Apple/MoltenVK, or custom backends).

---

## 1. The Open-Source Scaling Thesis

Hand-tuned GPU kernels are tied to one microarchitecture (register file size, subgroup/warp width, matrix instruction shape, shared memory size, UMA vs discrete VRAM bandwidth). Shipping only a binary locks performance to the author's chip.

Instead, `cohere-transcribe-vk` separates:
1. **Portable, deterministic correctness** — Pure Vulkan 1.3 Core baseline, single-file `.ct2vk` weight container, strict OS PAL (`engine/pal/`), and automated numerical/E2E accuracy gates (`tools/verify_m1_parity.py`, `tools/verify_m3_e2e.py`, `tools/verify_m4_service.py`).
2. **An explicit optimization anatomy & hardware-measurement loop** — `bench/` cold-cache microbenchmarks, exact tuning hooks in `engine/`, vendor-specific optimization hypotheses, and verified dead-ends.

An AI coding agent running on **your** machine can probe your GPU, measure its real Roofline, modify only the targeted shaders/dispatch parameters, verify `0.00%` transcription drift, and achieve native peak performance on your hardware automatically.

---

## 2. Workload Anatomy: Four Distinct Bottleneck Regimes

Before optimizing a single line of code, understand the four distinct regimes of local speech-to-text with `cohere-transcribe-2.0` (`1.254 GB` `.ct2vk`):

| Stage | Math Shape | Dominant Bottleneck | Key Code Locations |
| --- | --- | --- | --- |
| **1. Audio Frontend** | 16 kHz STFT (`n_fft=512`, `win=400`, `hop=160`) → 128-bin Slaney Log-Mel (FP64-accurate) + `>35s` RMS energy-valley chunker | CPU threads; on UMA, background threads contend with active GPU DRAM bandwidth | `engine/audio/mel.c`, `engine/audio/chunker.c`, `engine/model/ct2vk_api.c` |
| **2. Encoder (48L Macaron Conformer)** | `d_model=1280`, `d_ff=3840`, `8` heads × `D=160`, `T = ceil(T_mel/8) <= 438`. 96 SwiGLU FFNs + 48 Self-Attns + 48 Conv1D modules | **Short audio (`T=25..64`)**: weight-read bandwidth & grid occupancy.<br>**Long audio (`T=250..438`)**: GEMM arithmetic/SLM reuse & `O(T²)` attention | `engine/model/graph_encoder.c`, `engine/shaders/gemm_w4a8_g32_dp4a.comp`, `enc_attn_coopmat.comp`, `enc_attn.comp` |
| **3. Decoder (8L GQA + LM Head, `M=1`)** | `d_model=1024`, `d_ff=3072`, `8Q/4KV` (`D=128`) + `[16384, 1024]` `W8A8` LM Head. Cross-KV cached once per chunk | **Low/mid BW GPUs (`<150 GB/s`)**: strictly streaming DRAM bandwidth (`~95 MB/tok`).<br>**High-BW dGPUs (`300–1000+ GB/s`)**: **launch / barrier / fence latency** once GEMV drops below `~0.3 ms/tok`! | `engine/model/graph_decoder.c`, `engine/shaders/gemv_w4a8_g32_dp4a.comp`, `gemv_w8a8_dp4a.comp`, `dec_attn.comp`, `dec_attn_reduce_quant.comp` |
| **4. Desktop Dictation UX** | Interactive hold-to-speak (`2–100s` utterances) | Perceived post-release wait time, cross-segment seams, IME corruption | `frontend/pipeline.c`, `frontend/postprocess.c`, `frontend/client.c`, `frontend/hud/` |

> **Important insight for high-end discrete GPUs (RTX 4090/5090, RX 7900/9070, Arc B580):** On Intel Arc 140T (`68 GB/s`), bandwidth dominates Decoder and short Encoder clips. On a `500–1000 GB/s` discrete GPU, raw bandwidth is 7–15× higher, so **command-buffer submission overhead, host fence bubbles, small-grid SM under-occupancy, and PCIe cold-load speed** will quickly become your #1 bottlenecks! Always measure before guessing.

---

## 3. Complete Anatomy of Optimizations Already Built

Every optimization below is live and verified in `HEAD` (Intel Arc Pro 140T: `~2.1–2.4×` end-to-end speedup over initial v1, **24–40× sustained / up to ~45× cool RTF**, `0.00%` drift across 11/11 clips):

### 3.1 Quantization & Memory Layout (`.ct2vk` Contract)
- **Calibration-free RTN `W4A8_G32` + `W8A8` LM Head + `F16` Embed** (`tools/convert_ct2vk.py`): Shrinks `4.29 GB` BF16 → `1.254 GB` with **`0.00%` drift (`0/301`)**. All 48 Conformer `BatchNorm` layers are folded mathematically identically into `depthwise_conv` offline.
- **Dual Physical Weight Layouts** (`engine/format/ct2vk_file.c`, `docs/ARCHITECTURE.md` §4.2):
  - Encoder GEMMs store `W_packed[K, N/8]` (`CT2VK_DTYPE_Q4_G32_N8`) so warps/subgroups coalesce along `N`.
  - Decoder GEMVs store `W_packed[N, K/8]` (`CT2VK_DTYPE_Q4_G32_K8`) so subgroup lanes stream contiguous `uvec4` (32 weights = 1 group) along `K`.
  - All core `K` dimensions (`1024, 1280, 3072, 3840, 4096`) are divisible by `32`, `64`, and `128` — zero K-tail branching.
- **Load-Time Weight Concatenation Fusion** (`engine/model/graph_encoder.c`, `engine/model/graph_decoder.c`): Concatenates `Q+K+V` (`3×`) and `Gate+Up` (`2×`) in GPU memory at model load without changing the `.ct2vk` file format. Triples short-audio workgroup count and halves kernel launches.

### 3.2 Encoder Compute Kernels
- **Zero-Spill Double-Buffered `uvec4` DP4A GEMM (`engine/shaders/gemm_w4a8_g32_dp4a.comp`)**:
  - `BM=64, BN=64, BK=32`, `WG=256` (`16×16` threads, `4×4` FP32 accumulators/thread).
  - `BM=64` processes all short audio (`T <= 64`, `<= 5.1 s`) in a **single M-tile**, halving weight DRAM reads vs `BM=32`.
  - All 256 threads participate in tile loads (`0..63` lo4 W, `64..127` hi4 W, `128..255` `A_u4` + `sW`).
  - Vectorized 128-bit `uvec4` global & shared memory transfers with `B_STRIDE_U4 = 17` bank-conflict padding (`8.75 KiB` total SLM) and double buffering → **1 `barrier()` per `BK=32` step**, `0:0` register spills on Mesa ANV.
  - Epilogue fuses bias add and scaled residual add (`0.5×` Macaron FFN residual, `1.0×` attention/conv residual).
- **Optional Cooperative Matrix FlashAttention-2 (`engine/shaders/enc_attn_coopmat.comp` + `head_norm_rope_f16.comp`)**:
  - Currently enabled when `vk_ctx.c:49` detects `8×8×16 FP16→FP32` (`VK_KHR_cooperative_matrix`, Intel XMX) with `req_sg=16`; falls back cleanly to pure Vulkan 1.3 `enc_attn.comp` on GPUs without `8×8×16`.
  - `BQ=16, BK=32, D=160`, `WG=160` (`10` subgroups), `19.1 KiB` SLM (`< 24 KiB` → 2 concurrent WGs/Xe-core).
  - **Critical numerical technique — Block-Local Online Softmax:** Computes `p_local = exp(s - rmax)` (so `max(p_local) == 1.0` in FP16, preventing FP16 subnormal FTZ underflow on outlier blocks!) and rescales the FP32 accumulator with `alpha = exp(old_m - new_m)` and `beta = exp(rmax - new_m)`.
- **Fused Glue & Subsampling Shaders** (`rmsnorm_quant_i8.comp`, `swiglu_quant_i8.comp`, `conv2d_pw_silu.comp`, `head_norm_rope_f16.comp`): Fuse normalization/activation directly with per-token dynamic INT8 activation quantization or packed FP16 writes, eliminating redundant FP32 memory round-trips.

### 3.3 Decoder `M=1` Bandwidth & Latency Kernels
- **Zero-SLM 2-Row/Subgroup Unsigned-4-Bit DP4A GEMV (`engine/shaders/gemv_w4a8_g32_dp4a.comp`, `gemv_w8a8_dp4a.comp`)**:
  - Zero shared memory, zero `barrier()`: the tiny INT8 activation vector (`1–3 KiB`) broadcasts straight from L1 cache.
  - Each subgroup computes **2 output rows** simultaneously → 2× activation reuse + 2× weight memory-level parallelism with low register pressure.
  - **Algebraic SWAR Shortcut (`sum_a_x8`):** Stored nibbles are unsigned `u = q + 8 ∈ [1, 15]`. Computing `dot(a, u) - 8 * sum(a)` once per group using `dotPacked4x8EXT(a, p & 0x0F0F0F0F)` eliminates signed nibble unpacking (`+ 0x78787878 ^ 0x80808080`), cutting unpack ALU by >2× while remaining **bit-for-bit identical in `int32`**.
  - Adaptive subgroup width dispatch in `graph_decoder.c:130` (`16` on Intel, `32` on NVIDIA/AMD Wave32, `64` fallback).
- **FP16 KV Cache + Split-K Flash-Decoding + Fused Reduce-Quant (`dec_kv_write.comp`, `dec_attn.comp`, `dec_attn_reduce_quant.comp`)**:
  - Packs Self-KV and Cross-KV in `FP16` (`uvec2` = 4 halfs), halving KV traffic.
  - `dec_attn.comp` has zero barriers inside the K/V streaming loop and specialized register-resident paths for `sg_sz == 16` and `sg_sz == 32` (plus portable fallback).
  - When `num_splits > 1`, `dec_attn_reduce_quant.comp` fuses Split-K softmax reduction directly with INT8 quantization for `o_proj`.
- **GPU-Batched Multi-Token Autoregressive Decode (`graph_decoder.c:630-696`, `argmax_f32.comp`, `embed_f16.comp`)**:
  - Chains prompt prefill + first `8` generated tokens in **one** command buffer, then submits **`12` tokens per host fence**.
  - `argmax_f32.comp` writes `State[0] = next_token_id` and sets `State[1] = 1` upon hitting `EOS (3)`. `embed_f16.comp` reads `State[0]` on-GPU, and every decoder shader executes `if (State[1] != 0u) return;` at line 1 — eliminating per-token CPU-GPU sync stalls!

### 3.4 Vulkan Host Runtime, Memory & CPU Frontend
- **4096-Entry Persistent `VkDescriptorSet` Cache & Double-Buffered Async Command Buffers (`engine/vk/vk_dispatch.c`)**: Eliminates per-dispatch descriptor pool resets and `vkUpdateDescriptorSets` CPU overhead after warmup.
- **Bounded Command Slicing (`graph_encoder.c:766`)**: Flushes every 4 Encoder layers so each GPU submission stays `< 100 ms` — keeping Wayland/Windows compositors silky smooth and preventing Windows WDDM 2-second TDR resets.
- **Multi-Slab UMA Parallel Zero-Copy vs Discrete Staging Ring (`engine/vk/vk_mem.c`)**: On UMA, maps slabs directly and runs up to 10 parallel `memcpy` worker threads with zero temporary host buffers (`~370–390 ms` cold load for `1.254 GB`). On discrete GPUs, uploads through a reusable 32 MiB host-visible staging ring; all per-request activations live in one static scratch arena (zero per-request `vkAllocateMemory`).
- **Multi-Threaded FP64 Mel + `>35s` CPU-GPU Prefetch Overlap (`engine/audio/mel.c`, `engine/model/ct2vk_api.c`)**: Uses up to 8 PAL worker threads for single-chunk Mel; on `>35s` multi-chunk audio, prefetches the next chunk's Mel on 1 background thread while the GPU transcribes the current chunk.

### 3.5 Interactive UX Latency Hiding (`frontend/`)
- **Sub-Millisecond Binary UDS IPC (`provider_ct2vk.c`, `cli/server.c`)**: 24-byte header + raw 16 kHz PCM16LE (`0.3–0.7 ms` overhead vs `~11 ms` HTTP multipart).
- **In-Speech Adaptive VAD + Parallel Overlap + Speculative Preview (`frontend/pipeline.c`)**: Long utterances are segmented on natural pauses (or `<=26s` energy valleys) and transcribed in the background while you keep speaking; short single-segment pauses pre-run speculative ASR (+ optional speculative LLM polish).
- **Single-Shot Global LLM Consolidation (`frontend/postprocess.c`)**: Multi-segment raw transcripts are stitched cleanly and polished in one global LLM call after release, avoiding cross-chunk seams.

---

## 4. Vendor-Specific Optimization Roadmap (For Your Agent)

Once your agent has run `./build/ct2vk info` and baseline benchmarks, prioritize optimizations according to **your GPU architecture**:

### A. NVIDIA GeForce / RTX (Ampere / Ada / Blackwell — Vulkan 1.3+, `sg_sz = 32`)
1. **Probe & Enable `16×16×16 F16→F32` (and `16×16×32 I8→I32`) Cooperative Matrix (`engine/vk/vk_ctx.c:49`)**
   - Currently `probe_coopmat_shapes()` only checks `8×8×16` and `8×8×32` (Intel XMX), so NVIDIA falls back to `enc_attn.comp`.
   - Add `16×16×16 F16→F32` detection and an `enc_attn_coopmat_16x16.comp` (preserving block-local online softmax `p = exp(s - rmax)`!).
   - In `bench/`, benchmark `16×16×32 INT8` Tensor Core `CoopMat` GEMM vs wider `BM=128×BN=128` DP4A GEMM on `M = 25..438` (NVIDIA SMs have 64K 32-bit registers and 48–100 KB shared memory, unlike Intel's 128-GRF / 48 KB limit!).
2. **Eliminate Host Dispatch & Fence Bubbles in Decoder (`engine/model/graph_decoder.c`)**
   - At `350–1000 GB/s` VRAM bandwidth, one Decoder token takes only `~0.15–0.4 ms`.
   - Increase `first_batch` / `batch` from `8 / 12` to **`16–32` tokens/fence** (`graph_decoder.c:636, 672`) so host readback happens only 1–2 times per utterance.
   - Increase Flash-Decoding `num_splits` cap from `8` to `16–32` (`graph_decoder.c:466, 517`) so all 40–128 SMs stay occupied during `dec_attn`.
   - Test `1` vs `2` vs `4` rows/subgroup in `gemv_w4a8_g32_dp4a.comp` and `gemv_w8a8_dp4a.comp` (`local_size_x = 128` vs `256`) — for small `N=1024`, `2 rows/warp` only launches 16 warps (under-occupying a 60+ SM GPU!), so **1 row/warp or Split-K GEMV** can unlock huge speedups!
3. **Discrete PCIe Upload & Multi-Threaded Mel Prefetch (`engine/vk/vk_mem.c`, `engine/model/ct2vk_api.c`)**
   - Double-buffer the discrete weight upload staging ring (`64–128 MiB` ping-pong staging buffers) to saturate PCIe 4.0/5.0 during cold load (`ct2vk_model_load`).
   - On discrete GPUs (`!m->vk.info.is_uma`), allow `mel_prefetch_worker` (`ct2vk_api.c:141`) to use `4–8` CPU threads instead of `1`, since system RAM does not contend with dedicated VRAM!

### B. AMD Radeon (RDNA2 / RDNA3 / RDNA4 dGPU & Radeon 780M/890M APU — RADV / Adrenalin)
1. **Measure `Wave32` vs `Wave64` Explicitly (`RADV_DEBUG=shaders`)**
   - `graph_decoder.c:130` currently selects `32` when `subgroupSizeControl` allows it. Benchmark **both** `Wave32` and `Wave64` per kernel (especially `gemm_w4a8_g32_dp4a.comp`, `gemv_w4a8_g32_dp4a.comp`, `dec_attn.comp`): check VGPR/SGPR count, LDS usage (`<= 64 KB/WGP`), and **zero scratch spills**.
2. **Add RDNA3/4 `16×16×16` WMMA Cooperative Matrix (`engine/vk/vk_ctx.c`, `enc_attn_coopmat*.comp`)**
   - RDNA3/4 exposes `16×16×16 F16→F32` (and `16×16×16 I8→I32`) via `VK_KHR_cooperative_matrix` in `Wave32`. Benchmark both WMMA FlashAttention-2 and WMMA `W4A8` GEMM in `bench/` first.
3. **Tune GEMV Occupancy for Wide CUs / WGPs (`gemv_w4a8_g32_dp4a.comp`, `dec_attn.comp`)**
   - Just like NVIDIA dGPUs, high-CU Radeon cards (`32–96` CUs) can under-occupy `N=1024` GEMV with `2 rows/subgroup`. Test `1 row/subgroup` (`Wave32`) or K-split GEMV, and scale `dec_attn` `num_splits` with CU count.
   - On Radeon APUs (`780M`/`890M`, unified memory), check whether `ct2vk info` reports `UMA (zero-copy)` (requires `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` heap big enough for model + arena); if your APU has high-bandwidth LPDDR5X (`100–256 GB/s`), check `BM=64` vs `BM=128` GEMM tiles.

### C. Intel Arc Discrete (Alchemist A-series / Battlemage B-series — ANV / `igvk64.dll`)
- `enc_attn_coopmat.comp` (`8×8×16`, `req_sg=16`) and `INTEL_DEBUG=cs` already match Intel Xe directly!
- Focus on:
  1. Re-benchmarking `bench/shaders/gemm_w4a8_g32_coopmat.comp` vs `gemm_w4a8_g32_dp4a.comp` on high-bandwidth (`256–512 GB/s`) discrete Xe-cores (where higher memory bandwidth can tip the balance toward XMX `dpas`!).
  2. Scaling `dec_attn` `num_splits`, Decoder `batch` (`16–24`), and ping-pong PCIe staging upload in `vk_mem.c`.
  3. On Windows (`igvk64.dll`), keep `graph_encoder.c` 4-layer flush slicing intact to avoid WDDM TDR and verify `engine/pal/pal_win32.c` (Milestone M5).

### D. Non-Vulkan Targets (Apple Metal / CUDA / HIP)
- Keep **100% unchanged**: `.ct2vk` binary format (`tools/convert_ct2vk.py`), `engine/format/`, `engine/audio/`, `engine/tokenizer/`, `include/ct2vk.h`, `cli/`, and `frontend/`.
- Implement only the graph backend (`engine/model/graph_encoder.c`, `graph_decoder.c`) against the exact same tensor names/dtypes (`Q4_G32_N8`, `Q4_G32_K8`, `Q8_CH_K4`, `F16`, `F32`) and validate against `tools/verify_m1_parity.py` + `tools/verify_m3_e2e.py`!

---

## 5. Verified Dead-Ends (Save Time — Do Not Repeat These!)

Every item below was actually tested and rejected with hard evidence:

1. **DO NOT apply SmoothQuant to `Q4_G32`:** Scaling `down_proj` outlier channels by `50–1000×` blows up one channel inside a 32-element 4-bit group and crushes the other 31 channels to zero (`0.00% → 1.00–1.66%` drift). Calibration-free RTN `W4A8_G32` is strictly better (`0.00%`).
2. **DO NOT quantize `lm_head` to 4-bit:** `W4` LM Head introduced token drift (`1/301`). Keeping `lm_head` at `W8A8` costs only `16.8 MB` and achieves `0.00%` (`0/301`).
3. **DO NOT use `gl_CooperativeMatrixLayoutColumnMajor` for weights:** Offline-transposed `RowMajor` weights were **3–5× faster**.
4. **DO NOT chase larger tiles at the cost of register spills:** Even `2×2` CoopMat accumulators with `BK=64` caused `51–145` spills/fills on 128-GRF hardware and collapsed throughput to `0.3–0.6 TFLOPS`. Always inspect driver disassembly (`INTEL_DEBUG=cs`, `RADV_DEBUG=shaders`, Nsight Compute) and enforce **`0:0` spills** on hot loops.
5. **DO NOT use naive global-max FP16 softmax in FlashAttention-2:** `exp(s - new_m)` in FP16 flushes small weights to zero (FTZ) on outlier blocks and causes silent transcription drift. Always use block-local `p = exp(s - rmax)` in `[0, 1]` + FP32 `alpha`/`beta` rescaling.
6. **DO NOT microbenchmark weights inside L2 cache:** Small matrices produce wildly misleading `500+ GB/s` fake numbers. Always stream from a **`>= 256 MiB` rotating ring buffer** (as `bench/bench_main.cpp` already does).
7. **DO NOT submit all 48 Conformer layers in one monolithic `vkQueueSubmit`:** Causes desktop compositor frame drops and Windows WDDM 2-second TDR resets.
8. **DO NOT stitch long dictation with per-chunk multi-turn LLM calls:** Causes awkward seam periods and split self-corrections. Keep raw ASR overlapped in the background and run **one single-shot global LLM consolidation** on release (`frontend/pipeline.c`).

---

## 6. Agent Execution Loop & Non-Negotiable Gates

When an AI agent optimizes this repository on a new GPU, follow this exact 6-step loop:

### Step 1: Hardware Discovery & Baseline Capture
```bash
cmake -B build -G Ninja && cmake --build build
./build/ct2vk info
./build/vk_bench                                         # Cold-cache DRAM BW & microbench Roofline
uv run --project python python tools/verify_m1_parity.py # CPU Mel, chunker, format parity
uv run --project python python tools/verify_m3_e2e.py --model data/models/cohere-transcribe-2.0-q4g32.ct2vk
python3 tools/verify_m4_service.py                       # Live C ABI, CLI, HTTP, UDS, idle-unload
```
Record the baseline table (`Enc ms`, `Dec ms`, `Total ms`, `RTF`, `Tok/s`, `Cold Load ms`, `Drift vs BF16`) before changing a single line.

### Step 2: Profile & Identify the Active Bottleneck
- Check `Enc ms` vs `Dec ms` across short (`3–5s`), medium (`11s`), and long (`29.3s`) clips in `verify_m3_e2e.py`.
- Check shader register spills & occupancy using your driver's diagnostics (`INTEL_DEBUG=cs`, `RADV_DEBUG=shaders`, NVIDIA Nsight Compute / `nvdisasm`).
- Compare achieved `Tok/s` against theoretical `DRAM_BW / 95 MB` (Decoder Roofline) and achieved Encoder GEMM TOPS against `vk_bench` peak.

### Step 3: Prototype in `bench/` First (Cold-Cache + Numerical Parity)
- Add or tune candidate shader variants in `bench/shaders/` and verify against CPU reference (`max_abs_err <= 5e-6` or exact int32 match) with the `256 MiB` rotating weight ring before touching `engine/`.

### Step 4: Integrate Behind Runtime Capability Probes
- Gate vendor/extension-specific shaders behind runtime probes in `engine/vk/vk_ctx.c` (e.g., `has_coopmat_f16_16x16x16`, `subgroup_size`, `is_uma`) and **never break the pure Vulkan 1.3 Core fallback path**.
- Keep all OS primitives strictly inside `engine/pal/`.

### Step 5: Verify All Gates After Every Change
- Clean build with `-Wall -Wextra -Werror -Wpedantic` (zero warnings).
- `verify_m3_e2e.py`: **`0.00%` drift (`0/301`, 11/11 EXACT)** (or explicitly document & get approval for any tiny tolerance change; never silently accept drift!).
- Test **both** your new fast path AND the fallback path (e.g., temporarily forcing fallback to verify no regression).
- Run `make -C frontend test` and `python3 frontend/test_batch_headless.py` if touching UDS/protocol/frontend code.

### Step 6: Document Measured Before/After Results
- Record exact GPU model, driver version, measured DRAM bandwidth, and full `verify_m3_e2e.py` before/after tables in your PR/README so the next developer's agent inherits your verified findings!

---

## 7. Ready-to-Paste Kickoff Prompt for Your AI Coding Agent

Clone this repo on the machine with your target GPU, build the baseline, and paste this prompt into your AI coding agent (Claude Code, Codex, Antigravity, Cursor, etc.):

```text
Read README.md, docs/ARCHITECTURE.md, and docs/GPU_OPTIMIZATION_PLAYBOOK.md carefully.
My machine has a different GPU than the Intel Arc 140T baseline. Your goal is to
port and optimize cohere-transcribe-vk for my exact GPU while preserving 100%
accuracy parity (0.00% drift on verify_m3_e2e.py) and keeping the portable pure
Vulkan 1.3 fallback intact.

Follow the 6-step loop in docs/GPU_OPTIMIZATION_PLAYBOOK.md strictly:
1. Run `./build/ct2vk info`, `./build/vk_bench`, and `verify_m3_e2e.py` to measure
   my GPU's real capabilities, cold-cache bandwidth, and baseline per-clip Enc/Dec
   timings.
2. Identify whether my GPU is currently bottlenecked by Encoder GEMM, Encoder
   Attention (e.g. missing 16x16x16 CoopMat/WMMA), Decoder GEMV occupancy/bandwidth,
   Decoder Split-K / host-fence batching, or discrete PCIe cold-load staging.
3. Respect every Dead-End in Section 5 (do NOT use SmoothQuant on Q4_G32, do NOT
   quantize lm_head to 4-bit, do NOT allow register spills, do NOT break block-local
   softmax precision, do NOT remove bounded command-buffer slicing).
4. Prototype and microbenchmark each kernel change in `bench/` first (256 MiB
   cold-cache ring + CPU numerical check), then integrate behind runtime capability
   probes in `engine/vk/vk_ctx.c`.
5. After each optimization, re-run clean build (`-Werror`) + `verify_m3_e2e.py` +
   `verify_m4_service.py` and keep only changes with verified speedups and 0.00%
   drift.
6. Report exact hardware/driver details and a complete before/after benchmark table.
```
