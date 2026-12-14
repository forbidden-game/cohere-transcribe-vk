# cohere-transcribe-vk

> **Status:** Architecture locked ([`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)). Pre-implementation hardware benchmarks and 11-clip `W4A8_G32` quantization verification complete; C11/Vulkan engine implementation next.

An open-source, zero-dependency, out-of-the-box local speech-to-text inference infrastructure for [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (and `2.0-nano`), built in **pure C11 + Vulkan 1.3 Compute (embedded SPIR-V)** for **all Vulkan 1.3 consumer GPUs** — prioritized for Intel Core Ultra / Arc unified-memory platforms, natively compatible with AMD RDNA and NVIDIA Vulkan, and architected for **Linux & Windows parity**.

## Verified Pre-Implementation Highlights (Intel Arc Pro 140T, Mesa ANV)

- **Pure Vulkan 1.3 Core `W4A8_G32 DP4A` (`0:0` register spills, zero CoopMat / BF16 extension requirement):**
  - **48-layer Encoder core GEMMs:** **`435–473 ms`** for 35s audio (`3.80–4.04 TOPS`, **2.1–2.5×** faster than BF16 CoopMat), **`172–179 ms`** for 10s audio.
  - **8-layer Decoder + LM Head `M=1` GEMVs (`W4A8_G32 SWAR` + `W8A8`):** **`~1.71 ms/tok`** (**`~585 tok/s`**; `W4A8_G32 SWAR` reaches `66.6 GB/s` / 96% of raw `69.6 GB/s` DRAM bandwidth).
- **11-Clip Public Accuracy Verification (`results/w4a8_g32_verify.json`):**
  - **`W4A8_G32_nosmooth_lmW8`** (`~1.22 GB` `.ct2vk`, calibration-free deterministic RTN): **`0.00%` drift (`0/301`)** vs official PyTorch BF16 across Mandarin, English, 29.6s long audio, zh-en code-switch, and 10dB noisy speech.

## Repository Layout

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Locked v1 architecture blueprint: C11 ABI (`ct2vk.h`), `.ct2vk` single-file binary format, SWAR `Q4_G32` packing contract, cross-OS `pal/` boundary (`Linux` + reserved `Win32` slot), Vulkan 1.3 runtime, and implementation milestones.
- [`docs/RESEARCH_AND_DIRECTION.md`](docs/RESEARCH_AND_DIRECTION.md) — Initial hardware characterization, outlier X-ray, and early exploration notes.
- [`bench/`](bench/) — Vulkan 1.3 Compute hardware microbenchmark suite (streaming DRAM bandwidth, BF16 / W8A16 / W8A8 / W4A16 / W4A8 CoopMat & pure Vulkan 1.3 `W4A8_G32 DP4A` GEMMs, plus Decoder Subgroup & SWAR GEMVs).
- [`python/`](python/) — Model manifest audit (`inspect_manifest.py`), eval suite (`prepare_eval_set.py`), BF16 reference runner (`reference_baseline.py`), initial quantization sweep (`quant_sweep.py`), and 11-clip `W4A8_G32` verification (`verify_w4a8_g32.py`).
- [`results/`](results/) — Measured hardware CSVs, 1,827-tensor manifest, BF16 reference outputs, and quantization verification JSONs.

## Reproducing Benchmarks & Quantization Verification

### 1. Vulkan 1.3 Hardware Microbenchmarks

Requires `cmake`, `ninja`, `glslangValidator`, `libvulkan`, and Khronos `Vulkan-Headers` in `third_party/vulkan-headers`:

```bash
git clone --depth 1 https://github.com/KhronosGroup/Vulkan-Headers.git third_party/vulkan-headers
cmake -B build -G Ninja
cmake --build build
./build/vk_bench
```

### 2. 11-Clip `W4A8_G32` Accuracy Verification

```bash
taskset -c 0-13 env OMP_NUM_THREADS=14 uv run --project python python python/verify_w4a8_g32.py
```
