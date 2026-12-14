# cohere-transcribe-vk

> **Status:** Early research & hardware characterization complete. Architecture and service design are being finalized before engine implementation begins.

An open-source, out-of-the-box local speech-to-text inference engine and service for [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), engineered from scratch for **Linux + Mesa Vulkan 1.3+ (Intel Core Ultra / Arc unified-memory platforms)** with zero CUDA or proprietary SDK dependencies.

## Current Repository Layout

- [`docs/RESEARCH_AND_DIRECTION.md`](docs/RESEARCH_AND_DIRECTION.md) — Full project direction, verified Intel Arc 140T hardware measurements, model/outlier analysis, offline quantization sweep results, and open design questions for the next session.
- [`bench/`](bench/) — Vulkan 1.3 Compute hardware microbenchmark suite (streaming DRAM bandwidth, zero-spill `RowMajor` BF16 / W8A16 / W8A8 / W4A16 G64 Cooperative Matrix GEMMs, and `M=1` Decoder Subgroup GEMVs including `W4A8 DP4A`).
- [`python/`](python/) — Offline model inspection (`inspect_manifest.py`), public audio evaluation suite (`prepare_eval_set.py`), official PyTorch BF16 reference runner (`reference_baseline.py`), and 12-config fake-quantization + 10ms alignment sweep (`quant_sweep.py`).
- [`results/`](results/) — Measured CSV/JSON outputs from the hardware microbenchmarks, exact 1,827-tensor manifest, BF16 public reference baseline, and quantization sweep.

## Reproducing Existing Benchmarks

### 1. Arc 140T Vulkan Microbenchmarks

Requires `cmake`, `ninja`, `glslangValidator`, `libvulkan`, and Khronos `Vulkan-Headers` placed in `third_party/vulkan-headers` (Vulkan 1.4 headers with `VK_KHR_cooperative_matrix` and `VK_KHR_shader_bfloat16`):

```bash
git clone --depth 1 https://github.com/KhronosGroup/Vulkan-Headers.git third_party/vulkan-headers
cmake -B build -G Ninja
cmake --build build
./build/vk_bench
```

### 2. Manifest Audit & Offline Quantization Sweep

```bash
cd python
uv sync --python 3.12
uv run python inspect_manifest.py
uv run python prepare_eval_set.py
uv run python reference_baseline.py
uv run python quant_sweep.py
```
