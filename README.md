# DynaSplash & DynaMesh: Hardware-Aligned Sparse Attention Engine + Universal Heterogeneous AI Serving Fabric

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Rust Control Plane](https://img.shields.io/badge/Control%20Plane-Rust%20SIMD%20%2B%20C%2B%2B20-green.svg)](dynamesh/core_rs/)
[![Cloud TPU](https://img.shields.io/badge/TPU-JAX%20Pallas%2FMosaic-orange.svg)](dynasplash/)
[![NVIDIA CUDA](https://img.shields.io/badge/GPU-PyTorch%20%2B%20Triton%203.8-76B900.svg)](dynamesh/backends/cuda_triton.py)
[![Huawei Ascend](https://img.shields.io/badge/NPU-Ascend%20Fractal--NZ32%20%2B%20AscendC-red.svg)](dynamesh/backends/ascend_npu.py)

This repository delivers a complete **two-layer AI infrastructure stack** engineered from raw hardware kernels up to a multi-vendor distributed serving fabric:

1. **`DynaMesh` (Universal Heterogeneous Serving Fabric — `dynamesh/`):** Breaks accelerator silos across **Google Cloud TPUs (`TPU_PALLAS_128`)**, **NVIDIA CUDA/Triton GPUs (`CUDA_NHD_16`)**, **Huawei Ascend 910B/910C NPUs (`ASCEND_FRACTAL_NZ_32`)**, and **Apple Silicon / CPU (`LINEAR_BHSD`)** via a lock-free **Rust `SparseRadixTree`**, **64.5 GB/s multi-core SIMD KV layout transcoder**, **Two-Phase Landmark-Guided Sparse-Pull (`OmniKV`)** cutting cross-chip KV wire traffic **6.1×–25.6×**, **SGLang-for-TPU** zero-recompilation prefix caching, and an OpenAI SSE + Prometheus gateway.
2. **`DynaSplash` (On-TPU Systolic Sparse Attention Kernel Engine — `dynasplash/`):** Decouples fine 128-token dynamic selection from coarse $M{=}512, N{\in}\{512, 1024\}$ systolic MXU execution in JAX Pallas/Mosaic—delivering **25.57×** 128K sparse prefill, **11.94×** 64K decode vs. Google `ragged_paged_attention`, **25.7×** faster VMEM-fused routing, and **4.26×** atomic-free `@custom_vjp` trainable backpropagation.

> **Technical Papers & Architecture Docs:**
> - **DynaMesh Systems Paper (OSDI/SOSP/MLSys):** [`paper/dynamesh_paper.pdf`](paper/dynamesh_paper.pdf) | Architecture Reference: [`docs/DYNAMESH_ARCHITECTURE.md`](docs/DYNAMESH_ARCHITECTURE.md)
> - **DynaSplash Kernel Paper (MLSys/ASPLOS):** [`paper/dynasplash_paper.pdf`](paper/dynasplash_paper.pdf) | Full Markdown: [`paper/dynasplash_paper.md`](paper/dynasplash_paper.md)
> - All raw telemetry from **real Google Cloud TPU v5e-1**, **real NVIDIA Tesla T4 GPU**, and **real Apple Silicon Mac** is preserved verbatim in [`results/`](results/).

---

## Headline Multi-Hardware Results (`DynaMesh`)

| Workload / Benchmark | Hardware (Live Measured) | Baseline | **DynaMesh (Ours)** | Speedup / Gain |
| :--- | :--- | :---: | :---: | :---: |
| **Live Cross-Cloud Disaggregated Inference** (`Qwen2.5-1.5B`, 8,256-tok Needle `739184`) | **Cloud TPU v5e-1 (JAX)** $\to$ **NVIDIA T4 (PyTorch/Triton)** | BF16 Dense Wire: 224.0 MB | **Two-Phase Sparse-Pull: 36.85 MB** *(CRC32-verified, 0 prompt toks on GPU)* | **6.08× less wire, 20/20 Exact Tokens, 100% Needle, CosSim 0.99996, KL $10^{-6}$** |
| **SGLang-for-TPU Multi-Turn Prefix Cache** (`Qwen2.5-1.5B`, 28L, 4K / 8K / 16K) | **Cloud TPU v5e-1** | Cold Prefill: 79.3 / 168.6 / 380.3 ms | **Warm Rust Radix: 9.16 / 10.46 / 15.01 ms** *(0 XLA recompiles)* | **8.65× / 16.11× / 25.34× TTFT speedup** |
| **Fused Triton INT8 `NHD-16` Sparse Decode** (`Qwen2.5-1.5B` & `Llama-3.1-8B`, 64K, `K=16`) | **NVIDIA Tesla T4 (`Triton 3.8`)** | PyTorch Dense FP16 SDPA: 3.557 / 3.936 ms | **DynaMesh Triton INT8: 0.209 / 0.245 ms** *(2× KV VRAM reduction)* | **16.99× (Qwen) / 16.05× (Llama) speedup** |
| **4-Vendor 28-Layer Real KV Interop** (`TPU` $\to$ `CUDA` / `Ascend-NZ32` / `Metal`) | **Live TCP Mesh** (real TPU 8K KV) | BF16 Dense: 224.0 MB | **TCP Sparse-Pull: 36.86 MB** across all 28 layers | **6.08× wire cut, CosSim 0.9999999, $\Delta_{\max} \le 9.5{\times}10^{-7}$** |
| **Rust Control Plane & SIMD Transcoder** (`SparseRadixTree` 25K / Transcode 32K) | **Apple ARM64 (Rust 1.97)** | Python Radix: 54.5 µs / NumPy: 4.8–22.6 GB/s | **Rust FxHash: 8.2 µs / SIMD: 64.5 GB/s (`TPU→CUDA`), 31.8 GB/s (`Ascend-NZ32`)** | **6.6×–7.2× Radix / 2.9×–6.6× Transcode** |
| **64-Request Heterogeneous Cluster Trace** (`TPU v6e` + `H100` + `Ascend 910C`, 25 Gbps) | **Rust Roofline + Radix** (`Llama-3.1-8B`) | Mooncake BF16: 125.25 GB, 1901.5 ms P99 TTFT | **DynaMesh Sparse-Pull: 5.35 GB, 478.5 ms P99 TTFT, 2232 ms P99 JCT** | **23.4× less wire, 3.97× P99 TTFT, 2.09× P99 JCT** |

<p align="center">
  <img src="paper/figures/fig_dm1_hardware_triad.png" width="96%" alt="Cloud TPU v5e-1 Radix Prefix Caching and NVIDIA T4 Fused Triton INT8 Sparse Decode" />
</p>

<p align="center">
  <img src="paper/figures/fig_dm3_omnikv_wire_and_trace.png" width="96%" alt="OmniKV Two-Phase Sparse-Pull Wire Scaling and 64-Request Heterogeneous Serving Trace" />
</p>

---

## Headline Kernel Results on Cloud TPU v5e-1 (`DynaSplash`)

| Benchmark / Workload | Fair Baseline | **DynaSplash (Ours)** | Speedup / Gain |
| :--- | :---: | :---: | :---: |
| **Pure-BF16 Kernel Isolation ($16\text{K}$, Identical Mask)** | Google `Splash-Sparse` (BF16): 33.70 ± 0.06 ms | **DynaSplash Kernel (BF16): 5.09 ± 0.02 ms** | **6.62× pure kernel win** *(2.32×–6.62×)* |
| **Dense Prefill (0% Sparsity, Pure BF16 / Asym-I8)** | Tuned `Splash` `CausalMask` (BF16): 75.82 / 296.46 ms | **Dense-BF16: 66.65 ms (32K) / Dense-I8: 231.09 ms (64K)** | **1.14× pure BF16 / 1.28× Asym-I8** |
| **Dynamic Sparse Prefill ($S{=}128\text{K}, K{=}16$, 96.9% sp)** | Tuned `Splash`: 1,179.49 ms / `Flash`: 1,203.94 ms | **VMEM-I8: 46.12 ± 0.07 ms** *(DMA-I8: 52.72 ms)* | **25.57× vs Splash** *(79.3%–87.6% sp. eff.)* |
| **Active Sparse Compute MFU ($S{=}32\text{K}$, 87.9% sp)** | Naive Pallas `128×128`: 17.6 TF (10.0% MFU) | **Decoupled `M=512, N=1024`: 105.8 TF (60.2% MFU)** | **6.0× MFU recovery** *(matches dense MFU)* |
| **100% On-TPU Dynamic Router ($S{=}64\text{K}$ / $128\text{K}$)** | Unfused XLA Router: 42.03 ms / OOM (128K) | **VMEM-Fused Pallas Router: 1.64 ms / 5.12 ms** | **25.7× faster on TPU** *(84× less HBM)* |
| **Long-Context Decode ($B{=}8, 64\text{K}$)** | Google `paged_attention`: 3.103 ms / 2026 `RPA`: 4.329 ms | **Dyna-BF16: 0.424 ms / Dyna-I8: 0.363 ms** | **8.56× vs PagedAttn / 11.94× vs RPA** *(2× KV)* |
| **Trainable Fwd+Bwd (`@custom_vjp`, $S{=}32\text{K}$)** | `Splash`: 337.08 ms / `Flash`: 361.42 ms | **DynaSplash 1D-SMEM: 79.06 ± 0.06 ms (0 atomics)** | **4.26× vs Splash / 4.57× vs Flash** |
| **Multi-Model 100-Trial RULER (`Qwen2.5-3B`, $16\text{K}, G{=}8$)** | `MoBA`: 10.7% / `Quest`: 26.7% / `XAttention`: 52.0% | **DynaSplash-I8: 78.7% Avg (100.0% S-NIAH)** | **+68.0 pp MoBA / +52.0 pp Quest / +26.7 pp XAttn** |

<p align="center">
  <img src="paper/figures/fig3_prefill_scaling_and_sparsity.png" width="96%" alt="Prefill Scaling 4K-128K, Sparsity Crossover & GQA Packing" />
</p>

---

## 30-Second Quickstart

### 1. Install & Build Rust Control Plane
```bash
git clone https://github.com/ArtificialZeng/AI-Infra.git
cd AI-Infra

# Build both zero-dependency Rust crates (takes ~2s)
(cd dynamesh/core_rs && cargo build --release)
(cd dynasplash/scheduler/rust_sched && cargo build --release)

# Install Python packages & CLIs (`dynamesh` + `dynasplash`)
pip install -e ".[serve,dev]"
```

### 2. Try `DynaMesh` Heterogeneous Fabric Immediately
```bash
# Inspect Rust core + TPU / NVIDIA CUDA / Huawei Ascend / Apple Metal readiness
dynamesh doctor

# Plan optimal cross-vendor P/D placement & OmniKV wire reduction in <15 us
dynamesh plan --prompt-tokens 32768 --decode-tokens 512 --chips tpu_v6e,cuda_h100,ascend_910c

# Run live 4-vendor TCP Two-Phase Sparse-Pull interop verification (TPU -> CUDA / Ascend-NZ32 / Metal)
dynamesh demo-hetero --pages 64 --sparse-k 8

# Launch OpenAI-compatible Gateway (with SSE `stream: true` & Prometheus `/metrics`)
dynamesh serve --host 127.0.0.1 --port 8080 --chips tpu_v5e,cuda_h100,ascend_910c,apple_metal
```

### 3. Drop-In 1-Line `DynaSplash` Attention & TPU Serving
```python
import dynasplash

# Automatically selects optimal TPU tier (Dense V2, VMEM-Resident, or Async-DMA) & precision
out = dynasplash.attention(q, k, v, causal=True, mode="auto", precision="auto", k_sel=16)
```

```python
from dynasplash.serve import DynaSplashEngine, SamplingParams
from dynamesh import DynaMeshTPUPrefixEngine, KvLayout

# SGLang-for-TPU: Zero-recompilation Rust SparseRadixTree prefix caching + OmniKV cross-chip export!
engine = DynaSplashEngine.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", max_seq_len=32768)
radix_tpu = DynaMeshTPUPrefixEngine(engine)
report, logits, omnikv_pkt = radix_tpu.prefill_with_radix_cache(
    prompt_ids, export_omnikv=True, dst_layout=KvLayout.CUDA_NHD_16
)
```

---

## Testing & Reproducibility
```bash
# 1. Rust unit tests (all 25 cross-vendor layout transcodes, 5-hop ring, Radix split/LRU, Roofline P/D)
(cd dynamesh/core_rs && cargo test --release)
(cd dynasplash/scheduler/rust_sched && cargo test --release)

# 2. Full Python test suite (18 tests covering DynaSplash kernels + DynaMesh 4-vendor TCP mesh & SSE gateway)
pytest -v

# 3. Reproduce DynaMesh benchmarks & figures
python3 benchmarks/bench_dynamesh_core.py            # Rust Radix vs Python, 64.5 GB/s SIMD Transcoder
python3 benchmarks/bench_dynamesh_serving_trace.py   # 64-req multi-turn hetero trace + live TCP failover
python3 benchmarks/exp_a_tpu_prefix_and_export.py    # Real Cloud TPU v5e-1 Radix caching + 8K OmniKV export
python3 benchmarks/exp_b_cuda_ingest_and_triton.py   # Real NVIDIA GPU cross-cloud ingest + Triton sparse decode
python3 scripts/generate_dynamesh_figures.py         # Regenerate all 4 300-DPI DynaMesh figures
```

## License
Released under the [MIT License](LICENSE).
