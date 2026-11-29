# DynaSplash: Decoupling Selection and Systolic Execution Granularity for On-TPU Dynamic Sparse Attention

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![JAX / Pallas](https://img.shields.io/badge/JAX-Pallas%2FMosaic-orange.svg)](https://jax.readthedocs.io/en/latest/pallas/)
[![C++20 / Rust](https://img.shields.io/badge/Systems-C%2B%2B20%2FAVX2%20%2B%20Rust-green.svg)](dynasplash/scheduler/)
[![Hardware Verified](https://img.shields.io/badge/Verified-Cloud%20TPU%20v5e--1-red.svg)](results/)

**DynaSplash** is an on-TPU dynamic sparse and asymmetric-quantized attention engine and vLLM/SGLang-style OpenAI-compatible serving runtime co-designed across **JAX Pallas/Mosaic**, **C++20/AVX2/OpenMP**, and **Rust**.

> **Technical Paper:** Read the double-blind 2-column MLSys/ASPLOS manuscript ([`paper/dynasplash_paper.pdf`](paper/dynasplash_paper.pdf)) or full Markdown paper ([`paper/dynasplash_paper.md`](paper/dynasplash_paper.md)). Every metric below was measured on real **Google Cloud TPU v5e-1** (`JAX 0.11.2`, `libtpu 0.0.50`, repeated trials `W=5, N=20`, `mean ± std`) and saved verbatim in [`results/`](results/).

---

## Headline Results on Cloud TPU v5e-1

| Benchmark / Workload | Fair Baseline | **DynaSplash (Ours)** | Speedup / Gain |
| :--- | :---: | :---: | :---: |
| **Pure-BF16 Kernel Isolation ($16\text{K}$, Identical Mask)** | Google `Splash-Sparse` (BF16): 33.70 ± 0.06 ms | **DynaSplash Kernel (BF16): 5.09 ± 0.02 ms** | **6.62× pure kernel win** *(2.32×–6.62×)* |
| **Dense Prefill (0% Sparsity, Pure BF16 / Asym-I8)** | Tuned `Splash` `CausalMask` (BF16): 75.82 / 296.46 ms | **Dense-BF16: 66.65 ms (32K) / Dense-I8: 231.09 ms (64K)** | **1.14× pure BF16 / 1.28× Asym-I8** |
| **Dynamic Sparse Prefill ($S{=}128\text{K}, K{=}16$, 96.9% sp)** | Tuned `Splash`: 1,179.49 ms / `Flash`: 1,203.94 ms | **VMEM-I8: 46.12 ± 0.07 ms** *(DMA-I8: 52.72 ms)* | **25.57× vs Splash** *(79.3%–87.6% sp. eff.)* |
| **Active Sparse Compute MFU ($S{=}32\text{K}$, 87.9% sp)** | Naive Pallas `128×128`: 17.6 TF (10.0% MFU) | **Decoupled `M=512, N=1024`: 105.8 TF (60.2% MFU)** | **6.0× MFU recovery** *(matches dense MFU)* |
| **100% On-TPU Dynamic Router ($S{=}64\text{K}$ / $128\text{K}$)** | Unfused XLA Router: 42.03 ms / OOM (128K) | **VMEM-Fused Pallas Router: 1.64 ms / 5.12 ms** | **25.7× faster on TPU** *(84× less HBM)* |
| **Long-Context Decode ($B{=}8, 64\text{K}$)** | Google `paged_attention`: 3.103 ms / 2026 `RPA`: 4.329 ms | **Dyna-BF16: 0.424 ms / Dyna-I8: 0.363 ms** | **8.56× vs PagedAttn / 11.94× vs RPA** *(2× KV)* |
| **Trainable Fwd+Bwd (`@custom_vjp`, $S{=}32\text{K}$)** | `Splash`: 337.08 ms / `Flash`: 361.42 ms | **DynaSplash 1D-SMEM: 79.06 ± 0.06 ms (0 atomics)** | **4.26× vs Splash / 4.57× vs Flash** |
| **Real 100-Step Sparse Continual Fine-Tuning ($75\%$ sp)** | Pre-FT Val Sparse PPL: 6.130 *(Dense ref: 6.046)* | **Step 20: 6.017 / Step 40: 5.985** *(95.7 ms/step)* | **100% PPL gap closed in 1.9 s (20 steps)** |
| **Real 28L `Qwen2.5-1.5B` Batched Serving Load** | `Dense BF16`: 460.7 tok/s ($B{=}16, 8\text{K}$); **OOM ($B{=}8, 32\text{K}$)** | **DynaSplash-I8: 594.3 tok/s ($8\text{K}$); 187.2 tok/s ($B{=}8, 32\text{K}$)** | **+29% tok/s & 2× max batch at 32K** |
| **Multi-Model 100-Trial RULER (`Qwen2.5-3B`, $16\text{K}, G{=}8$)** | `MoBA`: 10.7% / `Quest`: 26.7% / `XAttention`: 52.0% *(0.93× TTFT)* | **DynaSplash-I8: 78.7% Avg (100.0% S-NIAH, 1.35× TTFT)** | **+68.0 pp MoBA / +52.0 pp Quest / +26.7 pp XAttn** |

<p align="center">
  <img src="paper/figures/fig3_prefill_scaling_and_sparsity.png" width="96%" alt="Prefill Scaling 4K-128K, Sparsity Crossover & GQA Packing" />
</p>

<p align="center">
  <img src="paper/figures/fig6_ruler_multimodel.png" width="96%" alt="Multi-Model 100-Trial RULER Evaluation with 95% Wilson CIs" />
</p>

---

## 30-Second Quickstart (vLLM / SGLang-Style)

### 1. Install
```bash
git clone https://github.com/ArtificialZeng/AI-Infra.git
cd AI-Infra
pip install -e ".[serve,dev]"

# Verify environment, schedulers, and TPU v5e/v6e roofline tile recommendations
dynasplash doctor
```
*(Runs natively with Pallas/Mosaic kernels on Google Cloud TPU, streams HuggingFace `.safetensors` directly into JAX BF16 with zero PyTorch dependency, and falls back cleanly to exact pure-JAX reference on CPU/GPU for local dev and CI.)*

### 2. Drop-In 1-Line Attention Acceleration (JAX / Flax / MaxText)
```python
import jax.numpy as jnp
import dynasplash

# Automatically picks optimal TPU tier (Dense V2, VMEM-Resident, or Async-DMA)
# and precision (BF16 vs Dual-Smoothed Asym-INT8), with unaligned-length padding!
out = dynasplash.attention(
    q, k, v,
    causal=True,
    mode="auto",        # "auto" | "dense" | "sparse"
    precision="auto",   # "auto" | "bf16" | "asym_int8"
    k_sel=16,           # active 128-token KV blocks per Q-block
)
```

### 3. Plug-and-Play LLM Inference & OpenAI-Compatible Serving Server
```python
from dynasplash.serve import DynaSplashEngine, SamplingParams

engine = DynaSplashEngine.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct",  # Also supports Qwen2.5-3B, Llama-3.2 (scaled RoPE), Mistral
    mode="sparse",
    precision="asym_int8",
    kv_quant="int8",               # 2x Paged Dual-Smoothed INT8 KV cache compression
    sparse_k=16,
    max_seq_len=32768,
)
result = engine.generate("Explain TPU systolic arrays concisely:", SamplingParams(max_tokens=128))
print(result.text)
print(result.metrics)              # TTFT (ms), TPOT (ms/tok), tok/s, KV MB & compression ratio
```

Launch an **OpenAI-compatible HTTP server** (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`, with SSE streaming) in one command:
```bash
dynasplash serve \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --port 8000 \
  --mode sparse \
  --kv-quant int8 \
  --sparse-k 16 \
  --max-seq-len 32768
```

---

## Core Architectural Contributions

1. **Selection–Execution Granularity Decoupling (`sparse_prefill.py`)**: Retains fine 128-token dynamic block selection while zero-copy packing GQA heads along the MXU row axis ($M{=}512$) and coalescing $C \in \{4, 8\}$ scattered KV blocks along the column axis ($N{\in}\{512, 1024\}$) over 16×-compacted 1D SMEM descriptors and dual-tier 128 MiB VMEM / async-DMA staging—recovering **6.0×** active MFU (`17.6 → 105.8 TFLOPS`, 60.2% of empirical BF16 peak) and beating `Splash-Sparse` **2.32×–6.62×** in pure-BF16 kernel isolation.
2. **100% On-TPU VMEM-Fused Dynamic Router (`router.py`)**: Fuses sub-block hybrid centroid+envelope scoring ($q\cdot\mu_m + \alpha|q|\cdot r_m$, generalizing Quest), endpoint-inclusive strided probes, and NSA-style post-softmax GQA voting inside `<4 MiB` VMEM—cutting HBM traffic **84×**, speeding up 64K routing **25.7×** over XLA (`42.03 → 1.64 ms`, `5.12 ms` at 128K), and achieving **#1 Oracle Attention Mass Recall (98.2%–99.4%)** across all tested models.
3. **TPU-Native Asymmetric Quantization & Full-Lifecycle Stack (`dense_asym.py`, `sparse_decode.py`, `sparse_backward.py`, `serve/`)**: Avoids TPU v5e's `+28%` VPU `fp32→int8` cast penalty via `INT8×INT8 QK^T` + native mixed `BF16×INT8 PV` with exact SageAttention-style dual-channel $K/V$ smoothing; extends cleanly to paged INT8 sparse decode (with exact LSE history+tail merging), atomic-free `@custom_vjp` 32K backpropagation, and parameterized TPU v6e Trillium (`256×256` MXU) roofline planning (`rust_sched/`).

---

## Testing & Reproducibility
```bash
# 1. Build & test Rust roofline planner & SMEM packer (3 unit tests)
cd dynasplash/scheduler/rust_sched && cargo build --release && cargo test --release && cd ../../..

# 2. Run full Python pytest suite (10 tests: identities, 5-way routers & Oracle recall, Rust FFI, API, KV cache, OpenAI server)
pytest -v

# 3. Reproduce fair TPU v5e-1 benchmarks
python3 benchmarks/bench_fair_baselines.py       # 4K-128K Prefill, Splash-Sparse, PagedAttn/RPA Decode, 4K-32K Bwd
python3 benchmarks/bench_ruler_pareto.py         # Multi-model 5-way Oracle Recall, Pareto, 100-trial RULER
python3 benchmarks/bench_serving_and_finetune.py # 28L Batched Serving OOM/tok/s + 100-step @custom_vjp Sparse FT

# 4. Regenerate all 6 publication figures & compile double-blind PDF
python3 scripts/generate_figures.py
cd paper && pdflatex dynasplash_paper.tex && bibtex dynasplash_paper && pdflatex dynasplash_paper.tex && pdflatex dynasplash_paper.tex
```
